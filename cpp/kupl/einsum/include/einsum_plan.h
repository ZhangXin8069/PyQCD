/*
 * ============================================================================
 * einsum_plan.h — 规划内核（greedy path search）的 C++ 内部接口
 * ============================================================================
 *
 * 一、文件职责
 *   定义规划请求 `PlanSpec`、规划结果 `PlanOutcome` 与入口 `plan_contract`。
 *   它不是冻结 C ABI 的一部分（对 Python 暴露的是 `einsum_define.h` 的
 *   `applyPlanQcd`），但 `plan_core.cpp` 是 KUPL 与 CUDA 构建**共用**的唯一
 *   规划实现：CUDA 的 `make-nv.sh` 直接编译 `cpp/kupl/einsum/src/plan_core.cpp`
 *   并优先 `-I cpp/kupl/einsum/include`，因此两个后端的 path/cost 由构造保证
 *   逐位一致。
 *
 * 二、在原生收缩栈中的位置
 *   - 上游适配层：`cpp/kupl/einsum/src/apply_plan.cpp::applyPlanQcd` 与
 *     `cpp/cuda/einsum/src/apply_plan.cu::applyPlanQcd` 把 C ABI 的
 *     `params[32]` / `set_ptrs[16]` 解包成 `PlanSpec`，调用
 *     `plan_contract` 后把结果写回 `set_ptrs[4]` / `set_ptrs[5]`。
 *   - 下游实现：`cpp/kupl/einsum/src/plan_core.cpp`。
 *   - Python 侧：`pyqcd/einsum/_native.py::plan` 经
 *     `kupl/einsum.py::_plan_with` 或 `cuda/einsum.pyx::applyPlanQcd` 调用；
 *     语义与 `opt_einsum` 3.4 greedy 对齐，编码/解码见 `_native_plan.py`。
 *
 * 三、数据约定
 *   - `TensorView` 的 `symbols` 是一段扁平 int32 下标，`count` 是 rank；
 *     下标为 `[0, num_symbols)` 的稠密符号号，`PlanSpec::sizes` 按符号号索引。
 *   - `PlanOutcome::path` 为线性 `(i, j)` 对展开：`path[2k]` 与 `path[2k+1]`
 *     是第 k 步在当前活表（按位置计数的张量列表）上的两个位置；一元步骤在
 *     当前 greedy 实现中只出现在 `num_tensors == 1` 特例，此时 `path` 为空，
 *     调用方按约定补 `((0,),)`（见 `apply_plan.cpp` 与 `kupl/einsum.py`）。
 *   - `opt_cost` 与 `largest_intermediate` 为 int64，超出范围时饱和到
 *     `INT64_MAX`；`largest_intermediate` 在无中间体时保持初值 1。
 *   - `PlanBudgetExceeded` 是内部键表超出 2^24 words 预算时抛出的异常，
 *     `applyPlanQcd` 将其映射为状态码 2（内存不足）；它是异常契约而非错误码。
 *
 * 四、错误/边界约定
 *   - `plan_contract` 返回 `QCD_STATUS_OK(0)` / `QCD_STATUS_INVALID(1)`；
 *     `num_tensors == 0` 时直接成功且路径为空、代价 `{0, 1}`。
 *   - 当前只实现 `QCD_PLANNER_GREEDY(0)`；其它 planner_id 或设置了
 *     `memory_limited`（greedy 在 opt_einsum 中会转 branch）均返回 1。
 *   - 全量校验在 `plan_contract` 与 `apply_plan.cpp` 两层完成；规划器内部
 *     不使用全局状态或静态缓存，可重入。
 */
#ifndef PYQCD_EINSUM_PLAN_H
#define PYQCD_EINSUM_PLAN_H

#include "einsum_define.h"

#include <cstdint>
#include <vector>

namespace pyqcd_einsum {

/* 一个操作数的只读视图：`symbols` 指向长度 `count` 的稠密符号号数组
 * （已扁平化、可跨输入拼接），不拥有内存。 */
struct TensorView {
    const int32_t* symbols;
    int32_t count;
};

/* 规划请求（由 apply_plan.cpp 从 C ABI 扁平数组构造）：
 *   `tensors`/`num_tensors`：每个操作数的符号序列；`output`/`output_count`：
 *   输出符号序列；`sizes`/`num_symbols`：符号号 -> 轴长；`planner_id`：见
 *   einsum_define.h；`memory_limited`/`memory_limit`：opt_einsum 语义下
 *   greedy 会转 branch，本实现未支持，置 true 时 plan_contract 返回 1。 */
struct PlanSpec {
    const TensorView* tensors;
    int32_t num_tensors;
    const int32_t* output;
    int32_t output_count;
    const int64_t* sizes;
    int32_t num_symbols;
    int32_t planner_id;
    bool memory_limited;
    int64_t memory_limit;
};

/* 规划结果：`path` 是按顺序展开的线性 `(i, j)` 位置对（每步两个 int32），
 * `opt_cost` 为饱和后的总代价，`largest_intermediate` 为最大中间体元素数
 * （无中间体时为 1）。`PlanOutcome` 默认构造即空路径、代价 0、最大中间体 1。 */
struct PlanOutcome {
    std::vector<int32_t> path;
    int64_t opt_cost = 0;
    int64_t largest_intermediate = 1;
};

/* 规划器内部键表（bitset 符号集合的 intern 表）超过 2^24 words 预算时抛出。
 * 这是 C++ 异常，由 `applyPlanQcd` 的 catch 块映射为 `QCD_STATUS_MEMORY(2)`；
 * 不跨 C ABI。继承关系为空（final），仅作类型标记。 */
class PlanBudgetExceeded final {};

/* 规划总入口：校验规格后调用 greedy SSA 搜索与线性回放，填充 `outcome`。
 * 返回 QCD_STATUS_OK / QCD_STATUS_INVALID；键表超预算抛 PlanBudgetExceeded。
 * `outcome` 为空指针时返回 INVALID；无论成功失败，入口先重置 outcome 字段。 */
int plan_contract(const PlanSpec& spec, PlanOutcome* outcome);

}  // namespace pyqcd_einsum

#endif
