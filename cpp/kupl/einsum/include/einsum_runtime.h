/*
 * ============================================================================
 * einsum_runtime.h — version-2 执行计划的解析、校验与收缩形状分析
 * ============================================================================
 *
 * 一、文件职责
 *   声明 CPU/CUDA 共用的 version-2 执行计划内存模型（`ExecutionPlan` /
 *   `ExecutionStep` / `TensorMeta`）与运行时分析接口：
 *     * `parse_execution_plan`：解析并全量校验计划字节流；
 *     * `analyze_pair` / `analyze_unary`：把一步收缩拆成规范 GEMM / unary
 *       layout，决定是否需要 pack/unpack 与 M/N/K/batch 尺寸；
 *     * `contiguous_strides` / `checked_product` / `element_count`：布局与
 *       溢出安全检查工具。
 *
 * 二、在原生收缩栈中的位置
 *   - 计划字节流由 Python `pyqcd/einsum/_native_plan.py::encode_execution_plan`
 *     生成（魔数 `0x51434532`、版本 2），解码入口为同模块
 *     `decode_execution_plan`；原生解析实现位于 `src/runtime.cpp`。
 *   - `src/runtime.cpp` 同时被 KUPL 与 CUDA 构建编译：
 *       * KUPL `src/apply_contract.cpp` / `src/topology_apply.cpp` 使用；
 *       * CUDA `src/apply_contract.cu` 通过 `#include "einsum_runtime.h"`
 *         直接调用 `parse_execution_plan`，再在 `.cu` 内做设备侧 `resolve_plan`
 *         / `prepare_execution`（见 `apply_contract.cu`）。
 *   - 规划器（`plan_core.cpp`）不依赖本头；它只生成线性 `(i, j)` 路径。
 *
 * 三、计划字节流布局（与 `runtime.cpp`、`_native_plan.py` 对齐）
 *   头部 9 × int32（小端、本机字节序）：magic、version、total_bytes、
 *   num_inputs、num_steps、num_symbols、output_ndim、dtype_id、reserved；
 *   随后按 8 字节对齐放置 `int64_t sizes[num_symbols]`，再依次为：
 *     - 每个输入的 shape：`int32 rank` + `int64 extent[rank]`；
 *     - 输出标签：`int32 output_labels[output_ndim]`；
 *     - 每个步骤：`int32 arity(1|2)`、`int32 positions[arity]`、
 *       每个输入的 `read_labels`（`int32 rank` + `int32 labels[rank]`）、
 *       输出的 `read_labels`；所有 int64 在读取器中按 8 字节对齐。
 *   解析器拒绝：越界长度、非法 magic/version、负尺寸/负 rank、越界 label、
 *   单个操作数内重复 label、arity 非 1/2、尾随字节。
 *
 * 四、主要数据布局语义
 *   - `TensorMeta`：`labels` 与 `shape` 逐轴对应；shape 由 `sizes[label]` 决定。
 *   - `ExecutionStep`：`positions` 指向“当前活表”的下标（每步先按降序擦除被
 *     收缩的槽，再把结果压到表尾），`inputs` 是本次操作数的标签/形状，
 *     `output` 是结果标签/形状。
 *   - `PairPlan`：规范 GEMM 布局为 left `[batch][M][K]`、right
 *     `[batch][N][K]`、输出 `[batch][M][N]`；`*_perm` 是源物理轴 -> 规范序
 *     位置的重排映射，`*_packed_shape` 是重排后的形状，`*_is_packed` 表示
 *     是否必须实际拷贝（false 即恒等布局）。注意 right 的 K 轴在末尾，所以
 *     CBLAS 侧使用 transpose-B。
 *   - `UnaryPlan`：输出标签都必须在输入中存在；`is_reduction` 表示输入有标签
 *     被消去，`is_permutation` 表示无消去但轴序改变；`input_perm` 只列输出
 *     仍保留的输入轴位置。
 *
 * 五、错误码与 Python 对应
 *   - 解析/分析函数返回 `bool`，具体失败原因在 `error` 字符串或 `reason`
 *     字段；上层入口统一映射为 `QCD_STATUS_INVALID(1)`。分配/长度异常在
 *     C ABI 边界映射为 `QCD_STATUS_MEMORY(2)`。
 *   - Python 解码 `_native_plan.decode_execution_plan` 与本实现保持同一布局；
 *     `_native.py::execute/compile`、`kupl/einsum.py`、`cuda/einsum.pyx`、
 *     `cuda/_program.py` 都消费这里解析出的计划。
 *
 * 六、注意事项
 *   - `analyze_pair` 当前不支持“只在左/右侧出现、且既不在输出也不在另一侧”
 *     的纯归约轴（返回 false 并给出 reason）——这类步骤需 dedicated reduce
 *     kernel 或上层拆分。广播（extent=1 对 N）由调用方验证，不在此处展开。
 *   - 复数是交错实虚对；这里的分析只处理形状/标签，不接触数值宽度。
 */
#ifndef PYQCD_EINSUM_RUNTIME_H
#define PYQCD_EINSUM_RUNTIME_H

#include "einsum_define.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pyqcd_einsum {

/* 计划头魔数 "QCE2" 的十六进制（0x51434532）与版本号；`_native_plan.py` 中
 * EXECUTION_MAGIC / EXECUTION_VERSION 与之逐值相同。 */
constexpr uint32_t kExecutionMagic = 0x51434532u;
constexpr uint32_t kExecutionVersion = 2u;

/* 一个张量的标签序列与逐轴形状（`shape[i]` 对应 `labels[i]` 的符号长度）。
 * labels 必须无重复；native 执行器不支持单个操作数内重复下标。 */
struct TensorMeta {
    std::vector<int32_t> labels;
    std::vector<int64_t> shape;
};

/* 一步收缩：`positions` 是执行时“活表”中的下标（1 或 2 个），`inputs` 是
 * 对应操作数的标签/形状，`output` 是结果标签/形状。活表更新规则：按 positions
 * 降序删除被消费槽，再把本步结果追加到表尾（`apply_contract.cpp` 与
 * `apply_contract.cu::resolve_plan` 均按此实现）。 */
struct ExecutionStep {
    std::vector<int32_t> positions;
    std::vector<TensorMeta> inputs;
    TensorMeta output;
};

/* 完整 version-2 执行计划（解析后的内存形态）：
 *   sizes[label] -> 轴长；input_shapes[i] -> 第 i 个输入的逐轴形状；
 *   output_labels -> 最终输出标签；steps -> 顺序执行的 1/2 元步骤。
 * `dtype_id` 使用 einsum_define.h 的 0..3 四类真实数据类型。 */
struct ExecutionPlan {
    int32_t dtype_id = -1;
    int32_t num_inputs = 0;
    int32_t output_ndim = 0;
    std::vector<int64_t> sizes;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<int32_t> output_labels;
    std::vector<ExecutionStep> steps;
};

/* 二元收缩的规范布局分析结果（由 `runtime.cpp::analyze_pair` 生成）：
 *   batch_labels = 两侧与输出共有的标签（最外层、按输出标签顺序）；
 *   sum_labels   = 两侧共有但不在输出中的标签（归约轴 K）；
 *   left/right_labels = 各侧原始标签；output_labels = 结果原始标签；
 *   left/right/output_perm = 规范序轴在源张量中的物理轴号（即 pack 重排顺序），
 *   *_packed_shape = 重排后逐轴长度（left=[B,M,K]、right=[B,N,K]、out=[B,M,N]）；
 *   batches/m/n/k = 各分组长度乘积；*_is_packed = 对应张量是否需要实际重排。
 * 注意 right 的 K 轴位于末尾（[B,N,K]），CBLAS 按 transpose-B 使用；复数不做
 * 共轭。 */
struct PairPlan {
    std::vector<int32_t> batch_labels;
    std::vector<int32_t> sum_labels;
    std::vector<int32_t> left_labels;
    std::vector<int32_t> right_labels;
    std::vector<int32_t> output_labels;
    std::vector<int32_t> left_perm;
    std::vector<int32_t> right_perm;
    std::vector<int32_t> output_perm;
    std::vector<int64_t> left_packed_shape;
    std::vector<int64_t> right_packed_shape;
    std::vector<int64_t> output_packed_shape;
    int64_t batches = 1;
    int64_t m = 1;
    int64_t n = 1;
    int64_t k = 1;
    bool left_is_packed = false;
    bool right_is_packed = false;
    bool output_is_packed = false;
    std::string reason;
};

/* 一元收缩分析结果：输出标签必须全部出现在输入中；`input_perm` 只包含输出
 * 保留标签在输入中的位置；`is_reduction` 表示有输入标签被消去；否则
 * `is_permutation` 表示纯轴重排。`output_shape` 按输出标签顺序给出。 */
struct UnaryPlan {
    std::vector<int32_t> input_labels;
    std::vector<int32_t> output_labels;
    std::vector<int32_t> input_perm;
    std::vector<int64_t> output_shape;
    bool is_permutation = false;
    bool is_reduction = false;
    std::string reason;
};

/* 解析并校验 version-2 字节流；失败时返回 false 并把可读原因写入 `*error`
 * （`error` 可为 nullptr）。调用方必须先确认 magic/version 与长度；本函数
 * 会拒绝所有不合法头部字段、越界标签、重复标签、空/非法 arity 与尾随字节。 */
bool parse_execution_plan(const void* data, ExecutionPlan* plan, std::string* error);

/* 分析二元步骤：把两侧标签划分为 batch / 两侧自由轴 / 归约轴并生成 pack 计划。
 * 返回 false 的情形包括：标签重复、标签越界、一侧独有且既不在输出也不在另一侧
 * 的纯归约轴、输出标签两侧都不存在。调用方需自行处理广播与真实形状校验。 */
bool analyze_pair(
    const TensorMeta& left,
    const TensorMeta& right,
    const TensorMeta& output,
    const std::vector<int64_t>& sizes,
    PairPlan* plan);

/* 分析一元步骤（转置或归约）。输出标签必须全部存在于输入且标签合法；本函数
 * 只生成形状/轴序信息，不做实际拷贝或归约计算。 */
bool analyze_unary(
    const TensorMeta& input,
    const TensorMeta& output,
    const std::vector<int64_t>& sizes,
    UnaryPlan* plan);

/* 行主序连续步长：strides[last]=1，向前逐轴乘以后一轴长度。 */
std::vector<int64_t> contiguous_strides(const std::vector<int64_t>& shape);
/* 形状乘积（逐项检查负值与 int64 溢出；失败置 `*ok=false` 并返回 0）。 */
int64_t checked_product(const std::vector<int64_t>& shape, bool* ok);
/* TensorMeta 元素总数：要求 labels 与 shape 同长，再做溢出安全乘积。 */
int64_t element_count(const TensorMeta& tensor, bool* ok);

}  // namespace pyqcd_einsum

#endif
