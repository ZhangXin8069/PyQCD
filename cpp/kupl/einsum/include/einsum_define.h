/*
 * ============================================================================
 * einsum_define.h — PyQCD 原生 einsum 的冻结 C ABI（KUPL / CPU 侧主副本）
 * ============================================================================
 *
 * 一、文件职责
 *   只声明跨语言（Python ctypes / Cython <-> C/C++/CUDA）的稳定 ABI：状态码、
 *   规划器、数据类型、`params[]` / `set_ptrs[]` 槽位编号，以及七个冻结入口。
 *   本文件不含任何实现，也不含业务逻辑；术语 "plan" 指 version-2 执行计划
 *   字节流，"contract" 指一次具体的数值收缩调用。
 *
 * 二、在原生收缩栈中的位置
 *   - KUPL(CPU) 库 `libpyqcdeinsum_kupl.so`：
 *       * `src/apply_plan.cpp` 实现 `applyPlanQcd`（规划入口）并给出
 *         `applyInitQcd` / `applyEndQcd` 的弱缺省定义；
 *       * `src/apply_contract.cpp` 实现数值入口、compiled-context 三入口。
 *   - CUDA 库 `libpyqcdeinsum_cuda.so`：
 *       * `src/apply_plan.cu` 是共享 `plan_core.cpp` 的薄适配（同样导出
 *         `applyPlanQcd` 与生命周期钩子）；
 *       * `src/apply_contract.cu` 实现 version-2 计划/compiled-context/拓扑
 *         入口的 CUDA 版本；`src/dedicated_apply.cu` 实现固定步表执行器。
 *   - 语义型头文件（`einsum_plan.h`、`einsum_runtime.h`、`einsum_topology.h`、
 *     `dedicated_apply.h`、`einsum_cuda.h`）均以本文件的枚举与 ABI 为基准。
 *   - `cpp/cuda/einsum/include/einsum_define.h` 是本文件的**逐字节镜像**，
 *     `make-nv.sh` 编译前用 `cmp` 守卫；修改时必须两边同步，否则 CUDA 构建
 *     直接失败（两个 .so 的 soname 不同，链接器不会替调用方发现 ABI 漂移）。
 *
 * 三、ABI 与数据布局约定
 *   - 所有指针参数一律以有符号 64 位整数地址传递（`long long`）；调用方负责
 *     对象生命周期、对齐与可写性。C/C++ 侧先做非零/长度/结构校验再解引用。
 *   - `params` 是长度至少 32 的 `int32_t` 数组（本文件槽位 0..9，其余保留）。
 *   - `set_ptrs` 是长度至少 16 的 `int64_t` 数组（槽位 0..10 已定义；8..10
 *     是规划内核为长度信息保留的扩展槽，见下）。
 *   - 扁平下标是稠密非负整数，直接索引 `sizes[]`；不做字符串哈希。
 *   - 数组/张量按 C（行主序）连续存储；复数按 numpy/cupy 的**交错实虚**布局
 *     `(re, im)`，复数元素宽度等于 2× 实部宽度。
 *   - 失败关闭（fail-closed）：返回非 0 时调用方不得读取输出；规划入口先完成
 *     全部校验再写 `set_ptrs[4]` / `set_ptrs[5]`，数值入口任何一步失败都不保证
 *     `out` 完整。
 *   - 状态码：0 成功；1 参数非法；2 内存不足；3 其它内部错误。拓扑/步表入口
 *     另有补充状态码 4，定义在各自头文件而非本冻结文件。
 *
 * 四、主要入口与 Python 对应
 *   - `applyPlanQcd`：贪心规划路径/代价。Python 侧入口
 *     `pyqcd/einsum/_native.py::plan` -> `kupl/einsum.py`（ctypes，`load_plan`）
 *     或 `cuda/einsum.pyx::applyPlanQcd`；编码/解码见 `_native_plan.py`。
 *   - `applyContractQcd`：执行 version-2 计划。Python 侧
 *     `_native.py::execute` -> `kupl/einsum.py::execute`（ctypes）或
 *     `cuda/einsum.pyx::contract_plan` / `_program.py::TopologyBinding`。
 *   - `applyCompileQcd` / `applyCompiledQcd` / `applyDestroyQcd`：compiled
 *     context 三入口，`kupl/einsum.py::compile_program` 与 CUDA Cython 绑定使用；
 *     上下文只由产生它的后端解释，禁止跨 KUPL/CUDA 传递。
 *   - `applyInitQcd` / `applyEndQcd`：会话初始化/结束兼容钩子。KUPL 规划 TU
 *     以弱符号提供空实现，CUDA `apply_plan.cu` 提供强定义空实现；均不持有状态。
 *   - `qcd_kupl_topology_apply` / `qcd_kupl_dedicated_apply` /
 *     `qcd_cuda_topology_apply` / `qcd_cuda_dedicated_apply` 等扩展入口声明在
 *     各自专用头文件，不进入本冻结 ABI。
 *
 * 五、注意事项
 *   - 本文件是 ABI 单一真源：不得改变枚举数值、槽位编号或函数签名；新增扩展
 *     放到独立头文件，避免破坏与 CUDA 镜像的逐字节一致性。
 *   - 规划器枚举目前只实现 `QCD_PLANNER_GREEDY(0)`；1/2/3 保留，传入后由
 *     `plan_contract` 返回 1，Python 侧回落纯 Python 规划器。
 *   - 混合精度伪 dtype（4/5）不是独立存储类型：计划仍按 COMPLEX64/FLOAT32
 *     编码，原生在 pack 阶段逐元素窄化，不改变 ABI 槽位。
 */
#ifndef PYQCD_EINSUM_DEFINE_H
#define PYQCD_EINSUM_DEFINE_H

#include <stdint.h>

#if defined(_WIN32)
#define QCD_EINSUM_API __declspec(dllexport)
#else
#define QCD_EINSUM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 冻结状态码（所有入口共用）：0=成功；1=参数非法（指针/长度/下标/形状/
 * 容量等校验失败）；2=内存不足（分配失败或规划键表超预算）；3=其它内部
 * 错误（含异常兜底）。拓扑/步表入口另有 4，见对应头文件。 */
enum {
    QCD_STATUS_OK = 0,
    QCD_STATUS_INVALID = 1,
    QCD_STATUS_MEMORY = 2,
    QCD_STATUS_INTERNAL = 3
};

/* 规划器编号：仅 GREEDY(0) 由 `plan_core.cpp` 实现并与 opt_einsum greedy
 * 对齐；OPTIMAL/DP/BRANCH 保留给后续扩展，当前传入返回 QCD_STATUS_INVALID。 */
enum {
    QCD_PLANNER_GREEDY = 0,
    QCD_PLANNER_OPTIMAL = 1,
    QCD_PLANNER_DP = 2,
    QCD_PLANNER_BRANCH = 3
};

/* 存储/计算类型编号（数值与 `_native_plan.py::_DTYPE_IDS` 一致）：
 *   0=complex128（16 B）、1=complex64（8 B）、2=float64（8 B）、3=float32（4 B）；
 * 复数元素为交错实虚对 [re, im]。4/5 是 mixed 伪 dtype（见下），不是真实
 * 存储类型，只用于带转换的 pack 路径。 */
enum {
    QCD_DTYPE_COMPLEX128 = 0,
    QCD_DTYPE_COMPLEX64 = 1,
    QCD_DTYPE_FLOAT64 = 2,
    QCD_DTYPE_FLOAT32 = 3,
    /* ``mixed``：源操作数双精度、计算单精度。**不是独立数值类型**——计划仍按
     * COMPLEX64/FLOAT32 编码，只多一条"pack 时逐元素转换"的规则。 */
    QCD_DTYPE_COMPLEX128_TO_COMPLEX64 = 4,
    QCD_DTYPE_FLOAT64_TO_FLOAT32 = 5
};

/* `params` 槽位表（长度至少 32 个 int32；0..9 已定义，其余保留）：
 *   NUM_OPS=操作数个数、MAX_NDIM=最大阶数、PLANNER_ID=规划器、
 *   MEM_HI/MEM_LO=内存上限高/低 32 位（二者拼成 uint64 上限；MEM_HI<0 表示
 *   无限制）、SEED/VERBOSE/USE_BLAS/DTYPE_ID/LAYOUT_ID=执行提示。
 * 规划阶段只做合法性检查（见 apply_plan.cpp），不参与路径搜索。 */
enum {
    QCD_PARAM_NUM_OPS = 0,
    QCD_PARAM_MAX_NDIM = 1,
    QCD_PARAM_PLANNER_ID = 2,
    QCD_PARAM_MEM_HI = 3,
    QCD_PARAM_MEM_LO = 4,
    QCD_PARAM_SEED = 5,
    QCD_PARAM_VERBOSE = 6,
    QCD_PARAM_USE_BLAS = 7,
    QCD_PARAM_DTYPE_ID = 8,
    QCD_PARAM_LAYOUT_ID = 9,
    QCD_PARAM_SIZE = 32
};

/* `set_ptrs` 槽位表（长度至少 16 个 int64；这里存的是**地址值**，不是指针
 * 类型）：0=扁平下标数组、1=每个操作数的起始下标偏移（长度 num_ops+1）、
 * 2=输出下标数组、3=symbol -> size 表、4=输出路径对缓冲、5=输出代价表
 * {opt_cost, largest_intermediate}、6/7=scratch 指针/大小（当前规划器不使用，
 * 但 scratch_size>0 时要求 scratch 非零）、8=num_symbols、9=output_ndim、
 * 10=路径容量（int32 元素数）。8..10 是规划器扩展槽，用于传递无法从数据
 * 推断的长度。 */
enum {
    QCD_SET_INPUTS_FLAT = 0,
    QCD_SET_INPUT_OFFSETS = 1,
    QCD_SET_OUTPUT = 2,
    QCD_SET_SIZES = 3,
    QCD_SET_OUT_PATH = 4,
    QCD_SET_OUT_COST = 5,
    QCD_SET_SCRATCH = 6,
    QCD_SET_SCRATCH_SIZE = 7,
    QCD_SET_NUM_SYMBOLS = 8,
    QCD_SET_OUTPUT_NDIM = 9,
    QCD_SET_PATH_CAPACITY = 10,
    QCD_SET_SIZE = 16
};

/* 规划入口：`set_ptrs` 指向 int64[16]，`params` 指向 int32[32]。成功时把
 * 线性 `(i, j)` 路径写入 set_ptrs[4]，把 `{opt_cost, largest_intermediate}`
 * 写入 set_ptrs[5]；任何失败都不触碰这两个输出缓冲（fail-closed）。 */
QCD_EINSUM_API int applyPlanQcd(long long set_ptrs, long long params);
/* 数值执行入口：`plan` 指向 version-2 计划字节流，`tensors` 指向 int64 数组
 * （每个元素是一个操作数缓冲地址），`out` 指向 int64[1]（输出缓冲地址），
 * `params` 指向 int32[32]。地址均为调用方持有的指针值；成功返回 0。 */
QCD_EINSUM_API int applyContractQcd(
    long long plan, long long tensors, long long out, long long params);
/* compiled-context 扩展（KUPL 与 CUDA 各自实现，上下文不可跨后端传递）：
 *   applyCompileQcd  解析一次计划并把不透明上下文句柄写入 *out_context；
 *   applyCompiledQcd 用已编译上下文执行一次收缩，参数形态同 applyContractQcd；
 *   applyDestroyQcd  释放上下文（空/零句柄安全返回）。 */
QCD_EINSUM_API int applyCompileQcd(
    long long plan, long long params, long long out_context);
QCD_EINSUM_API int applyCompiledQcd(
    long long context, long long tensors, long long out, long long params);
QCD_EINSUM_API void applyDestroyQcd(long long context);
/* 冻结 ABI 的会话生命周期钩子：保留以便上层统一调用；当前规划/执行实现
 * 不持有会话级全局状态，KUPL 侧为空弱定义、CUDA 侧为空强定义。 */
QCD_EINSUM_API void applyInitQcd(long long set_ptrs, long long params);
QCD_EINSUM_API void applyEndQcd(long long set_ptrs, long long params);

#ifdef __cplusplus
}
#endif

#endif
