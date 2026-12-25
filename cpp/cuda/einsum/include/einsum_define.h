/*
 * ============================================================================
 * einsum_define.h — PyQCD 原生 einsum 的冻结 C ABI（CUDA 侧逐字节镜像）
 * ============================================================================
 *
 * 一、文件职责与镜像约束
 *   本文件是 `cpp/kupl/einsum/include/einsum_define.h` 的**逐字节副本**，
 *   只声明冻结 ABI：状态码、规划器、dtype、`params[32]` / `set_ptrs[16]`
 *   槽位编号与七个入口。`cpp/cuda/einsum/make-nv.sh` 在编译前用 `cmp -s`
 *   检查两者一致，漂移即失败；任何 ABI 修改必须先在 KUPL 主副本完成并同步。
 *   不要为 CUDA 单独增删枚举、槽位或函数声明——扩展入口应放独立头文件。
 *
 * 二、在 CUDA 原生收缩栈中的位置
 *   - `src/apply_plan.cu`：`applyPlanQcd` 薄适配 + `applyInitQcd` /
 *     `applyEndQcd` 强定义空钩子；规划核心直接编译 KUPL 的 `plan_core.cpp`，
 *     因此与 KUPL 的路径/代价逐位相同。
 *   - `src/apply_contract.cu`：`applyContractQcd`、`applyCompileQcd`、
 *     `applyCompiledQcd`、`applyDestroyQcd`，并额外导出（本头未声明的）
 *     `applyContractMpiQcd` fail-closed 桩（返回 1）。
 *   - `src/dedicated_apply.cu`：固定步表入口与四个内部 provider
 *     （`qcd_cuda_permute/hadamard/reduce/batched_gemm`）。
 *   - 扩展入口 `qcd_cuda_topology_apply`、`qcd_cuda_dedicated_apply`、
 *     `qcd_cuda_dedicated_dtypes`、融合收缩函数声明在 `einsum_topology.h` /
 *     `einsum_dedicated.h`，不加入本冻结文件。
 *
 * 三、ABI 与数据布局约定
 *   - 所有指针以有符号 64 位整数地址传入（`long long`）；调用方保证生命周期。
 *     数值数据指针是**设备指针**（CUDA/ROCm 设备显存），CUDA 入口不做 host↔device
 *     隐式拷贝；输出缓冲区由调用方预分配。C/C++ 侧先做非零/长度/结构校验。
 *   - `params` 为 `int32_t[32]`，`set_ptrs` 为 `int64_t[16]`。规划扩展槽
 *     `set_ptrs[8..10]` 依次承载 `num_symbols` / `output_ndim` / `path_capacity`。
 *   - 张量按 C 行主序连续布局；复数按 numpy/cupy 交错实虚对 `(re, im)` 存放，
 *     与 `cuComplex` / `thrust::complex` 兼容（编译期 `static_assert` 校验）。
 *   - 状态码 0 成功、1 参数非法、2 内存/显存不足、3 内部错误；拓扑/步表入口的
 *     补充状态 4 定义在 `einsum_topology.h` / `einsum_dedicated.h`。
 *   - fail-closed：非 0 返回不保证 `out` 完整；入口内捕获全部异常，绝不跨 C
 *     ABI 传播；CUDA 入口对库缺少 provider 符号返回 3，不伪造成功。
 *
 * 四、主要入口与 Python 对应
 *   - `applyPlanQcd`：`pyqcd/einsum/cuda/einsum.pyx::applyPlanQcd`（Cython），
 *     `_native.py::_cuda_entry` 与 `_native_plan.py` 负责计划字节编解码。
 *   - `applyContractQcd`：`cuda/einsum.pyx::applyContractQcd`（`contract_plan`
 *     内部调用）以及 `cuda/_program.py::TopologyBinding`（拓扑入口）。
 *   - compiled context 三入口：`cuda/einsum.pyx` 直接绑定，供上层在固定计划
 *     上复用原生 workspace/cuBLAS 句柄；上下文只属于当前 CUDA 库。
 *   - 生命周期钩子 `applyInitQcd` / `applyEndQcd` 在 `apply_plan.cu` 中为空实现。
 *
 * 五、注意事项
 *   - 本文件不定义 `QCD_CUDA_TOPOLOGY_API` / `QCD_CUDA_DEDICATED_API` 等扩展
 *     可见性宏；它们由扩展头文件自行定义。
 *   - 由于两个后端 soname 不同（`libpyqcdeinsum_kupl.so` /
 *     `libpyqcdeinsum_cuda.so`），动态加载器无法发现 ABI 漂移，只能依赖
 *     `make-nv.sh` 的 cmp 守卫与本文件的逐字节同步。
 *   - `QCD_DTYPE_COMPLEX128_TO_COMPLEX64(4)` / `FLOAT64_TO_FLOAT32(5)` 是
 *     mixed 伪 dtype：仅改变 ABI 入口判定，底层计划/步表仍按低精度编码。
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

/* 冻结状态码（与 KUPL 主副本逐字节一致）：0=成功；1=参数非法；2=内存/显存
 * 不足；3=其它内部错误（含异常兜底与 CUDA provider 缺失符号）。扩展入口的
 * 4 见 einsum_topology.h / einsum_dedicated.h。 */
enum {
    QCD_STATUS_OK = 0,
    QCD_STATUS_INVALID = 1,
    QCD_STATUS_MEMORY = 2,
    QCD_STATUS_INTERNAL = 3
};

/* 规划器编号：CUDA 的 applyPlanQcd 直接复用 KUPL 的 plan_core.cpp，因此与
 * KUPL 相同——仅 GREEDY(0) 已实现，其余编号返回 1。 */
enum {
    QCD_PLANNER_GREEDY = 0,
    QCD_PLANNER_OPTIMAL = 1,
    QCD_PLANNER_DP = 2,
    QCD_PLANNER_BRANCH = 3
};

/* 类型编号：0=complex128、1=complex64、2=float64、3=float32；设备内存中
 * 复数按交错 [re, im] 存放，与 cuFloatComplex/cuDoubleComplex 一致。
 * 4/5 为 mixed 伪 dtype（源双精度 -> 低精度计算），只在带转换的入口解释。 */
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

/* `params` 槽位表（int32[32]）：NUM_OPS/MAX_NDIM/PLANNER_ID/MEM_HI/MEM_LO/
 * SEED/VERBOSE/USE_BLAS/DTYPE_ID/LAYOUT_ID。CUDA 数值入口只要求 `params`
 * 非空（当前实现不消费其内容），规划入口按 KUPL 口径校验。 */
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

/* `set_ptrs` 槽位表（int64[16]，值语义为地址或长度）：0=扁平下标、1=操作数
 * 起始偏移、2=输出标签、3=sizes 表、4=路径输出、5=代价输出、6/7=scratch
 * 指针/大小、8=num_symbols、9=output_ndim、10=path_capacity。8..10 是规划
 * 扩展槽，CUDA `apply_plan.cu` 与 KUPL 使用同一套解包/校验规则。 */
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

/* 规划入口（薄适配到共享 `pyqcd_einsum::plan_contract`）：成功时写路径与
 * `{opt_cost, largest_intermediate}`；失败不触碰输出，异常在边界转状态码。 */
QCD_EINSUM_API int applyPlanQcd(long long set_ptrs, long long params);
/* 执行入口：`tensors`/`out` 指向的是**设备地址**表（int64 数组），不是主机
 * 张量指针；CUDA 侧先解析/准备步骤，再调用 `dedicated_apply.cu` 的 providers。 */
QCD_EINSUM_API int applyContractQcd(
    long long plan, long long tensors, long long out, long long params);
/* compiled-context 三入口（CUDA 实现）：`applyCompileQcd` 解析并准备一次
 * 计划（不分配 device 内存，首次执行时才建立 workspace），`applyCompiledQcd`
 * 复用解析结果/workspace/cuBLAS 句柄执行，`applyDestroyQcd` 释放并销毁
 * workspace；上下文句柄是进程内堆地址，只能交给同一 CUDA 库解释。 */
QCD_EINSUM_API int applyCompileQcd(
    long long plan, long long params, long long out_context);
QCD_EINSUM_API int applyCompiledQcd(
    long long context, long long tensors, long long out, long long params);
QCD_EINSUM_API void applyDestroyQcd(long long context);
/* 会话钩子：CUDA 在 `apply_plan.cu` 给出强定义空实现（只为导出冻结符号，
 * 不分配设备内存、不创建 stream）。 */
QCD_EINSUM_API void applyInitQcd(long long set_ptrs, long long params);
QCD_EINSUM_API void applyEndQcd(long long set_ptrs, long long params);

#ifdef __cplusplus
}
#endif

#endif
