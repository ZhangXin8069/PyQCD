/*
 * ============================================================================
 * einsum_cuda.h — CUDA 设备端内部 provider 接口（permute / hadamard / reduce /
 *                 batched gemm）与它们的描述符
 * ============================================================================
 *
 * 一、文件职责
 *   定义 `apply_contract.cu` 与 `dedicated_apply.cu` 之间共享的四个设备端
 *   provider 契约，以及三个紧凑的 POD 描述符结构（copy / hadamard / reduce）。
 *   它们不是对 Python 暴露的冻结 ABI；冻结入口见 `einsum_define.h` 与
 *   `einsum_topology.h` / `einsum_dedicated.h`。
 *
 * 二、在 CUDA 原生收缩栈中的位置
 *   - 声明：本文件（`qcd_cuda_permute` / `qcd_cuda_hadamard` /
 *     `qcd_cuda_reduce` / `qcd_cuda_batched_gemm`）。
 *   - 实现：全部位于 `src/dedicated_apply.cu`（唯一消费者与实现者同 TU，
 *     便于把 provider 与固定步表执行器一起优化；`apply_contract.cu` 只通过
 *     这些符号调用，不直接依赖 kernel）。
 *   - 可见性：四个 provider 以 `QCD_CUDA_LOCAL`（hidden visibility）定义并
 *     在本头以 **weak** 声明。规划专用构建若不含 `dedicated_apply.cu`，
 *     链接仍成功、运行时符号为 NULL；调用方必须检查函数指针并返回
 *     `QCD_STATUS_INTERNAL(3)`，不得伪造成功（见 `apply_contract.cu` 的
 *     `providers_available` / `execute_prepared` 与 `dedicated_apply.cu` 的
 *     `apply_dedicated`）。
 *   - `apply_contract.cu` 在 `execute_prepared` 中按步骤类型调用这四个
 *     provider；`dedicated_apply.cu` 在固定步表路径内部直接调用自己的
 *     pack/reduce kernel 与 cuBLAS 封装，不反过来依赖这四个包装（但语义对齐）。
 *
 * 三、数据布局 / ABI 约定
 *   - 所有 `src`/`left`/`right`/`dst` 均为**设备指针**，按 C 行主序连续；
 *     描述符中的 stride 单位均为**元素数**（不是字节），且非负。
 *   - `dtype_id` 使用 `einsum_define.h` 的 0..3：0=complex128、1=complex64、
 *     2=float64、3=float32；复数按交错实虚 [re, im] 存放，与 numpy/cupy 及
 *     `cuComplex` 布局一致。
 *   - `qcd_cuda_batched_gemm` 的语义为行主序 batched 矩阵乘：
 *     `C[b,m,n] = A[b,m,k] @ B[b,k,n]`（左、右均连续布局；实现内部通过
 *     “两侧对调 + CUBLAS_OP_T”映射到 cuBLAS 列主序，见
 *     `dedicated_apply.cu::qcd_cuda_batched_gemm`）。`m/n/k/batch` 必须非负
 *     且不超过 int 上限；`k==0` 时由实现清零输出，`m/n/batch==0` 直接成功。
 *   - 返回值为 `QCD_STATUS_*`：0 成功；1 参数/描述符非法；2 内存/显存不足；
 *     3 其它内部错误或 provider 缺失。返回非 0 时不保证输出被写入。
 *   - 所有函数接受可选 `cudaStream_t stream`；传 nullptr 表示默认流。当前
 *     实现不会在内部同步（调用方决定同步点；`apply_contract.cu` 的 trace
 *     路径除外）。
 *
 * 四、与 Python 层对应
 *   - `pyqcd/einsum/_kernel_cuda.py::try_dedicated` 通过 ctypes 调用
 *     `qcd_cuda_dedicated_apply`，其内部使用这些 provider 的等价 kernel；
 *   - `pyqcd/einsum/cuda/_program.py::TopologyBinding` 通过
 *     `qcd_cuda_topology_apply` 走 `apply_contract.cu`，最终调用本头四个
 *     provider；
 *   - `pyqcd/einsum/cuda/einsum.pyx` 的 `contract_plan` 直接调用
 *     `applyContractQcd`，不直接绑定本头的内部符号。
 *
 * 五、注意事项
 *   - `QCD_CUDA_MAX_RANK=64` 与 `QCD_CUDA_MAX_PACKED_RANK=128` 分别是
 *     hadamard/reduce 与 copy 描述符的固定数组容量；描述符按值传参，越界
 *     rank 会被 provider 校验拒绝。
 *   - `qcd_cuda_copy_spec` 支持源侧广播：`src_stride[axis]==0` 时该轴所有坐标
 *     读取同一元素；`qcd_cuda_hadamard_spec`/`qcd_cuda_reduce_spec` 同理用
 *     stride 0 表示缺失轴或 size-1 广播轴。
 *   - 本头不包含 `einsum_define.h` 的枚举名以外的 C++ 类型；保持 C ABI 兼容。
 */
#ifndef PYQCD_EINSUM_CUDA_H
#define PYQCD_EINSUM_CUDA_H

#include "einsum_define.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>

/* hadamard/reduce 描述符的最大 rank；copy/pack 描述符单独放宽到 128。
 * 两者都按值传入 provider，过大 rank 在 provider 校验中 fail closed。 */
constexpr int32_t QCD_CUDA_MAX_RANK = 64;
constexpr int32_t QCD_CUDA_MAX_PACKED_RANK = 128;

/* 一次 strided gather/pack 的几何：
 *   dst[index] = src[ Σ_axis coordinate_axis * src_stride[axis] ]（C 行主序枚举）。
 * `rank` 是输出（目标连续张量）阶数；`shape[axis]` 是各轴长度；
 * `elements` 等于 shape 乘积；`src_stride[axis]` 是源侧元素步长，0 表示
 * 广播（所有坐标读同一元素）。`rank` 不得超过 QCD_CUDA_MAX_PACKED_RANK。 */
struct qcd_cuda_copy_spec {
    int32_t rank;
    int64_t elements;
    int64_t shape[QCD_CUDA_MAX_PACKED_RANK];
    int64_t src_stride[QCD_CUDA_MAX_PACKED_RANK];
};

/* 逐元素乘（Hadamard）：dst[coords] = left[left_offset] * right[right_offset]；
 * 输出形状 `shape` 决定枚举空间，左右 stride 为 0 的轴表示广播或该侧缺失。
 * `elements` 等于 output 形状乘积；`rank <= QCD_CUDA_MAX_RANK`。 */
struct qcd_cuda_hadamard_spec {
    int32_t rank;
    int64_t elements;
    int64_t shape[QCD_CUDA_MAX_RANK];
    int64_t left_stride[QCD_CUDA_MAX_RANK];
    int64_t right_stride[QCD_CUDA_MAX_RANK];
};

/* 任意轴归约：对输出坐标枚举空间求和。
 *   - 输出侧：`output_rank`、`output_shape[]`、`output_src_stride[]`（源步长，
 *     0 表示广播）、`output_elements`；
 *   - 归约侧：`reduction_rank`、`reduction_extent[]`、`reduction_src_stride[]`、
 *     `reduction_elements`。
 * 输出坐标 + 归约坐标唯一定位源元素；`reduce_kernel` 按 output index 做
 * grid-stride，对每个输出线性遍历归约坐标（不依赖 BLAS）。 */
struct qcd_cuda_reduce_spec {
    int32_t output_rank;
    int32_t reduction_rank;
    int64_t output_elements;
    int64_t reduction_elements;
    int64_t output_shape[QCD_CUDA_MAX_RANK];
    int64_t output_src_stride[QCD_CUDA_MAX_RANK];
    int64_t reduction_extent[QCD_CUDA_MAX_RANK];
    int64_t reduction_src_stride[QCD_CUDA_MAX_RANK];
};

/* 符号可见性：QCD_CUDA_LOCAL 用于实现（仅本 .so 内部可见，不进入动态符号表）；
 * QCD_CUDA_WEAK 用于本头声明，使“缺 provider 实现”的构建仍能链接并在运行期
 * 得到空指针，由调用方显式返回内部错误。Windows 下无 visibility/weak 语义，
 * 退化为普通声明（当前生产构建为 Linux ELF）。 */
#if defined(_WIN32)
#define QCD_CUDA_LOCAL
#define QCD_CUDA_WEAK
#else
#define QCD_CUDA_LOCAL __attribute__((visibility("hidden")))
#define QCD_CUDA_WEAK __attribute__((weak, visibility("hidden")))
#endif

/* pack/gather：把 `src`（设备指针，stride 见 spec）搬运到连续 `dst`。
 * dtype 决定元素宽度（4/8/16 B）；`spec.elements==0` 合法且直接成功。 */
extern "C" QCD_CUDA_WEAK int qcd_cuda_permute(
    int dtype_id, const void* src, void* dst, qcd_cuda_copy_spec spec,
    cudaStream_t stream);

/* 逐元素乘，语义与 `qcd_cuda_hadamard_spec` 对应；复数用 cuCmul 口径。 */
extern "C" QCD_CUDA_WEAK int qcd_cuda_hadamard(
    int dtype_id, const void* left, const void* right, void* dst,
    qcd_cuda_hadamard_spec spec, cudaStream_t stream);

/* 归约（当前实现用 reduce_kernel；调用方如需更高精度汇总自行选择入口）。 */
extern "C" QCD_CUDA_WEAK int qcd_cuda_reduce(
    int dtype_id, const void* src, void* dst, qcd_cuda_reduce_spec spec,
    cudaStream_t stream);

/* 行主序 batched GEMM：C[b,m,n] = A[b,m,k] * B[b,k,n]（A/B/C 连续，元素数
 * stride 分别为 m*k / k*n / m*n）。`handle` 由调用方提供且 stream 参数设置到
 * 该 handle；本函数在 `CUBLAS_STATUS_NOT_SUPPORTED` 时尝试
 * `cublas_lt_batched_gemm` 回退（实现见 dedicated_apply.cu）。 */
extern "C" QCD_CUDA_WEAK int qcd_cuda_batched_gemm(
    int dtype_id,
    cublasHandle_t handle,
    const void* left,
    const void* right,
    void* dst,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t batch,
    cudaStream_t stream);

#endif
