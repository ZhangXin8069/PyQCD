/*
 * ============================================================================
 * pyqcdeinsum.h — Cython 扩展（`pyqcd/einsum/cuda/einsum.pyx`）使用的平坦 C
 *                 ABI 声明桥
 * ============================================================================
 *
 * 一、文件职责与位置
 *   Cython 扩展 `pyqcd.einsum.cuda.einsum` 通过 `einsum_api.pxd` 声明
 *   `cdef extern from "pyqcdeinsum.h"`，把 Python 层拿到的 64 位地址转成
 *   `long long` 调用原生库。本头只负责把这些 C 函数声明暴露给生成的 C++ 代码，
 *   不包含实现；实现分别位于 `cpp/cuda/einsum/src/apply_plan.cu`（规划与
 *   生命周期钩子）和 `apply_contract.cu`（数值、compiled-context 入口）。
 *
 * 二、ABI 与符号约定
 *   - 与 `einsum_define.h` 相同：所有参数是 C `long long` 地址；返回值是
 *     QCD_STATUS_*（0 成功 / 1 参数非法 / 2 内存不足 / 3 内部错误）。
 *   - 本头包含 `einsum_define.h`，因此 `applyCompileQcd` / `applyCompiledQcd` /
 *     `applyDestroyQcd` 等完整冻结声明也经由该包含对 Cython 生成代码可见；
 *     本文件重复列出的四个入口必须与 `einsum_define.h` 逐字兼容，不可更改
 *     类型或签名。
 *   - `QCD_EINSUM_API` 在 Linux 上是 default visibility；CUDA 库的最终导出面
 *     还受 `build/einsum_cuda_exports.map` 版本脚本收敛（仅冻结入口 + 扩展）。
 *
 * 三、与 Python 对应
 *   - `pyqcd/einsum/cuda/einsum_api.pxd` 声明这些函数，`einsum.pyx` 包装成
 *     Python 函数 `applyPlanQcd` / `applyContractQcd` / `applyCompileQcd` /
 *     `applyCompiledQcd` / `applyDestroyQcd` / `applyInitQcd` / `applyEndQcd`；
 *     `contract_plan` 内部把 CuPy 设备指针表转为 int64 地址后调用
 *     `applyContractQcd`。
 *   - `pyqcd/einsum/_native.py::_cuda_module` 导入该 Cython 扩展；CUDA 库通过
 *     `-Wl,-rpath,$ORIGIN` 与 `libpyqcdeinsum_cuda.so` 解析。
 *
 * 四、注意事项
 *   - 本头不声明扩展入口 `qcd_cuda_topology_apply` / `qcd_cuda_dedicated_apply`
 *     等——它们由 ctypes 桥（`cuda/_program.py`、`_kernel_cuda.py`）直接按名
 *     加载，避免扩展符号变化迫使 Cython 重建；
 *   - Cython 侧 `_address()` 会把 Python 整数校验为 1..2^63-1 的非空地址，
 *     而 C 函数自身仍在入口做非空与范围校验（双保险）。
 */
#ifndef PYQCD_EINSUM_PYTHON_H
#define PYQCD_EINSUM_PYTHON_H

#include "einsum_define.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 规划入口：`set_ptrs` -> int64[16]、`params` -> int32[32]。 */
QCD_EINSUM_API int applyPlanQcd(long long set_ptrs, long long params);
/* 数值执行入口：`plan` -> version-2 字节流，`tensors` -> int64 设备地址数组，
 * `out` -> int64[1]（设备输出地址），`params` -> int32[32]。 */
QCD_EINSUM_API int applyContractQcd(
    long long plan, long long tensors, long long out, long long params);
/* 兼容生命周期钩子（`apply_plan.cu` 中为空强定义）。 */
QCD_EINSUM_API void applyInitQcd(long long set_ptrs, long long params);
QCD_EINSUM_API void applyEndQcd(long long set_ptrs, long long params);

#ifdef __cplusplus
}
#endif

#endif
