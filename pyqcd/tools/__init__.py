"""PyQCD 工具子包：后端切换、缓存 einsum、数组切片、二进制/ASCII/HDF5 I/O。

中文说明（模块级）
------------------
1. 模块定位
   ``pyqcd.tools`` 是全体子包共享的基础设施层：统一数组后端（numpy/cupy/torch）、
   复数精度切换、缓存化 einsum 收缩、多维切片工具、Levi-Civita 张量、
   格点动量枚举、原始格点二进制读取（本征矢/传播子/VdV/VVV）、HDF5 张量读写、
   L.Liu ASCII 关联函数读写以及运行环境快照。它不包含格点物理专用算符；
   物理模块通过 ``from pyqcd.tools import ...`` 或 ``get_backend()`` 使用。

2. 背景与算法/约定
   - 后端：``set_backend('numpy'|'cupy'|'torch')`` 切换全局后端模块；``'gpu'``/
     ``'cuda'`` 是 torch CUDA 别名；``'torch'`` 设备由 ``device`` 指定，
     CPU 下自动把线程数限制到 min(cpu_count, 8)（16 线程会慢 ~40%）。
   - 精度：``set_precision('complex64'|'complex128')`` 仅控制 torch 适配层
     的复数默认精度；numpy/cupy 使用原生 complex128。``get_precision()``
     在非 torch 后端恒返回 ``'complex128'``。
   - 收缩：``cached_contract(einsum_str, *tensors, optimize='auto')`` 按
     (下标串, 各张量 shape, optimizer key) 缓存 ``opt_einsum.contract_expression``；
     torch 张量直接走 ``torch.einsum``；``optimize=True`` 尝试
     auto/greedy/optimal/dp 并按 (FLOPs, 最大中间张量) 选优。
   - I/O 格式：
     * 本征矢：``(Nev, Nx³, Nc, 2)`` float64 交错实虚部 → complex128；
     * 传播子 peram：按 ``perams.{cid}.{d_source}.{t_source}`` four source
       files 拼接，``(4, Nt, Nev, 4, Nev, 2)`` → ``(Nt, Nt, 4, 4, Nev, Nev)``；
     * VdV/VVV reader：f8 交错复数，文件大小自探测 Nev 并截断 Nev1，
       byteorder 仅支持 native/little/big（真实端序未验证）；
     * 管线产物优先 HDF5（``save_tensor_h5``/``load_tensor_h5``，默认 dataset
       ``'data'``），读取层兼容旧 ``.npy/.npz``；
     * L.Liu ASCII 首行 ``nsamples T is_cx L 1``，每行 counter + 实部 [+虚部]，
       ``.gz`` 自动 gzip 压缩/解压。
   - 环境快照：``dump_env(path)`` 写 JSON（时间/主机/Python/包版本/xelatex/git
     分支与 HEAD/GPU/命令行），缺失项记为 None 或 'n/a'。

3. 主要公开 API 一览（导出映射）
   后端与精度（来自 ``_backend``）：
   - ``set_backend`` / ``get_backend`` / ``get_backend_name`` /
     ``get_torch_device`` / ``set_precision`` / ``get_precision``。
   缓存与数组工具（来自 ``_base``）：
   - ``cached_contract``：LRU/字典缓存的 einsum 收缩表达式复用；
   - ``clear_cache``：清空编译表达式缓存；
   - ``ArraySlicer``：按维索引列表读取/写入子数组（支持 keep_dims 广播）；
   - ``levi_civita_tensor(ndim=3)``：全反对称 Levi-Civita 张量；
   - ``creat_mom_list(Mom, fix_Q2, only_g0)``：枚举百万动量三元组/壳层。
   环境（来自 ``_env``）：
   - ``dump_env(path, root=None, extra_packages=...)``：写运行环境 JSON 快照。
   I/O（来自 ``_io``）：
   - ``readin_eigvecs`` / ``readin_eigvecs_gpu`` / ``readin_eigvecs_tensor``；
   - ``readin_peram`` / ``readin_peram_time_slice``；
   - ``readin_vdv_all`` / ``readin_vvv_all`` / ``readin_vvv``；
   - ``safe_save``（.npy 多级回退保存）、``check_dir_path``（建目录）；
   - ``save_tensor_h5`` / ``load_tensor_h5``（HDF5 规范读写）；
   - ``write_data_ascii`` / ``read_data_ascii``（L.Liu ASCII 格式）。

4. 数据流 / 上下游
   上游：原始格点数据文件与外部 env 探测；被 ``pyqcd.pipeline``、
   ``pyqcd.contraction``、``pyqcd.vertex``、``pyqcd.operator``、``pyqcd.renorm``、
   ``pyqcd.analysis`` 以及测试/回归脚本调用。下游：所有物理子包的数组创建、
   读取与保存最终落入本层；管线产物写 ``<run_dir>/data/conf{cid}/*.h5``，
   环境快照写 ``<run_dir>/env.json``。后端全局状态只在本包维护，物理模块不直接
   import cupy 做计算（仅 try/except 探测）。

5. 最小使用示例
   ::

       import numpy as np
       from pyqcd.tools import (
           set_backend, get_backend, cached_contract,
           save_tensor_h5, load_tensor_h5,
       )
       set_backend('numpy')
       a = get_backend().ones((2, 3))
       b = get_backend().ones((3, 4))
       c = cached_contract('ij,jk->ik', a, b)
       save_tensor_h5(c, 'out/result.h5')
       print(load_tensor_h5('out/result.h5').shape)

6. 注意事项与边界
   - ``set_backend`` 修改进程级全局状态，多线程/并行场景需谨慎；MPI 任务级
     并行调度已整体移除，本包仅做本机资源快照（见 ``pyqcd.parallel``）。
   - ``load_tensor_h5(..., backend='torch', device=...)`` 会返回 torch.Tensor；
     其他类型默认返回 numpy 数组，不自动回到全局 backend。
   - 旧 ``.npy/.npz`` 产物仍可被 ``pyqcd.pipeline._steps._load_any`` 回退读取，
     但新产物应统一用 HDF5。
   - ``from argparse import Namespace`` 与末尾 ``Namespace.__module__`` 赋值
     为历史 argparse 命名空间导出兼容约定，勿删除；导入本包会立即导入
     ``_backend``/``_base``/``_io`` 等模块（含 numpy/h5py），但不会启动 GPU。
"""
from argparse import Namespace
"""工具层：GPU/CPU 后端切换（numpy/cupy/torch）、缓存 einsum、数组切片、I/O 读取。"""
# 后端与精度切换
from ._backend import (
    set_backend, get_backend, get_backend_name, get_torch_device,
    set_precision, get_precision,
)
# 运行环境快照
from ._env import dump_env
# 缓存 einsum、数组切片、Levi-Civita 与动量枚举
from ._base import cached_contract, clear_cache, ArraySlicer, levi_civita_tensor, creat_mom_list
# 原始二进制读取、HDF5/ASCII 读写
from ._io import (
    readin_eigvecs, readin_eigvecs_gpu, readin_eigvecs_tensor,
    readin_peram, readin_peram_time_slice,
    readin_vdv_all, readin_vvv_all, readin_vvv,
    safe_save, check_dir_path,
    save_tensor_h5, load_tensor_h5,
    write_data_ascii, read_data_ascii,
)

__all__ = [
    "dump_env",
    "set_backend", "get_backend", "get_backend_name", "get_torch_device",
    "set_precision", "get_precision",
    "cached_contract", "clear_cache", "ArraySlicer", "levi_civita_tensor", "creat_mom_list",
    "readin_eigvecs", "readin_eigvecs_gpu", "readin_eigvecs_tensor",
    "readin_peram", "readin_peram_time_slice",
    "readin_vdv_all", "readin_vvv_all", "readin_vvv",
    "safe_save", "check_dir_path",
    "save_tensor_h5", "load_tensor_h5",
    "write_data_ascii", "read_data_ascii",
]

# 兼容历史对象归属标识：让 argparse.Namespace 的 module 名指向本包（不影响行为）
Namespace.__module__ = "pyqcd.tools"
