"""
Binary Data I/O Readers
=======================

Functions for reading lattice QCD binary data files:
- ``readin_eigvecs``: Read Laplacian eigenvectors (binary float64 format)
- ``readin_peram``: Read perambulator (propagator) data (binary float64 format)
- ``safe_save``: Save numpy arrays with fallback paths
- ``save_tensor_h5`` / ``load_tensor_h5``: h5py-based tensor persistence
  (the canonical read/write tool; accepts numpy, cupy and torch arrays)

Adapted from lqcddb io/write_date.py.

Binary Format Conventions
-------------------------
- Existing readers retain their format-specific byte-order conventions;
  VdV/VVV readers default to native byte order and accept an explicit order
- Complex numbers are stored as interleaved [real, imag] pairs
- Eigenvector file: (Nev, Nx³, Nc, 2) float64 → (Nev, Nx³, Nc) complex128
- Perambulator file: per time source, 4 Dirac source index files,
  concatenated then reshaped as (4, Nt, Nev, 4, Nev, 2) → (Nt, 4, 4, Nev, Nev)

中文说明（模块级）
------------------
1. 模块定位
   ``pyqcd.tools._io`` 是 PyQCD 的统一 I/O 层：
   - 原始格点二进制读取：蒸馏本征矢（eigvecs）、传播子（perams）、
     预计算顶点积（VdV/VVV），以及对应的 GPU/张量版本；
   - 规范产物持久化：h5py 的 ``save_tensor_h5/load_tensor_h5``（唯一规范
     读写工具，支持 numpy/cupy/torch）；
   - 旧产物保存：``safe_save``（.npy 多级回退）、``check_dir_path``（建目录）；
   - L.Liu ASCII 关联函数格式读写：``write_data_ascii/read_data_ascii``；
   - perambulator 截断辅助 ``peram_truncated``。
   本模块只做数据搬运/格式解析/校验，不做物理计算，不依赖 GPU 后端状态
   （除 ``readin_eigvecs_gpu`` 根据后端名选择返回类型）。

2. 背景与算法/约定
   - 字节序：本征矢/传播子硬编码 native ``'f8'``（float64，小端平台即
     little）；VdV/VVV reader 通过 ``byteorder`` 参数接受
     ``native``/``little``/``big``，默认 native（真实文件端序尚未验证）。
   - 复数存储：交错 ``[real, imag]`` f8 对；读取时用
     ``arr[...,0] + arr[...,1]*1j`` 转 complex128。
   - 本征矢：``(Nev, Nx³, Nc, 2)`` float64，Nev 由文件大小自动
     ``size/(Nx³*Nc*2)`` 推断（Nc 固定 3）。
   - 传播子：按源时间片逐组读取
     ``perams.{conf_id}.{d_source}.{t_source}``（d_source=0..3），拼成
     ``(4, Nt, Nev, 4, Nev, 2)`` 后 transpose(1,3,0,4,2,5) 得
     ``(t_sink, d_sink, d_source, ev_sink, ev_source, complex)``，
     再 ``complex = real + i*imag``，截断到 Nev1；原始单文件大小用于反推
     ``Nev = int(sqrt(size/(8*Nt)))``。``readin_peram`` 返回全时间维
     ``(Nt_src, Nt_sink, 4, 4, Nev1, Nev1)``；``readin_peram_time_slice``
     仅读一个 t_source，返回 ``(Nt_sink, 4, 4, Nev1, Nev1)``。
   - 预计算顶点积（huangcl 98_tools 兼容）：
     * VdV 文件 ``VdaggerV.Px%dPy%dPz%d.conf%s``：f8 交错复数，
       memmap 形状 ``(Nt, Nev, Nev, 2)``（按文件大小验证整除与精确平方根
       推断 Nev），截断返回 ``(Nt, nev1, nev1)`` complex128；
     * VVV 逐时间片文件 ``VVV.t%03i.Px%iPy%iPz%i.conf%s``：每片
       ``(Nev, Nev, Nev, 2)``，每片独立验证大小并推断 Nev；返回
       ``(Nt, nev1, nev1, nev1)`` complex128；
     * VVV 整块文件 ``VVV.Px%iPy%iPz%i.conf%s``：``(Nt, Nev, Nev, Nev, 2)``；
       三者都严格校验 ``nev1 <= Nev``、文件大小 16 字节对齐（f8 复数对）
       与精确整数根，失败抛 ``ValueError``；读取用 memmap 前缀切片，只
       复制所需 ``nev1`` 子块，避免整文件加载。
   - HDF5 规范：``save_tensor_h5`` 每次调用独立 ``open(w)``，dataset 名
     默认 ``'data'``，文件扩展名自动补 ``.h5``，父目录自动创建；torch/cupy
     数组经 ``_to_numpy``（detach/cpu/numpy 或 .get()）转储；dtype 原样存
     （torch 复数 dtype 映射到 numpy 同名复数）。``load_tensor_h5`` 默认
     返回 numpy 数组，``backend='torch', device=...`` 时返回 torch.Tensor。
   - ``safe_save``：目标路径强制 ``.npy``；先试主目录，再依次试
     ``fallback_dirs``，最后自动落到 ``cwd/data/fallback_YYYYMMDD_HHMMSS``；
     任何 OSError 记打印但不立即抛出，直到所有位置耗尽才抛 OSError；
     cupy 数组先 ``.get()``。
   - ASCII L.Liu 格式：首行 ``"nsamples T is_cx L 1"``；数据行第一列为
     ``counter = 行号 % T``，复杂型随后两列（实部、虚部），实型一列；
     写出使用 ``"%.32e"`` 高精度，文件名以 ``.gz`` 结尾自动 gzip 压缩/解压。
     读取端会校验行数 = nsamples*T、counter 与期望序列逐行一致，失败抛
     ``ValueError``。

3. 主要公开 API 一览
   - ``readin_eigvecs(file_path, Nx)``：读本征矢为 complex128 numpy。
   - ``readin_eigvecs_gpu(file_path, Nx, Nev_use=None)``：按后端返回 cupy/
     torch/numpy 本征矢（需安装对应后端）。
   - ``readin_eigvecs_tensor(file_path, Nx, Nev_use=None, backend='numpy',
     device=None)``：显式指定返回后端。
   - ``readin_peram(peram_dir, conf_id, Nt, Nev1=None)``：全源时间 peram。
   - ``readin_peram_time_slice(peram_dir, conf_id, t_source, Nt, Nev1=None)``：
     单源时间片 peram。
   - ``readin_vdv_all(vdv_dir, nev, nev1, Nt, conf_id, Px=0, Py=0, Pz=0,
     byteorder='native')``：读 VdV。
   - ``readin_vvv_all(vvv_dir, nev1, Nt, conf_id, Px=0, Py=0, Pz=0,
     byteorder='native')``：读逐片 VVV。
   - ``readin_vvv(vvv_dir, nev, nev1, Nt, conf_id, Px=0, Py=0, Pz=0,
     byteorder='native')``：读整块 VVV。
   - ``safe_save(file, arr, allow_pickle=True, fix_imports=True,
     fallback_dirs=None)``：.npy 回退保存，返回实际路径。
   - ``check_dir_path(save_path)``：创建目录（存在则静默）。
   - ``save_tensor_h5(arr, file_path, dataset='data', verbose=False)``：
     HDF5 写。
   - ``load_tensor_h5(file_path, dataset='data', backend='numpy',
     device=None, verbose=False)``：HDF5 读。
   - ``write_data_ascii(data, T, L, filename, is_complex=True, verbose=False)``/
     ``read_data_ascii(filename)``：L.Liu ASCII 格式读写。
   - ``peram_truncated(peram)``：截取前 2 个 d_source/t 来源维。

4. 数据流 / 上下游
   上游：外部原始格点文件（eigvecs/perams/gauge 配套）与管线内部 HDF5 产物；
   下游：``pyqcd.vertex``（VdV/VVV 构造）、``pyqcd.contraction``（peram 读取）、
   ``pyqcd.pipeline._steps``（全部读写与缓存校验）、``pyqcd.renorm``/``analysis``
   与测试回归。HDF5 为当前规范产物格式；读取层（如 ``_steps._load_any``）
   优先 .h5 后回退 .npy/.npz。所有写入函数默认接受 str/PathLike。

5. 最小使用示例
   ::

       import numpy as np
       from pyqcd.tools import save_tensor_h5, load_tensor_h5
       a = np.arange(6).reshape(2, 3).astype(np.complex128)
       save_tensor_h5(a, '/tmp/demo/arr')       # -> /tmp/demo/arr.h5, dataset 'data'
       b = load_tensor_h5('/tmp/demo/arr.h5')   # numpy ndarray
       assert np.array_equal(a, b)

       # 原始本征矢（需要真实 .lime 同源数据）
       # ev = readin_eigvecs('/path/eigvecs_t000_6250', Nx=24)

       # L.Liu ASCII
       # write_data_ascii(arr, T=72, L=24, filename='corr.dat.gz')
       # data, meta = read_data_ascii('corr.dat.gz')

6. 注意事项与边界
   - 原始 reader 的 grid 假设：本征矢/传播子假设空间各向同性 Nx³（Nc=3
     硬编码），Nt 与 Nx 必须与文件实际尺寸匹配，否则会静默错位或抛出
     reshape/ValueError。
   - ``readin_eigvecs_gpu`` 对 torch 后端转发 ``readin_eigvecs_tensor``，
     对 cupy 后端要求已安装 cupy 并 ``cp.asarray``，对 numpy 后端回退
     ``readin_eigvecs``；当 ``Nev_use`` 大于文件 Nev 时 numpy 分支直接切片
     返回全部（不报错），cupy 分支同理（判断 ``Nev_use < Nev_full``）；
     ``readin_eigvecs_tensor`` 同样仅在更小时截断。
   - ``readin_peram``/``readin_peram_time_slice`` 默认 Nev1=None 时用全
     Nev_full；若显式 Nev1 小于 Nev_full 只截断 eigenvector 两个轴；不会
     校验 d_source 文件数/重复，缺少某文件直接 FileNotFoundError。
   - VdV/VVV byteorder 默认 native；不同端序文件需显式指定 little/big。
     文件大小不是 8/16 对齐、或复数个数不满足 Nt/精确整数次幂时明确抛
     ``ValueError``（含路径与原因）；``nev1 > nev`` 也抛 ValueError。
   - ``save_tensor_h5``/``load_tensor_h5`` 不会把数组转回 torch GPU；
     ``load_tensor_h5(backend='torch', device=None)`` 返回 CPU torch tensor。
     h5py 不支持 torch dtype 直接存储，故先转 numpy。
   - ``safe_save`` 的回退顺序与打印消息是历史行为；自动回退目录会创建
     ``data/fallback_*``，可能引入意外目录，生产应确保主路径可写/传
     fallback_dirs。
   - ASCII reader 会拒绝 counter 不一致/行数不符；返回的 ``data`` 形状为
     ``(nsamples, T, k)``，复数仍是两列（未合并为 complex dtype），meta
     中 ``is_complex=True`` 仅作标志；写出端复数/实数分别 2/1 数据列。
   - 未验证真实 VdV/VVV 文件端序（docstring 明确）；兼容性优先，改动
     解析布局前须用真实数据核对。
"""

import gzip

import numpy as np
import os
from typing import Optional

import h5py


def readin_eigvecs(file_path: str, Nx: int):
    """Read distillation Laplacian eigenvectors from binary file.

    File format: float64, shape (Nev, Nx³, 3, 2)
    where the last dimension stores [real, imag] pairs.

    Parameters
    ----------
    file_path : str
        Path to the eigenvector binary file, e.g.
        ``/path/to/eigvecs_t000_6250``.
    Nx : int
        Spatial lattice size (assumed isotropic: Nx = Ny = Nz).

    Returns
    -------
    ndarray, shape (Nev, Nx*Nx*Nx, 3), dtype complex128
        Eigenvectors reshaped into (eigenvector_index, spatial_site, color).
        ``Nev`` is auto-detected from the file size.

    中文补充
    --------
    目的：读取蒸馏用拉普拉斯本征矢单时间片二进制文件，返回
    ``(Nev, Nx³, Nc=3)`` 的 complex128 数组（第 1 轴是格点展开后的空间
    site，第 2 轴是颜色分量 0..2），供 ``compute_vertices_for_config`` 等
    顶点计算使用。

    算法（与源码一致）：
    1. ``np.fromfile(file, dtype='f8')`` 读全部 float64（native 小端则等价
       '<f8'）交错 [real, imag] 数据；
    2. ``Nev = int(eigvecs_size / (Nx*Nx*Nx*3*2))`` 由文件总元素数反推
       本征矢个数（向下取整，Nc 固定 3）；
    3. reshape 为 ``(Nev, Nx³, 3, 2)``；
    4. 组合复数 ``arr[...,0] + arr[...,1]*1j``，返回 complex128。

    异常：
    - ``FileNotFoundError``/``OSError``：文件打不开；
    - ``ZeroDivisionError``：``Nx=0`` 时分母为 0；
    - ``ValueError``：``Nx`` 非法或文件元素总数不能整除 ``Nx*Nx*Nx*3*2``；
      此时 ``int(...)`` 截断得到较小 Nev，随后 reshape 因元素总数不匹配
      抛 ``ValueError``。

    Notes：
    - 不检查文件大小与 Nev 预期范围；``Nx`` 必须与实际空间格点一致，否则
      reshape 会错位或抛 ValueError；
    - 数据布局假设格点各向同性 Nx³，第 3 轴固定 Nc=3（SU(3) color）；
    - 返回的是 numpy complex128（内存数组），非 GPU 数组；GPU 版本见
      ``readin_eigvecs_gpu``/``readin_eigvecs_tensor``；
    - 端序固定 native；非本机端序文件需自行转换。
    """
    with open(file_path, 'rb') as f:
        eigvecs = np.fromfile(f, dtype='f8')

    # Auto-detect Nev from file size（Nc 固定 3，每复数含实/虚 2 个 float64）
    eigvecs_size = eigvecs.size
    Nev = int(eigvecs_size / (Nx * Nx * Nx * 3 * 2))

    # Reshape: (Nev, Nx³, 3, 2) → complex → (Nev, Nx³, 3)
    # 最后一轴 0/1 分别为实部/虚部，组合为 complex128。
    eigvecs = eigvecs.reshape(Nev, Nx * Nx * Nx, 3, 2)
    eigvecs = eigvecs[..., 0] + eigvecs[..., 1] * 1j

    return eigvecs


def readin_eigvecs_gpu(file_path: str, Nx: int, Nev_use: int = None):
    """Read eigenvectors directly to GPU memory.

    Returns the array in the active backend: cupy when the backend is
    'cupy', a torch tensor (on CUDA when available) when the backend is
    'torch', else a numpy array.
    Requires cupy to be installed and the backend to be set to 'cupy'.

    Parameters
    ----------
    file_path : str
        Path to eigenvector binary file.
    Nx : int
        Spatial lattice size.
    Nev_use : int, optional
        Number of eigenvectors to keep (truncate to first ``Nev_use``).
        If None, use all eigenvectors in the file.

    Returns
    -------
    ndarray, shape (Nev_use, Nx*Nx*Nx, 3), dtype complex128
        Eigenvectors on GPU.

    中文补充
    --------
    目的：按当前 ``get_backend_name()`` 选择目标设备读取本征矢，避免在 GPU
    管线里先读 numpy 再显式迁移的样板代码：
    - ``'torch'``：委托 ``readin_eigvecs_tensor(..., backend='torch',
      device=get_torch_device())``，返回 torch.Tensor（设备由全局 torch
      设备配置决定，None 表示 CPU）；
    - ``'cupy'``：本地读 f8、按公式反推 Nev_full 并组复数，当 ``Nev_use``
      严格小于 Nev_full 时截断前 Nev_use 个，再 ``cupy.asarray`` 搬到 GPU；
    - 其他（通常 ``'numpy'``）：回退 ``readin_eigvecs(file, Nx)``，若
      ``Nev_use is not None`` 则切片 ``[:Nev_use]``。

    参数补充：``Nev_use`` 为 None 返回全部；注意 numpy 分支若 Nev_use 大于
    实际 Nev 会返回全部（切片不报错），cupy 分支只在小于时截断；torch 分支
    的语义在 ``readin_eigvecs_tensor`` 中同样只在小的时候截断。

    异常：
    - 与 ``readin_eigvecs`` 相同（文件/reshape）；
    - cupy 分支 import cupy 失败抛 ImportError（即使后端名被设为 cupy 而
      环境无 cupy）；
    - torch 分支委托函数的 torch 导入/设备迁移异常。

    Notes：
    - 函数名带 gpu 但实际支持 numpy 回退，不保证返回 GPU 数组；
    - 不在本函数内做 ``set_precision``；读取结果始终 complex128（cupy/torch
      默认复数分别为 complex128；torch complex128 转设备后 dtype 保持）；
    - cupy 分支自己重新解析文件（未复用 readin_eigvecs），逻辑与 numpy
      分支一致。
    """
    from ._backend import get_backend_name, get_torch_device

    backend_name = get_backend_name()
    if backend_name == 'torch':
        # torch 后端：按全局 torch 设备读取（可能是 CPU 或 CUDA）。
        return readin_eigvecs_tensor(
            file_path, Nx, Nev_use, backend='torch',
            device=get_torch_device())
    if backend_name == 'cupy':
        import cupy as cp

        # cupy 分支：先读主机 f8 数组并组复数，再一次性上传 GPU。
        with open(file_path, 'rb') as f:
            eigvecs = np.fromfile(f, dtype='f8')

        Nev_full = int(eigvecs.size / (Nx * Nx * Nx * 3 * 2))
        eigvecs = eigvecs.reshape(Nev_full, Nx * Nx * Nx, 3, 2)
        eigvecs = eigvecs[..., 0] + eigvecs[..., 1] * 1j

        if Nev_use is not None and Nev_use < Nev_full:
            eigvecs = eigvecs[:Nev_use]

        return cp.asarray(eigvecs)

    # numpy/未知后端回退：返回 numpy 数组，按需截断前 Nev_use 模。
    return readin_eigvecs(file_path, Nx)[:Nev_use] if Nev_use is not None \
        else readin_eigvecs(file_path, Nx)


def readin_peram(peram_dir: str, conf_id: str, Nt: int,
                 Nev1: Optional[int] = None):
    """Read distillation perambulator from binary files.

    Reads all 4 Dirac source index files per time source and assembles
    the full perambulator array.

    File naming convention:
        ``perams.{conf_id}.{d_source}.{t_source}``

    Parameters
    ----------
    peram_dir : str
        Directory containing perambulator binary files.
    conf_id : str
        Configuration ID (e.g., ``'6250'``).
    Nt : int
        Number of time slices.
    Nev1 : int, optional
        Truncate eigenvector indices to first ``Nev1``. If None, use all.

    Returns
    -------
    ndarray, shape (Nt, Nt, 4, 4, Nev1, Nev1), dtype complex128
        Full perambulator array. Axes:
        - axis 0: t_source (source time)
        - axis 1: t_sink (sink time)
        - axis 2: d_sink (Dirac sink index, 0..3)
        - axis 3: d_source (Dirac source index, 0..3)
        - axis 4: ev_sink (eigenvector sink index)
        - axis 5: ev_source (eigenvector source index)

    中文补充
    --------
    目的：读取整组态的蒸馏传播子（轻夸克 perambulator）并组装为 6 维数组，
    供三点/四点关联函数（如 ``compute_3pt_for_config``）按
    ``(t_source, t_sink, d_sink, d_source, ev_sink, ev_source)`` 取用。

    算法步骤（与源码一致）：
    1. 先读 ``perams.{conf_id}.0.0`` 获取单文件 float64 元素数，用
       ``Nev_full = int(sqrt(size/(8*Nt)))`` 反推本征矢数（单 d_source 文件
       含 ``Nt*Nev*4*Nev*2 = 8*Nt*Nev²`` 个 float64）；
    2. ``Nev1`` 缺省取 ``Nev_full``；分配 complex128 零数组
       ``(Nt, Nt, 4, 4, Nev1, Nev1)``；
    3. 对每个 ``t_source``：读 d_source=0 文件，再依次读 d_source=1..3
       并用 ``np.append`` 拼接（每时间片共 4 个文件）；
    4. reshape 为 ``(d_source=4, t_sink=Nt, ev_source=Nev_full,
       d_sink=4, ev_sink=Nev_full, complex=2)``；
    5. transpose(1,3,0,4,2,5) 得
       ``(t_sink, d_sink, d_source, ev_sink, ev_source, complex)``；
    6. 实虚组合 ``peram[...,0] + peram[...,1]*1j``；
    7. 截断 eigenvector 两轴到 ``[:Nev1]`` 并写入结果第 t_source 槽。

    异常：
    - ``FileNotFoundError``：任一 perams 文件缺失；
    - ``ValueError``：文件元素数与 ``Nt/Nev_full`` 不匹配导致 reshape 失败；
    - ``MemoryError``：全量数组大小为 ``Nt²×4×4×Nev1²×16`` 字节（例如
      Nt=72、Nev1=100 时约 12.4 GiB），因此生产必须按需截断 Nev1 或改用
      ``readin_peram_time_slice`` 逐时间源读取；源码默认 Nev1=None 时取
      Nev_full，可能远超单机/单卡内存）。

    Notes：
    - 每时间片循环内用 ``np.append`` 循环 3 次会反复拷贝数组（效率一般），
      与参考实现保持一致，逻辑正确；
    - 端序固定 native f8；``np.zeros(dtype=complex)`` 在 numpy 下即
      complex128；
    - 同一时间源 4 个 d_source 文件按 0..3 顺序拼接，顺序不可交换；
    - 返回 CPU numpy 数组，不自动转 GPU；批量读取时注意内存峰值。
    """
    # First, determine Nev from the first file（用 d_source=0 单文件大小反推）
    test_file = f"{peram_dir}/perams.{conf_id}.0.0"
    with open(test_file, 'rb') as f:
        test_data = np.fromfile(f, dtype='f8')

    # Single d_source file: Nt * Nev * 4 * Nev * 2 = 8 * Nt * Nev²
    Nev_full = int(np.sqrt(test_data.size / (8 * Nt)))

    if Nev1 is None:
        Nev1 = Nev_full

    # Allocate output array: (t_source, t_sink, d_sink, d_source, ev_sink, ev_source)
    peram_cpu_all = np.zeros((Nt, Nt, 4, 4, Nev1, Nev1), dtype=complex)

    for t_source in range(Nt):
        # Read d_source=0（第 1 个 Dirac 源文件）
        with open(f"{peram_dir}/perams.{conf_id}.0.{t_source}", 'rb') as f:
            peram = np.fromfile(f, dtype='f8')

        # Read and append d_source=1,2,3（按 0..3 顺序拼接成完整 peram）
        for d_source in range(1, 4):
            with open(f"{peram_dir}/perams.{conf_id}.{d_source}.{t_source}", 'rb') as f:
                temp = np.fromfile(f, dtype='f8')
                peram = np.append(peram, temp)

        # Reshape: (d_source=4, t_sink=Nt, ev_source=Nev, d_sink=4, ev_sink=Nev, complex=2)
        peram = peram.reshape(4, Nt, Nev_full, 4, Nev_full, 2)

        # Transpose: (t_sink, d_sink, d_source, ev_sink, ev_source, complex)
        peram = peram.transpose(1, 3, 0, 4, 2, 5)

        # Convert to complex（交错实/虚对合成 complex128）
        peram = peram[..., 0] + peram[..., 1] * 1j

        # Truncate to Nev1 and store（只保留前 Nev1 个本征模）
        peram_cpu_all[t_source] = peram[:, :, :, :Nev1, :Nev1]

    return peram_cpu_all


def readin_peram_time_slice(peram_dir: str, conf_id: str, t_source: int,
                             Nt: int, Nev1: Optional[int] = None):
    """Read perambulator for a single time source slice.

    More memory-efficient than ``readin_peram`` when only one time source
    is needed at a time (avoids allocating the full Nt×Nt array).

    Parameters
    ----------
    peram_dir : str
        Directory containing perambulator files.
    conf_id : str
        Configuration ID.
    t_source : int
        Source time slice to read.
    Nt : int
        Total number of time slices (used to auto-detect Nev).
    Nev1 : int, optional
        Truncate to this many eigenvectors.

    Returns
    -------
    ndarray, shape (Nt, 4, 4, Nev1, Nev1), dtype complex128
        Perambulator for the given time source.
        Axes: (t_sink, d_sink, d_source, ev_sink, ev_source).

    中文补充
    --------
    目的：仅读取指定源时间片 ``t_source`` 的传播子（4 个 Dirac 源文件），
    避免 ``readin_peram`` 一次性分配全部 ``Nt`` 个源时间片带来的巨量内存；
    供 3pt/4pt 计算按需缓存时间片（见 ``_steps._load_peram_set``）。

    算法步骤：
    1. 读 ``perams.{conf_id}.0.{t_source}`` 获取元素数，
       ``Nev_full=int(sqrt(size/(8*Nt)))`` 反推 Nev（注意此处同样用总 Nt 而非
       仅单时间片长度，沿用参考公式）；
    2. ``Nev1`` 缺省为 ``Nev_full``；
    3. 读 d_source=0 后循环读 1..3 拼接；
    4. reshape ``(4, Nt, Nev_full, 4, Nev_full, 2)`` →
       transpose(1,3,0,4,2,5) → 合成复数 → 截断 ``[:Nev1]`` 两轴；
    5. 返回 ``(Nt, 4, 4, Nev1, Nev1)`` 复数数组。

    异常：
    - ``FileNotFoundError``：任一 ``perams.{conf_id}.{d}.{t_source}`` 缺失；
    - ``ValueError``：填充元素数不能按 ``Nev_full`` reshape；
    - ``IndexError``/负数 t_source 越界由文件命名导致 FileNotFoundError。

    Notes：
    - 与全量版不同不预分配 zero 数组，只返回单时间片，省内存；
    - ``Nev_full`` 反推用 ``8*Nt`` 假设每个 d_source 文件包含全部 Nt 个
      t_sink（与文件布局一致）；
    - 返回 numpy complex128（CPU）。
    """
    # Auto-detect Nev（同样从 d_source=0 文件元素数反推，公式使用总 Nt）
    test_file = f"{peram_dir}/perams.{conf_id}.0.{t_source}"
    with open(test_file, 'rb') as f:
        test_data = np.fromfile(f, dtype='f8')
    Nev_full = int(np.sqrt(test_data.size / (8 * Nt)))

    if Nev1 is None:
        Nev1 = Nev_full

    # Read all 4 d_source files（按 d_source=0..3 顺序拼接）
    with open(test_file, 'rb') as f:
        peram = np.fromfile(f, dtype='f8')
    for d_source in range(1, 4):
        with open(f"{peram_dir}/perams.{conf_id}.{d_source}.{t_source}", 'rb') as f:
            temp = np.fromfile(f, dtype='f8')
            peram = np.append(peram, temp)

    # Reshape and transpose
    peram = peram.reshape(4, Nt, Nev_full, 4, Nev_full, 2)
    peram = peram.transpose(1, 3, 0, 4, 2, 5)  # (t_sink, d_sink, d_source, ev_sink, ev_source, complex)
    peram = peram[..., 0] + peram[..., 1] * 1j

    return peram[:, :, :, :Nev1, :Nev1]


def safe_save(file: str, arr, allow_pickle: bool = True,
              fix_imports: bool = True, fallback_dirs: list = None):
    """Save array as .npy file with automatic fallback on failure.

    Tries the primary path first; on OSError falls back to
    ``fallback_dirs`` (if provided), then to a timestamped subdirectory
    of the current working directory.

    Handles cupy arrays by calling ``.get()`` before saving.

    Parameters
    ----------
    file : str
        Target file path. ``.npy`` extension is auto-appended if missing.
    arr : ndarray
        Array to save (numpy or cupy).
    allow_pickle : bool
        Passed to ``numpy.save``.
    fix_imports : bool
        Passed to ``numpy.save``.
    fallback_dirs : list of str, optional
        Additional directories to try before auto-fallback.

    Returns
    -------
    str
        The actual path where the file was saved.

    Raises
    ------
    OSError
        If all save locations fail.

    中文补充
    --------
    目的：将数组保存为 ``.npy``，并在主路径写入失败（OSError）时按
    用户 fallback_dirs → 当前工作目录 ``data/fallback_%Y%m%d_%H%M%S``
    自动降级，避免长跑因临时目录只读/满盘丢结果。

    参数补充：
    - ``file``：目标路径；不以 ``.npy`` 结尾会自动追加；
    - ``arr``：numpy/cupy 数组，或任何提供可调用 ``.get()`` 的后端数组
      （本库 torch 适配层 Tensor 亦实现 ``get()``，语义同 cupy 转 CPU numpy）；
    - ``allow_pickle``/``fix_imports``：原样透传 ``np.save``；
    - ``fallback_dirs``：可选目录列表，按顺序尝试；每级都只使用目标
      ``basename`` 写入对应目录（目录不存在会 ``makedirs(exist_ok=True)``）。

    返回
    ----
    str
        实际写入的 ``.npy`` 完整路径（可能是主路径、某 fallback_dir 或
        自动 cwd/data/fallback_* 路径）。

    异常
    ----
    - 各级 ``_try_save`` 仅捕获 ``OSError``，打印失败消息并返回 None；若
      全部位置耗尽，最终抛 ``OSError``（消息仅含 basename）；
    - 非 OSError 异常（如 `np.save` 因序列化/allow_pickle=False 抛 TypeError
      或 MemoryError）不会被捕获，直接向上传播；
    - 若 ``arr.get()`` 自身抛异常也向上传播。

    关键步骤：
    1. 规范化为 ``file`` 字符串并补 ``.npy``，提取 basename；
    2. 内层 ``_try_save(dir_path)``：try 建目录 → cupy ``.get()`` →
       ``np.save(candidate, ...)``，成功返回 candidate，OSError 打印并 None；
    3. 依次尝试主目录（空 dirname 用 ``'.'``）、每个 fallback_dir、自动目录
       ``cwd/data/fallback_<stamp>``；成功即返回并打印回退提示；
    4. 全部失败抛 ``OSError``。

    Notes：
    - 本函数只写 .npy（旧产物格式）；当前管线规范产物应使用
      ``save_tensor_h5``；读取兼容由 ``_steps._load_any`` 处理；
    - 自动回退目录创建在进程 cwd 下（不是包目录/运行目录），可能造成意外
      文件树，生产调用应确保主路径可写或显式提供 fallback_dirs；
    - 回退只换目录不换文件名，同名文件会被覆盖；
    - 返回路径可能是相对路径字符串（如果传入相对目录），调用方需自行 abspath。
    """
    file = str(file)
    if not file.endswith('.npy'):
        file = file + '.npy'

    basename = os.path.basename(file)

    def _try_save(dir_path):
        """尝试把数组写入 dir_path/basename，成功返回路径否则 None。"""
        candidate = os.path.join(dir_path, basename)
        try:
            os.makedirs(dir_path, exist_ok=True)
            _arr = arr
            # cupy/torch 等有 .get() 语义的数组先转 numpy CPU（兼容旧习惯）
            if hasattr(_arr, 'get') and callable(_arr.get):
                _arr = _arr.get()
            np.save(candidate, _arr, allow_pickle=allow_pickle,
                    fix_imports=fix_imports)
            return candidate
        except OSError as e:
            print(f"safe_save: failed to save to '{candidate}': {e}")
            return None

    # 1. Try primary path（主目录，dirname 为空时写当前目录）
    primary_dir = os.path.dirname(file) or '.'
    result = _try_save(primary_dir)
    if result is not None:
        return result

    # 2. Try user-provided fallback dirs（按调用方给定顺序逐个尝试）
    if fallback_dirs:
        for d in fallback_dirs:
            result = _try_save(d)
            if result is not None:
                print(f"safe_save: saved to fallback path '{result}'")
                return result

    # 3. Auto-fallback to cwd（最后兜底：cwd/data/fallback_时间戳）
    import time
    auto_dir = os.path.join(
        os.getcwd(), 'data',
        time.strftime('fallback_%Y%m%d_%H%M%S'))
    result = _try_save(auto_dir)
    if result is not None:
        print(f"safe_save: saved to auto fallback path '{result}'")
        return result

    raise OSError(f"safe_save: all save locations exhausted for '{basename}'")


def check_dir_path(save_path: str):
    """Create directory if it doesn't exist.

    Parameters
    ----------
    save_path : str
        Directory path to ensure exists.

    目的
    ----
    确保目标目录存在（必要时递归创建父目录）；若目录原本不存在会打印
    ``mkdir_save_path: ...`` 提示。

    参数
    ----
    save_path : str or os.PathLike
        要确保存在的目录路径；会转 ``pathlib.Path``。

    返回
    ----
    None

    异常
    ----
    - ``OSError``：权限不足/路径中间是文件/磁盘错误等导致 ``mkdir`` 失败；
    - ``TypeError``：``save_path`` 类型不可转 Path。

    Notes
    -----
    - 使用 ``parents=True, exist_ok=True``，存在时不打印也不报错；
    - 只建目录，不返回路径；需要返回值时调用方自行保留原路径；
    - 打印是直接 ``print`` 而非注入 logger，与参考实现一致（测试/调用方
      若依赖输出格式需留意）。
    """
    import pathlib
    path = pathlib.Path(save_path)
    if not path.exists():
        # 递归创建目录，已存在时（并发）也不报错。
        path.mkdir(parents=True, exist_ok=True)
        print(f'mkdir_save_path: {save_path}')


# ═══════════════════════════════════════════════════════════════════
# h5py tensor persistence (canonical read/write tool)
# ═══════════════════════════════════════════════════════════════════

def _to_numpy(arr):
    """Convert torch/cupy arrays to numpy (CPU) for h5py storage.

    目的
    ----
    在 HDF5 持久化前把 GPU/适配层数组统一转换成 CPU numpy 数组，使 h5py
    能写出原始 dtype 数据。

    参数
    ----
    arr : array-like
        输入数组或张量：
        - 若有 ``detach`` 方法（torch.Tensor）：调用
          ``detach().cpu().numpy()`` 去计算图、搬 CPU 再转 numpy；
        - 否则若有 ``get`` 方法（cupy.ndarray 或 torch 适配层桥接对象）：
          调用 ``.get()``；
        - 否则原样返回（numpy / 列表等由 h5py 处理）。

    返回
    ----
    object
        可直接交给 h5py ``create_dataset`` 的数组（通常 numpy ndarray）；
        不保证是 ndarray（普通输入原样返回）。

    异常
    ----
    - ``RuntimeError``/``TypeError`` 等：数组对象不支持转换或设备同步失败；
    - 输入为 torch Tensor 且 requires_grad 时 ``detach`` 已避免 numpy 报错。

    Notes
    -----
    - 判断顺序 ``detach`` 优先于 ``get``；torch 张量两者兼有，先移除梯度并
      确保 CPU 后再 numpy，避免 torch.get 自定义补丁路径；
    - ``cpu().numpy()`` 对 bfloat16 等 h5py 不支持 dtype 可能失败；
    - 不保留设备信息：写入 HDF5 总是 CPU 字节数据。
    """
    if hasattr(arr, 'detach'):          # torch.Tensor
        return arr.detach().cpu().numpy()
    if hasattr(arr, 'get'):             # cupy.ndarray
        return arr.get()
    return arr


def save_tensor_h5(arr, file_path: str, dataset: str = 'data',
                   verbose: bool = False):
    """Save an array/tensor (numpy, cupy or torch) to an HDF5 file via h5py.

    Each call opens its own file handle (with statement) so concurrent
    concurrent calls from multiple threads are safe.

    Parameters
    ----------
    arr : ndarray or torch.Tensor
        Array to persist. numpy dtypes are stored verbatim; torch complex
        dtypes map to the matching numpy complex dtype.
    file_path : str
        Target HDF5 file path (``.h5`` appended if missing).
    dataset : str
        Dataset name inside the file (default ``'data'``).

    中文补充
    --------
    目的：PyQCD 管线产物的规范持久化入口，把任意后端张量（numpy/cupy/
    torch）写成单 dataset 的 HDF5 文件。

    参数补充：
    - ``arr``：numpy ndarray、cupy ndarray 或 torch.Tensor；通过
      :func:`_to_numpy` 转 CPU numpy 后写 HDF5（cupy/torch 设备数据会搬到
      CPU）；dtype 按 numpy 表示保存（torch complex64→numpy complex64 等）；
    - ``file_path``：目标路径，不以 ``.h5`` 结尾自动追加；父目录（若有）
      自动 ``os.makedirs(exist_ok=True)``；
    - ``dataset``：HDF5 dataset 名，默认 ``'data'``（读端 contract 期望
      dataset 集合恰为 {'data'} 的缓存校验依赖此默认）；
    - ``verbose``：为 True 时打印 shape/dtype/路径摘要。

    返回
    ----
    None

    异常
    ----
    - ``OSError``：目录创建失败/磁盘满/权限不足/文件路径冲突；
    - ``TypeError``/``ValueError``：h5py 不支持输入数组 dtype（如部分 torch
      专用 dtype）或 dataset 名称非法；
    - 张量转换异常由 ``_to_numpy`` 透传。

    Notes：
    - 每次调用独立 ``with h5py.File(file_path, 'w')`` 打开并截断已有文件，
      不追加；并发写同一路径非原子（会互相覆盖），需要原子发布请使用
      ``_steps.save_array``/``_tmd9._save_contract_h5`` 的临时文件+os.replace；
    - 文件句柄生命周期局限单次调用；不像旧 reader 那样缓存；
    - 不写 attrs（contract/元数据由上层另行添加或调用专用保存函数）。
    """
    file_path = str(file_path)
    if not file_path.endswith('.h5'):
        file_path = file_path + '.h5'
    # 确保父目录存在（空 dirname 时使用当前目录 '.'）。
    os.makedirs(os.path.dirname(file_path) or '.', exist_ok=True)
    arr_np = _to_numpy(arr)
    with h5py.File(file_path, 'w') as f:
        f.create_dataset(dataset, data=arr_np)
    if verbose:
        print(f"save_tensor_h5: {np.shape(arr)} {getattr(arr_np, 'dtype', '?')} "
              f"-> {file_path} (dataset='{dataset}')")


def load_tensor_h5(file_path: str, dataset: str = 'data',
                   backend='numpy', device=None, verbose: bool = False):
    """Load a tensor from an HDF5 file (h5py).

    Parameters
    ----------
    file_path : str
        HDF5 file path.
    dataset : str
        Dataset name (default ``'data'``).
    backend : str
        Return type: ``'numpy'`` (default) or ``'torch'`` (tensor on
        ``device``, default CPU).
    device : optional
        Target device for the torch backend.
    verbose : bool

    Returns
    -------
    ndarray or torch.Tensor
        The stored array.

    中文补充
    --------
    目的：从 HDF5 的指定 dataset 读回数组；默认返回 CPU numpy 数组，也可
    直接返回指定 device 上的 torch.Tensor（不返回 cupy 数组，cupy 调用方
    需自行 ``cp.asarray``）。

    参数补充：
    - ``file_path``：HDF5 路径，不以 ``.h5`` 结尾自动追加；
    - ``dataset``：dataset 名称，默认 ``'data'``；不存在会抛 ``KeyError``；
    - ``backend``：``'numpy'``（默认，任意其他值也走 numpy 返回）或
      ``'torch'``（import torch，``from_numpy(arr)`` 后若 ``device`` 非 None
      则 ``.to(device)``）；
    - ``device``：仅 torch 后端使用；None 表示保持 CPU；
    - ``verbose``：相同时打印 shape/dtype/路径与 torch device。

    返回
    ----
    numpy.ndarray or torch.Tensor
        dataset 数据（``f[dataset][...]`` 立即复制到内存，不保持文件打开）。

    异常
    ----
    - ``FileNotFoundError``/``OSError``：文件不可读；
    - ``KeyError``：dataset 名称不存在；
    - ``ImportError``：backend='torch' 但未安装 torch；
    - 文件损坏时 h5py 抛 ``OSError``。

    Notes：
    - 读取后立即离开 ``with`` 块，返回数据不依赖文件句柄；
    - 返回 numpy 数组 ``arr`` 是 h5py 读出的完整内存副本；
    - 若文件内含非标准 dtype（如 h5py 特殊类型），torch 转换可能失败；
    - 不校验额外 attrs/契约（严格校验见 ``_steps._load_strict_cache_spec``
      与 ``_tmd9._load_contract_h5``）。
    """
    file_path = str(file_path)
    if not file_path.endswith('.h5'):
        file_path = file_path + '.h5'
    with h5py.File(file_path, 'r') as f:
        arr = f[dataset][...]
    if backend == 'torch':
        import torch
        t = torch.from_numpy(arr)
        if device is not None:
            t = t.to(device)
        if verbose:
            print(f"load_tensor_h5: {arr.shape} {arr.dtype} "
                  f"<- {file_path} (torch, device={device})")
        return t
    if verbose:
        print(f"load_tensor_h5: {arr.shape} {arr.dtype} <- {file_path}")
    return arr


def readin_eigvecs_tensor(file_path: str, Nx: int, Nev_use=None,
                          backend='numpy', device=None):
    """Read Laplacian eigenvectors into the requested backend array.

    Like ``readin_eigvecs_gpu`` but backend-agnostic: returns a torch
    tensor (on ``device``) when backend='torch', a cupy array when
    backend='cupy', else a numpy array.

    中文补充
    --------
    目的：不依赖全局后端名，显式指定本征矢读取后的目标数组类型；供
    ``readin_eigvecs_gpu``（torch 分支）以及需要 pin 特定后端的调用方使用。

    参数
    ----
    file_path : str
        本征矢二进制文件路径。
    Nx : int
        空间边长（各向同性 Nx³）。
    Nev_use : int or None, optional
        仅当严格小于文件解析出的 Nev 时截断前 Nev_use 个；否则返回全部
        （不报错，见下 Notes）。
    backend : {'numpy','torch','cupy'}, optional
        返回数组类型：
        - ``'torch'``：``torch.from_numpy(eigvecs)``，若 device 非 None 则
          ``.to(device)``；
        - ``'cupy'``：``cupy.asarray(eigvecs)``（上传当前默认 GPU）；
        - 其他（含 ``'numpy'``）：直接返回 numpy complex128。
    device : optional
        仅 torch 后端使用的目标设备（字符串/ torch.device）；None 保持 CPU。

    返回
    ----
    numpy.ndarray or torch.Tensor or cupy.ndarray
        形状 ``(min(Nev_use,Nev) if Nev_use is not None else Nev, Nx³, 3)``
        的 complex128 数组。

    异常
    ----
    - 与 ``readin_eigvecs`` 相同的文件读取/reshape 异常；
    - ``ImportError``：请求 torch/cupy 但环境中未安装；
    - torch/cupy 设备迁移异常。

    Notes
    -----
    - 先在 CPU numpy 上完整读取再转换；torch/cupy 转换会复制/上传数据；
    - 与 ``readin_eigvecs_gpu`` 的截断语义差异：这里判断
      ``Nev_use < eigvecs.shape[0]`` 才切片，若 Nev_use≥Nev 返回全部；
      ``readin_eigvecs_gpu`` 的 numpy 分支是直接 ``[:Nev_use]``（超界不报错
      仍返回全部，效果一致）；cupy 分支同理；
    - torch 张量 dtype 为 complex128（``from_numpy`` 保留），不受全局
      ``set_precision`` 影响；
    - ``backend='torch'`` 时的 ``device`` 不做合法性转换，直接 ``.to``。
    """
    eigvecs = readin_eigvecs(file_path, Nx)
    if Nev_use is not None and Nev_use < eigvecs.shape[0]:
        eigvecs = eigvecs[:Nev_use]
    if backend == 'torch':
        import torch
        t = torch.from_numpy(eigvecs)
        if device is not None:
            t = t.to(device)
        return t
    if backend == 'cupy':
        import cupy as cp
        return cp.asarray(eigvecs)
    return eigvecs


# ═══════════════════════════════════════════════════════════════════
# L.Liu ASCII 关联函数格式读写（整合 donghx write_data_ascii + 读入端）
# ═══════════════════════════════════════════════════════════════════

def write_data_ascii(data, T, L, filename, is_complex=True, verbose=False):
    """L.Liu 格式 ASCII 写出（照抄 donghx input_output_4_cupy.write_data_ascii）。

    首行头 "nsamples T is_cx L 1"；每行 = 时间计数(i%T) + 实部 [+ 虚部]；
    filename 以 .gz 结尾时自动 gzip 压缩（原版 savetxt 的 .gz 分支语义）。

    Args:
        data: (nsamples, T, …) 或 (nsamples, T·k) 数组；一维按单样本处理。
        T: 时间长度。 L: 空间格点数。
        is_complex: 复数写出（实/虚两列）。

    中文补充
    --------
    目的：把关联函数/矩阵元样本数组写成 L.Liu（donghx）友好的 ASCII 文本
    格式，便于跨程序交换/人工查看；支持 gzip 压缩。

    参数补充说明：
    - ``data``：任何可转 array 的数据；1 维输入自动补样本轴成为
      ``(1, N)``。随后 ``reshape(nsamples*T, -1)`` 展平为每行若干数据列
      （例如 ``(nsamples, T, k)`` → 每行 k 列，k 可为标量/复/多通道数组）；
    - ``T``：时间长度，用于生成每行首列 counter ``行号 % T`` 以及首行头；
      要求 ``data`` 元素数可被 ``T`` 整除（否则 reshape 抛 ValueError）；
    - ``L``：空间格点数，仅写入首行头元数据；
    - ``filename``：输出路径；父目录不存在会自动创建（仅当 dirname 非空）；
      以 ``.gz`` 结尾使用 ``gzip.open(..., "wb")``，否则普通二进制写句柄；
    - ``is_complex``：True 时每行依次写 counter、实部、虚部三列；False 时写
      counter、``np.real(flat)`` 两列（**注意**即使输入复数，False 分支也只
      写实部，丢弃虚部）；
    - ``verbose``：输出覆盖提示与保存摘要（不会改变数据）。

    返回
    ----
    None

    异常
    ----
    - ``ValueError``：``data`` 元素总数不能按 ``T`` 与样本数 reshape；
      或 ``T`` 为 0（Modulo）等；
    - ``OSError``：目录创建/文件打开/写入/gzip 关闭失败；``finally`` 保证
      句柄关闭；
    - ``TypeError``：``np.savetxt`` 格式与数据 dtype 不兼容（例如 object
      数组）会抛出。

    格式细节：
    - 首行 ``f"{nsamples} {T} {int(is_complex)} {L} 1"``，最后一个字段固定
      版本号 1；
    - ``np.savetxt(..., header=head, comments="", fmt=["%i","%.32e",...])``：
      不写 ``#`` 注释前缀，实数/虚部以 32 位有效数字科学计数输出；counter
      以 ``%i`` 整数输出；
    - 每行的 counter 是 ``np.arange(flat.shape[0]) % T``，即按样本连续、
      每个样本内 t=0..T-1 循环。

    Notes：
    - 文件已存在时默认直接覆盖（verbose 时打印提示）；
    - 只支持 f8/float 可转换数据；复数写成两列而非 ``(a+bi)`` 字符串；
    - 内存上会构造 ``block`` 拼接数组（行数 nsamples*T），大样本注意内存；
    - 与 :func:`read_data_ascii` 配对；读端返回 ``(nsamples,T,k)`` 数据列
      未自动合并复数，需要调用方按 ``is_complex`` 处理。
    """
    data = np.asarray(data)
    if data.ndim == 1:
        # 一维按单样本处理：(N,) → (1, N)
        data = data[None, :]
    nsamples = data.shape[0]
    flat = data.reshape(nsamples * T, -1)
    # 每行首列的时间计数：样本内 t=0..T-1 循环
    counter = (np.arange(flat.shape[0]) % T)[:, None]
    head = f"{nsamples} {T} {int(is_complex)} {L} 1"
    _dir = os.path.dirname(filename)
    if _dir and not os.path.exists(_dir):
        os.makedirs(_dir)
    if os.path.isfile(filename):
        if verbose:
            print(filename + " already exists, overwriting...")
    # .gz 后缀自动启用 gzip 压缩写入（对照原版 savetxt 分支语义）
    fh = gzip.open(filename, "wb") if filename.endswith(".gz") \
        else open(filename, "wb")
    try:
        if is_complex:
            # 复数：counter | real | imag 三列，%.32e 保持双精度往返
            block = np.concatenate((counter, flat.real, flat.imag), axis=1)
            np.savetxt(fh, block, header=head, comments="",
                       fmt=["%i", "%.32e", "%.32e"])
        else:
            # 实数：counter | real 两列（复数输入取实部）
            block = np.concatenate(
                (counter, np.real(flat)), axis=1)
            np.savetxt(fh, block, header=head, comments="",
                       fmt=["%i", "%.32e"])
    finally:
        fh.close()
    if verbose:
        print(f"saved {filename} ({nsamples} samples x T={T}, "
              f"{'complex' if is_complex else 'real'})")


def read_data_ascii(filename):
    """L.Liu 格式 ASCII 读入（与 write_data_ascii 配对的解析端）。

    Returns:
        (data, meta)：data 形状 (nsamples, T, k)——is_cx 时 k=2 为
        实/虚两列（复数组 (nsamples,T,k/2) 更直观，此处保持列结构并附
        meta['is_complex']）；meta 含 nsamples/T/is_complex/L/version。
        .gz 自动解压。

    中文补充
    --------
    目的：解析 :func:`write_data_ascii` 写出的 L.Liu ASCII 文件（含可选
    ``.gz``），并做行数/counter 完整性校验，防止错位/损坏数据静默进入分析。

    参数
    ----
    filename : str
        输入文件路径；以 ``.gz`` 结尾时用 ``gzip.open(..., "rt")``（文本
        模式）解压读取，否则普通文本 ``open``。

    返回
    -------
    tuple[ndarray, dict]
        - ``data``：float64 ndarray，形状 ``(nsamples, T, k)``，其中 k 为
          文件每行数据列数（首列 counter 已剥离）；若首行 is_cx=1，则
          k=2（第 0 列实部、第 1 列虚部），本函数**不**自动合成 complex；
        - ``meta``：dict，键为 ``nsamples``（int）、``T``（int）、
          ``is_complex``（bool，由首行 is_cx 转换）、``L``（int 空间格点
          数）、``version``（首行第 5 个整数字段）。

    异常
    ----
    - ``FileNotFoundError``/``OSError``：文件不存在/无法解压或读取；
    - ``ValueError``：首行字段不足/非整数导致解包或 int 转换失败；数据行
      数不等于 ``nsamples*T``；数据体不是 2 维或列数 <2（缺 counter 或数据列）；
      counter 与 ``行号 % T`` 期望序列不匹配（报错包含首个不匹配行、
      sample/t 坐标、实际与期望值）；空数据导致 ``np.asarray([])`` 形状异常；
    - ``UnicodeDecodeError``：非 UTF-8/合法文本内容（gzip 打开损坏）。

    解析步骤：
    1. 按后缀选 opener（gzip 文本或普通文本）；
    2. 读首行 split 取前 5 个整数 ``nsamples, T, is_cx, L, _ver``；
    3. 逐行 ``split()`` 收集所有非空行，``np.asarray(cols, dtype=float)``；
    4. 校验行数==nsamples*T、ndim==2 且列数>=2；
    5. 生成期望 counter ``np.arange(nsamples*T) % T``，比较第 0 列；有
       差异则定位首个不匹配行并抛 ValueError；
    6. 取 ``body = arr[:,1:]``，reshape 为 ``(nsamples, T, -1)``；
    7. 返回 data 与 meta（version 来自首行第 5 字段）。

    Notes：
    - 首行仅检查前 5 个 token；多出的 token 被忽略；若少于 5 个会抛
      ValueError（解包错误未包装成中文提示，直接 ValueError）；
    - counter 使用浮点比较 ``arr[:,0] != expected_counter``：若文件用非精确
      整数表示（如 "0.0" 可精确，大整数超 2^53 可能丢精度）可能误判；
    - 空文件/仅首行时 ``cols=[]`` → arr shape (0,)，触发列数错误；
    - ``is_complex`` 字段未强制校验 is_cx 为 0/1，仅 bool() 转换；
    - **不自动将实/虚列合并为复数**，调用方需根据 ``meta['is_complex']``
      和 data[...,0]+1j*data[...,1] 自行组合；本函数保持原始列结构以兼容
      参考格式。
    """
    opener = gzip.open if filename.endswith(".gz") else open
    with opener(filename, "rt") as f:
        # 首行头：nsamples T is_cx L version（只取前 5 项）
        tokens = f.readline().split()
        nsamples, T, is_cx, L, _ver = map(int, tokens[:5])
        cols = [line.split() for line in f if line.strip()]
    arr = np.asarray(cols, dtype=float)
    if arr.shape[0] != nsamples * T:
        raise ValueError(f"行数 {arr.shape[0]} != nsamples·T="
                         f"{nsamples * T}")
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(
            f"数据体须包含 counter 和至少一个数据列，实际 shape={arr.shape}")
    # 逐行校验 counter 必须是 0..T-1 周期性序列，提前暴露错位/丢失行。
    expected_counter = np.arange(nsamples * T) % T
    counter_mismatch = np.flatnonzero(arr[:, 0] != expected_counter)
    if counter_mismatch.size:
        row = int(counter_mismatch[0])
        raise ValueError(
            f"counter 不匹配: 行 {row} (sample={row // T}, t={row % T}) "
            f"读到 {arr[row, 0]:g}, 期望 {expected_counter[row]}")
    body = arr[:, 1:]
    data = body.reshape(nsamples, T, -1)
    return data, {'nsamples': nsamples, 'T': T,
                  'is_complex': bool(is_cx), 'L': L, 'version': _ver}


# ═══════════════════════════════════════════════════════════════════
# 预计算顶点积二进制 reader（整合 huangcl/98_tools input_output.py）
# ═══════════════════════════════════════════════════════════════════

# byteorder 参数 → 显式 float64 numpy dtype 映射表；非本表值一律拒绝。
_VERTEX_F8_DTYPES = {
    "native": np.dtype("=f8"),
    "little": np.dtype("<f8"),
    "big": np.dtype(">f8"),
}


def _vertex_positive_int(name, value):
    """Validate a positive integer binary-layout parameter.

    目的
    ----
    对 VdV/VVV reader 的布局参数（Nev/nev1/Nt）做严格正整数校验，拒绝 bool
    （Python bool 是 int 子类，需显式排除 ``bool``/``np.bool_``）、浮点、
    字符串与 ≤0 值。

    参数
    ----
    name : str
        参数名，用于错误消息定位（如 ``"Nev"``、``"Nt"``）。
    value : int or numpy integer
        待校验值。

    返回
    ----
    int
        校验通过后的 Python int（``int(value)``）。

    异常
    ----
    ``ValueError``：非整数类型（含 bool/float/None/字符串）或 ≤0。

    Notes
    -----
    - 仅接受 ``int``/``np.integer``；numpy 标量会被转成内置 int；
    - 校验发生读文件前，确保错误在 IO 前抛出。
    """
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _vertex_momentum(name, value):
    """Validate one signed integer lattice-momentum component.

    目的
    ----
    校验 VdV/VVV reader 的动量参数（Px/Py/Pz）：允许任意正负整数，但拒绝
    bool、浮点、字符串等非整数类型，避免因 ``int(1.5)`` 静默截断造成读错
    文件。

    参数
    ----
    name : str
        参数名（如 ``"Px"``）。
    value : int or numpy integer
        动量分量（格点单位，可负）。

    返回
    ----
    int
        Python int 形式的动量分量。

    异常
    ----
    ``ValueError``：值不是 ``int``/``np.integer`` 或为 bool。

    Notes
    -----
    不限制动量大小范围；负值合法（命名中使用 ``Px-2Py0Pz0`` 形式）。
    """
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _vertex_float_dtype(byteorder):
    """Return the explicit float64 dtype for a supported byte order.

    目的
    ----
    把字符串字节序标签解析为 numpy dtype 对象，供 VdV/VVV memmap 读取使用，
    将可接受的端序限制在 ``native``/``little``/``big``。

    参数
    ----
    byteorder : str
        字节序标签，必须是 ``"native"``（本机端序，通常小端）、
        ``"little"``（``<f8``）或 ``"big"``（``>f8``）。

    返回
    ----
    numpy.dtype
        对应 float64 dtype：``np.dtype("=f8")`` / ``np.dtype("<f8")`` /
        ``np.dtype(">f8")``。

    异常
    ----
    ``ValueError``：``byteorder`` 不在支持集合（含不可哈希类型如 list 时
    也统一转换）；错误消息列出允许值。

    Notes
    -----
    - 使用 ``try: dict[key] except (KeyError, TypeError)`` 捕获；从原始异常
      用 ``from None`` 屏蔽链式上下文，避免输出冗长 traceback；
    - 字节序只影响 float64 解释；实虚交错对（16 字节）不交换字节内顺序。
    """
    try:
        return _VERTEX_F8_DTYPES[byteorder]
    except (KeyError, TypeError):
        allowed = ", ".join(_VERTEX_F8_DTYPES)
        raise ValueError(
            f"byteorder must be one of {allowed}; got {byteorder!r}") \
            from None


def _vertex_complex_count(path):
    """Validate f8 pair alignment and return the complex-element count.

    目的
    ----
    在解析 VdV/VVV 二进制前检查文件大小是否是 float64（8 字节）与复数对
    （16 字节）的整数倍，并返回复数元素总数，供后续 Nev 推断。

    参数
    ----
    path : str or os.PathLike
        待检查的二进制文件路径。

    返回
    ----
    int
        复数元素个数 ``os.path.getsize(path) // 16``。

    异常
    ----
    - ``OSError``：文件不存在/无法 stat；
    - ``ValueError``：大小不是 8 的倍数（无法构成 f8 元素）或不是 16 的
      倍数（存在不完整实/虚对）；消息含路径与实际大小。

    Notes
    -----
    - 两个检查有先后：先 8 字节对齐，再 16 字节复数对对齐（8 的倍数但非 16
      倍会命中第二条）；
    - 不读取文件内容，只 stat 大小。
    """
    size = os.path.getsize(path)
    if size % 8:
        raise ValueError(
            f"{path}: file size {size} is not a multiple of 8 bytes "
            "for float64 elements")
    if size % 16:
        raise ValueError(
            f"{path}: file size {size} does not contain a complete "
            "complex f8 pair [real, imag]")
    return size // 16


def _vertex_exact_root(value, power):
    """Return the exact positive integer root, or ``None``.

    目的
    ----
    判断 ``value`` 是否是某个正整数的 ``power`` 次幂，是则返回该根，否则
    返回 None；用于从文件大小推断严格满足张量秩（Nev^2/Nev^3）的 Nev，避免
    ``int(round(...))`` 掩盖损坏文件。

    参数
    ----
    value : int
        待检验的非负/正整数。
    power : int
        幂次（VdV 用 2，VVV 用 3）。

    返回
    ----
    int or None
        若存在整数 r≥1 使 r**power == value 返回 r；value≤0 返回 None；
        否则 None。

    异常
    ----
    非整数输入在二分/幂运算处可能抛 ``TypeError``；幂次≤0 时行为非预期但
    源码未显式校验（调用方固定传 2/3）。

    算法
    ----
    在 [1, value] 上做整数二分查找：mid=(low+high)//2，计算 mid**power 与
    value 比较，相等返回 mid，过小则 low=mid+1，过大则 high=mid-1，直到
    low>high 返回 None。全程纯整数运算，无浮点误差。

    Notes
    -----
    - O(log value) 次幂运算；对典型 Nev≤1000 很快；
    - value=1 返回 1（1**power=1）；value=0 不进入二分直接 None；
    - 不检查 power 合理性。
    """
    if value <= 0:
        return None
    low, high = 1, value
    while low <= high:
        candidate = (low + high) // 2
        powered = candidate ** power
        if powered == value:
            return candidate
        if powered < value:
            low = candidate + 1
        else:
            high = candidate - 1
    return None


def _vertex_infer_nev(path, Nt, power):
    """Infer an exact Nev from a validated file size and tensor rank.

    目的
    ----
    结合文件大小（经 :func:`_vertex_complex_count` 验证复数对齐）与给定
    时间片数 ``Nt``、张量秩幂次 ``power``，严格推断每个本征矢维度的
    ``Nev``：要求复数总数可被 Nt 整除，且每时间片复数数恰为 Nev**power。

    参数
    ----
    path : str or os.PathLike
        二进制文件路径（VdV 或 VVV 单片）。
    Nt : int
        该文件中包含的时间片数（VdV 整文件用总 Nt，逐片 VVV 用 1）。
    power : int
        单个时间片张量的本征矢轴数：VdV 的 ``(Nev,Nev)`` 用 2；VVV 的
        ``(Nev,Nev,Nev)`` 用 3。

    返回
    ----
    int
        精确推断出的正整数 Nev。

    异常
    ----
    - ``OSError``：stat 失败；
    - ``ValueError``：文件大小非 f8/复数对对齐；复数总数不能被 ``Nt``
      整除；或每时间片复数数不是任何整数的 ``power`` 次幂。错误信息包含
      路径、实际数量/时间片数与幂次。

    算法
    ----
    1. 调 ``_vertex_complex_count(path)`` 得复数总数（同时验证对齐）；
    2. 若 ``total % Nt != 0`` 抛 ValueError；
    3. ``per_time = total // Nt``，``nev = _vertex_exact_root(per_time, power)``；
    4. 若 nev is None 抛 ValueError；否则返回 nev。

    Notes
    -----
    - 严格幂次检查能拒绝截断/损坏文件（如少一个 float 造成文件大小看似
      合理但根不整齐）；因此对大 Nev 非标准布局文件会显式失败；
    - ``Nt`` 由调用方传入并假设为正；若 Nt≤0 会在取模/整除处抛
      ZeroDivisionError 或错误结果（调用方已用 ``_vertex_positive_int`` 校验）。
    """
    complex_count = _vertex_complex_count(path)
    if complex_count % Nt:
        raise ValueError(
            f"{path}: cannot infer Nev because {complex_count} complex "
            f"elements are not divisible by Nt={Nt}")
    per_time = complex_count // Nt
    nev = _vertex_exact_root(per_time, power)
    if nev is None:
        raise ValueError(
            f"{path}: cannot infer Nev because {per_time} complex elements "
            f"per time slice are not an exact power {power}")
    return nev


def _vertex_read_prefix(path, dtype, full_shape, prefix_shape, out=None):
    """Copy a complex prefix from a validated interleaved-f8 memmap.

    目的
    ----
    用 numpy memmap 按需读取交错 f8 复数文件的前缀子块（截断到 ``nev1``），
    避免把整个大 VdV/VVV 文件读入内存；把 ``[real, imag]`` 交错对转换为
    complex128 并写入预分配 out（如提供）。

    参数
    ----
    path : str or os.PathLike
        二进制文件路径（已由 ``_vertex_infer_nev`` 验证大小布局）。
    dtype : numpy.dtype
        float64 字节序 dtype（由 ``_vertex_float_dtype`` 给出）。
    full_shape : tuple[int, ...]
        文件真实完整形状（不含最后的复数对轴 2）：VdV 为 ``(Nt, Nev, Nev)``，
        VVV 单/整块为 ``(Nev,Nev,Nev)`` 或 ``(Nt,Nev,Nev,Nev)``。
    prefix_shape : tuple[int, ...]
        要读取的前缀形状，长度与 full_shape 相同、每维 ≤ 对应 full 尺寸；
        结果按各轴 ``slice(0, extent)`` 截取。
    out : numpy.ndarray or None, optional
        可选的预分配复数组（complex128 或可写复数 dtype），形状应为
        ``prefix_shape``；提供时原地填充并返回，节省一次分配。

    返回
    ----
    numpy.ndarray
        形状 ``prefix_shape`` 的 complex128 数组（``out`` 提供时返回同一
        对象），实部/虚部分别从交错 f8 的最后一轴 0/1 拷贝。

    异常
    ----
    - ``OSError``/``ValueError``：memmap 打开失败或文件大小不匹配 full_shape
      （memmap shape 推断与文件大小冲突）；
    - ``ValueError`：prefix_shape 某维大于 full_shape 或维数不一致导致
      memmap 切片/写入形状不符；out 形状不匹配；
    - ``TypeError``：dtype/out 非法。

    关键步骤
    --------
    1. ``np.memmap(path, dtype=dtype, mode="r", shape=full_shape+(2,))``
       建立只读内存映射（最后一轴 2 为 real/imag）；
    2. 用各轴 ``slice(0, extent)`` 加最后一轴 ``slice(None)`` 取前缀视图
       ``selected``（惰性按需分页，不复制整文件）；
    3. 若未提供 out，则 ``np.empty(prefix_shape, dtype=np.complex128)``；
    4. ``out.real[...] = selected[...,0]``、``out.imag[...] = selected[...,1]``
       逐分量写入（触发实际磁盘读取与类型转换）；
    5. 返回 out；``finally`` 中删除 selected 并显式关闭底层 mmap
       （``pairs._mmap.close()``），避免文件句柄/映射泄漏。

    Notes
    -----
    - 关闭 memmap 使用私有属性 ``_mmap``，属于对 numpy 内部实现的依赖；
      删除 selected 视图后关闭可避免已释放内存视图仍被访问；
    - out 若为 complex64，赋值 real/imag 时会按目标精度截断；默认 complex128；
    - 不校验 prefix_shape 每维≤full_shape（由调用方保证，如 nev1≤nev）；
      若越界会在切片时静默取到小于 prefix_shape 的数据，随后赋值形状错误
      抛 ValueError；
    - 只读打开（mode='r'），不修改源文件。
    """
    pairs = np.memmap(
        path, dtype=dtype, mode="r", shape=tuple(full_shape) + (2,))
    selected = None
    try:
        # 各轴取前缀 [0:extent]，最后一轴保留实/虚对 (2)。
        selected = pairs[
            tuple(slice(0, extent) for extent in prefix_shape)
            + (slice(None),)]
        if out is None:
            out = np.empty(prefix_shape, dtype=np.complex128)
        # 交错 [real, imag] → complex128（显式逐分量赋值，不做整块临时拷贝）
        out.real[...] = selected[..., 0]
        out.imag[...] = selected[..., 1]
        return out
    finally:
        # 先解除视图再关闭 memmap，防止悬空映射访问。
        del selected
        pairs._mmap.close()


def readin_vdv_all(vdv_dir: str, nev: int, nev1: int, Nt: int,
                   conf_id, Px: int = 0, Py: int = 0, Pz: int = 0,
                   byteorder: str = "native"):
    """读取 V†V 预计算顶点积二进制。

    布局兼容 ``input_output.readin_VdV_all``。

    文件 ``<dir>/VdaggerV.Px%dPy%dPz%d.conf%s``：f8 交错 [re,im]，
    (Nt, Nev, Nev, 2) → complex，截断到前 Nev1 模。

    ``byteorder`` 仅接受 ``native``（默认）、``little``、``big``。
    默认保留参考 reader 的本机端序行为；真实文件端序尚未验证。

    中文补充
    --------
    目的：读取 huangcl/98_tools 的 V†V 预计算顶点积（轻夸克两点顶点），
    返回 ``(Nt, nev1, nev1)`` complex128 数组（截断高模），供 contractions
    替换逐组态计算 VdV 的流程或对照验证。

    参数
    ----
    vdv_dir : str or os.PathLike
        包含 VdaggerV 文件的目录。
    nev : int
        文件预期的完整 Nev（正整数）；必须与文件大小推断值严格相等，否则
        抛 ValueError，防止读错文件/布局。
    nev1 : int
        截断保留的本征模数（正整数，≤ nev）；只读取前 nev1×nev1 子块。
    Nt : int
        时间片数（正整数），文件按 ``(Nt, Nev, Nev, 2)`` 组织。
    conf_id : str or int
        组态标识，用于 ``conf%s`` 文件名后缀（int 也会被 %s 格式化）。
    Px, Py, Pz : int, optional
        格点动量分量（可负，默认 0），用于拼 ``Px%dPy%dPz%d``。
    byteorder : {'native','little','big'}, optional
        float64 字节序，默认 native。

    返回
    -------
    numpy.ndarray
        形状 ``(Nt, nev1, nev1)``、dtype complex128。

    异常
    ----
    - ``ValueError``：nev/nev1/Nt 非正整数、nev1>nev、动量非整数、
      byteorder 非法、文件大小无法整除/不满足精确 Nev²/Nt 推断、文件大小
      推断 Nev 与请求 nev 不一致；
    - ``OSError``：文件不存在或不可访问。

    关键步骤
    --------
    1. 依次校验 nev/nev1/Nt 为正整数、nev1<=nev、动量整数、byteorder；
    2. 拼路径 ``<vdv_dir>/VdaggerV.Px{Px}Py{Py}Pz{Pz}.conf{conf_id}``；
    3. ``_vertex_infer_nev(path, Nt, power=2)`` 验证文件大小并严格推断 Nev；
    4. 若推断 Nev != 传入 nev 抛 ValueError；
    5. ``_vertex_read_prefix(path, dtype, (Nt,nev,nev), (Nt,nev1,nev1))``
       用 memmap 前缀读取并转 complex128 返回。

    Notes
    -----
    - 默认 byteorder=native 是参考 reader 的历史行为；**真实生产文件端序
      尚未验证**，如遇数值异常应尝试 little/big 并用已知数据核对；
    - 文件名为 ``VdaggerV.Px%dPy%dPz%d.conf%s``，负动量会生成如 Px-2；
    - 全文件不会读入内存，只复制前缀子块；函数返回前关闭 memmap。
    """
    nev = _vertex_positive_int("Nev", nev)
    nev1 = _vertex_positive_int("nev1", nev1)
    Nt = _vertex_positive_int("Nt", Nt)
    if nev1 > nev:
        raise ValueError(f"nev1={nev1} must not exceed Nev={nev}")
    Px = _vertex_momentum("Px", Px)
    Py = _vertex_momentum("Py", Py)
    Pz = _vertex_momentum("Pz", Pz)
    dtype = _vertex_float_dtype(byteorder)
    path = os.path.join(
        os.fspath(vdv_dir),
        "VdaggerV.Px%dPy%dPz%d.conf%s" % (Px, Py, Pz, conf_id))
    # 文件大小严格推断 Nev（校验 16B 对齐、Nt 整除、每片恰为 Nev² 复数）
    inferred_nev = _vertex_infer_nev(path, Nt, power=2)
    if inferred_nev != nev:
        raise ValueError(
            f"{path}: file size implies Nev={inferred_nev}, "
            f"but requested Nev={nev}")
    # 仅从 memmap 复制前 nev1 模态子块，避免加载整个文件。
    return _vertex_read_prefix(
        path, dtype, (Nt, nev, nev), (Nt, nev1, nev1))


def readin_vvv_all(vvv_dir: str, nev1: int, Nt: int, conf_id,
                   Px: int = 0, Py: int = 0, Pz: int = 0,
                   byteorder: str = "native"):
    """读取逐时间片 VVV 三夸克顶点积二进制（兼容 readin_VVV_all）。

    文件 ``<dir>/VVV.t%03i.Px%iPy%iPz%i.conf%s``；每片的 Nev 由
    文件大小精确自探测，截断到 Nev1。``byteorder`` 仅接受
    ``native``（默认）、``little``、``big``；真实文件端序尚未验证。

    中文补充
    --------
    目的：读取按时间片拆分的 V³ 三夸克顶点积（每个 t 一个文件），用于重子
    顶点函数/收缩对照；返回 ``(Nt, nev1, nev1, nev1)`` complex128 数组。

    参数
    ----
    vvv_dir : str or os.PathLike
        存放 ``VVV.t%03i...`` 文件的目录。
    nev1 : int
        截断保留的模态数（正整数）。
    Nt : int
        时间片总数（正整数）；函数按 t=0..Nt-1 逐一读文件。
    conf_id : str or int
        组态标识。
    Px, Py, Pz : int, optional
        格点动量分量（默认 0）。
    byteorder : {'native','little','big'}, optional
        float64 字节序，默认 native（真实文件端序未验证）。

    返回
    -------
    numpy.ndarray
        形状 ``(Nt, nev1, nev1, nev1)``，dtype complex128。

    异常
    ----
    - ``ValueError``：nev1/Nt 非正整数、动量非整数、byteorder 非法、
      某个时间片文件大小不是 16B 对齐或不能精确推出 Nev³、或 ``nev1 >
      该片推断 Nev``；
    - ``OSError``/``FileNotFoundError``：任一 ``VVV.t###...`` 缺失或不可判断大小。

    关键步骤
    --------
    1. 校验 nev1/Nt/动量/byteorder；
    2. 第一轮 for t in range(Nt)：拼路径并调用
       ``_vertex_infer_nev(path, Nt=1, power=3)`` 获每片 Nev；若 nev1>nev
       立即抛 ValueError；记录 ``(path, nev)``；
    3. 分配 ``np.empty((Nt, nev1, nev1, nev1), complex128)``；
    4. 第二轮逐片调用 ``_vertex_read_prefix(path, dtype,
       (nev,nev,nev), (nev1,nev1,nev1), out=vvv[t])`` 原地填充；
    5. 返回 vvv。

    Notes
    -----
    - 两轮扫描：先全部校验（尽早失败避免读一半），再逐片读取；
    - 每片 Nev 独立推断并允许不同文件不同 Nev（只要都 ≥nev1），但拼接
      输出统一用 nev1³；
    - 文件名 ``t%03i`` 对 Nt≥1000 会自然扩展位数（%03i 最小宽度 3）；
    - 当 Nev=nev1 时读取全部；大文件只复制 Need 子块但 memmap 切片可能
      触发读取必要页。
    """
    nev1 = _vertex_positive_int("nev1", nev1)
    Nt = _vertex_positive_int("Nt", Nt)
    Px = _vertex_momentum("Px", Px)
    Py = _vertex_momentum("Py", Py)
    Pz = _vertex_momentum("Pz", Pz)
    dtype = _vertex_float_dtype(byteorder)
    files = []
    # 第一轮：校验每个时间片文件大小/精确 Nev，并检查 nev1 不越界。
    for t in range(Nt):
        path = os.path.join(
            os.fspath(vvv_dir),
            "VVV.t%03i.Px%iPy%iPz%i.conf%s"
            % (t, Px, Py, Pz, conf_id))
        nev = _vertex_infer_nev(path, Nt=1, power=3)
        if nev1 > nev:
            raise ValueError(
                f"{path}: nev1={nev1} must not exceed inferred Nev={nev}")
        files.append((path, nev))

    vvv = np.empty((Nt, nev1, nev1, nev1), dtype=np.complex128)
    # 第二轮：逐片 memmap 前缀读取并直接写入 out=vvv[t]（零额外大分配）。
    for t, (path, nev) in enumerate(files):
        _vertex_read_prefix(
            path, dtype, (nev, nev, nev), (nev1, nev1, nev1),
            out=vvv[t])
    return vvv


def readin_vvv(vvv_dir: str, nev: int, nev1: int, Nt: int, conf_id,
               Px: int = 0, Py: int = 0, Pz: int = 0,
               byteorder: str = "native"):
    """读取整块 VVV 二进制（兼容 readin_VVV）。

    文件 ``<dir>/VVV.Px%iPy%iPz%i.conf%s``：(Nt, Nev, Nev, Nev, 2)
    → complex，截断到 Nev1。``byteorder`` 仅接受 ``native``（默认）、
    ``little``、``big``；真实文件端序尚未验证。

    中文补充
    --------
    目的：读取单文件整块 VVV 顶点积（所有时间片连续存放），返回
    ``(Nt, nev1, nev1, nev1)`` complex128；与 :func:`readin_vvv_all`（逐片
    文件）互补。

    参数
    ----
    vvv_dir : str or os.PathLike
        目录，内含 ``VVV.Px{Px}Py{Py}Pz{Pz}.conf{conf_id}``。
    nev : int
        文件完整 Nev（须与文件大小推断一致，否则 ValueError）。
    nev1 : int
        截断保留模态数（正整数，≤ nev）。
    Nt : int
        时间片数（正整数）。
    conf_id : str or int
        组态标识。
    Px, Py, Pz : int, optional
        格点动量分量（默认 0）。
    byteorder : {'native','little','big'}, optional
        float64 字节序，默认 native（真实端序未验证）。

    返回
    -------
    numpy.ndarray
        形状 ``(Nt, nev1, nev1, nev1)``，dtype complex128。

    异常
    ----
    ``ValueError``：参数非法、nev1>nev、文件大小对齐/精确 Nev³ 推断失败、
    推断 Nev 与请求 nev 不一致；``OSError``：文件缺失/不可 stat。

    关键步骤：
    1. 校验 nev/nev1/Nt/动量/byteorder；
    2. 路径 ``<vvv_dir>/VVV.Px{Px}Py{Py}Pz{Pz}.conf{conf_id}``；
    3. ``_vertex_infer_nev(path, Nt, power=3)``：复数总数须被 Nt 整除、
       每片复数数为精确立方 Nev³；
    4. 校验 inferred_nev == nev；
    5. ``_vertex_read_prefix(path, dtype, (Nt,nev,nev,nev),
       (Nt,nev1,nev1,nev1))`` 返回前缀 complex128。

    Notes
    -----
    - 布局为 ``(Nt, Nev, Nev, Nev, 2)``，memmap 最后一轴 2 为 [real,imag]；
    - 端序默认为 native 与参考一致，但真实文件端序尚未验证；
    - 不在返回前转换为全局后端数组（始终 CPU numpy complex128）。
    """
    nev = _vertex_positive_int("Nev", nev)
    nev1 = _vertex_positive_int("nev1", nev1)
    Nt = _vertex_positive_int("Nt", Nt)
    if nev1 > nev:
        raise ValueError(f"nev1={nev1} must not exceed Nev={nev}")
    Px = _vertex_momentum("Px", Px)
    Py = _vertex_momentum("Py", Py)
    Pz = _vertex_momentum("Pz", Pz)
    dtype = _vertex_float_dtype(byteorder)
    path = os.path.join(
        os.fspath(vvv_dir),
        "VVV.Px%iPy%iPz%i.conf%s" % (Px, Py, Pz, conf_id))
    # 文件大小严格推断全文件 Nev（验证 16B 复数对对齐、Nt 整除、精确立方根）
    inferred_nev = _vertex_infer_nev(path, Nt, power=3)
    if inferred_nev != nev:
        raise ValueError(
            f"{path}: file size implies Nev={inferred_nev}, "
            f"but requested Nev={nev}")
    return _vertex_read_prefix(
        path, dtype, (Nt, nev, nev, nev),
        (Nt, nev1, nev1, nev1))


def peram_truncated(peram):
    """截断 perambulator 前 2 个 d_source/t 来源维度（照抄 donghx
    input_output_4_cupy.Peram_truncated）。

    目的
    ----
    从传播子数组中截取前 2 个源/汇相关维度的子块，兼容 donghx 流程中的
    低统计/低模示例数据布局。

    参数
    ----
    peram : numpy.ndarray or cupy.ndarray
        至少 5 维的传播子数组；本函数取 ``[:, 0:2, 0:2, :, :]``，即保留全部
        第 0 轴、将第 1/2 轴切片到前 2 个索引、保留其余轴。

    返回
    ----
    ndarray
        截断后的子数组（numpy 高级切片返回视图，若 peram 为 numpy ndarray；
        修改视图可能影响原数组）。

    异常
    ----
    - ``IndexError``：peram 维数不足 5（最多允许 4，5 维才切片）；具体为
      Python 索引 ``[:, 0:2, 0:2, :, :]`` 需要至少 5 维，否则抛
      ``IndexError: too many indices``；
    - ``TypeError``：peram 不支持切片。

    Notes
    -----
    - 对 6 维 peram ``(t_source,t_sink,d_sink,d_source,ev_sink,ev_source)``
      而言，第1轴是 t_sink（0..1）、第2轴是 d_sink（0..1），**并非**
      字面意义的 d_source/t_source 两轴；命名来自参考实现，调用方需按
      实际轴序理解；
    - 不复制数据（numpy 下为视图）；对 cupy/其他后端切片语义由后端决定；
    - 不校验输入类型/维度数，仅做切片。
    """
    return peram[:, 0:2, 0:2, :, :]
