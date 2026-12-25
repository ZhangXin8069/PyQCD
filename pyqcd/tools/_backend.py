"""
GPU/CPU Backend Switching Module
================================

Provides global backend state for array operations. All modules that create
arrays should call ``get_backend()`` to get the current backend module
(numpy, cupy or torch), and use ``set_backend(name)`` to switch.

Supported backends:
- ``'numpy'``: CPU, NumPy ndarray
- ``'cupy'``:  NVIDIA GPU via CuPy (requires cupy)
- ``'torch'``: PyTorch tensors (CPU or CUDA), auto-converts numpy/cupy input

Adapted from lqcddb base/backend.py; torch backend mirrors pyqcu.cann.

中文说明（模块级）
------------------
1. 模块定位
   本模块维护 PyQCD 的**进程级全局数组后端状态**。所有生产模块不直接 import
   numpy/cupy/torch 做数组运算，而是通过 ``get_backend()`` 取得当前后端模块，
   用 ``backend.zeros/asarray/einsum/...`` 创建与运算数组，从而让同一套物理链
   代码在 CPU numpy、GPU cupy、CPU/GPU torch 之间切换。它是 ``pyqcd.tools``
   的核心开关层，被几乎所有子包调用。

2. 背景与算法/约定
   - 后端状态三元组：``_CURRENT_BACKEND``（模块对象）、``_BACKEND_NAME``
     （``'numpy'|'cupy'|'torch'``）、``_TORCH_DEVICE``（torch 目标设备，None=CPU）。
   - 支持名称：
     * ``'numpy'``：CPU，原生 ndarray，complex128；
     * ``'cupy'``：NVIDIA GPU（需安装 cupy；导入失败抛 ImportError）；
     * ``'torch'``：PyTorch 张量（CPU/CUDA，具体设备由 ``device`` 参数指定）；
     * ``'gpu'`` / ``'cuda'``：``'torch'`` 的 CUDA 别名——若未显式给 ``device``
       则要求 ``torch.cuda.is_available()`` 并自动设 ``device='cuda'``，否则抛
       ImportError 提示改用 ``set_backend('torch', device='cpu')``。
   - torch CPU 自动调优：未指定 device 或 device 以 ``'cpu'`` 开头时，设置
     ``torch.set_num_threads(min(os.cpu_count() or 4, 8))``（库内基准：8 线程
     最优，16 线程因过度并行反而慢约 40%）。
   - 精度：``set_precision('complex64'|'complex128')`` 只修改 torch 适配层
     （``pyqcd.tools._torch_backend``）的全局复数 dtype；numpy/cupy 原生
     复数恒为 complex128，故 ``get_precision()`` 在非 torch 后端返回
     ``'complex128'``。
   - torch 桥接：``_CURRENT_BACKEND`` 指向 ``_torch_backend`` 适配模块，它
     提供 numpy-like API 并自动转换 numpy/cupy 输入；切换 torch 时才导入该
     模块，避免无 torch 环境导入开销。

3. 主要公开 API 一览
   - ``set_backend(name, device=None) -> None``：切换全局后端（含别名与 torch
     设备配置），非法名称抛 ValueError，缺少依赖抛 ImportError。
   - ``get_backend() -> module``：返回当前后端模块（numpy / cupy / torch 适配
     层），所有数组创建应通过它进行。
   - ``get_backend_name() -> str``：返回 ``'numpy'``/``'cupy'``/``'torch'``。
   - ``get_torch_device() -> object``：返回 torch 目标设备（None 表示 CPU）。
   - ``set_precision(complex_dtype: str) -> None``：设置 torch 复数精度
     （``'complex64'``/``'complex128'``）。
   - ``get_precision() -> str``：返回当前复数精度标签（非 torch 恒 complex128）。

4. 数据流 / 上下游
   由 ``pyqcd.tools.__init__`` 显式 re-export；被 ``pyqcd.pipeline._steps``、
   ``_tmd9``、``pyqcd.contraction``、``pyqcd.vertex``、``pyqcd.operator``、
   ``pyqcd.renorm``、``pyqcd.analysis`` 等通过 ``get_backend()/get_backend_name()/
   set_precision()`` 消费。状态存放在本模块全局变量，进程内全局共享；
   ``_torch_backend`` 的精度/设备状态通过其 ``set_precision/set_device`` 同步。
   本模块不读写文件、不涉及管线产物。

5. 最小使用示例
   ::

       from pyqcd.tools._backend import (
           set_backend, get_backend, get_backend_name, set_precision,
       )
       set_backend('numpy')
       a = get_backend().ones((3, 3))
       set_backend('torch', device='cpu')
       set_precision('complex64')
       print(get_backend_name())   # 'torch'

6. 注意事项与边界
   - ``set_backend`` 是进程级副作用；跨线程/多任务共享同一全局后端，并发切换
     会相互覆盖。MPI 任务级并行已从仓库删除，本状态仅适用于单进程内切换。
   - 切换 ``'numpy'``/``'cupy'`` 会清空 ``_TORCH_DEVICE``，但不会重置
     ``_torch_backend`` 内部的精度值（影响之后再次切到 torch 时的默认 dtype）；
     需要确定性精度请在 torch 下显式 ``set_precision``。
   - ``set_backend('torch')`` 且 device=None 时：``_torch_backend.set_device(None)``
     保持 CPU 语义（None=CPU）；与别名 ``'gpu'/'cuda'`` 的自动 CUDA 行为不同。
   - ``get_backend()`` 返回的是模块对象（numpy/cupy 或 torch 适配层），不是
     单个数组；调用方须使用该对象暴露的函数（如 ``backend.asarray``）。
   - 缺少 cupy/torch 时对应 import 异常信息包含安装建议（pip install ...）。
   - ``get_precision()`` 在 numpy/cupy 下不查询实际 dtype，仅按约定报告
     complex128；如果外部手动构造 complex64 numpy 数组不会被拦截。
"""

import numpy as np

# Global backend state — modified by set_backend()
_CURRENT_BACKEND = np
_BACKEND_NAME = 'numpy'

# Default torch device (None = CPU)
_TORCH_DEVICE = None


def set_backend(name: str, device=None):
    """Switch the global array backend.

    Parameters
    ----------
    name : str
        ``'numpy'`` for CPU, ``'cupy'`` for NVIDIA GPU (CuPy), or
        ``'torch'`` for PyTorch (CPU or CUDA via ``device``).
        ``'gpu'`` / ``'cuda'`` are aliases for ``'torch'`` with CUDA.
    device : str or torch.device, optional
        Target device for the torch backend (e.g. ``'cpu'``, ``'cuda'``,
        ``'cuda:0'``). Ignored for numpy/cupy backends.

    Raises
    ------
    ImportError
        If cupy is not installed when switching to 'cupy'.

        当 ``name='gpu'/'cuda'`` 但未传 ``device`` 且 ``torch.cuda.is_available()``
        为 False 时，也会抛 ImportError 并提示改用
        ``set_backend('torch', device='cpu')``；torch 未安装时同理。
    ValueError
        If name is not a supported backend.

    目的
    ----
    在一个入口完成全局后端模块、后端名、torch 设备与 torch CPU 线程数的
    原子式切换，保证后续 ``get_backend()`` 返回的模块与 ``get_backend_name()``
    一致。

    参数补充说明
    ------------
    name : str
        大小写不敏感（内部 ``lower()``）：``'numpy'``/``'cupy'``/``'torch'``/
        ``'gpu'``/``'cuda'``。非字符串传入会在 ``.lower()`` 处抛 AttributeError。
    device : str or torch.device or None, optional
        - 仅 torch 后端使用；numpy/cupy 会忽略；
        - ``None`` 且 name='torch' → CPU 语义，并自动调用 torch 线程调优；
        - ``None`` 且 name='gpu'/'cuda' → 自动要求 CUDA 可用并设 device='cuda'；
        - 以 ``'cpu'`` 开头的字符串同样触发布程线程调优；
        - 其余（如 ``'cuda'``/``'cuda:0'``/torch.device）原样交给
          ``_torch_backend.set_device``。

    关键步骤
    --------
    1. 归一化 ``name_lower = name.lower()``；
    2. ``'numpy'``：后端置 numpy、清空 ``_TORCH_DEVICE``；
    3. ``'cupy'``：尝试 import cupy，成功则设为后端并清空 torch 设备，失败抛
       ImportError（含 pip install cupy 提示）；
    4. ``'torch'/'gpu'/'cuda'``：
       a. 延迟导入 ``._torch_backend``（内部 import torch），失败包装为带
          ``pip install torch`` 提示的 ImportError；
       b. 别名且 device=None 时检查 CUDA，不可用则抛 ImportError，可用则
          device='cuda'；
       c. 若 device 为 None 或以 ``'cpu'`` 开头，尝试把 torch 线程数限制到
          ``min(os.cpu_count() or 4, 8)``（失败静默忽略）；
       d. 设置后端模块/名称/设备，并调用 ``tb.set_device(device)`` 同步适配层；
    5. 其他名称抛 ``ValueError`` 列出三种合法后端。

    Notes
    -----
    - 修改 ``_CURRENT_BACKEND``/``_BACKEND_NAME``/``_TORCH_DEVICE`` 三个模块
      全局变量，属于进程级状态，非线程安全；
    - 切到 numpy/cupy 时不会调用 ``tb.set_device(None)``，因此适配层内部旧设备
      可能保留，但重新切回 torch 时会被本函数再次设置；
    - torch 的 `complex` 全局精度不在此函数中重置；需要时单独调用
      :func:`set_precision`；
    - CPU 调优只在未指定 CUDA device 时生效，CUDA 路径不做线程数限制；
    - cupy 分支使用 ``import cupy as cp`` 并直接存模块对象；后续调用方通过
      ``backend.<numpy-like fn>`` 使用。
    """
    global _CURRENT_BACKEND, _BACKEND_NAME, _TORCH_DEVICE

    # 后端名大小写不敏感；先统一小写再分支。
    name_lower = name.lower()
    if name_lower == 'numpy':
        _CURRENT_BACKEND = np
        _BACKEND_NAME = 'numpy'
        _TORCH_DEVICE = None
    elif name_lower == 'cupy':
        try:
            import cupy as cp
            _CURRENT_BACKEND = cp
            _BACKEND_NAME = 'cupy'
            _TORCH_DEVICE = None
        except ImportError:
            raise ImportError(
                "CuPy is not installed. Install with: pip install cupy")
    elif name_lower in ('torch', 'gpu', 'cuda'):
        try:
            # 延迟导入 torch 适配模块：无 torch 环境仅在使用 torch 后端时才报错。
            from . import _torch_backend as tb
        except ImportError as error:
            raise ImportError(
                'The torch backend needs PyTorch; install it with '
                '`pip install "pyqcd[torch]"` or `pip install torch`.'
            ) from error
        # 'gpu'/'cuda' 别名且未显式指定设备：要求 CUDA 可用，否则提示改用 CPU。
        if name_lower != 'torch' and device is None:
            if not tb.torch.cuda.is_available():
                raise ImportError(
                    "CUDA not available; use set_backend('torch', device='cpu')")
            device = 'cuda'
        if device is None or str(device).startswith('cpu'):
            # CPU 后端自动线程调优：8 线程最优（16 线程过度并行反而慢 ~40%）
            try:
                import os as _os
                tb.torch.set_num_threads(min(_os.cpu_count() or 4, 8))
            except Exception:
                pass
        _CURRENT_BACKEND = tb
        _BACKEND_NAME = 'torch'
        _TORCH_DEVICE = device
        # 同步 torch 适配层的全局默认设备（后续新建张量据此分配）。
        tb.set_device(device)
    else:
        raise ValueError(
            f"Unknown backend '{name}'. Choose 'numpy', 'cupy' or 'torch'.")


def get_backend():
    """Return the current backend module (numpy, cupy or torch adapter).

    Returns
    -------
    module
        The current backend module. All array creation should use
        ``backend.zeros()``, ``backend.asarray()``, etc.

    目的
    ----
    供所有子包取得当前生效的数组后端接口，避免在物理代码中写死后端类型。

    参数
    ----
    无。

    返回
    ----
    module
        - 初始化默认：``numpy`` 模块；
        - ``set_backend('cupy')`` 后：cupy 模块；
        - ``set_backend('torch')`` 后：``pyqcd.tools._torch_backend`` 适配模块
          （暴露 numpy-like 的 zeros/asarray/einsum/linalg 等）。

    异常
    ----
    不抛出。

    Notes
    -----
    - 返回的是**模块对象**而非数组；调用方使用 ``backend.zeros(shape)``、
      ``backend.asarray(arr)`` 等函数。
    - 不要假设返回对象与 numpy 完全同签名；torch 适配层对多数 numpy 签名做了
      包装，特殊差异请参考 ``_torch_backend`` 文档。
    - 本函数不执行任何类型转换，也不检查后端是否真正可用（如 CUDA 设备在线）。
    """
    return _CURRENT_BACKEND


def get_backend_name():
    """Return the current backend name as a string
    ('numpy', 'cupy' or 'torch').

    目的
    ----
    让调用方在需要后端特化分支时（如 torch 精度同步、GPU 内存清理、`device`
    语义差异）按名称判断，而不必对模块对象做类型比较。

    参数
    ----
    无。

    返回
    ----
    str
        当前后端标签：``'numpy'``、``'cupy'`` 或 ``'torch'``。注意别名
        ``'gpu'``/``'cuda'`` 归一化后也返回 ``'torch'``。

    异常
    ----
    不抛出。

    Notes
    -----
    - 初始默认值为 ``'numpy'``（模块加载时 ``_BACKEND_NAME='numpy'``）；
    - 与 ``get_backend()`` 同步更新，仅在 ``set_backend`` 内修改。
    """
    return _BACKEND_NAME


def get_torch_device():
    """Return the device configured for the torch backend (None = CPU).

    目的
    ----
    查询全局 torch 设备配置，供 I/O 读取函数（如
    ``readin_eigvecs_gpu``/``readin_eigvecs_tensor``）决定新张量应落到哪个
    设备，以及 GPU 同步/显存清理逻辑判断是否为 CUDA。

    参数
    ----
    无。

    返回
    ----
    object or None
        ``set_backend('torch', device=...)`` 传入的设备值（字符串
        ``'cuda'``/``'cuda:0'``/``'cpu'`` 或 ``torch.device``），或 ``None``
        表示 CPU。当前后端不是 torch 时通常也为 ``None``。

    异常
    ----
    不抛出。

    Notes
    -----
    - 返回的是配置值而非解析后的 ``torch.device``；调用方需自行比较字符串前缀
      （如 ``str(device).startswith('cuda')``）；
    - 该状态与 ``_torch_backend.get_device()`` 在本模块 ``set_backend`` 中同步，
      但外部直接调用 ``_torch_backend.set_device`` 不会回写本变量。
    """
    return _TORCH_DEVICE


def set_precision(complex_dtype):
    """Switch the global complex precision for the torch backend.

    Parameters
    ----------
    complex_dtype : str
        ``'complex64'`` or ``'complex128'``.

    目的
    ----
    切换 PyTorch 适配层的全局复数默认精度：影响后续 ``dtype='complex'`` /
    Python 复数序列 / 复杂输入转换生成张量的 dtype，以及部分计算结果的
    精度。numpy/cupy 后端不受影响（它们原生使用 complex128）。

    参数
    ----
    complex_dtype : str or np.dtype or torch.dtype
        接受 ``'complex64'``/``'complex128'``（以及 numpy 拼写
        ``np.complex64``/``np.complex128``、torch.complex64/128），由
        ``_torch_backend.set_precision`` 校验并设置对应 real dtype。

    返回
    ----
    None

    异常
    ----
    ValueError
        由 ``_torch_backend.set_precision`` 对未知精度标签抛出；
    ImportError
        导入 ``_torch_backend``（即 PyTorch）失败时向上传播。

    Notes
    -----
    - 此函数延迟 import ``_torch_backend``，即使当前是 numpy 后端也可预先
      设置 torch 精度（会加载 torch）；如需避免加载，请先切换后端再调用；
    - 不检查当前后端名称，因此跨后端调用是幂等但可能触发 torch 导入；
    - 管线中 ``complex64`` 对应用户精度参数（如 ``_steps`` 中调用本函数同步
      torch 精度），保证 GPU/CPU 张量 dtype 一致。
    """
    from . import _torch_backend as tb
    tb.set_precision(complex_dtype)


def get_precision():
    """Return the current complex precision ('complex64'/'complex128').

    目的
    ----
    报告当前生效的复数精度标签，供日志、缓存契约与调用方决策使用。

    参数
    ----
    无。

    返回
    ----
    str
        - 当前后端非 torch（numpy/cupy）：恒为 ``'complex128'``（按源码约定，
          即使外部手动构造了 complex64 numpy 数组也不追踪）；
        - 当前后端 torch：委托 ``_torch_backend.get_precision()``，返回
          ``'complex64'`` 或 ``'complex128'``。

    异常
    ----
    ImportError
        torch 后端下延迟导入 ``_torch_backend`` 失败时（通常不会发生，因为已
        切换到 torch 说明该模块已成功加载）。

    Notes
    -----
    - numpy/cupy 分支不导入 ``_torch_backend``，保持轻量且无 torch 依赖；
    - 返回值与 ``set_precision`` 是对偶接口；管线将 `precision` 字符串写入
      运行配置/缓存 contract，请勿返回大小写或布尔等非规范值。
    """
    if _BACKEND_NAME != 'torch':
        return 'complex128'  # numpy/cupy native complex128
    from . import _torch_backend as tb
    return tb.get_precision()
