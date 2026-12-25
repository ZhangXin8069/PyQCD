"""
PyTorch Backend Adapter for pyqcd
=================================

Provides a numpy-like array API backed by PyTorch so that existing pyqcd
modules written against ``get_backend()`` (numpy/cupy) run unchanged on
torch tensors, on CPU or CUDA GPU.

Design (mirrors ``pyqcu.cann``):
- Every array-taking function auto-converts numpy/cupy arrays and Python
  sequences into torch tensors (zero-copy for numpy, via
  ``torch.as_tensor``) — old code passing numpy data keeps working.
- numpy-style signatures are wrapped where torch differs:
  ``roll(x, shifts, axis=)``, ``transpose(x, axes)``, ``take(x, ind, axis=)``,
  ``eye(n, dtype=)``, ``zeros(shape, dtype=)``, ``sum(x, axis=)`` ...
- ``torch.Tensor`` methods ``transpose``/``astype``/``.T``/``get`` are patched
  (idempotently) to numpy semantics.
- Global precision switch: ``set_precision('complex64'|'complex128')``
  controls the default complex dtype for new arrays created with the
  numpy shorthand ``dtype='complex'``.

中文说明（模块级）
------------------
1. 模块定位
   ``pyqcd.tools._torch_backend`` 是 ``pyqcd.tools`` 的 PyTorch 后端适配层：
   向 PyQCD 其余模块（以 numpy/cupy API 编写）暴露一套 numpy-like 模块级
   函数与命名空间（数组创建、einsum、transpose/roll/take、linalg 子集等），
   使同一套物理代码可以通过 ``set_backend('torch', device=...)`` 在 CPU 或
   CUDA GPU 上运行。它同时补丁 ``torch.Tensor`` 的方法/运算符，使
   ``x.transpose(...)``/``x.astype(...)``/``x.get()``/``x.T``/``x.repeat(...)``
   以及二进制运算具有 numpy/旧 cupy 语义。

2. 背景与算法/约定
   - 全局状态：``_GLOBAL_COMPLEX_DTYPE``（默认 torch.complex128）、
     ``_GLOBAL_REAL_DTYPE``（默认 torch.float64）、``_GLOBAL_DEVICE``
     （None=CPU 或 torch 设备）。``set_precision('complex64'|'complex128')``
     同步改复数与实数默认 dtype；``set_device`` 设定默认设备。
   - dtype 解析（``_resolve_dtype``）：支持 torch.dtype、numpy dtype 类、
     numpy 标量类型、字符串（'complex'/'complex128'/'float64'/'double'/
     'float'/'int64'/'bool' 等）；``dtype='complex'`` 或 Python ``complex``
     解析为当前全局复数精度；``None`` 回退默认 real dtype（float64）。
     ``to_numpy_dtype`` 反向映射 torch→numpy 供 I/O 使用（未知默认
     complex128）。
   - 自动转换（``_tensorize``/``_autoconv``）：所有数组参数与非常规 kwargs
     会经 ``_tensorize`` 转 torch：numpy 数组走零拷贝 ``torch.from_numpy``
     （保留其显式 dtype）、cupy 风格对象（有 shape/get 且非 ndarray）取
     ``.get()`` 再转、list/tuple 若全是 tensor/ndarray 则先转 numpy 堆叠
     再 from_numpy（避免 torch.as_tensor 不支持混合列表），否则
     ``torch.as_tensor`` 后复数按全局精度、float32 提升到 float64；标量/
     字符串/None/已有 torch.Tensor 原样保留。``_NON_ARRAY_KW`` 列出的关键
     字（axis/dtype/device/keepdims 等）不做 tensorize。
   - 补丁机制（模块导入时调用一次 ``_patch_tensor()``，幂等）：
     ``torch.Tensor.transpose/astype/get/repeat/.T`` 及 13 个二元运算符
     （add/radd/sub/rsub/mul/rmul/truediv/rtruediv/matmul/rmatmul/pow/rpow）
     替换为 numpy/混合类型安全版本；混合 numpy 标量/数组参与运算时经
     ``_tensorize`` 转换，避免 torch 默认把 complex64 提升为 complex128 破坏
     精度切换。
   - 签名差异包装：``roll(x, shifts, axis=)``翻译为 torch dims；``transpose``
     支持无参反转、2 轴快速路径、任意多轴 permute；``take`` 支持负索引；
     ``broadcast_to`` 只 tensorize 数据参数（shape tuple 不做张量转换）；
     ``zeros/ones/empty/full/eye/arange/linspace`` 接收 numpy 风格 dtype 并
     支持复数 arange/linspace（借实数构造再 to(complex)）；``sum/mean/std/
     var`` 支持 axis/dim/keepdims/dtype；``max/min`` 对 tuple/list axis 用
     amax/amin，对单 axis 取 ``.values`` 返回张量而非 (values, indices)；
     ``clip`` 映射 clamp；``maximum`` 将标量 y 转同 dtype/device；``random``
     提供静态 ``random.random(size)`` 兼容接口。
   - linalg 子命名空间（``linalg`` 实例）提供 det/inv/svd/qr/norm/eigvalsh/
     eigh 的 numpy 风格方法。

3. 主要公开 API 一览（按用途分组，与 ``__all__`` 一致）
   - 全局设置：``set_precision``/``get_precision``/``complex_dtype``/
     ``real_dtype``/``set_device``/``get_device``。
   - 转换：``asarray``/``array``/``asnumpy``/``astype``/``to_numpy_dtype``。
   - 创建：``zeros``/``ones``/``empty``/``full``/``zeros_like``/``ones_like``/
     ``empty_like``/``eye``/``arange``/``linspace``/``identity``/``random``。
   - 结构/张量操作：``einsum``/``roll``/``transpose``/``swapaxes``/``meshgrid``/
     ``stack``/``concatenate``/``take``/``broadcast_to``/``flip``/``expand_dims``/
     ``squeeze``/``reshape``/``matmul``/``dot``/``vdot``/``diag``/``tril``/
     ``trace``/``append``。
   - 逐元素/归约：``abs``/``real``/``imag``/``conj``/``exp``/``sqrt``/``log``/
     ``where``/``isfinite``/``allclose``/``max``/``min``/``amax``/``amin``/
     ``sum``/``mean``/``std``/``var``/``argmax``/``argmin``/``cos``/``sin``/
     ``arccos``/``isnan``/``clip``/``maximum``/``argwhere``。
   - 命名空间：``torch``（原始库）、``np``（numpy）、``linalg``；常量 ``pi``。

4. 数据流 / 上下游
   上游：``pyqcd.tools._backend.set_backend('torch')`` 将其作为
   ``_CURRENT_BACKEND`` 并调用 ``set_device``；``set_precision`` 同步全局
   精度。下游：所有通过 ``get_backend()`` 的物理/IO 代码在 torch 后端下
   调用本模块函数；``pyqcd.tools._io.readin_eigvecs_gpu` 在 torch 后端下
   通过 ``readin_eigvecs_tensor`` 返回 torch.Tensor。模块导入时**立即**
   import torch 并执行 Tensor 补丁（进程级副作用）。

5. 最小使用示例
   ::

       from pyqcd.tools import set_backend, get_backend, set_precision
       set_backend('torch', device='cpu')
       set_precision('complex64')
       b = get_backend()
       x = b.asarray([1+1j, 2-1j])         # dtype complex64（全局精度）
       y = b.einsum('i,i->', x, x)
       print(y, y.dtype, b.asnumpy(y))

   # 也常用作独立适配层：
   # from pyqcd.tools import _torch_backend as tb
   # t = tb.zeros((2, 3), dtype='complex64', device='cuda:0')

6. 注意事项与边界
   - 导入本模块必须安装 PyTorch；无 torch 环境会在 ``import torch`` 处
     抛 ImportError（上层 ``set_backend('torch'/'gpu'/'cuda')`` 会捕获并
     包装提示安装方式）。
   - 全局状态（精度/设备）是模块级变量，非线程安全；多进程各自独立。
   - 补丁在 import 时立即修改全局 ``torch.Tensor`` 类（幂等标志
     ``_pyqcd_patched``），会影响同进程所有 torch 代码的对应方法/运算语义；
     若与其他库存在全局补丁冲突需知晓。
   - ``_tensorize`` 对 numpy 数组保留原始 dtype（不强制全局精度）；只有
     无 dtype 的 Python 序列/复数才会按全局精度提升/降级。torch 适配层
     ``zeros(dtype='complex')`` 等显式 dtype 才会取全局复数精度，而
     ``zeros(dtype=None)`` 取全局 real dtype（float64/complex64 对应
     float32）。
   - ``torch.asarray``/``torch.tensor`` 部分方法对非 CPU 索引/设备存在限制；
     本层仅做转换与常用函数封装，不保证覆盖 numpy 全部 API。
   - ``asnumpy``/``get`` 对 GPU 张量返回 CPU numpy 副本（detach+cpu）；
     需要保留梯度需调用方自行处理（适配层默认不跟踪梯度语义）。
   - ``tril`` 同时接受 numpy 的 ``k`` 与 torch 风格 ``diagonal``；``take``
     对空索引与负索引做了专门处理；``dot`` 1D×1D 用 torch.dot，其余走
     matmul；``vdot`` 会 flatten 两输入。
   - ``random_random`` 总是构造 float64 再转返回 real（受全局 real dtype
     影响），没有 seed 参数/全局 seed 管理，需要可复现请在调用方设
     ``torch.manual_seed``。
   - ``einsum`` 只透传 torch.einsum，路径优化由 torch 内部决定；若输入含
     numpy 数组由 ``_autoconv`` 自动转张量。
"""

import functools
import math
import numpy as np
import torch

__all__ = [
    "torch", "np", "set_precision", "get_precision", "complex_dtype",
    "real_dtype", "set_device", "get_device", "asarray", "array",
    "zeros", "ones", "empty", "full",
    "zeros_like", "ones_like", "empty_like", "eye", "arange", "linspace",
    "einsum", "roll", "transpose", "swapaxes", "meshgrid", "stack",
    "concatenate", "take", "broadcast_to", "flip", "expand_dims",
    "squeeze", "reshape", "matmul", "dot", "vdot", "diag", "tril", "trace",
    "abs", "real", "imag", "conj", "exp", "sqrt", "log", "where",
    "isfinite", "allclose", "amax", "amin", "max", "min", "sum", "mean",
    "std", "var", "argmax", "argmin", "asnumpy", "astype", "pi",
    "linalg",
]

# ═══════════════════════════════════════════════════════════════════
# Global precision state
# ═══════════════════════════════════════════════════════════════════

_GLOBAL_COMPLEX_DTYPE = torch.complex128
_GLOBAL_REAL_DTYPE = torch.float64
_GLOBAL_DEVICE = None   # None = CPU


def set_device(device):
    """Set the default device for new tensors (e.g. 'cuda:0').

    目的
    ----
    设置 torch 适配层后续新张量/转换的默认设备；``pyqcd.tools._backend.
    set_backend('torch', device=...)`` 在切换后端时同步调用本函数（设备
    字符串或 torch.device；``None`` 表示 CPU 默认）。

    参数
    ----
    device : str, torch.device, or None
        目标设备（如 ``'cpu'``、``'cuda'``、``'cuda:0'``）；``None`` 清空
        默认设备（CPU 路径）。

    返回
    ----
    None

    异常
    ----
    不抛出（不校验设备可字符串）；非法设备在后续张量创建/迁移时才由 torch
    报错。

    Notes
    -----
    - 只改模块全局 ``_GLOBAL_DEVICE``，不迁移已存在张量；
    - 与 ``_backend._TORCH_DEVICE`` 是两个独立变量，由 ``set_backend``
      负责同步两者；直接调用本函数只影响适配层内部创建逻辑；
    - 线程不安全（全局状态）。
    """
    global _GLOBAL_DEVICE
    _GLOBAL_DEVICE = device


def get_device():
    """返回适配层当前默认设备（``None`` 表示 CPU 路径）。

    目的
    ----
    供模块内部（如 ``random_random``）与外部读取当前全局 torch 默认设备
    配置。

    参数
    ----
    无。

    返回
    ----
    object or None
        ``set_device`` 最后设置的值（字符串/torch.device/None）。

    异常
    ----
    不抛出。

    Notes
    -----
    与 ``pyqcd.tools._backend.get_torch_device()`` 镜像但独立存储；通过
    ``set_backend`` 切换时两者同步。只读，不解析/校验设备。
    """
    return _GLOBAL_DEVICE


def _dev(device=None):
    """解析本次调用应使用的设备：显式参数优先，否则全局默认。

    目的
    ----
    统一各数组创建/转换函数的设备回落规则，避免重复写
    ``device if device is not None else _GLOBAL_DEVICE``。

    参数
    ----
    device : str, torch.device, or None, optional
        调用方显式指定的设备；``None`` 时使用 ``_GLOBAL_DEVICE``。

    返回
    ----
    object or None
        解析后的设备值（可能仍为 None，表示 torch 默认 CPU 语义）。

    异常
    ----
    不抛出。

    Notes
    -----
    纯内部 helper；不做设备字符串规范化或可用性校验，原样传给 torch。
    """
    return device if device is not None else _GLOBAL_DEVICE


def set_precision(complex_dtype):
    """Set the global complex precision for new arrays.

    Parameters
    ----------
    complex_dtype : str or torch.dtype
        ``'complex64'`` or ``'complex128'`` (numpy spellings accepted).

    目的
    ----
    切换适配层全局复数/实数默认 dtype：当新建数组使用 ``dtype='complex'``
    或 Python 复数序列自动转换时，按本设置决定是 complex64/float32 还是
    complex128/float64；用于 GPU 管线 complex64 精度切换。

    参数
    ----
    complex_dtype : str, np.dtype/type, or torch.dtype
        允许值：
        - ``'complex64'`` / ``np.complex64`` / ``torch.complex64`` →
          ``_GLOBAL_COMPLEX_DTYPE=torch.complex64``，
          ``_GLOBAL_REAL_DTYPE=torch.float32``；
        - ``'complex128'`` / ``np.complex128`` / ``torch.complex128`` →
          complex128 / float64；
        其它值抛 ValueError。

    返回
    ----
    None

    异常
    ----
    ``ValueError``：未知精度标签，错误消息列出合法选择。

    Notes
    -----
    - 同时调整 real dtype，使复数运算中的实数默认（如 ``real()``、部分 torch
      运算）与复数精度匹配（complex64 配 float32，complex128 配 float64）；
    - 不转换已有张量 dtype，也不修改 numpy/cupy 全局（numpy 无此机制）；
    - 传入 numpy 标量类型时依赖 ``in`` 元组相等匹配（np.complex64 ==
      torch.complex64 可能触发 dtype 比较，通常为 False；推荐使用字符串或
      torch dtype）；
    - 线程不安全。
    """
    global _GLOBAL_COMPLEX_DTYPE, _GLOBAL_REAL_DTYPE
    if complex_dtype in ('complex64', np.complex64, torch.complex64):
        _GLOBAL_COMPLEX_DTYPE = torch.complex64
        _GLOBAL_REAL_DTYPE = torch.float32
    elif complex_dtype in ('complex128', np.complex128, torch.complex128):
        _GLOBAL_COMPLEX_DTYPE = torch.complex128
        _GLOBAL_REAL_DTYPE = torch.float64
    else:
        raise ValueError(
            f"Unknown precision '{complex_dtype}'. "
            "Choose 'complex64' or 'complex128'.")


def get_precision():
    """Return the current complex precision ('complex64'/'complex128').

    目的
    ----
    报告当前适配层全局复数默认精度标签，供 ``pyqcd.tools.get_precision``
    转发及日志/缓存契约使用。

    参数
    ----
    无。

    返回
    ----
    str
        若 ``_GLOBAL_COMPLEX_DTYPE == torch.complex64`` 返回 ``'complex64'``，
        否则返回 ``'complex128'``（归一化标签，不返回 torch dtype 对象）。

    异常
    ----
    不抛出。

    Notes
    -----
    判断依赖全局变量等于 complex64；即便外部篡改成其他复 dtype 也只报
    complex128。与 ``set_precision`` 成对。
    """
    return 'complex64' if _GLOBAL_COMPLEX_DTYPE == torch.complex64 \
        else 'complex128'


def complex_dtype():
    """返回当前全局复数默认 torch.dtype（complex64 或 complex128）。

    目的
    ----
    将 ``_GLOBAL_COMPLEX_DTYPE`` 暴露给适配层/外部，方便以 dtype 对象
    （而非字符串）构造张量或做 dtype 比较。

    参数
    ----
    无。

    返回
    ----
    torch.dtype
        当前全局复数类型：``torch.complex64`` 或 ``torch.complex128``。

    异常
    ----
    不抛出。

    Notes
    -----
    直接返回全局引用；``set_precision`` 会改变它的值，调用处不要在模块
    导入时缓存结果。
    """
    return _GLOBAL_COMPLEX_DTYPE


def real_dtype():
    """返回当前全局实数默认 torch.dtype（float32 或 float64）。

    目的
    ----
    暴露与当前复数精度配套的实数默认类型（``_GLOBAL_REAL_DTYPE``），供
    需要生成同精度实张量（例如随机数/实部构造）的逻辑使用。

    参数
    ----
    无。

    返回
    ----
    torch.dtype
        ``torch.float32``（complex64 模式）或 ``torch.float64``
        （complex128 模式）。

    异常
    ----
    不抛出。

    Notes
    -----
    由 ``set_precision`` 与复数 dtype 同步更新；直接读取全局量，不复制。
    """
    return _GLOBAL_REAL_DTYPE


# ═══════════════════════════════════════════════════════════════════
# dtype mapping (numpy <-> torch)
# ═══════════════════════════════════════════════════════════════════

_NP_TO_TORCH = {
    np.float32: torch.float32, np.float64: torch.float64,
    np.complex64: torch.complex64, np.complex128: torch.complex128,
    np.int32: torch.int32, np.int64: torch.int64,
    np.bool_: torch.bool,
}

_TORCH_TO_NP = {v: k for k, v in _NP_TO_TORCH.items()}
_TORCH_TO_NP.update({torch.float16: np.float16, torch.int16: np.int16})


def _resolve_dtype(dtype, default=None):
    """Map numpy dtype / str / torch dtype to a torch dtype.

    The numpy shorthand ``'complex'`` (and ``complex``) resolves to the
    global precision. ``None`` falls back to ``default`` (torch.float64).

    目的
    ----
    把 numpy 风格 dtype 参数统一解析为 torch.dtype，供本模块所有数组创建/
    转换函数使用；是支持 ``dtype='complex'`` 跟随全局精度的核心逻辑。

    参数
    ----
    dtype : None, torch.dtype, numpy dtype/type, type, or str
        目标类型描述：
        - ``None`` → 返回 ``default``（若 None 则全局 real dtype）；
        - 已是 ``torch.dtype`` → 原样返回；
        - Python ``complex`` 或字符串 ``'complex'`` → 全局复数 dtype；
        - ``np.dtype`` 实例 → 取其 ``.type`` 再查 ``_NP_TO_TORCH``；
        - numpy 标量类型（np.float64、np.complex64 等）→ 映射表；
        - 字符串（不区分大小写，去掉 ``'np.'`` 前缀）：
          'float64'/'double'/'float'→float64（注意 'float' 映射 float64 而非
          真实精度，与全局 real dtype 不联动）、'float32'→float32、
          'complex128'/'complex'→**全局复数 dtype**（注意！显式
          'complex128' 字符串也被映射为全局复数 dtype，这是源码实现细节）、
          'complex64'→torch.complex64、'int64'/'long'/'int'→int64、
          'int32'→int32、'bool'→torch.bool；
    default : torch.dtype or None, optional
        ``dtype=None`` 时的回退值；仍为 None 则用 ``_GLOBAL_REAL_DTYPE``。

    返回
    ----
    torch.dtype
        解析后的 PyTorch dtype。

    异常
    ----
    - ``TypeError``：无法识别的 dtype 值/字符串（消息含 repr）；
    - 某些不可比较对象在 ``dtype == 'complex'`` 处可能抛异常（如 numpy
      数组输入）或产生歧义，调用方应传标量类型。

    Notes
    -----
    - ``_NP_TO_TORCH`` 只列 float32/float64/complex64/complex128/int32/
      int64/bool_ 八种；其它 numpy 类型（float16/uint8 等）落到字符串分支
      后可能抛 TypeError（除非已是 torch.dtype 传入）；
    - 字符串表里 ``'complex128': _GLOBAL_COMPLEX_DTYPE`` 与
      ``'complex': _GLOBAL_COMPLEX_DTYPE`` 相同，均跟随 set_precision，
      意味着全局设为 complex64 时显式传 'complex128' 字符串仍得 complex64；
      若需强制 complex128 请传 torch.complex128 或 np.complex128；
    - ``'float': torch.float64`` 固定 float64，不随全局 real dtype（即使
      complex64 模式下全局 real=float32）。
    """
    if dtype is None:
        return default if default is not None else _GLOBAL_REAL_DTYPE
    if isinstance(dtype, torch.dtype):
        return dtype
    # Python complex 或字符串 'complex' → 跟随全局复数精度
    if dtype is complex or dtype == 'complex':
        return _GLOBAL_COMPLEX_DTYPE
    if isinstance(dtype, np.dtype):
        dtype = dtype.type
    if dtype in _NP_TO_TORCH:
        return _NP_TO_TORCH[dtype]
    if isinstance(dtype, str):
        s = dtype.lower().replace('np.', '')
        # 字符串别名表（注意 complex128 与 complex 都指向全局复杂 dtype）
        table = {
            'float64': torch.float64, 'float32': torch.float32,
            'double': torch.float64, 'float': torch.float64,
            'complex128': _GLOBAL_COMPLEX_DTYPE,
            'complex64': torch.complex64,
            'complex': _GLOBAL_COMPLEX_DTYPE,
            'int64': torch.int64, 'int32': torch.int32,
            'long': torch.int64, 'int': torch.int64,
            'bool': torch.bool,
        }
        if s in table:
            return table[s]
    raise TypeError(f"Unsupported dtype: {dtype!r}")


def to_numpy_dtype(dtype):
    """Map a torch dtype back to the closest numpy dtype (for IO).

    目的
    ----
    在需要把 torch 张量写出（HDF5/ASCII/或跨后端）时，将 torch.dtype 转为
    对应 numpy dtype；未知 torch dtype（如 bfloat16/float16 未映射）回退
    ``np.complex128``。

    参数
    ----
    dtype : torch.dtype or numpy dtype-like
        待转换类型。若为 torch.dtype，查 ``_TORCH_TO_NP``；否则交给
        ``np.dtype(dtype)`` 规范化（如 numpy dtype、字符串、标量类型）。

    返回
    ----
    numpy.dtype
        对应 numpy dtype。已知映射：float32↔float32、float64↔float64、
        complex64↔complex64、complex128↔complex128、int32↔int32、
        int64↔int64、bool↔bool_，以及 float16/int16（在
        ``_TORCH_TO_NP.update`` 补充）。

    异常
    ----
    - ``TypeError``：非 torch.dtype 且不可被 ``np.dtype`` 解析的对象。

    Notes
    -----
    - 未知 torch.dtype 静默回退 complex128 是保守但不精确的策略（可能把
      bfloat16 误标为 complex128），调用方若使用非常规 torch dtype 应显式
      转换；
    - 反向映射由模块初始化时 ``{v:k}`` 生成，torch dtype 可哈希。
    """
    if isinstance(dtype, torch.dtype):
        return _TORCH_TO_NP.get(dtype, np.complex128)
    return np.dtype(dtype)


# ═══════════════════════════════════════════════════════════════════
# Auto-conversion helper (numpy/cupy input -> torch tensor)
# ═══════════════════════════════════════════════════════════════════

# kwargs that must NOT be tensorized (scalars / config)
_NON_ARRAY_KW = {
    'dtype', 'device', 'keepdims', 'keepdim', 'axis', 'dim', 'dims',
    'axis1', 'axis2', 'indexing', 'rtol', 'atol', 'equal_nan',
    'n', 'm', 'k', 'diagonal', 'num', 'start', 'stop', 'step',
    'full_matrices', 'compute_uv', 'mode', 'ord', 'fill_value', 'shifts',
}


def _tensorize(x):
    """Convert numpy arrays / cupy arrays / sequences to torch tensors.

    Scalars, strings and existing torch tensors pass through unchanged.
    - numpy arrays keep their explicit dtype (e.g. astype('complex64') is
      respected — the global precision only applies to dtype-less input);
    - Python sequences of complex follow the global precision
      (``set_precision``); Python lists of floats follow numpy semantics
      (float64).

    目的
    ----
    适配层的核心桥接：把 numpy/cupy/混合 Python 容器统一转成 torch.Tensor，
    保证原有按 numpy 习惯写调用参数（numpy 数组、标量、列表）的物理代码在
    torch 后端可无改动运行。

    参数
    ----
    x : object
        任意输入：torch.Tensor、numpy.ndarray、cupy 风格数组（有 ``get`` 与
        ``shape`` 且非 ndarray）、list/tuple、Python 标量/None/str/其它对象。

    返回
    ----
    object
        - 已是 torch.Tensor：原样返回（不复制/不改 dtype/设备）；
        - None/str/bool/int/float/complex：原样返回（Python 标量不转张量）；
        - cupy 风格对象：先 ``x.get()`` 转 numpy 再 from_numpy；
        - numpy.ndarray：``torch.from_numpy`` 零拷贝共享内存（保留原 dtype，
          如 complex64 保持 complex64，不被全局精度覆盖）；
        - list/tuple 且元素全为 torch.Tensor/np.ndarray：逐个（torch 先
          detach/cpu/numpy）后 ``np.asarray`` 堆叠，再 from_numpy（处理
          ``[gamma(1), gamma(2)]`` 等混合列表，torch.as_tensor 不支持该形态）；
        - 其它 list/tuple：``torch.as_tensor(x)``；若结果为复数则转
          ``_GLOBAL_COMPLEX_DTYPE``，若 dtype==float32 则提升到 torch.float64
          （对标 numpy 默认浮点/复数 double 语义）；其它 dtype（int/bool 等）
          不调整；
        - 其它无法识别对象：原样返回（由下游 torch 函数报错）；
        - 最后：若 ``_GLOBAL_DEVICE`` 非 None，把得到的张量搬到该设备。

    异常
    ----
    - ``torch.from_numpy`` 不支持负 stride 的 numpy 数组或某些非原生 dtype
      时抛 ValueError/TypeError；
    - 列表元素混合类型/不规则嵌套在 ``np.asarray`` 或 ``torch.as_tensor``
      抛 ValueError/RuntimeError；
    - 设备迁移失败（CUDA 不可用等）抛 RuntimeError；
    - cupy 风格对象的 ``.get()`` 异常向上传播。

    Notes
    -----
    - 对 numpy 数组明确**保留其 dtype**（docstring 约定）；全局精度只作用于
      无 dtype 的 Python 序列/标量组合；
    - Python 列表含 float32 会被提升 float64（仅针对 as_tensor 结果），这是
      对标 numpy list 默认 float64 的行为；列表含整数/布尔不提升；
    - 空列表 `[]` 走 as_tensor → dtype float32 → 被提升到 float64（空张量
      shape (0,)）；
    - 混合 list（如 `[tensor, np.ndarray]`）走第一分支时要求 **全部**元素都是
      tensor/ndarray，否则 mixed 元素交给 as_tensor 可能报错；
    - 只有 `torch.is_complex(t)` 为真才按全局复数精度转 dtype；
    - 本函数是 `_autoconv` 的逐参数实现，被所有创建/运算包装函数调用，也
      可直接用于手工转换。
    """
    if isinstance(x, torch.Tensor):
        return x
    if x is None or isinstance(x, (str, bool, int, float, complex)):
        return x
    if hasattr(x, 'get') and hasattr(x, 'shape') \
            and not isinstance(x, np.ndarray):     # cupy-style array
        x = x.get()
    if isinstance(x, np.ndarray):
        # numpy 数组零拷贝入 torch，保留其显式 dtype（不套用全局精度）
        t = torch.from_numpy(x)
    elif isinstance(x, (list, tuple)):
        if x and all(isinstance(e, (torch.Tensor, np.ndarray)) for e in x):
            # list of tensors/ndarrays（如 [gamma(1), gamma(2), ...]）：
            # 统一转 numpy 堆叠再入 torch（torch.as_tensor 不支持此形态）
            arrs = [e.detach().cpu().numpy()
                    if isinstance(e, torch.Tensor) else e for e in x]
            t = torch.from_numpy(np.asarray(arrs))
        else:
            t = torch.as_tensor(x)
            # Python 容器无显式 dtype：复数走全局精度；float32 提升 float64
            if torch.is_complex(t):
                t = t.to(_GLOBAL_COMPLEX_DTYPE)
            elif t.dtype == torch.float32:
                t = t.to(torch.float64)
    else:
        return x
    # 统一把转换所得张量放到全局默认设备（None=不搬，留在 CPU）。
    if _GLOBAL_DEVICE is not None:
        t = t.to(_GLOBAL_DEVICE)
    return t


def _autoconv(fn):
    """装饰器：为适配层函数自动张量化位置参数与非配置关键字参数。

    目的
    ----
    让本模块的 numpy-like 函数（如 ``roll``/``transpose``/``take``/``sum``/
    ``mean`` 等）无需在每个函数体内重复写 ``_tensorize``，同时保证对调用方
    透明（用 ``functools.wraps`` 保留 ``__name__``/``__doc__``/签名元数据）。

    参数
    ----
    fn : callable
        被包装函数；其位置参数通常为数组/张量，关键字参数除
        ``_NON_ARRAY_KW`` 集合外也可能为数组/张量（如 ``where(cond,x,y)`` 的
        值参数、``maximum(x,y)`` 的 y）。

    返回
    ----
    callable
        包装函数 ``wrapper(*args, **kwargs)``：先把所有位置参数
        ``_tensorize``；再把 kwargs 中键不在 ``_NON_ARRAY_KW`` 的值
        ``_tensorize``，键在集合中的值原样传入；然后调用 ``fn``。

    异常
    ----
    转换阶段的异常由 ``_tensorize`` 抛出；被包装函数自身异常原样传播。

    Notes
    -----
    - ``_NON_ARRAY_KW`` 包含 dtype/device/axis/dim/keepdims/rtol/atol/
      shifts/fill_value/n/m/k 等配置/标量参数，**这些参数即使传入的是数组
      也不会张量化**（例如 ``shifts`` 或 ``axis`` 的 tuple/list）；
    - kwargs 里若存在未被列入 ``_NON_ARRAY_KW`` 但本应为配置的参数（如
      ``diagonal`` 已在集合；一般需维护该集合），可能被误张量化；这是签名
      适配的约定边界；
    - 不处理 *args 的嵌套解包，位置参数逐个张量化，list/tuple 由
      ``_tensorize`` 内部决定保留为标量或堆叠张量。
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        """把位置/非配置关键字参数张量化后调用原函数 ``fn``。

        参数：``*args`` 位置参数逐个 ``_tensorize``；``**kwargs`` 中键不在
        ``_NON_ARRAY_KW`` 的条目张量化，其余原样透传。
        返回：``fn`` 返回值。
        异常：转换异常或 ``fn`` 异常透传。
        """
        args = tuple(_tensorize(a) for a in args)
        nk = {}
        for k, v in kwargs.items():
            # 配置类 kwargs 不张量化，其余（如待计算数组）统一转换。
            nk[k] = v if k in _NON_ARRAY_KW else _tensorize(v)
        return fn(*args, **nk)
    return wrapper


# ═══════════════════════════════════════════════════════════════════
# torch.Tensor numpy-compat patches (idempotent)
# ═══════════════════════════════════════════════════════════════════

def _patch_tensor():
    """幂等地为 ``torch.Tensor`` 打补丁：numpy 方法语义 + 混合运算转换。

    目的
    ----
    让 torch 张量具备 PyQCD 现有 numpy/cupy 风格代码依赖的方法/属性/运算符
    行为，避免每个调用点改写：
    1. 方法补丁：``transpose``（numpy 风格任意轴排列/无参反转/2 轴快速路径）、
       ``astype``（numpy dtype 转换）、``get``（cupy 兼容转 CPU numpy）、
       ``repeat``（numpy repeat_interleave vs torch block repeat 语义分流）、
       ``.T``（属性返回逆序 permute 视图）；
    2. 运算符补丁：13 个二元运算符（含反向）包装为：若右操作数不是
       torch.Tensor，先经 ``_tensorize`` 转 torch（遵循全局复数精度），再调用
       原始 torch 运算，避免 numpy 标量/数组混入时 torch 自动提升到
       complex128 而破坏 complex64 精度切换。

    参数
    ----
    无（操作对象为进程全局 ``torch.Tensor`` 类）。

    返回
    ----
    None

    异常
    ----
    - 若已打过补丁（类属性 ``_pyqcd_patched`` 为真）立即返回，不重复包装；
    - 在给不存在的运算符 setattr 时捕获 AttributeError 跳过（兼容不同 torch
      版本）；其余异常（如在后续 torch 导入失败）不处理。

    关键步骤
    --------
    1. 检查 ``torch.Tensor._pyqcd_patched``，已标记则直接返回（幂等）；
    2. 定义并绑定 ``transpose/astype/get/repeat`` 与 ``T`` property；
    3. 定义 ``_binop(fn)`` 包装器：先判断 ``other`` 类型，非 Tensor 时调用
       ``_tensorize(other)``，然后 ``fn(self, other)``；
    4. 遍历 13 个运算符名，对每个 ``getattr(torch.Tensor,_name)`` 包装后
       ``setattr`` 回去；取不到则跳过；
    5. 设置 ``torch.Tensor._pyqcd_patched = True``。

    Notes
    -----
    - **本函数修改全局 torch.Tensor 类**，同进程内所有 torch 代码都会看到
      修改后的方法/运算符；补丁不可逆（无 unpatch），但幂等不会重复包装；
    - ``transpose`` 支持无参（等价 ``self.T`` 逆序轴）、单 list/tuple 参数、
      两个 int 参数走 torch.transpose（仅 2D 或指定两轴），其它多轴走
      torch.permute；
    - ``repeat`` 带 axis 时使用 ``torch.repeat_interleave``（逐元素重复，
      numpy 语义），不带 axis 时若 repeats 是 tuple/list 用解包
      ``torch.repeat(self, *repeats)``（torch 分轴重复），否则单值
      ``torch.repeat(self, repeats)``（整体张量重复——与 numpy 的扁平重复
      不同，无 axis 时保留 torch 语义）；
    - 补丁在模块导入时末尾立即调用 ``_patch_tensor()``；
    - 继承 torch.Tensor 的子类也共享该类属性补丁。
    """
    if getattr(torch.Tensor, '_pyqcd_patched', False):
        return

    def transpose(self, *axes):
        """numpy-style transpose: ``x.transpose()`` / ``x.transpose(axes)`` /
        ``x.transpose(a, b, ...)`` — arbitrary axis permutation.

        目的：为 torch.Tensor 提供与 numpy 一致的转置语义（不传轴时反转所有
        轴；传一个 tuple/list 视为轴序列；传两个 int 交换对应两轴；多轴用
        permute）。参数：``self`` 为 Tensor；``*axes`` 为轴序列/两轴/空。
        返回：转置后的 Tensor 视图/结果；不原地修改。异常：轴数/轴号非法由
        torch 抛 RuntimeError/IndexError。Notes：此方法由 ``_patch_tensor``
        幂等挂载到全局 torch.Tensor，补丁后所有 torch 代码可见。"""
        if len(axes) == 0:
            # 无参：完全反转轴顺序（等价 numpy .T 语义）
            return torch.permute(self, list(range(self.ndim))[::-1])
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            # 单序列参数视为 axes 列表
            axes = tuple(axes[0])
        if len(axes) == 2:
            # 两轴快速路径：交换指定两维
            return torch.transpose(self, axes[0], axes[1])
        # 其它：任意轴排列
        return torch.permute(self, tuple(axes))

    def astype(self, dtype):
        """numpy-style dtype cast (accepts np dtype / str / torch dtype).

        目的：让 torch.Tensor 支持 numpy 风格 ``.astype``，dtype 经
        ``_resolve_dtype`` 解析（'complex' 跟随全局复数精度）。
        参数：``dtype`` 为 str / numpy dtype / torch.dtype。返回：转换 dtype
        后的 Tensor（同设备；同 dtype 时可能返回自身）。异常：不支持的
        dtype 抛 TypeError。Notes：由 ``_patch_tensor`` 幂等挂载。"""
        return self.to(_resolve_dtype(dtype))

    def get(self):
        """cupy-compat: return the tensor as a numpy array on CPU.

        目的：模拟 cupy.ndarray.get()，把任意设备 torch.Tensor 转为 CPU numpy
        数组（detach 去计算图、cpu 迁移、numpy 转换）。
        参数：无。返回：CPU numpy.ndarray（与张量同值，独立副本）。异常：
        bfloat16 等 numpy 不支持 dtype 可能在 .numpy() 抛 TypeError；CUDA
        迁移错误抛 RuntimeError。Notes：不保留梯度/设备；由 ``_patch_tensor``
        幂等挂载到 torch.Tensor。"""
        return self.detach().cpu().numpy()

    def repeat(self, repeats, axis=None):
        """numpy-style repeat with axis support (element-wise interleave);
        without ``axis`` falls back to torch block repeat semantics.

        目的：带 axis 时提供 numpy.repeat（逐元素重复）语义；不带 axis 时保留
        torch.repeat（整张量/分轴块重复）语义。
        参数：``repeats`` int 或 int 序列/tuple；``axis`` int 或 None。
        返回：重复后的 Tensor（新张量）。异常：轴越界/参数不合法由 torch 抛
        RuntimeError/TypeError。Notes：带 axis → torch.repeat_interleave；
        不带 axis 且 repeats 为 tuple/list → torch.repeat(*repeats)，否则
        torch.repeat(repeats)。由 ``_patch_tensor`` 幂等挂载。"""
        if axis is not None:
            # numpy 语义：沿 axis 逐元素重复 repeats 次
            return torch.repeat_interleave(self, repeats, dim=axis)
        if isinstance(repeats, (tuple, list)):
            # torch 语义：按轴分块重复（参数解包给 torch.repeat）
            return torch.repeat(self, *repeats)
        return torch.repeat(self, repeats)

    # 绑定方法与 .T 属性（.T 用 property 每次按当前 ndim 反转轴）
    torch.Tensor.transpose = transpose
    torch.Tensor.astype = astype
    torch.Tensor.get = get
    torch.Tensor.repeat = repeat
    torch.Tensor.T = property(lambda self: torch.permute(
        self, list(range(self.ndim))[::-1]))

    # Binary ops: numpy operands mixed into torch expressions must be
    # converted through _tensorize (global complex precision), otherwise
    # torch promotes them to complex128 and silently breaks precision
    # switching.
    def _binop(fn):
        """包装一个二元运算符：非 Tensor 右操作数先经 _tensorize 转换。

        参数
        ----
        fn : builtin/function
            原始运算符方法（如 torch.Tensor.__add__ 未绑定函数）。

        返回
        ----
        callable
            ``wrapper(self, other)``：如果 ``other`` 不是 torch.Tensor，先调用
            ``_tensorize(other)``（保留 numpy 数组显式 dtype，Python 复数
            走全局精度；设备迁移到 _GLOBAL_DEVICE），再执行
            ``fn(self, other)``。

        异常
        ----
        转换失败或底层运算符类型不匹配时向上抛 torch/Python 异常。

        Notes
        -----
        只检查右操作数：若 ``other`` 是 numpy 数组会被转到默认设备并保持其
        显式 dtype；若为 Python 复数则按全局复数精度转。反向运算符
        （``__radd__`` 等）中 ``self`` 是 Tensor 实例、``other`` 为另一操作
        数，包装器对非 Tensor 的 ``other`` 做同样转换后调用原方法。
        """
        def wrapper(self, other):
            """若右操作数非 Tensor 先 ``_tensorize``，再执行原二元运算符 ``fn``。

            参数：``self`` 为 Tensor；``other`` 为任意右操作数。
            返回：``fn(self, other)`` 运算结果。
            异常：转换或底层运算异常透传。
            """
            if not isinstance(other, torch.Tensor):
                other = _tensorize(other)
            return fn(self, other)
        return wrapper

    for _name in ('__add__', '__radd__', '__sub__', '__rsub__', '__mul__',
                  '__rmul__', '__truediv__', '__rtruediv__', '__matmul__',
                  '__rmatmul__', '__pow__', '__rpow__'):
        try:
            # 包装并替换原运算符方法；不存在则跳过（兼容 torch 版本差异）
            setattr(torch.Tensor, _name,
                    _binop(getattr(torch.Tensor, _name)))
        except AttributeError:
            pass

    # 幂等标记，避免重复包装（多次 import/重载模块）
    torch.Tensor._pyqcd_patched = True


_patch_tensor()

# ═══════════════════════════════════════════════════════════════════
# Array creation / conversion
# ═══════════════════════════════════════════════════════════════════


def asarray(arr, dtype=None, device=None):
    """Convert to torch tensor. numpy/cupy arrays are auto-converted
    (zero-copy for numpy); Python sequences via ``torch.as_tensor``.
    Complex input without explicit ``dtype`` follows the global precision.

    目的
    ----
    numpy 风格 ``asarray`` 的 torch 实现：把任意输入转成 torch.Tensor，提供
    与 ``numpy.asarray`` 的 dtype/device 参数，供物理代码统一创建数组。

    参数
    ----
    arr : object
        输入数据：torch.Tensor（直接复用，仅按需 dtype/device 转换）、
        numpy.ndarray（零拷贝 from_numpy，保留 dtype；再可选转型/迁移）、
        list/tuple 或 cupy 风格对象（走 ``_tensorize``）、其它标量（如
        Python complex/float/int，走 torch.as_tensor，复数按全局精度）。
    dtype : dtype-like, optional
        目标 dtype；``None`` 不转换（保留输入 dtype/精度规则）；否则用
        ``_resolve_dtype`` 解析后 ``.to``。
    device : str/torch.device, optional
        目标设备；``None`` 时使用全局默认设备 ``_GLOBAL_DEVICE``（若为 None
        则保持张量原设备/CPU，由 ``_dev`` 返回 None 并交给 torch 语义）。

    返回
    ----
    torch.Tensor
        转换后的张量。

    异常
    ----
    - ``torch.from_numpy`` 对非原生/负 stride 数组可能抛 ValueError；
    - 不支持的对象类型交给 ``torch.as_tensor`` 抛 TypeError；
    - 非法 dtype 由 ``_resolve_dtype`` 抛 TypeError；
    - 设备迁移失败抛 RuntimeError。

    算法分支：
    1. 已是 Tensor：直接使用；
    2. numpy.ndarray/list/tuple/cupy 风格：``_tensorize``（保留 numpy 显式
       dtype、复数 Python 序列按全局精度、float32 序列提升 float64、搬到
       全局设备）；
    3. 其它（Python 标量）：``torch.as_tensor``；若输入是 Python complex 或
       结果 is_complex，则转全局复数 dtype；
    4. 若 dtype 非 None，转对应 dtype；
    5. 最后 ``.to(_dev(device))``：显式 device 或全局设备；均为 None 时
       torch 的 `.to(None)` 为无操作（不会报错，保持原设备）。

    Notes
    -----
    - numpy 数组传入时若同时未指定 dtype 且全局精度为 complex64，仍会**保留
      complex128**（零拷贝不转换）；需要跟随全局精度请显式传 dtype='complex'
      或使用 ``zeros/asarray(..., dtype='complex')``；
    - 与 numpy.asarray 不同，对 Python list 转换可能按全局精度/float64 规则
      改 dtype（见 _tensorize）；
    - ``arr`` 是 Tensor 时 ``asarray`` 可能返回原对象（未改 dtype/device 时），
      不是副本；修改结果会影响原 Tensor；
    - 不 detach（保持 autograd 连接）。
    """
    if isinstance(arr, torch.Tensor):
        t = arr
    elif isinstance(arr, (np.ndarray, list, tuple)) or \
            (hasattr(arr, 'shape') and hasattr(arr, 'get')):
        t = _tensorize(arr)
    else:                                   # python scalar (e.g. 1j, 8.0)
        t = torch.as_tensor(arr)
        if isinstance(arr, complex) or torch.is_complex(t):
            t = t.to(_GLOBAL_COMPLEX_DTYPE)
    if dtype is not None:
        t = t.to(_resolve_dtype(dtype))
    # device=None 且全局设备=None 时，torch .to(None) 为 no-op（保持原设备）
    t = t.to(_dev(device))
    return t


def array(arr, dtype=None, device=None):
    """Alias of ``asarray`` (numpy-compat).

    目的：提供 ``numpy.array`` 同名入口，语义完全委托 :func:`asarray`（不复制
    数据、不做 ``copy`` 参数）；供从 numpy 迁移的代码直接调用。

    参数：``arr`` 同 asarray；``dtype``/``device`` 可选。
    返回：torch.Tensor（同 asarray）。
    异常：同 asarray。
    Notes：与 numpy.array 不同不强制复制；若需副本请 ``asarray(...).clone()``。
    """
    return asarray(arr, dtype=dtype, device=device)


def zeros(shape, dtype=None, device=None):
    """返回指定形状的全零 torch.Tensor。

    目的：numpy 风格数组创建接口，供 ``backend.zeros`` 调用；dtype=None 时
    使用全局 real dtype（complex64 模式下为 float32，complex128/默认 float64），
    dtype='complex' 跟随全局复数精度。

    参数
    ----
    shape : int or sequence[int]
        张量形状。
    dtype : dtype-like, optional
        目标 dtype，经 ``_resolve_dtype`` 解析；None→全局 real dtype。
    device : str/torch.device, optional
        目标设备；None→全局设备（None 时 CPU）。

    返回
    ----
    torch.Tensor
        全零张量（位于解析后的 dtype/device）。

    异常
    ----
    形状/dtype/设备非法时由 torch 抛 TypeError/RuntimeError。

    Notes
    -----
    - 默认 dtype 是全局 **real** dtype，不保证 float64（complex64 模式下为
      float32），需要确定 float64 请显式传 dtype='float64' 或 torch.float64；
    - 会分配内存并初始化零。
    """
    return torch.zeros(shape, dtype=_resolve_dtype(dtype), device=_dev(device))


def ones(shape, dtype=None, device=None):
    """返回指定形状的全一张量（numpy 风格）。

    目的：同 :func:`zeros` 的一版本，dtype=None 用全局 real dtype；供掩码/
    初始化/单位构造使用。

    参数：``shape`` 形状；``dtype`` 可选；``device`` 可选。
    返回：torch.Tensor 全 1。
    异常：形状/dtype/设备非法由 torch 抛错。
    Notes：dtype 解析规则同 zeros（None→全局 real dtype；'complex'→全局
    复数精度）；不保留梯度历史。
    """
    return torch.ones(shape, dtype=_resolve_dtype(dtype), device=_dev(device))


def empty(shape, dtype=None, device=None):
    """返回未初始化的 torch.Tensor（numpy 风格）。

    目的：与 ``numpy.empty`` 对应，用于随后完全覆盖写入的缓冲区分配（如
    peram/张量读取临时输出），避免清零开销。

    参数：``shape`` 形状；``dtype`` 可选（None→全局 real dtype）；``device``
    可选。
    返回：torch.Tensor，内容未定义。
    异常：同 torch.empty（非法形状/dtype/device）。
    Notes：内容未初始化，读取前必须全部赋值；不保证与 numpy empty 的数据
    布局/垃圾值一致。
    """
    return torch.empty(shape, dtype=_resolve_dtype(dtype), device=_dev(device))


def full(shape, fill_value, dtype=None, device=None):
    """返回以 ``fill_value`` 填充的 torch.Tensor（numpy 风格）。

    目的：统一构造常量填充数组（如掩码/初值），支持 ``dtype='complex'`` 跟随
    全局精度；供 ``backend.full`` 调用。

    参数
    ----
    shape : int or sequence[int]
        输出形状。
    fill_value : scalar or array-like
        填充值；若为 array-like，torch.full 会按广播/标量要求处理（非标量可能
        报错）。
    dtype : dtype-like, optional
        None 时由全局 real dtype 决定（注意：即使 fill_value 是 complex，
        默认 real dtype 会类型不匹配/报错，应显式 dtype='complex'）。
    device : str/torch.device, optional

    返回：torch.Tensor。
    异常：fill_value 与 dtype 不兼容或形状非法时 torch 抛 RuntimeError/
    TypeError。
    Notes：dtype=None 不根据 fill_value 推断（与 numpy.full 的 dtype 推断
    不同），始终走 `_resolve_dtype(None)`=全局 real dtype。
    """
    return torch.full(shape, fill_value, dtype=_resolve_dtype(dtype),
                      device=_dev(device))


@_autoconv
def zeros_like(x, dtype=None, device=None):
    """返回与 ``x`` 同形（同设备）的全零张量。

    目的：numpy 风格 like 创建函数；自动经 ``_autoconv`` 将 ``x`` 转 torch。
    参数：``x`` 模板张量/数组；``dtype`` 可选（None 保留 x dtype，非 None
    按全局精度规则解析）；``device`` 参数在源码中接收到但**未使用**（未传给
    torch.zeros_like，结果保留 x 所在设备）。
    返回：torch.Tensor，shape 与 x 相同；dtype None 时同 x。
    异常：x 无法转 tensor 或 dtype 非法时抛错。
    Notes：`device` 形参被忽略（torch.zeros_like 默认继承 x.device）；若需指定
    设备请先 `x.to(device)` 或结果 `.to(device)`。
    """
    if dtype is None:
        return torch.zeros_like(x)
    return torch.zeros_like(x, dtype=_resolve_dtype(dtype))


@_autoconv
def ones_like(x, dtype=None, device=None):
    """返回与 ``x`` 同形（同设备）的全一张量。

    目的：与 :func:`zeros_like` 对应；经 ``_autoconv`` 自动张量化 x。
    参数：``x`` 模板；``dtype`` None 保留 x dtype，非 None 解析后覆盖；
    ``device`` 形参同样未使用。
    返回：torch.Tensor 全 1（shape=x.shape）。
    异常：转换/非法 dtype 抛错。
    Notes：`device` 未生效，继承 x 设备；float/复数 x 默认保 dtype。
    """
    if dtype is None:
        return torch.ones_like(x)
    return torch.ones_like(x, dtype=_resolve_dtype(dtype))


@_autoconv
def empty_like(x, dtype=None, device=None):
    """返回与 ``x`` 同形（同设备）的未初始化张量。

    目的：为覆盖式写入提供同形缓冲区；经 ``_autoconv`` 自动张量化 x。
    参数：``x`` 模板；``dtype`` None 保留 x dtype，非 None 解析覆盖；
    ``device`` 形参未使用。
    返回：未初始化 torch.Tensor（shape=x.shape）。
    异常：转换/非法 dtype 抛错。
    Notes：内容未定义必须写满；`device` 创新地被忽略（继承 x 设备）。
    """
    if dtype is None:
        return torch.empty_like(x)
    return torch.empty_like(x, dtype=_resolve_dtype(dtype))


def eye(n, m=None, dtype=None, device=None):
    """返回单位矩阵（或矩形对角矩阵）torch.Tensor。

    目的：numpy 风格 ``eye``；源码接受可选 ``m`` 用于构造 n×m 对角单位阵。
    参数：``n`` 行数；``m`` 可选列数（None 时方阵 n×n）；``dtype`` 可选
    （None→全局 real dtype）；``device`` 可选。
    返回：torch.Tensor，dtype/device 按解析结果。
    异常：n/m 非整数或 dtype 非法由 torch 抛错。
    Notes：dtype=None 是全局 real dtype（complex64 模式下为 float32），需要
    复数单位阵请显式 dtype='complex' 或 'complex128'。
    """
    if m is None:
        return torch.eye(n, dtype=_resolve_dtype(dtype), device=_dev(device))
    return torch.eye(n, m, dtype=_resolve_dtype(dtype), device=_dev(device))


def arange(start, stop=None, step=1, dtype=None, device=None):
    """返回等差数列张量（numpy 风格 ``arange``）。

    目的：模拟 numpy.arange，并支持复数 dtype（torch 原生 arange 不支持复数，
    实现先按同宽度实数序列生成再 ``.to(dt)``，虚部为 0）。

    参数
    ----
    start : number
        若 ``stop`` 为 None，则作为 stop（从 0 开始）；否则为起始值。
    stop : number, optional
        终点（不包含）；None 时 ``stop, start = start, 0``。
    step : number, optional
        步长，默认 1；整除/方向语义由 torch.arange 决定。
    dtype : dtype-like, optional
        None→全局 real dtype（float64 或 complex64 模式下 float32）；复杂
        dtype 走转复数路径。
    device : str/torch.device, optional

    返回
    ----
    torch.Tensor
        一维等差序列；复数 dtype 时实部为实数序列、虚部 0。

    异常
    ----
    - step=0 或不可数值化参数由 torch 抛 RuntimeError/TypeError；
    - dtype 非法由 `_resolve_dtype` 抛 TypeError。

    Notes
    -----
    - 单参数调用 `arange(n)` 表示从 0 到 n-1/步长 1，与 numpy 一致；
    - dtype=None 默认全局 real dtype（默认 float64，但 complex64 模式下
      float32，与 numpy 默认 float64 不同）；
    - 浮点 step 的长度计算与 torch.arange 语义（可能多/少一个端点）与 numpy
      略有差异，边界请显式数值控制。
    """
    if stop is None:
        stop, start = start, 0
    dt = _resolve_dtype(dtype)
    if dt.is_complex:
        # torch 不支持复数 arange：实数构造后转复数（numpy 语义）
        return torch.arange(start, stop, step, dtype=dt.to_real(),
                            device=_dev(device)).to(dt)
    return torch.arange(start, stop, step, dtype=dt,
                        device=_dev(device))


def linspace(start, stop, num=50, dtype=None, device=None):
    """返回 [start, stop] 上等间隔的 ``num`` 个点（numpy 风格）。

    目的：torch 不支持复数 linspace，本函数对复数 dtype 先生成同宽度实数
    线性空间再转复数（虚部 0），与 numpy.linspace 对 complex 的行为一致。

    参数：``start``/``stop`` 起止标量；``num`` 点数默认 50；``dtype`` 可选
    （None→全局 real dtype；复杂 dtype 走实数再转）；``device`` 可选。
    返回：torch.Tensor，shape ``(num,)``。
    异常：num 非整数/负数或 dtype 非法由 torch/解析抛错。
    Notes：与 arange 相同，dtype=None 用全局 real dtype；包含 endpoints；
    数值精度按生成实数 dtype（complex64→float32）决定。
    """
    dt = _resolve_dtype(dtype)
    if dt.is_complex:
        return torch.linspace(start, stop, num, dtype=dt.to_real(),
                              device=_dev(device)).to(dt)
    return torch.linspace(start, stop, num, dtype=dt,
                          device=_dev(device))


# ═══════════════════════════════════════════════════════════════════
# Tensor ops (numpy signatures)
# ═══════════════════════════════════════════════════════════════════

@_autoconv
def einsum(equation, *operands):
    """torch.einsum 的 numpy 风格入口（自动张量化输入）。

    目的
    ----
    供 ``get_backend().einsum(eq, ...)`` 与 ``cached_contract`` 的 torch 路径
    调用；``@_autoconv`` 会先经 ``_tensorize`` 把 numpy/cupy/序列操作数转为
    torch.Tensor（保留 numpy 显式 dtype、Python 复数按全局精度）。

    参数
    ----
    equation : str
        Einstein 求和下标式；注意 torch.einsum 的语法与 numpy/opt_einsum
        大部分兼容，但历史 `...`/部分隐式输出行为可能有差异。
    *operands : array-like
        一个或多个输入张量（经装饰器自动转换）。

    返回
    ----
    torch.Tensor
        收缩结果；路径优化由 torch 内部执行（此函数不做缓存）。

    异常
    ----
    - 下标式语法错误/下标数与操作数不匹配：torch 抛 RuntimeError；
    - 操作数形状不匹配：RuntimeError。

    Notes
    -----
    - 与 ``cached_contract`` 的 opt_einsum 缓存路径不同，本函数每次都交给
      torch.einsum 重新决定路径（torch 内部可能有自己的计划缓存/优化）；
    - equation 是字符串，``@_autoconv`` 的 ``_tensorize`` 对 str 原样返回；
      operands 逐个转换。
    """
    return torch.einsum(equation, *operands)


@_autoconv
def roll(x, shifts, axis=None):
    """numpy 风格 ``roll``，带 axis 映射（torch 用 dims）。

    目的
    ----
    对齐 numpy.roll 参数名 ``axis`` 与 torch.roll 的 ``dims``；供格点平移/
    周期边界滚动。

    参数
    ----
    x : array-like
        输入张量（自动张量化）。
    shifts : int or tuple[int,...]
        滚动位移；可为整数或每轴位移序列。
    axis : int or tuple[int,...] or None, optional
        滚动轴；None 表示先展平后的整体滚动（torch dims=None 语义）。

    返回
    ----
    torch.Tensor
        滚动后的新张量（非原地；输出设备/dtype 随 x）。

    异常
    ----
    - shifts 与 axis 长度不匹配/轴越界：torch 抛 RuntimeError/IndexError；
    - ``_NON_ARRAY_KW`` 包含 ``shifts``，因此以关键字传入时不张量化；
      若以位置参数传入 list/tuple 则会被 ``_tensorize`` 转成整数 Tensor，
      是否被 torch.roll 接受依 torch 版本而定；推荐用关键字传 list/tuple
      或只传标量。

    Notes
    -----
    - 关键字参数名是 ``axis`` 而不是 ``dims``，与 numpy 一致；
    - dims=None 时 torch.roll 行为与 numpy.roll 无 axis 一致（展平滚动）；
    - 实际 torch.roll 支持 Tensor shifts；本层对位置参数会张量化 shifts，
      对关键字不张量化，调用方注意传参形式以保持标量/列表一致性。
    """
    dims = None if axis is None else axis
    return torch.roll(x, shifts, dims=dims)


@_autoconv
def transpose(x, axes=None):
    """numpy 风格 ``transpose``（支持 None / 2 轴 / 任意轴排列）。

    目的
    ----
    统一 numpy.transpose(x, axes) 与 torch 的差异；``axes=None`` 时反转全部
    轴（与 numpy 默认一致）；2 轴时走 ``torch.transpose`` 快路径，多轴用
    ``torch.permute``。

    参数
    ----
    x : array-like
        输入张量（自动张量化）。
    axes : sequence[int] or int or None, optional
        - None：等价逆序 ``list(range(ndim))[::-1]``；
        - 单个 int：被包装成单元素 tuple（随后若 len != 2 走 permute，会因
          轴数不符报错，注意这不是 numpy 合法用法）；
        - tuple/list：可 2 个（交换）或任意长度（permute 全排列）。

    返回
    ----
    torch.Tensor
        转置后的张量视图/结果。

    异常
    ----
    - 轴数/轴索引非法：torch 抛 RuntimeError/IndexError；
    - 若 ``axes`` 被装饰器误转 Tensor，可能在 ``torch.permute`` 处抛
      TypeError（见 Notes）。

    Notes
    -----
    - ``@_autoconv`` 会张量化位置参数与不在 ``_NON_ARRAY_KW`` 的关键字参数，
      而 ``axes`` 不在 ``_NON_ARRAY_KW`` 中：以非 None 的 list/tuple 传入
      （无论位置还是关键字）都会先被 ``_tensorize`` 转成 Tensor，使
      ``isinstance(axes, (tuple, list))`` 判定为假并走 ``(axes,)`` 分支，
      可能令 ``torch.permute`` 报错。这是当前适配层的行为边界；默认
      ``axes=None`` 不受影响，需要显式多轴排列时请确认传参形式。
    - 与 torch.Tensor.transpose 补丁不同，本模块级函数在 2 轴时调用
      torch.transpose、其它走 torch.permute；axes=None 全轴反转。
    """
    if axes is None:
        axes = list(range(x.ndim))[::-1]
    if not isinstance(axes, (tuple, list)):
        axes = (axes,)
    if len(axes) == 2:
        return torch.transpose(x, axes[0], axes[1])
    return torch.permute(x, tuple(axes))


@_autoconv
def swapaxes(x, axis1, axis2):
    """numpy 风格 ``swapaxes``：交换两个轴。

    目的：对应 ``numpy.swapaxes(x, axis1, axis2)``，直接委托 torch.swapaxes
    （支持负轴索引）。
    参数：``x`` 张量；``axis1``/``axis2`` 要交换的轴（int 标量；虽然不在
    ``_NON_ARRAY_KW`` 中，但 ``_tensorize`` 对 int 标量原样返回，因此安全；
    若传 list 则会被转成 Tensor 并可能报错）。
    返回：torch.Tensor，交换轴后的视图/结果。
    异常：轴越界/重复非法由 torch 抛 IndexError/RuntimeError。
    Notes：轴语义与 numpy 一致；位置 int 不受张量化影响（标量直通）。
    """
    return torch.swapaxes(x, axis1, axis2)


def meshgrid(*arrays, indexing='xy'):
    """numpy 风格 ``meshgrid``（默认 indexing='xy'）。

    目的：为格点坐标网格生成提供与 numpy.meshgrid 相同接口；每个输入先经
    ``_tensorize`` 转张量，再委托 torch.meshgrid（torch 默认 indexing='ij'，
    这里显式保留 numpy 默认 'xy'）。
    参数：``*arrays`` 一维输入数组序列（自动转换）；``indexing``：``'xy'``
    （默认）或 ``'ij'``。
    返回：tuple[torch.Tensor,...]，长度等于输入个数；各输出形状由 indexing
    决定。
    异常：输入 dtype/设备不一致或非法 indexing 由 torch 抛 RuntimeError。
    Notes：与 numpy 不同不支持 ``sparse`` 参数；输出顺序/轴交换遵循
    indexing='xy'（前两维交换）。
    """
    arrays = tuple(_tensorize(a) for a in arrays)
    return torch.meshgrid(*arrays, indexing=indexing)


def stack(arrays, axis=0):
    """numpy 风格 ``stack``：沿新轴堆叠数组序列。

    目的：把序列（list/tuple/生成器）中的数组逐个 tensorize 后沿新轴拼接；
    供构造 batched 数据/坐标。
    参数：``arrays`` 数组序列（每项转 torch 张量）；``axis`` 新轴位置（默认 0，
    可为负）。
    返回：torch.Tensor，秩比输入多 1。
    异常：输入项转换失败或形状不一致/轴越界，由 `_tensorize`/torch 抛错。
    Notes：不接受单个张量（会迭代其第 0 维元素）；输入序列先整体 tuple 化，
    生成器会被消费一次；dtype 由 torch 推断/提升，不套用全局精度。
    """
    arrays = tuple(_tensorize(a) for a in arrays)
    return torch.stack(arrays, dim=axis)


def concatenate(arrays, axis=0):
    """numpy 风格 ``concatenate``：沿已有轴连接数组序列。

    目的：对序列内数组逐个 tensorize 后沿指定轴拼接（torch.cat）。
    参数：``arrays`` 数组序列；``axis`` 拼接轴（默认 0，支持负轴）。
    返回：torch.Tensor。
    异常：形状除拼接轴外不一致/轴越界由 torch 抛 RuntimeError/IndexError。
    Notes：序列中的 numpy 数组保留原 dtype 后再 torch.cat 做类型提升；不会
    预先对齐 dtype/device（混合设备会报错）。
    """
    arrays = tuple(_tensorize(a) for a in arrays)
    return torch.cat(arrays, dim=axis)


@_autoconv
def take(x, indices, axis=None):
    """numpy-style take with axis support (negative indices handled).

    目的
    ----
    模拟 ``numpy.take(x, indices, axis=...)``：按索引收集元素；torch 的
    ``torch.take`` 仅支持扁平索引、``torch.index_select`` 不支持负索引，本
    函数对带 axis 路径手动把负索引加 axis 长度归一化，对空索引专门调用
    index_select 避免边界问题。

    参数
    ----
    x : array-like
        源张量（经装饰器转 torch）。
    indices : int or sequence[int] or array-like
        索引；可为负（axis 非 None 时归一化）。``_autoconv`` 会把
        list/ndarray 形式的 indices 张量化；**axis=None** 分支还会调用
        ``torch.as_tensor(indices, dtype=torch.long)``（dtype 不匹配时按
        torch.as_tensor 语义可能转换/复制）。
    axis : int or None, optional
        取元素的轴；None 表示把 x 展平后按扁平索引取。

    返回
    ----
    torch.Tensor
        收集结果：axis=None 时为 1D（长度=索引数）；axis 指定时为输入形状
        将 axis 维替换为索引长度的结果（index_select 语义）。

    异常
    ----
    - 索引越界：torch 抛 IndexError/RuntimeError；
    - indices 是浮点/非整型可转换失败（torch.as_tensor dtype=long 可能截断/
      报错，源码未做浮点拒绝——例如 float 索引会被截断成 long，与 numpy 报错
      不同）；
    - axis 越界：torch 抛 IndexError。

    关键步骤
    --------
    1. axis is None → ``torch.take(x, torch.as_tensor(indices, dtype=long))``
       扁平索引；
    2. 否则先转 long 索引 ``ind``；若元素数为 0 直接
       ``torch.index_select(x, axis, ind)``；
    3. 否则 ``neg = ind < 0``，若有负值则用 x.shape[axis] 做
       ``ind = torch.where(neg, ind+size, ind)`` 归一化；
    4. 返回 ``torch.index_select(x, axis, ind)``。

    Notes
    -----
    - 与 ``ArraySlicer.slice`` 配合时，indices 可能来自 numpy 索引 list；
      这里的转换/归一化支持负索引；
    - float 索引不会像 numpy 那样抛 IndexError，而是转为 long 截断（源码
      行为，调用方应传整数索引）；
    - 空索引分支与负索引归一化避免 torch 对空 index_select/负索引的限制。
    """
    if axis is None:
        return torch.take(x, torch.as_tensor(indices, dtype=torch.long))
    ind = torch.as_tensor(indices, dtype=torch.long)
    if ind.numel() == 0:
        return torch.index_select(x, axis, ind)
    neg = ind < 0
    if bool(neg.any()):
        size = x.shape[axis]
        # 负索引转正（假设绝对值不越界；越界仍交由 index_select 报错）
        ind = torch.where(neg, ind + size, ind)
    return torch.index_select(x, axis, ind)


def broadcast_to(x, shape):
    """numpy 风格 ``broadcast_to``：将张量广播到目标形状（零拷贝视图）。

    目的
    ----
    对应 ``numpy.broadcast_to(x, shape)``，委托 ``torch.broadcast_to``；与
    其它函数不同**没有使用 @_autoconv**：原因是 ``shape`` 是元数据 tuple，
    若走通用自动转换会被 ``_tensorize`` 转成 Tensor，torch.broadcast_to 会
    拒绝该形式；因此这里只显式 ``_tensorize(x)`` 转换数据参数，并将 shape
    归一化为 Python int tuple。

    参数
    ----
    x : array-like
        待广播张量（经 `_tensorize` 转 torch；numpy 数组保留 dtype）。
    shape : sequence[int] or torch.Size
        目标形状；逐元素 ``int(n)`` 转为 tuple（用于接受 numpy 整数/torch
        Size 等）。

    返回
    ----
    torch.Tensor
        广播后的只读视图张量（stride 含 0，不复制数据）；与 x 同 dtype/设备
        （若 x 是 numpy 且全局设备设置了，则 ``_tensorize`` 会把它迁到全局设备）。

    异常
    ----
    - 目标形状与 x 不可广播（非兼容维）由 torch 抛 RuntimeError；
    - shape 元素不可转 int 抛 TypeError/ValueError；
    - x 不可张量化抛由 `_tensorize` 的异常。

    Notes
    -----
    - 返回视图（可能不可写/共享存储）；需要可写副本请 ``.clone()``；
    - shape 必须是形状元数据，不可是张量/数组（若传 Tensor 会被 ``tuple(...)``
      迭代/``int(n)`` 处理，通常报错/意外）；
    - 注意与 numpy 一样，广播结果在后续原地写会报错（torch broadcast 视图
      也往往不可原地修改）。
    """
    # ``shape`` 是元数据而非数组；通用自动转换会把位置参数 tuple
    # 变成 Tensor，torch.broadcast_to 因而拒绝。这里只转换数据参数。
    return torch.broadcast_to(_tensorize(x), tuple(int(n) for n in shape))


@_autoconv
def flip(x, axis=None):
    """numpy 风格 ``flip``：沿指定轴翻转数组。

    目的：对应 ``numpy.flip(x, axis=...)``，将 axis 映射到 torch.flip 的
    ``dims``；供共轭/反周期边界等数组翻转。
    参数：``x`` 输入张量；``axis`` int、tuple/list[int]；源码直接传
    ``torch.flip(x, dims=axis)``（若传 None，torch.flip 通常要求非空
    dims/tuple，可能抛 TypeError）。
    返回：torch.Tensor 翻转后的新张量。
    异常：axis 越界/类型非法或为 None 时由 torch 抛错。
    Notes：``_NON_ARRAY_KW`` 含 ``'axis'``，因此关键字 axis 不张量化，可安全
    传 tuple/list；位置参数 axis 若为 list/tuple 会被 ``_tensorize`` 转成
    Tensor，可能被 torch.flip 拒绝。推荐用关键字传 tuple/序列。
    """
    return torch.flip(x, dims=axis)


@_autoconv
def expand_dims(x, axis):
    """numpy 风格 ``expand_dims``：在指定位置插入长度为 1 的新轴。

    目的：对应 ``numpy.expand_dims``，委托 torch.unsqueeze。
    参数：``x`` 张量；``axis`` 目标新轴位置（int，可为负；标量直通不张量
    化，因 _tensorize 对 int 原样返回）。
    返回：torch.Tensor，ndim+1 的视图（torch.unsqueeze 返回视图）。
    异常：轴越界（必须满足 -(ndim+1) ≤ axis ≤ ndim）由 torch 抛 IndexError。
    Notes：插入轴后新轴长度为 1；返回视图与原张量共享存储。
    """
    return torch.unsqueeze(x, axis)


@_autoconv
def squeeze(x, axis=None):
    """numpy 风格 ``squeeze``：移除长度为 1 的轴。

    目的：对应 ``numpy.squeeze``：axis=None 移除所有长度 1 的轴；指定 axis
    仅移除该轴（若该轴长度非 1 则不删除，torch.squeeze(dim=) 语义）。
    参数：``x`` 张量；``axis`` int、tuple/list[int] 或 None（关键字 axis 在
    `_NON_ARRAY_KW` 中不张量化）。
    返回：torch.Tensor 去除单轴后的视图/结果。
    异常：axis 越界由 torch 抛 IndexError；若 torch 版本不接受 tuple/list 单轴
    之外形式，会抛相应错误（源码直接传 dim=axis，未逐个处理）。
    Notes：与 numpy 一样，指定轴长度非 1 时不做修改；不复制数据（视图）。
    """
    if axis is None:
        return torch.squeeze(x)
    return torch.squeeze(x, dim=axis)


@_autoconv
def reshape(x, shape):
    """numpy 风格 ``reshape``：在不改变元素总数前提下重塑形状。

    目的：对应 ``numpy.reshape``，用于格点/张量轴重排后的视图重塑。

    参数
    ----
    x : array-like
        输入张量（自动张量化）。
    shape : int or sequence[int]
        目标形状（可为 -1 推断一个维度）。注意 ``@_autoconv`` 会尝试把
        位置/关键字参数张量化；``shape`` 不在 ``_NON_ARRAY_KW`` 中，若以
        tuple/list 传入会被转成 Tensor。

    返回
    ----
    torch.Tensor
        重塑后的张量（若内存连续则可能为共享存储视图）。

    异常
    ----
    - 元素总数不匹配/多个 -1 等由 torch 抛 RuntimeError；
    - 因 ``shape`` 被张量化而 torch.reshape 不接受 Tensor 形状时可能抛
      TypeError（见 Notes）。

    Notes
    -----
    ``shape`` 未列入 ``_NON_ARRAY_KW``：以 list/tuple 传入会被
    ``_tensorize`` 转为 int Tensor，可能不满足 torch.reshape 的
    tuple/list/torch.Size 形状参数要求。该适配层边界在源码中保留，调用方
    需留意（若需安全使用可直接用 ``torch.reshape`` 或先转 ``torch.Size``）。
    """
    return torch.reshape(x, shape)


@_autoconv
def matmul(x, y):
    """numpy 风格 ``matmul``：矩阵/批量矩阵乘法。

    目的：对应 ``numpy.matmul``，委托 ``torch.matmul``，经装饰器自动张量化。
    参数：``x``、``y`` 张量（可为 1D/2D/高维批量广播）。
    返回：torch.Tensor 乘法结果。
    异常：形状不匹配由 torch 抛 RuntimeError。
    Notes：1D·1D 返回标量（与 numpy.matmul 同）；与 ``dot`` 语义相近但 dot 对本函数
    走 matmul；不处理 object dtype。
    """
    return torch.matmul(x, y)


@_autoconv
def dot(x, y):
    """numpy 风格 ``dot``：1D 内积或 matmul 矩阵积。

    目的：对应 ``numpy.dot`` 的常用子集：两个 1D 用 ``torch.dot``（标量；
    注意 torch.dot 要求相同 dtype/device 且为向量）；其余情况委托
    ``torch.matmul``（批量矩阵积等）。
    参数：``x``、``y`` 张量（自动张量化）。
    返回：torch.Tensor，1D×1D 为 0 维标量，其余为矩阵/批量积。
    异常：1D 情形 dtype/设备不一致或长度不等 torch.dot 抛 RuntimeError。
    Notes：对于 >2D numpy.dot 的轴语义与 matmul 不同（numpy.dot 用倒数第二轴
    sum over second-to-last of y，而 matmul 按批次广播）；此实现统一走
    matmul，多维行为按 matmul 语义。复数 1D `torch.dot` 不共轭（与 numpy.dot
    一致），共轭内积用 vdot。
    """
    if x.ndim == 1 and y.ndim == 1:
        return torch.dot(x, y)
    return torch.matmul(x, y)


@_autoconv
def vdot(x, y):
    """numpy 风格 ``vdot``：展平后的共轭内积。

    目的：对应 ``numpy.vdot``：先把两输入 flatten，再经 ``torch.vdot`` 计算
    共轭内积（第一个输入取共轭）。复数物理内积常用。
    参数：``x``、``y`` 任意形状张量（自动 flatten 后要求元素总数相等）。
    返回：0 维 torch.Tensor 标量（complex 或 real）。
    异常：元素总数不等/dtype 非法/设备不一致由 torch.vdot 抛 RuntimeError。
    Notes：torch.vdot 要求两输入展平且同 dtype；共轭发生在第一个参数（与
    numpy.vdot 一致）；不使用全局复数精度转换（已 tensor 输入保持 dtype）。
    """
    return torch.vdot(x.flatten(), y.flatten())


@_autoconv
def diag(x, k=0):
    """numpy 风格 ``diag``：1D 构造对角阵 / 2D 提取对角线。

    目的：对应 ``numpy.diag(v, k=0)``：一维输入返回以 v 为第 k 条对角线的
    方阵；二维输入返回第 k 条对角线副本。委托 ``torch.diag(x, diagonal=k)``。
    参数：``x`` 1D 或 2D 张量；``k`` 对角线偏移（0 主对角，正上/负下）。
    返回：torch.Tensor。
    异常：x 维度非 1/2 或 k 非整数由 torch 抛 RuntimeError/TypeError。
    Notes：torch.diag 保持输入 dtype/device；k 是位置参数标量 int，经
    `_tensorize` 直通；对复数保持复数。
    """
    return torch.diag(x, diagonal=k)


@_autoconv
def tril(x, k=0, diagonal=None):
    """Return the lower triangle without changing dtype or device.

    ``k`` follows NumPy's name and ``diagonal`` is accepted as the matching
    PyTorch spelling.

    目的
    ----
    对应 ``numpy.tril``：返回矩阵（或批量矩阵末两维）的下三角部分，其余
    置零；不改变 dtype/device。同时接受 numpy 风格 ``k`` 与 torch 拼写
    ``diagonal``（若显式给 diagonal 则覆盖 k）。

    参数
    ----
    x : array-like
        2D 或更高维（按最后两维操作）张量（自动张量化）。
    k : int, optional
        对角线偏移：k=0 含主对角；k>0 保留下方更多对角线；k<0 排除主对角
        线上方（与 numpy/torch 语义同）。
    diagonal : int or None, optional
        torch 风格别名；非 None 时覆盖 k。

    返回
    ----
    torch.Tensor
        与 x 同形、同 dtype、同设备的下三角张量。

    异常
    ----
    - 输入 <2 维：torch.tril 抛 RuntimeError；
    - k/diagonal 非整数：torch 抛 TypeError。

    Notes
    -----
    k/diagonal 为 int 标量时 ``_tensorize`` 原样返回；若传 tuple 等其它类型
    会被转成 Tensor。复数矩阵上三角位置同样置零（0+0j）。
    """
    if diagonal is not None:
        k = diagonal
    return torch.tril(x, diagonal=k)


@_autoconv
def trace(x):
    """numpy 风格 ``trace``：矩阵迹（对角线和）。

    目的：对应 ``numpy.trace``：2D 张量走 ``torch.trace`` 快路径；高维张量
    取最后两维的对角元和（保持前面批次维），用 einsum ``'...ii->...'``。
    参数：``x`` 张量，至少 2 维（自动张量化）。
    返回：0 维（2D 输入）或前导批次维形状的 torch.Tensor。
    异常：x 维度 <2 时：2D 分支不会触发，但 einsum 对 1D 可能报错或返回
    异常；由 torch 抛 RuntimeError。
    Notes：批量矩阵的迹/对角和通过 einsum 支持；不共轭；不改变 dtype/device。
    """
    if x.ndim == 2:
        return torch.trace(x)
    return torch.einsum('...ii->...', x)


@_autoconv
def abs(x):
    """numpy 风格 ``abs``：逐元素绝对值/复模。

    目的：对应内置/numpy.abs，委托 torch.abs；对复数返回模（实数 dtype）。
    参数：``x`` 张量（自动张量化）。
    返回：torch.Tensor，同形；复数输入输出实数 dtype（如 complex128→float64）。
    异常：输入不可转张量时由装饰器抛错；torch.abs 对整数/浮点/复数均支持。
    Notes：仅适用于张量/数组输入。Python 标量经 ``_tensorize`` 直通（仍为
    float/int 等），而 torch.abs 需要 Tensor，会抛 TypeError；需要对标量运算
    请先用 ``asarray`` 包装。
    """
    return torch.abs(x)


@_autoconv
def real(x):
    """numpy 风格 ``real``：取复数张量的实部。

    目的：对应 ``numpy.real``，委托 ``torch.real``；对实数输入 torch.real
    原样返回（需 torch 支持）。
    参数：``x`` 张量（自动张量化）。
    返回：torch.Tensor，复数输入时实数 dtype；实数输入同 dtype。
    异常：非张量/不支持的 dtype 由 torch 抛 RuntimeError/TypeError。
    Notes：不复制复杂数据（返回视图）；实数张量调用可能返回自身视图；
    Python 复数标量经 _tensorize 直通可能报错。
    """
    return torch.real(x)


@_autoconv
def imag(x):
    """numpy 风格 ``imag``：取复数张量的虚部。

    目的
    ----
    对应 ``numpy.imag``，委托 ``torch.imag``；用于提取 TMD 算符/顶点等复数
    结果的虚部或验证相位。

    参数
    ----
    x : array-like
        输入张量（自动张量化）。

    返回
    -------
    torch.Tensor
        同形张量：复数输入返回对应实数 dtype 的虚部；实数输入的行为取决于
        torch 版本（可能返回全零张量或报错），本层直接透传。

    异常
    ----
    非张量/不支持 dtype 时由 torch.imag 抛 TypeError/RuntimeError。

    Notes
    -----
    - 本层不转换/不提升实数 dtype 输入，也不缓存结果；
    - 与 ``real`` 对偶；对复数张量的虚部为只读计算（非原位）；
    - 若需要在实数输入上稳定取 0，可先 ``x = x.to(complex_dtype())`` 或自行
      处理。
    """
    return torch.imag(x)


@_autoconv
def conj(x):
    """numpy 风格 ``conj``：逐元素复共轭。

    目的：对应 ``numpy.conj``，委托 ``torch.conj``；设计用于源/汇顶点共轭
    （如 ``VVV.conj()``）等物理链操作。
    参数：``x`` 张量（自动张量化）。
    返回：torch.Tensor，复数输入返回共轭（可能为 lazy conj 视图，torch 会
    在需要时物化）；实数输入原样。
    异常：输入不支持/非张量由 torch 抛错。
    Notes：torch 的共轭可能带 lazy flag，后续部分操作/kernel 会解析；
    `.get()/numpy()` 会物化正确值。
    """
    return torch.conj(x)


@_autoconv
def exp(x):
    """numpy 风格 ``exp``：逐元素指数函数。

    目的：对应 ``numpy.exp``，委托 torch.exp；支持复数指数（相位因子）。
    参数：``x`` 张量（自动张量化）。
    返回：torch.Tensor 与 x 同 dtype/device。
    异常：整数 dtype 输入 torch.exp 可能返回浮点/报错（torch 要求浮点/复数）；
    非张量可能被 torch 拒绝。
    Notes：不提升浮点精度（float32 输入→float32，复杂精度跟随输入）。
    """
    return torch.exp(x)


@_autoconv
def sqrt(x):
    """numpy 风格 ``sqrt``：逐元素平方根。

    目的：对应 ``numpy.sqrt``，委托 torch.sqrt；复数输入返回主值平方根。
    参数：``x`` 张量（自动张量化）。
    返回：torch.Tensor；负实数开方会返回 nan（实数 dtype）或复数（如输入
    复数，跟随输入）。
    异常：整数 dtype/非张量由 torch 抛错。
    Notes：与 numpy 类似对负数实数产生 nan 并可能告警；不自动提升为复数。
    """
    return torch.sqrt(x)


@_autoconv
def log(x):
    """numpy 风格 ``log``：自然对数。

    目的：对应 ``numpy.log``，委托 torch.log；用于有效质量对数形式、
    χ² 计算等。
    参数：``x`` 张量（自动张量化）。
    返回：torch.Tensor 同形状；负/零实输入按 torch 语义产生 nan/-inf。
    异常：整数 dtype 输入由 torch 抛 RuntimeError；非张量报错。
    Notes：不自动复数提升；不控制精度（跟随输入 dtype）。
    """
    return torch.log(x)


@_autoconv
def where(cond, x, y):
    """numpy 风格 ``where``：按条件逐元素选择 ``x`` 或 ``y``。

    目的：对应 ``numpy.where(cond, x, y)``（三参形式），委托 torch.where；
    cond/x/y 均经装饰器自动张量化。
    参数：``cond`` 条件（bool/int/float 非零视为真，torch.where 要求 bool
    张量时可能需显式转换）；``x``/``y`` 同形或可广播的候选值（可为标量/张量）。
    返回：torch.Tensor，形状由 cond/x/y 广播决定，dtype 为 x/y 的提升类型。
    异常：cond dtype 非 bool 且 torch.where 不自动转换时可能报错；x/y 形状
    不可广播/设备不一致抛错。
    Notes：较新 torch.where 要求 cond 为 bool 张量；本层不做 bool 转换，
    数值条件可能报错。x/y 为 Python 标量时经 ``_tensorize`` 仍保持标量，
    torch.where 对 Python 标量的接受行为依 torch 版本而异；需要跨版本稳定
    时请先用 ``asarray`` 包装。
    """
    return torch.where(cond, x, y)


@_autoconv
def isfinite(x):
    """numpy 风格 ``isfinite``：逐元素有限性（非 NaN/Inf）布尔掩码。

    目的：对应 ``numpy.isfinite``，委托 torch.isfinite；用于输入数组校验与
    物理值检查。
    参数：``x`` 张量（自动张量化，含复数/实数）。
    返回：torch.bool 张量，同形状；有限位置 True。
    异常：不支持 dtype 由 torch 抛错。
    Notes：整数张量通常全 True；复数要求实部与虚部均有限才 True（torch 行为，
    与 numpy.isfinite 一致）。
    """
    return torch.isfinite(x)


@_autoconv
def allclose(x, y, rtol=1e-05, atol=1e-08, equal_nan=False):
    """numpy 风格 ``allclose``：判断两数组在容差内逐元素一致。

    目的：对应 ``numpy.allclose``，委托 torch.allclose；用于数值等价/回归
    比对。
    参数：``x``、``y`` 同形同 dtype/device 张量（经装饰器自动转换）；
    ``rtol`` 相对容差默认 1e-5；``atol`` 绝对容差默认 1e-8；
    ``equal_nan`` 默认 False（torch.allclose 新版才支持该参数，旧版可能抛错）。
    返回：bool（Python bool，torch.allclose 返回 bool）。
    异常：形状/dtype/设备不匹配由 torch 抛 RuntimeError；torch 版本不支持
    equal_nan 时 TypeError。
    Notes：公式 ``|x-y| ≤ atol + rtol*|y|``（torch 同 numpy）；``rtol/atol/
    equal_nan`` 在 `_NON_ARRAY_KW` 中，不张量化；返回 Python bool 可直接用于
    assert。
    """
    return torch.allclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)


def _reduce(torch_fn, x, axis=None, keepdims=False, dim=None):
    """内部归约分发：统一 numpy axis 与 torch dim 参数。

    目的
    ----
    为 sum/mean/std/var 提供公共归约逻辑：无轴归约（axis/dim 均为 None）时
    调 ``torch_fn(x)``（全张量归约）；否则按 axis 优先、dim 回退的维度列表
    传 ``dim=`` 与 ``keepdim=keepdims``。

    参数
    ----
    torch_fn : callable
        归约函数（如 torch.sum/torch.mean/torch.std/torch.var）。
    x : torch.Tensor
        输入张量（已由上层装饰器张量化）。
    axis : int, tuple/list[int], or None, optional
        numpy 风格归约轴；非 None 时优先于 dim。
    keepdims : bool, optional
        是否保留归约轴（长度 1）。
    dim : int, tuple/list[int], or None, optional
        torch 风格维度别名；axis 为 None 时使用。

    返回
    ----
    torch.Tensor
        归约结果。

    异常
    ----
    轴越界/dtype 不支持归约时由 torch_fn 抛 RuntimeError。若 axis 是列表，
    torch 的 dim 参数在某些版本要求 tuple（列表可能被拒绝）。

    Notes
    -----
    - 无轴调用不传 keepdim（全标量无所谓）；
    - 把 axis 原样传给 torch 的 dim 参数：axis 为 list 时，更严格的 torch
      版本可能要求 tuple；源码不做 list→tuple 转换，调用方传 tuple 最稳；
    - 该函数不处理 dtype 转换，dtype 由上层 sum/mean/... 在结果上 `.to`。
    """
    if axis is None and dim is None:
        return torch_fn(x)
    dims = axis if axis is not None else dim
    return torch_fn(x, dim=dims, keepdim=keepdims)


@_autoconv
def sum(x, axis=None, dtype=None, keepdims=False, dim=None):
    """numpy 风格 ``sum``：沿指定轴求和（可指定输出 dtype）。

    目的：对应 ``numpy.sum``，委托 :func:`_reduce(torch.sum, ...)`；支持
    numpy 的 ``axis``/``keepdims``/``dtype`` 与 torch 风格 ``dim``。

    参数：``x`` 张量（自动张量化）；``axis`` int/tuple/list（关键字在
    `_NON_ARRAY_KW` 中不张量化）；``dtype`` 可选（结果转该 dtype）；``keepdims``
    是否保留降维轴；``dim`` torch 风格轴别名（axis 优先）。
    返回：torch.Tensor 归约结果；dtype 非 None 时已转为解析 dtype。
    异常：轴越界/dtype 非法由 torch/`_resolve_dtype` 抛错。
    Notes：dtype=None 时保持 torch 归约的输入浮点 dtype（整数输入归约可能
    保持/提升整型，不会自动 float64，与 numpy 整型 sum 默认提升 int64/平台
    行为需注意）；axis/dim 都不给则返回标量张量。
    """
    r = _reduce(torch.sum, x, axis, keepdims, dim)
    if dtype is not None:
        r = r.to(_resolve_dtype(dtype))
    return r


@_autoconv
def mean(x, axis=None, dtype=None, keepdims=False, dim=None):
    """numpy 风格 ``mean``：沿指定轴求算术平均。

    目的：对应 ``numpy.mean``，委托 ``_reduce(torch.mean, ...)``；用于格点
    时间平均、协方差均值等。
    参数：``x`` 张量；``axis`` 轴（int/tuple/list/None）；``dtype`` 结果类型；
    ``keepdims``；``dim`` 别名。
    返回：torch.Tensor；dtype 非 None 时已转换。
    异常：整数 dtype 张量 torch.mean 要求浮点/复数，可能抛 RuntimeError；
    轴越界抛错。
    Notes：整数输入需先转浮点（numpy mean 会自动提升，torch.mean 不会）；
    全轴均值返回标量张量。
    """
    r = _reduce(torch.mean, x, axis, keepdims, dim)
    if dtype is not None:
        r = r.to(_resolve_dtype(dtype))
    return r


@_autoconv
def std(x, axis=None, dtype=None, keepdims=False, dim=None):
    """numpy 风格 ``std``：沿指定轴求标准差（torch 默认 sample std, correction=1）。

    目的：对应 ``numpy.std`` 调用链；委托 ``_reduce(torch.std, ...)``。
    参数：``x`` 张量；``axis``/``dtype``/``keepdims``/``dim`` 同 mean。
    返回：torch.Tensor 标准差；dtype 可选转换。
    异常：整数 dtype/轴越界错。
    Notes：**source 中 torch.std 默认 correction=1（样本标准差，n=1 分母）**，
    与 numpy.std 默认 ddof=0（总体）不同；此处未显式传 correction，调用方
    需知此差异。与 mean/var 同样不自动把整数转浮点。
    """
    r = _reduce(torch.std, x, axis, keepdims, dim)
    if dtype is not None:
        r = r.to(_resolve_dtype(dtype))
    return r


@_autoconv
def var(x, axis=None, dtype=None, keepdims=False, dim=None):
    """numpy 风格 ``var``：沿指定轴求方差。

    目的：对应 ``numpy.var`` 调用链；委托 ``_reduce(torch.var, ...)``。
    参数：``x``/``axis``/``dtype``/``keepdims``/``dim`` 同 std。
    返回：torch.Tensor 方差；dtype 可选。
    异常：整数 dtype/轴越界错。
    Notes：torch.var 默认也无偏（correction=1），与 numpy.var 默认 ddof=0
    不一致；需要总体方差请调用方自行修正或不要直接依赖。
    """
    r = _reduce(torch.var, x, axis, keepdims, dim)
    if dtype is not None:
        r = r.to(_resolve_dtype(dtype))
    return r


@_autoconv
def max(x, axis=None, keepdims=False):
    """numpy 风格 ``max``：最大值归约（返回数值，不返回 indices）。

    目的：对应 ``numpy.max``/``ndarray.max``；torch 的 max(dim=) 返回
    (values, indices)，本函数仅取 ``.values`` 以匹配 numpy 语义；多轴（tuple/
    list）时改用 ``torch.amax``（支持多 dim）。
    参数：``x`` 张量；``axis`` int/tuple/list/None；``keepdims`` bool。
    返回：torch.Tensor：axis=None 全张量标量；单轴时 values；多轴 amax 结果。
    异常：空维归约/轴越界由 torch 抛 RuntimeError/IndexError。
    Notes：``axis`` 关键字在 `_NON_ARRAY_KW` 不张量化，可安全传 tuple/list；
    若以位置参数传 tuple/list，会被 `_tensorize` 转 Tensor 导致
    isinstance(axis,(tuple,list)) 为 False 并走 torch.max(dim=Tensor) 可能报错；
    推荐传关键字 axis 或注意此边界。复数张量没有全序，torch.max 对复数
    可能报错（通常只对实数或模调用）。
    """
    if axis is None:
        return torch.max(x)
    if isinstance(axis, (tuple, list)):
        return torch.amax(x, dim=axis, keepdim=keepdims)
    return torch.max(x, dim=axis, keepdim=keepdims).values


@_autoconv
def min(x, axis=None, keepdims=False):
    """numpy 风格 ``min``：最小值归约（返回数值，不返回 indices）。

    目的：对应 ``numpy.min``/``ndarray.min``；实现与 :func:`max` 镜像：多轴
    用 amin，单轴 max/min(values)。
    参数：``x`` 张量；``axis`` int/tuple/list/None；``keepdims``。
    返回：torch.Tensor 最小值。
    异常：轴越界/空维/复数比较不支持时 torch 抛错。
    Notes：同 max 的 axis 传参形式注意事项；不返回 argmin。
    """
    if axis is None:
        return torch.min(x)
    if isinstance(axis, (tuple, list)):
        return torch.amin(x, dim=axis, keepdim=keepdims)
    return torch.min(x, dim=axis, keepdim=keepdims).values


@_autoconv
def amax(x, axis=None, keepdims=False):
    """numpy 风格 ``amax``：最大值归约（支持多轴/负轴）。

    目的：对应 ``numpy.amax``；直接委托 ``torch.amax``，天然支持 tuple/list
    维度与 keepdim，不返回 indices。
    参数：``x`` 张量；``axis`` int/tuple/list/None；``keepdims``。
    返回：torch.Tensor 最大值；axis=None 全归约。
    异常：轴越界/空张量由 torch 抛 RuntimeError。
    Notes：与 max 的差别是多轴直接走 amax（没有 .values 分支）；支持
    axis 为 None 时 torch.amax(x) 全归约；无 axis 时忽略 keepdims（标量）。
    """
    if axis is None:
        return torch.amax(x)
    return torch.amax(x, dim=axis, keepdim=keepdims)


@_autoconv
def amin(x, axis=None, keepdims=False):
    """numpy 风格 ``amin``：最小值归约（支持多轴/负轴）。

    目的：对应 ``numpy.amin``；直接委托 ``torch.amin``。
    参数：``x``；``axis``；``keepdims``。
    返回：torch.Tensor 最小值。
    异常：同 amax。
    Notes：与 amax 对偶；不返回 indices；axis=None 全归约忽略 keepdims。
    """
    if axis is None:
        return torch.amin(x)
    return torch.amin(x, dim=axis, keepdim=keepdims)


@_autoconv
def argmax(x, axis=None):
    """numpy 风格 ``argmax``：最大元素索引。

    目的：对应 ``numpy.argmax``；委托 torch.argmax（axis 映射到 dim）。
    参数：``x`` 张量；``axis`` int 或 None（None 展平取全局最大索引）。
    返回：torch.Tensor（int64）索引：axis=None 标量张量；指定轴时该轴被移除。
    异常：空张量/轴越界由 torch 抛 RuntimeError/IndexError。
    Notes：torch.argmax 对并列最大值返回第一个出现的索引（通常与 numpy
    一致）；不支持 keepdims 参数；复数输入 torch.argmax 可能不支持。
    """
    if axis is None:
        return torch.argmax(x)
    return torch.argmax(x, dim=axis)


@_autoconv
def argmin(x, axis=None):
    """numpy 风格 ``argmin``：最小元素索引。

    目的：对应 ``numpy.argmin``；委托 torch.argmin。
    参数：``x`` 张量；``axis`` int 或 None。
    返回：torch.Tensor（int64）索引。
    异常：空张量/轴越界由 torch 抛错。
    Notes：与 argmax 对偶；axis=None 展平；并列取第一个（torch 约定）。
    """
    if axis is None:
        return torch.argmin(x)
    return torch.argmin(x, dim=axis)


@_autoconv
def cos(x):
    """numpy 风格 ``cos``：逐元素余弦（复数支持）。

    目的：对应 ``numpy.cos``，委托 torch.cos；用于傅里叶变换核与相位因子。
    参数：``x`` 张量（自动张量化）。
    返回：torch.Tensor 同 dtype/device。
    异常：整数 dtype/非张量由 torch 抛错。
    Notes：复数输入按复余弦计算；不提升精度。
    """
    return torch.cos(x)


@_autoconv
def sin(x):
    """numpy 风格 ``sin``：逐元素正弦（复数支持）。

    目的：对应 ``numpy.sin``，委托 torch.sin；用于动量相位/傅里叶核。
    参数：``x`` 张量（自动张量化）。
    返回：torch.Tensor 同 dtype/device。
    异常：整数 dtype/非张量由 torch 抛错。
    Notes：复数按复正弦；不提升精度。
    """
    return torch.sin(x)


@_autoconv
def arccos(x):
    """numpy 风格 ``arccos``：逐元素反余弦。

    目的：对应 ``numpy.arccos``，委托 torch.acos（torch 函数名为 acos，
    本层提供 numpy 拼写 arccos）；用于有效质量双曲余弦反函数等。
    参数：``x`` 张量（自动张量化）。
    返回：torch.Tensor，定义域 [-1,1] 外实输入返回 nan（按 torch）；复数支持
    主值。
    异常：整数 dtype/非张量由 torch 抛错。
    Notes：与 numpy.arccos 类似；不裁剪输入，越界需调用方处理（如 clip）。
    """
    return torch.acos(x)


@_autoconv
def isnan(x):
    """numpy 风格 ``isnan``：逐元素 NaN 判定。

    目的：对应 ``numpy.isnan``，委托 torch.isnan；用于输入校验/NaN 感知比较。
    参数：``x`` 张量（自动张量化）。
    返回：torch.bool 张量同形；NaN 位置 True。
    异常：不支持 dtype（如整型通常支持返回全 False；某些 torch 版本可能）
    由 torch 抛错。
    Notes：与 isfinite 对偶；复数需实/虚任一 NaN 则 True（torch 语义）。
    """
    return torch.isnan(x)


@_autoconv
def clip(x, a_min=None, a_max=None):
    """numpy 风格 ``clip``：将元素裁剪到 [a_min, a_max]。

    目的：对应 ``numpy.clip``，委托 ``torch.clamp(x, min=a_min, max=a_max)``；
    上/下界可分别为 None（不限制该侧）。
    参数：``x`` 张量；``a_min``/``a_max`` 标量或 None（也支持 Tensor 边界，
    但参数名不在 `_NON_ARRAY_KW` 中，位置/关键字 Tensor 会经 _tensorize 或
    保持 Tensor；标量经 _tensorize 直通）。
    返回：torch.Tensor 裁剪结果。
    异常：a_min>a_max 或类型不匹配/dtype 不支持由 torch 抛错。
    Notes：torch.clamp 参数名 min/max；实数/复数裁剪 torch.clamp 对复数支持
    可能随版本不同（可能要求实部虚部分别处理），本层透传；Numpy clip 的
    out 参数不支持。
    """
    return torch.clamp(x, min=a_min, max=a_max)


@_autoconv
def maximum(x, y):
    """逐元素最大值（numpy 语义：y 可为标量）。

    目的
    ----
    对应 ``numpy.maximum``，但 torch.maximum 要求两输入均为 Tensor；本函数
    在 ``y`` 非 Tensor 时手动构造同 dtype/device 张量：若 x 为浮点或复数则
    用 x.dtype，否则 dtype=None（torch 默认推断），再 ``torch.maximum`` 返回
    逐元素较大者（支持广播）。

    参数
    ----
    x : array-like
        第一个张量（自动张量化）。
    y : scalar, array-like, or Tensor
        第二个操作数；``_autoconv`` 会把 numpy/list y 张量化，而 Python 标量
        保持标量，此处再 ``torch.as_tensor(y, dtype=..., device=x.device)``
        补转并统一 dtype/device。

    返回
    ----
    torch.Tensor
        逐元素 max 结果，shape 按 x/y 广播。

    异常
    ----
    - dtype/设备不兼容、形状不可广播由 torch.as_tensor/maximum 抛错；
    - 复数张量 torch.maximum 可能不支持（无全序）会抛 RuntimeError。

    Notes
    -----
    - 当 x 是整型张量时 ``dtype=None``，torch.as_tensor(y) 会按 Python 类型推断
      （float 标量可能得到 float32 导致 promote，或与整型 x 运算提升/报错；
      source 未强制 x.dtype 以保留 int 语义，但边界需注意）；
    - y 是 Python bool 标量经 `_tensorize` 仍为 bool（isinstance bool → 直通），
      随后 torch.as_tensor(bool) 得 bool 张量，与 x 运算按 torch 类型提升；
    - 用于 ``clip`` 的 numpy 替代或逐元素选择最大值场景。
    """
    if not isinstance(y, torch.Tensor):
        y = torch.as_tensor(y, dtype=x.dtype if x.is_floating_point()
                            or x.is_complex() else None, device=x.device)
    return torch.maximum(x, y)


@_autoconv
def argwhere(x):
    """numpy 风格 ``argwhere``：返回非零元素的坐标张量。

    目的：对应 ``numpy.argwhere``，委托 ``torch.argwhere``；用于定位满足条件
    的索引（如 NaN/非有限点、掩码位置）。
    参数：``x`` 张量（自动张量化；非零判定按 bool/数值）。
    返回：torch.Tensor（int64），形状 ``(N, ndim)``，每行一个非零元素坐标；
    输入全零时形状 ``(0, ndim)``（torch 返回空二维张量）。
    异常：非张量/不支持的 dtype 由 torch 抛错（bool/整/浮点/复数通常支持）。
    Notes：与 numpy.argwhere 顺序一致（行优先 C 顺序）；对复数非零指非
    (0+0j)；返回设备与 x 相同，需要 numpy 用 asnumpy。
    """
    return torch.argwhere(x)


@_autoconv
def identity(n, dtype=None):
    """numpy 风格 ``identity``：返回 n×n 单位矩阵。

    目的：对应 ``numpy.identity(n)``（也接受 dtype），委托
    ``torch.eye(int(n), dtype=...)``；dtype=None 时由 ``_resolve_dtype(None)``
    取全局 real dtype（默认 float64，complex64 模式下为 float32），不强制
    float64。
    参数：``n`` 方阵阶数（会被 int() 转换，可为 numpy 整数）；``dtype`` 可选
    （None→全局 real dtype；传 'complex' 跟随全局复数精度）。
    返回：torch.Tensor n×n 单位矩阵。
    异常：n 非整数/负数或 dtype 非法由 torch/解析抛错。
    Notes：经 ``_autoconv``，Python int 标量直通；numpy 整数标量会被
    ``_tensorize`` 转成 0 维 Tensor（``int()`` 可转换）；list/数组形式可能
    在 ``int(n)`` 处报错。源码未用 ``_NON_ARRAY_KW`` 保护 n，传 Python int
    最安全。
    """
    return torch.eye(int(n), dtype=_resolve_dtype(dtype))


@_autoconv
def append(arr, values, axis=None):
    """numpy 风格 ``append``：在数组末尾拼接元素/数组。

    目的：对应 ``numpy.append``；axis=None 时先各自 ``reshape(-1)`` 展平再
    一维拼接，axis 指定时 ``torch.cat`` 沿该轴拼接。
    参数：``arr``/``values`` 张量/数组（自动张量化；``values`` 不能是
    Python 标量——``_tensorize`` 对 Python 标量直通，随后 ``values.reshape``
    会抛 AttributeError，需传入数组/序列）；``axis`` int 或 None（关键字在
    ``_NON_ARRAY_KW`` 中不张量化；位置参数 int 标量直通）。
    返回：torch.Tensor，axis=None 为 1D 展平拼接；否则沿 axis 拼接（其他维
    形状须一致）。
    异常：values 非张量对象（如 Python 标量/None）在 `.reshape` 处抛
    AttributeError；axis 越界/形状不匹配抛 RuntimeError。
    Notes：与 numpy.append 不同，**不支持标量 values**（需先 asarray 包装）；
    axis=None 返回展平一维；不原地修改 arr（返回新张量）。
    """
    if axis is None:
        return torch.cat((arr.reshape(-1), values.reshape(-1)), dim=0)
    return torch.cat((arr, values), dim=axis)


def random_random(size=None):
    """[0,1) 均匀随机（numpy.random.random 语义），遵循全局精度/device。

    目的
    ----
    提供 ``numpy.random.random`` 的适配入口；生成 ``[0,1)`` 均匀随机数，
    输出为全局 real dtype（complex64 模式 float32 / complex128 模式 float64），
    位于 ``get_device()`` 指定的设备。

    参数
    ----
    size : int, sequence[int], or None, optional
        输出形状；int 会包装为 ``(size,)``；tuple/list 直接作 shape；None 为
        0 维标量张量。

    返回
    ----
    torch.Tensor
        位于 ``get_device()`` 设备、dtype 与全局 real dtype 一致的随机张量：
        实现先 ``torch.rand(shape, dtype=torch.float64)``，再
        ``.to(_resolve_dtype('complex128')).real``。注意 ``_resolve_dtype``
        字符串表中 ``'complex128'`` 映射到**全局复数 dtype**
        （``_GLOBAL_COMPLEX_DTYPE``）：complex64 模式下为
        complex64→.real 得 float32；complex128 模式下为 complex128→.real
        得 float64，因此输出 dtype 随 ``set_precision`` 变化。

    异常
    ----
    - 非法 size（负维度/非整数）由 torch.rand 抛 RuntimeError；
    - 不设置随机种子；可复现需调用方 torch.manual_seed。

    Notes
    -----
    - 随机生成与转换路径依赖全局复数精度变量，输出 dtype 会随 set_precision
      变化（complex64 模式 float32）；
    - 生成时明确 ``dtype=torch.float64`` 再用全局 dtype 转换，因此同一全局
      精度下 random 值始终来自 float64 精度再降/保持；
    - torch.rand 使用 torch 默认设备/随机流，device=device 显式传入；
    - 无梯度（rand 默认 requires_grad=False）。
    """
    shape = size if isinstance(size, (tuple, list)) else \
        (size,) if size is not None else ()
    r = torch.rand(shape, device=get_device(), dtype=torch.float64)
    return r.to(_resolve_dtype('complex128')).real


class _Random:
    """numpy.random.random 兼容入口（仅 random；可复现性由调用方管理）。

    目的
    ----
    模拟 ``numpy.random`` 命名空间的 ``.random`` 静态方法，供把 numpy.random
    作为后端依赖的代码在 torch 后端下替换使用（如 ``backend.random.random(shape)``）。

    类属性
    ------
    random : staticmethod
        指向 :func:`random_random`，签名 ``random(size=None)``；非绑定静态方法。

    Notes
    -----
    - 仅提供 ``random``，不实现 seed/randn/randint/normal 等 numpy.random API；
    - 可复现性依赖全局 torch RNG 状态（调用方自行 ``torch.manual_seed``）；
    - 模块级单例为 ``random = _Random()``，可通过 ``backend.random.random(...)``
      调用。
    """
    random = staticmethod(random_random)


random = _Random()


def asnumpy(x):
    """Convert torch tensor (any device) to numpy array (CPU).

    目的
    ----
    将适配层张量或其输入数组转成 CPU numpy 数组，供断言/保存/打印/跨库结果
    检查使用；支持 torch.Tensor、cupy 风格对象（有 get/shape）和普通对象。

    参数
    ----
    x : object
        输入：torch.Tensor（任何设备，且自动 detach 去掉计算图）、cupy 风格
        对象（``.get()``）、或其它可被 ``np.asarray`` 处理的输入。

    返回
    ----
    numpy.ndarray
        CPU numpy 数组。

    异常
    ----
    - ``RuntimeError``/``TypeError``：torch 张量迁移/转换失败（如 bfloat16
      转 numpy 可能不支持、CUDA 设备错误）；
    - 不可转换对象由 np.asarray 抛 ValueError/TypeError。

    Notes
    -----
    - torch 分支总是 detach + cpu + numpy，返回副本；不保留梯度/设备；
    - 若输入是非 torch 但具有 .get 与 shape 的对象（如 cupy ndarray、或
      绑定 get 方法的 wrapper），调用 .get() 返回其结果（假定已是 numpy）；
    - 与 ``_to_numpy`` 区别：asnumpy 是公开通用转换，_to_numpy 专用于 h5 写。
    """
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if hasattr(x, 'get') and hasattr(x, 'shape'):
        return x.get()
    return np.asarray(x)


@_autoconv
def astype(x, dtype):
    """numpy 风格 ``astype``：将张量/数组转换为指定 dtype。

    目的：作为模块级函数提供 ``x.astype(dtype)`` 的 numpy 风格替代（也配合
    Tensor.astype 补丁），经 `_autoconv` 自动转换输入；dtype 经 `_resolve_dtype`
    解析（支持 'complex' 跟随全局精度）。
    参数：``x`` 输入张量/数组（自动张量化）；``dtype`` 目标 dtype 描述。
    返回：torch.Tensor，dtype 转换后的结果（与输入同设备）。
    异常：不支持 dtype 由 `_resolve_dtype` 抛 TypeError。
    Notes：等价 ``x.to(_resolve_dtype(dtype))``；返回新张量/可能无拷贝若同
    dtype（torch .to 同 dtype 可能返回自身）；不修改原张量。
    """
    return x.to(_resolve_dtype(dtype))


# 数学常量 π（float），供 numpy 风格代码访问 backend.pi
pi = math.pi


# ═══════════════════════════════════════════════════════════════════
# linalg namespace (numpy-compatible subset)
# ═══════════════════════════════════════════════════════════════════

class _Linalg:
    """numpy.linalg 兼容子集命名空间（torch 实现）。

    目的
    ----
    供 ``pyqcd.tools.get_backend().linalg`` 以 numpy.linalg 风格调用线性代数
    运算（检测、逆、SVD、QR、范数、对称/Hermitian 本征分解）；每个方法用
    ``@_autoconv`` 自动把 numpy/cupy/序列输入转成 torch.Tensor，返回 torch
    张量。只覆盖物理/拟合代码用到的子集，不是 numpy.linalg 全量实现。

    构造
    ----
    无参数；实例被模块末尾 ``linalg = _Linalg()`` 创建，作为后端命名空间
    ``backend.linalg`` 暴露。

    主要方法
    --------
    - ``det(x)``：方阵（或批量矩阵）行列式；
    - ``inv(x)``：方阵（或批量）逆矩阵；
    - ``svd(x, full_matrices=True, compute_uv=True)``：奇异值分解；compute_uv
      False 时仅返回奇异值向量（svdvals）；
    - ``qr(x, mode='reduced')``：QR 分解；
    - ``norm(x, ord=None, axis=None, keepdims=False)``：向量/矩阵范数；
    - ``eigvalsh(x)``：对称/Hermitian 矩阵特征值（升序）；
    - ``eigh(x)``：对称/Hermitian 矩阵特征值+特征向量。

    注意事项
    --------
    - 所有方法输入经 `_autoconv` 自动张量化，参数名遵循 numpy（axis/keepdims/
      ord）而非 torch（dim/keepdim）；内部转换后调用 torch.linalg；
    - **不提供 numpy.linalg.eig/eigvals/slogdet/solve 等**；复数厄米矩阵
      eigh/eigvalsh 要求输入为 Hermitian；torch 与 numpy 类似，通常只读取
      下三角并假设 Hermitian（不检查/不自动对称化整个矩阵）；
    - 输出为 torch.Tensor（同设备），需要 numpy 用 `asnumpy`；
    - torch.linalg 对 CPU/GPU dtype 支持（如 float32/float64/complex64/
      complex128）与 batched 矩阵支持，比旧 np.linalg 更宽；奇异/病态矩阵会
      返回 inf/nan 或抛错误;
    - 不缓存/不修改输入张量。
    """

    @_autoconv
    def det(self, x):
        """计算方阵（或批量矩阵最后两维）行列式。

        目的：对应 ``numpy.linalg.det``，委托 ``torch.linalg.det``。
        参数：``x`` 形状 ``(..., n, n)`` 的浮点/复数张量（自动张量化）。
        返回：形状 ``(...)`` 的 torch.Tensor 行列式（与 x 同 dtype/device）。
        异常：非方阵/维度<2 由 torch 抛 RuntimeError；整数 dtype 可能不支持。
        Notes：复数复数行列式保留；批量支持；奇异矩阵返回 0（近奇异数值
        误差需调用方判断）。
        """
        return torch.linalg.det(x)

    @_autoconv
    def inv(self, x):
        """计算方阵（或批量矩阵）的逆矩阵。

        目的：对应 ``numpy.linalg.inv``，委托 ``torch.linalg.inv``。
        参数：``x`` 形状 ``(..., n, n)`` 的浮点/复数张量（自动张量化）。
        返回：同形逆矩阵 torch.Tensor。
        异常：非方阵/整数 dtype 由 torch 抛 RuntimeError；奇异矩阵时
        torch.linalg.inv 可能抛 RuntimeError（LAPACK 奇异）或产生非有限
        数值（依 torch/后端实现），调用方应确保可逆或先加正则化。
        Notes：批量支持；不检查条件数，协方差求逆需自行加正则化。
        """
        return torch.linalg.inv(x)

    @_autoconv
    def svd(self, x, full_matrices=True, compute_uv=True):
        """奇异值分解 ``x = U S V^H``（numpy.linalg.svd 风格）。

        目的：对应 ``numpy.linalg.svd``；根据 compute_uv 选择：
        - compute_uv=True：返回 ``(U, S, Vh)``（torch.linalg.svd 返回 U,S,Vh，
          Vh 为 V 的共轭转置，与 numpy 一致）；
        - compute_uv=False：仅返回奇异值 S 向量（torch.linalg.svdvals）。
        参数：``x`` 形状 ``(..., m, n)`` 张量；``full_matrices`` 是否返回完整
        方阵 U/Vh（默认 True）；``compute_uv`` 是否返回奇异向量（默认 True）。
        返回：tuple(U,S,Vh) 或 S；形状遵循 numpy.svd（full_matrices True 时
        U 末维 m、Vh 对应 n；False 时 min(m,n)）。
        异常：维度<2/数值不收敛（torch 可能抛 RuntimeError）等。
        Notes：与 numpy 不同，torch.linalg.svd 接受复数/批量；不返回 `hermitian`
        选项；S 降序；Vh 是共轭转置（复数需注意）。
        """
        if not compute_uv:
            return torch.linalg.svdvals(x)
        return torch.linalg.svd(x, full_matrices=full_matrices)

    @_autoconv
    def qr(self, x, mode='reduced'):
        """QR 分解 ``x = Q R``（numpy.linalg.qr 风格）。

        目的：对应 ``numpy.linalg.qr``；委托 torch.linalg.qr。
        参数：``x`` 形状 ``(..., m, n)`` 张量；``mode`` 支持 torch/numpy 共有
        值 ``'reduced'``（默认，Q m×k、R k×n，k=min(m,n)）与 ``'complete'``
        （Q m×m、R m×n）；其他 numpy 模式（'r'、'raw'）未实现，传给 torch 可能
        报错。
        返回：tuple(Q, R) torch.Tensor。
        异常：非法 mode/维度<2 由 torch 抛错。
        Notes：mode 是字符串标量，`_tensorize` 对 str 原样返回；复数支持。
        """
        return torch.linalg.qr(x, mode=mode)

    @_autoconv
    def norm(self, x, ord=None, axis=None, keepdims=False):
        """计算向量或矩阵范数（numpy.linalg.norm 风格）。

        目的：对应 ``numpy.linalg.norm``：axis=None 时按输入维数决定（1D 向量
        2-范数、2D 矩阵 Frobenius/取决于 ord）；axis 指定时沿该轴计算；保留
        ``keepdims``。内部把 axis 映射到 torch 的 ``dim``。
        参数：``x`` 张量；``ord`` 范数类型（None/2/1/'fro'/'nuc' 等，支持范围
        受 torch.linalg.norm 限制）；``axis`` int/tuple/list 或 None；``keepdims``
        bool。
        返回：torch.Tensor 范数值。
        异常：不支持的 ord/axis 组合由 torch 抛 RuntimeError；注意 torch
        ``linalg.norm`` 的 ord 语义与 numpy 对矩阵向量混合场景略有差异。
        Notes：axis 是 numpy 拼写，内部 ``dim = None if axis is None else axis``；
        对 >2D 张量且 axis=None 时，torch.linalg.norm 对 ord/dim 的要求与
        numpy.linalg.norm 可能不同（numpy 对高维通常要求显式 axis，torch
        也可能报错）；对批量矩阵请显式指定 dim/axis。
        """
        dim = None if axis is None else axis
        return torch.linalg.norm(x, ord=ord, dim=dim, keepdim=keepdims)

    @_autoconv
    def eigvalsh(self, x):
        """计算对称/厄米矩阵的特征值（实数，升序）。

        目的：对应 ``numpy.linalg.eigvalsh``，委托 ``torch.linalg.eigvalsh``；
        用于厄米矩阵谱/压缩基分析。
        参数：``x`` 形状 ``(..., n, n)`` 的对称（实）或 Hermitian（复）张量。
        返回：形状 ``(..., n)`` 实数张量特征值，默认升序（torch 与 numpy 均
        按升序）。
        异常：非方阵/整数 dtype 抛 RuntimeError；输入不保证对称时 torch 读取
        下三角并假设 Hermitian（与 numpy 类似），不会对称化整个输入。
        Notes：只返回特征值；特征向量用 ``eigh``；复数输入输出实数 dtype。
        """
        return torch.linalg.eigvalsh(x)

    @_autoconv
    def eigh(self, x):
        """计算对称/厄米矩阵的特征值与特征向量。

        目的：对应 ``numpy.linalg.eigh``，委托 ``torch.linalg.eigh``；返回
        ``(eigenvalues, eigenvectors)``，满足 ``x ≈ V diag(w) V^H``。
        参数：``x`` 形状 ``(..., n, n)`` 的实对称/复 Hermitian 张量。
        返回：tuple ``(w, V)``：w 为升序实特征值形状 ``(..., n)``；V 为列
        特征向量矩阵形状 ``(..., n, n)``。
        异常：非方阵/不支持 dtype 抛 RuntimeError。
        Notes：torch.linalg.eigh 读取下三角，上三角被忽略（调用方需确保矩阵
        Hermitian）；批量支持；与 numpy 返回值顺序一致（w, v）。
        """
        return torch.linalg.eigh(x)


# 模块级单例命名空间：通过 backend.linalg.det(...) 等 numpy 风格调用
linalg = _Linalg()
