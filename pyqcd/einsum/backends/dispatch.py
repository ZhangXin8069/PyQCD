"""把数组操作分派到对应的后端库（numpy/cupy/torch/jax/dask 等）。

定位与职责
----------
``pyqcd.einsum`` 需要在不强依赖任何可选数组库的前提下，按调用方传入的
数组类型工作时找到正确的 ``einsum``/``tensordot``/``transpose`` 实现。本模块
提供：

* :func:`get_func` / :func:`has_einsum` / :func:`has_tensordot` —— 按
  ``(函数名, 后端名)`` 惰性导入并缓存后端原语；
* :func:`infer_backend` / :func:`parse_backend` —— 从数组类模块名推断后端名；
* :func:`build_expression` / :func:`evaluate_constants` / :func:`has_backend`
  / ``to_*`` / ``to_backend`` —— 供 :class:`pyqcd.einsum._expr.ContractExpression`
  使用的 numpy 转换后端（把 numpy 输入转到目标后端计算，再转回 numpy）；
* 特殊适配：非 ASCII 索引符号重命名（:func:`_ascii_equation` /
  :func:`_wrap_einsum`）、``out=`` 回填补偿（后端不支持 ``out`` 时先算再写回）、
  torch 的 transpose/tensordot/einsum 兼容垫片。

Functions are imported lazily and memoized so that importing
:mod:`pyqcd.einsum` never pulls in optional libraries.

核心 API
--------
* :func:`get_func(func, backend="numpy", default=None)` —— 取后端函数；
  优先查模块级缓存，未命中则 :func:`_import_func`（先查垫片表 ``_SHIMS``，
  再按 ``_aliases`` 映射 import 模块并 ``getattr``）。
* :func:`has_einsum` / :func:`has_tensordot` —— 带缓存的存在性探测。
* :func:`infer_backend` —— 按 ``type(x).__module__`` 顶层名（按类缓存）。
* :func:`parse_backend` —— ``"auto"`` 时取首数组推断，若目标后端没有
  ``tensordot`` 则退回 ``"numpy"``。
* :func:`to_torch` / :func:`to_cupy` / :func:`to_jax` / :func:`to_dask` ——
  转换函数（被 :func:`to_backend_cache_wrap` 包装为共享缓存版）；
  :func:`to_backend` 按名分派（numpy/未知名原样返回）。
* :func:`build_expression` / :func:`evaluate_constants` —— 生成闭包在目标
  后端执行预规划的 :class:`~pyqcd.einsum._expr.ContractExpression`。
* :data:`CONVERT_BACKENDS` / :data:`EVAL_CONSTS_BACKENDS` —— 支持转换的
  后端名元组（均为 ``_TO_BACKEND`` 的键）。

数据流与依赖
------------
``_execute.get_backend_func`` 先调用本模块 :func:`get_func`，失败时再走
importlib 回退（本模块内部也有同样的回退结构）；``_expr.ContractExpression``
在调用期用 :func:`parse_backend` 判后端，需要跨后端转换时走
:func:`build_expression`/``_TO_BACKEND``；``_api`` 也使用 :func:`get_func`。
除 numpy 外所有库都在函数内 ``importlib.import_module``，模块导入本身不
拉入可选依赖。

约定与边界
----------
* **缓存键与 default**：``_cached_funcs`` 以 ``(func, backend)`` 为键（区分
  大小写、不含 ``default``）。若以某个非 ``None`` ``default`` 首次调用
  ``get_func`` 且目标函数缺失，会把该 ``default`` 缓存为其后的返回值——
  后续同 ``(func, backend)`` 的调用将忽略不同 ``default``。当前内部调用
  只用 ``default=None`` 或已存在函数。
* **存在性探测**只捕获 ``AttributeError`` / ``ModuleNotFoundError``：
  可选库内部因缺依赖抛出的其它 ``ImportError`` 会向上传播（例如装了
  torch 但坏掉的场景）。
* **``out=`` 补偿**：torch 没有 ``out=`` 参数。``_torch_einsum`` 显式抛带
  ``"out"`` 字样的 ``TypeError``；``_wrap_einsum`` 仅在异常消息含 ``"out"``
  且调用方确实传了 ``out`` 时捕获，改为先算再检查形状并写回 ``out[...]``。
  其他 ``TypeError`` 原样抛出。``_torch_einsum`` 会静默忽略其余未知 kwargs
  （注释说明 dtype/casting/order 在 torch 无对应物）。
* **非 ASCII 索引**：部分后端拒绝 Unicode 索引字符；``_wrap_einsum`` 在
  调用前把前 52 个非 ASCII 标签映射为 ``a-zA-Z``（超过 52 个保持原样，
  这时后端仍可能报错），仅影响传入后端的方程字符串，不改变外部缓存键。
* **torch tensordot 回退**：旧 torch 没有 ``torch.tensordot`` 时用
  ``torch.einsum`` 构造方程模拟；构造用 ``_SYMBOLS_BASE`` 最多 52 个唯一
  符号，参与收缩的全部轴标签数不能超过 52（否则 ``next`` 抛
  ``StopIteration``）。
* **转换后端**只有 ``torch/pytorch/cupy/jax/jaxlib/dask``；numpy 不在此表
  （``to_backend`` 对 numpy/未知名是恒等返回，``has_backend("numpy")`` 为
  ``False``）。
* ``build_expression`` 的 ``arrays`` 参数当前未使用（保留接口形状）；
  生成的闭包把目标后端名原样（不转小写）传给 ``expr._contract``。
* ``to_torch`` 会把 CPU/GPU 目标固定为「有 CUDA 则 ``"cuda"``，否则
  ``"cpu"``」，并按数组/张量转换；已是 torch.Tensor 返回自身（不检查设备）。
* ``infer_backend`` 对类做无界 ``lru_cache``；类对象可哈希，缓存只随新类
  增长（正常程序类数量有限）。
* 本模块不修改传入数组（除非 ``out=`` 回填语义由调用方显式要求）。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum.backends.dispatch import (
...     get_func, has_einsum, infer_backend, parse_backend)
>>> infer_backend([1, 2])
'builtins'
>>> parse_backend([], "auto")
'numpy'
>>> has_einsum("numpy")
True
>>> callable(get_func("einsum", "numpy"))
True
>>> get_func("definitely_missing_xyz", "numpy", default="fallback")
'fallback'
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Any, Callable, Sequence

from .._sharing import to_backend_cache_wrap

__all__ = [
    "get_func",
    "has_einsum",
    "has_tensordot",
    "infer_backend",
    "parse_backend",
    "build_expression",
    "evaluate_constants",
    "has_backend",
    "to_backend",
    "to_torch",
    "to_cupy",
    "to_jax",
    "to_dask",
]

# known non top-level imports
#: 后端别名 -> 可导入模块路径。用于 ``get_func``/``_import_func``；注意
#: ``backend`` 键的查找区分大小写（仅 ``_SHIMS`` 会先 ``.lower()``）。
_aliases: dict[str, str] = {
    "dask": "dask.array",
    "theano": "theano.tensor",
    "jax": "jax.numpy",
    "jaxlib": "jax.numpy",
    "autograd": "autograd.numpy",
    "mars": "mars.tensor",
    "cupy": "cupy",
    "torch": "torch",
    "pytorch": "torch",
    "tensorflow": "tensorflow",
    "sparse": "sparse",
    # numpy handles object arrays itself, so ``backend="object"`` just uses it
    "object": "numpy",
}

#: 52 个 ASCII 字母；用于非 ASCII 方程的索引重命名与旧 torch 的 tensordot 模拟。
_SYMBOLS_BASE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _ascii_equation(equation: str) -> str:
    """把方程中的非 ASCII 索引字符重命名为 ``a-zA-Z``（最多 52 个）。

    参数
    ----
    equation:
        einsum 方程字符串；ASCII 时直接原样返回。

    返回
    ----
    str:
        结构字符（``",->"``）保持不动；其余不同字符按字典序依次映射到
        ``_SYMBOLS_BASE`` 的前 52 个字母，超出部分保持原字符（可能仍不被
        后端接受）。映射仅依赖字符集合排序，同一方程每次结果一致。

    备注
    ----
    ``opt_einsum`` 在自己的 einsum 包装里做同类重命名；本库执行层直接派发
    到后端，因此在派发层补上才能让 Unicode 方程在所有路径可用。
    """
    if equation.isascii():
        return equation
    symbols = sorted(set(equation) - set(",->"))
    replacer = {c: _SYMBOLS_BASE[i] for i, c in enumerate(symbols) if i < len(_SYMBOLS_BASE)}
    return "".join(replacer.get(c, c) for c in equation)


def _wrap_einsum(fn: Callable[..., Any]) -> Callable[..., Any]:
    """把后端 ``einsum`` 包装：补非 ASCII 重命名与 ``out=`` 回填补偿。

    ``opt_einsum`` renames such symbols inside its own einsum wrapper; the
    execution layer dispatches straight to the backend, so the renaming has to
    happen here for unicode equations to work on every path.

    参数
    ----
    fn:
        原始后端 einsum，签名 ``fn(equation, *operands, **kwargs)``。

    返回
    ----
    callable:
        包装函数 ``einsum(equation, *operands, **kwargs)``：

        * 方程非 ASCII 时先 :func:`_ascii_equation`；
        * 正常调用 ``fn(equation, *operands, **kwargs)``；
        * 若抛 ``TypeError`` 且调用方传了 ``out=`` 且异常消息包含 ``"out"``：
          弹出 ``out``，再次调用 ``fn(equation, *operands, **kwargs)`` 得到
          ``result``，校验 ``result.shape == out.shape``（不等抛
          ``ValueError``），执行 ``out[...] = result`` 后返回 ``out``；
        * 其他异常原样抛出。

    备注
    ----
    包装后保留 ``__name__`` 与 ``__doc__``；``out=`` 结果以 ``[...]`` 整块
    写入，保持与 numpy ``einsum(out=...)`` 相同的"返回同一缓冲"语义。仅在
    后端 TypeError 消息含 ``"out"`` 时启用补偿，避免吞掉其它类型错误。
    """

    def einsum(equation: Any, *operands: Any, **kwargs: Any) -> Any:
        """适配后的 einsum 入口：非 ASCII 方程先重命名，失败时按 ``out`` 补偿。"""
        if isinstance(equation, str) and not equation.isascii():
            equation = _ascii_equation(equation)
        try:
            return fn(equation, *operands, **kwargs)
        except TypeError as exc:
            # cupy/torch 的 einsum 没有 ``out=`` 参数，而 numpy 有、opt_einsum 也
            # 支持（它在自己的层里做回填）。这里按同样的语义补偿：先算出结果，
            # 再写回调用方给的数组。
            out = kwargs.pop("out", None)
            if out is None or "out" not in str(exc):
                raise
            result = fn(equation, *operands, **kwargs)
            if getattr(result, "shape", None) != getattr(out, "shape", None):
                raise ValueError(
                    f"output parameter shape {tuple(out.shape)} does not match "
                    f"contraction result shape {tuple(getattr(result, 'shape', ())) }")
            out[...] = result
            return out

    einsum.__name__ = getattr(fn, "__name__", "einsum")
    einsum.__doc__ = getattr(fn, "__doc__", None)
    return einsum


def _torch_module() -> Any:
    """惰性导入并返回 ``torch`` 模块（仅在真正用到 torch 路径时调用）。"""
    return importlib.import_module("torch")


def _torch_transpose(a: Any, axes: Sequence[int]) -> Any:
    """torch 版 transpose 垫片：``a.permute(*axes)``。

    参数
    ----
    a:
        torch.Tensor。
    axes:
        轴排列序列；展开为 ``permute`` 的可变参数。
    """
    return a.permute(*axes)


def _torch_einsum(equation: str, *operands: Any, **kwargs: Any) -> Any:
    """torch 版 einsum 垫片（无 ``out=`` 等价物，必须显式拒绝）。

    参数
    ----
    equation:
        方程字符串（内部会再过一次 :func:`_ascii_equation` 以兼容旧 torch）。
    *operands:
        torch 张量。
    **kwargs:
        只识别 ``out``：出现即抛 ``TypeError``（消息含 ``"out"``，供
        :func:`_wrap_einsum` 捕获做回填补偿）；其它关键字被**静默忽略**
        （虽然注释提到 dtype/casting/order 在 torch 无对应物，但实现不校验）。

    异常
    -------
    TypeError:
        调用方传了 ``out=``。
    """
    # ``out``/``dtype``/``casting``/``order`` have no torch equivalent.
    #
    # ``out`` 必须**显式拒绝**，不能静默丢弃（2026-11-15 巡查实证的静默错答）：
    # ``_wrap_einsum`` 靠 ``except TypeError`` + ``"out" in str(exc)`` 触发回填补偿，
    # 而本函数原先用 ``**kwargs`` 悄悄吃掉 ``out``、从不抛错，于是补偿永不生效、
    # 调用方缓冲区一个字节都没写，函数却正常返回 ``out``（实测 buf 全 NaN 而
    # ``r is buf`` 为真）。抛出与 numpy 同形的错误文本即可让补偿按设计工作。
    if "out" in kwargs:
        raise TypeError(
            "einsum() got an unexpected keyword argument 'out' "
            "(the torch backend has no out= equivalent)")
    return _torch_module().einsum(_ascii_equation(equation), *operands)


def _torch_tensordot(x: Any, y: Any, axes: Any = 2) -> Any:
    """torch 版 tensordot 垫片：优先原生 ``torch.tensordot``，旧版用 einsum 模拟。

    参数
    ----
    x, y:
        torch 张量。
    axes:
        整数（后 n 轴 vs 前 n 轴）、两侧轴下标二元组，或单侧为整数的混合
        形式。

    返回
    ----
    Any:
        收缩结果。

    回退实现说明
    ------------
    当 ``torch.tensordot`` 不存在时，构造 einsum 方程：为每对收缩轴分配同一
    符号，为每个未收缩轴分配独立符号并追加到输出；``out_ix`` 顺序为"x 的
    未收缩轴（按原序）→ y 的未收缩轴"，与 tensordot 语义一致。最多支持
    52 个不同符号（复用 ``_SYMBOLS_BASE``）。
    """
    torch = _torch_module()
    if hasattr(torch, "tensordot"):
        return torch.tensordot(x, y, dims=axes)

    xnd, ynd = x.dim(), y.dim()
    if isinstance(axes, int):
        axes = (range(xnd - axes, xnd), range(axes))
    if isinstance(axes[0], int):
        axes = (axes[0],), axes[1]
    if isinstance(axes[1], int):
        axes = axes[0], (axes[1],)

    x_ix: list[Any] = [None] * xnd
    y_ix: list[Any] = [None] * ynd
    out_ix: list[str] = []
    available = iter(_SYMBOLS_BASE)
    # 先为每个收缩轴对分配同一符号（x/y 对应位置）。
    for ax1, ax2 in zip(*axes):
        repeat = next(available)
        x_ix[ax1] = repeat
        y_ix[ax2] = repeat
    # 再为 x 的剩余轴分配独立符号并记入输出（保持 x 轴相对顺序）。
    for i in range(xnd):
        if x_ix[i] is None:
            leave = next(available)
            x_ix[i] = leave
            out_ix.append(leave)
    # y 的剩余轴同理（排在 x 之后）。
    for i in range(ynd):
        if y_ix[i] is None:
            leave = next(available)
            y_ix[i] = leave
            out_ix.append(leave)
    return _torch_einsum("{},{}->{}".format(*map("".join, (x_ix, y_ix, out_ix))), x, y)


# numpy-compatible wrappers for backends whose top level API differs
#
# ``einsum`` 一律过 :func:`_wrap_einsum`：只有它知道怎么把 ``out=`` 补偿给没有该
# 参数的 backend（先算再回填）。``_SHIMS`` 是**静态表**，``get_func`` 对它会跳过
# 第 200 行的包装，所以这里必须显式包一层——否则 ``_torch_einsum`` 抛出的
# ``TypeError`` 无处可接，调用方拿到异常而非回填结果（2026-11-15 巡查实证）。
_SHIMS: dict[str, dict[str, Callable[..., Any]]] = {
    "torch": {
        "transpose": _torch_transpose,
        "einsum": _wrap_einsum(_torch_einsum),
        "tensordot": _torch_tensordot,
    },
    "pytorch": {
        "transpose": _torch_transpose,
        "einsum": _wrap_einsum(_torch_einsum),
        "tensordot": _torch_tensordot,
    },
}

#: ``(func, backend) -> 函数`` 缓存；预填了 numpy 的 tensordot/transpose。
_cached_funcs: dict[tuple[str, str], Any] = {}

try:
    import numpy as np

    _cached_funcs[("tensordot", "numpy")] = np.tensordot
    _cached_funcs[("transpose", "numpy")] = np.transpose
except ModuleNotFoundError:  # pragma: no cover - numpy is a hard dependency
    pass


def _import_func(func: str, backend: str, default: Any = None) -> Any:
    """导入 ``{backend}.{func}``；缺失时按约定返回 ``default`` 或抛错。

    参数
    ----
    func:
        函数名（如 ``"einsum"``、``"tensordot"``、``"transpose"``）。
    backend:
        后端名（先按小写查 ``_SHIMS``；查模块时按原样查 ``_aliases``）。
    default:
        模块或属性缺失时的返回值；``None``（缺省）表示缺失即抛错。

    返回
    ----
    Any:
        解析到的函数，或 ``default``。

    异常
    -------
    ModuleNotFoundError:
        后端模块无法导入且未给 ``default``。
    AttributeError:
        模块存在但缺少该函数且未给 ``default``（消息带后端与函数名提示）。

    处理顺序
    --------
    1. 查 ``_SHIMS[backend.lower()][func]``（torch 系列的垫片已自行包装）；
    2. ``importlib.import_module(_aliases.get(backend, backend))``；导入失败
       且无 ``default`` 时重新抛出，否则返回 ``default``；
    3. 给了 ``default`` → ``getattr(lib, func, default)``；
    4. 未给 ``default`` → ``getattr(lib, func)``，缺失抛统一 ``AttributeError``；
    5. 未给 ``default`` 且 ``func == "einsum"`` 时对结果套 :func:`_wrap_einsum`
       （带 ``default`` 的兜底路径不包装）。
    """
    # 垫片表优先（torch/pytorch 的 einsum 已在表内包好 out 补偿）。
    shim = _SHIMS.get(backend.lower(), {}).get(func)
    if shim is not None:
        return shim

    try:
        lib = importlib.import_module(_aliases.get(backend, backend))
    except ModuleNotFoundError:
        if default is None:
            raise
        return default

    if default is not None:
        return getattr(lib, func, default)

    try:
        found = getattr(lib, func)
    except AttributeError:
        message = (
            "{} doesn't seem to provide the function {} - see the backend documentation "
            "for details on which functions are required for which contractions."
        )
        raise AttributeError(message.format(backend, func)) from None

    # 统一包装：非 ASCII 方程重命名 + out= 回填补偿（numpy/cupy 等同样适用）。
    return _wrap_einsum(found) if func == "einsum" else found


def get_func(func: str, backend: str = "numpy", default: Any = None) -> Any:
    """返回后端函数 ``{backend}.{func}``（带缓存），缺失时可按 ``default`` 兜底。

    参数
    ----
    func:
        函数名（如 ``"einsum"``）。
    backend:
        后端名（缺省 ``"numpy"``）；键区分大小写（垫片查找除外）。
    default:
        缺失时的返回值；``None`` 表示让导入/属性错误抛出。

    返回
    ----
    Any:
        缓存中的函数对象（``einsum`` 已经 :func:`_wrap_einsum` 包装）。

    备注
    ----
    缓存键只有 ``(func, backend)``，不包含 ``default``：首次用非 ``None``
    default 兜底成功后，该兜底值会被缓存并被后续调用共享。
    """
    try:
        return _cached_funcs[func, backend]
    except KeyError:
        fn = _import_func(func, backend, default)
        _cached_funcs[func, backend] = fn
        return fn


_has_einsum: dict[str, bool] = {}


def has_einsum(backend: str) -> bool:
    """判断后端是否提供 ``einsum``（结果按后端名缓存）。

    只捕获 ``AttributeError`` / ``ModuleNotFoundError`` 视为不存在；其它
    ``ImportError`` 会传播（见模块文档约定）。结果缓存后同进程后续调用不再
    重新导入。
    """
    try:
        return _has_einsum[backend]
    except KeyError:
        try:
            get_func("einsum", backend)
            _has_einsum[backend] = True
        except (AttributeError, ModuleNotFoundError):
            _has_einsum[backend] = False
        return _has_einsum[backend]


_has_tensordot: dict[str, bool] = {}


def has_tensordot(backend: str) -> bool:
    """判断后端是否提供 ``tensordot``（结果按后端名缓存）。

    与 :func:`has_einsum` 同口径，缓存存于 ``_has_tensordot``。
    """
    try:
        return _has_tensordot[backend]
    except KeyError:
        try:
            get_func("tensordot", backend)
            _has_tensordot[backend] = True
        except (AttributeError, ModuleNotFoundError):
            _has_tensordot[backend] = False
        return _has_tensordot[backend]


@lru_cache(maxsize=None)
def _infer_backend_class(cls: type) -> str:
    """按类缓存其顶层模块名（如 ``numpy.ndarray`` -> ``"numpy"``）。"""
    return cls.__module__.split(".")[0]


def infer_backend(x: Any) -> str:
    """从对象所属类的模块名推断后端名（取 ``__module__`` 第一段）。

    参数
    ----
    x:
        任意对象（数组、张量或普通 Python 对象如 list）。

    返回
    ----
    str:
        顶层模块名，例如 ``"numpy"``、``"cupy"``、``"torch"``、``"builtins"``。

    备注
    ----
    以类为粒度做无界缓存（``lru_cache``）；同一类型对象后续推断不再查属性。
    """
    return _infer_backend_class(x.__class__)


def parse_backend(arrays: Sequence[Any], backend: str | None = "auto") -> str:
    """解析 ``backend="auto"``：按首个数组推断，缺 ``tensordot`` 时退回 numpy。

    参数
    ----
    arrays:
        输入数组序列（只读取 ``arrays[0]`` 与 ``len(arrays)``）。
    backend:
        显式后端名（原样返回，不做合法性校验）；``"auto"`` 或 ``None`` 走
        推断。

    返回
    ----
    str:
        显式 backend；空序列 → ``"numpy"``；否则取 ``infer_backend(arrays[0])``，
        若 ``has_tensordot(该后端)`` 为假则回退 ``"numpy"``（有些数组库的
        顶层名并非可用 einsum 后端，例如自定义类或 numpy 包装类）。
    """
    if (backend != "auto") and (backend is not None):
        return backend
    if not len(arrays):
        return "numpy"
    backend = infer_backend(arrays[0])

    # some arrays are defined in modules that don't implement tensordot
    # etc. so instead default to numpy
    if not has_tensordot(backend):
        return "numpy"

    return backend


##### backend conversion (used by ``ContractExpression``)
# 以下转换函数都被 ``to_backend_cache_wrap`` 装饰：在 shared_intermediates
# 上下文内按 (函数名, id(array), [constant]) 记忆化；上下文外直接透传。


@to_backend_cache_wrap
def to_torch(array: Any) -> Any:
    """把 ``array`` 转换为 torch 张量（共享上下文内按对象身份缓存）。

    参数
    ----
    array:
        输入数组；已是 ``torch.Tensor`` 时原样返回（不迁移设备）。
        否则先 ``np.asanyarray(array)``，再 ``torch.as_tensor(...)`` 并移到
        ``"cuda"``（若 ``torch.cuda.is_available()``）或 ``"cpu"``。

    返回
    ----
    torch.Tensor:
        转换后的张量。
    """
    torch = _torch_module()
    if isinstance(array, torch.Tensor):
        return array
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.as_tensor(np.asanyarray(array)).to(device)


@to_backend_cache_wrap
def to_cupy(array: Any) -> Any:
    """把 ``array`` 转换为 cupy 数组（``cupy.asarray``）。"""
    return importlib.import_module("cupy").asarray(array)


@to_backend_cache_wrap
def to_jax(array: Any) -> Any:
    """把 ``array`` 转换为 jax 数组（``jax.numpy.asarray``）。"""
    return importlib.import_module("jax.numpy").asarray(array)


@to_backend_cache_wrap
def to_dask(array: Any) -> Any:
    """把 ``array`` 转换为 dask 数组（``dask.array.asarray``）。"""
    return importlib.import_module("dask.array").asarray(array)


def _from_torch(array: Any) -> Any:
    """把 torch 结果转回 numpy：先 ``detach``（若可）再 ``cpu`` 再 ``.numpy()``。"""
    if hasattr(array, "detach"):
        array = array.detach()
    if hasattr(array, "cpu"):
        array = array.cpu()
    return array.numpy()


def _from_cupy(array: Any) -> Any:
    """把 cupy 结果转回 numpy（``cupy.asnumpy``）。"""
    return importlib.import_module("cupy").asnumpy(array)


def _from_jax(array: Any) -> Any:
    """把 jax 结果转回 numpy（``numpy.asanyarray``；会触发设备→主机拷贝）。"""
    return np.asanyarray(array)


def _from_dask(array: Any) -> Any:
    """把 dask 结果转回 numpy：先 ``.compute()` 再 ``numpy.asanyarray``。"""
    return np.asanyarray(array.compute())


#: 后端名（含别名）-> 转过去函数。
_TO_BACKEND: dict[str, Callable[[Any], Any]] = {
    "torch": to_torch,
    "pytorch": to_torch,
    "cupy": to_cupy,
    "jax": to_jax,
    "jaxlib": to_jax,
    "dask": to_dask,
}

#: 后端名（含别名）-> 转回 numpy 函数。
_FROM_BACKEND: dict[str, Callable[[Any], Any]] = {
    "torch": _from_torch,
    "pytorch": _from_torch,
    "cupy": _from_cupy,
    "jax": _from_jax,
    "jaxlib": _from_jax,
    "dask": _from_dask,
}

#: 支持 numpy 转换的后端名元组（``_TO_BACKEND`` 的键，含 ``pytorch``/``jaxlib`` 别名）。
CONVERT_BACKENDS = tuple(_TO_BACKEND)
#: 支持"带转换求值常数"的后端名元组（当前与 ``CONVERT_BACKENDS`` 相同）。
EVAL_CONSTS_BACKENDS = tuple(_TO_BACKEND)


def has_backend(backend: str) -> bool:
    """判断后端是否支持 numpy 转换（即是否在 ``_TO_BACKEND`` 中，大小写不敏感）。"""
    return str(backend).lower() in _TO_BACKEND


def build_expression(backend: str, arrays: Sequence[Any], expr: Any) -> Any:
    """为 ``expr`` 构造"numpy 输入 → 目标后端计算 → numpy 输出"的闭包。

    numpy arrays are converted to ``backend`` on the way in and the result is
    converted back to numpy, matching ``opt_einsum``'s conversion backends.

    参数
    ----
    backend:
        目标后端名（如 ``"torch"``）；内部用小写查表，但传给
        ``expr._contract`` 时用原始字符串。
    arrays:
        占位参数（当前实现未使用；``ContractExpression`` 传调用数组以保持
        接口统一）。
    expr:
        :class:`~pyqcd.einsum._expr.ContractExpression` 实例。

    返回
    ----
    callable:
        ``converted_contract(*args)``：逐个把 ``args`` 转到目标后端，调用
        ``expr._contract(..., backend=backend)``，把结果用对应 ``_FROM_BACKEND``
        转回 numpy 后返回。``out=`` 不在此闭包处理（转换路径不写回）。

    异常
    -------
    KeyError:
        ``backend`` 不支持 numpy 转换（消息为 ``Backend '<backend>' does not
        support numpy conversion.``）。
    """
    key = str(backend).lower()
    to_fn = _TO_BACKEND.get(key)
    if to_fn is None:
        raise KeyError(f"Backend '{backend}' does not support numpy conversion.")
    from_fn = _FROM_BACKEND[key]

    def converted_contract(*args: Any) -> Any:
        """把参数转到目标后端求值，再把结果转回 numpy。"""
        result = expr._contract([to_fn(x) for x in args], backend=backend)
        return from_fn(result)

    return converted_contract


def evaluate_constants(backend: str, arrays: Sequence[Any], expr: Any) -> Any:
    """把常数槽位转到 ``backend`` 后求常数子图（``None`` 槽位留给调用方）。

    参数
    ----
    backend:
        目标后端名（小写查表；传给 ``expr`` 时原样）。
    arrays:
        与原始操作数等长的列表；``None`` 表示非常数槽位（保持 ``None``），
        非 ``None`` 值经对应 ``to_*`` 转换。
    expr:
        :class:`~pyqcd.einsum._expr.ContractExpression`。

    返回
    ----
    Any:
        ``expr(*const_arrays, backend=backend, evaluate_constants=True)`` 的
        结果，即 ``(已求值操作数列表, 剩余步骤表)``。

    异常
    -------
    KeyError:
        ``backend`` 不支持 numpy 转换。
    """
    key = str(backend).lower()
    to_fn = _TO_BACKEND.get(key)
    if to_fn is None:
        raise KeyError(f"Backend '{backend}' does not support numpy conversion.")

    # 保留 None 槽位（运行时才会填充的非常数操作数），只转换常数数组。
    const_arrays = [None if array is None else to_fn(array) for array in arrays]
    return expr(*const_arrays, backend=backend, evaluate_constants=True)


def to_backend(array: Any, backend: str = "numpy") -> Any:
    """把 ``array`` 转换到指定后端；numpy 或未知后端名原样返回。

    参数
    ----
    array:
        输入数组。
    backend:
        目标后端名（大小写不敏感；缺省 ``"numpy"``）。

    返回
    ----
    Any:
        ``_TO_BACKEND`` 命中时转换后的数组；否则原 ``array``（不报错）。
    """
    to_fn = _TO_BACKEND.get(str(backend).lower())
    return array if to_fn is None else to_fn(array)
