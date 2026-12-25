"""在多个收缩之间共享中间结果（``shared_intermediates``）。

定位与职责
----------
``pyqcd.einsum`` 的 ``contract()`` 在默认情况下每调用一次就重新计算全部
中间张量；当同一个脚本反复收缩共享子表达式（例如优化循环/求导/大量同构
小收缩）时，重复计算是主要开销。本模块提供一个**线程局部、可嵌套**的共享
缓存上下文：进入 ``with shared_intermediates():`` 后，执行层对
``einsum`` / ``tensordot`` / ``transpose`` 的调用会按"操作类型 + 后端 +
输入张量对象身份 + 轴序/规范方程"做记忆化；退出上下文后恢复为无共享。

核心公开 API
------------
* :func:`shared_intermediates` —— 上下文管理器，``yield`` 一个 ``dict`` 缓存
  （可传入已有 ``cache`` 跨上下文续用，也可在上下文外先建缓存）。
* :func:`currently_sharing` —— 当前线程是否处于共享上下文。
* :func:`get_sharing_cache` —— 取当前线程栈顶的缓存字典。
* :func:`count_cached_ops` —— 统计缓存条目数量按操作类型分类。
* :func:`transpose_cache_wrap` / :func:`tensordot_cache_wrap` /
  :func:`einsum_cache_wrap` / :func:`to_backend_cache_wrap` —— 装饰器工厂，
  把对应的后端原语包成"共享时走缓存，不共享时原样透传"。

核心设计
--------
* **线程隔离**：缓存栈存放在模块级 ``_SHARING_STACK[threading.get_ident()]``
  是 ``list`` 稀疏栈——嵌套 ``with`` 只是压栈/弹栈，不互相覆盖；线程结束
  后不在共享状态里留下条目（最后一个上下文退出即删除该线程键）。
* **身份键而非值键**：记忆化键包含张量的 ``id(...)`` 与 ``backend``，因此
  两个数值相等但不同的数组不会被误当成同一个中间体复用（避免别名/变异
  引发静默错值）。``_save_tensors`` 会把参与运算的输入放进缓存，防止 Python
  回收后复用同一 ``id`` 导致缓存命中错误对象。
* **归一化**：``einsum`` 缓存键先把"输入下标 + 操作数 id"按 id 排序并做
  ``alpha_canonicalize``，从而交换律下不同参数顺序、不同索引字母但结构
  等价的调用共享同一个键；``tensordot`` 把 ``axes`` 统一成两侧轴下标元组；
  ``transpose`` 把 ``axes`` 转成元组。
* **无共享零成本**：所有 wrapper 入口先查 :func:`currently_sharing`；不在
  上下文中直接调用原函数，不建键、不写缓存、无额外 Python 对象保留。

约定与边界
----------
* 缓存生命周期由上下文（或调用方传入的 ``dict``）决定：退出上下文不会自动
  清空 ``cache``；若希望中间体及时释放，请丢弃该字典。上下文内缓存会强引用
  所有中间张量，长时间运行/大张量场景应控制作用域或分批复用。
* 同一线程支持嵌套上下文；内层退出后回到外层缓存。
* ``einsum_cache_wrap`` 的包装签名是 ``(*args, **kwargs)``，其中
  ``kwargs["backend"]`` 默认 ``"numpy"``，其余关键字原样传给后端
  ``einsum``（如 ``out=``/``dtype=``/``order=`` 不在缓存键里，需调用方自行
  注意不同参数不要在同一 cache 混用，或使用独立 cache）。
* ``get_sharing_cache()`` 在未进入共享上下文时会抛 ``IndexError``
  （内部稀疏栈为空列表），调用前应先用 :func:`currently_sharing` 判断。
* 本模块不依赖任何数组库；解析方程时才惰性导入 :mod:`.parser`，并且
  ``_alpha_canonicalize`` 内联了同样的重命名逻辑以少一次导入。

数据流
------
``_execute.py`` 在模块导入时用装饰器包装 ``_transpose``/``_tensordot``/
``_einsum``；``_expr` / ``_api`` 通过 ``shared_intermediates`` 激活共享；
用户退出上下文后所有 wrapper 自动退化为直接透传。

最小使用示例（仅文档）
----------------------
>>> import numpy as np
>>> from pyqcd.einsum._sharing import (
...     count_cached_ops, currently_sharing, shared_intermediates,
...     transpose_cache_wrap)
>>> currently_sharing()
False
>>> with shared_intermediates() as cache:
...     assert currently_sharing()
...     print(sorted(count_cached_ops(cache).items()))
[]
>>> with shared_intermediates() as cache:
...     cache[("example", 1)] = "value"
...     count_cached_ops(cache)
Counter({'example': 1})
>>> np.asarray(1).shape == ()
True
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import numbers
import threading
from collections import Counter, defaultdict
from typing import Any, Iterator

__all__ = [
    "currently_sharing",
    "get_sharing_cache",
    "shared_intermediates",
    "count_cached_ops",
    "transpose_cache_wrap",
    "tensordot_cache_wrap",
    "einsum_cache_wrap",
    "to_backend_cache_wrap",
]

#: 线程 id -> 该线程的共享缓存栈（最近进入的在末尾）。实际为
#: ``defaultdict(list)``，但只在压栈时创建条目、弹栈至空即删除线程键；
#: ``currently_sharing`` 用 ``in`` 判断，避免只读查询创建空列表条目。
_SHARING_STACK: dict[int, list[dict[Any, Any]]] = defaultdict(list)

#: 惰性导入的 ``parser`` 模块缓存（避免共享路径在只用到 numpy 的脚本里也
#: 触发无关导入）。
_PARSER: dict[str, Any] = {}


def _parser() -> Any:
    """惰性导入并缓存 :mod:`pyqcd.einsum.parser` 模块对象。

    返回
    ----
    module:
        已导入的解析器模块；首次调用走 ``importlib.import_module(".parser")``。
    """
    try:
        return _PARSER["parser"]
    except KeyError:
        module = _PARSER["parser"] = importlib.import_module(".parser", __package__)
        return module


def _parse_einsum_input(operands: Any) -> tuple[str, str, list[Any]]:
    """薄转发到 :func:`pyqcd.einsum.parser.parse_einsum_input`。

    参数
    ----
    operands:
        ``einsum`` 的完整参数元组（字符串方程 + 操作数），由
        :func:`einsum_cache_wrap` 传入。

    返回
    ----
    tuple[str, str, list[Any]]:
        ``(输入下标串, 输出下标串, 操作数列表)``。
    """
    return _parser().parse_einsum_input(operands)


def _alpha_canonicalize(equation: str) -> str:
    """按首次出现顺序重命名方程索引（本模块内联版，减少一次对象跳转）。

    参数
    ----
    equation:
        形如 ``"ab,bc->ac"`` 的方程；``",->"`` 与 ``"."`` 结构字符跳过。

    返回
    ----
    str:
        规范化索引名后的方程；与
        ``parser.alpha_canonicalize`` 算法一致（用 ``get_symbol`` 按首次
        出现顺序映射），但通过缓存的 ``_parser().get_symbol`` 取得符号表。
    """
    get_symbol = _parser().get_symbol
    rename: dict[str, str] = {}
    for name in equation:
        if name in ".,->":
            continue
        if name not in rename:
            rename[name] = get_symbol(len(rename))
    return "".join(rename.get(x, x) for x in equation)


def currently_sharing() -> bool:
    """当前线程是否处于 ``shared_intermediates`` 上下文内。

    返回
    ----
    bool:
        线程局部共享栈非空时 ``True``；不创建/修改任何条目（用 ``in`` 判断）。
    """
    return threading.get_ident() in _SHARING_STACK


def get_sharing_cache() -> dict[Any, Any]:
    """返回当前线程栈顶（最近进入的）共享缓存字典。

    返回
    ----
    dict:
        当前生效的 ``cache``；若存在嵌套上下文，返回最内层那个。

    异常
    ----
    IndexError:
        当前线程没有处于共享上下文（稀疏栈为空列表，取 ``[-1]`` 失败）。
    """
    return _SHARING_STACK[threading.get_ident()][-1]


def _add_sharing_cache(cache: dict[Any, Any]) -> None:
    """把新缓存压入当前线程的共享栈（由 ``shared_intermediates`` 调用）。"""
    _SHARING_STACK[threading.get_ident()].append(cache)


def _remove_sharing_cache() -> None:
    """弹出当前线程栈顶缓存；栈空时删除线程键，避免遗留空列表。"""
    tid = threading.get_ident()
    _SHARING_STACK[tid].pop()
    if not _SHARING_STACK[tid]:
        del _SHARING_STACK[tid]


@contextlib.contextmanager
def shared_intermediates(cache: dict[Any, Any] | None = None) -> Iterator[dict[Any, Any]]:
    """进入一个"收缩中间结果可共享"的上下文。

    参数
    ----
    cache:
        可选的外部缓存字典。为 ``None`` 时新建空 ``dict``；传入已有缓存可让
        多个上下文之间复用已经算出的中间体（注意：缓存里的张量会被强引用，
        直到该字典被丢弃）。本函数不会在退出时清空它。

    生成
    ----
    dict[Any, Any]:
        本次上下文生效的缓存字典（即 ``cache`` 或新建的字典）。

    备注
    ----
    * 支持嵌套：每次进入压栈、退出弹栈；内层可见自己的空缓存而不是外层，
      除非两者显式传入同一个 ``cache`` 对象。
    * 上下文内缓存键由各 wrapper 决定；直接读写 ``cache`` 请使用元组键，且
      第一项为操作分类名，以兼容 :func:`count_cached_ops`。
    * 异常退出时通过 ``finally`` 正常弹栈，不会泄漏共享状态。
    * ``shared_intermediates`` 保持 ``cache`` 中的引用，使中间张量在上下文
      退出后仍然存活（以便后续上下文直接命中），这是设计行为。

    最小示例
    --------
    >>> with shared_intermediates() as shared:
    ...     shared["example", 0] = 42
    ...     len(shared)
    1
    """
    if cache is None:
        cache = {}
    _add_sharing_cache(cache)
    try:
        yield cache
    finally:
        _remove_sharing_cache()


def count_cached_ops(cache: dict[Any, Any]) -> Counter:
    """统计缓存里各操作类型的条目数量。

    参数
    ----
    cache:
        共享缓存字典；要求键是可下标的元组/序列，且首元素标识操作类型
        （如 ``"einsum"``、``"tensordot"``、``"transpose"``、``"tensor"``）。

    返回
    ----
    Counter:
        ``{操作名: 条数}`` 计数；空缓存返回空 ``Counter``。

    备注
    ----
    键若不是序列或为空会在 ``key[0]`` 处抛异常；本函数为诊断/调优辅助，
    不在热路径上。
    """
    return Counter(key[0] for key in cache.keys())


def _save_tensors(*tensors: Any) -> None:
    """把参与运算的输入张量登记进共享缓存，防止其 ``id`` 被回收复用。

    参数
    ----
    tensors:
        本次运算的输入对象（任意类型）。它们以 ``("tensor", id(tensor))`` 为
        键存入当前缓存，从而在整个上下文内保持强引用；否则临时数组被回收
        后，新数组可能拿到同一 ``id``，导致后续按 ``id`` 做的缓存键错误命中
        旧中间体。
    """
    cache = get_sharing_cache()
    for tensor in tensors:
        cache["tensor", id(tensor)] = tensor


def _memoize(key: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """在共享缓存中按 ``key`` 记忆化 ``fn(*args, **kwargs)``。

    参数
    ----
    key:
        完整缓存键（通常为包含操作类型/后端/对象 id/轴序的元组）。
    fn:
        实际计算函数。
    *args / **kwargs:
        传递给 ``fn`` 的参数；只在未命中时调用。

    返回
    ----
    Any:
        命中时直接返回缓存对象；未命中时计算并写入后返回。
    """
    cache = get_sharing_cache()
    if key in cache:
        return cache[key]
    result = fn(*args, **kwargs)
    cache[key] = result
    return result


def transpose_cache_wrap(transpose: Any) -> Any:
    """把 ``transpose(array, axes, backend=...)`` 包装为共享缓存版本。

    参数
    ----
    transpose:
        原始转置函数，调用约定 ``transpose(a, axes, backend=backend)``；
        ``axes`` 为轴下标序列。

    返回
    ----
    callable:
        包装函数 ``cached_transpose(a, axes, backend="numpy")``。非共享上下文
        直接透传；共享时登记 ``a`` 的强引用，并将 ``axes`` 归一成元组后按
        ``("transpose", backend, id(a), axes)`` 命中/写入缓存。

    备注
    ----
    ``axes`` 必须是可哈希且顺序敏感的轴排列；若调用方传入 list，包装器会
    转成 tuple 再作为键。不校验 ``axes`` 是否为合法排列，由底层
    ``transpose`` 负责。
    """

    @functools.wraps(transpose)
    def cached_transpose(a, axes, backend: str = "numpy"):
        """缓存版转置：非共享时透传，共享时按 ``(backend, id(a), axes)`` 记忆化。"""
        # 非共享上下文：零额外开销地直接转发（不登记张量、不构造键）。
        if not currently_sharing():
            return transpose(a, axes, backend=backend)

        # 防止 a 在上下文内被回收后 id 复用；axes 归一为可哈希元组。
        _save_tensors(a)
        axes = tuple(axes)
        key = "transpose", backend, id(a), axes
        return _memoize(key, transpose, a, axes, backend=backend)

    return cached_transpose


def tensordot_cache_wrap(tensordot: Any) -> Any:
    """把 ``tensordot(x, y, axes=2, backend=...)`` 包装为共享缓存版本。

    参数
    ----
    tensordot:
        原始 tensordot 函数，调用约定
        ``tensordot(x, y, axes, backend=backend)``；``axes`` 可以是单个整数
        （表示最后 n 轴 vs 最前 n 轴）或两侧轴下标的二元组。

    返回
    ----
    callable:
        包装函数 ``cached_tensordot(x, y, axes=2, backend="numpy")``。非共享
        时透传；共享时登记 ``x``/``y`` 并归一化 ``axes``：

        * 整数 ``n`` → ``(x 的最后 n 个轴, y 的最前 n 个轴)``；
        * 二元组/list → 两侧各自转成 tuple。

        键为 ``("tensordot", backend, id(x), id(y), axes)``，因此轴序不同的
        调用不会错误复用。

    备注
    ----
    当 ``axes`` 为单个整数 0 时，按切片规则两侧轴集都为空（外积），与
    numpy 语义一致；括号里的轴下标必须是整数且合法（越界由底层抛出）。
    """

    @functools.wraps(tensordot)
    def cached_tensordot(x, y, axes=2, backend: str = "numpy"):
        """缓存版 tensordot：把整数轴数归一为轴对元组后按对象身份记忆化。"""
        if not currently_sharing():
            return tensordot(x, y, axes, backend=backend)

        _save_tensors(x, y)
        # 把整数轴数展开成"x 尾部轴列表 / y 前部轴列表"，再统一为元组对；
        # 这样 axes=2 与 axes=([-1],[0]) 不会因为写法不同而生成两个缓存键。
        if isinstance(axes, numbers.Number):
            axes = (
                list(range(len(x.shape)))[len(x.shape) - axes :],
                list(range(len(y.shape)))[:axes],
            )
        axes = tuple(axes[0]), tuple(axes[1])
        key = "tensordot", backend, id(x), id(y), axes
        return _memoize(key, tensordot, x, y, axes, backend=backend)

    return cached_tensordot


def einsum_cache_wrap(einsum: Any) -> Any:
    """把 ``einsum(equation, *operands, backend=...)`` 包装为共享缓存版本。

    参数
    ----
    einsum:
        原始后端 einsum，签名 ``einsum(equation, *operands, **kwargs)``。

    返回
    ----
    callable:
        包装函数 ``cached_einsum(*args, **kwargs)``。非共享上下文直接转发
        （包括 ``backend`` 关键字原样传给原函数）；共享上下文下：

        1. 弹出 ``backend``（缺省 ``"numpy"``），用 ``args`` 解析
           ``(输入下标串, 输出下标串, 操作数)``；
        2. 登记所有操作数强引用；
        3. 将 ``(下标, 操作数 id)`` 按 id 排序（消除操作数交换律差异），
           拼接下标并做索引重命名规范化；
        4. 以 ``("einsum", backend, 规范化方程, 排序后的 id 元组)`` 为键
           记忆化原始 ``einsum(equation, *operands, backend=backend)``。

    备注
    ----
    * ``out=``/``dtype=``/``order=`` 等额外 kwargs **不**进入缓存键；同一
      缓存内混用这些参数可能拿到按首个参数计算的结果，调用方应避免。
    * 缓存值可能是原地写入 ``out`` 的同一缓冲区；共享缓存的语义假定输入
      不被外部修改。
    """

    @functools.wraps(einsum)
    def cached_einsum(*args: Any, **kwargs: Any):
        """缓存版 einsum：按规范化方程 + 操作数 id 序列记忆化。"""
        # 非共享：原样透传，连 backend 都不弹出。
        if not currently_sharing():
            return einsum(*args, **kwargs)

        backend = kwargs.pop("backend", "numpy")
        equation = args[0]
        # args 形如 (equation, op0, op1, ...)；解析得到输入串/输出串/操作数列表。
        inputs, output, operands = _parse_einsum_input(args)
        inputs = inputs.split(",")

        # 保持操作数存活，确保下面用的 id() 在整个上下文内不被回收复用。
        _save_tensors(*operands)

        # hash modulo commutativity by computing a canonical ordering and names
        # 按操作数 id 排序消除参数顺序差异（id 唯一标识对象），再规范化索引名；
        # 于是 "ij,jk->ik"(A,B) 与 "jk,ij->ki"(B,A) 共享同一键。
        canonical = sorted(zip(inputs, map(id, operands)), key=lambda x: x[1])
        canonical_ids = tuple(id_ for _, id_ in canonical)
        canonical_inputs = ",".join(input_ for input_, _ in canonical)
        canonical_equation = _alpha_canonicalize(canonical_inputs + "->" + output)

        key = "einsum", backend, canonical_equation, canonical_ids
        return _memoize(key, einsum, equation, *operands, backend=backend)

    return cached_einsum


def to_backend_cache_wrap(to_backend: Any = None, constants: Any = False) -> Any:
    """把 ``to_backend(array[, constant=...])`` 包装为共享缓存版本。

    参数
    ----
    to_backend:
        待包装的转换函数；也可为 ``None`` 作为装饰器工厂使用
        （``@to_backend_cache_wrap(constants=True)``）。
    constants:
        仅当 ``to_backend is None`` 时有意义：把 ``constants`` 预绑定进返回的
        `functional.partial`，供后续装饰的函数使用。若直接对函数使用
        ``@to_backend_cache_wrap``，该参数保持默认 ``False``。

    返回
    ----
    callable:
        * ``to_backend is None`` 时返回
          ``functools.partial(to_backend_cache_wrap, constants=constants)``；
        * 否则返回包装函数：非共享上下文直接调用原函数；共享上下文按
          ``(to_backend.__name__, id(array)[, constant])`` 记忆化（``constants``
          为真时包装函数签名带 ``constant=False`` 并把它纳入键）。

    备注
    ----
    转换缓存避免在连续收缩之间重复把同一个 numpy 数组搬到 torch/cupy。
    键用函数名 + 对象 id：同一数组被转换成不同后端时若共用同一个
    ``to_backend`` 函数名（如 ``to_torch`` 与 ``to_cupy`` 不同名）可区分；
    键不含目标设备/额外选项，新选项应使用独立包装函数。
    """
    if to_backend is None:
        # 装饰器工厂形态：返回预绑定 constants 的 partial，等待函数作为第一个参数。
        return functools.partial(to_backend_cache_wrap, constants=constants)

    if constants:

        @functools.wraps(to_backend)
        def cached_to_backend(array, constant: Any = False):
            """缓存版转换（constants 模式）：键为 ``(函数名, id(array), constant)``。"""
            if not currently_sharing():
                return to_backend(array, constant=constant)

            # constant 影响转换结果（例如权重常量可驻留设备），必须进入键。
            key = to_backend.__name__, id(array), constant
            return _memoize(key, to_backend, array, constant=constant)

    else:

        @functools.wraps(to_backend)
        def cached_to_backend(array):
            """缓存版转换：键为 ``(函数名, id(array))``。"""
            if not currently_sharing():
                return to_backend(array)

            key = to_backend.__name__, id(array)
            return _memoize(key, to_backend, array)

    return cached_to_backend
