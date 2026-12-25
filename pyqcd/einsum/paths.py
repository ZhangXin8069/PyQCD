"""收缩路径优化器的名字注册表与查找入口。

定位与职责
----------
内置优化器（greedy/optimal/branch/dp）的实现都在
:mod:`pyqcd.einsum._plan_py`；本模块只维护
``名字 -> 可调用优化器`` 的映射，并提供 :func:`register_path_fn` 给外部
注册自定义路径函数。API 层（``_api._find_path``）用
:func:`is_builtin_path_name` 判断一个名字该由规划器处理还是走注册表。

核心公开 API
------------
* :data:`PATH_OPTIONS` —— 所有 :func:`get_path_fn` 可解析的名字集合（当前为 7
  个下划线叶子；用户注册名也会加入）。
* :data:`PATH_OPTIONS_MAIN` —— 对外推荐书写的 7 个叶子名字。
* :func:`get_path_fn` —— 按名字返回优化器可调用对象；未知名字抛
  ``KeyError``（消息列出全部合法选项）。
* :func:`register_path_fn` —— 注册自定义优化器；与内置名或已注册名冲突时
  抛 ``KeyError``。
* :func:`is_builtin_path_name` —— 判断名字是否归规划器（含缺省值 ``auto``）。
* :class:`PathOptimizer` / ``_BasePathOptimizer`` —— 优化器基类，供
  ``isinstance`` 检查与自定义实现继承。

名字面与 ``auto`` 的边界（重要）
--------------------------------
* 对外可写取值固定 7 个叶子：``greedy``、``optimal``、``dp``、``branch_1``、
  ``branch_2``、``branch_all``、``none``；其中 ``none`` 解析为哨兵
  :data:`_NO_PATH`（单步 n 元收缩，等价 ``optimize=False``）。
* ``auto`` 是 ``contract()`` 的**缺省值**而不是可写名字，故只在
  :data:`_IMPLICIT_DEFAULT_NAMES` 中，不在 :data:`PATH_OPTIONS`；
  ``get_path_fn("auto")`` 与已删除的 ``auto-hq``/``eager``/``opportunistic``/
  ``random-greedy*``/``branch``/连字符拼写一样抛 ``KeyError``。
* **按当前实现**，``PATH_OPTIONS`` 恰好是上述 7 个下划线拼写；连字符旧写法
  （``branch-1`` 等）与 ``dynamic-programming`` **不在** ``_BUILTIN_ATTRS``
  里，``get_path_fn`` 对它们抛 ``KeyError``。若调用方需要旧拼写，请使用
  ``_profile_cache`` 的归一化层或在调用前自行把 ``-`` 替换为 ``_``。

数据流与依赖
------------
本模块不导入 ``_plan_py`` 于模块顶层，而是经 :func:`_plan_py` 惰性
``importlib.import_module`` 并按需缓存（避免循环导入与启动开销）。模块级
``__getattr__`` 把 ``optimal``、``DynamicProgramming`` 等属性转发到规划器。

约定与边界
----------
* 名字查找统一做 ``.lower()``，但**不**把连字符/下划线互转：``branch-1``
  这类拼写不在注册表里，直接 ``KeyError``；大小写不敏感（``BRANCH_1``
  可解析）；
* ``PathOptimizer`` 是规划器提供的基类（若可用），否则退回本模块的
  ``_BasePathOptimizer`` 以保证属性总存在；
* 注册表 ``_REGISTERED`` 的键为小写名字，注册后立即加入 ``PATH_OPTIONS``；
  重新注册同名会抛错，不支持覆盖（需先另起名字或重启进程）。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum import paths
>>> paths.get_path_fn("greedy").__name__
'greedy'
>>> sorted(paths.PATH_OPTIONS)
['branch_1', 'branch_2', 'branch_all', 'dp', 'greedy', 'none', 'optimal']
>>> paths.get_path_fn("none").__name__
'_no_path'
>>> "auto" in paths.PATH_OPTIONS, paths.is_builtin_path_name("auto")
(False, True)
>>> paths.is_builtin_path_name("branch-1")
False
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

__all__ = [
    "PathOptimizer",
    "PATH_OPTIONS",
    "get_path_fn",
    "register_path_fn",
]

# Public name -> candidate attribute names in ``_plan_py`` (first hit wins).
# Later candidates are documented fallbacks used when the planner does not
# provide the specialized variant.
#
# The primary spelling uses **underscores** because it is the module attribute
# spelling (``_plan_py.branch_1``): a name that cannot be looked up exports a
# ``KeyError`` from ``get_path_fn`` for a perfectly reasonable input.
# ``branch_1`` first, its hyphen spelling as an alias below.
#
# 表里只有**七个叶子**（含下面单独加入的 ``"none"``），**拼写统一为下划线**
# （用户裁定 2026-11-18："branch* 统一使用下划线，通用性更强"）。连字符拼写
# ``branch-1`` 等**不再是可写名字**，解析时抛 ``KeyError``——保留它只会让同一路径
# 有两条拼写，README 里写哪个、配置表里存哪个都会漂移。
#
# 已删除的名字一律抛 ``KeyError``：``auto``/``auto-hq``（缺省值，不是可写名字，见
# :data:`_IMPLICIT_DEFAULT_NAMES`）、``eager``/``opportunistic``/``random-greedy``/
# ``random-greedy-128``（静默等同 ``greedy``）、``branch``（全宽 ``branch_all`` 的
# 重复入口）、三个连字符 ``branch-*``。（注意：候选元组里保留 ``"branch"`` /
# ``"dynamic_programming"`` 只是**规划器属性名**的回退顺序，不是合法的对外名字面。）
_BUILTIN_ATTRS: dict[str, tuple[str, ...]] = {
    "optimal": ("optimal",),
    "greedy": ("greedy",),
    "branch_all": ("branch_all", "branch"),
    "branch_2": ("branch_2", "branch"),
    "branch_1": ("branch_1", "branch"),
    "dp": ("dynamic_programming", "dp", "optimal"),
}


#: ``optimize="none"`` = *no optimizer*. It is not a path search: the caller
#: sends the one n-ary contraction step (``optimize=False``). The sentinel is a
#: callable so it survives the "resolves to something callable" contract, and
#: ``_api`` recognises it instead of asking the planner for a step table.
def _no_path(
    inputs: list[Any],
    output: Any,
    size_dict: dict[str, int],
    memory_limit: int | None = None,
) -> list[tuple[int, ...]]:
    """“无优化器”路径：把全部操作数按原顺序压成一步 n 元收缩。

    参数
    ----
    inputs:
        输入操作数的下标集合列表（本实现不读取内容）。
    output:
        输出下标集合（本实现不读取）。
    size_dict:
        标签到轴长的映射（本实现不读取）。
    memory_limit:
        内存上限（本实现忽略；单步 n 元收缩由执行层决定是否分块）。

    返回
    ----
    list[tuple[int, ...]]:
        恒为 ``[tuple(range(len(inputs)))]``：唯一一步消耗全部输入位置。

    备注
    ----
    该函数是 ``optimize="none"`` 的**哨兵可调用对象**（保持
    "``get_path_fn`` 返回 callable"的契约），实际执行时 API 层会识别它为
    "不规划"，直接生成单步 n 元收缩方程，不会真的调用本函数做搜索。
    """
    return [tuple(range(len(inputs)))]


_NO_PATH = _no_path

_BUILTIN_ATTRS["none"] = ()

#: Names that are **only** ever an implicit default, never a writable spelling:
#: ``_api.contract``/``contract_path`` normalise ``True``/``None`` to ``"auto"``,
#: so the planner must still plan it. It is deliberately kept out of
#: :data:`_BUILTIN_ATTRS` (hence out of :data:`PATH_OPTIONS`) so that
#: ``get_path_fn("auto")`` raises like every other removed name — ``_api._find_path``
#: decides "planner or registry" with :func:`is_builtin_path_name`, which is the
#: one place that has to know about this entry.
_IMPLICIT_DEFAULT_NAMES: frozenset[str] = frozenset({"auto"})

#: The **advertised** names — the ones a caller should write. Hyphen spellings are
#: not part of this list; under the current registry they are rejected outright.
PATH_OPTIONS_MAIN: frozenset[str] = frozenset({
    "greedy",
    "optimal",
    "dp",
    "branch_1",
    "branch_2",
    "branch_all",
    "none",
})

#: Every name :func:`get_path_fn` answers: the seven underscore leaves. Aliases
#: such as ``branch-1`` / ``branch-2`` / ``branch-all`` / ``dynamic-programming``
#: are **not** in ``_BUILTIN_ATTRS`` in this implementation and therefore raise
#: ``KeyError``; the degenerate aliases (``eager``, ``opportunistic``,
#: ``random-greedy*``), ``branch`` and the default-only ``auto``/``auto-hq`` also
#: raise ``KeyError``. ``register_path_fn`` adds new names to this set.
PATH_OPTIONS: set[str] = set(_BUILTIN_ATTRS)

#: 外部经 :func:`register_path_fn` 注册的优化器（小写名字 -> callable）。
_REGISTERED: dict[str, Callable[..., Any]] = {}

#: 惰性导入的规划器模块缓存，避免顶层循环导入。
_PLAN_MODULES: dict[str, Any] = {}


def _plan_py() -> Any:
    """惰性导入并缓存 :mod:`pyqcd.einsum._plan_py` 模块对象。

    返回
    ----
    module:
        规划器模块；首次调用执行 ``importlib.import_module("._plan_py")``，
        之后直接命中缓存。导入异常会向上传播（不吞掉）。
    """
    try:
        return _PLAN_MODULES["_plan_py"]
    except KeyError:
        module = _PLAN_MODULES["_plan_py"] = importlib.import_module("._plan_py", __package__)
        return module


class _BasePathOptimizer:
    """规划器不可用时的兜底路径优化器基类。

    与 :class:`pyqcd.einsum._plan_py.PathOptimizer` 接口同形：子类实现
    ``__call__(inputs, output, size_dict, memory_limit=None)`` 并返回线性路径。
    正常安装下 :data:`PathOptimizer` 会直接取规划器的类，本类仅作隔离兜底。
    """

    def _check_args_against_first_call(
        self,
        inputs: list[Any],
        output: Any,
        size_dict: dict[str, int],
    ) -> None:
        """校验同一优化器实例前后两次调用描述的是同一收缩问题。

        有状态优化器在首次调用时记录 ``(inputs, output, size_dict)``；之后若
        三元组有任何变化，说明调用方拿旧实例处理了新方程，立即抛
        ``ValueError`` 提示新建实例（避免静默沿用旧状态）。
        """
        args = (inputs, output, size_dict)
        if not hasattr(self, "_first_call_args"):
            self._first_call_args = args
        elif args != self._first_call_args:
            raise ValueError(
                "The arguments specifying the contraction that this path optimizer "
                "instance was called with have changed - try creating a new instance."
            )

    def __call__(
        self,
        inputs: list[Any],
        output: Any,
        size_dict: dict[str, int],
        memory_limit: int | None = None,
    ) -> Any:
        """子类必须实现的路径求解入口；基类直接抛 ``NotImplementedError``。"""
        raise NotImplementedError


def _path_optimizer_base() -> type:
    """返回规划器提供的 ``PathOptimizer`` 基类；取不到时退回兜底基类。

    这样 ``isinstance(obj, paths.PathOptimizer)`` 对规划器内实例成立，同时
    在规划器导入失败/符号缺失的极端环境下仍可用。
    """
    try:
        base = getattr(_plan_py(), "PathOptimizer", None)
    except Exception:  # pragma: no cover - planner missing or broken
        base = None
    return base if isinstance(base, type) else _BasePathOptimizer


# Subclasses of this class are recognised by ``opt_einsum`` style path dispatch
# and are instances of the planner's own ``PathOptimizer`` when it provides one.
PathOptimizer = _path_optimizer_base()


def is_builtin_path_name(name: str) -> bool:
    """判断 ``name`` 是否由 :mod:`pyqcd.einsum._plan_py` 规划（而非注册表）。

    参数
    ----
    name:
        优化器名字（大小写不敏感，内部统一 ``.lower()``）。

    返回
    ----
    bool:
        对注册表中的名字返回 ``False``（即使规划器碰巧也有同名属性——
        ``register_path_fn`` 必须能覆盖规划器本可回答的名字）；对内置 7 叶
        子及只作缺省值的 :data:`_IMPLICIT_DEFAULT_NAMES`（``auto``，已归一成
        ``False`` 时可能丢失）。与 ``_api.contract`` 将 ``True``/``None`` 归一为
        ``"auto"`` 的缺省链相衔接：该函数是唯一允许识别 ``auto`` 的地方。

    备注
    ----
    该函数只回答"归谁处理"，不保证名字合法可写：``auto`` 在这里为
    ``True``，但 :func:`get_path_fn` 对它抛 ``KeyError``。
    """
    key = name.lower()
    if key in _REGISTERED:
        return False
    return key in _BUILTIN_ATTRS or key in _IMPLICIT_DEFAULT_NAMES


def register_path_fn(name: str, fn: Callable[..., Any]) -> None:
    """注册自定义路径优化器 ``fn``，命名为 ``name``（大小写归一为小写）。

    参数
    ----
    name:
        新名字；会做 ``.lower()``。不能与内置名（``_BUILTIN_ATTRS``）或已注册
        名字重复。
    fn:
        可调用对象，签名应与内置优化器一致：
        ``fn(inputs, output, size_dict, memory_limit=None) -> list[tuple[int, ...]]``。

    异常
    ----
    KeyError:
        ``name`` 与内置或已注册优化器冲突（消息含冲突名）。

    副作用
    ------
    写入 ``_REGISTERED`` 并把小写名字加入 :data:`PATH_OPTIONS`；之后
    :func:`get_path_fn` 优先返回 ``fn``。
    """
    key = name.lower()
    if key in _REGISTERED or key in _BUILTIN_ATTRS:
        raise KeyError(f"Path optimizer '{name}' already exists.")

    _REGISTERED[key] = fn
    PATH_OPTIONS.add(key)


def get_path_fn(name: str) -> Any:
    """按名字获取路径优化器函数/可调用对象。

    参数
    ----
    name:
        优化器名（不区分大小写）。可解析：

        * 注册表 ``_REGISTERED`` 中由 :func:`register_path_fn` 注册的名字；
        * ``"none"`` → :data:`_NO_PATH` 哨兵（不规划）；
        * 内置叶子 ``greedy`` / ``optimal`` / ``dp`` / ``branch_1`` /
          ``branch_2`` / ``branch_all``。

    返回
    ----
    Any:
        优化器可调用对象；内置名字经 :func:`_plan_py` 惰性解析并按候选属性
        名顺序（``_BUILTIN_ATTRS``）取第一个存在者，例如 ``branch_all``
        先找 ``branch_all``，找不到才退回 ``branch``。

    异常
    ----
    KeyError:
        ``name`` 不在以上名字面（含 ``auto``、``auto-hq``、``eager`` 以及
        连字符旧写法 ``branch-1`` 等）；错误消息列出
        ``sorted(PATH_OPTIONS)``。

    兼容性备注
    ----------
    ``auto`` **不是**合法名字：它只是 ``optimize`` 的缺省值
    （:data:`_IMPLICIT_DEFAULT_NAMES`），故这里与其它已删拼写一样抛错。
    当前实现中 ``PATH_OPTIONS`` 与 ``_BUILTIN_ATTRS`` 只含 7 个下划线拼写
    （另加用户注册名），没有连字符别名对象。
    """
    key = name.lower()

    # 1) 用户注册优先于内置解析（注册表别名解析后是同一函数对象）。
    try:
        return _REGISTERED[key]
    except KeyError:
        pass

    # 2) "none" 不是路径搜索，返回单步哨兵。
    if key == "none":
        return _NO_PATH

    # 3) 内置优化器：按候选属性名顺序惰性解析；候选缺失则继续下一个。
    #    注意 ``branch-1`` 等连字符写法不在 ``_BUILTIN_ATTRS`` 里，直接落入末尾
    #    的 ``KeyError``；候选里的 ``branch`` / ``dynamic_programming`` 只是
    #    规划器属性回退，不是对外可写名字。
    candidates = _BUILTIN_ATTRS.get(key)
    if candidates is not None:
        plan = _plan_py()
        for attr in candidates:
            fn = getattr(plan, attr, None)
            if fn is not None:
                return fn

    raise KeyError(
        f"Path optimizer '{name}' not found, valid options are {sorted(PATH_OPTIONS)}."
    )


# Alias kept for parity with ``opt_einsum.paths._PATH_OPTIONS`` consumers that
# only iterate over the registered names.
_PATH_OPTIONS = PATH_OPTIONS


def __getattr__(name: str) -> Any:
    """把未在本模块定义的属性转发到规划器模块。

    参数
    ----
    name:
        属性名。双下划线名称（如 ``__path__`` / ``__wrapped__``）立即抛
        ``AttributeError``，避免干扰 Python 协议探测。

    返回
    ----
    Any:
        ``getattr(_plan_py(), name)`` 的结果，例如 ``optimal``、
        ``DynamicProgramming``。

    异常
    ----
    AttributeError:
        规划器也没有该属性时抛 ``AttributeError``（不带出内部异常链）。
    """
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        return getattr(_plan_py(), name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
