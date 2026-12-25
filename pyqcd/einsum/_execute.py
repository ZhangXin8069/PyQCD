"""``pyqcd.einsum`` 的通用执行核心（按步骤表逐步求值）。

定位与职责
----------
本模块消费规划器产出的 ``contraction_list``（每步为
``(inds, idx_removed, einsum_str, remaining, do_blas)``），在选定的数组后端
上按步执行。语义与 ``opt_einsum.contract._core_contract`` 对齐：尽量用
``tensordot``/BLAS 直派减少转置，必要时用 ``transpose`` 校正轴序；最后一步
若调用方给了 ``out``，结果直接写入该缓冲区。它还负责：

* 按操作数类型解析后端（``auto``）；
* 惰性获取后端原语（``einsum``/``tensordot``/``transpose``）并缓存；
* 把三个原语包成 :mod:`._sharing` 的共享缓存版本（``shared_intermediates``）；
* 常数求值模式（``evaluate_constants``）下在遇到运行时操作数时提前停止并
  返回剩余计划。

Consumes a contraction plan produced by the planning layer and performs the
contractions on the active backend. Mirrors ``opt_einsum.contract._core_contract``
semantics while avoiding redundant transposes and offering optional buffer reuse.

核心公开 API
------------
* :func:`execute_plan` —— 执行完整/部分步骤表。
* :func:`execute_step` —— 执行单步（内部复用 ``execute_plan([step], ...)``）。
* :func:`resolve_backend` / :func:`get_backend_func` / :func:`has_func` —— 后端
  解析与函数获取。
* :func:`step_axes` —— 把 BLAS 步骤映射为 ``tensordot`` 的轴与转置信息。

数据流与依赖
------------
``_api._core_contract`` / ``_expr.ContractExpression`` 调用
``execute_plan``；后端函数优先经 :mod:`pyqcd.einsum.backends.dispatch` 获取，
失败时退回按 :data:`_FALLBACK_MODULES` 直接 ``importlib.import_module``。
``_transpose``/``_tensordot``/``_einsum`` 在模块导入时被
:func:`transpose_cache_wrap` / :func:`tensordot_cache_wrap` /
:func:`einsum_cache_wrap` 包装，因此共享上下文内所有执行自动记忆化。

约定与边界
----------
* **步骤顺序与索引约定**：``inds`` 是当前存活操作数列表中的位置，规划器已
  按**降序**给出，方程项顺序与 ``inds`` 顺序一致；``execute_plan`` 用
  ``[work.pop(x) for x in inds]`` 按原顺序弹出，依赖这一降序约定避免下标左移
  （若调用方手工构造步骤表，也必须保证 ``inds`` 降序且方程项同序）。
* ``idx_removed`` 会在一轮执行中被遍历两次（构造 ``tensor_result`` 与
  ``step_axes``），调用方应传 ``frozenset`` 等可重复迭代集合，不要传一次性
  生成器（步骤表里的 ``Step`` 正常都是 ``frozenset``）。
* ``do_blas`` 语义（来自 ``blas.can_blas``）：``False`` 走 einsum；不含
  ``"EINSUM"`` 的风味（``DOT``/``GEMM``/``TDOT``）优先走 tensordot；带
  ``/EINSUM`` 的风味只有后端没有 ``einsum`` 时才走 tensordot；``do_blas`` 是
  真值时统一先做 tensordot，再按需 transpose 到目标轴序。
* ``out`` 的约定：只有最后一步且调用方显式传入 ``out`` 时写入；写入前检查
  "复数结果写进非复数缓冲"会丢虚部的情形并显式抛 ``ValueError``（与 numpy
  静默丢虚部不同）；实数间收窄（如 float64→float32）保持允许，与 numpy
  ``out=`` 语义一致。
* ``evaluate_constants=True`` 时，遇到某步消耗的位置中存在 ``None``（尚未提供
  的运行时操作数）就立即停止，返回 ``(当前 work 列表, 剩余步骤表)``，不执行
  该步；否则返回最终结果。
* 本模块的 ``get_backend_func`` 缓存**不区分**调用方传入的额外 kwargs；缓存键
  是 ``(函数名, 后端名)``，线程安全依赖 GIL 的字典原子读写（未加锁）。
* 模块导入时的 ``_POOL_ENABLED`` 是环境变量 ``PYQCD_EINSUM_POOL`` 的一次性
  快照（非 ``"0"`` 即启用）；当前本模块内未再引用它（保留作为开关记录）。

最小使用示例（仅文档）
----------------------
>>> import numpy as np
>>> from pyqcd.einsum._execute import execute_plan, step_axes
>>> step = ((1, 0), frozenset("j"), "jk,ij->ik", ("ik",), "GEMM")
>>> a = np.arange(6.0).reshape(2, 3)
>>> b = np.arange(12.0).reshape(3, 4)
>>> execute_plan([step], [a, b], backend="numpy").shape
(2, 4)
>>> axes, tensor_result, result_index = step_axes(step, step[1])
>>> axes, tensor_result, result_index
(((0,), (1,)), 'ki', 'ik')
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Iterable, Sequence

from ._sharing import (einsum_cache_wrap, tensordot_cache_wrap,
                       transpose_cache_wrap)

#: ``(函数名, 后端名) -> 后端原语`` 缓存；由 :func:`get_backend_func` 惰性填充。
_FUNC_CACHE: dict[tuple[str, str], Any] = {}

#: 后端名 -> 可直接 ``importlib.import_module`` 的模块路径（dispatch 失败时的
#: 最后回退表；未列出的后端直接把后端名当模块名导入）。
_FALLBACK_MODULES = {
    "numpy": "numpy",
    "cupy": "cupy",
    "torch": "torch",
    "dask": "dask.array",
    "jax": "jax.numpy",
    "sparse": "sparse",
}

#: 缓冲池总开关在模块导入时的快照（环境变量 ``PYQCD_EINSUM_POOL``，缺省开启）。
_POOL_ENABLED = os.environ.get("PYQCD_EINSUM_POOL", "1") != "0"


def resolve_backend(operands: Sequence[Any], backend: str = "auto") -> str:
    """从操作数推断后端名（``backend="auto"`` 时）。

    参数
    ----
    operands:
        操作数序列；元素可为数组或 ``None``（常数求值模式下未填充的槽位）。
    backend:
        调用方指定后端；真值且不等于 ``"auto"`` 时原样返回（不做校验）。

    返回
    ----
    str:
        显式后端名；或首个非 ``None`` 操作数类型的顶层模块名（如
        ``numpy.ndarray`` → ``"numpy"``、``cupy.ndarray`` → ``"cupy"``，
        torch 张量 → ``"torch"``，自定义类 → 该类模块的顶层名）。即使顶层
        模块不在 :data:`_FALLBACK_MODULES` 里也直接返回该名字。空序列/全为
        ``None`` 时返回 ``"numpy"``。

    备注
    ----
    原实现保留了一个 ``if name in _FALLBACK_MODULES`` 分支，但两个分支都返回
    ``name``；这里保持行为不变（不要据此认为非表内模块会走其它分支）。
    """
    if backend and backend != "auto":
        return backend
    for operand in operands:
        if operand is None:
            continue
        module = type(operand).__module__
        name = module.split(".")[0]
        if name in _FALLBACK_MODULES:
            return name
        return name
    return "numpy"


def get_backend_func(name: str, backend: str) -> Any:
    """惰性获取 ``backend.<name>`` 函数并缓存。

    参数
    ----
    name:
        函数名，如 ``"einsum"``、``"tensordot"``、``"transpose"``。
    backend:
        后端名（``"numpy"``/``"cupy"``/``"torch"``/``"dask"``/``"jax"`` 等）。

    返回
    ----
    Any:
        后端函数对象。首次查找优先经
        :func:`pyqcd.einsum.backends.dispatch.get_func`；该调用抛异常或返回
        ``None`` 时，用 ``importlib.import_module(_FALLBACK_MODULES.get(backend,
        backend))`` 导入模块并取同名属性。成功结果按 ``(name, backend)``
        缓存在模块级 ``_FUNC_CACHE``。

    异常
    -------
    导入/属性查找失败时的异常会向上传播（例如未知后端模块或缺少函数）；
    调用方 :func:`has_func` 会捕获它们。

    备注
    ----
    dispatch 路径的异常被吞掉并回退 importlib；回退表的 dask/jax 分别指向
    ``dask.array``/``jax.numpy``。缓存无锁，并发首次写入最多重复导入同一函数。
    """
    key = (name, backend)
    cached = _FUNC_CACHE.get(key)
    if cached is not None:
        return cached

    func = None
    try:
        from .backends import dispatch

        func = dispatch.get_func(name, backend, default=None)
    except Exception:
        # dispatch 自身不可用（循环导入/可选依赖问题）时继续走 importlib 回退。
        func = None

    if func is None:
        module = importlib.import_module(_FALLBACK_MODULES.get(backend, backend))
        func = getattr(module, name)
    _FUNC_CACHE[key] = func
    return func


def has_func(name: str, backend: str) -> bool:
    """判断后端是否提供指定函数（捕获一切异常，绝不抛出）。

    参数
    ----
    name:
        函数名（如 ``"einsum"``）。
    backend:
        后端名。

    返回
    ----
    bool:
        :func:`get_backend_func` 成功返回函数时为 ``True``，否则 ``False``。
    """
    try:
        get_backend_func(name, backend)
        return True
    except Exception:
        return False


def _transpose(array: Any, axes: tuple[int, ...], backend: str) -> Any:
    """按轴序 ``axes`` 转置 ``array``（恒等排列直接返回原数组）。

    参数
    ----
    array:
        待转置数组。
    axes:
        目标轴序元组。
    backend:
        后端名；用于取后端 ``transpose``。

    返回
    ----
    Any:
        转置后的数组；若 ``axes`` 等于 ``range(len(axes))`` 且长度为输入轴数
        时直接返回同一个对象（避免无谓拷贝/调用）；否则优先调用后端
        ``transpose(array, axes)``，获取函数失败时回退 ``array.transpose(axes)``
        （方法形式）。

    备注
    ----
    恒等判断只看 ``axes == tuple(range(len(axes)))``，不校验 ``len(axes)`` 是否
    等于数组轴数（后者由调用方/底层负责）。
    """
    if axes == tuple(range(len(axes))):
        return array
    try:
        func = get_backend_func("transpose", backend)
    except Exception:
        return array.transpose(axes)
    return func(array, axes)


def _tensordot(left: Any, right: Any, axes, backend: str, **kwargs) -> Any:
    """调用后端 ``tensordot``，失败时按 :data:`_FALLBACK_MODULES` 直接导入。

    参数
    ----
    left, right:
        待收缩的两个数组。
    axes:
        轴下标二元组 ``(left_axes, right_axes)`` 或整数（原样传给后端）。
    backend:
        后端名。
    **kwargs:
        额外关键字（透传给后端 ``tensordot``，通常为空）。

    返回
    ----
    Any:
        后端 ``tensordot(left, right, axes=axes, **kwargs)`` 的结果。
    """
    try:
        func = get_backend_func("tensordot", backend)
    except Exception:
        module = importlib.import_module(_FALLBACK_MODULES.get(backend, backend))
        func = module.tensordot
    return func(left, right, axes=axes, **kwargs)


def _einsum(equation: str, *operands: Any, backend: str, out: Any = None, **kwargs) -> Any:
    """调用后端 ``einsum``（可选写入 ``out``），失败时直接导入回退模块。

    参数
    ----
    equation:
        einsum 方程字符串。
    *operands:
        输入数组。
    backend:
        必须为关键字传入的后端名。
    out:
        可选输出缓冲区；非 ``None`` 时以 ``out=`` 传给后端。
    **kwargs:
        其它关键字（``dtype``/``casting``/``order`` 等），透传。

    返回
    ----
    Any:
        后端 einsum 结果（有 ``out`` 时为写入后的缓冲区，取决于后端实现）。
    """
    try:
        func = get_backend_func("einsum", backend)
    except Exception:
        module = importlib.import_module(_FALLBACK_MODULES.get(backend, backend))
        func = module.einsum
    if out is not None:
        return func(equation, *operands, out=out, **kwargs)
    return func(equation, *operands, **kwargs)


def _blas_axes(input_left: str, input_right: str, idx_removed: Iterable[str]):
    """计算 ``tensordot`` 所需的两侧收缩轴下标。

    参数
    ----
    input_left, input_right:
        本次收缩左右两个操作数的方程项（如 ``"ij"``、``"jk"``）。
    idx_removed:
        被求和掉的标签集合。

    返回
    ----
    tuple[tuple[int, ...], tuple[int, ...]]:
        ``(left_axes, right_axes)``，按左侧轴位置（其次右侧轴位置）排序，
        保证两两对应同一标签。若 ``idx_removed`` 为空返回 ``((), ())``。

    备注
    ----
    每个被求和标签在一侧只应出现一次（``can_blas`` 已保证）；若传入的是
    一次性迭代器，只遍历一遍（调用方 :func:`step_axes` 另行注意遍历次数）。
    """
    idx_rm = idx_removed
    if not idx_rm:
        return ((), ())
    left_pos = []
    right_pos = []
    for symbol in idx_rm:
        left_pos.append(input_left.find(symbol))
        right_pos.append(input_right.find(symbol))
    # 以 left_pos 为主键排序（right_pos 次键），转置成 (left_axes, right_axes)。
    return tuple(zip(*sorted(zip(left_pos, right_pos))))


def step_axes(step, idx_removed: Iterable[str]):
    """解析一个 BLAS 步骤，返回 ``(axes, tensor_result, result_index)``。

    参数
    ----
    step:
        五元组 ``(inds, idx_removed_step, equation, remaining, do_blas)``；
        本函数只解包 ``equation``（第 3 项）。
    idx_removed:
        本步被求和标签集合（调用方通常传 ``step`` 第 2 项；用于覆盖/显式
        指定）。

    返回
    ----
    tuple:
        * ``axes``：``(left_axes, right_axes)``，供 ``tensordot``；
        * ``tensor_result``：``tensordot`` 结果的自然轴序标签串（左右输入
          中未被求和的标签按原相对顺序拼接）；
        * ``result_index``：方程右侧目标输出标签串；若二者不同，调用方需
          转置校正。

    备注
    ----
    ``idx_removed`` 会被先用于集合成员判断（构造 ``tensor_result``）再传给
    :func:`_blas_axes`，因此**不要**传一次性生成器；正常 ``Step`` 中为
    ``frozenset``。
    """
    _, _, equation, _, _ = step
    input_str, results_index = equation.split("->")
    input_left, input_right = input_str.split(",")
    idx_rm = idx_removed
    # tensordot 的结果轴序 = 左输入保留标签（顺序不变） + 右输入保留标签。
    # 注意：这里用标签集合成员判断，不依赖 _blas_axes 的遍历（两者需独立可迭代）。
    tensor_result = "".join(s for s in input_left + input_right if s not in idx_rm)
    return _blas_axes(input_left, input_right, idx_rm), tensor_result, results_index


# 与 opt_einsum 一致：把三个后端原语包上共享缓存，使 `shared_intermediates()`
# 真正复用中间结果（未共享时包装器直接透传，无额外开销）。
# 注意：包装后模块内的 _transpose/_tensordot/_einsum 名称指向共享缓存版本，
# 原实现函数仍可通过闭包调用，未共享上下文时行为与未包装完全一致。
_transpose = transpose_cache_wrap(_transpose)
_tensordot = tensordot_cache_wrap(_tensordot)
_einsum = einsum_cache_wrap(_einsum)


def _loses_imaginary_part(out: Any, result: Any) -> bool:
    """判断把 ``result`` 写进 ``out`` 是否会丢掉结果的虚部。

    参数
    ----
    out:
        调用方提供的输出缓冲区。
    result:
        即将写入的结果数组。

    返回
    ----
    bool:
        当且仅当 ``result`` 为复数 dtype 而 ``out`` 不是复数 dtype 时为
        ``True``；其余（实数→实数/复数缓冲区、复数→复数）均为 ``False``。

    备注
    ----
    ``out=`` 写入是否会丢掉结果的虚部（跨 numpy / torch / cupy 的判定）：
    只有"复数结果写进实数缓冲"算错误：numpy 会在那里静默丢掉虚部（仅一条
    ComplexWarning）。实数之间收窄（float64→float32）是有损舍入，与 numpy 自身
    ``out=`` 的语义一致，保持放行。torch 的 ``dtype`` 没有 ``kind``，因此按
    ``is_complex()`` / ``kind`` 两种能力探测。
    """
    def is_complex(dtype: Any) -> bool:
        """判断单个 dtype 是否为复数类型（kind / ``is_complex()`` / 名称三重探测）。"""
        # 路径 1：numpy/cupy dtype 有 kind 属性，复数 kind 为 "c"。
        kind = getattr(dtype, "kind", None)
        if isinstance(kind, str):
            return kind == "c"
        # 路径 2：torch.dtype 无 kind，但有 is_complex() 方法。
        probe = getattr(dtype, "is_complex", None)
        if callable(probe):
            return bool(probe())
        # 路径 3：兜底按名字判断（None -> "None" 不算复数）。
        name = str(dtype)
        return "complex" in name

    return is_complex(getattr(result, "dtype", None)) and not is_complex(
        getattr(out, "dtype", None))


def execute_plan(
    contraction_list: Sequence[tuple],
    operands: Sequence[Any],
    backend: str = "auto",
    out: Any = None,
    evaluate_constants: bool = False,
    **kwargs: Any,
):
    """按预计算的收缩步骤表依次执行。

    参数
    ----
    contraction_list:
        ``Step`` 序列；每步 ``(inds, idx_rm, equation, remaining, blas_flag)``。
        ``inds`` 必须降序且方程项顺序与之对应（规划器默认如此）。
    operands:
        初始操作数序列（会被复制成工作列表，不修改调用方列表/元素）。
    backend:
        后端名或 ``"auto"``；经 :func:`resolve_backend` 解析。
    out:
        可选输出缓冲区；仅最后一步写回。
    evaluate_constants:
        为 ``True`` 时，遇到消耗 ``None`` 操作数的步骤就停止并返回
        ``(work, 剩余步骤表)``；否则返回最终结果。
    **kwargs:
        透传给后端 ``tensordot``/``einsum`` 的额外参数。

    返回
    ----
    Any:
        * 正常模式：若 ``out is not None`` 返回 ``out``，否则返回最终收缩
          结果（``work[0]``）；
        * ``evaluate_constants=True`` 且中途停止：返回 ``(work, remaining_steps)``。

    执行细节
    --------
    * 每步把 ``work.pop(x) for x in inds`` 依次弹出（依赖降序）；
    * 若 ``blas_flag`` 非假且（不含 ``"EINSUM"`` 或后端没有 ``einsum``）：
      先 ``_tensordot``，再在 ``tensor_result != results_index`` 或本步需写
      ``out`` 时按目标轴序转置；写 ``out`` 前执行 :func:`_loses_imaginary_part`
      检查；
    * 否则调用 ``_einsum(equation, *tmp_operands, backend=backend,
      out=out if handle_out else None, **kwargs)``。

    异常
    ------
    ValueError:
        最后一步写 ``out`` 时结果复数而 ``out`` 非复数（保留虚部失败）；
        或底层后端抛出的参数错误。
    IndexError:
        ``inds`` 超出当前 ``work`` 长度（步骤表与初始操作数不匹配）。
    """
    specified_out = out is not None
    work = list(operands)
    backend = resolve_backend(work, backend)
    # 后端完全没有 einsum 时，即使 do_blas 带 /EINSUM 也只能走 tensordot。
    no_einsum = not has_func("einsum", backend)

    for num, contraction in enumerate(contraction_list):
        inds, idx_rm, equation, _, blas_flag = contraction

        # 常数求值：待消耗操作数里还有未填充(None)说明命中运行时边界，提前交还。
        if evaluate_constants and any(work[x] is None for x in inds):
            return work, list(contraction_list[num:])

        # 按 inds 原顺序弹出（inds 已降序，不能 sort；方程项序与之一致）。
        tmp_operands = [work.pop(x) for x in inds]
        handle_out = specified_out and ((num + 1) == len(contraction_list))

        if blas_flag and ("EINSUM" not in blas_flag or no_einsum):
            axes, tensor_result, results_index = step_axes(contraction, idx_rm)
            new_view = _tensordot(
                tmp_operands[0], tmp_operands[1], axes=axes, backend=backend, **kwargs
            )
            # tensordot 输出轴序固定是 "左保留+右保留"；不对目标时需转置。
            # 最后一步即使轴序已对也要进入 handle_out 分支以写入 out。
            if tensor_result != results_index or handle_out:
                transpose = tuple(tensor_result.index(s) for s in results_index)
                new_view = _transpose(new_view, transpose, backend)
                if handle_out:
                    # ``out`` 的契约是"shape 与 dtype 必须同上"（见 contract 的
                    # docstring）。这里曾经直接 ``out[...] = new_view``：dtype 不符
                    # 时靠赋值语义静默 cast。**复数的虚部被丢掉**是真正的错误，
                    # 必须显式失败；实数之间收敛到更窄的浮点只是有损舍入，既有
                    # 用例（torch 后端用 float32 缓冲承接 float64 结果）依赖它，
                    # 而且 numpy 自己的 ``out=`` 也允许，所以保持放行。
                    if _loses_imaginary_part(out, new_view):
                        raise ValueError(
                            "out dtype must keep the imaginary part: result is "
                            f"{new_view.dtype} but out is {out.dtype}")
                    out[...] = new_view
        else:
            # 通用 einsum 路径；最后一步且给了 out 时交由后端原地写入。
            new_view = _einsum(
                equation,
                *tmp_operands,
                backend=backend,
                out=out if handle_out else None,
                **kwargs,
            )

        # 中间结果回填到工作列表末尾（下一步骤按新的位置索引访问）。
        work.append(new_view)
        del tmp_operands, new_view

    return out if specified_out else work[0]


def execute_step(step, operands, backend: str = "auto", out: Any = None, **kwargs: Any):
    """执行单个收缩步骤并返回其结果（内部委托 :func:`execute_plan`）。

    参数
    ----
    step:
        单个 ``Step`` 五元组。
    operands:
        该步输入操作数序列（会被复制，不修改原序列）。
    backend:
        后端名或 ``"auto"``。
    out:
        可选输出缓冲区（单步即最后一步，因此会写入它）。
    **kwargs:
        透传给后端原语的额外参数。

    返回
    ----
    Any:
        本步结果数组（给出 ``out`` 时为 ``out``）。
    """
    return execute_plan([step], list(operands), backend=backend, out=out, **kwargs)
