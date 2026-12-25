"""编码/解码原生运行时消费的 **version-2 执行计划**字节流。

定位与职责
----------
原生 KUPL/CUDA 执行器不识别 Python 的 ``Step`` 对象与数组对象，只接受一段
扁平的 C 结构字节流（本模块定义的 version-2 格式）与原始数据指针。本模块
负责两件事：

* :func:`encode_execution_plan` —— 把规划器的 ``contraction_list`` 与操作数
  （读取其 ``shape`` / ``dtype``）校验、规范化并序列化为字节串；
* :func:`decode_execution_plan` —— 反向解码并做结构校验，返回
  :class:`ExecutionPlanInfo`；KUPL/CUDA 的 plan 视图缓存与诊断命令也用它。

此外提供 dtype id 映射（:func:`dtype_id` / :func:`dtype_from_id`）与模块
自检 :func:`_self_check`（``python -m pyqcd.einsum._native_plan``）。

version-2 字节布局（``=`` 原生端序、标准宽度；编码时整段按 8 字节对齐分节）
--------------------------------------------------------------------------
=================  ========================  =============================================
偏移/节            字段                      说明
=================  ========================  =============================================
``0``              ``magic`` (int32)         ``0x51434532``（字节串 ``"2ECQ"``/小端）
``4``              ``version`` (int32)       必须为 ``2``
``8``              ``total_bytes`` (int32)   总字节数；写入完成后回填
``12``             ``num_inputs`` (int32)    操作数个数
``16``             ``num_steps`` (int32)     收缩步骤数
``20``             ``num_symbols`` (int32)   符号表长度
``24``             ``output_ndim`` (int32)   最终输出轴数
``28``             ``native_dtype_id``       ``0=complex128 1=complex64 2=float64 3=float32``
``32``             ``reserved`` (int32)      必须为 ``0``
``36..39``         零填充                    ``_align`` 使下一节落在 8 字节边界
``8 对齐``         符号尺寸表                 ``int64[num_symbols]``，按符号 id 顺序
（每个输入）       输入形状                   ``rank`` (int32)，补 4 字节零对齐，随后
                                              ``int64[rank]`` 各轴长
（输出）           输出标签                   ``int32[output_ndim]`` 符号 id
（每个步骤）       步骤记录                   ``arity`` (int32，1 或 2)，随后
                                              ``position int32[arity]``，
                                              每个输入项 ``rank int32`` + ``label int32[rank]``，
                                              输出项 ``rank int32`` + ``label int32[rank]``
=================  ========================  =============================================

* 符号表按"首次出现顺序"构建：先所有输入项，再最终输出项；形状尺寸来自
  :func:`_simulate_plan` 推导的 ``sizes``，且必须与符号表键集合完全一致。
* 输入/输出/步骤的标签均存为符号 id（非 ASCII 字符）；每个项内标签不允许
  重复。
* 编码器对每个输入形状在 ``rank`` 后无条件调用 ``_align`` 补零到 8 字节；
  解码器在每次读取 ``int64`` 前跳到 8 字节边界（因此 ``rank≥1`` 的填充被
  跳过）。注意实现现状：``rank == 0`` 时编码器仍写 4 字节填充，而解码器没有
  后续 ``int64`` 可触发对齐、不会消费该填充（见下方"边界"）。

数据流
------
``_api``/``kupl.einsum``/``cuda._program`` 生成计划后由原生侧消费：
``kupl.einsum.compile_program`` 调 :func:`decode_execution_plan` 得到形状/dtype；
``KuplProgram.__call__`` 把 plan 字节直接传给 ``applyContractQcd``。本模块只处理
Python 侧结构，不加载任何原生库，仅依赖 numpy 与标准库。

核心公开 API
------------
* :class:`ExecutionStepInfo` / :class:`ExecutionPlanInfo` —— 解码结果的不可变
  数据类；
* :func:`encode_execution_plan` —— 校验 + 序列化；
* :func:`decode_execution_plan` —— 反序列化 + 严格结构校验；
* :func:`dtype_id` / :func:`dtype_from_id` —— 四类契约 dtype 与 id 0..3 互转；
* 常量 :data:`EXECUTION_MAGIC` / :data:`EXECUTION_VERSION` 等。

编码前校验（``_simulate_plan``）
--------------------------------
模拟执行整条步骤表并同时校验：

1. 输入数 ≤ 65536、步骤数 ≤ 2^20、每个项 rank ≤ 64、符号数 ≤ 2^20；
2. 步骤必须是五元组、arity 只能 1 或 2、position 为不重复非负整数且不越界；
3. 每步方程恰含一个 ``->``，左侧项数等于 arity，输出标签不重复、不出现
   左侧没有的标签；``idx_removed`` 必须等于"左侧用到但不在输出中的标签集合"；
4. 输入项长度与操作数 shape 秩一致、同标签在所有输入中尺寸一致、shape 非负；
5. ``remaining`` 存在时必须与当前存活操作数个数一致且逐项匹配；
6. 结束时只剩 1 个存活操作数且其 term 非空，所有初始操作数都获得了 term。

边界与约定
----------
* **混合精度 fail closed**：所有操作数 dtype 必须完全一致（dtype_id 相同），
  否则抛 ``ValueError``（提示调用方显式 cast 到同一 dtype）；
* 只支持四类 native-endian dtype（``complex128/complex64/float64/float32``）；
  非本机端序或其它 dtype 在 :func:`dtype_id` 抛 ``ValueError``；
* 字节序为宿主原生端序（struct ``=``）；跨端读取不是支持场景；
* 负数/超界数值：``_append_i32`` / ``_append_i64`` 分别以 ``OverflowError``
  拒绝 int32/int64 范围外值；shape 负轴长在 ``_operand_shape`` 与解码时抛
  ``ValueError``；
* ``decode_execution_plan`` 还会检查 ``magic``/``version``/``total_bytes``、
  各计数字段范围、``reserved==0``、尺寸非负、输出/步骤标签在符号表内且无重复、
  步骤 arity 为 1 或 2、position 非负、末尾无多余字节；
* **已知实现边界（注释不改行为）**：0 维输入（``rank=0``，标量操作数）编码时
  仍会在 rank 后写 4 字节填充，而解码器对 rank=0 不触发对齐跳过，可能把填充
  当下一字段读（实测解码报 ``execution step arity must be one or two, got 0``）。
  使用原生计划路径时应避免把手写标量操作数直接送入编码（可先 reshape 为
  ``(1,)`` 并调整方程）；本注释任务不修改该行为；
* 模块顶部对 ``Step`` 只做文档性说明；运行时以元组解包为准，不强制类型。

最小使用示例（仅文档）
----------------------
>>> import numpy as np
>>> from pyqcd.einsum import contract_path
>>> from pyqcd.einsum._native_plan import (
...     decode_execution_plan, dtype_id, encode_execution_plan)
>>> a = np.ones((2, 3), dtype=np.complex128)
>>> b = np.ones((3, 4), dtype=np.complex128)
>>> _, info = contract_path("ij,jk->ik", a, b, optimize="greedy")
>>> plan = encode_execution_plan(info.contraction_list, [a, b])
>>> decoded = decode_execution_plan(plan)
>>> decoded.dtype_id == dtype_id(np.complex128)
True
>>> decoded.sizes, decoded.input_shapes, decoded.output_labels
((2, 3, 4), ((2, 3), (3, 4)), (0, 2))
"""

from __future__ import annotations

import operator
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

#: 执行计划魔数（ASCII 风格 ``QCE2``）；写在小端 int32 头部。
EXECUTION_MAGIC = 0x51434532
#: 执行计划格式版本号；当前只接受 2。
EXECUTION_VERSION = 2

#: 头部固定字段数（9 个 int32 = 36 字节；随后填充 4 字节到 8 边界）。
_HEADER_WORDS = 9
_MAX_RANK = 64
_MAX_INPUTS = 1 << 16
_MAX_STEPS = 1 << 20
_MAX_SYMBOLS = 1 << 20
_MAX_PLAN_BYTES = 1 << 30

#: ``(dtype.kind, dtype.itemsize)`` -> 原生 dtype id（四类平权契约 dtype）。
_DTYPE_IDS = {
    ("c", 16): 0,  # complex128
    ("c", 8): 1,   # complex64
    ("f", 8): 2,   # float64
    ("f", 4): 3,   # float32
}
#: 反向表：dtype id -> numpy dtype。
_DTYPES = {
    0: np.dtype(np.complex128),
    1: np.dtype(np.complex64),
    2: np.dtype(np.float64),
    3: np.dtype(np.float32),
}


@dataclass(frozen=True)
class ExecutionStepInfo:
    """解码后的一步原生执行记录（不可变）。

    属性
    ----
    positions:
        本步消耗的存活操作数位置元组（arity 个，顺序与 ``inputs`` 一致）。
    inputs:
        各输入项的符号 id 元组（每项是一个轴标签序列）。
    output:
        本步输出项的符号 id 元组。
    """

    positions: tuple[int, ...]
    inputs: tuple[tuple[int, ...], ...]
    output: tuple[int, ...]


@dataclass(frozen=True)
class ExecutionPlanInfo:
    """解码后的 version-2 执行计划结构视图（不可变，仅结构不含数据）。

    属性
    ----
    dtype_id:
        原生 dtype id（0..3）。
    sizes:
        符号 id -> 轴长 的元组（下标即符号 id）。
    input_shapes:
        各输入操作数的形状元组。
    output_labels:
        最终输出的轴标签（符号 id）元组。
    steps:
        步骤记录元组（:class:`ExecutionStepInfo`）；``steps`` 的长度等于
        编码时的 ``num_steps``。
    """

    dtype_id: int
    sizes: tuple[int, ...]
    input_shapes: tuple[tuple[int, ...], ...]
    output_labels: tuple[int, ...]
    steps: tuple[ExecutionStepInfo, ...]


@dataclass
class _LiveOperand:
    """编码模拟期的存活操作数：当前 term 与形状（term 初始为 ``None``）。"""

    term: str | None
    shape: tuple[int, ...]


def dtype_id(dtype: Any) -> int:
    """把 numpy dtype 映射为原生 dtype id（0..3）。

    参数
    ----
    dtype:
        任意可经 ``numpy.dtype(dtype)`` 转换的 dtype 描述。

    返回
    ----
    int:
        ``0``=complex128，``1``=complex64，``2``=float64，``3``=float32。

    异常
    -------
    ValueError:
        非本机端序（``not dtype.isnative``）或不在上述四类（kind/itemsize
        不匹配）时抛出；不支持的 dtype 不会被静默转换。
    """
    value = np.dtype(dtype)
    if not value.isnative:
        raise ValueError(f"non-native-endian dtype is not supported: {value}")
    try:
        return _DTYPE_IDS[(value.kind, value.itemsize)]
    except KeyError as exc:
        raise ValueError(f"unsupported native einsum dtype: {value}") from exc


def dtype_from_id(value: int) -> np.dtype:
    """把原生 dtype id 还原为 numpy dtype。

    参数
    ----
    value:
        整数或实现 ``__index__`` 的对象（如 numpy 整数）。bool 按整数处理。

    返回
    ----
    np.dtype:
        id 0..3 对应的 ``complex128/complex64/float64/float32``。

    异常
    -------
    TypeError:
        ``value`` 不能经 ``operator.index`` 转成整数。
    ValueError:
        整数不在 0..3（表查不到）。
    """
    try:
        native_id = operator.index(value)
    except TypeError as exc:
        raise TypeError("dtype id must be an integer") from exc
    try:
        return _DTYPES[native_id]
    except KeyError as exc:
        raise ValueError(f"unknown native einsum dtype id: {native_id}") from exc


def _append_i32(buffer: bytearray, value: int) -> None:
    """向 ``buffer`` 追加一个原生端序 int32，带范围校验。

    异常
    ----
    TypeError:
        ``value`` 不可作整数索引。
    OverflowError:
        超出有符号 32 位范围。
    """
    number = operator.index(value)
    if not -(1 << 31) <= number < (1 << 31):
        raise OverflowError(f"int32 value out of range: {number}")
    buffer.extend(struct.pack("=i", number))


def _append_i64(buffer: bytearray, value: int) -> None:
    """向 ``buffer`` 追加一个原生端序 int64，带范围校验。

    异常
    ----
    TypeError:
        ``value`` 不可作整数索引。
    OverflowError:
        超出有符号 64 位范围。
    """
    number = operator.index(value)
    if not -(1 << 63) <= number < (1 << 63):
        raise OverflowError(f"int64 value out of range: {number}")
    buffer.extend(struct.pack("=q", number))


def _align(buffer: bytearray, alignment: int = 8) -> None:
    """用零字节把 ``buffer`` 补到 ``alignment`` 的整数倍长度。

    参数
    ----
    buffer:
        就地修改的 bytearray。
    alignment:
        对齐字节数（缺省 8）；必须为正整数，否则 ``%`` 行为异常。
    """
    padding = (-len(buffer)) % alignment
    if padding:
        buffer.extend(b"\x00" * padding)


def _operand_shape(value: Any) -> tuple[int, ...]:
    """读取操作数的形状（优先 ``.shape``，否则 ``numpy.shape``）并校验。

    返回
    ----
    tuple[int, ...]:
        非负整数轴长元组。

    异常
    -------
    ValueError:
        形状分量不是整数、rank 超过 64、或出现负轴长。
    """
    try:
        dimensions = value.shape
    except AttributeError:
        dimensions = np.shape(value)
    try:
        shape = tuple(operator.index(dimension) for dimension in dimensions)
    except TypeError as exc:
        raise ValueError(f"operand shape must contain integers: {dimensions!r}") from exc
    if len(shape) > _MAX_RANK:
        raise ValueError(f"operand rank {len(shape)} exceeds native limit {_MAX_RANK}")
    if any(dimension < 0 for dimension in shape):
        raise ValueError(f"operand shape contains a negative extent: {shape}")
    return shape


def _operand_dtype(value: Any) -> np.dtype:
    """读取操作数 dtype（优先 ``.dtype``，否则 ``numpy.asarray(value).dtype``）。"""
    try:
        return np.dtype(value.dtype)
    except AttributeError:
        return np.dtype(np.asarray(value).dtype)


def _validate_term(term: str, shape: tuple[int, ...], sizes: dict[str, int]) -> None:
    """校验一个项（term）的合法性并把标签尺寸合并进 ``sizes``。

    参数
    ----
    term:
        该项的索引标签字符串（每个字符一个轴）。
    shape:
        对应操作数的形状；长度必须等于 ``len(term)``。
    sizes:
        就地更新的"标签 -> 轴长"表；同标签不同长度会抛错。

    异常
    -------
    ValueError:
        非字符串、rank 超 64、rank 与 shape 不一致、同一项内重复标签、
        标签含结构字符（``",->"``）或空白、或同标签尺寸不一致。
    """
    if not isinstance(term, str):
        raise ValueError(f"contraction term must be a string, got {type(term).__name__}")
    if len(term) > _MAX_RANK:
        raise ValueError(f"term rank {len(term)} exceeds native limit {_MAX_RANK}")
    if len(term) != len(shape):
        raise ValueError(f"term {term!r} rank {len(term)} does not match shape {shape}")
    if len(set(term)) != len(term):
        raise ValueError(f"native execution does not support repeated axes in {term!r}")
    for label, extent in zip(term, shape):
        if label in ",->" or label.isspace():
            raise ValueError(f"invalid label {label!r} in term {term!r}")
        previous = sizes.setdefault(label, extent)
        if previous != extent:
            raise ValueError(
                f"inconsistent size for label {label!r}: {previous} versus {extent}"
            )


def _term_shape(term: str, sizes: dict[str, int]) -> tuple[int, ...]:
    """按符号尺寸表取 ``term`` 的形状；缺标签抛 ``ValueError``。"""
    try:
        return tuple(sizes[label] for label in term)
    except KeyError as exc:
        raise ValueError(f"label {exc.args[0]!r} was not assigned an input shape") from exc


def _assign_term(
    live: _LiveOperand,
    term: str,
    sizes: dict[str, int],
) -> None:
    """给存活操作数绑定/校验其 term。

    首次遇到（``live.term is None``）时写入 ``term``；再次绑定时必须与已有
    值相同，否则抛 ``ValueError``。随后用 :func:`_validate_term` 校验该 term
    与 ``live.shape`` 及共享尺寸表的一致性。
    """
    if live.term is None:
        live.term = term
    elif live.term != term:
        raise ValueError(f"inconsistent live term: expected {live.term!r}, got {term!r}")
    _validate_term(term, live.shape, sizes)


def _parse_step_equation(equation: str, arity: int) -> tuple[tuple[str, ...], str]:
    """把一步方程拆成输入 term 元组与输出字符串并做形状校验。

    参数
    ----
    equation:
        本步等价 einsum 方程（必须含且只含一个 ``->``）。
    arity:
        该步消耗的操作数个数（1 或 2，由调用方保证）。

    返回
    ----
    tuple[tuple[str, ...], str]:
        ``(输入 term 元组, 输出 term 字符串)``。

    异常
    -------
    ValueError:
        非字符串、缺少/重复 ``->``、左侧逗号项数不等于 arity、或输出含重复
        标签。
    """
    if not isinstance(equation, str):
        raise ValueError("contraction equation must be a string")
    left, separator, output = equation.partition("->")
    if not separator or "->" in output:
        raise ValueError(f"contraction step must contain exactly one '->': {equation!r}")
    terms = tuple(left.split(","))
    if len(terms) != arity:
        raise ValueError(
            f"step equation has {len(terms)} terms for arity {arity}: {equation!r}"
        )
    if len(set(output)) != len(output):
        raise ValueError(f"duplicate output axes in step equation: {equation!r}")
    return terms, output


def _positions(value: Any, arity: int) -> tuple[int, ...]:
    """解析并校验一步的 operand 位置元组（长度=arity、互异、非负）。

    异常
    -------
    ValueError:
        元素不能转整数、个数不等于 ``arity``、存在重复或负数。
    """
    try:
        positions = tuple(operator.index(position) for position in value)
    except (TypeError, ValueError) as exc:
        raise ValueError("each contraction position must be an integer") from exc
    if len(positions) != arity:
        raise ValueError(f"step has {len(positions)} positions for arity {arity}")
    if len(set(positions)) != len(positions):
        raise ValueError(f"step contains duplicate operand positions: {positions}")
    if any(position < 0 for position in positions):
        raise ValueError(f"step contains a negative operand position: {positions}")
    return positions


def _simulate_plan(
    contraction_list: Sequence[Sequence[Any]],
    operands: Sequence[Any],
) -> tuple[
    tuple[_LiveOperand, ...],
    list[_LiveOperand],
    list[tuple[tuple[int, ...], tuple[str, ...], str]],
    dict[str, int],
]:
    """在编码前模拟步骤表，校验其自洽并收集编码所需的结构信息。

    参数
    ----
    contraction_list:
        规划器的 ``Step`` 序列；每项必须恰有 5 个可解包字段
        ``(positions, idx_removed, equation, remaining, _blas)``。
    operands:
        输入操作数序列（用于读取形状/检查 dtype；本函数只用 shape）。

    返回
    ----
    tuple:
        ``(initial_live, live, steps, sizes)``：

        * ``initial_live``：初始各输入绑定完 term 后的不可变快照；
        * ``live``：结束时唯一存活的操作数列表（终态）；
        * ``steps``：每步 ``(positions, terms, output)``（positions 为 int
          元组，terms 为输入 term 字符串元组，output 为输出字符串）；
        * ``sizes``：标签 -> 轴长（由所有 term 一致推导）。

    异常
    -------
    ValueError:
        步骤格式/边界/方程/去重集合/remaining 任一不自洽；具体消息带步骤编号
        或字段名，便于定位。

    备注
    ----
    模拟规则与执行核心一致：每步从 ``live`` 按位置弹出被消耗操作数（按降序
    弹出以免下标左移），绑定 term、校验方程与 ``removed`` 集合，然后把输出
    作为新存活项追加到末尾；``remaining`` 若不为 ``None`` 会逐项与当前
    ``live`` 对齐并绑定/校验其 term。
    """
    input_shapes = tuple(_operand_shape(operand) for operand in operands)
    num_inputs = len(input_shapes)
    if num_inputs > _MAX_INPUTS:
        raise ValueError(f"input count {num_inputs} exceeds native limit {_MAX_INPUTS}")
    if len(contraction_list) > _MAX_STEPS:
        raise ValueError(f"step count exceeds native limit {_MAX_STEPS}")

    # 每个初始操作数 term 先为空，后续由步骤方程/remaining 反向绑定。
    live = [_LiveOperand(None, shape) for shape in input_shapes]
    initial_live = tuple(live)
    sizes: dict[str, int] = {}
    steps: list[tuple[tuple[int, ...], tuple[str, ...], str]] = []

    for step_number, step in enumerate(contraction_list):
        try:
            raw_positions, raw_removed, equation, remaining, _ = step
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"step {step_number} must contain five contraction-list fields"
            ) from exc
        try:
            arity = len(raw_positions)
        except TypeError as exc:
            raise ValueError(f"step {step_number} positions are not iterable") from exc
        # 原生 version-2 只支持一元/二元步骤。
        if arity not in (1, 2):
            raise ValueError(f"step {step_number} arity must be one or two, got {arity}")
        positions = _positions(raw_positions, arity)
        if any(position >= len(live) for position in positions):
            raise ValueError(
                f"step {step_number} position is outside live operand range {len(live)}"
            )
        terms, output = _parse_step_equation(equation, arity)

        # 取出被消耗操作数，并按降序从 live 中删除（位置下标不能因删除而漂移）。
        popped = [live[position] for position in positions]
        for position in sorted(positions, reverse=True):
            live.pop(position)
        for operand, term in zip(popped, terms):
            _assign_term(operand, term, sizes)

        try:
            removed = set(raw_removed)
        except TypeError as exc:
            raise ValueError(f"step {step_number} removed labels are not iterable") from exc
        # 方程自洽：输出标签必须来自输入；被求和标签必须等于"用到但不在输出"。
        used_labels = set().union(*(set(term) for term in terms))
        absent_output = set(output) - used_labels
        if absent_output:
            raise ValueError(
                f"step {step_number} output contains labels absent from its inputs: "
                f"{sorted(absent_output)!r}"
            )
        expected_removed = used_labels - set(output)
        if removed != expected_removed:
            raise ValueError(
                f"step {step_number} removed-label set {removed!r} does not match "
                f"equation {expected_removed!r}"
            )

        output_shape = _term_shape(output, sizes)
        _validate_term(output, output_shape, sizes)
        live.append(_LiveOperand(output, output_shape))
        steps.append((positions, terms, output))

        if remaining is not None:
            # remaining 是规划器缓存的剩余操作数 term 列表；它必须与当前 live 一一对应。
            if isinstance(remaining, (str, bytes)) or not isinstance(remaining, Sequence):
                raise ValueError(f"step {step_number} remaining operands are not a sequence")
            if len(remaining) != len(live):
                raise ValueError(
                    f"step {step_number} remaining count {len(remaining)} does not match "
                    f"live count {len(live)}"
                )
            for operand, term in zip(live, remaining):
                _assign_term(operand, term, sizes)

    # 终态检查：只剩最终输出，且所有输入都已被步骤方程覆盖（term 均已绑定）。
    if len(live) != 1:
        raise ValueError(f"incomplete contraction plan left {len(live)} live operands")
    if live[0].term is None:
        raise ValueError("final output term was not assigned by the plan")
    if any(operand.term is None for operand in initial_live):
        raise ValueError("one or more initial operand terms were never assigned")
    return initial_live, live, steps, sizes


def encode_execution_plan(
    contraction_list: Sequence[Sequence[Any]],
    operands: Sequence[Any],
) -> bytes:
    """把收缩步骤表与操作数元信息编码成 version-2 执行计划字节串。

    参数
    ----
    contraction_list:
        规划器的 ``Step`` 序列（至少 1 步；各步格式见 :func:`_simulate_plan`）。
    operands:
        输入操作数序列（至少 1 个）；编码只读取每个操作数的 ``shape`` 与
        ``dtype``，不读取数据本身。全部操作数 dtype 必须一致。

    返回
    ----
    bytes:
        可直接传给 ``applyContractQcd``/``qcd_cuda_topology_apply`` 或
        :func:`decode_execution_plan` 的字节串；头部 ``total_bytes`` 已回填
        为总长度。

    异常
    -------
    ValueError:
        操作数为空、步骤列表为空、混合精度（各操作数 dtype id 不同）、
        形状/方程校验失败、符号数超限、符号尺寸表与编码项不一致、或最终
        计划超过 1 GiB；
    OverflowError:
        int32/int64 字段越界（由 ``_append_i32``/``_append_i64`` 抛出）；
    TypeError:
        操作数/步骤字段类型非法（如 shape 分量非整数）。

    编码流程
    --------
    1. 读取全部输入 shape 与 dtype id，确认 dtype 完全一致（混合精度 fail
       closed）；dtype 映射失败会带"cast all operands ..."提示；
    2. :func:`_simulate_plan` 模拟并校验整条路径，得到初始/终态 term 与尺寸表；
    3. 按"先所有初始输入项、再最终输出项"首次出现顺序构造符号表
       ``symbol_order``/``symbol_ids``，并校验它与 ``sizes`` 键集合一致；
    4. 写头部（9×int32）→ 8 字节对齐 → 写符号尺寸表 → 写各输入形状
       （rank + 对齐 + extents）→ 写输出标签 id → 逐步骤写位置/输入项/输出项；
    5. 检查总字节数 ≤ 1 GiB，并在头部偏移 8 字节处回填 ``total_bytes``。
    """
    operand_list = list(operands)
    if not operand_list:
        raise ValueError("at least one operand is required")
    if not contraction_list:
        raise ValueError("at least one contraction step is required")

    operand_shapes = tuple(_operand_shape(operand) for operand in operand_list)
    operand_dtypes = tuple(dtype_id(_operand_dtype(operand)) for operand in operand_list)
    if len(set(operand_dtypes)) != 1:
        raise ValueError(
            f"mixed precision is not supported: {operand_dtypes}; cast all "
            "operands to one dtype (for example numpy.complex128) to use the "
            "native path")
    native_dtype_id = operand_dtypes[0]

    initial_entries, live, steps, sizes = _simulate_plan(contraction_list, operand_list)
    final_term = live[0].term
    assert final_term is not None

    initial_terms = [operand.term for operand in initial_entries if operand.term is not None]
    if len(initial_terms) != len(operand_shapes):
        raise ValueError("failed to recover all initial operand terms")

    # 符号顺序：所有初始项按出现顺序，再最终输出项中未见过的标签。
    symbol_order: list[str] = []
    for term in initial_terms + [final_term]:
        for label in term:
            if label not in symbol_order:
                symbol_order.append(label)
    if len(symbol_order) > _MAX_SYMBOLS:
        raise ValueError(f"symbol count {len(symbol_order)} exceeds native limit {_MAX_SYMBOLS}")
    if set(sizes) != set(symbol_order):
        raise ValueError("symbol size table does not match the encoded terms")

    symbol_ids = {label: index for index, label in enumerate(symbol_order)}
    symbol_sizes = [sizes[label] for label in symbol_order]
    output_labels = [symbol_ids[label] for label in final_term]

    # 头部预留 total_bytes=0，末尾回填（偏移为第 3 个 int32，即 2*4 字节）。
    buffer = bytearray(
        struct.pack(
            "=9i",
            EXECUTION_MAGIC,
            EXECUTION_VERSION,
            0,
            len(operand_shapes),
            len(steps),
            len(symbol_sizes),
            len(output_labels),
            native_dtype_id,
            0,
        )
    )
    _align(buffer)
    for size in symbol_sizes:
        _append_i64(buffer, size)
    # 输入形状节：rank(int32) → 8 字节对齐填充 → extents(int64[rank])。
    for shape in operand_shapes:
        _append_i32(buffer, len(shape))
        _align(buffer)
        for extent in shape:
            _append_i64(buffer, extent)
    # 输出标签节：符号 id 序列（int32）。
    for label in output_labels:
        _append_i32(buffer, label)

    # 步骤节：arity, positions[arity], 每个输入项(rank + ids), 输出项(rank + ids)。
    for positions, terms, output in steps:
        _append_i32(buffer, len(positions))
        for position in positions:
            _append_i32(buffer, position)
        for term in terms:
            _append_i32(buffer, len(term))
            for label in term:
                _append_i32(buffer, symbol_ids[label])
        _append_i32(buffer, len(output))
        for label in output:
            _append_i32(buffer, symbol_ids[label])

    if len(buffer) > _MAX_PLAN_BYTES:
        raise ValueError(f"execution plan is too large: {len(buffer)} bytes")
    # 回填 total_bytes（struct "=i" 位于 buffer[8:12]）。
    struct.pack_into("=i", buffer, 2 * struct.calcsize("=i"), len(buffer))
    return bytes(buffer)


class _Reader:
    """按 version-2 布局顺序读取字节流的轻量游标（int32/int64 对齐读取）。

    属性
    ----
    data:
        原始 ``memoryview``（字节视图）。
    offset:
        当前读取位置（字节偏移）；由 ``read_i32``/``read_i64`` 推进。
    """

    def __init__(self, data: memoryview) -> None:
        """绑定字节视图并把读取游标 ``offset`` 初始化为 0。"""
        self.data = data
        self.offset = 0

    def read_i32(self) -> int:
        """读一个原生端序 int32 并前进 4 字节；数据不足抛 ``ValueError``。"""
        end = self.offset + 4
        if end > len(self.data):
            raise ValueError("truncated execution plan")
        value = struct.unpack_from("=i", self.data, self.offset)[0]
        self.offset = end
        return value

    def read_i64(self) -> int:
        """对齐到 8 字节边界后读一个原生端序 int64；数据不足抛 ``ValueError``。

        对齐跳过编码器在 shape rank 之后写入的零填充。
        """
        aligned = (self.offset + 7) & ~7
        end = aligned + 8
        if end > len(self.data):
            raise ValueError("truncated execution plan")
        value = struct.unpack_from("=q", self.data, aligned)[0]
        self.offset = end
        return value


def _byte_view(plan: Any) -> memoryview:
    """把 bytes/bytearray/整数数组统一转成一维字节 ``memoryview``。

    若传入 ``memoryview`` 的维度/格式不是 ``1`` 字节，则 ``cast("B")``；
    要求底层缓冲 C 连续（numpy 数组需已连续，调用方通常先做 ascontiguousarray）。
    """
    view = memoryview(plan)
    if view.ndim != 1 or view.format != "B":
        view = view.cast("B")
    return view


def _read_labels(reader: _Reader, num_symbols: int) -> tuple[int, ...]:
    """从流中读一个"labels 向量"：rank(int32) + ``rank`` 个符号 id(int32)。

    异常
    -------
    ValueError:
        rank 越界、标签 id 超出符号表、或同一向量内标签重复。
    """
    rank = reader.read_i32()
    if rank < 0 or rank > _MAX_RANK:
        raise ValueError(f"invalid label rank {rank}")
    labels = tuple(reader.read_i32() for _ in range(rank))
    if any(label < 0 or label >= num_symbols for label in labels):
        raise ValueError(f"label outside symbol table: {labels}")
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate axes in label vector: {labels}")
    return labels


def decode_execution_plan(plan: Any) -> ExecutionPlanInfo:
    """解码并严格校验一段 version-2 执行计划字节流。

    参数
    ----
    plan:
        ``bytes``/``bytearray``/``memoryview`` 或 C 连续的 numpy 整数/uint8
        数组；内部经 :func:`_byte_view` 转成一维字节视图。

    返回
    ----
    ExecutionPlanInfo:
        ``dtype_id``/``sizes``/``input_shapes``/``output_labels``/``steps``；
        步骤内输入/输出标签为符号 id 元组。

    异常
    -------
    ValueError:
        长度不足头部、魔数/版本不符、``total_bytes`` 与实长不一致或超限、
        各 count 越界、dtype id 非法、``reserved != 0``、size/shape 含负数
        （或负 rank/超界 rank）、输出或步骤标签越界/重复、步骤 arity 不是
        1/2、position 为负、尾部有多余字节。

    备注
    ----
    * 本函数只做**结构与值域**校验，不校验步骤间指向存活池的位置是否越界
      （那由执行器在消费时保证）；
    * 四类 dtype 的 id 范围校验通过 :func:`dtype_from_id` 完成；
    * 解码结果可用 :meth:`ExecutionPlanInfo` 字段重建输出形状
      ``tuple(sizes[label] for label in output_labels)``。
    """
    data = _byte_view(plan)
    if len(data) < _HEADER_WORDS * 4:
        raise ValueError("execution plan is shorter than its header")
    reader = _Reader(data)
    header = tuple(reader.read_i32() for _ in range(_HEADER_WORDS))
    (
        magic,
        version,
        total_bytes,
        num_inputs,
        num_steps,
        num_symbols,
        output_ndim,
        native_dtype_id,
        reserved,
    ) = header
    # ---- 头部校验 ----
    if magic != EXECUTION_MAGIC:
        raise ValueError(f"bad execution-plan magic: 0x{magic & 0xFFFFFFFF:08x}")
    if version != EXECUTION_VERSION:
        raise ValueError(f"unsupported execution-plan version: {version}")
    if total_bytes != len(data) or total_bytes > _MAX_PLAN_BYTES:
        raise ValueError(f"invalid execution-plan byte count: {total_bytes}")
    if not 0 <= num_inputs <= _MAX_INPUTS:
        raise ValueError(f"invalid input count: {num_inputs}")
    if not 0 <= num_steps <= _MAX_STEPS:
        raise ValueError(f"invalid step count: {num_steps}")
    if not 0 <= num_symbols <= _MAX_SYMBOLS:
        raise ValueError(f"invalid symbol count: {num_symbols}")
    if not 0 <= output_ndim <= _MAX_RANK:
        raise ValueError(f"invalid output rank: {output_ndim}")
    dtype_from_id(native_dtype_id)
    if reserved != 0:
        raise ValueError(f"reserved header field must be zero, got {reserved}")

    # ---- 符号尺寸表（int64[num_symbols]）----
    sizes = tuple(reader.read_i64() for _ in range(num_symbols))
    if any(size < 0 for size in sizes):
        raise ValueError("symbol size table contains a negative extent")

    # ---- 各输入形状：rank(int32) + 8 字节对齐的 extents(int64[rank]) ----
    input_shapes: list[tuple[int, ...]] = []
    for _ in range(num_inputs):
        rank = reader.read_i32()
        if rank < 0 or rank > _MAX_RANK:
            raise ValueError(f"invalid input rank: {rank}")
        shape = tuple(reader.read_i64() for _ in range(rank))
        if any(extent < 0 for extent in shape):
            raise ValueError(f"input shape contains a negative extent: {shape}")
        input_shapes.append(shape)

    # ---- 输出标签 ----
    output_labels = tuple(reader.read_i32() for _ in range(output_ndim))
    if any(label < 0 or label >= num_symbols for label in output_labels):
        raise ValueError(f"output label outside symbol table: {output_labels}")
    if len(set(output_labels)) != len(output_labels):
        raise ValueError(f"duplicate output labels: {output_labels}")

    # ---- 步骤列表 ----
    steps: list[ExecutionStepInfo] = []
    for _ in range(num_steps):
        arity = reader.read_i32()
        if arity not in (1, 2):
            raise ValueError(f"execution step arity must be one or two, got {arity}")
        positions = tuple(reader.read_i32() for _ in range(arity))
        if any(position < 0 for position in positions):
            raise ValueError(f"negative execution-step position: {positions}")
        inputs = tuple(_read_labels(reader, num_symbols) for _ in range(arity))
        output = _read_labels(reader, num_symbols)
        steps.append(ExecutionStepInfo(positions, inputs, output))
    # 严格校验无尾随垃圾字节（防止把旧格式/填充误当本版本计划）。
    if reader.offset != len(data):
        raise ValueError(f"execution plan has {len(data) - reader.offset} trailing bytes")

    return ExecutionPlanInfo(
        native_dtype_id,
        sizes,
        tuple(input_shapes),
        output_labels,
        tuple(steps),
    )


def _self_check() -> None:
    """模块自检：对 4 种代表性方程/形状/dtype 做编码→解码→一致性断言。

    覆盖：二元矩阵乘（complex128）、三元链（float64）、带批轴的矩阵乘
    （complex64）、外积（float32）。检查项包括头部魔数/版本/长度/计数、
    解码输出形状与 ``np.einsum`` 一致、输出标签符号 id 映射、输入形状回读、
    dtype id 一致；全部通过打印 ``PASS ...`` 行，失败抛 ``AssertionError``。

    运行方式::

        python -m pyqcd.einsum._native_plan

    备注
    ----
    随机数固定种子 ``20261106``，结果可复现；本函数不比较数值结果（仅结构），
    数值验证由专门契约/测试负责。
    """
    if __package__:
        from ._api import contract_path
    else:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from pyqcd.einsum._api import contract_path

    rng = np.random.default_rng(20261106)
    cases = (
        ("ij,jk->ik", ((2, 3), (3, 4)), np.complex128),
        ("ab,bc,cd->ad", ((2, 3), (3, 4), (4, 5)), np.float64),
        ("bij,bjk->bik", ((2, 3, 4), (2, 4, 5)), np.complex64),
        ("i,j->ij", ((3,), (4,)), np.float32),
    )
    for equation, shapes, dtype in cases:
        # 生成符合 dtype 的随机数组（复数 dtype 实部虚部各取正态分布）。
        operands = tuple(
            (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
            if np.dtype(dtype).kind == "c"
            else rng.normal(size=shape).astype(dtype)
            for shape in shapes
        )
        _, path_info = contract_path(equation, *operands, optimize="greedy")
        plan = encode_execution_plan(path_info.contraction_list, operands)
        decoded = decode_execution_plan(plan)
        expected = np.einsum(equation, *operands)
        header = struct.unpack_from("=9i", plan)
        if header[:2] != (EXECUTION_MAGIC, EXECUTION_VERSION):
            raise AssertionError(f"{equation}: invalid plan header")
        if header[2] != len(plan) or header[3] != len(operands):
            raise AssertionError(f"{equation}: inconsistent plan counts")
        output_shape = tuple(decoded.sizes[label] for label in decoded.output_labels)
        if output_shape != expected.shape:
            raise AssertionError(f"{equation}: {output_shape} != {expected.shape}")
        lhs, output = equation.split("->")
        symbols = []
        for label in lhs.replace(",", "") + output:
            if label not in symbols:
                symbols.append(label)
        expected_output_labels = tuple(symbols.index(label) for label in output)
        if decoded.output_labels != expected_output_labels:
            raise AssertionError(f"{equation}: encoded output labels disagree")
        if decoded.input_shapes != shapes:
            raise AssertionError(f"{equation}: encoded input shapes disagree")
        if decoded.dtype_id != dtype_id(expected.dtype):
            raise AssertionError(f"{equation}: encoded dtype disagrees")
        if len(plan) < _HEADER_WORDS * 4:
            raise AssertionError(f"{equation}: truncated plan")
        print(
            f"PASS {equation}: bytes={len(plan)} steps={len(decoded.steps)} "
            f"symbols={len(decoded.sizes)} output={output_shape} dtype={dtype.__name__}"
        )


__all__ = [
    "EXECUTION_MAGIC",
    "EXECUTION_VERSION",
    "ExecutionPlanInfo",
    "ExecutionStepInfo",
    "decode_execution_plan",
    "dtype_from_id",
    "dtype_id",
    "encode_execution_plan",
]


if __name__ == "__main__":
    _self_check()
