"""可复用的收缩表达式（``contract_expression`` / :class:`ContractExpression`）。

定位与职责
----------
对于"形状固定、反复调用"的收缩，``contract()`` 每次都要重新解析方程、规划
路径并构造步骤表。本模块允许一次性完成规划，把结果封装成可调用对象
:class:`ContractExpression`；之后每次调用只需把数组喂进去，按预计算路径执行，
并可复用：

* 常数操作数的预收缩结果（按后端分别缓存；见 :meth:`evaluate_constants`）；
* 编译好的原生表达式程序（numpy/cupy 后端 + 固定 dtype/设备；见
  :meth:`_contract` 与 ``_api._compile_native_expression``）；
* 后端转换表达式（如把 numpy 数组转到 torch/dask/jax 计算后再转回；见
  :mod:`pyqcd.einsum.backends.dispatch`）。

核心公开 API
------------
* :func:`contract_expression` —— 构建 :class:`ContractExpression`；支持标准
  字符串方程或交错式 ``(op, sub, ...)`` 输入；可指定 ``constants`` 下标。
* :class:`ContractExpression` —— 可调用对象：
  ``expr(*arrays, out=None, backend="auto", evaluate_constants=False)``；
  属性 ``contraction``/``contraction_list``/``num_args``/``kwargs`` 等。
* :func:`shape_only` / :class:`ArrayShaped` —— 仅携带 ``shape`` 的占位数组，
  供规划期构造哑操作数。
* :func:`format_const_einsum_str` —— 把方程中的常数项加方括号，便于展示
  "哪些项已经预计算"。

典型数据流
----------
1. ``contract_expression(eq, shape0, shape1, ...)`` 为非常数项创建
   ``ArrayShaped`` 占位对象，调用 :func:`pyqcd.einsum._api.contract_path`
   得到最优 ``contraction_list``；
2. 构造 ``ContractExpression``：``num_args`` = 总项数 - 常数项数；
3. 第一次 ``expr(*arrays, backend=...)``：若存在常数项且该后端尚未求值，
   触发 :meth:`evaluate_constants` 预收缩常数子图；运行时把用户数组按原
   位置填回常数槽位，然后交给执行核心；
4. 若后端是 numpy/cupy 且输入是张量样对象，尝试编译原生表达式并缓存；
   失败一次后该键永久置 ``False`` 回退通用执行；
5. 若标称后端需要转换（例如 torch），走 :meth:`_contract_with_conversion`：
   输入转后端、调用后端表达式、把结果转回 numpy（或写入 ``out``）。

约定与边界
----------
* ``optimize`` 必填且必须为真（``False`` 会被拒绝）：表达式始终基于一条
  固定路径；路径为空/单步等退化情形按 ``contract_path`` 返回处理。
* 数组**参数个数**必须等于 ``num_args``（不含常数项）；调用时若传错个数会
  在 ``__call__`` 开头抛 ``ValueError``。当 ``evaluate_constants=True`` 时
  则需要提供**全部**原始操作数（含常数槽位），供求值常数子图使用。
* 表达式保存的 ``_constants_dict`` 以原始操作数位置为键、值为常数操作数
  （可以是数组或形状/占位）；常数项在生成阶段以真实值传入，从而在预收缩时
  可计算。
* 生成表达式时不允许把 ``out`` / ``backend`` 作为构建期 kwargs 传入（它们
  属于调用期参数）；其余 kwargs 原样保存在 ``self.kwargs`` 并传给执行核心。
* 该模块依赖 ``_api`` 的内部函数（``_compile_native_expression``、
  ``_core_contract``、``_parser``、``contract_path``），不导入 ``numpy``。

最小使用示例（仅文档）
----------------------
>>> import numpy as np
>>> from pyqcd.einsum._expr import contract_expression, format_const_einsum_str
>>> format_const_einsum_str("ab,bc,cd->ad", [0, 2])
'[ab],bc,[cd]->ad'
>>> format_const_einsum_str("ab,bc,cd->ad", [1, 2])
'ab,[bc,cd]->ad'
>>> expr = contract_expression("ij,jk->ik", (2, 3), (3, 4))
>>> a = np.arange(6.0).reshape(2, 3)
>>> b = np.arange(12.0).reshape(3, 4)
>>> expr(a, b).shape
(2, 4)
>>> expr.num_args
2
"""

from __future__ import annotations

from collections import namedtuple
from typing import Any, Collection, Iterable, Sequence

from . import backends
from ._api import _compile_native_expression, _core_contract, _parser, contract_path

__all__ = [
    "ArrayShaped",
    "ContractExpression",
    "contract_expression",
    "format_const_einsum_str",
    "shape_only",
]

#: 仅带 ``shape`` 属性的哑数组对象；``contract_path``/规划器只读 ``shape``，
#: 因此无需真实分配内存即可为任意大形状生成路径。
ArrayShaped = namedtuple("ArrayShaped", ["shape"])


def shape_only(shape: Sequence[int]) -> ArrayShaped:
    """构造只携带形状的占位数组（不分配数据）。

    参数
    ----
    shape:
        任意可迭代的轴长序列；会被转换为 ``tuple``。

    返回
    ----
    ArrayShaped:
        具有 ``.shape`` 属性的命名元组；规划器/``get_shape`` 可像数组一样
        读取它，但不能用于数值运算。
    """
    return ArrayShaped(tuple(shape))


def format_const_einsum_str(einsum_str: str, constants: Iterable[int]) -> str:
    """把 ``einsum_str`` 中位于 ``constants`` 下标的项用方括号括起来。

    参数
    ----
    einsum_str:
        标准输入输出方程，如 ``"ab,bc,cd->ad"``；也接受无 ``->`` 的隐式
        输出形式（此时 arrow/rhs 为空）。
    constants:
        常数操作数在输入项中的位置下标（可迭代，会被转成 ``set``）。

    返回
    ----
    str:
        格式化后的字符串。例如 ``"ab,bc,cd->ad"`` + ``[0, 2]`` →
        ``"[ab],bc,[cd]->ad"``；若常数项相邻（如 ``[1, 2]``）则合并成同一个
        括号组 ``"ab,[bc,cd]->ad"``（实现方式是把 ``"],[`` 替换为 ``","``）。

    备注
    ----
    仅用于人类可读展示（``ContractExpression.contraction`` 与 ``repr``）；
    方括号不是可传给解析器的合法方程语法。无常数项时原样返回输入字符串。
    """
    constants = set(constants)
    if not constants:
        return einsum_str

    if "->" in einsum_str:
        lhs, rhs = einsum_str.split("->")
        arrow = "->"
    else:
        lhs, rhs, arrow = einsum_str, "", ""

    # 给常数位置的项加方括号；非输入项（输出）不在 lhs 的逗号分段里，不受影响。
    wrapped_terms = [f"[{t}]" if i in constants else t for i, t in enumerate(lhs.split(","))]

    formatted_einsum_str = "{}{}{}".format(",".join(wrapped_terms), arrow, rhs)

    # merge adjacent constants
    # 相邻常数项会形成 "],[", 合并为 "," 得到连续一组方括号，读起来更紧凑。
    return formatted_einsum_str.replace("],[", ",")


def _convert_interleaved_input(operands: Sequence[Any]) -> tuple[str, tuple[Any, ...]]:
    """把交错式 ``(op, sub, op, sub, ...)`` 参数转成标准方程与操作数。

    参数
    ----
    operands:
        交错式参数序列（见 :func:`parser.convert_interleaved_input`）。

    返回
    ----
    tuple:
        ``(subscripts, operand_tuple)``；优先使用解析器模块中的实现，缺失时
        回退到本模块内联实现 :func:`_local_convert_interleaved_input`。
    """
    convert = getattr(_parser(), "convert_interleaved_input", None)
    if convert is not None:
        return convert(operands)
    return _local_convert_interleaved_input(operands)


def _local_convert_interleaved_input(operands: Sequence[Any]) -> tuple[str, tuple[Any, ...]]:
    """交错式输入的本地回退实现（解析器缺该函数时使用）。

    参数
    ----
    operands:
        ``(op, sub, op, sub, ... [, out_sub])`` 序列；下标可为字符串、整数
        序列或含 ``Ellipsis`` 的序列。

    返回
    ----
    tuple[str, tuple[Any, ...]]:
        ``(subscripts, operand_tuple)``；下标符号按排序后的集合映射为
        :func:`parser.get_symbol` 的字符，含义与解析器版本一致。

    异常
    ----
    TypeError:
        下标里的符号不可哈希/不可排序（例如混用不可比较对象）。
    """
    import itertools

    get_symbol = _parser().get_symbol

    tmp_operands = list(operands)
    operand_list: list[Any] = []
    subscript_list: list[Any] = []
    # 偶数位操作数、奇数位下标成对取出；剩余最后一项可作输出下标。
    for _ in range(len(operands) // 2):
        operand_list.append(tmp_operands.pop(0))
        subscript_list.append(tmp_operands.pop(0))

    output_list = tmp_operands[-1] if len(tmp_operands) else None

    try:
        symbol_set = set(itertools.chain.from_iterable(subscript_list))
        symbol_set.discard(Ellipsis)
        symbol_map = {symbol: get_symbol(idx) for idx, symbol in enumerate(sorted(symbol_set))}
    except TypeError:
        raise TypeError(
            "For this input type lists must contain either Ellipsis or hashable and comparable object (e.g. int, str)."
        ) from None

    def convert_subscripts(old_sub: Sequence[Any]) -> str:
        """把交错式下标序列转成字符串（``Ellipsis`` 写成 ``"..."``，其余查表映射）。"""
        # Ellipsis 写成 "..."；其余符号经映射统一成单字符。
        new_sub = ""
        for symbol in old_sub:
            new_sub += "..." if symbol is Ellipsis else symbol_map[symbol]
        return new_sub

    subscripts = ",".join(convert_subscripts(sub) for sub in subscript_list)
    if output_list is not None:
        subscripts += "->" + convert_subscripts(output_list)

    return subscripts, tuple(operand_list)


class ContractExpression:
    """按固定形状预先规划好的可复用收缩表达式。

    实例由 :func:`contract_expression` 创建；通过 ``expr(*arrays, ...)`` 执行。
    规划结果（路径、步骤表、常数预收缩、后端程序编译）都缓存在实例上，因此
    同一表达式可跨多次调用复用。

    构造参数
    --------
    contraction:
        原始方程字符串（输入项可含常数项，顺序与初始规划一致）。
    contraction_list:
        规划产出的步骤表（``Step`` 列表）；进入后随常数预收缩结果可能被
        替换为新的更短步骤表。
    constants_dict:
        ``{原始操作数下标: 常数操作数}``；空字典表示没有常数项。
    **kwargs:
        构建期额外选项，原样传给执行核心（不能含 ``out`` / ``backend``，
        由 :func:`contract_expression` 预先校验）。

    主要属性
    --------
    * ``contraction``：带方括号常数标注的方程（展示用）；
    * ``contraction_list``：当前路径步骤列表；
    * ``kwargs``：构建期选项；
    * ``num_args``：运行时需传入的非常数数组个数；
    * ``_full_num_args``：原始全部操作数个数（``inputs.count(',') + 1``）；
    * ``_constants_dict``、``_evaluated_constants``、``_native_cache``、
      ``_native_expression_programs`` 等内部缓存。

    备注
    ----
    表达式对象不是线程安全的：内部缓存字典（尤其原生程序缓存与常数求值表）
    没有加锁；多线程共享同一表达式对象应在外层加锁或每线程建一份。
    """

    def __init__(
        self,
        contraction: str,
        contraction_list: Sequence[tuple[Any, ...]],
        constants_dict: dict[int, Any],
        **kwargs: Any,
    ) -> None:
        """初始化表达式并建立各类缓存字典（参数/属性语义见类文档）。"""
        self.contraction = format_const_einsum_str(contraction, constants_dict.keys())
        self.contraction_list = contraction_list
        self.kwargs = kwargs

        # need to know _full_num_args to parse constants with, and num_args to call with
        # 原始方程每多一个逗号就多一个操作数；运行时只需传非常数项。
        self._full_num_args = contraction.count(",") + 1
        self.num_args = self._full_num_args - len(constants_dict)

        # likewise need to know full contraction list
        self._full_contraction_list = contraction_list

        self._constants_dict = constants_dict
        # 每个后端各自缓存预收缩结果（numpy/cupy/torch 等不能跨后端复用）。
        self._evaluated_constants: dict[str, Any] = {}
        # 每个后端的转换表达式函数（由 build_expression 构造并缓存）。
        self._backend_expressions: dict[str, Any] = {}
        # 传给 _core_contract 的原生缓存（由执行核心使用）。
        self._native_cache: dict[tuple[Any, ...], Any] = {}
        # 原生表达式程序缓存：键 (backend, dtype, device_ids) -> program | False。
        self._native_expression_programs: dict[tuple[str, str, tuple[int, ...]], Any] = {}

    def evaluate_constants(self, backend: str | None = "auto") -> None:
        """预收缩表达式中的常数操作数，替换为它们的结果并缩短步骤表。

        参数
        ----
        backend:
            计算常数子图所用后端名；``None``/``"auto"`` 等由
            ``backends.parse_backend`` 按常数操作数推断。

        返回
        ----
        None:
            结果写回实例状态：``_evaluated_constants[backend]`` 保存"已求值
            操作数列表（常数槽位为 ``None``）"，``contraction_list`` 替换为
            剩余子图步骤表。

        异常
        ------
        KeyError:
            若 ``backends.evaluate_constants`` 对该后端不可用，会回退为调用
            自身 ``evaluate_constants=True`` 路径；若转换后端未知，
            ``backends.parse_backend``/``evaluate_constants`` 可能抛
            ``KeyError``。

        备注
        ----
        常数槽位之外的项暂为 ``None``；这些位置在之后真正调用时由用户传入的
        数组按顺序填回（见 :meth:`__call__`）。同一后端重复调用会重新计算并
        覆盖缓存。
        """
        # 构造与原始长度相同的常数/未定槽位序列：常数槽放真实值，其余 None。
        tmp_const_ops = [self._constants_dict.get(i, None) for i in range(self._full_num_args)]
        backend = backends.parse_backend(tmp_const_ops, backend)

        try:
            new_ops, new_contraction_list = backends.evaluate_constants(
                backend, tmp_const_ops, self
            )
        except KeyError:
            # 后端不支持 numpy 转换表达式：用临时调用自身（evaluate_constants=True）
            # 计算常数子图，返回"已求值常数数组 + 剩余步骤表"。
            new_ops, new_contraction_list = self(
                *tmp_const_ops, backend=backend, evaluate_constants=True
            )

        self._evaluated_constants[backend] = new_ops
        self.contraction_list = new_contraction_list

    def _get_evaluated_constants(self, backend: str) -> Any:
        """获取（必要时先计算）指定后端的常数预收缩结果列表。

        参数
        ----
        backend:
            已解析后的后端名字符串。

        返回
        ----
        Any:
            ``_evaluated_constants[backend]``，通常为等长于原始操作数的列表，
            常数位置是已求值数组，其余位置为 ``None``。

        备注
        ----
        延迟到第一次实际调用时才求值常数，避免构建表达式时立刻做数值计算。
        """
        try:
            return self._evaluated_constants[backend]
        except KeyError:
            self.evaluate_constants(backend)
            return self._evaluated_constants[backend]

    def _get_backend_expression(self, arrays: Sequence[Any], backend: str) -> Any:
        """获取指定后端的转换表达式函数（``build_expression`` 产物）。

        参数
        ----
        arrays:
            运行时输入数组（占位/用于后端表达式绑定）。
        backend:
            支持 numpy 转换的后端名（如 ``"torch"``）。

        返回
        ----
        callable:
            接受 ``*args``、内部做转后端→收缩→转回的函数。
        """
        try:
            return self._backend_expressions[backend]
        except KeyError:
            fn = backends.build_expression(backend, arrays, self)
            self._backend_expressions[backend] = fn
            return fn

    def _contract(
        self,
        arrays: Sequence[Any],
        out: Any = None,
        backend: str | None = "auto",
        evaluate_constants: bool = False,
    ) -> Any:
        """表达式的主收缩路径（优先原生表达式程序，再回退执行核心）。

        参数
        ----
        arrays:
            与当前步骤表匹配的输入数组列表（已填回常数或用于求值常数）。
        out:
            可选输出缓冲区；原生程序与 ``_core_contract`` 都会尽量写入它。
        backend:
            后端名；仅 ``"numpy"``/``"cupy"`` 会尝试原生表达式程序。
        evaluate_constants:
            为 ``True`` 时使用**完整**步骤表（``_full_contraction_list``）并
            把 ``evaluate_constants`` 语义传给执行核心；为 ``False`` 时使用
            当前（可能已剪掉常数子图的）``contraction_list``。

        返回
        ----
        Any:
            收缩结果数组。

        备注
        ----
        * 原生程序尝试条件：非求常数模式、全部输入有 ``shape`` 与 ``dtype``、
          后端在映射表内、且 ``self.kwargs`` 为空（原生不支持额外选项）；
        * 程序缓存键为 ``(native_backend, str(dtype), device_ids)``，其中
          CUDA 设备号取自输入张量的 ``device.id``（无则 ``-1``）；
        * 初次编译返回 ``None`` 或之后执行抛异常都会把该键置为 ``False``，
          本进程内不再重试，静默回退 :func:`_api._core_contract`（符合
          "原生失败只降级一次"的契约）。
        """
        # evaluate_constants=True 时需要完整步骤表；正常执行使用当前步骤表。
        contraction_list = (
            self._full_contraction_list if evaluate_constants else self.contraction_list
        )

        native_backend = {"numpy": "numpy", "cupy": "cupy"}.get(backend)
        native_inputs = all(
            hasattr(array, "shape") and hasattr(array, "dtype") for array in arrays
        )
        if (
            not evaluate_constants
            and native_inputs
            and native_backend is not None
            and not self.kwargs
        ):
            # 用首个输入的 dtype 与所有输入设备号构造程序缓存键；异构设备会让
            # 程序不可复用，因此完整元组进键。
            dtype_key = str(arrays[0].dtype) if arrays else ""
            device_key = tuple(
                int(array.device.id)
                if hasattr(array, "device") and hasattr(array.device, "id")
                else -1
                for array in arrays
            )
            program_key = (native_backend, dtype_key, device_key)
            if program_key not in self._native_expression_programs:
                program = _compile_native_expression(
                    contraction_list, arrays, native_backend
                )
                # 统一把编译失败记成 False 哨兵，避免每次调用重复尝试。
                self._native_expression_programs[program_key] = program or False
            program = self._native_expression_programs[program_key]
            if program is not False:
                try:
                    return program(list(arrays), out=out)
                except Exception:
                    # 原生执行失败：永久标记不可用并静默回退通用路径。
                    self._native_expression_programs[program_key] = False

        # 通用执行核心（可能使用 numpy/cupy/torch 等分步执行或原生步表）。
        return _core_contract(
            list(arrays),
            contraction_list,
            out=out,
            backend=backend,
            evaluate_constants=evaluate_constants,
            native_cache=self._native_cache,
            **self.kwargs,
        )

    def _contract_with_conversion(
        self,
        arrays: Sequence[Any],
        out: Any,
        backend: str,
        evaluate_constants: bool = False,
    ) -> Any:
        """处理需要跨后端转换的收缩（如 numpy 输入 → torch 计算 → numpy）。

        参数
        ----
        arrays:
            输入数组列表（原始 numpy 数组）。
        out:
            可选输出数组；给出时把结果写入 ``out[()] = result`` 并返回 ``out``。
        backend:
            目标后端名（经 ``backends.has_backend`` 检查支持转换）。
        evaluate_constants:
            为 ``True`` 时委托 ``backends.evaluate_constants`` 做带转换的
            常数求值，返回 ``(新操作数, 剩余步骤表)``。

        返回
        ----
        Any:
            转换后的收缩结果，或常数求值元组。
        """
        if evaluate_constants:
            return backends.evaluate_constants(backend, arrays, self)

        # 由 build_expression 产出的函数负责把 numpy 数组逐个转到目标后端。
        result = self._get_backend_expression(arrays, backend)(*arrays)

        if out is not None:
            # 约定：转换路径的 out 是 0 维/目标 numpy 缓冲区，整块赋值写入。
            out[()] = result
            return out

        return result

    def __call__(
        self,
        *arrays: Any,
        out: Any = None,
        backend: str = "auto",
        evaluate_constants: bool = False,
    ) -> Any:
        """用给定数组求值该预规划收缩表达式。

        参数
        ----
        *arrays:
            运行时数组。正常调用时个数必须等于 ``num_args``（常数项不传）；
            ``evaluate_constants=True`` 时必须等于原始项数 ``_full_num_args``
            （常数槽位也要传，供求值常数子图）。
        out:
            可选输出缓冲区；尺寸/dtype 由执行层校验或按后端规则写入。
        backend:
            后端名；``"auto"`` 按首个数组推断。若目标后端支持 numpy 转换且
            输入全部为 numpy，则走转换路径；否则直接在本后端执行。
        evaluate_constants:
            为 ``True`` 时进入"求值常数项"模式：调用 ``_contract`` 使用完整
            步骤表并返回 ``(remaining_ops, remaining_steps)``。

        返回
        ----
        Any:
            正常模式下为收缩结果数组；``evaluate_constants=True`` 时为
            ``(已求值常数列表, 剩余步骤表)``（由执行核心返回）。

        异常
        ------
        ValueError:
            数组个数与当前模式期望不符（消息带期望个数与实际个数）；或后端
            为不支持转换的后端时内部抛出的参数错误会被包装为
            ``Internal error while evaluating ContractExpression``（保留原
            异常类型 ``ValueError`` 并改写消息）。

        备注
        ----
        * ``backend="auto"`` 先经 ``parse_backend`` 按第一个数组解析；
        * 当存在常数项且非求常数模式时，把用户数组按顺序依次填入常数求值
          列表中值为 ``None`` 的槽位（``ops_var`` 迭代器 + 重建列表）；
        * 调用内部路径抛出的 ``ValueError`` 会被兜底改写消息，提示"元数/秩
          必须与创建表达式时一致"。
        """
        backend = backends.parse_backend(arrays, backend)

        correct_num_args = self._full_num_args if evaluate_constants else self.num_args

        if len(arrays) != correct_num_args:
            raise ValueError(
                f"This `ContractExpression` takes exactly {self.num_args} array arguments but received {len(arrays)}."
            )

        if self._constants_dict and not evaluate_constants:
            # 常数列表里常数位置已填值，None 位置按用户传入数组顺序依次填入。
            ops_var, ops_const = iter(arrays), self._get_evaluated_constants(backend)
            ops: Sequence[Any] = [next(ops_var) if op is None else op for op in ops_const]
        else:
            ops = arrays

        try:
            # check if the backend requires special preparation / calling
            #   but also ignore non-numpy arrays -> assume user wants same type back
            # 只有"目标后端需要 numpy 转换 + 全部输入是 numpy"才走转换路径；
            # 若输入本身已是目标后端数组，则直接调 _contract。
            if backends.has_backend(backend) and all(
                backends.infer_backend(x) == "numpy" for x in arrays
            ):
                return self._contract_with_conversion(
                    ops, out, backend, evaluate_constants=evaluate_constants
                )

            return self._contract(ops, out=out, backend=backend, evaluate_constants=evaluate_constants)

        except ValueError as err:
            # 只改写 ValueError 文本（保留原参数信息），方便定位到表达式调用；
            # 其他异常类型原样传播。
            original_msg = str(err.args) if err.args else ""
            msg = (
                "Internal error while evaluating `ContractExpression`. Note that few checks are performed"
                " - the number and rank of the array arguments must match the original expression. "
                f"The internal error was: '{original_msg}'",
            )
            err.args = msg
            raise

    def __repr__(self) -> str:
        """返回简洁表达式描述，如 ``<ContractExpression('ab,bc->ac', constants=[0])>``。"""
        if self._constants_dict:
            constants_repr = f", constants={sorted(self._constants_dict)}"
        else:
            constants_repr = ""
        return f"<ContractExpression('{self.contraction}'{constants_repr})>"

    def __str__(self) -> str:
        """多行展示表达式及其当前步骤表的可读描述（每步标方程与 BLAS 风味）。"""
        s = [self.__repr__()]
        for i, c in enumerate(self.contraction_list):
            s.append(f"\n  {i + 1}.  ")
            # c[2] 为本步方程，c[-1] 为 do_blas 标记。
            s.append(f"'{c[2]}'" + (f" [{c[-1]}]" if c[-1] else ""))
            s.append(f"\neinsum_kwargs={self.kwargs}")
        return "".join(s)


def contract_expression(
    subscripts: Any,
    *shapes: Any,
    constants: Collection[int] | None = None,
    use_blas: bool = True,
    optimize: Any = "auto",
    memory_limit: Any = None,
    **kwargs: Any,
) -> ContractExpression:
    """为固定形状的收缩生成一个可重复求值的 :class:`ContractExpression`。

    参数
    ----
    subscripts:
        标准方程字符串，或交错式 ``(op, sub, op, sub, ...)`` 的首项；传非
        字符串时会与 ``shapes`` 一起按交错式解析。
    *shapes:
        规划用的形状元组（每个元素可为形状序列或带 ``shape`` 的对象）；对
        常数项则直接传**常数数组本身**（生成期即可用于预收缩）。元素个数
        必须与方程输入项数一致。
    constants:
        可选的常数项位置下标集合；这些 ``shapes`` 项被当作常量值保存。
    use_blas:
        是否允许规划器在成对收缩上标记 BLAS 直派（传给 ``contract_path``）。
    optimize:
        路径优化器名/函数（缺省 ``"auto"``）；**必须为真**，不支持
        ``False``/空路径（会抛 ``ValueError``）。
    memory_limit:
        中间体元素数上限（规划期用）。
    **kwargs:
        传给执行核心的选项；不允许包含 ``out`` 与 ``backend``（它们只能在
        调用表达式时给出），否则抛 ``ValueError``。

    返回
    ----
    ContractExpression:
        已固化收缩路径的可调用表达式对象。

    异常
    ------
    ValueError:
        ``optimize`` 为假；构建期 kwargs 中出现 ``out`` 或 ``backend``（值
        非 ``None``）；或形状与方程不匹配（由 ``contract_path`` 抛出）。

    备注
    ----
    * 非常数项用 :func:`shape_only` 包成哑数组，避免按 ``shapes`` 真实
      分配巨大张量；
    * 常数项保留原始对象（可能是数组），以便表达式生成后第一次调用时能
      在对应后端预收缩；
    * ``contract_path`` 返回的 ``contraction_list`` 会被浅拷贝引用进表达式；
      之后预收缩常数时表达式自己的步骤表会被替换，不改动原始 ``PathInfo``。

    最小示例
    --------
    >>> expr = contract_expression("ij,jk->ik", (2, 3), (3, 4), optimize="greedy")
    >>> expr.contraction
    'ij,jk->ik'
    """
    if not optimize:
        raise ValueError("Can only generate expressions for optimized contractions.")

    # out/backend 属于调用期参数；构建期出现非 None 值说明调用方接口用错。
    for arg in ("out", "backend"):
        if kwargs.get(arg, None) is not None:
            raise ValueError(
                f"'{arg}' should only be specified when calling a `ContractExpression`, not when building it."
            )

    if not isinstance(subscripts, str):
        # 交错式输入：把首项也并入操作数序列解析成标准方程与后续 shapes。
        subscripts, shapes = _convert_interleaved_input((subscripts,) + shapes)

    constants = constants or ()
    # 常数位置下标 -> 原始常数对象（数组或占位形状）；下标越界由后续契约处理。
    constants_dict = {i: shapes[i] for i in constants}

    # apart from constant arguments, make dummy arrays
    # 非常数项只保留 shape（不分配真实数据），供 contract_path 规划。
    dummy_arrays = [s if i in constants else shape_only(s) for i, s in enumerate(shapes)]

    _, path_info = contract_path(
        subscripts,
        *dummy_arrays,
        use_blas=use_blas,
        optimize=optimize,
        memory_limit=memory_limit,
    )

    return ContractExpression(subscripts, path_info.contraction_list, constants_dict, **kwargs)
