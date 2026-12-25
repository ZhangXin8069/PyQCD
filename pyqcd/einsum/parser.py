"""与 NumPy 兼容的 einsum 下标解析器（不依赖任何数组库）。

定位与职责
----------
本模块只做字符串/形状层面的解析：把 ``einsum`` 的多种输入形式（标准字符串
方程、交错式 ``op, sub, op, sub, ...``、省略号 ``...``、隐式输出）统一成
``(input_subscripts, output_subscript, operands)`` 三元组，并处理轴尺寸广播、
未用字符重命名与输出合法性校验。它不创建数组，也不导入 numpy / cupy，
因此可被规划器、共享缓存、表达式对象与测试日独立复用。

核心 API
--------
* :func:`parse_einsum_input` —— 主入口，返回规范化的输入/输出下标串与操作数；
* :func:`get_symbol` —— 第 ``i`` 个可用索引符号（52 个 ASCII 字母后接 Unicode
  非代理区字符），保证两字符以上方程最多可表达无限多个索引；
* :func:`alpha_canonicalize` —— 按首次出现顺序把索引重命名为 ``a, b, c...``，
  供共享中间体缓存消除"字母改名"带来的重复工作；
* :func:`find_output_str` / :func:`find_output_shape` —— 隐式输出与广播形状；
* :func:`get_shape` —— 从数组类对象、标量或嵌套序列推断形状；
* 其余 helper（``is_valid_einsum_char``、``has_valid_einsum_chars_only``、
  ``gen_unused_symbols``、``convert_to_valid_einsum_chars``、
  ``convert_subscripts``、``convert_interleaved_input``）为解析子步骤。

数据流
------
``_api.contract`` / ``_expr.contract_expression`` / ``_plan_py._parse_equation``
等所有入口都先经 :func:`parse_einsum_input` 归一化；``shapes=True`` 时操作数
本身是形状元组而非数组，省略号宽度与广播兼容性据此推导。

约定与边界
----------
* 索引字母表为 52 个 ASCII 字母；超过 52 个索引时 :func:`get_symbol` 映射到
  Unicode 区（跳过 UTF-16 代理区 ``0xD800..0xDFFF``），保证输出字符不是
  代理项；
* 输入下标中不允许同一标签在同一操作数内重复（本层不校验，交给执行/规划层；
  解析层只需知道 ``find_output_shape`` 会用 ``term.find`` 取首个位置）；
* ``shapes=True`` 时若任一操作数带 ``shape`` 属性会抛 ``ValueError``，避免
  把真实数组误当形状；
* ``get_shape`` 只能处理数组类对象（有 ``shape``）、基本标量或规整嵌套序列；
  非规整/非序列对象抛 ``ValueError``；
* 隐式输出（无 ``->``）等于"在全部输入下标中恰好出现一次的标签，按字母序"；
  显式输出则要求每个字符只出现一次且必须出现在输入中。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum.parser import parse_einsum_input, get_symbol
>>> parse_einsum_input(("ij,jk->ik", (2, 3), (3, 4)), shapes=True)[:2]
('ij,jk', 'ik')
>>> parse_einsum_input(("...ij,...jk->...ik", (2, 3, 4), (2, 4, 5)), shapes=True)[:2]
('cij,cjk', 'cik')
>>> get_symbol(52) != get_symbol(53)
True
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import Any

__all__ = [
    "alpha_canonicalize",
    "find_output_shape",
    "find_output_str",
    "get_shape",
    "get_symbol",
    "parse_einsum_input",
]

#: 52 个 ASCII 字母，按小写在前、大写在后排列；前 52 个符号直接取自这里。
_einsum_symbols_base = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def is_valid_einsum_char(x: str) -> bool:
    """判断 ``x`` 是否为 einsum 字符串里的普通字符。

    参数
    ----
    x:
        单个字符（调用方通常通过 ``map`` 传入，若传多字符串则按 ``in`` 语义
        整体匹配）。

    返回
    ----
    bool:
        属于 52 个 ASCII 索引字母或结构标点 ``",->."`` 时为 ``True``。
    """
    return (x in _einsum_symbols_base) or (x in ",->.")


def has_valid_einsum_chars_only(einsum_str: str) -> bool:
    """判断 ``einsum_str`` 的每个字符是否都是合法 einsum 字符。

    参数
    ----
    einsum_str:
        待检查的方程字符串（可含逗号、箭头与省略号点）。

    返回
    ----
    bool:
        全部字符通过 :func:`is_valid_einsum_char` 时为 ``True``；空字符串
        按 ``all`` 语义为 ``True``。
    """
    return all(map(is_valid_einsum_char, einsum_str))


def get_symbol(i: int) -> str:
    """把整数编号 ``i`` 映射为唯一的 einsum 索引符号。

    参数
    ----
    i:
        非负整数编号。``0..51`` 对应 52 个 ASCII 字母。

    返回
    ----
    str:
        单字符符号。``i >= 52`` 时取 Unicode 码点 ``i + 140``；若落入 UTF-16
        代理区（``>= 0xD800``）则再偏移 ``0x800``，跳过代理项。

    备注
    ----
    ``i + 140`` 的起点（U+00A0 之后的 'ƒ' 附近）是为了避开常见 ASCII 与
    控制/代理区；与 opt_einsum 的符号表保持一致，使生成的隐式符号和缓存键
    可复现。调用方应保证 ``i`` 为整数且非负。
    """
    if i < len(_einsum_symbols_base):
        return _einsum_symbols_base[i]
    # 偏移 140 使第 52 个之后落在 printable 的非代理区；遇到代理区再跳过 0x800。
    codepoint = i + 140
    if codepoint >= 0xD800:
        codepoint += 0x800
    return chr(codepoint)


def gen_unused_symbols(used: str, n: int) -> Iterator[str]:
    """按编号顺序生成 ``n`` 个未出现在 ``used`` 中的索引符号。

    参数
    ----
    used:
        已被占用的字符集合（以字符串形式传入，如 ``"abc"``）。
    n:
        需要生成的数量。

    生成
    ----
    str:
        逐个产出不重复、且不等于 ``used`` 中任何字符的符号；结果顺序由
        :func:`get_symbol` 的编号顺序决定。
    """
    i = cnt = 0
    while cnt < n:
        s = get_symbol(i)
        i += 1
        if s in used:
            continue
        yield s
        cnt += 1


def convert_to_valid_einsum_chars(einsum_str: str) -> str:
    """把 ``einsum_str`` 中的任意索引字符重映射到普通 einsum 字母表。

    参数
    ----
    einsum_str:
        含任意 Unicode/非标准索引字符的方程；结构字符 ``",->"`` 保持不动。

    返回
    ----
    str:
        与输入等长的新字符串，其中每个不同的非结构字符按字典序重命名为
        :func:`get_symbol` 给出的简洁符号。

    备注
    ----
    该函数用于把用户自定义符号（例如中文/希腊字母标签）转成后端可接受的
    ASCII 方程；排序后确定性地映射，便于缓存与诊断复现。
    """
    # sorted 保证同一输入每次得到相同重命名；结构字符不参与编号。
    symbols = sorted(set(einsum_str) - set(",->"))
    replacer = {x: get_symbol(i) for i, x in enumerate(symbols)}
    return "".join(replacer.get(x, x) for x in einsum_str)


def alpha_canonicalize(equation: str) -> str:
    """按索引首次出现的顺序把方程里的索引重命名为 ``a, b, c, ...``。

    参数
    ----
    equation:
        含 ``->`` 或不含的 einsum 字符串；``",->"`` 等结构字符逐字保留。

    返回
    ----
    str:
        仅索引名字变化、结构完全不变的新方程。例如 ``"ij,jk->ik"`` 不变，
        ``"zx,xy->zy"`` 变为 ``"ab,bc->ac"``。

    备注
    ----
    重命名只取决于首次出现顺序而不是字母表排序，因此等价于"同构方程"的
    规范形；:mod:`pyqcd.einsum._sharing` 用它把交换律/改名后的同一收缩
    合并到共享缓存键。
    """
    rename: dict[str, str] = {}
    for name in equation:
        if name in ".,->":
            continue
        if name not in rename:
            rename[name] = get_symbol(len(rename))
    return "".join(rename.get(x, x) for x in equation)


def find_output_str(subscripts: str) -> str:
    """计算隐式输出下标串：恰好出现一次的标签，按字母序排列。

    参数
    ----
    subscripts:
        不含 ``->`` 的输入下标串（逗号分隔各操作数）。

    返回
    ----
    str:
        隐式输出下标；例如 ``"ij,jk"`` 返回 ``"ik"``（``j`` 出现两次被消去）。

    备注
    ----
    标点与空格不参与计数；这里只移除逗号，点号 ``.`` 不应在调用前残留
    （省略号已由 :func:`parse_einsum_input` 展开）。
    """
    tmp_subscripts = subscripts.replace(",", "")
    return "".join(s for s in sorted(set(tmp_subscripts)) if tmp_subscripts.count(s) == 1)


def find_output_shape(inputs: Sequence[str], shapes: Sequence[Sequence[int]], output: str) -> tuple:
    """按广播规则推导输出张量的形状。

    参数
    ----
    inputs:
        各操作数的下标字符串（与 ``shapes`` 等长）。
    shapes:
        各操作数对应的形状序列。
    output:
        输出下标字符串；每个字符必须出现在至少一个输入里，否则结果会出现
        ``KeyError``/未定义行为（由调用方保证）。

    返回
    ----
    tuple:
        与 ``output`` 等长的轴长元组。若某个输出标签在多个输入里出现，取
        第一个非 1 的长度；全为 1 或只出现 1 次时取 1——即对可广播轴取最大
        有效长度。同标签出现多次且非 1 长度不一致时本函数**不报错**，按
        首个出现的非 1 长度取值（广播合法性由上游/后端负责）。
    """
    output_shape = []
    for c in output:
        # 只收集实际包含该标签的输入形状中对应轴的长度（缺该轴的操作数不参与）。
        dimensions = [shape[term.find(c)] for term, shape in zip(inputs, shapes) if c in term]
        # 广播：跳过 size-1 轴，取第一个非 1 长度；全 1 时输出 1。
        output_shape.append(next((dimension for dimension in dimensions if dimension != 1), 1))
    return tuple(output_shape)


#: ``get_shape`` 认可的基本标量类型（或其子类）：它们没有 ``shape`` 属性但代表 0 维。
_BaseTypes = (bool, int, float, complex, str, bytes)


def get_shape(x: Any) -> tuple:
    """获取数组类对象、基本标量或嵌套序列的形状。

    参数
    ----
    x:
        待测对象。优先读取 ``x.shape``（numpy/cupy/torch/tensorflow 等数组
        均适用）；若为 ``str``/``bytes``/数字/布尔等基本标量视为 0 维返回
        ``()``；否则尝试按 ``Sequence`` 逐层取 ``len(x)`` 与 ``x[0]`` 推断
        嵌套矩形形状。

    返回
    ----
    tuple:
        形状元组；标量为 ``()``。

    异常
    ----
    ValueError:
        ``x`` 既无 ``shape`` 属性，也不是基本标量或 ``Sequence``。
    IndexError:
        遇到空序列时在 ``x[0]`` 处抛出（空序列形状无法仅由序列推断，调用方
        应传入带 ``shape`` 的数组或显式形状）。
    """
    if hasattr(x, "shape"):
        return x.shape
    elif isinstance(x, _BaseTypes):
        return ()
    elif isinstance(x, Sequence):
        shape = []
        # 逐层下钻首元素；字符串/字节是 Sequence，因此要在循环条件里排除。
        while isinstance(x, Sequence) and not isinstance(x, _BaseTypes):
            shape.append(len(x))
            x = x[0]
        return tuple(shape)
    else:
        raise ValueError(f"Cannot determine the shape of {x}, can only determine the shape of array-like objects.")


def convert_subscripts(old_sub: Sequence[Any], symbol_map: dict) -> str:
    """把交错式输入里的下标列表转换成字符串。

    参数
    ----
    old_sub:
        下标元素序列；元素可为 ``Ellipsis``（写成 ``"..."``）或可哈希符号
        （在 ``symbol_map`` 中查表）。
    symbol_map:
        原始符号 -> 单字符新符号的映射。

    返回
    ----
    str:
        拼接后的下标字符串，省略号展开为三个点。
    """
    new_sub = ""
    for s in old_sub:
        if s is Ellipsis:
            new_sub += "..."
        else:
            new_sub += symbol_map[s]
    return new_sub


def convert_interleaved_input(operands: Sequence[Any]) -> tuple[str, tuple]:
    """把 ``(op, sub, op, sub, ..., [out])`` 交错输入转成标准方程。

    参数
    ----
    operands:
        交错参数序列。偶数长度表示不含显式输出；奇数长度时最后一个元素是
        输出下标序列（可为 ``Ellipsis``/符号列表）。每对 ``(op, sub)`` 中
        ``sub`` 是可迭代的符号序列（如 ``"ij"``、``[0, 1]``、``(..., "i")``）。

    返回
    ----
    tuple:
        ``(subscripts, operand_tuple)``；``subscripts`` 形如
        ``"ab,bc->ac"`` 或 ``"ab,bc"``（无显式输出时）。符号按排序后逐一
        映射为 :func:`get_symbol` 的结果，映射稳定且与原始字母无关。

    异常
    ----
    TypeError:
        下标中出现不可哈希/不可比较的对象（例如混合了不同类型且不可排序），
        或下标列表含未预期元素。

    备注
    ----
    允许下标元素为任意可哈希对象（整数、字符串、``Ellipsis``），这让
    ``contract("op0", [0, 1], "op1", [1, 2], [0, 2])`` 这类调用成为可能。
    """
    tmp_operands = list(operands)
    operand_list = []
    subscript_list = []
    # 前 2*(n//2) 个位置两两配对：偶数位是操作数，奇数位是对应下标。
    for _ in range(len(operands) // 2):
        operand_list.append(tmp_operands.pop(0))
        subscript_list.append(tmp_operands.pop(0))

    # 剩余至多一个元素：存在时它是显式输出下标列表。
    output_list = tmp_operands[-1] if len(tmp_operands) else None

    try:
        # 收集全部符号（不含省略号），排序后确定性映射到 a,b,c...
        symbol_set = set(itertools.chain.from_iterable(subscript_list))
        symbol_set.discard(Ellipsis)
        symbol_map = {symbol: get_symbol(idx) for idx, symbol in enumerate(sorted(symbol_set))}
    except TypeError:
        raise TypeError(
            "For this input type lists must contain either Ellipsis or hashable and comparable object (e.g. int, str)."
        )

    subscripts = ",".join(convert_subscripts(sub, symbol_map) for sub in subscript_list)
    if output_list is not None:
        subscripts += "->"
        subscripts += convert_subscripts(output_list, symbol_map)

    return subscripts, tuple(operand_list)


def parse_einsum_input(operands: Any, shapes: bool = False) -> tuple[str, str, list]:
    """解析 einsum 参数，返回规范化的 ``(输入下标, 输出下标, 操作数列表)``。

    参数
    ----
    operands:
        典型调用形态是 ``(subscripts, *arrays)`` 或交错式
        ``(array0, sub0, array1, sub1, ... [, out_sub])``。第一元素为字符串
        时按标准方程解析；否则走 :func:`convert_interleaved_input`。
    shapes:
        为 ``True`` 时把 ``operands`` 中的数组位置当作**形状元组**而不是数组
        （规划期只给形状，不传真实数组）。此时若任一"形状"对象带 ``shape``
        属性则抛 ``ValueError``，防止调用方把真实数组误传进来。

    返回
    ----
    tuple[str, str, list]:
        ``(input_subscripts, output_subscript, operand_list)``。省略号已被
        展开为具体符号；隐式输出（无 ``->``）已转成显式输出字符串。

    异常
    ----
    ValueError:
        出现以下任一情况： ``operands`` 为空；``shapes=True`` 却收到带
        ``shape`` 属性的对象；``->``/``-``/``>`` 将号数量非法；省略号不是
        恰好 ``"..."``；各操作数省略号长度不一致或与自身轴数矛盾；输出字符
        重复或未在输入出现；下标项数与操作数个数不一致。

    约定与细节
    ----------
    * 字符串下标中的空格会被移除（``"ij, jk->ik"`` 合法）；
    * 多操作数中，某个操作数省略号宽度为 ``max(rank,1) - (len(sub)-3)``，
      当该操作数 0 维（``shape == ()``）时记为 0；取所有输入中最大宽度作为
      输出省略号宽度；
    * 显式输出中 ``...`` 会展开为**最长**宽度对应的那串未用符号；隐式输出
      时，省略号符号整体排在最前面，其余出现一次的符号按字母序追加在后；
    * 未使用标签符号从 :func:`get_symbol` 依次取，跳过输入中已占用的字符。

    备注
    ----
    返回的 ``operands`` 为 ``list``（原始顺序未变）；输入为交错式时，转换后
    的符号是排序映射的结果，可能与用户原符号不同，但结构与语义等价。
    """
    if len(operands) == 0:
        raise ValueError("No input operands")

    if isinstance(operands[0], str):
        # 标准字符串方程入口：去掉空格以便统一解析。
        subscripts = operands[0].replace(" ", "")
        if shapes:
            # 形状模式的契约：不允许混入真实数组（带 .shape 的对象）。
            if any(hasattr(o, "shape") for o in operands[1:]):
                raise ValueError(
                    "shapes is set to True but given at least one operand looks like an array"
                    " (at least one operand has a shape attribute). "
                )
        operands = operands[1:]
    else:
        # 交错式入口：(op, sub, ...) -> 标准字符串方程。
        subscripts, operands = convert_interleaved_input(operands)

    if shapes:
        operand_shapes = operands
    else:
        operand_shapes = [get_shape(o) for o in operands]

    # 箭头出现次数校验：'-' 和 '>' 各只能出现一次且必须组成唯一 '->'。
    if ("-" in subscripts) or (">" in subscripts):
        invalid = (subscripts.count("-") > 1) or (subscripts.count(">") > 1)
        if invalid or (subscripts.count("->") != 1):
            raise ValueError("Subscripts can only contain one '->'.")

    # ---------- 省略号展开 ----------
    if "." in subscripts:
        # 输入已占用的字符；省略号展开时用未占用的符号填充。
        used = subscripts.replace(".", "").replace(",", "").replace("->", "")
        # 最多需要支撑最大操作数轴数的省略号宽度；多生成一些也无害。
        ellipse_inds = "".join(gen_unused_symbols(used, max(len(x) for x in operand_shapes)))
        longest = 0

        if "->" in subscripts:
            input_tmp, output_sub = subscripts.split("->")
            split_subscripts = input_tmp.split(",")
            out_sub = True
        else:
            split_subscripts = subscripts.split(",")
            out_sub = False

        for num, sub in enumerate(split_subscripts):
            if "." in sub:
                # 只接受恰好一个 "..."（3 个点且包含一个 "..." 子串）。
                if (sub.count(".") != 3) or (sub.count("...") != 1):
                    raise ValueError("Invalid Ellipses.")

                if operand_shapes[num] == ():
                    # 0 维张量上的省略号等价于空。
                    ellipse_count = 0
                else:
                    # 省略号宽度 = 该操作数轴数 - 显式下标数（len(sub)-3 去掉三个点）。
                    ellipse_count = max(len(operand_shapes[num]), 1) - (len(sub) - 3)

                if ellipse_count > longest:
                    longest = ellipse_count

                if ellipse_count < 0:
                    raise ValueError("Ellipses lengths do not match.")
                elif ellipse_count == 0:
                    split_subscripts[num] = sub.replace("...", "")
                else:
                    # 从符号串尾部取 ellipse_count 个，使所有输入的省略号右对齐。
                    split_subscripts[num] = sub.replace("...", ellipse_inds[-ellipse_count:])

        subscripts = ",".join(split_subscripts)

        if longest == 0:
            out_ellipse = ""
        else:
            out_ellipse = ellipse_inds[-longest:]

        if out_sub:
            # 显式输出：把输出里的 "..." 展开成长度 longest 的那段符号。
            subscripts += "->" + output_sub.replace("...", out_ellipse)
        else:
            # 隐式输出：省略号符号排最前，随后是出现一次的非省略号标签（排序）。
            output_subscript = find_output_str(subscripts)
            normal_inds = "".join(sorted(set(output_subscript) - set(out_ellipse)))

            subscripts += "->" + out_ellipse + normal_inds

    # ---------- 拆分输入/输出下标 ----------
    if "->" in subscripts:
        input_subscripts, output_subscript = subscripts.split("->")
    else:
        input_subscripts, output_subscript = subscripts, find_output_str(subscripts)

    # ---------- 输出合法性校验 ----------
    for char in output_subscript:
        if output_subscript.count(char) != 1:
            raise ValueError(f"Output character '{char}' appeared more than once in the output.")
        if char not in input_subscripts:
            raise ValueError(f"Output character '{char}' did not appear in the input")

    # 输入项数（逗号分隔后的段数）必须与操作数个数一致。
    if len(input_subscripts.split(",")) != len(operands):
        raise ValueError(
            f"Number of einsum subscripts, {len(input_subscripts.split(','))}, must be equal to the "
            f"number of operands, {len(operands)}."
        )

    return input_subscripts, output_subscript, operands
