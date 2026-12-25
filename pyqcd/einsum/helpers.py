"""收缩规划的索引记账与代价辅助函数。

定位与职责
----------
本模块是纯 Python 规划器 :mod:`pyqcd.einsum._plan_py` 的公共底座，只做
"标签集合 ↔ 元素个数 / FLOP 数"的量纲计算与单步收缩的输入集合更新。
不依赖 numpy / ctypes / 原生库，也不读环境变量，可在任意 Python 解释器里
单独导入与单元测试。

核心 API
--------
* :func:`compute_size_by_dict`：把索引标签序列映射成元素总数
  ``∏ size_dict[label]``；
* :func:`find_contraction`：给定本步消耗的操作数位置与全部输入索引集合，
  算出新中间张量的索引集合、被求和掉的索引与更新后的剩余集合列表；
* :func:`flop_count`：单步收缩的标量乘法次数估计（与 opt_einsum 口径一致）。

数据流与依赖
------------
``_plan_py.optimize`` 用 :func:`find_contraction` 逐步更新 ``input_sets``；
greedy / branch / optimal / dynamic_programming 搜索用
:func:`compute_size_by_dict` 与 :func:`flop_count` 评估候选代价；
``blas.can_blas`` 本身不依赖本模块，但规划器会同时用两者决定是否走 BLAS。

约定与边界
----------
* ``size_dict`` 的键为索引标签（通常单字符），值为非负整数轴长；本模块不
  校验正负或完备性，缺键会直接抛 ``KeyError``；
* 所有函数都是纯函数，不修改传入的集合、列表或字典；
* ``indices`` 可为任何可迭代对象（``str``、``frozenset``、生成器等）；若同一
  标签出现多次，会被重复乘入，本模块不做去重；
* ``find_contraction`` 弹出 ``positions`` 时按位置降序执行，保证前面的下标
  不会因 list 缩短而错位；``positions`` 必须是 ``input_sets`` 的有效下标。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum.helpers import compute_size_by_dict, find_contraction, flop_count
>>> sizes = {"i": 2, "j": 3, "k": 4}
>>> compute_size_by_dict("ij", sizes)
6
>>> new_result, remaining, removed, contracted = find_contraction(
...     (0, 1), [frozenset("ij"), frozenset("jk")], frozenset("ik"))
>>> sorted(new_result), sorted(removed), len(remaining)
(['i', 'k'], ['j'], 1)
>>> flop_count(frozenset("ijk"), inner=True, num_terms=2, size_dict=sizes)
48
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence

__all__ = ["compute_size_by_dict", "find_contraction", "flop_count"]


def compute_size_by_dict(indices: Iterable, size_dict: dict) -> int:
    """按 ``size_dict`` 计算 ``indices`` 中各索引尺寸的乘积。

    参数
    ----
    indices:
        索引标签的可迭代对象（如 ``"ij"``、``frozenset("ijk")``）。同一标签
        重复出现时重复相乘，不做去重。
    size_dict:
        标签到轴长的映射；缺失标签会抛 ``KeyError``。

    返回
    ----
    int:
        这些索引展开后的元素总数；空 ``indices`` 返回乘法单位元 ``1``。

    备注
    ----
    本函数是规划器评估中间体大小/内存上限的最热路径之一，故意保持最小循环、
    不嵌入任何校验；调用方需保证 ``size_dict`` 的值为整数。
    """
    ret = 1
    for i in indices:
        ret *= size_dict[i]
    return ret


def find_contraction(
    positions: Collection[int],
    input_sets: Sequence,
    output_set,
) -> tuple[frozenset, list, frozenset, frozenset]:
    """把 ``positions`` 指向的输入集合与整体 ``output_set`` 做一次收缩记账。

    这是规划器一步"从若干输入操作数生成一个中间张量"的集合级模拟：它不
    关心轴长，只维护每步之后仍然存活的索引集合，供路径搜索比较候选。

    参数
    ----
    positions:
        本步消耗的操作数在 ``input_sets`` 中的位置集合（任意可迭代对象，允许
        重复与否取决于调用方；通常为 ``tuple[int, ...]``）。
    input_sets:
        当前存活操作数的索引集合序列；本函数不修改原序列，内部复制为
        ``remaining``。每个元素需支持 ``union``（如 ``frozenset[str]``）。
    output_set:
        整个收缩的最终输出索引集合（``frozenset[str]``）；用于决定哪些索引
        必须保留而不是被本步求和掉。

    返回
    ----
    tuple:
        ``(new_result, remaining, idx_removed, idx_contract)``：

        * ``new_result``：本步新中间张量的索引集合
          ``(output_set ∪ 其余输入索引) ∩ 本步消耗索引``；
        * ``remaining``：弹出本步操作数后追加 ``new_result`` 的列表，可直接
          作为下一轮的 ``input_sets``；
        * ``idx_removed``：本步输入里出现、但不在新中间张量与输出中的索引，
          即本步被求和掉的标签；
        * ``idx_contract``：本步被消耗的全部输入索引的并集。

    异常
    ----
    IndexError:
        ``positions`` 中存在越界或负数下标（由 ``list.pop`` 抛出）。

    备注
    ----
    按降序 ``pop`` 是为了避免先删小下标导致后续大下标左移；``frozenset.union``
    在空输入时由 ``frozenset(...)` 的绑定方式决定：这里 ``inputs`` 至少有
    一个元素，否则 ``frozenset.union(*inputs)`` 会因缺少 self 参数报错。
    """
    remaining = list(input_sets)
    # 从后往前删：位置是相对当前列表的下标，先删小的会让后面的下标错位。
    inputs = (remaining.pop(i) for i in sorted(positions, reverse=True))
    idx_contract = frozenset.union(*inputs)
    # 输出索引必须保留；其余仍存活输入共享的索引也保留在本步中间体中。
    idx_remain = output_set.union(*remaining)

    # 本步产生的中间体索引 = 输入索引中仍需保留的部分。
    new_result = idx_remain & idx_contract
    # 输入独有且不在中间体里的索引在本步被求和掉。
    idx_removed = idx_contract - new_result
    remaining.append(new_result)

    return new_result, remaining, idx_removed, idx_contract


def flop_count(idx_contraction: Collection, inner: bool, num_terms: int, size_dict: dict) -> int:
    """估算一次收缩的标量乘法次数（``opt_einsum`` 口径）。

    参数
    ----
    idx_contraction:
        本步涉及的全部索引标签集合（输入并集；含被保留与被求和的标签）。
    inner:
        是否存在"内部求和索引"（即被收缩掉、不出现在输出中的标签）。存在时
        每个输出元素需要累加 ``num_terms`` 个乘积，否则只有 ``num_terms-1``
        次乘法（乘加链与纯逐元素乘积的差别）。
    num_terms:
        参与本步相乘的张量个数（≥1）；用于计算每个组合点的乘加系数。
    size_dict:
        标签到轴长的映射。

    返回
    ----
    int:
        估计的标量乘法次数 ``size(idx_contraction) * op_factor``，其中
        ``op_factor = max(1, num_terms - 1) + int(inner)``。

    备注
    ----
    这是代价模型而非真实硬件 FLOP 计数：不区分 FMA、不考虑转置/打包成本，
    但足以在 greedy/branch/DP 之间做相对比较，并与参考实现逐值对齐。
    """
    overall_size = compute_size_by_dict(idx_contraction, size_dict)
    # 无内部求和索引时，n 个张量逐元素相乘需要 n-1 次乘法；1 个张量时保底 1。
    op_factor = max(1, num_terms - 1)
    # 有内部求和索引时，每个输出元素还要多一次乘加/累加项。
    if inner:
        op_factor += 1

    return overall_size * op_factor
