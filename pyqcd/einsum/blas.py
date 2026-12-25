"""判定二元收缩能否映射为 BLAS 调用及可用风味。

定位与职责
----------
规划器在生成每一步的 ``do_blas`` 标记时调用 :func:`can_blas`：若两个输入
的索引布局满足 BLAS 模板，就把本步交给 ``tensordot``/``gemm`` 类实现；
否则回退通用 ``einsum``。本模块只看**索引字符串**（以及可选的形状），不
接触数组、不导入 numpy，判定结果与 ``opt_einsum`` 兼容。

核心 API
--------
* :func:`can_blas` —— 返回 BLAS 风味字符串或 ``False``。

返回风味一览
------------
=================  ==========================================================
返回值              含义与后续执行方式
=================  ==========================================================
``"DOT"``           两个输入索引完全相同（内积/逐元素乘积归约），可直接点积
``"DOT/EINSUM"``    输入索引集合相同但次序不同；先做 einsum 等价调整也可
``"GEMM"``          标准的 ``(M,K)·(K,N)`` 型收缩，最长公共子串在相邻端
``"GEMV/EINSUM"``   一侧无保留索引（矩阵-向量乘）；``/EINSUM`` 表示通用
                    einsum 也成立
``"OUTER/EINSUM"``  无被求和索引（外积）；``/EINSUM`` 同上
``"TDOT"``          可用 ``tensordot`` 直接表达的任意轴配对收缩
``False``           不能安全走 BLAS（含重复索引、广播收缩维、非二元等）
=================  ==========================================================

约定与边界
----------
* 只处理恰好两个输入；``len(inputs) != 2`` 立即返回 ``False``；
* **同一输入内重复索引**（如 ``"ii"`` / 对角元）、**跨输入多次出现**或
  **收缩维同时出现在输出**都会被拒绝，因为 BLAS 模板要求每个标签在两侧
  合计恰好出现两次且不在输出中；
* 传 ``shapes`` 时会额外拒绝"被求和维两侧长度不等"的情形（广播收缩维不是
  合法 GEMM，numpy 在部分情况下会允许但结果语义不同，因此直接拒绝走 BLAS）；
* 返回的 ``/EINSUM`` 后缀只提示调用方"通用 einsum 也可执行"，并不表示
  实现必须走纯 Python。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum.blas import can_blas
>>> can_blas(["ij", "jk"], "ik", frozenset("j"))
'GEMM'
>>> can_blas(["ij", "ij"], "", frozenset("ij"))
'DOT'
>>> can_blas(["ij", "jk"], "ik", frozenset("j"), shapes=((2, 3), (4, 5)))
False
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["can_blas"]


def can_blas(
    inputs: list[str],
    result: str,
    idx_removed,
    shapes: Sequence[Sequence[int]] | None = None,
) -> str | bool:
    """判断 ``inputs -> result`` 这一二元收缩可用的 BLAS 风味。

    参数
    ----
    inputs:
        两个操作数的索引字符串（长度必须为 2；多于或少于 2 个直接返回
        ``False``）。每个字符串描述该操作数各轴的标签顺序。
    result:
        本步输出索引字符串（不含 ``->``）。
    idx_removed:
        本步被求和掉的索引集合（通常来自
        :func:`pyqcd.einsum.helpers.find_contraction`）。
    shapes:
        可选的 ``(shape_left, shape_right)``。给出时会检查每个被求和标签在
        两侧的轴长是否相等，不等（广播）则拒绝走 BLAS；``None`` 时跳过该
        检查（规划早期只有索引没有形状）。

    返回
    ----
    str | bool:
        ``"DOT"``、``"DOT/EINSUM"``、``"GEMM"``、``"GEMV/EINSUM"``、
        ``"OUTER/EINSUM"``、``"TDOT"`` 之一，或 ``False`` 表示不能走
        BLAS 直派。``/EINSUM`` 后缀表示存在纯 einsum 的等价可行路径。

    备注
    ----
    * 先做"合法性闸门"：拒绝输入内重复标签、跨输入出现次数之和 >2、以及
      "收缩标签却留在输出里"的退化情形；随后才会按公共子串位置分类。
    * ``GEMM`` 的 4 个分支对应收缩子串出现在左尾/右首（标准 ``MNK``）、
      左首/右尾（两侧转置）、左尾/右尾、左首/右首以及二者都为首/尾的四种
      拼接位置；只要满足其一，``tensordot`` + 转置即可落到 GEMM。
    * 无 ``idx_removed`` 时是外积（``OUTER/EINSUM``），不进入 GEMM 分支。
    * 两个输入集合相同但顺序不同返回 ``"DOT/EINSUM"``，与 ``"DOT"`` 的区别
      是前者需要先做逐轴重排才能直接点积。
    """
    # BLAS 只针对两个操作数的两两收缩；一元/多于两元的步骤一律回退。
    if len(inputs) != 2:
        return False

    input_left, input_right = inputs

    # ---- 合法性闸门：每个标签在两侧合计只能出现两次，且收缩标签不能留输出 ----
    for c in set(input_left + input_right):
        nl, nr = input_left.count(c), input_right.count(c)
        # 同一输入内重复（对角/迹）或总计 >2 次：无法写成标准 BLAS 矩阵乘。
        if (nl > 1) or (nr > 1) or (nl + nr > 2):
            return False

        # 出现两次的标签若仍在输出里，意味着不是归约而是逐元素型操作，
        # 例如 "ij,ij->ij"；这类交给 einsum 更稳妥。
        if nl + nr - 1 == int(c in result):
            return False

    # ---- 形状闸门：被求和维两侧长度必须相等（禁止广播收缩维）----
    if shapes is not None:
        for c in idx_removed:
            if shapes[0][input_left.find(c)] != shapes[1][input_right.find(c)]:
                return False

    # 没有求和索引 = 外积，直接归到 OUTER/EINSUM 类。
    if len(idx_removed) == 0:
        return "OUTER/EINSUM"

    sets = [set(x) for x in inputs]
    keep_left = sets[0] - idx_removed
    keep_right = sets[1] - idx_removed
    rs = len(idx_removed)

    # 左右索引串逐字相同：直接点积/逐元素乘（最严格形式）。
    if inputs[0] == inputs[1]:
        return "DOT"

    # 集合相同但顺序不同：需要重排后点积，仍可归为 DOT/EINSUM。
    elif sets[0] == sets[1]:
        return "DOT/EINSUM"

    # ---- GEMM 分类：收缩子串需落在两侧的端点（首/尾）才能免转置或单次转置 ----
    if input_left[-rs:] == input_right[:rs]:
        return "GEMM"
    elif input_left[:rs] == input_right[-rs:]:
        return "GEMM"
    elif input_left[-rs:] == input_right[-rs:]:
        return "GEMM"
    elif input_left[:rs] == input_right[:rs]:
        return "GEMM"

    # 一侧没有任何保留索引：退化为矩阵-向量乘；否则交给通用 tensordot。
    elif (len(keep_left) == 0) or (len(keep_right) == 0):
        return "GEMV/EINSUM"

    else:
        return "TDOT"
