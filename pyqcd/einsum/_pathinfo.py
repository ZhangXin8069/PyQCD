"""收缩路径的可打印信息对象 :class:`PathInfo`。

定位与职责
----------
``contract_path()`` 在规划出收缩路径后，把规划结果、代价与尺寸信息打包进
:class:`PathInfo` 返回给调用方（也供 ``--json``/调试输出使用）。本模块只做
**不可变结果展示**：不做路径搜索、不碰数组、不读写全局状态，字段名与
``opt_einsum.PathInfo`` 逐字一致（冻结契约，见 ``pyqcd/einsum/AGENTS.md``
第 3 节）。

字段一览
--------
================================  ==================================================
字段                              含义
================================  ==================================================
``contraction_list``              规划器产出的 ``Step`` 列表（见 ``_plan_py``）
``input_subscripts``              输入下标串（逗号分隔，未含 ``->``）
``output_subscript``              输出下标串
``path``                          线性路径（每步消耗的下标元组列表）
``indices``                       整个收缩涉及的全部索引集合
``scale_list``                    每步中间体的索引个数（scaling 量级）
``naive_cost`` / ``opt_cost``     朴素/优化后的 FLOP 估计（``Decimal``）
``speedup``                       ``naive_cost / opt_cost``（下界保护）
``size_list``                     每步中间体的元素数列表
``size_dict``                     标签 -> 轴长映射
``shapes``                        各输入的形状元组列表
``eq``                            完整方程字符串 ``inputs->output``
``largest_intermediate``          最大中间体元素数（``Decimal``）
================================  ==================================================

数据流
------
:func:`pyqcd.einsum._api.contract_path` 组装 ``PathInfo``；
:func:`pyqcd.einsum._expr.contract_expression` 读取
``path_info.contraction_list`` 构造可复用表达式；测试与 CLI 用
``repr(path_info)`` 打印人类可读的路径表。

约定与边界
----------
* ``naive_cost``、``opt_cost``、``speedup``、``largest_intermediate`` 均为
  ``decimal.Decimal``，避免超大 FLOP 数的浮点舍入；
* ``speedup`` 的分母用 ``max(opt_cost, Decimal(1))``，防止 ``opt_cost == 0``
  或负数时除零/负倍率；
* ``size_list`` 为空时 ``max`` 的 ``default=1`` 让 ``largest_intermediate``
  至少为 1；``scale_list`` 空时最优 scaling 显示为 0；
* ``shapes`` 由 ``size_dict`` 按各输入项顺序重建，要求 ``size_dict`` 已包含
  输入标签（缺失会抛 ``KeyError``）。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum._pathinfo import PathInfo
>>> steps = [((1, 0), frozenset("j"), "ij,jk->ik", ("ik",), "GEMM")]
>>> info = PathInfo(steps, "ij,jk", "ik", frozenset("ijk"),
...                 [(1, 0)], [3], naive_cost=48, opt_cost=24,
...                 size_list=[6], size_dict={"i": 2, "j": 3, "k": 4})
>>> info.eq, str(info.speedup), info.largest_intermediate
('ij,jk->ik', '2', Decimal('6'))
>>> "Complete contraction" in repr(info)
True
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Iterable, Sequence

__all__ = ["PathInfo"]


class PathInfo:
    """保存一次收缩路径规划的全部可打印信息。

    构造参数
    --------
    contraction_list:
        规划产出的每一步收缩记录（``Step`` 元组序列）；本类只按位置读取第 3
        项方程字符串与第 4 项 ``remaining``，用于 ``repr`` 排版。
    input_subscripts:
        输入下标串（逗号分隔各操作数，不含 ``->``）。
    output_subscript:
        输出下标串。
    indices:
        整个方程涉及的全部索引标签（通常为 ``frozenset``）。
    path:
        线性收缩路径（每步操作数位置元组的序列）。
    scale_list:
        每步输出中间体的 scaling（索引个数）列表，与 ``contraction_list``
        等长。
    naive_cost:
        按原样一次 n 元收缩估计的 FLOP 数（整数或可转 ``Decimal`` 的数值）。
    opt_cost:
        优化路径后的 FLOP 数估计；会被下界保护参与 ``speedup`` 计算。
    size_list:
        每步中间体（及初始输入）的元素数列表，用于取最大值。
    size_dict:
        标签到轴长的完整映射；``shapes`` 字段依赖它重建各输入形状。

    实例属性
    --------
    除上述参数原样保存外，还派生：

    * ``shapes``：``[(size_dict[k] for k in term), ...]`` 各输入形状元组；
    * ``eq``：``f"{input_subscripts}->{output_subscript}"``；
    * ``speedup``：``naive_cost / max(opt_cost, 1)``；
    * ``largest_intermediate``：``Decimal(max(size_list, default=1))``。

    备注
    ----
    该类不执行冻结（字段可被外部读写）；按契约调用方应视其为规划结果快照，
    不要在多个 ``contract_path`` 结果之间复用同一实例。
    """

    def __init__(
        self,
        contraction_list: Iterable[Any],
        input_subscripts: str,
        output_subscript: str,
        indices: frozenset[str],
        path: Sequence[Sequence[int]],
        scale_list: Sequence[int],
        naive_cost: int,
        opt_cost: int,
        size_list: Sequence[int],
        size_dict: dict[str, int],
    ) -> None:
        """保存原始规划信息并派生 ``shapes``/``eq``/``speedup``/``largest_intermediate``。"""
        self.contraction_list = contraction_list
        self.input_subscripts = input_subscripts
        self.output_subscript = output_subscript
        self.path = path
        self.indices = indices
        self.scale_list = scale_list
        # 代价统一转 Decimal：大型网络的 FLOP 数可能太大，float 会失去精度的边界。
        self.naive_cost = Decimal(naive_cost)
        self.opt_cost = Decimal(opt_cost)
        # 用 max(..., 1) 防止 opt_cost 为 0 时除零，也保证倍率非负。
        self.speedup = self.naive_cost / max(self.opt_cost, Decimal(1))
        self.size_list = size_list
        self.size_dict = size_dict

        # 重建每个输入的形状：逐项查 size_dict（缺标签会抛 KeyError）。
        self.shapes = [tuple(size_dict[k] for k in ks) for ks in input_subscripts.split(",")]
        self.eq = f"{input_subscripts}->{output_subscript}"
        # 空路径时以 1 作为最大中间体，保持展示字段恒为有效 Decimal。
        self.largest_intermediate = Decimal(max(size_list, default=1))

    def __repr__(self) -> str:
        """渲染人类可读的路径摘要表（顶部总计 + 每步一行）。

        返回
        ----
        str:
            固定列宽的文本块：方程、朴素/优化 scaling、FLOP 数、理论加速比、
            最大中间体元素数，以及每步的 ``scaling``/``BLAS``/``current``/
            ``remaining`` 四列。``remaining`` 超过 20 个操作数时规划器已置为
            ``None``，此处显示 ``"..."`` 省略。

        备注
        ----
        布局与 ``opt_einsum.PathInfo.__repr__`` 对齐，供现有日志/测试按文本
        解析；修改列宽或标签会影响依赖输出格式的调用方。
        """
        header = ("scaling", "BLAS", "current", "remaining")

        # 顶部固定摘要行；``:.3e`` 科学计数对 Decimal 同样生效。
        path_print = [
            f"  Complete contraction:  {self.eq}\n",
            f"         Naive scaling:  {len(self.indices)}\n",
            f"     Optimized scaling:  {max(self.scale_list, default=0)}\n",
            f"      Naive FLOP count:  {self.naive_cost:.3e}\n",
            f"  Optimized FLOP count:  {self.opt_cost:.3e}\n",
            f"   Theoretical speedup:  {self.speedup:.3e}\n",
            f"  Largest intermediate:  {self.largest_intermediate:.3e} elements\n",
            "-" * 80 + "\n",
            "{:>6} {:>11} {:>22} {:>37}\n".format(*header),
            "-" * 80,
        ]

        # 每步一行：从 Step 元组取方程（第 3 项）与 remaining（第 4 项）。
        for n, contraction in enumerate(self.contraction_list):
            _, _, einsum_str, remaining, do_blas = contraction

            if remaining is not None:
                # 剩余操作数仍存在时展示其完整下标串（最终目标为整个输出）。
                remaining_str = ",".join(remaining) + "->" + self.output_subscript
            else:
                # 操作数过多时规划器不保存 remaining，用省略号占位。
                remaining_str = "..."

            # 为对齐 dense 行，根据当前方程长度计算 remaining 列的右侧填充宽。
            size_remaining = max(0, 56 - max(22, len(einsum_str)))
            path_run = (
                self.scale_list[n],
                do_blas,
                einsum_str,
                remaining_str,
                size_remaining,
            )
            path_print.append("\n{:>4} {:>14} {:>22}    {:>{}}".format(*path_run))

        return "".join(path_print)
