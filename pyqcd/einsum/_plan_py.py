"""纯 Python 收缩路径规划器：greedy / optimal / branch bound / DP 与 auto 选择器。

定位与职责
----------
本模块是 :mod:`pyqcd.einsum` 的规划回退核心：给定方程与各输入形状，搜索
"两两收缩"的顺序以最小化 FLOP 或中间体，并生成执行步骤表 ``contraction_list``
（每步 ``Step``）。它不依赖 numpy 数组，只读形状字典与索引字符串；原生步表
缺失或未命中时，``_api`` 走本模块。公开名字面（greedy/optimal/dp/branch_* /
none）由 :mod:`pyqcd.einsum.paths` 映射到这里。

核心公开 API
------------
* :func:`optimize` —— 总入口：``optimize(eq, shapes, optimize="auto",
  memory_limit=None, use_blas=True) -> list[Step]``。
* :class:`PathOptimizer` —— 优化器基类（有状态优化器首次调用绑定参数）。
* :func:`greedy` / :func:`optimal` / :func:`dynamic_programming` /
  :func:`branch`（及其偏函数 :data:`branch_all` / :data:`branch_2` /
  :data:`branch_1`）—— 四种路径搜索算法。
* :func:`auto` —— ``optimize`` 的缺省选择器（按操作数个数查表 + 可选
  ``opt_einsum`` 参考 DP）。
* 辅助：:func:`ssa_to_linear` / :func:`linear_to_ssa`（SSA 与线性路径互转）、
  :func:`calc_k12_flops` / :func:`flop_count` 口径、:func:`better_flops_first`
  等代价比较器、:func:`cost_memory_removed` 等启发式代价。

算法概览
--------
* **greedy**：``ssa_greedy_optimize`` 维护"索引集合 -> 存活张量"池与每维度
  引用计数，用最小堆按代价函数弹出候选对；优先做 Hadamard（相同索引集合），
  再消去求和维，最后用剩余张量做外积合并。带 ``memory_limit`` 时退化为
  ``branch(nbranch=1)``。
* **optimal**：对两两合并做穷举 DFS，按当前最优 FLOP 剪枝；支持内存上限——
  一旦某一步中间体超限，则把"剩余全部张量一次 n 元收缩"作为候选路径。
* **branch**（:class:`BranchBound`）：深度优先分支定界，每步保留堆中代价最小
  的 ``nbranch`` 个候选（None 表示全宽）；用 ``best_progress`` 做 FLOP 截断
  因子与 ``better(flops,size,best...)`` 剪枝。
* **dp**（:class:`DynamicProgramming`）：按张量子集动态规划；先剥离全局只出现
  一次的索引（单指标求和可直接在输入上处理），对互不连通的子图分别求解；
  每个子集合并按 ``minimize``（flops/size/write/combo/limit 或自定义）打分。
* **auto**：按算子数选：1–4 ``optimal``、5–6 ``branch_all``、7–8 ``branch_2``、
  9–14 ``branch_1``、≥15 ``greedy``；若 ``opt_einsum`` 可用且 ``len(inputs)≤8``
  再用其 DP 结果覆盖（校验可执行后）。``auto`` 只是缺省值，不是对外可写名字。

Step 结构（冻结内部类型）
------------------------
``Step = (inds, idx_removed, einsum_str, remaining, do_blas)``：

* ``inds``：本步消耗的当前存活操作数位置，**降序**元组（与 ``einsum_str``
  的左侧项顺序一致）；
* ``idx_removed``：本步被求和掉的索引 ``frozenset``；
* ``einsum_str``：本步等价 einsum 方程（左项,右项->输出项）；
* ``remaining``：本步之后剩余操作数的索引串元组（操作数 >20 时为 ``None``）；
* ``do_blas``：``False`` 或 ``can_blas`` 返回的 BLAS 风味字符串。

数据流
------
``_api._find_path`` 调用 :func:`optimize`；本模块经 :func:`_parse_equation`
解析/广播尺寸（同一标签不同非 1 长度报错），调用一个路径搜索函数得到线性
路径 ``path``（每步操作数位置元组），再逐步用 ``find_contraction`` /
``can_blas`` / ``find_output_shape`` 把路径翻译为 ``Step`` 列表。路径搜索函数
的通用签名是 ``f(inputs, output, size_dict, memory_limit=None) -> list[tuple]``，
其中 ``inputs`` 是索引集合（或可转集合）序列、``output`` 是输出索引集合。

约定与边界
----------
* ``optimize`` 为 ``True``/``None`` 时归一成 ``"auto"``；为 ``False`` 时生成
  单步 n 元收缩；为位置元组列表时视为调用方显式给路径（不做最优性校验）；
  ``num_ops <= 2`` 直接单步（即使指定了其他优化器）；其余字符串走
  :func:`_get_path_fn`，未知名字抛 ``KeyError``。
* ``memory_limit`` 解析：``"max_input"`` → 最大输入/输出尺寸；``None`` 或
  ``-1`` → 无上限；``<1`` 的其它值 → ``ValueError``；字符串其它值 →
  ``ValueError``；其余转 ``int``。搜索内部把 ``None/-1/inf`` 视为无限制。
* ``use_blas=False`` 时所有步 ``do_blas=False``，否则逐步骤问 ``can_blas``。
* ``optimal``/``branch``/``greedy`` 的 ``size_dict`` 是"标签 -> 轴长"；
  ``DynamicProgramming`` 会把标签规范化为整数 id 后在内部重建列表尺寸表。
* 算法对 0 维/零长度轴有专门保护（``naive_cost`` 用 ``max(1,d)``；memory
  比较用真实大小），不要假设所有轴长 >=1。
* 除有状态优化器实例（``BranchBound``/``DynamicProgramming`` 的 ``__call__``
  会调用 ``_check_args_against_first_call`` 绑定首次参数）外，本模块无可变
  全局状态（``_AUTO_CHOICES``/``_PATH_FNS``/``_COST_FNS``/``_BETTER_FNS``
  在导入期建立后只读）。
* 生成器限制：``greedy``/``branch`` 的 ``cost_fn`` 接受函数或字符串名
  （``"memory-removed"``/``"memory-removed-jitter"``）；``jitter`` 使用全局
  ``random`` 状态，结果不可复现。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum._plan_py import optimize
>>> steps = optimize("ij,jk->ik", ((2, 3), (3, 4)), optimize="greedy")
>>> len(steps)
1
>>> inds, removed, eq, remaining, blas = steps[0]
>>> inds, sorted(removed), eq, blas
((1, 0), ['j'], 'jk,ij->ik', 'GEMM')
>>> steps = optimize("ij,jk,kl->il", ((2, 3), (3, 4), (4, 5)), optimize="dp")
>>> len(steps)
2
"""

from __future__ import annotations

import bisect
import functools
import heapq
import itertools
import operator
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .blas import can_blas
from .helpers import compute_size_by_dict, find_contraction, flop_count
from .parser import find_output_shape, parse_einsum_input

if TYPE_CHECKING:                    # 仅类型检查期需要；3.8 运行时不能求值 PEP 585/604
    Step = tuple[tuple[int, ...], frozenset, str, tuple[str, ...] | None, str | bool]

#: 表示"无内存上限"的 memory_limit 取值集合；搜索内部用成员判断跳过限制。
_UNLIMITED_MEM = {-1, None, float("inf")}


class PathOptimizer:
    """路径优化器的抽象基类（有状态优化器的参数绑定校验在这里）。

    子类需要实现
    ------------
    ``__call__(inputs, output, size_dict, memory_limit=None) -> list[tuple[int, ...]]``，
    返回线性路径（每步是当前存活操作数位置元组）。有状态子类应在
    ``__call__`` 开头调用 :meth:`_check_args_against_first_call`，防止同一
    实例被拿去规划不同方程。
    """

    def _check_args_against_first_call(self, inputs, output, size_dict) -> None:
        """校验同一实例的后续调用与首次调用描述的是同一收缩问题。

        参数
        ----
        inputs:
            输入索引集合序列。
        output:
            输出索引集合。
        size_dict:
            标签 -> 轴长映射。

        行为
        ----
        首次调用把 ``(inputs, output, size_dict)`` 存到实例属性
        ``_first_call_args``；之后任何一次若三元组与记录不等（含列表内容
        变化），抛 ``ValueError`` 提示新建实例。
        """
        args = (inputs, output, size_dict)
        if not hasattr(self, "_first_call_args"):
            self._first_call_args = args
        elif args != self._first_call_args:
            raise ValueError(
                "The arguments specifying the contraction that this path optimizer "
                "instance was called with have changed - try creating a new instance."
            )

    def __call__(self, inputs, output, size_dict, memory_limit=None):
        """子类必须实现的路径求解接口；基类抛 ``NotImplementedError``。"""
        raise NotImplementedError


def ssa_to_linear(ssa_path):
    """把静态单赋值（SSA）路径转换为复用位置编号的线性路径。

    参数
    ----
    ssa_path:
        每步元素为 SSA 张量 id 的序列（如 ``[(0, 1), (2, 3)]``）；所有 id
        从 0 到 ``n-1`` 表示初始输入，之后每步产生的新 id 递增。

    返回
    ----
    list[tuple[int, ...]]:
        每步元素为**当前存活列表位置**的路径；``saved_indices`` 语义：
        SSA 张量一旦被消耗即从存活位置表移除，新结果追加到末尾。

    算法
    ----
    初始 ``ids = [0, 1, ..., n-1]``（索引即当前线性位置，值是对应 SSA id）。
    对每步：把 SSA id 用 ``bisect.bisect_left(ids, s)`` 定位到当前列表位置
    （保持 ids 升序，故二分有效）；降序弹出这些位置（防止左移）；追加新
    SSA id（递增）；记录该步位置元组。最终把每步转成 tuple。

    备注
    ----
    输入必须满足 SSA 语义（新 id 只增不减且不与存活 id 冲突）；函数不做校验，
    非法路径会在 ``bisect``/``pop`` 处抛错或产生错结果。
    """
    n = sum(map(len, ssa_path)) - len(ssa_path) + 1
    ids = list(range(n))
    path = []
    ssa = n
    for scon in ssa_path:
        # ids 保持升序，位置 = 该 SSA id 在存活列表里的下标。
        con = sorted([bisect.bisect_left(ids, s) for s in scon])
        for j in reversed(con):
            ids.pop(j)
        ids.append(ssa)
        path.append(con)
        ssa += 1
    return [tuple(x) for x in path]


def linear_to_ssa(path):
    """把复用位置编号的线性路径转换为 SSA 路径（:func:`ssa_to_linear` 的逆）。

    参数
    ----
    path:
        每步为当前存活列表位置序列的线性路径；首步位置应落在初始输入数
        ``n`` 内（``n = Σlen(step) - len(path) + 1``）。

    返回
    ----
    list[tuple[int, ...]]:
        每步为 SSA 张量 id 的路径；新结果 id 从 ``n`` 起递增。

    备注
    ----
    实现先按当前线性位置表 ``linear_to_ssa`` 翻译该步 id，再降序删除被消耗
    位置并追加新 id。与 ``ssa_to_linear`` 互逆（对合法路径）。
    """
    num_inputs = sum(map(len, path)) - len(path) + 1
    linear_to_ssa = list(range(num_inputs))
    new_ids = itertools.count(num_inputs)
    ssa_path = []
    for ids in path:
        ssa_path.append(tuple(linear_to_ssa[id_] for id_ in ids))
        for id_ in sorted(ids, reverse=True):
            del linear_to_ssa[id_]
        linear_to_ssa.append(next(new_ids))
    return ssa_path


def calc_k12_flops(inputs, output, remaining, i, j, size_dict):
    """计算在当前存活集合下合并张量 ``i``、``j`` 的中间体索引与 FLOP 代价。

    参数
    ----
    inputs:
        当前存活张量的索引集合序列（元素为 ``frozenset``）。
    output:
        整体输出索引集合（``frozenset``）。
    remaining:
        当前存活张量位置集合（size ≥2；``i``、``j`` 属于其中）。
    i, j:
        待合并的两个位置下标（不同）。
    size_dict:
        标签 -> 轴长映射。

    返回
    ----
    tuple[frozenset, int]:
        ``(k12, cost)``：

        * ``k12``：合并后中间体保留的索引 = ``(inputs[i] ∪ inputs[j])`` 中
          仍出现在输出或其余任一存活张量里的标签（其余标签本步被求和掉）；
        * ``cost``：用 ``flop_count`` 估算的乘法次数（把两者视为二元收缩；
          内部求和标志为 ``(共享索引 - 保留索引)`` 是否非空）。

    备注
    ----
    同一对位置在同一 ``remaining`` 下的结果只取决于两个集合与其余集合，
    规划器用此函数配合 result_cache 做记忆化。
    """
    k1, k2 = inputs[i], inputs[j]
    either = k1 | k2
    shared = k1 & k2
    # 本步之后仍存活的输入（除 i,j 外的 remaining）都需要的索引必须保留。
    keep = frozenset.union(output, *map(inputs.__getitem__, remaining - {i, j}))

    k12 = either & keep
    # 有"共享但不在保留集合"的标签意味着本步存在内部求和。
    cost = flop_count(either, bool(shared - keep), 2, size_dict)

    return k12, cost


def _compute_oversize_flops(inputs, remaining, output, size_dict) -> int:
    """计算"把 ``remaining`` 全部张量一次 n 元收缩"的 FLOP 代价。

    用于 ``optimal``/``BranchBound`` 遇到某步中间体超过 ``memory_limit`` 时：
    不再按该两两中间体继续，而是评估退化为一次性融合全部剩余张量的代价。

    参数
    ----
    inputs:
        当前存活张量的索引集合序列。
    remaining:
        要一次融合的全部张量位置集合。
    output:
        整体输出索引集合。
    size_dict:
        标签 -> 轴长映射。

    返回
    ----
    int:
        单次 n 元收缩的 FLOP 估计（``flop_count`` 口径，内部求和标志为
        "并集里有不在输出中的标签"）。
    """
    idx_contraction = frozenset.union(*map(inputs.__getitem__, remaining))
    inner = idx_contraction - output
    num_terms = len(remaining)
    return flop_count(idx_contraction, bool(inner), num_terms, size_dict)


def optimal(inputs, output, size_dict, memory_limit=None):
    """穷举所有两两收缩顺序（深度优先 + FLOP 上界剪枝）求最优路径。

    参数
    ----
    inputs:
        各输入操作数的索引集合/字符串序列（内部转 ``frozenset``）。
    output:
        输出索引集合/字符串。
    size_dict:
        标签 -> 轴长映射。
    memory_limit:
        中间体元素数上限；``None``/``-1``/``inf`` 表示不限。

    返回
    ----
    list[tuple[int, ...]]:
        线性路径（当前存活位置下标元组）。

    算法细节
    --------
    * ``best_flops``/``best_ssa_path`` 是可变闭包字典（记录当前最优值）；
    * 对每层剩余集合的每个无序对 ``(i,j)``，用 ``(inputs[i], inputs[j])``
      缓存 ``calc_k12_flops`` 结果（result_cache）；用 ``k12`` 缓存尺寸；
    * 若 ``new_flops >= best`` 剪枝；若内存受限且 ``size12 > memory_limit``，
      改把 ``path + (tuple(remaining),)`` 作为一次全融合候选，更新最优后
      不再向下递归；
    * 递归到只剩 1 个张量时更新最优；初始状态为
      ``path=(), remaining=set(range(n)), flops=0``。

    约定/性能
    ---------
    * 复杂度随 ``n`` 指数增长（穷举 + 剪枝），仅适合小操作数（默认选择器
      对 ≤4 个操作数使用）；
    * 返回结果经 :func:`ssa_to_linear` 转成线性位置路径；
    * 结果确定性：遍历 ``itertools.combinations`` 与集合顺序固定，但内层
      ``remaining`` 是 set，候选顺序受 int 哈希顺序影响（整数哈希稳定）；
    * memory_limit 超限分支里 ``tuple(remaining)`` 直接取自 set，顺序由集合
      决定（执行层按此顺序做 n 元 einsum，语义不变）。
    """
    inputs_set = tuple(map(frozenset, inputs))
    output_set = frozenset(output)

    best_flops = {"flops": float("inf")}
    best_ssa_path = {"ssa_path": (tuple(range(len(inputs))),)}
    # 缓存键 (k1,k2) -> (k12, flops)；尺寸缓存 k -> size。
    size_cache: dict = {}
    result_cache: dict = {}

    def _optimal_iterate(path, remaining, inputs, flops):
        """穷举 DFS 核心：尝试 ``remaining`` 的两两合并直到只剩一个张量。

        参数
        ----
        path:
            当前 SSA 路径（每步两个 SSA id）。
        remaining:
            当前存活张量 id 集合（含新生成的 ``len(inputs)-1``）。
        inputs:
            已生成张量的索引集合元组（初始输入 + 中间体）。
        flops:
            走到当前状态累计的 FLOP 代价。
        """
        # 只剩一个张量：当前路径完成，记录；若比已知最优更优才进入到这里。
        if len(remaining) == 1:
            best_flops["flops"] = flops
            best_ssa_path["ssa_path"] = path
            return

        for i, j in itertools.combinations(remaining, 2):
            if i > j:
                i, j = j, i
            key = (inputs[i], inputs[j])
            try:
                k12, flops12 = result_cache[key]
            except KeyError:
                k12, flops12 = result_cache[key] = calc_k12_flops(inputs, output_set, remaining, i, j, size_dict)

            new_flops = flops + flops12
            if new_flops >= best_flops["flops"]:
                continue

            if memory_limit not in _UNLIMITED_MEM:
                try:
                    size12 = size_cache[k12]
                except KeyError:
                    size12 = size_cache[k12] = compute_size_by_dict(k12, size_dict)

                if size12 > memory_limit:
                    # 超内存：把剩余所有张量融合成一步的代价作为兜底候选。
                    new_flops = flops + _compute_oversize_flops(inputs, remaining, output_set, size_dict)
                    if new_flops < best_flops["flops"]:
                        best_flops["flops"] = new_flops
                        best_ssa_path["ssa_path"] = path + (tuple(remaining),)
                    continue

            # 递归：原 i,j 被移除，新中间体追加到 inputs 末尾（id=len(inputs)）。
            _optimal_iterate(
                path=path + ((i, j),),
                inputs=inputs + (k12,),
                remaining=remaining - {i, j} | {len(inputs)},
                flops=new_flops,
            )

    _optimal_iterate(path=(), inputs=inputs_set, remaining=set(range(len(inputs))), flops=0)

    return ssa_to_linear(best_ssa_path["ssa_path"])


def better_flops_first(flops, size, best_flops, best_size) -> bool:
    """比较 ``(flops, size)`` 字典序：先 FLOP 后中间体大小。"""
    return (flops, size) < (best_flops, best_size)


def better_size_first(flops, size, best_flops, best_size) -> bool:
    """比较 ``(size, flops)`` 字典序：先中间体大小后 FLOP。"""
    return (size, flops) < (best_size, best_flops)


#: ``minimize`` 取值 -> 候选比较函数；未知名在 :func:`get_better_fn` 抛 KeyError。
_BETTER_FNS = {"flops": better_flops_first, "size": better_size_first}


def get_better_fn(key: str):
    """按 ``minimize`` 键返回候选比较函数（``\\"flops\\"`` 或 ``\\"size\\"``）。

    异常
    ----
    KeyError:
        ``key`` 不在 ``_BETTER_FNS`` 中。
    """
    return _BETTER_FNS[key]


def cost_memory_removed(size12, size1, size2, k12, k1, k2):
    """启发式代价：本步合并造成的"内存变化量"（越小越优先）。

    返回 ``size12 - size1 - size2``：三者相加为负表示合并后总存活尺寸减少
    （负得越多越好）。后三个参数 ``k12``/``k1``/``k2`` 为统一接口保留但未用。
    """
    return size12 - size1 - size2


def cost_memory_removed_jitter(size12, size1, size2, k12, k1, k2):
    """带高斯扰动的内存变化代价（``N(1, 0.01)`` 乘子），用于打破平局。

    注意：使用模块级 ``random`` 全局状态，结果不确定；仅在显式选择
    ``cost_fn="memory-removed-jitter"`` 时生效。
    """
    return random.gauss(1.0, 0.01) * (size12 - size1 - size2)


_COST_FNS = {
    "memory-removed": cost_memory_removed,
    "memory-removed-jitter": cost_memory_removed_jitter,
}


class BranchBound(PathOptimizer):
    """深度优先分支定界路径搜索（每次只保留前 ``nbranch`` 个候选）。

    构造参数
    --------
    nbranch:
        每层最多展开的候选数；``None`` 表示不限制（全宽，即 ``branch_all``）。
        小于 1 抛 ``ValueError``。
    cutoff_flops_factor:
        相对历史同规模最优 FLOP 的截断因子（默认 4）；某候选 ``new_flops >
        factor * best_progress[len(inputs)]`` 时剪枝。
    minimize:
        ``"flops"``（默认，先比 FLOP）或 ``"size"``（先比中间体大小）。
    cost_fn:
        候选排序代价函数或 ``_COST_FNS`` 中的名字（缺省
        ``"memory-removed"``）。

    实例属性
    --------
    ``best``：``{"flops", "largest_intermediate", "ssa_path"}`` 当前最优；
    ``best_progress``：``defaultdict`` 记录每个剩余张量数下已见过的最好 FLOP；
    ``path``（property）：当前最优的线性路径。

    备注
    ----
    * ``__call__`` 会调用 :meth:`_check_args_against_first_call` 绑定首次参数；
    * 每次调用会重置内部 ``best``? 注意构造时初始化 best/best_progress，
      ``__call__`` 内不再清空——同一实例只能用于同一方程；重复调用会在上次
      结果基础上继续搜索（保持与原实现一致）；
    * 默认优先考虑有共享索引的候选对（``k1.isdisjoint(k2)`` 跳过）；若一个都
      没有（例如纯外积网络），再第二轮允许 disjoint 候选。
    """

    def __init__(self, nbranch=None, cutoff_flops_factor=4, minimize="flops", cost_fn="memory-removed"):
        """初始化分支定界器（参数含义见类文档；``cost_fn`` 可传函数或注册名）。"""
        if (nbranch is not None) and nbranch < 1:
            raise ValueError(f"The number of branches must be at least one, `nbranch={nbranch}`.")

        self.nbranch = nbranch
        self.cutoff_flops_factor = cutoff_flops_factor
        self.minimize = minimize
        self.cost_fn = _COST_FNS.get(cost_fn, cost_fn)

        self.better = get_better_fn(minimize)
        self.best: dict = {"flops": float("inf"), "largest_intermediate": float("inf")}
        self.best_progress = defaultdict(lambda: float("inf"))

    @property
    def path(self):
        """当前找到的最优路径（线性位置形式）。

        异常
        ----
        KeyError:
            尚未通过 ``__call__`` 找到任何完整路径（``best`` 无 ``ssa_path``）。
        """
        return ssa_to_linear(self.best["ssa_path"])

    def __call__(self, inputs_, output_, size_dict, memory_limit=None):
        """运行分支定界搜索，返回最优线性路径。

        参数
        ----
        inputs_:
            输入索引集合序列。
        output_:
            输出索引集合。
        size_dict:
            标签 -> 轴长映射。
        memory_limit:
        中间体元素数上限（不受限值见 ``_UNLIMITED_MEM``）。

        返回
        ----
        list[tuple[int, ...]]:
            线性路径。

        备注
        ----
        内部 ``inputs`` 转成 ``tuple(frozenset(...))``，``output`` 转
        ``frozenset``；候选堆元素为
        ``(cost, flops12, new_flops, new_size, (i,j), k12)``，按 ``cost``
        （代价函数结果）出堆，因此不同 ``cost_fn``/``minimize`` 会影响搜索
        顺序与结果。
        """
        self._check_args_against_first_call(inputs_, output_, size_dict)

        inputs = tuple(map(frozenset, inputs_))
        output = frozenset(output_)

        output_size = compute_size_by_dict(output, size_dict)

        # 集合 -> 元素数缓存；结果对缓存。
        size_cache = {k: compute_size_by_dict(k, size_dict) for k in inputs}
        result_cache: dict = {}

        def _branch_iterate(path, inputs, remaining, flops, size):
            """分支定界 DFS 核心：展开当前状态并优先递归代价最小的候选。"""
            # 完成路径：记录（此时因剪枝条件必然优于或等于当前 best）。
            if len(remaining) == 1:
                self.best["largest_intermediate"] = size
                self.best["flops"] = flops
                self.best["ssa_path"] = path
                return

            def _assess_candidate(k1, k2, i, j):
                """评估候选对 ``(i,j)``：算中间索引/代价并做内存与剪枝检查。

                返回 ``(cost, flops12, new_flops, new_size, (i,j), k12)`` 供堆
                排序；被剪枝或超内存时返回 ``None``（超内存分支可能顺带更新
                全局最优的"剩余张量一次融合"候选）。
                """
                try:
                    k12, flops12 = result_cache[k1, k2]
                except KeyError:
                    k12, flops12 = result_cache[k1, k2] = calc_k12_flops(inputs, output, remaining, i, j, size_dict)

                try:
                    size12 = size_cache[k12]
                except KeyError:
                    size12 = size_cache[k12] = compute_size_by_dict(k12, size_dict)

                # Assess the all-terms fallback before pruning on a pairwise
                # intermediate that will never be formed.
                # 超内存时：直接评估"剩余张量一次融合"的兜底路径（该中间体不会
                # 真正按两两形成，因此要先于后续剪枝处理）。
                if (memory_limit not in _UNLIMITED_MEM) and (size12 > memory_limit):
                    new_flops = flops + _compute_oversize_flops(inputs, remaining, output_, size_dict)
                    new_size = max(size, output_size)
                    if self.better(new_flops, new_size, self.best["flops"], self.best["largest_intermediate"]):
                        self.best["flops"] = new_flops
                        self.best["largest_intermediate"] = new_size
                        self.best["ssa_path"] = path + (tuple(remaining),)
                    return None

                new_flops = flops + flops12
                new_size = max(size, size12)

                # 两个剪枝：不优于全局当前最优；或超过同规模历史最优的截断倍数。
                if not self.better(new_flops, new_size, self.best["flops"], self.best["largest_intermediate"]):
                    return None

                if new_flops < self.best_progress[len(inputs)]:
                    self.best_progress[len(inputs)] = new_flops
                elif new_flops > self.cutoff_flops_factor * self.best_progress[len(inputs)]:
                    return None

                size1, size2 = size_cache[inputs[i]], size_cache[inputs[j]]
                cost = self.cost_fn(size12, size1, size2, k12, k1, k2)

                return cost, flops12, new_flops, new_size, (i, j), k12

            candidates = []
            # 第一轮：只考虑有共享索引（非 disjoint）的候选对。
            for i, j in itertools.combinations(remaining, 2):
                if i > j:
                    i, j = j, i
                k1, k2 = inputs[i], inputs[j]

                if k1.isdisjoint(k2):
                    continue

                candidate = _assess_candidate(k1, k2, i, j)
                if candidate:
                    heapq.heappush(candidates, candidate)

            # 没有任何共享索引对时（纯外积网络），放宽允许 disjoint 合并。
            if not candidates:
                for i, j in itertools.combinations(remaining, 2):
                    if i > j:
                        i, j = j, i
                    k1, k2 = inputs[i], inputs[j]
                    candidate = _assess_candidate(k1, k2, i, j)
                    if candidate:
                        heapq.heappush(candidates, candidate)

            # 从代价最小开始最多展开 nbranch 个候选（深度优先递归）。
            bi = 0
            while (self.nbranch is None or bi < self.nbranch) and candidates:
                _, _, new_flops, new_size, (i, j), k12 = heapq.heappop(candidates)
                _branch_iterate(
                    path=path + ((i, j),),
                    inputs=inputs + (k12,),
                    remaining=(remaining - {i, j}) | {len(inputs)},
                    flops=new_flops,
                    size=new_size,
                )
                bi += 1

        _branch_iterate(path=(), inputs=inputs, remaining=set(range(len(inputs))), flops=0, size=0)

        return self.path


def branch(
    inputs,
    output,
    size_dict,
    memory_limit=None,
    nbranch=None,
    cutoff_flops_factor=4,
    minimize="flops",
    cost_fn="memory-removed",
):
    """分支定界路径搜索，每层最多展开 ``nbranch`` 个候选。

    参数
    ----
    inputs, output, size_dict, memory_limit:
        同 :class:`BranchBound`。
    nbranch:
        每层展开分支数；``None`` 为全宽。
    cutoff_flops_factor, minimize, cost_fn:
        透传给 :class:`BranchBound` 构造函数。

    返回
    ----
    list[tuple[int, ...]]:
        线性路径。

    备注
    ----
    每次调用新建一个 :class:`BranchBound` 实例，适合无状态使用；偏函数
    :data:`branch_all` / :data:`branch_2` / :data:`branch_1` 只是预绑定
    ``nbranch``。
    """
    optimizer = BranchBound(
        nbranch=nbranch, cutoff_flops_factor=cutoff_flops_factor, minimize=minimize, cost_fn=cost_fn
    )
    return optimizer(inputs, output, size_dict, memory_limit)


#: 分支定界变体：``branch_all`` 不限制展开宽度；``branch_2``/``branch_1`` 取 2/1。
#: 它们是 ``functools.partial``（可调用对象），不是独立函数实现。
branch_all = functools.partial(branch, nbranch=None)
branch_2 = functools.partial(branch, nbranch=2)
branch_1 = functools.partial(branch, nbranch=1)


def _get_candidate(output, sizes, remaining, footprints, dim_ref_counts, k1, k2, cost_fn):
    """构造 greedy 候选：合并 ``k1``、``k2`` 的中间索引、代价与确定性排序键。

    参数
    ----
    output:
        整体输出索引集合。
    sizes:
        标签 -> 轴长映射。
    remaining:
        ``{索引集合 frozenset: ssa_id}`` 当前存活映射。
    footprints:
        ``{索引集合 frozenset: 元素数}`` 缓存。
    dim_ref_counts:
        ``{2: dims 引用≥2 的集合, 3: dims 引用≥3 的集合}``（均已扣除 output）。
    k1, k2:
        待合并的两个索引集合。
    cost_fn:
        启发式代价函数（签名同 ``cost_memory_removed``）。

    返回
    ----
    tuple:
        ``((cost, id2, id1), k1, k2, k12)``；其中 ``(id2, id1)`` 按 id 降序
        排列并让 ``k1`` 对应较小 id，用于堆中打破平局时保证确定性。

    索引保留规则
    ------------
    ``k12 = (either & output) | (two & dim_ref_counts[3]) | (one & dim_ref_counts[2])``，
    其中 ``either=k1|k2``、``two=k1&k2``、``one=either-two``：

    * 在输出中的标签保留；
    * 两侧共有且全池还有≥3 个张量引用的标签保留（合并后仍会被别处使用）；
    * 只在单侧出现且全池≥2 个张量引用的标签保留；
    * 其余标签视为本步可求和掉。
    """
    either = k1 | k2
    two = k1 & k2
    one = either - two
    k12 = (either & output) | (two & dim_ref_counts[3]) | (one & dim_ref_counts[2])
    cost = cost_fn(
        compute_size_by_dict(k12, sizes),
        footprints[k1],
        footprints[k2],
        k12,
        k1,
        k2,
    )
    id1 = remaining[k1]
    id2 = remaining[k2]
    if id1 > id2:
        k1, id1, k2, id2 = k2, id2, k1, id1
    cost = cost, id2, id1
    return cost, k1, k2, k12


def _push_candidate(output, sizes, remaining, footprints, dim_ref_counts, k1, k2s, queue, push_all, cost_fn):
    """为固定 ``k1`` 与候选集合 ``k2s`` 生成候选并压入优先队列。

    参数
    ----
    k2s:
        可与 ``k1`` 合并的候选索引集合的可迭代对象。
    queue:
        最小堆列表（元素为 :func:`_get_candidate` 的返回元组）。
    push_all:
        为真时把所有候选都入堆（自定义 ``choose_fn`` 需要看到全量候选）；
        为假（默认 ``_simple_chooser`` 只需最小候选）时只压入 ``min(candidates)``。

    返回
    ----
    None:
        就地修改 ``queue``。
    """
    candidates = (_get_candidate(output, sizes, remaining, footprints, dim_ref_counts, k1, k2, cost_fn) for k2 in k2s)
    if push_all:
        for candidate in candidates:
            heapq.heappush(queue, candidate)
    else:
        heapq.heappush(queue, min(candidates))


def _update_ref_counts(dim_to_keys, dim_ref_counts, dims) -> None:
    """按当前 ``dim_to_keys`` 刷新 ``dims`` 的引用计数集合（2/3 档）。

    参数
    ----
    dim_to_keys:
        ``dim -> 引用它的索引集合集合``。
    dim_ref_counts:
        原地更新的 ``{2: set, 3: set}``：分别收集引用数 ≥2 / ≥3 的维度。
    dims:
        本次需要重算的维度集合（合并后受影响的两侧私有维度）。

    备注
    ----
    引用数 ≤1：从两档都移除；==2：加入档 2、移出档 3；≥3：两档都加入。
    ``output`` 中的维度不在 ``dim_to_keys`` 里（建表时已扣 output），因此
    不会出现在这里。
    """
    for dim in dims:
        count = len(dim_to_keys[dim])
        if count <= 1:
            dim_ref_counts[2].discard(dim)
            dim_ref_counts[3].discard(dim)
        elif count == 2:
            dim_ref_counts[2].add(dim)
            dim_ref_counts[3].discard(dim)
        else:
            dim_ref_counts[2].add(dim)
            dim_ref_counts[3].add(dim)


def _simple_chooser(queue, remaining):
    """默认贪心选择器：弹堆顶最小候选，跳过已失效（操作数已合并）的条目。

    参数
    ----
    queue:
        候选最小堆。
    remaining:
        ``{索引集合: ssa_id}`` 当前存活映射。

    返回
    ----
    tuple | None:
        仍有效的 ``(cost, k1, k2, k12)``；堆顶对应 ``k1`` 或 ``k2`` 已不在
        ``remaining`` 时返回 ``None``（调用方继续循环弹下一个）。
    """
    cost, k1, k2, k12 = heapq.heappop(queue)
    if k1 not in remaining or k2 not in remaining:
        return None
    return cost, k1, k2, k12


def ssa_greedy_optimize(inputs, output, sizes, choose_fn=None, cost_fn="memory-removed"):
    """贪心路径（SSA 形式）：先 Hadamard、再消维收缩、最后外积合并。

    参数
    ----
    inputs:
        各输入操作的索引集合/字符串序列（内部转 ``frozenset``）。
    output:
        输出索引集合/字符串。
    sizes:
        标签 -> 轴长映射。
    choose_fn:
        选择器 ``(queue, remaining) -> (cost,k1,k2,k12) | None``；``None`` 用
        :func:`_simple_chooser`（只压最小候选，省内存）；自定义选择器时
        ``push_all=True``（全部候选入堆供其挑选）。
    cost_fn:
        代价函数或 ``_COST_FNS`` 名字（缺省 ``"memory-removed"``）。

    返回
    ----
    list[tuple[int, ...]]:
        **SSA 路径**（每步为 SSA 张量 id 对）；调用方用 :func:`ssa_to_linear`
        转线性位置路径。

    关键步骤与不变量
    ----------------
    1. 单个输入直接返回 ``[(0,)]``（一元步骤）；
    2. 输出集合额外并入"所有输入共有的索引"（``frozenset.intersection(*fs_inputs)``），
       这些标签永不消去（批轴语义）；
    3. 相同索引集合的输入先登记为 Hadamard 合并步骤（``remaining`` 去重）；
    4. ``dim_to_keys``/``dim_ref_counts``/``footprints`` 维护维度引用与尺寸；
       初始按每个未在 output 中的维度把共享它的张量两两推入候选堆（按 ssa_id
       排序保证确定性）；
    5. 循环取候选，从池中移除 k1,k2，记录合并后的 SSA 步骤；若结果集合已在池
       中（说明之前出现过相同集合），补一步与旧结果的 Hadamard 合并；更新
       维度引用与 footprints；对与 k12 共享维度的其余集合推候选；
    6. 队列耗尽后，把剩余集合按 ``(尺寸, ssa_id)`` 升序做外积式两两合并（经
       优先队列），每步只保留输出集合的公共部分。

    备注
    ----
    * ``k2s`` 由集合推导再 ``list(...)`` 迭代，但候选堆带 ``(cost,id2,id1)``
      决定顺序，结果对输入顺序/哈希不敏感；
    * 本函数不检查 memory_limit（受限时 :func:`greedy` 改走 branch）。
    """
    if len(inputs) == 1:
        return [(0,)]

    cost_fn = _COST_FNS.get(cost_fn, cost_fn)

    # 默认选择器只需最小候选；自定义选择器需要看到全部候选才能工作。
    if choose_fn is None:
        choose_fn = _simple_chooser
        push_all = False
    else:
        push_all = True

    fs_inputs = [frozenset(x) for x in inputs]
    # 所有输入共有的标签（交集）强制保留在输出，避免被当作求和维消掉。
    output = frozenset(output) | frozenset.intersection(*fs_inputs)

    remaining: dict = {}
    ssa_ids = itertools.count(len(fs_inputs))
    ssa_path: list = []
    # 去重相同集合：若同一索引集合已存在，立即安排一步 Hadamard 合并并换新 id。
    for ssa_id, key in enumerate(fs_inputs):
        if key in remaining:
            ssa_path.append((remaining[key], ssa_id))
            remaining[key] = next(ssa_ids)
        else:
            remaining[key] = ssa_id

    # 每个非输出维度 -> 引用它的当前集合集合。
    dim_to_keys = defaultdict(set)
    for key in remaining:
        for dim in key - output:
            dim_to_keys[dim].add(key)

    # 引用计数档：>=2 与 >=3 的维度（排除 output 维度）。
    dim_ref_counts = {
        count: {dim for dim, keys in dim_to_keys.items() if len(keys) >= count} - output for count in [2, 3]
    }

    footprints = {key: compute_size_by_dict(key, sizes) for key in remaining}

    queue: list = []
    # 初始候选：每个维度上按 ssa_id 排序，k1 取当前元素、k2 取其后所有元素。
    for dim, dim_keys in dim_to_keys.items():
        dim_keys_list = sorted(dim_keys, key=remaining.__getitem__)
        for i, k1 in enumerate(dim_keys_list[:-1]):
            k2s_guess = dim_keys_list[1 + i :]
            _push_candidate(
                output, sizes, remaining, footprints, dim_ref_counts, k1, k2s_guess, queue, push_all, cost_fn
            )

    while queue:
        con = choose_fn(queue, remaining)
        if con is None:
            continue
        cost, k1, k2, k12 = con

        ssa_id1 = remaining.pop(k1)
        ssa_id2 = remaining.pop(k2)
        # 从各维度引用集合中移除被合并的两个旧集合（只处理非 output 维度）。
        for dim in k1 - output:
            dim_to_keys[dim].remove(k1)
        for dim in k2 - output:
            dim_to_keys[dim].remove(k2)
        ssa_path.append((ssa_id1, ssa_id2))
        if k12 in remaining:
            # 结果集合已存在：补一步与已有张量的 Hadamard 合并。
            ssa_path.append((remaining[k12], next(ssa_ids)))
        else:
            # 新集合首次出现：登记到其保留维度对应的集合表。
            for dim in k12 - output:
                dim_to_keys[dim].add(k12)
        remaining[k12] = next(ssa_ids)
        _update_ref_counts(dim_to_keys, dim_ref_counts, k1 | (k2 - output))
        footprints[k12] = compute_size_by_dict(k12, sizes)

        # 只为共享维度且仍存活的集合推新候选；丢弃 k12 自身。
        k1 = k12
        k2s = {k2 for dim in k1 for k2 in dim_to_keys[dim]}
        k2s.discard(k1)
        if k2s:
            _push_candidate(
                output, sizes, remaining, footprints, dim_ref_counts, k1, list(k2s), queue, push_all, cost_fn
            )

    # 收尾：剩余集合（无共享求和维）按 (大小, ssa_id) 优先队列两两合并（外积）。
    final_queue = [(compute_size_by_dict(key & output, sizes), ssa_id, key) for key, ssa_id in remaining.items()]
    heapq.heapify(final_queue)
    _, ssa_id1, k1 = heapq.heappop(final_queue)
    while final_queue:
        _, ssa_id2, k2 = heapq.heappop(final_queue)
        ssa_path.append((min(ssa_id1, ssa_id2), max(ssa_id1, ssa_id2)))
        k12 = (k1 | k2) & output
        cost = compute_size_by_dict(k12, sizes)
        ssa_id12 = next(ssa_ids)
        # 推入合并结果，同时取出堆中新的最小项作为下一轮 k1（保持堆规模递减）。
        _, ssa_id1, k1 = heapq.heappushpop(final_queue, (cost, ssa_id12, k12))

    return ssa_path


def greedy(inputs, output, size_dict, memory_limit=None, choose_fn=None, cost_fn="memory-removed"):
    """贪心路径搜索（无内存限制时用 ``ssa_greedy_optimize``）。

    参数
    ----
    inputs, output, size_dict:
        收缩问题描述。
    memory_limit:
        给出且非无限制值时，直接委托 ``branch(..., nbranch=1, cost_fn=cost_fn)``
        （忽略 ``choose_fn``）；否则走快速贪心。
    choose_fn:
        自定义候选选择器（仅无内存限制路径使用）。
    cost_fn:
        代价函数/名字。

    返回
    ----
    list[tuple[int, ...]]:
        线性路径（SSA 结果经 :func:`ssa_to_linear` 转换）。
    """
    if memory_limit not in _UNLIMITED_MEM:
        return branch(inputs, output, size_dict, memory_limit, nbranch=1, cost_fn=cost_fn)

    ssa_path = ssa_greedy_optimize(inputs, output, size_dict, cost_fn=cost_fn, choose_fn=choose_fn)
    return ssa_to_linear(ssa_path)


def _tree_to_sequence(tree):
    """把动态规划产出的嵌套收缩树展开成线性路径（DP 内部辅助）。

    参数
    ----
    tree:
        嵌套元组树：叶子为 int（已存在的操作数/中间体位置标记）或子元组节点；
        由 :func:`simple_tree_tuple` 把各子图收缩结果串成的树。

    返回
    ----
    list[tuple[int, ...]]:
        节点访问顺序对应的每步下标元组列表（元素为 int 元组）。

    算法（直观）
    -----------
    用栈 ``c`` 做迭代式后序遍历：每遇到一个节点元组 ``j``，遍历其中整数
    叶子（按数值排序），把它们映射为当前已记录轨迹 ``t`` 中"小于该叶子的
    元素个数"作为存活位置，并插入 ``t``；对每个非整数子节点记录占位下标
    ``len(t)+len(c)`` 并压栈等待展开。``s`` 保存各节点生成的元组。

    备注
    ----
    这是对原 ``opt_einsum`` 实现的忠实移植，索引映射依赖 ``t`` 的插入序与
    树的构造方式（由 :class:`DynamicProgramming` 内部产生），不适合独立
    当作通用路径工具调用；输入需为合法非空树。
    """
    if type(tree) == int:
        return []

    c: list = [tree]
    t: list = []
    s: list = []

    while len(c) > 0:
        j = c.pop(-1)
        s.insert(0, ())

        # 整数叶子：位置 = 已展开叶子中比它小的个数（模拟按序插入的存活位置）。
        for i in sorted([i for i in j if type(i) == int]):
            s[0] += (sum(1 for q in t if q < i),)
            t.insert(s[0][-1], i)

        # 子元组节点：先记下占位位置（当前叶子数 + 待处理栈长度），再入栈展开。
        for i_tup in [i_tup for i_tup in j if type(i_tup) != int]:
            s[0] += (len(t) + len(c),)
            c.append(i_tup)

    return s


def _find_disconnected_subgraphs(inputs, output):
    """按共享求和索引把输入张量划分为互不连通的子图。

    参数
    ----
    inputs:
        输入索引集合序列（元素为 ``frozenset``）。
    output:
        输出索引集合。

    返回
    ----
    list[frozenset[int]]:
        每个元素是一组输入位置下标（互不相交且并集为 ``range(len(inputs))``）。
        两个输入若共享至少一个"需要被求和掉"（出现在输入但不在输出）的标签，
        就连边；通过共享标签传递闭包分组。

    备注
    ----
    ``inputs`` 不能为空（空时会因 ``frozenset.union(*inputs)`` 缺参数抛错）；
    DP 在调用前已保证非空。子图求解可独立并行（当前实现顺序处理），最后
    通过外积/共享输出合并。
    """
    subgraphs = []
    unused_inputs = set(range(len(inputs)))

    # 全局需要求和的标签 = 所有输入标签并集 - 输出标签。
    i_sum = frozenset.union(*inputs) - output

    while len(unused_inputs) > 0:
        g = set()
        q = [unused_inputs.pop()]
        while len(q) > 0:
            j = q.pop()
            g.add(j)
            # 与 j 共享任何求和标签的未访问张量加入队列。
            i_tmp = i_sum & inputs[j]
            n = {k for k in unused_inputs if len(i_tmp & inputs[k]) > 0}
            q.extend(n)
            unused_inputs.difference_update(n)

        subgraphs.append(g)

    return [frozenset(x) for x in subgraphs]


def _bitmap_select(s, seq):
    """按位图 ``s`` 选出 ``seq`` 中对应位为 1 的元素（生成器）。

    位序：``bin(s)[:1:-1]`` 取二进制串从最低位到最高位（LSB 在前），与
    ``seq`` 从左到右配对；即 ``s`` 的第 ``i`` 位控制 ``seq[i]``。
    """
    return (x for x, b in zip(seq, bin(s)[:1:-1]) if b == "1")


def _dp_calc_legs(g, all_tensors, s, inputs, i1_cut_i2_wo_output, i1_union_i2):
    """计算子集 ``s`` 对应中间张量的有效外部索引集合。

    参数
    ----
    g:
        当前连通子图的位置位图（``g & (all_tensors ^ s)`` 取子图内未在 s 中
        的其它张量位）。
    all_tensors:
        当前子图所有张量位的掩码（实际代码取 ``g & ~s`` 即用 ``g & (all_tensors ^ s)``）。
    s:
        当前子集位图（``s1 | s2``）。
    inputs:
        各（已剥离单次索引的）张量索引集合列表。
    i1_cut_i2_wo_output:
        ``(i1 & i2) - output``：两侧共享的候选求和索引。
    i1_union_i2:
        两侧索引并集。

    返回
    ----
    frozenset:
        中间体保留的索引 = ``i1_union_i2 - i_contract``，其中
        ``i_contract = i1_cut_i2_wo_output - i_r``；``i_r`` 是同子图内剩余
        张量仍引用的索引并集（无剩余张量时为空）。即：共享求和索引只有不再
        被其它张量需要时才会真正消去。
    """
    r = g & (all_tensors ^ s)
    if r:
        i_r = frozenset.union(*_bitmap_select(r, inputs))
    else:
        i_r = frozenset()
    i_contract = i1_cut_i2_wo_output - i_r
    return i1_union_i2 - i_contract


def _dp_compare_flops(
    cost1, cost2, i1_union_i2, size_dict, cost_cap, s1, s2, xn, g, all_tensors, inputs,
    i1_cut_i2_wo_output, memory_limit, contract1, contract2,
):
    """DP 合并打分（``minimize="flops"``）：最小化 ``cost1+cost2+|i1∪i2|``。

    合并两个子集状态 ``(i1,cost1,contract1)``/``(i2,cost2,contract2)`` 为
    ``s=s1|s2``；若总代价 ≤ ``cost_cap``、比 ``xn[s]`` 已有更优且中间体大小
    不超 ``memory_limit``，就更新 ``xn[s]=(i, cost, (contract1, contract2))``。
    """
    cost = cost1 + cost2 + compute_size_by_dict(i1_union_i2, size_dict)
    if cost <= cost_cap:
        s = s1 | s2
        if s not in xn or cost < xn[s][1]:
            i = _dp_calc_legs(g, all_tensors, s, inputs, i1_cut_i2_wo_output, i1_union_i2)
            mem = compute_size_by_dict(i, size_dict)
            if memory_limit is None or mem <= memory_limit:
                xn[s] = (i, cost, (contract1, contract2))


def _dp_compare_size(
    cost1, cost2, i1_union_i2, size_dict, cost_cap, s1, s2, xn, g, all_tensors, inputs,
    i1_cut_i2_wo_output, memory_limit, contract1, contract2,
):
    """DP 合并打分（``minimize="size"``）：最小化 ``max(cost1, cost2, 中间体大小)``。

    代价检查在计算完 mem 后执行；更新条件与 ``_dp_compare_flops`` 相同。
    """
    s = s1 | s2
    i = _dp_calc_legs(g, all_tensors, s, inputs, i1_cut_i2_wo_output, i1_union_i2)
    mem = compute_size_by_dict(i, size_dict)
    cost = max(cost1, cost2, mem)
    if cost <= cost_cap:
        if s not in xn or cost < xn[s][1]:
            if memory_limit is None or mem <= memory_limit:
                xn[s] = (i, cost, (contract1, contract2))


def _dp_compare_write(
    cost1, cost2, i1_union_i2, size_dict, cost_cap, s1, s2, xn, g, all_tensors, inputs,
    i1_cut_i2_wo_output, memory_limit, contract1, contract2,
):
    """DP 合并打分（``minimize="write"``）：最小化 ``cost1+cost2+中间体大小``。

    写入代价模型（近似峰值写入量）；更新条件同上。
    """
    s = s1 | s2
    i = _dp_calc_legs(g, all_tensors, s, inputs, i1_cut_i2_wo_output, i1_union_i2)
    mem = compute_size_by_dict(i, size_dict)
    cost = cost1 + cost2 + mem
    if cost <= cost_cap:
        if s not in xn or cost < xn[s][1]:
            if memory_limit is None or mem <= memory_limit:
                xn[s] = (i, cost, (contract1, contract2))


#: combo/limit 打分中 FLOP 项与内存项的缺省倍率（``minimize="combo"`` 无后缀时）。
DEFAULT_COMBO_FACTOR = 64


def _dp_compare_combo(
    cost1, cost2, i1_union_i2, size_dict, cost_cap, s1, s2, xn, g, all_tensors, inputs,
    i1_cut_i2_wo_output, memory_limit, contract1, contract2, factor=DEFAULT_COMBO_FACTOR, combine=sum,
):
    """DP 合并打分（``minimize="combo"`` / ``"limit"``）：组合 FLOP 与内存项。

    代价 = ``cost1 + cost2 + combine((|i1∪i2|, factor * 中间体大小))``：
    ``combine=sum`` 对应 ``combo``（加权和），``combine=max`` 对应
    ``limit``（取 FLOP 与缩放后内存的较大者）。更新条件同上。
    """
    s = s1 | s2
    i = _dp_calc_legs(g, all_tensors, s, inputs, i1_cut_i2_wo_output, i1_union_i2)
    mem = compute_size_by_dict(i, size_dict)
    f = compute_size_by_dict(i1_union_i2, size_dict)
    cost = cost1 + cost2 + combine((f, factor * mem))
    if cost <= cost_cap:
        if s not in xn or cost < xn[s][1]:
            if memory_limit is None or mem <= memory_limit:
                xn[s] = (i, cost, (contract1, contract2))


#: ``minimize`` 字符串的解析正则：名字 + 可选连字符 + 可选数字因子（如
#: ``"combo-128"``）；只支持完整匹配。
minimize_finder = re.compile(r"(flops|size|write|combo|limit)-*(\d*)")


@functools.lru_cache(128)
def _parse_minimize(minimize):
    """解析 ``minimize`` 为 ``(打分函数, naive_cost 缩放系数)``。

    参数
    ----
    minimize:
        ``"flops"`` / ``"size"`` / ``"write"`` / ``"combo"`` / ``"limit"``；
        ``combo``/``limit`` 可带 ``-<数字>`` 因子（如 ``"combo-32"``）；也可
        直接传自定义可调用打分函数（签名与 ``_dp_compare_flops`` 同形）。

    返回
    ----
    tuple[callable, float]:
        ``(check_function, naive_scale)``；内置前三者的缩放系数为 1，``combo``/
        ``limit``/自定义函数为 ``inf``（不因 naive_cost 上限提前判无解）。

    异常
    -------
    ValueError:
        字符串不匹配正则（或虽匹配但不是 combo/limit，例如 ``"flops-2"``）。

    备注
    ----
    函数带 ``lru_cache(128)``，参数须可哈希（自定义 callable 也可哈希）。
    """
    if minimize == "flops":
        return _dp_compare_flops, 1
    elif minimize == "size":
        return _dp_compare_size, 1
    elif minimize == "write":
        return _dp_compare_write, 1
    elif callable(minimize):
        return minimize, float("inf")

    match = minimize_finder.fullmatch(minimize)
    if match is None:
        raise ValueError(f"Couldn't parse `minimize` value: {minimize}.")

    minimize, custom_factor = match.groups()
    factor = float(custom_factor) if custom_factor else DEFAULT_COMBO_FACTOR
    if minimize == "combo":
        return functools.partial(_dp_compare_combo, factor=factor, combine=sum), float("inf")
    elif minimize == "limit":
        return functools.partial(_dp_compare_combo, factor=factor, combine=max), float("inf")
    else:
        raise ValueError(f"Couldn't parse `minimize` value: {minimize}.")


def simple_tree_tuple(seq):
    """把序列按从左到右顺序折叠成左结合二叉树（嵌套元组）。

    例如 ``[a,b,c]`` → ``((a,b),c)``；空序列会由 ``functools.reduce`` 抛
    ``TypeError``（调用方保证非空）。
    """
    return functools.reduce(lambda x, y: (x, y), seq)


def _dp_parse_out_single_term_ops(inputs, all_inds, ind_counts):
    """DP 预处理：剥离"全局只出现一次"的索引（对应单指标求和项）。

    参数
    ----
    inputs:
        已规范化为整数符号 id 的 ``frozenset`` 序列（符号 id 即原标签在
        ``all_inds`` 中的下标）。
    all_inds:
        原始标签（角色/字符）的元组；其下标恰为规范化后的整数符号 id。
    ind_counts:
        ``Counter``：原始标签 -> 在全部输入与输出中的出现次数。

    返回
    ----
    tuple[list, list, list]:
        ``(inputs_parsed, inputs_done, inputs_contractions)``：

        * ``inputs_parsed``：每个输入去掉单次出现标签后的剩余索引集合（用于
          DP 主体）；
        * ``inputs_done``：若某输入全部标签都是全局单次出现且非空，它被整体
          记为直接项 ``(j,)`` 放入此列表（不参与 DP 搜索，最后并入树）；
        * ``inputs_contractions``：与 ``inputs_parsed`` 等长的叶子标记：若该输入
          的索引集合因剥离单次标签而变化，标成 ``(j,)``，否则保留整数 ``j``。

    备注
    ----
    单次出现标签只可能出现在一个输入中且不在输出中，等价于该输入可直接做
    归约/外积，无需在 DP 中与别的张量配对；这样能显著减小搜索状态。空输入
    集合（len(i)==0，如标量）不会放 inputs_done，而是进入 parsed（空集合）
    参与外积合并。
    """
    i_single = frozenset(i for i, c in enumerate(all_inds) if ind_counts[c] == 1)
    inputs_parsed: list = []
    inputs_done: list = []
    inputs_contractions: list = []
    for j, i in enumerate(inputs):
        i_reduced = i - i_single
        if (not i_reduced) and (len(i) > 0):
            # 全部索引都是单次出现：该张量可直接成为树上的一个完成项。
            inputs_done.append((j,))
        else:
            inputs_parsed.append(i_reduced)
            inputs_contractions.append((j,) if i_reduced != i else j)

    return inputs_parsed, inputs_done, inputs_contractions


class DynamicProgramming(PathOptimizer):
    """基于张量子集的动态规划路径优化器（不产生中间外积，除非 search_outer）。

    构造参数
    --------
    minimize:
        打分方式：``"flops"``（默认）、``"size"``、``"write"``、``"combo"``、
        ``"limit"``（可带后缀数字因子）或自定义可调用；见 :func:`_parse_minimize`。
    cost_cap:
        代价上限控制：

        * ``True``（默认）：初始上限 = 输出子图 ``subgraph_inds & output`` 的
          大小（若搜不到可执行解会按 ``cost_increment`` 逐轮放大，超过
          ``naive_cost`` 仍无解则抛 ``RuntimeError``）；
        * ``False``：不设上限（``inf``）；
        * 其它数值：直接作为初始上限。
    search_outer:
        为 ``True`` 时允许合并无共享求和索引的候选对（可做更宽的外积搜索）；
        为 ``False``（默认）时 ``_check_outer`` 要求 ``(i1&i2)-output`` 非空，
        即只合并有公共求和索引的子集。

    约定与边界
    ----------
    * 输入符号会先按首次出现顺序规范化成整数 id（与 ``all_inds`` 下标一致），
      并重建连续列表尺寸表；0 轴长在 ``naive_cost`` 中按 ``max(1,d)`` 保护；
    * 子图由 :func:`_find_disconnected_subgraphs` 按共享求和索引划分；
      ``search_outer=True`` 时把全部输入视为单个子图；
    * 每个子图独立 DP 后在最后按中间体大小升序排序合并（便宜的先做，且成对
      合并保留走 BLAS 的可能）；
    * ``__call__`` 会调用 :meth:`_check_args_against_first_call` 绑定首次参数；
    * 所有状态局部于一次调用（``x`` 列表按子集大小分桶，元素为
      ``{位图: (索引集合, 代价, 收缩树)}``）。
    """

    def __init__(self, minimize="flops", cost_cap=True, search_outer=False) -> None:
        """初始化 DP 优化器（参数与语义见类文档）。"""
        self.minimize = minimize
        self.search_outer = search_outer
        self.cost_cap = cost_cap

    def __call__(self, inputs_, output_, size_dict_, memory_limit_=None):
        """执行 DP 并返回线性路径（每步为存活位置下标元组）。"""
        _check_contraction, naive_scale = _parse_minimize(self.minimize)
        # search_outer=True 时允许任意合并；否则只允许有共享求和标签的合并。
        _check_outer = (lambda x: True) if self.search_outer else (lambda x: x)

        ind_counts = Counter(itertools.chain(*inputs_, output_))
        all_inds = tuple(ind_counts)

        symbol2int = {c: j for j, c in enumerate(all_inds)}
        inputs = [frozenset(symbol2int[c] for c in i) for i in inputs_]
        output = frozenset(symbol2int[c] for c in output_)
        size_dict_canonical = {symbol2int[c]: v for c, v in size_dict_.items() if c in symbol2int}
        size_dict = [size_dict_canonical[j] for j in range(len(size_dict_canonical))]
        # A zero sized axis may be reduced away or live in another subgraph, so it
        # must not drive the search bound for every subgraph.
        # 零轴长可能被消去或只属于别的子图：naive_cost 用 max(1,d) 保护作搜索上界。
        naive_cost = naive_scale * len(inputs) * functools.reduce(operator.mul, (max(1, d) for d in size_dict), 1)

        inputs, inputs_done, inputs_contractions = _dp_parse_out_single_term_ops(inputs, all_inds, ind_counts)

        # 全部输入都是"全局单次索引"项：无需子集 DP，直接按序外积成树。
        if not inputs:
            return _tree_to_sequence(simple_tree_tuple(inputs_done))

        subgraph_contractions = inputs_done
        subgraph_contractions_size = [1] * len(inputs_done)

        if self.search_outer:
            subgraphs = [frozenset(range(len(inputs)))]
        else:
            subgraphs = _find_disconnected_subgraphs(inputs, output)

        all_tensors = (1 << len(inputs)) - 1

        for g in subgraphs:
            # x[n]：大小为 n 的位图子集 -> (外部索引集合, 代价, 收缩树)；x[0] 不用。
            x: list = [None] * 2 + [{} for j in range(len(g) - 1)]
            # 每个单张量子集初始状态：代价 0，树叶子标记来自 inputs_contractions。
            x[1] = {1 << j: (inputs[j], 0, inputs_contractions[j]) for j in g}

            bitmap_g = functools.reduce(lambda x, y: x | y, (1 << j for j in g))

            subgraph_inds = frozenset.union(*_bitmap_select(bitmap_g, inputs))
            if self.cost_cap is True:
                cost_cap = compute_size_by_dict(subgraph_inds & output, size_dict)
            elif self.cost_cap is False:
                cost_cap = float("inf")
            else:
                cost_cap = self.cost_cap
            # 每轮放大因子：按子图最贵一维（至少 2）缩放；空索引子图用 2。
            if len(subgraph_inds) == 0:
                cost_increment = 2
            else:
                cost_increment = max(min(map(size_dict.__getitem__, subgraph_inds)), 2)

            # 直到大小为 len(g) 的全子集找到可行解（x[-1] 非空）为止。
            while len(x[-1]) == 0:
                for n in range(2, len(x[1]) + 1):
                    xn = x[n]

                    # 枚举 m + (n-m) 划分；只取 m<=n-m 避免重复；同一 m 时限制 s1<s2。
                    for m in range(1, n // 2 + 1):
                        for s1, (i1, cost1, contract1) in x[m].items():
                            for s2, (i2, cost2, contract2) in x[n - m].items():
                                if (not s1 & s2) and (m != n - m or s1 < s2):
                                    # 两侧共享且要被消去的索引（输出索引不算求和）。
                                    i1_cut_i2_wo_output = (i1 & i2) - output

                                    if _check_outer(i1_cut_i2_wo_output):
                                        i1_union_i2 = i1 | i2
                                        _check_contraction(
                                            cost1,
                                            cost2,
                                            i1_union_i2,
                                            size_dict,
                                            cost_cap,
                                            s1,
                                            s2,
                                            xn,
                                            bitmap_g,
                                            all_tensors,
                                            inputs,
                                            i1_cut_i2_wo_output,
                                            memory_limit_,
                                            contract1,
                                            contract2,
                                        )

                if (cost_cap > naive_cost) and (len(x[-1]) == 0):
                    raise RuntimeError("No contraction found for given `memory_limit`.")

                cost_cap = cost_increment * cost_cap

            i, cost, contraction = list(x[-1].values())[0]
            subgraph_contractions.append(contraction)
            subgraph_contractions_size.append(compute_size_by_dict(i, size_dict))

        # Ascending subgraph size keeps the cheap contractions first; outer
        # products stay pairwise so they can still use BLAS.
        # 按子图中间体大小升序排列：先做便宜的收缩；合并仍走 pairwise（可保持 BLAS）。
        subgraph_contractions = [
            subgraph_contractions[j]
            for j in sorted(
                range(len(subgraph_contractions_size)),
                key=subgraph_contractions_size.__getitem__,
            )
        ]

        tree = simple_tree_tuple(subgraph_contractions)
        return _tree_to_sequence(tree)


def dynamic_programming(inputs, output, size_dict, memory_limit=None, **kwargs):
    """动态规划路径搜索；``kwargs`` 透传给 :class:`DynamicProgramming`。

    参数
    ----
    inputs, output, size_dict, memory_limit:
        收缩问题描述。
    **kwargs:
        ``minimize`` / ``cost_cap`` / ``search_outer``。

    返回
    ----
    list[tuple[int, ...]]:
        线性路径。
    """
    optimizer = DynamicProgramming(**kwargs)
    return optimizer(inputs, output, size_dict, memory_limit)


#: ``auto`` 按"输入操作数个数"的选择表：1–4 optimal、5–6 branch_all、7–8
#: branch_2、9–14 branch_1；≥15（或 0）不在表里，:func:`auto` 末尾用
#: ``.get(..., greedy)`` 回退到 greedy。
_AUTO_CHOICES: dict = {}
for i in range(1, 5):
    _AUTO_CHOICES[i] = optimal
for i in range(5, 7):
    _AUTO_CHOICES[i] = branch_all
for i in range(7, 9):
    _AUTO_CHOICES[i] = branch_2
for i in range(9, 15):
    _AUTO_CHOICES[i] = branch_1


def auto(inputs, output, size_dict, memory_limit=None):
    """``optimize`` 的**缺省**选择器，不是可写的优化器名字。

    ``auto`` 已从 ``paths.PATH_OPTIONS`` 删除（``paths.get_path_fn("auto")`` 抛
    ``KeyError``）；这个函数留着只因为 ``optimize`` 的缺省值就是它：
    ``_api.contract``/``contract_path`` 把 ``True``/``None`` 归一成 ``"auto"``，
    再经 ``paths.is_builtin_path_name`` 走到本模块的规划分支。选路本身由 ``--tune``
    的实测结论负责，这里的按算子数查表只是"没有画像时的兜底"。

    Pick an optimizer from the number of input tensors (``greedy`` from 15 on).

    For small graphs the result is cross-checked against ``opt_einsum``'s dynamic
    programming path. Equal-cost paths are not equally fast in practice: on
    ``ij,jk,ik->i`` both orders cost 1.72e10 but one runs 1.75x slower, and the
    reference order is the one users benchmark against. ``opt_einsum`` is optional,
    so any failure here falls back to the built-in path.

    参数/返回
    ---------
    inputs, output, size_dict, memory_limit:
        收缩问题描述（同其他优化器）。
    返回列表:
        最优路径：先按表选内置优化器算出的路径；若 ``len(inputs)<=8`` 且
        ``opt_einsum`` 可用并通过执行性校验，则改用其 DP 路径。
    """
    path = _AUTO_CHOICES.get(len(inputs), greedy)(inputs, output, size_dict, memory_limit)
    reference = _reference_dp_path(inputs, output, size_dict, memory_limit)
    return reference if reference is not None else path


def _reference_dp_path(inputs, output, size_dict, memory_limit=None):
    """用可选的 ``opt_einsum`` 动态规划参考实现求路径并做可执行性校验。

    参数
    ----
    inputs, output, size_dict, memory_limit:
        收缩问题描述。

    返回
    ----
    list[tuple[int, int]] | None:
        参考 DP 路径（每步两个当前存活位置下标）；以下任一情况返回 ``None``
        （让 :func:`auto` 回退内置路径）：输入数 >8（DP 太贵）、
        ``opt_einsum`` 未安装/导入失败、参考调用抛异常、返回路径畸形或校验
        失败。

    校验规则
    --------
    每步必须恰有两个互异下标，且落在"当前可用操作数个数"范围内；每次合并
    使可用数减 1，最终必须恰好剩 1 个（即合法线性路径）。注意不能把路径
    当全排列校验：同一位置编号会在后续步骤中再次出现（取出两个、放回一个）。
    """
    if len(inputs) > 8:
        return None                      # dp 在 15 算子网络上代价太高，交给内置规划
    try:
        from opt_einsum.paths import dynamic_programming
    except Exception:                    # opt_einsum 未安装或被禁用
        return None
    try:
        path = dynamic_programming([set(term) for term in inputs], set(output),
                                   dict(size_dict), memory_limit)
    except Exception:
        return None
    path = [tuple(step) for step in path]
    # 可执行性检查：每步必须从"当前可用"的槽位里取两个不同下标。路径里同一个
    # 下标会在后续步骤中再次出现（取出两个、放回一个），所以不能按全排列校验。
    available = len(inputs)
    for step in path:
        if len(step) != 2 or len(set(step)) != 2:
            return None
        if any(index < 0 or index >= available for index in step):
            return None
        available -= 1
    if available != 1:
        return None
    return path


#: 优化器名字面（小写）-> 函数。注意：这里含缺省选择器 ``"auto"``（供
#: ``_get_path_fn`` 在缺省归一后解析），但 ``paths.PATH_OPTIONS`` 不对外暴露它；
#: 连字符旧写法（``branch-1`` 等）和 ``dynamic-programming`` 也不在此表中。
_PATH_FNS: dict = {
    # 拼写统一为**下划线**（用户裁定 2026-11-18）：连字符与
    # ``dynamic-programming`` 已删除，见 :mod:`pyqcd.einsum.paths`。
    # ``auto`` 留在这里只作**缺省值**（``True``/``None`` 的归一结果），不是可写名字。
    "auto": auto,
    "optimal": optimal,
    "branch_all": branch_all,
    "branch_2": branch_2,
    "branch_1": branch_1,
    "greedy": greedy,
    "dp": dynamic_programming,
}


def _get_path_fn(path_type: str):
    """按名字取内置路径搜索函数（大小写不敏感）。

    参数
    ----
    path_type:
        实现名字面（``auto``/``optimal``/``branch_all``/``branch_2``/
        ``branch_1``/``greedy``/``dp``）；不是用户配置层的合法名字面，用户
        配置需先经 ``_profile_cache``/``paths`` 层归一（该层不含 ``auto`` 与
        连字符拼写）。

    返回
    ----
    callable:
        对应的路径优化器函数/偏函数。

    异常
    -------
    KeyError:
        名字不在 ``_PATH_FNS`` 中；消息列出全部键。
    """
    path_type = path_type.lower()
    if path_type not in _PATH_FNS:
        raise KeyError(f"Path optimizer '{path_type}' not found, valid options are {set(_PATH_FNS.keys())}.")
    return _PATH_FNS[path_type]


def _choose_memory_arg(memory_limit, size_list):
    """把用户传入的 ``memory_limit`` 归一为整数或 ``None``。

    参数
    ----
    memory_limit:
        ``None`` / ``-1`` / 正整数 / ``"max_input"``（取 ``max(size_list)``）；
        字符串 ``"max_input"`` 之外的文本抛 ``ValueError``；``<1`` 且不为
        ``-1`` 抛 ``ValueError``。
    size_list:
        输入与（裁剪后的）输出项的元素数列表，供 ``"max_input"`` 取最大值。

    返回
    ----
    int | None:
        归一后的上限；``None`` 表示不限。
    """
    if memory_limit == "max_input":
        return max(size_list)

    if isinstance(memory_limit, str):
        raise ValueError("memory_limit must be None, int, or the string Literal['max_input'].")

    if memory_limit is None:
        return None

    if memory_limit < 1:
        if memory_limit == -1:
            return None
        raise ValueError("Memory limit must be larger than 0, or -1")

    return int(memory_limit)


def _parse_equation(eq: str, shapes: Sequence[Sequence[int]]):
    """解析方程与形状，得到输入项、输入形状、输出项与标签尺寸表。

    参数
    ----
    eq:
        einsum 方程字符串（可含隐式输出/省略号，由 ``parse_einsum_input`` 处理）。
    shapes:
        与输入操作数一一对应的形状序列；``shapes=True`` 模式下传给解析器
        以推断省略号宽度与广播。

    返回
    ----
    tuple:
        ``(input_list, input_shapes, output_subscript, size_dict)``：

        * ``input_list``：输入项字符串列表（逗号分隔，已展开省略号）；
        * ``input_shapes``：每项形状元组列表；
        * ``output_subscript``：输出项字符串；
        * ``size_dict``：标签 -> 轴长（按广播规则：先见 1 可被后续非 1 长度
          更新；两个非 1 长度不一致报错）。

    异常
    -------
    ValueError:
        某项的轴数与形状长度不符；同一标签在不同输入/位置上的非 1 尺寸
        不一致；或 ``parse_einsum_input`` 的解析错误。

    广播规则备注
    ------------
    首个非 1 长度确立尺寸后，后续长度 1 合法（保持原尺寸）；若先见 1，
    后面的长度 X 会把尺寸更新为 X；X1、X2 均非 1 且不等则报错。与 numpy
    einsum 对广播维的宽松处理一致。
    """
    input_subscripts, output_subscript, _ = parse_einsum_input((eq, *shapes), shapes=True)
    input_list = input_subscripts.split(",")
    input_shapes = [tuple(shape) for shape in shapes]

    size_dict: dict = {}
    for tnum, term in enumerate(input_list):
        shape = input_shapes[tnum]
        if len(shape) != len(term):
            raise ValueError(
                f"Einstein sum subscript '{input_list[tnum]}' does not contain the "
                f"correct number of indices for operand {tnum}."
            )
        for cnum, char in enumerate(term):
            dim = int(shape[cnum])
            if char in size_dict:
                if size_dict[char] == 1:
                    # 先见到 1 轴：后续更大的非 1 长度可把它提升为真实尺寸。
                    size_dict[char] = dim
                elif dim not in (1, size_dict[char]):
                    raise ValueError(
                        f"Size of label '{char}' for operand {tnum} ({size_dict[char]}) does not match previous "
                        f"terms ({dim})."
                    )
            else:
                size_dict[char] = dim

    return input_list, input_shapes, output_subscript, size_dict


def optimize(
    eq: str,
    shapes: Sequence[Sequence[int]],
    optimize="auto",
    memory_limit: int | None = None,
    use_blas: bool = True,
) -> list[Step]:
    """规划 ``eq`` 在给定 ``shapes`` 上的收缩步骤表。

    参数
    ----
    eq:
        完整 einsum 方程（字符串）。
    shapes:
        各输入操作数的形状序列（与方程输入项一一对应；可含隐式输出/省略号）。
    optimize:
        优化器选择：

        * ``True`` / ``None`` → 归一为 ``"auto"``；
        * ``False`` → 单步 n 元收缩（按原序）；
        * ``PathOptimizer`` 实例 → 调用该实例规划；
        * 字符串 → ``_get_path_fn`` 查内置算法名（``auto``/``greedy``/
          ``optimal``/``dp``/``branch_1``/``branch_2``/``branch_all``）；
        * 其它可迭代对象 → 视为显式线性路径 ``[(i,j), ...]``（每个元素转
          tuple，不做合法性/最优性校验）；
        * 补充：``num_ops <= 2`` 时（在显式路径分支之后）无论是字符串还是
          ``PathOptimizer`` 实例都直接短路为单步 ``range(num_ops)``，不调用
          搜索器。
    memory_limit:
        中间体元素数上限，经 :func:`_choose_memory_arg` 归一（``"max_input"``、
        ``None``/``-1``、正整数等）。
    use_blas:
        是否逐步骤调用 ``can_blas`` 生成 ``do_blas`` 标记；``False`` 时所有
        步标记 ``False``。

    返回
    ----
    list[Step]:
        每步 ``(inds, idx_removed, einsum_str, remaining, do_blas)``：

        * ``inds``：本步消耗的位置（降序元组）；
        * ``idx_removed``：本步消去的索引集合；
        * ``einsum_str``：等价 einsum 方程；
        * ``remaining``：本步之后存活项的项字符串元组（>20 项时为 ``None``）；
        * ``do_blas``：``False`` 或 BLAS 风味字符串。

    流程
    ----
    1. :func:`_parse_equation` 求输入项/形状/输出/尺寸；
    2. 计算输入+输出项尺寸列表，归一 memory_limit；
    3. 按 ``optimize`` 选路径（含 ``num_ops <= 2`` 直接单步的短路）；
    4. 逐步执行 ``find_contraction``、弹出被消耗项/形状、决定本步输出项
       （最后一步强制用方程输出；中间步按 ``tmp_inputs`` 出现顺序排序保留
       索引以减少转置）、算输出形状与 ``can_blas``、写 ``Step``，并把输出
       项/形状追加回池中供后续步骤使用；
    5. 返回步骤列表。

    约定与性能
    ----------
    * ``num_ops != len(shapes)`` 会在首步弹出时以 ``IndexError`` 或解析层
      ``ValueError`` 暴露；
    * 显式路径若步数与操作数不匹配，可能弹出错位或末尾池不唯一（本函数
      不校验显式路径）；
    * ``remaining`` 只在池项数 ≤20 时保留（元组长度上限开销控制）；
    * 本函数不修改传入的 ``shapes``（内部复制为 list）。
    """
    input_list, input_shapes, output_subscript, size_dict = _parse_equation(eq, shapes)
    input_sets = [frozenset(x) for x in input_list]
    output_set = frozenset(output_subscript)

    size_list = [compute_size_by_dict(term, size_dict) for term in input_list + [output_subscript]]
    memory_arg = _choose_memory_arg(memory_limit, size_list)

    if optimize is True or optimize is None:
        optimize = "auto"

    num_ops = len(input_list)
    # ---- 选择路径来源 ----
    if optimize is False:
        path: list = [tuple(range(num_ops))]
    elif not isinstance(optimize, (str, PathOptimizer)):
        # 调用方显式给出路径（list/iterable of position tuples）。
        path = [tuple(p) for p in optimize]
    elif num_ops <= 2:
        # 0/1/2 个操作数没有搜索空间：直接单步（n 元）。
        path = [tuple(range(num_ops))]
    elif isinstance(optimize, PathOptimizer):
        path = optimize(input_sets, output_set, size_dict, memory_arg)
    else:
        path = _get_path_fn(optimize)(input_sets, output_set, size_dict, memory_arg)

    contraction_list: list[Step] = []
    num_steps = len(path)
    for cnum, contract_inds in enumerate(path):
        # 规划器/执行器约定 inds 降序；同时用于弹出池项不左移。
        contract_inds = tuple(sorted(contract_inds, reverse=True))

        out_inds, input_sets, idx_removed, _idx_contract = find_contraction(
            contract_inds, input_sets, output_set
        )

        tmp_inputs = [input_list.pop(x) for x in contract_inds]
        tmp_shapes = [input_shapes.pop(x) for x in contract_inds]

        # BLAS 风味判定：给出形状以拒绝广播收缩维；use_blas=False 跳过。
        do_blas = can_blas(tmp_inputs, "".join(out_inds), idx_removed, tmp_shapes) if use_blas else False

        if (cnum - num_steps) == -1:
            # 最后一步：结果项必须与整体输出项逐字一致（轴序由最终目标决定）。
            idx_result = output_subscript
        else:
            # Input order of the tmp tensors minimizes the transpositions.
            # 中间步：按 tmp_inputs 中出现顺序排列保留索引，使本步输出轴序与
            # 自然张量积结果一致，减少后续转置。
            all_input_inds = "".join(tmp_inputs)
            idx_result = "".join(sorted(out_inds, key=all_input_inds.find))

        shp_result = find_output_shape(tmp_inputs, tmp_shapes, idx_result)

        # 结果项/形状并入池，供后续步骤索引与 remaining 快照使用。
        input_list.append(idx_result)
        input_shapes.append(shp_result)

        einsum_str = ",".join(tmp_inputs) + "->" + idx_result

        # remaining 只保留 20 项以内，避免大网络步骤表体积/展示开销失控。
        remaining = tuple(input_list) if len(input_list) <= 20 else None

        contraction_list.append((contract_inds, idx_removed, einsum_str, remaining, do_blas))

    return contraction_list
