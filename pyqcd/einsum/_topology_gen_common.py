"""拓扑步表生成器的共享层：语料枚举、路径求解与角色形状约定。

定位与职责
----------
``topology_steps_gen.py``（以及未来的表生成器）需要同一套上游输入：
1) 按固定顺序读取 8638 条语料方程；
2) 用统一形状源（:data:`ROLE_SHAPES`）给每个标签绑定轴长；
3) 在该形状上跑同一路径优化器（生成期固定 ``auto``），把路径映射成
   各后端需要的槽位/池位置表示。
本模块收拢这三段，两个后端只保留输出格式层（KUPL ``.inc`` 字节码步表、
CUDA ``.h`` 活表位置对）。

KUPL 与 CUDA 两张表的**输出格式**完全不同（``.inc`` 字节码步表 vs ``.h`` 活表
位置对），但它们吃同一份语料、用同一套路径求解。本模块收这两段；两个后端只剩
格式层，见 :mod:`pyqcd.einsum.topology_steps_gen`。

核心公开 API
------------
* :func:`equations` —— 按文件顺序返回语料方程列表（去重前）。
* :func:`parse` —— 把单条方程拆成 ``(输入项列表, 输出项字符串)``。
* :func:`role_name` / :func:`role_shape` / :func:`role_sizes` —— 角色名归一、
  规范形状查询与标签尺寸绑定。
* :func:`solve_path` —— 在绑定尺寸上规划路径，并返回每步的池位置/槽位/项。
* :func:`solve_pairs` —— CUDA 口径：各步两个存活表位置的无序（升序）对。
* 常量：:data:`MAX_KERNELS`（8638）、:data:`DEFAULT_SHAPE_SOURCE`（``"roles"``）、
  :data:`KUPL_OPTIMIZE` / :data:`CUDA_OPTIMIZE`（均 ``"auto"``）、
  :data:`ROLE_SHAPES`（四类角色规范形状）。

形状源**只有一个**：:data:`ROLE_SHAPES`（用户硬性约定，见下），默认
``shape_source="roles"``、由 :func:`role_sizes` 落地，**整个** 8638 条语料都走它。
两条历史口径 ``production``（生产异形轴）与 ``uniform``（等长探针）已 **删除**：
它们生成的表与 ``ROLE_SHAPES`` 口径不可互换，保留只会让"哪张表是哪个口径"变成
无法判断的历史包袱（两种口径生成的
表互不相同，逐字节不可互换；默认表的排序就是 ``ROLE_SHAPES`` 上的结果）。

优化器在**生成侧统一为** ``auto``（:data:`KUPL_OPTIMIZE` / :data:`CUDA_OPTIMIZE`，
用户裁定 2026-11-18）：``auto`` 与 ``greedy`` 不是一件事，实测 seq=646 上 greedy
4.08e8 MAC vs auto 1.08e8 MAC（26%），所以两张表都按 ``auto`` 定型。

**生成侧 ``auto`` / 用户侧 7 叶子：这是两条互不重叠的口径，不许混用。**

* 生成侧（本模块与 :mod:`pyqcd.einsum.topology_steps_gen`）写死 ``"auto"``——那是
  ``opt_einsum`` 风格的"按算子数选 optimal/branch/greedy"选择器，也是
  ``contract_path`` 的缺省值，步表要固化的是**最好**的序而不是最便宜求出的序。
* 用户侧 ``optimize`` 的可写取值仍是 **7 个叶子**
  （``greedy``/``optimal``/``dp``/``branch_1``/``branch_2``/``branch_all``/``none``，
  见 ``_profile_cache.OPTIMIZE_LEAVES``），**不含 ``auto``**：``auto`` 只作为
  ``True``/``None`` 的内部归一结果存在（``paths._IMPLICIT_DEFAULT_NAMES``），
  ``paths.get_path_fn("auto")`` 照旧抛 ``KeyError``，配置表里写 ``auto`` 仍是非法值。
  用户侧该写哪个叶子由 ``--tune`` 的实测结论决定，**不是** ``auto``。

形状源**只有一个**（``ROLE_SHAPES``），优化器与形状源是两件事：形状源决定各轴长度，
优化器决定在同一组长度上选哪条路径；两表都取自 ``ROLE_SHAPES`` 上的 ``auto``。

角色形状的**用户硬性约定**（:data:`ROLE_SHAPES`，默认且唯一形状源）::

    peram → [4,4,100,100]
    gamma → [4,4]            （``C*gamma_*`` 前缀同样按 gamma）
    VDV   → [100,100]
    VVV   → [100,100,100,100]

绑定规则见 :func:`role_sizes`：``gamma`` / ``VDV`` / ``VVV`` 的规范形状各轴同长，
故把指标段的**每个**标签钉到该长度（语料里它们的轴数是 2–3 / 2–3 / 3–4，硬卡规范
轴数会把附录形态判死）；``peram`` 四轴不等长，按**位置**绑定。角色名从
``_wick_tasklist`` 的 ``roles`` 取，同一 label 被钉成两个长度即报错。

生成器的两条**验收判据**（比"看着像对的"可靠得多，重生成后先跑这两条）：

1. **换了口径就必须换 ``sha256``**。只改默认值不算生效：早先 ``build_kupl`` 的缺省
   ``shape_source`` 仍是 ``production``、CUDA 的仍是 ``uniform``，于是"按 roles 重新
   生成"实际是原样重跑，产物 ``sha256`` 与旧表逐字节相同。判据是**新产物 ``sha256``
   与旧表必须不同**——相同即证明默认路径没换，此时不要交付。
2. **同一输入两次生成必须 ``sha256`` 相同**。若两次不同，先查 ``set``/``dict`` 迭代序
   与并发，而不是继续用产物。"去重步序数每次不同"就是这种不确定的表征，修的是生成器，
   不是表。

两套表**不可互译**：KUPL ``.inc`` 是"打包→cblas GEMM→解包"的字节码（指令逐条绑定
cblas 调用约定），CUDA ``.h`` 是 ``int8`` 活表位置对（只有顺序，由参数化执行器在
运行期展开 cuBLAS）。粒度不同，任何"从一张表推出另一张"的想法都不成立；能复用的
只有本模块的"语料枚举 + 路径求解"上游，格式层必须各写各的。

数据流与依赖
------------
生成器入口（开发期脚本，不在运行期热路径）导入本模块；:func:`equations` 惰性
导入测试包里的 ``_parse_equations`` 作为语料唯一解析实现（因此运行期
``import pyqcd.einsum`` 不会拉起测试包）；:func:`solve_path` 调用
``pyqcd.einsum.contract_path(..., shapes=True, optimize=optimize)`` 得到路径后，
把每步映射为槽位信息；下游 ``topology_steps_gen`` 再把槽位/池位置写成各后端格式。

约定与边界
----------
* 所有标签必须由 :func:`role_sizes` 绑定；:func:`solve_path` 的 ``sizes`` 为必填，
  缺任何标签会抛 ``AssertionError``（带方程与缺失标签名），**没有**静默退回等长
  形状的兜底分支（该分支已随 ``--shape-source uniform`` 删除）；
* 生成期 ``optimize`` 缺省为 ``"auto"``，但 ``solve_path`` 不做名字面校验，调用方
  传任意 ``contract_path`` 支持的优化器都会透传；
* :func:`solve_path` 只支持二元步骤；遇到一元规划（如 1 个操作数）会在
  ``len(inds) != 2`` 处抛 ``AssertionError("... unary planner step is unsupported")``；
* 规划器结果与"池镜像"不一致（说明路径与方程不同步）会以 ``AssertionError``
  中止；最终池不是 ``[out]`` 也抛 ``AssertionError``；
* :func:`role_sizes` 对不同角色共享同一标签时要求绑定的长度一致，否则
  ``ValueError``（不猜）；``peram`` 项轴数必须等于其规范形状维数（4），否则
  ``ValueError``；
* 本模块无缓存/无全局可变状态（语料每次调用重新枚举，生成期可接受）。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum._topology_gen_common import parse, role_name, role_sizes, ROLE_SHAPES
>>> parse("ij,jk->ik")
(['ij', 'jk'], 'ik')
>>> role_name("C * gamma_BH"), ROLE_SHAPES[role_name("gamma")]
('gamma', (4, 4))
>>> sizes = role_sizes(["ab", "ac"], ["gamma", "gamma"])
>>> sizes
{'a': 4, 'b': 4, 'c': 4}
>>> role_sizes(["abcd"], ["peram_u"])
{'a': 4, 'b': 4, 'c': 100, 'd': 100}
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from . import contract_path

#: 编译表覆盖的方程上限 = **整个语料**（基础表 2582 + 附录 6056）。
MAX_KERNELS = 8638

#: 默认（也是唯一）形状源：按 :data:`ROLE_SHAPES` 绑定每个 label 的长度。
DEFAULT_SHAPE_SOURCE = "roles"

#: KUPL 步表的路径优化器。``"auto"`` 与 ``_kernel_kupl.try_dedicated`` 同口径。
KUPL_OPTIMIZE = "auto"
#: CUDA 步表的路径优化器。与 KUPL 统一为 ``"auto"``（用户裁定 2026-11-18）；
#: 生成侧写死 ``auto``，用户侧 ``optimize`` 仍是 7 叶子、不含 ``auto``（见模块文档）。
CUDA_OPTIMIZE = "auto"

#: 角色 → 规范形状（用户硬性约定，默认配置）。见模块文档的适用边界。
ROLE_SHAPES: dict[str, tuple[int, ...]] = {
    "peram": (4, 4, 100, 100),
    "gamma": (4, 4),
    "VDV": (100, 100),
    "VVV": (100, 100, 100, 100),
}

#: 角色名前缀，顺序即匹配优先级（``peram``/``gamma`` 先于张量族）。
_ROLE_PREFIXES = ("peram", "gamma", "VDV", "VVV")


def equations(include_momentum: bool = True) -> list[str]:
    """按文件顺序返回语料方程（去重前）。

    参数
    ----
    include_momentum:
        是否包含带动量标签的附录形态方程（原样传给
        ``_parse_equations``；缺省 ``True`` 即全语料）。

    返回
    ----
    list[str]:
        语料方程字符串列表（顺序与源文件一致，可能含重复；由调用方去重/
        计数）。

    异常
    -------
    ImportError:
        运行环境中无 ``pyqcd.testing`` 测试包（语料解析器位于该包内）；
        生成器是开发期工具，这是允许的依赖方向。

    备注
    ----
    委托测试包的 ``_parse_equations``：那是本库语料解析的**唯一**实现，另写一份
    必然与 ``_wick_tasklist`` 和两张表漂移。惰性 import —— 生成器是开发期工具，
    正常 ``import pyqcd.einsum`` 不会把测试包拖进来。
    """
    from ..testing._topology_equations_contract import _parse_equations

    return _parse_equations(include_momentum=include_momentum)


def parse(equation: str) -> tuple[list[str], str]:
    """把单条方程拆成输入项列表与输出项字符串。

    参数
    ----
    equation:
        形如 ``"ij,jk->ik"`` 的完整方程；必须恰有一个 ``->``（本函数只按一次
        ``split`` 解包，缺少/多个 ``->`` 会抛 ``ValueError``）。

    返回
    ----
    tuple[list[str], str]:
        ``(左侧逗号分隔的项列表, 右侧输出项)``；项内字符保持原样（空白不会
        在此处清理，语料本身不含空白）。

    备注
    ----
    仅做最朴素的切分，不做合法性校验；重方程/带空格输入由调用方保证。
    """
    lhs, rhs = equation.split("->")
    return lhs.split(","), rhs


def solve_path(equation: str,
               # 必填、**不要**给它加缺省值：此处曾允许 sizes=None 并退回等长探针，
               # 结果是"忘记绑定 roles"变成看不见的行为（收缩序已经换了却没人报错）。
               sizes: Mapping[str, int],
               *,
               optimize: str = CUDA_OPTIMIZE,
               ) -> tuple[list[dict[str, Any]], list[str], str]:
    """在绑定好尺寸的方程上规划路径，返回每步的槽位信息、项列表与输出。

    参数
    ----
    equation:
        完整方程字符串（与 :func:`parse` 同格式）。
    sizes:
        标签 -> 轴长的完整映射（必填；通常来自 :func:`role_sizes`）。缺少任一
        标签会以 ``AssertionError`` 报错，不会退回等长探针形状。
    optimize:
        生成期优化器名，缺省 :data:`CUDA_OPTIMIZE`（``"auto"``）；原样传给
        ``contract_path``。

    返回
    ----
    tuple[list[dict[str, Any]], list[str], str]:
        ``(steps, terms, out)``：

        * ``terms``：方程输入项列表（顺序同方程）；
        * ``out``：输出项字符串；
        * ``steps``：每步记录字典，键为：

          - ``"pool"``：``(i, j)``，本步两个操作数在**当前池**中的位置
            （``contraction_list`` 的 ``inds`` 原值；池每步删旧项、末尾追加
            新项）；CUDA 表要的就是这个；
          - ``"a_src"``/``"b_src"``：KUPL 槽位口径——非负数是原始操作数下标，
            负数是中间槽 ``-1-slot``；
          - ``"dst"``：本步结果存放槽；非最后一步为从 0 递增的新中间槽号，
            最后一步固定 ``-1``（最终输出缓冲区）；
          - ``"left"``/``"right"``/``"out"``：该步等价 einsum 的三段项。

    异常
    -------
    AssertionError:
        ``sizes`` 缺标签（消息带方程与标签名）；某步规划器给出非二元步骤
        （unary planner step is unsupported）；池镜像项与规划器方程不一致；
        最终池不等于 ``[out]``。
    ValueError:
        方程解析/路径规划内部错误（由 ``contract_path`` 抛出）。

    流程细节
    --------
    1. 把每个 term 的每个字符按 ``sizes`` 换成轴长元组，调
       ``contract_path(equation, *shapes, shapes=True, optimize=optimize)``；
    2. 用两个与输入等长的并行列表 ``pool_terms``（项字符串）与 ``pool_slots``
       （槽位编号，初始为 ``0..n-1``）镜像当前存活操作数；
    3. 对每个规划步骤：校验 ``len(inds)==2``；取 ``einsum_str`` 的左右项与输出
       并校验池中对应项一致；读/删除旧槽位；分配新槽位（最后一步 ``-1``）；
       追加新项与新槽位（新槽位编码为 ``-1-dst``）；
    4. 校验终态池只剩输出项。

    备注
    ----
    ``optimize`` 只是**生成期**的取值，用户侧 ``optimize`` 的可写集合是 7 个
    叶子、不含 ``auto``（见模块文档）。
    """
    terms, out = parse(equation)
    try:
        shapes = [tuple(int(sizes[ch]) for ch in term) for term in terms]
    except KeyError as missing:
        raise AssertionError(
            f"{equation}: label {missing.args[0]!r} has no size; "
            f"the corpus roles must bind every label") from None
    # 规划器只看各轴相对长度；shapes=True 表示传入的是形状元组而非数组。
    _, info = contract_path(equation, *shapes, shapes=True, optimize=optimize)

    # 池镜像：pool_terms[i] 是当前第 i 个存活操作数的项，pool_slots[i] 是其槽位。
    pool_terms = list(terms)
    pool_slots = list(range(len(terms)))
    next_slot = 0
    steps: list[dict[str, Any]] = []
    total = len(info.contraction_list)
    for number, (inds, _removed, einsum_str, _remaining, _blas) in enumerate(
            info.contraction_list):
        left, _arrow, result = einsum_str.partition("->")
        tmp = left.split(",")
        if len(inds) != 2:
            raise AssertionError(f"{equation}: unary planner step is unsupported")
        # 规划器给出的项顺序必须与 inds 顺序下的池镜像一致（防不同步）。
        if [pool_terms[index] for index in inds] != tmp:
            raise AssertionError(f"{equation}: pool mirror disagrees with the planner step")
        a_slot, b_slot = pool_slots[inds[0]], pool_slots[inds[1]]
        # 降序删除旧池项（否则小下标先删会让大下标左移）。
        for index in sorted(inds, reverse=True):
            del pool_terms[index]
            del pool_slots[index]
        final = number == total - 1
        dst = -1 if final else next_slot
        if not final:
            next_slot += 1
        steps.append({"pool": (int(inds[0]), int(inds[1])),
                      "left": tmp[0], "right": tmp[1], "out": result,
                      "a_src": a_slot, "b_src": b_slot, "dst": dst})
        pool_terms.append(result)
        # 中间槽在 KUPL 的步表里编码成 -1-slot：非负数一律表示操作数下标。
        # 最后一步 dst=-1 时该表达式给出 0，但循环已结束、该槽位不会被消费。
        pool_slots.append(-1 - dst)
    if pool_terms != [out]:
        raise AssertionError(f"{equation}: the path does not end on the equation output")
    return steps, terms, out


def solve_pairs(equation: str,
                sizes: Mapping[str, int],
                *,
                optimize: str = CUDA_OPTIMIZE,
                ) -> tuple[tuple[int, int], ...]:
    """CUDA 表口径：返回每步两个存活表位置的无序对（升序）。

    参数
    ----
    equation:
        完整方程字符串。
    sizes:
        标签 -> 轴长映射（必填，``ROLE_SHAPES`` 口径；等长探针分支已删除）。
    optimize:
        生成期优化器（缺省 :data:`CUDA_OPTIMIZE`）。

    返回
    ----
    tuple[tuple[int, int], ...]:
        每步 ``(min(pool_i, pool_j), max(pool_i, pool_j))`` 的元组；与
        :func:`solve_path` 的 ``pool`` 同源，只是收成无序对——C++ 侧
        ``kQcdTopoOrderN[]`` 就是这种对，去重后按字典序聚合。

    异常
    -------
    AssertionError:
        :func:`solve_path` 的断言失败，或步数不等于 ``len(terms)-1``
        （路径未完整收缩所有输入）。
    """
    steps, terms, _out = solve_path(equation, sizes, optimize=optimize)
    if len(steps) != len(terms) - 1:
        raise AssertionError(f"{equation}: {len(steps)} steps for {len(terms)} operands")
    return tuple((min(step["pool"]), max(step["pool"])) for step in steps)


def role_name(role: str) -> str:
    """把角色字符串归一到四类规范前缀名。

    参数
    ----
    role:
        角色名/表达式，如 ``"peram_u"``、``"C * gamma_BH"``、``"VDV"``、
        ``"VVV_sink"``。

    返回
    ----
    str:
        去掉全部空白与 ``"C*"`` 前缀后，按 :data:`_ROLE_PREFIXES` 顺序匹配
        得到的 ``"peram"``/``"gamma"``/``"VDV"``/``"VVV"`` 之一。

    异常
    -------
    ValueError:
        不属于任何已知角色前缀（前缀区分大小写，仅接受上述四种）。

    备注
    ----
    ``role.replace(" ", "")`` 顺带允许 ``"C * gamma"`` 这类带空格的乘法前缀
    写法；剥离前缀后只返回规范名，不保留后缀。
    """
    text = role.replace(" ", "")
    if text.startswith("C*"):
        text = text[2:]
    for prefix in _ROLE_PREFIXES:
        if text.startswith(prefix):
            return prefix
    raise ValueError(
        f"unknown role {role!r}; expected one of {', '.join(_ROLE_PREFIXES)} "
        f"(optionally prefixed with 'C * ')")


def role_shape(role: str) -> tuple[int, ...]:
    """返回角色的规范形状（查 :data:`ROLE_SHAPES`）。

    参数
    ----
    role:
        角色字符串（先经 :func:`role_name` 归一）。

    返回
    ----
    tuple[int, ...]:
        ``peram=(4,4,100,100)``、``gamma=(4,4)``、``VDV=(100,100)``、
        ``VVV=(100,100,100,100)``。

    异常
    -------
    ValueError:
        未知角色（由 :func:`role_name` 抛出）。
    """
    return ROLE_SHAPES[role_name(role)]


def role_sizes(terms: Sequence[str], roles: Sequence[str]) -> dict[str, int]:
    """按 :data:`ROLE_SHAPES` 位置绑定每个 label 的长度（默认且唯一形状源）。

    绑定次序与 ``bench_specialized._label_sizes`` 同构——**先小张量、peram 补余**，
    这样语料里 peram 与 ``gamma`` / ``VDV`` / ``VVV`` 大面积的共享标签
    （``ac`` 同时属于 ``gamma_M`` 与 ``peram_u``）才有解：

    1. ``gamma`` / ``VDV`` / ``VVV`` 的规范形状**各轴同长**，因此它们把指标段的
       **每个**标签钉到那个长度，标签个数由语料决定——实测 ``gamma`` 2–3 个、
       ``VDV`` 2–3 个、``VVV`` 3–4 个。硬卡"``VDV`` 必须 2 个、``VVV`` 必须 4 个"
       会把 8638 条里的 7880 条直接判死（附录形态就是 3 轴顶点）。
    2. ``peram`` 四轴不等长，只有在**全语料**都是 4 轴（实测 50102/50102）时才可
       按位置绑定 ``[4,4,100,100]``；它只补**尚未**被钉住的标签，已钉住的必须同值。
    3. 同一 label 被钉成两个不同长度、或 ``peram`` 的轴数不是 4（语料形态变了）
       即报错——不猜。

    参数
    ----
    terms:
        各操作数的索引项字符串序列（与 ``roles`` 等长）。
    roles:
        与 ``terms`` 一一对应的角色名（允许 ``"peram_u"``/``"C * gamma_*"``
        形态；只有 ``role.startswith("peram")`` 判断按原始字符串，其余经
        :func:`role_shape` → :func:`role_name` 归一）。

    返回
    ----
    dict[str, int]:
        ``label -> 轴长`` 的完整映射（去重后），供
        ``contract_path(..., shapes=True)`` 定型收缩序：序只取决于各轴长
        **相对**大小，因此这张表就是步表排序的唯一依据。

    异常
    -------
    ValueError:
        ``len(terms) != len(roles)``；小张量角色的规范形状并非各轴等长；
        ``peram`` 项轴数与其规范维数不符；同一 label 被不同角色/位置绑定为
        不同长度；未知角色名。

    备注
    ----
    第 1 类角色（非 ``peram``）按"每个标签都取形状第 0 轴长度"绑定，这等价于
    其规范形状各轴同长的要求（若未来改成异形小张量会在此直接报错，而不是悄悄
    错绑）。第 2 类 ``peram`` 才按位置逐个标签绑定。
    """
    if len(terms) != len(roles):
        raise ValueError(f"{len(roles)} roles for {len(terms)} operands")
    sizes: dict[str, int] = {}

    def bind(label: str, extent: int, role: str) -> None:
        """把 ``label`` 绑定到 ``extent``；已在别的角色绑定为不同长度则抛 ``ValueError``。"""
        # setdefault 只在首次出现时设置；后续出现必须给同一长度（否则不猜）。
        known = sizes.setdefault(label, extent)
        if known != extent:
            raise ValueError(
                f"label {label!r} is {known} in one role but {extent} in {role}; "
                f"the roles disagree with ROLE_SHAPES")

    # 1. 小张量先钉：规范形状各轴同长，逐标签取其长度。
    for term, role in zip(terms, roles):
        if role.startswith("peram"):
            continue
        shape = role_shape(role)
        if len(set(shape)) != 1:
            raise ValueError(
                f"{role}: ROLE_SHAPES[{role_name(role)!r}] = {list(shape)} has axes "
                f"of differing extent, so labels cannot be bound per-axis")
        for label in term:
            bind(label, shape[0], role)

    # 2. peram 按位置：四轴不等长，不能被它覆盖小张量钉住的值（同值才合法）。
    for term, role in zip(terms, roles):
        if not role.startswith("peram"):
            continue
        shape = role_shape(role)
        if len(term) != len(shape):
            raise ValueError(
                f"{role}: operand {term!r} has {len(term)} axes but "
                f"ROLE_SHAPES[{role_name(role)!r}] is {len(shape)}-axis")
        for label, extent in zip(term, shape):
            bind(label, extent, role)
    return sizes
