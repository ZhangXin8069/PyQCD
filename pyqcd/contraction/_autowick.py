"""
自动 Wick 收缩引擎（任意多强子算符的蒸馏缩并枚举）
=====================================================

模块定位
--------
本模块是 ``pyqcd.contraction`` 的**收缩组合枚举**核心：输入 sink/source
（以及 3pt/4pt 可选的 current）算符 token 列表，输出所有满足味守恒的
夸克—反夸克完美匹配（Wick 缩并图），并为每张图计算：
* 费米子重排符号（``(-1)^{#inversions}``）与算符整体复系数；
* perambulator 条目（连接哪两个夸克位置、味组合、时间标签对）；
* VVV/VDV 顶点条目（按时间区间 3 夸克→VVV、2 夸克→VDV）；
* γ 矩阵插入条目（所在夸克位置、指标字母、时间标签）；
* 可执行 einsum 索引串与人类可读 components 名（``result_indx``/
  ``result_name``）。
另提供 ``identify_equivalent_diagrams`` 对多组 Wick 结果做等价图识别
与系数合并（利用 γ 的转置/交换符号和味置换生成等价变体）。

本模块只做组合/符号/字符串索引生成，不接触真实数据数组；实际张量
收缩由 ``_dynamic`` 的注册表与 ``cached_contract`` 执行。适配自
``lqcddb contraction/autowick.py``（不 import ``refer``）。

算符 token 约定与物理背景
-------------------------
* 算符以字符串列表表示，包含：
  - 夸克 token：六味 ``u,d,s,c,b,t`` 及其反粒子加后缀 ``^d``
    （如 ``u^d``）；反夸克 token 也可写作 ``q^d`` 表示带 dagger；
  - 通配符：``'q'``（六味夸克）、``'q^d'``（六味反夸克）、
    ``'l'``（轻味 u,d）、``'l^d'``（轻反夸克）；通配符在枚举前展开；
  - γ 插入名：任何含 ``'gamma'`` 子串且属于 ``GAMMA_PROPERTIES`` 的
    token（如 ``gamma_5``/``gamma_7``/``gamma_mu`` 等，见
    ``_baroperator.py``）；本模块只按位置/指标字母处理，不校验名字；
  - 强子分隔符 ``'|'``：成对包围一个强子；``_add_sep_sign`` 自动为
    未以 ``|`` 开头/结尾的列表补齐；
  - 数值/复数项：算符列表中的非字符串元素（int/float/complex）作为
    整体系数相乘（``overall_sign``），不参与位置计数。
* 味守恒：按基味（去掉 ``^d``）分组，要求每个味夸克数 == 反夸克数，
  否则该说明符先验不配对/被跳过（在通配符替换后逐说明符检查；
  不配对替换被跳过，可能得到空结果）。
* 费米子符号：对所有缩并对 ``(q_pos, aq_pos)``，收集每个缩并内两个
  位置并计算其位置序列逆序数奇偶；反交换一次符号翻转一次，故
  ``sign = (-1)^{inversions}``。再乘 ``overall_sign``（复系数）以及
  （等价图合并时）γ 转置/味交换符号。
* 时间标签：由 ``param['sep_pos']``（``|`` 的位置）按排序后的成对
  区间判断。约定 sink 段在前、current 段居中、source 段在后：
  ``sep_close < len_sink`` → ``'tsink'``；
  ``sep_open >= len_sink+len_curr`` → ``'tsrc'``；
  否则 ``'tcur{curr_count}'``（从 0 递增）。
  每个区间覆盖的位置写入 ``pos_to_time``，用于给每个夸克/γ 标时间。
* 指标字母池：``contraction_index`` 提供 26 组双字母（13 组小写
  ab,cd,ef,mn,op,gh,ij,kl,qr,st,uv,wx,yz 与 13 组大写对应），按
  quark_pos 顺序分配给每个夸克/反夸克。
  ``result_indx`` 由各 peram 双字母、γ 指标串、V 索引串用逗号连接，
  后接 ``->`` 与自由指标（``_keep_unique_letters`` 取仅出现一次的
  小写字母以及出现的大写字母）。该字符串交给下游 einsum 使用。

数据结构（``wick_contraction`` 返回 dict 的字段）
-------------------------------------------------
* ``operators``/``sink_operators``/``source_operators``/``curr_operators``：
  补齐 ``|`` 后的 token 列表（含通配符展开后的具体味）；
* ``quark_pos``：``[(position, quark_type, contraction_label), ...]``；
* ``sep_pos``：``|`` 的位置列表；
* ``gamma_pos``：``[(position, gamma_name, index_label, time_label), ...]``
  （其中 index_label 由 ``_Gindex`` 前缀 + 相邻夸克首字母拼接）；
* ``V``：``[(interval, V_name('VVV_k'/'VDV_k'), index_string,
  time_label), ...]``；
* ``peram``：``list[list[entry]]``，每个 diagram 的条目
  ``[q_pos, aq_pos, combined_type, combined_label, [t_q, t_aq]]``；
* ``result_sign``：每个 diagram 的符号/复系数 list；
* ``result_indx``：每个 diagram 的 ``["einsum_string"]`` list；
* ``result_name``：每个 diagram 的 components 名 list。

公开 API
--------
* ``wick_contraction(sink_operators, source_operators, curr_operators=None,
  Cpt='2pt', Pindex=None, Vindex=None, Gindex=None)``：主入口；
* ``identify_equivalent_diagrams(*dicts)``：跨字典等价类/系数合并。

内部辅助（保留同文件以对齐参考实现）
------------------------------------
``_count_inversions``、``_compute_fermion_sign``、
``_generate_valid_contractions``、``_creat_sink_source``（拼写沿用
参考）、``_keep_unique_letters``、``_add_sep_sign``、
``_find_connected_groups``、``_generate_all_swaps``、
``_freeze_equivalence_value``、``_equivalence_proof_signature``。

上下游与调用方
--------------
* 上游：仅标准库 ``collections``/``itertools``/``typing`` 与 ``numpy``；
  不依赖 ``_gamma`` 数值矩阵（γ 字符处理纯字符串）。
* 下游：``pyqcd.contraction._dynamic.run_wick_analysis`` 调用
  ``wick_contraction`` 并按 ``result_indx`` 建立计划；契约测试调用
  ``identify_equivalent_diagrams`` 验证等价图合并；``_wickplot`` 消费
  返回 dict 画图；``_donghx`` 是独立适配层不依赖本模块的主体。
* 数据流：算符字符串 → 组合枚举/sign/索引/名称（纯 Python 结构）→
  下游注册表解析实际数组并执行 einsum。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.contraction import wick_contraction
    w = wick_contraction(
        ["|", "u", "gamma_5", "d^d", "|"],
        ["|", "u^d", "gamma_5", "d", "|"],
        Cpt="2pt",
    )
    # w 为 dict：result_indx/result_sign/peram/V/gamma_pos 等
    # 若含通配符 'q' 等，则返回 list[dict]（每个味替换一个）

注意事项/边界
--------------
1. 本文件在顶部仅 import ``numpy``/``typing``/``collections``/``itertools``；
   在文件中段（等价图节前）还有 ``from collections import defaultdict``
   与 ``import itertools as _it`` 两条惰性/历史 import，位于函数定义
   之间，保持原位以不改变历史 AST 结构。
2. 通配符展开中，味平衡检查按展开后的具体味进行；不平衡的替换组
   直接跳过（不抛错），极端情况下可能返回 ``[]``；无通配符时返回
   ``all_params[0] if all_params else {}``（不平衡时可能返回 ``{}``）。
3. ``Cpt='2pt'`` 会强制清空 ``curr_operators``（忽略传入的流插入）；
   其他 Cpt 值不在此函数中校验（仅作为标签透传/影响时间标签判定）。
4. ``_keep_unique_letters`` 中若 ``result_lower`` 恰有 2 个自由小写
   指标，会按其在原字符串分段中的位置重排为保持顺序；否则直接
   ``result_lower + result_upper``。这影响 ``->`` 右侧顺序，下游
   einsum 依赖该约定。
5. ``identify_equivalent_diagrams`` 会调用 ``_baroperator.GAMMA_PROPERTIES``
   取每个 γ 的转置符号；要求输入 dict 具备全部必需字段且各
   per-diagram 列表长度一致，否则抛 ``ValueError``/``KeyError``/
   ``IndexError``（实现主动做完整性检查）。
6. 该模块不做费米子路径积分求和/连通性判断（断开图过滤由
   ``_dynamic.run_wick_analysis`` 的 ``ignore_dis`` 负责）。
"""

import numpy as np
from typing import List, Literal, Union
from collections import Counter
from itertools import product, permutations, combinations
import itertools

# ═══════════════════════════════════════════════════════════════════
# Fermion sign computation
# ═══════════════════════════════════════════════════════════════════

def _count_inversions(lst: list) -> int:
    """计算序列 ``lst`` 的逆序对数（Fibonacci 式两两比较）。

    对每个 ``i<j`` 若 ``lst[i] > lst[j]`` 计一个逆序；数值元素按
    Python 比较（用于夸克位置整数序列）。O(n²) 但 n 为算符夸克数
    （通常 4~8），开销可忽略。返回值奇偶决定费米子反交换符号。
    """
    inv = 0
    n = len(lst)
    for i in range(n):
        for j in range(i + 1, n):
            if lst[i] > lst[j]:
                inv += 1
    return inv


def _compute_fermion_sign(contraction_pairs: list) -> int:
    """由缩并对计算费米子符号 ``(-1)^{#inversions}``。

    把每个缩并对 ``(quark_position, antiquark_position)`` 的两个位置
    （先 q 后 aq）按对序号依次拼成一个位置序列；将该序列重排成
    配对形式所需的反交换次数即逆序数。符号为 ``+1``（偶数）或
    ``-1``（奇数）。

    Parameters
    ----------
    contraction_pairs : list of tuple
        每个元素为 ``(q_pos, aq_pos)``（也可是含前两项的序列）；
        位置应来自算符 token 的整数索引，互不相同。

    Returns
    -------
    int
        ``+1`` 或 ``-1``（Python int）。
    """
    indexed_positions = []
    for pair_idx, pair in enumerate(contraction_pairs):
        q_pos, aq_pos = pair[0], pair[1]
        indexed_positions.append((q_pos, pair_idx))
        indexed_positions.append((aq_pos, pair_idx))

    pair_indices = [x[0] for x in indexed_positions]
    return (-1) ** _count_inversions(pair_indices)


# ═══════════════════════════════════════════════════════════════════
# Valid contraction generation (flavor-conserving perfect matchings)
# ═══════════════════════════════════════════════════════════════════

def _generate_valid_contractions(quark_pos: list) -> tuple:
    """枚举所有味守恒的夸克—反夸克完美匹配（Wick 缩并图）。

    按基味（去掉 ``^d`` 后缀）分别把 ``quark_pos`` 分为夸克与反夸克
    列表；对每个味生成所有双射（对反夸克列表做 ``permutations`` 并
    与夸克顺序配对），再对各味的匹配做笛卡尔积得到全局图。每个图
    是 ``[(quark_info, antiquark_info), ...]`` 的列表，元素为
    ``(pos, qtype, label)`` 三元组。

    Parameters
    ----------
    quark_pos : list
        ``wick_contraction`` 中的 ``param['quark_pos']``：
        ``[(position, quark_type_with_dagger, contraction_label), ...]``。

    Returns
    -------
    tuple(list, int)
        ``(all_diagrams, num_diagrams)``：所有匹配图列表与图数。
        若没有任何夸克（所有味组均为空/未出现），返回 ``([[]], 1)``
        —— 一张“空缩并图”（例如纯数值算符/无夸克的退化情形），
        这不是错误。

    Raises
    ------
    ValueError
        某个味的夸克数与反夸克数不相等时抛出；注意本函数是在通配符
        替换后调用，但调用方在 ``wick_contraction`` 中已先按
        ``Counter`` 检查一次平衡（不平衡的替换组提前跳过）；直接调用
        本函数时需自行保证或捕获该错误。

    Notes
    -----
    * 味列表按 ``sorted`` 顺序处理，因此生成图的顺序确定（可用于
      缓存/回归逐位比较）。
    * 对每味 n 个夸克/反夸克产生 ``n!`` 种匹配；总数为各味 ``n_f!``
      之积（笛卡尔积长度）。
    """
    flavor_quarks = {}
    flavor_antiquarks = {}

    for pos, qtype, label in quark_pos:
        if '^d' in qtype:
            base_flavor = qtype.replace('^d', '')
            flavor_antiquarks.setdefault(base_flavor, []).append((pos, qtype, label))
        else:
            flavor_quarks.setdefault(qtype, []).append((pos, qtype, label))

    flavor_matchings = []
    for flavor in sorted(set(list(flavor_quarks.keys()) + list(flavor_antiquarks.keys()))):
        qs = flavor_quarks.get(flavor, [])
        aqs = flavor_antiquarks.get(flavor, [])

        if len(qs) != len(aqs):
            raise ValueError(
                f"Flavor '{flavor}' quark count({len(qs)}) "
                f"≠ anti-quark count({len(aqs)})")

        if not qs:
            # 该味只在一侧出现且数量为 0（另一方也为 0），跳过。
            continue

        matchings = []
        # 对反夸克列表做全部排列；匹配第 q_idx 个夸克与 perm[q_idx] 个反夸克。
        for perm in permutations(range(len(aqs))):
            matching = []
            for q_idx in range(len(qs)):
                aq_idx = perm[q_idx]
                matching.append((qs[q_idx], aqs[aq_idx]))
            matchings.append(matching)

        flavor_matchings.append(matchings)

    if not flavor_matchings:
        # 无夸克：退化返回一张空图，便于下游统一处理。
        return [[]], 1

    all_diagrams = []
    # 各味匹配笛卡尔积；每个图把各味匹配条目平铺（顺序按 sorted 味）。
    for combo in itertools.product(*flavor_matchings):
        diagram = []
        for flavor_matching in combo:
            diagram.extend(flavor_matching)
        all_diagrams.append(diagram)

    return all_diagrams, len(all_diagrams)


# ═══════════════════════════════════════════════════════════════════
# Helper: V structure naming
# ═══════════════════════════════════════════════════════════════════

def _creat_sink_source(param: dict, Vindex: list, time_labels: list) -> list:
    """由强子时间区间内的夸克数生成 VVV 与 VDV 顶点条目。

    每对 ``'|'`` 分隔符（按排序后的位置两两成对）定义一个时间区间；
    区间内若含 3 个夸克生成 ``VVV_{i}``（重子顶点），含 2 个夸克生成
    ``VDV_{i}``（介子顶点），其他数量不生成条目。函数名沿用参考拼写
    ``creat``（非 ``create``）。

    指标串由 ``Vindex[i_indx]`` 前缀加区间内夸克的**第二个字母**
    （contraction label 的第 2 个字符）拼成；VVV 按
    ``(has_carat, 原索引)`` 排序（先非 dagger 后 dagger，各自保持
    位置序）；VDV 使用 ``sorted_letters[::-1]``（反转字母顺序），
    这是参考实现约定以匹配下游 V 张量的指标顺序。

    Parameters
    ----------
    param : dict
        含 ``'quark_pos'`` 与 ``'sep_pos'`` 的 Wick 参数（已补 ``|``）。
    Vindex : list of str
        每个时间区间的 V 外部指标前缀字母（长度由调用方 ``_pad_or_gen``
        对齐 n_intervals）。
    time_labels : list of str
        每个区间的时间标签（``'tsink'/'tcurN'/'tsrc'``）。

    Returns
    -------
    list
        每个条目形如 ``[(low, high), V_name, index_string, time_label]``；
        ``V_name`` 为 ``'VVV_{i}'`` 或 ``'VDV_{i}'``；``index_string``
        为 ``Vindex[i] + 字母串``。区间内夸克数非 2/3 时跳过该区间
        （但 ``i_indx`` 仍按原区间索引计数）。
    """
    quark_pos = param['quark_pos']
    sep_pos = param['sep_pos']
    sorted_sep = sorted(sep_pos)
    # 每两个 | 组成一个强子区间 [sep[2k], sep[2k+1]]（按位置小→大）。
    pairs = [(sorted_sep[i], sorted_sep[i + 1]) for i in range(0, len(sorted_sep), 2)]
    intervals = [(min(p), max(p)) for p in pairs]

    result = []
    for i_indx, (low, high) in enumerate(intervals):
        candidates = []
        for idx, (pos, typ, label) in enumerate(quark_pos):
            if low <= pos <= high:
                second_letter = label[1]
                has_carat = '^d' in typ
                candidates.append((idx, second_letter, has_carat))
        # 排序键 (has_carat, idx)：非反夸克在前，再按出现位置；保证
        # VVV/VDV 指标字母顺序与参考实现一致。
        candidates.sort(key=lambda x: (x[2], x[0]))
        sorted_letters = [letter for _, letter, _ in candidates]

        if len(sorted_letters) == 3:
            # 重子顶点 VVV：三个指标按排序后顺序直接拼接。
            result.append([(low, high), f'VVV_{i_indx}',
                          Vindex[i_indx] + ''.join(sorted_letters),
                          time_labels[i_indx]])
        elif len(sorted_letters) == 2:
            # 介子顶点 VDV：字母顺序反转（参考脚本约定）。
            result.append([(low, high), f'VDV_{i_indx}',
                          Vindex[i_indx] + ''.join(sorted_letters[::-1]),
                          time_labels[i_indx]])
    return result


def _keep_unique_letters(s: str) -> str:
    """从收缩字符串提取自由（未缩并）指标，生成 ``->`` 右侧输出指标串。

    规则（与参考实现一致）：
    * 小写字母：统计去掉逗号后的出现次数，仅出现 **1 次** 的字母为
      自由自旋指标（出现多次的为缩并指标）；
    * 大写字母：自由动量/链接指标，按首次出现顺序保留每个大写字母
      一次（出现多次仍只保留一次，对应外部动量/指标）；
    * 若自由小写字母恰有 2 个：按它们在原字符串各逗号分段中的首次
      出现位置排序后放在前面（稳定顺序），再接大写字母；否则直接
      ``result_lower + result_upper``。

    Parameters
    ----------
    s : str
        收缩索引字符串（可含逗号分隔的多个因子；本函数不解析 ``->``）。

    Returns
    -------
    str
        输出自由指标串（仅含小写自由指标与大写指标，无逗号）。
    """
    counts_lower = Counter(ch for ch in s if ch.islower())
    counts_upper = Counter(ch for ch in s if ch.isupper())

    result_lower = []
    result_upper = []

    s_no_comma = s.replace(',', '')
    for ch in s_no_comma:
        if ch.islower():
            if counts_lower[ch] == 1:
                result_lower.append(ch)
        else:
            if counts_upper[ch] >= 1 and ch not in result_upper:
                result_upper.append(ch)

    if len(result_lower) == 2:
        # 两个自由小写指标：找它们首次出现在哪个逗号分段，按该分段
        # 顺序排列（来自参考脚本的隐式指标顺序约定）。
        _result = [None] * len(result_lower)
        segments = s.split(',')
        for i_indx, i in enumerate(result_lower):
            _result[
                [y_indx for x in segments for y_indx, y in enumerate(x) if y == i][0]
            ] = i
        _result = _result + result_upper
    else:
        _result = result_lower + result_upper

    return ''.join(_result)


def _add_sep_sign(operator: List[str]) -> List[str]:
    """确保算符 token 列表首尾均为 ``'|'`` 分隔符。

    只保留字符串元素（丢弃数值整体系数）；若非空且首元素不是 ``'|'``
    则前置一个，末元素不是 ``'|'`` 则后置一个。空列表原样返回空列表
    （不强行添加 ``['|','|']``）。返回新列表，不修改输入。
    """
    operator = [x for x in operator if isinstance(x, str)]
    if operator:
        if operator[0] != '|':
            operator = ['|'] + operator
        if operator[-1] != '|':
            operator = operator + ['|']
    return operator


# ═══════════════════════════════════════════════════════════════════
# Main Wick contraction function
# ═══════════════════════════════════════════════════════════════════

def wick_contraction(
    sink_operators: List[str],
    source_operators: List[str],
    curr_operators: List[str] = None,
    Cpt: Literal['bubble', '2pt', '3pt', '4pt'] = '2pt',
    Pindex: list = None, Vindex: list = None, Gindex: list = None,
) -> Union[dict, List[dict]]:
    """对以 ``'|'`` 分隔的 N 粒子算符自动枚举 Wick 收缩。

    给定 sink、source 与（可选）current 算符 token 列表，枚举所有满足
    味守恒的夸克—反夸克完美匹配，生成每个缩并图的费米子符号、peram
    条目、VVV/VDV 顶点、γ 插入、einsum 索引串与 components 名。支持
    通配符 ``'q'/'q^d'``（六味）与 ``'l'/'l^d'``（轻味 u,d）。

    Parameters
    ----------
    sink_operators : list of str/数字
        sink 算符 token 列表；可含味标签、通配符、γ 名、``'|'`` 分隔符
        与数值整体系数（int/float/complex，乘入 ``overall_sign``）。
        若首尾缺 ``'|'`` 会自动补齐（``_add_sep_sign``，仅保留字符串）。
    source_operators : list
        source 算符，格式同 sink。
    curr_operators : list or None, default None
        current 插入算符（3pt/4pt 用）；``None`` 视为空列表。
        ``Cpt='2pt'`` 时被强制清空（忽略传入）。同样自动补 ``|``。
    Cpt : {'bubble','2pt','3pt','4pt'}, default '2pt'
        关联函数类型标签。除 ``'2pt'`` 清空 current 外，本函数不校验
        其他取值；它影响时间区间标签分派（sink/current/source）。
    Pindex : list of str or None, default None
        每个时间区间 peram 外部指标前缀列表；None/空时生成空串列表
        （``_pad_or_gen``），不足时尾部补 ``''``，多余项被保留但下游
        只用前 n_intervals 个（注意 ``_pad_or_gen`` 实际是 ``lst +
        ['']*(n-len(lst))``，若 lst 比 n 长会保留更长列表）。
    Vindex : list of str or None, default None
        VVV/VDV 指标前缀，同样按区间数补空。
    Gindex : list of str or None, default None
        γ 插入指标前缀，按 ``gamma_pos`` 个数补空。

    Returns
    -------
    dict or list of dict
        * 若输入中**没有**通配符：返回单个 dict（若所有替换均不平衡
          则返回空 dict ``{}``）；
        * 若含通配符：返回 ``list[dict]``，每个味替换组合一个 dict
          （不平衡的替换组被跳过，因此列表可能为空）。

        dict 字段（详见模块文档）：
        ``operators``、``sink_operators``、``source_operators``、
        ``curr_operators``、``quark_pos``、``sep_pos``、``gamma_pos``、
        ``V``、``peram``、``result_sign``、``result_indx``、
        ``result_name``。其中 ``result_sign`` 是按 diagram 的标量列表
        （复系数×费米子符号）；``result_indx`` 与 ``result_name`` 是按
        diagram 的“单元素列表”列表，如
        ``result_indx[diag] = ['...->...']``（下游按 ``[diag][0]`` 取）。

    Raises
    ------
    ValueError
        内部 ``_generate_valid_contractions`` 若遇味不平衡会抛；正常流程
        已先过滤不平衡替换，故通常不触发。
    KeyError
        若 Quark 位置数量超过 ``contraction_index`` 池长度（26）会在
        分配标签时抛出（极端多夸克算符边界）。

    Notes
    -----
    * 流程：整体系数提取 → 补 ``|`` → 通配符展开 → 逐替换检查味平衡
      → 切片为 sink/current/source → 解析 quark/γ/sep 位置 → 分配双字母
      缩并标签 → 生成全部完美匹配 → 由 ``|`` 区间生成时间标签与
      ``pos_to_time`` → 补全 P/V/G 索引 → 解析 γ 指标字母（取插入
      位置 ±1 的夸克标签首字母按位置顺序拼接）→ 对每张图组装 peram
      条目/符号 → 生成 V 条目 → 生成 einsum 串与名字。
    * 2pt 时 current 被清空，因此时间标签只会有 sink/source。
    * γ 的指标字母取插入位置 ``cut[0]±1`` 命中的 quark_pos，按其标签
      首字母（``label[0]``）依 quark_pos 顺序拼接；若插入在边界/无相
      邻夸克则只取已有字母。
    * 每张图的 peram 条目 ``combined_label`` 为
      ``q_label[0]+aq_label[0]+q_label[1]+aq_label[1]``（两个缩并标签的
      首字母 + 两个标签的第二字母），其前两个字符即下游 registry 的
      查询键（``combined_type`` 的同构标签）。
    * ``result_sign = fermion_sign * overall_sign``，其中 overall_sign
      是 ``complex(np.prod(数值系数))``；纯整数/实数系数会以复数保存。
    * 不使用全局状态；同一输入重复调用产生确定顺序的相同结果：
      平衡检查中 ``for q in set(...)`` 仅用于判断，不产生输出顺序；
      味匹配生成按 ``sorted`` 味迭代，图顺序确定。
    * 该函数不判断图是否连通（断开图如 ``t_q == t_aq`` 由
      ``_dynamic.run_wick_analysis`` 的 ``ignore_dis`` 过滤）。
    """
    if curr_operators is None:
        curr_operators = []

    # ── Flavor lists and contraction index pool ──
    # 夸克 token 全集：六味及六味反夸克（后缀 ^d）。
    quark_list = (['u', 'd', 's', 'c', 'b', 't']
                  + [x + '^d' for x in ['u', 'd', 's', 'c', 'b', 't']])
    # 每个夸克/反夸克分配一组双字母指标（小写=spin，大写=momentum/link）。
    contraction_index = [
        'ab', 'cd', 'ef', 'mn', 'op', 'gh', 'ij', 'kl', 'qr', 'st', 'uv', 'wx', 'yz',
        'AB', 'CD', 'EF', 'MN', 'OP', 'GH', 'IJ', 'KL', 'QR', 'ST', 'UV', 'WX', 'YZ'
    ]

    # 2pt ignores current operators
    if Cpt == '2pt':
        curr_operators = []

    # ── Extract overall coefficient ──
    # 非字符串数值项视为整体系数，乘积保存为 complex。
    operators = sink_operators + curr_operators + source_operators
    overall_sign = complex(np.prod([
        x for x in operators if isinstance(x, (int, complex, float))]))

    # Add separators（补强子边界；同时会丢弃数值系数项）。
    sink_operators = _add_sep_sign(sink_operators)
    source_operators = _add_sep_sign(source_operators)
    curr_operators = _add_sep_sign(curr_operators)
    operators = sink_operators + curr_operators + source_operators

    operators_str = [x for x in operators if isinstance(x, str)]

    # ── Wildcard handling ──
    FLAVORS_ALL = ['u', 'd', 's', 'c', 'b', 't']
    FLAVORS_LIGHT = ['u', 'd']

    wildcard_positions = []
    for idx, op in enumerate(operators_str):
        if op in ('q', 'q^d', 'l', 'l^d'):
            wildcard_positions.append((idx, op))

    if not wildcard_positions:
        substitutions = [operators_str]
    else:
        # 为每个通配符位置生成允许的味选项，然后做笛卡尔积展开。
        choices = []
        for idx, wc in wildcard_positions:
            if wc == 'q':
                choices.append(FLAVORS_ALL)
            elif wc == 'q^d':
                choices.append([f + '^d' for f in FLAVORS_ALL])
            elif wc == 'l':
                choices.append(FLAVORS_LIGHT)
            elif wc == 'l^d':
                choices.append([f + '^d' for f in FLAVORS_LIGHT])

        substitution_list = []
        for combo in itertools.product(*choices):
            new_ops = list(operators_str)
            for (idx, _), val in zip(wildcard_positions, combo):
                new_ops[idx] = val
            substitution_list.append(new_ops)
        substitutions = substitution_list

    # ── Slice lengths ──
    # 补 | 后的字符串 token 长度，用于切分 sink/current/source 段。
    len_sink = len([x for x in sink_operators if isinstance(x, str)])
    len_curr = len([x for x in curr_operators if isinstance(x, str)])
    len_src = len([x for x in source_operators if isinstance(x, str)])

    all_params = []

    for ops_sub in substitutions:
        # Check quark-antiquark balance：每个基味严格成对。
        num = Counter([x for x in ops_sub if x in quark_list])
        balanced = True
        for q in set([x.replace('^d', '') for x in ops_sub if x in quark_list]):
            if num[q] != num[q + '^d']:
                balanced = False
                break
        if not balanced:
            continue

        param = {}
        param['operators'] = ops_sub
        param['sink_operators'] = ops_sub[:len_sink]
        param['curr_operators'] = ops_sub[len_sink:len_sink + len_curr]
        param['source_operators'] = ops_sub[len_sink + len_curr:]

        param['quark_pos'] = []
        param['sep_pos'] = []
        param['gamma_pos'] = []

        # Parse operators：记录夸克/γ/分隔符的 token 位置。
        for _pi, _p in enumerate(ops_sub):
            if _p in quark_list:
                param['quark_pos'].append((_pi, _p))
            elif 'gamma' in _p:
                param['gamma_pos'].append((_pi, _p))
            elif '|' == _p:
                param['sep_pos'].append(_pi)

        # Assign contraction labels：按位置顺序分配 ab, cd, ... 双字母标签。
        for i, qp in enumerate(param['quark_pos']):
            param['quark_pos'][i] = (*qp, contraction_index[i])

        # Generate all valid contractions（味守恒完美匹配的全部图）。
        all_diagrams, num_diag = _generate_valid_contractions(param['quark_pos'])

        param['peram'] = []
        param['result_sign'] = []

        # ── Time intervals and labels ──
        # | 成对区间（开分隔符+1 到 闭分隔符-1）为一个强子内部位置区间。
        sorted_sep = sorted(param['sep_pos'])
        intervals = []
        for i in range(0, len(sorted_sep), 2):
            if i + 1 < len(sorted_sep):
                intervals.append((sorted_sep[i] + 1, sorted_sep[i + 1] - 1))
        n_intervals = len(intervals)

        # 依序判定每个区间属于 sink / current(编号 tcurN) / source。
        time_labels = []
        curr_count = 0
        for j in range(0, len(sorted_sep), 2):
            if j + 1 >= len(sorted_sep):
                break
            sep_close = sorted_sep[j + 1]
            sep_open = sorted_sep[j]
            if sep_close < len_sink:
                time_labels.append('tsink')
            elif sep_open >= len_sink + len_curr:
                time_labels.append('tsrc')
            else:
                time_labels.append(f'tcur{curr_count}')
                curr_count += 1

        # 位置 → 时间标签映射（用于 quark 与 gamma 的时间归属）。
        pos_to_time = {}
        for idx, (start, end) in enumerate(intervals):
            label = time_labels[idx]
            for pos in range(start, end + 1):
                pos_to_time[pos] = label

        def _pad_or_gen(lst, n):
            """把可选前缀列表补齐到 n 项（None/空→n 个空串；过长则原样保留）。"""
            if lst is None or len(lst) == 0:
                return [''] * n
            else:
                return lst + [''] * (n - len(lst))

        _Pindex = _pad_or_gen(Pindex, n_intervals)
        _Vindex = _pad_or_gen(Vindex, n_intervals)
        _Gindex = _pad_or_gen(Gindex, len(param['gamma_pos']))

        # Gamma matrix handling：γ 插入连接其左右相邻位置的夸克指标字母。
        gamma_result = []
        for cut_indx, cut in enumerate(param['gamma_pos']):
            pos = [cut[0] - 1, cut[0] + 1]
            letters = []
            for _param in param['quark_pos']:
                if _param[0] in pos:
                    letters.append(_param[2][0])
            combined = _Gindex[cut_indx] + ''.join(letters)
            gamma_result.append((*cut, combined, pos_to_time.get(cut[0], '?')))
        param['gamma_pos'] = gamma_result

        # Build peram entries and compute signs（逐张图组装传播子条目/符号）。
        for diagram in all_diagrams:
            combo_entry = []
            for quark_info, antiquark_info in diagram:
                q_pos, q_type, q_label = quark_info
                aq_pos, aq_type, aq_label = antiquark_info
                # 味组合字符串（如 'ud^d'）与唯一标签组合（4 字符）。
                combined_type = q_type + aq_type
                combined_label = q_label[0] + aq_label[0] + q_label[1] + aq_label[1]
                t_q = pos_to_time.get(q_pos, '?')
                t_aq = pos_to_time.get(aq_pos, '?')
                combo_entry.append([q_pos, aq_pos, combined_type,
                                   combined_label, [t_q, t_aq]])
            param['peram'].append(combo_entry)
            # 费米子符号 × 整体系数。
            sign = _compute_fermion_sign(
                [(entry[0], entry[1]) for entry in combo_entry])
            param['result_sign'].append(sign * overall_sign)

        # VVV / VDV entries（按每个时间区间 3 夸克/2 夸克生成顶点）。
        param['V'] = _creat_sink_source(param=param, Vindex=_Vindex,
                                         time_labels=time_labels)

        # Generate index and name strings（einsum 串与 components 名）。
        param['result_indx'] = []
        param['result_name'] = []
        for diag_indx in range(num_diag):
            # 逗号连接：各 peram 双字母 + 各 γ 指标串 + 各 V 指标串。
            _result_indx = ','.join(
                [x[3] for x in param['peram'][diag_indx]]
                + [x[2] for x in param['gamma_pos']]
                + [x[2] for x in param['V']]
            )
            # 输出自由指标由 _keep_unique_letters 推导。
            param['result_indx'].append(
                [_result_indx + '->' + _keep_unique_letters(_result_indx)])

            # 人类可读名字：peram_<标签>、γ 名、VVV_k/VDV_k。
            _result_name = ', '.join(
                [f'peram_{x[2][0]}' for x in param['peram'][diag_indx]]
                + [x[1] for x in param['gamma_pos']]
                + [x[1] for x in param['V']]
            )
            param['result_name'].append([_result_name])

        all_params.append(param)

    if not wildcard_positions:
        # 无通配符：单结果；味不平衡被跳过时返回空 dict。
        return all_params[0] if all_params else {}
    else:
        # 有通配符：每个成功展开的味组合一个 dict。
        return all_params


# ═══════════════════════════════════════════════════════════════════
# Equivalent diagram identification
# ═══════════════════════════════════════════════════════════════════

from collections import defaultdict
import itertools as _it


def _find_connected_groups(four_dim_list):
    """用并查集（Union-Find）把共享变体的图分组为连通分量。

    输入 ``four_dim_list[i]`` 是第 i 张图的所有等价变体（每个变体可
    哈希/可冻结）；若两张图共享至少一个完全相同的变体键，则它们属于
    同一等价类。对每个连通分量返回**升序索引列表**，各分量按首个
    索引排序，保证输出顺序确定。

    Parameters
    ----------
    four_dim_list : list
        每项为一张图的变体列表（变体可为嵌套 list/dict/标量，由
        ``_freeze_equivalence_value`` 冻结）。

    Returns
    -------
    list[list[int]]
        连通分量列表；空输入返回 ``[]``。

    Notes
    -----
    * 实现为 JSON 序列化前的哈希分组：先为每个变体键收集所属 group
      索引，再对这些索引做 union；最后按根聚合、排序。
    * 复杂度接近线性（键哈希）；不修改输入。
    """
    n = len(four_dim_list)
    if n == 0:
        return []

    parent = list(range(n))

    def find(x):
        """并查集查找（路径压缩，迭代版）。"""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        """合并两个集合（把 y 的根挂到 x 的根下）。"""
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    # 键 → 拥有该变体的图索引列表。
    key_to_groups = defaultdict(list)
    for group_idx, group in enumerate(four_dim_list):
        for item in group:
            key = _freeze_equivalence_value(item)
            key_to_groups[key].append(group_idx)

    # 共享同一变体键的图合并（链式共享通过并查集传递）。
    for groups in key_to_groups.values():
        if len(groups) > 1:
            first = groups[0]
            for g in groups[1:]:
                union(first, g)

    components = defaultdict(list)
    for i in range(n):
        components[find(i)].append(i)

    result = [sorted(indices) for indices in components.values()]
    result.sort(key=lambda x: x[0])
    return result


def _generate_all_swaps(original, swap_pairs):
    """对给定 swap 对集合的所有子集（开/关）生成置换后的 peram 变体。

    每个 ``swap_pairs`` 元素 ``(a,b)`` 表示某个 γ 插入两侧的夸克位置；
    当该 swap “开启”时，变体把 peram 条目中所有等于 ``a`` 的整数替换
    为 ``b``，等于 ``b`` 的替换为 ``a``（对调两个相邻夸克的身份），
    非整数元素保持不变。返回顺序对应 ``product([False, True], repeat=n)``
    （二进制计数顺序），与 ``identify_equivalent_diagrams`` 中
    ``variant_signs`` 的生成顺序一一对应。

    Parameters
    ----------
    original : list[list]
        一张图的 peram 条目（嵌套列表，条目中前两项为整数位置）。
    swap_pairs : list[tuple[int,int]]
        可对调的夸克位置对列表（长度 n）。

    Returns
    -------
    list
        长度为 ``2**n`` 的变体列表，每个变体是与 ``original`` 同形状
        的新嵌套 list（不修改原数据）。
    """
    n = len(swap_pairs)
    results = []
    for enabled in _it.product([False, True], repeat=n):
        mapping = {}
        for (a, b), do_swap in zip(swap_pairs, enabled):
            if do_swap:
                mapping[a] = b
                mapping[b] = a
        # 只替换整数位置（bool 也是 int 子类；这里位置来自 token 索引，
        # 不会出现 bool）；非整数元数据（味类型/标签/时间标签）保持不变。
        transformed = [[
            mapping.get(x, x) if isinstance(x, (int, np.integer)) else x
            for x in sub
        ] for sub in original]
        results.append(transformed)
    return results


def _freeze_equivalence_value(value):
    """把嵌套的图元数据转换为可哈希、精确比较的签名元组。

    规则：dict → 按 ``str(key)`` 排序的 ``(key, frozen(value))`` 元组；
    list/tuple → 逐元素递归的元组；numpy 标量 → Python 标量
    （``.item()``）；其他（str/int/float/complex/bool）原样返回。
    该函数用于把变体作为 dict 键/比较签名，要求等价关系精确（不做浮点
    近似）。复杂元数据中的 dict 键若类型混杂用 ``str`` 排序保证稳定。
    """
    if isinstance(value, dict):
        return tuple(
            (key, _freeze_equivalence_value(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_equivalence_value(item) for item in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _equivalence_proof_signature(_dicts, diag_idx, peram_entry):
    """构造用于合并系数前的完整图身份签名（防止只按索引误合并）。

    校验输入 Wick 结果 dict 含全部必需字段（``operators``、
    ``sink_operators``、``source_operators``、``curr_operators``、
    ``quark_pos``、``sep_pos``、``gamma_pos``、``V``、``peram``、
    ``result_indx``、``result_name``、``result_sign``）且四类按图字段
    （``peram``/``result_indx``/``result_name``/``result_sign``）长度
    一致、``diag_idx`` 在范围内；随后把这些全局算符/位置/顶点/γ 信息
    与当前图的 result_indx/result_name 及（可能已 swap 的）peram
    条目一起冻结为 HMAC 式精确签名。

    Parameters
    ----------
    _dicts : dict
        一组 ``wick_contraction`` 结果。
    diag_idx : int
        图索引。
    peram_entry : list
        该图的 peram 条目（可能经过 ``_generate_all_swaps`` 改写位置）。

    Returns
    -------
    tuple
        冻结后的可哈希签名。

    Raises
    ------
    ValueError
        缺少必需字段或按图字段长度不一致时抛出。
    IndexError
        ``diag_idx`` 越界时抛出。

    Notes
    -----
    签名中刻意包含 ``operators`` 等全局信息，使不同组（不同字典）的
    图只有在完整算符/位置/γ/V 上下文及当前 peram 都等价时才合并；
    ``result_sign`` 不放入签名（仅用于后续系数比例计算）。
    """
    required = (
        'operators', 'sink_operators', 'source_operators', 'curr_operators',
        'quark_pos', 'sep_pos', 'gamma_pos', 'V', 'peram',
        'result_indx', 'result_name', 'result_sign',
    )
    missing = [name for name in required if name not in _dicts]
    if missing:
        raise ValueError(
            "diagram equivalence proof requires complete wick results; "
            f"missing fields: {missing}")
    lengths = {
        name: len(_dicts[name])
        for name in ('peram', 'result_indx', 'result_name', 'result_sign')
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(
            "diagram equivalence proof requires matching per-diagram fields: "
            f"{lengths}")
    if not 0 <= diag_idx < lengths['peram']:
        raise IndexError(f"diagram index {diag_idx} out of range")

    return _freeze_equivalence_value((
        _dicts['operators'],
        _dicts['sink_operators'],
        _dicts['source_operators'],
        _dicts['curr_operators'],
        _dicts['quark_pos'],
        _dicts['sep_pos'],
        _dicts['gamma_pos'],
        _dicts['V'],
        _dicts['result_indx'][diag_idx],
        _dicts['result_name'][diag_idx],
        peram_entry,
    ))


def identify_equivalent_diagrams(*dicts):
    """识别跨组 Wick 缩并图的等价类并合并系数。

    物理动机：γ 矩阵插入下的夸克味换位（把 γ 两侧相邻的夸克位置
    对调）配合 γ 转置符号，可使两张图对应同一张张量缩并但携带不同
    符号；应视为同一等价图并合并其系数。实现流程：

    1. 对每个输入 dict 提取若干 γ 插入的 swap 对
       ``[cut_pos-1, cut_pos+1]`` 以及每个 γ 的换位符号
       ``-GAMMA_PROPERTIES[gname]['T'][0]``；
    2. 把 peram 条目的 ``combined_type`` 中字符 ``'d'`` 替换为
       ``'u'``（归一化反夸克味标签以便比较）；
    3. 对每张图枚举全部 swap 子集（``_generate_all_swaps``），按
       ``x[0]``（第一个夸克位置）排序后构造完整身份签名，收集为
       ``data[diag]``；同时计算每个变体相对原图的符号
       ``variant_signs``（各开启 swap 的符号乘积）；
    4. 用 ``_find_connected_groups(data)`` 找共享变体签名的连通分量；
    5. 在每个分量内以首元素为基准做 BFS：由当前系数、当前图与邻居
       的 ``result_sign`` 之比、以及对应变体符号之比计算邻居系数：
       ``n_coeff = cur_coeff * (n_rs/cur_rs) * (n_vs/cur_vs)``；
       无法通过共享变体到达的成员退回其自身 ``result_sign``；
    6. 输出每个分量按图索引排序的 ``(dict_idx, diag_idx, total_sign)``
       列表；分量顺序由 ``_find_connected_groups`` 决定（升序首索引）。

    Parameters
    ----------
    *dicts : dict
        一个或多个 ``wick_contraction`` 结果字典（同一算符家族的不同
        味组合/不同组）。必须含完整字段（见 ``_equivalence_proof_signature``）。

    Returns
    -------
    list[list[tuple(int,int,complex)]]
        等价类列表；每个类为 ``[(dict_idx, diag_idx, coeff), ...]``，
        其中 coeff 为合并后系数（已包含符号/复系数比例）。

    Raises
    ------
    ValueError / KeyError / IndexError
        输入 dict 字段缺失、按图字段长度不一致、索引越界或 γ 名不在
        ``GAMMA_PROPERTIES``（KeyError）时抛出。

    Notes
    -----
    * 该函数要求调用方传入**至少一个** dict；零参数时返回 ``[]``
      （循环不执行、raw_groups 为空）。
    * peram 中 ``'d'``→``'u'`` 的字符替换是无条件 ``str.replace``，
      作用于 ``combined_type`` 字符串（如 ``'ud^d'`` → ``'uu^u'``），
      是参考实现的等价规范化；仅用于签名比较，不改原输入（``peram``
      为新建嵌套列表）。
    * 系数比 ``n_rs / cur_rs`` 若 ``cur_rs==0`` 会触发 ZeroDivisionError；
      正常 Wick 图符号非零（数值整体系数也可能为 0，此时需调用方
      避免传全零系数图）。
    * BFS 仅在 ``group_set`` 内传播，避免经由其他分量键跨类；邻居
      已访问则跳过。
    """
    from ._baroperator import GAMMA_PROPERTIES

    data = []
    diag_meta = []

    for dict_idx, _dicts in enumerate(dicts):
        gamma_names = [x[1] for x in _dicts['gamma_pos']]
        # 每个 γ 插入两侧相邻位置的 swap 对。
        change_quark_pos = [[int(x[0]) - 1, int(x[0]) + 1]
                           for x in _dicts['gamma_pos']]

        # 转置符号：swap 两夸克带来的 γ 反交换符号 = -T（T 来自 GAMMA_PROPERTIES）。
        swap_signs = []
        for gname in gamma_names:
            t_sign = GAMMA_PROPERTIES[gname]["T"][0]
            swap_signs.append(-t_sign)

        # 规范化 peram 的 combined_type：把所有 'd' 替换为 'u' 以便比较。
        peram = [[y[:2] + [y[2].replace('d', 'u')] + list(y[3:])
                  for y in x]
                 for x in _dicts['peram']]

        for diag_idx, peram_entry in enumerate(peram):
            # 枚举 2^n 个 swap 变体，并按第一个夸克位置排序后构造签名。
            variants = _generate_all_swaps(peram_entry, change_quark_pos)
            sorted_variants = [sorted(v, key=lambda x: x[0]) for v in variants]
            data.append([
                _equivalence_proof_signature(
                    _dicts, diag_idx, variant)
                for variant in sorted_variants
            ])

            # 与 _generate_all_swaps 相同顺序的变体系数符号。
            n = len(change_quark_pos)
            variant_signs = []
            for enabled in _it.product([False, True], repeat=n):
                vs = complex(1.0)
                for i, do_swap in enumerate(enabled):
                    if do_swap:
                        vs *= swap_signs[i]
                variant_signs.append(vs)

            diag_meta.append((dict_idx, diag_idx,
                            _dicts['result_sign'][diag_idx], variant_signs))

    # 共享至少一个完全相同冻结变体签名的图属于同一类。
    raw_groups = _find_connected_groups(data)

    # Build variant → diag index for BFS
    variant_to_diags = {}
    for diag_idx, variants in enumerate(data):
        for v_idx, variant in enumerate(variants):
            key = _freeze_equivalence_value(variant)
            variant_to_diags.setdefault(key, []).append((diag_idx, v_idx))

    equivalent_diagrams = []
    for group in raw_groups:
        canonical_idx = group[0]
        group_set = set(group)

        _, _, canonical_rs, _ = diag_meta[canonical_idx]
        coeffs = {canonical_idx: canonical_rs}

        from collections import deque
        queue = deque([canonical_idx])

        # 在分量内 BFS，经共享变体传播并换算系数比：
        # coeff(neighbor) = coeff(cur) * (neighbor_rs/cur_rs) * (neighbor_vs/cur_vs)。
        while queue:
            cur = queue.popleft()
            cur_coeff = coeffs[cur]
            cur_d_idx, cur_diag, cur_rs, cur_vs_list = diag_meta[cur]

            for v_cur, variant in enumerate(data[cur]):
                key = _freeze_equivalence_value(variant)
                for neighbor, v_neighbor in variant_to_diags.get(key, []):
                    if neighbor == cur or neighbor not in group_set or neighbor in coeffs:
                        continue
                    n_d_idx, n_diag, n_rs, n_vs_list = diag_meta[neighbor]
                    n_coeff = cur_coeff * (n_rs / cur_rs) * (
                        n_vs_list[v_neighbor] / cur_vs_list[v_cur])
                    coeffs[neighbor] = n_coeff
                    queue.append(neighbor)

        # 汇总分量成员（按组索引升序）；未传播到者退回原 result_sign。
        group_entries = []
        for diag_idx in sorted(group):
            d_idx, d_diag, result_sign, _ = diag_meta[diag_idx]
            total_sign = coeffs.get(diag_idx, result_sign)
            group_entries.append((d_idx, d_diag, total_sign))

        equivalent_diagrams.append(group_entries)

    return equivalent_diagrams
