"""Wick 缩并图 QC 可视化（整合 lqcddb autowick.plot_figure_wick）。

模块定位
--------
``_wickplot`` 是 ``pyqcd.contraction`` 的可视化/QC 辅助模块：消费
``wick_contraction`` 返回的单个结果 dict，画出学术示意图式的 Wick
缩并图，帮助人工核对缩并配对、费米子符号、时间区间归属与 γ/V 结构。
它不做物理计算、不读写物理数据；全部绘制基于 ``matplotlib``（可选
依赖，安装 ``pip install "pyqcd[plot]"``），并强制使用无交互 ``AGG``
后端以便无显示环境/批处理生成图。

物理/图形内容
-------------
图中每个强子时间区间（由 ``'|'`` 分隔符成对定义）画为一个带颜色的
圆角背景区（Sink、Current 1..N、Source），每个夸克/反夸克画为带颜色
的圆节点（味色表 ``QC``；反夸克显示上划线 ``\\bar{q}``），节点上方
标注 ``[label] R n``（label 为收缩字母、R 为 S/C/K 区间标记）。传播子
（peram）画为带箭头的弧线（从源端指向汇端/按两端位置自动定向，端点
收缩到圆边界），γ 矩阵画为连接两个相邻夸克节点的橙色虚线并带
``Γ`` 标签，VVV/VDV 顶点画为带名称的圆角标签，另画时间方向箭头、
粒子分隔虚线、图例与左下角收缩指标/分量/符号信息框。

自适应缩放
----------
所有视觉尺寸（圆半径 ``RAD``、间距 ``DY``/``PAD``、线宽、字号、
箭头头部、偏移等）统一乘以由复杂度导出的 ``scale``::

    complexity = max(n_quarks, 6) * (1 + 0.15 * (n_regions - 1))
    scale = clip(8.0 / complexity, 0.75, 1.0)

即夸克/区间越多，元素越小（下限 0.75 防止过小），使 2pt/3pt/4pt+
多粒子算符在同一画布逻辑下保持可读；画布尺寸也随 scale/夸克数缩放。
区域 x 位置与当前插入区 x 布局按 2pt/3pt+ 分别动态计算；y 位置按
区间内夸克顺序堆叠，当前插入区整体下移以免与源/汇重叠。

公开 API
--------
* ``plot_figure_wick(result_dict, diagram_index=0, Cpt='2pt',
  plot_text=True)``：绘制单张 Wick 图并返回 ``(fig, ax)``。

上下游与调用方
--------------
* 上游：``wick_contraction`` 的结果 dict（必须含 ``result_name``、
  ``result_sign``、``result_indx``、``quark_pos``、``peram``、
  ``gamma_pos``、``sep_pos``、``source_operators``、``sink_operators``、
  ``curr_operators`` 等键）；matplotlib（延迟导入）。
* 下游：``pyqcd.contraction.__init__`` 导出 ``plot_figure_wick``；
  QC/文档工具、测试脚本在需要检查缩并结构时调用并保存 figure；
  分析/物理生产链不依赖本模块。
* 数据流：纯字典 → matplotlib figure/axes（内存对象）；函数本身不
  ``savefig``（调用方自行保存/关闭），不修改 ``result_dict``。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.contraction import wick_contraction, plot_figure_wick
    w = wick_contraction(
        ["|", "u", "gamma_5", "d^d", "|"],
        ["|", "u^d", "gamma_5", "d", "|"], Cpt="2pt")
    fig, ax = plot_figure_wick(w, diagram_index=0, Cpt="2pt")
    fig.savefig("wick_2pt.png", dpi=200, bbox_inches="tight")

注意事项/边界
--------------
1. ``result_dict`` 必须为 dict 且含函数内 ``required`` 列出的 10 个
   键，否则抛 ``KeyError``（消息列出缺失键并提示来自
   ``pyqcd.contraction.wick_contraction``）。
2. 缺少 matplotlib 时抛 ``ImportError``，消息给出
   ``pip install "pyqcd[plot]"`` 提示（而非裸 ModuleNotFoundError）。
3. 函数调用 ``matplotlib.use('AGG')`` 设置全局后端（在导入 pyplot 前），
   对当前进程的交互式绘图环境有副作用——适合批处理/QC；返回的
   ``fig, ax`` 由调用方负责 ``plt.close(fig)`` 释放。
4. ``Cpt`` 只区分 ``'2pt'`` 与其余（用于布局与标题/标签后缀）；
   ``'3pt'``/``'4pt'`` 等走非 2pt 布局，当前插入区数
   ``n_cur = max(0, n_regions - num_source_intervals -
   num_sink_intervals)``。
5. ``diagram_index`` 用于索引 ``result_sign``/``peram``/
   ``result_indx``/``result_name``；越界会由列表索引抛 ``IndexError``。
6. ``plot_text=False`` 跳过 γ/顶点文字标注（仍画节点、传播子、区域、
   图例/信息框）；用于减少拥挤图。坐标/色表仅作示意，不表达物理
   度量。
7. 该模块不写文件、不做物理计算；不含依赖 ``refer``/``testing``。
"""
from typing import Literal

import numpy as np


def plot_figure_wick(result_dict, diagram_index=0, Cpt:Literal['2pt', '3pt', '4pt']='2pt', plot_text:Literal[True, False] = True):
    """绘制一张 Wick 缩并示意图（2pt/3pt/4pt+ 通用，全部参数自适应）。

    **Wick contraction diagram** — fully general for 2pt/3pt/4pt+.
    All visual parameters scale automatically with diagram complexity.
    Requires matplotlib: ``pip install "pyqcd[plot]"``.

    图形包含：时间区间背景（Sink/Current/Source）、夸克与反夸克节点、
    传播子箭头弧线、γ 矩阵虚线（橙色）、VVV/VDV 顶点标签、粒子分隔
    虚线、时间方向箭头、图例、左下信息框（收缩索引/分量/符号）以及
    标题；所有尺寸按 ``scale`` 统一缩放。

    Parameters
    ----------
    result_dict : dict
        ``wick_contraction`` 返回的单图结果字典。必需键：
        ``result_name``、``result_sign``、``result_indx``、
        ``quark_pos``、``peram``、``gamma_pos``、``sep_pos``、
        ``source_operators``、``sink_operators``、``curr_operators``。
        此外函数在开头直接读取 ``V``（顶点列表，虽未列入预检
        ``required`` 元组，缺失会在 ``result_dict['V']`` 处抛
        ``KeyError``；即使 ``plot_text=False`` 也会读取）。
        各字段按该模块约定解析（``quark_pos`` 元素为
        ``(pos, qtype, label)``；``peram`` 条目含
        ``[q_pos, aq_pos, type, label4, (t_q,t_aq)]``；``gamma_pos``
        条目含 ``(*cut, gidx, time)``；``V`` 为顶点列表等）。
    diagram_index : int, default 0
        选择字典中哪张图（索引 ``result_sign``/``peram``/
        ``result_indx``/``result_name``）。
    Cpt : {'2pt','3pt','4pt'}, default ``'2pt'``
        关联类型；仅 ``'2pt'`` 走专门的 2pt 二区布局与 ``'2-pt'``
        标题标签，其余走多区（含 Current）布局并标 ``f'{n_regions}-pt'``
        （实际用于标题的 ``tag`` 变量在函数中计算但未使用，标题使用
        ``Cpt`` 原串）。
    plot_text : bool, default True
        为 False 时跳过 γ 虚线/标签与 VVV/VDV 顶点文字绘制（仍画其余
        元素），用于减少拥挤。

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        ``(fig, ax)``；调用方负责保存/关闭（函数不写文件）。

    Raises
    ------
    KeyError
        ``result_dict`` 不是 dict 或缺少必需键；错误消息列出缺失键。
    ImportError
        未安装 matplotlib；提示 ``pip install "pyqcd[plot]"``。
    IndexError
        ``diagram_index`` 超出各 per-diagram 列表范围。

    Notes
    -----
    * 函数在导图前调用 ``matplotlib.use('AGG')`` 设置无交互后端（在
      import pyplot 之前），适合批处理/服务器；之后 ``plt.subplots``
      创建画布，``plt.tight_layout()`` 后返回。
    * 布局：x 方向 Sink 区在左、Source 区在右、Current 区居中（2pt
      时只有 Sink/Source）；y 方向按区间内夸克列表逐点堆叠，Current
      区整体从 ``base_h + 2*scale`` 起并逐区间下移。
    * 传播子箭头端点在圆边界上（按两端圆心的单位向量内缩 RAD）；若
      两节点距离小于 ``2*RAD + 0.01*scale`` 则跳过箭头（避免退化）。
      箭头颜色从 8 色 ``PC`` 循环取。
    * γ 标签下标由 ``gname.replace('gamma_','').split('_')`` 拼成；
      若 γ 名不是 ``gamma_*`` 形式仍会生成标签（替换无效果）。
    * ``plot_text=False`` 时 VVV/VDV 也不画；图例仅包含出现过的味。
    * 纯 QC/示意；坐标位置、颜色、线宽不表达任何物理量。
    """
    required = (
        'result_name', 'result_sign', 'result_indx', 'quark_pos', 'peram',
        'gamma_pos', 'sep_pos', 'source_operators', 'sink_operators',
        'curr_operators',
    )
    missing = [key for key in required if not isinstance(result_dict, dict)
               or key not in result_dict]
    if missing:
        raise KeyError(
            f'result_dict is missing {missing}; pass the dict returned by '
            'pyqcd.contraction.wick_contraction(...)'
        )
    try:
        import matplotlib
    except ImportError as error:  # 给出可行动的提示，而不是裸 ModuleNotFoundError
        raise ImportError(
            'plot_figure_wick needs matplotlib; install it with '
            '`pip install "pyqcd[plot]"`.'
        ) from error
    matplotlib.use('AGG')
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    # ── Pre-compute structure to determine scale ───────────────────
    # 取出当前 diagram_index 的符号、peram 列表、einsum 串与 components 名。
    quark_pos  = result_dict['quark_pos']
    gamma_pos  = result_dict['gamma_pos']
    V_info     = result_dict['V']
    sign       = result_dict['result_sign'][diagram_index]
    peram_list = result_dict['peram'][diagram_index]
    cur_diagram = result_dict['result_indx'][diagram_index][0]
    cur_name    = result_dict['result_name'][diagram_index][0]
    sep_pos     = result_dict['sep_pos']

    is_2pt = (Cpt == '2pt')

    # ── Region intervals ───────────────────────────────────────────
    # 每两个 | 之间构成一个时间区间；先排序再配对成 (low, high)。
    sorted_sep = sorted(sep_pos)
    intervals = [(sorted_sep[i], sorted_sep[i + 1])
                 for i in range(0, len(sorted_sep), 2)]
    n_regions = len(intervals)

    # 由 sink/source 算符中 | 的个数推断两端区间数；剩余为 current 区间。
    num_source_intervals = len([0 for x in result_dict['source_operators'] if x == '|']) // 2
    num_sink_intervals   = len([0 for x in result_dict['sink_operators']   if x == '|']) // 2
    n_cur = max(0, n_regions - num_source_intervals - num_sink_intervals)

    # ── Classify quarks into regions ───────────────────────────────
    # 按夸克 token 位置落入的区间，分配到 sink（前）/current（中）/
    # source（后）三组；组内按 token 位置升序以稳定节点顺序。
    src_quarks = []
    snk_quarks = []
    cur_quarks = [[] for _ in range(n_cur)]

    for (idx, qtype, label) in quark_pos:
        for ri, (low, high) in enumerate(intervals):
            if low <= idx <= high:
                if ri < num_sink_intervals:
                    snk_quarks.append((idx, qtype, label))
                elif ri >= n_regions - num_source_intervals:
                    src_quarks.append((idx, qtype, label))
                else:
                    cur_quarks[ri - num_sink_intervals].append((idx, qtype, label))
                break

    src_quarks.sort(key=lambda x: x[0])
    snk_quarks.sort(key=lambda x: x[0])
    for cq in cur_quarks:
        cq.sort(key=lambda x: x[0])

    # ── Scale factor — derived from diagram complexity ─────────────
    n_quarks = len(quark_pos)
    # More quarks / more regions → smaller base elements, but bounded
    # 复杂度随夸克数与区间数（每多一区间 +15%）增长；scale 限制在
    # [0.75, 1.0]，防止元素过小或过大。
    complexity = max(n_quarks, 6) * (1 + 0.15 * (n_regions - 1))
    scale = max(0.75, min(1.0, 8.0 / complexity))

    # All visual dimensions scale together
    # ── 自适应视觉参数（全部乘以 scale 以适配不同复杂度的图）──────────────

    # 空间布局
    RAD       = 0.42 * scale   # 夸克节点圆的半径
    DY        = 1.6  * scale   # 同一区域内相邻夸克的纵向间距
    PAD       = 0.8  * scale   # 区域背景矩形在圆外的内边距
    SHRINK    = RAD             # 箭头端点收缩量，等于圆半径（保证箭头落在圆边界上）

    # 线宽
    LW_NODE   = 2.2 * scale   # 夸克圆的描边线宽
    LW_ARROW  = 3.0 * scale   # 传播子箭头线宽
    LW_GAMMA  = 2.5 * scale   # Gamma 矩阵虚线线宽
    LW_SEP    = 2.0 * scale   # 束缚态粒子分隔虚线线宽
    LW_BG     = 1.2 * scale   # 区域背景矩形边框线宽
    LW_TIME   = 3.0 * scale   # 时间方向箭头线宽
    LW_LEGEND = 3.0 * scale   # 图例中线条线宽

    # 箭头头部
    MUT_SCALE = 22  * scale   # 箭头头部大小（mutation_scale）

    # 字号
    FS_TITLE  = 17  * scale   # 顶部标题字号
    FS_REGION = 14  * scale   # 区域标签（Sink/Source/Current）字号
    FS_LABEL  = 10  * scale   # 夸克编号标签（如 [ab] S 1）字号
    FS_NODE   = 14  * scale   # 圆内夸克字母字号（u, d, ū 等）
    FS_GAMMA  = 13  * scale   # Gamma 矩阵标签字号
    FS_VERTEX = 13  * scale   # 顶点标签字号
    FS_TIME   = 13  * scale   # 时间方向文字字号
    FS_LEGEND = 9.5 * scale   # 图例文字字号
    FS_LEG_T  = 11  * scale   # 图例标题字号
    FS_INFO   = 10  * scale   # 左下角信息文字字号

    # 偏移量
    TEXT_OFF   = 0.25 * scale  # 夸克编号标签相对于圆心上方的偏移量
    TEXT_ASC   = 0.20 * scale  # 文字上沿的额外高度（用于分隔线避让计算）
    TITLE_PAD  = 18  * scale   # 标题与图的间距
    LEGEND_OFF = 1.01          # 图例横向偏移（相对坐标，无需缩放）


    # ── Figure size scales with content ────────────────────────────
    fig_w = 25 * scale
    fig_h = (10 + 2 * n_quarks / 5) * scale
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.set_aspect('equal')
    ax.axis('off')

    # ── letter → (quark_type, operator_index) ──────────────────────
    letter_to_quark = {}
    for (idx, qtype, label) in quark_pos:
        for ch in label:
            letter_to_quark[ch] = (qtype, idx)

    def get_region(idx):
        """按 token 位置 ``idx`` 返回其所属时间区间 ``(low, high)``，无则 None。"""
        for low, high in intervals:
            if low <= idx <= high:
                return (low, high)
        return None

    # ── Colour palette ─────────────────────────────────────────────
    QC = {
        'u': '#3498DB',  'd': '#E74C3C',  's': '#2ECC71',
        'c': '#9B59B6',  'b': '#F39C12',  't': '#1ABC9C',
        'u^d': '#2471A3', 'd^d': '#CB4335', 's^d': '#1E8449',
        'c^d': '#7D3C98', 'b^d': '#D4AC0D', 't^d': '#17A589',
    }

    # ── Layout — fully dynamic x positions ─────────────────────────
    REGION_GAP = 10.0 * scale

    if is_2pt:
        SNK_X = 3.5 * scale
        SRC_X = SNK_X + REGION_GAP
        CUR_XS = []
    else:
        SNK_X = 2.5 * scale
        SRC_X = SNK_X + REGION_GAP
        if n_cur == 0:
            CUR_XS = []
        elif n_cur == 1:
            CUR_XS = [(SNK_X + SRC_X) / 2]
        else:
            CUR_XS = [SNK_X + (i + 1) * REGION_GAP / (n_cur + 1)
                      for i in range(n_cur)]

    # ── y positions ────────────────────────────────────────────────
    src_ys = [i * DY for i in range(len(src_quarks))]
    snk_ys = [i * DY for i in range(len(snk_quarks))]
    cur_yss = [[i * DY for i in range(len(cq))] for cq in cur_quarks]

    base_h = max(
        (src_ys[-1] + RAD) if src_ys else 0,
        (snk_ys[-1] + RAD) if snk_ys else 0)

    if not is_2pt:
        for ci in range(n_cur):
            offset = base_h + 2.0 * scale + ci * (DY * 2.5)
            cur_yss[ci] = [offset + i * DY for i in range(len(cur_quarks[ci]))]

    all_ys = src_ys + snk_ys
    for cys in cur_yss:
        all_ys += cys
    total_h = max(all_ys) + RAD + 1.0 * scale if all_ys else 3.0 * scale

    ymin = -2.5 * scale
    ymax = total_h + 1.5 * scale
    ax.set_xlim(-1 * scale, SRC_X + 3.0 * scale)
    ax.set_ylim(ymin, ymax)

    # ── Region backgrounds ─────────────────────────────────────────
    region_colors = [('#E8F8F5', 'Sink')] + \
                    [('#FEF9E7', f'Current {i+1}') for i in range(n_cur)] + \
                    [('#FDEDEC', 'Source')]

    for ri, (qx, qlist) in enumerate(
            [(SNK_X, src_quarks)] +
            [(CUR_XS[i], cur_quarks[i]) for i in range(n_cur)] +
            [(SRC_X, snk_quarks)]):
        if not qlist:
            continue
        ys = [snk_ys, *cur_yss, src_ys][ri]
        top = ys[-1] + RAD + PAD
        bot = ys[0]  - RAD - PAD
        h = top - bot
        color, label = region_colors[ri]
        ax.add_patch(patches.FancyBboxPatch(
            (qx - RAD - PAD, bot), 2 * (RAD + PAD), h,
            boxstyle='round,pad=0.2', facecolor=color,
            edgecolor='#BDC3C7', lw=LW_BG, alpha=0.45, zorder=0))
        ax.text(qx, top + 0.15 * scale, label,
                ha='center', va='bottom', fontsize=FS_REGION,
                fontweight='bold', color='#2C3E50', zorder=10)

    # ── Time arrow ─────────────────────────────────────────────────
    time_y = ymin + 0.3 * scale
    ax.annotate('', xy=(SRC_X + 1.5 * scale, time_y),
                xytext=(SNK_X - 1.5 * scale, time_y),
                arrowprops=dict(arrowstyle='<-', color='#2C3E50',
                                lw=LW_TIME, mutation_scale=20 * scale))
    ax.text((SNK_X + SRC_X) / 2, time_y - 0.45 * scale,
            'Time Direction  (sink <- Source)',
            ha='center', va='top', fontsize=FS_TIME,
            fontstyle='italic', fontweight='bold', color='#2C3E50')

    # ── Particle separator lines ───────────────────────────────────
    def get_particle_intervals(operators):
        """由算符 token 列表中成对 ``'|'`` 返回各强子粒子区间位置对。"""
        sep_positions = [i for i, op in enumerate(operators) if op == '|']
        return [(sep_positions[i], sep_positions[i + 1])
                for i in range(0, len(sep_positions), 2)]

    source_particle_intervals = get_particle_intervals(result_dict['source_operators'])
    sink_particle_intervals   = get_particle_intervals(result_dict['sink_operators'])

    sink_offset    = 0
    curr_offset    = len(result_dict['sink_operators'])
    source_offset  = curr_offset + len(result_dict['curr_operators'])

    def draw_particle_separator_lines(quarks, ys, region_x, particle_intervals, offset=0):
        """在同一时间区内按粒子区间画水平虚线，分隔相邻强子节点组。"""
        if len(quarks) <= 1:
            return

        particle_groups = []
        for p_low, p_high in particle_intervals:
            abs_low  = p_low + offset
            abs_high = p_high + offset
            group = [(q_idx, q_y) for (q_idx, _, _), q_y in zip(quarks, ys)
                     if abs_low <= q_idx <= abs_high]
            if group:
                group.sort(key=lambda x: x[1])
                particle_groups.append(group)

        for i in range(len(particle_groups) - 1):
            last_of_current  = particle_groups[i][-1][1]
            first_of_next    = particle_groups[i + 1][0][1]

            lower_text_top    = last_of_current + RAD + TEXT_OFF + TEXT_ASC
            upper_circle_bot  = first_of_next - RAD
            separator_y       = (lower_text_top + upper_circle_bot) / 2.0

            x_left  = region_x - RAD - PAD + 0.1 * scale
            x_right = region_x + RAD + PAD - 0.1 * scale
            ax.plot([x_left, x_right], [separator_y, separator_y],
                    color='#2C3E50', lw=LW_SEP, ls='--', alpha=0.6, zorder=1)

    draw_particle_separator_lines(src_quarks, src_ys, SRC_X,
                                  source_particle_intervals, offset=source_offset)
    draw_particle_separator_lines(snk_quarks, snk_ys, SNK_X,
                                  sink_particle_intervals, offset=sink_offset)

    # ── Helper: position by operator index ─────────────────────────
    def gq(qidx):
        """按夸克 token 位置 ``qidx`` 返回其节点画布坐标 ``(x, y)``，未知返回 (None,None)。"""
        for i, (idx, _, _) in enumerate(src_quarks):
            if idx == qidx:
                return SRC_X, src_ys[i]
        for ci, cq in enumerate(cur_quarks):
            for i, (idx, _, _) in enumerate(cq):
                if idx == qidx:
                    return CUR_XS[ci], cur_yss[ci][i]
        for i, (idx, _, _) in enumerate(snk_quarks):
            if idx == qidx:
                return SNK_X, snk_ys[i]
        return None, None

    # ── Draw quark nodes ───────────────────────────────────────────
    def display_name(qtype):
        """把夸克 token 转为图中标签：反夸克 ``q^d`` → ``\\bar{q}``（LaTeX）。"""
        if '^d' in qtype:
            base = qtype.replace('^d', '')
            return r'$\bar{' + base + '}$'
        return qtype

    def draw_node(cx, cy, qtype, lbl, rlabel, ni):
        """在画布 ``(cx,cy)`` 画一个夸克圆节点，并在上方标注编号/收缩字母。"""
        c = QC.get(qtype, '#95A5A6')
        ax.add_patch(plt.Circle((cx, cy), RAD, color=c,
                                ec='#2C3E50', lw=LW_NODE, zorder=5))
        ax.text(cx, cy, display_name(qtype),
                ha='center', va='center',
                fontsize=FS_NODE, fontweight='bold', color='white', zorder=6)
        ax.text(cx, cy + RAD + TEXT_OFF, f'[{lbl}]  {rlabel} {ni+1}',
                ha='center', va='bottom', fontsize=FS_LABEL,
                color='#5D6D7E', zorder=6)

    for i, (idx, qt, lb) in enumerate(src_quarks):
        draw_node(SRC_X, src_ys[i], qt, lb, 'S', i)
    for ci, cq in enumerate(cur_quarks):
        for i, (idx, qt, lb) in enumerate(cq):
            draw_node(CUR_XS[ci], cur_yss[ci][i], qt, lb, f'C{ci+1}', i)
    for i, (idx, qt, lb) in enumerate(snk_quarks):
        draw_node(SNK_X, snk_ys[i], qt, lb, 'K', i)

    # ── Gamma-matrix dashed lines + Vertex labels ──────────────────
    if plot_text:
        for _, gname, gidx, _ in gamma_pos:
            if len(gidx) < 2:
                continue
            i1 = letter_to_quark.get(gidx[0])
            i2 = letter_to_quark.get(gidx[1])
            if i1 is None or i2 is None:
                continue
            x1, y1 = gq(i1[1])
            x2, y2 = gq(i2[1])
            if x1 is None or x2 is None:
                continue

            r1, r2 = get_region(i1[1]), get_region(i2[1])
            same_region = (r1 == r2)

            ax.plot([x1, x2], [y1, y2], '--', color='#E67E22',
                    lw=LW_GAMMA, alpha=0.85, zorder=2)

            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if same_region:
                mid_region_x = (SNK_X + SRC_X) / 2
                dx = -1.6 * scale if x1 < mid_region_x else 1.6 * scale
            else:
                dx = 1.0 * scale
                my += 0.55 * scale

            parts = gname.replace('gamma_', '').split('_')
            subscript = '|'.join(parts)
            label = r'$\Gamma_{\mathrm{%s}}^{\mathrm{%s}}$' % (subscript, gidx)

            ax.text(mx + dx, my, label,
                    ha='center', va='center', fontsize=FS_GAMMA,
                    fontweight='bold', color='#D35400',
                    bbox=dict(boxstyle='round,pad=0.3', fc='#FFF3E0',
                              ec='#E67E22', alpha=0.95), zorder=8)

        VC = {'VVV': '#C0392B', 'VDV': '#8E44AD'}
        for _, vn, vi, _ in V_info:
            vt = 'VVV' if 'VVV' in vn else 'VDV'
            col = VC[vt]
            pts = []
            for l in vi:
                info = letter_to_quark.get(l)
                if info is not None:
                    xy = gq(info[1])
                    if xy[0] is not None:
                        pts.append(xy)
            if not pts:
                continue
            cx = np.mean([p[0] for p in pts])
            if vt == 'VDV':
                cy = pts[1][1]
            else:
                cy = np.mean([p[1] for p in pts])

            mid_region_x = (SNK_X + SRC_X) / 2
            if cx < mid_region_x - 1 * scale:
                dx = -1.6 * scale
            elif cx > mid_region_x + 1 * scale:
                dx = 1.6 * scale
            else:
                dx = 1.5 * scale

            ax.text(cx + dx, cy, r'$\mathrm{%s}^{\mathrm{%s}}$' % (vn, vi),
                    ha='center', va='center', fontsize=FS_VERTEX,
                    fontweight='bold', color=col,
                    bbox=dict(boxstyle='round,pad=0.25', fc='#FDEDEC',
                              ec=col, alpha=0.95), zorder=8)
    # ── Build propagator list ──────────────────────────────────────
    # peram 的 p[3] 是 4 字符组合标签 q_label[0]+aq_label[0]+
    # q_label[1]+aq_label[1]；letter_to_quark 已把每个标签的两个字符
    # 都映射到节点，因此取 pstr[0]（quark 端）与 pstr[1]（antiquark
    # 端）定位传播子两端节点。
    quark_propagators = []
    for p in peram_list:
        pstr = p[3]
        src_l = (pstr[1], pstr[3])
        snk_l = (pstr[0], pstr[2])
        si = letter_to_quark.get(src_l[0])
        ki = letter_to_quark.get(snk_l[0])
        if si is None or ki is None:
            continue
        quark_propagators.append(dict(
            src_idx=si[1], snk_idx=ki[1],
            src_qtype=si[0], snk_qtype=ki[0]))

    # ── Propagators — arrows land on circle boundaries ─────────────
    # 每个传播子从源端圆心指向汇端圆心，但起止点各内缩一个圆半径，
    # 使箭头恰好落在节点圆周上而不穿过圆内文字。
    PC = ['#2980B9', '#8E44AD', '#D35400', '#27AE60',
          '#C0392B', '#16A085', '#7F8C8D', '#F1C40F']

    for pi, qp in enumerate(quark_propagators):
        col = PC[pi % len(PC)]
        sx, sy = gq(qp['src_idx'])
        kx, ky = gq(qp['snk_idx'])
        if sx is None or kx is None:
            continue

        dist = np.sqrt((kx - sx)**2 + (ky - sy)**2)
        if dist < 2 * RAD + 0.01 * scale:
            # 两圆几乎重叠/重合，画箭头会退化，直接跳过。
            continue

        # Unit direction vector (source center → sink center)
        ux = (kx - sx) / dist
        uy = (ky - sy) / dist

        # Arrow endpoints on circle boundaries
        # 起点沿单位向量 +RAD，终点沿反方向 -RAD。
        start_x = sx + RAD * ux
        start_y = sy + RAD * uy
        end_x   = kx - RAD * ux
        end_y   = ky - RAD * uy

        # Arc curvature direction
        # 根据箭头是否“逆着”从左向右布局决定弧线弯曲符号；弧度随
        # 传播子序号在 0.20~0.32 间变化，避免多条弧线完全重叠。
        if kx < SNK_X + 1 * scale and sx > SRC_X - 1 * scale:
            rad = -(0.20 + 0.06 * (pi % 3))
        else:
            rad = (0.20 + 0.06 * (pi % 3))

        ax.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                    arrowprops=dict(
                        arrowstyle='->', color=col,
                        lw=LW_ARROW, mutation_scale=MUT_SCALE,
                        connectionstyle=f'arc3,rad={rad}'),
                    zorder=3)

    # ── Legend ─────────────────────────────────────────────────────
    # 图例先列出现过的夸克味（按反夸克标记替换后的字母序），再附图例
    # 线型：实线=传播子、橙虚线=γ、深色虚线=粒子分隔。
    seen = sorted(set(qt for _, qt, _ in quark_pos),
                  key=lambda x: x.replace('^d', 'z'))
    items = [patches.Patch(fc=QC.get(q, '#95A5A6'), ec='#2C3E50',
                           label=display_name(q))
             for q in seen]
    items += [
        plt.Line2D([], [], color='#2980B9', lw=LW_LEGEND,
                   label='Perambulator'),
        plt.Line2D([], [], color='#E67E22', lw=LW_LEGEND * 0.67, ls='--',
                   label='Gamma matrix'),
        plt.Line2D([], [], color='#2C3E50', lw=LW_LEGEND * 0.67, ls='--',
                   label='Particle separator'),
    ]

    ax.legend(handles=items, loc='upper left',
              bbox_to_anchor=(LEGEND_OFF, 1.0),
              fontsize=FS_LEGEND, framealpha=0.9,
              title='Legend', title_fontsize=FS_LEG_T)

    # ── Info text ──────────────────────────────────────────────────
    idx_str = cur_diagram
    if len(idx_str) > 45:
        parts = idx_str.split(',')
        lines, line = [], ''
        for p in parts:
            if len(line) + len(p) + 1 > 45:
                lines.append(line.rstrip(','))
                line = p + ','
            else:
                line += p + ','
        if line:
            lines.append(line.rstrip(','))
        idx_str = '\n'.join(lines)

    comp_str = cur_name
    if len(comp_str) > 55:
        parts = comp_str.split(', ')
        lines, line = [], ''
        for p in parts:
            if len(line) + len(p) + 2 > 55:
                lines.append(line.rstrip(', '))
                line = p + ', '
            else:
                line += p + ', '
        if line:
            lines.append(line.rstrip(', '))
        comp_str = '\n'.join(lines)

    info_text = (
        f"Contraction indices:\n{idx_str}\n\n"
        f"Components:\n{comp_str}\n\n"
        f"Contraction sign: {sign:.1f}"
    )

    ax.text(0.95, 0.02, info_text,
            transform=ax.transAxes, fontsize=FS_INFO,
            va='bottom', ha='left', family='monospace',
            bbox=dict(boxstyle='round', fc='#F7F9F9',
                      ec='#BDC3C7', alpha=0.95))

    tag = '2-pt' if is_2pt else f'{n_regions}-pt'
    ax.set_title(f'Wick Contraction Diagram #{diagram_index}  '
                 f'({Cpt}, sign = {sign:.1f})',
                 fontsize=FS_TITLE, fontweight='bold', pad=TITLE_PAD)
    plt.tight_layout()

    return fig, ax
