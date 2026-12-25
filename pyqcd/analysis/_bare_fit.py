"""裸矩阵元拟合契约构件：AIC 省略惩罚、adjacent anchor 与两态模型。

来源：``refer`` 新增 ``fit_bare`` 技能及
``refer/donghx/_codex/skills/{fit_bare,quark-pdf-bare-matrix}`` 参考页
（interval-aic、adjacent-anchor-aic、two-state-ratio、joint-c2-ratio）。
本模块只提供与数据无关的确定性规则与模型评估，不读取数据、不 import
``refer/``；与既有 ``_bare_sumratio``（专用于 Sumratio 差分）互补。

模块定位
--------
``pyqcd/analysis/_bare_fit.py`` 是 2026-12-25 吸收 ``refer`` 新契约后加入
分析子包的**纯函数契约层**：它位于原始关联函数/拟合层之上，负责把
“哪些 ``T`` 算物理时间窗”“子窗口如何枚举”“省略数据点如何计入 AIC”
“AIC 权重与 fallback 如何选择”“相邻自比值如何构造/重建”以及
“对称两态与联合 C2 有理两态模型的归一化表达式/参数计数/能隙换算”
这些与具体组态数据无关的确定性规则固定下来，供上层 ``_bare_sumratio``、
Sumratio 差分工作流、新 TMD/PDF bare-matrix 拟合与测试契约共同调用。
本模块只依赖标准库 ``math`` 与 ``numpy``，不读写文件、不访问网络、
不调用 ``refer/`` 或在生产路径导入 ``pyqcd.testing``。

物理背景与约定
--------------
* **时间窗**：格距 ``a_fm`` 以 fm 给出，格点时间 ``T`` 取整数，
  ``T * a_fm`` 是物理时间（fm）。严格物理窗使用开区间
  ``tmin_fm < T*a_fm < tmax_fm``，端点按 ``floor(tmin/a)+1`` 与
  ``ceil(tmax/a)-1`` 计算后再逐点验证，避免浮点误差把边界点误纳入；
  区间为空直接 ``ValueError``（不返回空窗）。
* **AIC 与省略惩罚**：本模块采用
  ``AIC_i = chi2_i + 2*k_i + 2*N_omit,i``，其中 ``chi2`` 是拟合目标
  的 χ²（实数），``k`` 是参数数，``N_omit = N_common - N_data`` 是候选
  窗口相对公共最大域缺少的观测数；每省略一个观测额外加 2，从而在
  同一基准上比较不同窗口长度。``aic_weights`` 用数值稳定的
  ``exp(-(AIC-min)/2)`` 归一化，非有限分数权重为 0、全非有限行返回 NaN。
* **候选选择**：``select_aic_candidates`` 是逐行确定性选择器：有限且
  ``passing=True`` 的候选按 AIC 权重加权平均；若无通过者，则优先用
  ``fallback_score``（预计算统计误差）最小者；无统计误差时再用
  ``raw_chi2`` 最小者（若提供 ``positive_dof`` 则只考虑正自由度）；
  最后或显式指定的 ``single_point_index`` 作为单点诊断降级。选择结果
  同时返回 ``status`` 标签以区分 quality_aic/fallback_* 等来源，
  **不会**把 fallback 伪装成质量通过。
* **相邻+锚点商**：沿 z 轴构造 ``A_n = R_n/R_{n-1}``（``1<=n<=anchor``）
  或 ``A_n = R_n/R_anchor``（``n>anchor``），``A_0=NaN``；重建时
  ``M_0=local``，``M_n=M_{n-1}A_n``（``n<=anchor``）或
  ``M_n=M_anchor A_n``（``n>anchor``）。锚点值作为固定参考，不把
  ``R_anchor/R_anchor`` 的恒等 1 送入似然。所有数组保留输入复数 dtype
  （与 float64 的结果类型提升）。
* **两态模型**：``symmetric_two_state_ratio`` 为对称展开
  ``c0 + c1(e^{-δ(T-τ)} + e^{-δτ}) + c2 e^{-δT}``；
  ``joint_c2_rational_models`` 共享能隙 ``δ`` 与重叠参数 ``r_overlap``，
  同时给出 ``C2(T)=A0 e^{-E0 T}(1 + r e^{-δT})`` 与
  ``R(T,τ)=[M + B(e^{-δ(T-τ)} + e^{-δτ}) + D e^{-δT}]/(1+r e^{-δT})``。
  ``δ`` 为格点单位无量纲能隙（与 ``T``、``τ`` 同单位），
  ``gap_lattice_from_gev`` / ``gap_gev_from_lattice`` 用
  ``δ = a_fm * ΔE_GeV / HBARC_GEV_FM`` 互换（``HBARC_GEV_FM`` 取
  0.1973269804 GeV·fm）。
* **参数计数**：对称两态每 z、每分量含 ``c0,c1,c2`` 三个幅度参数加一个
  能隙；共享能隙时跨 z 只计一个能隙。联合 C2 有理模型共享 4 个整体参数
  （A0、E0、r_overlap、δ），再按分量/z 各计 3 个（M、B、D）。

主要公开 API
------------
* :func:`physical_t_separation_interval` — 严格物理窗整数端点 ``(Tmin,Tmax)``。
* :func:`contiguous_t_windows` — 可用有序 ``T`` 列表的全部连续子窗。
* :func:`omission_count`、:func:`omission_penalized_aic`、:func:`aic_weights`
  — 省略计数/惩罚 AIC 与稳定 AIC 权重。
* :func:`complex_fallback_score` — 由实/虚部标准差合成复数 fallback 分数。
* :func:`select_aic_candidates` — 逐行 AIC 加权 + 统计误差/χ²/单点 fallback。
* :func:`anchor_index`、:func:`adjacent_anchor_factors`、
  :func:`reconstruct_adjacent_amplitudes` — 锚点索引、相邻商与幅度链重建。
* :func:`symmetric_two_state_ratio`、
  :func:`symmetric_two_state_parameter_count`、:func:`joint_c2_rational_models`、
  :func:`joint_c2_rational_parameter_count` — 两态模型与参数计数。
* :func:`gap_lattice_from_gev`、:func:`gap_gev_from_lattice` — GeV↔格点能隙换算。

数据流与上下游
--------------
上游：``_bare_sumratio.fit_forward_sumratio_difference`` 及各 bare-matrix
工作流在构造候选窗口、比较 AIC 或做 adjacent-anchor 选择时调用本模块；
测试契约 ``pyqcd/testing/_bare_fit_and_blending_contract.py`` 直接断言这些
纯函数在边界/广播/NaN/dtype 上的行为。下游：上层拿到的字典/数组用于
输出拟合报告、诊断图或进一步重建完整 z 依赖；本模块自身不保存任何
全局状态（无缓存、无随机数），同一输入总是得到同一输出。

最小使用示例
------------
>>> physical_t_separation_interval(0.1053, 0.6, 1.5)
(6, 14)
>>> windows = contiguous_t_windows([6, 7, 8])
>>> (6, 8) in windows
True
>>> aic = omission_penalized_aic(chi2=4.0, n_params=3, n_omit=2)
>>> w = aic_weights([aic, 99.0])

注意事项与边界
--------------
* 所有公开数值入口均做保守的有限性/非负/整数校验；``bool`` 与
  ``np.bool_`` 在 ``_finite``、``_integer`` 及多数公开入口中被拒绝，
  但 ``_finite_positive``（内部辅助）没有显式拒绝 bool（``float(True)=1.0``），
  调用公开 API 时请传真正的数值。
* 输入数组通常同时支持标量与任意前导批次形状（广播），标量输出会
  尽量返回 Python ``float``（而不是 0 维 ndarray），见各函数说明。
* ``select_aic_candidates`` 的 1 维输入（仅候选轴）返回的除 ``weights``
  外字段为标量；高维输入按前导轴保留形状，返回 ndarray。
* 本模块不定义或验证物理拟合的上层状态门；它只给出规则与标签，
  ``quality_accepted``/``fallback_used`` 的语义由调用方结合状态门消费。
* 冻结/兼容约定：该模块是吸收 ``refer`` 20261225 ``fit_bare`` 契约的
  新代码；既有 ``_bare_sumratio`` 的 Sumratio 差分语义保持不变，不得因
  本模块的 AIC 规则而回改其历史输出。
"""
from __future__ import annotations

import math

import numpy as np

# ħc = 0.1973269804 GeV·fm（CODATA 常用值）；用于物理 GeV 与格点能隙互转。
HBARC_GEV_FM = 0.1973269804


def _finite_positive(name, value):
    """校验并返回有限正数：拒绝 NaN/Inf 与 <=0（不显式拒绝 bool）。

    Args:
        name: 错误信息中的参数名（字符串）。
        value: 可被 ``float()`` 转换的标量。
    Returns:
        float，有限且严格大于 0。
    Raises:
        ValueError: 转换后非有限或 <= 0。
    Notes:
        仅用于内部标量校验；不像 ``_finite`` 那样显式拦截 bool，
        ``True`` 会被 ``float(True)=1.0`` 接受。
    """
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} 必须是有限正数")
    return value


def _finite(name, value):
    """校验并返回有限实数：显式拒绝 bool，以及 NaN/Inf。

    Args:
        name: 错误信息中的参数名。
        value: 标量；bool/np.bool_ 会被直接拒绝。
    Returns:
        float，有限。
    Raises:
        ValueError: 值为 bool、无法转换或转换后非有限。
    Notes:
        用于时间窗端点、能隙、能量等“可为任意有限实数（含负数/零）”的
        参数；正数约束由调用方另行检查。
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 必须是有限实数")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} 必须是有限实数")
    return value


def _integer(name, value):
    """校验并返回非负整数：拒绝 bool、浮点、字符串，仅接受 int/np.integer。

    Args:
        name: 错误信息中的参数名。
        value: 待校验整数。
    Returns:
        int，>= 0；``np.integer`` 会被转为 Python int。
    Raises:
        ValueError: 类型不符（含 bool/np.bool_）或值为负。
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)):
        raise ValueError(f"{name} 必须是非负整数")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} 必须是非负整数")
    return value


def physical_t_separation_interval(a_fm, tmin_fm=0.0, tmax_fm=None):
    """严格物理时间窗 ``tmin_fm < T*a_fm < tmax_fm`` 的整数端点。

    返回包含端点 ``(Tmin, Tmax)``（``tmax_fm=None`` 时 ``Tmax=None``）；
    上下界分别按 ``floor(tmin/a)+1`` 与 ``ceil(tmax/a)-1`` 并逐点数值
    验证严格不等式。空区间抛 ``ValueError``。

    详细说明
    --------
    Args:
        a_fm: 格距 ``a``，单位 fm；必须有限且严格为正。
        tmin_fm: 物理下界，单位 fm；缺省 0，必须有限且非负。窗口是
            **严格大于**（``T*a_fm > tmin_fm``），因此 ``floor+1`` 后
            仍需逐点检查并微调，抵消 ``tmin_fm/a_fm`` 浮点舍入。
        tmax_fm: 物理上界，单位 fm；``None`` 表示无上界（返回
            ``(Tmin, None)``）。给出时必须有限且严格大于 ``tmin_fm``；
            窗口是**严格小于**（``T*a_fm < tmax_fm``），用
            ``ceil-1`` 后再逐点校验调整。
    Returns:
        tuple[int, int | None]：最小和最大整数格点时间 ``T``（闭区间
        ``[Tmin, Tmax]``，包含两个端点）；若 ``tmax_fm`` 为空则不限制
        上界，返回 ``(Tmin, None)``。
    Raises:
        ValueError: 参数非有限/非正/下界为负/上界不大于下界，或严格
            物理窗内不存在任何整数 ``T``（``Tmax < Tmin``，包括
            ``tmax_fm`` 小于等于 ``tmin_fm`` 的退化情形）。
    Notes:
        * 边界例子：``a=0.1053, tmin=0.6`` 得 ``floor(5.698)+1=6``，
          ``6*0.1053=0.6318>0.6``，故 ``Tmin=6``；``tmax=1.5`` 时
          ``ceil(14.245)-1=14``，``14*0.1053=1.4742<1.5``，若
          ``15*a=1.5795>=1.5`` 则 ``Tmax=14``。浮点边界处由两个 while
          循环保证最终严格不等式成立。
        * ``tmin_fm=0`` 时 ``Tmin=1``（``T=0`` 的 ``T*a=0`` 不满足严格
          大于 0）。
        * 不对 ``T`` 设置上界或物理格点尺寸检查，调用方负责与 ``Nt`` 等
          对齐。
    """
    a_fm = _finite_positive("a_fm", a_fm)
    tmin_fm = _finite("tmin_fm", tmin_fm)
    if tmin_fm < 0.0:
        raise ValueError("tmin_fm 必须非负")
    # 先用 floor+1 得到严格大于下界的候选整数；随后两个 while 逐点
    # 修正浮点舍入，保证最终满足 tmin*a > tmin_fm 且 (tmin-1)*a <= tmin_fm。
    tmin = int(math.floor(tmin_fm / a_fm) + 1)
    while tmin * a_fm <= tmin_fm:
        tmin += 1
    while (tmin - 1) * a_fm > tmin_fm:
        tmin -= 1
    if tmax_fm is None:
        return tmin, None
    tmax_fm = _finite("tmax_fm", tmax_fm)
    if tmax_fm <= tmin_fm:
        raise ValueError("tmax_fm 必须大于 tmin_fm")
    # 上界用 ceil-1 得到严格小于 tmax_fm 的候选，再逐点修正浮点舍入，
    # 保证 tmax*a < tmax_fm 且 (tmax+1)*a >= tmax_fm。
    tmax = int(math.ceil(tmax_fm / a_fm) - 1)
    while tmax * a_fm >= tmax_fm:
        tmax -= 1
    while (tmax + 1) * a_fm < tmax_fm:
        tmax += 1
    if tmax < tmin:
        raise ValueError("物理时间窗内没有整数 T")
    return tmin, tmax


def contiguous_t_windows(t_values):
    """返回有序可用 ``T`` 列表的全部连续子窗 ``(low, high)``。

    子窗覆盖完整可用列表（含单点窗），按起点优先、终点递增排列。
    输入必须为严格递增的整数序列（间隙保留，不补造缺失 T）。

    详细说明
    --------
    Args:
        t_values: 一维非空序列。若 dtype 为整数（``kind in 'iu'``）直接
            使用；若为浮点但所有元素等于其向下取整（数学上是整数），
            会转成 ``int64``。允许有间隙（如 ``[6, 8, 10]``），窗口
            端点取实际值，不插入缺失的 ``T``。
    Returns:
        list[tuple[int, int]]：按 ``left`` 从 0 到 n−1、每个 ``left``
        再按 ``right`` 从 ``left`` 到 n−1 枚举的连续子窗端点列表；
        没有子窗遗漏（含 ``left == right`` 的单点窗），共
        ``n(n+1)/2`` 项。区间语义为闭区间 ``[low, high]``，表示从
        ``t_values[left]`` 连续到 ``t_values[right]`` 的候选窗口。
    Raises:
        ValueError: 输入非一维、为空、浮点含非整数、或不是严格递增。
    Notes:
        * 仅依据“输入列表中的连续位置”生成子窗；如果输入存在间隙，
          ``(t_values[left], t_values[right])`` 仍视为逻辑连续候选，由
          上层决定是否接受该物理范围。
        * 返回 Python int，不保留 numpy 标量或原浮点 dtype。
        * 复杂度 O(n²)（输出本身 n(n+1)/2 项），用于候选窗口 enumerate；
          大 n 时由调用方控制。
    """
    values = np.asarray(t_values)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("t_values 必须是一维非空整数数组")
    if values.dtype.kind not in "iu":
        if not np.all(values == np.floor(values)):
            raise ValueError("t_values 必须是整数")
        values = values.astype(np.int64)
    values = np.asarray(values, dtype=np.int64)
    if np.any(np.diff(values) <= 0):
        raise ValueError("t_values 必须严格递增")
    # 双重循环枚举所有 (left<=right) 连续区间；只取真实端点值，不补间隙。
    windows = []
    for left in range(values.size):
        for right in range(left, values.size):
            windows.append((int(values[left]), int(values[right])))
    return windows


def omission_count(common_size, candidate_size):
    """相对公共最大域的缺失实数观测数 ``N_common − N_data``。

    Args:
        common_size: 公共最大域（所有候选可共享的最大数据点数），
            非负整数（拒绝 bool/浮点/负值）。
        candidate_size: 当前候选实际使用的数据点数，非负整数且不得
            大于 ``common_size``。
    Returns:
        int，``common_size - candidate_size``（>=0）。
    Raises:
        ValueError: 任一参数非非负整数，或 ``candidate_size > common_size``
            （防止符号反向的非法省略计数）。
    Notes:
        该值直接作为 ``omission_penalized_aic`` 的 ``n_omit``，每省略
        一个实数观测在 AIC 上额外受 ``2`` 的惩罚。
    """
    common_size = _integer("common_size", common_size)
    candidate_size = _integer("candidate_size", candidate_size)
    if candidate_size > common_size:
        raise ValueError("candidate_size 不得大于 common_size")
    return common_size - candidate_size


def omission_penalized_aic(chi2, n_params, n_omit):
    """``AIC_i = chi2_i + 2 k_i + 2 N_omit,i``（逐候选/副本广播）。

    Args:
        chi2: 拟合 χ²，标量或数组（可为任意实数/非有限值；本函数不校验
            ``chi2`` 的有限性，非有限值会传播并影响后续权重）。
        n_params: 参数数 ``k``，标量或可广播数组；必须有限且非负。
        n_omit: 省略观测数 ``N_omit``，标量或可广播数组；必须有限且非负。
    Returns:
        ``chi2 + 2*n_params + 2*n_omit``：输入均为 0 维时返回 Python
        ``float``，否则返回与广播结果同形状的 float ndarray。
    Raises:
        ValueError: ``n_params`` 或 ``n_omit`` 含非有限/负值。
    Notes:
        该公式把“参数数惩罚”（2k）与“相对公共最大域省略数据惩罚”
        （2N_omit）同尺度叠加；``aic_weights`` 随后按 min-AIC 平移后
        做 exp(−ΔAIC/2) 归一化。广播由 NumPy 完成，不检查 ``chi2`` 与
        两个惩罚数组是否物理一致。
    """
    chi2 = np.asarray(chi2, dtype=float)
    k = np.asarray(n_params, dtype=float)
    omit = np.asarray(n_omit, dtype=float)
    if np.any(~np.isfinite(k)) or np.any(k < 0.0):
        raise ValueError("n_params 必须是非负有限数")
    if np.any(~np.isfinite(omit)) or np.any(omit < 0.0):
        raise ValueError("n_omit 必须是非负有限数")
    # AIC = chi2 + 2k + 2*N_omit；numpy 广播后标量返回 Python float。
    value = chi2 + 2.0 * k + 2.0 * omit
    return float(value) if np.ndim(value) == 0 else value


def aic_weights(scores, axis=-1):
    """按行稳定的 AIC 权重 ``w_i ∝ exp(-(AIC_i - min)/2)``（仅有限项）。

    非有限分数权重为 0；全行无有限分数时该行权重为 NaN。

    详细说明
    --------
    Args:
        scores: AIC 分数数组（标量、1D 或多维）；``axis`` 指定候选轴，
            默认最后一轴（``-1``）。非有限项（NaN/Inf）被排除。
        axis: 归一化所沿的候选轴；可为负索引，内部转 int。
    Returns:
        与 ``scores`` 同形状的 float64 权重：每行仅对有限项做稳定
        softmax（先减该行有限最小值，再 ``exp(-0.5*shifted)`` 并除以
        行和）；非有限项权重为 0。若 ``scores`` 是标量，先 reshape 为
        ``(1,)``，返回 Python ``float``（对唯一有限项权重为 1.0，非有限
        则为 NaN）。
    Raises:
        无显式异常；``axis`` 越界由 NumPy 抛出。
    Notes:
        * 数值稳定：先减去有限最小值，避免大 AIC 的 ``exp`` 溢出；
          由于最大权重对应最小 AIC，结果在合理输入下总和为 1。
        * 全行无有限分数（全 NaN/Inf）时 ``total=0``，该行权重全为 NaN，
          而不是 0；调用方（如 ``select_aic_candidates``）需自行处理
          NaN 行。
        * ``scores`` 会被 ``np.asarray(..., dtype=float)`` 转换；不保留
          复数或更高精度 dtype。
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 0:
        scores = scores.reshape(1)
        scalar = True
    else:
        scalar = False
    axis = int(axis)
    # 仅有限分数参与 softmax：先取每行有限最小值做平移，避免 exp 溢出；
    # 非有限位置 raw=0；全行无有限项（has=False）或行和异常时置 NaN。
    finite = np.isfinite(scores)
    has = finite.any(axis=axis, keepdims=True)
    masked = np.where(finite, scores, np.inf)
    minimum = np.min(masked, axis=axis, keepdims=True)
    shifted = np.where(finite, scores - minimum, np.inf)
    raw = np.where(finite, np.exp(-0.5 * shifted), 0.0)
    total = np.sum(raw, axis=axis, keepdims=True)
    weights = np.full(scores.shape, np.nan, dtype=float)
    valid = has & np.isfinite(total) & (total > 0.0)
    weights = np.where(valid, raw / np.where(valid, total, 1.0), np.nan)
    return float(weights[0]) if scalar else weights


def complex_fallback_score(std_re, std_im):
    """复数目标的标量 fallback 分数 ``sqrt(SD_Re²+SD_Im²)``。

    Args:
        std_re: 实数部分的标准差（标量或数组），对应复数观测量实部
            逐样本散布的统计误差。
        std_im: 虚数部分的标准差（标量或数组），与 ``std_re`` 可广播。
    Returns:
        ``sqrt(std_re**2 + std_im**2)``：0 维输入返回 Python ``float``，
        否则返回广播后的 ndarray。该分数把实/虚两个方向的统计不确定度
        合成为单一正标量，供 ``select_aic_candidates`` 在 AIC 质量门未
        通过时挑选“统计误差最小”的候选。
    Raises:
        无显式异常；负值因平方消失，非有限输入传播为 NaN/Inf。
    Notes:
        本函数不做有限性/非负性校验（与 ``omission_penalized_aic`` 的
        严格校验不同），上游若直接把含 NaN 的 SD 传入，结果会含 NaN，
        在 fallback 候选筛选时被 ``np.isfinite`` 排除。
    """
    std_re = np.asarray(std_re, dtype=float)
    std_im = np.asarray(std_im, dtype=float)
    value = np.sqrt(std_re ** 2 + std_im ** 2)
    return float(value) if np.ndim(value) == 0 else value


def select_aic_candidates(values, scores, passing, *, fallback_score=None,
                          raw_chi2=None, positive_dof=None,
                          single_point_index=None):
    """按 fit_bare 契约逐行选择候选（AIC 平均 + fallback）。

    Args:
        values: ``(..., n_candidates)`` 候选值（可为实数或复数）。
        scores: 同形 AIC 分数（仅用于 passing 候选的加权平均）。
        passing: 同形 bool 质量门（通过且值有限才进入加权平均）。
        fallback_score: 同形预计算候选统计误差（完整 bootstrap SD）；
            fallback 时取最小者；``None`` 表示无有限统计误差候选。
        raw_chi2: 同形原始 chi2（fallback 平手与无统计误差时使用）。
        positive_dof: 同形 bool，正自由度候选标记；缺省视为全部为正。
        single_point_index: 模型登记的单点/零自由度诊断候选索引。
    Returns:
        dict，至少含 ``value_quality``、``value_selected``、
        ``quality_accepted``、``selected_available``、``fallback_used``、
        ``fallback_index``、``status``、``weights``。

    详细契约与算法步骤
    ------------------
    * 形状：``values`` 最后一轴为候选轴，前导轴 ``lead_shape = shape[:-1]``
      逐行独立选择。1D 输入（无前导轴）时除 ``weights`` 外所有逐行
      字段返回 Python/NumPy 标量；高维输入返回 ``lead_shape`` 形状的
      ndarray。``weights`` 始终返回完整 ``shape``（每行候选的 AIC 权重）。
    * 广播：``scores``、``passing``、``fallback_score``、``raw_chi2``、
      ``positive_dof`` 均 ``np.broadcast_to`` 到 ``values.shape``；传入
      标量会被复制到全部行/候选。``dtype`` 为
      ``result_type(values.dtype, float64)``，因此复数候选值保留复数，
      实数候选值提升为 float64。
    * **Step 1（质量 AIC 平均）**：候选通过条件为
      ``passing & isfinite(values) & isfinite(scores)``。只要该行至少有
      一个通过候选，就仅在这些通过候选上调用 ``aic_weights`` 计算
      ``w``；``value_quality = sum(w * values)``（非通过项置 0），
      ``value_selected = value_quality``，``quality_accepted=True``、
      ``selected_available=True``、``status='quality_aic'``，并结束该行。
      若权重意外出现 NaN（理论上在有有限项时不会），回退为通过候选
      均匀权重 ``1/n_pass``。
    * **Step 2（统计误差 fallback）**：无通过候选且提供
      ``fallback_score`` 时，候选需满足 ``isfinite(values)` 且
      ``isfinite(fallback_score)``；按字典序
      ``(fallback_score, raw_chi2(非有限记 inf), 候选索引)`` 取最小者，
      ``value_selected`` 为该候选值，标记 ``fallback_used=True``、
      ``fallback_index=best``、``status='fallback_statistical_error'``，
      ``value_quality`` 保持 NaN、``quality_accepted=False``。
    * **Step 3（raw_chi2 fallback）**：无上一步可用候选但提供
      ``raw_chi2`` 时，先取 ``isfinite(values) & isfinite(raw_chi2)``；
      若提供 ``positive_dof``，优先只保留 ``positive_dof=True`` 的候选，
      仅当正自由度候选全部不可用时才尝试登记的单点诊断索引
      （``single_point_index`` 合法且其值有限则直接选中，状态
      ``'fallback_single_point'``）；否则在全 eligible 中按
      ``(raw_chi2, 索引)`` 取最小，状态 ``'fallback_min_chi2'``。
    * **Step 4（单点降级）**：若以上均无结果（或无 raw_chi2），
      检查 ``single_point_index`` 是否在 ``[0, n_candidates)`` 且该候选值
      有限；是则选中并标记 ``status='fallback_single_point'``。
    * **Step 5（无候选）**：最终仍无可用项时，``value_selected`` 保持
      NaN、``selected_available=False``、``fallback_used=False``、
      ``fallback_index=-1``、``status='no_finite_candidate'``。
    * ``weights`` 只在 Step 1 被赋值，所有 fallback 行的权重保持 0。

    Raises:
        ValueError: ``values`` 为 0 维（缺少候选轴）或候选轴长度为 0。
    Notes:
        * ``fallback_index`` 在非 fallback 行保持 -1（包括 quality_aic 行
          与无候选行）；``quality_accepted`` 只在 Step 1 为 True；
          ``selected_available`` 在 Step 1–4 任一成功时为 True。
        * ``status`` 使用定长 Unicode 数组 ``U32``，当前所有标签长度均
          小于 32。
        * 各 fallback 步骤严格按上述优先级短路，不会同时比较不同来源的
          分数；``raw_chi2`` 缺省时在统计误差平手排序中按 0 处理
          （即等价于只看 ``fallback_score, 索引``）。
        * 该函数不做物理门升级：返回的 ``quality_accepted`` 仅表示候选
          通过 ``passing`` 且参与 AIC 平均，调用方仍须结合完整状态门。
    """
    vals = np.asarray(values)
    if vals.ndim == 0:
        raise ValueError("values 至少含候选轴")
    shape = vals.shape
    n_candidates = shape[-1]
    if n_candidates == 0:
        raise ValueError("候选轴不得为空")
    scores = np.broadcast_to(np.asarray(scores, dtype=float), shape)
    passing = np.broadcast_to(np.asarray(passing, dtype=bool), shape)
    if fallback_score is not None:
        fallback_score = np.broadcast_to(
            np.asarray(fallback_score, dtype=float), shape)
    if raw_chi2 is not None:
        raw_chi2 = np.broadcast_to(np.asarray(raw_chi2, dtype=float), shape)
    if positive_dof is not None:
        positive_dof = np.broadcast_to(np.asarray(positive_dof, dtype=bool),
                                       shape)

    # 把前导轴合并为 rows，每个 row 在最后一维 n_candidates 上独立选择；
    # 1D 输入视为 1 行，最后用 _shape 还原为标量。
    rows = int(np.prod(shape[:-1])) if vals.ndim > 1 else 1
    flat_vals = vals.reshape(rows, n_candidates)
    flat_scores = scores.reshape(rows, n_candidates)
    flat_pass = passing.reshape(rows, n_candidates)
    flat_fb = (None if fallback_score is None
               else fallback_score.reshape(rows, n_candidates))
    flat_chi2 = (None if raw_chi2 is None
                 else raw_chi2.reshape(rows, n_candidates))
    flat_dof = (None if positive_dof is None
                else positive_dof.reshape(rows, n_candidates))

    dtype = np.result_type(vals.dtype, np.float64)
    out_quality = np.full(rows, np.nan, dtype=dtype)
    out_selected = np.full(rows, np.nan, dtype=dtype)
    quality_accepted = np.zeros(rows, dtype=bool)
    selected_available = np.zeros(rows, dtype=bool)
    fallback_used = np.zeros(rows, dtype=bool)
    fallback_index = np.full(rows, -1, dtype=np.int64)
    status = np.full(rows, "no_finite_candidate", dtype="U32")
    weights = np.zeros((rows, n_candidates), dtype=float)

    for row in range(rows):
        row_vals = flat_vals[row]
        finite_val = np.isfinite(row_vals)
        # Step 1：通过质量门且值/分数均有限的候选进入 AIC 加权平均。
        row_pass = (flat_pass[row] & finite_val
                    & np.isfinite(flat_scores[row]))
        if np.any(row_pass):
            w = aic_weights(np.where(row_pass, flat_scores[row], np.nan))
            if np.isnan(w).any():
                # 极端数值下权重异常时退回均匀权重，仍只覆盖通过候选。
                w = np.zeros(n_candidates, dtype=float)
                w[row_pass] = 1.0 / float(np.count_nonzero(row_pass))
            weights[row] = w
            out_quality[row] = np.sum(w * np.where(row_pass, row_vals, 0.0))
            out_selected[row] = out_quality[row]
            quality_accepted[row] = True
            selected_available[row] = True
            status[row] = "quality_aic"
            continue

        # Step 2：无质量通过候选时，选预计算统计误差最小者；
        # 平手依次比较 raw_chi2（缺省 0）与候选注册索引。
        if flat_fb is not None:
            fb = flat_fb[row]
            eligible = finite_val & np.isfinite(fb)
            if np.any(eligible):
                # 排序键 (统计误差, raw_chi2, 候选索引)，非有限值统一视为 inf。
                x2 = (flat_chi2[row] if flat_chi2 is not None
                      else np.zeros(n_candidates))
                x2_key = np.where(np.isfinite(x2), x2, np.inf)
                order_key = np.arange(n_candidates, dtype=float)
                lex = np.where(eligible, fb, np.inf)
                candidates = np.flatnonzero(eligible)
                best = min(
                    candidates,
                    key=lambda idx: (float(lex[idx]), float(x2_key[idx]),
                                     float(order_key[idx])))
                out_selected[row] = row_vals[best]
                selected_available[row] = True
                fallback_used[row] = True
                fallback_index[row] = int(best)
                status[row] = "fallback_statistical_error"
                continue

        # Step 3：无统计误差时按 raw_chi2 选有限候选；若提供正自由度
        # 标记，优先仅在正自由度候选中选择，全部不可用时再走单点降级。
        if flat_chi2 is not None:
            x2 = flat_chi2[row]
            eligible = finite_val & np.isfinite(x2)
            if flat_dof is not None:
                positive = eligible & flat_dof[row]
                if np.any(positive):
                    eligible = positive
                else:
                    if single_point_index is not None and 0 <= int(
                            single_point_index) < n_candidates:
                        sp = int(single_point_index)
                        if finite_val[sp]:
                            out_selected[row] = row_vals[sp]
                            selected_available[row] = True
                            fallback_used[row] = True
                            fallback_index[row] = sp
                            status[row] = "fallback_single_point"
                            continue
                    eligible = np.zeros(n_candidates, dtype=bool)
            if np.any(eligible):
                best = min(
                    np.flatnonzero(eligible),
                    key=lambda idx: (float(x2[idx]), float(idx)))
                out_selected[row] = row_vals[best]
                selected_available[row] = True
                fallback_used[row] = True
                fallback_index[row] = int(best)
                status[row] = "fallback_min_chi2"
                continue

        # Step 4/5：最后尝试模型登记的单点/零自由度诊断候选；仍无则报
        # no_finite_candidate（selected 保持 NaN）。
        if (single_point_index is not None
                and 0 <= int(single_point_index) < n_candidates):
            sp = int(single_point_index)
            if finite_val[sp]:
                out_selected[row] = row_vals[sp]
                selected_available[row] = True
                fallback_used[row] = True
                fallback_index[row] = sp
                status[row] = "fallback_single_point"
                continue
        status[row] = "no_finite_candidate"

    lead_shape = shape[:-1]
    # 统一把扁平行结果还原为前导形状；无前导轴时取 0 维标量。
    def _shape(arr):
        return arr.reshape(lead_shape) if lead_shape else arr[0]
    return {
        "value_quality": _shape(out_quality),
        "value_selected": _shape(out_selected),
        "quality_accepted": _shape(quality_accepted),
        "selected_available": _shape(selected_available),
        "fallback_used": _shape(fallback_used),
        "fallback_index": _shape(fallback_index),
        "status": _shape(status),
        "weights": weights.reshape(shape),
    }


# ── adjacent self ratio + physical anchor ───────────────────────────

def anchor_index(z_values, z_cut):
    """最大 ``n_star`` 使 ``z_values[n_star] < z_cut``（严格，点权归固定锚）。

    Args:
        z_values: 一维非空有限实数数组，要求非负且严格递增（表示 z 位移
            网格，单位与上游一致，通常为格点单位 ``a``）。
        z_cut: 严格正的有限阈值（fm 或格点单位须与 ``z_values`` 一致）；
            只比较严格小于。
    Returns:
        int：满足 ``z_values[n] < z_cut`` 的最大下标 ``n``（0 基索引）。
    Raises:
        ValueError: ``z_values`` 非一维/空/含非有限值/非严格递增/含负值，
            或 ``z_cut`` 非有限正数，或没有任何 ``z_values < z_cut``
            （空集合）。
    Notes:
        锚点索引指向“z 仍小于截断”的最后一个可定位点，后续
        ``adjacent_anchor_factors`` 将它作为固定锚；若 ``z_values[0]``
        已 >= z_cut 则无锚可用而报错。
    """
    z = np.asarray(z_values, dtype=float)
    if z.ndim != 1 or z.size == 0 or not np.isfinite(z).all():
        raise ValueError("z_values 必须是非空有限一维数组")
    if np.any(np.diff(z) <= 0.0) or np.any(z < 0.0):
        raise ValueError("z_values 必须非负且严格递增")
    z_cut = _finite_positive("z_cut", z_cut)
    hit = np.flatnonzero(z < z_cut)
    if hit.size == 0:
        raise ValueError("没有满足 z < z_cut 的可用位移")
    return int(hit[-1])


def adjacent_anchor_factors(ratio, anchor):
    """构造 adjacent+anchor 商 ``A_n``（复数逐行相除）。

    ``n=0`` 输出 NaN；``1<=n<=anchor`` 用 ``R_n/R_{n-1}``，
    ``n>anchor`` 用 ``R_n/R_anchor``（锚点恒等自比不进入似然）。

    详细说明
    --------
    Args:
        ratio: 至少一维数组，第 0 轴为 z 索引（其余尾随轴逐元素独立
            计算）；通常为实数或复数比值数组。若为复数，除法保持复数。
        anchor: 非负整数锚点索引，必须 ``< ratio.shape[0]``。
    Returns:
        与 ``ratio`` 同形状的数组，dtype 为
        ``result_type(ratio.dtype, float64)``（复数输入保留复数）；
        ``out[0]`` 恒为 NaN；``1<=n<=anchor`` 时
        ``out[n] = ratio[n] / ratio[n-1]``；``n>anchor`` 时
        ``out[n] = ratio[n] / ratio[anchor]``。逐元素除法在
        ``np.errstate(divide='ignore', invalid='ignore')`` 下进行，
        遇零分母自然得到 NaN/Inf，不主动抛错。
    Raises:
        ValueError: ``ratio`` 维数/首轴长度不足，或 ``anchor`` 为负/
            非整数/bool/超出 z 轴范围。
    Notes:
        * 锚点 ``ratio[anchor]`` 自身作为后续 ``n>anchor`` 的固定分母，
          不会产生 ``R_anchor/R_anchor=1`` 的恒等因子进入似然。
        * ``n=0`` 没有相邻前驱，故保留 NaN；上游重建时 ``M_0`` 必须由
          ``local_amplitude`` 提供，而不是由 ``A_0`` 推出。
    """
    ratio = np.asarray(ratio)
    if ratio.ndim < 1 or ratio.shape[0] < 1:
        raise ValueError("ratio 至少含 z 轴")
    anchor = _integer("anchor", anchor)
    if anchor >= ratio.shape[0]:
        raise ValueError("anchor 超出 z 轴")
    dtype = np.result_type(ratio.dtype, np.float64)
    out = np.full(ratio.shape, np.nan, dtype=dtype)
    # n=0 保留 NaN；anchor 及之前用相邻前驱比值，anchor 之后固定除以锚点。
    with np.errstate(divide="ignore", invalid="ignore"):
        for n in range(1, ratio.shape[0]):
            denominator = ratio[n - 1] if n <= anchor else ratio[anchor]
            out[n] = ratio[n] / denominator
    return out


def reconstruct_adjacent_amplitudes(local_amplitude, factors, anchor):
    """由局部幅度与逐副本因子链重建 ``M_n = M_{n-1} A_n``（n>anchor 固定锚）。

    Args:
        local_amplitude: 局部幅度 ``M_0``；可为标量或尾随轴形状
            （可广播到 ``factors.shape[1:]``）。其 dtype 参与结果类型提升。
        factors: 与 :func:`adjacent_anchor_factors` 输出同形的因子数组，
            第 0 轴为 z；仅使用 ``n>=1`` 项，``factors[0]`` 的内容不参与
            计算（保留接口形状一致）。
        anchor: 非负整数锚点索引，必须 ``< factors.shape[0]``。
    Returns:
        与 ``factors`` 同形状的数组，dtype 为
        ``result_type(factors.dtype, local_amplitude.dtype, float64)``；
        ``out[0] = local_amplitude``（广播到尾随形状），随后：
        ``1<=n<=anchor: out[n] = out[n-1] * factors[n]``（沿链累积），
        ``n>anchor: out[n] = out[anchor] * factors[n]``（以锚点重建，
        避免锚点之后继续累积片段误差/漂移）。所有乘法逐元素，支持复数。
    Raises:
        ValueError: ``factors`` 维数/首轴长度不足，或 ``anchor`` 非法
            （负、非整数、bool、越界）。
    Notes:
        * 重建公式与 ``adjacent_anchor_factors`` 的除法互为逆运算（在
          数值精度内）：给定原始 ratio，``reconstruct(ratio[0], factors,
          anchor)`` 可还原 ratio 序列。
        * ``factors[0]`` 被忽略且输出 ``out[0]`` 被局部幅度覆盖，这与
          ``A_0=NaN`` 的约定一致。
        * 尾随轴若为空（``factors`` 为 1D），``local_amplitude`` 必须
          可广播为标量形状；若提供了非标量 local 但无尾随轴会由
          ``np.broadcast_to`` 抛出 ``ValueError``。
    """
    factors = np.asarray(factors)
    if factors.ndim < 1 or factors.shape[0] < 1:
        raise ValueError("factors 至少含 z 轴")
    anchor = _integer("anchor", anchor)
    if anchor >= factors.shape[0]:
        raise ValueError("anchor 超出 z 轴")
    dtype = np.result_type(factors.dtype, np.asarray(local_amplitude).dtype,
                           np.float64)
    trailing = factors.shape[1:]
    local = np.asarray(local_amplitude, dtype=dtype)
    if trailing:
        local = np.broadcast_to(local, trailing)
    out = np.full(factors.shape, np.nan, dtype=dtype)
    out[0] = local
    # anchor 前沿链累积；anchor 之后以固定锚点重建，防止继续累积误差。
    for n in range(1, factors.shape[0]):
        if n <= anchor:
            out[n] = out[n - 1] * factors[n]
        else:
            out[n] = out[anchor] * factors[n]
    return out


# ── 两态模型与参数计数 ──────────────────────────────────────────────

def symmetric_two_state_ratio(tsep, tau, c0, c1, c2, delta_e):
    """对称展开两态 ratio ``c0 + c1(e^{−δτ}+e^{−δ(T−τ)}) + c2 e^{−δT}``。

    Args:
        tsep: 源-汇分离 ``T``（格点时间单位，可标量或数组）。
        tau: 插入时间 ``τ``（格点时间单位，可标量或数组，与 ``tsep``
            可广播）。
        c0, c1, c2: 幅度参数（实数或复数，可标量/数组，与 T/τ 广播）。
        delta_e: 无量纲能隙 ``δ = a·ΔE/ħc``（格点单位）；由
            ``_finite_positive`` 校验，必须有限且严格为正。
    Returns:
        模型值 ``c0 + c1*(exp(-δ*(T-τ)) + exp(-δ*τ)) + c2*exp(-δ*T)``；
        0 维结果返回 Python/NumPy 标量（``np.asarray(value).item()``），
        否则返回与广播结果同形状的 ndarray。
    Raises:
        ValueError: ``delta_e`` 非有限或 <=0。
    Notes:
        * ``c1`` 项同时含前向传播 ``e^{-δτ}`` 与反向传播
          ``e^{-δ(T-τ)}``，体现周期边界/对称展开的两态贡献；``c2`` 项
          ``e^{-δT}`` 是源汇同处时的指数压低修正。
        * 本函数仅评估模型，不做拟合、有限性检查或参数先验约束；指数
          溢出/下溢由 NumPy 语义传播。
    """
    delta_e = _finite_positive("delta_e", delta_e)
    T = np.asarray(tsep, dtype=float)
    tau = np.asarray(tau, dtype=float)
    value = (np.asarray(c0) + np.asarray(c1) * (
        np.exp(-delta_e * (T - tau)) + np.exp(-delta_e * tau))
        + np.asarray(c2) * np.exp(-delta_e * T))
    return np.asarray(value).item() if np.ndim(value) == 0 else value


def symmetric_two_state_parameter_count(n_z=1, n_components=1,
                                        share_gap_across_z=False):
    """对称展开两态模型参数数（``n_components=2`` 为 Re/Im 联合）。

    Args:
        n_z: z 位移点数，正整数。
        n_components: 每 z 的独立幅度分量数（例如 1 为单一通道，2 为
            Re/Im 联合），正整数。
        share_gap_across_z: 是否跨所有 z 共享同一个能隙 ``δ``。
    Returns:
        int 参数总数：
        * ``share_gap_across_z=False``：每个 z 独立含 3 个幅度参数
          （c0,c1,c2）× ``n_components`` 再加 1 个能隙，总计
          ``n_z * (3*n_components + 1)``；
        * ``share_gap_across_z=True``：跨 z 只计 1 个共享能隙，总计
          ``3*n_z*n_components + 1``。
    Raises:
        ValueError: ``n_z`` 或 ``n_components`` 不是非负整数（含 bool/
            浮点）或小于 1。
    Notes:
        参数数与 :func:`symmetric_two_state_ratio` 的自由度对应：
        ``c0,c1,c2`` 各分量 + ``δ``；共享能隙时跨 z 的 δ 合并为一项。
    """
    n_z = _integer("n_z", n_z)
    n_comp = _integer("n_components", n_components)
    if n_z < 1 or n_comp < 1:
        raise ValueError("n_z 与 n_components 必须为正整数")
    # 共享能隙只计 1 个 δ；否则每个 z 各含一个 δ 与 3*n_comp 个幅度。
    if share_gap_across_z:
        return 3 * n_z * n_comp + 1
    return n_z * (3 * n_comp + 1)


def joint_c2_rational_models(tsep, tau, A0, E0, r_overlap, M, B, D,
                             delta_e):
    """联合 C2 与对称有理两态 ratio（共享 ``r, δ``）。

    返回 ``{"C2": C2(T), "ratio": R(T,τ)}``；分母要求非零。

    详细说明
    --------
    Args:
        tsep: 源-汇分离 ``T``（格点时间单位，标量或数组）。
        tau: 插入时间 ``τ``（格点时间单位，标量或数组）。
        A0: C2 归一化振幅（可广播）。
        E0: 基态能量差（格点单位），必须有限且严格为正。
        r_overlap: 两态重叠参数 ``r``（可广播）；与 ``δ`` 共同进入
            ``denominator = 1 + r*exp(-δT)`` 及 C2 的修正因子。
        M, B, D: ratio 分子的常数项、对称传播项系数和 ``e^{-δT}`` 系数
            （均可广播，支持复数）。
        delta_e: 无量纲能隙 ``δ``（格点单位），必须有限且严格为正。
    Returns:
        dict ``{"C2": c2, "ratio": ratio}``：
        * ``C2(T) = A0 * exp(-E0*T) * (1 + r_overlap*exp(-δT))``；
        * ``ratio(T,τ) = [M + B*(exp(-δτ) + exp(-δ(T-τ))) + D*exp(-δT)]
          / (1 + r_overlap*exp(-δT))``。
        若对应结果为 0 维，则转成 Python 标量；否则为广播后的 ndarray。
        复数输入/参数使 C2/ratio 保持对应复数 dtype。
    Raises:
        ValueError: ``E0`` 或 ``delta_e`` 非有限正数；或某个
            ``denominator == 0`` 或 ``denominator`` 含非有限值。
    Notes:
        * C2 与 ratio 共享同一个 ``r_overlap`` 和 ``delta_e``，这正是
          “联合 C2+有理两态”模型的核心约束：两通道的重叠修正与能隙
          相互关联，从而联合拟合时可同时约束 C2 基态能量与 ratio 的
          激发态污染。
        * ``denominator = 1 + r*exp(-δT)`` 在 ``r=-1`` 且 ``T=0`` 等
          特殊组合下会为零，函数对此显式报错而不是产生 Inf。
        * 不检查 ``M/B/D/A0`` 有限性，非有限值会传播到输出。
    """
    E0 = _finite_positive("E0", E0)
    delta_e = _finite_positive("delta_e", delta_e)
    T = np.asarray(tsep, dtype=float)
    tau = np.asarray(tau, dtype=float)
    A0 = np.asarray(A0)
    r_overlap = np.asarray(r_overlap)
    # 共享重叠修正 exp_dT 与分母 (1 + r*exp(-δT))；C2 与 ratio 共用。
    exp_dT = np.exp(-delta_e * T)
    c2 = A0 * np.exp(-E0 * T) * (1.0 + r_overlap * exp_dT)
    denominator = 1.0 + r_overlap * exp_dT
    if np.any(denominator == 0.0) or not np.isfinite(denominator).all():
        raise ValueError("有理两态 ratio 分母为零或非有限")
    # 对称传播项 B*(e^{-δτ}+e^{-δ(T-τ)}) + D*e^{-δT} 与常数项 M。
    numerator = (np.asarray(M)
                 + np.asarray(B) * (np.exp(-delta_e * tau)
                                    + np.exp(-delta_e * (T - tau)))
                 + np.asarray(D) * exp_dT)
    ratio = numerator / denominator
    if np.ndim(c2) == 0:
        c2 = np.asarray(c2).item()
    if np.ndim(ratio) == 0:
        ratio = np.asarray(ratio).item()
    return {"C2": c2, "ratio": ratio}


def joint_c2_rational_parameter_count(n_components=1, n_z=1,
                                      share_across_z=False):
    """联合 C2+rationa 两态参数数：per-z ``4+3n``，共享 z ``4+3∑n_z``。

    Args:
        n_components: 每 z 的分量数（如 Re/Im 联合为 2），正整数。
        n_z: z 位移点数，正整数。
        share_across_z: 是否跨所有 z 共享分量参数（共享时把各 z 的
            ``n_components`` 合并计数）。
    Returns:
        int：整体 4 个共享参数（``A0, E0, r_overlap, δ）加上幅度参数
        ``M,B,D``：
        * ``share_across_z=False``：每个 z 对应 ``n_components`` 个分量，
          每个分量 3 个参数，总计 ``4 + 3*n_components``（注意此分支
          在源码里未乘 ``n_z``，即返回“每 z”口径的参数数）；
        * ``share_across_z=True``：总计 ``4 + 3*n_components*n_z``。
    Raises:
        ValueError: ``n_components`` 或 ``n_z`` 不是非负整数（含 bool/
            浮点）或小于 1。
    Notes:
        与 :func:`joint_c2_rational_models` 的自由参数一致；调用方在
        非共享分支通常还需按 z 数自行乘以 ``n_z`` 或逐 z 比较秩。
        原 docstring 中 ``rationa`` 拼写为既有文本保留。
    """
    n_comp = _integer("n_components", n_components)
    n_z = _integer("n_z", n_z)
    if n_comp < 1 or n_z < 1:
        raise ValueError("n_components 与 n_z 必须为正整数")
    # 共享 z 时把各 z 的分量合并计入；4 个整体参数 = A0,E0,r_overlap,δ。
    if share_across_z:
        return 4 + 3 * n_comp * n_z
    return 4 + 3 * n_comp


def gap_lattice_from_gev(delta_e_gev, a_fm, hbarc=HBARC_GEV_FM):
    """``δ = a_fm · ΔE_GeV / ħc``。

    Args:
        delta_e_gev: 物理能量差 ``ΔE_GeV``，单位 GeV；有限实数
            （由 ``_finite`` 校验，显式拒绝 bool）。
        a_fm: 格距 ``a``，单位 fm；有限且严格为正。
        hbarc: 换算常数 ``ħc``，单位 GeV·fm，默认 ``HBARC_GEV_FM
            = 0.1973269804``；必须有限且严格为正。
    Returns:
        float，无量纲格点能隙
        ``δ = a_fm * delta_e_gev / hbarc``（同时等于
        ``a[fm] / (ħc/ΔE)[fm]``）。
    Raises:
        ValueError: 任一参数非有限、``a_fm``/``hbarc`` 非正或为 bool。
    Notes:
        与 :func:`gap_gev_from_lattice` 互为数值逆变换；用于将物理
        两态能隙（GeV）转成格点模型参数 ``delta_e``。
    """
    delta_e_gev = _finite("delta_e_gev", delta_e_gev)
    a_fm = _finite_positive("a_fm", a_fm)
    hbarc = _finite_positive("hbarc", hbarc)
    return a_fm * delta_e_gev / hbarc


def gap_gev_from_lattice(delta_lattice, a_fm, hbarc=HBARC_GEV_FM):
    """``ΔE_GeV = δ · ħc / a_fm``。

    Args:
        delta_lattice: 无量纲格点能隙 ``δ``；有限实数（由 ``_finite``
            校验，显式拒绝 bool）。
        a_fm: 格距 ``a``，单位 fm；有限且严格为正。
        hbarc: 换算常数 ``ħc``，单位 GeV·fm，默认 ``HBARC_GEV_FM
            = 0.1973269804``；必须有限且严格为正。
    Returns:
        float，物理能量差 ``ΔE_GeV = delta_lattice * hbarc / a_fm``，
        单位 GeV。
    Raises:
        ValueError: 任一参数非有限、``a_fm``/``hbarc`` 非正或为 bool。
    Notes:
        与 :func:`gap_lattice_from_gev` 互为数值逆变换；结果可能为负
        （若 δ 为负或能量差方向相反），本函数不强制 ΔE 非负。
    """
    delta_lattice = _finite("delta_lattice", delta_lattice)
    a_fm = _finite_positive("a_fm", a_fm)
    hbarc = _finite_positive("hbarc", hbarc)
    return delta_lattice * hbarc / a_fm


__all__ = [
    "HBARC_GEV_FM", "physical_t_separation_interval", "contiguous_t_windows",
    "omission_count", "omission_penalized_aic", "aic_weights",
    "complex_fallback_score", "select_aic_candidates",
    "anchor_index", "adjacent_anchor_factors",
    "reconstruct_adjacent_amplitudes",
    "symmetric_two_state_ratio", "symmetric_two_state_parameter_count",
    "joint_c2_rational_models", "joint_c2_rational_parameter_count",
    "gap_lattice_from_gev", "gap_gev_from_lattice",
]
