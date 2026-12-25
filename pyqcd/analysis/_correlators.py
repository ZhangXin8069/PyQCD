"""
连通关联函数分析编排：meff 与 3pt/2pt 比值（analyze.py 逻辑规范化）
====================================================================

等价实现冻结蒸馏基线 analyze.py 的 Analysis 1/2：

    1. Jackknife 有效质量（cosh/log 型，平台窗 + 误差加权平均 + fallback 窗）
    2. 连通 3pt/2pt 比值 R(τ)（γ₃ 分量，ratio_3pt）

已通过 verify_consistency.py 对照 output_20260802_120104 参考值（0 差异）。

模块定位
--------
本模块位于 ``pyqcd/analysis/``，是连通（connected）关联函数分析的最小
编排层：它不实现底层的重采样、有效质量或三点/两点比值数学，而是把
``_analyse`` 中的 :func:`Jackknife`、:func:`meff` 与 :func:`ratio_3pt`
按冻结蒸馏基线的调用顺序、平台窗约定和误差加权方式串起来，供
``pipeline._steps``、历史 test6 风格工作流及 ``pyqcd.testing`` 回归验证
直接复用。与之并列的 ``_disconnected.py`` / ``_tmd_ratio.py`` 负责不连通
胶子通道，二者共享相同的 GeV 单位与 Jackknife 约定，但计算对象不同。

物理背景与约定
--------------
* 输入两点函数 ``C(t) = <N(t) N̄(0)>`` 以实数通道参与统计（代码在堆叠
  样本时取 ``np.real``）。有效质量使用 lattice spacing ``ALttc``（fm）
  与 ``FM2GEV = ℏc = 0.1973269804 GeV·fm`` 换算到 GeV：
  ``m_eff(t) = (ℏc/a) * meff_type(...)``，因此 ``_analyse.meff`` 返回的
  ``data_mean/data_err`` 单位已是 GeV。
* 质子通道（``particle == 'proton'``）默认使用 ``cosh`` 型有效质量，
  以适配周期边界下的正向/反向传播；π 介子使用 ``log`` 型。
* 动量通道固定为 ``P0``（静止）与 ``P2``（沿某空间轴动量大小 2）。
  ``ANALYSIS_MOMENTA`` 只用于日志中显示物理动量标签（``ml``），不参与
  数值计算；色散参考能量使用离散动量 ``p = 2π * 2 / NX * (ℏc / a)``，
  其中 ``NX=24``、``ALttc=0.1053 fm``，约 0.981 GeV。
* Jackknife 样本轴在 ``np.stack([...])`` 后位于 axis 0
  （``Nconf_axes=0``），时间轴位于 axis 1（``Nt_axes=1``）。误差估计
  全部由 ``_analyse.Jackknife`` / ``meff`` 内部按 delete-one 约定给出。

主要公开 API
------------
:func:`run_meff_jackknife`
    输入按组态存放的连通两点函数字典，输出 proton/pion 的 P0/P2 有效
    质量平台值 ``E0``、误差、色散期望 ``E_exp``、偏差 ``dev`` 及完整的
    ``meff_mean/meff_err``、``corr_mean/corr_err`` 曲线。
:func:`run_3pt_ratio`
    输入连通三点函数与两点函数字典，按 ``γ₃`` 分量（第 4 列，索引 3）
    调用 ``ratio_3pt`` 得到每个强子/动量通道的 ``R(τ)`` 及误差。

数据流与上下游
--------------
上游：``pipeline._steps`` 读入组态数据后构造
``corr_2pt_all[conf_id][key]`` 与 ``corr_3pt_all[conf_id][key]``（原始
numpy/complex 数组），再调用本模块；下游：``run_meff_jackknife`` 的结果
被写入分析产物/报告（例如 ``meff_*_mean.npy``、fit 报告与绘图），
``run_3pt_ratio`` 的 ``R(τ)`` 用于 ``ratio_3pt`` 绘图及后续平台/有效质量
分析。本模块不直接读写文件，也不依赖 ``refer/`` 或 ``pyqcd.testing``。

最小使用示例
------------
>>> corr2 = {1000: {'corr_pp_P0': np.ones(72), 'corr_pp_P2': np.ones(72),
...                  'corr_pion_P0': np.ones(72), 'corr_pion_P2': np.ones(72)}}
>>> res = run_meff_jackknife(corr2, [1000])          # doctest: +SKIP
>>> corr3 = {1000: {'proton_P0_3pt': np.ones((72, 4))}}
>>> r3 = run_3pt_ratio(corr2, corr3, [1000])         # doctest: +SKIP

注意事项与边界
--------------
* 缺失通道：``run_meff_jackknife`` 逐个检查 ``key in corr_2pt_all[conf_ids[0]]``，
  缺失时打印提示并跳过该通道，不会报错；但若 ``conf_ids`` 为空，
  访问 ``conf_ids[0]`` 会抛出 ``IndexError``，调用方须保证至少一个组态。
* 单组态（``Nconf < 2``）时 ``Jackknife`` 会产生全 NaN/退化协方差，
  ``run_meff_jackknife`` 的 mask 因此为空并给出 NaN 平台值；这是统计
  不可辨识的预期行为，调用方不应把 NaN 当作有效物理结果。
* 平台窗：质子先尝试 ``[6, 12)``（``min(NT-2, 12)`` 为上界），π 介子先
  尝试 ``[5, 18)``；若窗口内有效点不足 2 个，回退到 ``[2, 8)``。首个
  窗口只对 ``isfinite(mmean) & merr > 0 & mmean > 0.01`` 的点加权；回退
  窗不再应用 ``> 0.01`` 条件。权重为 ``1/(merr² + 1e-10)``，``E0_err``
  取 ``1/sqrt(Σw)``（误差加权平均的标准误，非 χ² 缩放）。
* 色散检查：P0 期望能量为质子 1.0 GeV、π 介子 0.30 GeV（源码
  ``E_exp = 1.0 if particle == 'proton' else 0.30``）；
  P2 使用 P0 已算出的 ``E0`` 作为质量 ``m0``（若 P0 缺失则回退当前 E0），
  再算 ``E_exp = sqrt(m0² + p_phys²)``；偏差 ``dev = |E0-E_exp|/(E0_err+1e-10)``
  会写入返回字典的 ``dev`` 字段；状态符号（<2 ✓、<4 ⚠、否则 ✗）仅用于
  日志，不写入返回字典。
* ``run_3pt_ratio`` 的 ``t_sep`` 缺省为 ``Ntau - 1``；``s3[:,:,3]`` 直接取
  第 4 个自旋/分量列，若上游三点数据列定义变化需由调用方显式处理，
  本模块不做维度校验以外的转换。
"""
from __future__ import annotations

import numpy as np

from ._analyse import Jackknife, meff, ratio_3pt
from ..pipeline._config import ANALYSIS_MOMENTA, FM2GEV, NX


def run_meff_jackknife(corr_2pt_all, conf_ids, NT=72, ALttc=0.1053,
                       meff_types=None, logger=print):
    """Jackknife 有效质量（analyze.py run_meff_jackknife 等价，含 E_exp/dev）。

    Args:
        corr_2pt_all: {conf_id: {'corr_pp_P0': (Nt,), 'corr_pion_P2': (Nt,), ...}}
        conf_ids: 组态列表
    Returns:
        results: {particle_mom: {'E0', 'E0_err', 'E_exp', 'dev', 'plateau',
                                 'npts', 'meff_mean', 'meff_err', 'corr_mean', 'corr_err'}}

    扩展说明（详细契约）
    --------------------
    对 ``proton`` / ``pion`` 的 ``P0`` / ``P2`` 四个连通两点通道逐通道：
    堆叠组态样本 → delete-one Jackknife → 有效质量曲线 → 固定平台窗内
    按 ``1/(merr²+1e-10)`` 做误差加权平均得到 ``E0``，再与色散期望
    ``E_exp`` 比较，供日志显示状态符号。

    Args:
        corr_2pt_all: 嵌套字典 ``{conf_id: {key: array}}``。``key`` 需包含
            ``'corr_pp_P0'``、``'corr_pp_P2'``、``'corr_pion_P0'``、
            ``'corr_pion_P2'`` 中的任意子集；每个 ``array`` 为两点关联函数
            时间序列，通常形状 ``(Nt,)``，允许复数（内部取 ``np.real``
            后再堆叠）。缺失的 ``key`` 会被跳过而非报错。
        conf_ids: 组态 ID 序列，决定堆叠顺序与样本数 ``Nconf``；至少需
            非空（首元素用于探测通道是否存在）。Python 列表/元组均可。
        NT: 时间格点数，默认 72。用于构造平台窗上界 ``min(NT-2, ...)``
            以及回退窗上界 ``min(8, NT-1)``；应与输入时间轴长度一致。
        ALttc: 格距 ``a``，单位 fm，默认 0.1053。传给 ``meff`` 用于把
            格点单位有效质量换算为 GeV，并用于 P2 色散动量换算。
        meff_types: 可选字典，将 ``'proton'`` / ``'pion'`` 映射到
            ``_analyse.meff`` 的 ``meff_type``（如 ``'cosh'`` / ``'log'``）。
            ``None`` 时取 ``{'proton': 'cosh', 'pion': 'log'}``。
        logger: 可调用日志函数，默认 ``print``；接收单条格式化字符串。

    Returns:
        ``{f'{particle}_{mom}': {...}}``，键为 ``proton_P0`` / ``proton_P2``
        / ``pion_P0`` / ``pion_P2``（仅包含输入存在的通道）。每个值为：
        ``E0``（float，平台加权平均有效质量，GeV）、``E0_err``（float，
        加权平均标准误，GeV）、``E_exp``（float，色散期望能量，GeV）、
        ``dev``（float，``|E0-E_exp|/(E0_err+1e-10)``，单位约 σ）、
        ``plateau``（tuple ``(ps, pe)``，半开时间窗 ``[ps, pe)``）、
        ``npts``（int，窗口内参与加权的点数）、``meff_mean`` / ``meff_err``
        （``_analyse.meff`` 输出的逐时间数组，GeV）、``corr_mean`` /
        ``corr_err``（Jackknife 两点函数均值/误差数组）。

    Raises:
        IndexError: ``conf_ids`` 为空时访问 ``conf_ids[0]`` 触发。
        KeyError: 输入嵌套字典缺少某组态/键的结构（探测阶段检查的是
            ``conf_ids[0]`` 的键，其它组态仍须具备同键，否则 ``stack``
            时抛出）。

    Notes:
        * 通道标签 ``ml`` 仅从 ``ANALYSIS_MOMENTA`` 取值用于日志显示，
          取值失败会抛异常但不影响数值通道定义。
        * 首个平台窗：质子 ``[6, min(NT-2, 12))``，π 介子
          ``[5, min(NT-2, 18))``；mask 条件为
          ``isfinite(mmean) & (merr > 0) & (mmean > 0.01)``。有效点少于
          2 时回退到 ``[2, min(8, NT-1))``，mask 仅保留前两条件。
        * 若回退后仍无有效点，加权和为空，``E0``/``E0_err`` 将为 NaN
          （NumPy 0/0 与 sqrt(inf) 结果），不会主动抛错。
        * 能量单位为 GeV，因为 ``_analyse.meff`` 内已乘 ``FM2GEV/ALttc``。
    """
    if meff_types is None:
        meff_types = {'proton': 'cosh', 'pion': 'log'}
    # 仅分析冻结基线约定的四个连通通道；键名中的 P0/P2 同时用于文件与日志。
    channels = [
        ('proton', 'P0', 'corr_pp_P0'), ('proton', 'P2', 'corr_pp_P2'),
        ('pion', 'P0', 'corr_pion_P0'), ('pion', 'P2', 'corr_pion_P2'),
    ]
    results = {}
    for particle, mom, key in channels:
        # 以第一个组态探测通道存在性；缺失通道跳过，保持历史“部分通道可用”语义。
        if key not in corr_2pt_all[conf_ids[0]]:
            logger(f"{particle} {mom}: 输入缺少 {key} —— 跳过该通道")
            continue
        # 日志用物理动量标签：ANALYSIS_MOMENTA[particle] 的值首项对应 P0，
        # 第二项对应 P2；只影响打印，不参与计算。
        ml = f"P{list(ANALYSIS_MOMENTA[particle].values())[0 if mom == 'P0' else 1]}"
        # 沿新 axis 0 堆叠组态；先取实部（相位/虚部由上游约定处理）。
        stack = np.stack([np.real(corr_2pt_all[cid][key]) for cid in conf_ids])
        # delete-one jackknife：Nconf_axes=0 表示组态轴位于 axis 0。
        jk = Jackknife(stack, Nconf_axes=0)
        # 用 jackknife 样本计算有效质量；meff 内部乘 fm2GeV/ALttc 转为 GeV。
        mf = meff(jk['data_sample'], ALttc, Nconf_axes=0, Nt_axes=1,
                  meff_type=meff_types[particle])
        cmean, cerr = np.real(jk['data_mean']), np.real(jk['data_err'])
        mmean, merr = np.real(mf['data_mean']), np.real(mf['data_err'])

        # 平台窗选择：先尝试物理上较靠后的窗，避免基态污染/短时接触项。
        if particle == 'proton':
            ps, pe = 6, min(NT - 2, 12)
        else:
            ps, pe = 5, min(NT - 2, 18)
        # 要求误差严格为正（保证权重有限）且有效质量大于 0.01 GeV（剔除
        # cosh/log 噪声尾部的近零占位值）。
        mask = np.isfinite(mmean[ps:pe]) & (merr[ps:pe] > 0) & (mmean[ps:pe] > 0.01)
        if np.sum(mask) < 2:
            # 回退窗：更早时间、点数更少，放宽 mmean>0.01 条件；若仍无点，
            # 后续加权结果为 NaN（统计不可辨识）。
            ps, pe = 2, min(8, NT - 1)
            mask = np.isfinite(mmean[ps:pe]) & (merr[ps:pe] > 0)
        # 误差加权平均权重：1/(σ² + 1e-10)，1e-10 防止零误差导致除零。
        w = 1.0 / (merr[ps:pe][mask] ** 2 + 1e-10)
        E0 = float(np.sum(mmean[ps:pe][mask] * w) / np.sum(w))
        # 加权均值的标准误（固定外部权重近似），而非对 E0 再做 Jackknife。
        E0_err = float(1.0 / np.sqrt(np.sum(w)))

        # ── 期望能量与色散检查（与 docker-v20260805 analyze.py 一致）──
        if mom == 'P0':
            # 静止通道只有质量项：质子 1.0 GeV，π 介子 0.30 GeV 作为参考尺度。
            E_exp = 1.0 if particle == 'proton' else 0.30
        else:
            # P2 色散：E = sqrt(m0² + p²)。m0 优先取同一粒子已计算的 P0 E0，
            # 缺少时回退到当前通道 E0（避免 KeyError/NaN 传播）。
            m0 = results.get(f'{particle}_P0', {}).get('E0', E0)
            # 离散动量 p = (2π * 2 / NX) / a，再乘 ℏc 转为 GeV；
            # NX=24、ALttc=0.1053 时约 0.981 GeV。
            p_phys = (2 * np.pi * 2 / NX) * (FM2GEV / ALttc)
            E_exp = np.sqrt(m0 ** 2 + p_phys ** 2)
        # 偏差以 E0_err 为尺度；1e-10 防止 E0_err=0 时除零。状态符号仅用于日志。
        dev = abs(E0 - E_exp) / (E0_err + 1e-10)
        status = '✓' if dev < 2 else ('⚠' if dev < 4 else '✗')

        results[f'{particle}_{mom}'] = {
            'E0': E0, 'E0_err': E0_err, 'E_exp': E_exp, 'dev': dev,
            'plateau': (ps, pe), 'npts': int(np.sum(mask)),
            'meff_mean': mmean, 'meff_err': merr,
            'corr_mean': cmean, 'corr_err': cerr,
        }
        logger(f"{particle} {ml}: E0 = {E0:.4f} ± {E0_err:.4f} GeV  "
               f"(expected {E_exp:.3f}, {status} dev={dev:.1f}σ, "
               f"plateau t∈[{ps},{pe}], {int(np.sum(mask))} pts)")
    return results


def run_3pt_ratio(corr_2pt_all, corr_3pt_all, conf_ids, t_sep=None,
                  NT=72, logger=print):
    """连通 3pt/2pt 比值 R(τ)（analyze.py run_3pt_ratio 等价，γ₃ 分量）。

    Args:
        corr_2pt_all: {conf_id: {'corr_pp_P0': (Nt,), ...}}
        corr_3pt_all: {conf_id: {'proton_P0_3pt': (Ntau, 4), ...}}
    Returns:
        results: {hadron_mom: {'R', 'R_err', 't_sep'}}

    扩展说明（详细契约）
    --------------------
    对 ``proton`` / ``pion`` 的 ``P0`` / ``P2`` 四个通道，取三点函数第 4 列
    （索引 3，即冻结基线约定的 ``γ₃`` 分量）与对应两点函数，先各自做
    delete-one Jackknife，再调用 ``_analyse.ratio_3pt`` 得到噪声抵消后的
    ``R(τ)`` 曲线（初态与末态两点函数相同，因 ``data_2ptF_sample=None``）。

    Args:
        corr_2pt_all: ``{conf_id: {key: array}}``；本函数使用键
            ``'corr_pp_P0'``、``'corr_pp_P2'``、``'corr_pion_P0'``、
            ``'corr_pion_P2'``，数组形状通常 ``(Nt,)``（两点函数时间序列），
            允许复数（取实部）。
        corr_3pt_all: ``{conf_id: {key: array}}``；本函数使用键
            ``'proton_P0_3pt'``、``'proton_P2_3pt'``、``'pion_P0_3pt'``、
            ``'pion_P2_3pt'``，数组形状通常 ``(Ntau, 4)``，第 4 列（``[:, 3]``）
            为 γ₃ 分量。允许复数（取实部）。
        conf_ids: 组态 ID 序列，用于堆叠样本（axis 0）。
        t_sep: 源-汇时间间隔（格点单位）；``None`` 时取
            ``Ntau - 1``（``s3.shape[1] - 1``）。可显式传入覆盖数据集约定。
        NT: 保留参数（当前函数体未使用，仅为与 ``run_meff_jackknife`` 的
            历史签名兼容）。
        logger: 日志函数，默认 ``print``。

    Returns:
        ``{f'{had}_{mom}': {'R': ndarray, 'R_err': ndarray, 't_sep': int}}``。
        ``R`` / ``R_err`` 为 ``ratio_3pt`` 返回的逐 τ 实数均值/误差
        （Jackknife 后的 ``data_mean/data_err``，形状通常 ``(Ntau,)``）；
        ``t_sep`` 为实际使用的源汇分离整数。

    Raises:
        KeyError: 输入字典缺少所需组态/通道键（无缺失跳过逻辑）。
        IndexError: 三点函数数组第二维不足 4 列时 ``[:, 3]`` 触发。

    Notes:
        * ``ratio_3pt`` 的公式（见 ``_analyse.ratio_3pt``）为
          ``C3 / C2(t_sep) * sqrt(C2(t_sep-τ) C2(τ) C2(t_sep) /
          (C2^F(t_sep-τ) C2^I(τ) C2^I(t_sep)))``；因 I=F=同一两点函数，
          根号项在数值上退化，但仍按原函数路径计算以保持基线逐位一致。
        * 非有限值（如短时/长时噪声、t_sep 越界）会自然出现在输出中，
          本函数不做 NaN 填充、截断或状态门。
    """
    # 四个通道与输入键的映射；顺序固定以保持结果字典顺序与基线一致。
    pairs = [
        ('proton', 'P0', 'corr_pp_P0', 'proton_P0_3pt'),
        ('proton', 'P2', 'corr_pp_P2', 'proton_P2_3pt'),
        ('pion', 'P0', 'corr_pion_P0', 'pion_P0_3pt'),
        ('pion', 'P2', 'corr_pion_P2', 'pion_P2_3pt'),
    ]
    results = {}
    for had, mom, k2, k3 in pairs:
        # 取三点函数第 4 列作为 γ₃ 分量；先实部再沿新 axis 0 堆叠组态。
        s3 = np.stack([np.real(corr_3pt_all[cid][k3][:, 3]) for cid in conf_ids])
        s2 = np.stack([np.real(corr_2pt_all[cid][k2]) for cid in conf_ids])
        # 缺省 t_sep = Ntau - 1；Ntau 来自堆叠后三点函数时间轴长度。
        ts = s3.shape[1] - 1 if t_sep is None else t_sep
        jk3 = Jackknife(s3, Nconf_axes=0)
        jk2 = Jackknife(s2, Nconf_axes=0)
        # 三点样本在 axis 1 为 τ，两点样本在 axis 1 为 t_sink；F 端省略即复用 I 端。
        ratio = ratio_3pt(jk3['data_sample'], jk2['data_sample'],
                          data_2ptF_sample=None, t_sep=ts,
                          Nconf_axes=0, tau_axes=1, t_sink_axes=1)
        rm, re_ = np.real(ratio['data_mean']), np.real(ratio['data_err'])
        results[f'{had}_{mom}'] = {'R': rm, 'R_err': re_, 't_sep': ts}
        logger(f"{had} {mom}: R(0..{min(len(rm), ts + 1) - 1}) t_sep={ts}")
    return results
