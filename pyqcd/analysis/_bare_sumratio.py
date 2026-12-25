"""Forward Sumratio-difference plateau fits with replica-local AIC selection.

The ratio input is already projected and vacuum subtracted.  This module only
implements the bare-matrix fit contract: a physical Tmin, per-cut AIC windows,
replica-dependent selection, and a separately labelled minimum-error fallback.

模块定位
--------
``pyqcd/analysis/_bare_sumratio.py`` 是 Sumratio 差分裸矩阵元拟合的
专用实现，位于分析子包的拟合内核层，直接由
``_tmd_ratio.run_disconnected_tmd_ratio``（生成 TMD Sumratio 差分 npz
artifact）与 ``pyqcd.testing.tmd.analyze_full_production`` 调用，契约测试
位于 ``pyqcd/testing/_bare_sumratio_contract.py``。它与 2026-12-25 吸收的
``_bare_fit.py`` 互补：``_bare_fit`` 提供与数据无关的规则/模型计数，
本模块仍专用于 Sumratio 差分（固定 t_min、前向差分的 cut 窗 AIC 与
逐 replica fallback），不读取文件、不 import ``refer/``。

物理背景与公式约定
------------------
* **输入 ratio** 已在上游完成相位投影与真空扣除，形状约定为
  ``ratio_samples: (replica, tsep, tau, *trailing)``、
  ``ratio_original: (tsep, tau, *trailing)``；``tsep``、``tau`` 为格点
  时间单位。``trailing`` 是任意可观测尾随轴（例如 ``(nz, nb)``；也可以
  为空，此时候选数组形状为二维，逐个空 ``channel_index=()`` 处理）。
* **Sumratio**：对每个截止 ``cut``（非负整数）与源-汇时间 ``T``，先在
  τ 方向求和：
  ``S_cut(T, ...)=Σ_{τ=cut}^{T-cut} R(T, τ, ...)``
  （仅当 ``T >= 2*cut`` 且上界合法时计算，否则保持 NaN）；求和由
  ``sumratio_values`` 完成，输出按 ``T`` 的**实际整数值**索引（轴长
  ``max(tseps)+1``），因此稀疏 ``tseps`` 未覆盖的位置也是 NaN。
* **前向差分**：对 ``S`` 沿 tsep 轴取差分
  ``D(T,...)=S(T+1,...) - S(T,...)``，``T=tmin..tmax-1``（``forward_difference``
  输出长度 ``tmax-tmin``）。若比值在平台内近似为常数 ``C``
  （``R(T,τ)≈C``），则 ``S(T)≈(T-2cut+1)C``，从而
  ``D(T)=S(T+1)-S(T)≈C``：差分消去了 τ 求和带来的线性增长，并保留
  绝对归一化，故对 ``D`` 做常数模型拟合得到裸矩阵元 ``M``。
* **常数 GLS 模型**：对每个候选 ``(cut, tmax)``，把对应 trailing 通道的
  ``D`` 样本矩阵（形状 ``(n_sample, n_data)``，``n_data=tmax-tmin``）与
  中心数据向量交给 ``_constant_gls``。样本协方差用 Schaefer–Strimmer
  型相关矩阵收缩估计（见 ``_schaefer_strimmer_covariance``）后再做特征
  分解/SVD 截断（``svdcut=1e-12`` 相对阈值保留正特征模），常数 GLS 闭式
  解为 ``M = 1ᵀ C⁺ d / (1ᵀ C⁺ 1)``（中心值；逐 replica 用同权重作用于
  bootstrap 样本）。自由度 ``dof = effective_rank - 1``，所以
  ``n_data=1`` 时候选仅在 ``allow_zero_dof=True`` 下被评估（否则标记
  ``zero_dof_not_allowed`` 并跳过）。
* **数据点/省略惩罚 AIC**：候选按 ``(cut, tmax)`` 登记，其中
  ``tmax`` 取 ``tmin+1, ..., tsep_max``（对应差分窗最终覆盖到
  ``tmax-1``）；相对最大窗的省略数
  ``omission = tsep_max - tmax``，AIC 分数使用
  ``AIC = chi2 + 2*1 + 2*omission``（源码 ``aic_penalty = 2.0 + 2.0*omission``，
  即单常数参数 k=1 的惩罚加上逐点省略惩罚）。同一 ``(cut, tmax)`` 对
  每个 trailing 通道独立评估，候选权重为
  ``exp(-(AIC-min)/2)`` 在**同一 cut 内**对通过质量门的窗口归一化。
* **质量门与 fallback**：
  - 中心候选通过条件（`_row_quality`）：``chi2`` 有限、``dof>0``、
    上尾概率 ``Q = P(χ²_dof > chi2) >= q_min``（默认 0.01）且
    ``chi2/dof <= chi2_dof_max``（默认 3.0）。逐 replica 的成功条件是
    对该 replica 的 ``chi2_boot`` 同样满足上述门；候选的
    ``bootstrap_success_fraction = mean(replica_passing)`；
    ``eligible = passing & (success >= bootstrap_min_success)``（默认 0.90）。
  - 中心与逐 replica 选择**相互独立**：某 cut 中心候选失败不会阻止该
    cut 在 replica 中被使用（源码显式注释）。在每个 cut 内，通过的候选
    （中心：``eligible``；replica：以该 replica 的 ``chi2_boot`` 质量门与
    有限值/有限 ``AIC_boot`` 判定，未复用中心 ``eligible``）按 AIC 权重
    加权平均得到该 cut 的均值；中心/逐 replica 再对所有有可用结果的 cut
    做**等权平均**得到最终 ``M`` / ``M_boot``，并记录 ``usable_cut_count``。
  - 若中心某通道无任何 quality cut，则对该通道走 fallback：在全 cut×window
    候选中要求 ``value`` 有限（且默认要求 ``dof>0``），优先取预计算候选
    统计误差（bootstrap finite 样本的 ``std(ddof=1)``）有限者中最小；
    若均无有限误差，则取原始 ``chi2`` 最小者；平手依次按 ``(error, chi2,
    cut_index, window_index)`` 排序（无有限误差时 error 为 NaN，元组
    比较保持首个候选，实际见源码 key）。fallback 状态标签显式记录
    ``minimum_candidate_statistical_error`` 或
    ``minimum_chi2_no_finite_error``，若候选 ``dof<=0`` 再加
    ``zero_dof_`` 前缀；逐 replica 缺失时用同一规则从 ``candidate_boot``
    中选取并记录到 ``fallback_used``/``fallback_status``（行 0=central，
    行 1..nboot=replica）。
  - ``estimate_available = 有限 selected & 全部 replica 有限``；
    ``statistical_error`` 仅在全部 replica 的 trail 组合都有限时取
    ``np.std(M_boot, axis=0, ddof=1)``，否则整体 NaN；它与
    ``filled_statistical_error`` 同值。``M_quality`` / ``M_boot_quality``
    仅保留 quality 通过部分，``M_filled`` / ``M_boot_filled`` 保留含
    fallback 的填充值（本函数不做额外 NaN 替换，名称沿用历史接口）。

主要公开 API
------------
* :func:`physical_tmin` — 由格距与物理阈值求整数 ``Tmin=floor(threshold/a)+1``。
* :func:`sumratio_values` — 沿 τ 方向按 ``cut`` 做区间求和，输出按 tsep
  实际值索引的 NaN 填充数组。
* :func:`forward_difference` — 对 sumratio 沿 tsep 轴做前向差分
  ``D(T)=S(T+1)-S(T)``。
* :func:`fit_forward_sumratio_difference` — 全候选 GLS 常数拟合 + AIC
  加权 + 独立 replica 选择 + 带状态标签的 fallback，返回完整诊断字典。
内部辅助：``_schaefer_strimmer_covariance``（收缩协方差估计）、
``_constant_gls``（正则化 GLS 常数拟合与 bootstrap χ²）、``_q_value``
（χ² 上尾概率）、``_row_quality``（Q 与 χ²/dof 联合质量门）、
``_weighted_average``（AIC 权重加权平均，空行 NaN）。

数据流与上下游
--------------
上游：``_tmd_ratio.run_disconnected_tmd_ratio`` 在完成逐 (z,b) 拟合后
取 ``tsep_limit=min(sumratio_tsep_max, dt_max-1)``、``tmin=physical_tmin(
a_fm, sumratio_threshold_fm)``、合法 cuts 调用本模块，并把结果连同元数据
保存为 ``sumratio_difference_<momentum>.npz``；`analyze_full_production`
同样直接调用。下游：工作流/报告读取 ``M``、``M_boot``、``statistical_error``、
``quality_accepted``、``fallback_used/status`` 与候选表；本模块返回 dict
本身不含 ``physical_result_status``，由上层 ``_tmd_ratio.plot_tmd_c0``
根据 ``quality_accepted & estimate_available & ~central_fallback_used``
标注为 unverified（否则 unsupported），强调局部平台一致不等于物理验收。本模块不读写文件、不画图，所有输入须为 numpy 数组或可转
数组对象（内部 ``np.asarray``），不依赖 torch/cupy 或 HDF5。

最小使用示例
------------
>>> rng = np.random.default_rng(1)
>>> samples = np.full((40, 16, 16, 1, 1), np.nan)
>>> orig = np.full((16, 16, 1, 1), np.nan)
>>> for t in range(16):
...     for tau in range(t + 1):
...         samples[:, t, tau] = 2.0 + rng.normal(0, 0.01, (40, 1, 1))
...         orig[t, tau] = 2.0
>>> tmin = physical_tmin(0.1053, 0.6)          # -> 6
>>> out = fit_forward_sumratio_difference(
...     samples, orig, tmin=tmin, cuts=(1, 2, 3), tsep_max=14)
>>> out["M"].shape
(1, 1)
>>> float(out["M"][0, 0])  # doctest: +SKIP
2.0

注意事项与边界
--------------
* 输入 ``ratio_samples`` 必须至少三维，``ratio_original.shape`` 必须严格
  等于 ``ratio_samples.shape[1:]``，否则 ``ValueError``；``tmin<0`` 或
  ``tsep_max <= tmin+1``（不足一个差分窗）或 ``tsep_max >= tsep 轴长``
  抛 ``ValueError``；``cuts`` 自动排序去重，空或首项（排序后最小值）为负
  抛 ``ValueError``。
* ``physical_tmin`` 只做 ``floor(threshold/a)+1`` 并校验有限正数，**没有**
  ``_bare_fit.physical_t_separation_interval`` 那样的逐点浮点边界修正或
  上界；二者用途不同，不得互换。
* ``sumratio_values`` 的 ``tsep_axis`` 只能是 0 或 1，且假设 tau 轴紧随
  ``tsep_axis`` 之后（即 ``tsep_axis+1``）；输出 tsep 轴长为
  ``max(tseps)+1``，未被 ``tseps`` 覆盖的 T 保持 NaN。若 ``tsep < 2*cut``
  或 ``upper=tsep-cut >= values.shape[tsep_axis]`` 该 T 被跳过（NaN）。
  ``tseps`` 必须是非负整型一维非空数组（不检查重复；重复会覆盖同位置）。
* ``forward_difference`` 要求 ``0 <= tmin < tmax`` 且
  ``tmax < sumratio.shape[tsep_axis]``（否则抛 ``ValueError``）；
  ``tsep_axis`` 仅支持 0/1，返回与输入同尾随形状、tsep 长度
  ``tmax-tmin`` 的数组；不做 NaN 填充/插值。
* 缺失/全非有限候选会保留在候选数组中但被质量门和 fallback 有限性过滤；
  若中心与某 replica 均无有限候选，则对应 ``selected``/``selected_boot``
  为 NaN、``fallback_used`` 为 False、状态为 ``no_finite_candidate``、
  ``estimate_available`` 整体 False。``central_fallback_used`` 等取自
  ``fallback[0]``；``fallback_status`` 与 ``fallback_candidate_index``
  第一维长度为 ``nboot+1``（0 给 central，1..nboot 给 replica）。
* ``candidate_error`` 在候选 bootstrap finite 样本少于 2 个时保持 NaN；
  ``statistical_error`` 的 ``ddof=1`` 在 ``nboot==1`` 时也会得到 NaN（并
  可能触发 NumPy 警告）；这些属于统计量不足的边界，不是错误。
* 本模块不计算/不改变 ``physical_result_status``，也不对 ``M`` 做物理
  验收；调用方须按上层状态门与 ``diagnostic_only`` 约定解释结果。
"""
from __future__ import annotations

import numpy as np


def physical_tmin(a_fm, threshold_fm=0.6):
    """Return the smallest integer T with ``T*a_fm > threshold_fm``.

    Args:
        a_fm: 格距 ``a``，单位 fm；转为 float 后必须有限且严格为正。
        threshold_fm: 物理时间阈值，单位 fm，默认 0.6；转为 float 后
            必须有限且严格为正（不允许 0 或负数）。
    Returns:
        int：``floor(threshold_fm / a_fm) + 1``，即满足
        ``T*a_fm > threshold_fm`` 的最小非负整数格点时间。由于
        ``threshold_fm>0``，返回值总 >=1。
    Raises:
        ValueError: 任一参数非有限、``a_fm<=0`` 或 ``threshold_fm<=0``。
    Notes:
        与 ``_bare_fit.physical_t_separation_interval`` 不同：此处只做
        一次 ``floor+1``，没有逐点浮点边界修正，也没有上界参数；在
        ``threshold/a`` 恰为整数时 ``floor+1`` 仍正确实现“严格大于”。
        例：``physical_tmin(0.1050)=6``、``physical_tmin(0.0897)=7``、
        ``physical_tmin(0.0775)=8``（契约测试锁定）。
    """
    a_fm = float(a_fm)
    threshold_fm = float(threshold_fm)
    if not np.isfinite(a_fm) or a_fm <= 0.0:
        raise ValueError("a_fm must be finite and positive")
    if not np.isfinite(threshold_fm) or threshold_fm <= 0.0:
        raise ValueError("threshold_fm must be finite and positive")
    # 严格大于阈值的最小整数 T：floor(threshold/a)+1（threshold 恰为整数倍也 +1）。
    return int(np.floor(threshold_fm / a_fm) + 1)


def sumratio_values(ratio, cut, tseps, tsep_axis=0):
    """Sum ``R(T,tau)`` over ``cut <= tau <= T-cut`` for each T.

    Args:
        ratio: 至少二维的比值数组。第 ``tsep_axis`` 轴为 ``T``，紧邻其后的
            ``tsep_axis+1`` 轴为 ``τ``；其余前导/尾随轴原样保留。可含
            复数（dtype 经 ``result_type(values.dtype, float64)`` 保留）。
        cut: 非负整数插入截断（bool/np.bool_ 拒绝）；对每个 ``T`` 对 τ
            求区间 ``[cut, T-cut]`` 的普通和（未做平均/归一化）。
        tseps: 一维非空非负整数数组，列出要计算的 ``T`` 值；必须为整型
            dtype（``kind in 'iu'``），不要求连续或排序。输出 tsep 轴长度
            取 ``max(tseps)+1``，因此用实际 T 值定位结果。
        tsep_axis: 只能是 0 或 1；其它值或越界抛 ``ValueError``。
    Returns:
        与输入同 dtype 提升结果的 ndarray：
        * ``tsep_axis=0``：形状 ``(max(tseps)+1,) + ratio.shape[2:]``；
          ``out[t] = sum(ratio[t, cut:t-cut+1], axis=0)``（对每个在
          ``tseps`` 中且满足条件的 t）；
        * ``tsep_axis=1``：形状 ``(ratio.shape[0], max(tseps)+1) +
          ratio.shape[3:]``；``out[:, t] = sum(ratio[:, t,
          cut:t-cut+1], axis=1)``。
        所有未计算/非法位置初始化为 NaN（``np.full(..., np.nan)``，
        dtype 为结果类型；复数输入则 NaN 为复数 NaN）。
    Raises:
        ValueError: ``ratio`` 维数<2；``tsep_axis`` 非非负整数/bool/
            越界/非 0,1；``cut`` 非非负整数/bool；``tseps`` 非一维/空/
            含负值或非整型；均按源码显式校验抛 ``ValueError``。
    Notes:
        * 条件 ``if tsep < 2*cut or upper >= ratio.shape[tsep_axis]: continue``
          （``upper=tsep-cut``）跳过非法/越界 T；被跳过的 T 保持 NaN。
          注意越界检查用的是 ``ratio.shape[tsep_axis]``（tsep 轴长度），
          且没有单独检查 ``tsep`` 是否落在 tsep 轴长度内——调用方应保证
          ``tseps`` 与输入轴尺寸一致（T 过大会由索引抛 ``IndexError``）。
        * 源文档 SQL 式摘要：对每个 T 求和 ``cut <= tau <= T-cut``；τ
          轴与 tsep 轴必须相邻（本函数不接收单独 tau 轴参数）。
        * 输出按 ``int(tsep)`` 写入；重复 tseps 后写覆盖前写，未在 tseps
          中的 T 为 NaN。
    """
    values = np.asarray(ratio)
    # 至少需 (tsep,tau) 两轴；tau 轴约定紧跟 tsep_axis 之后。
    if values.ndim < 2:
        raise ValueError("ratio must have at least (tsep,tau) axes")
    if isinstance(tsep_axis, (bool, np.bool_)) or not isinstance(
            tsep_axis, (int, np.integer)):
        raise ValueError("tsep_axis must be a non-negative integer")
    tsep_axis = int(tsep_axis)
    if tsep_axis < 0 or tsep_axis + 1 >= values.ndim:
        raise ValueError("tsep_axis or its tau axis is out of bounds")
    if isinstance(cut, (bool, np.bool_)) or not isinstance(
            cut, (int, np.integer)) or cut < 0:
        raise ValueError("cut must be a non-negative integer")
    tseps = np.asarray(tseps)
    if tseps.ndim != 1 or tseps.size == 0:
        raise ValueError("tseps must be a non-empty one-dimensional array")
    if tseps.dtype.kind not in "iu" or np.any(tseps < 0):
        raise ValueError("tseps must contain non-negative integers")
    dtype = np.result_type(values.dtype, np.float64)
    # 输出 tsep 轴长按 max(tseps)+1，便于用实际 T 值直接索引；未覆盖 T 保持 NaN。
    output_tsep_size = int(np.max(tseps)) + 1
    if tsep_axis == 0:
        out = np.full(
            (output_tsep_size,) + values.shape[2:], np.nan, dtype=dtype)
    elif tsep_axis == 1:
        out = np.full(
            (values.shape[0], output_tsep_size) + values.shape[3:],
            np.nan, dtype=dtype)
    else:
        raise ValueError("only tsep_axis=0 or 1 is supported")
    for index, tsep in enumerate(tseps):
        upper = int(tsep) - int(cut)
        # 仅在 τ 区间 [cut, T-cut] 合法（T>=2cut）且上界未超出轴时求和。
        if int(tsep) < 2 * int(cut) or upper >= values.shape[tsep_axis]:
            continue
        # 对 τ 轴切片求和（包含 upper，所以切片终点 upper+1）；其余轴保留。
        if tsep_axis == 0:
            out[int(tsep)] = np.sum(
                values[int(tsep), int(cut):upper + 1], axis=0)
        else:
            out[:, int(tsep)] = np.sum(
                values[:, int(tsep), int(cut):upper + 1], axis=1)
    return out


def forward_difference(sumratio, tmin, tmax, tsep_axis=0):
    """Return ``D(T)=S(T+1)-S(T)`` for ``T=tmin..tmax-1``.

    Args:
        sumratio: 至少含 tsep 轴的数组，通常为 :func:`sumratio_values`
            的输出（包含 NaN 填充位置）；第 ``tsep_axis`` 轴为 ``T``。
        tmin: 起始 T（含），源码 ``int(tmin)`` 转换（未显式拒绝 bool）。
        tmax: 结束上界（不含），源码 ``int(tmax)`` 转换；输出覆盖
            ``T=tmin,...,tmax-1``，因此要求 ``tmax > tmin``。
        tsep_axis: 可为 0 或 1；其它非负轴若在范围内也会在最后一步
            ``raise ValueError("only tsep_axis=0 or 1 is supported")``。
    Returns:
        与 ``sumratio`` 同尾随形状、tsep 轴长度为 ``tmax-tmin`` 的数组：
        * ``tsep_axis=0``：``values[tmin+1:tmax+1] - values[tmin:tmax]``；
        * ``tsep_axis=1``：``values[:, tmin+1:tmax+1] - values[:, tmin:tmax]``。
        逐元素相减，NaN 传播。
    Raises:
        ValueError: ``tmin < 0`` 或 ``tmax <= tmin``；``tsep_axis`` 越界；
            ``tmax >= sumratio.shape[tsep_axis]``（取 tmax+1 会越界）；
            或 ``tsep_axis`` 不是 0/1。
    Notes:
        * 公式与用法：若 S 为平台常数（在 tsep 平台区），D 理论上为 0
          或仅含噪声；本模块的 ``fit_forward_sumratio_difference`` 实际
          拟合对象是 D 的常数偏移，以保留绝对归一化（见模块 docstring）。
        * 不使用 ``np.roll``/周期回绕；切片直接截取 ``tmin..tmax``，越界
          由显式检查拒绝。
        * 不检查 ``sumratio`` 的 NaN 位置或 dtype；返回值 dtype 由输入
          ufunc 结果决定（整数相减仍整数，NaN 区域若手动有则浮点）。
    """
    values = np.asarray(sumratio)
    tmin = int(tmin)
    tmax = int(tmax)
    tsep_axis = int(tsep_axis)
    if tmin < 0 or tmax <= tmin:
        raise ValueError("require 0 <= tmin < tmax")
    if tsep_axis < 0 or tsep_axis >= values.ndim:
        raise ValueError("tsep_axis is out of bounds")
    if tmax >= values.shape[tsep_axis]:
        raise ValueError("tmax exceeds the summed-ratio tsep axis")
    # D(T)=S(T+1)-S(T)，输出对应 T=tmin..tmax-1；非周期切片，不回绕。
    if tsep_axis == 0:
        return values[tmin + 1:tmax + 1] - values[tmin:tmax]
    if tsep_axis == 1:
        return values[:, tmin + 1:tmax + 1] - values[:, tmin:tmax]
    raise ValueError("only tsep_axis=0 or 1 is supported")


def _schaefer_strimmer_covariance(samples, *, relative_jitter=1e-12,
                                  absolute_jitter=1e-18):
    """Schaefer–Strimmer 型收缩协方差估计 + 对角 jitter。

    计算候选通道间样本协方差（``ddof=1``），再在相关矩阵尺度做解析
    收缩强度估计，返回收缩后的协方差与收缩强度，用于 ``_constant_gls``
    的正定化/正则化。注意本函数拒绝任何样本方差为 0 的常数列候选。

    Args:
        samples: 形状 ``(n_sample, ndata)`` 的 float 数组；要求
            ``n_sample >= 2``、``ndata >= 1`` 且全部有限。
        relative_jitter: 对角绝对 jitter 的相对部分（相对协方差对角
            最大绝对值或 1.0）；默认 ``1e-12``。
        absolute_jitter: 对角绝对 jitter 的常数部分；默认 ``1e-18``。
    Returns:
        tuple ``(covariance, shrinkage)``：
        * ``covariance``：形状 ``(ndata, ndata)`` 的 float64 对称矩阵，
          为收缩后相关矩阵按原标准差重标定并加对角 jitter；
        * ``shrinkage``：``float`` 收缩强度（0 到 1），由
          ``sum(((1 - off_diag**2)**2)/(n_sample-1)) / sum(off_diag**2)``
          截断到 ``[0,1]``；若 ``sum(off_diag**2)==0``（相关矩阵已是
          单位阵）取 0。
    Raises:
        ValueError: 输入非二维、样本数<2、ndata<1、含非有限值，或任一对角
            样本方差 <=0（"every candidate must have positive sample variance"）。
    Notes:
        * 步骤：中心化 → 样本协方差 ``centered.T @ centered/(n-1)`` →
          由标准差得到相关矩阵并对称化 → 计算 Schaefer–Strimmer 收缩
          强度 → 向单位阵收缩 → 乘回标准差 → 加对角 jitter。
        * 相关矩阵用 ``off_diagonal = correlation - I`` 计算强度；
          ``numerator`` 中除以 ``max(n-1,1)``，但样本数已在入口保证>=2。
        * jitter 为 ``relative_jitter * max(max(abs(diag)), 1.0) +
          absolute_jitter``，只加在对角线，用于防止后续特征分解退化。
    """
    values = np.asarray(samples, dtype=float)
    # 行=样本、列=数据点；要求至少两个样本和一个数据点。
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("samples must have shape (n>=2,ndata)")
    if not np.isfinite(values).all():
        raise ValueError("samples must be finite")
    # ddof=1 样本协方差，对样本轴（行）中心化。
    centered = values - values.mean(axis=0)
    covariance = centered.T @ centered / (values.shape[0] - 1)
    diagonal = np.diag(covariance).copy()
    # 常数/退化数据点方差为 0 会破坏相关矩阵与 GLS 权重，直接拒绝。
    if np.any(diagonal <= 0.0):
        raise ValueError("every candidate must have positive sample variance")
    # 转成相关矩阵（对称化以消除浮点非对称），再估计 Schaefer–Strimmer 收缩强度。
    scale = np.sqrt(diagonal)
    correlation = covariance / scale[:, None] / scale[None, :]
    correlation = (correlation + correlation.T) * 0.5
    off_diagonal = correlation - np.eye(correlation.shape[0])
    numerator = float(np.sum(((1.0 - off_diagonal ** 2) ** 2)
                             / max(values.shape[0] - 1, 1)))
    denominator = float(np.sum(off_diagonal ** 2))
    shrinkage = 0.0 if denominator == 0.0 else min(
        1.0, max(0.0, numerator / denominator))
    # 向单位阵收缩后，用原标准差恢复协方差尺度，最后加对角 jitter 保证正定。
    shrunk = (1.0 - shrinkage) * correlation
    shrunk += shrinkage * np.eye(correlation.shape[0])
    covariance = shrunk * scale[:, None] * scale[None, :]
    covariance += np.eye(covariance.shape[0]) * (
        relative_jitter * max(float(np.max(np.abs(diagonal))), 1.0)
        + absolute_jitter)
    return covariance, shrinkage


def _constant_gls(samples, central, *, svdcut=1e-12,
                  relative_jitter=1e-12, absolute_jitter=1e-18):
    """收缩正则化协方差下的常数模型 GLS 拟合与逐样本 χ²。

    对候选窗口的差分数据拟合常数 ``M``：用
    :func:`_schaefer_strimmer_covariance` 估计协方差并加 jitter，随后
    特征分解并按 ``svdcut`` 相对阈值保留正特征模，构造截断逆
    ``C⁺ = Σ_{λ>svdcut·λ_max} v vᵀ/λ``，得到 GLS 权重
    ``w = C⁺1/(1ᵀC⁺1)`` 与 ``M = wᵀ d``。逐 bootstrap 样本用相同权重
    计算 ``M_boot``，并计算每个样本围绕其自身加权均值的 χ²（``chi2_boot``）。

    Args:
        samples: 形状 ``(n_sample, ndata)`` 的样本数据（bootstrap
            replicas）；每行一个 replica，每列一个时间/数据点。需全部有限。
        central: 形状 ``(ndata,)`` 的中心（original）数据向量；需有限。
        svdcut: 特征值保留相对阈值（默认 ``1e-12``）；仅保留
            ``eig > svdcut * max(eig_max, 0)`` 的模，否则抛错。
        relative_jitter / absolute_jitter: 传给
            ``_schaefer_strimmer_covariance`` 的对角 jitter 参数。
    Returns:
        dict：``value``（中心数据 GLS 常数估计）、``value_boot``
        （形状 ``(n_sample,)``，逐 replica 的 GLS 常数）、``chi2``
        （中心残差 ``d-M`` 的逆协方差二次型，未除 dof）、``chi2_boot``
        （形状 ``(n_sample,)``；``dof>0`` 时用每 replica 自身残差
        ``samples_b - value_boot_b`` 计算的二次型，``dof<=0`` 时全 NaN）、
        ``dof``（``effective_rank - 1``）、``sample_rank``（原始样本矩阵
        去均值后按绝对容差 ``tol=1e-12`` 的 ``matrix_rank``）、
        ``effective_rank``（保留的特征模数）、``condition_number``
        （保留特征值的最大/最小比；只有 1 个模时为 ``inf``）、
        ``shrinkage``（收缩强度）。
    Raises:
        ValueError: samples/central 轴不匹配或非有限；协方差非正定
            （最小特征值 < ``-1e-10*max(maxeig,1)``）；保留特征模数为 0；
            法矩阵分母 ``1ᵀC⁺1`` 非有限或 <=0。
        np.linalg.LinAlgError: 特征分解失败（数值异常）由 NumPy 抛出。
    Notes:
        * 这里的 ``svdcut`` 作用在**特征值相对最大特征值**上（''>'' 截断），
          与 ``_fitter`` 中正 svdcut 抬升相关矩阵本征值的语义不同；因
          本函数不用 lsqfit。
        * ``chi2`` 为原始二次型，不含 ``1/(ndata-1)``；上层
          ``_row_quality`` 用 ``chi2/dof`` 与 ``chi2`` 的 Q 值做门检。
        * ``chi2_boot`` 使用每个 replica 自己的 GLS 均值，因此衡量的是
          该 replica 内部对常数模型的拟合质量，不包含 replica 间散布。
        * ``value_boot`` 与 ``samples @ fit_weights`` 相同，
          ``fit_weights`` 各分量之和为 1（因为分母为 ``1ᵀC⁺1``）；因此
          ``value`` 是各数据点的加权平均，保留绝对归一化。
    """
    samples = np.asarray(samples, dtype=float)
    central = np.asarray(central, dtype=float)
    if samples.ndim != 2 or central.shape != (samples.shape[1],):
        raise ValueError("samples/central axes do not match")
    if not np.isfinite(samples).all() or not np.isfinite(central).all():
        raise ValueError("constant GLS requires finite samples and central data")
    # 先做收缩协方差估计，再按特征值相对阈值截断构造伪逆 C⁺。
    covariance, shrinkage = _schaefer_strimmer_covariance(
        samples, relative_jitter=relative_jitter,
        absolute_jitter=absolute_jitter)
    eig, vec = np.linalg.eigh(covariance)
    if eig[0] < -1e-10 * max(float(eig[-1]), 1.0):
        raise ValueError("candidate covariance is not positive semidefinite")
    keep = eig > float(svdcut) * max(float(eig[-1]), 0.0)
    rank = int(np.count_nonzero(keep))
    if rank < 1:
        raise ValueError("regularized covariance has no retained mode")
    # C⁺ = V_keep diag(1/λ_keep) V_keepᵀ；Σ_keep 逆不依赖被丢弃的零/负小模。
    inverse = (vec[:, keep] / eig[keep]) @ vec[:, keep].T
    one = np.ones(central.size, dtype=float)
    weights = inverse @ one
    denominator = float(one @ weights)
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("constant GLS normal matrix is invalid")
    # 常数 GLS 权重归一化（1ᵀw=1）：M = wᵀd，保证绝对归一化不丢失。
    fit_weights = weights / denominator
    values_boot = samples @ fit_weights
    residual = central - float(central @ fit_weights)
    chi2 = float(residual @ inverse @ residual)
    dof = rank - 1
    return {
        "value": float(central @ fit_weights),
        "value_boot": values_boot,
        "chi2": chi2,
        "chi2_boot": (
            np.einsum("bi,ij,bj->b", samples - values_boot[:, None],
                      inverse, samples - values_boot[:, None], optimize=True)
            if dof > 0 else np.full(samples.shape[0], np.nan)),
        "dof": dof,
        "sample_rank": int(np.linalg.matrix_rank(
            samples - samples.mean(axis=0), tol=1e-12)),
        "effective_rank": rank,
        "condition_number": (
            float(eig[keep][-1] / eig[keep][0])
            if np.count_nonzero(keep) > 1 else np.inf),
        "shrinkage": shrinkage,
    }


def _q_value(chi2, dof):
    """χ² 上尾概率 ``P(χ²_dof > chi2)``（不可计算位置为 NaN）。

    Args:
        chi2: 标量或数组的 χ² 值（转 float）；对自身与 dof 广播。
        dof: 自由度（标量或可广播数组）；只有 ``dof>0`` 且 chi2 有限的
            位置才计算。
    Returns:
        float（0 维输入）或与广播形状相同的 ndarray；有效位置为
        ``scipy.stats.chi2.sf(chi2, dof)``（上尾生存函数，越大表示与
        模型越相容），其余（非有限 chi2 或 dof<=0）为 NaN。
    Raises:
        ImportError: 运行环境缺少 SciPy 时导入 ``scipy.stats.chi2`` 失败。
    Notes:
        在 ``fit_forward_sumratio_difference`` 中用于 ``_row_quality`` 的
        ``Q >= q_min`` 质量门；该函数内部按有限 mask 只对有效位置调用
        SciPy，避免无效参数污染。
    """
    values = np.asarray(chi2, dtype=float)
    dof_values = np.asarray(dof)
    values, dof_values = np.broadcast_arrays(values, dof_values)
    result = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values) & (dof_values > 0)
    if not np.any(finite):
        return result[()] if result.ndim == 0 else result
    # 仅对有效位置调用 SciPy 的 χ² 上尾生存函数 sf=P(X>chi2)。
    from scipy.stats import chi2 as chi2_distribution
    result[finite] = chi2_distribution.sf(
        values[finite], dof_values[finite])
    return result[()] if result.ndim == 0 else result


def _row_quality(chi2, dof, q_min, chi2_dof_max):
    """计算逐元素候选质量门及对应 Q 值。

    Args:
        chi2: χ² 标量/数组（float 化）。
        dof: 自由度（标量/可广播）；只有 ``dof>0`` 的位置可能通过。
        q_min: χ² 上尾概率下限（例如 0.01）。
        chi2_dof_max: ``chi2 / max(dof,1)`` 上限（例如 3.0）。
    Returns:
        tuple ``(passing, q_value)``：
        * ``passing``：与广播形状相同的 bool 数组，条件为
          ``np.isfinite(chi2) & (dof > 0) & (q_value >= q_min) &
          (chi2 / np.maximum(dof, 1) <= chi2_dof_max)``；
        * ``q_value``：``_q_value(chi2, dof)`` 的结果（0 维/数组形状）。
    Raises:
        无显式；``_q_value`` 的 SciPy 导入/计算异常传播。
    Notes:
        ``chi2/dof`` 中用 ``maximum(dof,1)`` 防止 dof=0 除零，但 passing
        已要求 dof>0，所以仅影响中间值计算。``chi2` 或 dof 含 NaN/Inf 时
        对应 passing 为 False。
    """
    chi2 = np.asarray(chi2, dtype=float)
    dof = np.asarray(dof)
    q_value = np.asarray(_q_value(chi2, dof), dtype=float)
    # 四重门：有限 χ²、正 dof、上尾概率足够大、每自由度 χ² 不过大。
    return (np.isfinite(chi2) & (dof > 0)
            & (q_value >= q_min)
            & (chi2 / np.maximum(dof, 1) <= chi2_dof_max)), q_value


def _weighted_average(values, scores, passing):
    """沿最后一轴对通过候选做稳定 AIC 权重加权平均。

    Args:
        values: 形状 ``(..., n_candidates)`` 的数值（float 化）。
        scores: 同形 AIC 分数；``passing`` 为同形 bool 质量门（三者需可
            广播/同形，源码按 ``values.shape`` 分配输出）。
        passing: 同形布尔掩码，只有 True 且在其行至少有一个 True 时参与
            平均。
    Returns:
        tuple ``(output, weights, has)``：
        * ``output``：形状 ``values.shape[:-1]``；有通过候选的行按
          ``w=softmax(-0.5*(scores-min_score))``（仅对通过项归一化）加权
          平均，无通过候选项的行保持 NaN；
        * ``weights``：形状 ``values.shape``，每行通过项权重和为 1，
          非通过项为 0；无通过行全 0；
        * ``has``：形状 ``values.shape[:-1]`` 的 bool，标记该行是否有
          至少一个 passing。
    Raises:
        无显式异常；形状不匹配由 NumPy 抛出；若某行通过项分数含 +Inf/
          NaN，shifting 可能产生 NaN 权重（源码未额外屏蔽非有限分数）。
    Notes:
        * 数值实现先按行取通过项最小分数平移，再 ``exp(-0.5*shifted)``，
          避免整体 AIC 较大时上溢；非通过项通过 ``np.where(passing,
          values, 0.0)`` 置零不参与分子。
        * 本函数是每个 cut 内对候选窗口做 AIC 加权平均的核心，与
          ``aic_weights`` 的差别是它同时屏蔽 passing=False 的候选，并且
          支持批量 (..., n_candidates) 形状。
        * 若某行所有 passing 项分数为 Inf（非有限），normalizer 可能为
          NaN/0，weights/output 为 NaN，由上层有限性检查兜底。
    """
    values = np.asarray(values, dtype=float)
    scores = np.asarray(scores, dtype=float)
    passing = np.asarray(passing, dtype=bool)
    output = np.full(values.shape[:-1], np.nan)
    weights = np.zeros(values.shape, dtype=float)
    has = passing.any(axis=-1)
    rows = np.flatnonzero(has)
    if rows.size:
        # 仅对至少一个通过候选的行计算：屏蔽非通过项，按行最小 AIC 平移稳定 softmax。
        local = np.where(passing[rows], scores[rows], np.inf)
        shifted = local - np.min(local, axis=1, keepdims=True)
        candidate_weights = np.exp(-0.5 * shifted)
        candidate_weights[~passing[rows]] = 0.0
        normalizer = np.sum(candidate_weights, axis=1, keepdims=True)
        weights[rows] = candidate_weights / normalizer
        # 使用归一化权重对通过候选值加权平均；非通过项置 0 不贡献。
        output[rows] = np.sum(
            weights[rows] * np.where(passing[rows], values[rows], 0.0),
            axis=1)
    return output, weights, has


def fit_forward_sumratio_difference(ratio_samples, ratio_original, *,
                                    tmin, cuts=(1, 2, 3), tsep_max=15,
                                    q_min=0.01, chi2_dof_max=3.0,
                                    bootstrap_min_success=0.90,
                                    svdcut=1e-12,
                                    allow_zero_dof=False):
    """Fit all registered Sumratio-difference plateau candidates.

    ``ratio_samples`` has axes ``(replica,tsep,tau,...)`` and
    ``ratio_original`` has ``(tsep,tau,...)``.  Candidate arrays append a
    leading ``(cut,tmax)`` pair of axes; trailing axes are copied from the
    ratio observable.

    详细说明（输入、候选网格、选择与返回结构）
    ------------------------------------------
    Args:
        ratio_samples: 形状 ``(nboot, tsep_len, tau_len, *trailing)`` 的
            重采样比值数组（通常为 bootstrap replicas；第一轴被当作
            replica 轴，源码不在函数内做重采样/抽样）；必须至少 3 维。
        ratio_original: 中心比值数组，形状必须严格等于
            ``ratio_samples.shape[1:]`` = ``(tsep_len, tau_len, *trailing)``；
            不对 finite 做入口校验，候选评估时逐数据过滤。
        tmin: Sumratio 差分窗的下界 ``T``（整数）；要求 >=0。
        cuts: 参与候选的截断 ``cut`` 集合；源码转 int 后排序去重
            （``cuts=tuple(sorted({int(cut) for cut in cuts}))``），空集合
            或排序后最小值为负抛 ``ValueError``；bool 会被 int 转换
            （未显式拒绝），推荐传非负整数。
        tsep_max: 最大差分上界 ``tmax`` 的取值上限（含），必须满足
            ``tmin+1 < tsep_max < tsep_len``（``tmin+1`` 保证至少一个
            差分；源码检查 ``tsep_max <= tmin+1`` 报错）；候选
            ``tmax_values = arange(tmin+1, tsep_max+1)``（长度
            ``tsep_max-tmin``）。
        q_min: 质量门的 χ² 上尾概率下限，默认 0.01。
        chi2_dof_max: 质量门 ``chi2/dof`` 上限，默认 3.0。
        bootstrap_min_success: 候选中心 ``eligible`` 所需的 replica
            ``chi2_boot`` 质量门成功比例下限，默认 0.90。
        svdcut: 传给 ``_constant_gls`` 的协方差特征模相对截断阈值，
            默认 1e-12。
        allow_zero_dof: 是否允许 ``dof<=0`` 的候选（默认 False；为 False
            时在候选评估前即标记 ``zero_dof_not_allowed`` 跳过，fallback
            也不会选 dof<=0 候选）。
    Returns:
        dict（键极多，按用途分组）：
        * 估计与填充：``M``（裁剪后最终中心估计，形状 ``trailing``）、
          ``M_boot``（形状 ``(nboot,)+trailing``）、``M_quality`` /
          ``M_boot_quality``（仅 quality=True 部分，否则 NaN）、
          ``M_filled`` / ``M_boot_filled``（本实现等于 ``M`` / ``M_boot``，
          名称保留兼容）、``statistical_error`` / ``filled_statistical_error``
          （若全部 replica 与 trailing 都 finite，则
          ``std(M_boot, axis=0, ddof=1)``，否则全 NaN）。
        * 状态：``estimate_available``（``isfinite(M) & all finite M_boot``）、
          ``quality_accepted``（中心逐 trailing 是否至少一个 quality cut）、
          ``bootstrap_quality_accepted``（形状 ``(nboot,)+trailing``）、
          ``usable_cut_count``（形状 ``(nboot+1,)+trailing``：行0中心、
          行1..replica，计数每个样本采用了多少个 cut 的 quality 均值）；
        * fallback：``fallback_used``、``fallback_status``、
          ``fallback_candidate_index`` 形状均为 ``(nboot+1,)+trailing``
          （行0 central，行1..replica）；``central_fallback_used`` /
          ``central_fallback_status`` 为第0行；``replica_fallback_used``
          为第1..行；``replica_fallback_fraction = mean(fallback[1:],
          axis=0)``（形状 ``trailing``）。状态标签：
          ``quality_aic``、``no_finite_candidate``、
          ``minimum_candidate_statistical_error``、
          ``minimum_chi2_no_finite_error``（前可加 ``zero_dof_``）。
        * 候选表：``candidate_M``（形状 ``(ncut, ntmax)+trailing``）、
          ``candidate_M_boot``（``(nboot, ncut, ntmax)+trailing``）、
          ``candidate_chi2`` / ``candidate_chi2_boot``、``candidate_dof``、
          ``candidate_q_value``、``candidate_chi2_dof``、
          ``candidate_bootstrap_success_fraction``、
          ``candidate_covariance_sample_rank``、
          ``candidate_covariance_rank``、``candidate_covariance_condition``、
          ``candidate_covariance_shrinkage``、``candidate_range_aic``、
          ``candidate_range_aic_boot``、``candidate_eligible``、
          ``candidate_aic_weight``（形状同 candidate_M，每 cut 内通过项
          权重和 1）、``candidate_aic_weight_boot``、``candidate_failure_reason``、
          ``candidate_statistical_error``（候选 bootstrap 有限样本的
          ``std(ddof=1)``，少于2个有限样本为 NaN）；
        * 元数据：``candidate_cut``（排序去重后的 cuts 数组）、
          ``candidate_tmax``（tmax_values）、``tmin``、``tsep_max``、
          ``quality_thresholds``（字符串描述当前 q_min/chi2_dof_max/
          bootstrap_min_success）。
    Raises:
        ValueError: ``ratio_samples`` 维数<3 或 ``ratio_original`` 形状不
            匹配；``tmin<0``；``tsep_max <= tmin+1``；``tsep_max >=
            ratio_samples.shape[1]``；``cuts`` 为空或含负值（排序后首项<0）。
        ImportError: 内部 ``_q_value`` 调用 SciPy 失败（环境缺 SciPy）。
        其它 ``ValueError/LinAlgError/FloatingPointError`` 在候选评估中被
        捕获并记入 ``candidate_failure_reason``，不中断整体拟合。
    Notes:
        * 候选网格：外层 cut（每个 cut 独立计算 ``sumratio_values`` 得到
          ``sample_sum[cut]`` / ``original_sum[cut]``），内层 tmax；每个
          trailing 通道独立调用 ``_constant_gls``。``n_data=tmax-tmin``；
          ``n_data<2`` 且未设 ``allow_zero_dof`` 时候选直接标记
          ``zero_dof_not_allowed``；实际是否零 dof 由 GLS 的
          ``effective_rank-1`` 决定。
        * AIC 惩罚为 ``2.0 + 2.0*(tsep_max - tmax)``（固定单参数 2 + 省略
          观测惩罚）；候选 AIC 为 ``chi2 + penalty``，bootstrap AIC 为
          ``chi2_boot + penalty``（在 ``candidate_range_aic_boot`` 中逐
          replica 计算）。
        * 失败原因记录：`_constant_gls` 抛 ``ValueError/LinAlgError/
          FloatingPointError`` 记 ``"{Type}:{msg}"``；质量门失败时
          ``candidate_failure_reason`` 由 ``central_q_or_chi2``（中心不通过）
          与/或 ``bootstrap_success``（success < 阈值）以分号拼接；通过为
          ``"accepted"``。注意若 success 为 NaN，``success < threshold`` 为
          False，不会追加 bootstrap_success。
        * 中心与 replica 独立：中心 quality 加权均值是每个 cut 内
          ``_weighted_average`` 的结果再对所有可用 cut **等权平均**（不是
          按 cut 权重再平均），replica 同理；因此 ``usable_cut_count`` 可
          大于 1。中心失败不阻止 replica quality；反之亦然。
        * fallback 搜索规则：候选值有限且（默认）dof>0；有有限候选误差
          时只在这些误差里按 ``(error, chi2, cut_index, window_index)``
          取最小，若无有限误差则在全候选中同 key 取最小（首元素 NaN，
          Python tuple 比较会保持最先遇到的候选；实际实现用 ``with_error
          = [...]`` + ``pool = with_error or candidates``）；行 0 使用
          ``candidate_value`` 与 ``candidate_chi2``，replica 行使用
          ``candidate_boot`` 对应 repplica 但排序仍用同一候选误差/chi2。
        * ``fallback`` 标签不把 fallback 当 quality；消费方必须同时检查
          ``quality_accepted`` / ``fallback_used`` / ``estimate_available``，
          并保持上游 ``physical_result_status`` 的 unverified 语义。
        * 本函数不进行任何 io/绘图，纯数组计算；对输入 NaN 采取 fail-closed
          （形成 NaN 候选/状态，而不是插值补点）。
    """
    samples = np.asarray(ratio_samples)
    original = np.asarray(ratio_original)
    if samples.ndim < 3 or original.shape != samples.shape[1:]:
        raise ValueError("ratio sample/original axes do not match")
    tmin = int(tmin)
    tsep_max = int(tsep_max)
    if tmin < 0 or tsep_max <= tmin + 1:
        raise ValueError("tsep_max must leave at least one difference")
    if tsep_max >= samples.shape[1]:
        raise ValueError("tsep_max exceeds the available tsep axis")
    cuts = tuple(sorted({int(cut) for cut in cuts}))
    if not cuts or cuts[0] < 0:
        raise ValueError("cuts must be a non-empty set of non-negative integers")
    tmax_values = np.arange(tmin + 1, tsep_max + 1, dtype=np.int64)
    max_tmax = int(tmax_values[-1])
    tseps = np.arange(tmin, tsep_max + 1, dtype=np.int64)
    trailing = samples.shape[3:]
    candidate_shape = (len(cuts), tmax_values.size) + trailing
    nboot = samples.shape[0]
    candidate_value = np.full(candidate_shape, np.nan)
    candidate_boot = np.full((nboot,) + candidate_shape, np.nan)
    candidate_chi2 = np.full(candidate_shape, np.nan)
    candidate_chi2_boot = np.full((nboot,) + candidate_shape, np.nan)
    candidate_dof = np.zeros(candidate_shape, dtype=np.int64)
    candidate_q = np.full(candidate_shape, np.nan)
    candidate_chi2_dof = np.full(candidate_shape, np.nan)
    candidate_success = np.zeros(candidate_shape)
    candidate_sample_rank = np.zeros(candidate_shape, dtype=np.int64)
    candidate_rank = np.zeros(candidate_shape, dtype=np.int64)
    candidate_cond = np.full(candidate_shape, np.nan)
    candidate_shrink = np.full(candidate_shape, np.nan)
    candidate_aic = np.full(candidate_shape, np.nan)
    candidate_aic_boot = np.full((nboot,) + candidate_shape, np.nan)
    candidate_eligible = np.zeros(candidate_shape, dtype=bool)
    candidate_weight = np.zeros(candidate_shape)
    candidate_weight_boot = np.zeros((nboot,) + candidate_shape)
    candidate_reason = np.full(candidate_shape, "not_evaluated", dtype="U96")

    # 对每个 cut 先做 τ 求和；samples 轴序 (replica,tsep,tau,...)，
    # original 轴序 (tsep,tau,...)，因此分别用 tsep_axis=1/0。
    sample_sum = {
        cut: sumratio_values(samples, cut, tseps, tsep_axis=1)
        for cut in cuts
    }
    original_sum = {
        cut: sumratio_values(original, cut, tseps) for cut in cuts
    }
    for cut_index, cut in enumerate(cuts):
        for tmax_index, tmax in enumerate(tmax_values):
            # n_data=tmax-tmin 是差分后的数据点数（T=tmin..tmax-1）。
            n_data = int(tmax - tmin)
            if n_data < 2 and not allow_zero_dof:
                candidate_reason[cut_index, tmax_index] = "zero_dof_not_allowed"
                continue
            try:
                # 对求和后的 S 沿 tsep 轴做前向差分，得到每个 replica/中心候选数据。
                sample_diff = forward_difference(
                    sample_sum[cut], tmin, tmax, tsep_axis=1)
                original_diff = forward_difference(original_sum[cut], tmin, tmax)
                flat_sample = sample_diff.reshape(nboot, n_data, -1)
                flat_original = original_diff.reshape(n_data, -1)
            except ValueError as exc:
                candidate_reason[cut_index, tmax_index] = str(exc)
                continue
            # 相对最大窗的省略观测数；固定单参数 k=1 的 2k 加 2*omission。
            omission = max_tmax - int(tmax)
            aic_penalty = 2.0 + 2.0 * omission
            for channel in range(flat_sample.shape[-1]):
                target = (cut_index, tmax_index)
                try:
                    # 每个 trailing 通道独立做常数 GLS + 收缩协方差正则化。
                    fit = _constant_gls(
                        flat_sample[:, :, channel], flat_original[:, channel],
                        svdcut=svdcut)
                except (ValueError, np.linalg.LinAlgError,
                        FloatingPointError) as exc:
                    candidate_reason[target + np.unravel_index(
                        channel, trailing)] = (
                            f"{type(exc).__name__}:{exc}")
                    continue
                channel_target = target + np.unravel_index(channel, trailing)
                # 中心质量门 + 逐 replica 的 chi2_boot 质量门成功率。
                passing, q_value = _row_quality(
                    fit["chi2"], fit["dof"], q_min, chi2_dof_max)
                replica_passing, _ = _row_quality(
                    fit["chi2_boot"], fit["dof"], q_min, chi2_dof_max)
                success = float(np.mean(replica_passing))
                # 候选可进入中心 AIC 集合：中心通过且 replica 成功比例达标。
                eligible = bool(passing and success >= bootstrap_min_success)
                candidate_value[channel_target] = fit["value"]
                candidate_boot[(slice(None),) + channel_target] = fit["value_boot"]
                candidate_chi2[channel_target] = fit["chi2"]
                candidate_chi2_boot[(slice(None),) + channel_target] = fit["chi2_boot"]
                candidate_dof[channel_target] = fit["dof"]
                candidate_q[channel_target] = q_value
                candidate_chi2_dof[channel_target] = (
                    fit["chi2"] / fit["dof"] if fit["dof"] > 0 else np.nan)
                candidate_success[channel_target] = success
                candidate_sample_rank[channel_target] = fit["sample_rank"]
                candidate_rank[channel_target] = fit["effective_rank"]
                candidate_cond[channel_target] = fit["condition_number"]
                candidate_shrink[channel_target] = fit["shrinkage"]
                # AIC = chi2 + penalty（bootstrap 同样加同一 penalty）。
                candidate_aic[channel_target] = fit["chi2"] + aic_penalty
                candidate_aic_boot[(slice(None),) + channel_target] = (
                    fit["chi2_boot"] + aic_penalty)
                candidate_eligible[channel_target] = eligible
                # 仅记录可解释的门失败原因；NaN success 不触发 bootstrap_success。
                failures = []
                if not passing:
                    failures.append("central_q_or_chi2")
                if success < bootstrap_min_success:
                    failures.append("bootstrap_success")
                candidate_reason[channel_target] = (
                    "accepted" if eligible else ";".join(failures))

    shape_selected_boot = (nboot,) + trailing
    selected = np.full(trailing, np.nan)
    selected_boot = np.full(shape_selected_boot, np.nan)
    quality = np.zeros(trailing, dtype=bool)
    quality_boot = np.zeros(shape_selected_boot, dtype=bool)
    fallback = np.zeros((nboot + 1,) + trailing, dtype=bool)
    fallback_status = np.full((nboot + 1,) + trailing, "no_finite_candidate",
                              dtype="U80")
    fallback_index = np.full((nboot + 1,) + trailing, -1, dtype=np.int64)
    cut_count = np.zeros((nboot + 1,) + trailing, dtype=np.int64)
    candidate_error = np.full(candidate_shape, np.nan)
    # 预计算每个候选跨 replica 的统计误差（bootstrap 有限值 std, ddof=1），
    # 供 fallback 选“最小候选统计误差”以及诊断表返回。
    for cut_index in range(candidate_shape[0]):
        vals = candidate_boot[:, cut_index]
        for window_index in range(candidate_shape[1]):
            for channel_index in np.ndindex(*trailing):
                series = vals[(slice(None), window_index) + channel_index]
                finite = series[np.isfinite(series)]
                if finite.size >= 2:
                    target = (cut_index, window_index) + channel_index
                    candidate_error[target] = np.std(finite, ddof=1)

    for channel_index in np.ndindex(*trailing):
        cut_quality_values = []
        for cut_index in range(candidate_shape[0]):
            window_slice = (cut_index, slice(None)) + channel_index
            boot_window_slice = (
                slice(None), cut_index, slice(None)) + channel_index
            values = candidate_value[window_slice]          # (ntmax,)
            boots = candidate_boot[boot_window_slice]       # (nboot, ntmax)
            scores = candidate_aic[window_slice]           # (ntmax,)
            scores_boot = candidate_aic_boot[boot_window_slice]  # (nboot,ntmax)
            eligible = candidate_eligible[window_slice]    # (ntmax,)
            # replica 独立质量门：以 replica 自身 chi2_boot 与 Q/chi2_dof 判定，
            # 不使用中心 eligible（中心失败不压制 replica）。
            replica_q, _ = _row_quality(
                candidate_chi2_boot[boot_window_slice],
                candidate_dof[window_slice],
                q_min, chi2_dof_max)
            eligible_boot = (
                np.isfinite(boots) & np.isfinite(scores_boot)
                & (candidate_dof[window_slice][None, :] > 0)
                & replica_q)
            # 同一 cut 内对窗口做 AIC 加权平均；中心 1 行，replica nboot 行。
            central_average, central_weights, central_has = _weighted_average(
                values[None, :], scores[None, :], eligible[None, :])
            boot_average, boot_weights, boot_has = _weighted_average(
                boots, scores_boot, eligible_boot)
            candidate_weight[window_slice] = central_weights[0]
            candidate_weight_boot[boot_window_slice] = boot_weights
            cut_quality_values.append({
                "central": central_average[0],
                "central_has": bool(central_has[0]),
                "boot": boot_average,
                "boot_has": boot_has,
            })

        # Central and replica selection are independent.  A failed central
        # candidate must not suppress a cut that is usable in a replica.
        # 跨 cut 等权平均所有可用 quality cut 的估计。
        usable_central = [
            item["central"] for item in cut_quality_values
            if item["central_has"] and np.isfinite(item["central"])
        ]
        if usable_central:
            selected[channel_index] = np.mean(usable_central)
            quality[channel_index] = True
            cut_count[(0,) + channel_index] = len(usable_central)
            fallback_status[(0,) + channel_index] = "quality_aic"
        else:
            fallback_status[(0,) + channel_index] = "no_finite_candidate"

        for replica in range(nboot):
            usable_replica = [
                item["boot"][replica] for item in cut_quality_values
                if item["boot_has"][replica]
                and np.isfinite(item["boot"][replica])
            ]
            if usable_replica:
                selected_boot[(replica,) + channel_index] = np.mean(
                    usable_replica)
                quality_boot[(replica,) + channel_index] = True
                cut_count[(replica + 1,) + channel_index] = len(
                    usable_replica)
                fallback_status[(replica + 1,) + channel_index] = "quality_aic"
            else:
                fallback_status[(replica + 1,) + channel_index] = (
                    "no_finite_candidate")

        # 仅对未通过 quality 的行（行0=central；行1..=replica）执行 fallback。
        rows = [0] if not quality[channel_index] else []
        rows.extend(np.flatnonzero(~quality_boot[(slice(None),) + channel_index]) + 1)
        for row in rows:
            candidates = []
            for cut_index in range(candidate_shape[0]):
                for window in range(candidate_shape[1]):
                    target = (cut_index, window) + channel_index
                    if candidate_dof[target] <= 0 and not allow_zero_dof:
                        continue
                    # central 行取中心值；replica 行取该 replica 的 bootstrap 值。
                    value = (candidate_value[target] if row == 0 else
                             candidate_boot[(row - 1, cut_index, window) + channel_index])
                    if np.isfinite(value):
                        candidates.append((
                            candidate_error[target], candidate_chi2[target],
                            cut_index, window))
            if not candidates:
                continue
            # 优先有限统计误差，其次 chi2、cut、window；全无有限误差时
            # 在全部候选上按同 tuple key 比较（NaN 首元素不会小于当前值）。
            with_error = [item for item in candidates if np.isfinite(item[0])]
            pool = with_error or candidates
            chosen = min(pool, key=lambda item: (item[0], item[1], item[2], item[3]))
            cut_index, window = chosen[2], chosen[3]
            target = (cut_index, window) + channel_index
            if row == 0:
                selected[channel_index] = candidate_value[target]
            else:
                selected_boot[(row - 1,) + channel_index] = candidate_boot[
                    (row - 1, cut_index, window) + channel_index]
            fallback[(row,) + channel_index] = True
            fallback_index[(row,) + channel_index] = (
                cut_index * candidate_shape[1] + window)
            # 明确记录 fallback 依据；零自由度候选加前缀，禁止误当质量结果。
            label = ("minimum_candidate_statistical_error"
                     if with_error else "minimum_chi2_no_finite_error")
            if candidate_dof[target] <= 0:
                label = "zero_dof_" + label
            fallback_status[(row,) + channel_index] = label

    # 仅当所有 trailing 组合的 nboot 个 replica 均 finite 时才给出统计误差；
    # 否则保持全 NaN 以免把不完整样本当作完整误差。
    available = np.isfinite(selected)
    boot_available = np.isfinite(selected_boot)
    complete_boot = np.all(boot_available)
    statistical_error = (
        np.std(selected_boot, axis=0, ddof=1)
        if complete_boot else np.full(trailing, np.nan))
    return {
        "M": selected,
        "M_boot": selected_boot,
        "M_quality": np.where(quality, selected, np.nan),
        "M_boot_quality": np.where(
            quality_boot, selected_boot, np.nan),
        "M_filled": selected,
        "M_boot_filled": selected_boot,
        "statistical_error": statistical_error,
        "filled_statistical_error": statistical_error,
        "quality_accepted": quality,
        "bootstrap_quality_accepted": quality_boot,
        "estimate_available": available & complete_boot,
        "fallback_used": fallback,
        "fallback_status": fallback_status,
        "fallback_candidate_index": fallback_index,
        "central_fallback_used": fallback[0],
        "central_fallback_status": fallback_status[0],
        "replica_fallback_used": fallback[1:],
        "replica_fallback_fraction": np.mean(fallback[1:], axis=0),
        "usable_cut_count": cut_count,
        "candidate_M": candidate_value,
        "candidate_M_boot": candidate_boot,
        "candidate_chi2": candidate_chi2,
        "candidate_chi2_boot": candidate_chi2_boot,
        "candidate_dof": candidate_dof,
        "candidate_q_value": candidate_q,
        "candidate_chi2_dof": candidate_chi2_dof,
        "candidate_bootstrap_success_fraction": candidate_success,
        "candidate_covariance_sample_rank": candidate_sample_rank,
        "candidate_covariance_rank": candidate_rank,
        "candidate_covariance_condition": candidate_cond,
        "candidate_covariance_shrinkage": candidate_shrink,
        "candidate_range_aic": candidate_aic,
        "candidate_range_aic_boot": candidate_aic_boot,
        "candidate_eligible": candidate_eligible,
        "candidate_aic_weight": candidate_weight,
        "candidate_aic_weight_boot": candidate_weight_boot,
        "candidate_failure_reason": candidate_reason,
        "candidate_statistical_error": candidate_error,
        "candidate_cut": np.asarray(cuts, dtype=np.int64),
        "candidate_tmax": tmax_values,
        "tmin": np.asarray(tmin, dtype=np.int64),
        "tsep_max": np.asarray(tsep_max, dtype=np.int64),
        "quality_thresholds": np.asarray(
            f"Q>={q_min};chi2/dof<={chi2_dof_max};"
            f"bootstrap_success>={bootstrap_min_success}"),
    }


__all__ = [
    "physical_tmin", "sumratio_values", "forward_difference",
    "fit_forward_sumratio_difference",
]
