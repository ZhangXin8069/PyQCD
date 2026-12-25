"""
核子胶子 TMD-PDF 裸矩阵元诊断：ensemble 不相连 ratio（b⊥ 扩展）
==============================================================

梯度流重整化方案中，核子中胶子 TMD 算符矩阵元 <N|O(z,b⊥)|N> 通过
不相连因子化三点函数计算（照抄 docker-v20260805 analyze.py 的
code_1.py 算法，扩展 b⊥ 维度）：

    C3(dt, dtau, z, b) = ⟨C2(dt)·OPE(dtau,z,b)⟩
                        − ⟨C2(dt)⟩⟨OPE(dtau,z,b)⟩        （ensemble 协方差）
    R(dt, dtau, z, b) = mean_t0(C3) / mean_t0(Re C2)
    逐 (z, b) 相关拟合：R = c0 + c1·e^{−dE·dtau} + c1·e^{−dE·(dt−dtau)}

其中 OPE(dtau, z, b) 为梯度流涂抹后的胶子 TMD staple 算符
O(z,b⊥) = M^{tx;tx} + M^{ty;ty} − 2M^{xy;xy} 在时间片 dtau 的
空间求和值（形状 (nz, nb, Nt)），C2 为核子 2pt 关联函数。

输出：逐 replica 与 full-sample central 的裸参数。只有 rank、拟合质量、
平台与独立物理门同时通过时，结果才可交给后续重整化讨论。

模块定位
--------
``pyqcd/analysis/_tmd_ratio.py`` 是 TMD-PDF 链的**b⊥ 扩展不相连 ratio
与诊断模块**：它把 ``_disconnected.py`` 的统计基元（
``ensemble_covariance_ratio`` / ``shared_resampling_indices`` / ``sem`` /
``fit_status_from_samples`` / ``aggregate_fit_statuses`` /
``model_ratio`` / ``model_ratio_jacobian``）与
``_bare_sumratio.fit_forward_sumratio_difference`` 组合起来，对每个
``(z,b)`` 做 ensemble 不相连 ratio、逐通道三参数拟合、plateau 均值、
状态门/物理门标注、Sumratio 差分候选 AIC 拟合与诊断图。它不 import
``refer/`` 或 ``pyqcd.testing``；被 ``pyqcd/testing/tmd/pdf_workflow.py``、
``pyqcd/testing/tmd/analyze_full_production.py``（另直接消费 plateau_c0）
及大量契约调用。

物理背景与公式/轴约定
---------------------
* **输入 C2**：``corr_2pt_all[conf_id][f'corr_pp_{momentum}']``，源分辨
  形状 ``(source=NT, dt)``；堆叠后 ``(Nconf, NT, dt)``，取实部并截取
  ``[..., :dt_max]`` -> ``(Nconf, NT, dt_max)``；要求第二轴恰为 ``NT``、
  第三轴 >= ``dt_max``，显著虚部（``max|imag| > 1e-12*max(1,
  max|real|)``）直接 ``ValueError``。
* **输入 OPE**：``ope_all[conf_id]['tmd']``，要求单组态 ``(nz, nb, Nt)``
  （TMD staple 组合的空间求和），堆叠后 ``(Nconf, nz, nb, Nt)``，取实部
  并 ``transpose(0,3,1,2)`` -> ``(Nconf, tau=Nt, nz, nb)``；再对每个源时
  ``ti`` 做 ``np.roll(-ti, axis=1)[:, :dt_max, :, :]`` 得
  ``_ope_rel`` 形状 ``(Nconf, NT, dt_max, nz, nb)``（source=NT、相对时间
  dtau=dt_max）。传入参数 ``nz/nb`` 必须与 OPE 最后两轴一致（NumPy 赋值
  不匹配会报错）；``NT`` 必须与 C2/OPE 时间轴一致。
* **ensemble ratio 与重采样**：调用
  ``ensemble_covariance_ratio(corr2, ope_rel, indices=...)``；其约定为
  每个 replica 选出组态后先求 ``<C2·OPE> - <C2><OPE>``，再除以
  ``real(<C2>)``，返回形状 ``(n_replica, dt, dtau, nz, nb)``。重采样
  选择规则（源码）：
  ``Ndata_est = Σ_{dt=dt_start..dt_end} max(dt - front - back + 1, 0)``，
  ``front=cut//2, back=cut-front``；
  ``jack = (Nconf >= 2) and (Nconf > Ndata_est)``。若 ``jack`` 为 False
  （生产常见：Nconf 小于/等于数据点数），改用
  ``Nsample=bootstrap_samples``（默认 200）的 bootstrap 索引；若
  ``Nconf<2`` 则 ``Nsample=1`` 且走单组态直通分支（不重采样，所有拟合
  状态为失败、ratio 全 NaN）。``shared_resampling_indices`` 使
  ``jackknife`` 索引每行 n_conf-1 个组态、bootstrap 每行 n_conf 个
  （可重复），并记录 ``resampling_kind``、种子 0（Nconf>=2）、
  ``resampling_index_sha256`` 供审计。
* **ratio 格式**：``(Nsample, dt_max, dtau_max, nz, nb)``，源码定义
  ``dt_max`` 同时是 C2/OPE 截取相对时间长度，因此 dt 与 dtau 两轴
  长度均为 ``dt_max``；写盘 ``ratio_proton_{momentum}.npy`` 与
  ``ratio_original_proton_{momentum}.npy``（全组态单行中心 ratio，形状
  ``(dt_max,dtau_max,nz,nb)``）。ratio 若产生虚部且幅值 >1e-12 抛
  ``FloatingPointError``，否则取实部。
* **逐 (z,b) 三参数拟合**（``legacy_fit=True`` 默认）：对 ``sub_sample``
  ``(Nsample,Ndata)``（列坐标 ``x_coor=(dt,dtau)``，``dt∈[dt_start,
  dt_end]``、``dtau∈[front, dt-back]``）调用 ``_fitter.fit`` 与
  ``fit_central``，模型 ``model_ratio`` 参数 ``c0,c1,dE``（对称两传播
  项共享 c1），``FitParams(svdcut=1e-6, jacobian=model_ratio_jacobian)``。
  同时用全组态中心 ``ratio_original`` 做 ``fit_central`` 得
  ``c0_central/c1_central/dE_central/chi2_central``（后者为
  ``metadata['chi2_dof']``）；逐 replica 参数存 ``c0/c1/dE/chi2`` 形状
  ``(Nsample,nz,nb)``。``legacy_fit=False`` 时跳过所有三参数拟合循环，
  ``fit_reason_by_channel`` 写为 "legacy three-parameter fit disabled;
  use Sumratio-difference artifact"，状态保持失败但 plateau/Sumratio
  差分仍计算。
* **拟合质量/物理门**（源码精确语义）：
  - 每 (z,b) 的 ``fit_status`` 由
    ``fit_status_from_samples(_fit_result, _last_fit,
    failure_reason=None if gate_ok else gate_reason)`` 给出；
    ``gate_ok, gate_reason = fit_identifiability(Ndata, len(p0),
    effective_rank, sample_rank=sample_rank)``（未传 has_prior→False）。
  - ``fit_quality_by_channel``：仅当 ``fit_status in ('identifiable',
    'prior_constrained')`` 且逐 replica ``chi2`` 的 finite 比例
    >= ``_FIT_FINITE_FRACTION_MIN=0.9`` 且 median(chi2) 有限且
    <= ``_FIT_CHI2_DOF_MAX=10.0``（注意代码比较的是原始 chi2，不是
    除 dof 的 chi2/dof；日志/标签仍称 median chi2/dof）且 ``cond``
    有限时为 ``'good'``，否则 ``'failed'``。
  - ``physical_result_by_channel`` 在所有评估单元格统一保持
    ``'unverified'``（注释：局部拟合不能单独支持物理结论）；聚合
    ``physical_result_status`` 用 ``_aggregate_label(..., good='supported',
    failed='unsupported', partial='unverified')``，因从不出现
    supported/unsupported，非空时聚合为 ``unverified``。``fit_quality_status``
    用 ``_aggregate_label`` 聚合 good/failed/partial。
* **plateau 均值与元数据**：``plateau_c0`` 在 ``x_coor`` 同窗口内对所有
  ``(dt,dtau)`` 样本比值取普通均值，要求每组 trailing ``(z,b)`` 的所有
  样本 finite 且有样本间波动，否则置 NaN；不拟合协方差，比 lsqfit 在
  小统计量/奇异协方差下稳健。``_plateau_status_metadata`` 另对窗口内
  ``ratio`` 逐 (z,b) 计算样本 rank、点间协方差有效秩与平台常数
  χ²/dof（点均值相对全局均值的 Whitney 白化 χ² / (保留模数-1)），阈值
  ``chi2/dof<=10.0``、``Q>=1e-6``，给出 plateau/quality/physical 三层
  状态（physical 仍为 unverified）。
* **Sumratio 差分**：当 ``tsep_limit = min(sumratio_tsep_max, dt_max-1)
  > 0`` 时，``tmin=physical_tmin(a_fm,sumratio_threshold_fm)``，
  ``valid_cuts = cuts ∩ [0, tsep_limit//2]``；若 valid_cuts 非空且
  ``tsep_limit > tmin+1``，调用
  ``fit_forward_sumratio_difference(ratio, ratio_original, tmin=tmin,
  cuts=valid_cuts, tsep_max=tsep_limit)`` 并保存
  ``sumratio_difference_{momentum}.npz``（含 fit 字典与 a_fm/threshold_fm/
  momentum/conf_ids/Nsample/bootstrap_samples/resampling_kind/
  bootstrap_indices/resampling_seed/resampling_index_sha256/
  ratio_estimator 元数据）。默认参数下 tmin=physical_tmin(0.1053,0.6)=6、
  tsep_limit=14、cuts=(1,2,3)。

主要公开 API
------------
* :func:`run_disconnected_tmd_ratio` — 完整 TMD 不相连 ratio/拟合/状态/
  plateau/Sumratio 编排与落盘（返回 ``{'proton': {...}}``）。
* :func:`plot_tmd_c0` — c0(z,b) 诊断图（逐 b 面板 + nb>=2 热图），受
  quality/physical 状态门控制（skipped 而非画假数据）。
* :func:`c2_signal_to_noise` — 逐 dt 的核子 2pt 信噪比 ``|mean|/std``。
* :func:`select_plateau_window` — 由 C2 信噪比 horizon 与可选
  ``max_error_growth`` 选 ``t_sep`` 平台窗口（非挑窗）。
* :func:`plateau_c0` — 拟合窗口内 ratio 的普通均值 c0(z,b)（抗奇异
  协方差，NaN 过滤非 finite/无波动列）。
* :func:`plot_tmd_pdf` — 准/匹配 TMD-PDF 及 CS 核诊断图（4 类 png）。
* :func:`plot_tmd_ratio` — R(dt,dtau,z,b) 若干 (z,b) 截面曲线图。
内部辅助：``_aggregate_label``（good/failed/partial 标签聚合）、
``_disconnected_ratio``（单行 ensemble ratio 包装）、``_plateau_points``
（按 cut/dt_max/dt_start/dt_end 枚举 (dt,dtau) 窗口）、
``_aggregate_status``（状态列表聚合为单状态）、
``_plateau_status_metadata``（plateau 窗口秩/χ²/Q/物理状态元数据）。

数据流与上下游
--------------
上游：``pyqcd/testing/tmd/pdf_workflow.py`` 生成 TMD 数据并调用
``run_disconnected_tmd_ratio``、``plot_tmd_c0``、``plot_tmd_ratio``、
``plot_tmd_pdf``；``pyqcd/testing/tmd/analyze_full_production.py`` 读
artifact 并用 ``plateau_c0`` 等；生产需源分辨 C2 与梯度流胶子 OPE
（``tmd`` 数组）。下游：写 ``<run_dir>/analysis/tmd_ratio/`` 下
``ratio_proton_{momentum}.npy``、``ratio_original_proton_{momentum}.npy``、
``0_fit_data_{momentum}.npz``、``1_fit_report_{momentum}.txt``、
``c0_plateau_{momentum}.npy``、``c0_plateau_status_{momentum}.npz``、
``sumratio_difference_{momentum}.npz``（条件满足时），以及
``{status_prefix}{out_name}_{had}_{momentum}.png`` 等图；返回字典供
上层报告/验证/下游持久化读取。统计/状态字段与 ``_disconnected``/
``_bare_sumratio`` 共享约定（``fit_status``、`quality`、`fallback` 等）。

最小使用示例
------------
>>> import numpy as np
>>> c2 = np.array([[1.0, 0.8, 0.6], [1.05, 0.78, 0.58]])
>>> c2_signal_to_noise(c2).shape
(3,)
>>> ratio = np.random.default_rng(0).normal(size=(8, 20, 20, 2, 1))
>>> select_plateau_window(ratio, c2[:, :20])["tsep_end"]   # doctest: +SKIP
>>> plateau_c0(ratio, dt_max=20, dt_start=7, dt_end=10, cut=6).shape
(8, 2, 1)

注意事项与边界
--------------
* **单一 estimator**：``_RATIO_ESTIMATORS`` 仅含 ``'ensemble'``；
  ``ratio_estimator`` 其它值在 ``run_disconnected_tmd_ratio`` 与
  ``_disconnected_ratio`` 均直接 ``ValueError``；旧版逐组态 ratio 路径
  已删除。``_disconnected_ratio`` 的 docstring 保留历史说明，但代码只
  实现 ensemble 单行版。
* **Nconf<2 直通失败**：ratio 全 NaN、``indices=None``、所有状态标量
  ``statistically_unidentifiable``/``fit_quality='failed'``/
  ``physical='unsupported'``；仍落盘 ``0_fit_data``/report/
  ``c0_plateau`` 与 plateau metadata；不计算 Sumratio 差分（在
  ``continue`` 之前 return 逻辑只处理该通道）。``Nsample=1`` 时
  ``sem(..., jack=False)`` 返回 NaN 而非 0。
* **Nconf>=2 但数据点数 >= Nconf**：默认 bootstrap（``bootstrap_samples``
  需正整数，bool/浮点/None 抛 ValueError）；bootstrap 索引计数/审计
  字段按 ``resampling_kind='bootstrap'`` 存，固定 seed=0；若
  ``legacy_fit=False`` 三参数循环为空，report 仍写但拟合状态来自空数组
  初始化（statistically_unidentifiable），`fit_reason_by_channel` 统一
  覆盖为 legacy disabled 文案，最后聚合 reason 由该数组给出。
* **形状/范围**：``_corr`` 要求 ``(Nconf, NT, dt>=dt_max)``；``_ope``
  要求单组态 ``(nz,nb,Nt)`` 且 ``nz/nb`` 与传参相符、``Nt==NT``；
  ``dt_max`` 必须 <= C2 时间长度（检查）、也隐含 <= OPE 时间长度
  （``roll`` 后切片赋值不匹配会报错）。``dt_start>dt_end`` 或非法
  cut 未显式校验，可能使 ``x_coor`` 为空并引发下游 fit 错误；
  ``cut`` 为负时 front 负数/切片异常。调用方需传合法窗。
* **状态语义不要升级**：`fit_quality_status` good/failed/partial 在
  非空 trailing 合并；`physical_result_status` 按源码几乎总是
  `unverified`，即使 Sumratio quality gate 通过也只是 `unverified`
  （``plot_tmd_c0`` 对 Sumratio 分支也用 quality_accepted &
  estimate_available & ~central_fallback_used 才标 unverified，否则
  unsupported）。不得把 ``M`` 有限、``quality_accepted`` 或
  ``fit_status=identifiable`` 解读为已通过独立物理验收。
* **绘图不验证形状**：``plot_tmd_c0``/``plot_tmd_ratio`` 使用调用方
  传入的 ``nz/nb`` 选择 z/b 索引和坐标范围，而非从数组形状推导；若
  传参与 artifact 不符可能 IndexError/画错范围。``plot_tmd_pdf`` 假定
  ``xg_quasi``/``xg_matched`` 有相同 ``nb`` 且 ``x_grid`` 长度匹配；
  ``cs_kernel`` 长度与 ``b_grid_fm`` 不匹配时 errorbar 报错。绘图均
  强制 ``Agg`` 并在函数内延迟导入 matplotlib，返回 png 路径列表仅
  ``plot_tmd_pdf`` 有。
* **随机/可复现**：``run_disconnected_tmd_ratio`` 的 seed 固定 0 并在
  Nconf>=2 时记录 ``resampling_index_sha256``；单组态分支 seed 记 -1、
  hash 记 "none"、bootstrap_indices 为空 int64；这些是跨运行审计契约。
* **与 refer 隔离**：所有公式/流程自包含移植，不 import refer；修改
  阈值（``_PLATEAU_*``/``_FIT_*``）或状态映射会影响
  ``_tmd_physical_contract``/``_fit_status_propagation_contract`` 等
  契约，需同步核验。
"""
from __future__ import annotations

import os
import time
import hashlib

import numpy as np

from ._disconnected import (
    aggregate_fit_statuses, ensemble_covariance_ratio,
    fit_status_from_samples, model_ratio, model_ratio_jacobian,
    shared_resampling_indices, sem,
)
from ._bare_sumratio import (
    fit_forward_sumratio_difference, physical_tmin,
)


_RATIO_ESTIMATORS = frozenset(("ensemble",))
_PLATEAU_CHI2_DOF_MAX = 10.0
_PLATEAU_Q_MIN = 1.0e-6
_FIT_CHI2_DOF_MAX = 10.0
_FIT_FINITE_FRACTION_MIN = 0.9


def _aggregate_label(values, *, good="good", failed="failed", partial="partial"):
    """把逐 (z,b) 标签数组聚合成单个标签。

    Args:
        values: 任意可转数组的标签集合（通常为 ``(nz,nb)`` 的
            ``fit_quality_by_channel`` 或 ``physical_result_by_channel``）；
            ``np.asarray(...).ravel()`` 后逐个转 str。
        good: 全为该项时返回的“全好”标签（默认 ``'good'``；物理门调用
            时传 ``good='supported'``）。
        failed: 全为该项时返回的“全失败”标签（默认 ``'failed'``；物理
            门调用时传 ``failed='unsupported'``）。
        partial: 其它混合情况返回的“部分”标签（默认 ``'partial'``；
            物理门调用时传 ``partial='unverified'``）。
    Returns:
        str：非空列表且全等于 ``good`` -> ``good``；全等于 ``failed`` ->
        ``failed``；否则（包括混合、含 not_assessed/其他标签、空序列）
        -> ``partial``。空输入因源码 ``if values and ...`` 条件返回
        ``partial`` 而非真空 True 的全好/全失败。
    Raises:
        无显式异常；不可数组化输入由 ``np.asarray`` 抛出。
    Notes:
        该函数只做全有/全无/混合三分归类，不做状态升级或原因合并；
        ``run_disconnected_tmd_ratio`` 用它生成 ``fit_quality_status`` 与
        ``physical_result_status`` 的聚合标量。物理标签初值均为
        unverified，因此正常非空数据中调用结果为 ``unverified``。
    """
    values = [str(value) for value in np.asarray(values).ravel()]
    if values and all(value == good for value in values):
        return good
    if values and all(value == failed for value in values):
        return failed
    return partial


def _disconnected_ratio(corr2, ope, corr3, *, estimator="ensemble"):
    """Vacuum-subtract factorized C3 and form the TMD ratio.

    The reference estimator first averages ``C2*O - C2*<O>`` and the
    denominator ``C2`` over the source axis, then divides. The legacy
    configuration-by-configuration ratio is retained only as an explicit
    reproduction option.

    详细说明（实际实现）
    --------------------
    Args:
        corr2: 形状 ``(sample=Nconf, source, dt)`` 的数组；此处 sample
            轴被当作组态轴传给 ``ensemble_covariance_ratio``（不是重采样
            轴）。要求 ``ndim==3`` 且三轴均 >=1。
        ope: 形状 ``(sample, source, dtau, nz, nb)`` 的数组（ndim==5）；
            前两轴必须与 corr2 一致。
        corr3: 形状 ``(sample, source, dt, dtau, nz, nb)`` 的数组
            （ndim==6），尾随轴必须与 ope.shape[2:] 匹配。
        estimator: 仅接受 ``'ensemble'``（由模块常量
            ``_RATIO_ESTIMATORS=frozenset(('ensemble',))`` 约束）；其它值
            抛 ``ValueError``。源码不再包含逐组态 legacy 估计分支。
    Returns:
        形状 ``(dt, dtau, nz, nb)`` 的 ndarray：内部调用
        ``ensemble_covariance_ratio(c2, op, c3)``（无 indices -> 单行
        全组态 replica）并取 ``result[0]``；即对全 sample 轴与 source
        轴先平均 ``C3 = mean(C2*O) - mean(C2)*mean(O)``（若给 corr3
        则为 mean(corr3)），再除以 ``real(mean(C2))``（形状 ``dt`` 广播）
        的 ensemble ratio。
    Raises:
        ValueError: estimator 不在白名单；corr2 维数/形状不合法；
            ope/corr3 维数或 shape 与 corr2/ope 不匹配；空轴。
        FloatingPointError: 分母 ``real(mean(C2))`` 为 0/非有限，或
            ``ensemble_covariance_ratio`` 输出含非有限值。
    Notes:
        * 该包装把 sample/source 两个轴都折叠为“ensemble & source 平均”，
          与 TMD 主流程 ``run_disconnected_tmd_ratio`` 中调用
          ``ensemble_covariance_ratio(..., indices=...)`` 得到每 replica
          ratio 的核心一致；它不做重采样/协方差/Jackknife。
        * 旧 docstring 提到的“legacy configuration-by-configuration ratio”
          在模块拆分后已删除，仅有 ensemble 路径；保留该文本供历史
          对照，但调用方不应再依赖 legacy 选项。
        * 不做实部投影（除分母按 ensemble 函数取实部；若输入实数则
          分子实数；输入复数则输出复数），不写文件。
    """
    if estimator not in _RATIO_ESTIMATORS:
        raise ValueError(
            f"ratio_estimator 必须来自 {sorted(_RATIO_ESTIMATORS)!r}")

    c2 = np.asarray(corr2)
    op = np.asarray(ope)
    c3 = np.asarray(corr3)
    if c2.ndim != 3:
        raise ValueError("corr2 必须具有 (sample,source,dt) 三轴")
    if op.ndim != 5:
        raise ValueError("ope 必须具有 (sample,source,dtau,nz,nb) 五轴")
    if c3.ndim != 6:
        raise ValueError(
            "corr3 必须具有 (sample,source,dt,dtau,nz,nb) 六轴")
    nsample, nsource, ndt = c2.shape
    if nsample < 1 or nsource < 1 or ndt < 1:
        raise ValueError("corr2 的 sample/source/dt 轴必须非空")
    if op.shape[:2] != (nsample, nsource):
        raise ValueError("corr2 与 ope 的 sample/source 轴不一致")
    if c3.shape != (nsample, nsource, ndt) + op.shape[2:]:
        raise ValueError("corr2/ope/corr3 的 dt 或 observable 轴不一致")

    result = ensemble_covariance_ratio(c2, op, c3)
    return result[0]


def _plateau_points(ratio, dt_max, dt_start, dt_end, cut):
    """枚举 plateau 窗口内的 ``(dt, dtau)`` 数据点坐标。

    Args:
        ratio: 至少三维数组 ``(..., dt, dtau, ...)``；只读取
            ``ratio.shape[1]``（dt 轴）与 ``ratio.shape[2]``（dtau 轴）
            作为上界，不读取数值。实际调用中为 TMD ratio
            ``(Nsample, dt_max, dt_max, nz, nb)``。
        dt_max: 候选 dt 上界（含端点语义见下），用于计算
            ``dt_stop = min(dt_end, dt_max - 1, ratio.shape[1] - 1)``，
            即 dt 实际最大到 ``dt_max-1``，避免超出以 dt_max 为长度的轴。
        dt_start: dt 起始（含）；若 ``dt_start > dt_stop`` 返回空列表。
        dt_end: dt 结束（含，但受 dt_max-1/shape 限制）。
        cut: 插入截断（整数）；``front = cut//2``、``back = cut-front``；
            每个 dt 的 dtau 从 ``front`` 到 ``min(dt-back,
            ratio.shape[2]-1)``（含）。
    Returns:
        list[tuple[int,int]]：按 dt 递增、每个 dt 内 dtau 递增排列的
        ``(dt, dtau)`` 坐标列表；若区间非法/为空返回 ``[]``。不复制
        数据，不检查 finite。dt/dtau 为负或越界可能使结果不合理（负
        range 可能为空，dt 负数由调用方控制）。
    Raises:
        无显式异常（Python range/list 操作）；``ratio`` 维度不足时
        ``ratio.shape[2]`` 触发 IndexError。
    Notes:
        * 该函数是 ``plateau_c0``、``select_plateau_window`` 与
          ``_plateau_status_metadata`` 共用的窗口枚举器：dtau 的
          ``front``/``back`` 留空与源码 ``x_coor`` 的
          ``range(front_remove, dt - back_remove + 1)`` 完全一致。
        * 注意 dt 上界使用 ``dt_max-1`` 而不是 ``dt_max``：当 ratio 的
          dt 轴长为 ``dt_max``（索引 0..dt_max-1）时确保不越界；若
          ``dt_end == dt_max`` 时最后一点会被截掉（与调用方传参相关，
          ``select_plateau_window`` 传入 dt_max=dt_top 时同样如此）。
    """
    front = cut // 2
    back = cut - front
    dt_stop = min(dt_end, dt_max - 1, ratio.shape[1] - 1)
    points = []
    for dt in range(dt_start, dt_stop + 1):
        dtau_stop = min(dt - back, ratio.shape[2] - 1)
        points.extend((dt, dtau) for dtau in range(front, dtau_stop + 1))
    return points


def _aggregate_status(status_by_channel):
    """把逐通道/逐 (z,b) 状态数组聚合为单个状态字符串。

    Args:
        status_by_channel: 任意可被 ``np.asarray`` 转换并展平的状态集合
            （通常为 ``_plateau_status_metadata`` 的 ``status`` 数组，
            形状 ``(nz,nb)``）；元素经 ``_disconnected.aggregate_fit_statuses``
            转为 str。
    Returns:
        str：仅取 ``aggregate_fit_statuses(...)[0]``（丢弃 reason）。
        全为 identifiable/prior_constrained/practically_unidentifiable/
        statistically_unidentifiable 时返回该状态，否则
        ``partially_identifiable``；空输入会由 aggregate 抛 ValueError。
    Raises:
        ValueError: 输入为空（来自 ``aggregate_fit_statuses``）。
    Notes:
        只用于 ``_plateau_status_metadata`` 的聚合字段，不传播具体
        reason 字符串；与 ``aggregate_fit_statuses`` 的“不升级证据”规则
        完全一致。
    """
    return aggregate_fit_statuses(np.asarray(status_by_channel).ravel())[0]


def _plateau_status_metadata(
        ratio, c0_plateau, dt_max, dt_start, dt_end, cut):
    """计算 plateau 窗口的可辨识性/拟合质量/物理结果三层元数据。

    对每个 trailing 通道 ``(z,b)``，检查窗口内 ratio 样本是否全 finite、
    是否有样本间波动；再在样本间协方差上做 SVD/特征保留计算平台常数
    模型 χ²/dof 与 Q 值，并给出 ``identifiable``/``good``/``failed`` 等
    标签。所有输出按 ``c0_plateau.shape[1:]``（通常 ``(nz,nb)``）组织。

    Args:
        ratio: 形状 ``(Nsample, dt, dtau, nz, nb)``（至少要与
            ``c0_plateau.shape[1:]`` 兼容）的不相连 ratio 数组；平台
            窗口点由 :func:`_plateau_points` 从它取。
        c0_plateau: 形状 ``(Nsample, nz, nb)`` 的 plateau 均值数组；
            本函数只用其 ``shape`` 确定样本轴长度与通道形状，不使用其
            数值做质量计算（数值由 ``ratio`` 重算）。
        dt_max, dt_start, dt_end, cut: 平台窗口参数，传
            :func:`_plateau_points`（dt 上界受 ``dt_max-1`` 截断，dtau
            留空同 cut）。
    Returns:
        dict（全部按 ``(nz,nb)`` 或标量，除 ``plateau_status`` 等聚合）：
        * ``plateau_status``：对逐通道 ``status`` 展平聚合后的状态标量
          （np.ndarray 0-d；``_aggregate_status``）；
        * ``plateau_status_by_channel``：``(nz,nb)`` 的 ``U32`` 数组，
          初值 ``statistically_unidentifiable``；对 finite 且有波动的
          通道改为 ``identifiable``（reason='finite fluctuating plateau
          samples'）；全 finite 但无波动理由 'plateau sample has no
          fluctuating mode'；含非 finite 理由 'plateau window contains
          non-finite samples'；样本数<2 时全部理由为 'Nsample=... cannot
          identify plateau variance'；窗口无点理由 'empty plateau window'。
        * ``plateau_sample_rank``：``(nz,nb)`` int64。对 identifiable 通道，
          ``np.linalg.matrix_rank(sample - sample.mean(axis=0), tol=
          1e-12*max(1,max|sample|))``，sample 形状
          ``(Nsample, n_points)``。
        * ``plateau_reason``：``(nz,nb)`` ``U128``，上述原因文本。
        * ``plateau_fit_quality_status``：对逐通道 ``quality`` 展平后的
          聚合标签（``_aggregate_label``；全 good->good、全 failed->
          failed、其它含 not_assessed->partial）。
        * ``plateau_fit_quality_status_by_channel``：``(nz,nb)``
          ``U24``：初值 ``not_assessed``；不可评估（n_sample<2、
          n_points<2、rank<2）保持 not_assessed；covariance 保留特征模
          <2 -> ``failed``；White 化 χ²/dof 与 Q 通过阈值 -> ``good``，
          否则 ``failed``。
        * ``plateau_point_rank``：``(nz,nb)`` int64，窗口点间协方差
          ``np.cov(sample,rowvar=False,ddof=1)`` 经
          ``eigh`` 后保留 ``eig > 1e-12*max(maxeig,0)`` 的模数（在
          good/failed 评估点记录；不可评估保持 0）。
        * ``plateau_chi2_dof``：``(nz,nb)`` float64，不可评估 NaN；可评估
          时 ``value / dof``，其中 sample 点均值 ``sample.mean(axis=0)``
          减全局均值 ``sample.mean()`` 为残差，白化
          ``vec[:,keep].T @ residual / sqrt(eig[keep])``，``value =
          whitened @ whitened``，``dof = n_keep - 1``。
        * ``plateau_q_value``：``(nz,nb)`` float64，有 SciPy 时
          ``chi2_distribution.sf(value, dof)``（上尾 Q 值），否则 NaN。
        * ``plateau_quality_thresholds``：0-d 字符串
          ``"chi2/dof<=10.0;Q>=1e-06"``（来自模块常量）。
        * ``plateau_physical_result_status`` / ``..._by_channel``：逐通道
          ``physical`` 数组初值全 ``unverified`` 且本函数不再改写，
          因此非空时 ``..._by_channel`` 全为 unverified、聚合标量为
          ``unverified``；函数注释明确“单一平台窗只证明局部一致，不能
          证明窗口/tsep/方案稳定”，故即使 quality=good 也保持
          unverified，不升级为 supported。
    Raises:
        ValueError: 来自 ``_aggregate_status`` 的空状态集合；否则无显式
            异常（形状/维度不匹配由 NumPy 抛出，``ratio`` 非至少 3 维时
            ``_plateau_points`` 的 shape[2] 等触发）。
        ImportError: 不会；SciPy 缺失被内部 try/except 置 None（
          q_value 留 NaN，quality 只按 chi2/dof 判定）。
    Notes:
        * 关键数值步骤：``window`` shape ``(Nsample, n_points, nz, nb)``；
          ``flat_samples = window.reshape(Nsample, -1, *window.shape[2:])``
          （当前形状下 -1 即 n_points）；``centered`` 沿 sample 轴去均值，
          ``variance=Σ|centered|²`` 沿 (sample, point) 两轴求和，要求
          ``>0`` 才算有波动；循环对每个 (z,b) 构造
          ``sample=window[:,:,z,b]`` 形状 ``(Nsample,n_points)``，对
          点均值做白化 χ²（检验“平台内各点均值为同一常数”）。
        * ``not_assessed`` 表示协方差/点数不足，不会被当作 good；物理
          状态永远不因本函数变成 supported（仅保留结构上的聚合逻辑）。
        * 输出键名/数组 dtype/形状是上游 npz artifact 契约的一部分
          （``c0_plateau_status_{momentum}.npz``），修改需同步
          ``_tmd_physical_contract`` 等测试。
    """
    # 输出形状取 c0_plateau 的 trailing 轴（通常 (nz, nb)）；所有状态默认失败。
    status = np.full(
        c0_plateau.shape[1:],
        "statistically_unidentifiable",
        dtype="<U32",
    )
    sample_rank = np.zeros(c0_plateau.shape[1:], dtype=np.int64)
    reason = np.full(c0_plateau.shape[1:], "", dtype="<U128")
    quality = np.full(c0_plateau.shape[1:], "not_assessed", dtype="<U24")
    physical = np.full(c0_plateau.shape[1:], "unverified", dtype="<U24")
    chi2_dof = np.full(c0_plateau.shape[1:], np.nan, dtype=np.float64)
    q_value = np.full(c0_plateau.shape[1:], np.nan, dtype=np.float64)
    point_rank = np.zeros(c0_plateau.shape[1:], dtype=np.int64)

    # 样本数<2 或窗口为空时无法估计平台方差；直接写原因并保持默认失败状态。
    if c0_plateau.shape[0] < 2:
        reason[...] = (
            f"Nsample={c0_plateau.shape[0]} cannot identify plateau variance"
        )
    elif not _plateau_points(ratio, dt_max, dt_start, dt_end, cut):
        reason[...] = "empty plateau window"
    else:
        points = _plateau_points(ratio, dt_max, dt_start, dt_end, cut)
        # window: (Nsample, n_points, nz, nb)，取窗口内每个 (dt,dtau) 切片。
        window = np.stack(
            [ratio[:, dt, dtau] for dt, dtau in points], axis=1)
        finite = np.all(np.isfinite(window), axis=(0, 1))
        # 展平 n_points 轴后沿 sample 轴中心化，逐 (z,b) 求总 variance；
        # 必须全 finite 且有样本间波动（variance>0）才算 identifiable。
        flat_samples = window.reshape(window.shape[0], -1, *window.shape[2:])
        centered = flat_samples - np.mean(flat_samples, axis=0, keepdims=True)
        variance = np.sum(np.abs(centered) ** 2, axis=(0, 1))
        identifiable = finite & (variance > 0.0)
        status[identifiable] = "identifiable"
        reason[identifiable] = "finite fluctuating plateau samples"
        reason[~finite] = "plateau window contains non-finite samples"
        reason[finite & ~identifiable] = (
            "plateau sample has no fluctuating mode")

        n_points = len(points)
        n_sample = window.shape[0]
        try:
            from scipy.stats import chi2 as chi2_distribution
        except ImportError:
            chi2_distribution = None
        for z_index in range(c0_plateau.shape[1]):
            for b_index in range(c0_plateau.shape[2]):
                if not identifiable[z_index, b_index]:
                    continue
                # 逐 (z,b) 取 (Nsample, n_points) 矩阵；先算样本去均值后的
                # 数值秩，少于 2 点/2 样本/秩<2 时不做 chi2（not_assessed）。
                sample = window[:, :, z_index, b_index]
                rank = int(np.linalg.matrix_rank(
                    sample - sample.mean(axis=0, keepdims=True),
                    tol=1.0e-12 * max(1.0, float(np.max(np.abs(sample))))))
                sample_rank[z_index, b_index] = rank
                if n_sample < 2 or n_points < 2 or rank < 2:
                    quality[z_index, b_index] = "not_assessed"
                    continue
                # 点间协方差（列=数据点，行=样本；ddof=1），特征分解保留正模。
                covariance = np.cov(sample, rowvar=False, ddof=1)
                covariance = (covariance + covariance.T) * 0.5
                eig, vec = np.linalg.eigh(covariance)
                keep = eig > 1.0e-12 * max(float(eig[-1]), 0.0)
                point_rank[z_index, b_index] = int(np.count_nonzero(keep))
                if np.count_nonzero(keep) < 2:
                    quality[z_index, b_index] = "failed"
                    continue
                # 平台常数检验：各点样本均值相对所有点总均值应为 0；
                # 在保留特征模态上白化后取平方和，dof = n_keep - 1。
                residual = sample.mean(axis=0) - sample.mean()
                whitened = vec[:, keep].T @ residual / np.sqrt(eig[keep])
                value = float(whitened @ whitened)
                dof = int(np.count_nonzero(keep) - 1)
                chi2_dof[z_index, b_index] = value / dof
                if chi2_distribution is not None:
                    q_value[z_index, b_index] = float(
                        chi2_distribution.sf(value, dof))
                quality_ok = (
                    np.isfinite(value)
                    and chi2_dof[z_index, b_index]
                    <= _PLATEAU_CHI2_DOF_MAX
                    and (chi2_distribution is None or
                         q_value[z_index, b_index] >= _PLATEAU_Q_MIN)
                )
                # 仅 chi2/dof<=10 且（有 SciPy 时）Q>=1e-6 才记 good。
                quality[z_index, b_index] = (
                    "good" if quality_ok else "failed")
                # A single plateau window proves local consistency, not
                # window/tsep/scheme stability of a physical matrix element.
                # Keep the stronger status unverified even when quality passes.

    quality_values = quality.ravel().tolist()
    quality_status = (
        "good" if all(value == "good" for value in quality_values)
        else "failed" if all(value == "failed" for value in quality_values)
        else "partial")
    physical_values = physical.ravel().tolist()
    physical_status = (
        "supported" if all(value == "supported" for value in physical_values)
        else "unsupported" if all(value == "unsupported" for value in physical_values)
        else "unverified")

    return {
        "plateau_status": np.asarray(_aggregate_status(status)),
        "plateau_status_by_channel": status,
        "plateau_sample_rank": sample_rank,
        "plateau_reason": reason,
        "plateau_fit_quality_status": np.asarray(quality_status),
        "plateau_fit_quality_status_by_channel": quality,
        "plateau_point_rank": point_rank,
        "plateau_chi2_dof": chi2_dof,
        "plateau_q_value": q_value,
        "plateau_quality_thresholds": np.asarray(
            f"chi2/dof<={_PLATEAU_CHI2_DOF_MAX};Q>={_PLATEAU_Q_MIN}"),
        "plateau_physical_result_status": np.asarray(physical_status),
        "plateau_physical_result_status_by_channel": physical,
    }


def run_disconnected_tmd_ratio(corr_2pt_all, ope_all, conf_ids,
                               run_dir, logger=print,
                               NT=72, nz=24, nb=1,
                               dt_max=20, dt_start=7, dt_end=10,
                               cut=6, p0=None, momentum='P200',
                               z_s=0, ratio_estimator='ensemble',
                               a_fm=0.1053, sumratio_threshold_fm=0.6,
                               sumratio_tsep_max=14,
                               sumratio_cuts=(1, 2, 3),
                               bootstrap_samples=200,
                               legacy_fit=True):
    """不相连胶子 TMD ratio + 逐 (z,b) 拟合（code_1.py 算法，b⊥ 扩展）。

    Args:
        corr_2pt_all: {conf_id: {f'corr_pp_{mom}': (source,dt)}} 源分辨核子 2pt。
        ope_all:      {conf_id: {'tmd': (nz, nb, Nt)}} 梯度流 TMD 算符
                      逐时间片空间求和（实数）。
        conf_ids:     组态列表（jackknife 重采样轴）。
        run_dir:      输出目录（analysis/tmd_ratio/）。
        nz:           z 方向格点数（OPE 的 z 维长度）。
        nb:           b⊥ 维长度。
        momentum:     动量标签（'P200' 等，用于命名输出文件）。
        z_s:          比值参考 z 索引（保留参数，备用）。
        ratio_estimator: 仅接受 ``"ensemble"``；逐组态 ratio 路径已删除。
        bootstrap_samples: 非 jackknife 路径的 bootstrap replica 数；默认
            200 保持旧调用兼容，生产工作流应显式提高并记录该值。
    Returns:
        ch_results: {hadron: {'ratio', 'c0', 'c1', 'dE', 'chi2', 'x_coor'}}
            c0/c1/dE/chi2 形状 (Nsample, nz, nb)。


    详细契约（数据轴、重采样、状态、产物与边界）
    --------------------------------------------
    Args（扩展说明）:
        * ``corr_2pt_all[conf_id][f'corr_pp_{momentum}']``：源分辨核子
          2pt 数组，堆叠后须为 ``(Nconf, NT, dt>=dt_max)``（三维；第二
          轴必须恰为 ``NT``），实部有效，显著虚部（阈值
          ``1e-12*max(1,max|real|)``）直接 ``ValueError``；取实部并截取
          ``[..., :dt_max]``。``conf_ids`` 决定组态轴顺序与 Nconf。
        * ``ope_all[conf_id]['tmd']``：梯度流涂抹 TMD 胶子算符逐时间片
          空间求和，单组态形状 ``(nz, nb, Nt)``（实数/取 real），堆叠后
          ``(Nconf, nz, nb, Nt)``，转置为 ``(Nconf, tau=Nt, nz, nb)``
          再对每个源时做相对时间 roll 得 ``(Nconf, NT, dt_max, nz, nb)``；
          传参 ``nz/nb`` 必须与输入一致，``NT`` 与输入时间轴一致（代码
          未先验证 OPE 形状，赋值/转置阶段 NumPy 报错）。
        * ``NT=72``：时间格点数（同时用于 C2 第二轴验证、OPE 源时循环
          与 ``_ope_rel`` 形状）；``dt_max=20``：相对时间截断同时决定
          ratio 的 dt/dtau 两轴长度与 plateau/Sumratio 上界；
          ``dt_start=7, dt_end=10`` 为三参数拟合 dt 窗；``cut=6`` 左右
          各留 ``front=3, back=3`` 个插入时间。
        * ``p0``：三参数 ``{'c0','c1','dE'}`` 初值，默认
          ``{'c0':0.6,'c1':-2,'dE':1}``；``momentum='P200'`` 用于输入键
          ``corr_pp_<momentum>`` 与输出文件名；``z_s=0`` 为保留参数，
          函数体内未使用。``ratio_estimator='ensemble'`` 校验后记录
          metadata，当前仅支持 ensemble 路径。
        * ``a_fm=0.1053``（格距 fm）、``sumratio_threshold_fm=0.6``（物理
          最小 t_sep 阈值 fm）、``sumratio_tsep_max=14``、``
          sumratio_cuts=(1,2,3)``：仅驱动 Sumratio 差分部分：
          ``tsep_limit = min(sumratio_tsep_max, dt_max-1)``，
          ``tmin = physical_tmin(a_fm, sumratio_threshold_fm)``，
          ``valid_cuts = {int(c) for c in sumratio_cuts if 0 <= c <=
          tsep_limit//2}``；当 valid_cuts 非空且 ``tsep_limit > tmin+1``
          时调用 ``fit_forward_sumratio_difference(ratio, ratio_original,
          tmin=tmin, cuts=valid_cuts, tsep_max=tsep_limit)`` 并保存
          artifact。
        * ``bootstrap_samples=200``：非 jackknife 路径的 bootstrap
          replica 数（必须是非 bool 正整数，否则 ValueError）；在
          Nconf>=2 且 ``jack=False`` 时作为 Nsample，记录在 metadata。
          ``legacy_fit=True``：是否执行逐 (z,b) 三参数拟合循环；False
          时跳过该循环、fit_reason_by_channel 覆盖为 legacy disabled 文案
          且三参数状态保持默认失败，但 plateau_c0/状态元数据/Sumratio
          差分仍照常计算落盘。
    Returns:
        ``ch_results``：仅一个通道 ``'proton'``（因为 channels 固定
        ``[('proton','corr_pp','proton')]``），字典包含：
        * 主数据：``ratio``（``(Nsample,dt_max,dt_max,nz,nb)``，Nconf<2
          时第一轴 1 且全 NaN；Nconf>=2 时按 jack/boot 重采样）、
          ``c0,c1,dE,chi2``（``(Nsample,nz,nb)``；Nconf<2 时第一轴 1 全
          NaN；legacy_fit=False 时保持全 NaN）、``x_coor``（普通分支为
          ``[(dt,dtau),...]`` 列表，Nconf<2 分支为 ``[]``）；
          ``c0_central,c1_central,dE_central,chi2_central``（shape
          ``(nz,nb)`` 的中心全组态拟合；Nconf<2 全 NaN）；
          ``central_fit_status``/``central_fit_reason``（shape
          ``(nz,nb)``，后者在 Nconf<2 分支未放入返回字典；普通分支包含）
          与 ``c0_plateau``（``(Nsample,nz,nb)``，来自 plateau_c0）。
        * 三参数拟合状态：``fit_status``（聚合标量 str）、
          ``fit_status_by_channel``（``(nz,nb)`` U32）、
          ``effective_rank_by_channel``/``sample_rank_by_channel``
          （int64 形状 ``(nz,nb)``）、``required_rank_by_channel``（值
          ``len(p0)=3``）、``fit_reason_by_channel``（str U128）、
          ``fit_quality_status``（``_aggregate_label`` 聚合）与
          ``fit_quality_status_by_channel``（good/failed/partial/not_assessed）、
          ``physical_result_status``（聚合；通常 unverified）与
          ``physical_result_status_by_channel``（恒 unverified/unsupported
          依分支）; ``effective_rank``/``sample_rank``/``required_rank``/
          ``fit_reason`` 仅在 Nconf<2 返回分支有部分标量，普通分支返回
          字典顶层不含这三个标量（文件里有）。
        * plateau 状态：``plateau_status``（聚合 str）、
          ``plateau_status_by_channel``、``plateau_sample_rank``、
          ``plateau_reason``、``plateau_fit_quality_status``（聚合 str）、
          ``plateau_physical_result_status``（聚合 str）；普通分支另有
          ``plateau_sample_rank`` 等来自 ``_plateau_status_metadata`` 的
          数组（见其返回键；Nconf<2 分支仅部分放入返回字典）。
        * Sumratio：``sumratio_difference``（dict 或 None；即
          ``fit_forward_sumratio_difference`` 结果，条件不满足/跳过时为
          None）；``ratio_estimator``、``resampling_kind``（
          ``'jackknife'``/``'bootstrap'``/``'none'``）、``Nsample``。
        * 异常/边界注意：普通分支返回的 ``central_fit_reason`` 等键并非
          所有分支都一致完整；下游应优先读取磁盘 npz artifact（字段
          见下）。
    Raises:
        ValueError: ``ratio_estimator`` 非 ensemble；``bootstrap_samples``
            非正整数/bool；或输入 C2/OPE 形状、显著虚部等校验失败；内部
            ``fit``/``fit_central``/``FitParams`` 触发的参数/形状错误。
        FloatingPointError: ensemble ratio 分母为零/非有限或输出非有限，
            或 ratio 虚部残差 >1e-12。
        OSError: 输出目录/文件写入失败。
        ImportError: ``plot``/SciPy 等延迟导入缺失时由对应调用抛出
            （``run_disconnected_tmd_ratio`` 本身仅延迟导入 fitter/
            sumratio，不导入 matplotlib；状态元数据里 SciPy 缺失被捕获
            为 None）。
    Notes（落盘文件与流程）:
        * 输出目录 ``os.path.join(run_dir, 'analysis', 'tmd_ratio')``。
          无论 Nconf 大小，先写 ratio 的两个 npy。
        * Nconf<2：单组态分支写全 NaN ``0_fit_data_{mom}.npz``
          与 ``1_fit_report_{mom}.txt``（字段清单含 c0/c1/dE/chi2、
          central 数组、fit_status_by_channel、effective/sample/required
          rank、fit_reason、fit_quality_status、physical_result_status、
          ratio_estimator、resampling_kind='none'、Nsample、bootstrap_
          samples、ratio_original、bootstrap_indices(空)、resampling_seed
          (-1)、sha256('none')、conf_ids）；写全 NaN
          ``c0_plateau_{mom}.npy`` 与 ``c0_plateau_status_{mom}.npz``
          （_plateau_status_metadata 会因 Nsample=1 给出不可辨识原因）；
          记录日志后 ``continue``（不计算 Sumratio 差分）。
        * Nconf>=2：normal 分支逐 z,b 调用 ``fit``（replica）与
          ``fit_central``（中心；抛 ValueError/FloatingPointError/
          LinAlgError 时被捕获为 central_fit_status=
          'statistically_unidentifiable' 与 central_fit_reason=
          'central_fit_failed:{Type}:{msg}'，central 数值保持 NaN）；
          fit_status 门由 fit_identifiability（Ndata vs len(p0)=3，
          effective_rank/sample_rank）与 fit_status_from_samples 产生；
          fit_quality 的阈值见模块 docstring（finite fraction>=0.9、
          median raw chi2<=10.0、cond finite）；physical 恒 unverified。
          报告文本逐 (z,b) 写 cond/status/ranks/quality/median chi2，
          失败时追加 fit skipped，成功时追加 last successful replica fit
          （不是 central fit）、central status/reason、central c0 与
          chi2/dof，并在 logger 打印 c0 均值±误差（sem）。
        * 写 ``1_fit_report_{mom}.txt``（在 lines[7] 插入汇总 fit_status/
          fit_reason）、``0_fit_data_{mom}.npz``（含全部数组、聚合标量
          ``fit_status/fit_reason/fit_quality_status/physical_result_status``、
          ``effective_rank=np.min(effective_rank_by_channel)``、
          ``sample_rank=np.min(sample_rank_by_channel)``、
          required_rank、fit_quality_thresholds 字符串、比例/求和元数据、
          ratio_original、bootstrap_indices、resampling_seed、sha256、
          conf_ids）；随后写 ``c0_plateau_{mom}.npy`` 与
          ``c0_plateau_status_{mom}.npz``；满足 Sumratio 条件时写
          ``sumratio_difference_{mom}.npz``（含 fit 字典字段 + a_fm/
          threshold_fm/momentum/conf_ids/Nsample/bootstrap_samples/
          resampling_kind/bootstrap_indices/resampling_seed/
          resampling_index_sha256/ratio_estimator）。
        * ``legacy_fit=False`` 时循环不执行，状态数组保持初始化值
          （statistically_unidentifiable），fit_reason 统一为 legacy
          disabled 文案，报告仍写入，三参数 c0 等全 NaN；plateau/Sumratio
          仍计算并可能给出可用平台估计。这是为“只消费 Sumratio
          artifact”的工作流保留的路径。
        * 本函数不做绘图（由调用方另调 ``plot_tmd_c0``/``plot_tmd_ratio``
          / ``plot_tmd_pdf``）；不做独立物理验收，``physical_result_
          status`` 保持 unverified/unsupported；不要把 ``Nsample`` 与
          ``Nconf`` 混同（bootstrap 时 Nsample=bootstrap_samples）。
        * 报错/异常不吞 IO/NumPy 错误；单 z,b 拟合失败通过状态数组与
          日志表达，不中断整个循环（但 fit_central 的特定异常被捕获为
          失败状态）。
    """
    from ._fitter import (FitParams, covariance_effective_rank,
                          covariance_sample_rank, fit, fit_central,
                          fit_identifiability)

    # 只允许 ensemble 估计量（旧逐组态路径已删除）；bootstrap_samples 严格正整数。
    if ratio_estimator not in _RATIO_ESTIMATORS:
        raise ValueError(
            f"ratio_estimator 必须来自 {sorted(_RATIO_ESTIMATORS)!r}")
    if (isinstance(bootstrap_samples, (bool, np.bool_))
            or not isinstance(bootstrap_samples, (int, np.integer))
            or bootstrap_samples <= 0):
        raise ValueError("bootstrap_samples 必须是正整数")
    bootstrap_samples = int(bootstrap_samples)

    if p0 is None:
        p0 = {"c0": 0.6, "c1": -2, "dE": 1}

    Nconf = len(conf_ids)
    Nsample = max(Nconf, 1)
    # 重采样方式选择：delete-one jackknife 需样本数显著大于数据点数；
    # 小样本用 bootstrap（Nsample=200 满秩协方差，svdcut 下拟合稳定）。
    # 守卫：Nconf<2 禁用 jackknife（n−1=0 除零 → 全 NaN）
    # 拟合窗：τ 窗对每个 dt 左右各留 front/back 个插入点。
    front_remove = cut // 2
    back_remove = cut - front_remove
    # 真实数据点计数（与下方 x_coor 同式）：Σ_dt max(dt−front−back+1, 0)
    Ndata_est = sum(max(dt - front_remove - back_remove + 1, 0)
                    for dt in range(dt_start, dt_end + 1))
    # jackknife 需要组态数显著大于数据点数；否则 bootstrap 取 bootstrap_samples；
    # 单组态则 Nsample=1 且后续走不重采样直通分支。
    jack = (Nconf >= 2) and (Nconf > Ndata_est)
    if not jack:
        Nsample = bootstrap_samples
    if Nconf < 2:
        Nsample = 1     # 单组态：重采样无统计意义，走下方直通分支
    out_dir = os.path.join(run_dir, 'analysis', 'tmd_ratio')
    os.makedirs(out_dir, exist_ok=True)

    channels = [('proton', 'corr_pp', 'proton')]
    ch_results = {}

    for ch_key, k2, had_name in channels:
        logger(f"\n  Channel: {had_name} at {momentum} (TMD, b⊥={nb} vals)")

        key2 = f'{k2}_{momentum}'
        _corr = np.stack([np.asarray(corr_2pt_all[cid][key2]) for cid in conf_ids])
        if _corr.ndim != 3:
            raise ValueError(
                "TMD physical input requires source-resolved C2 with shape "
                f"(Nsample,source,dt); got {_corr.shape}")
        if _corr.shape[1] != NT or _corr.shape[2] < dt_max:
            raise ValueError(
                "source-resolved C2 must have shape (Nsample,NT,dt>=dt_max)")
        if np.max(np.abs(_corr.imag), initial=0.0) > 1e-12 * max(
                1.0, float(np.max(np.abs(_corr.real)))):
            raise ValueError("C2 contains a material imaginary component")
        # 验证通过后仅保留实数 C2 并截取到 dt_max：形状 (Nconf, source=NT, dt_max)。
        _corr = np.asarray(_corr.real[:, :, :dt_max], dtype=np.float64)
        # OPE tmd: (Nconf, nz, nb, Nt) → (Nconf, tau, z, b)
        _ope = np.stack([np.real(ope_all[cid]['tmd']) for cid in conf_ids])
        _ope = _ope.transpose(0, 3, 1, 2)   # (Nconf, Nt, nz, nb)

        # 固定源时 ti：把 OPE 时间轴循环平移 -ti 并截前 dt_max，得到
        # _ope_rel[conf, source, dtau, z, b]（与 _corr 的 source/dt 对齐）。
        _ope_rel = np.zeros((Nconf, NT, dt_max, nz, nb), dtype=np.float64)
        for ti in range(NT):
            ope_shift = np.roll(_ope, -ti, axis=1)
            _ope_rel[:, ti, :, :, :] = ope_shift[:, :dt_max, :, :]

        if Nconf < 2:
            # 单组态直通：ratio 全 NaN 占位，记录 resampling_seed/index 为无。
            indices = None
            ratio = np.full(
                (1, dt_max, dt_max, nz, nb), np.nan, dtype=np.float64)
            ratio_original = ratio[0]
            resampling_seed = None
            index_sha256 = None
        else:
            # Nconf>=2：共享索引矩阵（jack 或 bootstrap）并算逐 replica ratio；
            # central 用全组态单行索引；同时记录索引的 sha256 供审计。
            resampling_seed = 0
            indices = shared_resampling_indices(
                Nconf, jack, Nsample=Nsample, seed=resampling_seed)
            index_sha256 = hashlib.sha256(
                np.asarray(indices, dtype='<i8').tobytes(order='C')).hexdigest()
            ratio = ensemble_covariance_ratio(
                _corr, _ope_rel, indices=indices)
            ratio_original = ensemble_covariance_ratio(
                _corr, _ope_rel,
                indices=np.arange(Nconf, dtype=np.int64)[None, :])[0]
        # 输入已取 real，理论上应实数；出现显著虚部即 fail-closed，否则投影实部。
        if np.iscomplexobj(ratio):
            if np.max(np.abs(ratio.imag)) > 1e-12:
                raise FloatingPointError(
                    "TMD ratio acquired a material imaginary residual")
            ratio = ratio.real
        np.save(os.path.join(out_dir, f'ratio_{had_name}_{momentum}.npy'), ratio)
        np.save(
            os.path.join(out_dir, f'ratio_original_{had_name}_{momentum}.npy'),
            np.asarray(ratio_original).real)

        # 逐 (z,b) 相关拟合（Nconf<2 时跳过——协方差奇异，统计无意义）
        if Nconf < 2:
            # 单组态失败关闭：写入结构完整的 NaN/状态 artifact，供下游识别。
            fit_reason = (
                f"Nconf={Nconf} cannot support delete-one jackknife covariance"
            )
            required_rank = len(p0)
            fit_status_by_channel = np.full(
                (nz, nb), "statistically_unidentifiable", dtype="<U32")
            effective_rank_by_channel = np.zeros(
                (nz, nb), dtype=np.int64)
            sample_rank_by_channel = np.zeros((nz, nb), dtype=np.int64)
            required_rank_by_channel = np.full(
                (nz, nb), required_rank, dtype=np.int64)
            fit_reason_by_channel = np.full(
                (nz, nb), fit_reason, dtype="<U128")
            fit_quality_by_channel = np.full(
                (nz, nb), "failed", dtype="<U24")
            physical_result_by_channel = np.full(
                (nz, nb), "unsupported", dtype="<U24")
            para_c0 = np.full((1, nz, nb), np.nan)
            para_c1 = np.full((1, nz, nb), np.nan)
            para_dE = np.full((1, nz, nb), np.nan)
            chi2 = np.full((1, nz, nb), np.nan)
            c0_central = np.full((nz, nb), np.nan)
            c1_central = np.full((nz, nb), np.nan)
            de_central = np.full((nz, nb), np.nan)
            chi2_central = np.full((nz, nb), np.nan)
            central_status = np.full(
                (nz, nb), "statistically_unidentifiable", dtype="<U32")
            c0_plateau = np.full((1, nz, nb), np.nan)
            report_lines = [
                "=" * 70,
                f"  TMD Fit Report: {had_name}, {momentum}, Nconf={Nconf}",
                "=" * 70,
                "fit status = statistically_unidentifiable",
                "effective covariance rank = 0",
                "sample covariance rank = 0",
                f"required parameter rank = {required_rank}",
                f"fit skipped: {fit_reason}",
                "",
            ]
            with open(os.path.join(
                    out_dir, f'1_fit_report_{momentum}.txt'), 'w') as f:
                f.write("\n".join(report_lines))
            # 单组态 0_fit_data 包含 NaN 参数、逐通道状态、审计元数据。
            np.savez(
                os.path.join(out_dir, f'0_fit_data_{momentum}.npz'),
                c0=para_c0,
                c1=para_c1,
                dE=para_dE,
                chi2=chi2,
                c0_central=c0_central,
                c1_central=c1_central,
                dE_central=de_central,
                chi2_central=chi2_central,
                central_fit_status=central_status,
                fit_status=np.asarray("statistically_unidentifiable"),
                effective_rank=np.asarray(0, dtype=np.int64),
                sample_rank=np.asarray(0, dtype=np.int64),
                required_rank=np.asarray(required_rank, dtype=np.int64),
                fit_reason=np.asarray(fit_reason),
                fit_status_by_channel=fit_status_by_channel,
                effective_rank_by_channel=effective_rank_by_channel,
                sample_rank_by_channel=sample_rank_by_channel,
                required_rank_by_channel=required_rank_by_channel,
                fit_reason_by_channel=fit_reason_by_channel,
                fit_quality_status=np.asarray("failed"),
                fit_quality_status_by_channel=fit_quality_by_channel,
                physical_result_status=np.asarray("unsupported"),
                physical_result_status_by_channel=physical_result_by_channel,
                ratio_estimator=np.asarray(ratio_estimator),
                resampling_kind=np.asarray("none"),
                Nsample=np.asarray(Nsample, dtype=np.int64),
                bootstrap_samples=np.asarray(
                    bootstrap_samples, dtype=np.int64),
                ratio_original=np.asarray(ratio_original).real,
                bootstrap_indices=np.asarray([], dtype=np.int64),
                resampling_seed=np.asarray(-1, dtype=np.int64),
                resampling_index_sha256=np.asarray("none"),
                conf_ids=np.asarray(conf_ids, dtype=np.int64),
            )
            np.save(
                os.path.join(out_dir, f'c0_plateau_{momentum}.npy'),
                c0_plateau,
            )
            plateau_metadata = _plateau_status_metadata(
                ratio, c0_plateau, dt_max, dt_start, dt_end, cut)
            np.savez(
                os.path.join(
                    out_dir, f'c0_plateau_status_{momentum}.npz'),
                **plateau_metadata,
            )
            logger(f"  fit skipped: {fit_reason}; saved NaN fit artifacts")
            ch_results[had_name] = {
                'ratio': ratio, 'c0': para_c0, 'c1': para_c1,
                'dE': para_dE, 'chi2': chi2, 'x_coor': [],
                'c0_central': c0_central, 'c1_central': c1_central,
                'dE_central': de_central, 'chi2_central': chi2_central,
                'central_fit_status': central_status,
                'c0_plateau': c0_plateau,
                'fit_status': 'statistically_unidentifiable',
                'plateau_status': str(plateau_metadata['plateau_status']),
                'plateau_fit_quality_status': str(
                    plateau_metadata['plateau_fit_quality_status']),
                'plateau_physical_result_status': str(
                    plateau_metadata['plateau_physical_result_status']),
                'effective_rank': 0, 'sample_rank': 0,
                'required_rank': required_rank, 'fit_reason': fit_reason,
                'fit_status_by_channel': fit_status_by_channel,
                'effective_rank_by_channel': effective_rank_by_channel,
                'sample_rank_by_channel': sample_rank_by_channel,
                'required_rank_by_channel': required_rank_by_channel,
                'fit_reason_by_channel': fit_reason_by_channel,
                'fit_quality_status': 'failed',
                'fit_quality_status_by_channel': fit_quality_by_channel,
                'physical_result_status': 'unsupported',
                'physical_result_status_by_channel': physical_result_by_channel,
                'ratio_estimator': ratio_estimator,
                'resampling_kind': 'none',
                'Nsample': Nsample,
            }
            continue

        # 逐 (z,b) 相关拟合（front/back_remove 已在重采样选择处计算）
        # 拟合数据点坐标：每个 dt 取中间 [front, dt-back] 的 dtau（左右留空 cut）。
        x_coor = [(dt, dtau)
                  for dt in range(dt_start, dt_end + 1)
                  for dtau in range(front_remove, dt - back_remove + 1)]
        Ndata = len(x_coor)

        para_c0 = np.full((Nsample, nz, nb), np.nan)
        para_c1 = np.full((Nsample, nz, nb), np.nan)
        para_dE = np.full((Nsample, nz, nb), np.nan)
        chi2 = np.full((Nsample, nz, nb), np.nan)
        c0_central = np.full((nz, nb), np.nan)
        c1_central = np.full((nz, nb), np.nan)
        de_central = np.full((nz, nb), np.nan)
        chi2_central = np.full((nz, nb), np.nan)
        central_status = np.full(
            (nz, nb), "statistically_unidentifiable", dtype="<U32")
        central_reason = np.full((nz, nb), "", dtype="<U160")
        fit_status_by_channel = np.full(
            (nz, nb), "statistically_unidentifiable", dtype="<U32")
        effective_rank_by_channel = np.zeros((nz, nb), dtype=np.int64)
        sample_rank_by_channel = np.zeros((nz, nb), dtype=np.int64)
        required_rank_by_channel = np.full(
            (nz, nb), len(p0), dtype=np.int64)
        fit_reason_by_channel = np.full((nz, nb), "", dtype="<U128")
        fit_quality_by_channel = np.full(
            (nz, nb), "not_assessed", dtype="<U24")
        physical_result_by_channel = np.full(
            (nz, nb), "unverified", dtype="<U24")

        report_lines = [
            "=" * 70,
            f"  TMD Fit Report: {had_name}, {momentum}, Nconf={Nconf}",
            "=" * 70,
            f"  t_sep range : [{dt_start}, {dt_end}]",
            f"  cut         : {cut}",
            f"  Nsample     : {Nsample}",
            f"  jackknife   : {jack}",
            f"  nz x nb     : {nz} x {nb}",
            "=" * 70, "",
        ]

        t0_fit = time.perf_counter()
        fitpa = FitParams(
            p0=dict(p0), dt_start=dt_start, dt_end=dt_end,
            svdcut=1.0e-6, jacobian=model_ratio_jacobian)
        # legacy_fit=False 时整个循环不执行（仅保留 plateau/Sumratio 路径）。
        for _z in (range(nz) if legacy_fit else range(0)):
            for _b in range(nb):
                # 取该 (z,b) 的 replica 样本列 (Nsample, Ndata)。
                sub_sample = np.zeros((Nsample, Ndata))
                for i, (dt, dtau) in enumerate(x_coor):
                    sub_sample[:, i] = ratio[:, dt, dtau, _z, _b]
                # 逐 replica 拟合 (c0,c1,dE)；返回 fit_result/cov/cond/last_fit。
                _fit_result, cov, cond, _last_fit = fit(
                    sub_sample, x_coor, model_ratio, fitpa,
                    jackknife=jack)
                # 同坐标取全组态 central 数据，并用 replica 协方差做 central fit。
                central_sample = np.array([
                    ratio_original[dt, dtau, _z, _b]
                    for dt, dtau in x_coor
                ], dtype=np.float64)
                try:
                    _central_fit, central_fit_status, central_fit_reason, \
                        central_metadata = fit_central(
                            central_sample, x_coor, model_ratio, fitpa, cov,
                            jackknife=jack)
                except (ValueError, FloatingPointError,
                        np.linalg.LinAlgError) as exc:
                    _central_fit = None
                    central_fit_status = "statistically_unidentifiable"
                    central_fit_reason = (
                        f"central_fit_failed:{type(exc).__name__}:{exc}")
                    central_metadata = {}
                central_status[_z, _b] = central_fit_status
                central_reason[_z, _b] = central_fit_reason
                if _central_fit is not None:
                    c0_central[_z, _b] = float(_central_fit.pmean["c0"])
                    c1_central[_z, _b] = float(_central_fit.pmean["c1"])
                    de_central[_z, _b] = float(_central_fit.pmean["dE"])
                    chi2_central[_z, _b] = float(
                        central_metadata["chi2_dof"])
                # 两级可辨识门：协方差秩（SVD 截断后）/样本秩，然后合并 fit 标注。
                effective_rank = covariance_effective_rank(
                    cov, svdcut=fitpa.svdcut)
                sample_rank = covariance_sample_rank(cov)
                required_rank = len(p0)
                gate_ok, gate_reason = fit_identifiability(
                    Ndata, required_rank, effective_rank,
                    sample_rank=sample_rank)
                fit_status, fit_reason, _ = fit_status_from_samples(
                    _fit_result, _last_fit,
                    failure_reason=None if gate_ok else gate_reason)
                fit_status_by_channel[_z, _b] = fit_status
                effective_rank_by_channel[_z, _b] = effective_rank
                sample_rank_by_channel[_z, _b] = sample_rank
                fit_reason_by_channel[_z, _b] = fit_reason
                chi2_values = np.asarray(_fit_result["chi2"], dtype=float)
                # fit_quality 门：有限 chi2 比例>=0.9，中位 chi2<=10，cond finite，
                # 且状态可辨识/prior（注意比较的是原始 chi2，不是除 dof）。
                finite_fraction = float(np.mean(np.isfinite(chi2_values)))
                finite_chi2 = chi2_values[np.isfinite(chi2_values)]
                median_chi2 = (
                    float(np.median(finite_chi2)) if finite_chi2.size else np.nan)
                quality_ok = (
                    fit_status in ("identifiable", "prior_constrained")
                    and finite_fraction >= _FIT_FINITE_FRACTION_MIN
                    and np.isfinite(median_chi2)
                    and median_chi2 <= _FIT_CHI2_DOF_MAX
                    and np.isfinite(cond)
                )
                fit_quality_by_channel[_z, _b] = (
                    "good" if quality_ok else "failed")
                # A local fit cannot support the physical claim without
                # window/scheme stability and the separate plateau gates.
                physical_result_by_channel[_z, _b] = "unverified"
                # 保存逐 replica 参数序列（失败样本为 NaN），写报告段落。
                para_c0[:, _z, _b] = _fit_result["c0"]
                para_c1[:, _z, _b] = _fit_result["c1"]
                para_dE[:, _z, _b] = _fit_result["dE"]
                chi2[:, _z, _b] = _fit_result["chi2"]
                report_lines += [
                    f"z={_z} b={_b} cond={cond:.3g}", "-" * 56,
                    f"fit status = {fit_status}",
                    f"effective covariance rank = {effective_rank}",
                    f"sample covariance rank = {sample_rank}",
                    f"required parameter rank = {required_rank}", "",
                    f"fit quality status = {fit_quality_by_channel[_z, _b]}",
                    f"median chi2/dof = {median_chi2:.4g}",
                    f"physical result status = unverified", "",
                ]

                if fit_status not in ("identifiable", "prior_constrained"):
                    report_lines += [f"fit skipped: {fit_reason}", ""]
                    logger(
                        f"  z={_z} b={_b}: fit skipped "
                        f"({fit_reason})")
                    continue

                if _last_fit is not None:
                    report_lines.append(
                        "last successful replica fit (not the central fit):")
                    report_lines.append(_last_fit.format(maxline=True))
                report_lines += [
                    f"central fit status = {central_fit_status}; "
                    f"reason = {central_fit_reason}",
                    f"central c0 = {c0_central[_z, _b]:.8g}",
                    f"central chi2/dof = {chi2_central[_z, _b]:.6g}",
                ]
                report_lines += ["", ""]

                finite = np.isfinite(para_c0[:, _z, _b])
                if np.any(finite):
                    values = para_c0[finite, _z, _b]
                    error = sem(values, jack) if values.size > 1 else np.nan
                    logger(
                        f"  z={_z} b={_b}: c0={values.mean():.4g} ± "
                        f"{error:.4g}  status={fit_status}")

        # legacy 模式关闭时统一说明原因（状态保持初始化失败但写清语义）。
        if not legacy_fit:
            fit_reason_by_channel[:] = (
                "legacy three-parameter fit disabled; "
                "use Sumratio-difference artifact")
            report_lines.append(
                "legacy three-parameter fit disabled; "
                "use Sumratio-difference artifact")
        # 汇总 (z,b) 通道状态/质量/物理标签；fit_reason 由 aggregate 合并原因。
        fit_status, fit_reason = aggregate_fit_statuses(
            fit_status_by_channel.ravel(), fit_reason_by_channel.ravel())
        fit_quality_status = _aggregate_label(fit_quality_by_channel)
        physical_result_status = _aggregate_label(
            physical_result_by_channel, good="supported",
            failed="unsupported", partial="unverified")
        report_lines.insert(
            7, f"fit status = {fit_status}; fit reason = {fit_reason}")
        report = "\n".join(report_lines)
        with open(os.path.join(out_dir, f'1_fit_report_{momentum}.txt'), 'w') as f:
            f.write(report)
        # 写普通分支 0_fit_data：参数/中心/状态/质量/物理门/审计元数据。
        np.savez(
            os.path.join(out_dir, f'0_fit_data_{momentum}.npz'),
            c0=para_c0,
            c1=para_c1,
            dE=para_dE,
            chi2=chi2,
            c0_central=c0_central,
            c1_central=c1_central,
            dE_central=de_central,
            chi2_central=chi2_central,
            central_fit_status=central_status,
            central_fit_reason=central_reason,
            fit_status=np.asarray(fit_status),
            fit_status_by_channel=fit_status_by_channel,
            effective_rank=np.asarray(
                np.min(effective_rank_by_channel), dtype=np.int64),
            effective_rank_by_channel=effective_rank_by_channel,
            sample_rank=np.asarray(
                np.min(sample_rank_by_channel), dtype=np.int64),
            sample_rank_by_channel=sample_rank_by_channel,
            required_rank=np.asarray(len(p0), dtype=np.int64),
            required_rank_by_channel=required_rank_by_channel,
            fit_reason=np.asarray(fit_reason),
            fit_reason_by_channel=fit_reason_by_channel,
            fit_quality_status=np.asarray(fit_quality_status),
            fit_quality_status_by_channel=fit_quality_by_channel,
            physical_result_status=np.asarray(physical_result_status),
            physical_result_status_by_channel=physical_result_by_channel,
            fit_quality_thresholds=np.asarray(
                f"median_chi2/dof<={_FIT_CHI2_DOF_MAX};"
                f"finite_fraction>={_FIT_FINITE_FRACTION_MIN};condition_finite"),
            ratio_estimator=np.asarray(ratio_estimator),
            resampling_kind=np.asarray(
                "jackknife" if jack else "bootstrap"),
            Nsample=np.asarray(Nsample, dtype=np.int64),
            bootstrap_samples=np.asarray(
                bootstrap_samples, dtype=np.int64),
            ratio_original=np.asarray(ratio_original).real,
            bootstrap_indices=np.asarray(indices, dtype=np.int64),
            resampling_seed=np.asarray(resampling_seed, dtype=np.int64),
            resampling_index_sha256=np.asarray(index_sha256),
            conf_ids=np.asarray(conf_ids, dtype=np.int64),
        )
        # plateau 均值版（fit 窗口内直接平均，抗奇异协方差；test9 整合项）
        # 同步计算窗口质量/秩/物理状态元数据并落盘。
        c0_plateau = plateau_c0(ratio, dt_max=dt_max, dt_start=dt_start,
                                dt_end=dt_end, cut=cut)
        np.save(os.path.join(out_dir, f'c0_plateau_{momentum}.npy'),
                c0_plateau)
        plateau_metadata = _plateau_status_metadata(
            ratio, c0_plateau, dt_max, dt_start, dt_end, cut)
        np.savez(
            os.path.join(out_dir, f'c0_plateau_status_{momentum}.npz'),
            **plateau_metadata,
        )
        # Sumratio 差分：限制 t_sep 上界不超过 dt_max-1，过滤合法 cut，
        # 只有 valid_cuts 非空且 tsep_limit > tmin+1 才做候选 AIC 拟合。
        tsep_limit = min(int(sumratio_tsep_max), int(dt_max) - 1)
        sumratio_fit = None
        if tsep_limit > 0:
            tmin = physical_tmin(a_fm, sumratio_threshold_fm)
            valid_cuts = tuple(
                int(value) for value in sumratio_cuts
                if 0 <= int(value) <= tsep_limit // 2)
            if valid_cuts and tsep_limit > tmin + 1:
                sumratio_fit = fit_forward_sumratio_difference(
                    ratio, ratio_original, tmin=tmin, cuts=valid_cuts,
                    tsep_max=tsep_limit)
                # 压缩保存 sumratio fit 结果 + 物理/重采样审计元数据。
                np.savez_compressed(
                    os.path.join(
                        out_dir, f'sumratio_difference_{momentum}.npz'),
                    **sumratio_fit,
                    a_fm=np.asarray(a_fm, dtype=np.float64),
                    threshold_fm=np.asarray(
                        sumratio_threshold_fm, dtype=np.float64),
                    momentum=np.asarray(momentum),
                    conf_ids=np.asarray(conf_ids, dtype=np.int64),
                    Nsample=np.asarray(Nsample, dtype=np.int64),
                    bootstrap_samples=np.asarray(
                        bootstrap_samples, dtype=np.int64),
                    resampling_kind=np.asarray(
                        "jackknife" if jack else "bootstrap"),
                    bootstrap_indices=np.asarray(indices, dtype=np.int64),
                    resampling_seed=np.asarray(
                        resampling_seed, dtype=np.int64),
                    resampling_index_sha256=np.asarray(index_sha256),
                    ratio_estimator=np.asarray(ratio_estimator),
                )
        logger(f"  Saved ratio + fit + c0_plateau to {out_dir} "
               f"({time.perf_counter()-t0_fit:.1f}s)")

        ch_results[had_name] = {
            'ratio': ratio, 'c0': para_c0, 'c1': para_c1,
            'dE': para_dE, 'chi2': chi2, 'x_coor': x_coor,
            'c0_central': c0_central, 'c1_central': c1_central,
            'dE_central': de_central, 'chi2_central': chi2_central,
            'central_fit_status': central_status,
            'central_fit_reason': central_reason,
            'c0_plateau': c0_plateau,
            'fit_status': fit_status,
            'fit_status_by_channel': fit_status_by_channel,
            'effective_rank_by_channel': effective_rank_by_channel,
            'sample_rank_by_channel': sample_rank_by_channel,
            'required_rank_by_channel': required_rank_by_channel,
            'fit_reason_by_channel': fit_reason_by_channel,
            'fit_quality_status': fit_quality_status,
            'fit_quality_status_by_channel': fit_quality_by_channel,
            'physical_result_status': physical_result_status,
            'physical_result_status_by_channel': physical_result_by_channel,
            'plateau_status': str(plateau_metadata['plateau_status']),
            'plateau_status_by_channel': (
                plateau_metadata['plateau_status_by_channel']),
            'plateau_sample_rank': plateau_metadata['plateau_sample_rank'],
            'plateau_reason': plateau_metadata['plateau_reason'],
            'plateau_fit_quality_status': str(
                plateau_metadata['plateau_fit_quality_status']),
            'plateau_physical_result_status': str(
                plateau_metadata['plateau_physical_result_status']),
            'sumratio_difference': sumratio_fit,
            'ratio_estimator': ratio_estimator,
            'resampling_kind': "jackknife" if jack else "bootstrap",
            'Nsample': Nsample,
        }

    return ch_results


def plot_tmd_c0(ch_results, run_dir, momentum, logger=print,
                nz=24, nb=1, out_name='c0_tmd'):
    """c0(z,b) 图表：逐 b 面板（z 横轴，errorbar）+ 3D 热图。

    Args:
        ch_results: ``run_disconnected_tmd_ratio`` 返回的通道字典
            ``{had_name: result}``（通常只有 ``'proton'``）。每个 result
            可含 ``sumratio_difference``（若存在则使用其 ``M_boot`` 作为
            c0 样本且 estimator_label 为 ``'Sumratio-difference AIC'``，
            质量门取 ``quality_accepted & estimate_available &
            ~central_fallback_used`` -> unverified 否则 unsupported），
            否则使用 result['c0']（形状 ``(Nsample,nz,nb)``、
            estimator_label='three-parameter ratio fit'）及
            ``physical_result_status_by_channel``（缺省全 unverified）。
            ``status_prefix``/``title_prefix`` 在非全 supported 时加
            ``diagnostic_``/``DIAGNOSTIC ``。
        run_dir: 运行根目录；输出写到 ``<run_dir>/analysis/tmd_ratio/``。
        momentum: 动量标签（用于文件名/标题）。
        logger: 日志函数，默认 ``print``。
        nz: 调用方声明的 z 点数（默认 24）；用于横轴 z 与热图 extent，
            **不从 c0 数组推导**；必须与 artifact 的 nz 一致，否则轴标签/
            切片可能越界或错位。
        nb: 调用方声明的 b⊥ 点数（默认 1）；用于面板循环/热图 b 范围；
            必须与 c0 的 b 轴一致，否则 IndexError 或只画部分。
        out_name: 输出文件名前缀（默认 ``'c0_tmd'``）。
    Returns:
        ``None``。写文件：
        * 逐 b 面板 ``{status_prefix}{out_name}_{had_name}_{momentum}.png``
          （2 列网格、隐藏多余 subplot；逐 b 对通过 supported/unverified
          的 z 画 c0m(z)=样本均值，误差 sem(c0, jackknife)（按
          result['resampling_kind']=='jackknife' 决定是否 jackknife
          重标定）；未通过门的位置不画点（NaN 保持占位）；hline 0）；
        * 当 ``nb>=2`` 时另写热图
          ``{status_prefix}{out_name}_heatmap_{had_name}_{momentum}.png``
          （``imshow(c0m.T, origin='lower', extent=[0,nz-1,0,nb-1],
          aspect='auto')``，仅对 physical.T 为 supported/unverified 的
          位置着色，其它 NaN；xlabel z、ylabel b⊥、colorbar）；
          并设 ``saved_any=True``。
        若某个通道的 physical 中完全没有 supported/unverified，则记录
        skip 日志且不出任何图；全部通道跳过时日志 "No TMD c0 plot passed
        the physical-quality gate"。返回无状态/文件列表。
    Raises:
        OSError: 目录创建/保存失败。
        IndexError/ValueError: c0/物理状态数组形状与传入 nz/nb 不匹配、
            或 ``sumratio_difference`` 缺键（如 M_boot）等边界错误，
            源码未做形状校验。
    Notes:
        * 状态门只决定是否画和是否加 diagnostic 前缀，**不是**物理验收：
          Sumratio 分支通过的通道也只标 unverified（故仍带 diagnostic
          前缀），非 Sumratio 的三参数分支即使 physical=supported 才会
          去掉前缀；当前实现物理标签几乎总 unverified/unsupported。
        * ``jackknife`` 从 ``ch_results`` 顶层 result 的
          ``resampling_kind`` 读取（不在 sumratio_fit 里）；bootstrap 时
          ``sem(..., False)`` 直接使用 std(ddof=0)。
        * 热图 y/b 轴与面板顺序按传入 nb；若某个 b 无任何通过点，该
          面板全 NaN 仍会保存（只要其它 b 有 supported/unverified 使
          ``np.any`` 为真）。不会创建/覆盖输入 artifact。
        * 错误/缺图时仅 logger 记录，不抛异常（matplotlib/OS 错误除外），
          方便批量工作流继续。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir = os.path.join(run_dir, 'analysis', 'tmd_ratio')
    os.makedirs(out_dir, exist_ok=True)
    saved_any = False

    for had_name, res in ch_results.items():
        # 优先使用 Sumratio 差分结果（M_boot）；仅 quality + estimate 且未用中心
        # fallback 的双门通过才标 unverified（仍非物理 supported）。
        sumratio = res.get('sumratio_difference')
        if sumratio is not None:
            c0 = np.asarray(sumratio['M_boot'])
            quality_gate = (
                np.asarray(sumratio['quality_accepted'], dtype=bool)
                & np.asarray(sumratio['estimate_available'], dtype=bool)
                & ~np.asarray(sumratio['central_fallback_used'], dtype=bool))
            physical = np.where(quality_gate, 'unverified', 'unsupported')
            estimator_label = 'Sumratio-difference AIC'
        else:
            c0 = res['c0']           # (Nsample, nz, nb)
            physical = np.asarray(res.get(
                'physical_result_status_by_channel',
                np.full(c0.shape[1:], 'unverified', dtype='<U24')))
            estimator_label = 'three-parameter ratio fit'
        # 全部通道 unsupported/非法则跳过该通道（不画假图）。
        if not np.any(np.isin(physical, ('supported', 'unverified'))):
            logger(f"  TMD c0 plot skipped for {had_name} {momentum}: "
                   "plateau quality/physical gate did not pass")
            continue
        jackknife = res.get('resampling_kind') == 'jackknife'
        c0m = c0.mean(0); c0e = sem(c0, jackknife)
        z = np.arange(nz)
        status_prefix = (
            '' if np.all(physical == 'supported') else 'diagnostic_')
        title_prefix = (
            '' if np.all(physical == 'supported') else 'DIAGNOSTIC ')

        # 逐 b 面板
        ncol = 2
        nrow = (nb + 1) // 2
        fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.5 * nrow),
                                 squeeze=False)
        for _b in range(nb):
            ax = axes[_b // ncol][_b % ncol]
            # 仅把 supported/unverified 的 z 点放入绘图数组，其余保持 NaN。
            supported = np.isin(physical[:, _b], ('supported', 'unverified'))
            plotted = np.full_like(c0m[:, _b], np.nan)
            plotted_error = np.full_like(c0e[:, _b], np.nan)
            plotted[supported] = c0m[supported, _b]
            plotted_error[supported] = c0e[supported, _b]
            ax.errorbar(z, plotted, yerr=plotted_error,
                        fmt='x-', capsize=3)
            ax.axhline(0, color='gray', lw=0.8)
            ax.set_xlabel('z'); ax.set_ylabel('c0')
            ax.set_title(
                f'{title_prefix}{had_name} {momentum}: '
                f'{estimator_label}, b⊥={_b}')
            ax.grid(alpha=0.3)
        for _b in range(nb, nrow * ncol):
            axes[_b // ncol][_b % ncol].axis('off')
        fig.tight_layout()
        fig.savefig(os.path.join(
            out_dir,
            f'{status_prefix}{out_name}_{had_name}_{momentum}.png'),
                    dpi=150)
        saved_any = True
        plt.close(fig)

        # 热图（nb≥2 时）：转置为 (b,z) 轴，只着色通过门的位置。
        if nb >= 2:
            heat = np.where(
                np.isin(physical.T, ('supported', 'unverified')),
                c0m.T, np.nan)
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(heat, aspect='auto', origin='lower',
                           extent=[0, nz - 1, 0, nb - 1])
            ax.set_xlabel('z'); ax.set_ylabel('b⊥')
            ax.set_title(
                f'{title_prefix}{had_name} {momentum}: '
                f'{estimator_label} (z, b⊥)')
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir,
                                     f'{status_prefix}{out_name}_heatmap_'
                                     f'{had_name}_{momentum}.png'),
                        dpi=150)
            saved_any = True
            plt.close(fig)

    if saved_any:
        logger(f"  TMD c0 plots saved to {out_dir}")
    else:
        logger("  No TMD c0 plot passed the physical-quality gate")


def c2_signal_to_noise(c2_samples):
    """逐 ``dt`` 的核子 2pt 信噪比 ``|mean|/std``（bootstrap 轴在前）。

    Args:
        c2_samples: ``(Nsample, Ndt)`` bootstrap 样本（实数或复数）。
    Returns:
        ``(Ndt,)`` 的 S/N；``std == 0`` 记为 ``inf``。

    详细说明
    --------
    * 输入校验：必须恰好二维（``Nsample`` 样本轴在前、``Ndt`` 时间/点轴
      在后）、``Nsample>=2``、全部元素 finite，否则分别抛
      ``ValueError("c2_samples 必须为 (Nsample, Ndt) 二维数组")``、
      ``"至少需要两个 bootstrap 样本"``、``"必须全部有限"``。
    * 计算：``mean = mean(c2, axis=0)``，``std = std(c2, axis=0,
      ddof=1)``（样本标准差，分母 Nsample-1）；``snr = |mean|/std``，
      其中 ``std > 0`` 才除，否则（std==0，例如全部样本相同）使用
      ``np.inf``；复数输入取 ``abs(mean)`` 为幅值、std 由 NumPy 复数
      语义（实虚合成）给出。计算包在 ``errstate(divide='ignore',
      invalid='ignore')`` 中避免警告。
    * 返回 float ndarray 形状 ``(Ndt,)``；``std`` 计算使用 ``ddof=1``
      而 ``_disconnected.sem`（jackknife=False）用 ddof=0，两者尺度略
      不同；该 S/N 仅用于 ``select_plateau_window`` 的 C2 horizon 门，
      不直接参与物理拟合。
    * 边界：若某 dt 的 mean==0 且 std>0 -> snr=0；若 std==0 -> inf；
      若输入含 NaN 会先被入口 ``isfinite`` 拒绝（不会静默置 NaN）。
    * 不做单位换算（2pt 为格点关联函数原始值），不返回误差；调用方若
      需要误差带应另行计算。
    """
    c2 = np.asarray(c2_samples)
    if c2.ndim != 2:
        raise ValueError("c2_samples 必须为 (Nsample, Ndt) 二维数组")
    if c2.shape[0] < 2:
        raise ValueError("c2_samples 至少需要两个 bootstrap 样本")
    if not np.all(np.isfinite(c2)):
        raise ValueError("c2_samples 必须全部有限")
    mean = np.mean(c2, axis=0)
    std = np.std(c2, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(std > 0.0, np.abs(mean) / std, np.inf)
    return snr


def select_plateau_window(ratio, c2_samples=None, *, dt_min=3, dt_max=None,
                          span=3, snr_min=3.0, cut=6,
                          max_error_growth=None):
    """由 C2 信噪比horizon选择 ``t_sep`` 平台窗口（非挑窗）。

    物理依据：ratio 的分母是核子 2pt。一旦 ``C2`` 进入噪声区，``C3/C2``
    的方差按 ``1/|C2|^2`` 发散，任何"平台"都只是噪声放大。因此窗口上界
    取 C2 仍满足 ``|mean|/std >= snr_min`` 的最大 ``t_sep``（horizon），
    下界取 ``horizon - span + 1``；这样窗口只由分母数据决定，不用 ratio
    自身挑最优值（避免 look-elsewhere）。

    Args:
        ratio: ``(Nsample, dt_max, dtau_max, nz, nb)`` 不相连 ratio。
        c2_samples: 可选 ``(Nsample, Ndt)`` 的 C2 bootstrap 样本；省略时
            退回 ``[dt_min, dt_max]`` 全区间并标记 ``c2_horizon_used=False``。
        dt_min: 窗口下界下限（默认 3，避开接触项）。
        dt_max: 候选上界；默认为 ``ratio.shape[1] - 1``。
        span: 窗口宽度（``t_sep`` 点数）。
        snr_min: C2 horizon 的信噪比阈值。
        cut: 与 :func:`plateau_c0` 相同的插入时间前后留空。
        max_error_growth: 可选正数。给出时要求平台均值的 bootstrap 误差
            ``sigma(t_sep) <= max_error_growth * sigma(dt_min)``；这直接
            拦住 ``1/|C2|^2`` 型方差爆炸（分母进入噪声后 ratio 误差量级
            跳到 10^2-10^3）。
    Returns:
        字典：``tsep_start``、``tsep_end``、``horizon``、``c2_snr``、
        ``c2_horizon_used``、``reason``、``n_points``、``ratio_error``。


    详细实现步骤（按源码）
    ----------------------
    * 输入校验（全在入口完成）：
      - ``r.ndim == 5``（否则 ValueError）；``r.shape[0] >= 2`` 且
        ``r.shape[1] >= 2``（样本轴/dt 轴至少 2，否则 "ratio 的
        sample/dt 轴至少为 2"）。
      - ``dt_top = r.shape[1]-1``（``dt_max=None``）或 ``int(dt_max)``；
        ``dt_min=int(dt_min)``；``span=int(span)`` 必须 >=1；
        ``dt_min >= 0`` 且 ``dt_top >= dt_min``；``snr_min`` 转 float
        必须有限且 >=0；``max_error_growth`` 若给出转 float 必须有限且
        >0（否则 ValueError）。
    * **ratio 误差包络**（可选门）：``front=cut//2, back=cut-cut//2``；
      ``ratio_error = full(dt_top+1, nan, float64)``；对每个
      ``dt in [dt_min, dt_top]``：
      - ``lo=front, hi=dt-back``；若 ``hi < lo`` 跳过（保持 NaN）；
      - 取 ``r[:, dt, lo:hi+1]`` 后 reshape 为
        ``(Nsample, -1)``（尾随 nz/nb 一并展平成列）；
      - 只保留该行全部 finite 的 replica：``sample[np.all(np.isfinite(
        sample), axis=1)]``；若剩余样本数 <2 则跳过（NaN）；
      - 否则 ``ratio_error[dt] = mean(np.std(sample, axis=0,
        ddof=1))``（先对每列求跨 replica 样本标准差 ddof=1，再对
        tau×尾随轴的所有列等权平均）。dt<dt_min 或 dt>dt_top 位置
        保持 NaN。
      - ``max_error_growth`` 给定时：``reference = ratio_error[dt_min]``；
        若它不是有限正数，则退而取 ``ratio_error`` 中最小有限值；
        若最终 reference 仍是有限正数，则
        ``growth_ok = ratio_error <= max_error_growth * reference``；
        否则 ``growth_ok`` 全 False 但强制 ``growth_ok[dt_min]=True``
        （允许最低点）。无 max_error_growth 时 ``growth_ok`` 全 True
        （不评估 ratio 误差）。
    * **C2 信噪比 horizon**：
      - ``c2_samples is None``：``snr=None``、``used=False``、
        ``c2_ok=ones(dt_top+1, bool)``、``c2_reason=
        "no_c2_samples_full_range"``（注意：若同时给了 max_error_growth，
        仍会被 growth gate 限制；只有两个门都未启用才真正全区间）。
      - 否则调用 :func:`c2_signal_to_noise(c2_samples)`；要求
        ``snr.shape[0] > dt_top``（即长度至少 dt_top+1，否则抛
        ``ValueError("c2_samples 的 dt 轴 ... 短于请求的 dt_max ...")``）；
        ``c2_ok = snr >= snr_min``；``used=True``；
        ``c2_reason="c2_horizon"``。``snr`` 的完整长度会原样放在返回
        ``c2_snr``（不截到 dt_top+1）。
    * **候选与窗口**：``candidates = [dt for dt in range(dt_min, dt_top+1)
      if c2_ok[dt] and growth_ok[dt]]``。
      - 有候选：``horizon = max(candidates)``，``reason = c2_reason``；
      - 无候选：``horizon = dt_min``，``reason = ("c2_below_threshold_
        everywhere" if used else "ratio_error_growth_rejected_everywhere")``
        （源码按是否使用 c2 分支决定该兜底文案；即使提供了 c2 且实为
        growth 全部拒绝，也取前者）。
      - ``end = min(dt_top, horizon)``；
        ``start = max(dt_min, end - span + 1)``（span 是 dt 点数，含
        start/end）；
      - 若设置 max_error_growth，``reason += "_growth_gate"``；
      - ``points = _plateau_points(r, dt_top, start, end, cut)``（内部
        dt 上界会取 ``min(end, dt_top-1, r.shape[1]-1)``；因此
        ``end==dt_top`` 时实际点集最多到 dt_top-1）；
      - 若 points 为空且 start>dt_min，则 ``start=dt_min`` 重算
        points，并在 reason 追加 ``"_window_widened_to_dt_min"``；
        重算后仍可能为空，``n_points`` 如实为 0。
    * 返回 dict 的每个值：
      - ``tsep_start``/``tsep_end``：上述 start/end（int，含端点）；
      - ``horizon``：所求最新可用 dt（int，candidate 最大或 dt_min）；
      - ``c2_snr``：None 或完整 snr ndarray (len c2 dt 轴,)；
      - ``c2_horizon_used``：bool（是否传了 c2_samples）；
      - ``reason``：上述拼接原因字符串（含可选 ``_growth_gate`` 和
        ``_window_widened_to_dt_min`` 后缀）；
      - ``n_points``：最终 ``_plateau_points`` 点数（所有 dt 的 dtau
        点总和）；
      - ``ratio_error``：长度 ``dt_top+1`` 的 float64 数组（未评估位置
        为 NaN）。

    Raises（补充）:
        ValueError：上述形状/范围/span/snr_min/max_error_growth/c2 长度
        条件之一不满足；``_plateau_points`` 的 IndexError 等由 NumPy
        传播（如 r 维数非 5 已在入口拦住）。

    Notes（补充）:
        * 该函数是“非挑窗”的物理窗口选择：只由分母 C2 的 S/N horizon
          和（可选）ratio 误差增长上限决定，**不**扫描 ratio 平台值去
          最大化拟合质量；因此避免 look-elsewhere。但 ``max_error_growth``
          确实使用了 ratio 的跨 replica 误差，故它是一个带门控的诊断
          规则，不等同于无数据依赖的纯先验窗。
        * 与 ``plateau_c0`` 的配合：通常把返回的 ``tsep_start``/
          ``tsep_end`` 作为 ``dt_start``/``dt_end`` 传给 plateau 均值，
          但注意 ``_plateau_points`` 会对 end 做 ``dt_max-1`` 截断；若
          需要包含 end 等于 ratio dt 轴末点，应确认传给 plateau_c0 的
          dt_max 与这里 dt_top 的关系（生产默认 ratio 轴长 20、
          dt_top 可能 19）。
        * 当 c2_samples 的 dt 轴比 dt_top 长时，返回 c2_snr 全数组但门
          只看 ``[0..dt_top]``；``ratio_error`` 只到 dt_top。
        * 本函数不做画图/状态字符串/物理验收；只返回窗口与诊断量。
    """
    r = np.asarray(ratio)
    if r.ndim != 5:
        raise ValueError("ratio 必须为 (Nsample, dt, dtau, nz, nb) 五维数组")
    if r.shape[0] < 2 or r.shape[1] < 2:
        raise ValueError("ratio 的 sample/dt 轴至少为 2")
    dt_top = r.shape[1] - 1 if dt_max is None else int(dt_max)
    dt_min = int(dt_min)
    span = int(span)
    if span < 1:
        raise ValueError("span 必须为正整数")
    if dt_min < 0 or dt_top < dt_min:
        raise ValueError(f"非法 dt 区间: [{dt_min}, {dt_top}]")
    snr_min = float(snr_min)
    if not np.isfinite(snr_min) or snr_min < 0.0:
        raise ValueError("snr_min 必须为非负有限数")

    if max_error_growth is not None:
        max_error_growth = float(max_error_growth)
        if not np.isfinite(max_error_growth) or max_error_growth <= 0.0:
            raise ValueError("max_error_growth 必须为正有限数")

    # 计算每个 dt 的 ratio 跨 replica 误差包络：tau 窗口内逐列 std 的均值。
    front = cut // 2
    back = cut - front
    ratio_error = np.full(dt_top + 1, np.nan, dtype=np.float64)
    for dt in range(dt_min, dt_top + 1):
        lo, hi = front, dt - back
        if hi < lo:
            continue
        # 展平 dtau/trailing 为列；只保留整行 finite 的 replica，不足 2 个跳过。
        sample = r[:, dt, lo:hi + 1].reshape(r.shape[0], -1)
        sample = sample[np.all(np.isfinite(sample), axis=1)]
        if sample.shape[0] < 2:
            continue
        ratio_error[dt] = float(np.mean(np.std(sample, axis=0, ddof=1)))

    # 可选增长门：相对 dt_min（或最小有限误差）限制 ratio 误差放大倍数。
    growth_ok = np.ones(dt_top + 1, dtype=bool)
    if max_error_growth is not None:
        reference = ratio_error[dt_min]
        if not np.isfinite(reference) or reference <= 0.0:
            finite = ratio_error[np.isfinite(ratio_error)]
            reference = float(np.min(finite)) if finite.size else np.nan
        if np.isfinite(reference) and reference > 0.0:
            growth_ok = ratio_error <= max_error_growth * reference
        else:
            growth_ok = np.zeros(dt_top + 1, dtype=bool)
            growth_ok[dt_min] = True

    # C2 horizon：省略 c2 时默认全区间（但仍受上面 growth 门约束）；否则取 S/N。
    if c2_samples is None:
        snr = None
        used = False
        c2_ok = np.ones(dt_top + 1, dtype=bool)
        c2_reason = "no_c2_samples_full_range"
    else:
        snr = c2_signal_to_noise(c2_samples)
        if snr.shape[0] <= dt_top:
            raise ValueError(
                f"c2_samples 的 dt 轴 ({snr.shape[0]}) 短于请求的 dt_max ({dt_top})")
        c2_ok = snr >= snr_min
        used = True
        c2_reason = "c2_horizon"

    # horizon = 同时满足 C2 门与 growth 门的最晚 dt；无候选退回 dt_min。
    candidates = [dt for dt in range(dt_min, dt_top + 1)
                  if c2_ok[dt] and growth_ok[dt]]
    if candidates:
        horizon = max(candidates)
        reason = c2_reason
    else:
        horizon = dt_min
        reason = ("c2_below_threshold_everywhere" if used
                  else "ratio_error_growth_rejected_everywhere")
    # 窗宽 span 点：end=horizon，start=max(dt_min, end-span+1)；生成点集失败则
    # 尝试把 start 放宽到 dt_min 并标注原因后缀。
    end = min(dt_top, horizon)
    start = max(dt_min, end - span + 1)
    if max_error_growth is not None:
        reason += "_growth_gate"

    points = _plateau_points(r, dt_top, start, end, cut)
    if not points and start > dt_min:
        start = dt_min
        points = _plateau_points(r, dt_top, start, end, cut)
        reason += "_window_widened_to_dt_min"
    return {
        "tsep_start": int(start),
        "tsep_end": int(end),
        "horizon": int(horizon),
        "c2_snr": None if snr is None else np.asarray(snr),
        "c2_horizon_used": bool(used),
        "reason": reason,
        "n_points": len(points),
        "ratio_error": ratio_error,
    }


def plateau_c0(ratio, dt_max=20, dt_start=7, dt_end=10, cut=6):
    """fit 窗口内 ratio 的 plateau 均值 → c0(z,b)（抗奇异协方差）。

    整合自原 TMD 工作流的 plateau 均值实现：
    与 run_disconnected_tmd_ratio 的 x_coor 窗口一致
    （dt∈[dt_start,dt_end]，dtau∈[front,dt-back]），窗口内直接平均。
    10 组态统计下比 lsqfit 逐样本拟合更稳健（协方差奇异的绕行方案）。

    Args:
        ratio: (Nsample, dt_max, dtau_max, nz, nb)——不相连比值数组。
    Returns:
        (Nsample, nz, nb) plateau 均值。


    详细说明（参数、数值步骤与边界）
    --------------------------------
    Args（补充参数语义）:
        dt_max: 传给 ``_plateau_points`` 的 dt 上界（实际最大 dt 为
            ``min(dt_end, dt_max-1, ratio.shape[1]-1)``；通常取 ratio
            的 dt 轴长度）。
        dt_start: 窗口 dt 起点（含）；`dt_start > dt_stop` 时窗口为空。
        dt_end: 窗口 dt 终点（含，受 dt_max-1 与 shape 截断）。
        cut: 插入截断（默认 6）；``front=cut//2``、``back=cut-front``，
            dtau 取 ``[front, dt-back]``（含），与
            ``run_disconnected_tmd_ratio`` 的 ``x_coor`` 生成式一致。
    Returns（详细形状/处理）:
        ndarray 形状 ``(Nsample, nz, nb)``，dtype 为
        ``result_type(ratio.dtype, float64)``：
        * 若 ``Nsample<2`` 或 ``_plateau_points`` 返回空列表：返回全 NaN
          同形状数组（不抛错）。
        * 否则对窗口内所有 ``(dt,dtau)`` 点按 axis=1 取
          ``np.mean(window, axis=1, dtype=dtype)`` 得 ``out``；再令
          ``flat = out.reshape(Nsample, -1)``，
          ``finite = np.all(np.isfinite(flat), axis=0)``，
          ``centered = flat - np.mean(flat, axis=0)``，
          ``fluctuating = np.sum(np.abs(centered)**2, axis=0) > 0``；对
          ``~(finite & fluctuating)`` 的整列样本位置置 NaN。因此某
          trailing ``(z,b)`` 只要任一样本非 finite 或所有样本完全相等
          （无波动），该列在所有 sample 上均为 NaN。
    Raises:
        无显式 ValueError；``ratio`` 非五维会使
        ``Nsample, _, _, nz, nb = r.shape`` 解包抛 ValueError（源码未给
        友好错误）；形状不匹配/内存错误由 NumPy 抛出。
    Notes:
        * 这是**普通样本均值**（不是协方差加权、不是 GLS、不做误差/
          状态门）：每个样本在窗口内直接平均；其抗奇异协方差的特性
          来自“只平均、不拟合协方差”，但不对平台质量作推断。平台质量/
          可辨识性由 ``_plateau_status_metadata`` 另行计算；c0_plateau
          里的 NaN 过滤只是防止无信息列进入下游。
        * 窗口点枚举使用 dt_max 上界 ``dt_max-1``：当传入默认
          ``dt_max=20`` 而 ratio dt 轴长度为 20 时覆盖 dt<=19；
          ``dt_end=10`` 时无影响。dtau 各点等权参与均值（未按采样数/
          误差加权），点数 ``n_points=len(points)``。
        * 输出会写盘为 ``c0_plateau_{momentum}.npy``，其状态伴随
          ``c0_plateau_status_{momentum}.npz``；报告/下游消费的
          ``c0_plateau`` 来自本函数而非三参数拟合 c0。
        * ``np.mean(..., dtype=dtype)`` 在 NumPy 上支持；若输入为复数则
          保留复数均值并正常过滤；若窗口内任一样本含 NaN，则该 (z,b)
          整列在输出中为 NaN。
        """
    r = np.asarray(ratio)
    Nsample, _, _, nz, nb = r.shape
    dtype = np.result_type(r.dtype, np.float64)
    if Nsample < 2:
        return np.full((Nsample, nz, nb), np.nan, dtype=dtype)
    points = _plateau_points(r, dt_max, dt_start, dt_end, cut)
    if not points:
        return np.full((Nsample, nz, nb), np.nan, dtype=dtype)

    # window: (Nsample, n_points, nz, nb)；对窗口内各点直接平均得 (Nsample,nz,nb)。
    window = np.stack([r[:, dt, dtau, :, :] for dt, dtau in points], axis=1)
    out = np.mean(window, axis=1, dtype=dtype)
    # 逐 (z,b) 列过滤：任一样本非 finite 或样本间无波动 -> 整列置 NaN。
    flat = out.reshape(Nsample, -1)
    finite = np.all(np.isfinite(flat), axis=0)
    centered = flat - np.mean(flat, axis=0)
    fluctuating = np.sum(np.abs(centered) ** 2, axis=0) > 0.0
    flat[:, ~(finite & fluctuating)] = np.nan
    return out


def plot_tmd_pdf(x_grid, xg_quasi, xg_matched, b_grid_fm, cs_kernel,
                 tag, out_dir, logger=print, diagnostic=False):
    """TMD-PDF 链成图（整合自 test9 示例 plot_pdf）。

    产出：quasi_tmd_pdf.png / matched_tmd_pdf.png / tmd_pdf_vs_b.png /
    cs_kernel.png（cs_kernel 非 None 时）。

    Args:
        x_grid: x 网格。
        xg_quasi: 准 TMD-PDF x·g̃(x, b⊥)，(nx, nb) 或 (nx,)。
        xg_matched: NLO 匹配后 x·g(x, b⊥)。
        b_grid_fm: b⊥ 网格（fm，标记用）。
        cs_kernel: K(b⊥) 数组或 None。
        tag: 动量标签（图题）。
        out_dir: 输出目录。
    Returns:
        生成的 png 路径列表。

    详细说明（形状/命名/诊断模式）
    ------------------------------
    * 参数补充：``diagnostic=True`` 时所有输出文件名加 ``diagnostic_``
      前缀、图题/总标题加 ``DIAGNOSTIC ``/``DIAGNOSTIC``，且
      ``xg_matched`` 图例/标题标签改为 ``one-loop gg-only diagnostic``
      （源码不改变传入数据，只改变标注；``diagnostic=False`` 用
      ``NLO matched``）。``xg_quasi``/``xg_matched`` 一维输入会
      ``[:, None]`` 变成 ``(nx,1)``；``nb = xg.shape[1]``（取自
      xg_quasi，不检查 xgm 列数；若 xgm 1D 而 nb>1 会在循环列索引
      IndexError）。``x_grid`` 长度应与 xg/xgm 行数一致（不显式校验）。
    * 输出文件（按顺序加入返回列表，均为 ``os.path.join(out_dir,
      f'{prefix}<name>.png')``）：
      1. ``quasi_tmd_pdf.png``：逐 b 子图（2 列网格、隐藏多余面板），
         ``plot(x_grid, xg[:,b], 'o-', ms=3)``，hline 0，xlabel x，
         ylabel ``x\\tilde{g}(x,b_\\perp)``，面板标题含
         ``b_grid_fm[b]:.3f fm``；suptitle
         ``{DIAGNOSTIC }{tag}: gradient-flow quasi gluon TMD-PDF``。
      2. ``matched_tmd_pdf.png``：同 b 网格，两种线叠画 xg（legend
         ``quasi``）与 xgm（legend ``matched_label``），面板标题 ``b=... fm``，
         ylabel ``xg(x,b_\\perp)``。
      3. ``tmd_pdf_vs_b.png``：单图叠画所有 b 的 ``xgm[:,b]`` 曲线
         （每条标 ``b=... fm``），标题含 matched_label。
      4. ``cs_kernel.png``（仅 ``cs_kernel is not None``）：
         ``K = np.asarray(cs_kernel,dtype=float).ravel()``；
         ``errorbar(b_grid_fm[:len(K)], K, fmt='o-', capsize=3)``，
         xlabel ``b_\\perp [fm]``，ylabel ``K(b_\\perp)``，标题
         ``{DIAGNOSTIC }Collins-Soper kernel (two-momentum ratio)``。
    * ``out_dir`` 经 ``os.makedirs(..., exist_ok=True)`` 创建；每个 fig
      保存后 ``plt.close(fig)``；末尾 logger 记录输出路径与文件数并
      返回路径列表（不含日志字符串）。强制 matplotlib ``Agg`` 后端。
    * 不做物理状态门/误差带/nan 检查：传入什么曲线就画什么；若需要
      诊断模式请显式传 ``diagnostic=True``，不能把 diagnostic 图当物理
      匹配结果。
    * Raises: OSError（创建/保存失败）；x/y 长度不匹配或 b_grid_fm
      过短时由 matplotlib 抛 ValueError；其余无显式异常。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    xg = np.asarray(xg_quasi)
    xgm = np.asarray(xg_matched)
    if xg.ndim == 1:
        xg = xg[:, None]
    if xgm.ndim == 1:
        xgm = xgm[:, None]
    nb = xg.shape[1]
    ncol = 2
    nrow = (nb + 1) // 2
    saved = []
    prefix = 'diagnostic_' if diagnostic else ''
    matched_label = (
        'one-loop gg-only diagnostic' if diagnostic else 'NLO matched')

    # 图1：准 TMD-PDF x·g̃(x, b⊥) 逐 b 面板（xg_quasi 一维已升为 (nx,1)）。
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.5 * nrow),
                             squeeze=False)
    for b in range(nb):
        ax = axes[b // ncol][b % ncol]
        ax.plot(x_grid, xg[:, b], 'o-', ms=3)
        ax.axhline(0, color='gray', lw=0.8)
        ax.set_xlabel('x'); ax.set_ylabel(r'$x\tilde{g}(x,b_\perp)$')
        ax.set_title(f'quasi TMD-PDF, b={b_grid_fm[b]:.3f} fm')
        ax.grid(alpha=0.3)
    for b in range(nb, nrow * ncol):
        axes[b // ncol][b % ncol].axis('off')
    title_prefix = 'DIAGNOSTIC ' if diagnostic else ''
    fig.suptitle(f'{title_prefix}{tag}: gradient-flow quasi gluon TMD-PDF')
    fig.tight_layout()
    p = os.path.join(out_dir, f'{prefix}quasi_tmd_pdf.png')
    fig.savefig(p, dpi=150); plt.close(fig); saved.append(p)

    # 图2：匹配前后对比（xg_quasi vs xg_matched；diagnostic 仅改标签）。
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.5 * nrow),
                             squeeze=False)
    for b in range(nb):
        ax = axes[b // ncol][b % ncol]
        ax.plot(x_grid, xg[:, b], 'o-', ms=3, label='quasi')
        ax.plot(x_grid, xgm[:, b], 's-', ms=3, label=matched_label)
        ax.axhline(0, color='gray', lw=0.8)
        ax.set_xlabel('x'); ax.set_ylabel(r'$xg(x,b_\perp)$')
        ax.set_title(f'b={b_grid_fm[b]:.3f} fm')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    for b in range(nb, nrow * ncol):
        axes[b // ncol][b % ncol].axis('off')
    fig.suptitle(f'{title_prefix}{tag}: {matched_label} gluon TMD-PDF')
    fig.tight_layout()
    p = os.path.join(out_dir, f'{prefix}matched_tmd_pdf.png')
    fig.savefig(p, dpi=150); plt.close(fig); saved.append(p)

    # 图3：所有 b 的匹配后曲线叠加。
    fig, ax = plt.subplots(figsize=(8, 5))
    for b in range(nb):
        ax.plot(x_grid, xgm[:, b], '-', lw=1.2,
                label=f'b={b_grid_fm[b]:.3f} fm')
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xlabel('x'); ax.set_ylabel(r'$xg(x,b_\perp)$')
    ax.set_title(f'{title_prefix}{tag}: gluon TMD-PDF vs b-perp '
                 f'({matched_label})')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out_dir, f'{prefix}tmd_pdf_vs_b.png')
    fig.savefig(p, dpi=150); plt.close(fig); saved.append(p)

    # 图4（可选）：CS 核 K(b⊥) errorbar；长度按 K 截取 b_grid_fm。
    if cs_kernel is not None:
        K = np.asarray(cs_kernel, dtype=float).ravel()
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.errorbar(b_grid_fm[:len(K)], K, fmt='o-', capsize=3)
        ax.set_xlabel(r'$b_\perp$ [fm]')
        ax.set_ylabel(r'$K(b_\perp)$')
        ax.set_title(f'{title_prefix}Collins-Soper kernel '
                     '(two-momentum ratio)')
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = os.path.join(out_dir, f'{prefix}cs_kernel.png')
        fig.savefig(p, dpi=150); plt.close(fig); saved.append(p)

    logger(f"  TMD-PDF plots -> {out_dir} ({len(saved)} files)")
    return saved


def plot_tmd_ratio(ch_results, run_dir, momentum, logger=print,
                   nz=24, nb=1):
    """R(dt,dtau,z,b) 若干 (z,b) 点的比值曲线。

    Args:
        ch_results: ``{had_name: result}``，每个 result 至少含 ``ratio``
            形状 ``(Nsample, dt, dtau, nz, nb)``，可选
            ``resampling_kind``（值 ``'jackknife'`` 时误差用 jackknife 重
            标定；其它/bootstrap 时 ``sem(..., False)``）。
        run_dir: 运行根目录；输出到 ``<run_dir>/analysis/tmd_ratio/``。
        momentum: 动量标签（文件名/总标题）。
        logger: 日志函数，默认 ``print``。
        nz: 调用方声明的 z 点数（默认 24）；用其生成
            ``zs=[0, max(0,nz//4), max(0,nz//2), max(0,nz-1)]`` 作为子图
            列/数据索引。源码**不从** ratio.shape[3] 推导；传参与
            artifact 不一致时会 IndexError 或选错 z（小 nz 时 zs 可能
            重复，MUST 与数据一致）。
        nb: 调用方声明 b 点数（默认 1）；用 ``bs=list(range(min(nb,2)))``
            取最多前 2 个 b 分支（即使 nb>2 也只画 0/1 两个 b）。
    Returns:
        ``None``；为每个通道保存
        ``ratio_{had_name}_{momentum}.png``（行=bs 的 b 子图、列=zs 的
        z 子图，隐藏不足的布局；每子图对 dt=8,10,12,14（若
        dt<ratio.shape[1] 才画，故 ratio dt 轴较小时自动跳过）画
        ``errorbar(tau-dt/2, R_mean[dt,:dt+1,z,b], yerr=sem(...),
        fmt='x', capsize=0, label=f'dt={dt}')``，xlabel
        ``tau - t_sep/2``，ylabel R，标题 ``z={zz} b⊥={bb}``，legend、
        grid；suptitle ``{had_name} {momentum}: Disconnected TMD ratio``）。
        末尾记录 "TMD ratio plots saved to ..."。
    Raises:
        OSError: 保存失败。
        KeyError: result 缺 ``ratio``；IndexError: 传入 nz/nb 与
            ratio 实际轴长不符或 z/b 索引越界；ValueError: 形状不合法
            由 sem/np 抛出。
    Notes:
        * 误差为 ``sem(ratio, jackknife_flag)``：取 sample 轴（axis 0）
          std（ddof=0），若 jackknife 则乘 sqrt(Nsample-1)；bootstrap
          结果不乘。若 Nsample=1 返回 NaN 形状，图可能无法显示误差棒但
          仍绘制均值。
        * 本图不做状态门/有限性检查（与 ``plot_tmd_c0`` 不同）：只要
          调用者传入 result 就画，可能包含失败拟合/诊断 ratio；
          调用方负责按 ch_results 状态决定是否消费该图。
        * 使用调用方传入的 nz/nb 而非数组形状是历史接口约定（默认
          24/1 对应生产），不要误以为函数会自动适配任意 artifact。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir = os.path.join(run_dir, 'analysis', 'tmd_ratio')
    for had_name, res in ch_results.items():
        ratio = res['ratio']     # (Nsample, dt, dtau, nz, nb)
        # 只有显式 resampling_kind=='jackknife' 才乘 sqrt(nsample-1) 重标定。
        jackknife = res.get('resampling_kind') == 'jackknife'
        rm = ratio.mean(0); re_ = sem(ratio, jackknife)
        zs = [0, max(0, nz // 4), max(0, nz // 2), max(0, nz - 1)]
        bs = list(range(min(nb, 2)))
        fig, axes = plt.subplots(len(bs), len(zs),
                                 figsize=(4 * len(zs), 3.5 * len(bs)),
                                 squeeze=False)
        for _b in range(len(bs)):
            for _z in range(len(zs)):
                zz, bb = zs[_z], bs[_b]
                ax = axes[_b][_z]
                for dt in [8, 10, 12, 14]:
                    if dt >= rm.shape[0]:
                        continue
                    tau = np.arange(dt + 1)
                    xv = tau - dt / 2
                    yv = rm[dt, :dt + 1, zz, bb]
                    ye = re_[dt, :dt + 1, zz, bb]
                    ax.errorbar(xv, yv, yerr=ye, fmt='x', capsize=0, label=f'dt={dt}')
                ax.set_xlabel('tau - t_sep/2'); ax.set_ylabel('R')
                ax.set_title(f'z={zz} b⊥={bb}')
                ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.suptitle(f'{had_name} {momentum}: Disconnected TMD ratio')
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'ratio_{had_name}_{momentum}.png'), dpi=150)
        plt.close(fig)
    logger(f"  TMD ratio plots saved to {out_dir}")
