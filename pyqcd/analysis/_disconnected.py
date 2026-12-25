"""

不相连胶子 ratio 分析（code_1.py 算法移植，自包含）
=====================================================

移植冻结蒸馏基线 analyze.py 的 code_1.py 风格分析：

    C3(dt,dtau,z) = ⟨C2(dt)OPE(dtau,z)⟩ − ⟨C2(dt)⟩⟨OPE(dtau,z)⟩
    R(dt,dtau,z) = mean_t0(C3) / mean_t0(Re C2)
    逐 z 相关拟合：R = c0 + c1·e^{−dE·dtau} + c1·e^{−dE·(dt−dtau)}
    （lsqfit.nonlinear_fit，svdcut=1e-6，jackknife 协方差）

输出：ratio_{ch}.npy、(c0, c1, dE, chi2) 参数、拟合报告。

模块定位
--------
``pyqcd/analysis/_disconnected.py`` 是分析子包共享的**统计与重采样基元 +
不相连（disconnected）胶子 ratio 编排**模块。它一方面提供全包复用的
``sem``、``resample``、``cov_mat``、``model_ratio`` /
``model_ratio_jacobian``、``fit_status_from_samples``、
``aggregate_fit_statuses``、``shared_resampling_indices`` 与
``ensemble_covariance_ratio``，被 ``_ratio2pt``、``_proton_energy``、
``_fh``、``_tmd_ratio``、``_extended_plots``、``_gradient_flow_ratio``
等工作流和大量契约测试使用；另一方面实现冻结基线 ``code_1.py`` 风格的
不相连 ratio 拟合入口 ``run_disconnected_ratio`` 与其绘图
``_plot_disconnected``。本模块不 import ``refer/``、不依赖
``pyqcd.testing``、数据路径由调用方传入并自行读写。

物理背景与公式约定
------------------
* **不相连三点函数的 ensemble 协方差（真空扣除）**：
  ``C3(dt,dtau,z) = <C2(dt)·OPE(dtau,z)> − <C2(dt)>·<OPE(dtau,z)>``，
  其中尖括号表示对组态（及源时间）求平均；源码在
  ``ensemble_covariance_ratio`` 中对每个 replica 选出的组态集合先求
  ``cross=mean(C2*OPE)``、``mean_C2``、``mean_OPE``，再做
  ``cross - mean_C2*mean_OPE``（不是逐组态相减后平均）。
* **比值**：``R(dt,dtau,z,..) = C3 / Re(mean C2)``；分子保持完整复数
  （C2 为复数时 C3 也复数），分母仅取实部；分母中出现 0 或非有限值
  直接抛 ``FloatingPointError``（fail-closed）。``ensemble_covariance_ratio``
  的 ``corr2`` 轴为 ``(conf, source, dt)``、``ope`` 为
  ``(conf, source, dtau, *observable)``；若提供 ``corr3`` 则使用其
  ``(conf, source, dt, dtau, *observable)`` 平均，不再由 ``C2*OPE`` 构造。
* **逐 z 拟合模型**（``model_ratio``）：
  ``R(dt,dtau) = c0 + c1·(e^{-dE·dtau} + e^{-dE·(dt-dtau)})``，两传播方向
  共享同一个 ``c1`` 与能隙 ``dE``；参数为 ``c0,c1,dE``。解析雅可比
  ``model_ratio_jacobian`` 给出同结构 ``∂R/∂c0=1``、
  ``∂R/∂c1=e^{-dE·dtau}+e^{-dE·(dt-dtau)}``、
  ``∂R/∂dE=-c1·(dtau·e^{-dE·dtau} + (dt-dtau)·e^{-dE·(dt-dtau)})``。
  拟合窗 ``[dt_start,dt_end]`` 与插入截断 ``cut`` 决定点集：
  ``front=cut//2``、``back=cut-front``，
  ``dtau ∈ [front, dt-back]``（按格点时间单位）。
* **单位/坐标**：``dt=t_sink-t_src``（格点时间步）、``dtau``（插入时间或
  其相对坐标）均为格点单位；``dE`` 为格点单位能隙；本模块不做 fm/GeV
  换算。轨迹数组为实数 float64（``run_disconnected_ratio`` 输入 C2/OPE
  先取实部并拒绝显著虚部，见下）。
* **重采样约定**：
  - ``resample`` 的 ``jackknife=True`` 返回 delete-one jackknife 伪值
    ``(n·mean - x_i)/(n-1)``（样本轴在前、样本数=n）；``jackknife=False``
    为 bootstrap，每次有放回抽 ``n_conf`` 个组态，样本轴长度 ``Nsample``。
  - ``sem`` 的 ``jackknife=True`` 将 std（ddof=0）乘 ``sqrt(n-1)``；
    ``jackknife=False`` 直接返回 std；样本数 1 时返回与尾随轴形状一致的
    NaN 数组。
  - ``cov_mat`` 计算样本协方差（含复数共轭 ``diff.T @ diff.conj()``）：
    jackknife 缩放 ``(n-1)/n``，bootstrap 缩放 ``1/n``；并经
    ``_repair_covariance_roundoff`` 做 Hermitian/PSD/舍入校验，返回
    ``(cov, cond)``。
  - ``shared_resampling_indices`` 生成跨输入共享的**索引矩阵**（行=
    replica，列=被选组态索引），jackknife 行数为 n_conf、每行 n_conf-1；
    bootstrap 行数为 Nsample、每行 n_conf（可重复）。
* **状态传播**：``fit_status_from_samples`` 把逐样本 finite mask 与
  ``_fitter.fit`` 附加的最后成功拟合对象 ``pyqcd_fit_status`` /
  ``pyqcd_fit_reason`` 转成统一状态字符串：
  ``identifiable`` / ``prior_constrained`` / ``practically_unidentifiable`` /
  ``partially_identifiable`` / ``statistically_unidentifiable``；
  ``aggregate_fit_statuses`` 对多通道只做保守聚合（全部同状态才升级，
  混合→``partially_identifiable``），不把单通道通过当作整体通过。

主要公开 API
------------
* ``sem(data, jackknife=True)`` — 样本轴（axis 0）均值的标准误。
* ``shared_resampling_indices(n_conf, jackknife, Nsample=None, seed=0)`` —
  共享 delete-one/boot 索引矩阵。
* ``ensemble_covariance_ratio(corr2, ope, corr3=None, indices=None)`` —
  逐 replica 的 ensemble 真空扣除与复数 ratio。
* ``resample(corr, jackknife=True, Nsample=None, seed=..., axis=0, chunk_size=None, rng=None)``
  — 通用 delete-one jackknife / bootstrap 重采样。
* ``cov_mat(arr, jackknife=True)`` — 样本协方差矩阵与条件数。
* ``fit_status_from_samples`` / ``aggregate_fit_statuses`` — 拟合状态
  传播与通道聚合。
* ``model_ratio(x,p)`` / ``model_ratio_jacobian(x,p)`` — code_1 风格
  两方向对称模型及解析雅可比。
* ``run_disconnected_ratio(...)`` — 不相连胶子 ratio + 逐 z 拟合 +
  产物/报告/绘图的总入口。
内部辅助：``_relative_correlator``、``_normalize_resample_axis``、
``_positive_resample_integer``、``_as_resample_array``、
``_promote_bool_observable``、``_resample_mean``、
``_move_resample_axis_to_front``、``_empty_resample_like``、
``_resample_indices_for_array``、``_repair_covariance_roundoff``、
``_plot_disconnected``。

数据流与上下游
--------------
上游：``pipeline._steps`` 在分析步骤调用 ``run_disconnected_ratio``，
传入 ``corr_2pt_all[conf_id][f'corr_pp_P{target_momentum[-1]}']`` 与
``ope_all[conf_id]['combined']``；``_ratio2pt``、``_proton_energy``、
``_fh`` 读取输入后复用本模块的 ``resample``/``sem``/``cov_mat``/
``model_ratio``/状态函数；``_tmd_ratio`` 复用 ``ensemble_covariance_ratio``、
``shared_resampling_indices``、``fit_status_from_samples``、
``aggregate_fit_statuses``、``model_ratio`` 等。下游：产物保存于
``<run_dir>/analysis/disconnected/``（ratio、ratio_original、逐通道/汇总
fit npz 与 txt 报告、c0/chi2/ratio 图），返回字典供 pipeline 报告与
后续画图/验证使用；本模块的统计基元也被 ``pyqcd.testing`` 的多个契约
直接断言行为，修改需同步契约。

最小使用示例
------------
>>> import numpy as np
>>> data = np.array([[1.0, 2.0], [1.2, 1.8], [0.9, 2.1]])
>>> resample(data, jackknife=True).shape
(3, 2)
>>> cov, cond = cov_mat(data)
>>> x = [(8, 3), (8, 4), (9, 4)]
>>> p = {'c0': 0.5, 'c1': -0.1, 'dE': 0.3}
>>> model_ratio(x, p).shape
(3,)
>>> sem(data, jackknife=False).shape
(2,)

注意事项与边界
--------------
* ``run_disconnected_ratio`` 要求 ``corr_2pt_all[cid][corr_*_P{n}]`` 是
  源分辨三维 ``(Nconf, NT, dt>=dt_max)``；第二轴必须恰为 ``NT``，
  第三轴至少 ``dt_max``，且虚部绝对值超过
  ``1e-12*max(1,max|real|)`` 时报错。OPE 的 ``combined`` 被按
  ``(Nconf, Nz, Nt)`` 堆叠后转置为 ``(Nconf, tau, z)``，并沿 source 轴
  逐个 ``np.roll(-ti)`` 展开到 ``(Nconf, NT, dt_max, NX)``；若上游
  ``Nz != NX`` 或时间轴不足 ``dt_max``，会在 NumPy 赋值/广播处报错。
* ``Nconf < 2`` 时无法 delete-one jackknife：ratio 填 NaN、``indices=None``、
  逐 z 拟合全部走 ``fit_status_from_samples`` 的失败分支
  （``statistically_unidentifiable``），但仍保存 NaN/状态产物并返回。
* 拟合使用 ``FitParams(svdcut=1e-6)`` 并调用 ``_fitter.fit``；每 z 的
  ``fit_status`` 可能是 ``partially_identifiable`` 等中间状态，只有
  ``identifiable``/``prior_constrained`` 才写入/绘制拟合线条。聚合
  channel 状态、``effective_rank_array``/``sample_rank_array`` 取各 z
  最小值；报告与 npz 中同时保留逐 z 数组。
* 历史兼容键：汇总 ``0_fit_data.npz`` 同时保存带 channel 后缀的
  ``c0_proton`` 等字段与（以 proton 填充的）无后缀 ``c0,c1,dE,chi2``
  等 legacy 键，并写入 ``legacy_channel='proton'``；``channel`` 字段
  与 ``resampling_kind``/``bootstrap_indices``/``conf_ids``/
  ``resampling_index_sha256`` 用于审计重采样复现性。
* 重采样矩阵/索引的 dtype 与设备：``resample`` 保留 numpy/torch 后端，
  torch 布尔/整数输入会提升到 float64；``sem``/``cov_mat`` 等数值
  结果通常为 float64（复数协方差允许 Hermitian complex dtype）；
  ``chunk_size`` 仅 bootstrap 可用且只影响分批索引/内存，不改变输出
  形状；显式 ``seed`` 与 ``rng`` 同时传入会抛 ``ValueError``。
* ``ensemble_covariance_ratio`` 不做 jackknife 预因子/偏差修正，也不对
  ``C3``/ratio 取实部；分母只取 ``mean(C2).real``，零/非有限即
  ``FloatingPointError``。``corr3`` 若提供必须严格匹配
  ``(n_conf,n_source,n_dt,*ope.shape[2:])``。
* 资源与规模：``resample`` bootstrap 的 ``chunk_size`` 可限制同时生成
  的索引批大小；``ensemble_covariance_ratio`` 按 replica 循环并在每轮
  结束后 ``del`` 中间量，内存随单体 replica 的源×时间×观测量规模变化。
"""
from __future__ import annotations

import os
import operator
import time
import hashlib

import numpy as np


def _relative_correlator(correlator, dt_max):
    """Build C2(t_sink-t_source) without applying the source shift twice.

    Args:
        correlator: 形状 ``(configuration, time)`` 的二维数组；第一轴为
            组态、第二轴为时间。允许复数，输出保持其 dtype。
        dt_max: 所需相对时间长度（正整数）；必须不超过
            ``correlator.shape[1]``。
    Returns:
        形状 ``(configuration, time, dt_max)`` 的数组：
        ``out[:, source, dt] = correlator[:, (source + dt) mod time]``
        （即对每源点 ``source`` 用 ``np.roll(..., -source, axis=1)`` 后
        取前 ``dt_max`` 列）。这里相对时间是从源点起向后数
        ``dt=0..dt_max-1``，周期边界回绕；每个源点行是独立平移得到，
        避免把已经相对化的数组再次移源。
    Raises:
        ValueError: 输入非二维、时间轴为空、``dt_max<=0`` 或
            ``dt_max > correlator.shape[1]``。
    Notes:
        该函数与 ``run_disconnected_ratio`` 内联的 OPE 相对时间展开
        使用同一 ``np.roll(-ti, axis=1)[:, :dt_max]`` 约定；不检查
        输入 finite，也不做共轭/归一化。
    """
    values = np.asarray(correlator)
    if values.ndim != 2:
        raise ValueError("correlator 必须具有 (configuration,time) 两轴")
    if values.shape[1] == 0 or dt_max <= 0:
        raise ValueError("correlator 时间轴和 dt_max 必须非空")
    if dt_max > values.shape[1]:
        raise ValueError("dt_max 不得超过 correlator 时间长度")
    # 输出 (configuration, source, dt)；每个源点单独做周期平移。
    relative = np.empty(
        (values.shape[0], values.shape[1], dt_max),
        dtype=values.dtype,
    )
    for source in range(values.shape[1]):
        # np.roll(-source) 使 time 索引 dt 对应原数组 (source+dt) mod Nt。
        relative[:, source, :] = np.roll(
            values, -source, axis=1)[:, :dt_max]
    return relative


def sem(data, jackknife=True):
    """样本轴（axis 0）均值的标准误。

    Args:
        data: 至少一维的数组/张量；第 0 轴为样本（replica）轴，其余轴
            为观测量尾随轴。可以是 numpy 数组或 torch 张量（torch 整数/
            布尔 dtype 会先转 ``torch.float64``），其它后端保留原对象
            （仅要求 ``ndim``/``shape``/``mean`` 属性）。不允许 0 维或
            样本轴为空。
        jackknife: 是否按 delete-one jackknife 约定把标准差（ddof=0）乘
            ``sqrt(n_sample-1)``；默认 True。False 时直接返回 std(ddof=0)
            （适用于普通样本误差/bootstrap，见 ``_fh.py`` 等调用）。
    Returns:
        与 ``data.shape[1:]`` 同形状的误差数组，所在后端/设备与输入
        一致（numpy/torch 通过 ``_empty_resample_like`` 分配）：
        * ``n_sample == 1``：返回同形状的全 NaN 数组（无法估计散布）；
        * ``n_sample >= 2``：``std(data, axis=0) * sqrt(n-1 if jackknife
          else 1)``。复数的 std 语义由后端 NumPy/Torch 提供，本函数不
          额外分离实虚部。
    Raises:
        ValueError: 0 维输入（``data.ndim == 0``）或 ``n_sample == 0``
            （"sem requires at least one sample"）。
    Notes:
        * 单样本分支先算 std 仅为得到形状/dtype，再填 NaN；torch 用
          ``correction=0``，numpy 用默认 ddof=0，二者一致。
        * ``sem`` 不做重采样，只对已给出的样本轴计算散布；``resample``
          生成样本后通常配合 ``sem(..., jackknife=True/False)`` 使用。
        * 空样本轴报错而非返回空数组；``n_sample<2`` 用 NaN 保留形状。
    """
    data = _as_resample_array(data)
    if data.ndim == 0:
        raise ValueError("sem expects a sample axis")
    # torch 整数/布尔输入先提升到 float64，避免 std 结果被截断。
    is_torch = type(data).__module__.split(".", 1)[0] == "torch"
    if is_torch:
        import torch
        dtype = data.dtype
        if not (dtype.is_floating_point or dtype.is_complex):
            data = data.to(dtype=torch.float64)
    n_sample = data.shape[0]
    if n_sample == 0:
        raise ValueError("sem requires at least one sample")
    if n_sample < 2:
        # 单个样本没有散布：先取 std 得到后端/形状，再整体填 NaN。
        error = (data.std(0, correction=0) if is_torch
                 else data.std(0))
        output = _empty_resample_like(error, error.shape)
        output[...] = np.nan
        return output
    # 样本轴 axis=0 的 ddof=0 标准差；jackknife 时乘 sqrt(n-1) 重标定。
    error = (data.std(0, correction=0) if is_torch
             else data.std(0))
    if jackknife:
        error = error * np.sqrt(n_sample - 1)
    return error


def _normalize_resample_axis(axis, ndim):
    """Return a validated non-negative sample axis.

    Args:
        axis: 用户传入的轴索引；拒绝 bool/np.bool_（抛 ``TypeError``），
            通过 ``operator.index`` 接受 int/np.integer 等整数索引。
        ndim: 数组维数（非负整数）；用于检验范围与取模。
    Returns:
        int，位于 ``[0, ndim)`` 的非负规范化轴（负索引按 Python 约定
        加 ``ndim``）。
    Raises:
        TypeError: ``axis`` 为 bool/np.bool_ 或不能 ``operator.index``。
        ValueError: ``axis < -ndim`` 或 ``axis >= ndim``。
    Notes:
        内部用于 ``resample``；若 ``ndim<=0`` 会在范围检查处抛
        ``ValueError``（调用方在调用前已检查 0 维输入）。
    """
    if isinstance(axis, (bool, np.bool_)):
        raise TypeError("axis must be an integer, not bool")
    try:
        axis = operator.index(axis)
    except TypeError as error:
        raise TypeError("axis must be an integer") from error
    if axis < -ndim or axis >= ndim:
        raise ValueError(
            f"axis {axis} is out of bounds for an array of dimension {ndim}")
    return axis % ndim


def _positive_resample_integer(value, name):
    """Validate a positive integer option without accepting bool values.

    Args:
        value: 待校验的整数选项（如配置数/n_boot/chunk_size）；显式拒绝
            bool/np.bool_。
        name: 错误信息中的参数名。
    Returns:
        int，严格大于 0（``operator.index`` 转成 Python int）。
    Raises:
        TypeError: ``value`` 为 bool/np.bool_，或对象不支持
            ``operator.index``（含浮点、None 等）。
        ValueError: 转换后的整数 <=0。
    Notes:
        ``shared_resampling_indices`` 对 ``n_conf``/``Nsample`` 与
        ``resample`` 对 ``Nsample``/``chunk_size`` 共用此严格正整型门。
    """
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive integer")
    try:
        value = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be a positive integer") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


_DEFAULT_RESAMPLE_SEED = object()


def shared_resampling_indices(n_conf, jackknife, Nsample=None, seed=0):
    """Return one auditable index matrix shared by all correlated inputs.

    Args:
        n_conf: 组态数，必须是正整数且 >=2（否则 ``ValueError``）。
        jackknife: bool；True 生成 delete-one jackknife 索引，False 生成
            bootstrap 索引。必须为 bool/np.bool_，否则 ``TypeError``。
        Nsample: 仅 bootstrap 使用的重采样样本数；必须为正整数（None
            或非正抛 ``TypeError``/``ValueError``）；jackknife 路径忽略。
        seed: 传给 ``np.random.default_rng(seed=seed)`` 的随机种子（默认
            0，可复现）；jackknife 路径忽略。
    Returns:
        形状为 ``(n_conf, n_conf-1)`` 的 int64 ndarray（jackknife），第 i
        行是 ``np.arange(n_conf)`` 去掉元素 i 的有序索引（行数=n_conf，
        每行长度=n_conf-1，所有组态恰好被留一一次）；
        或形状为 ``(Nsample, n_conf)`` 的 int64 ndarray（bootstrap），
        每行是从 ``[0,n_conf)`` 均匀有放回抽取的 ``n_conf`` 个组态索引
        （可重复、无序）。
    Raises:
        TypeError: ``jackknife`` 非 bool、``n_conf`` 非整数/为 bool、
            bootstrap 的 ``Nsample`` 非整数/为 bool。
        ValueError: ``n_conf < 2`` 或 ``n_conf``/``Nsample`` <= 0。
    Notes:
        * jackknife 行长度为 n_conf-1，而 bootstrap 行长度为 n_conf；
          下游 ``ensemble_covariance_ratio``/``resample`` 需按行选择配置，
          不假定二者列数相同。
        * 同一矩阵可直接用于多个相关观测量（共享同一 replica 选择），
          以保证跨通道相关性/可审计性；本函数不返回随机数生成器状态。
        * bootstrap 需要提供 ``seed`` 以保证可复现；内部不校验 seed 类型，
          由 NumPy ``default_rng`` 决定（可为 int、None、SeedSequence 等）。
    """
    n_conf = _positive_resample_integer(n_conf, "n_conf")
    if n_conf < 2:
        raise ValueError("physical resampling requires at least two configurations")
    if not isinstance(jackknife, (bool, np.bool_)):
        raise TypeError("jackknife must be bool")
    if jackknife:
        # delete-one：第 i 行 = 全部组态去掉索引 i（行数 n_conf，长度 n_conf-1）。
        all_indices = np.arange(n_conf, dtype=np.int64)
        return np.stack([
            np.delete(all_indices, omitted) for omitted in range(n_conf)
        ])
    # bootstrap：每行有放回抽 n_conf 个组态索引（行数 Nsample）。
    Nsample = _positive_resample_integer(Nsample, "Nsample")
    rng = np.random.default_rng(seed=seed)
    return rng.integers(0, n_conf, size=(Nsample, n_conf), dtype=np.int64)


def ensemble_covariance_ratio(corr2, ope, corr3=None, indices=None):
    """Recompute disconnected covariance and ratio inside every replica.

    Input axes are ``C2=(conf,source,dt)``, ``OPE=(conf,source,dtau,...)``
    and optional ``C3=(conf,source,dt,dtau,...)``.  Each row of ``indices``
    selects configurations for one jackknife/bootstrap replica.  The vacuum
    subtraction is performed after averaging over the selected ensemble:

    ``mean(C3) - mean(C2)*mean(OPE)``

    then divided by the real unpolarized ``mean(C2)``.  Source and ensemble
    axes are never collapsed before the covariance is formed.

    详细说明（输入、轴、算法与异常）
    --------------------------------
    Args:
        corr2: 形状 ``(n_conf, n_source, n_dt)`` 的数组，要求
            ``n_conf>=2, n_source>=1, n_dt>=1``；允许复数。第一轴为
            组态、第二轴为源时间、第三轴为 ``dt``。
        ope: 至少三维的数组，形状 ``(n_conf, n_source, *op_tail)``，
            前两轴必须与 ``corr2`` 相同；通常
            ``(conf, source, dtau, nz, nb)`` 或 ``(..., dtau, z, b)``。
            尾部 ``op.shape[2:]`` 原样拼接到结果。
        corr3: 可选；若为 None，则每次用所选组态的 ``mean_source(C2*OPE)``
            作为 cross 项；若给出，必须严格为
            ``(n_conf, n_source, n_dt) + op.shape[2:]``，此时 cross 直接取
            ``mean_{conf,source}(corr3)``。注意源码由 ``corr3`` 直接平均
            而非再乘 C2。
        indices: 可选整数矩阵，形状 ``(n_replica, n_select)``；每行选出
            一个 replica 使用的组态索引（必须落在 ``[0,n_conf)``）；可
            重复/不要求长度 n_conf-1，但必须非空。None 时构造
            ``[[0,1,...,n_conf-1]]`` 单 replica、全组态。
    Returns:
        形状 ``(n_replica, n_dt, *op_tail)`` 的数组（当 op_tail 为
        ``(dtau, nz, nb)`` 即 ``(n_replica,n_dt,n_dtau,nz,nb)``）：
        每个 replica 先计算
        ``cross = mean_sel(C3)`` 或 ``mean_sel(C2*OPE)``，
        ``mean_C2 = mean_{sel,source}(C2)``，
        ``mean_OPE = mean_{sel,source}(OPE)``，
        ``numerator = cross - mean_C2 · mean_OPE``，
        ``denominator = real(mean_C2)``（形状 ``(n_dt,)``），
        ``ratio = numerator / denominator``（对每个 dt 广播）。
        dtype 为 ``result_type(c2.dtype, op.dtype, corr3或float64)``；
        全部 replica/轴均为有限值才返回，否则抛 ``FloatingPointError``。
    Raises:
        ValueError: corr2 非三维；ope 维数<3 或前两轴不匹配；轴长度
            不合法（n_conf<2 等）；corr3 形状不匹配；indices 非二维/
            空/非整型 dtype/越界。
        FloatingPointError: 任一 replica 的 ``real(mean_C2)`` 含非有限或
            0，或最终输出含非有限值（分母为零用精确 ``==0.0`` 检查）。
    Notes:
        * 真空扣除是**先平均再相减**：
          ``<C2*OPE> - <C2><OPE>``（C3 路径则是 ``<C3> - <C2><OPE>``）；
          不是逐组态构造再平均；这是 ensemble 估计量的关键。
        * ``corr2``/``ope`` 轴顺序为 ``(conf, source, ...)``；若输入为
          ``(conf, dtau, source, ...)`` 等须在调用方显式转置，函数内部
          不做自动轴推断。
        * 复数行为：分子保留复数（``C2`` 复数时 ``cross`` 也复数），分母
          仅为 ``mean(C2).real``；不取绝对值，不做相位修正。切片或补零
          后若有 ``-0.0`` 仍按 0 拒绝。
        * 内存上按 replica 循环，每个 replica 内部用 reshape 把尾部展开成
          一维 ``op_tail_flat``；结束后释放中间数组，返回仅保留每个
          replica 的结果（不保存协方差矩阵或中间 cross）。
        * 该函数与 ``shared_resampling_indices`` 的输出配套：
          jackknife 每行 n_conf-1 个配置，bootstrap 每行 n_conf 个配置
          （可重复），函数只消费索引行，不检查行数或唯一性。
    """
    c2 = np.asarray(corr2)
    op = np.asarray(ope)
    if c2.ndim != 3:
        raise ValueError("corr2 must have (conf,source,dt) axes")
    if op.ndim < 3 or op.shape[:2] != c2.shape[:2]:
        raise ValueError(
            "ope must have (conf,source,dtau,...) with matching leading axes")
    n_conf, n_source, n_dt = c2.shape
    if n_conf < 2 or n_source < 1 or n_dt < 1:
        raise ValueError("corr2 axes must be nonempty and n_conf must be >=2")
    expected_c3_tail = (n_dt,) + op.shape[2:]
    if corr3 is None:
        c3 = None
        result_tail = expected_c3_tail
    else:
        c3 = np.asarray(corr3)
        if c3.shape != (n_conf, n_source) + expected_c3_tail:
            raise ValueError("corr3 shape does not match corr2/ope")
        result_tail = expected_c3_tail

    if indices is None:
        indices = np.arange(n_conf, dtype=np.int64)[None, :]
    idx = np.asarray(indices)
    if idx.ndim != 2 or idx.shape[0] == 0 or idx.shape[1] == 0:
        raise ValueError("indices must be a nonempty (n_replica,n_conf) matrix")
    if idx.dtype.kind not in "iu":
        raise ValueError("indices must contain integers")
    if np.any(idx < 0) or np.any(idx >= n_conf):
        raise ValueError("indices are outside the configuration axis")

    # 结果 dtype 由 c2/op（及可选 c3）提升；观测尾轴先展平成 -1 维便于 einsum。
    dtype = np.result_type(c2.dtype, op.dtype,
                           np.float64 if c3 is None else c3.dtype)
    flat_op = op.reshape(n_conf, n_source, op.shape[2], -1).astype(
        dtype, copy=False)
    c2_work = c2.astype(dtype, copy=False)
    c3_flat = None if c3 is None else c3.reshape(
        n_conf, n_source, *expected_c3_tail).astype(dtype, copy=False)

    output = np.empty((idx.shape[0],) + result_tail, dtype=dtype)
    for replica, selected in enumerate(idx):
        c2_sel = c2_work[selected]
        op_sel = flat_op[selected]
        if c3_flat is None:
            # cross(dt,dtau,obs) = mean_{selected conf, source}(C2 * OPE)；
            # einsum 中 n=选中组态, s=source, d=dt, t=dtau, f=展平观测量。
            cross = np.einsum(
                "nsd,nstf->dtf", c2_sel, op_sel, optimize=True) / (
                    n_source * len(selected))
        else:
            # 若提供 corr3，则直接对选中组态与 source 平均 C3。
            cross = np.mean(c3_flat[selected], axis=(0, 1))
        # C2/OPE 分别在选中组态与 source 上求均值。
        c2_mean = np.mean(c2_sel, axis=(0, 1))
        op_mean = np.mean(op_sel, axis=(0, 1))
        # 先平均再相减的 ensemble 真空扣除：<C2*OPE>-<C2><OPE>。
        numerator = cross - c2_mean[:, None, None] * op_mean[None, :, :]
        # 分母只用 mean(C2) 的实部，对 (dtau, obs) 广播。
        denominator = c2_mean.real
        if not np.isfinite(denominator).all() or np.any(denominator == 0.0):
            raise FloatingPointError(
                "ensemble disconnected ratio has a zero or non-finite C2 denominator")
        ratio = numerator / denominator[:, None, None]
        # ratio 形状 (dt,dtau,obs_flat)，还原尾随观测轴后存到本 replica。
        output[replica] = ratio.reshape(result_tail)
        del c2_sel, op_sel, cross, numerator, ratio
    if not np.isfinite(output).all():
        raise FloatingPointError("ensemble disconnected ratio is non-finite")
    return output


def _as_resample_array(data):
    """Keep array backends while accepting ordinary array-like input.

    若输入对象具备 ``ndim``/``shape``/``mean`` 属性（numpy、torch、cupy
    等数组后端），原样返回以保留后端/设备与 dtype；否则用
    ``np.asarray(data)`` 转为 numpy 数组（列表、标量等）。不做复制/类型
    检查，后续由调用方验证维数和内容。
    """
    if (hasattr(data, "ndim") and hasattr(data, "shape")
            and hasattr(data, "mean")):
        return data
    return np.asarray(data)


def _promote_bool_observable(data):
    """Promote Bernoulli observables before backend resampling arithmetic.

    torch 布尔张量转 ``torch.float64``；numpy 布尔数组用
    ``astype(np.float64, copy=False)`` 提升（不复制）；其它 dtype 或
    cupy/列表等输入原样返回（交给后续 ``np.asarray``/后端运算）。目的
    是避免 bool 均值/减法被截断或后端不支持，确保重采样结果为浮点。
    不检查输入类型/形状；转换可能产生新对象，调用方应使用返回值。
    """
    if type(data).__module__.split(".", 1)[0] == "torch":
        import torch
        if data.dtype == torch.bool:
            return data.to(dtype=torch.float64)
        return data
    if isinstance(data, np.ndarray) and data.dtype == np.bool_:
        return data.astype(np.float64, copy=False)
    return data


def _resample_mean(data, axis):
    """Compute a mean while giving Torch integer inputs a NaN-capable dtype.

    torch 输入若 dtype 既非浮点也非复数（含整型/布尔），调用
    ``data.mean(axis, dtype=torch.float64)`` 保证均值/NaN 语义为浮点；
    其余 torch dtype 与 numpy/cupy 等输入直接 ``data.mean(axis)``。
    仅内部被 ``resample`` 用于 jackknife 中心均值/伪值计算与 bootstrap
    批均值；不改变形状（仅去掉被平均的 axis）。
    """
    if type(data).__module__.split(".", 1)[0] == "torch":
        import torch
        dtype = data.dtype
        if not (dtype.is_floating_point or dtype.is_complex):
            return data.mean(axis, dtype=torch.float64)
    return data.mean(axis)


def _move_resample_axis_to_front(data, axis):
    """Move one sample axis without forcing a non-NumPy backend to host.

    若 ``axis == 0`` 直接返回原对象（零拷贝）；否则构造新顺序
    ``(axis, 其余轴按原顺序)``，优先用对象自身的 ``movedim(axis, 0)``
    （torch/cupy 支持，保持设备），没有该方法时退回
    ``data.transpose(order)``。参数 ``axis`` 假定已由
    ``_normalize_resample_axis`` 规范为非负有效轴；不校验轴范围。
    用于 ``resample`` 把配置轴移到 axis 0。
    """
    if axis == 0:
        return data
    order = (axis,) + tuple(index for index in range(data.ndim)
                            if index != axis)
    movedim = getattr(data, "movedim", None)
    if movedim is not None:
        return movedim(axis, 0)
    return data.transpose(order)


def _empty_resample_like(reference, shape):
    """Allocate an output on the backend and device of ``reference``.

    Args:
        reference: 参考数组（决定输出后端、设备与 dtype）。
        shape: 目标形状（tuple of int）。
    Returns:
        未初始化数组：numpy ndarray/标量参考用 ``np.empty(shape,
        dtype=reference.dtype)``；带 ``new_empty`` 方法的张量（torch 等）
        用 ``reference.new_empty(shape)`` 保持设备/dtype；其它后端尝试
        ``type(reference)(shape, dtype=reference.dtype)``。
    Raises:
        TypeError: 无法为目标对象类型分配输出（构造函数不支持该签名）。
    Notes:
        仅用于 ``resample``/``sem`` 的失败/NaN 输出与 bootstrap 结果容器；
        返回内容未初始化，调用方必须立即写入，否则可能含任意数值。
    """
    if isinstance(reference, (np.ndarray, np.generic)):
        return np.empty(shape, dtype=reference.dtype)
    new_empty = getattr(reference, "new_empty", None)
    if new_empty is not None:
        return new_empty(shape)
    try:
        return type(reference)(shape, dtype=reference.dtype)
    except (TypeError, ValueError) as error:
        raise TypeError(
            "resample cannot allocate an output for this array backend"
        ) from error


def _resample_indices_for_array(data, indices):
    """Place Torch advanced-index arrays on the data device.

    torch 输入时用 ``data.new_tensor(indices, dtype=torch.long)`` 把 NumPy
    索引数组放到数据所在设备并转 int64；非 torch 输入原样返回 NumPy
    索引数组（供 numpy/cupy 等高级索引使用）。仅内部被 ``resample``
    bootstrap 调用；不校验索引范围。
    """
    if type(data).__module__.split(".", 1)[0] == "torch":
        import torch
        return data.new_tensor(indices, dtype=torch.long)
    return indices


def resample(corr, jackknife=True, Nsample=None,
             seed=_DEFAULT_RESAMPLE_SEED, axis=0,
             chunk_size=None, rng=None):
    """Delete-one jackknife or bootstrap samples.

    ``axis`` identifies the configuration axis.  Bootstrap output always has
    its resample axis first; non-sample axes retain their original order.
    Bootstrap index generation can be bounded with ``chunk_size``.  A supplied
    ``numpy.random.Generator`` is consumed directly and is never reseeded.

    详细说明（算法、参数与边界）
    ----------------------------
    Args:
        corr: 至少一维的数组或张量，``axis`` 指向配置（样本）轴，其余
            轴为观测量。可为 numpy 数组或 torch 张量（保留后端/设备）；
            列表等由 ``np.asarray`` 接收。bool 观测量会按
            ``_promote_bool_observable`` 提升为 float64。
        jackknife: bool；True 走 delete-one jackknife（每样本剔除一个
            配置，输出与输入样本轴长度相同，为 ``n_conf`` 个伪值）；
            False 走 bootstrap（有放回抽取，输出样本轴长度 ``Nsample``）。
        Nsample: bootstrap 的重采样样本数，必填正整数；jackknife 忽略。
        seed: bootstrap 随机种子；传入对象而非默认哨兵时视为显式指定。
            默认哨兵 ``_DEFAULT_RESAMPLE_SEED`` 时取 seed=0；可传 int/
            None/SeedSequence 等 ``np.random.default_rng`` 接受的对象。
        axis: 配置轴索引，可为负（按 NumPy 约定规范化）；拒绝 bool。
        chunk_size: bootstrap 分批生成索引/批均值的批大小（正整数）；
            仅 bootstrap 允许，None 时一次性生成 Nsample 批（chunk_size=
            Nsample）。影响峰值内存而非数学结果/最终形状。
        rng: 可选 ``numpy.random.Generator``；传入时直接使用该生成器并
            推进其状态，不会重新播种。仅 bootstrap 允许；与显式 ``seed``
            同时给出会抛 ``ValueError``。
    Returns:
        与 ``corr`` 同后端/设备（torch 保留设备；numpy 返回 ndarray）的
        数组，**重采样轴位于 axis 0**，其余轴保持相对顺序：
        * jackknife：``(n_conf * mean - sample) / (n_conf - 1)``，其中
          ``mean`` 沿配置轴求均值；形状与把配置轴移到第 0 轴后的输入
          相同（若原 axis=0 则形状完全同输入）。``n_conf < 2`` 时返回
          同形状全 NaN（不抛错，避免除零）。
        * bootstrap：形状 ``(Nsample,) + sample_first.shape[1:]``；每个
          replica 的均值取 ``sample_first[indices]`` 沿配置轴均值，
          indices 每行 n_conf 个 ``rng.integers(0,n_conf)`` 抽样索引。
        输出 dtype：torch 整数/布尔输入经 ``_resample_mean`` 提升为
        float64；其它由后端均值/减法决定；NaN 由后端输出分配。
    Raises:
        ValueError: 输入 0 维；配置轴为空（``n_conf==0``）；jackknife 下
            传入 ``chunk_size`` 或 ``rng``；bootstrap 缺 ``Nsample``/
            非正；显式 seed 与 rng 同时给出；轴越界。
        TypeError: ``axis`` 为 bool/非整数；``rng`` 非
            ``numpy.random.Generator``；``chunk_size`` 非正整数/为 bool；
            ``Nsample`` 非正整数/为 bool；或后端无法分配 NaN 输出。
    Notes:
        * ``seed`` 哨兵区分“没传”（默认按 0）与“显式传 None/0 等”；
          显式 seed 与 rng 冲突检查只在 bootstrap 需要播种时生效，
          jackknife 则任何 rng 都拒绝。
        * bootstrap 的随机数消耗顺序与 ``rng`` 状态有关；传入自有 rng
          时调用方可用 ``np.random.default_rng(seed)`` 复现并审计。
        * jackknife 输出虽名称像“样本偏差”，实际是 leave-one-out 伪值
          （``n*mean - x_i`` 除以 ``n-1``），用于 ``sem(..., jackknife=True)``
          与 gvar/lsqfit 的协方差约定。
        * 该函数不做 finite 检查/过滤，NaN 原样传播；对复数观测量按后端
          复数均值/std 处理；``chunk_size`` 仅允许 bootstrap，不改变输出。
    """
    # 哨兵区分“未传 seed”（默认 0）与“显式传 seed（含 None）”，用于与 rng 冲突检查。
    seed_is_explicit = seed is not _DEFAULT_RESAMPLE_SEED
    if not seed_is_explicit:
        seed = 0

    # 保留数组后端；bool 观测提升浮点；0 维输入不接受。
    corr = _promote_bool_observable(_as_resample_array(corr))
    if corr.ndim == 0:
        raise ValueError("resampling expects an array with a sample axis")
    axis = _normalize_resample_axis(axis, corr.ndim)

    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if chunk_size is not None:
        chunk_size = _positive_resample_integer(chunk_size, "chunk_size")

    sample_first = _move_resample_axis_to_front(corr, axis)
    n_conf = sample_first.shape[0]
    if n_conf == 0:
        raise ValueError("resampling requires at least one configuration")

    if jackknife:
        # jackknife 是确定性的，不允许 bootstrap 专属的分批/外部 rng。
        if chunk_size is not None:
            raise ValueError("chunk_size is only valid for bootstrap")
        if rng is not None:
            raise ValueError("rng is only valid for bootstrap")
        if n_conf < 2:
            # 只有 1 个配置时无法构造 leave-one-out 伪值（除零），返回 NaN 同形状。
            mean = _resample_mean(sample_first, 0)
            output = _empty_resample_like(mean, sample_first.shape)
            output[...] = np.nan
            return output
        # delete-one 伪值：(n*mean - x_i)/(n-1)，n_conf 行伪值位于 axis 0。
        return (n_conf * _resample_mean(sample_first, 0) - sample_first) / (
            n_conf - 1)

    if Nsample is not None:
        Nsample = _positive_resample_integer(Nsample, "Nsample")
    if Nsample is None:
        raise ValueError("bootstrap resampling requires Nsample")
    # 显式 seed 与外部 rng 不能并用；否则按需新建 default_rng(seed)。
    if rng is not None and seed_is_explicit:
        raise ValueError("seed cannot be combined with an explicit rng")
    if rng is None:
        rng = np.random.default_rng(seed=seed)
    if chunk_size is None:
        chunk_size = Nsample

    output = None
    for start in range(0, Nsample, chunk_size):
        stop = min(start + chunk_size, Nsample)
        # 每批生成 (batch, n_conf) 个有放回组态索引（值域 0..n_conf-1）。
        indices = rng.integers(
            0, n_conf, size=(stop - start, n_conf))
        # torch 需把索引放到数据设备并转 long；其它后端保持 numpy 索引。
        indices = _resample_indices_for_array(sample_first, indices)
        # sample_first[indices] 形状 (batch, n_conf, *tail)，沿 axis=1 求均值。
        batch = _resample_mean(sample_first[indices], 1)
        if output is None:
            output = _empty_resample_like(
                batch, (Nsample,) + tuple(batch.shape[1:]))
        output[start:stop] = batch
        del indices
        del batch
    return output


def _repair_covariance_roundoff(cov):
    """Validate covariance on correlation scale and symmetrize roundoff.

    Roundoff-sized negative eigenvalues are accepted as a dense
    representation artifact but are not lifted here.  Statistical SVD
    regulation belongs to the fit layer; changing the numerical null space at
    covariance construction time would destroy exact covariance kernels.

    详细说明（校验顺序、容差与返回值）
    --------------------------------
    * 形状/有限性：``cov`` 必须为二维方阵且全部有限，否则 ``ValueError``。
      结果 dtype 取 ``result_type(cov.dtype, float64)``；保留原始
      ``original`` 供零对角行/列检查。
    * Hermitian 检查：以 ``matrix_scale=max|matrix|``、容差
      ``matrix_scale * max(n,1) * eps_float64`` 检查
      ``max|matrix - matrix.conj().T|``，超限抛 ``ValueError("cov must be
      Hermitian")``；通过后强制对称化 ``(matrix+matrix.conj().T)/2``。
    * 对角检查：``diag`` 经 ``np.real_if_close`` 后仍为复数则抛
      ``"cov diagonal must be real"``；对角元任一 <0 抛
      ``"cov diagonal must be non-negative"``。
    * 零方差（inactive）行/列：``active = diag > 0``。若某个零对角
      位置在原始矩阵的对应整行或整列存在非零元素，抛
      ``"cov must be positive semidefinite"``（零方差变量不能与其他
      变量有非零协方差）。若所有对角都为 0（无 active），返回
      ``real_if_close(matrix)``（合法全零协方差）。
    * PSD 检查（相关矩阵尺度）：仅对 active 子矩阵用
      ``corr = matrix[active,active] / sqrt(diag)[:,None]/[None,:]``，
      对称化后 ``eigval = eigvalsh(corr)``；容差
      ``largest * corr.shape[0] * eps``（``largest=max(eigval[-1],0)``），
      若 ``eigval[0] < -tol`` 抛 ``"cov must be positive semidefinite"``。
      容差内的轻微负特征值（舍入伪影）被接受，但**不抬升/不截断**，
      也不修改特征空间；返回对称化后的原矩阵（``real_if_close``）。
    * 不进行 SVD 截断/求逆：统计 SVD 正则化属于拟合层（如
      ``_fitter``/``FitParams.svdcut``），在协方差估计阶段改变数值零空间
      会破坏精确协方差核/契约。
    """
    matrix = np.asarray(cov)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("cov must be a square matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("cov must contain only finite values")
    matrix = np.asarray(matrix, dtype=np.result_type(matrix.dtype, np.float64))
    original = matrix
    # Hermitian 容差随矩阵尺度与维数放大（仅容忍舍入级非对称）。
    matrix_scale = float(np.max(np.abs(matrix), initial=0.0))
    hermitian_tolerance = (
        matrix_scale * max(matrix.shape[0], 1) * np.finfo(np.float64).eps
    )
    if np.max(
            np.abs(matrix - matrix.conj().T), initial=0.0
    ) > hermitian_tolerance:
        raise ValueError("cov must be Hermitian")
    # 强制对称化，消除舍入级非对称；后续 eigvalsh 假定 Hermitian。
    matrix = (matrix + matrix.conj().T) * 0.5
    diagonal = np.real_if_close(np.diag(matrix))
    if np.iscomplexobj(diagonal):
        raise ValueError("cov diagonal must be real")
    diagonal = np.asarray(diagonal, dtype=np.float64)
    if np.any(diagonal < 0.0):
        raise ValueError("cov diagonal must be non-negative")

    # 零方差变量（diag=0）的整行/整列必须全零，否则不是合法 PSD 协方差。
    active = diagonal > 0.0
    inactive = ~active
    if np.any(inactive) and (
            np.any(original[inactive, :] != 0.0)
            or np.any(original[:, inactive] != 0.0)):
        raise ValueError("cov must be positive semidefinite")
    if not np.any(active):
        # 全零协方差（所有变量方差为 0）：合法，直接返回对称化矩阵。
        return np.real_if_close(matrix)

    # 仅在 active 子矩阵上归一化为相关矩阵，并按 eps 级容差检查最小特征值。
    std = np.sqrt(diagonal[active])
    corr = matrix[np.ix_(active, active)] / std[:, None] / std[None, :]
    corr = (corr + corr.conj().T) * 0.5
    eigval = np.linalg.eigvalsh(corr)
    largest = max(float(eigval[-1]), 0.0)
    tolerance = largest * corr.shape[0] * np.finfo(np.float64).eps
    if eigval[0] < -tolerance:
        raise ValueError("cov must be positive semidefinite")
    # 容差内的负特征值视为舍入伪影但**不抬升**；返回对称化原矩阵。
    return np.real_if_close(matrix)


def cov_mat(arr, jackknife=True):
    """Jackknife 协方差（均值）与特征值条件数。

    Args:
        arr: 形状 ``(n_sample, n_features)`` 的二维数组；行是样本（通常
            为 delete-one replicas 或 bootstrap 样本），列是观测量/参数。
            允许复数（协方差使用 ``diff.T @ diff.conj()`` 形成 Hermitian
            矩阵）。第一轴至少 0 行；``n_sample<2`` 时返回零矩阵与
            ``inf`` 条件数（不报错，也不检查 finite）。
        jackknife: bool；True 用 delete-one 均值协方差缩放
            ``sum / n * (n - 1)``（即 (n-1)/n Σ）；False 用 bootstrap
            缩放 ``sum / n``（即 1/n Σ），其中
            ``diff = arr - arr.mean(axis=0)``。
    Returns:
        tuple ``(cov, cond)``：
        * ``cov``：形状 ``(n_features, n_features)`` 的协方差矩阵（经
          ``_repair_covariance_roundoff`` 对称化/Hermitian 校验，保留
          原 dtype 与 float64 提升结果）；
        * ``cond``：float 条件数 ``eig[-1]/eig[0]``（特征值经
          ``eigvalsh`` 升序），若最小特征值不大于
          ``max(float(eig[-1]),0)*eig.size*eps_float64`` 则返回 ``inf``
          （秩亏/数值零模视为无穷条件数）；``n_sample<2`` 直接返回
          ``(zeros(n_features,n_features), inf)``。
    Raises:
        ValueError: ``arr`` 非二维或特征轴为空（``arr.shape[1]==0``）。
            另外 ``_repair_covariance_roundoff`` 可因非有限值、非
            Hermitian、负对角、零对角带非零行/列或显著负特征值抛
            ``ValueError``。
    Notes:
        * 协方差为**均值协方差**（围绕列均值），不做自由度 Bessel 校正
          标记；jackknife 的 (n-1)/n 与 ``resample`` 的伪值约定配套。
        * 复数协方差 ``diff.T @ diff.conj()`` 对列 a,b 给
          ``Σ_i diff[i,a] conj(diff[i,b])``，Hermitian 但非对称；对角为
          实方差；返回前由正则化修复器对称化舍入误差。
        * ``cond`` 用于拟合报告/诊断（``run_disconnected_ratio`` 等）；
          千万注意条件数阈值没有在此函数中作为失败门，只报告值。
        * ``n_sample<2`` 时不做 finite/形状以外的检查直接返回零/Inf；
          与 ``>=2`` 路径的异常行为不同。
    """
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError("cov_mat expects a two-dimensional sample matrix")
    if arr.shape[1] == 0:
        raise ValueError("cov_mat requires at least one feature column")
    n = arr.shape[0]
    if n < 2:
        dtype = np.result_type(arr.dtype, np.float64)
        return np.zeros((arr.shape[1], arr.shape[1]), dtype=dtype), np.inf
    # 列均值中心化；diff.T @ diff.conj() 给 Hermitian 协方差（复共轭在第二因子）。
    diff = arr - arr.mean(0)
    if jackknife:
        # delete-one jackknife 均值协方差缩放 (n-1)/n * Σ。
        cov = np.matmul(diff.T, diff.conj()) / n * (n - 1)
    else:
        # bootstrap / 普通样本协方差缩放 1/n * Σ。
        cov = np.matmul(diff.T, diff.conj()) / n
    cov = _repair_covariance_roundoff(cov)
    # eigvalsh 升序特征值；最小的数值零模使条件数记为 inf。
    eig = np.linalg.eigvalsh(cov)
    rank_tolerance = max(float(eig[-1]), 0.0) * eig.size * np.finfo(np.float64).eps
    cond = eig[-1] / eig[0] if eig[0] > rank_tolerance else np.inf
    return cov, cond


def fit_status_from_samples(fit_result, last_fit=None, has_prior=False,
                            failure_reason=None):
    """Classify a central-fit result from its complete sample finite mask.

    Product layers must not infer identifiability from a finite-looking point
    estimate alone.  ``fit`` annotates the last successful solver result with
    ``pyqcd_fit_status``; this helper combines that annotation with the finite
    mask of every parameter and ``chi2`` sample.  The returned mask is useful
    to callers that need to keep the original sample axis while suppressing
    invalid summaries and plot bands.

    Returns
    -------
    status, reason, finite_mask
        ``status`` is one of ``identifiable``, ``prior_constrained``,
        ``practically_unidentifiable``, ``partially_identifiable`` or
        ``statistically_unidentifiable``.

    详细契约（参数、分支与边界）
    ----------------------------
    Args:
        fit_result: 映射 ``{name: array}``（须为真值/非空 mapping，可由
            ``_fitter.fit`` 返回的参数字典 + ``'chi2'`` 组成）；每个值
            必须是一维数值数组且所有数组成员共享同一 ``n_sample`` 长度，
            ``n_sample>=1``。函数仅用于分类/掩码，不修改数组。
        last_fit: 可选，最后一次成功求解器的 lsqfit 风格对象；读取属性
            ``pyqcd_fit_status``（None / ``'identifiable'`` /
            ``'practically_unidentifiable'`` / ``'prior_constrained'`` 等）
            与 ``pyqcd_fit_reason``。若为 None 则无标注，分类退化为基于
            finite mask/failure_reason。
        has_prior: bool；拟合是否使用 prior。所有样本 finite 时，只要
            ``has_prior=True`` 或 ``last_status=='prior_constrained'``，
            返回 ``prior_constrained``（即使 last_status 为 identifiable，
            prior 路径也不宣称数据本身可辨识）。
        failure_reason: 可选上层门失败原因字符串；用于无 finite 样本、
            practically_unidentifiable 或全 finite 但无 identifiable 标注
            时的 reason 文本（实际用了 _explicit_reason 优先级，见下）。
    Returns:
        ``(status: str, reason: str, finite_mask: np.ndarray[bool])``：
        ``finite_mask`` 长度 n_sample，逐样本“所有 fit_result 数组在该样本
        都 finite”的逻辑与；status/reason 按以下顺序确定：
        1. ``n_finite == 0``：``statistically_unidentifiable``；reason 取
           ``failure_reason``（无则默认全失败说明），若文本不含
           ``"model Jacobian"`` 且不含 ``"covariance"`` 则自动追加
           ``"; model Jacobian/covariance did not establish identifiability"``；
           此分支不使用 ``last_fit.pyqcd_fit_reason``。
        2. ``0 < n_finite < n_sample``：``partially_identifiable``，reason
           为 ``f"{n_finite}/{n_sample} fit samples have finite ...; ..."``。
        3. 全 finite：
           - ``last_status=='practically_unidentifiable'`` →
             ``practically_unidentifiable``，reason 由
             ``_explicit_reason`` 按顺序优先取 ``last_fit.pyqcd_fit_reason``
             非空、再 ``failure_reason`` 非空、否则默认
             ``"central fit marked practically_unidentifiable; ..."``；
           - ``has_prior`` 或 ``last_status=='prior_constrained'`` →
             ``prior_constrained``，固定 reason
             ``"prior_constrained: data identifiability is not established"``；
           - ``last_status=='identifiable'`` → ``identifiable``，reason
             ``"identifiable"``；
           - 其它（无 last_fit/无标注/unknown status）→
             ``statistically_unidentifiable``，reason 取 ``failure_reason``
             或默认缺 central identifiable 标注说明。
    Raises:
        ValueError: ``fit_result`` 为空/假；某值非一维；数组样本长度
            不一致；``n_sample==0``；数组非数值（``np.isfinite``
            ``TypeError`` 被包装为 ``ValueError``）。
    Notes:
        * 这是“证据只降不升”的核心：只有 last_fit 明确标注
          ``identifiable`` 且全部样本 finite（且无 prior）才返回
          ``identifiable``；仅有有限点估计不算可辨识。
        * ``finite_mask`` 可作为后续统计/画图的有效样本掩码，但本函数
          不裁剪数组，不修改 fit_result。
        * 两个失败原因在 ``practically_unidentifiable`` 分支用
          ``_explicit_reason`` 保留更具体标注（注释说明 practical 标注比
          一般 covariance gate 更具体）；其它分支的 reason 生成如源码。
        * 该契约被 ``_fit_status_propagation_contract`` 锁定，被
          ``_ratio2pt``/``_proton_energy``/``_fh``/``_tmd_ratio``/
          ``_extended_plots``/``_disconnected`` 等广泛调用；改动需同步
          所有状态消费者。
    """
    if not fit_result:
        raise ValueError("fit_result must contain parameter and chi2 arrays")

    arrays = []
    n_sample = None
    for name, values in fit_result.items():
        array = np.asarray(values)
        if array.ndim != 1:
            raise ValueError(f"fit result {name} must be a one-dimensional array")
        if n_sample is None:
            n_sample = array.shape[0]
        elif array.shape[0] != n_sample:
            raise ValueError("fit result arrays must share the sample axis")
        arrays.append(array)

    if n_sample == 0:
        raise ValueError("fit result must contain at least one sample")

    # 逐样本 finite mask：只有该样本所有参数与 chi2 都 finite 才算有效样本。
    finite_mask = np.ones(n_sample, dtype=bool)
    for array in arrays:
        try:
            finite_mask &= np.isfinite(array)
        except TypeError as error:
            raise ValueError("fit result arrays must be numeric") from error

    n_finite = int(np.count_nonzero(finite_mask))
    # _fitter.fit 在最后成功拟合对象上附加的 explicit 状态/原因标注。
    last_status = getattr(last_fit, "pyqcd_fit_status", None)
    annotated_reason = getattr(last_fit, "pyqcd_fit_reason", None)

    def _explicit_reason(default):
        # An explicit practical-identifiability annotation is more specific
        # than a generic covariance gate reason; retain it verbatim.
        for candidate in (annotated_reason, failure_reason):
            if candidate is not None and str(candidate):
                return str(candidate)
        return default

    if n_finite == 0:
        # 全样本失败：一律统计不可辨识；reason 补充未提及的 Jacobian/covariance 说明。
        status = "statistically_unidentifiable"
        reason = failure_reason or (
            "all fit samples failed: model Jacobian/covariance did not "
            "establish identifiability")
        if "model Jacobian" not in reason and "covariance" not in reason:
            reason += "; model Jacobian/covariance did not establish identifiability"
        return status, reason, finite_mask

    if n_finite < n_sample:
        # 部分样本 finite：降级为 partially_identifiable，并返回可用掩码。
        return (
            "partially_identifiable",
            f"{n_finite}/{n_sample} fit samples have finite parameters and chi2; "
            "remaining samples failed the model Jacobian/covariance status gate",
            finite_mask,
        )

    # 全部样本 finite 时仍按 explicit 标注判定；优先级逐项短路。
    if last_status == "practically_unidentifiable":
        return (
            "practically_unidentifiable",
            _explicit_reason(
                "central fit marked practically_unidentifiable; data "
                "identifiability is not established"),
            finite_mask,
        )

    if has_prior or last_status == "prior_constrained":
        return (
            "prior_constrained",
            "prior_constrained: data identifiability is not established",
            finite_mask,
        )

    if last_status == "identifiable":
        return "identifiable", "identifiable", finite_mask

    return (
        "statistically_unidentifiable",
        failure_reason or (
            "finite fit samples lack central pyqcd_fit_status=identifiable; "
            "model Jacobian/covariance identifiability is unproven"),
        finite_mask,
    )


def aggregate_fit_statuses(statuses, reasons=()):
    """Aggregate independent product channels without upgrading evidence.

    Args:
        statuses: 非空可迭代的状态字符串序列（通常来自
            ``fit_status_from_samples`` 的各通道/各 z 结果）；先逐个
            ``str(status)`` 转换。
        reasons: 可选原因序列（同长度/可不同）；逐个 ``str(reason)`` 后
            过滤空字符串并按首次出现顺序去重（保留顺序）。
    Returns:
        ``(status, reason)``：
        * 若所有状态完全相同且等于 ``'identifiable'`` /
          ``'prior_constrained'`` / ``'practically_unidentifiable'`` /
          ``'statistically_unidentifiable'``，status 取该值；否则一律
          ``'partially_identifiable'``（混合状态或未知状态均降级，不
          升级证据）。
        * reason：
          - identifiable → ``"identifiable"``；
          - prior_constrained → 固定
            ``"prior_constrained: data identifiability is not established"``；
          - practically_unidentifiable / statistically_unidentifiable /
            partially_identifiable → 用 ``"; ".join(unique_reasons)``，
            若 unique_reasons 为空则使用对应默认说明（分别关于 practical
            identifiability / all channels failed / some passed some failed）。
    Raises:
        ValueError: ``statuses`` 为空（"at least one fit status is required"）。
    Notes:
        * 只接受全部一致的强状态才输出该状态；任意混合（包括一个
          identifiable 与一个 failed）为 partially_identifiable，避免把
          部分通道通过当成整体物理可辨识。
        * 原因去重是简单保序去重（``dict.fromkeys``）；``str(None)`` 会
          变成 ``"None"`` 非空而被保留（若传入 None reason 需调用方先清
          理）。
        * 不校验状态取值合法性；未知字符串全相同也不会匹配四个已知
          状态，落入 partially_identifiable。
    """
    statuses = [str(status) for status in statuses]
    if not statuses:
        raise ValueError("at least one fit status is required")
    # 只有全部通道完全同为某已知强状态才保留该状态；混合/未知降级 partial。
    if all(status == "identifiable" for status in statuses):
        status = "identifiable"
    elif all(status == "prior_constrained" for status in statuses):
        status = "prior_constrained"
    elif all(status == "practically_unidentifiable" for status in statuses):
        status = "practically_unidentifiable"
    elif all(status == "statistically_unidentifiable" for status in statuses):
        status = "statistically_unidentifiable"
    else:
        status = "partially_identifiable"
    unique_reasons = list(dict.fromkeys(str(reason) for reason in reasons
                                        if str(reason)))
    if status == "identifiable":
        reason = "identifiable"
    elif status == "prior_constrained":
        reason = "prior_constrained: data identifiability is not established"
    elif status == "practically_unidentifiable":
        reason = "; ".join(unique_reasons) or (
            "practical identifiability was not established")
    elif status == "statistically_unidentifiable":
        reason = "; ".join(unique_reasons) or (
            "all channels failed: model Jacobian/covariance did not "
            "establish identifiability")
    else:
        reason = "; ".join(unique_reasons) or (
            "some channels passed and some failed the model "
            "Jacobian/covariance status gate")
    return status, reason


def model_ratio(x, p):
    """R(dt, dtau) = c0 + c1·e^{−dE·dtau} + c1·e^{−dE·(dt−dtau)}。

    Args:
        x: 可迭代的数据点坐标序列，每个元素为 ``(dt, dtau)``（通常
            格点时间单位；源码从每项取 ``x[0]=dt``、``x[1]=dtau`` 并
            转 NumPy float 数组）。要求可 ``len(x)``/可迭代。
        p: 参数字典，至少含 ``'c0'``、``'c1'``、``'dE'`` 三项（可为
            float/complex 标量或可广播数组）；拟合中 ``dE`` 为格点能隙。
    Returns:
        长度 ``len(x)`` 的模型预测数组：
        ``ones*p['c0'] + p['c1']*exp(-p['dE']*dtau) +
        p['c1']*exp(-p['dE']*(dt-dtau))``。
        两传播方向共享同一 ``c1``，体现对称展开的两态贡献；结果为
        float64（若参数复数则复数）。
    Raises:
        无显式 ValueError；缺键由 ``p[...]`` 抛 ``KeyError``，空/非
        可迭代/坐标格式不对由迭代或 NumPy 抛 TypeError/ValueError。
    Notes:
        * 这是 ``run_disconnected_ratio`` 逐 z 拟合与
          ``_ratio2pt``/契约测试共用的模型；代码不检查 ``dt-dtau`` 的
          物理范围，指数可溢出。
        * 参数顺序/键名由 ``FitParams.p0`` 给出，本函数按字典访问，不
          依赖固定位置参数。
    """
    dt = np.array([_x[0] for _x in x])
    dtau = np.array([_x[1] for _x in x])
    # 对称传播项：共享同一 c1，两个方向分别 e^{-dE*dtau} 与 e^{-dE*(dt-dtau)}。
    return (np.ones(len(x)) * p["c0"]
            + p["c1"] * np.exp(-p["dE"] * dtau)
            + p["c1"] * np.exp(-p["dE"] * (dt - dtau)))


def model_ratio_jacobian(x, p):
    """Closed-form real-parameter Jacobian of :func:`model_ratio`.

    Args:
        x: 同 :func:`model_ratio`，``len(x)`` 个 ``(dt,dtau)`` 坐标。
        p: 含 ``'c0'``、``'c1'``、``'dE'`` 的参数字典（实/复数）。
    Returns:
        dict ``{'c0': ndarray, 'c1': ndarray, 'dE': ndarray}``，各数组
        长度 ``len(x)``（float64，若参数复数可能复数）：
        * ``∂R/∂c0 = 1``；
        * ``∂R/∂c1 = e^{-dE·dtau} + e^{-dE·(dt-dtau)}``；
        * ``∂R/∂dE = -c1 · [dtau·e^{-dE·dtau} +
          (dt-dtau)·e^{-dE·(dt-dtau)}]``。
    Raises:
        无显式异常；缺键 KeyError，坐标格式/空序列由 NumPy 传播。
    Notes:
        返回字典格式供 ``FitParams(jacobian=...)`` / lsqfit 解析雅可比
        使用；与模型逐项导数一致，解析式省去有限差分噪声。代码不检查
        参数是否有限、不约定键顺序（由字典键名消费）。
    """
    dt = np.asarray([point[0] for point in x], dtype=np.float64)
    dtau = np.asarray([point[1] for point in x], dtype=np.float64)
    left = np.exp(-p["dE"] * dtau)
    right_dt = dt - dtau
    right = np.exp(-p["dE"] * right_dt)
    # 解析雅可比键名与 FitParams.p0 参数名一致；dE 导数用链式法则含 -时间因子。
    return {
        "c0": np.ones(dt.shape, dtype=np.float64),
        "c1": left + right,
        "dE": -p["c1"] * (dtau * left + right_dt * right),
    }


def run_disconnected_ratio(corr_2pt_all, ope_all, conf_ids, run_dir, logger=print,
                           NT=72, NX=24, dt_max=20, dt_start=7, dt_end=10,
                           cut=6, p0=None, target_momentum='P2'):
    """不相连胶子 ratio + 逐 z 拟合（code_1.py 算法）。

    Args:
        corr_2pt_all: {conf_id: {'corr_pp_P2': (source,dt), ...}}
        ope_all:      {conf_id: {'combined': (Nz, Nt)}}
        conf_ids:     组态列表
        run_dir:      输出目录（analysis/disconnected/）
        dt_max/dt_start/dt_end/cut: 拟合窗参数
        p0:           拟合初值（默认 {'c0':0.6,'c1':-2,'dE':1}）
        target_momentum: 'P2'
    Returns:
        ch_results: {hadron: {'ratio': ..., 'c0': ..., 'c1': ..., 'dE': ..., 'chi2': ...}}

    详细契约（输入形状、流程、产物与异常）
    --------------------------------------
    Args 补充：
        * 实际堆叠键为 ``f'{k2}_P{target_momentum[-1]}'``（k2 为
          ``'corr_pp'`` / ``'corr_pion'``，因此默认 ``target_momentum='P2'``
          读取 ``corr_pp_P2`` / ``corr_pion_P2``）；若 ``target_momentum``
          不以单个数字结尾，命名会按最后字符生成。
        * ``corr_2pt_all[cid][key]`` 必须提供源分辨的三维值
          ``(Nconf, NT, dt)`` 列表/数组（堆叠后检查），第二轴输入长度
          必须为 ``NT``、第三轴 >= ``dt_max``；内部拒绝显著虚部
          （阈值 ``1e-12*max(1,max|real|)``）并仅保留 ``[..., :dt_max]``
          实部 float64。``ope_all[cid]['combined']`` 应为
          ``(Nz, Nt)`` 的胶子 OPE 数组（源码取 real 后堆叠为
          ``(Nconf, Nz, Nt)`` 再 ``transpose(0,2,1)`` 得
          ``(conf,tau,z)``），再经
          ``np.roll(-ti,axis=1)[:, :dt_max, :]`` 构造
          ``(conf,source=NT,dtau=dt_max,z=NX)``；``NX`` 默认 24，必须与
          OPE z 轴匹配（否则 NumPy 赋值出错）。
        * ``run_dir``：结果写到 ``<run_dir>/analysis/disconnected/``；
          目录自动创建。
        * ``dt_start/dt_end`` 给出 dt 窗；``cut`` 决定每 dt 的 τ 窗口
          ``[cut//2, dt-(cut-cut//2)]``（左右留空）。
    Returns:
        字典按通道名 ``'proton'`` / ``'pion'`` 存储（固定迭代顺序）：
        * ``ratio``：形状 ``(Nsample, dt_max, dt_max, NX)`` 的实数 ratio
          样本（jackknife 时 Nsample=Nconf；Nconf<2 时为 (1,...) 全 NaN）；
        * ``ratio_original``：形状 ``(dt_max, dt_max, NX)`` 全组态
          中心 ratio；
        * ``c0`` / ``c1`` / ``dE`` / ``chi2``：形状 ``(Nsample, NX)``
          逐 z 拟合参数/χ²（失败样本为 NaN）；
        * 状态/审计字段：``fit_status``（channel 聚合状态）、
          ``fit_status_by_z``（长度 NX 的状态列表）、``fit_reason``、
          ``fit_reason_by_z``、``effective_rank_by_z``、
          ``sample_rank_by_z``、``required_rank``、``bootstrap_indices``、
          ``resampling_index_sha256``，以及循环后追加的
          ``fit_data_path`` / ``fit_report_path`` /
          ``aggregate_fit_status`` / ``aggregate_fit_reason``。
        * 注意：本实现返回字典**不含** ``x_coor`` 键（与 ``_tmd_ratio``
          路径不同）；调用方按需读取实际存在键。
    Raises:
        ValueError: C2 堆叠后非三维、源轴长度 != ``NT``、时间轴长度
            < ``dt_max``、C2 含显著虚部、或拟合/状态门参数不合法（由
            ``FitParams``/``_fitter`` 内部抛出）；``conf_ids`` 为空导致
            索引/stack 失败。
        FloatingPointError: ``ensemble_covariance_ratio`` 分母为零/非有限
            或输出非有限（Nconf>=2 路径）；``Nconf<2`` 路径不计算 ratio
            （全 NaN 占位）。
        OSError: 输出目录/文件写入失败。
    Notes:
        * 重采样：``Nconf>=2`` 时固定 ``jack=True`` 与 ``seed=0`` 调
          ``shared_resampling_indices`` 生成 delete-one 索引；每 z 拟合
          ``Nsample=Nconf`` 个 jackknife 样本。``Nconf<2`` 时
          ``indices=None``、ratio 全 NaN、状态直接失败但不抛错，仍落盘
          NaN/状态产物。
        * 拟合参数/状态：``FitParams(p0=dict(p0), dt_start=..., dt_end=...,
          svdcut=1e-6, jacobian=model_ratio_jacobian)``；每 z 构造
          ``sub_sample`` ``(Nsample, Ndata)``（列 ``x_coor`` 的 (dt,dtau)），
          调 ``_fitter.fit`` 后经 ``covariance_effective_rank`` /
          ``covariance_sample_rank`` / ``fit_identifiability`` /
          ``fit_status_from_samples`` 分类；只有
          ``identifiable``/``prior_constrained`` 才把 lsqfit 报告对象
          格式化进文本。注意 ``fit_identifiability`` 调用未传
          ``has_prior``（默认 False），而 ``fit_status_from_samples``
          传入 ``failure_reason``。
        * 状态聚合：每通道逐 z 用 ``aggregate_fit_statuses`` 聚合成
          channel status/reason；两通道（proton/pion）再聚合一次写入
          ``fit_status``/``fit_reason`` 与 summary npz/report；
          ``effective_rank_by_channel``/``sample_rank_by_channel`` 是各
          z 的最小值。输出 npz 同时保存逐通道文件和汇总
          ``0_fit_data.npz``，report 文本 ``1_fit_report[_channel].txt``。
        * 历史 legacy：汇总 npz 额外把 proton 的 ``c0,c1,dE,chi2``、
          ``fit_status_by_z``、``fit_reason_by_z``、``effective_rank``、
          ``sample_rank`` 以无后缀键写入（``legacy_channel='proton'``），
          并附审计字段 ``conf_ids``、``bootstrap_indices``、
          ``resampling_kind='jackknife'``、``resampling_index_sha256``
          （None 时为 ``'none'``）。
        * 绘图：两通道拟合循环结束后统一调用 ``_plot_disconnected``；
          仅状态为 identifiable/prior_constrained 的通道会出图（c0/chi2/
          ratio），否则记录跳过。所有图/表/数组均写在第 5 步之后才
          返回；函数本身返回 ``ch_results``。
        * 本函数只做固定双通道 ``[('proton','corr_pp','proton'),
          ('pion','corr_pion','pion')]``，不含 TMD/b⊥ 扩展；TMD 版本在
          ``_tmd_ratio.run_disconnected_tmd_ratio`` 中复用本模块基元。
    """
    from ._fitter import (FitParams, covariance_effective_rank,
                          covariance_sample_rank, fit, fit_identifiability)

    if p0 is None:
        p0 = {"c0": 0.6, "c1": -2, "dE": 1}

    Nconf = len(conf_ids)
    Nsample = Nconf
    jack = True
    out_dir = os.path.join(run_dir, 'analysis', 'disconnected')
    os.makedirs(out_dir, exist_ok=True)

    channels = [('proton', 'corr_pp', 'proton'), ('pion', 'corr_pion', 'pion')]
    ch_results = {}
    channel_reports = {}

    for ch_key, k2, had_name in channels:
        logger(f"\n  Channel: {had_name} at Pz=2")

        key2 = f'{k2}_P{target_momentum[-1]}'
        _corr = np.stack([np.asarray(corr_2pt_all[cid][key2]) for cid in conf_ids])
        if _corr.ndim != 3:
            raise ValueError(
                "physical disconnected analysis requires source-resolved C2 "
                f"with shape (Nconf,source,dt); got {_corr.shape}")
        if _corr.shape[1] != NT or _corr.shape[2] < dt_max:
            raise ValueError(
                "source-resolved C2 must have shape (Nconf,NT,dt>=dt_max)")
        if np.max(np.abs(_corr.imag), initial=0.0) > 1e-12 * max(
                1.0, float(np.max(np.abs(_corr.real)))):
            raise ValueError("C2 contains a material imaginary component")
        # 仅保留实数 C2 且截取到 dt_max；显著虚部已在上方拒绝。
        _corr = np.asarray(_corr.real[:, :, :dt_max], dtype=np.float64)
        # OPE combined：(Nconf, Nz, Nt) → (Nconf, tau, z)
        _ope = np.stack([np.real(ope_all[cid]['combined']) for cid in conf_ids])
        _ope = _ope.transpose(0, 2, 1)

        # 对每个源时 ti 将 OPE 沿时间轴平移 -ti，取前 dt_max 个相对时间：
        # _ope_rel[conf, source, dtau, z]（与 _corr[conf, source, dt] 对齐）。
        _ope_rel = np.zeros((Nconf, NT, dt_max, NX), dtype=np.float64)
        for ti in range(NT):
            ope_shift = np.roll(_ope, -ti, axis=1)
            _ope_rel[:, ti, :, :] = ope_shift[:, :dt_max, :]

        if Nconf < 2:
            # 单组态无法 delete-one jackknife：ratio 占位全 NaN，后续拟合全部失败。
            indices = None
            ratio = np.full((1, dt_max, dt_max, NX), np.nan)
            ratio_original = ratio[0]
        else:
            # 共享 delete-one 索引：每 replica 留去一个组态；central 用全组态单行索引。
            indices = shared_resampling_indices(
                Nconf, jack, Nsample=Nsample, seed=0)
            ratio = ensemble_covariance_ratio(
                _corr, _ope_rel, indices=indices).real
            ratio_original = ensemble_covariance_ratio(
                _corr, _ope_rel,
                indices=np.arange(Nconf, dtype=np.int64)[None, :])[0].real
        np.save(os.path.join(out_dir, f'ratio_{had_name}_P{target_momentum[-1]}.npy'),
                ratio)
        np.save(
            os.path.join(
                out_dir,
                f'ratio_original_{had_name}_P{target_momentum[-1]}.npy'),
            ratio_original)

        # 逐 z 相关拟合：τ 窗对每个 dt 左右各留 front/back 个插入点。
        front_remove = cut // 2
        back_remove = cut - front_remove
        x_coor = [(dt, dtau)
                  for dt in range(dt_start, dt_end + 1)
                  for dtau in range(front_remove, dt - back_remove + 1)]
        Ndata = len(x_coor)

        para_c0 = np.full((Nsample, NX), np.nan)
        para_c1 = np.full((Nsample, NX), np.nan)
        para_dE = np.full((Nsample, NX), np.nan)
        chi2 = np.full((Nsample, NX), np.nan)
        fit_status_by_z = ["statistically_unidentifiable"] * NX
        # Serialize reasons only after all z points are classified; this
        # avoids truncating future practical-identifiability explanations.
        fit_reason_by_z = [""] * NX
        effective_rank_by_z = np.zeros(NX, dtype=np.int64)
        sample_rank_by_z = np.zeros(NX, dtype=np.int64)
        required_rank = len(p0)
        fitpa = FitParams(
            p0=dict(p0), dt_start=dt_start, dt_end=dt_end,
            svdcut=1.0e-6, jacobian=model_ratio_jacobian)

        report_lines = [
            "=" * 70,
            f"  Fit Report: {had_name}, Pz={target_momentum[-1]}, Nconf={Nconf}",
            "=" * 70,
            f"  t_sep range : [{dt_start}, {dt_end}]",
            f"  cut         : {cut}",
            f"  Nsample     : {Nsample}",
            f"  jackknife   : {jack}",
            "=" * 70, "",
        ]

        for _z in range(NX):
            sub_sample = np.zeros((Nsample, Ndata))
            for i, (dt, dtau) in enumerate(x_coor):
                sub_sample[:, i] = ratio[:, dt, dtau, _z]
            _fit_result = {
                name: np.full(Nsample, np.nan)
                for name in list(p0) + ["chi2"]
            }
            if Nconf < 2:
                # 无 jackknife 协方差：状态直接归类失败，不把 NaN 当结果。
                cov = np.zeros((Ndata, Ndata), dtype=np.float64)
                cond = np.inf
                effective_rank = 0
                sample_rank = 0
                _last_fit = None
                gate_reason = (
                    f"Nconf={Nconf} cannot support delete-one jackknife "
                    "covariance")
                fit_status, fit_reason, _ = fit_status_from_samples(
                    _fit_result, _last_fit, failure_reason=gate_reason)
            else:
                # 逐样本 lsqfit 拟合；返回 (fit_result,cov,cond,last_fit_info)。
                _fit_result, cov, cond, _last_fit = fit(
                    sub_sample, x_coor, model_ratio, fitpa,
                    jackknife=jack)
                # 可辨识性两级门：协方差有效秩/样本秩，再合并 fit 的状态标注。
                effective_rank = covariance_effective_rank(
                    cov, svdcut=fitpa.svdcut)
                sample_rank = covariance_sample_rank(cov)
                gate_ok, gate_reason = fit_identifiability(
                    Ndata, required_rank, effective_rank,
                    sample_rank=sample_rank)
                fit_status, fit_reason, _ = fit_status_from_samples(
                    _fit_result, _last_fit,
                    failure_reason=None if gate_ok else gate_reason)
            para_c0[:, _z] = _fit_result["c0"]
            para_c1[:, _z] = _fit_result["c1"]
            para_dE[:, _z] = _fit_result["dE"]
            chi2[:, _z] = _fit_result["chi2"]
            fit_status_by_z[_z] = fit_status
            fit_reason_by_z[_z] = fit_reason
            effective_rank_by_z[_z] = effective_rank
            sample_rank_by_z[_z] = sample_rank
            report_lines += [f"z = {_z}", "-" * 56,
                             f"condition number = {cond:.3g}",
                             f"fit status = {fit_status}",
                             f"effective covariance rank = {effective_rank}",
                             f"sample covariance rank = {sample_rank}",
                             f"required parameter rank = {required_rank}", ""]

            if fit_status not in ("identifiable", "prior_constrained"):
                report_lines += [f"fit skipped: {fit_reason}", ""]
                continue

            if _last_fit is not None:
                report_lines.append(_last_fit.format(maxline=True))

            report_lines += ["", ""]

        channel_fit_status, channel_fit_reason = aggregate_fit_statuses(
            fit_status_by_z, fit_reason_by_z)
        ch_results[had_name] = {
            'ratio': ratio, 'c0': para_c0, 'c1': para_c1,
            'dE': para_dE, 'chi2': chi2,
            'fit_status': channel_fit_status,
            'fit_status_by_z': fit_status_by_z,
            'fit_reason': channel_fit_reason,
            'fit_reason_by_z': np.asarray(fit_reason_by_z),
            'effective_rank_by_z': effective_rank_by_z,
            'sample_rank_by_z': sample_rank_by_z,
            'required_rank': required_rank,
            'ratio_original': ratio_original,
            'bootstrap_indices': indices,
            'resampling_index_sha256': (
                None if indices is None else hashlib.sha256(
                    np.asarray(indices, dtype='<i8').tobytes(order='C')
                ).hexdigest()),
        }
        channel_reports[had_name] = report_lines

    # 两个 channel 必须在独立产物中保存；aggregate 只在循环结束后生成一次，
    # 从而不会被后续 pion 迭代覆盖 proton 的结果或报告。
    # 先对各通道逐 z 状态做保守聚合，再对 proton/pion 两通道聚合；
    # *_by_channel / 条件数等取每通道各 z 的最小秩作为诊断门槛参考。
    channel_statuses = [result['fit_status'] for result in ch_results.values()]
    channel_reasons = [result['fit_reason'] for result in ch_results.values()]
    aggregate_status, aggregate_reason = aggregate_fit_statuses(
        channel_statuses, channel_reasons)
    channel_names = list(ch_results)
    channel_status_array = np.asarray(channel_statuses)
    channel_reason_array = np.asarray(channel_reasons)
    effective_rank_array = np.asarray(
        [ch_results[name]['effective_rank_by_z'].min()
         for name in channel_names], dtype=np.int64)
    sample_rank_array = np.asarray(
        [ch_results[name]['sample_rank_by_z'].min()
         for name in channel_names], dtype=np.int64)

    aggregate_report_lines = [
        "=" * 70,
        "  Disconnected Aggregate Fit Report",
        "=" * 70,
        f"  aggregate fit status = {aggregate_status}",
        f"  aggregate fit reason = {aggregate_reason}",
        f"  channels = {', '.join(channel_names)}",
        "=" * 70, "",
    ]
    aggregate_payload = {
        "fit_status": np.asarray(aggregate_status),
        "fit_reason": np.asarray(aggregate_reason),
        "fit_status_by_channel": channel_status_array,
        "fit_reason_by_channel": channel_reason_array,
        "effective_rank_by_channel": effective_rank_array,
        "sample_rank_by_channel": sample_rank_array,
        "required_rank": np.asarray(required_rank, dtype=np.int64),
        "channel_names": np.asarray(channel_names, dtype="<U32"),
    }
    for had_name in channel_names:
        result = ch_results[had_name]
        aggregate_report_lines += [
            f"channel = {had_name}", "-" * 56,
            f"fit status = {result['fit_status']}",
            f"fit reason = {result['fit_reason']}", "",
            "effective covariance rank = "
            f"{result['effective_rank_by_z'].min()} (minimum over z)",
            "sample covariance rank = "
            f"{result['sample_rank_by_z'].min()} (minimum over z)",
            f"required parameter rank = {required_rank}", "",
        ]
        for name in ("c0", "c1", "dE", "chi2"):
            aggregate_payload[f"{name}_{had_name}"] = result[name]

        # Keep the historical unqualified keys as an explicitly documented
        # proton view for pipeline/report readers that predate channel files.
        # （兼容旧 pipeline/report 读取者：无后缀键明确以 proton 为视图。）
        if had_name == "proton":
            for name in ("c0", "c1", "dE", "chi2"):
                aggregate_payload[name] = result[name]
            aggregate_payload["fit_status_by_z"] = result["fit_status_by_z"]
            aggregate_payload["fit_reason_by_z"] = result["fit_reason_by_z"]
            aggregate_payload["effective_rank"] = result[
                "effective_rank_by_z"]
            aggregate_payload["sample_rank"] = result["sample_rank_by_z"]
            aggregate_payload["legacy_channel"] = np.asarray("proton")

        channel_payload = {
            name: result[name] for name in ("c0", "c1", "dE", "chi2")
        }
        channel_payload.update({
            "fit_status": np.asarray(result["fit_status"]),
            "fit_status_by_z": result["fit_status_by_z"],
            "fit_reason": np.asarray(result["fit_reason"]),
            "fit_reason_by_z": result["fit_reason_by_z"],
            "effective_rank": result["effective_rank_by_z"],
            "sample_rank": result["sample_rank_by_z"],
            "required_rank": np.asarray(required_rank, dtype=np.int64),
            "channel": np.asarray(had_name),
            "ratio_original": result["ratio_original"],
            "bootstrap_indices": (
                np.asarray([], dtype=np.int64)
                if result["bootstrap_indices"] is None
                else np.asarray(result["bootstrap_indices"], dtype=np.int64)),
            "conf_ids": np.asarray(conf_ids, dtype=np.int64),
            "resampling_kind": np.asarray("jackknife" if jack else "bootstrap"),
            "resampling_index_sha256": np.asarray(
                "none" if result["resampling_index_sha256"] is None
                else result["resampling_index_sha256"]),
        })
        data_path = os.path.join(out_dir, f"0_fit_data_{had_name}.npz")
        report_path = os.path.join(out_dir, f"1_fit_report_{had_name}.txt")
        np.savez(data_path, **channel_payload)
        channel_report = list(channel_reports[had_name])
        channel_report += [
            f"aggregate fit status = {aggregate_status}",
            f"aggregate fit reason = {aggregate_reason}", "",
        ]
        with open(report_path, "w") as f:
            f.write("\n".join(channel_report))
        result["fit_data_path"] = data_path
        result["fit_report_path"] = report_path
        result["aggregate_fit_status"] = aggregate_status
        result["aggregate_fit_reason"] = aggregate_reason

    aggregate_payload["effective_rank"] = np.asarray(
        effective_rank_array.min(), dtype=np.int64)
    aggregate_payload["sample_rank"] = np.asarray(
        sample_rank_array.min(), dtype=np.int64)
    np.savez(os.path.join(out_dir, "0_fit_data.npz"), **aggregate_payload)
    with open(os.path.join(out_dir, "1_fit_report.txt"), "w") as f:
        f.write("\n".join(aggregate_report_lines))
    logger(f"  Saved per-channel ratio + fit and aggregate status to {out_dir}")

    # ── 绘图（code_1.py 风格：ratio/c0/chi2，与 analyze.py 一致）──
    # 各通道结果已写入 fit_data_path/fit_report_path；这里仅在状态可辨识时保存图。
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for had_name, res in ch_results.items():
        _plot_disconnected(had_name, res, out_dir, logger)
    return ch_results


def _plot_disconnected(had_name, res, out_dir, logger=print):
    """code_1.py 风格图：ratio.png（逐 z）、c0.png、chi2.png。

    Args:
        had_name: 通道名（``'proton'``/``'pion'``），用于图题与文件
            命名（``c0_{had_name}.png`` 等）。
        res: ``run_disconnected_ratio`` 的通道结果字典，至少含
            ``ratio``（形状 ``(Nsample, dt_max, dtau_max, NX)``）、
            ``c0``/``c1``/``dE``/``chi2``（形状 ``(Nsample, NX)`` 或
            ``(Nsample, ...)``）、``fit_status``、``fit_reason``。
        out_dir: 输出目录（已存在或由调用方创建；本函数不 ``makedirs``）。
        logger: 日志函数，默认 ``print``。
    Returns:
        None（只在 fit_status 为 ``identifiable`` 或
        ``prior_constrained`` 时保存三张 png：``c0_{had}.png``、
        ``chi2_{had}.png``、``ratio_{had}.png``；否则仅记录跳过日志并
        直接返回，不创建文件）。
    Raises:
        OSError: 目录不可写/保存失败。
        其它由 matplotlib/numpy 抛出的异常（如数据形状不合法、NX=0
        使子图网格异常）。
    Notes:
        * 绘图前检查 fit_status：非可辨识/prior 状态直接跳过全部图，
          避免把失败拟合渲染成看似物理的曲线。
        * c0 图：横轴 z（``0..NX-1``），``para_c0.mean(0)`` ±
          ``sem(para_c0, True)``（按 jackknife 误差重标定；虽然本函数
          固定用 True，若实际 Nsample 非 Nconf 会被按 nsample 处理）；
          chi2 图：横轴 z，散点 ``chi2.mean(0)``（注意轴标签写
          ``chi2/dof``，但源码直接绘制传入的 chi2 样本均值，未再除
          dof），纵轴限 ``[0,2]``、水平参考 1。
        * ratio 图：选 z ∈ {0,6,12,18}∩[0,NX)，每 z 一个子图，叠加
          ``dt=8,10,12,14`` 的 ``R(dt, tau, z)`` 均值误差棒（横轴
          ``tau - dt/2``，误差为 ``sem(ratio[:,dt,:dt+1,z], True)``）；
          子图布局 2 列，行数向上取整；超过 dt_max-1 的 dt 跳过。
        * 该函数不写 npz/txt，只写图；文本报告与 npz 由
          ``run_disconnected_ratio`` 在此之前完成。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fit_status = str(res.get("fit_status", "unavailable"))
    # 失败/部分可辨识的拟合不绘图，避免把噪声平台伪装为物理结果。
    if fit_status not in ("identifiable", "prior_constrained"):
        logger(
            f"  {had_name} fit plots skipped: status={fit_status}; "
            f"reason={res.get('fit_reason', 'fit status unavailable')}"
        )
        return

    ratio = res['ratio']              # (Nsample, dt, dtau, z)
    para_c0, para_c1 = res['c0'], res['c1']
    chi2 = res['chi2']
    rm = ratio.mean(0); re_ = sem(ratio, True)

    # c0 vs z：横轴 z，误差为逐 z 样本 sem（jackknife=True）。
    z_list = list(range(rm.shape[-1]))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(z_list, para_c0.mean(0), yerr=sem(para_c0, True), fmt='x-',
                label='c0(z)')
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xlabel('z')
    ax.set_ylabel('c0')
    ax.set_title(f'{had_name}: c0 vs z (disconnected ratio fit)')
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'c0_{had_name}.png'), dpi=150)
    plt.close(fig)

    # chi2/dof vs z（源码直接绘制 chi2 样本均值，未再除 dof；轴标签沿用 chi2/dof）。
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(z_list, chi2.mean(0), s=30)
    ax.axhline(1.0, color='orange', ls='--')
    ax.set_xlabel('z'); ax.set_ylabel('chi2/dof'); ax.set_ylim(0, 2)
    ax.set_title(f'{had_name}: chi2/dof vs z')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'chi2_{had_name}.png'), dpi=150)
    plt.close(fig)

    # ratio(dt,dtau,z) 若干 z：每个 z 子图叠加 dt=8/10/12/14，横轴 tau - dt/2。
    zs = [0, 6, 12, 18]
    zs = [z for z in zs if z < rm.shape[-1]]
    nrow = (len(zs) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(12, 4 * nrow), squeeze=False)
    for k, z in enumerate(zs):
        ax = axes[k // 2][k % 2]
        for dt in [8, 10, 12, 14]:
            if dt >= rm.shape[0]:
                continue
            tau = np.arange(dt + 1)
            xv = tau - dt / 2
            yv = rm[dt, :dt + 1, z]
            ye = re_[dt, :dt + 1, z]
            ax.errorbar(xv, yv, yerr=ye, fmt='x', capsize=0, label=f'dt={dt}')
        ax.set_xlabel('tau - t_sep/2'); ax.set_ylabel('R')
        ax.set_title(f'z={z}, c0={para_c0[:, z].mean():.3f}')
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f'{had_name}: Disconnected ratio R(dt,dtau,z), Pz=2')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'ratio_{had_name}.png'), dpi=150)
    plt.close(fig)
    logger(f"  Plots saved to {out_dir}")
