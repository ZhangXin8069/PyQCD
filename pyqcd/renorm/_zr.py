"""
自重整化因子 Z_R：全局参数化与拟合（移植 zengch fit_zr_new.py 核心逻辑）。

本模块在 PyQCD 物理链中的定位
----------------------------
这是 ``pyqcd.renorm`` 的**自重整化 Z_R 建模、数据预处理与全局/逐样本拟合
层**：接收 ``hB(z, Pz=0)``（或 c0 归一化数据），构造 Z_R 参数化与 χ² 代价
函数，提供 iminuit/scipy 全局拟合、bootstrap 协方差、逐样本重拟合误差环。
它上承 ``_hybrid``（需要 Z_R 做长距自重整化与锚点 η_s），是混合方案中
长距非微扰部分的核心；不直接读集群文件，数据由调用方以 dict/数组传入。

物理背景与公式
--------------
对应 arXiv:2510.17758 Eq.(3)-(8) 的混合方案自重整化：

    hB(z, Pz=0) 在短距离 (z ≤ z₁) 由 NLO MS-bar 因子 Z_MS 控制；
    长距离 (z > z₁) 由非微扰节点参数 g₁..g₁₄ 描述（th_hB 的分段 B(z)）。

    Z_R(z, a, μ) = exp[ k·z/(a·ln(aΛ)) + ½ln(1 + d/ln(aΛ))²
                       + 5C_A/(3b₀)·ln(ln(1/(aΛ))/ln(μ/Λ))
                       + (m₀ + m₂a²)·z + f·a + f₂·a² ]

其中线性发散项 k·z/a 为梯度流（或 Wilson 线）重整化所需的发散抵消，
对数重求和项对应 MS-bar 窗口。本模块把参数化函数与拟合代价函数做成
纯函数库（不依赖集群数据路径），数据由调用方以 dict 形式传入。

关键约定
--------
- **单位**：``z`` 一律以 fm 输入，内部 ``z_gev = z_fm / fm_to_GeV``
  （遗留 0.197 GeV·fm）；``a``（格距）以 GeV⁻¹ 输入（``a_fm / 0.197``），
  ``μ``/``Λ_QCD``/``mπ`` 类参数以 GeV。换算不一致会改变所有对数与
  k·z/(a ln(aΛ)) 项，必须保持。
- **耦合口径**：``Z_MS`` 与 ``th_hB`` 使用 ``A_s_run(mu)*CA``，其中
  ``A_s_run = α_s/(4π)``（zengch 惯例），所以
  ``Z_MS = 1 + A_s·C_A·[(5/3)ln(z²μ²/(4e^{−2γ_E})) + 3]``（等价于
  ``α_s C_A/(4π)[...]``）。若替换为真耦合必须显式乘 4π。
- **参数向量**（21 维）：``par_set = (k, d, m0, m2, Λ_QCD, g1..g14, f1, f2)``；
  其中 ``par_set[:19]`` 为 19 个 Z_R 参数，``par_set[19:]`` 为离散化修正
  (f1,f2)。``th_hB`` 拆包 ``par_g_set=(k,d,m0,m2,Λ,g...)`` 与 ``f_set=(f1,f2)``。
- **默认拟合自由度**：iminuit 路径固定 ``f1, f2, m2``（``m.fixed[...] = True``），
  并对 ``k,d,m0,m2`` 与 Λ 设置边界；scipy Nelder–Mead 回退路径直接用全参数
  初值（无边界/无固定，行为与 iminuit 不同，报告需注明使用路径）。
- **z₁ 分界**：``z1_fm=0.301``，短距条件为 ``z_gev <= z1_gev``（<=）；
  短距加 ``ln(1 + ms_pref·(...)) + (m0+m2 a²)z``，长距加 ``g1..g14``
  前 ``N_long`` 个节点参数（按节点顺序取，不是固定 14 个；若长距节点数
  超过 14 会索引不足报错，这是原版行为）。
- **数据形状**：逐样本数据 ``loghB_samples`` 为 ``(nz, nsample)``；
  ``ZRDataset.loghB`` 为均值向量，``c_inv`` 为 ``(nz, nz)`` 协方差逆；
  ``kind`` 记录构建方式（``'boot'``/``'diag'``/``'precomputed'``）。
- **协方差**：``boot_covariance`` 对样本轴有放回重采样 ``n_rep`` 次，算
  bootstrap 协方差（``np.cov(replicates, rowvar=False)``）；``prepare_zr_dataset``
  的 boot 路径再取 ``pinv``（防奇异），diag 路径用样本方差对角逆并要求
  方差严格正（零方差报错，不设数值地板）。

公开 API 一览
-------------
- ``ZRDataset``：冻结 dataclass 数据集（z/loghB/c_inv/a + 缓存样本/协方差/
  kind），支持属性索引、``as_dict``/``to_dict``、``sample_view`` 与
  ``n_point/n_points/n_sample``。
- ``Z_MS(z_gev, mu)``：NLO MS-bar 因子。
- ``A_s_run(mu, Lambda_QCD=0.23, nf=3.0)``：``α_s/(4π)`` 包装。
- ``th_hB(z_, a_, mu_, par_g_set, f_set, z1_fm=0.301)``：分段对数 hB 模型。
- ``th_ZR(z_, a_, mu_, k, d, m0, m2, lambda_qcd, f_set)``：Z_R 指数参数化。
- ``cost_function(...)``：单系综 χ²（旧式数值/ZRDataset 两入口）。
- ``cost_function_all(par_set, datasets, mu_)``：多系综联合 χ²/dof。
- ``build_hB_dataset(c0_zx, z_fm, z_grid_new=None)``：c0 → z₀ 归一化 + 插值。
- ``boot_covariance(samples, n_rep=200, seed=0)``：bootstrap 协方差。
- ``prepare_zr_dataset`` / ``prepare_zr_datasets`` / ``make_zr_dataset``：
  数据集规范化/批量/字典输出。
- ``fit_ZR(par_ini, datasets, mu_, use_iminuit=True)``：全局拟合。
- ``fit_ZR_samples(par_ini, dataset_samples, mu_, use_iminuit=True)``：
  逐样本重拟合环。
- ``summarize_ZR_samples(rows)``：逐样本参数分布汇总。

数据流 / 上下游依赖
-------------------
- 上游：``numpy``、``scipy.interpolate.interp1d``（延迟）、
  ``scipy.optimize.minimize``、``iminuit``（可选，ImportError 回退）、
  ``_const.A_s/CA/gammaE/b0``、``_ensembles.fm_to_GeV``。
- 下游：``_hybrid.hR_z_Pz/hR_x`` 需要 Z_R 数值数组；TMD/拟合工作流与
  契约测试调用拟合/数据构造；``_nnlo`` 的 D_Γ 口径与之对齐；``__init__``
  re-export 全部公开入口。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> ds = build_hB_dataset(c0_samples, z_fm, z_grid_new=z_new)
>>> dataset = make_zr_dataset(ds['loghB'], ds['z'], a_gev_inv, kind='boot')
>>> par = fit_ZR(par_ini, [dataset], mu_=2.0)
>>> rows = fit_ZR_samples(par_ini, [dataset_with_samples], mu_=2.0)
>>> summary = summarize_ZR_samples(rows)

注意事项 / 设计边界
-------------------
- **兼容入口**：``cost_function`` 同时支持旧式六参数调用
  ``cost_function(z, hb, c_inv, a, mu, par_set)`` 与数据集式
  ``cost_function(dataset, mu, par_set)`` / 关键字形式；混合传参会抛
  ``TypeError``。不要新增不兼容签名。
- **逐样本重拟合的鲁棒性**：``fit_ZR_samples`` 对单个坏样本捕获所有
  异常，打印提示并以全 NaN 行继续（防止一个样本中断整环）；``n_rep`` 取
  各系综最小样本数（原版取首个系综，此处更稳健，是明确偏离点）。
- **NaN 载荷与类型**：``ZRDataset.as_dict(include_cache=False)`` 默认只给
  历史四字段（z/loghB/c_inv/a），隐藏 samples/cov/kind，以兼容旧接口；
  需要缓存时显式 ``include_cache=True``。``ZRDataset`` 是 frozen dataclass，
  不可原地改字段；``sample_view`` 返回新对象共享 c_inv。
- **输入校验**：``build_hB_dataset`` 要求 ``z_fm[0]==0``、严格递增、c0 有限
  非空；插值后 hB 必须有限正（会拒绝跨零插值）。``cost_function`` 的
  ``_cost_function_prepared`` 对负 χ² 只容忍舍入级（相对 scale 1e-10），
  否则返回 inf；非有限差返回 inf。
- **性能/依赖**：boot 协方差用 ``np.linalg.pinv``；逐样本环每个样本重跑
  完整最小化，计算量 O(n_sample·cost)，且 ``use_iminuit`` 走 Minuit
  需显式安装，否则回退 scipy。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ._const import A_s, CA, gammaE, b0
from ._ensembles import fm_to_GeV


_B0_NF3 = b0(3.0)
_MS_BAR_DENOM = 4.0 * np.exp(-2.0 * gammaE)


@dataclass(frozen=True)
class ZRDataset:
    """Z_R 拟合用的单系综数据对象。

    ``loghB_samples`` 保留逐样本矩阵；``loghB``、``cov``、``c_inv`` 是由
    全样本一次性准备出的均值、协方差及其伪逆/对角逆，供全局拟合和
    逐样本重拟合复用。
    """

    z: np.ndarray
    loghB: np.ndarray
    c_inv: np.ndarray
    a: float
    loghB_samples: np.ndarray | None = None
    cov: np.ndarray | None = None
    kind: str = "precomputed"

    @property
    def n_point(self):
        """z 节点数 ``nz``（``self.z.shape[0]``），用于 χ² 与有效自由度计数。"""
        return int(self.z.shape[0])

    @property
    def n_points(self):
        """``n_point`` 的历史别名（原版字段名复数形式），便于旧代码读取。"""
        return self.n_point

    @property
    def n_sample(self):
        """bootstrap/jackknife 样本列数；无样本矩阵或非二维时返回 0。"""
        if self.loghB_samples is None or self.loghB_samples.ndim < 2:
            return 0
        return int(self.loghB_samples.shape[1])

    def __getitem__(self, key):
        """属性式字典访问兼容：``ds['loghB'] == ds.loghB``（未知键抛 AttributeError）。"""
        return getattr(self, key)

    def as_dict(self, include_cache=False):
        """返回旧接口使用的 dict；默认只给出历史四字段。

        参数
        ----
        include_cache : bool, 默认 False
            为 False 时仅返回 ``{'z': self.z, 'loghB': self.loghB,
            'c_inv': self.c_inv, 'a': self.a}``（历史旧接口契约，避免下游
            看到额外键）；为 True 额外加入 ``loghB_samples/cov/kind``。
        返回
        ----
        dict：值直接引用内部数组（未拷贝），调用方不应就地修改共享数组。
        """
        data = {
            "z": self.z,
            "loghB": self.loghB,
            "c_inv": self.c_inv,
            "a": self.a,
        }
        if include_cache:
            data.update({
                "loghB_samples": self.loghB_samples,
                "cov": self.cov,
                "kind": self.kind,
            })
        return data

    def to_dict(self, include_cache=False):
        """``as_dict`` 的别名（原版接口命名），参数与返回同 ``as_dict``。"""
        return self.as_dict(include_cache=include_cache)

    def sample_view(self, sample_i):
        """用第 ``sample_i`` 个样本替代均值，复用同一个 ``c_inv``。

        参数
        ----
        sample_i : int
            bootstrap/jackknife 样本列索引（0-based）。

        返回
        ----
        新的 ``ZRDataset``：``loghB = self.loghB_samples[:, sample_i]``，
        ``c_inv``/``a``/``cov``/``kind`` 与原对象共享，``loghB_samples``
        置 ``None``（防止在视图内再次取样本）。

        异常
        ----
        ValueError: 对象不含 ``loghB_samples``（无法取样本视图）；索引越界
            由 NumPy 抛 ``IndexError``。
        """
        if self.loghB_samples is None:
            raise ValueError("ZRDataset 不含 loghB_samples，无法逐样本取视图")
        return ZRDataset(
            z=self.z,
            loghB=self.loghB_samples[:, sample_i],
            c_inv=self.c_inv,
            a=self.a,
            loghB_samples=None,
            cov=self.cov,
            kind=self.kind,
        )


def Z_MS(z_gev, mu):
    """NLO MS-bar 重整化因子（z 单位 GeV⁻¹，μ 单位 GeV）。

    Z_MS = 1 + α_s·C_A/(4π)·[ (5/3)·ln( z²μ² / (4e^{−2γ_E}) ) + 3 ]

    参数
    ----
    z_gev : array_like | float
        坐标空间距离，单位 GeV⁻¹；支持数组（返回同形 ndarray）。
    mu : float
        重整化标度（GeV），提供给 ``A_s_run(mu)*CA`` 的一圈 α_s。

    返回
    ----
    与 z_gev 同形（float64）的 ``Z_MS``；对数内 ``z²μ²`` 与
    ``4e^{−2γ_E}`` 同量纲。z=0 时对数发散（-inf），不应把局域点传入。
    实现中 ``A_s_run(mu)*CA`` 即 ``α_s C_A/(4π)``。

    异常
    ----
    ValueError: mu 非有限/定义域外（由 ``A_s_run`` 抛）；z_gev 无法转数组。
    """
    # A_s ≡ α_s/(4π)（zengch 惯例）。
    z_gev = np.asarray(z_gev, dtype=float)
    alpha_s = A_s_run(mu) * CA
    return 1.0 + alpha_s * (
        5.0 / 3.0 * np.log((z_gev ** 2 * mu ** 2) / _MS_BAR_DENOM) + 3.0
    )


def A_s_run(mu, Lambda_QCD=0.23, nf=3.0):
    """α_s/(4π) 1 圈运行耦合（zengch constant.py 的 A_s 语义）。

    等价于 ``_const.A_s(mu, Lambda_QCD, nf)``：返回 ``α_s(mu)/(4π)``；
    参数/定义域校验（拒 bool、μ>Λ>0、b0>0）由 ``_const.A_s`` 执行。
    """
    return A_s(mu, Lambda_QCD, nf)


def th_hB(z_, a_, mu_, par_g_set, f_set, z1_fm=0.301):
    """对数 hB(z) 的理论参数化（Eq.7）：分段——z ≤ z₁ 用 Z_MS + 质量项，
    z > z₁ 用非微扰节点 g₁..g₁₄。

    Args:
        z_:   z 数组（fm）
        a_:   格距（GeV⁻¹）
        mu_:  重整化标度（GeV）
        par_g_set: (k, d, m0, m2, Lambda_QCD, g1..g14)
        f_set: (f1, f2) 离散化修正系数
    Returns:
        log hB，形状与 z_ 相同。

    Raises:
        ValueError: ``z_`` 无法转 float 数组/含非有限值；Λ 非正导致对数
            定义域错误（代码未显式拦截，NumPy 会给出 nan/inf）；长距节点
            数超过 g_params 长度时索引报错。

    Notes:
        - 参数 ``par_g_set`` 必须至少含 5 个标量（k,d,m0,m2,Λ）后接 g 节点；
          ``f_set`` 必须可转成长度 2 的数组（用于 f1·a + f2·a²）。
        - 分段项：``log_hb = k z/(a ln(aΛ)) + 5C_A/(3b0) ln(ln(1/(aΛ))/ln(μ/Λ))
          + ½ ln((1+d/ln(aΛ))²) + f1 a + f2 a²`` 为公共背景；短距再叠加
          ``ln(1 + ms_pref·[(5/3)ln(z²μ²/(4e^{−2γ_E})) + 3]) + (m0+m2a²)z``，
          其中 ``ms_pref=A_s_run(mu)*CA``；长距叠加
          ``g_params[:n_long]`` 逐个节点。
        - 公共项中的 ``ln((1+d/ln(aΛ))²)/2`` 是 d 重求和的对数形式；
          ``5C_A/(3b0)`` 中 b0 取冻结的 ``b0(3.0)=9``（``_B0_NF3``），
          不随外部 nf 变化。
    """
    z_set_new_gev = np.asarray(z_, dtype=float) / fm_to_GeV
    k, d, m0, m2, lambda_qcd, *g_params = par_g_set
    g_params = np.asarray(g_params, dtype=float)
    a_sq = a_ ** 2.0
    f_set_arr = np.asarray(f_set, dtype=float)
    log_a_lambda = np.log(a_ * lambda_qcd)
    log_mu_lambda = np.log(mu_ / lambda_qcd)
    log_inv_a_lambda = -log_a_lambda
    z1_gev = z1_fm / fm_to_GeV
    ms_pref = A_s_run(mu_) * CA
    mu_sq = mu_ ** 2.0

    # 公共背景：a 线性发散项 k z/(a ln(aΛ)) + 对数重求和 + d 的二次对数项
    # + 离散化 f1 a + f2 a²（f1/f2 为拟合参数）。
    log_hb = (k * z_set_new_gev) / (a_ * log_a_lambda)
    log_hb += 5.0 * CA / (3.0 * _B0_NF3) * np.log(log_inv_a_lambda / log_mu_lambda)
    log_hb += np.log((1.0 + d / log_a_lambda) ** 2.0) / 2.0
    log_hb += f_set_arr[0] * a_ + f_set_arr[1] * a_sq

    # 分段：z_gev ≤ z1_gev 用 NLO MS-bar 因子、质量项与一次 z 修正；
    # 长距节点逐个加非微扰参数 g_i（按输入顺序，不插值）。
    short_mask = z_set_new_gev <= z1_gev
    short_count = int(np.count_nonzero(short_mask))
    if short_count:
        z_short = z_set_new_gev[short_mask]
        log_hb[short_mask] += np.log(1.0 + ms_pref * (
            5.0 / 3.0 * np.log((z_short ** 2 * mu_sq) / _MS_BAR_DENOM) + 3.0
        )) + (m0 + m2 * a_sq) * z_short
    if short_count != z_set_new_gev.size:
        log_hb[~short_mask] += g_params[:z_set_new_gev.size - short_count]
    return log_hb


def th_ZR(z_, a_, mu_, k, d, m0, m2, lambda_qcd, f_set):
    """Z_R 的指数参数化（Eq.5）：exp(线性发散 + 质量平移 + 对数重求和 + 离散化)。

    Args:
        z_:   z 数组（fm）
        a_:   格距（GeV⁻¹）
        mu_:  重整化标度（GeV）
        k, d, m0, m2, lambda_qcd: 拟合参数
        f_set: (f1, f2)
    Returns:
        Z_R(z)，形状与 z_ 相同。

    Notes:
        - 指数内构造与 :func:`th_hB` 的公共背景相同，但用显式参数
          ``(k,d,m0,m2,lambda_qcd)`` 而非打包 par；并加入
          ``(m0+m2 a²)·z``（注意是连续 z 项，不是 th_hB 的短距分数形式）。
        - ``f_set`` 支持一维两元素 ``(f1,f2)`` 得标量修正 ``f1 a+f2a²``，
          也支持二维 ``(2, ...)`` 逐列/广播形状：代码
          ``np.sum(f_set_arr * np.array([a_, a_sq])[:, None], axis=0)``；
          这是原版为多样本/系数数组保留的写法，语义请按形状使用。
        - 未显式校验 z/参数有限性；Λ 或 a 非正会通过 log nan/inf 传播。
    """
    z_set_new_gev = np.asarray(z_, dtype=float) / fm_to_GeV
    a_sq = a_ ** 2.0
    f_set_arr = np.asarray(f_set, dtype=float)
    log_a_lambda = np.log(a_ * lambda_qcd)
    log_mu_lambda = np.log(mu_ / lambda_qcd)
    log_inv_a_lambda = -log_a_lambda

    log_hb = (k * z_set_new_gev) / (a_ * log_a_lambda)
    log_hb += 5.0 * CA / (3.0 * _B0_NF3) * np.log(log_inv_a_lambda / log_mu_lambda)
    log_hb += np.log((1.0 + d / log_a_lambda) ** 2.0) / 2.0
    log_hb += (m0 + m2 * a_sq) * z_set_new_gev
    if f_set_arr.ndim == 1:
        log_hb += f_set_arr[0] * a_ + f_set_arr[1] * a_sq
    else:
        log_hb += np.sum(f_set_arr * np.array([a_, a_sq])[:, None], axis=0)
    return np.exp(log_hb)


def _cost_function_core(z_set_, hb_data, c_inv, a_, mu_, par_g_set,
                        f_set, z1_fm=0.301):
    """旧式单系综 χ² 核心：数值 z/loghB + 显式参数，返回 χ²/N_data。

    参数：
    - z_set_：z 网格（fm）；hb_data：log hB 数据；
    - c_inv：协方差逆矩阵；a_：格距 GeV⁻¹；mu_：标度 GeV；
    - par_g_set：(k,d,m0,m2,Λ,g1..g14)；f_set：(f1,f2)。
    计算结果 ``del_hb = th_hB − hb_data``，χ² = delᵀ c_inv del；若 χ²
    非有限或 < -1e-10 返回 ``np.inf``（惩罚越界/非物理参数），否则 χ²/N。
    不校验输入形状/有限性（旧路径由调用方保证）。
    """
    data_num = len(z_set_)
    hb_th = th_hB(z_set_, a_, mu_, par_g_set, f_set, z1_fm)
    del_hb = hb_th - np.asarray(hb_data, dtype=float)
    chi2 = del_hb.T @ np.asarray(c_inv, dtype=float) @ del_hb
    if not np.isfinite(chi2) or chi2 < -1e-10:
        return np.inf
    return chi2 / data_num


def _cost_function_prepared(z_set_, hb_data, c_inv, a_, mu_, par_g_set,
                            f_set, z1_fm=0.301):
    """已准备数据（numpy 数组）的单系综 χ²/N_data，带有限性与负值容忍检查。

    与 ``_cost_function_core`` 同公式；额外在 ``del_hb`` 含非有限时返回 inf，
    并按残差幅度 scale 判断负二次型：仅容忍 ``chi2 >= -1e-10·max(1,scale)``
    （数值舍入），实质性负值意味着参数区域无效，返回 inf 供优化器远离。
    """
    data_num = len(z_set_)
    hb_th = th_hB(z_set_, a_, mu_, par_g_set, f_set, z1_fm)
    del_hb = hb_th - hb_data
    if not np.isfinite(del_hb).all():
        return np.inf
    chi2 = del_hb.T @ c_inv @ del_hb
    if not np.isfinite(chi2):
        return np.inf
    # Tiny negative roundoff is allowed; a material negative quadratic form
    # means the optimizer entered an invalid parameter region.
    scale = float(np.max(np.abs(del_hb), initial=0.0) ** 2)
    if chi2 < -1e-10 * max(1.0, scale):
        return np.inf
    return chi2 / data_num


def _cost_function_dataset(dataset, mu_, par_set, z1_fm=0.301):
    """数据集对象的单系综 χ²：拆 par_set[:19]/[19:] 并转调 prepared 核心。

    ``dataset.loghB`` 必须是一维均值向量，否则抛 ``ValueError``。
    """
    par_set = np.asarray(par_set, dtype=float)
    if dataset.loghB.ndim != 1:
        raise ValueError("cost_function 需要单系综一维 loghB")
    return _cost_function_prepared(
        dataset.z, dataset.loghB, dataset.c_inv, dataset.a, mu_,
        par_set[:19], par_set[19:], z1_fm,
    )


def cost_function(z_set_, hb_data=None, c_inv=None, a_=None, mu_=None,
                  par_set=None, z1_fm=0.301):
    """单系综 χ²（平均到每数据点）。

    兼容两种调用：
        1. 旧式数值路径：``cost_function(z, hb_data, c_inv, a, mu, par)``
        2. 新式数据对象：``cost_function(dataset_or_mapping, mu, par)``，
           其中 ``dataset_or_mapping`` 为 ``ZRDataset`` 或旧 mapping。

    Args:
        z_set_: z 数组（fm）
        hb_data: log hB 数据数组
        c_inv: 协方差逆矩阵
        a_: 格距（GeV⁻¹）
        mu_: 重整化标度（GeV）
        par_set: 前 19 个为 (k,d,m0,m2,Λ,g1..g14)，其余为 (f1,f2)

    Returns:
        float：χ²/N_data（旧式路径经 ``_cost_function_core``；数据集路径经
        ``_cost_function_prepared``）。非有限或越界负 χ² 返回 ``np.inf``。

    Raises:
        TypeError: 数据集形态参数个数/形式不匹配，或旧式调用缺六个数值参数；
            数据集对象 ``loghB`` 非一维时抛 ``ValueError``。

    Notes:
        数据集调用支持位置与关键字混合兼容：
        ``cost_function(ds, mu, par)``、``cost_function(ds, mu, par_set=par)``、
        ``cost_function(ds, hb_data=mu, c_inv=par)`` 以及
        ``cost_function(ds, mu_=mu, par_set=par)``；若同时传数值数组参数
        会明确报 TypeError，避免歧义。
    """
    if isinstance(z_set_, (ZRDataset, Mapping)):
        dataset = _coerce_zr_dataset(z_set_)
        if mu_ is None and par_set is None:
            if hb_data is None or c_inv is None or a_ is not None:
                raise TypeError(
                    "cost_function(dataset, mu_, par_set) 只接受两个尾随参数"
                )
            mu_, par_set = hb_data, c_inv
        elif (par_set is not None and mu_ is None
              and hb_data is not None and c_inv is None and a_ is None):
            mu_ = hb_data
        elif (mu_ is not None and par_set is None
              and hb_data is None and c_inv is not None and a_ is None):
            par_set = c_inv
        elif (mu_ is None or par_set is None
              or hb_data is not None or c_inv is not None or a_ is not None):
            raise TypeError(
                "cost_function(dataset, mu_=..., par_set=...) 不接受数值数组参数"
            )
        return _cost_function_dataset(dataset, mu_, par_set, z1_fm)

    if any(v is None for v in (hb_data, c_inv, a_, mu_, par_set)):
        raise TypeError(
            "cost_function(z_set_, hb_data, c_inv, a_, mu_, par_set) "
            "需要六个数值参数"
        )
    par_set = np.asarray(par_set, dtype=float)
    return _cost_function_core(z_set_, hb_data, c_inv, a_, mu_,
                               par_set[:19], par_set[19:], z1_fm)


def _cost_function_all_prepared(par_set, datasets, mu_):
    """多系综联合 χ²/dof：各系综 χ²/N_i 按 N_i 加权求和，除总自由度。

    公式：``χ²_total = Σ_ds χ²_ds = Σ (chi2/N_i)·N_i``；
    自由度 ``dof = Σ N_i − len(par_set)``（len=21，全参数固定数不减）；
    dof≤0 返回 inf。要求每个 dataset.loghB 为一维。
    """
    par_set = np.asarray(par_set, dtype=float)
    par_g_set = par_set[:19]
    f_set = par_set[19:]
    chi2_sum = 0.0
    n_sum = 0
    for ds in datasets:
        if ds.loghB.ndim != 1:
            raise ValueError("cost_function_all 需要单系综一维 loghB")
        chi2 = _cost_function_prepared(
            ds.z, ds.loghB, ds.c_inv, ds.a, mu_, par_g_set, f_set)
        chi2_sum += chi2 * ds.n_points
        n_sum += ds.n_points
    dof = n_sum - len(par_set)
    if dof <= 0:
        return np.inf
    return chi2_sum / dof


def cost_function_all(par_set, datasets, mu_):
    """多系综联合 χ²/dof。

    Args:
        par_set: 全部拟合参数（前 19 + f1,f2）
        datasets: [dict(z=..., loghB=..., c_inv=..., a=...), ...]
            或对应的 ``ZRDataset`` 序列/单个对象。
        mu_: 重整化标度（GeV）

    Returns:
        float：多系综联合 ``χ²/dof``；``dof = Σ N_points − len(par_set)``
        （用 21 个参数全部计入）。dof≤0 或任一系综 χ² 非有限时返回 0/1 与
        ``np.inf`` 组合（由 prepared 核心返回 inf）。

    Notes:
        ``datasets`` 先经 ``prepare_zr_datasets`` 规范化，支持单个
        ZRDataset/mapping、三元组 ``(loghB_samples, z, a)`` 或序列。
    """
    return _cost_function_all_prepared(
        par_set, prepare_zr_datasets(datasets), mu_)


# ═══════════════════════════════════════════════════════════════════
# hB/FH 数据预处理 loader（整合 zengch hB_data_FeynmenHellman_new.py）
# ═══════════════════════════════════════════════════════════════════

def build_hB_dataset(c0_zx, z_fm, z_grid_new=None):
    """ratio c0(z) 数据 → z₀ 归一化 + 线性插值 hB 数据集。

    照抄 zengch hB_data_FeynmenHellman_new.py 的语义（去集群路径依赖）：
        1) hB_o_zn = c0(z) 原始（未归一化）
        2) hB_o    = c0 / c0(z=0)                     （z₀ 归一化）
        3) 线性插值到目标 z 网格 → hB、loghB

    Args:
        c0_zx: (nz, nsample) 或 (nz,)——FH 比值拟合的 c0(z)（逐样本）。
        z_fm:  与 c0_zx 第一维对应的 z 网格（fm）。
        z_grid_new: 目标插值网格（fm）；默认 arange(0.15, 1.05, 0.05)
                    （L48x144 类小体积系综可传至 0.95，同原版约定）。
    Returns:
        dict(z, loghB, hB, z_o, hB_o, hB_o_zn)——形状 (nz_new, nsample)
        或 (nz_new,)（跟随输入维数）。

    Raises:
        ValueError: c0 非一维/二维、样本轴为空、z 与 c0 首维不一致、
            ``z_fm[0]!=0``、z 非严格递增、c0 非有限、z=0 除法后非有限/
            为零、目标插值网格非一维/空/非有限/负/非严格递增，或插值后
            hB 非有限/≤0。

    Notes:
        - 归一化分母是 ``hb_zn[0:1,:]``（z=0 行）逐列常数；随后
          ``interp1d(bounds_error=False, fill_value='extrapolate')`` 线性
          插值到目标网格。默认网格 ``np.arange(0.15, 1.0+0.05, 0.05)``。
        - 返回字典同时保留原始 c0（``hB_o_zn``）与 z₀ 归一化后的 c0
          （``hB_o``）及插值结果（``hB``/``loghB``）。一维输入时各数组
          压回一维；二维输入保持 (nz_new,nsample)。
        - 边界形状：若一维 c0 但 z 只有 1 点，``hb_zn`` 先被转置；此边角
          要求样本轴非空。插值外推可能产生非正值，函数会显式报错而非
          静默 log。
    """
    from scipy.interpolate import interp1d

    c0_raw = np.asarray(c0_zx, dtype=float)
    if c0_raw.ndim not in (1, 2):
        raise ValueError("c0_zx 必须是一维或 (nz,nsample) 二维数组")
    hb_zn = np.atleast_2d(c0_raw)
    if hb_zn.shape[0] == 1 and c0_raw.ndim == 1:
        hb_zn = hb_zn.T                      # (1, nz) 边角：按 (nz,) 处理
    if hb_zn.shape[1] == 0:
        raise ValueError("c0_zx 的 replica 轴不得为空")
    z_o = np.asarray(z_fm, dtype=float)
    if z_o.ndim != 1 or not np.isfinite(z_o).all():
        raise ValueError("z_fm 必须是一维有限数组")
    if hb_zn.shape[0] != len(z_o):
        raise ValueError(f"c0 首维 {hb_zn.shape[0]} 与 z 网格 {len(z_o)} 不一致")
    if z_o.size == 0 or z_o[0] != 0.0:
        raise ValueError("build_hB_dataset 需要 z_fm[0] == 0 以执行 z₀ 归一化")
    if np.any(np.diff(z_o) <= 0.0):
        raise ValueError("z_fm 必须严格递增")
    if not np.isfinite(hb_zn).all():
        raise ValueError("c0_zx 必须全部有限")

    # z₀ 归一化：用每一列（样本）的 z=0 值作分母，之后插值 log 前必须
    # 保证插值结果严格为正（负值/零会在 np.log 产生 NaN/inf）。
    hb_o = hb_zn / hb_zn[0:1, :]             # z₀ 归一化
    if not np.isfinite(hb_o).all():
        raise ValueError("z=0 归一化分母不得为零或非有限")
    if z_grid_new is None:
        z_grid_new = np.arange(0.15, 1.0 + 0.05, 0.05)
    target_grid = np.asarray(z_grid_new, dtype=float)
    if target_grid.ndim != 1 or target_grid.size == 0:
        raise ValueError("z_grid_new 必须是非空一维数组")
    if (not np.isfinite(target_grid).all()
            or np.any(target_grid < 0.0)
            or np.any(np.diff(target_grid) <= 0.0)):
        raise ValueError("z_grid_new 必须是非负、有限且严格递增的一维网格")
    interp = interp1d(z_o, hb_o, kind='linear', axis=0,
                      bounds_error=False, fill_value='extrapolate')
    hb_new = interp(target_grid)
    if not np.isfinite(hb_new).all() or np.any(hb_new <= 0.0):
        raise ValueError("插值后的 hB 必须为有限正数")

    squeeze = np.ndim(c0_zx) == 1
    if squeeze:
        hb_new = hb_new[:, 0]
        return {'z': target_grid, 'loghB': np.log(hb_new),
                'hB': hb_new, 'z_o': z_o, 'hB_o': hb_o[:, 0],
                'hB_o_zn': hb_zn[:, 0]}
    return {'z': target_grid, 'loghB': np.log(hb_new),
            'hB': hb_new, 'z_o': z_o, 'hB_o': hb_o, 'hB_o_zn': hb_zn}


def boot_covariance(samples, n_rep=200, seed=0):
    """自助重采样协方差（照抄 zengch tool.covariance_matrix(·,'boot') 语义）。

    Args:
        samples: (n_point, n_sample)——逐 bootstrap/jackknife 样本。
        n_rep: 重采样次数（对样本轴有放回抽取）。
        seed: 可复现种子。
    Returns:
        (n_point, n_point) 协方差矩阵。

    Raises:
        ValueError: 输入不是二维数组或样本轴为空（NumPy 报错）；一般为
            下沉 ``np.random``/``np.cov`` 错误，调用方应先校验有限性。

    Notes:
        - 对样本轴有放回抽 ``n_sam`` 列，重复 ``n_rep`` 次（``rng.integers``
          矩阵形状 ``(n_rep, n_sam)``）；每个重采样 replicate 对样本列
          取均值（沿 axis=1），转置为 ``(n_rep, n_point)``，再 ``np.cov``
          得协方差（默认 ddof=1，样本不足时为 NaN）。
        - 随机性完全由 ``seed`` 控制；同一 seed/输入可复现。
        - 这是“样本内重采样协方差”而非解析协方差；若样本列是 jackknife，
          原版仍以同样公式使用，调用方需理解统计含义。
    """
    s = np.asarray(samples, dtype=float)
    rng = np.random.default_rng(seed)
    n_pt, n_sam = s.shape
    idx = rng.integers(0, n_sam, size=(n_rep, n_sam))
    replicates = s[:, idx].mean(axis=1).T          # (n_rep, n_point)
    return np.cov(replicates, rowvar=False)


def _as_loghB_samples(loghB_samples, z_fm):
    """把 loghB 输入规范到 (nz, nsample)，并校验 z 维。

    - 一维 ``(nz,)``：转成 ``(nz,1)`` 单样本列；
    - 二维 ``(nz,nsample)``：原样使用；
    - 其它维数、或首维不等于 z 长度：抛 ``ValueError``。
    返回 ``(s, z_)``（规范化后的 float 样本矩阵与 z 数组），不做有限性检查。
    """
    z_ = np.asarray(z_fm, dtype=float)
    s = np.asarray(loghB_samples, dtype=float)
    if z_.ndim != 1:
        raise ValueError("z_fm must be one-dimensional")
    if s.ndim == 1:
        if s.shape[0] != z_.shape[0]:
            raise ValueError(
                f"loghB 长度 {s.shape[0]} 与 z 网格 {z_.shape[0]} 不一致"
            )
        s = s[:, None]
    elif s.ndim == 2:
        if s.shape[0] != z_.shape[0]:
            raise ValueError(
                f"loghB 首维 {s.shape[0]} 与 z 网格 {z_.shape[0]} 不一致"
            )
    else:
        raise ValueError("loghB_samples must be one- or two-dimensional")
    return s, z_


def prepare_zr_dataset(dataset_or_loghB_samples, z_fm=None, a_gev_inv=None,
                       kind='boot', n_rep=200, seed=0):
    """一次性准备 Z_R 数据对象。

    两种调用方式：
    1. ``prepare_zr_dataset(mapping_or_ZRDataset)``：把旧 mapping / 旧输入
       标准化成 :class:`ZRDataset`；
    2. ``prepare_zr_dataset(loghB_samples, z_fm, a_gev_inv, ...)``：沿用旧
       样本矩阵构建路径，生成可复用的 :class:`ZRDataset`。

    Args:
        dataset_or_loghB_samples:
            调用方式 1 时为旧 mapping 或 ZRDataset；调用方式 2 时为
            ``(nz,n_sample)`` 或 ``(nz,)`` 的 loghB 样本数组。
        z_fm: 调用方式 2 的 z 网格（fm）。
        a_gev_inv: 调用方式 2 的格距（GeV⁻¹）。
        kind: ``'boot'``（默认）或 ``'diag'``；决定样本协方差构造。
        n_rep, seed: bootstrap 重采样次数与种子（仅 kind='boot' 用）。
    Returns:
        ZRDataset：调用方式 2 中 ``loghB = s.mean(axis=1)``，``c_inv`` 为
        boot 的 pinv 或 diag 的对角逆，并缓存 samples 与 cov。
    Raises:
        TypeError: 仅提供一个 z 或 a（构建模式参数不完整）。
        ValueError: kind 未知；diag 方差非有限或含 ≤0（明确不设数值地板）；
            或拖入 ``_coerce_zr_dataset`` 期间的数据校验错误。boot 路径
            若样本含非有限导致 ``pinv`` 失败，NumPy 会抛 ``LinAlgError``
            （不额外捕获）。
    """
    if z_fm is None and a_gev_inv is None:
        return _coerce_zr_dataset(
            dataset_or_loghB_samples, kind=kind, n_rep=n_rep, seed=seed)
    if z_fm is None or a_gev_inv is None:
        raise TypeError("prepare_zr_dataset 构建模式需要同时提供 z_fm 和 a_gev_inv")

    s, z_ = _as_loghB_samples(dataset_or_loghB_samples, z_fm)
    if kind == 'boot':
        cov = boot_covariance(s, n_rep=n_rep, seed=seed)
        c_inv = np.linalg.pinv(cov)
    elif kind == 'diag':
        var = s.var(axis=1)
        if not np.isfinite(var).all() or np.any(var <= 0.0):
            raise ValueError(
                "diag covariance requires finite positive sample variance; "
                "exact zero variance is not replaced by a numerical floor")
        cov = np.diag(var)
        c_inv = np.diag(1.0 / var)
    else:
        raise ValueError(f"未知 kind: {kind}")
    return ZRDataset(
        z=z_,
        loghB=s.mean(axis=1),
        c_inv=c_inv,
        a=float(a_gev_inv),
        loghB_samples=s,
        cov=cov,
        kind=kind,
    )


def _coerce_zr_dataset(dataset, kind='boot', n_rep=200, seed=0):
    """把旧 dict 或新对象规范为 ZRDataset。

    接受情形：
    - 已是 ZRDataset：原样返回（不拷贝）；
    - mapping 含 ``loghB_samples``：必要时规范形状取其均值，优先保留已有
      ``c_inv``/``cov``/``kind``；缺 ``c_inv`` 时递归走样本构建路径；
    - mapping 的 ``loghB`` 为二维：视作样本矩阵，取均值；
    - mapping 的 ``loghB`` 为一维：仅当存在 ``c_inv`` 才构造；否则因无样本
      矩阵而抛 ``ValueError``。
    必填键为 ``z`` 与 ``a``；缺 loghB 形状不符时抛 ``ValueError``；
    非 mapping/ZRDataset 抛 ``TypeError``。
    """
    if isinstance(dataset, ZRDataset):
        return dataset
    if not isinstance(dataset, Mapping):
        raise TypeError("ZR dataset must be a dict or ZRDataset")

    z_ = np.asarray(dataset['z'], dtype=float)
    a_ = float(dataset['a'])
    samples = dataset.get('loghB_samples')
    loghB = np.asarray(dataset['loghB'], dtype=float)
    if samples is not None:
        samples, z_ = _as_loghB_samples(samples, z_)
        loghB_mean = np.asarray(loghB, dtype=float)
        if loghB_mean.ndim != 1:
            loghB_mean = samples.mean(axis=1)
    elif loghB.ndim == 2:
        samples, z_ = _as_loghB_samples(loghB, z_)
        loghB_mean = samples.mean(axis=1)
    elif loghB.ndim == 1:
        if loghB.shape[0] != z_.shape[0]:
            raise ValueError(
                f"loghB 长度 {loghB.shape[0]} 与 z 网格 {z_.shape[0]} 不一致"
            )
        samples = None
        loghB_mean = loghB
    else:
        raise ValueError("loghB must be one- or two-dimensional")

    c_inv = dataset.get('c_inv')
    cov = dataset.get('cov')
    if c_inv is None:
        if samples is None:
            raise ValueError("旧 dict 若不含 c_inv，必须提供 loghB 样本矩阵")
        return prepare_zr_dataset(samples, z_, a_, kind=kind,
                                  n_rep=n_rep, seed=seed)
    return ZRDataset(
        z=z_,
        loghB=loghB_mean,
        c_inv=np.asarray(c_inv, dtype=float),
        a=a_,
        loghB_samples=samples,
        cov=None if cov is None else np.asarray(cov, dtype=float),
        kind=dataset.get('kind', 'precomputed'),
    )


def prepare_zr_datasets(datasets, kind='boot', n_rep=200, seed=0):
    """批量规范化 Z_R 数据集，供 ``fit_ZR`` / ``fit_ZR_samples`` 复用。

    支持输入：
    - 单个 ZRDataset/Mapping → 长度为 1 的列表（不会把 Mapping 当可迭代）；
    - 三元组 ``(loghB_samples, z_fm, a_gev_inv)``（首元素不是
      ZRDataset/Mapping 时）→ 单元素构建模式列表；
    - 序列，其中每项可为三元组 ``(samples,z,a)``（经构建模式）或
      ZRDataset/Mapping（经 coercion）。
    返回 ``list[ZRDataset]``；任何元素校验失败按对应 prepare 函数抛错。
    """
    if isinstance(datasets, (ZRDataset, Mapping)):
        return [prepare_zr_dataset(datasets, kind=kind, n_rep=n_rep, seed=seed)]
    if (isinstance(datasets, tuple) and len(datasets) == 3
            and not isinstance(datasets[0], (ZRDataset, Mapping))):
        return [prepare_zr_dataset(
            datasets[0], datasets[1], datasets[2],
            kind=kind, n_rep=n_rep, seed=seed,
        )]
    prepared = []
    for ds in datasets:
        if isinstance(ds, tuple) and len(ds) == 3:
            prepared.append(prepare_zr_dataset(
                ds[0], ds[1], ds[2], kind=kind, n_rep=n_rep, seed=seed))
        else:
            prepared.append(prepare_zr_dataset(
                ds, kind=kind, n_rep=n_rep, seed=seed))
    return prepared


def make_zr_dataset(loghB_samples, z_fm, a_gev_inv, kind='boot',
                    n_rep=200, seed=0):
    """组装 fit_ZR / cost_function_all 所需数据集 dict。

    Args:
        loghB_samples: (nz, nsample)——归一化 log hB 的逐样本数组
                       （build_hB_dataset 输出的 loghB）。
        z_fm: z 网格（fm，与第一维对应）。
        a_gev_inv: 格距（GeV⁻¹，a_fm/fm_to_GeV）。
        kind: 'boot' 自助协方差（pinv 防奇异）/ 'diag' 对角方差。
    Returns:
        dict(z, loghB(均值), c_inv, a)——直接可入 datasets 列表。

    Notes:
        内部调用 ``prepare_zr_dataset(...).to_dict()``（默认 ``to_dict`` 不
        含缓存字段），所以返回值只含历史四键；若需要 boot 样本用于
        ``fit_ZR_samples``，应直接用 ``prepare_zr_dataset`` 获取 ZRDataset
        或传 ``include_cache=True`` 的 dict。
    """
    return prepare_zr_dataset(
        loghB_samples, z_fm, a_gev_inv, kind=kind, n_rep=n_rep, seed=seed,
    ).to_dict()


def _fit_ZR_prepared(par_ini, datasets, mu_, use_iminuit=True):
    """对已规范的 ZRDataset 列表执行 Z_R 全局拟合（iminuit → scipy 回退）。

    - 参数顺序固定为 ``_ZR_PAR_NAMES``（21 个：k,d,m0,m2,Λ,g1..g14,f1,f2）；
    - 初值必须长度 21 且全有限；若初值代价 ≤1e-12，直接返回初值（视为已
      在精确极小点，避免优化器无意义抖动）；
    - use_iminuit=True 时尝试导入 iminuit 并设边界：k/d/m0/m2 无边，
      Lambda_QCD ≥0；固定 f1,f2,m2；运行 migrad 并检查 valid/fmin 有限；
      ImportError 时回退；其他 iminuit 运行错误/无效最小值抛 RuntimeError。
    - scipy 回退用 Nelder–Mead（maxiter 20000, maxfev 40000, xatol 1e-8,
      fatol 1e-10），检查 success/fun/x 有限，失败抛 RuntimeError。
    返回拟合参数 ndarray (21,)。注意 m2 在 iminuit 路径固定而 scipy 回退
    路径未固定（原版行为差异）。
    """
    par_name = ('k', 'd', 'm0', 'm2', 'Lambda_QCD',
                'g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'g7', 'g8',
                'g9', 'g10', 'g11', 'g12', 'g13', 'g14', 'f1', 'f2')

    def cost(par):
        """联合 χ²/dof 代价函数，转调 prepared 版本供 iminuit/scipy 使用。"""
        return _cost_function_all_prepared(par, datasets, mu_)

    par_ini = np.asarray(par_ini, dtype=float)
    if par_ini.shape != (len(par_name),) or not np.isfinite(par_ini).all():
        raise ValueError(
            f"Z_R parameter seed must contain {len(par_name)} finite values")
    initial_cost = float(cost(par_ini))
    if not np.isfinite(initial_cost):
        raise ValueError("Z_R initial parameters lie outside the finite cost domain")
    if initial_cost <= 1.0e-12:
        return par_ini

    if use_iminuit:
        try:
            from iminuit import Minuit
            m = Minuit(cost, par_ini, name=par_name)
            m.limits['k'] = (None, None)
            m.limits['d'] = (None, None)
            m.limits['m0'] = (None, None)
            m.limits['m2'] = (None, None)
            m.limits['Lambda_QCD'] = (0, None)
            m.fixed['f1', 'f2', 'm2'] = True
            m.migrad()
            fmin = getattr(m, "fmin", None)
            valid = getattr(m, "valid", True)
            valid = valid and getattr(fmin, "is_valid", True)
            values = np.asarray(m.values, dtype=float)
            fval = float(getattr(fmin, "fval", np.nan))
            if not valid or not np.isfinite(fval) or not np.isfinite(values).all():
                raise RuntimeError("iminuit Z_R fit failed or reached an invalid minimum")
            return values
        except ImportError:
            pass  # 回退到 scipy

    from scipy.optimize import minimize
    res = minimize(cost, par_ini, method='Nelder-Mead',
                   options={'maxiter': 20000, 'maxfev': 40000,
                            'xatol': 1e-8, 'fatol': 1e-10})
    values = np.asarray(res.x, dtype=float)
    if (not res.success or not np.isfinite(res.fun)
            or not np.isfinite(values).all()):
        raise RuntimeError(f"scipy Z_R fit failed: {res.message}")
    return values


def fit_ZR(par_ini, datasets, mu_, use_iminuit=True):
    """全局拟合 Z_R 参数（iminuit 或 scipy 回退）。

    Args:
        par_ini: 参数初值（长度 ≥ 21：k,d,m0,m2,Λ,g1..g14,f1,f2）
        datasets: [dict(z, loghB, c_inv, a), ...] 或 [ZRDataset, ...]
        mu_: 重整化标度（GeV）
    Returns:
        拟合参数数组（m.values）。

    Raises:
        TypeError/ValueError: datasets 无法规范化（prepare_zr_datasets）。
        ValueError: 初值长度≠21/含非有限，或初值代价非有限，或 iminuit
            返回无效最小值。
        RuntimeError: iminuit 运行失败/无效，或 scipy Nelder–Mead 失败；
            iminuit 未安装时静默回退 scipy（不发警告）。

    Notes:
        目标函数是 ``cost_function_all``（联合 χ²/dof，dof 扣除全部 21 参数）。
        参数 ``use_iminuit`` 为 True 仅表示“优先尝试 iminuit”；包不可用时
        自动回退，不报错。返回数组不附带协方差/误差信息；需要参数误差请
        用 :func:`fit_ZR_samples` 或自行读取 Minuit 对象（本函数不返回它）。
    """
    return _fit_ZR_prepared(
        par_ini, prepare_zr_datasets(datasets), mu_, use_iminuit=use_iminuit)


# ═══════════════════════════════════════════════════════════════════
# 逐样本重拟合环（整合 zengch fit_zr_new.fit_ZR 的 bootstrap 样本循环）
# ═══════════════════════════════════════════════════════════════════

_ZR_PAR_NAMES = ('k', 'd', 'm0', 'm2', 'Lambda_QCD',
                 'g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'g7', 'g8',
                 'g9', 'g10', 'g11', 'g12', 'g13', 'g14', 'f1', 'f2')


def fit_ZR_samples(par_ini, dataset_samples, mu_, use_iminuit=True):
    """Z_R 参数误差的逐样本重拟合环（照抄 zengch fit_zr_new.fit_ZR 样本循环）。

    对每个 bootstrap/jackknife 样本 i：以各系综 loghB 矩阵的第 i 列为
    "均值"数据重跑全局拟合，收集参数分布 → 均值±std（原版逐行写 CSV）。
    协方差 c_inv 与原版一致地跨样本固定（由全体样本的 std 构建后传入）。

    Args:
        par_ini: 参数初值（长度 ≥ 21）。
        dataset_samples: [dict(z, loghB=(nz,n_rep) 样本矩阵, c_inv, a), ...]
            或 [ZRDataset, ...]；单样本 ``loghB`` 也可直接视为一列。
            n_rep 取各系综的最小列数（原版取第一系综列数，此处更稳健）。
        mu_: 重整化标度（GeV）。
    Returns:
        list[dict]：每样本一行（sample_i, k, d, m0, m2, Lambda_QCD,
        g1..g14, f1, f2, chi2）；单个样本拟合失败记 NaN 并告警继续
        （对原版行为的唯一偏离，防单坏样本中断整环）。

    Notes:
        - 样本数 ``n_rep`` 取所有系综 ``ds.n_sample`` 的最小值（与 z 维
          无关）；不足列会自然被截断。此处对所有系综先要求含
          ``loghB_samples``（否则 ValueError）。
        - 每个样本 i：``datasets_i = [ds.sample_view(i) ...]``，随后调用
          ``_fit_ZR_prepared`` 与 ``_cost_function_all_prepared`` 得到该样本
          的 chi2；失败时打印 ``[fit_ZR_samples] sample i failed: ...``，
          参数/chi2 用 NaN 填充整行。
        - ``sample_view`` 复用全体样本的 ``c_inv``（与 zengch 原版一致：
          协方差固定不随样本重估）；若需要逐样本协方差，需自行重建数据集。
        - 返回行 dict 的键顺序为 sample_i 后跟 21 参数及 chi2；之后可直接
          交给 ``summarize_ZR_samples``。
    """
    dataset_samples = prepare_zr_datasets(dataset_samples)
    if any(ds.loghB_samples is None for ds in dataset_samples):
        raise ValueError("fit_ZR_samples requires loghB sample matrices")
    n_rep = min(ds.n_sample for ds in dataset_samples)
    rows = []
    for i in range(n_rep):
        datasets_i = [ds.sample_view(i) for ds in dataset_samples]
        try:
            par_fit = _fit_ZR_prepared(par_ini, datasets_i, mu_,
                                       use_iminuit=use_iminuit)
            chi2 = _cost_function_all_prepared(par_fit, datasets_i, mu_)
        except Exception as exc:  # noqa: BLE001 —— 单坏样本不中断整环
            print(f"[fit_ZR_samples] sample {i} failed: {exc}")
            par_fit = np.full(len(_ZR_PAR_NAMES), np.nan)
            chi2 = np.nan
        row = {"sample_i": i}
        row.update({name: float(val)
                    for name, val in zip(_ZR_PAR_NAMES, par_fit)})
        row["chi2"] = float(chi2) if np.isfinite(chi2) else np.nan
        rows.append(row)
    return rows


def summarize_ZR_samples(rows):
    """逐样本拟合结果的参数分布汇总（mean/std；原版以 CSV 供人工统计）。

    除历史参数字典外，额外返回 total/usable 行数和 finite 计数，使调用方
    能区分“全样本可用”“部分样本失败”和“空输入”。

    参数
    ----
    rows : iterable[Mapping]
        ``fit_ZR_samples`` 风格的行列表；每行可含 ``sample_i`` 及任意
        数值参数/chi2 键。输入会 ``list(rows)`` 物化。

    返回
    ----
    dict：
    - 每个非 ``sample_i`` 键 → ``(mean, std)`` 二元组，仅对有限值计算
      （``np.std`` 默认 ddof=0）；全 NaN 时均为 NaN；
    - ``n_rows`` 总行数、``n_usable`` 全键有限的行数、``usable`` 布尔；
    - ``status``：``'empty'`` / ``'usable'``（全部行可用）/
      ``'partial'`` / ``'unusable'``；
    - ``finite_counts``：每键有限值个数。

    异常
    ----
    TypeError: rows 非空且含非 Mapping 元素。

    Notes:
        空输入返回 ``n_rows=0, n_usable=0, usable=False, status='empty'``、
        空 ``finite_counts`` 与不含参数键的基础字典。某行缺少某键会按
        ``row.get(key, np.nan)`` 记 NaN，不因缺键报错。
    """
    rows = list(rows)
    if not rows:
        return {
            "n_rows": 0,
            "n_usable": 0,
            "usable": False,
            "status": "empty",
            "finite_counts": {},
        }
    if any(not isinstance(row, Mapping) for row in rows):
        raise TypeError("ZR sample rows must be mappings")

    keys = []
    for row in rows:
        for key in row:
            if key != "sample_i" and key not in keys:
                keys.append(key)
    summary = {}
    finite_counts = {}
    for key in keys:
        vals = np.array([r.get(key, np.nan) for r in rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        finite_counts[key] = int(vals.size)
        summary[key] = (float(np.mean(vals)) if vals.size else np.nan,
                        float(np.std(vals)) if vals.size else np.nan)
    n_usable = sum(
        all(np.isfinite(float(row.get(key, np.nan))) for key in keys)
        for row in rows
    )
    if n_usable == len(rows):
        status = "usable"
    elif n_usable:
        status = "partial"
    else:
        status = "unusable"
    summary.update({
        "n_rows": int(len(rows)),
        "n_usable": int(n_usable),
        "usable": bool(n_usable == len(rows)),
        "status": status,
        "finite_counts": finite_counts,
    })
    return summary


ZRDataset.__module__ = "pyqcd.renorm"
