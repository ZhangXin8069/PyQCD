"""
准 TMD-PDF 提取链：傅里叶变换、混合方案匹配、软函数/CS 核、SFTX
=================================================================

本模块在 PyQCD 物理链中的定位
----------------------------
这是 ``pyqcd.renorm`` 的**准 TMD-PDF 提取与匹配工作流层**：位于坐标空间
矩阵元（``_tmd`` 的 OPE/比值）与物理光锥 TMD-PDF/报告之间，提供傅里叶
变换、混合方案匹配、CS 核提取（含统计门控）、软函数归一、flow-window
掩码与 SFTX 一圈转换系数。多数入口是**显式诊断/框架**：要求调用方显式
提供 CS 核、软函数、耦合与窗口，并在 metadata 标 ``physical_acceptance=False``
与两圈匹配核缺口；不读取文件、不隐藏代理假设。

依据 refer/papers/gluon_tmd_gradient_flow_continuum.tex 实现：

1. 准 TMD-PDF（Eq.:quasi_tmd）：
       x·g̃(x, b⊥, Pz) = (1/𝒩)·∫dz/(2πPz) e^{−ixzPz}·hR(z, b⊥, Pz)
       𝒩 = (Pz)²/(Pt)²

2. 混合方案匹配（Eq.:matching_tmd）：
       x·g̃(x, b⊥, Pz) = ∫(dy/|y|)·C^hybrid(x/y, λs, μ/(yPz))
                          ·[y·g(y,b⊥)/√S_I(b⊥,μ)]·exp[½ln(ζz/ζ)·K(b⊥,μ)]

3. CS 核（LPC 2020 方案）：K(b⊥) 从不同 Pz 的准 TMD 矩阵元比值提取
       K(b⊥) ≈ ln[hR(Pz₁)/hR(Pz₂)] / ln(Pz₁/Pz₂)

4. SFTX 匹配系数（Suzuki 2013 / Mereghetti 2022，1 圈）：
       O_MS(μ) = [1 + α_s/(4π)·c(t,μ)]·O_flow(t)

关键约定与单位
--------------
- 长度输入（z_grid、lambda_s_fm、zs_fm、t 的 a_fm 等）默认 **fm**，用历史
  ``_ensembles.fm_to_GeV = 0.197`` 转 GeV⁻¹；SFTX 流时间换算用 CODATA
  ``_HBARC_GEV_FM = 0.1973269804``（注意 0.166% 差）。动量/标度
  (pz_gev, p_t, mu, pz_scale) 单位 GeV。
- 坐标矩阵元 ``hR(z, b⊥)`` 一般是正半轴 z≥0（z=0 起点）数据；``quasi_tmd_pdf``
  与 ``quasi_pdf_gluon`` 明确要求 z_grid 从 0 开始、严格递增。``quasi_tmd_pdf``
  对实输入用标准梯形积分并乘 ``1/(2πPz)·(Pz²/Pt²)``；它对复输入按
  ``h(−z)=h(z)*`` 在正半轴使用 ``cos·Re + sin·Im``（分量分别插值）。
  ``ioffe_time_distribution`` 则是不同约定 ``(1/π)∫_0 cos(xλ)H(λ)``，
  不要与 ``quasi_tmd_pdf`` 的前因子重复使用。
- 混合匹配核复用 ``_matching._matching_matrix``（gg 一圈 g_0..g_3 + plus
  减除），耦合为真耦合 ``α_s``（默认 ``A_s_run(mu)*4π``）；匹配固定线性
  一次作用 ``q_tree − coupling·(K @ q)``，不反演矩阵、不做多圈重吸收。
  快度演化因子用逐 y（输入网格）而非输出 x：``ζ_z=(2|y|Pz)²``，
  ``ζ_ref=(2 pz_scale)²``，``exp(½ ln(ζ_z/ζ_ref)K)``。软函数参数接原始
  ``S_I`` 并在内部开方（除以 ``sqrt(S_I)``）。
- CS 核提取在 z_ref 行取两动量 c0 比值：
  ``K = ln|ratio|/ln(pz1/pz2)``；``cs_kernel_two_momentum`` 支持误差显著性
  与同号门控（不通过置 NaN），只有显式传 ``k_clip`` 才截断。
- SFTX 一圈系数：``c(t,μ)=2b₀[ln(2μ²t)+γ_E]``（b₀=11−2nf/3），
  ``sftx_energy_density_t0`` 用 ``E/[1+a_s c]`` 反解。

公开 API 一览
-------------
- ``quasi_tmd_pdf(hR_z, z_grid, b_perp, pz_gev, p_t=None, x_grid=None,
  n_pts=2048, z_max=None)``：准 TMD-PDF（cos / Hermitian 延拓）。
- ``quasi_pdf_gluon(h_z, z_grid, pz_gev, x_grid=None)``：collinear 胶子准
  PDF（sin 变换通道）。
- ``ioffe_time_distribution(h_z, z_grid, pz_gev, x_grid=None, n_pts=2048,
  lambda_max=None)``：正半轴 Ioffe-time Fourier（``(1/π)∫cos``）。
- ``scheme_c0_coefficient(z_fm, mu_gev, zs_fm=0.25)``：微扰坐标桥 c0(z)。
- ``apply_scheme_c0_correction(x_tmd, scheme_c0_x, alpha_s, ca=CA)``：
  一圈 ``−gF[c0·h]`` 修正。
- ``cs_kernel_from_ratio(hR_pz1, hR_pz2, pz1, pz2)``：CS 核比值提取。
- ``cs_kernel_two_momentum(c01, c02, pz1_gev, pz2_gev, z_ref=1,
  k_clip=None, *, errors=None, min_significance=None,
  require_same_sign=False)``：带门控的两动量 CS 核。
- ``flow_scale_mask(z_over_a, tau, radius_factor=1.0, include_local=True)``：
  梯度流尺度窗 ``sqrt(8τ)<r_f·z``。
- ``soft_function_intrinsic(R_square, b_perp, mu=2.0)``：内禀软函数归一框架。
- ``tmd_matching_hybrid(x_grid, y_grid=None, b_perp=None, mu=2.0,
  pz_gev=2.0, cs_kernel=None, soft_factor=None, pz_scale=2.0, x_tmd=None,
  lambda_s_fm=0.3, return_metadata=False, alpha_s=None,
  matching_order=1)``：一圈混合方案 TMD 匹配。
- ``flow_time_gev_m2(tau, a_fm)``：``t = τ(a_m/ħc)²``（GeV⁻²）。
- ``sftx_gluon_matching_coeff(*, mu, t_gev_m2=None, tau=None, a_fm=None,
  Lambda_QCD=0.23, nf=3.0)``：SFTX 一圈系数。
- ``sftx_energy_density_t0(E_t, *, mu, ...)``：``⟨¼F²⟩`` 的 SFTX 反解。

数据流 / 上下游依赖
-------------------
- 上游：``numpy``、``_const``（CA/CF/gammaE/pi/b0/alpha_s）、
  ``_ensembles.fm_to_GeV``、``_matching``（矩阵/网格校验/A_s_run）、
  ``scipy.interpolate``/``numpy.trapezoid``。
- 下游：TMD-PDF 工作流、CS 核/staple 平台分析、契约测试与报告；
  ``__init__`` re-export 全部公开入口。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> x, xg = quasi_tmd_pdf(hR_z, z_fm, b_perp, pz_gev=2.0)
>>> xg2 = quasi_pdf_gluon(h_z, z_fm, pz_gev=2.0)
>>> K = cs_kernel_two_momentum(c01, c02, pz1_gev=2.0, pz2_gev=4.0,
...                            z_ref=1, errors=errs, min_significance=2.0)
>>> x, out, meta = tmd_matching_hybrid(
...     x_grid, y_grid=y_grid, b_perp=b_perp, mu=2.0, pz_gev=4.0,
...     cs_kernel=K, soft_factor=S, x_tmd=y_g, return_metadata=True)

注意事项 / 设计边界
-------------------
- **禁止静默代理/降级**：``tmd_matching_hybrid`` 强制显式传
  ``cs_kernel``/``soft_factor`` 与 ``x_tmd``（缺则 ValueError）；proxy 值
  （K=0 或 S=1）会在 metadata 的 ``proxy_terms`` 标注。``matching_order``
  只接受 1，传 2 抛 ``NotImplementedError`` 并指向两圈端点/局域入口。
  两圈匹配核 g^(2)(ξ) 不在本库。
- **统计门控**：``cs_kernel_two_momentum`` 传 ``errors`` 时必须同时给
  ``min_significance``；``|ratio|/err < min_significance`` 或
  ``require_same_sign=True`` 且两动量异号的点置 NaN；默认不 clip 异常值。
- **定义域**：插值函数要求 z 从 0 开始严格递增；``pz_gev`` 严格正（零动量
  使 Fourier 归一奇异，负值会镜像 x）；``quasi_tmd_pdf`` 的 ``n_pts>=2``；
  ``tmd_matching_hybrid`` 的 x/y 网格须满足 ``_validate_uniform_grid``
  （均匀、无零、≥2 节点），且 y 与 x 当前须同维（矩阵结构限制）。
- **数值实现**：``quasi_tmd_pdf`` 在输入 z 支撑上均匀细化到 n_pts，再以
  梯形权重（端点半权）积分；复 hR 分别插值实/虚部。``ioffe_time_distribution``
  在 λ 网格上做同样梯形权重但用 ``(1/π)`` 约定与 ``H`` 实部要求（有非零
  虚部直接拒绝）。数值 dtype 由输入决定（实→float64，复→complex128）。
- **默认路径与兼容**：默认与前版契约保持；修改默认参数（尤其
  ``tmd_matching_hybrid`` 默认 metadata 键或匹配核公式）会破坏冻结/契约测试。
  ``sftx_gluon_matching_coeff`` 的 tau/a_fm 与 t_gev_m2 必须二选一（同时给
  或都不给都抛 ValueError）。
"""
from __future__ import annotations

import numpy as np

from ._const import CA, CF, gammaE, pi, b0, alpha_s as _alpha_s_const
from ._ensembles import fm_to_GeV
from ._matching import (
    _matching_matrix, _validate_uniform_grid, A_s_run,
)


def quasi_tmd_pdf(hR_z, z_grid, b_perp, pz_gev, p_t=None, x_grid=None,
                  n_pts=2048, z_max=None):
    """准 TMD-PDF（Eq.:quasi_tmd）。

    Args:
        hR_z: 正半轴重整化矩阵元 hR(z, b⊥, Pz)，形状 (nz, nb)
            或 (nz,)；负半轴按 hR(-z)=hR(z)* 作 Hermitian 延拓。
        z_grid: 非负 z 网格（fm）。
        b_perp: b⊥ 网格（fm）。
        pz_gev: Pz（GeV）。
        p_t: 核子能量分量 Pt（GeV）；None 时取 √(M²+Pz²)，M=0.94。
        x_grid: x 网格（默认 −1.5..1.5，256 点）。
        n_pts: 在输入 z 支撑上作均匀细化后的积分点数（至少 2）。
        z_max: 积分截断 z（fm；默认 z_grid 的最大值）。
    Returns:
        (x_grid, xg(x, b⊥))。

        形状：
        - 输出 b 样本数（输入单 b 的 (nz,) 视为 nb=1）等于 1 时，
          压成一维 ``xg``，形状 (len(x_grid),)；
        - nb>1 时返回 (len(x_grid), nb)。

    Raises:
        ValueError: hR_z/z_grid 维数不匹配、空/非有限；z_grid 含重复、
            最小 z 非 0 或含负数；n_pts<2 或布尔/非整数；z_max 非有限或
            小于 z 网格最小；pz_gev 或 p_t 非有限正（拒 bool）。

    Notes:
        - Fourier 归一：``out = [2·∫_0^zmax dz (cos(kz)Re h + sin(kz)Im h)]
          /(2π P_z) / norm``，``norm = P_z²/P_t²``；其中
          ``k = x·P_z``（phase = x * (z_gev * Pz)）。p_t=None 时用
          ``sqrt(0.94² + Pz²)``（核子质量 0.94 GeV）。
        - 相容化：先在 fm 的 z 支撑上 ``linspace(z_fm[0], z_upper, n_pts)``，
          每列分别线性插值 hR（实输入仅实部；复输入实/虚分开），再乘梯形
          权重（端点半权）并积分。输入 z 会按 argsort 重排（不要求调用方
          排序，但拒绝重复）；因要求 z_grid 从 0 开始，排序后首点必须 0。
        - ``z_max`` 仅用于截断积分上限 ``min(z_max, z_grid[-1])``；不补尾。
        - ``pz_gev`` 必须正：负值会让 cos 相位等价镜像 x 并翻转归一符号，
          零值使 1/(2πPz) 奇异，因此都显式拒绝。
    """
    hR_z = np.asarray(hR_z)
    input_is_real = not np.iscomplexobj(hR_z)
    z_fm = np.asarray(z_grid, dtype=float)
    if hR_z.ndim == 1:
        hR_z = hR_z[:, None]
    if z_fm.ndim != 1 or len(z_fm) < 2:
        raise ValueError("z_grid 必须是一维且至少含两个点")
    if hR_z.ndim != 2 or hR_z.shape[0] != len(z_fm):
        raise ValueError("hR_z 的 z 维必须与 z_grid 一致")
    if not (np.all(np.isfinite(z_fm)) and np.all(np.isfinite(hR_z))):
        raise ValueError("hR_z 与 z_grid 必须有限")
    if not (isinstance(n_pts, (int, np.integer)) and not isinstance(n_pts, bool)
            and n_pts >= 2):
        raise ValueError("n_pts 必须是至少为 2 的整数")

    order = np.argsort(z_fm)
    z_fm = z_fm[order]
    hR_z = hR_z[order]
    if np.any(np.diff(z_fm) <= 0.0):
        raise ValueError("z_grid 不能含重复点")
    if z_fm[0] < 0.0:
        raise ValueError(
            "quasi_tmd_pdf 接收非负 z 半轴；负半轴由 Hermitian 延拓生成")
    if z_fm[0] != 0.0:
        raise ValueError("quasi_tmd_pdf 的 z_grid 必须从 z=0 开始")

    if x_grid is None:
        x_grid = np.linspace(-1.5, 1.5, 256)
    x_grid = np.asarray(x_grid, dtype=float)
    if z_max is None:
        z_max_fm = z_fm[-1]
    else:
        z_max_fm = float(z_max)
        if not np.isfinite(z_max_fm):
            raise ValueError("z_max 必须是有限的 fm 长度")
    if z_max_fm < z_fm[0]:
        raise ValueError("z_max 不能小于 z_grid 的最小 fm 值")
    z_upper_fm = min(z_max_fm, z_fm[-1])

    # ``pz_gev=0`` makes the Fourier normalization singular, while a negative
    # value silently mirrors x through the cosine.  Both are invalid inputs for
    # this positive-momentum quasi-TMD extraction.
    pz_gev = _positive_finite_scalar(pz_gev, "pz_gev")
    if p_t is None:
        M_N = 0.94
        p_t = np.sqrt(M_N ** 2 + pz_gev ** 2)
    else:
        p_t = _positive_finite_scalar(p_t, "p_t")
    norm = (pz_gev ** 2) / (p_t ** 2)

    # 接口截断始终在 fm 完成；仅在积分网格确定后统一换算 GeV^-1。
    z_int_fm = np.linspace(z_fm[0], z_upper_fm, n_pts)
    hr_dtype = np.result_type(hR_z.dtype, np.float64)
    hr = np.empty((n_pts, hR_z.shape[1]), dtype=hr_dtype)
    for b_index in range(hR_z.shape[1]):
        if input_is_real:
            hr[:, b_index] = np.interp(
                z_int_fm, z_fm, hR_z[:, b_index])
        else:
            hr[:, b_index] = (
                np.interp(z_int_fm, z_fm, hR_z[:, b_index].real)
                + 1j * np.interp(
                    z_int_fm, z_fm, hR_z[:, b_index].imag))
    zz = z_int_fm / fm_to_GeV

    # 正半轴数据按 h(-z)=h(z)* 延拓：
    # ∫_{-L}^{L} dz exp(-ikz)h(z)
    #   = 2∫_0^L dz [cos(kz) Re h(z) + sin(kz) Im h(z)]。
    # phase[x,z] = x · (z_GeV · Pz) = x·Pz·z（单位无量纲）；
    # 先算 sin（仅复数据需要），再把 phase 就地覆盖为 cos 以省一份大数组。
    phase = np.multiply.outer(x_grid, zz * pz_gev)
    sine = np.sin(phase) if not input_is_real else None
    np.cos(phase, out=phase)
    # 梯形积分权重：端点半权、内部两端间隔均值；按列乘到 hR，随后用
    # 一次 GEMM（phase @ hr）完成所有 x×z 求和，避免 Python 逐列循环。
    dz = np.diff(zz)
    weights = np.empty_like(zz)
    weights[0] = 0.5 * dz[0]
    weights[-1] = 0.5 * dz[-1]
    weights[1:-1] = 0.5 * (dz[:-1] + dz[1:])
    hr *= weights[:, None]
    integral = phase @ hr.real
    if sine is not None:
        integral += sine @ hr.imag
    # 正负 z 对称延拓带来因子 2；再用 Fourier 1/(2πPz) 与 Pz²/Pt² 归一。
    integral *= 2.0
    out = integral / (2.0 * pi * pz_gev) / norm
    if hR_z.shape[1] == 1:
        out = out[:, 0]
    return x_grid, out


def quasi_pdf_gluon(h_z, z_grid, pz_gev, x_grid=None):
    """collinear 胶子准 PDF（sin 变换通道，照抄 zhangxin
    gluon_pdf_full_workflow.fourier_transform_to_quasi_pdf）。

        g̃(x, Pz) = (2Pz/x)·∫₀^{z_max} dz h(z, Pz)·sin(x·Pz·z)

    反对称部分（非极化胶子 collinear 准 PDF）用 sin 变换；x≈0 保护置 0
    （原版 abs(x)<1e-15 分支）。与 ``quasi_tmd_pdf`` 的 cos 变换（TMD
    约定、b⊥ 依赖）互补：b⊥ 积分极限下的交叉校验通道。

    Args:
        h_z: 坐标空间矩阵元 h(z, Pz)，形状 (nz,)（实部参与积分）。
        z_grid: z 网格（fm，内部转 GeV⁻¹）。
        pz_gev: Pz（GeV）。
        x_grid: Bjorken x 网格（默认 −1.5..1.5，256 点）。
    Returns:
        (x_grid, g̃(x)) 形状 (nx,)。

    Raises:
        ValueError: h_z 非实数（非零虚部）或与 z_grid 形状不符；z_grid 非
            一维/少于 2 点/非有限/非严格递增/首点非 0；pz_gev 非有限正；
            x_grid 非一维/空/非有限。

    Notes:
        - sin 变换：``g̃(x) = (2 P_z/x)∫_0^{zmax} dz h(z) sin(x P_z z)``；
          积分用梯形法（``np.trapezoid``/旧版 ``np.trapz``）。x≈0 保护：
          ``|x|<1e-15`` 时先以 1 代替计算，最后将该点置 0（解释为原点保护，
          不是极限值）。
        - h_z 只接受实数；复输入或带非零虚部由 ``_finite_real_array`` 拒绝。
        - 与 ``quasi_tmd_pdf`` 的 cos 通道互补：此处用于 collinear 胶子
          准 PDF（无 b⊥ 轴）。
    """
    h = _finite_real_array(h_z, "h_z")
    z_fm = np.asarray(z_grid, dtype=float)
    if z_fm.ndim != 1 or z_fm.size < 2:
        raise ValueError("z_grid 必须是一维且至少含两个点")
    if h.shape != z_fm.shape:
        raise ValueError(
            f"h_z 与 z_grid 形状必须一致: {h.shape} vs {z_fm.shape}")
    if not np.isfinite(z_fm).all() or np.any(np.diff(z_fm) <= 0.0):
        raise ValueError("z_grid 必须全部有限且严格递增")
    if z_fm[0] != 0.0:
        raise ValueError("quasi_pdf_gluon 的 z_grid 必须从 z=0 开始")
    pz_gev = _positive_finite_scalar(pz_gev, "pz_gev")
    z = z_fm / fm_to_GeV                              # fm → GeV⁻¹
    if x_grid is None:
        x_grid = np.linspace(-1.5, 1.5, 256)
    x_grid = np.asarray(x_grid, dtype=float)
    if x_grid.ndim != 1 or x_grid.size == 0 or not np.isfinite(x_grid).all():
        raise ValueError("x_grid 必须是非空有限一维数组")

    small = np.abs(x_grid) < 1e-15
    xv = np.where(small, 1.0, x_grid)                 # 防除零，末尾回填 0
    integrand = h[None, :] * np.sin(np.outer(xv, pz_gev * z))
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:                              # NumPy < 1.20
        trapezoid = np.trapz
    integral = trapezoid(integrand, z, axis=1)         # 与原版梯形法等价
    out = (2.0 * pz_gev / xv) * integral
    out[small] = 0.0
    return x_grid, out


def ioffe_time_distribution(h_z, z_grid, pz_gev, x_grid=None, n_pts=2048,
                            lambda_max=None):
    """Fourier-transform a positive-axis Ioffe-time amplitude.

    This implements the reference convention

    ``Q(x) = (1/pi) integral_0^infinity dlambda cos(x lambda) H(lambda)``

    with ``lambda=z Pz``.  It is deliberately distinct from
    :func:`quasi_tmd_pdf`, whose prefactor ``1/(2*pi*Pz) * Pz**2/Pt**2``
    belongs to a different quasi-TMD convention.  Reusing that prefactor for
    the absolute spin-2 branch applies the Fourier normalization twice.

    ``H`` must be the already renormalized, explicitly real unpolarized
    amplitude.  A complex value with a material imaginary part is rejected
    rather than silently projected.  The integral is a finite-support
    diagnostic unless the caller supplies a separately justified tail;
    this function does not invent one.

    参数
    ----
    h_z : array_like
        正半轴 z≥0（从 0 开始）的已重整化实振幅 ``H(λ)``，形状 (nz,)
        或 (nz, nb)；复数据非零虚部被拒绝。
    z_grid : array_like
        一维 z 网格（fm），有限、严格递增、首点 0；长度匹配 h_z 首维。
    pz_gev : float
        纵向动量（GeV，有限正）；``λ = z_gev·Pz``。
    x_grid : array_like | None, 默认 ``linspace(0,1,201)``
        一维有限非空 x 网格。
    n_pts : int, 默认 2048
        在 λ 区间上均匀细化的积分节点数（≥2，拒 bool）。
    lambda_max : float | None
        可选积分上限（以 λ 单位，有限正）；实际取
        ``min(lambda_max, z_grid[-1]/fm_to_GeV·pz_gev)``。

    返回
    ----
    ``(x_grid, integral)``：``integral`` 形状 (nx,)（单 b）或 (nx, nb)；
    为 ``(1/π)∫_0^{λmax} cos(xλ)H(λ)dλ`` 的梯形积分近似。

    异常
    ----
    ValueError: h_z 维数/长度不符、非实数或有非零虚部；z_grid 非法；
        n_pts 非法；pz/lambda_max 非法；x_grid 非法。

    说明
    ----
    - λ 网格固定从 0 到 lambda_upper，n_pts 等距；H 在 λ 上逐列插值
      （复数据已在 ``_finite_real_array`` 拒绝，故只实数）。
    - 梯形权重：端点半权，内部半和；cos 偶函数，故负 x 同样适用。
    - 不注入尾模型：有限支撑截断是已知诊断限制，调用方需另行量化尾部。
    """
    h = np.asarray(h_z)
    z_fm = np.asarray(z_grid, dtype=float)
    if h.ndim == 1:
        h = h[:, None]
    h = _finite_real_array(h, "h_z")
    if z_fm.ndim != 1 or z_fm.size < 2:
        raise ValueError("z_grid 必须是一维且至少含两个点")
    if h.ndim != 2 or h.shape[0] != z_fm.size:
        raise ValueError("h_z 的 z 维必须与 z_grid 一致")
    if not np.isfinite(z_fm).all() or np.any(np.diff(z_fm) <= 0.0):
        raise ValueError("z_grid 必须全部有限且严格递增")
    if z_fm[0] != 0.0:
        raise ValueError("ioffe_time_distribution 的 z_grid 必须从 z=0 开始")
    if not (isinstance(n_pts, (int, np.integer)) and not isinstance(n_pts, bool)
            and n_pts >= 2):
        raise ValueError("n_pts 必须是至少为 2 的整数")

    pz_gev = _positive_finite_scalar(pz_gev, "pz_gev")
    lambda_grid = z_fm / fm_to_GeV * pz_gev
    lambda_upper = lambda_grid[-1]
    if lambda_max is not None:
        lambda_upper = _positive_finite_scalar(lambda_max, "lambda_max")
    lambda_upper = min(lambda_upper, lambda_grid[-1])

    lam = np.linspace(0.0, lambda_upper, n_pts)
    h_interp = np.empty((n_pts, h.shape[1]), dtype=np.float64)
    for b_index in range(h.shape[1]):
        h_interp[:, b_index] = np.interp(
            lam, lambda_grid, h[:, b_index])

    if x_grid is None:
        x_grid = np.linspace(0.0, 1.0, 201)
    x_grid = np.asarray(x_grid, dtype=float)
    if (x_grid.ndim != 1 or x_grid.size == 0
            or not np.isfinite(x_grid).all()):
        raise ValueError("x_grid 必须是非空有限一维数组")

    dlam = np.diff(lam)
    weights = np.empty_like(lam)
    weights[0] = 0.5 * dlam[0]
    weights[-1] = 0.5 * dlam[-1]
    weights[1:-1] = 0.5 * (dlam[:-1] + dlam[1:])
    weighted_h = h_interp * weights[:, None] * (1.0 / pi)
    integral = np.cos(np.multiply.outer(x_grid, lam)) @ weighted_h
    # ``cos`` is even, so the same positive-lambda formula is valid for a
    # signed diagnostic grid.  Keep the result shape convention aligned with
    # ``quasi_tmd_pdf`` for a single transverse separation.
    if h.shape[1] == 1:
        integral = integral[:, 0]
    return x_grid, integral


def scheme_c0_coefficient(z_fm, mu_gev, zs_fm=0.25):
    """Perturbative coordinate-space bridge used by the reference v2 chain.

    ``c0(z) = 5/6 log(z_eff^2 mu^2 exp(2 gamma_E)/4) + 3/2`` with
    ``z_eff=min(|z|,zs)`` in GeV^-1.  The local point is explicitly zero,
    matching the reference's local-grid convention; it is not an endpoint
    extrapolation of the bilocal logarithm.

    参数
    ----
    z_fm : array_like | float
        非负 z 值（fm）；负数会报错（与其它取绝对值的入口不同），
        z=0 返回 0（局域约定，不取对数）。
    mu_gev : float
        标度（GeV，有限正，拒 bool）。
    zs_fm : float, 默认 0.25
        冻结尺度（fm，有限正）；内部换算 GeV⁻¹ 后取 min(|z|,zs)。

    返回
    ----
    标量输入返回 float；数组同形 ndarray：
    ``(5/6) ln(z_eff² μ² e^{2γ_E}/4) + 3/2``（仅 z_eff>0 点）。
    异常：z 非有限或含负；mu/zs 非有限正时抛 ValueError。
    """
    z = np.asarray(z_fm, dtype=float)
    scalar_input = z.ndim == 0
    z = np.atleast_1d(z)
    if not np.isfinite(z).all() or np.any(z < 0.0):
        raise ValueError("z_fm must be finite and non-negative")
    mu_gev = _positive_finite_scalar(mu_gev, "mu_gev")
    zs_fm = _positive_finite_scalar(zs_fm, "zs_fm")
    z_eff = np.minimum(z / fm_to_GeV, zs_fm / fm_to_GeV)
    out = np.zeros_like(z_eff, dtype=float)
    positive = z_eff > 0.0
    out[positive] = (5.0 / 6.0) * np.log(
        z_eff[positive] ** 2 * mu_gev ** 2
        * np.exp(2.0 * gammaE) / 4.0) + 1.5
    return out[0] if scalar_input else out


def apply_scheme_c0_correction(x_tmd, scheme_c0_x, alpha_s, ca=CA):
    """Apply the one-loop ``-g F[c0*h]`` bridge at fixed order.

    计算 ``out = x_tmd − α_s C_A/(2π) · scheme_c0_x``（真耦合 α_s 口径）。
    参数：x_tmd、scheme_c0_x 形状必须完全相同（不自动广播）；均须有限；
    alpha_s 有限非负（拒 bool）；ca 有限（可为 0）。
    返回同形 ndarray（dtype 按 NumPy 提升）。
    异常：形状不一致、含非有限、alpha_s 负/非有限/布尔、ca 非有限时抛
    ``ValueError``。
    """
    value = np.asarray(x_tmd)
    correction = np.asarray(scheme_c0_x)
    if value.shape != correction.shape:
        raise ValueError("x_tmd and scheme_c0_x must have the same shape")
    if not np.isfinite(value).all() or not np.isfinite(correction).all():
        raise ValueError("scheme correction inputs must be finite")
    if isinstance(alpha_s, (bool, np.bool_)):
        raise ValueError("alpha_s must be a finite non-negative scalar")
    alpha_s = float(alpha_s)
    ca = float(ca)
    if not np.isfinite(alpha_s) or alpha_s < 0.0 or not np.isfinite(ca):
        raise ValueError("alpha_s must be non-negative and ca finite")
    return value - alpha_s * ca / (2.0 * np.pi) * correction


def _positive_finite_scalar(value, name):
    """校验标量为严格正的有限实数并返回 float。

    拒绝 bool/np.bool_（防止 True 当 1）、不可转 float、NaN/inf 与 ≤0；
    失败抛带参数名的 ``ValueError``。用于动量、标度、长度等物理正量。
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 必须是有限正数，不得为布尔值")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限正数") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} 必须是有限正数")
    return value


def _finite_real_array(values, name):
    """校验数组为有限实数，绝不静默丢弃非零虚部。

    规则：布尔 dtype 直接拒绝；复数数组若任一点 imag != 0 抛 ``ValueError``，
    全零虚部则取实部；转换 float 后要求全部有限。返回 float ndarray
    （可 0 维标量）。用于 CS 核/软函数/CFT 系数等必须实数的输入。
    """
    raw = np.asarray(values)
    if raw.dtype.kind == 'b':
        raise ValueError(f"{name} 必须是实数数组，不得为布尔数组")
    if np.iscomplexobj(raw):
        if np.any(np.imag(raw) != 0.0):
            raise ValueError(f"{name} 必须是实数值，不能静默丢弃虚部")
        raw = np.real(raw)
    result = np.asarray(raw, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} 必须全部有限")
    return result


def cs_kernel_from_ratio(hR_pz1, hR_pz2, pz1, pz2):
    """CS 核提取（LPC 2020 比值法）。

    K(b⊥) = ln|hR(z=z₀, b⊥, Pz₁)/hR(z=z₀, b⊥, Pz₂)| / ln(Pz₁/Pz₂)

    Args:
        hR_pz1/hR_pz2: 两动量下的重整化矩阵元（(nz, nb) 或 (nz,)）。
        pz1/pz2: 动量（GeV）。

    Returns:
        K(b⊥) 数组（沿 z=0 提取；若 z 维首点噪声大可用 z=z₀ 索引）。
        一维输入先转为 (1, nb)，最终返回形状 (nb,) 的 ndarray
        （nb=1 时为一元素数组，不是 Python float）。

    Raises:
        ValueError: 两输入形状不一致/非一维二维/空 z 轴；含非有限；
            pz1/pz2 非有限正或相等；z=0 行比值含 0/非有限。

    Notes:
        只取 z 维第 0 行（注释谓“沿 z=0 提取”，若需 z_ref 请用
        ``cs_kernel_two_momentum``）；取绝对值故符号翻转不进入核，
        但异号点也不会被此函数标记；统计门控需另一个入口。
    """
    h1 = _finite_real_array(hR_pz1, "hR_pz1")
    h2 = _finite_real_array(hR_pz2, "hR_pz2")
    if h1.shape != h2.shape:
        raise ValueError(f"hR_pz1/hR_pz2 形状不一致: {h1.shape} vs {h2.shape}")
    if h1.ndim == 1:
        h1, h2 = h1[:, None], h2[:, None]
    elif h1.ndim != 2:
        raise ValueError("hR_pz1/hR_pz2 必须是一维或二维数组")
    if h1.shape[0] == 0:
        raise ValueError("hR_pz1/hR_pz2 的 z 轴不得为空")
    pz1 = _positive_finite_scalar(pz1, "pz1")
    pz2 = _positive_finite_scalar(pz2, "pz2")
    if pz1 == pz2:
        raise ValueError("pz1 与 pz2 必须不同")
    ratio = h1[0] / h2[0]           # z=0 处（b⊥ 依赖保留）
    if not np.isfinite(ratio).all() or np.any(ratio == 0.0):
        raise ValueError(
            "CS kernel requires a finite nonzero hR ratio")
    return np.log(np.abs(ratio)) / np.log(pz1 / pz2)


def cs_kernel_two_momentum(c01, c02, pz1_gev, pz2_gev, z_ref=1,
                           k_clip=None, *, errors=None,
                           min_significance=None, require_same_sign=False):
    """两动量 c0 比值 CS 核提取——工程封装（整合 test9 示例内联实现）。

    与 cs_kernel_from_ratio 的差异：
        1) 直接吃裸 c0(z,b)（未经 z₀ 归一化，避免归一点噪声放大）；
        2) z_ref 可选参考 z 索引（默认 1：z=0 处 c0≡1 无信息，
           z=1 为最低含 Wilson 线信息的分离）；
        3) ``k_clip`` 仅在调用方显式要求时截断；默认保留原始核并让异常值
           暴露出来，不能用隐式 clip 把噪声伪装成有限物理结果。

    Args:
        c01/c02: 两动量裸矩阵元 (nz, nb) 或 (nb,)（同 z 网格）。
        pz1_gev/pz2_gev: 两动量（GeV）。
        z_ref: 参考 z 行索引（负数按 Python 惯例回绕）。
        k_clip: 可选 (K_min, K_max) 显式截断区间；默认不截断。
        errors: 可选，与 ``a[z_ref]/b_[z_ref]`` 同形的比值误差（bootstrap
            std）。给出时与 ``min_significance`` 联合使用。
        min_significance: 可选正数。``|ratio|/errors`` 低于该阈值的 b 点
            直接置 ``nan``（统计上不可识别，不得当作有限物理核）。
        require_same_sign: 为 True 时，两动量矩阵元符号相反的 b 点置
            ``nan``（符号翻转说明该点由噪声主导而非演化）。
    Returns:
        K(b⊥) 数组（沿所选 z 行）；被门控拒绝的点为 ``nan``。

    Raises:
        ValueError: 输入非一维二维/形状不一致/z 轴为空/非有限；pz 非有限正
            或相等；z_ref 越界；``errors`` 给出却未给 ``min_significance``；
            min_significance 非法负/非有限；比值为 0 或非有限；errors 形状
            无法广播/对齐或含负/非有限；k_clip 非二元或边界非有限/lo≥hi。

    Notes:
        - 一维输入按单 b 轴转成 (1, nb)，返回 (nb,)；二维返回 (nb,)（只取
          z_ref 行）。但默认 ``z_ref=1`` 在一维输入（z 轴长度 1）时会越界，
          故一维输入必须显式 ``z_ref=0``。
        - ``errors`` 是比值 ``c01[z_ref]/c02[z_ref]`` 的误差（bootstrap
          std），不是单通道误差；门控如下：err==0 时 significance=inf
          （不拒绝）；否则 ``|ratio|/err < min_significance`` 置 NaN。
        - ``require_same_sign`` 用 ``sign(a)*sign(b) < 0`` 判异号（零符号为
          0，不会判负；但比值含零之前已报错）。
        - ``k_clip`` 只能显式 opt-in，默认保留原始核以暴露噪声；clip 在
          门控之后作用于整数组（NaN 经 np.clip 仍为 NaN）。
        - 与 ``cs_kernel_from_ratio`` 不同，这里允许选 z_ref，且直接吃未
          归一化裸 c0（避免 z₀ 归一点噪声放大）。
    """
    a = _finite_real_array(c01, "c01")
    b_ = _finite_real_array(c02, "c02")
    if a.ndim == 1:
        a, b_ = a[None, :], b_[None, :]
    elif a.ndim != 2 or b_.ndim != 2:
        raise ValueError("c01/c02 必须是一维或二维数组")
    if a.shape != b_.shape:
        raise ValueError(f"c01/c02 形状不一致: {a.shape} vs {b_.shape}")
    if a.shape[0] == 0:
        raise ValueError("c01/c02 的 z 轴不得为空")
    pz1_gev = _positive_finite_scalar(pz1_gev, "pz1_gev")
    pz2_gev = _positive_finite_scalar(pz2_gev, "pz2_gev")
    if pz1_gev == pz2_gev:
        raise ValueError("pz1_gev 与 pz2_gev 必须不同")
    z_ref = int(z_ref if z_ref >= 0 else len(a) + z_ref)
    if not (0 <= z_ref < len(a)):
        raise ValueError(f"z_ref={z_ref} 超出 z 维 [0, {len(a)-1}]")
    if errors is not None and min_significance is None:
        raise ValueError("给出 errors 时必须同时给出 min_significance")
    if min_significance is not None:
        min_significance = float(min_significance)
        if not np.isfinite(min_significance) or min_significance < 0.0:
            raise ValueError("min_significance 必须是非负有限数")
    ratio = a[z_ref] / b_[z_ref]
    if not np.isfinite(ratio).all() or np.any(ratio == 0.0):
        raise ValueError(
            "CS kernel requires a finite nonzero c0 ratio")
    if k_clip is not None:
        if len(k_clip) != 2:
            raise ValueError("k_clip 必须是 (K_min, K_max) 二元组或 None")
        lo, hi = (float(k_clip[0]), float(k_clip[1]))
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError("k_clip 边界必须是有限数且 K_min < K_max")
        k_clip = (lo, hi)
    # 中心估计：两动量比值的对数除以 Pz 比值对数（取 |ratio| 故符号翻转
    # 不进入绝对值，但 require_same_sign 会另行拒绝异号点）。
    k = np.log(np.abs(ratio)) / np.log(pz1_gev / pz2_gev)
    if errors is not None:
        # 误差门控：接受可广播或同元素数（可 reshape）的误差数组，并统一到
        # ratio 形状；err>0 时 significance=|ratio|/err，否则 inf（保留）。
        err = np.asarray(errors, dtype=float)
        if err.shape != ratio.shape:
            try:
                err = np.broadcast_to(err, ratio.shape).copy()
            except ValueError:
                if err.size == ratio.size:
                    err = err.reshape(ratio.shape)
                else:
                    raise ValueError(
                        f"errors 形状 {err.shape} 无法匹配比值 {ratio.shape}")
        if not np.all(np.isfinite(err)) or np.any(err < 0.0):
            raise ValueError("errors 必须为非负有限数组")
        with np.errstate(divide="ignore", invalid="ignore"):
            significance = np.where(err > 0.0, np.abs(ratio) / err, np.inf)
        rejected = significance < min_significance
        k = np.where(rejected, np.nan, k)
    if require_same_sign:
        opposite = np.sign(a[z_ref]) * np.sign(b_[z_ref]) < 0.0
        k = np.where(opposite, np.nan, k)
    return np.clip(k, *k_clip) if k_clip is not None else k


def flow_scale_mask(z_over_a, tau, radius_factor=1.0, include_local=True):
    """Return the scale-separated flow window in lattice coordinates.

    The gradient-flow smoothing radius is ``sqrt(8*tau)`` in lattice units.
    For a nonlocal bilinear of length ``z`` one requires
    ``sqrt(8*tau) < radius_factor * z``.  The local ``z=0`` point cannot
    satisfy that inequality by construction; it may be retained only as an
    explicitly separate local-matching input.  This helper therefore treats
    ``z=0`` according to ``include_local`` and does not silently claim that a
    local/endpoint conversion validates the bilinear window.

    参数
    ----
    z_over_a : array_like
        非负有限格点距离 ``z/a``，一维非空实数数组。
    tau : float
        无量纲流时间 ``t/a²``，有限非负（拒 bool）。
    radius_factor : float, 默认 1.0
        允许的半径因子（严格正）：判据 ``sqrt(8τ) < radius_factor·z``。
    include_local : bool, 默认 True
        是否把 ``z=0`` 点纳入 mask（仅作为独立的局域匹配输入，不代表
        非局域窗口通过）。

    返回
    ----
    与 z_over_a 同形的 bool 数组：
    ``(z>0) & (sqrt(8τ) < radius_factor·z)``，再按需 ``|= (z==0)``。
    异常：输入非一维/空/复数/非有限/含负；tau 负/非有限；radius_factor
    非正；include_local 非 bool 时抛 ValueError。
    """
    z = np.asarray(z_over_a)
    if z.ndim != 1 or z.size == 0:
        raise ValueError("z_over_a 必须是非空一维数组")
    if np.iscomplexobj(z) or not np.issubdtype(z.dtype, np.number):
        raise ValueError("z_over_a 必须是实数数组")
    z = np.asarray(z, dtype=float)
    if not np.isfinite(z).all() or np.any(z < 0.0):
        raise ValueError("z_over_a 必须为非负有限格点距离")
    if isinstance(tau, (bool, np.bool_)):
        raise ValueError("tau 必须是有限非负标量")
    try:
        tau = float(tau)
    except (TypeError, ValueError) as exc:
        raise ValueError("tau 必须是有限非负标量") from exc
    if not np.isfinite(tau) or tau < 0.0:
        raise ValueError("tau 必须是有限非负标量")
    radius_factor = _positive_finite_scalar(radius_factor, "radius_factor")
    if not isinstance(include_local, (bool, np.bool_)):
        raise ValueError("include_local 必须是布尔值")
    radius = np.sqrt(8.0 * tau)
    mask = (z > 0.0) & (radius < radius_factor * z)
    if include_local:
        mask |= z == 0.0
    return mask


def soft_function_intrinsic(R_square, b_perp, mu=2.0):
    """内禀软函数 S_I(b⊥, μ)（从平方比值矩阵元提取的框架）。

    S_I(b⊥) = R²(b⊥)/R²(b⊥→0) 型归一（文献中常取短距归一化），
    此处实现通用归一化框架：输入逐 b⊥ 的比值矩阵元，输出归一化软函数。

    参数
    ----
    R_square : array_like
        一维非空有限实数组（逐 b⊥ 的平方比值矩阵元）。
    b_perp : 忽略（仅为接口保留，不参与计算/校验）。
    mu : 忽略（仅作约定标注）。

    返回
    ----
    同形 ndarray：``R / R[0]``（注意代码直接除参考点，不再平方；虽然
    参数名 R_square 与注释含平方记号，实际实现是线性归一）。
    异常：非一维/空/含非有限/参考点 R[0]==0 时抛 ValueError。
    """
    R = np.asarray(R_square, dtype=float)
    if R.ndim != 1 or R.size == 0:
        raise ValueError("R_square 必须是非空一维数组")
    if not np.isfinite(R).all():
        raise ValueError("R_square 必须全部为有限值")
    if R[0] == 0.0:
        raise ValueError("R_square 的参考点不得为零")
    return R / R[0]


def tmd_matching_hybrid(x_grid, y_grid=None, b_perp=None, mu=2.0, pz_gev=2.0,
                        cs_kernel=None, soft_factor=None, pz_scale=2.0,
                        x_tmd=None, lambda_s_fm=0.3,
                        return_metadata=False, alpha_s=None,
                        matching_order=1):
    """混合方案 TMD 匹配（Eq.:matching_tmd 的离散实现，1 圈核）。

    x·g̃(x, b⊥) = ∫(dy/|y|)·C^hybrid(x/y, λs, μ/(yPz))
                  ·[y·g(y, b⊥)/√S_I(b⊥,μ)]·exp[½ln(ζz/ζ)·K(b⊥)]

    1 圈匹配核 C^hybrid(ξ) = δ(1−ξ) + (α_s C_A/2π)·g_xy(ξ)，其中
    g_xy 复用 _matching._matching_kernels 的胶子核 g_0..g_3（ξ<0/0<ξ<1/ξ>1
    分区 + g_0 的 Si 项，含 μ/(yPz) 标度与 λ_s 截断）。

    数值结构：离散卷积 ``K`` 包含 ξ 三分区核和固定的 ``y=x`` counterterm，
    严格按一圈作 ``q - α_s C_A/(2π) K q``；不做矩阵逆，也不把已修正量
    再次送入非截断乘积。

    Args:
        x_grid: 输出 x 网格（(0,1)）。
        y_grid: 积分 y 网格；None 时取 x_grid（当前离散矩阵结构要求同维）。
        b_perp: b⊥（fm，标记用）。
        mu: 匹配标度（GeV）。
        pz_gev: Pz（GeV）。
        cs_kernel: 必填 K(b⊥)（标量或数组）。未测量时必须显式提供 0
            并把结果标为 proxy，不能依赖函数默认值。
        soft_factor: 必填的原始内禀软函数 ``S_I(b⊥)``（标量或数组），不是它的
            平方根；函数内部按公式除以 ``sqrt(S_I)``。未测量时必须显式提供 1
            并把结果标为 proxy。
        pz_scale: 参考快度标度 ζ 对应的动量（GeV）。
        x_tmd: 输入光锥 TMD y·g(y, b⊥)（数组，与 y_grid 同形）。
        lambda_s_fm: 大 λ 截断（fm，默认 0.3，同 _matching.hR_PDF）。
        return_metadata: 为 True 时额外返回匹配状态字典。
        alpha_s: 可选显式固定耦合。工作流必须把端点转换、绝对归一化和
            matching 使用同一值；None 仅保留历史 A_s_run 计算路径。
        matching_order: 匹配核阶数。**只接受 1**：本库的离散核是
            ``g_0..g_3`` 的一圈实现，两圈核 ``g^{(2)}(ξ)`` 未进入本库（已吸收的
            参考材料给的是有限转换 ``D_Γ``/``C₀``/端点 ``U,H,P``，不是 LaMET
            匹配核）。传 2 会显式抛 ``NotImplementedError`` 并说明可用的两圈
            入口，而不是静默退回一圈。两圈的**端点**修正在
            :func:`~pyqcd.renorm._gradient_flow_quasi.match_one` 的
            ``endpoint_order=2``，两圈的**局域归一化**在
            :func:`~pyqcd.renorm._nnlo.local_ratio_factor`。
    Returns:
        ``(x_grid, x·g̃(x,b⊥))``；``return_metadata=True`` 时再附状态字典。

        ``out`` 形状为 ``(len(x_grid), nb)``；当 ``nb == 1``（输入
        ``x_tmd`` 为 ``(ny,)`` 或 ``(ny,1)``）时压平为 ``(len(x_grid),)``。数值计算：
        ``v = x_tmd * rap / sqrt(S)``（逐 b 列），树级插值 ``interp(x, y, v)``，
        再减 ``coupling·(K @ v)``；K 为 ``_matching_matrix(y, x, ...)``
        （尺度 y/x 方向见该函数）。

    Raises:
        ValueError: x_grid/y_grid 不满足均匀校验；matching_order≠1 时抛
            ``NotImplementedError``；x_tmd 缺省/维数不符/y 轴长度不匹配/
            含非有限；mu/pz_gev/pz_scale/lambda_s_fm 非法；cs_kernel 或
            soft_factor 未显式提供；K/S 长度既非 1 又非 nb；S 含 ≤0；
            快度演化因子出现非有限；alpha_s 显式传入时非法。

    Notes:
        - **显式参数策略**：``cs_kernel`` 与 ``soft_factor`` 为必填（None 报错）；
          二者长度可为 1（广播到 nb）或 nb；``soft_factor`` 传原始
          ``S_I(b⊥,μ)``（内部取 ``sqrt``），不是平方根。
        - 快度演化：``rap[y_idx, b] = exp(0.5·ln((2|y|Pz)²/(2 pz_scale)²)·K[b])``；
          注意索引是 **y（输入网格）** 而不是 x；这与文档公式中 ζ_z 和
          卷积输入 y·g(y) 对应。若 K 为 proxy 0 或 S 为 proxy 1，metadata
          的 ``proxy_terms`` 会列出并保持 ``physical_acceptance=False``。
        - 耦合：``alpha_s`` 显式传入时用该真耦合（非负，拒 bool），来源标
          ``explicit_input``；否则 ``A_s_run(mu)*4π``，来源标
          ``A_s_run(mu)*4*pi``。耦合在匹配前计算，不进入端点/软因子。
        - metadata 键包含 status/schema/order 信息、alpha_s/source、x/y support
          与网格大小、light_cone_matching 等；默认路径键值不得随意修改。
        - 与 ``hR_PDF`` 的网格方向约定需保持同源（x 与 y 网格同维时才可
          直接矩阵乘；若 y_grid 非 None 但长度与 x 不同会因矩阵乘报形状错）。
    """
    x = _validate_uniform_grid(x_grid, "x_grid")
    y = (x if y_grid is None
         else _validate_uniform_grid(y_grid, "y_grid"))
    if matching_order != 1:
        raise NotImplementedError(
            f"tmd_matching_hybrid 只有一圈核 g_0..g_3；"
            f"matching_order={matching_order!r} 不受支持。两圈 LaMET 匹配核 "
            "g^(2)(ξ) 不在本库（已吸收参考材料给的是有限转换 D_Γ/C₀ 与端点 "
            "U/H/P）。可用的两圈入口：match_one(endpoint_order=2)（端点）与 "
            "local_ratio_factor(order=2)（局域归一化）")
    if x_tmd is None:
        raise ValueError("x_tmd 不得为 None")
    yg = np.asarray(x_tmd)
    if yg.ndim not in (1, 2):
        raise ValueError("x_tmd 必须是一维或二维数组")
    if yg.ndim == 1:
        yg = yg[:, None]
    if yg.shape[0] != len(y) or yg.shape[1] == 0:
        raise ValueError("x_tmd 的 y 轴必须与 y_grid 一致且不得为空")
    if not np.isfinite(yg).all():
        raise ValueError("x_tmd 必须全部有限")
    nb = yg.shape[1]
    n = len(x)
    mu = _positive_finite_scalar(mu, "mu")
    pz_gev = _positive_finite_scalar(pz_gev, "pz_gev")
    pz_scale = _positive_finite_scalar(pz_scale, "pz_scale")
    lambda_s_fm = _positive_finite_scalar(lambda_s_fm, "lambda_s_fm")
    if cs_kernel is None:
        raise ValueError("cs_kernel 必须显式提供；proxy 使用 0 也要写明")
    if soft_factor is None:
        raise ValueError("soft_factor 必须显式提供；proxy 使用 1 也要写明")

    lambda_s = lambda_s_fm / fm_to_GeV * pz_gev
    # 与 _matching.hR_PDF 同构：A_s ≡ α_s/(4π)，×4π 还原真耦合
    # （zengch 端 matching*.py 均为 alpha_s = A_s(mu)*4π）
    if alpha_s is None:
        alpha_s = A_s_run(mu) * 4.0 * pi
        alpha_s_source = "A_s_run(mu)*4*pi"
    else:
        if isinstance(alpha_s, (bool, np.bool_)):
            raise ValueError("alpha_s 必须是有限非负标量")
        try:
            alpha_s = float(alpha_s)
        except (TypeError, ValueError) as exc:
            raise ValueError("alpha_s 必须是有限非负标量") from exc
        if not np.isfinite(alpha_s) or alpha_s < 0.0:
            raise ValueError("alpha_s 必须是有限非负标量")
        alpha_s_source = "explicit_input"

    matrix = _matching_matrix(y, x, pz_gev, mu, lambda_s)
    coupling = alpha_s * CA / (2.0 * pi)

    # 快度演化因子与软函数（逐 b⊥）。准 TMD 的固有快度标度是
    # ζ_z=(2|y|Pz)^2 作用于卷积输入 y*g(y)，而不是输出 x。
    K = _finite_real_array(cs_kernel, "cs_kernel").ravel()
    S = _finite_real_array(soft_factor, "soft_factor").ravel()
    if K.size == 0 or S.size == 0:
        raise ValueError("cs_kernel 与 soft_factor 不得为空")
    if K.size not in (1, nb):
        raise ValueError(
            f"cs_kernel length must be 1 or b-axis length {nb}; got {K.size}")
    if S.size not in (1, nb):
        raise ValueError(
            f"soft_factor length must be 1 or b-axis length {nb}; got {S.size}")
    K = np.broadcast_to(K, (nb,))
    S = np.broadcast_to(S, (nb,))
    if np.any(S <= 0.0):
        raise ValueError("soft_factor 必须严格为正")
    # Rapidity evolution multiplies the input distribution y*g(y), before
    # the convolution with C(x/y).  It must not be indexed by the output x.
    y_abs = np.abs(y)
    zeta_z = (2.0 * y_abs[:, None] * pz_gev) ** 2
    zeta_ref = (2.0 * pz_scale) ** 2
    rap = np.exp(0.5 * np.log(zeta_z / zeta_ref) * K[None, :])
    if not np.isfinite(rap).all():
        raise ValueError("快度演化因子含非有限值")

    out = np.empty((n, nb), dtype=np.result_type(yg.dtype, matrix.dtype,
                                                  rap.dtype, S.dtype))
    # 逐 b⊥ 列：先对输入 y·g(y) 乘快度演化与 1/√S_I，再在 y 网格上作树级
    # 恒等插值（δ 部分）并把一圈 K 矩阵作用于同一 v；因矩阵按 y 列对齐，
    # x 与 y 网格不同维时矩阵乘会外露形状错误。
    for j in range(nb):
        v = yg[:, j] * rap[:, j] / np.sqrt(S[j])
        if np.iscomplexobj(v):
            tree = (
                np.interp(x, y, v.real)
                + 1j * np.interp(x, y, v.imag)
            )
        else:
            tree = np.interp(x, y, v)
        out[:, j] = tree - coupling * (matrix @ v)
    if nb == 1:
        out = out[:, 0]
    if return_metadata:
        proxy_terms = []
        if np.all(K == 0.0):
            proxy_terms.append("cs_kernel_zero")
        if np.all(S == 1.0):
            proxy_terms.append("soft_factor_one")
        metadata = {
            "status": "one_loop_hybrid_matching_diagnostic",
            "cs_kernel": "explicit_input",
            "soft_factor": "explicit_input",
            "soft_factor_definition": "S_I(b_perp), consumed as sqrt(S_I)",
            "proxy_terms": proxy_terms,
            "physical_acceptance": False,
            "rapidity_scale": "zeta_z=(2*abs(y)*pz_gev)^2",
            "reference_rapidity_scale": "zeta_ref=(2*pz_scale)^2",
            "light_cone_matching": "one_loop_gg_only_diagnostic",
            "matching_order": 1,
            "two_loop_kernel": "unavailable",
            "two_loop_kernel_reason": (
                "已吸收文献只给有限转换系数（D_Γ、C₀、胶子端点 U/H/P），"
                "未给两圈 LaMET 匹配核 g^(2)(ξ)"),
            "two_loop_endpoint_hook": "match_one(endpoint_order=2)",
            "two_loop_local_normalization": (
                "local_ratio_factor(order=2)"),
            "alpha_s": float(alpha_s),
            "alpha_s_source": alpha_s_source,
            "x_support": [float(x[0]), float(x[-1])],
            "y_support": [float(y[0]), float(y[-1])],
            "x_grid_size": int(len(x)),
            "y_grid_size": int(len(y)),
        }
        return x, out, metadata
    return x, out


def _alpha_s(mu, Lambda_QCD=0.23, nf=3.0):
    """延迟/封装调用 ``_const.alpha_s``：返回真耦合 α_s(mu)。

    参数同 ``_const.alpha_s``（mu、Lambda_QCD 同单位、nf）；定义域与
    布尔校验由底层执行。仅 SFTX 系数使用。
    """
    return _alpha_s_const(mu, Lambda_QCD, nf)


# ═══════════════════════════════════════════════════════════════════
# SFTX：小流时展开匹配系数（梯度流 → MS-bar，1 圈）
# ═══════════════════════════════════════════════════════════════════

_HBARC_GEV_FM = 0.1973269804


def flow_time_gev_m2(tau, a_fm):
    """把 ``tau=t/a^2`` 与 ``a[fm]`` 换成物理流时间 ``t[GeV^-2]``。

    公式 ``t = tau · (a_fm / _HBARC_GEV_FM)²``，使用 CODATA ħc
    0.1973269804 GeV·fm（与 ``_ensembles.fm_to_GeV=0.197`` 不同）。
    参数：tau 无量纲流时间、a_fm 格距（fm），两者均须有限正（float
    转换，bool 会因 True→1.0 被接受——既有行为）。
    返回 float（GeV⁻²）；非有限/≤0 抛 ValueError。
    """
    tau = float(tau)
    a_fm = float(a_fm)
    if not (np.isfinite(tau) and tau > 0.0):
        raise ValueError('tau 必须是有限正数')
    if not (np.isfinite(a_fm) and a_fm > 0.0):
        raise ValueError('a_fm 必须是有限正数')
    return tau * (a_fm / _HBARC_GEV_FM) ** 2


def _resolve_sftx_flow_time(t_gev_m2, tau, a_fm):
    """解析 SFTX 的流时间输入：``t_gev_m2`` 与 ``(tau, a_fm)`` 必须二选一。

    - 显式 ``t_gev_m2`` 提供且 tau/a_fm 均 None：校验有限正后返回；
    - tau 与 a_fm 同时提供且 t_gev_m2 None：经 ``flow_time_gev_m2`` 换算；
    - 同时提供、都未提供或只提供一个 lattice 参数：抛 ValueError。
    """
    explicit = t_gev_m2 is not None
    lattice = tau is not None or a_fm is not None
    if explicit == lattice:
        raise ValueError(
            '须且只能提供 t_gev_m2，或同时提供 tau 与 a_fm')
    if explicit:
        t_gev_m2 = float(t_gev_m2)
        if not (np.isfinite(t_gev_m2) and t_gev_m2 > 0.0):
            raise ValueError('t_gev_m2 必须是有限正数')
        return t_gev_m2
    if tau is None or a_fm is None:
        raise ValueError('tau 与 a_fm 必须同时提供')
    return flow_time_gev_m2(tau, a_fm)


def sftx_gluon_matching_coeff(*, mu, t_gev_m2=None, tau=None, a_fm=None,
                               Lambda_QCD=0.23, nf=3.0):
    """胶子算符的 SFTX 1 圈匹配系数（Suzuki 2013 / Mereghetti 2022）。

    O_MS(μ) = [1 + α_s(μ)/(4π)·c(t,μ)]·O_flow(t)

    c(t,μ) = 2·b₀·ln(2μ²t) + c₁
    其中 b₀ = 11 − 2Nf/3，c₁ = 2·b₀·γ_E 为常数项
    （胶子能量动量张量/双线性算符的 1 圈 SFTX 常数项，Suzuki 2013）。

    Args:
        mu: MS-bar 标度（GeV）。
        t_gev_m2: 物理流时间（GeV⁻²）。
        tau/a_fm: 或提供无量纲 ``tau=t/a²`` 与格距（fm），内部严格换算。
    Returns:
        (alpha_s/(4π), c(t,μ))——匹配系数。

    Raises:
        ValueError: ``t_gev_m2`` 与 ``(tau,a_fm)`` 同时提供或都未提供；
            只给 tau/a_fm 之一；t/mu/a/tau 非有限正；mu/Λ 定义域外（由
            ``_const.alpha_s`` 抛）。

    Notes:
        - ``c(t,μ)=2 b₀ (ln(2μ²t)+γ_E)``，其中 ``b₀=b0(nf)=11−2nf/3``；
          返回第一项 ``alpha_s/(4π)`` 供调用方写成
          ``O_MS = O_flow·(1 + a_s·c)``。
        - 关键：系数使用真耦合 ``alpha_s(mu,Lambda_QCD,nf)`` 后再除 4π；
          c 中的 ln(2μ²t) 是 SFTX 一圈小流时对数。该函数只写入
          ``O_MS = [1+a_s c] O_flow`` 的匹配系数，不自动加两圈。
    """
    t = _resolve_sftx_flow_time(t_gev_m2, tau, a_fm)
    al4pi = _alpha_s(mu, Lambda_QCD, nf) / (4.0 * np.pi)
    b0_ = b0(nf)
    # 1 圈 SFTX：O_MS(μ) = O_flow(t)·[1 + α_s/(4π)·(2b₀·ln(2μ²t) + 2b₀·γ_E)]
    c = 2.0 * b0_ * (np.log(2.0 * mu ** 2 * t) + gammaE)
    return al4pi, c


def sftx_energy_density_t0(E_t, *, mu, t_gev_m2=None, tau=None, a_fm=None,
                           Lambda_QCD=0.23, nf=3.0):
    """⟨E(t)⟩ 的 SFTX → MS-bar ⟨¼F²⟩(μ)（Suzuki 2013）。

    ⟨E(t)⟩ = 3(N²−1)/(16π²t²)·[1 + α_s/(4π)·(2b₀·ln(2μ²t) + c₂)]·(1 + O(t·⟨F²⟩/Nc))

    此处实现 ⟨¼F²⟩_MS = E(t)/[1 + α_s/(4π)·c(t)] 的 1 圈反解。

    参数
    ----
    E_t : array_like | float
        流能量密度 ``⟨E(t)⟩``（有限，数组或标量）。
    mu : float (keyword-only)
        目标 MS-bar 标度（GeV，有限正）。
    t_gev_m2 / tau / a_fm :
        二选一提供流时间（同 :func:`sftx_gluon_matching_coeff`）。
    Lambda_QCD, nf : α_s 一圈参数。

    返回
    ----
    与 ``E_t`` 同形数组（后端按 NumPy 广播）；标量输入返回 0 维/标量结果。
    注意：文档整式里的括号内 ``+c₂`` 是原文记号；代码实际用
    ``c(t,μ)=2b₀(ln(2μ²t)+γ_E)`` 的一圈反解。
    异常：E_t 非有限、时间解析失败或 alpha_s 非法时抛 ValueError。
    """
    al4pi, c = sftx_gluon_matching_coeff(
        mu=mu, t_gev_m2=t_gev_m2, tau=tau, a_fm=a_fm,
        Lambda_QCD=Lambda_QCD, nf=nf)
    return np.asarray(E_t) / (1.0 + al4pi * c)
