"""重整化：自重整化 Z_R、混合方案、NLO 匹配、连续极限外推、梯度流、TMD 提取。

本子包在 PyQCD 物理链中的定位
-----------------------------
``pyqcd.renorm`` 是 PyQCD 的**重整化与提取核心子包**，位于格点观测量
（``pyqcd.operator`` 的 Clover/staple 算符、``pyqcd.contraction`` 的收缩、
``pyqcd.analysis`` 的比值拟合）与最终物理报告之间。它把裸格点矩阵元推进到
**梯度流重整化（GRF）方案下的核子胶子 TMD-PDF**：
    裸矩阵元 → 混合方案（比值 + 自重整化 Z_R）→ λ 外推 → 傅里叶变换
    → NLO 匹配 → 连续极限外推，
并以 Wilson flow（Monahan–Orginos 2017；物理流时间 t=3a²）为 UV 正规化手段。

本子包由 17 个模块组成，本 ``__init__`` 只做**显式 re-export 门面**：把各
私有模块（前缀 ``_``）中的公开函数/常量按物理环节集中导出，并冻结 ``__all__``。
实际算法与公式推导均在各子模块中实现；使用前请阅读对应模块的详细文档，
不要仅凭导出名猜测调用约定（尤其是耦合口径 ``α_s`` vs ``A_s``、ħc 取值与
`z` 的 fm/GeV⁻¹ 单位）。

物理背景与关键约定
------------------
1. **梯度流**：Wilson flow 是 Luescher (2010) 的 Wilson 作用量梯度流，
   RK3 积分，接口参数 ``tau = t/a²`` 无量纲；物理方案 t=3a² 传
   ``tau=3``（``_gradient_flow``）。
2. **胶子 TMD 算符**：Clover 场强 ``F_μν``、对偶场强 ``F̃``、基础表示
   staple Wilson 线，以及可乘性组合
   ``O = M^{ti;ti} + M^{tj;tj} − 2 M^{ij;ij}``（``_tmd``）。
3. **混合方案**：短距 ``|z| < z_s`` 用比值 ``hB(z,Pz)/hB(z,0)``；长距
   ``|z| ≥ z_s`` 用自重整化 ``hB(z,Pz)/Z_R(z)`` 乘锚点 ``η_s``（``_hybrid``、
   ``_zr``）。λ 外推形式 ``l₁ λ^{−a₁} e^{−λ/λ₀}``；傅里叶变换 cos/hermitian
   双通道。
4. **耦合与常数口径**：``_const`` 中 ``alpha_s(mu)`` 为真耦合，``A_s(mu)``
   为 zengch 惯例 ``α_s/(4π)``；上层匹配/端点/NLO 公式共用 ``a_s`` 口径，
   需要真耦合时显式乘 ``4π``。系数计算中多处直接写死 ``α_s=0.296``。
5. **单位**：z、b⊥、L 等长度输入多用 fm，内部换算到 GeV⁻¹ 或 GeV。
   注意历史 ``_ensembles.fm_to_GeV = 0.197`` GeV·fm 与高精度模块中的
   CODATA ``HBARC_GEV_FM = 0.1973269804`` GeV·fm 不同（差约 0.166%），
   两者不得混用于同一条高精度对数。
6. **张量布局**：规范场 ``(Nt,Nz,Ny,Nx,4,3,3)``（t,z,y,x 序）；
   颜色矩阵形状 ``(…,3,3)``；TMD OPE 六轴为
   ``(projection,channel,orientation,component,z,t)``。
7. **后端**：支持 numpy / cupy / torch，经 ``pyqcd.tools._backend.get_backend``
   取得后端算子；本子包的核函数多为 NumPy 纯数组运算，与后端数据交界处
   会显式 ``asnumpy`` 或按后端广播。

主要公开 API 一览（按模块/物理环节）
------------------------------------
- **常数与系综**（``_const``、``_ensembles``）：
  ``CA/CF/gammaE/pi/alpha_s/A_s/b0``；``fm_to_GeV/a_len_set/Nl_set/
  pion_mass_set/MPI_PHYSICAL/pz_to_gev``。
- **自重整化 Z_R**（``_zr``）：
  ``Z_MS/th_hB/th_ZR/cost_function/cost_function_all/fit_ZR/ZRDataset/
  build_hB_dataset/boot_covariance/prepare_zr_dataset/prepare_zr_datasets/
  make_zr_dataset/fit_ZR_samples/summarize_ZR_samples``。
- **混合方案 / λ 外推 / 傅里叶**（``_hybrid``）：
  ``hR_z_Pz/hR_lambda_fit_form/fit_hR_lambda/hR_lambda/hR_x``。
- **NLO 匹配**（``_matching``）：
  ``hR_PDF/C_gluon_ratio/C/Si``。
- **连续极限联合外推**（``_extrapolate``）：
  ``hR_form/build_fit_data/fit_hR_PDF_extrap/fit_hR_PDF_extrap_boot``。
- **两圈有限转换 / 线质量核 / 解析尾**（``_nnlo``、``_line_mass``、``_tail``）：
  ``flow_log/local_ratio_coefficients/local_ratio_factor/
  gluon_endpoint_coefficients/gluon_endpoint_factor/short_distance_c0/
  HBARC_GEV_FM``；``flow_radius/one_loop_amplitude/line_mass_kernel/
  line_mass_kernel_remainder/line_mass/effective_slope/finite_segment_kernel/
  h3_log_difference``；``tail_shape/tail_amplitude_fit/analytic_tail_fourier/
  tail_fourier_continuum/abrupt_cutoff_error``。
- **胶子 ratio-scheme 匹配核 / 局域短距 OPE / RGR-LRR**（``_gluon_matching``、
  ``_gluon_short_distance``）：
  ``momentum_scale_log/gluon_momentum_kernel_gg/gq/
  gluon_coordinate_kernel_gg/gq/gluon_ratio_kernel/
  gluon_ratio_kernel_coordinate/gluon_hybrid_kernel_addition/
  gluon_direct_kernel_delta/gluon_ope_moment_coefficients/
  gluon_ratio_moment_shift/gluon_ratio_moment_coefficients/
  lo_splitting_function/lo_splitting_delta/lo_splitting_moment/
  APV_N_A/APV_B_R/APV_D1/APV_R_A0/gluon_apv_renormalon_sum/
  singlet_rgr_evolution/rgr_natural_scale``；
  ``short_distance_log/agl_alpha_factor/gluon_local_spin2_coefficients/
  gluon_local_scalar_coefficients/gluon_local_tensor_projections/
  gluon_local_short_distance_ope/gluon_local_zms_reference/
  gluon_local_mixing_from_projection/gluon_normalized_endpoint_factor/
  gluon_unpolarized_endpoint_inverse/gluon_short_distance_c0/
  gluon_t_minus_s_rgr_reference``。
- **梯度流及流→准转换**（``_gradient_flow``、``_gradient_flow_quasi``）：
  ``wilson_flow/wilson_flow_step/flow_derivative/staple_6/
  wilson_action_density/flow_action_density/scale_setting_t0/proj_su3``；
  ``GEV_FM/FLOW_TO_QUASI_SCHEMA/coefficients/
  gradient_flow_to_quasi_coefficients/match_one/
  match_gradient_flow_ope_to_quasi/local_spin2_coefficients``。
- **TMD 算符与提取**（``_tmd``、``_tmdextract``）：
  ``staple_wilson_line/staple_wilson_line_2d/M_mu_lambda_nu_rho/
  gluon_tmd_operator/tmd_matrix_elements/tmd_matrix_elements_time/
  full_channel_tmd_ope_time/full_channel_tmd_ope_time_2d/
  gradient_flow_renormalized_tmd/self_renormalized_ratio/
  invariant_amplitude/collins_soper_kernel/scan_staple_length/
  fit_staple_plateau``；
  ``quasi_tmd_pdf/quasi_pdf_gluon/cs_kernel_from_ratio/
  cs_kernel_two_momentum/flow_scale_mask/soft_function_intrinsic/
  tmd_matching_hybrid/ioffe_time_distribution/scheme_c0_coefficient/
  apply_scheme_c0_correction/sftx_gluon_matching_coeff/
  sftx_energy_density_t0/flow_time_gev_m2``。
- **SDR 软因子 / rapidity subtraction**（``_soft``）：
  ``Z_E/sqrt_Z_E/rapidity_subtraction/
  msbar_tmd_reference_matrix_element/
  short_distance_renormalization_factor/sdr_renormalized_tmd/
  soft_factor_rectangle/soft_subtraction_factor/soft_subtraction``。

数据流 / 上下游依赖
-------------------
- 上游：``pyqcd.tools._backend``（numpy/cupy/torch 适配）、
  ``pyqcd.operator._gluon_ope``（Clover/对偶场强）、
  ``pyqcd.gauge.wilson_rectangle``（矩形 Wilson 圈）、
  ``pyqcd.analysis._ratio_fit.fit_constant_window``（staple 平台拟合）、
  ``scipy``/``numpy``，以及调用方提供的 dict/数组数据。
- 下游：``pyqcd.pipeline`` 与 ``pyqcd.testing``（TMD-PDF 工作流、
  冻结基线回归、两圈/线质量/解析尾契约、胶子匹配契约等）消费本子包 API；
  ``pyqcd.analysis`` 也复用部分物理系数。
- 本子包不 import ``refer/``，也不 import ``pyqcd.testing``；§各模块是
  refer 逻辑的独立自包含实现。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> from pyqcd.renorm import wilson_flow, hR_x, alpha_s, A_s
>>> V = wilson_flow(U, tau=3.0, eps=0.01)          # 梯度流到 t=3a²
>>> alpha_s(2.0), A_s(2.0)                         # 真耦合 vs α_s/(4π)
>>> x, xg = hR_x(x_grid, Pz, lam_extra, l1, a1, lam0, zs,
...              z_data, hR_pz, hR_0, zr_fit, conf)

注意事项 / 设计边界
-------------------
- **接口齐全不等于物理闭环**：CS 核、软因子、匹配阶数与连续极限仍须由
  调用方提供并验证；多数新增模块/入口标注 ``physical_acceptance=False``，
  并显式声明两圈 LaMET 匹配核 ``g^(2)(ξ)`` 的缺口。
- **默认路径冻结**：``hR_x``、``hR_PDF``、``match_one``、
  ``tmd_matching_hybrid`` 的默认分支由契约锁定逐位结果；新能力只允许
  作为显式可选参数加入，且不得改动既有 metadata 键值。
- **不静默降级**：两圈参数（如 ``matching_order=2``）未实现时会抛
  ``NotImplementedError`` 或 ``ValueError``，而不是退回一圈。
- ``Namespace.__module__ = "pyqcd.renorm"`` 是历史兼容设置，保持原样。
"""
from argparse import Namespace
# 历史遗留的导入后字符串语句：保留原位置与内容以冻结 AST/兼容历史行为；
# 当前有效模块 docstring 位于文件最顶部（本字符串在运行时仅作为无副作用常量）。
"""重整化：自重整化 Z_R、混合方案、NLO 匹配、连续极限外推、梯度流、TMD 提取。

本子包提供核子胶子 TMD-PDF 重整化与提取链的数值构件（核心目标）：
    裸矩阵元 → 混合方案（比值 + 自重整化）→ λ 外推 → 傅里叶变换
    → NLO 匹配 → 连续极限外推，
并以梯度流（Wilson flow，Monahan–Orginos 方案）为 UV 正规化手段。接口齐全不等于
特定系综已完成物理闭环；CS 核、软因子、匹配阶数与连续极限仍须由调用方提供并验证。
"""

# ── 常数与系综元数据 ───────────────────────────────────────────────
# 色因子/耦合（_const）与 9 个历史系综的格距、空间格点数、mπ（_ensembles）。
from ._const import CA, CF, gammaE, pi, alpha_s, A_s, b0
from ._ensembles import (
    fm_to_GeV, a_len_set, Nl_set, pion_mass_set, MPI_PHYSICAL, pz_to_gev,
)

# ── 自重整化 Z_R ───────────────────────────────────────────────────
# 包含参数化 th_hB/th_ZR、χ² 代价函数、数据集构造与 bootstrap 逐样本拟合。
from ._zr import (
    Z_MS, th_hB, th_ZR, cost_function, cost_function_all, fit_ZR,
    ZRDataset, build_hB_dataset, boot_covariance, prepare_zr_dataset,
    prepare_zr_datasets, make_zr_dataset,
    fit_ZR_samples, summarize_ZR_samples,
)

# ── 混合方案、λ 外推与傅里叶变换 ──────────────────────────────────
from ._hybrid import (
    hR_z_Pz, hR_lambda_fit_form, fit_hR_lambda, hR_lambda, hR_x,
)

# ── 准 PDF → 光锥 NLO 匹配与 ratio 匹配核 ─────────────────────────
from ._matching import hR_PDF, C_gluon_ratio, C, Si

# ── 连续极限 / 物理点联合外推 ─────────────────────────────────────
from ._extrapolate import hR_form, build_fit_data, fit_hR_PDF_extrap, fit_hR_PDF_extrap_boot

# ── 两圈有限转换（NNLO）、线质量核、长距解析尾 ───────────────────
from ._nnlo import (
    flow_log, local_ratio_coefficients, local_ratio_factor,
    gluon_endpoint_coefficients, gluon_endpoint_factor,
    short_distance_c0, HBARC_GEV_FM,
)
from ._line_mass import (
    flow_radius, one_loop_amplitude, line_mass_kernel,
    line_mass_kernel_remainder, line_mass, effective_slope,
    finite_segment_kernel, h3_log_difference,
)
from ._tail import (
    tail_shape, tail_amplitude_fit, analytic_tail_fourier,
    tail_fourier_continuum, abrupt_cutoff_error,
)

# ── 胶子 ratio-scheme 匹配核 / 局域短距 OPE / RGR-LRR ────────────
from ._gluon_matching import (
    momentum_scale_log,
    gluon_momentum_kernel_gg, gluon_momentum_kernel_gq,
    gluon_coordinate_kernel_gg, gluon_coordinate_kernel_gq,
    gluon_ratio_kernel, gluon_ratio_kernel_coordinate,
    gluon_hybrid_kernel_addition, gluon_direct_kernel_delta,
    gluon_ope_moment_coefficients, gluon_ratio_moment_shift,
    gluon_ratio_moment_coefficients,
    lo_splitting_function, lo_splitting_delta, lo_splitting_moment,
    APV_N_A, APV_B_R, APV_D1, APV_R_A0,
    gluon_apv_renormalon_sum, singlet_rgr_evolution,
    rgr_natural_scale,
)
from ._gluon_short_distance import (
    short_distance_log, agl_alpha_factor,
    gluon_local_spin2_coefficients, gluon_local_scalar_coefficients,
    gluon_local_tensor_projections, gluon_local_short_distance_ope,
    gluon_local_zms_reference, gluon_local_mixing_from_projection,
    gluon_normalized_endpoint_factor, gluon_unpolarized_endpoint_inverse,
    gluon_short_distance_c0, gluon_t_minus_s_rgr_reference,
)

# ── Wilson flow 演化与流→准算符转换 ──────────────────────────────
from ._gradient_flow import (
    wilson_flow, wilson_flow_step, flow_derivative, staple_6,
    wilson_action_density, flow_action_density, scale_setting_t0, proj_su3,
)
from ._gradient_flow_quasi import (
    GEV_FM, FLOW_TO_QUASI_SCHEMA, coefficients,
    gradient_flow_to_quasi_coefficients, match_one,
    match_gradient_flow_ope_to_quasi, local_spin2_coefficients,
)

# ── 胶子 TMD 算符、矩阵元、不变振幅与 staple 平台 ─────────────────
from ._tmd import (
    staple_wilson_line, staple_wilson_line_2d,
    M_mu_lambda_nu_rho, gluon_tmd_operator,
    tmd_matrix_elements, tmd_matrix_elements_time,
    full_channel_tmd_ope_time,
    full_channel_tmd_ope_time_2d,
    gradient_flow_renormalized_tmd,
    self_renormalized_ratio, invariant_amplitude, collins_soper_kernel,
    scan_staple_length, fit_staple_plateau,
)

# ── 准 TMD 提取、CS 核、混合匹配、SFTX 系数 ───────────────────────
from ._tmdextract import (
    quasi_tmd_pdf, quasi_pdf_gluon, cs_kernel_from_ratio, cs_kernel_two_momentum,
    flow_scale_mask, soft_function_intrinsic, tmd_matching_hybrid,
    ioffe_time_distribution, scheme_c0_coefficient,
    apply_scheme_c0_correction,
    sftx_gluon_matching_coeff,
    sftx_energy_density_t0, flow_time_gev_m2,
)

# ── 矩形 Wilson 圈软因子 / SDR 重整化链 ───────────────────────────
from ._soft import (
    Z_E, sqrt_Z_E, rapidity_subtraction,
    msbar_tmd_reference_matrix_element,
    short_distance_renormalization_factor, sdr_renormalized_tmd,
    soft_factor_rectangle, soft_subtraction_factor, soft_subtraction,
)

# 冻结公开 API 清单：保持与上面 re-export 一致；增删导出需同步更新此处
# 及对应测试契约，不得只 import 不导出或只导出未定义符号。
__all__ = [
    # 常数
    "CA", "CF", "gammaE", "pi", "alpha_s", "A_s", "b0",
    # 系综
    "fm_to_GeV", "a_len_set", "Nl_set", "pion_mass_set", "MPI_PHYSICAL", "pz_to_gev",
    # 自重整化
    "Z_MS", "th_hB", "th_ZR", "cost_function", "cost_function_all", "fit_ZR",
    "ZRDataset", "build_hB_dataset", "boot_covariance",
    "prepare_zr_dataset", "prepare_zr_datasets", "make_zr_dataset",
    "fit_ZR_samples", "summarize_ZR_samples",
    # 混合方案
    "hR_z_Pz", "hR_lambda_fit_form", "fit_hR_lambda", "hR_lambda", "hR_x",
    # 匹配
    "hR_PDF", "C_gluon_ratio", "C", "Si",
    # 外推
    "hR_form", "build_fit_data", "fit_hR_PDF_extrap",
    "fit_hR_PDF_extrap_boot",
    # 两圈有限转换 / 线质量核 / 解析尾
    "flow_log", "local_ratio_coefficients", "local_ratio_factor",
    "gluon_endpoint_coefficients", "gluon_endpoint_factor",
    "short_distance_c0", "HBARC_GEV_FM",
    "flow_radius", "one_loop_amplitude", "line_mass_kernel",
    "line_mass_kernel_remainder", "line_mass", "effective_slope",
    "finite_segment_kernel", "h3_log_difference",
    "tail_shape", "tail_amplitude_fit", "analytic_tail_fourier",
    "tail_fourier_continuum", "abrupt_cutoff_error",
    # 胶子一圈匹配 / 局域短距 OPE / RGR-LRR
    "momentum_scale_log",
    "gluon_momentum_kernel_gg", "gluon_momentum_kernel_gq",
    "gluon_coordinate_kernel_gg", "gluon_coordinate_kernel_gq",
    "gluon_ratio_kernel", "gluon_ratio_kernel_coordinate",
    "gluon_hybrid_kernel_addition", "gluon_direct_kernel_delta",
    "gluon_ope_moment_coefficients", "gluon_ratio_moment_shift",
    "gluon_ratio_moment_coefficients",
    "lo_splitting_function", "lo_splitting_delta", "lo_splitting_moment",
    "APV_N_A", "APV_B_R", "APV_D1", "APV_R_A0",
    "gluon_apv_renormalon_sum", "singlet_rgr_evolution",
    "rgr_natural_scale",
    "short_distance_log", "agl_alpha_factor",
    "gluon_local_spin2_coefficients", "gluon_local_scalar_coefficients",
    "gluon_local_tensor_projections", "gluon_local_short_distance_ope",
    "gluon_local_zms_reference", "gluon_local_mixing_from_projection",
    "gluon_normalized_endpoint_factor",
    "gluon_unpolarized_endpoint_inverse",
    "gluon_short_distance_c0", "gluon_t_minus_s_rgr_reference",
    # 梯度流
    "wilson_flow", "wilson_flow_step", "flow_derivative", "staple_6",
    "wilson_action_density", "flow_action_density", "scale_setting_t0",
    "proj_su3",
    "GEV_FM", "FLOW_TO_QUASI_SCHEMA", "coefficients",
    "gradient_flow_to_quasi_coefficients", "match_one",
    "match_gradient_flow_ope_to_quasi", "local_spin2_coefficients",
    # TMD
    "staple_wilson_line", "staple_wilson_line_2d",
    "M_mu_lambda_nu_rho", "gluon_tmd_operator",
    "tmd_matrix_elements", "tmd_matrix_elements_time",
    "full_channel_tmd_ope_time",
    "full_channel_tmd_ope_time_2d",
    "gradient_flow_renormalized_tmd",
    "self_renormalized_ratio", "invariant_amplitude", "collins_soper_kernel",
    "scan_staple_length", "fit_staple_plateau",
    "quasi_tmd_pdf", "quasi_pdf_gluon", "cs_kernel_from_ratio",
    "ioffe_time_distribution",
    "scheme_c0_coefficient",
    "apply_scheme_c0_correction",
    "flow_scale_mask", "soft_function_intrinsic",
    "tmd_matching_hybrid", "sftx_gluon_matching_coeff",
    "sftx_energy_density_t0", "flow_time_gev_m2", "cs_kernel_two_momentum",
    # 矩形 Wilson 圈软因子 / rapidity subtraction
    "Z_E", "sqrt_Z_E", "rapidity_subtraction",
    "msbar_tmd_reference_matrix_element",
    "short_distance_renormalization_factor", "sdr_renormalized_tmd",
    "soft_factor_rectangle", "soft_subtraction_factor", "soft_subtraction",
]

# 历史兼容：导入 argparse.Namespace 并覆写其 __module__，让 Namespace 实例的
# repr/导入路径在历史日志中显示为 pyqcd.renorm（保持原行为不改动）。
Namespace.__module__ = "pyqcd.renorm"
