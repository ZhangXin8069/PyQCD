"""PyQCD 统计分析子包公开入口（`pyqcd.analysis`）
================================================

一、模块定位
------------
本文件是 ``pyqcd.analysis`` 子包的显式 re-export（重新导出）门面。PyQCD 按
“子包 + ``_`` 前缀私有模块 + 显式导出”的架构组织：真正的算法实现全部位于
``_fitter.py``、``_disconnected.py``、``_ratio2pt.py`` 等同目录私有模块中，
本文件只负责把各模块的公开类/函数汇集到 ``pyqcd.analysis`` 命名空间，并通过
``__all__`` 声明对外契约。因此：

* 其他子包、测试与工作流（``pyqcd.pipeline``、``pyqcd.testing.*``、
  ``data/from-logs/...`` 中的复现脚本）统一 ``from pyqcd.analysis import ...``，
  不应直接 import 以下划线开头的实现模块；
* 本文件不包含任何数值算法、拟合或绘图逻辑，所有行为由被导入模块决定；
* 先导入本文件会连带导入全部被 re-export 的模块，因此修改实现模块后需确认
  其依赖（``numpy``、``gvar``、``lsqfit``、``matplotlib`` 等）在调用时才真正
  加载，不产生额外数值副作用。

二、物理背景与全子包约定
------------------------
``pyqcd.analysis`` 服务于格点 QCD 的强子矩阵元与胶子 TMD-PDF 分析链，覆盖：

1. **重采样与统计基元**：Jackknife（delete-one）与 Bootstrap 重采样、样本标准
   误 ``sem``、协方差 ``cov_mat``、样本聚合 ``mean_over_array_of_list`` /
   ``sum_over_array_of_list``、disconnected 矩阵元构造 ``dis_connect``。
2. **关联函数层级观测量**：有效质量 ``meff``（``log`` / ``cosh`` / ``GEVP`` 约定）、
   三方向平均 ``loop_tsrc``、GEVP 求解 ``solve_gevp``、三方向差异分析
   ``analyze_3dir``。
3. **拟合与模型**：``FitParams`` / ``fit`` / ``fit_central``（lsqfit 非线性拟合
   封装，prior 优先）、SVD 截断语义 ``svdcut`` 与协方差有效秩可辨识门、
   二次型 ``calc_chi2`` / ``calc_chi2_dof``、ASCII 汇总表 ``make_summary_table``
   与报告头 ``fit_report_lines``；还包括 02_ratio 的比值模型 ``R_model``、
   ``model_ratio``、``fit_ratio``、自适应窗口 ``fit_constant_window`` /
   ``fh_adaptive_windows``。
4. **02/03/04/06 工作流编排**：``run_ratio2pt``（2pt+OPE 真空扣除比值与逐 z
   拟合）、``run_bare_matrix``（三方向裸矩阵元比值平均）、``run_energy``
   （质子有效能量/平台拟合）、``run_fh``（FH 变换与常数拟合）、
   ``ana_ratio_plot_all``（03 纯画图）；以及对应参数类
   ``SampleParams2pt``、``PlotParamsRatio``、``AnaRatioParams``、``EnergyParams``、
   ``FHParams``。
5. **断连/TMD-PDF 与梯度流方案**：``run_disconnected_ratio``、
   ``run_disconnected_tmd_ratio``、``plot_tmd_pdf``、``plateau_c0``、
   ``select_plateau_window``、``c2_signal_to_noise``，以及梯度流重整化比值
   API（``calculate_gradient_flow_*``、``validate_gradient_flow_*``、schema 与
   偏振约定别名）。
6. **色散关系**：``th_E0``、``fit_dispersion``、``dispersion_check``、
   ``pz_to_gev_lattice``。
7. **图表工具**：``DEFAULT_PLOT_COLORS`` 十色配色、``plot_errbar`` /
   ``plot_scatter`` / ``plot_hist`` 及其 single/multi 封装，统一延迟导入
   matplotlib 并使用 Agg 后端；``get_peak_memory_gb`` 读取进程峰值 RSS。
8. **bare-fit 扩展契约**：``physical_t_separation_interval``、
   ``contiguous_t_windows``、``omission_penalized_aic``、``aic_weights``、
   ``select_aic_candidates``、``anchor_index``、``adjacent_anchor_factors``、
   ``reconstruct_adjacent_amplitudes``、两态/有理模型构造与参数计数、
   ``gap_lattice_from_gev`` / ``gap_gev_from_lattice`` 等无数据依赖拟合构件。

关键约定（详见各实现模块文档字符串）：

* **样本轴**：绝大多数数组第 0 轴为重采样样本（``Nsample`` / ``Nconf``），
  例如 ratio 数据形状 ``(Nsample, dt, dtau, Nz)``、corr2 为
  ``(Nsample, Nt)``；Jackknife/Bootstrap 的配置轴由参数 ``Nconf_axes`` 指定。
* **单位**：能量通常以 GeV 表示；格点间距由 ``a``（fm）与
  ``fm_to_GeV = 0.197`` 换算（``unit = 0.197 / a`` GeV），色散关系使用
  ``a_gev``（GeV⁻¹）与 ``nl`` 把格点动量换成 GeV。
* **拟合约定**：``svdcut='auto'`` 解析为 ``1e-12``（gvar/lsqfit 正调节语义），
  ``None`` 表示严格不调节；``FitParams.prior`` 非空时优先使用 prior；拟合结果
  附带 ``fit_status`` / ``fit_reason`` 等可辨识性元数据。
* **画图约定**：图型函数延迟导入 matplotlib、保存 PNG 并返回保存路径；
  坐标轴误差棒为 ``x`` 标记，多组数据按 ``x_offset`` 左右错开。

三、公开 API 一览（按来源模块分组）
----------------------------------
* ``._analyse``：``Mom2GeV``、``Jackknife``、``Bootstrap``、``meff``、
  ``ratio_3pt``、``loop_tsrc``、``solve_gevp``、
  ``mean_over_array_of_list``、``sum_over_array_of_list``、``dis_connect``。
* ``._bare_fit``（无数据依赖的 bare-fit 契约基元）：时间窗、AIC/AICc、
  anchor 商与重建、两态/联合 C2 有理模型、能隙换算；导出名见 ``__all__``
  中的 bare-fit 相关项。
* ``._disconnected``：``sem``、``resample``、``cov_mat``、``model_ratio``、
  ``run_disconnected_ratio``。
* ``._tmd_ratio``：``run_disconnected_tmd_ratio``、``plot_tmd_c0``、
  ``plot_tmd_ratio``、``plateau_c0``、``plot_tmd_pdf``、
  ``select_plateau_window``、``c2_signal_to_noise``。
* ``._gradient_flow_ratio``：schema 常量（重命名为
  ``GRADIENT_FLOW_*_SCHEMA``）、偏振约定 ``GRADIENT_FLOW_POLARIZATION``、
  比值估计器/计算入口与三个验证函数。
* ``._correlators``：``run_meff_jackknife``、``run_3pt_ratio``。
* ``._dispersion``：``th_E0``、``fit_dispersion``、``dispersion_check``、
  ``pz_to_gev_lattice``。
* ``._ratio_fit``：``R_model``、``covariance_matrix_inv``、``fit_ratio``、
  ``fit_constant_window``、``fh_adaptive_windows``。
* ``._ana_3dir``：``AnaParams``、``DirParams``、``load_ratio``（公共同义名）、
  ``load_corr2``、``compute_eff_mass``、``normalized_cov``、
  ``plot_histogram``、``plot_ratio_histogram``、``plot_corr2_histogram``、
  ``plot_eff_mass_histogram``、``analyze_3dir``。
* ``._plots``：``DEFAULT_PLOT_COLORS``、误差棒/散点/直方图函数及
  single/multi 封装、``get_peak_memory_gb``。
* ``._fitter``：``FitParams``、协方差秩与可辨识性函数、``calc_chi2`` /
  ``calc_chi2_dof``、``fit``、``fit_central``、表格与报告行工具。
* ``._bare_sumratio``：``physical_tmin``、``sumratio_values``、
  ``forward_difference``、``fit_forward_sumratio_difference``。
* ``._ratio2pt``：``SampleParams2pt``、``PlotParamsRatio``、``ope_combine``、
  ``compute_ratio``、命名辅助、``do_fit_and_report``、``plot_ratio_fits``、
  ``run_ratio2pt``。
* ``._ana_ratio``：``AnaRatioParams``、``load_ratio``（导入为
  ``ana_load_ratio``）、``load_fit_result``、``plot_ratio_one_z``、
  ``plot_all``（导入为 ``ana_ratio_plot_all``）。
* ``._bare_matrix``：``run_bare_matrix``（另导出 ``dir_momentum`` 供
  ``_proton_energy`` 内部使用，但未列入 ``__all__``）。
* ``._proton_energy``：``EnergyParams``、``energy_model``、``compute_corr2``、
  ``do_fit``（导入为 ``energy_do_fit``）、``plot_eff_mass``、``run_energy``。
* ``._fh``：``FHParams``、``compute_fh``、``fh_model``、``plot_fh``、
  ``do_fit_and_report``（导入为 ``fh_do_fit``）、``plot_para``、
  ``plot_para_cmp``、``run_fh``。
* ``._extended_plots``：``generate_correlator_style_plots``、
  ``generate_energy_style_plots``。

四、数据流与上下游
------------------
* **上游**：各私有模块依赖 ``numpy``、``pyqcd.tools`` 后端与 IO、
  ``pyqcd.lattice`` 常数/矩阵、``pyqcd.renorm`` 模块（如
  ``_dispersion`` 读取 ``Nl_set``，``_tmd_ratio`` 调用匹配/平台工具）。
* **下游**：``pyqcd.pipeline`` 的 9 步管线、``pyqcd.testing`` 中的契约测试
  及 ``data/from-logs/logs/test*/run-local.sh`` 通过本文件或直接通过私有模块
  调用上述入口；工作流入口（``run_ratio2pt`` / ``run_bare_matrix`` /
  ``run_energy`` / ``run_fh`` / ``analyze_3dir``）负责“读取输入数据 → 计算中间
  数组（``.npy`` / ``.npz``）→ 拟合/报告 → 生成 PNG”，支持 ``parts=(start,
  end)`` 断点续跑。
* **数据产物**：中间数组与拟合结果通常为 ``.npy``/``.npz``（键含样本数组、
  ``fit_status`` 元数据等），报告为 ASCII ``.txt``，图表为 ``.png``；文件布局
  由各工作流模块文档给出。

五、最小使用示例
----------------
.. code-block:: python

    import numpy as np
    from pyqcd.analysis import (
        FitParams, fit, Jackknife, meff, analyze_3dir,
    )

    # 1) 拟合：y_coor 形状 (Nsample, Ndata)
    fitpa = FitParams(p0={"c0": 0.5, "E0": 1.2}, dt_start=0, dt_end=4)
    result, cov, cond, last = fit(y_coor, x_coor, model, fitpa)

    # 2) 有效质量（格距 a=0.1053 fm，fm2GeV=0.197）
    meff_out = meff(corr_sample, alttc=0.1053, meff_type="log")

    # 3) 三方向分析（路径由参数注入，产物写到 out_root/<conf_short>/...）
    summary = analyze_3dir(data_root, out_root, ana_params, jackknife=True)

    # 4) 直接构造带复误差的 gvar 数据也可用私有模块，但不建议越过本入口：
    #    ``pyqcd.analysis`` 的所有公开契约以本文件 ``__all__`` 为准。

六、注意事项、边界与兼容约定
----------------------------
1. **导入别名**：本文件存在多个历史/语义别名，调用方须区分：
   * ``load_ratio`` 指向 ``._ana_3dir.load_ratio``（读取三方向目录），而
     ``._ana_ratio.load_ratio`` 以 ``ana_load_ratio`` 导出；
   * ``ana_ratio_plot_all`` 是 ``._ana_ratio.plot_all`` 的别名；
   * ``energy_do_fit`` 是 ``._proton_energy.do_fit`` 的别名；
   * ``fh_do_fit`` 是 ``._fh.do_fit_and_report`` 的别名；
   * ``GRADIENT_FLOW_RATIO_SCHEMA`` / ``GRADIENT_FLOW_TMD_RATIO_SCHEMA`` /
     ``GRADIENT_FLOW_TMD_RATIO_2D_SCHEMA`` / ``GRADIENT_FLOW_POLARIZATION``
     来自 ``._gradient_flow_ratio`` 的 schema 常量重命名。
2. **导出列表边界**：``__all__`` 只包含显式列出的名称；``dir_momentum``、
   ``load_raw_corr`` 等实现辅助或内部导出的函数未列入 ``__all__``（但仍可
   通过属性访问）。修改导出时须保持 ``__all__`` 名称去重且与 import 对应。
3. **全局副作用**：本文件在模块导入时执行
   ``Namespace.__module__ = "pyqcd.analysis"``，该赋值会把标准库
   ``argparse.Namespace`` 类的 ``__module__`` 属性改成 ``pyqcd.analysis``；
   这是既有兼容约定，不要在子包导入后依赖 ``Namespace`` 的原始模块名
   （例如 pickle 元数据），也不要在新增代码中重复设置。
4. **旧版实现字符串**：在 import 语句之后原有一条独立字符串表达式（原包
   说明），为保持历史源码与 AST 语义未移动、未删除；本模块真正的文档字符串
   是本文件最上方文档字符串。
5. **依赖加载**：本文件仅 import，不触发拟合/画图；但 re-export 会解析大量
   子模块。若只需离线工具，可考虑从具体私有模块导入，但生产代码与测试
   应优先使用本入口以保持契约稳定。
6. **测试基线**：相关契约测试位于 ``pyqcd/testing/``（如
   ``test0_ratio`` / ``test0_anaratio`` / ``test0_bare`` / ``test0_energy`` /
   ``test0_fh`` 等 ``data/from-logs/logs`` 工作流脚本）；修改导出名或默认
   参数时必须同步检查这些测试与 ``__all__`` 的一致性。
"""
from argparse import Namespace
"""统计分析：Jackknife / Bootstrap 重采样、有效质量、3pt 比率。"""
# ── 重采样 / 有效质量 / 3pt-2pt ratio / GEVP / 分组聚合 / disconnected 基元 ──
from ._analyse import (
    Mom2GeV, Jackknife, Bootstrap, meff, ratio_3pt, loop_tsrc, solve_gevp,
    mean_over_array_of_list, sum_over_array_of_list, dis_connect,
)

__all__ = [
    "mean_over_array_of_list", "sum_over_array_of_list", "dis_connect","Mom2GeV", "Jackknife", "Bootstrap", "meff", "ratio_3pt", "loop_tsrc", "solve_gevp",
    "sem", "resample", "cov_mat", "model_ratio", "run_disconnected_ratio",
    "run_disconnected_tmd_ratio", "plot_tmd_c0", "plot_tmd_ratio",
    "plateau_c0", "plot_tmd_pdf", "select_plateau_window",
    "c2_signal_to_noise",
    "GRADIENT_FLOW_RATIO_SCHEMA", "GRADIENT_FLOW_POLARIZATION",
    "GRADIENT_FLOW_TMD_RATIO_SCHEMA",
    "GRADIENT_FLOW_TMD_RATIO_2D_SCHEMA",
    "covariance_ratio_estimator", "calculate_gradient_flow_ratios",
    "calculate_gradient_flow_tmd_ratios",
    "calculate_gradient_flow_tmd_ratios_2d",
    "calculate_gradient_flow_tmd_ratios_from_configurations",
    "calculate_gradient_flow_tmd_ratios_2d_from_configurations",
    "calculate_ratios",
    "physical_helicity_ratio", "validate_gradient_flow_ratio_results",
    "validate_gradient_flow_tmd_ratio_results",
    "validate_gradient_flow_tmd_ratio_2d_results",
    "run_meff_jackknife", "run_3pt_ratio",
    "th_E0", "fit_dispersion", "dispersion_check", "pz_to_gev_lattice",
    "R_model", "covariance_matrix_inv", "fit_ratio",
    "AnaParams", "DirParams", "load_ratio", "load_corr2", "compute_eff_mass",
    "normalized_cov", "plot_histogram", "plot_ratio_histogram",
    "plot_corr2_histogram", "plot_eff_mass_histogram", "analyze_3dir",
    "DEFAULT_PLOT_COLORS", "plot_errbar", "plot_scatter", "plot_hist",
    "plot_single_errbar", "plot_single_chi2",
    "plot_multi_errbars", "plot_multi_chi2", "plot_multi_scatter",
    "get_peak_memory_gb",
    "FitParams", "covariance_sample_rank", "covariance_effective_rank",
    "fit_identifiability", "calc_chi2", "calc_chi2_dof", "fit",
    "fit_central",
    "physical_tmin", "sumratio_values", "forward_difference",
    "fit_forward_sumratio_difference",
    "make_summary_table", "fit_report_lines",
    "SampleParams2pt", "PlotParamsRatio", "ope_combine", "compute_ratio",
    "ratio_file_name", "fit_dir_name", "fit_x_coor", "do_fit_and_report",
    "plot_ratio_fits", "run_ratio2pt",
    "AnaRatioParams", "ana_load_ratio", "load_fit_result", "plot_ratio_one_z",
    "ana_ratio_plot_all",
    "run_bare_matrix",
    "EnergyParams", "energy_model", "compute_corr2", "energy_do_fit",
    "plot_eff_mass", "run_energy",
    "FHParams", "compute_fh", "fh_model", "plot_fh", "fh_do_fit",
    "plot_para", "plot_para_cmp", "run_fh",
    "physical_t_separation_interval", "contiguous_t_windows",
    "omission_count", "omission_penalized_aic", "aic_weights",
    "complex_fallback_score", "select_aic_candidates",
    "anchor_index", "adjacent_anchor_factors",
    "reconstruct_adjacent_amplitudes",
    "symmetric_two_state_ratio", "symmetric_two_state_parameter_count",
    "joint_c2_rational_models", "joint_c2_rational_parameter_count",
    "gap_lattice_from_gev", "gap_gev_from_lattice",
    "generate_correlator_style_plots", "generate_energy_style_plots"]

Namespace.__module__ = "pyqcd.analysis"

# ── refer 吸收：无数据依赖的 bare-fit 时间窗、AICc、anchor、两态模型工具 ──
from ._bare_fit import (
    physical_t_separation_interval, contiguous_t_windows,
    omission_count, omission_penalized_aic, aic_weights,
    complex_fallback_score, select_aic_candidates,
    anchor_index, adjacent_anchor_factors,
    reconstruct_adjacent_amplitudes,
    symmetric_two_state_ratio, symmetric_two_state_parameter_count,
    joint_c2_rational_models, joint_c2_rational_parameter_count,
    gap_lattice_from_gev, gap_gev_from_lattice,
)
# ── 统计基元（sem/resample/cov_mat）、ratio 模型与 disconnected 比值工作流 ──
from ._disconnected import (
    sem, resample, cov_mat, model_ratio, run_disconnected_ratio,
)
# ── 断连 TMD-PDF 比值、c0 平台、窗口选择与信号显著性工具 ──
from ._tmd_ratio import (
    run_disconnected_tmd_ratio, plot_tmd_c0, plot_tmd_ratio,
    plateau_c0, plot_tmd_pdf, select_plateau_window, c2_signal_to_noise,
)
# ── 梯度流重整化方案的 ratio/TMD ratio 计算、schema 与结果验证 ──
from ._gradient_flow_ratio import (
    RATIO_SCHEMA as GRADIENT_FLOW_RATIO_SCHEMA,
    TMD_RATIO_SCHEMA as GRADIENT_FLOW_TMD_RATIO_SCHEMA,
    TMD_RATIO_2D_SCHEMA as GRADIENT_FLOW_TMD_RATIO_2D_SCHEMA,
    POLARIZATION_FOR_CHANNEL as GRADIENT_FLOW_POLARIZATION,
    covariance_ratio_estimator,
    calculate_gradient_flow_ratios,
    calculate_gradient_flow_tmd_ratios,
    calculate_gradient_flow_tmd_ratios_2d,
    calculate_gradient_flow_tmd_ratios_from_configurations,
    calculate_gradient_flow_tmd_ratios_2d_from_configurations,
    calculate_ratios,
    physical_helicity_ratio,
    validate_gradient_flow_ratio_results,
    validate_gradient_flow_tmd_ratio_results,
    validate_gradient_flow_tmd_ratio_2d_results,
)
# ── 关联函数级批量工作流封装（meff / 3pt ratio） ──
from ._correlators import run_meff_jackknife, run_3pt_ratio
# ── 色散关系参数化与拟合（E(Pz)=sqrt(m^2+k2 Pz^2+k3 Pz^4 a^2)） ──
from ._dispersion import th_E0, fit_dispersion, dispersion_check, pz_to_gev_lattice
# ── 02_ratio 通用模型/协方差求逆/比值拟合与自适应窗口 ──
from ._ratio_fit import (R_model, covariance_matrix_inv, fit_ratio,
                         fit_constant_window, fh_adaptive_windows)
# ── 05 三方向差异分析：路径管理、数据加载、有效质量协方差与直方图 ──
from ._ana_3dir import (
    AnaParams, DirParams, load_ratio, load_corr2, compute_eff_mass,
    normalized_cov, plot_histogram, plot_ratio_histogram, plot_corr2_histogram,
    plot_eff_mass_histogram, analyze_3dir,
)
# ── 通用 matplotlib 图表工具（Agg 后端、误差棒/散点/直方图、峰值内存） ──
from ._plots import (
    DEFAULT_PLOT_COLORS, plot_errbar, plot_scatter, plot_hist,
    plot_single_errbar, plot_single_chi2,
    plot_multi_errbars, plot_multi_chi2, plot_multi_scatter,
    get_peak_memory_gb,
)
# ── lsqfit 拟合封装、svdcut 有效秩/可辨识门、chi2、汇总表与报告行 ──
from ._fitter import (
    FitParams, covariance_sample_rank, covariance_effective_rank,
    fit_identifiability, calc_chi2, calc_chi2_dof, fit, fit_central,
    make_summary_table,
    fit_report_lines,
)
# ── Sumratio 差分物理时间窗与正向差分拟合 ──
from ._bare_sumratio import (
    physical_tmin, sumratio_values, forward_difference,
    fit_forward_sumratio_difference,
)
# ── 02_ratio 工作流：OPE 组合、ratio 计算、逐 z 拟合、画图与断点续跑 ──
from ._ratio2pt import (
    SampleParams2pt, PlotParamsRatio, ope_combine, compute_ratio,
    ratio_file_name, fit_dir_name, fit_x_coor, do_fit_and_report,
    plot_ratio_fits, run_ratio2pt,
)
# ── 03_ana_ratio 纯画图；load_ratio 重命名为 ana_load_ratio 避免与本包冲突 ──
from ._ana_ratio import (
    AnaRatioParams, load_ratio as ana_load_ratio, load_fit_result,
    plot_ratio_one_z, plot_all as ana_ratio_plot_all,
)
# ── 03_bare_matrix 三方向裸矩阵元比值平均 + 拟合 + 画图 ──
from ._bare_matrix import run_bare_matrix
# ── 04_proton_energy：2pt→corr2→有效能量拟合→eff_mass 图 ──
from ._proton_energy import (
    EnergyParams, energy_model, compute_corr2, do_fit as energy_do_fit,
    plot_eff_mass, run_energy,
)
# ── 06_FH：FH 变换、常数拟合、多窗口参数对比与 bestfit 色带图 ──
from ._fh import (
    FHParams, compute_fh, fh_model, plot_fh, do_fit_and_report as fh_do_fit,
    plot_para, plot_para_cmp, run_fh,
)
# ── 扩展谱学图型（关联函数风格 / 能量风格） ──
from ._extended_plots import (
    generate_correlator_style_plots,
    generate_energy_style_plots,
)
