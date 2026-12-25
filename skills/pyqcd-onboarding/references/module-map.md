# PyQCD 模块地图（按代码目录）

本文件回答三个问题：**某个功能在哪个文件？它的入口/关键符号是什么？它上下游依赖谁？**
源码文件头有更详细的物理/算法说明；行号会随后续修改变化，建议用
`grep -n '^def ' <file>` 或 `python -c "import ..."` 定位。

> 约定：生产代码在 `pyqcd/`；`pyqcd/testing/` 只放契约、回归、示例和冻结基线。
> 生产代码不 `import refer/`、不 `import pyqcd.testing`。

## 1. 顶层与包入口

| 文件 | 职责 | 关键入口/说明 |
|---|---|---|
| `pyqcd/__init__.py` | 懒加载包入口与版本 | `__version__`、`__all__`（12 个子包，PEP 562 `__getattr__` 不提前加载重依赖） |
| `pyqcd/__main__.py` | CLI 诊断入口 | `python -m pyqcd [--json|--version|--gpu-probe]`：版本、原生后端、可选依赖、线程 |

## 2. `pyqcd/lattice/` — 格点常数、DR γ 矩阵、SU(2) 代数

| 文件 | 职责 | 关键入口 |
|---|---|---|
| `_constants.py` | `Nc=3, Nd=4, Ns=4, fm2GeV` | 常量 `Nc/Nd/Ns/fm2GeV` |
| `_gamma.py` | DeGrand-Rossi γ 矩阵与稀疏分解、投影表 | `gamma(i)`（`0=I, 4=γ4, 5=γ5`）、`GAMMA_PROPERTIES`、`tran_indx_to_gamma`、`gamma_index`、`PFF_Mom_to_gamma_new`、`proton_interpolator` |
| `_sigma.py` | `σ_{μν}=[γ_μ,γ_ν]/2` 与动量缩并 | `sigma`、`Mom_times_sigma`、`Mom_cross_sigma` |
| `_cg.py` | SU(2) Clebsch-Gordan（纯粹 Python） | `cg_coefficient`、`SU2combine`、`SU2decompose` |
| `__init__.py` | 导出常量与代数 | 见 `__all__` |

## 3. `pyqcd/tools/` — 后端、精度、I/O、缓存、环境

| 文件 | 职责 | 关键入口 |
|---|---|---|
| `_backend.py` | 全局后端（numpy/cupy/torch）与精度切换 | `set_backend`、`get_backend`、`get_backend_name`、`set_precision`、`get_precision`、`get_torch_device` |
| `_torch_backend.py` | torch 的 numpy-like 适配层（复数/轴/take/einsum 等） | 内部模块；由 `get_backend()` 返回；`set_device`/`set_precision` |
| `_base.py` | 通用数组工具 | `np_broadcast_view`、`cached_contract`、`ArraySlicer`、`levi_civita_tensor`、`creat_mom_list`、`clear_cache` |
| `_io.py` | 二进制/ASCII/HDF5 IO 与外围数据读取 | `safe_save`、`save_tensor_h5`/`load_tensor_h5`、`write_data_ascii`/`read_data_ascii`、`readin_eigvecs*`、`readin_peram*`、`readin_vdv_all`、`readin_vvv*` |
| `_env.py` | 运行环境快照 | `dump_env`（git/版本/后端/编译器/GPU/命令行） |
| `__init__.py` | 导出全部工具 | 见 `__all__` |

## 4. `pyqcd/vertex/` — 顶点函数、动量涂抹与蒸馏压缩

| 文件 | 职责 | 关键入口 |
|---|---|---|
| `_vertex.py` | VdV/VVV 顶点投影、源汇相位、动量涂抹 | `phase_exp_2pt/3pt`、`Mom_VdV_sink_t`、`Mom_VVV_sink_t`、`VdV_sink_t_link`、`sink2src`、`apply_momentum_smearing`、`momsmear_phase` |
| `_eigcompress.py` | 本征矢正交化/压缩/随机噪声、Ω 加速权重、BI 异常筛选 | `inner_product`、`check_orthonormal`、`normalize`、`orthnormal_append`、`create_noise`、`compress_matrix_V1..V4`、`create_omega_accelerate`、`bi_anomaly_indices`、`bi_kept_indices`、`filter_bi_modes` |
| `__init__.py` | 导出 | 见 `__all__` |

## 5. `pyqcd/contraction/` — Wick 收缩、重子算符与动态计划

| 文件 | 职责 | 关键入口 |
|---|---|---|
| `_autowick.py` | 自动 Wick 收缩与等价图识别 | `wick_contraction`、`identify_equivalent_diagrams` |
| `_baroperator.py` | 重子/介子算符代数、共轭、宇称/反周期边界 | `split_hadrons`、`classify_structure`、`conjugate_operator`、`dagger_quark`、`parity_and_boundary`、`Gamma` |
| `_dynamic.py` | 注册表/顶点缓存/收缩计划与 FLOPs 分析 | `PeramRegistry`、`VRegistry`、`GammaRegistry`、`dynamic_contraction`、`validate_plan`、`run_wick_analysis`、`calculate_contraction`、`clear_plan_cache` |
| `_contract_adviser.py` | 收缩代价估算/opt_einsum 对照 | `parse_subscript`、`estimate_cost`、`HardwareSpec`、`ContractionCost` |
| `_donghx.py` | donghx 2pt 蒸馏收缩兼容入口 | `contract_donghx_2pt_pair` |
| `_seqperam.py` | 顺序源 perambulator 支持 | `seq_peram` |
| `_wickplot.py` | Wick 图 QC 可视化与收缩路径图 | `plot_figure_wick` |
| `__init__.py` | 导出 | 见 `__all__` |

## 6. `pyqcd/operator/` — 场强、胶子 OPE 与螺旋度算符

| 文件 | 职责 | 关键入口 |
|---|---|---|
| `_gluon_ope.py` | Clover F/F̃、胶子非局域算符（±z、交叉 Lorentz 对）、规范固定 FF、`.lime` 读取 | `FieldStrengthCache`、`OPEChannelSpec`、`plaquette_clover`、`compute_dual_field_strength`、`gluon_ope_operator_z0`、`gluon_ope_channel`、`gluon_ff_operator_z0`、`get_ope_lorentz_pairs`、`staple_operator`、`read_gauge_lime` |
| `_gradient_flow_gluon_ope.py` | 梯度流胶子 OPE 全链产物（schema、校验、落盘） | `flowed_gluon_ope`、`gradient_flow_gluon_ope`、`validate_gradient_flow_gluon_ope`、`save/load_gradient_flow_gluon_ope` |
| `_helicity.py` | 螺旋度双场强 Wilson 线算符与磁矩 | `plaquette_dual_stack`、`helicity_two_field_operator` |
| `__init__.py` | 导出 | 见 `__all__` |

## 7. `pyqcd/gauge/` 与 `pyqcd/smear/` — 纯规范观测量与涂抹

| 文件 | 职责 | 关键入口 |
|---|---|---|
| `gauge/_observables.py` | Wilson/Polyakov 圈、Clover 场强、拓扑荷 | `wilson_rectangle`、`wilson_loop`、`polyakov_loop*`、`clover_field_strength`、`clover_topological_charge*`、`topological_charge*` |
| `smear/_stout.py` | Stout 涂抹（APE staple + 投影） | `stout_smear` |
| `smear/_hyp.py` | HYP 涂抹（Hasenbusch 2001）与 SU(3) 投影 | `hyp_smear`、`proj_su3` |

## 8. `pyqcd/analysis/` — 统计、拟合、比例提取与图表

| 文件 | 职责 | 关键入口 |
|---|---|---|
| `_analyse.py` | JK/Bootstrap、2pt/3pt ratio、GEVP、disconnected 底层 | `Jackknife`、`Bootstrap`、`meff`、`ratio_3pt`、`solve_gevp`、`loop_tsrc`、`dis_connect` |
| `_disconnected.py` | 重采样/协方差/ratio/disconnected 链路 | `sem`、`resample`、`cov_mat`、`model_ratio`、`run_disconnected_ratio`、`ensemble_covariance_ratio`、`fit_status_from_samples` |
| `_fitter.py` | 拟合与可辨识性（SVD、Jacobian、χ²/dof/Q） | `FitParams`、`fit`、`fit_central`、`calc_chi2`、`fit_identifiability`、`covariance_*_rank`、`make_summary_table` |
| `_ratio_fit.py` | 裸矩阵元 c0 / 对称两态 ratio / 常数窗拟合 | `R_model`、`fit_ratio`、`fit_constant_window`、`fh_adaptive_windows`、`covariance_matrix_inv` |
| `_bare_sumratio.py` | 前向 Sumratio 差分 AIC、逐 cut 选窗、fallback | `physical_tmin`、`sumratio_values`、`forward_difference`、`fit_forward_sumratio_difference` |
| `_bare_fit.py` | 通用裸拟合契约：严格物理窗、连续子窗、省略 AIC、quality/fallback、anchor、两态/联合 C2 模型 | `physical_t_separation_interval`、`contiguous_t_windows`、`omission_penalized_aic`、`aic_weights`、`select_aic_candidates`、`anchor_index`、`adjacent_anchor_factors`、`reconstruct_adjacent_amplitudes`、`symmetric_two_state_ratio`、`joint_c2_rational_models`、`gap_*_from_*` |
| `_ratio2pt.py` | 02_ratio：OPE/2pt → 真空扣除 ratio → 逐 z 拟合 | `ope_combine`、`compute_ratio`、`do_fit_and_report`、`run_ratio2pt` |
| `_ana_ratio.py` | 03_ana_ratio：纯画图（单 fit/对比/nofit） | `plot_ratio_one_z`、`plot_all`/`ana_ratio_plot_all` |
| `_bare_matrix.py` | 三方向 ratio 平均 + 拟合 | `compute_ratio_dir`、`dir_momentum`、`run_bare_matrix` |
| `_proton_energy.py` | 04：E0/非关联两态模型选择、eff_mass 图 | `EnergyParams`、`energy_model`、`one_state_energy_model`、`do_fit`、`plot_eff_mass`、`run_energy` |
| `_fh.py` | 06：FH 变换、常数窗拟合与图 | `FHParams`、`compute_fh`、`fh_model`、`plot_fh`、`run_fh` |
| `_dispersion.py` | 色散拟合/检查 | `pz_to_gev_lattice`、`fit_dispersion`、`dispersion_check` |
| `_correlators.py` | 关联函数高层编排 | `run_meff_jackknife`、`run_3pt_ratio` |
| `_tmd_ratio.py` | disconnected TMD ratio、c0 plateau、TMD PDF 图、窗口选择 | `run_disconnected_tmd_ratio`、`plateau_c0`、`select_plateau_window`、`c2_signal_to_noise`、`plot_tmd_*` |
| `_gradient_flow_ratio.py` | 有限横距梯度流 ratio-v2/v3（1D/2D、JK 协方差、审计） | `calculate_gradient_flow_tmd_ratios*`、`calculate_gradient_flow_ratios`、`covariance_ratio_estimator`、`validate_gradient_flow_*`、`physical_helicity_ratio` |
| `_ana_3dir.py` | 三方向差异分析：有效质量/相关矩阵/直方图 | `analyze_3dir`、`AnaParams`、`DirParams` |
| `_extended_plots.py` | 与历史谱学图型兼容的批量图 | `generate_correlator_style_plots`、`generate_energy_style_plots` |
| `_plots.py` | 统一作图/内存峰值工具 | `plot_errbar`、`plot_scatter`、`plot_hist`、`plot_multi_*`、`get_peak_memory_gb` |

> 新代码入口优先顶层重导出：`import pyqcd.analysis as A`。例如
> `A.physical_t_separation_interval`、`A.fit_forward_sumratio_difference`、
> `A.calculate_gradient_flow_tmd_ratios_2d`。

## 9. `pyqcd/renorm/` — 梯度流、端点转换、匹配、TMD 与 RGR/LRR

| 文件 | 职责 | 关键入口 |
|---|---|---|
| `_const.py` | `CA/CF/π/γ_E`、1 圈 `alpha_s`/`A_s`/`b0` | `alpha_s`、`A_s`、`b0`、`CA`、`CF` |
| `_ensembles.py` | 系综 γ 矩阵与单位换算小表 | `fm_to_GeV`、`a_len_set`、`Nl_set`、`pz_to_gev` |
| `_gradient_flow.py` | Wilson flow（RK3，Lüscher 2010）与流能量/t₀ | `wilson_flow`、`wilson_flow_step`、`flow_derivative`、`staple_6`、`wilson_action_density`、`flow_action_density`、`scale_setting_t0` |
| `_gradient_flow_quasi.py` | 一圈有限流端点转换（OPE→MSbar 准算符） | `coefficients`、`local_spin2_coefficients`、`match_one`、`gradient_flow_to_quasi_coefficients` |
| `_tmd.py` | 胶子 TMD OPE 算符几何、场强/对偶、Wilson line、矩阵元与扫描 | `staple_wilson_line*`、`M_mu_lambda_nu_rho`、`gluon_tmd_operator`、`tmd_matrix_elements*`、`full_channel_tmd_ope_time*`、`gradient_flow_renormalized_tmd`、`scan_staple_length`、`fit_staple_plateau` |
| `_soft.py` | soft/rapidity 因子、短距重整因子与 MSbar TMD 参照 | `Z_E`、`sqrt_Z_E`、`rapidity_subtraction`、`short_distance_renormalization_factor`、`sdr_renormalized_tmd`、`soft_subtraction` |
| `_zr.py` | 自重整化 Z_R：数据集、模型、逐样本拟合 | `Z_MS`、`th_hB`、`th_ZR`、`ZRDataset`、`fit_ZR`、`fit_ZR_samples`、`build_hB_dataset` |
| `_hybrid.py` | 混合方案拼接 + λ 外推 + `hR_x` Fourier | `hR_z_Pz`、`fit_hR_lambda`、`hR_lambda`、`hR_x` |
| `_matching.py` | 胶子/夸克一圈 NLO 匹配核与离散 plus 卷积 | `hR_PDF`、`C`、`C_gluon_ratio`、`_matching_matrix`、`Si` |
| `_tmdextract.py` | 准 TMD/CS 核/SFTX 匹配/hybrid matching | `quasi_tmd_pdf`、`quasi_pdf_gluon`、`cs_kernel_*`、`tmd_matching_hybrid`、`scheme_c0_coefficient`、`sftx_gluon_matching_coeff` |
| `_nnlo.py` | 两圈有限转换（D_Γ、胶子 U/H/P、短距 C0） | `local_ratio_factor`、`gluon_endpoint_factor`、`short_distance_c0`、`flow_log` |
| `_line_mass.py` | 流化 Wilson line 线质量闭式 F(x)/R_K/H3 | `line_mass`、`line_mass_kernel*`、`effective_slope`、`finite_segment_kernel`、`h3_log_difference` |
| `_tail.py` | 长距解析尾 `(C+B/λ)e^{−ηλ}` Fourier 与截断误差 | `tail_shape`、`tail_amplitude_fit`、`analytic_tail_fourier`、`tail_fourier_continuum`、`abrupt_cutoff_error`、`power_exp_tail_fourier` |
| `_extrapolate.py` | 连续极限/L/Pz 联合外推 | `hR_form`、`build_fit_data`、`fit_hR_PDF_extrap`、`fit_hR_PDF_extrap_boot` |
| `_gluon_matching.py` | **新**：统一论文胶子一圈坐标/动量匹配核、OPE 矩与 ratio 分母 shift、LO singlet splitting、项目 note `unpolar_c` 核、APV 和与 RGR 演化 | `gluon_momentum_kernel_gg/gq`、`gluon_coordinate_kernel_gg/gq`、`gluon_ratio_kernel*`、`gluon_hybrid_kernel_addition`、`gluon_ope_moment_coefficients`、`gluon_ratio_moment_*`、`lo_splitting_*`、`gluon_apv_renormalon_sum`、`singlet_rgr_evolution` |
| `_gluon_short_distance.py` | **新**：局域短距 OPE 系数/投影/Z_MS/ζ_eff、GF 归一化端点与 C0/RGR+LRR 参照 | `gluon_local_*`、`gluon_normalized_endpoint_factor`、`gluon_short_distance_c0`、`gluon_t_minus_s_rgr_reference`、`short_distance_log` |

> 默认路径冻结：`hR_x`/`hR_PDF`/`match_one`/`tmd_matching_hybrid` 有黄金值契约
> （`pyqcd/testing/_renorm_default_golden_contract.py`）；修改只能加可选参数/新函数。

## 10. `pyqcd/pipeline/` 与 `pyqcd/parallel/`

| 文件 | 职责 | 关键入口 |
|---|---|---|
| `pipeline/_config.py` | 默认系综/数据集路径与小工具 | `get_eigen_path`、`get_peram_dir`、`get_peram_file`、`get_gauge_path`、`conf_data_dir` |
| `pipeline/_run_dir.py` | 唯一运行目录创建（tag 校验、原子） | `reserve_unique_run_dir` |
| `pipeline/_runner.py` | 调度入口（env/2pt/3pt/4pt/analysis/TMD 等） | `make_run_dir`、`step_env`、`step_tmd`、`run_pipeline` |
| `pipeline/_steps.py` | 9 步管线实现、持久化、断点续跑、OPE/TMD 严格缓存与守卫 | `step_vertex`、`step_2pt`、`step_3pt`、`step_ope`、`step_analysis`、`step_plots`、`step_report`、`run_pipeline` |
| `pipeline/_tmd9.py` | TMD/多动量 2pt/极化缓存与契约（test9 核心） | `compute_vertices_multi`、`compute_2pt_multi`、`compute_2pt_polarizations_multi`、`_flow_cache_contract` |
| `pipeline/_validate.py` | 原始数据/数组/模板文件校验与进度日志 | `check_raw_data`、`check_input_arrays`、`check_files_existence`、`ProgressLog`、`progress_log` |
| `pipeline/_gradient_flow_gluon.py` | 梯度流胶子 OPE 单步入口 | `run_gradient_flow_gluon_ope` |
| `parallel/_resources.py` | 只读资源探测（不调度/不起进程） | `detect_resources`、`cpu_threads`、`gpu_info`、`total_memory_mb`、`free_disk_mb` |

## 11. `pyqcd/einsum/` — opt_einsum 兼容引擎（阅读入口）

完整契约见 `pyqcd/einsum/AGENTS.md`（冻结/性能/调参/原生 ABI）；常用文件：

| 文件 | 职责 |
|---|---|
| `__init__.py` | 公共导出：`contract`、`contract_expression`、`shared_intermediates`、`query_specialization` 等 |
| `_api.py` | `contract`/`contract_path` 主入口、规划缓存、内核选路 |
| `_expr.py`、`paths.py`、`parser.py`、`helpers.py`、`blas.py` | `ContractExpression`、路径选项、下标解析、代价/BLAS 判定 |
| `_plan_py.py` | 纯 Python 规划（greedy/optimal/branch/dp） |
| `_execute.py` | 通用分步执行/BLAS 直派/缓冲 |
| `_native.py`、`_native_plan.py`、`_kernel_kupl.py`、`_kernel_cuda.py`、`cpp/**` | 原生库绑定、计划字节流、KUPL/CUDA 内核 |
| `_mixed.py`、`_specialize.py`、`_low.py`、`_equivalence.py` | 混合精度/特化/等价映射/分块执行 |
| `_profile_cache.py`、`_autotune.py`、`_tune_*.py` | tune 配置表、自动 tune、子进程隔离与超时 |
| `backends/dispatch.py`、`kupl/`、`cuda/` | 后端分派与 Python/Cython 包装 |
| `_dedicated_step_tables.py`、`_wick_tasklist.py` | **生成表**（勿手改；由生成脚本产出） |

原生 `cpp/` 源码分层：
`cpp/kupl/einsum/{include,src}`（CPU/KUPL ABI、规划核心、apply、dedicated kernel）、
`cpp/cuda/einsum/{include,src}`（CUDA/cuBLAS 执行、专用 kernel、生成 `topology_steps.h`）、
`cpp/cpu/cpu-einsums`、`cpp/cuda/matx`（外部参考构建目录，只读）。

## 12. 测试与参考边界（只读/不要混入生产）

- `pyqcd/testing/`：`python -m pyqcd.testing` 的契约、示例、冻结基线
  （`regression/baselines/legacy_pipeline/`）；生产代码禁止 import。
- `refer/`：外部参考源码/论文/笔记，只读；`refer/git-rep/<name>` 是固定 commit 的
  submodule（工作树不修改）。
- `docs/`：报告/吸收记录/RTD 源；`logs/`：文本日志；`data/`：历史数据与归档脚本。
- `skills/`：领域/运维技能；新增或改名技能后同步 `skills/README.md` 与
  `skills/AGENTS.md`。

## 13. 快速定位表（任务 → 先看哪里）

| 我要做…… | 先看文件/技能 |
|---|---|
| 改梯度流步进/能量密度 | `renorm/_gradient_flow.py`、`testing/_gradient_flow_gluon_contract.py` |
| 改胶子 OPE 算符/Clover | `operator/_gluon_ope.py`、`operator/_gradient_flow_gluon_ope.py`、`renorm/_tmd.py` |
| 改 Z_R/hybrid/lambda 外推 | `renorm/_zr.py`、`_hybrid.py`、`_tail.py`、`_extrapolate.py` |
| 改匹配核/端点/局域 OPE/RGR | `renorm/_matching.py`、`_tmdextract.py`、`_nnlo.py`、`_gluon_matching.py`、`_gluon_short_distance.py` |
| 改分析/拟合/裸矩阵元 | `analysis/_analyse.py`、`_fitter.py`、`_ratio_fit.py`、`_bare_sumratio.py`、`_bare_fit.py`、`_ratio2pt.py`、`_proton_energy.py`、`_fh.py` |
| 改管线/断点/缓存 | `pipeline/_steps.py`、`_tmd9.py`、`_validate.py`、`_run_dir.py` |
| 改后端/I/O/资源 | `tools/_backend.py`、`_torch_backend.py`、`_io.py`、`parallel/_resources.py` |
| 改收缩引擎/性能 | `einsum/_api.py`、`_plan_py.py`、`_mixed.py`、`_profile_cache.py`、`pyqcd/einsum/AGENTS.md` |
| 改本征矢压缩/Ω/BI 筛选 | `vertex/_eigcompress.py`、`skills/pyqcd-blending/SKILL.md` |
| 改命名/目录/格式 | `skills/form/SKILL.md`、根 `AGENTS.md`、`skills/form/scripts/form-audit.sh` |
