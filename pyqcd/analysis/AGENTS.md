# AGENTS.md — pyqcd/analysis

Jackknife/Bootstrap/meff/ratio_3pt、disconnected/3pt 编排、色散拟合（`_dispersion.py`）、
c0 裸矩阵元提取（`_ratio_fit.py`，zengch 逻辑移植）、
数据分析与作图功能链（独立实现，功能对齐 refer/huangcl 02/03/04/05/06 步）。

## 功能链模块

| 模块 | 功能（参考脚本） | 顶层入口 |
|---|---|---|
| `_ana_3dir.py` | 05：三方向 ratio/corr2 → meff/相关矩阵/直方图 | `analyze_3dir` |
| `_plots.py` | 图表工具全集（plot_errbar/scatter/hist + single/multi + 10 色 + 峰值内存） | — |
| `_fitter.py` | calc_chi2(_dof)/fit（lsqfit 封装，prior 优先）/FitParams/make_summary_table | — |
| `_ratio2pt.py` | 02：2pt+OPE → 真空扣除 ratio → 逐 z 拟合 → ratio/c0/chi2 图 | `run_ratio2pt` |
| `_ana_ratio.py` | 03：纯画图（单 fit 图/对比图/nofit 图，读 02 输出） | `ana_ratio_plot_all` |
| `_bare_matrix.py` | 03_bare：三方向（动量置换+OPE 组合）ratio → 平均 → 拟合 → 图 | `run_bare_matrix` |
| `_proton_energy.py` | 04：2pt → corr2 → E0 拟合 → eff_mass 图（unit=0.197/a GeV） | `run_energy` |
| `_fh.py` | 06：6 方向 ratio 平均 → FH 变换（多 nex）→ 常数拟合 → FH/参数/对比图 | `run_fh` |

## 约定

- 统计基元 sem/resample/cov_mat/model_ratio 复用 `_disconnected.py`；图表一律走 `_plots.py`
  （matplotlib 函数内延迟导入 + `use('Agg')`）；报告 ASCII 表用 `_fitter.make_summary_table`
  （不引入 prettytable 依赖）。
- 数据路径全部参数化（data_root 注入），中间产物（ratio/corr2/fit npz/report txt/png）可读写；
  run_ratio2pt/run_bare_matrix 支持 parts=(start,end) 断点续跑。
- 测试：`bash data/from-logs/logs/test0_{ratio,anaratio,bare,energy,fh}/run-local.sh`
  （test12 风格：makedata 合成物理可解析数据 → verify 断言产物/形状/参数恢复）。
`_analyse.py` 增 dis_connect disconnected 矩阵元构造（PFF/PDF）与分组聚合基元
mean/sum_over_array_of_list（take+stack 等价实现）。

FH 前向差分必须显式零填充（`S(−1)=0`），不能用 `np.roll`：`S(t)=Σ_{τ=nex}^{t−nex}R(t,τ)`
不是周期量，回绕会把最大 `tsep` 的累加搬到第 0 行（`FH(0)` 从 `R(0,0)` 变成
`−S(t_max)`，量级差一个 `t_max`）。契约 `_fh_window_contract.FHForwardDifferenceContractTests`
锁定 `nex=0` 的 `FH(0)=R(0,0)`、`nex>0` 前导行归零、内点等于显式差分。

`_bare_fit.py`（吸收 refer 20261225 的 fit_bare 契约）：与数据无关的拟合构件——
严格物理时间窗 `physical_t_separation_interval`（`floor+1`/`ceil−1`）、全部连续 T 子窗
`contiguous_t_windows`、省略惩罚 AIC `omission_penalized_aic`/`aic_weights`、
逐行 fallback 选择 `select_aic_candidates`（质量平均 + 预计算统计误差 / raw chi2 /
单点诊断降级）、adjacent+physical anchor 商与重建 `anchor_index` /
`adjacent_anchor_factors` / `reconstruct_adjacent_amplitudes`、对称展开两态模型与
联合 C2 有理两态模型及参数计数/能隙换算。契约
`pyqcd/testing/_bare_fit_and_blending_contract.py`。既有 `_bare_sumratio` 仍专用于
Sumratio 差分，不改。
