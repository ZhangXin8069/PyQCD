# `pyqcd-bare-matrix` 实现映射（2026-12-25）

本页把 `SKILL.md` 的拟合契约落到当前源码。首次上手先读
[`pyqcd-onboarding`](../../pyqcd-onboarding/SKILL.md) 与各文件头注释。

## 1. 通用规则与模型：`pyqcd/analysis/_bare_fit.py`

| 契约/模型 | 函数 | 要点 |
|---|---|---|
| 严格物理开区间 | `physical_t_separation_interval(a_fm, tmin_fm=0, tmax_fm=None)` | `Tmin=floor(tmin/a)+1`、`Tmax=ceil(tmax/a)−1`，逐点验证 `tmin<Ta<tmax`，空区间报错 |
| 全部连续 T 子窗 | `contiguous_t_windows(t_values)` | 严格递增整数列表的所有 `(low, high)` 连续子窗（含全 T 与单点窗）；缺 T 不补造 |
| 公共域省略计数 | `omission_count(common_size, candidate_size)` | `N_omit=N_common−N_data`（按 SVD 前实数观测计数由调用方传入） |
| 省略惩罚 AIC | `omission_penalized_aic(chi2, n_params, n_omit)` | `AIC=χ²+2k+2N_omit`，支持广播 |
| 稳定 AIC 权重 | `aic_weights(scores, axis=-1)` | 逐行 `softmax(−ΔAIC/2)`；非有限项权重 0；全无有限项行返回 NaN |
| 逐行候选选择 | `select_aic_candidates(values, scores, passing, *, fallback_score=None, raw_chi2=None, positive_dof=None, single_point_index=None)` | quality 通过者 AIC 平均；否则最小预计算统计 SD（平手 raw χ²→注册顺序）；再否则最小 raw χ²（优先正 dof）；最后登记单点诊断；全无→NaN/status |
| 复数 fallback 分数 | `complex_fallback_score(std_re, std_im)` | `sqrt(SD_Re²+SD_Im²)` |
| physical anchor | `anchor_index(z_values, z_cut)` | 最大索引满足 `z < z_cut`（严格；阈值点归固定锚分支） |
| adjacent 商 | `adjacent_anchor_factors(ratio, anchor)` | `1≤n≤anchor` 用 `R_n/R_{n−1}`；`n>anchor` 用 `R_n/R_anchor`；`n=0` 为 NaN |
| 绝对值重建 | `reconstruct_adjacent_amplitudes(local_amplitude, factors, anchor)` | `M_n=M_{n−1}A_n`（n≤anchor），否则 `M_anchor A_n`；支持复数/额外维度 |
| 对称展开两态 | `symmetric_two_state_ratio(...)`、`symmetric_two_state_parameter_count(...)` | `c0+c1(e^{−δτ}+e^{−δ(T−τ)})+c2 e^{−δT}`；per-z `3n_comp+1`，共享 z `3 n_z n_comp+1` |
| 联合 C2 + 有理两态 | `joint_c2_rational_models(...)`、`joint_c2_rational_parameter_count(...)` | `C2=A0 e^{−E0 T}(1+r e^{−δT})`、`R=[M+B(e^{−δτ}+e^{−δ(T−τ)})+D e^{−δT}]/(1+r e^{−δT})`；per-z `4+3n`，共享 z `4+3∑n_z` |
| 能隙换算 | `gap_lattice_from_gev`/`gap_gev_from_lattice` | `δ=a_fm ΔE/ħc`，`ħc=0.1973269804 GeV·fm` |

## 2. Sumratio 差分专用实现：`pyqcd/analysis/_bare_sumratio.py`

- `physical_tmin(a_fm, threshold_fm=0.6)`：严格 `floor(threshold/a)+1`。
- `sumratio_values(ratio, cut, tseps, tsep_axis=0)`：`Σ_{cut≤τ≤T−cut} R(T,τ)`。
- `forward_difference(sumratio, tmin, tmax, tsep_axis=0)`：`D(T)=S(T+1)−S(T)`。
- `fit_forward_sumratio_difference(...)`：逐 cut 枚举 `Tmax` 候选、Schaefer–Strimmer
  收缩协方差与 SVD、常数 GLS、`χ²+2k+2N_omit` AIC（当前实现按 cut 计算
  `N_omit=max_Tmax−Tmax`）、逐 replica quality/fallback 与完整字段输出。

## 3. 既有底层（复用，勿重复造轮子）

- `pyqcd.analysis._fitter`：`fit`、`fit_identifiability`、协方差 rank、`calc_chi2`、
  `fit_report_lines`；提供 SVD/可辨识性与状态传播。
- `pyqcd.analysis._ratio_fit`：`R_model`、`fit_ratio`（对称两态 ratio 共享 δE）、
  `fit_constant_window`、`fh_adaptive_windows`。
- `pyqcd.analysis._disconnected`：`sem`、`resample`、`cov_mat`、`model_ratio`、
  `ensemble_covariance_ratio`、`fit_status_from_samples`。
- `pyqcd.analysis._analyse`：`Jackknife`/`Bootstrap`/`meff`/`ratio_3pt`。
- `pyqcd.analysis._ratio2pt`/`_bare_matrix`/`_proton_energy`/`_fh`：数据管线入口。

## 4. 契约与验证

```bash
python -B -m pyqcd.testing._bare_fit_and_blending_contract
python -B -m pyqcd.testing._bare_sumratio_contract
python -B -m pyqcd.testing
```

- `_bare_fit_and_blending_contract.py`（9 用例）：严格物理边界/子窗枚举、AIC 权重、
  四类 fallback 行、anchor 分支与 telescoping 重建、两态模型/参数计数/能隙换算。
- `_bare_sumratio_contract.py`：Sumratio 差分、AIC、逐 replica fallback 与 shared index。

## 5. 未闭合边界

- `_bare_fit` 提供模型/规则纯函数，未自带数据加载器或完整外部产品 schema 审计器；
  接入真实 ensemble 时需按 `SKILL.md` 保存 quality/fallback/product 字段。
- 当前 `_bare_sumratio` 的跨 cut AIC 归一化与 `interval-aic.md` 的“公共父域”要求
  仍需按任务声明；不同 cut 改变观测向量时不要直接比较似然。
- 裸量只到 `bare matrix element` 状态；重整化/匹配/连续极限与物理验收由
  `pyqcd-gluon-renorm`/`pyqcd-tmd-chain` 等继续。
