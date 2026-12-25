# 状态、产品与 PyQCD 覆盖

## 1. 参考产品链

权威参考工作流根目录在历史环境中为：

```text
/public/group/lqcd/donghx/Diagram_GluonPDF
```

当前拟合输入应只使用 corrected `ratio_v4`，估计量 id 为
`post_ratio_six_direction_vdv_average_v1`，axes
`(boot,pabs,delta_z,tsep,tau)`。旧 ratio v2 和 bare-fit v1 含 C2 momentum-axis
错误，只能追溯，不能用于物理。

默认 Sumratio-difference 参考实现：

```text
Fit_SKILL/Sumratio_Difference_AIC06
Fit_SKILL/artifacts/sumratio_difference_aic06_fallback_v2/<ensemble>
```

其他参考模型：

```text
Fit_SKILL/Bare_Matrix_Fit       # undifferenced Sumratio + Ratio comparison
Fit_SKILL/AIC_Fit               # historical AICc sensitivity, not default
```

## 2. 参考实现状态

| 项 | 状态 | 证据范围 |
|---|---|---|
| strict physical `Tmin` | implemented, tested | L24x72/L32x64/L32x96 注册值和差分开端 |
| Ratio fit | implemented, tested | paired cross-check |
| Sumratio slope | implemented, tested | alternate/established model |
| Sumratio-difference AIC | implemented, tested | 固定 cut、omission penalty、逐 replica |
| complete bootstrap envelope | implemented, audited | 每个 retained point 的 filled coverage |
| quality vs fallback metadata | implemented, audited | 产品字段与图标记 |
| shared configurations/indices | tested | 全部 observables 共享 en/decoded index |
| physical validation of bare matrix | not established | 裸量本身不能替代重整化/物理验证 |

2026-09-03 的 v2 审计记录：27 个 NPZ、27 个 completion record、9 对
six-panel 图；7,830,000 个 filled bootstrap 值全部 finite；4,787 个 accepted
central points、433 个 central fallback，其中 288 个是 L24x72 `|P|=6` 的
zero-dof single-difference。该数字是历史快照；输入或代码变化后必须重跑审计。

## 3. PyQCD 当前覆盖

已实现且有现有测试的通用层：

- `pyqcd.analysis._ratio2pt.run_ratio2pt`：OPE/2pt vacuum subtraction、ratio、
  逐 `z` 拟合和报告。
- `pyqcd.analysis._bare_matrix.run_bare_matrix`：三方向 ratio 平均和拟合。
- `pyqcd.analysis._ratio_fit.fit_ratio`：correlated ratio fit 与逐样本拟合。
- `pyqcd.analysis._ratio_fit.fit_constant_window`：constant window diagnostic。
- `pyqcd.analysis._fitter`：fit、covariance rank、SVD 和 status 传播。
- `pyqcd.analysis._disconnected.resample` / `cov_mat` / `sem`：统计基元。

2026-12-25 吸收后新增的专用实现（契约见 `pyqcd/testing/`）：

- `pyqcd.analysis._bare_sumratio`：strict `physical_tmin=floor(threshold/a)+1`、
  `sumratio_values`、`forward_difference`、固定 cut 的 omission-AIC
  `fit_forward_sumratio_difference` 与逐 replica fallback；
  契约 `_bare_sumratio_contract.py`。
- `pyqcd.analysis._bare_fit`：严格开区间 `physical_t_separation_interval`
  （`floor+1`/`ceil−1`）、全部连续子窗 `contiguous_t_windows`、公共域缺失计数、
  `omission_penalized_aic`/`aic_weights`、`select_aic_candidates`（quality 平均 +
  预计算 SD/raw χ²/单点诊断 fallback）、`anchor_index`/`adjacent_anchor_factors`/
  `reconstruct_adjacent_amplitudes`、`symmetric_two_state_*`、`joint_c2_rational_*`
  与能隙换算；契约 `_bare_fit_and_blending_contract.py`。

仍不等价为已迁移的外部产品：逐 observable 的 `M_quality`/`M_filled` 完整产品
schema、外部产品审计器与真实数据物理验证需要单独接线；本库提供的通用函数可作为
其计算核心。不能把函数存在或 synthetic 契约通过称为外部 v2 产品已完成迁移。

## 4. 最小验证命令

PyQCD 通用回归：

```bash
python -m pyqcd.testing
bash data/from-logs/logs/test0_ratio/run-local.sh
bash data/from-logs/logs/test0_bare/run-local.sh
```

相关单模块入口：

```bash
python -B -m pyqcd.testing._fit_identifiability_contract
python -B -m pyqcd.testing._fit_status_propagation_contract
python -B -m pyqcd.testing._bootstrap_resampling_contract
python -B -m pyqcd.testing._statistics_edge_contract
```

如果参考工作流可用，可按来源文档运行：

```bash
python run.py audit-inputs --ensemble L32x96
python run.py fit-all --ensemble L32x96
python audit_products.py
python -m unittest discover -s tests -v
```

这些命令可能依赖外部数据和环境；不能在 PyQCD 仓库内默认它们存在。

## 5. 审计清单

- 所有 expected channel/flavor products 和 completion JSON 存在。
- NPZ hash 与 completion record 一致。
- 每个 accepted fit 的 window 从固定 physical `Tmin` 开始。
- 没有 difference 读取更低 separation。
- `M_boot_filled` 在每个 retained point 有完整 finite replica。
- invalid accepted output 保持 NaN。
- 配置和 bootstrap index 在全部 observables 间一致。
- AIC 权重在相同固定 cut family 内归一化。
- central/replica fallback 和 zero-dof diagnostic 计数可复现。
- 图明确区分 accepted、single-cut 和 fallback。

## 6. 状态边界

外部的完整 v2 产品可在“声明模型与 artifact coverage”范围内标为 `closed`，但该
状态不等于裸矩阵元已经 `physical-validated`。PyQCD 的现有通用拟合层也只能标为
`implemented/tested`；专用契约尚未迁移。
