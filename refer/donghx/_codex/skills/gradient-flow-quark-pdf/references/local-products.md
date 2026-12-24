# 本地输入、代码和诊断基线

本页是 2026-12-01 整理的导航，不规定默认参数或当前队列状态。工作区根为 `/public/group/lqcd/donghx/Gradient_Flow_GluonPDF`。下文批次路径相对该根；只读结果清单和源码后再决定是否另建后继版本。

## 原始 Markdown 和理论入口

| 要查什么 | 来源 |
|---|---|
| 开放线、参考流、局部斜率、H3 推导、全 8-flow 窗口 | [linear_devergence.md](/public/home/donghx/.codex/Markdown/linear_devergence.md) §§5–6、12、17–18 |
| Wilson loop / HYP 区别，早期线质量与残余质量约定 | [divergence.md](/public/home/donghx/.codex/Markdown/divergence.md) §§26–29 |
| C3 投影、B 方案、ringed/局域比值、GF 端点、零流及质量 | [gradient_flow_quark_pdf.md](/public/home/donghx/.codex/Markdown/gradient_flow_quark_pdf.md) §§3–10、18（§18 是向量 NNLO；早期章节不是同批数据） |
| Adjacent、自比值激发态展开与相关分母 | [self_ratio.md](/public/home/donghx/.codex/Markdown/self_ratio.md) §18；ref70 实现看下表 |
| 四维流、两个原始时间、Blending 权重、窗口 | [flow_equation.md](/public/home/donghx/.codex/Markdown/flow_equation.md) §§4–11；[gradient_flow.md](/public/home/donghx/.codex/Markdown/gradient_flow.md) §§14–16 为历史测量与验证 |
| 物理 flow 层级；hybrid、RGR/LRR、DGLAP | [tau.md](/public/home/donghx/.codex/Markdown/tau.md)；[hybrid_renormalization.md](/public/home/donghx/.codex/Markdown/hybrid_renormalization.md) §§15–17（hybrid 处方，不直接套 GF） |

论文式开放线比较读本地 [gradient_flow_of_wilsonline_operators.pdf](/public/home/donghx/.codex/Markdown/gradient_flow_of_wilsonline_operators.pdf) §§3.3–3.4、式 (3.12)–(3.17)；NNLO 端点核对看 `quark_gf_ref7_localnorm_NLO_NNLO_20261120/THEORY.zh-CN.md` 与 `code/coefficients.py`，固定耦合来自 `quark_gf_adj75_boot500_localnorm_NLO_NNLO_20261122/coupling.json`。GF provider 的 `config.json` 有源码哈希；校验后导入，不按图上数值反推系数。

## 已存 Wilson-line 对照

- `wilson_line_H3_all8_lnW_20261124/RESULTS.zh-CN.md` 和 `wilson_line_H3_window_grid_20261124/RESULTS.zh-CN.md`：C24P29/E32P29/F32P30 分别 \(a=0.105/0.0897/0.0775\) fm，976/1700/887 conf；共同物理半径约 0.13896–0.24988 fm。全 8-flow 基础表示没有合格窗；各自 H3 工作窗只是条件结果，不等于三组在同窗一致。E32 两个允许窗的系数存在显著配对漂移。`final_coefficient_approved=false`。
- `wilson_line_gfrr_spacing_20261130/{RESULTS.zh-CN.md,compare_spacing.py}`：参考论文物理窗口，但不是完全相同半径。共同窗扫描两阶段和 H3 均未有三组同时通过，F32–C24 的差异只能视作有限格距/窗口的有效斜率差。
- `wilson_line_gfrr_H3_three_slopes_20261130/{RESULTS.zh-CN.md,fit_three_slopes.py}`：固定三个独立斜率、共用 H3 幅度，长度拟合改善不等于斜率阶段通过。并非新的减除系数来源。
- 论文外部 \(A_F=0.329408(50)\)（C24）和 \(0.330848(58)\)（F32）曾用于比较，不是上两项重新拟合的结果，也没有 E32 论文值。切换自有 H3、论文外部系数或其它分支时分别保留出处；不能把 C24/F32 数值平均后默认用于三组。

## 从哪一步继续

| 批次或入口 | 用途与边界 |
|---|---|
| `quark_gf_adjacent_ref70_P345_20261130/analyze.py` | ref70、cut2、\(0.8<Ta<1.1\) fm 常数裸拟合与复数链；逐 flow 的 `bare.npz`、`complete.json`、`edge_audit.csv`、`candidates.csv` 记录输入和回退。 |
| `quark_gf_cut2_nonzero_local_audit_20261125`、`quark_gf_cut2_dz005_common_lambda_20261126` | 非零动量局域分母、fixed-\(\lambda\) 与物理动量支撑的审计入口；勿把后者的 0.05 fm 标签套到每个动量的实际 \(z\) 网格。 |
| `quark_gf_cut2_adjacent_P25_continuum_NNLO_20261126/analyze.py` | 可复用 `linear_flow_fit` GLS，输入时间是 \(t_f\) 数组、中心值及组间独立的中心化 bootstrap 块。整批入口有固定输入/输出，不为只导入函数而重跑整批。 |
| `quark_gf_ref70_P45_rf017_20261130/RESULTS.zh-CN.md` | C24+F32 的 \(n_z=4,5\) 四个共同 flow、两格距试算；实际 \(P_z\) 不完全相同。额外 0.24069 fm 是 C24 小子集的单格距敏感性，不是两格距新半径。 |
| `quark_gf_cut2_P0_continuum_then_zeroflow_20261124/RESULTS.zh-CN.md` | ref75、三个 ensemble 的 \(P_z=0\)，先连续再零流；短距 RGR/PV 目标测试仍未建立可靠质量窗。 |
| `quark_gf_ref70_P0_rf017_m0_20261130/{RESULTS.zh-CN.md,m0_fits.csv}` | ref70 两格距 P0、四个 \(r_f\ge0.17\) fm；NNLO 0.10–0.15 fm 的 \(-0.1806(15)\) GeV 来自差拟合（\(\chi^2/\mathrm{dof}\simeq8639\)），只可在指定诊断中复用。 |
| `quark_gf_ref70_P3_rf017_m0_20261130/RESULTS.zh-CN.md`、`quark_gf_ref70_P345_rf017_m0_20261130/run_receipt.json` | 三个动量统一比较使用 F32 单格距 100 conf/500 bootstrap，四个 \(r_f=0.17940,0.19652,0.21227,0.22693\) fm，NNLO。已乘指定测试 \(m_0=-0.1806\) GeV 的 NPZ 中 `after` 可直接画，不重新乘。全部非零点未过完整尺度和质量门；不可把 \(n_z=3\) 单格距与 \(4,5\) 两格距当同口径。 |
| `quark_gf_cut2_P25_NLO_m0_lamet_20261126/RESULTS.zh-CN.md`、`quark_gf_cut2_P15_NLO_m0_lamet_zlt07_20261126/RESULTS.zh-CN.md` | 旧 ref75/cut2 的 NLO \(\lambda\)/Fourier/LaMET、CT18NLO 对照和尾窗敏感性，输入已含另一测试质量 \(-0.2083\) GeV。不能当成 ref70/NNLO 已完成 lightcone。 |

裸量 ref70 的 `pz_n`、`pz_GeV`、`z_fm`、`rf_fm`、`confs`、`boot_indices` 用于对齐；`M_selected` 是绝对裸量，`localnorm_M_selected` 是形状。`localnorm_M_boot_selected` 轴为 `(bootstrap,p,z)`；配合 `localnorm_quality_accepted`、`localnorm_replica_quality` 读取。其它批次有不同轴名和排列：检查保存者源码和 metadata，勿只凭数组形状转置。

面向比较的坐标图可沿用本地习惯：marker-only，诊断空心，原点单独标记，实部 \([-0.5,2]\)、虚部 \([-2,0.5]\)，用户另指定时从其要求。不同流可加小横向显示偏移，图例用物理 \(r_f\)，数据表保留原横坐标及超出轴限的点。
