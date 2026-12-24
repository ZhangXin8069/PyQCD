# 拟合模型、复现入口与配对检查

先读本地信号的来源、坐标、中心值和掩码。用户指定模型或窗口时沿用该选择。下面的日期与参数对应已归档的案例。通用候选、窗口、协方差与 fallback 契约见 [fit-bare](/public/home/donghx/.codex/skills/fit_bare/SKILL.md)。

## 直接 ratio 与时间求和

直接 plateau 拟合 \(R(T,\tau)=M\)。对称 cut \(c\) 保留 \(c\le \tau/a\le T/a-c\) 的有效条目。对 \(T/a=N\) 定义

\[
S_c(N)=\sum_{\tau/a=c}^{N-c}R(N,\tau),\qquad
S_c(N)\simeq B_c+M(N-2c+1),\qquad
D_c(N)=S_c(N+1)-S_c(N)\simeq M.
\]

Undifferenced Sumratio 拟合截距和斜率。差分 plateau 必须有相邻的原生 \(N,N+1\)，且二者均在选定时间窗内。缺失分离值时保留缺口。差分使用同一 replica 并保留相邻差分的交叉协方差。两种 cut 的 \(D_c\) 有不同求和域，跨 cut 的 AIC 需要 [专门的归一化约定](/public/home/donghx/.codex/skills/fit_bare/references/interval-aic.md)。

- `Fit_SKILL/Bare_Matrix_Fit` 提供 2026-09 的斜率、直接 plateau、方向诊断与 paired comparison。历史主窗为 L24x72 \(T/a=5\)–9、L32x64 6–9、L32x96 7–10，主 cut 2。其 \(Q\ge0.05\)、\(\chi^2/\mathrm{dof}\le3\)、窗口与配对接受要求用于复现该批次。历史计数从该批次产物重算。
- `Fit_SKILL/Sumratio_Difference_Fit` 与 `Fit_SKILL/Sumratio_Difference_AIC06` 提供差分及旧 fallback 产品。读配置和 reference，确认历史运行是否采用了新的物理窗、跨 cut 候选及 fallback 规则。
- 三种 signal 并排画法见 `Fit_SKILL/Signals_L24x72_UnpolUD_Ratio_SumDiff_Adjacent_20261127/run.py`。固定相同输入后对照 \(C_3/C_2\)、时间 Sumratio difference 和空间 adjacent self ratio，比较各自的拟合量纲与原生坐标。

比较拟合量时在同配对行求 \(M_1^{(b)}-M_2^{(b)}\)，由其 SD 计算 pull。分别报告统计误差、窗口漂移以及方法差。较窄误差带可来自多个时点联合估计或归一化共模抵消，激发态污染用变窗、残差和谱模型另行检查。

固定窗常数的协方差对照见 `Quark_PDF/Constant_Anchor075_P34_AllStages_20261122/01_bare` 下的 `NoReg_Constant_F32P30_P3_20261123`、`Separate_ReIm_RawCov_F32P30_P3_20261123` 与 `Uncorrelated_Constant_F32P30_P3_20261123`。严格无正则化时先检查原始协方差能否 Cholesky 分解。分开 Re/Im 可保留各分量的时间协方差，非关联对照只以逐点方差加权。三种对照均保留原始 replica 配对用于复数重建和误差估计。

## 空间 self ratio 与绝对裸量

对 [平均后的复数 \(R_n\)](physics-conventions.md)，令 \(M_0\) 为同动量的局域实部拟合，\(n=z/a\)。

| 输入信号 | 基态量恢复 |
|---|---|
| \(S_n=R_n/\operatorname{Re}R_0\) | \(M_n=M_0\,\widehat S_n\)，原点由 \(M_0\) 给出 |
| \(Q_n=R_n/R_{n-1}\) | \(M_n=M_{n-1}\widehat Q_n\) |
| \(D_n=S_n-S_{n-1}\) | \(M_n=M_0(1+\sum_{k=1}^n\widehat D_k)\) |

帽号表示每条样本的 plateau 常数或两态模型的基态系数。复数相除逐 replica 在相同 \(T,\tau\) 上执行。保存分子分母交集、直接分母风险及重建沿途风险。出现零或未稳定分辨的局域荷时，检查是否应改用直接 ratio。可在公共非零域检查原始 telescoping 恒等式，再独立复算拟合后的逐行绝对量。三种方案的谱推导及对照见 [self_ratio.md](/public/home/donghx/.codex/Markdown/self_ratio.md) 第 18–23 节。直接 self ratio 的谱比及一阶展开见 [arXiv:2610.39944v1](https://arxiv.org/abs/2610.39944v1) 式 (5)、(9)–(11)。本地对称三项式、相邻/锚点及空间差分是据此构造的有效模型与测试。

逐方向 \(C_3(z)/C_3(0)\) 与普通 ratio 的配对例子见 `Fit_SKILL/Ratio_Self_Comparison_2000_0p7/README.md`。按已平均的 \(R_n\) 构造三种空间方案并与直接 ratio 比较的入口见 `Fit_SKILL/Quark_FourMethods_Comparison_L32x96_P45_First100_20261117`。

### Adjacent + 物理 anchor

用 \(n_\star=\max\{n:na<z_{\rm cut}\}\)。到锚点含端点使用 \(Q_n=R_n/R_{n-1}\)，锚点之后使用 \(Q_n=R_n/R_{n_\star}\)。\(z=z_{\rm cut}\) 归固定锚点分支。局域 \(n=0\) 用 \(\operatorname{Re}R_0\)；在有信号的非局域点联合拟合 Re/Im，估计完整交叉协方差。固定锚点由已拟合的相邻链得到，后续每个点只乘一次自己的 \(\widehat Q_n\)。零距虚部、锚点的恒等自比等对称零或常数定义排除出似然。

有 AIC 时，所有已登记 cut 共同竞争。共同域为完整可用 \(T\) 窗和最松 cut，\(N_{\rm data}\) 按 SVD 前的有效实观测数计数。对每个 \(z\) 的各候选计算

\[
\mathrm{AIC}_{i,b}=\chi^2_{i,b}+2k_i+2(N_{\rm common}-N_{{\rm data},i}),
\qquad w_{i,b}\propto e^{-(\mathrm{AIC}_{i,b}-\mathrm{AIC}_{\min,b})/2}.
\]

共享一个 Re/Im 候选权重。中心和每条 replica 分别选权重，先平均每个因子的基态常数，再在同一行重建绝对裸量。若无候选过门，用预先计算的候选统计 SD 排序，非局域复数 SD 为 \(\sqrt{\mathrm{SD}_{\rm Re}^2+\mathrm{SD}_{\rm Im}^2}\)，平手按原始 \(\chi^2\) 和登记顺序。记录 fallback 状态与有限覆盖。候选全部不可用时保存缺失。保存未调节与保留的协方差秩、收缩方法、SVD 阈值、权重和完整重建路径。[fit-bare 的相邻锚点规则](/public/home/donghx/.codex/skills/fit_bare/references/adjacent-anchor-aic.md)

| 本地案例 | 参数与入口 |
|---|---|
| 三极化 \(u,d,u-d\) 的固定窗常数 | `Quark_PDF/Constant_Anchor075_P34_AllStages_20261122/all_pdf_pipeline/bare.py`。主归档 \(P=3,4\)，另有 \(P=0\) 辅助输入。严格 0.80–1.10 fm，cut 2，0.75 fm 锚点阈值，原生 \(n_\star=7,8,9\)。 |
| 三 ensemble unpolarized \(u-d\) 0.60 fm anchor AIC | `Fit_SKILL/Adjacent_Anchor_AIC_3ens_20261201/inputs.py`、`run.py`、`verify.py`。实际 \(T/a\) 为 7,8／8,9,10／9,10,11。读取或补齐 C24P29/E32P29 后拟合，F32P30 使用已核验的独立拟合文件。 |
| 三 ensemble transversity \(u-d\) 同方案 | `Quark_PDF/Constant_Anchor075_P34_AllStages_20261122/Transversity_UD_AIC_RGR_LRR_P345_JAM_20261201/bare.py`，另存相对符号待确认状态。 |

后两项案例 \(P=3,4,5\)，2000 配对样本，\(0.65<T<0.90\) fm，cut 2/3/4，原生锚点 \(n_\star=5,6,7\)，完整窗分别登记在每个 cut 下。使用 Schaefer–Strimmer 相关矩阵向单位阵收缩、相对 \(10^{-8}\) SVD cut、\(\chi^2/\mathrm{dof}<1000,\ Q>10^{-6}\)、有限率至少 0.90。无正自由度的候选仍保留登记。C24P29 cut 4 全部不可用，E32P29 的 cut 4 单 \(T/a=8\) 也不可用。弱分母用复 SNR 小于 3 或模长 1% 分位与中位数之比小于 0.05 单列诊断，特别检查 \(P=5\)。这几个设置用于复现批次，换用户指定的窗口、阈值或 covariance 时保存新版本。

Unpolarized 产物见 `Fit_SKILL/artifacts/adjacent_anchor060_aic_3ens_unpolarized_ud_P345_T0p65to0p9_20261201`，其 manifest `f32_input_sha256` 将 F32P30 指向 `Quark_PDF/Constant_Anchor075_P34_AllStages_20261122/F32P30_UnpolUD_T_Window_20261201/Adjacent_Anchor060_AIC_T0p65to0p9`。Transversity 裸量位于该案例脚本旁 `01_bare`。从 `candidate_registry.csv`、`candidate_fits`、`summary.csv`、`verification.json` 查候选、权重及核验。`P<n>.npz` 存复数 `M_boot`、`normalized_shape_boot`、bootstrap 行号及质量。已有归档的核验可直接调用 `verify.py` 的 `verify` 函数，主入口另会写核验报告。

## 两态、联合 \(C_2\) 和能隙

对 \(T,\tau\) 用同一种单位。对称展开的 ratio 模型为
\[
R(T,\tau)=M+c_1(e^{-\delta\tau}+e^{-\delta(T-\tau)})+c_2e^{-\delta T}.
\]
源汇跃迁振幅相等是所选模型假设。self ratio 的对称一阶展开对 \(S_n,Q_n,D_n\) 使用各自的三个系数。选择展开 ansatz 时，共同 \(C_2\) 约束只向似然增加谱信息，self ratio 下无需再乘或除谱分母。若选择联合 \(C_2\) 的有理 \(C_3/C_2\) 模型则用
\[
C_2(T)=A_0 e^{-E_0T}(1+r e^{-\delta T}),\qquad
R(T,\tau)=\frac{M+c_1(e^{-\delta\tau}+e^{-\delta(T-\tau)})+c_2e^{-\delta T}}
{1+r e^{-\delta T}} .
\]
两式共享 \(r,\delta\)。逐 \(z\) 联合时每个似然放一次 \(C_2\)，跨 \(z\) 共享拟合时整个似然也放一次 \(C_2\)。检查配对、固定相位、所用 \(C_2\) 时间窗、方向平均和 C2–ratio 交叉协方差。平均后的 ratio 用单谱是有效模型近似。

- `fit-bare` 的展开两态默认 ratio-only、按 \(z\) 独立拟合能隙、同一 \(z\) 的 Re/Im 共享；\(P=0\) 与 \(z=0\) 有对称性约束时只拟合实部。物理谱在固定 \(P_z\) 的能量与 \(z\) 无关，逐点 \(\delta_z\) 是有限态截断/可辨识性诊断。
- 对 integer time 用 \(a_{\rm fm}\Delta E_{\rm GeV}/(\hbar c)\)。硬上下界、Gaussian prior、固定 gap 和 joint likelihood 单独记录。检查 profile 双侧闭合、边界、秩和多起点复现，保存逐副本能隙、完整参数及 \(\chi^2/\mathrm{dof}\)。协方差可能因全 \(z\) 共拟而近奇异，先看原始谱和样本秩，登记实际采用的 elbow/SVD 或 shrinkage，保留无调节与调节比较的意义。有限拟合值与 gap 已辨识分别报告。
- 入口按比较选择。`Fit_SKILL/Ratio_TwoState_AIC_Interval_L32x96_20261116` 是直接 ratio 的前 100 行 AIC pilot。`Fit_SKILL/JointC2_L32x96_P45_N2000_20261117` 是有理 joint \(C_2\) 案例，`Fit_SKILL/JointC2_L32x96_P45_FullT_First100_20261117` 为单完整窗。相邻加 0.75 fm anchor 的 \(q_0,q_1,q_2\) 对照使用 `Fit_SKILL/Adjacent_PhysicalAnchor075_TwoState_L32x96_20261122/run.py` 与 `Fit_SKILL/Adjacent_PhysicalAnchor075_JointC2_L32x96_20261122/run.py`，各目录归档记录具体窗与输入。最新 F32P30 \(T/a=8\)–11 的直接 \(C_3/C_2\) expanded 对照见 `Quark_PDF/Constant_Anchor075_P34_AllStages_20261122/F32P30_UnpolUD_T_Window_20261201/README.md`。
- 输出 signal 时核对拟合域、拟合曲线和区外点标记。AIC 曲线应在各候选预测层面加权。比较 \(\Delta E\)、裸量或归一化形状时使用相同输入与行号，说明相同 \(z\) 的比较和整段窗口敏感性。[展开模型](/public/home/donghx/.codex/skills/fit_bare/references/two-state-ratio.md) · [联合有理模型](/public/home/donghx/.codex/skills/fit_bare/references/joint-c2-ratio.md) · [谱分解笔记](/public/home/donghx/.codex/Markdown/excited_state.md)
