# Landau Wilson line 的线性发散

更新于 2026-12-24。后续减除采用第 12.3 节中 $r_{f,\mathrm{ref}}=0.30$ fm 对应的六个 ensemble 系数。论文两阶段模型见第 6 节，历史流窗对照见第 12.1–12.2 节，线自能推导与长度选窗见第 17 节。

## 2. 记号与减除约定

$R=F,A$ 分别表示基础和伴随表示。物理流时间为 $t_f$，格点单位流时间为 $\tau=t_f/a^2$，流半径为 $r_f=\sqrt{8t_f}=a\sqrt{8\tau}$，线长为 $|z|=na$。采用正的单线自能约定

$$
m_{{\rm line},R}=\frac{d_R}{r_f}=\frac{\delta m_R}{\sqrt{t_f}},
\qquad d_R=A_R,\qquad \delta m_R=\frac{A_R}{\sqrt8}.
$$

$A_R$ 和 $\delta m_R$ 对应论文式 (3.15) 的两种无量纲记号。$m_{{\rm line},R}$ 与流半径间的质量差 $\Delta m_R$ 以 $\mathrm{fm}^{-1}$ 计。将线质量换算为 GeV 时乘 $\hbar c=0.1973269804\ \mathrm{GeV\,fm}$。单线的衰减因子为 $\exp(-m_{{\rm line},R}|z|)$，同一约定下减除时乘 $\exp(+m_{{\rm line},R}|z|)$。若把对数比值写成 $\kappa_R|z|\Delta(1/\sqrt{t_f})+B_R$，则 $\kappa_R=-\delta m_R$。矩形 Wilson loop 的周长自能以 $2(|z|+T_W)$ 为几何因子。 [论文式 (3.14)–(3.16)](https://arxiv.org/abs/2611.41421v1) · [Quark gradient flow 的减除约定](/public/home/donghx/.codex/Markdown/gradient_flow_quark_pdf.md)

## 5. Landau 开放线数据

对 thin links 做四维 Wilson flow，每个半径分别从对应流化场的原始起点进行四维 Landau 规范固定。$\overline L_R(z,r_f)$ 是归一化实迹在三空间轴、正反方向和组态上的均值。伴随表示在逐路径层面测量，SU(3) 的归一化迹为 $(|\operatorname{Tr}_F U|^2-1)/8$。两种表示独立拟合。

第 6 节使用双精度 OVR 规范固定的数据，四套 ensemble 具有共同的物理半径 $0.12,0.14,0.16,0.18,0.20$ fm。每套 ensemble 的五档使用同一组态集合。表中的规范固定残差 $\theta$ 按验收批次统计。 [前三套 ensemble 的输入与坐标换算](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig3_four_ensembles_20261215/all_rf/README.md) · [H48P32 逐组态清单](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_H48P32_conf_history_20261217/configurations.csv)

| Ensemble | $a$ [fm] | 五档共同组态数 | $\theta<10^{-14}$ | 按 $\theta<10^{-12}$ 验收 |
| --- | ---: | ---: | ---: | ---: |
| C24P29 | 0.10530 | 976 | 976 | 0 |
| E32P29 | 0.08970 | 1700 | 1700 | 0 |
| F32P30 | 0.07746 | 887 | 887 | 0 |
| H48P32 | 0.05190 | 610 | 158 | 452 |

## 6. 论文两阶段拟合与四个 ensemble 的结果

### 6.1 两阶段模型

按 arXiv:2611.41421v1 §3.4 和 Fig. 4，取 $r_{f,\mathrm{ref}}=0.20$ fm。对四个目标半径 $r_{f,i}=0.12,0.14,0.16,0.18$ fm 分别拟合

$$
D_{R,i}(z)
=\ln\left|\frac{\overline L_R(z,r_{f,i})}
{\overline L_R(z,r_{f,\mathrm{ref}})}\right|
=B_{R,i}-\Delta m_{R,i}|z|.
$$

这里的 $\overline L_R$ 是对每个组态先做体积、颜色迹及三空间轴平均，再对组态取均值的开放直线期望值。论文式 (3.10) 的长线分解具体写为

$$
\overline L_R(z,r_f)
=Z_{L,R}(r_f,a)\exp\left[-A_R\frac{|z|}{r_f}\right]
\ell_R(z,a)\left[1+\epsilon_{L,R}(z,r_f,a)\right].
$$

$Z_{L,R}$ 是与 $z$ 无关的端点和归一化因子，$\ell_R$ 是近似不依赖流半径的长距离函数；$\epsilon_{L,R}$ 收集有限流及离散化修正。故流比值为

$$
D_{R,i}(z)=
\ln\left|\frac{Z_{L,R}(r_{f,i},a)}{Z_{L,R}(r_{f,\mathrm{ref}},a)}\right|
-A_R\left(\frac1{r_{f,i}}-\frac1{r_{f,\mathrm{ref}}}\right)|z|
+\ln\left|\frac{1+\epsilon_{L,R}(z,r_{f,i},a)}
{1+\epsilon_{L,R}(z,r_{f,\mathrm{ref}},a)}\right|.
$$

公共的 $\ell_R(z,a)$ 在比值中消去。第一项是自由截距 $B_{R,i}$，第二项给出 $\Delta m_{R,i}=A_R(1/r_{f,i}-1/r_{f,\mathrm{ref}})$，末项是拟合线性模型所忽略或作为系统偏差诊断的流半径相关修正。

每个半径分别拟合自由截距和长度斜率。比值消去流时间无关的乘性因子，截距吸收随流时间变化的 $z$ 无关项。论文的下限 $|z|>2\max(r_{f,i},r_{f,\mathrm{ref}})$ 在这四个比值中统一为 $|z|>0.40$ fm。项目采用共同上限 $|z|\leq0.93$ fm，保留窗内原生格点。第二阶段保留斜率间的相关性，拟合过原点的关系

$$
\Delta m_{R,i}=A_R\left(\frac{1}{r_{f,i}}-\frac{1}{r_{f,\mathrm{ref}}}\right).
$$

五个物理流时间为 $0.00180,0.00245,0.00320,0.00405,0.00500\ \mathrm{fm}^2$，最后一档作参考。对应的 $\tau=t_f/a^2$ 随格距而变。 [论文 §3.4](https://arxiv.org/abs/2611.41421v1)

### 6.2 配对统计

每个 jackknife 副本在所有流半径与线长删除同一组态，先求 $\overline L_R$ 再取对数比值。参与拟合的均值及副本均为正。两阶段固定各自的 jackknife 协方差，保留相关矩阵中特征值大于最大特征值 $10^{-8}$ 倍的模式。自由度为保留模数减去参数个数。下表误差为逐组态删除（block size 1）的统计标准差，模型、窗口、长程自相关和定标不确定度需另估。同组态下比较窗口时用配对副本的差值估计误差。 [计算设置与输入哈希](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/documentation_updates/linear_devergence_20261217/ref020_manifest.json)

### 6.3 结果

H48P32 使用 2026-12-17 快照中覆盖论文五档的 610 个组态。前三套的组态编号、系数和拟合质量复现了 2026-12-15 的共同半径结果。括号内是末位的 jackknife 统计误差。 [拟合系数表](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/documentation_updates/linear_devergence_20261217/ref020_coefficients.csv)

| Ensemble | 实际 $\lvert z\rvert$ 范围 [fm] | 点数 | $A_F$ | $A_A$ | $\delta m_F$ | $\delta m_A$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C24P29 | 0.42120–0.84240 | 5 | 0.330112(50) | 0.749021(159) | 0.116712(18) | 0.264819(56) |
| E32P29 | 0.44850–0.89700 | 6 | 0.340515(38) | 0.768181(118) | 0.120390(13) | 0.271593(42) |
| F32P30 | 0.46476–0.92952 | 7 | 0.328685(53) | 0.739020(159) | 0.116208(19) | 0.261283(56) |
| H48P32 | 0.41520–0.88230 | 10 | 0.267453(48) | 0.608341(137) | 0.094559(17) | 0.215081(49) |

| Ensemble | 第一阶段最大 $\chi^2/\mathrm{dof}$，F / A | 第二阶段 $\chi^2/\mathrm{dof}$，F / A |
| --- | ---: | ---: |
| C24P29 | 11193.6 / 2402.3 | 32796.4 / 18055.5 |
| E32P29 | 15045.0 / 3697.1 | 1620.5 / 2936.9 |
| F32P30 | 5594.0 / 1904.5 | 10450.6 / 3911.9 |
| H48P32 | 14074.3 / 5240.7 | 7872.2 / 3410.8 |

32 个长度拟合和 8 个流半径拟合的 $Q$ 均小于 $0.01$。C24P29 与 F32P30 的 $A_F$ 中心值相差约 $0.43\%$。论文式 (3.17) 报告这两套的 $A_F$ 为 $0.329408(50)$ 和 $0.330848(58)$，中心值相差约 $0.44\%$。本次 H48P32 的两个表示均比其余三套低约 $18\%$–$22\%$。这些系数是指定模型和窗口下的有限格距诊断值，模型失配限制了对格距趋势的定量解释。 [逐半径斜率与拟合质量](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/documentation_updates/linear_devergence_20261217/ref020_length_slopes.csv) · [论文式 (3.17)–(3.19)](https://arxiv.org/abs/2611.41421v1)

2026-12-15 的 Fig. 4 使用当时六档共有的 585 个 H48P32 组态，得到 $A_F=0.267326(49)$、$A_A=0.608344(141)$。该版图对应旧样本。 [基础表示 Fig. 4](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_four_ensembles_20261215/Fig4_fundamental_four_ensembles_paper_radii.pdf) · [伴随表示 Fig. 4](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_four_ensembles_20261215/Fig4_adjoint_four_ensembles_paper_radii.pdf)

## 12. 长度窗口与参考半径的诊断

- 固定共同物理半径与 $z$ 点时，更换参考半径是对数差分的可逆换基。联合 GLS 在完整协方差或随变换传递的同一保留子空间内给出相同的参数和 $\chi^2$。两阶段方法逐比值作长度拟合，其权重可以随分母变化。对每个参考点重新删模也可能改变保留子空间。 [参考点与协方差审计](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_z_reference_audit_20261118) · [六档参考半径对照](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_reference_scan_20261217/coefficients.csv)
- 在 $r_{f,\mathrm{ref}}=0.22$ fm 的共同五目标半径拟合中，把 $z$ 上限从 $0.93$ fm 提到 $1.17$ fm 且保留 $z>0.44$ fm，系数变化小于 $0.37\%$。改用 $0.78<z\leq1.17$ fm，系数约提高 $3.7\%$–$6.4\%$，长度拟合明显改善，第二阶段仍失配。这组结果量化了短距离点对系数的影响。 [长距离窗口扫描](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_ref022_long_z_20261217/coefficients.csv)

### 12.1 五个 ensemble 的共同参考半径扫描（2026-12-18）

在 $r_{f,\mathrm{ref}}=0.20$ fm 时，基础表示的同格距差值 $A_F(\mathrm{C48P14})-A_F(\mathrm{C24P29})$ 在短窗为 $-0.000578\pm0.000086$（$-0.17\%$），在长窗为 $+0.002052\pm0.000205$（$+0.58\%$）。窗口改变使差值反号，且两阶段拟合均未通过质量门槛，因此这些结果不能用来判定两 ensemble 的物理系数是否一致。

C48P14 的 347 个组态在五档半径均通过文件校验，规范固定残差为 $\theta<10^{-12}$。五套 ensemble 使用共同物理半径 $r_f=0.12,0.14,0.16,0.18,0.20$ fm。依次以其中一档为参考，用其余四档的长度斜率做第 6 节的两阶段拟合。每套 ensemble 的组态在各半径、窗口和参考点间配对，C24P29、E32P29、F32P30、H48P32 的组态数依次为 976、1700、887、610。统计口径沿用第 6.2 节。 [输入与设置](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_reference_scan_five_ensembles_20261218/manifest.json)

六面板图的左右列分别为基础、伴随表示。三行依次为 $A_R$、第一阶段最大的 $\chi^2/\mathrm{dof}$、第二阶段的 $\chi^2/\mathrm{dof}$。虚线对应短窗 $0.44<|z|\leq0.93$ fm，实线对应长窗 $0.78<|z|\leq1.17$ fm。下表取 $r_{f,\mathrm{ref}}=0.20$ fm，括号内为末位 jackknife 统计误差。短窗的下限在扫描中对所有参考半径固定为 $0.44$ fm，第 6 节固定参考半径的下限为 $0.40$ fm。 [六面板图 PDF](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_reference_scan_five_ensembles_20261218/reference_dependence.pdf) · [六面板图 PNG](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_reference_scan_five_ensembles_20261218/reference_dependence.png)

| Ensemble | 长窗实际 $\lvert z\rvert$ [fm] | 短窗 $A_F$ | 长窗 $A_F$ | 短窗 $A_A$ | 长窗 $A_A$ | 长窗第二阶段 $\chi^2/\mathrm{dof}$，F / A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C24P29 | 0.84240–1.15830 | 0.340061(75) | 0.351005(178) | 0.768076(258) | 0.810519(1291) | 4872.9 / 424.9 |
| C48P14 | 0.84240–1.15830 | 0.339483(42) | 0.353057(100) | 0.771265(148) | 0.810501(655) | 14796.3 / 1495.6 |
| E32P29 | 0.80730–1.16610 | 0.340515(38) | 0.358751(111) | 0.768181(118) | 0.806839(588) | 875.6 / 148.9 |
| F32P30 | 0.85206–1.16190 | 0.328685(53) | 0.344563(168) | 0.739020(159) | 0.769996(925) | 239.1 / 46.7 |
| H48P32 | 0.83040–1.14180 | 0.275361(57) | 0.290936(169) | 0.622976(163) | 0.657496(712) | 28.6 / 25.3 |

C24P29 与 C48P14 的格距均为 $0.10530$ fm，两个窗口各自都选中相同的四个原生格点。在参考半径 $0.20$ fm 下，以 C24P29 为基准，C48P14 的 $A_F$ 在短窗低 $0.17\%$，在长窗高 $0.58\%$。长窗的伴随表示差值 $A_A(\mathrm{C48P14})-A_A(\mathrm{C24P29})=(-0.017\pm1.447)\times10^{-3}$，误差按两套独立组态的统计误差传播。该对比同时涉及空间体积、海夸克质量和规范固定门槛的差异。 [同格距逐参考点比较](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_reference_scan_five_ensembles_20261218/same_spacing_comparison.csv)

长窗有 13/50 组的四个长度拟合均达到 $Q\geq0.01$，短窗为 0/50。全部 100 组第二阶段拟合均有 $Q<0.01$。表中系数用于比较窗口与 ensemble 的敏感性，第二阶段的失配仍限制系数的定量解释。 [100 组拟合的系数、质量及配对窗差](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_reference_scan_five_ensembles_20261218/coefficients.csv)

### 12.2 五个 ensemble 的大流半径结果（2026-12-23）

五个 ensemble 采用共同的物理流半径 \(r_f=0.24,0.26,0.28,0.30\) fm，以 \(r_{f,\mathrm{ref}}=0.30\) fm 为参考，在相同的长距离窗口 \(0.78<|z|\leq1.17\) fm 内进行论文式两阶段拟合。前四个 ensemble 各有 100 个通过四档输出验收的组态。H48P32 的本批次 100 个任务中有 99 个组态发布了完整的四档验收标记，表中使用这 99 个组态。所有数据采用双精度 Landau OVR，规范固定验收门槛为 \(\theta<10^{-12}\)。括号内为 jackknife 统计误差。

| Ensemble | 通过组态数 | 实际 \(z\) 范围 [fm] | \(A_F\) | \(\delta m_F\) | \(A_A\) | \(\delta m_A\) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C24P29 | 100 | 0.84240–1.15830 | 0.37189(134) | 0.13148(48) | 0.82894(434) | 0.29308(153) |
| C48P14 | 100 | 0.84240–1.15830 | 0.37204(42) | 0.13153(15) | 0.83330(131) | 0.29462(46) |
| E32P29 | 100 | 0.80730–1.16610 | 0.34847(116) | 0.12320(41) | 0.78021(327) | 0.27584(116) |
| F32P30 | 100 | 0.85206–1.16190 | 0.34072(129) | 0.12046(46) | 0.76378(333) | 0.27004(118) |
| H48P32 | 99 | 0.83040–1.14180 | 0.33061(140) | 0.11689(50) | 0.74087(358) | 0.26194(127) |

| Ensemble | 第一阶段最大 \(\chi^2/\mathrm{dof}\)，F / A | 第二阶段 \(\chi^2/\mathrm{dof}\)，F / A | 第二阶段 \(Q\)，F / A | 两阶段均通过 |
| --- | ---: | ---: | ---: | --- |
| C24P29 | 6.33 / 2.36 | 2.23 / 1.29 | 0.108 / 0.276 | 否 / 是 |
| C48P14 | 64.91 / 9.92 | 7.65 / 0.83 | \(4.76\times10^{-4}\) / 0.435 | 否 / 否 |
| E32P29 | 12.17 / 3.17 | 1.33 / 0.070 | 0.265 / 0.932 | 否 / 是 |
| F32P30 | 15.20 / 7.54 | 2.52 / 0.68 | 0.081 / 0.508 | 否 / 否 |
| H48P32 | 4.79 / 4.40 | 3.94 / 5.10 | 0.0195 / 0.00610 | 否 / 否 |

与第 12.1 节的同一长窗、小流半径结果相比，大流半径的 \(A_F\) 变化依次为 C24P29 \(+5.95\%\)、C48P14 \(+5.38\%\)、E32P29 \(-2.87\%\)、F32P30 \(-1.12\%\)、H48P32 \(+13.64\%\)。对应的 \(A_A\) 变化为 \(+2.27\%\)、\(+2.81\%\)、\(-3.30\%\)、\(-0.81\%\)、\(+12.68\%\)。大流半径没有对五个 ensemble 产生统一方向的平移。H48P32 的变化最大，C24P29 和 C48P14 也有约 \(5\%\) 的上移，E32P29 和 F32P30 的中心值变化较小。

大流半径样本的系数和拟合质量见 [大 \(r_f\) 系数表](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_large_rf_five_ensembles_20261223/large_rf_coefficients.csv)。与第 12.1 节的逐 ensemble 对照见 [比较表](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_large_rf_five_ensembles_20261223/comparison_with_document.csv)，图见 [大 \(r_f\) 与文档结果比较](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_large_rf_five_ensembles_20261223/large_rf_vs_document.pdf)。大流半径结果使用的组态样本和 H48P32 的验收数量与第 12.1 节不同，这些差异同时包含流半径区间、统计样本和规范固定收敛条件的影响。

### 12.3 六个 ensemble 的大流半径系数与参考半径检验（2026-12-24）

后续线性发散减除采用下表 $r_{f,\mathrm{ref}}=0.30$ fm 的系数，按 ensemble 和 Wilson 线表示选取。在矩阵元实际的流半径 $r_f$ 上乘以 $\exp(+A_R|z|/r_f)=\exp(+\delta m_R n/\sqrt{\tau})$，其中 $\delta m_R=A_R/\sqrt{8}$、$n=|z|/a$。

六套均使用 $r_f=0.24,0.26,0.28,0.30$ fm 和共同长度窗口 $0.78<|z|\leq1.17$ fm，逐套保留原生格点，沿用第 6 节的两阶段相关拟合。样本取 2026-12-24 21:24（北京时间）时四档均通过验收的组态，采用双精度 Landau OVR，门槛为 $\theta<10^{-12}$。H48P32 合并了两个批次。每个 jackknife 副本在各半径与长度上删除同一组态，协方差相对特征值截断为 $10^{-8}$。括号为末位统计误差。 [样本与拟合设置](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_reference_six_ensembles_20261224/manifest.json)

| Ensemble | 组态数 | 实际 $\lvert z\rvert$ [fm] | 点数 | $A_F$ | $\delta m_F$ | $A_A$ | $\delta m_A$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C24P29 | 100 | 0.84240–1.15830 | 4 | 0.37189(134) | 0.13148(48) | 0.82894(434) | 0.29308(153) |
| C48P14 | 100 | 0.84240–1.15830 | 4 | 0.37204(42) | 0.13153(15) | 0.83330(131) | 0.29462(46) |
| E32P29 | 100 | 0.80730–1.16610 | 5 | 0.34847(116) | 0.12320(41) | 0.78021(327) | 0.27584(116) |
| F32P30 | 100 | 0.85206–1.16190 | 5 | 0.34072(129) | 0.12046(46) | 0.76378(333) | 0.27004(118) |
| G36P29 | 192 | 0.82560–1.16960 | 6 | 0.33712(88) | 0.11919(31) | 0.75506(253) | 0.26696(90) |
| H48P32 | 199 | 0.83040–1.14180 | 7 | 0.33019(96) | 0.11674(34) | 0.73961(263) | 0.26149(93) |

固定组态、长度和四档半径后，将参考半径从 $0.24$ fm 换到 $0.30$ fm，系数最大相对变化为 $0.067\%$，出现在 E32P29 的基础表示。下表给出 $0.24$ fm 参考的系数及换参考后的变化率，变化率以 $0.24$ fm 结果为基准，误差取同组态的配对 jackknife。两阶段拟合逐比值使用各自的协方差，权重随参考点而变。联合拟合传递同一保留协方差子空间时，系数在数值精度内一致。 [参考半径与流窗对比图](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_reference_six_ensembles_20261224/reference_radius_comparison.pdf) · [配对差值表](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_reference_six_ensembles_20261224/paired_comparisons.csv)

| Ensemble | $A_F(0.24)$ | $A_F$ 变化 [%] | $A_A(0.24)$ | $A_A$ 变化 [%] |
| --- | ---: | ---: | ---: | ---: |
| C24P29 | 0.37182(135) | +0.018 ± 0.031 | 0.82888(431) | +0.008 ± 0.027 |
| C48P14 | 0.37209(42) | -0.016 ± 0.012 | 0.83290(130) | +0.048 ± 0.022 |
| E32P29 | 0.34824(116) | +0.067 ± 0.018 | 0.78028(323) | -0.009 ± 0.044 |
| F32P30 | 0.34075(129) | -0.010 ± 0.022 | 0.76373(333) | +0.006 ± 0.051 |
| G36P29 | 0.33701(87) | +0.034 ± 0.015 | 0.75473(255) | +0.045 ± 0.022 |
| H48P32 | 0.33020(95) | -0.004 ± 0.027 | 0.73973(262) | -0.016 ± 0.044 |

在 $0.24$ 和 $0.30$ fm 两个参考设置下，只有 C24P29 和 E32P29 的伴随表示均达到两阶段 $Q\geq0.01$。表中列出 $0.30$ fm 设置的拟合质量。其余系数作为上述流窗和长度窗下的有效减除系数使用，表中误差为统计误差。 [两阶段拟合图](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_reference_six_ensembles_20261224/two_stage_fits.pdf) · [各参考点系数与拟合质量](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_reference_six_ensembles_20261224/coefficients.csv)

| Ensemble | 第一阶段最大 $\chi^2/\mathrm{dof}$，F / A | 第二阶段 $\chi^2/\mathrm{dof}$，F / A | 两阶段均通过，F / A |
| --- | ---: | ---: | --- |
| C24P29 | 6.33 / 2.36 | 2.23 / 1.29 | 否 / 是 |
| C48P14 | 64.91 / 9.92 | 7.65 / 0.83 | 否 / 否 |
| E32P29 | 12.17 / 3.17 | 1.33 / 0.07 | 否 / 是 |
| F32P30 | 15.20 / 7.54 | 2.52 / 0.68 | 否 / 否 |
| G36P29 | 12.55 / 7.71 | 11.31 / 7.62 | 否 / 否 |
| H48P32 | 6.89 / 5.63 | 7.83 / 5.10 | 否 / 否 |

把整个流窗从 $0.12$–$0.20$ fm 改为 $0.24$–$0.30$ fm 时，H48P32 在 31 个配对组态上的 $A_F$ 增加 $(13.35\pm1.17)\%$，$A_A$ 增加 $(11.37\pm1.10)\%$。历史小流窗的部分结果采用 $10^{-14}$ 的规范固定门槛，这也可能影响流窗对照。完整的五套配对流窗结果见 [配对差值表](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_reference_six_ensembles_20261224/paired_comparisons.csv)。

## 17. 连续理论、有限格距与 H3 推导

### 17.1 连续一圈线自能

取无限体积的欧氏连续理论，令 $z>0$，以 $L_R$ 表示开放直线归一化实迹的期望值。Landau 规范下的线性流方程给出 $B_\mu(t_f,p)=e^{-t_fp^2}A_\mu(p)$，所以等流时间传播子为

$$
\widetilde D_{\mu\nu}(p;t_f)=
\frac{e^{-2t_fp^2}}{p^2}
\left(\delta_{\mu\nu}-\frac{p_\mu p_\nu}{p^2}\right).
$$

展开路径有序指数至 $g^2$，归一化色迹给出二次 Casimir $C_R$。两次线积分可写成

$$
\begin{aligned}
\ln L_R(z,r_f)
&=-\frac{g^2 C_R}{2}\int\frac{d^4p}{(2\pi)^4}\,
 \widetilde D_{zz}(p;t_f)\left|\int_0^z ds\,e^{ip_zs}\right|^2
 +O(g^4)\\
&=-g^2 C_R\int_0^z du\,(z-u)D_{zz}(u;r_f)+O(g^4).
\end{aligned}
$$

长线极限下，$\left|\int_0^z ds\,e^{ip_zs}\right|^2/z\to 2\pi\delta(p_z)$。此时横向投影的 $zz$ 分量等于 1，剩下的三维动量含时间方向。取 $-\ln L_R/z$ 的一圈长线极限，以 $\alpha_s=g^2/(4\pi)$ 表示，得到

$$
m_R^{(1)}(t_f)
=\frac{g^2 C_R}{2}\int\frac{d^3p_\perp}{(2\pi)^3}
\frac{e^{-2t_fp_\perp^2}}{p_\perp^2}
=\frac{g^2 C_R}{4\pi^{3/2}r_f},
\qquad d_R^{(1)}=\frac{\alpha_s C_R}{\sqrt{\pi}}.
$$

指数使贡献主要来自 $p_\perp$ 为 $1/r_f$ 量级及以下的区域。固定物理流半径、理论与规范处方后，$d_R^{(1)}$ 中没有格距。更高阶的耦合跑动和流时间对数会让连续理论的有效 $d_R$ 也随所选物理流时间区间变化。SU(3) 的一圈比值为 $d_A^{(1)}/d_F^{(1)}=9/4$。 [连续 Landau 核的详细推导](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_long_slope_finite_rf_20261118/THEORY.zh-CN.md)

### 17.2 有限格距的 $a^2/r_f^2$ 修正

以 Wilson plaquette 规范作用量、Wilson flow 和沿格轴的直线为例。线方向的长距离和式选出 $p_z=0$，横向积分变成

$$
m_R^{(1)}(a,t_f)=\frac{g_0^2 C_R}{2}
\int_{\mathrm{BZ}_3}\frac{d^3p}{(2\pi)^3}\,
\frac{e^{-2t_f\widehat p^2}}{\widehat p^2},
\qquad
\widehat p_j=\frac{2}{a}\sin\frac{ap_j}{2}.
$$

在 $a/r_f\ll1$ 时，$\widehat p^2=p^2-\tfrac{a^2}{12}\sum_jp_j^4+O(a^4p^6)$。令 $b=2t_f=r_f^2/4$，将展开同时代入传播子分母和流核。用三维角平均 $\langle\sum_jp_j^4\rangle_\Omega=3p^4/5$，积分核的角平均为

$$
\left\langle \frac{e^{-b\widehat p^2}}{\widehat p^2}\right\rangle_\Omega
=e^{-bp^2}\left[\frac1{p^2}+\frac{a^2}{20}(1+bp^2)+\cdots\right].
$$

将 Brillouin 区延展到连续动量空间作渐近展开，角平均修正项与主项的径向积分比为
$$
\frac{a^2}{20}\,
\frac{\int_0^\infty dp\,p^2(1+bp^2)e^{-bp^2}}
{\int_0^\infty dp\,e^{-bp^2}}
=\frac{a^2}{16b}=\frac{a^2}{4r_f^2}.
$$
因此在这个离散化例子里

$$
m_R^{(1)}(a,t_f)
=\frac{g_0^2C_R}{4\pi^{3/2}r_f}
\left[1+\frac{a^2}{4r_f^2}+O\left(\frac{a^4}{r_f^4}\right)\right].
$$

$1/4$ 是上述 Wilson 作用量和流核的一圈系数，不是所有格点作用量的通用系数。固定物理 $r_f$ 时，减小 $a$ 会压低这一例子中的相对截断项 $a^2/(4r_f^2)$；固定 $a$ 时增大 $r_f$ 也会压低它。但在固定线长 $|z|$ 下增大 $r_f$ 会增大 $r_f/|z|$，使端点重叠和有限长度修正更明显。选择拟合区间需同时满足 $a/r_f$ 足够小、$|z|/r_f$ 足够大。$r_f=0.20$ fm 时，C24P29/C48P14、E32P29、F32P30、H48P32 的 $a/r_f$ 分别约为 $0.53,0.45,0.39,0.26$。 [论文关于流半径与截断效应的讨论](https://arxiv.org/abs/2611.41421v1)

H48P32 在共同 $r_f=0.12$–$0.20$ fm 下的 $a/r_f$ 约为 $0.43$–$0.26$。上述 Wilson 例子给出的单流线相对修正从 $r_f=0.12$ fm 的 $4.7\%$ 降到 $r_f=0.20$ fm 的 $1.7\%$。如果把质量差按 $r_f=0.12,0.20$ fm 两档构成归一化斜率，第 17.3 节的同一模型估计其相对 $a^2$ 项约为 H48P32 的 $9.2\%$、F32P30 的 $20.4\%$、C24P29/C48P14 的 $37.7\%$。这说明较粗格距可能把抽取的系数向上推，方向上与本次细格距 H48P32 的中心值较低相容；这些百分数只是特定作用量和流核下的示例估算，不能直接当作本项目的改正量。

第 12.1 节长距离窗口下，H48P32 的 $A_F=0.290936(169)$，比 F32P30 的 $0.344563(168)$ 低约 $15.6\%$；伴随表示低约 $14.6\%$。H48P32 的第二阶段 $\chi^2/\mathrm{dof}$ 仍为 $28.6$ 和 $25.3$，所有五 ensemble 第二阶段拟合也都没有通过质量门槛。因此不能把这一差值解释成已测得的连续极限格距效应。领先 $a^2/r_f^2$ 项可能贡献其中一部分，当前拟合失配、有限 $z/r_f$ 项、不同流半径上的连续高阶项及窗口/协方差敏感性也都尚未分离。 [五 ensemble 参考半径扫描](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_Fig4_reference_scan_five_ensembles_20261218/coefficients.csv)

#### Landau 规范固定是否造成 H48P32 偏移

开放 Wilson 线的期望值依赖规范固定处方，而长线对不充分固定较敏感。在 H48P32 的 2026-12-13 短窗 $0.40<|z|\leq0.93$ fm 中，全部 419 个组态得 $A_F=0.266883(60)$，仅用 158 个 $\theta<10^{-14}$ 组态得 $0.267576(93)$，仅用另外 261 个 $\theta<10^{-12}$ 组态得 $0.266532(76)$。后两组不是同组态配对，因此差值不构成收敛门槛的独立效应测量。这个短窗对照显示三种样本的中心值接近，但不能排除长窗中门槛效应不同，也不能单独解释长窗的跨 ensemble 差异；严格子样本的拟合质量仍不合格。要分离门槛效应，应在相同 H48P32 组态、相同流化场上成对完成 $10^{-12}$ 与 $10^{-14}$ 固定，并比较长短窗的配对 $A_R$ 与局部斜率。 [H48P32 门槛子样本对照](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_H48_window_scan_20261213/window_scan.csv)

#### 换用 Coulomb 规范

对沿空间方向的直线，Landau 规范的传播子投影为 $1-p_z^2/p^2$，Coulomb 规范的空间投影为 $1-p_z^2/\boldsymbol p^2$，其中 $p^2=p_4^2+\boldsymbol p^2$。在长线线性项所选出的 $p_z=0$ 模式上，两者都等于 1，因此同一连续流方案下一圈的领先线自能系数相同。有限线长还会采样 $p_z\neq0$ 的模，故曲率和局部斜率的收敛方式可以因规范而异。Coulomb 规范没有理论保证能改善线性拟合，也可能带来不同的有限长度效应和 Gribov 拷贝敏感性。 [论文 §3.3 对领先线自能的讨论](https://arxiv.org/abs/2611.41421v1)

要判断 Coulomb 规范是否对本数据有帮助，应在同一 H48P32 组态和同一批流化场上，配对测量 Landau 与逐 Euclidean 时间片的 Coulomb 固定结果，分别控制各自规范条件残差，再使用相同的物理流半径、$z$ 窗口和 jackknife 删除组态。比较各半径对的局部斜率平台、两阶段残差、窗口移动和多初始规范变换结果。Coulomb 条件只保持空间旋转对称性，不保持 Euclidean 四维旋转对称性，因此还应报告三个空间方向的结果及其离散化差异。现有数据尚无 Coulomb 规范的配对结果，不能断言它会改善 H48P32 的系数。

### 17.3 对流比值和连续极限的影响

在窄物理流窗用常数近似 $d_R^{\mathrm{cont}}$ 与 $\eta_R$，写 $m_R(a,r)=d_R^{\mathrm{cont}}/r+\eta_R a^2/r^3+\cdots$。两档半径的长线斜率差给出

$$
\frac{m_R(a,r_i)-m_R(a,r_j)}{1/r_i-1/r_j}
=d_R^{\mathrm{cont}}+\eta_R a^2
\left(\frac{1}{r_i^2}+\frac{1}{r_i r_j}+\frac{1}{r_j^2}\right)+\cdots .
$$

这项在 $D_{R,i}(z)$ 中的形状为 $-\eta_R |z|a^2\Delta(r_f^{-3})_i$。提高 $z_{\min}$ 会衰减有限长度项，乘 $|z|$ 的格距效应依然进入长距离斜率。单一半径对的两个线性幅度共线，共同半径范围和多个格距有助于区分它们。固定同一组物理流半径时，只有建立可接受的模型并控制长度窗、物理体积等差异后，$d_R(a)$ 的连续极限比较才有定量意义。

若固定的是 $\tau=t_f/a^2$，则 $r_f=a\sqrt{8\tau}$，$a/r_f$ 保持常数。将格点积分的变量换成 $k=ap$，质量变成 $g_0^2 C_R/(2a)$ 乘上仅依赖 $\tau$ 的无量纲积分。固定 $a$ 取 $\tau\to0$ 时，积分仍受 Brillouin 区调节。$1/r_f$ 渐近式适用于先在固定正 $t_f$ 下取 $a/r_f\to0$ 的路径。

### 17.4 Landau 有限长度核

令 $G(u)$ 和 $H(u)$ 分别为 $e^{-2t_fp^2}/p^2$ 和 $e^{-2t_fp^2}/p^4$ 的四维径向 Fourier 变换。$H$ 带有红外加法常数，以下只用其导数。用 Schwinger 参数积分得到 $G(u)=(1-e^{-u^2/r_f^2})/(4\pi^2u^2)$。由 $-\nabla^2H=G$ 积分原点正则的径向解，

$$
H'(u)=-\frac{1}{u^3}\int_0^u dv\,v^3G(v)
=-\frac{u^2-r_f^2(1-e^{-u^2/r_f^2})}{8\pi^2u^3}.
$$

沿 $u\hat z$，传播子中的 $-p_z^2$ 对应二阶位置导数，因而

$$
D_{zz}(u;r_f)=G(u)+H''(u)=-\frac{3H'(u)}u
=\frac{3}{8\pi^2u^2}
\left[1-\frac{r_f^2}{u^2}\left(1-e^{-u^2/r_f^2}\right)\right].
$$

对第 17.1 节的线积分求导，局部质量 $\mu_R=-\partial_z\ln L_R=g^2C_R\int_0^z du\,D_{zz}(u;r_f)+O(g^4)$。在 $z/r_f\gg1$ 时，

$$
\mu_R^{(1)}(z,r_f)=d_R^{(1)}
\left[\frac1{r_f}-\frac{3}{2\sqrt{\pi}z}
+\frac{r_f^2}{2\sqrt{\pi}z^3}
+O\left(\frac{r_f^4 e^{-z^2/r_f^2}}{z^5}\right)\right].
$$

同一微扰阶、同一耦合下，流半径间的差分消去共同的 $1/z$ 项。剩余的首个幂次修正为 $\Delta(r_f^2)/z^3$，积分回对数比值时得到正号的 $\Delta(r_f^2)/z^2$ 项。 [Landau 精确有限长度核](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_long_slope_finite_rf_20261118/THEORY.zh-CN.md)

### 17.5 H3 联合拟合

对同一表示的 $N_{\rm flow}-1$ 个独立差分作联合相关拟合，$\Delta$ 表示目标档减参考档。用 $z>0$ 书写模型

$$
D_i^{\rm H3}(z)=B_i-d\,z\Delta(1/r_f)_i
+\frac{k_3\,\Delta(r_f^2)_i}{2z^2}.
$$

$d$、$k_3$ 和各档的 $B_i$ 共 $N_{\rm flow}+1$ 个参数。H3 的名称来自局部质量的 $z^{-3}$ 项。理论的一圈共同耦合关系为 $k_3=d_R^{(1)}/(2\sqrt{\pi})$，实际拟合把 $d$ 和 $k_3$ 作为独立参数。对半径对 $(r_i,r_j)$，令 $D_{ij}=\ln\overline L_R(z,r_i)-\ln\overline L_R(z,r_j)$。H3 预测相邻长度 $z_L,z_R$ 间的有效系数为

$$
-\frac{D_{ij}(z_R)-D_{ij}(z_L)}{(z_R-z_L)(1/r_i-1/r_j)}
=d-k_3 r_i r_j(r_i+r_j)
\frac{z_L^{-2}-z_R^{-2}}{2(z_R-z_L)}.
$$

有限差分中的最后一个因子是 $z^{-3}$ 在该线段上的平均值。

经验 $c_{\rm flow}$ 项源于假设线质量额外含 $c_{\rm flow}t_f$，在比值中形如 $-c_{\rm flow}z\Delta t_f$，$c_{\rm flow}$ 的单位为 $\mathrm{fm}^{-3}$。它与单个半径对的 $d$ 项同乘 $z$，两者的分离依赖流半径方向的信息。

### 17.6 抽取线自能的长度窗口

固定正流时间时，第 17.4 节的传播子在原点有限，$D_{zz}(0;r_f)=3/(16\pi^2 r_f^2)$。将其代入第 17.1 节的线积分，并用 $\int_0^z du\,(z-u)=z^2/2$，得到 $z\ll r_f$ 时的一圈展开

$$
\left.\ln L_R(z,r_f)\right|_{O(g^2)}
=-\frac{3g^2 C_R}{32\pi^2}\frac{z^2}{r_f^2}
+O\!\left(g^2\frac{z^4}{r_f^4}\right).
$$

当 $z$ 同时小于两档流半径时，对数比值也从 $z^2$ 起步，局部斜率随 $z$ 从零增长。长线区间 $z\gg\max(r_i,r_j)$ 则由线自能差主导。在同一圈、共同耦合下，两档的共同 $1/z$ 局部质量项相消。将第 17.4 节的差分除以逆半径差，得到

$$
\left.\frac{\mu_R(z,r_i)-\mu_R(z,r_j)}{1/r_i-1/r_j}\right|_{O(g^2)}
=d_R^{(1)}\left[1-\frac{r_i r_j(r_i+r_j)}{2\sqrt{\pi}\,z^3}
+\cdots\right].
$$

用两阶段线性模型时，优先选择局部斜率趋于稳定的较大 $z$。可从论文的 $|z|>2\max(r_i,r_j)$ 起步，移动窗口端点并检查各流半径对的相邻点斜率、配对系数变化与两阶段拟合质量。上限取信号可靠且低于空间半盒的长度，并保留足够原生格点检验曲率。增大 $z$ 会抑制这里的有限长度项，长距离斜率仍包含第 17.3 节的格距修正。 [论文式 (3.16)](https://arxiv.org/abs/2611.41421v1)

### 17.7 局部斜率与拟合窗口的选择

对目标半径 $r_i$ 与参考半径 $r_{\rm ref}$ 定义 $D_i(z)=\ln[L_R(z,r_i)/L_R(z,r_{\rm ref})]$。两阶段模型测量的归一化局部斜率为

$$
A_{\rm loc}(z)=-\frac{\partial_zD_i(z)}{1/r_i-1/r_{\rm ref}}.
$$

由小距离展开，$z\ll r_i,r_{\rm ref}$ 时

$$
A_{\rm loc}(z)=\frac{3g^2C_R}{16\pi^2}z
\left(\frac1{r_i}+\frac1{r_{\rm ref}}\right)
+O\!\left(g^2(z/r_f)^3\right),
$$

所以局部斜率从零开始随 $z$ 增长。长距离时，局部斜率趋向 $d_R^{(1)}$，主导的两半径相关有限长度修正按 $1/z^3$ 衰减，见第 17.6 节。理论上应在进入局部斜率平台后拟合，并同时检查统计信号、空间半盒限制和窗口移动下的系数稳定性。

五 ensemble 的扫描中，$0.78<z\leq1.17$ fm 长窗比 $0.44<z\leq0.93$ fm 短窗更接近长距离区，13/50 组长窗第一阶段的四个流斜率均有 $Q\geq0.01$，短窗为 0/50；但所有 100 组第二阶段流半径拟合的 $Q$ 均小于 0.01。故长窗是当前较有理论依据的候选窗口，现有结果仍不足以报告通过质量检验的系数。该判断也受各 ensemble 的物理体积、质量、规范固定精度及统计误差影响。

## 18. 共同流时间的 H3 检查

2026-12-17 的 H3 对照取 $r_f=0.16,0.18,0.20,0.22$ fm 和 $0.78<|z|\leq1.17$ fm。四流中只有 F32P30 的伴随表示达到主拟合 $Q\geq0.01$。共同去掉 $0.16$ fm 后，三流中 6/8 组达到主门槛。加上分箱、协方差截断及留一流半径检验，C24P29 伴随、E32P29 伴随和 F32P30 两种表示通过该窗口的检验。H48P32 三流得到 $d_F=0.30615(131)$、$d_A=0.6901(50)$，基础表示主拟合及伴随表示留一预测仍有失配。50 个共同 flow–$z$ 窗口中没有八组全过主拟合门槛的窗口。 [H3 系数和窗口](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_H3_common_flow_20261217/coefficients.csv) · [留一流半径检验](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_H3_common_flow_20261217/leave_one_flow.csv)

## 历史记录

- 早期闭合圈、静态势与 HYP 的结果使用各自的几何因子与调节方案。旧版 PDF 减除测试的系数和输入见原文第 11 节。 [原文完整归档](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/documentation_updates/linear_devergence_20261217/original.md) · [早期线质量记录](/public/home/donghx/.codex/Markdown/divergence.md)
- 2026-11 的提高 $z_{\min}$、C24P29 两流与八流 H3 历史结果可按原窗口和样本复查。 [C24P29 两流](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_H3_C24_twoflow_20261120/RESULTS.zh-CN.md) · [三 ensemble 八流扫描](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_H3_window_grid_20261124/RESULTS.zh-CN.md)
