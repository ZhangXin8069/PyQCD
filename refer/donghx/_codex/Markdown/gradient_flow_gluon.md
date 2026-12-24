# Gluon gradient flow 的计算流程与理论约定

更新于 2026-12-22。

本文记录本项目目前的 gluon gradient flow OPE、裸矩阵元提取、伴随 Wilson line 线性发散减除、连续极限、有限流 matching、零流外推、残余质量诊断以及 Fourier 和 light-cone matching 流程。文中区分实际已经运行的分析分支、用于交叉检查的诊断分支和仍需独立验证的理论候选。

有限流时间的胶子矩阵元不等于物理 gluon PDF。完整链条是

\[
\text{thin-link gauge field}
\longrightarrow
\text{four-dimensional flowed OPE}
\longrightarrow
\text{C}_2+\text{C}_3\text{ ground-state matrix element}
\longrightarrow
\text{Wilson-line subtraction}
\longrightarrow
 a\to0
\longrightarrow
\text{GF endpoint matching}
\longrightarrow
 t_f\to0
\longrightarrow
 m_0\text{ diagnostic}
\longrightarrow
\text{Fourier and light-cone matching}.
\]

每个阶段都必须记录原始坐标、流半径、动量、bootstrap 行、拟合质量和回退状态。失败拟合或诊断回退不能在后续图中当作通过的物理数据。

## 1. 流场、流半径和单位

### 1.1 四维 Wilson flow

连续 Euclidean flow field 满足

\[
\partial_{t_f}B_\mu(t_f,x)=D_\nu G_{\nu\mu}(t_f,x),
\qquad B_\mu(0,x)=A_\mu(x),
\]

\[
G_{\mu\nu}=\partial_\mu B_\nu-\partial_\nu B_\mu+[B_\mu,B_\nu],
\qquad D_\mu=\partial_\mu+[B_\mu,\,\cdot\,].
\]

当前 gluon OPE 从 thin link 开始进行四维 Wilson flow。格点实现使用三阶 Runge–Kutta 更新，流步长为 \(\epsilon=0.01\)。代码中的无量纲流时间记为

\[
\widehat\tau=\frac{t_f}{a^2},
\qquad
r_f=\sqrt{8t_f}=a\sqrt{8\widehat\tau}.
\]

同一个物理流半径在不同格距上对应不同的 \(\widehat\tau\)。因此不同 ensemble 的相同整数流时间不能直接视为同一个 flow point。四维 flow 在自由场极限中给出每个 flowed gauge field 的 \(e^{-t_f p^2}\) 阻尼，双端点 bilocal 的领先阻尼为 \(e^{-2t_f p^2}\)。

常用单位换算为

\[
\hbar c=0.1973269804\ \mathrm{GeV\,fm},
\qquad
 t_{f,\mathrm{GeV}^{-2}}
 =\frac{t_{f,\mathrm{fm}^2}}{(\hbar c)^2},
\]

\[
|z|_{\mathrm{GeV}^{-1}}
 =\frac{|z|_{\mathrm{fm}}}{\hbar c}.
\]

### 1.2 Gradient flow 为什么改善紫外行为

正流时间把场替换为有限分辨率 \(r_f=\sqrt{8t_f}\) 下的 smeared field。对于固定 \(t_f>0\)，高动量模受到指数抑制，flowed composite operator 在连续极限中不再具有普通裸复合算符的紫外发散结构。它仍然是带有 flow scale 的新重整化 scheme，不能直接当作 \(\overline{\mathrm{MS}}\) 算符。

固定物理 \(r_f>0\) 并取 \(a\to0\) 时，flow 本身不留下 \(1/a\) 线性发散。直 Wilson line 的线自能表现为有限流 scheme 中的

\[
m_{\mathrm{line},R}(t_f)\sim \frac{A_R}{r_f},
\]

它在 \(r_f\to0\) 时发散，但在固定物理 \(r_f\) 下是有限的。若固定无量纲 \(\widehat\tau\) 而令 \(a\to0\)，则 \(r_f\to0\)，这会重新进入短流时间发散区域。这里必须区分固定物理流半径和固定格点流时间。

### 1.3 Clover 场强和非局域 OPE

代码从 flowed link 构造四叶 Clover 场强，并作 color-traceless 投影

\[
F^{\mathrm{clov}}_{\mu\nu}
=-\frac{i}{8}\left(Q_{\mu\nu}-Q_{\mu\nu}^{\dagger}\right),
\qquad
F_{\mu\nu}\to F_{\mu\nu}-\frac13\operatorname{Tr}(F_{\mu\nu})\mathbf 1.
\]

沿 \(z\) 方向的伴随 Wilson line 记为 \(W_A\)。基本非局域 OPE 为

\[
M_{\mu\nu;\rho\sigma}(z,t_f)
=\sum_{\boldsymbol x}\operatorname{Tr}\left[
F_{\mu\nu}(x+z\hat z)W_A(x+z,x)
F_{\rho\sigma}(x)W_A(x,x+z)\right].
\]

两端场强、Wilson line 和 flow time 必须来自同一 flowed gauge field。实际生产时要保存正负位移的原始信号、复数投影和逐方向的统计信息。

## 2. 算符定义和符号约定

### 2.1 Unpolarized 算符

设

\[
U_{\mu\nu}(z)=F^a_{\mu\nu}(z\hat z)W_A^{ab}(z\hat z,0)F^b_{\mu\nu}(0),
\]

并定义

\[
T_U=U_{tx}+U_{ty},
\qquad
S_U=2U_{xy}.
\]

在 Minkowski 定义

\[
\mathcal M_U^M=\sum_{i=x,y}M^M_{0i;i0}+2M^M_{xy;yx}
\]

下，使用 \(F^M_{0i}=+iF^E_{ti}\)、\(F^M_{ij}=F^E_{ij}\) 和场强反对称性，得到 Euclidean 的目标组合

\[
\boxed{\mathcal O_U^E=T_U-S_U.}
\]

沿线方向为 \(z\) 时，\(F_{tx}\)、\(F_{ty}\) 和 \(F_{xy}\) 都没有 \(z\) 指标，因此两项的端点都属于 \(\perp\perp\) sector。

当前代码的注册公式保留了一个整体负号

\[
\texttt{TU\_minus\_SU}=-[U_{tx}+U_{ty}-2U_{xy}],
\qquad
\texttt{TU}=-[U_{tx}+U_{ty}].
\]

因此将代码矩阵元与连续公式或外部 OPE 参照比较时，必须使用同一整体符号。当前五系综联合两态分析保留正向位移的实部作为 production projection。可用的正负位移原始数据仍应保留，用于偶性和符号审计。

### 2.2 Helicity 算符

定义

\[
H_{\mu\nu}(z)=F_{\mu\nu}(z\hat z)W_A(z\hat z,0)\widetilde F_{\mu\nu}(0),
\]

\[
T_H=H_{tx}+H_{ty},
\qquad
S_H=2H_{xy}.
\]

四维 Euclidean dual tensor 和 Wick rotation 给出 helicity 的候选组合

\[
\boxed{\mathcal O_H^E=T_H-S_H.}
\]

helicity 的纵向自旋相关振幅通常使用

\[
\mathcal O_{H,\mathrm{odd}}(z)
=\mathcal O_H(+z)-\mathcal O_H(-z).
\]

代码中 helicity 的完整复数 `pol35` 必须先完成 vacuum subtraction、ratio、odd projection 和 bootstrap，再取 imaginary projection。不能在构造协方差前只保留 `pol35` 的虚部。上述 \(c_{\parallel\perp}c_{\perp\perp}\) endpoint factor 是由 dual tensor 的 sector exchange 得到的候选结果，尚未由独立完整的一圈 helicity partonic calculation 验证。当前最新五系综主结果只拟合 \(T_U\) 和 \(T_U-S_U\)，helicity 内容属于理论和诊断分支。

## 3. 非局域 matching 的理论结构

### 3.1 Auxiliary-field 表述

直 Wilson line 可以用一维 adjoint auxiliary field \(h_v\) 表示

\[
\mathcal L_{h_v}=\bar h_v(iv\cdot D)h_v,
\qquad
\langle h_v(x)\bar h_v(0)\rangle\propto W_A(x,0).
\]

非局域胶子算符因此可以写成两个 local heavy-to-gluon currents 的乘积。相对于 Wilson line 方向 \(v\)，场强分解为

\[
F_{\parallel\perp}^{\mu\nu}
=g_\parallel^{\mu\alpha}g_\perp^{\nu\beta}F_{\alpha\beta},
\qquad
F_{\perp\perp}^{\mu\nu}
=g_\perp^{\mu\alpha}g_\perp^{\nu\beta}F_{\alpha\beta}.
\]

局部 current 的小流时间展开写成

\[
J_i^{\mathrm{GF}}(t_f)
=c_i(t_f,\mu)J_i^{\overline{\mathrm{MS}}}(\mu)+O(t_f),
\qquad i\in\{\parallel\perp,\perp\perp\}.
\]

相同红外调节下，GF 和未流 partonic matrix element 的红外部分相同，差值给出短距离 conversion coefficient。辅助场自能给出 line-mass，场强 current 的 vertex 和 wave-function 图给出 endpoint coefficient。

### 3.2 Small-flow-time expansion

对非零分离，leading-power 结构可以写成

\[
\mathcal O_A^{\mathrm{GF}}(t_f,z)
=e^{-m_{\mathrm{PT}}(t_f)|z|}
\mathcal C_A(t_f,\mu)
\mathcal O_A^{\overline{\mathrm{MS}}}(z,\mu)
+O\left(t_f,\frac{t_f}{z^2},t_f\Lambda_{\mathrm{QCD}}^2\right).
\]

若非微扰 Wilson-line subtraction 使用

\[
M_A^{\mathrm{sub}}(z,r_f)
=e^{+A_A|z|/r_f}M_A^{\mathrm{bare}}(z,r_f),
\]

则剩余的有限线质量 scheme conversion 具有

\[
\mathcal O_A^{\overline{\mathrm{MS}}}
=e^{(m_{\mathrm{PT}}-m_{\mathrm{NP}})|z|}
\mathcal K_A(t_f,\mu)\mathcal O_A^{\mathrm{sub}}+cdots,
\qquad
\mathcal K_A=(\mathcal C_A^{-1})_{\mathrm{trunc}}.
\]

当前主分析已经施加了伴随线的非微扰长窗减除，并施加 NNLO endpoint factor。剩余 \(m_{\mathrm{PT}}-m_{\mathrm{NP}}\) 没有被自动判定为零，也没有在 NNLO endpoint matching 阶段重复施加完整的扰动论线指数。

适用窗口需要同时检查

\[
\frac{a^2}{t_f}\ll1,
\qquad
\frac{r_f}{|z|}\ll1,
\qquad
\sqrt{t_f}|P_z|\ll1,
\qquad
t_f\Lambda_{\mathrm{QCD}}^2\ll1.
\]

这些是尺度诊断条件，不是单个拟合质量门。较大 \(r_f\) 通常改善统计误差，却可能增大 \(r_f/|z|\) 和有限流修正。较小 \(r_f\) 减小有限距离修正，却可能增大 \(a^2/t_f\)。

## 4. 伴随 Wilson line 线性发散的抽取和减除

### 4.1 线自能来源

开放线的长距离行为写成

\[
\overline L_R(z,r_f)
=Z_{L,R}(r_f,a)
\exp\left[-A_R\frac{|z|}{r_f}\right]
\ell_R(z,a)
\left[1+\epsilon_{L,R}(z,r_f,a)\right].
\]

对两个流半径取比值时，流时间无关的 \(\ell_R\) 消去，截距吸收端点因子，长度斜率给出流半径依赖的线质量差。当前 paper-style 两阶段方案使用参考半径 \(r_{f,\mathrm{ref}}=0.20\) fm

\[
D_{R,i}(z)=
\ln\left|\frac{\overline L_R(z,r_{f,i})}
{\overline L_R(z,r_{f,\mathrm{ref}})}\right|
=B_{R,i}-\Delta m_{R,i}|z|,
\]

随后拟合

\[
\Delta m_{R,i}
=A_R\left(\frac1{r_{f,i}}-\frac1{r_{f,\mathrm{ref}}}\right).
\]

有限 \(z/r_f\) 修正和离散化效应会使局部斜率偏离严格线性，因此必须保留窗口扫描、局部斜率和第二阶段 \(\chi^2/\mathrm{dof}\) 作为质量诊断。

### 4.2 当前系数和使用方式

当前五系综 long-window 分支使用 linear_devergence.md §12.1 的伴随表示系数

| ensemble | \(a\) [fm] | \(A_A\) |
|---|---:|---:|
| C24P29 | 0.1050 | 0.810519(1291) |
| C48P14 | 0.1053 | 0.810501(655) |
| E32P29 | 0.0897 | 0.806839(588) |
| F32P30 | 0.0775 | 0.769996(925) |
| H48P32 | 0.0519 | 0.657496(712) |

该长窗为约 \(0.78<|z|\leq1.17\) fm，参考半径为 0.20 fm。五个第二阶段拟合均未通过严格质量门，因此这些系数当前应视为本项目的工作处方和系统学输入，不应解释成已经完成连续极限的高精度 universal coefficient。另有 paper 共同系数 \(A_A=0.746420(153)\)，可作为统一系数的对照分支。

减除的实际顺序为

\[
M_{\rm bare}(z_{\rm native},r_f)
\xrightarrow{\text{原生格点逐副本}}
M_{\rm sub}=e^{+A_A|z_{\rm native}|/r_f}M_{\rm bare}
\xrightarrow{\text{动量插值}}
P_z\text{ 对齐}
\xrightarrow{\text{物理距离插值}}
z=0,0.05,\ldots,1.15\ \mathrm{fm}.
\]

线指数必须在原生格点距离上施加。已经减除的输入不能再乘一次线质量因子。

## 5. 裸矩阵元的提取

### 5.1 当前数据规模

截至本版本，主裸拟合使用 C24P29、C48P14、E32P29、F32P30 和 H48P32 五个 ensemble，算符为 \(T_U\) 和 \(T_U-S_U\)。各流半径使用同一套 20 个公共物理点

\[
r_f=0.19652,\ldots,0.40000\ \mathrm{fm}.
\]

bootstrap 使用 2,000 个配对 replica。当前输入的组态数为

| ensemble | \(P_z=0\) | \(P_z>0\) |
|---|---:|---:|
| C24P29 | 876 | 879 |
| C48P14 | 347 | 347 |
| E32P29 | 1700 | 1700 |
| F32P30 | 748 | 748 |
| H48P32 | 651 | 651 |

C24P29、E32P29、F32P30 和 H48P32 的主动量为 \(n=3,4,5,6\)。C48P14 还包含 momsmear4 的 \(n=8,10\) 结果。

五系综联合两态产品、输入登记和拟合结果见 [joint C2+C3 two-state README](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_TU_TS_five_ensembles_joint_C2_two_state_20261220/README.md)。

### 5.2 C2 和 C3 的联合模型

以 \(t_\star\) 为 C2 窗口的首个时间点，采用

\[
C_2(t)=e^{-E_0(t-t_\star)}
\left[A_0+A_1e^{-\Delta E(t-t_\star)}\right],
\]

\[
C_3(T,u,z)=e^{-E_0(T-t_\star)}
\left[B_{00}(z)+B_{01}(z)\left(e^{-\Delta E u}+e^{-\Delta E(T-u)}\right)
+B_{11}(z)e^{-\Delta E T}\right],
\]

\[
M(z)=\frac{B_{00}(z)}{A_0}.
\]

同一 ensemble、动量、流半径、算符和 \(z\) 位置的 C2 和 C3 共享 \(E_0\) 与 \(\Delta E\)。每个联合拟合有七个参数。C2 和 C3 的交叉协方差块被保留，C2 的 \(E_0\) 与 \(\Delta E\) 为每个 bootstrap 副本重新优化。

拟合窗口如下

| 动量 | C2 时间 | C3 局域点 \(z=0\) | C3 非局域点 \(z>0\) |
|---|---|---|---|
| \(P_z=0\) | 0.50–1.45 fm | 1.0–1.5 fm，cut 3 | 0.7–1.2 fm，cut 2 |
| \(P_z>0\) | 0.40–1.10 fm | 0.6–1.1 fm，cut 3 | 0.5–1.0 fm，cut 2 |

拟合使用 Schaefer–Strimmer 协方差收缩，并保留相对本征值高于 \(10^{-8}\) 的模式。能量范围为 \(E_0=0.10\)–6.0 GeV，能隙范围为 \(\Delta E=0.10\)–3.0 GeV。矩阵元检查包括 \(Q>10^{-6}\)、\(\chi^2/\mathrm{dof}<1000\)、正自由度、Jacobian 局部满秩、数值收敛和有限 bootstrap 副本比例。能隙还需要 profile 两侧闭合和至少 90% 的局部通过率。

结果在 20,320 个中心点中有 16,742 个通过本轮矩阵元检查，其中 11,658 个达到 \(Q\geq0.01\)，9,926 个通过能隙识别检查。当前这些质量标志必须随矩阵元传递到线减除和连续外推阶段。

## 6. 连续极限 \(a\to0\)

### 6.1 主分析处方

在线减除和物理坐标对齐后，主连续极限分支使用 C24P29、F32P30 和 H48P32。对应格距为

\[
a=0.1050,\ 0.0775,\ 0.0519\ \mathrm{fm}.
\]

每个固定 \((P_z,z,r_f)\) 拟合

\[
\frac{M_{\mathrm{sub}}(a)}{a}
=H_{\mathrm{cont}}+c_a a^2.
\]

这里 \(M/a\) 的单位是 \(\mathrm{fm}^{-1}\)。使用 \(a^2\) 是当前 action 和流窗口下的 leading cutoff scaling 假设，不是由连续外推自动证明的。三个格距给出一个自由度，仍需窗口、删 ensemble 和替代标度的稳定性检查。

当前连续结果的共同物理动量为 \(P_z=0,1.500,2.000,2.452995\) GeV，后者在图例中可显示为 2.453 GeV。不同 ensemble 的原生动量先插值到共同目标，再在共同物理 \(z\)、\(r_f\) 和 \(P_z\) 处进行 \(a^2\) 拟合。有限 \(P_z\) 的连续极限仍是有限动量，不会自动变成 \(P_z=\infty\)。

C48P14 和 E32P29 在主连续分支中被排除有分析原因。C48P14 的 pion mass 与 C24P29 不同，E32P29 的原生动量离目标较远。它们仍保留在五系综裸拟合和线减除比较中，不能把排除理解为数据缺失。

### 6.2 可靠性条件

每个连续截距同时保存

- 原始三个 ensemble 的中心值和 bootstrap 贡献
- \(a^2\) 拟合的斜率、权重、自由度和 \(Q\)
- 上游裸拟合和线减除质量标志
- 动量插值支撑和物理距离插值权重
- 不同 \(z\)、\(r_f\) 和动量方向之间的相关性

在当前数据中，很多小 \(z\) 点没有同时通过连续拟合和上游质量门。它们不能因为有一个有限的截距就被当作可靠零流输入。可靠性应逐个 \(z\) 检查 \(a/r_f\)、\(r_f/|z|\)、\(\sqrt{t_f}|P_z|\) 和连续拟合稳定性。

## 7. GF endpoint matching

### 7.1 Unpolarized 的共同非局域因子

Wilson line 沿 \(z\) 时，\(T_U\) 和 \(S_U\) 的每个 endpoint 都属于 \(\perp\perp\) sector。因此在当前非局域 leading-power 近似下

\[
\mathcal C_g=c_{\perp\perp}^2,
\qquad
\mathcal K_g=(\mathcal C_g^{-1})_{\mathrm{trunc}}.
\]

写

\[
a_s=\frac{\alpha_s(\mu)}{4\pi},
\qquad
L_f=\ln(2\mu^2t_f)+\gamma_E,
\]

\[
c_{\perp\perp}=1+a_s b_1+a_s^2b_2,
\qquad b_1=C_A L_f.
\]

严格逐阶逆展开为

\[
\mathcal K_g^{\mathrm{NLO}}=1-2a_sb_1,
\]

\[
\mathcal K_g^{\mathrm{NNLO}}
=1-2a_sb_1+a_s^2(3b_1^2-2b_2).
\]

当前固定参数为 \(\mu=2\) GeV、\(n_f=3\)、\(\alpha_s=0.29812517844614284\)。完整的 \(b_2\)、helicity 因子、局域分母转换和不同算符的短程系数统一记录在 [matching_formulas.md](/public/home/donghx/.codex/Markdown/matching_formulas.md) §4，本文不复制另一份长公式。

当前 NNLO endpoint matching 只对 \(z>0\) 的非局域点施加。\(z=0\) 的局域算符包含自旋 2 和标量投影，其 GF 到 \(\overline{\mathrm{MS}}\) 转换需要局域混合矩阵，不能由 \(\mathcal K_g\) 直接外推。因此当前数据保留局域点，但在非局域 endpoint-matched 列中留空。

### 7.2 算符是否使用相同 matching

\(T_U\) 和 \(T_U-S_U\) 在非局域 endpoint matching 中使用相同的 \(\mathcal K_g\)，因为它们只由 \(F_{\perp\perp}\) 端点组成。这个结论只涉及 GF endpoint factor，不意味着两个算符的短程 \(Z_{\overline{\mathrm{MS}}}\) 或 light-cone kernel 相同。

\(T_U\) 的局域和短程 OPE 还包含 scalar sector。当前 light-cone 测试把 \(T_U-S_U\) 的 \(gg\) 核用于 \(T_U\)，并明确标为 proxy。它没有加入 \(g\Sigma\) 核，也没有完成纯 \(T_U\) 的 fraction-dependent kernel。

对于 helicity，endpoint-factorized 候选为

\[
\mathcal C_H=c_{\parallel\perp}c_{\perp\perp},
\qquad
\mathcal K_H^{\mathrm{NLO}}=1-a_sb_1,
\]

\[
\mathcal K_H^{\mathrm{NNLO}}
=1-a_sb_1+a_s^2(b_1^2-b_2-p_2).
\]

该式来自 dual tensor 对两个 sector 的交换推导。它仍需完整 helicity partonic matching 验证，不能与已直接验证的 unpolarized production factor 等同。

## 8. 零流时间外推

### 8.1 有限流模型

在固定物理 \(z\) 和 \(P_z\) 下，当前使用线性有限流模型

\[
H_{\mathrm{NNLO}}(t_f,z,P_z)
=H_0(z,P_z)+c_t(z,P_z)t_f,
\qquad t_f=\frac{r_f^2}{8}.
\]

主结果采用 \(r_f\) 窗口 0.25–0.30 fm、0.30–0.35 fm 和 0.35–0.40 fm 的比较。相关 GLS 和非关联 diagonal fit 都被保存。非关联 fit 只使用点误差，忽略 flow-radius 之间的相关性，所以它常有较大的 diagonal \(Q\)。这不能证明线性模型正确。原始 bootstrap 传播后的误差通常更大，也更能反映相关性。

当前零流比较中，完整协方差的短距离相关拟合通过率很低。应将窗口稳定性、删去一个 flow point、SVD cut 和相关/非关联差异作为 reliability table，而不能只选择最小误差或最大 \(Q\) 的窗口。\(z=0\) 不使用非局域 endpoint factor，应独立处理。

### 8.2 物理窗口

零流外推需要同时保留可控的 \(a^2/t_f\)、\(t_f/z^2\) 和 \(t_fP_z^2\) 修正。对最短 \(z\) 而言，较大的 \(r_f\) 会使 \(r_f/|z|\) 失控。若零流可靠窗口和短距 OPE 窗口没有交集，应报告窗口为空，并通过更细格距、补算更小物理流半径或受约束的联合模型改善输入。

## 9. 局域归一化和短程 \(Z_{\overline{\mathrm{MS}}}\)

### 9.1 不做局域归一化

绝对分布使用

\[
H_0(z,0)=D_A^{\overline{\mathrm{MS}}}
Z_{\overline{\mathrm{MS}},A}^{\mathrm{norm}}(z,\mu)
\exp\left(b+\frac{m_0|z|}{\hbar c}\right),
\]

或直接使用绝对短程参照 \(Z^{\mathrm{abs}}_{\overline{\mathrm{MS}},A}\)。当前 \(T_U-S_U\) 的 spin-2 参照为

\[
Z_{T-S}^{\mathrm{norm}}
=C_{g,T-S}^{(2)}
+C_{\Sigma,T-S}^{(2)}\frac{X_\Sigma}{X_g},
\]

\[
C_{g,T-S}^{(2)}=1+a_s(5L_z+16),
\qquad
C_{\Sigma,T-S}^{(2)}=a_s\frac{32-32L_z}{9},
\]

其中

\[
L_z=\ln\left(\frac{\mu^2z^2e^{2\gamma_E}}4\right).
\]

纯 \(T_U\) 的 spin-2 diagnostic 使用有限常数 20 和 singlet 系数 \((40-32L_z)/9\)。它还缺少 scalar OPE 的 \(Y_g,Y_m\) 输入，所以当前不能视为完整 \(T_U\) 短程参照。

### 9.2 局域归一化

局域归一化在同一算符、同一动量和同一 flow scheme 下逐 bootstrap 行除以 \(z=0\) 局域矩阵元。当前测试分支使用

\[
H_{\mathrm{norm}}(z,P_z)
=\frac{2H_{\mathrm{abs}}(z,P_z)}{H_{\mathrm{local}}(0,P_z)},
\qquad H_{\mathrm{norm}}(0,P_z)=2.
\]

因此局域归一化分支描述的是相对于局域胶子动量矩的 shape，最终目标可解释为 \(xg(x)/\langle x\rangle_g\)，前提是整体 Fourier 约定和局域矩转换一致。当前局域分母仍是 GF local anchor，尚未施加局域 GF 到 \(\overline{\mathrm{MS}}\) 的混合转换。

固定动量下，如果分子和目标都用同一个与 \(z\) 无关的分母，线性 light-cone convolution 只会整体缩放，匹配核本身不变。如果分母是 \(z\) 依赖的静止矩阵元，或者分子和分母属于不同 scheme，则必须使用相应 ratio 或 hybrid kernel。局域归一化会改变分布的幅度和物理解释，但不会自动把 GF local anchor 变成 \(\overline{\mathrm{MS}}\) 局域矩。

局域转换的一般形式、spin-2/scalar mixing 和 \(Z_{\mathrm{norm}}\) 的完整讨论见 [matching_formulas.md](/public/home/donghx/.codex/Markdown/matching_formulas.md) §§2–4。

## 10. 残余质量 \(m_0\) 和 RGR/LRR

### 10.1 残余质量拟合

\(m_0\) 用 \(P_z=0\) 的零流矩阵元与短程 \(Z_{\overline{\mathrm{MS}}}\) 的比值诊断。取

\[
\ln\frac{H_0(z,0)}{D_A Z_{\overline{\mathrm{MS}},A}^{\mathrm{norm}}(z,\mu)}
=b+\frac{m_0|z|}{\hbar c}.
\]

单参数拟合固定 \(b=0\)，使用 local anchor 固定整体幅度。双参数拟合同时拟合 \(b\) 和 \(m_0\)。对 moving matrix element 只施加残余质量因子

\[
H_{\mathrm{corr}}(z,P_z)
=e^{-m_0|z|/(\hbar c)}H_0(z,P_z).
\]

双参数的 \(b\) 用于 Pz0 的幅度校准诊断，不应自动乘到 \(P_z>0\) 的矩阵元上。\(m_0\) 是有限方案差和长线残余质量的有效参数，不是由 GF endpoint coefficient 单独决定的基本常数。

### 10.2 当前测试结果

最近的单参数、\(z=0.05\)–0.15 fm 结果如下。这里的 \(\chi^2/\mathrm{dof}\) 来自 operator-specific RGR/LRR 分支，局域转换和 \(T_U\) scalar OPE 尚未完成，因此这些结果是诊断值。

| baseline \(r_f\) [fm] | operator | NLO \(m_0\) [GeV] | RGR \(m_0\) [GeV] | RGR+LRR \(m_0\) [GeV] |
|---|---|---:|---:|---:|
| 0.25–0.30 | \(T_U-S_U\) | 0.1276(260) | −0.1405(260) | −0.0068(260) |
| 0.30–0.35 | \(T_U-S_U\) | 0.1214(159) | −0.1510(159) | 0.0055(159) |
| 0.35–0.40 | \(T_U-S_U\) | 0.1002(113) | −0.1675(113) | −0.0046(113) |
| 0.25–0.30 | \(T_U\) | 0.3210(501) | 0.0324(501) | 0.1704(501) |
| 0.30–0.35 | \(T_U\) | 0.2427(357) | −0.0431(357) | 0.0895(357) |
| 0.35–0.40 | \(T_U\) | 0.2294(293) | −0.0697(293) | 0.0756(293) |

\(T_U-S_U\) 的对应 \(\chi^2/\mathrm{dof}\) 约为 17.0、14.4、1.0，7.8、5.7、17.0。\(T_U\) 对应约为 12.9、2.5、1.1，22.6、2.1、20.8。窗口和 operator 变化明显，不能把这组值作为已经确定的 universal residual mass。

### 10.3 RGR 和 LRR 的作用位置

当前 RGR/LRR 公式用于构造短距离 \(Z_{\overline{\mathrm{MS}}}\) 参照和测试 \(m_0\) 稳定性。它不是 GF endpoint matching 的替代，也不是当前 light-cone convolution 的完整 resummed kernel。RGR 在短程参照中改变 \(Z(z)\)，因此会改变拟合出的 \(m_0\)。LRR 使用固定阶减项避免与已有一圈项重复。

当前 PDF 重构中的 RGR+LRR 曲线采用 projected coefficient ratio 乘到坐标输入，再使用固定阶 NLO \(gg\) kernel。这是 coefficient-moment reweighting test，不是 fraction-dependent RGR+LRR light-cone matching。

## 11. Fourier 和 light-cone matching

### 11.1 Ioffe time 和 Fourier

对正动量使用

\[
\lambda=\frac{z_{\mathrm{fm}}P_z}{\hbar c}.
\]

在当前绝对幅度分支，坐标矩阵元通过 standalone C2 能量转换为无量纲 Fourier 输入

\[
H(z,P_z)=
\frac{4\hbar c}{g_{\overline{\mathrm{MS}}}^2(2\,\mathrm{GeV})E(P_z)}
\frac{M(z,P_z)}{a},
\qquad
 g^2=4\pi\alpha_s.
\]

当前 \(\lambda\) 尾部使用

\[
\phi(\lambda)=\left(\frac{\lambda}{8}\right)^{-p}
\exp\left[-\frac{\lambda-8}{L}\right],
\qquad
p\in\{0.5,1,2\},\quad L\in\{4,8,16\},
\]

在 \(4\leq\lambda\leq\min(12,\lambda_{\max})\) 拟合九个形状，按固定 AIC 权重混合，并在 \(7\leq\lambda\leq8\) 平滑连接测量区和尾部。尾部是模型外推，必须在结果表中保留候选模型、权重和稳定性。

实偶通道的 Fourier 变换采用

\[
\widetilde F_g(x,P_z)
=\frac1\pi\int_0^\infty d\lambda\,
\cos(x\lambda)H(\lambda,P_z).
\]

复数或非偶通道则必须按实际 \(H(-\lambda)=H(\lambda)^*\) 约定同时处理实部和虚部，不能把虚部约定从夸克或 helicity 代码直接移植到 unpolarized 胶子通道。

### 11.2 Numerical inverse

当前 light-cone 诊断使用 matching_formulas.md 中的 direct-MS one-loop \(gg\) kernel，并采用数值逆矩阵

\[
\left(\mathbf 1+\kappa\mathbf B_{\mathrm{direct}}\right)F
=\widetilde F.
\]

代码用 LU factorization 求解，并检查 forward residual、严格一圈逆展开和矩阵条件数。线性化一圈逆

\[
F_{\mathrm{lin}}
=\left(\mathbf 1-\kappa\mathbf B_{\mathrm{direct}}\right)\widetilde F
\]

只作为交叉检查。当前 numerical inverse 的中心网格条件数约为 20–25，具体值随 \(P_z\) 和数值设置变化。数值逆不是一圈截断逆，二者在有限离散网格上可以有显著差异。

当前实现的近似为

- \(T_U-S_U\) 使用 documented \(gg\) kernel
- \(T_U\) 暂用 \(T_U-S_U\) 的 \(gg\) kernel 作为 proxy
- 没有加入 \(g\Sigma\) mixing
- 没有完整的 \(T_U\) scalar kernel
- local GF anchor 还没有局域 GF 到 \(\overline{\mathrm{MS}}\) 的混合转换
- RGR+LRR 不是 fraction-dependent light-cone kernel

这些近似必须跟随输出图和 CSV 保存，不能把图题简化成完整物理 gluon PDF。

### 11.3 动量外推

当前对 \(P_z=1.5,2.0,2.452995\) GeV 的 numerical-inverse 结果在每个 \(x\) 点拟合

\[
F(x,P_z)=F_\infty(x)+\frac{d(x)}{P_z^2}.
\]

三个动量给出一个自由度。拟合使用三个动量的完整 paired-bootstrap covariance，并保存最高两个动量与三点外推的差异。这个结果是有限动量 power-correction 外推，不能解释为由 \(a\to0\) 自动得到的无穷大动量极限。

LHAPDF 对照需记录 PDF set、member、\(Q=2\) GeV、\(q(x)\) 或 \(xq(x)\) 选择以及局域归一化方式。当前 CT18NLO 参考通过 LHAPDF 读取，成员的 gluon momentum fraction 用于局域 shape 对照时逐成员归一。CT18NLO 的原生 \(\alpha_s(2\,\mathrm{GeV})\) 约为 0.298209，而项目 matching 使用 0.298125，二者差异没有纳入误差。

## 12. 当前输出、质量限制和可复现路径

当前主要阶段的权威结果如下

| 阶段 | 主要目录 |
|---|---|
| 五系综联合 C2+C3 两态裸拟合 | `/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_TU_TS_five_ensembles_joint_C2_two_state_20261220/` |
| 伴随线减除 | `/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_joint_two_state_line_subtraction_comparison_20261220/` |
| 三系综 \(a^2\) 连续外推 | `/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_joint_two_state_long_window_continuum_three_ensembles_20261220/` |
| NNLO GF endpoint matching | `/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_joint_two_state_long_window_GF_matching_three_ensembles_20261220/` |
| 零流窗口和协方差比较 | 同目录下的 `zero_flow_extrapolation_wide_window_svd_test/` 与 `zero_flow_uncorrelated_comparison/` |
| m0、RGR、LRR 诊断 | 同目录下的 `m0_fit_baseline_rf_windows/` 与 `m0_operator_specific_RGR_LRR/` |
| Fourier、numerical inverse 和动量外推 | 同目录下的 `single_m0_lambda_fourier_lightcone_CT18NLO_20261221/` 及 `baseline_grouped_m0_lightcone_RGR_LRR_20261221/same_momentum_local_norm_m0_z005_015/numerical_inverse_CT18NLO_20261222/` |

当前结果的主要限制是

1. 伴随 Wilson line 长窗第二阶段质量不佳，\(A_A\) 的 ensemble 依赖、有限 \(z/r_f\) 修正和 Landau 收敛门槛系统学没有完全分离。
2. 三系综 \(a^2\) 拟合只有一个自由度，且小 \(z\) 点的上游质量门经常失败。
3. 零流外推对 flow-radius 相关性、SVD cut 和窗口非常敏感。非关联拟合的较高 \(Q\) 不能作为独立验证。
4. \(z=0\) 的 GF 局域混合没有完成，所以局域归一化结果是 GF local-anchor proxy。
5. \(T_U\) 的完整 scalar OPE 和 fraction-dependent light-cone kernel 缺失。现有 \(T_U\) matching 是 \(T_U-S_U\) 的 \(gg\) proxy。
6. RGR+LRR 只在短距参照或 coefficient-moment reweighting 测试中使用，当前没有完整 RGR+LRR light-cone convolution。
7. tail、\(m_0\)、endpoint perturbative truncation、Wilson-line 系数、连续外推和有限动量系统误差没有合并到最终 PDF 误差。

因此当前 light-cone 图应称为 exploratory numerical-inverse comparison。只有在局域混合、算符专用 kernel、singlet mixing、连续和零流窗口稳定性以及系统误差得到控制后，才能作为物理 gluon PDF 结果。

## 13. 参考文档

- [胶子 matching 公式、局域 mixing 和 ratio/hybrid 核](/public/home/donghx/.codex/Markdown/matching_formulas.md)
- [四维 gluon gradient-flow matching 理论笔记](/public/home/donghx/.codex/Markdown/gluon_gradient_flow_matching.md)
- [quark gradient-flow PDF 的共用分析规范](/public/home/donghx/.codex/Markdown/gradient_flow_quark_pdf.md)
- [Landau Wilson line 线性发散](/public/home/donghx/.codex/Markdown/linear_devergence.md)
- [arXiv:2611.41421v1](https://arxiv.org/abs/2611.41421)
- [arXiv:2312.05032](https://arxiv.org/abs/2312.05032)
- [arXiv:2510.26425v2](https://arxiv.org/abs/2510.26425v2)
- [hyp gluon PDF operator note](/public/home/donghx/Note/Gluon_PDF/hyp_gluon_pdf.pdf)
