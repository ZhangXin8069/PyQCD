# 胶子算符的短程 \(Z_{\overline{\mathrm{MS}}}\) 与 matching

本文记录 \(T_U\)、\(S_U\) 和 \(T_U-S_U\) 在 \(P_z=0\) 的短程展开、局域归一化及剩余质量修正。GF 端点转换适用于非零分离，短程 OPE 展开的是转换后的空间算符。光锥匹配部分采用项目 PDF 中 \(\mathrm{unpolar}_c\) 的一圈约定。 [matching_formulas.pdf](matching_formulas.pdf) · [GF matching 核查](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_T_TS_zero_flow_m0_20261213/gf_matching_audit/GF_matching_audit.md)

## 1. 算符与单位

取直 Wilson line 沿 \(z\) 轴。令 \(F^a_{\mu\nu}\) 为标准 QCD 场强，\(W_A\) 为伴随表示输运，定义

$$
\begin{aligned}
U_{\mu\nu}(z)&=F^a_{\mu\nu}(z\hat z)W_A^{ab}(z\hat z,0)F^b_{\mu\nu}(0),\\
T_U(z)&=U_{tx}(z)+U_{ty}(z),&
S_U(z)&=2U_{xy}(z),&
\mathcal O_{T-S}(z)&=T_U(z)-S_U(z).
\end{aligned}
$$

\(S_U\) 中的 2 来自横向有序指标对 \((x,y)\) 和 \((y,x)\)。PDF 的 Minkowski 组合 \(\mathrm{unpolar}_c\) 经 Wick 转动对应 Euclidean 的 \(T_U-S_U\)。线沿 \(z\) 时，\(t,x,y\) 都属于 Wilson line 的垂直子空间。对沿其他空间方向的线，按相同规则旋转指标。 [格点算符与 Wick 约定](/public/home/donghx/Note/Gluon_PDF/hyp_gluon_pdf.pdf) · [张量分解与 \(T-S\) 投影，式 (2.3)、(2.8)](https://arxiv.org/abs/2111.06797)

除显式写作 \(z_{\rm fm},r_{f,\rm fm}\) 的量外，以下用自然单位。

$$
\hbar c=0.1973269804\ \mathrm{GeV\,fm},\qquad
|z|=\frac{|z_{\rm fm}|}{\hbar c},\qquad
t_f=\frac{r_f^2}{8},\qquad
a_s=\frac{\alpha_s(\mu)}{4\pi}.
$$

$$
L_z=\ln\!\left(\frac{\mu^2 z^2e^{2\gamma_E}}{4}\right),
\qquad
L_f=\ln(2\mu^2t_f)+\gamma_E .
$$

\(L_z\) 控制空间算符的短距 OPE，\(L_f\) 控制 GF 端点转换。两者分别取各自的微扰阶数。

格点 clover 的树级约定为 \(F_{\rm clov}=a^2gF+O(a^4)\)，基本表示颜色迹给出 \(\operatorname{Tr}(T^aWT^bW^\dagger)=(W_A)^{ab}/2\)（按端点取向）。若输入为单向位移，颜色迹因子为 \(1/2\)。若输入为实偶和 \(O(+z)+O(-z)\)，偶和的 2 与它相消。在通常有 \(1/(2E)\) 的前向 \(C_3/C_2\) 约定下，空间求和后的裸比值整体带一阶格距因子 \(a\)。本轮绝对矩阵元按 \(M/a\) 作连续外推。比较绝对 OPE 与数据时，双方需对齐颜色、耦合、位移、\(2E\) 和整体符号约定。 [偶投影及绝对幅度约定](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/matching/NO_Z0_NORMALIZATION.md) · [四系综绝对矩阵元设置](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_TU_Pz0_four_ensembles_without_local_norm_20261217/README.md)

## 2. \(P_z=0\) 的局域投影与一圈短程 OPE

设所有局域矩阵元已作真空扣除，取同一静止非极化核子态及同一 \(\overline{\mathrm{MS}}\) 尺度。\(X_g,X_\Sigma\) 是局域胶子和夸克 singlet 自旋 2 算符的 \(tt\) 矩阵元，夸克算符采用与胶子相同的能动张量归一化。标量矩阵元定义为

$$
X_g=\left\langle F^a_{t\rho}F^a_{t\rho}
       -\tfrac14 F^a_{\rho\sigma}F^a_{\rho\sigma}\right\rangle_\mu,\qquad
Y_g=\left\langle F^a_{\rho\sigma}F^a_{\rho\sigma}\right\rangle_\mu,\qquad
Y_m=\left\langle\sum_f m_f\bar q_f q_f\right\rangle_\mu .
$$

以 \(\mathcal E=\sum_{i=x,y,z}F^a_{ti}F^a_{ti}\) 和 \(\mathcal B=\sum_{i<j}F^a_{ij}F^a_{ij}\) 表示局域场强组合。空间旋转对称性给出 \(\langle T_U(0)\rangle=2\langle\mathcal E\rangle/3\) 和 \(\langle S_U(0)\rangle=2\langle\mathcal B\rangle/3\)。由 \(Y_g=2\langle\mathcal E+\mathcal B\rangle\) 及 \(X_g=\langle\mathcal E-\mathcal B\rangle/2\)，得到

$$
\begin{aligned}
D_T&=\tfrac23 X_g+\tfrac16 Y_g,\\
D_S&=-\tfrac23 X_g+\tfrac16 Y_g,\\
D_{T-S}&=\tfrac43 X_g,\qquad D_{T+S}=\tfrac13Y_g .
\end{aligned}
$$

这些是连续理论中静止态的局域矩阵元关系。流化或格点数据中的对应投影可用于提取局域自旋 2 和标量分量，其有限流时间转换见第 4 节。对色迹算符使用同一整体因子换算所有 \(D_A\)。 [静止态局域投影](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_T_TS_zero_flow_m0_20261213/gf_matching_audit/GF_matching_audit.md)

对固定的非零短距离，保留维数 4 的算符。记 \(h_A^{\rm OPE}\) 为已投影的绝对 \(\overline{\mathrm{MS}}\) 短距参照，则有

$$
\begin{aligned}
h_T^{\rm OPE}(z,\mu)
 &=\tfrac23\!\left[C_{g,T}^{(2)}X_g+C_{\Sigma,T}^{(2)}X_\Sigma\right]
    +\tfrac16 C_g^{(0)}Y_g+2C_m^{(0)}Y_m,\\
h_S^{\rm OPE}(z,\mu)
 &=-\tfrac23\!\left[C_{g,S}^{(2)}X_g+C_{\Sigma,S}^{(2)}X_\Sigma\right]
    +\tfrac16 C_g^{(0)}Y_g+2C_m^{(0)}Y_m,\\
h_{T-S}^{\rm OPE}(z,\mu)
 &=\tfrac43\!\left[C_{g,T-S}^{(2)}X_g+C_{\Sigma,T-S}^{(2)}X_\Sigma\right].
\end{aligned}
$$

右侧省略 \(O(a_s^2)\) 和高维算符的贡献。偶投影的首批高维修正按 \(z^2\) 计，包括迹项和靶质量效应。真空扣除去掉单位算符的贡献，核子中的 \(Y_g,Y_m\) 仍进入 \(T_U\) 和 \(S_U\) 的短距展开。

### 自旋 2 系数

将 Balitsky、Morris、Radyushkin 附录 A、B 的任意指标一圈结果投到 \(ti;ti\) 与 \(xy;xy\)。在 \(d=4-2\epsilon\) 维，单指标对的树级自旋 2 投影为 \((X_{\mu\mu}+X_{\nu\nu})/(d-2)\)。先作极点减除，再取 \(d=4\)。胶子盒图中含 \(F_{z\rho}\) 的有限项给出相对于 \(T-S\) 的修正

$$
\Delta C_g^{(2)}
=-a_s\,\frac{8C_A}{3}\,
  \frac{X_{zz}}{X_{\mu\mu}+X_{\nu\nu}}.
$$

夸克投影的对应有限项为 \(-a_s(4C_F/3)\,X_{zz}/(X_{\mu\mu}+X_{\nu\nu})\)，这里 \(X\) 取对应扇区的自旋 2 矩阵元。静止态有 \(X_{xx}=X_{yy}=X_{zz}=-X_{tt}/3\)，所以两个投影的比值分别为 \(-1/2\) 和 \(+1/2\)。它们给绝对 \(T_U\)、\(S_U\) 相同的沿线有限项，作差时相消。 [任意指标胶子盒图与夸克混合图，式 (A.1)、(B.1)](https://arxiv.org/abs/2111.06797)

取 \(C_A=3\)、\(C_F=4/3\)。沿用以上投影与项目 PDF 的短距约定，得到

| 投影 \(A\) | \(C_{g,A}^{(2)}(z,\mu)\) | \(C_{\Sigma,A}^{(2)}(z,\mu)\) |
|---|---|---|
| \(T_U\) | \(1+a_s(5L_z+20)\) | \(a_s(40-32L_z)/9\) |
| \(S_U\) | \(1+a_s(5L_z+12)\) | \(a_s(24-32L_z)/9\) |
| \(T_U-S_U\) | \(1+a_s(5L_z+16)\) | \(a_s(32-32L_z)/9\) |

上下两种自旋 2 局域投影的树级权重相反，因此 \(C_{j,T-S}^{(2)}=(C_{j,T}^{(2)}+C_{j,S}^{(2)})/2\)。\(T-S\) 的胶子项复现 PDF 最后一行。夸克 singlet 项取自本次投影和项目的 \(T-S\) RGR/LRR notebook，使用 PDF 的胶子对角近似时只保留 \(C_{g,T-S}^{(2)}\)。论文 arXiv:2510.26425v2 式 (7) 在 \(a_s C_A\) 口径下给出有限常数 \(3\)，本页 PDF 的相应常数为 \(16/3\)。旧拟合如引用式 (7)，应按其原始参照解读。 [项目 PDF](matching_formulas.pdf) · [旧论文式 (7)](https://arxiv.org/abs/2510.26425v2) · [RGR/LRR notebook](RGR_LRR_unpolarized_titi_minus_ijij.nb)

### 标量系数

Braun、Chetyrkin、Kniehl 的直线胶子算符 OPE 以 \(g^2F W_A F\) 定义。在其 \(\perp\perp\) 投影中，每个场强指标对的标量部分为 \(g^2 C_1^{\perp\perp}Y_g/12+C_2^{\perp\perp}Y_m\)。将同一尺度的整体 \(g^2\) 提出，并用 \(L_z=2\,\mathrm{zLn}\) 换算文献附表的对数后，

$$
C_g^{(0)}=1+a_s C_A\left(\frac92-2L_z\right),
\qquad
C_m^{(0)}=a_s C_F\left(L_z-\frac23\right).
$$

两种算符各计两个垂直指标对，从而给出上式中 \(Y_g/6\) 和 \(2Y_m\) 的系数。标量胶子项在 SU(3) 中含 \(-6L_z\)，自旋 2 胶子项含 \(+5L_z\)。两者的相对权重改变短距曲线的形状。一个自由的整体截距无法确定这些权重。 [标量 OPE 式 (2.5)、(4.4) 与附表 zCF.mres](https://arxiv.org/abs/2103.09478)

## 3. 局域归一化、绝对参照与 \(m_0\)

设 \(P_z=0\)，用同一算符 \(A\) 的 \(\overline{\mathrm{MS}}\) 局域矩阵元 \(D_A\) 定义归一化。

$$
Z_{\overline{\mathrm{MS}},A}^{\rm abs}(z,\mu)=h_A^{\rm OPE}(z,\mu),
\qquad
Z_{\overline{\mathrm{MS}},A}^{\rm norm}(z,\mu)=\frac{h_A^{\rm OPE}(z,\mu)}{D_A(\mu)}.
$$

绝对参照采用与矩阵元相同的单位。比值参照为无量纲，条件为 \(D_A\ne0\)。对 \(T_U-S_U\) 有

$$
Z_{\overline{\mathrm{MS}},T-S}^{\rm norm}
=C_{g,T-S}^{(2)}+C_{\Sigma,T-S}^{(2)}\frac{X_\Sigma}{X_g},
\qquad
Z_{\overline{\mathrm{MS}},T-S}^{\rm abs}
=D_{T-S}\,Z_{\overline{\mathrm{MS}},T-S}^{\rm norm}.
$$

在同一 PDF 矩和自旋 2 归一化下，\(X_\Sigma/X_g=\langle x\rangle_\Sigma/\langle x\rangle_g\)。取 \(\mu=2\,\mathrm{GeV}\)、\(\alpha_s=0.296\)，PDF 的 \(gg\) 对角项在 \(z_{\rm fm}=0.15\,\mathrm{fm}\) 为 \(1.44825\)，加 notebook 的 singlet 输入后为 \(1.49155\)。纯 \(T_U\) 的参照按第 2 节乘入各个局域矩阵元。流化的未匹配 \(T_U(0,t_f)\) 截距只提供一个局域组合。局域 \(z=0\) 点由局域算符定义，非局域公式中的 \(L_z\) 用在正距离。 [项目 PDF](matching_formulas.pdf) · [局域输入和 \(m_0\) 的历史对照](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_TU_Pz0_absolute_m0_correction_comparison_20261217/provenance.json)

质量拟合采用本轮符号 \(H_0(z,0)=e^{b+m_0|z|} Z_{\overline{\mathrm{MS}},A}(z,\mu)\)。\(Z\) 按输入矩阵元的归一化选为 \({\rm abs}\) 或 \({\rm norm}\)。两种修正写成

$$
H_{\rm mass}(z,P_z)=e^{-m_0|z|}H_0(z,P_z),\qquad
H_{\rm mass+amp}(z,0)=e^{-b}H_{\rm mass}(z,0).
$$

给定同方案的绝对参考幅度 \(N_{\rm ref}\) 和无量纲参照形状 \(Z^{\rm norm}\)，也可写成 \(H_0=N\,Z^{\rm norm}e^{m_0|z|}\)，其中 \(N=N_{\rm ref}e^b\)。单参为固定 \(b=0\)，双参允许 \(N\) 或 \(b\) 浮动。绝对矩阵元乘 \(e^{-b}=N_{\rm ref}/N\) 会将整体幅度校准至 \(N_{\rm ref}\)。保留绝对幅度的剩余线质量修正使用 \(H_{\rm mass}\)。对 \(P_z>0\)，项目质量修正采用 \(P_z=0\) 拟合出的 \(m_0\) 乘相同的质量指数。

相关矩阵元空间拟合中，给定试探质量 \(m\)，令 \(v_i=Z^{\rm norm}(z_i)e^{m|z_i|}\)。用协方差 \(V\) 求幅度，再最小化剩余的单变量 \(\chi^2(m)\)。

$$
\widehat N(m)=\frac{v^{\mathsf T}V^+H_0}{v^{\mathsf T}V^+v},
\qquad
\chi^2(m)=
(H_0-\widehat N v)^{\mathsf T}V^+(H_0-\widehat N v).
$$

\(V^+\) 为保留模式上的逆协方差。\(|z|\) 若用 fm，指数为 \(m_0|z_{\rm fm}|/(\hbar c)\)，配对副本用各自的 \(m_0,b\) 修正。前一轮单参比较用未作局域 \(\overline{\mathrm{MS}}\) 匹配的 \(5.93\pm2.26\,\mathrm{fm}^{-1}\) 作为试验幅度。 [绝对 \(T_U\) 的相关拟合脚本](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_TU_Pz0_absolute_m0_matching_formulas_20261217/refit.py) · [单参与双参对照](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_TU_Pz0_absolute_m0_correction_comparison_20261217/m0_fit_comparison.csv)

## 4. Gradient flow 到空间 \(\overline{\mathrm{MS}}\)

### 非局域端点转换

固定 \(z\ne0\)，在 \(r_f\ll |z|\) 的领先小流时间展开中，取 \(m_{\rm PT}=-\delta m_A\)。正向关系与已经减过线质量的矩阵元为

$$
\begin{aligned}
h_A^{\rm GF}(z,P_z,t_f)
   &=e^{-m_{\rm PT}(t_f)|z|}\,\mathcal C_A(t_f,\mu)\,
      h_A^{\overline{\mathrm{MS}}}(z,P_z,\mu)+O(t_f),\\
h_A^{\rm sub}&=e^{m_{\rm NP}(t_f)|z|}h_A^{\rm GF},\\
h_A^{\overline{\mathrm{MS}}}
   &=e^{(m_{\rm PT}-m_{\rm NP})|z|}\,\mathcal K_A(t_f,\mu)
      h_A^{\rm sub}+O(t_f),\qquad \mathcal K_A=(\mathcal C_A^{-1})_{\rm trunc}.
\end{aligned}
$$

当前绝对结果在原生距离上乘 \(e^{A_A|z_{\rm fm}|/r_{f,\rm fm}}\)，其中 \(A_A=0.748994386\)。此处 \(A_A\) 是伴随线减除的数值系数，\(C_A=3\) 是色因子。有限线质量的方案差由第 3 节的 \(m_0\) 定标处理。 [Wilson line 系数来源](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/wilson_line_paper_four_ensembles_20261206/coefficients.csv) · [一圈端点](https://arxiv.org/abs/2312.05032) · [两圈端点，式 (33)–(35)、(43)–(44)](https://arxiv.org/abs/2610.40225v1)

对 \(T_U,S_U,T_U-S_U\)，\(\mathcal C_A=c_{\perp\perp}^2\)。helicity 的每个 \(F W_A\widetilde F\) 项带一端 \(\perp\perp\) 和一端 \(\parallel\perp\)，因此 \(\mathcal C_H=c_{\perp\perp}c_{\parallel\perp}\)。令 \(T_R=1/2\)，\(\mathrm{Cl}_2(\theta)=\operatorname{Im}\operatorname{Li}_2(e^{i\theta})\)。

$$
c_{\perp\perp}=1+a_s b_1+a_s^2 b_2,\qquad
c_{\parallel\perp}=1+a_s^2 p_2,\qquad b_1=C_A L_f .
$$

$$
\begin{aligned}
b_2={}&
 \left(\tfrac73 C_A^2-\tfrac23 C_AT_Rn_f\right)L_f^2
 +\left[C_A^2\left(\tfrac{34}{9}-\tfrac{2\pi^2}{3}\right)
               -\tfrac{26}{9}C_AT_Rn_f\right]L_f \\
 &+C_A^2\bigg[
 \tfrac{196}{27}+\pi-\tfrac{\pi^2}{6}-\tfrac{4\pi}{3}\mathrm{Cl}_2(\pi/3)
 +\left(72+\tfrac{2\pi^2}{3}\right)\ln2-\tfrac{10}{3}\ln^2 2\\
 &\hspace{24mm}-\tfrac{123}{2}\ln3+4\operatorname{Li}_2(1/4)
 \bigg]-\tfrac{C_AT_Rn_f}{27}(89+3\pi^2),\\
p_2={}&C_A^2\left[
 -\tfrac{2\pi^2}{3}L_f+\tfrac{2\pi^2}{3}\left(\ln2-\tfrac53\right)
 -\tfrac{4\pi}{3}\left(-2+\sqrt{3}+\mathrm{Cl}_2(\pi/3)\right)
 \right].
\end{aligned}
$$

$$
\begin{aligned}
\mathcal K_g^{\rm NLO}&=1-2a_s b_1,&
\mathcal K_g^{\rm NNLO}&=1-2a_s b_1+a_s^2(3b_1^2-2b_2),\\
\mathcal K_H^{\rm NLO}&=1-a_s b_1,&
\mathcal K_H^{\rm NNLO}&=1-a_s b_1+a_s^2(b_1^2-b_2-p_2).
\end{aligned}
$$

这是严格的逐阶逆展开。例如 \(n_f=3\) 时，\(\mathcal K_g^{\rm NNLO}=1-6a_s L_f+a_s^2(-9L_f^2+76.4352528131L_f+203.762730913)\)。helicity 的奇投影在 \(z=0\) 为零，局域归一化需按所选分母另行定义。 [逆展开与数值核查](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_T_TS_zero_flow_m0_20261213/gf_matching_audit/GF_matching_audit.md) · [两圈实现](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/selfratio_quark_gluon_nnlo_20261116/code/coefficients.py)

### 局域分母的转换

在小流时间展开中，局域自旋 2 与标量分别使用各自的混合关系。示意写成

$$
\begin{pmatrix}X_{g,f}\\ X_{\Sigma,f}\end{pmatrix}
=\boldsymbol\zeta^{(2)}(t_f,\mu)
 \begin{pmatrix}X_g\\ X_\Sigma\end{pmatrix}+O(t_f),
\qquad
Y_{g,f}
=\zeta_{gg}^{(0)}Y_g+
 \sum_f\zeta_{gf}^{(0)}Y_{m_f}+O(t_f).
$$

下标 \(f\) 在 \(X_{g,f},Y_{g,f}\) 中表示 flowed，\(Y_{m_f}=\langle m_f\bar q_fq_f\rangle_\mu\) 的 \(f\) 表示夸克味。算符基底中的 \(g\) 因子应统一到第 1 节的约定。令 \(\zeta_{\rm eff,A}=D_A^{\rm GF}/D_A^{\overline{\mathrm{MS}}}\)。静止态下，

$$
\zeta_{\rm eff,T}=\frac{4X_{g,f}+Y_{g,f}}{4X_g+Y_g},\qquad
\zeta_{\rm eff,S}=\frac{-4X_{g,f}+Y_{g,f}}{-4X_g+Y_g},\qquad
\zeta_{\rm eff,T-S}=\frac{X_{g,f}}{X_g}.
$$

定义 \(R_A^{\rm GF}=h_A^{\rm GF}/D_A^{\rm GF}\) 和 \(R_A^{\overline{\mathrm{MS}}}=h_A^{\overline{\mathrm{MS}}}/D_A^{\overline{\mathrm{MS}}}\)，则

$$
R_A^{\overline{\mathrm{MS}}}
=e^{m_{\rm PT}|z|}\,\mathcal K_g\,\zeta_{\rm eff,A}\,R_A^{\rm GF}+O(t_f).
$$

若已对 \(R_A^{\rm GF}\) 乘 \(e^{m_{\rm NP}|z|}\)，余下指数为 \(e^{(m_{\rm PT}-m_{\rm NP})|z|}\)。将 \(\zeta_{\rm eff,A}\) 写成 \(1+a_s j_{1,A}+a_s^2j_{2,A}\) 后，同阶有限转换为

$$
\begin{aligned}
\mathcal K_{{\rm norm},A}^{\rm NLO}
 &=1+a_s(j_{1,A}-2b_1),\\
\mathcal K_{{\rm norm},A}^{\rm NNLO}
 &=1+a_s(j_{1,A}-2b_1)
   +a_s^2\left[j_{2,A}+3b_1^2-2b_2-2b_1j_{1,A}\right].
\end{aligned}
$$

在不作局域归一化的分支，非局域转换直接使用 \(\mathcal K_g\)。近期局域归一化分支保留 flowed 分母，已计算的有限因子为分子的 \(\mathcal K_g\)。要获得完整的 \(\overline{\mathrm{MS}}\) 比值，需要局域混合输入。静止态可用 \(T_U-S_U\) 和 \(T_U+S_U\) 提供 flowed 的 \(X_{g,f}\) 与 \(Y_{g,f}\)，再对齐 \(a\)、\(t_f\) 和自旋 2、标量的局域转换。 [局域小流时间展开](https://arxiv.org/abs/1403.4772v5) · [两圈局域混合](https://arxiv.org/abs/1808.09837) · [当前四系综归一化分支](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_TU_Pz0_four_ensembles_NNLO_m0_20261217/README.md)

现有四系综流程在固定物理 \(z,P_z,t_f\) 下作 \(h(a)=h_{\rm cont}+c_a a^2\) 拟合，施加端点因子后作 \(h_{\rm matched}(t_f)=H_0+c_t t_f\) 外推。先在有限流时间除以 \(D_A^{\rm GF}(a,t_f)\) 会改变流依赖与协方差，因而两个分支的零流截距可以有不同的 \(z\) 形状。近期取 \(r_f>0.25\,\mathrm{fm}\) 的五档数据，最短距离上的 \(r_f/|z|\) 较大，有限流时间修正仍需随窗口核查。 [四系综绝对零流拟合表](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_TU_Pz0_four_ensembles_without_local_norm_20261217/zero_flow_fits.csv)

## 5. \(T_U-S_U\) 的 RGR 与 LRR 短程参照

以下沿用 notebook 的 singlet 基底 \((g,\Sigma)\)，在 \(\mu_i=c\,2e^{-\gamma_E}/|z|\) 做一圈匹配，再演化到 \(\mu\)。设 \(\mathbf w=(1,X_\Sigma/X_g)^{\mathsf T}\)、\(\mathbf c^{\rm NLO}=(C_{g,T-S}^{(2)},C_{\Sigma,T-S}^{(2)})\)。

$$
\begin{aligned}
J(\mu,\mu_i)&=\frac{2}{\beta_0}
 \ln\!\frac{\alpha_s(\mu_i)}{\alpha_s(\mu)},&
\beta_0&=11-\tfrac23 n_f,\\
\widetilde P_2&=\begin{pmatrix}-1&16/9\\ 1&-16/9\end{pmatrix}
 \quad (n_f=3),&
A_U&=\tfrac32\,\mathbf 1-\widetilde P_2,\\
Z_{T-S,{\rm norm}}^{\rm RGR}
 &=\mathbf c^{\rm NLO}(z,\mu_i)e^{A_U J}\mathbf w,\\
Z_{T-S,{\rm norm}}^{\rm RGR+LRR}
 &=\left[\mathbf c^{\rm NLO}(z,\mu_i)
   +\mu_i|z|\left(S_{\rm APV}(\alpha_i)-r_{A,0}\alpha_i\right)(1,0)\right]
     e^{A_U J}\mathbf w ,
\qquad \alpha_i=\alpha_s(\mu_i).
\end{aligned}
$$

$$
\begin{aligned}
S_{\rm APV}(\alpha)
 &=-\frac{2\pi N_A}{\beta_0}e^{-s}
   \operatorname{Re}\!\left[E_{1+b_R}(-s)+d_1 E_{b_R}(-s)\right],
 &s&=\frac{2\pi}{\beta_0\alpha},\\
N_A&=1.224,&
b_R&=\frac{32}{81},&
d_1&=-\frac{3397}{20736},\qquad r_{A,0}=N_A(1+d_1).
\end{aligned}
$$

\(E_\nu\) 是广义指数积分。减去 \(r_{A,0}\alpha_i\) 避免重复加入已有一圈项。绝对 \(T-S\) 形式再乘 \(D_{T-S}\)。纯 \(T_U\) 若使用 RGR，还要在同一算符基底中演化标量扇区。现有 RGR+LRR 曲线用于 \(T-S\) 的 \(m_0\) 短程定标，后续 light-cone 图的存档采用固定阶 NLO 核。 [Notebook 约定](RGR_LRR_unpolarized_titi_minus_ijij.nb) · [RGR/LRR 实现](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_TU_common_Pz_lambda_20261208/relative_T_TS_20261211/RGR_LRR_20261213/run.py) · [光锥匹配存档](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_T_TS_three_schemes_20261214/README.md)

## 6. 空间矩阵元到光锥分布

### Fourier 与卷积约定

取 \(P_z>0\) 和 \(\nu=zP_z\)。将空间矩阵元先换算为选定的无量纲 Ioffe-time 矩阵元 \(\mathcal H(\nu,P_z)\)，包括第 1 节的运动学和整体幅度因子。实偶通道的 Fourier 变换及 singlet 因子化写成

$$
\begin{aligned}
\widetilde F_g(x,P_z)
 &=\int_{-\infty}^{\infty}\frac{d\nu}{2\pi}
     e^{-ix\nu}\mathcal H(\nu,P_z)
 =\frac1\pi\int_0^\infty d\nu\,\cos(x\nu)\mathcal H(\nu,P_z),\\
\widetilde F_g^{\mathcal S}(x,P_z)
 &=\int_{-1}^{1}\frac{dy}{|y|}
 \left[C_{gg}^{\mathcal S}\left(\xi,\frac{\mu}{q}\right)F_g(y,\mu)
       +C_{g\Sigma}^{\mathcal S}\left(\xi,\frac{\mu}{q}\right)F_\Sigma(y,\mu)\right]
 +\delta_{\rm pow},\\
 \xi&=\frac{x}{y},\qquad p_z=yP_z,\qquad q=|p_z|.
\end{aligned}
$$

\(\mathcal S\) 表示所用空间重整化方案，\(F_g(x)=xg(x)\)、\(F_\Sigma(x)=x\sum_f(q_f(x)+\bar q_f(x))\) 对 \(x>0\) 定义，延拓到负轴时沿用该卷积的通道约定。 \(\delta_{\rm pow}\) 表示有限动量的迹项和高扭度。若在正半轴用 \(\int_0^1dx\,xg(x)\cos(x\nu)\) 定义光锥 Ioffe-time 分布，上式取 \(\mathcal H\) 为其两倍以恢复正 \(x\) 的 \(xg(x)\)。若输入按胶子局域动量矩归一化，则相应结果为 \(xg(x)/\langle x\rangle_g\)，前提是局域匹配和整体运动学归一化已对齐。绝对 \(xg(x)\) 的幅度来自同方案的局域矩阵元及运动学换算。 \(P_z=0\) 的点用于短距定标或作静止分母。 [Fourier 约定，arXiv:2510.26425v2 式 (16)](https://arxiv.org/abs/2510.26425v2) · [绝对幅度与正负轴约定](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/matching/NO_Z0_NORMALIZATION.md)

同动量的局域分母 \(D_A(P_z)\) 在固定 \(P_z\) 对 \(z\) 为常数，因此以同一常数缩放输入与目标时，对角匹配核保持相同。singlet 两个通道若分别按 \(D_i\) 归一，核按 \(C_{ij}\mapsto D_i^{-1}C_{ij}D_j\) 换算。用静止态的非局域分母 \(h^{\overline{\mathrm{MS}}}(z,0)\) 则引入随 \(z\) 变化的因子，需使用相应的 ratio 或 hybrid 核。

### \(T_U-S_U\) 的一圈 ratio 核

在领先扭度的 \(gg\) 对角近似中，微扰 ratio 定义为 \(\mathcal H_{\rm ratio}(z,P_z)=\mathcal H_{\rm direct}(z,P_z)/C_0(z,\mu)\)，其中 \(C_0=C_{g,T-S}^{(2)}\)。对应实测分母时，应对齐静止幅度和有限距离修正。记 \(\bar a=\alpha_s C_A/(2\pi)\)，\(w=1-u\)。PDF 的坐标空间一圈核为

$$
C^{gg}_{\rm ratio}(u,L_z)=\delta(1-u)
+\bar a\left[
   -\frac{2(u^2-u+1)^2}{1-u}L_z
   -\frac{4(1+\ln w)}{w}
   -\frac43u^3+2u^2-2u+\frac{16}{3}
 \right]_{+(1)},\qquad 0<u<1.
$$

plus 项作用于 \(\phi(u)-\phi(1)\)。对 \(\nu=0\) 的胶子 ITD，测试函数为常数，该一圈 plus 项积分为零。恢复绝对空间算符时，零 Ioffe-time 系数由乘回的 \(C_0(z,\mu)\) 给出。 [项目 PDF 的坐标核和短距参照](matching_formulas.pdf)

动量空间沿用 PDF 的三段式。为简化多项式，令 \(Q(\xi)=\xi^2-\xi+1\)，\(R(\xi)=12\xi^3-18\xi^2+28\xi-11\)，\(J(\xi)=-36\xi^4+72\xi^3-78\xi^2+32\xi-3\)。

$$
C_{\rm ratio}^{gg}\left(\xi,\frac{\mu}{q}\right)
=\delta(1-\xi)+\bar a \left[K\left(\xi,\frac{\mu}{q}\right)\right]_{+(1)},
$$

$$
K\left(\xi,\frac{\mu}{q}\right)=
\begin{cases}
\displaystyle
 \frac{2Q(\xi)^2}{\xi-1}\ln\frac{\xi-1}{\xi}
 +\frac{R(\xi)}{6(\xi-1)}, & \xi>1,\\[6pt]
\displaystyle
 \frac{2Q(\xi)^2}{1-\xi}\ln\frac{4q^2\xi(1-\xi)}{\mu^2}
 +\frac{J(\xi)}{6(1-\xi)}, & 0<\xi<1,\\[6pt]
\displaystyle
 \frac{2Q(\xi)^2}{1-\xi}\ln\frac{1-\xi}{-\xi}
 +\frac{R(\xi)}{6(1-\xi)}, & \xi<0 .
\end{cases}
$$

$$
\ln\frac{4q^2\xi(1-\xi)}{\mu^2}
  =\ln\frac{4x^2P_z^2}{\mu^2}+\ln\frac{1-\xi}{\xi},
\qquad
\int_{\mathbb R}d\xi\,[K]_{+(1)}\phi(\xi)
 =\int_{\mathbb R}d\xi\,K(\xi)\,[\phi(\xi)-\phi(1)] .
$$

后一式在固定 \(q\) 下定义分布，做卷积时对每个 \(y\) 使用该减法。在 \(0<\xi<1\)，PDF 的 \(K\) 比 arXiv:2510.26425v2 式 (14) 多 \(2(1-\xi)(1+\xi^2)\)，这里比较的是 plus 之前的函数。两段外区相同。第 2 节的短距常数和本节的 ratio 核均以项目 PDF 为准。 [项目 PDF](matching_formulas.pdf) · [历史卷积核，arXiv:2510.26425v2 式 (14)](https://arxiv.org/abs/2510.26425v2)

### 直接 \(\overline{\mathrm{MS}}\) 核与 hybrid 核

仍取 \(T_U-S_U\) 的 \(gg\) 项。令 \(k=1-\xi\)，\(s_y=qz_s\)，\(z_*=\min(|z|,z_s)\)。同一阶数下，直接空间矩阵元的系数为 \(C_0(z)=1+\bar a\,c_0(z)\)，其中

$$
c_0(z)=\tfrac56 L_z+\tfrac83 .
$$

相对 ratio，直接核要加上 \(c_0(|v|/q)\) 的 Fourier 变换，\(v\) 是与 \(k\) 共轭的无量纲变量。定义分布

$$
\langle \mathcal T_1,\phi\rangle
=\int_{\mathbb R}dk\,\frac{\phi(k)-\phi(0)\theta(1-|k|)}{|k|}.
$$

用 \(\int_{\mathbb R}dk\,[\cos(kv)-\theta(1-|k|)]/|k|=-2(\ln |v|+\gamma_E)\)，得到

$$
C_{\rm direct}^{gg}
=C_{\rm ratio}^{gg}+\bar a\left[
 -\tfrac56\,\mathcal T_1(k)
 +\left(\tfrac56\ln\frac{\mu^2}{4q^2}+\tfrac83\right)\delta(k)
 \right] .
$$

对 hybrid，短距段使用同 \(z\) 的静止分母，长距段冻结在 \(z_s\)。胶子对角近似下，微扰分母对应 \(C_0(z_*)\)。其有限差为

$$
c_0(z)-c_0(z_*)=\tfrac56\,\theta(|z|-z_s)\ln\frac{z^2}{z_s^2}.
$$

Fourier 变换给出

$$
\begin{aligned}
C_{\rm hybrid}^{gg}
 &= C_{\rm ratio}^{gg}+\bar a\,\tfrac56
   \left[-\frac{1}{|k|}+\frac{2\,\operatorname{Si}(ks_y)}{\pi k}\right]_{+(1)},\\
\operatorname{Si}(v)&=\int_0^vdt\,\frac{\sin t}{t}.
\end{aligned}
$$

plus 作用于方括号的合并分布。用质量修正后的实测静止矩阵元作分母时，定义 \(\mathcal H_{\rm hybrid}(z,P_z)=\mathcal H_{\rm mass}(z,P_z)/\mathcal H_{\rm mass}(z_*,0)\)，其中 \(\mathcal H_{\rm mass}\) 采用一致的局域和运动学约定。该比值中的质量指数为 \(\exp[-m_0(|z|-z_*)]\)。以 \(z_s\) 作连接点保证两段连续。 [hybrid 附加项，arXiv:2510.26425v2 式 (15)](https://arxiv.org/abs/2510.26425v2)

定义 \(\mathbf C^{\mathcal S}=\mathbf 1+\bar a\,\mathbf K^{\mathcal S}\) 时，严格一圈逆匹配是 \(\mathbf F=(\mathbf 1-\bar a\,\mathbf K^{\mathcal S})\otimes\widetilde{\mathbf F}^{\mathcal S}+O(\bar a^2)\)，其中 \(\mathbf 1_{ij}=\delta_{ij}\delta(1-\xi)\)。这里给出的显式动量空间核只覆盖 \(T_U-S_U\) 的 \(gg\) 项。纯 \(T_U\) 的专用光锥核需要对整个一圈分数依赖作 \(ti;ti\) 投影，单个短距矩 \(C_{g,T}^{(2)}\) 只提供它的一个矩约束。历史图表采用 arXiv v2 的 \(gg\) 核，记录的 \(T_U\) 和 RGR+LRR 曲线属于该固定阶核下的测试。 [历史实现与卷积核查](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/gluon_gf_T_TS_three_schemes_20261214/README.md)
