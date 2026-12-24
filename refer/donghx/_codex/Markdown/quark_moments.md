# 核子同位旋矢量 quark PDF moments 的计算推导

本文记录 C24P29、E32P29 和 F32P30 上的前向局域算符计算。目标是质子的三个 $u-d$ 一阶 $x$ 矩，分别对应 unpolarized、helicity 和 transversity。采用 $M_n=\int dx\,x^{n-1}f(x)$ 的编号时，它们也称第二 Mellin 矩。

## 1. 从 PDF 的 $x$ 矩到局域算符

令 $f_1^q(x)$、$g_1^q(x)$、$h_1^q(x)$ 分别为夸克的非极化、螺旋度和横向自旋 PDF，反夸克分布用味标签 $\bar q$ 表示。三种矩定义为

$$
\begin{aligned}
 \langle x\rangle_V^{u-d}(\mu)
 &= \int_0^1 dx\,x\bigl[(f_1^u+f_1^{\bar u})-(f_1^d+f_1^{\bar d})\bigr],\\
 \langle x\rangle_A^{u-d}(\mu)
 &= \int_0^1 dx\,x\bigl[(g_1^u-g_1^{\bar u})-(g_1^d-g_1^{\bar d})\bigr],\\
 \langle x\rangle_T^{u-d}(\mu)
 &= \int_0^1 dx\,x\bigl[(h_1^u+h_1^{\bar u})-(h_1^d+h_1^{\bar d})\bigr].
\end{aligned}
$$

所有被积函数采用同一重整化方案与尺度 $\mu$。对 $0<x<1$，负 $x$ 延拓满足 $f_1^q(-x)=-f_1^{\bar q}(x)$、$g_1^q(-x)=g_1^{\bar q}(x)$ 和 $h_1^q(-x)=-h_1^{\bar q}(x)$。按 $\int_{-1}^1 dx\,x f(x)$ 积分即得上面的反夸克符号。非极化矩等于前向广义形状因子 $A_{20}^{u-d}(0)$。 [Mondal 等，`III、式 (1)–(4)](https://arxiv.org/abs/2011.12787v1)

在光锥双局域算符中，$x$ 的幂对应对分离长度求导。设 $n$ 为光锥方向，用直 Wilson line 将两个端点运输到中点，则在局域极限

$$
\begin{aligned}
 \mathcal{O}_\Gamma(\lambda)
 &= \bar Q\!\left(-\frac{\lambda n}{2}\right)\Gamma
 W\!\left(-\frac{\lambda n}{2},\frac{\lambda n}{2}\right)
 \tau^3 Q\!\left(\frac{\lambda n}{2}\right),\\
 \left.\frac{d\mathcal{O}_\Gamma}{d\lambda}\right|_{\lambda=0}
 &= \bar Q(0)\Gamma\tau^3 (n\cdot\overset{\leftrightarrow}{D})Q(0),\\
 \overset{\leftrightarrow}{D}_\mu
 &= \frac12(\overrightarrow{D}_\mu-\overleftarrow{D}_\mu),
 \qquad Q=(u,d)^T,\qquad \tau^3=\operatorname{diag}(1,-1).
\end{aligned}
$$

在格点上直接计算对应的 Euclidean 一导数算符。向量和轴向量算符采用指标对称去迹，张量算符采用相应的混合对称分量。$\lambda=0$ 的双局域值给出无导数流，一阶 $x$ 矩来自上式的一阶导数。 [Djukanovic 等，`II.A](https://arxiv.org/abs/2402.03024v1)

## 2. Euclidean 算符和静止系归一化

取 $\{\gamma_\mu,\gamma_\nu\}=2\delta_{\mu\nu}$、$\gamma_5=\gamma_1\gamma_2\gamma_3\gamma_4$ 和 $\sigma_{\mu\nu}=[\gamma_\mu,\gamma_\nu]/2$。$\mu=4$ 是 Euclidean 时间方向。为简明，本节令 $D_\mu=\overset{\leftrightarrow}{D}_\mu$。代码采用

$$
\begin{aligned}
 O_V &= \bar Q\,\tau^3
 \left(\gamma_4D_4-\frac13\sum_{j=1}^3\gamma_jD_j\right)Q,\\
 O_{A,i} &= \frac12\bar Q\,\tau^3
 \left(\gamma_i\gamma_5D_4+\gamma_4\gamma_5D_i\right)Q,\\
 O_{T,i} &= \frac12\bar Q\,\tau^3
 \left(\sigma_{jk}D_4+\sigma_{j4}D_k\right)Q,\qquad
 (i,j,k)=(1,2,3),(2,3,1),(3,1,2).
\end{aligned}
$$

$O_V$ 是四维对称去迹张量 $44$ 分量的 $4/3$ 倍。轴向分量 $i4$ 已无迹。张量式在 $k,4$ 上对称，$\sigma$ 在其两个指标上反对称，三个指标互异。例如 $i=3$ 时取 $(\sigma_{12}D_4+\sigma_{14}D_2)/2$。三类算符都含 $D_4$，因此在核子静止系有非零基态运动学因子。轴向和张量的 $i$ 表示核子自旋方向。 [NME 算符与归一化，式 (4)–(10)](https://arxiv.org/abs/2011.12787v1) · [实现](/public/group/lqcd/donghx/Quark_moments/moments.py:21)

两点函数和向量三点使用正宇称投影 $P_+$，轴向与张量三点使用自旋奇投影 $P_i$：

$$
 P_+=\frac{1+\gamma_4}{2},\qquad P_i=P_+\,i\gamma_5\gamma_i.
$$

$P_i$ 是文献采用的 $P_+(1+i\gamma_5\gamma_i)$ 的自旋奇部分。设 $G_{\mu X}$ 为 $O_X$ 中乘在 $D_\mu$ 前的 Dirac 矩阵，$P_X$ 为所用投影。前向基态的导数运动学因子是 $ip_\mu$。在静止系 $p_4=iM_N$、$p_j=0$。用自旋和 $2M_NP_+$ 做迹，同一源汇的重叠因子在三点与两点的比值中约去。代码插入 $aO_X$，故有

$$
 \frac{\kappa_X}{aM_N}=
 -\frac{\operatorname{tr}(P_XP_+G_{4X}P_+)}
        {\operatorname{tr}(P_+)},
 \qquad R_X^{00}=\kappa_X\,\langle x\rangle_X^{\mathrm{bare}} .
$$

在当前 DeGrand–Rossi 约定中，

$$
 \kappa_V=-aM_N,\qquad
 \kappa_{A,i}=-\frac{i\,aM_N}{2},\qquad
 \kappa_{T,i}=-\frac{i\,aM_N}{2}.
$$

极化通道相对相位依赖 $\gamma_5$ 排序、$\sigma_{\mu\nu}$ 定义和自旋投影。程序保留复数，除以 $\kappa_X$ 后检查物理实部与正交虚部分量。空间导数在静止系的基态运动学因子中消去，三点收缩保留完整的算符组合。 [静止系投影，式 (8)–(10)、(14)–(16)](https://arxiv.org/abs/2011.12787v1)

## 3. 协变导数与 3D HYP 链

设 $y_\pm=y\pm a\hat\mu$、$U_+=U_\mu(y)$、$U_-=U_\mu(y_-)$。左右两种中心差分各含两个端点。每个中心差分给出因子 $1/2$，左右导数之差再带一个 $1/2$：

$$
\begin{aligned}
 a\,\bar Q(y)\Gamma\tau^3\overset{\leftrightarrow}{D}_\mu Q(y)
 =\frac14\bigl[&
 \bar Q(y)\Gamma\tau^3 U_+Q(y_+)
 -\bar Q(y)\Gamma\tau^3 U_-^\dagger Q(y_-)\\
 &-\bar Q(y_+)\Gamma\tau^3 U_+^\dagger Q(y)
 +\bar Q(y_-)\Gamma\tau^3 U_- Q(y)\bigr].
\end{aligned}
$$

在零动量转移 $\mathbf{q}=0$ 的空间求和中，可通过平移空间求和变量合并端点项。对基底向量 $V_m(\mathbf{y},t)$，空间导数顶角只需正向跳跃和其伴随：

$$
\begin{aligned}
 (H_j(t))_{mn}
 &=\sum_{\mathbf{y}}V_m^\dagger(\mathbf{y},t)
  U_j(\mathbf{y},t)V_n(\mathbf{y}+a\hat{e}_j,t),\\
 J_j(t,t;t)&=\frac12\left[H_j(t)-H_j(t)^\dagger\right].
\end{aligned}
$$

时间导数固定插入时刻 $t$，涉及相邻时间片。以下顶角公式的时间标签均用格点整数。正向时间顶角与四项的左、右端点为

$$
\begin{aligned}
 (H_4(t))_{mn}
 &=\epsilon_t\sum_{\mathbf{y}}V_m^\dagger(\mathbf{y},t)
      U_4(\mathbf{y},t)V_n(\mathbf{y},t+1),\\
 J_4(t,t+1;t)&=\tfrac14 H_4(t),&
 J_4(t,t-1;t)&=-\tfrac14 H_4(t-1)^\dagger,\\
 J_4(t+1,t;t)&=-\tfrac14 H_4(t)^\dagger,&
 J_4(t-1,t;t)&=\tfrac14 H_4(t-1).
\end{aligned}
$$

所有时间片按 $N_t$ 取模。显式跳跃跨时间边界时取 $\epsilon_{N_t-1}=-1$，其余取 $+1$，实现费米子时间反周期条件。代码还按既有源汇读入约定对跨界的重子相关函数施加整体符号。单位链场上的反周期平面波检验给出 $i\sin(ap_4)$，在边界两侧也成立。 [顶角与时间端点实现](/public/group/lqcd/donghx/Quark_moments/moments.py:73) · [链读入与边界](/public/group/lqcd/donghx/Quark_moments/run.py:103)

当前批次从 C24P29 的 `hpy_3D_5times` 和 E32P29、F32P30 的 `hyp_3D_5times` 读取插入链，文件名为 `msg02.rec04.ildg-binary-data`。三个系综的组态 10000 抽查显示，空间 $U_j$ 与薄链有差异，所查时间片的 $U_4$ 和薄链逐元素一致。这里的 Wilson link 是协变导数的一格点输运。旧 quasi-PDF 的长直 Wilson line 则由多条空间链接相乘。基底生成链、Dirac 求逆链和算符插入链各由自己的输入指定。 [三系综数据与链来源](blending.md) · [HYP 任务清单](/public/group/lqcd/donghx/Quark_moments/runs/quark-moments-C24-E32-F32-hyp3d5-20conf-20261202.fDC1E6/jobs/tasks.tsv)

## 4. 蒸馏传播子、Blending B 与 Wick 收缩

以基底矩阵 $V(t)$ 的列指标标记 LapH 模，行指标包括空间与颜色。令 $D_\ell$ 为轻夸克 Dirac 算符，则普通 perambulator 为

$$
 \mathcal{T}_\ell(t,t_s)=V(t)^\dagger D_\ell^{-1}(t,t_s)V(t_s),
 \qquad
 \mathcal{T}_\ell(t_b,t_a)=\gamma_5\mathcal{T}_\ell(t_a,t_b)^\dagger\gamma_5 .
$$

$V$ 在自旋空间作用为单位阵。取伴随时同时交换自旋和模式轴。利用 $\gamma_5$ 厄米关系从汇点源文件恢复电流左端到核子汇点的矩形传播块。两段活跃传播子都以确定性模式匹配质子源汇顶角，电流端按当前 Nev 档切片。

设模式 $m$ 属于抽样组 $r(m)$，该组原维数为 $d_r$、保留向量数为 $n_r$，记 $w_m=d_{r(m)}/n_{r(m)}$。Blending B 处方把顶角乘以时间对权重。下式对相同时间的判断按 $N_t$ 取模：

$$
\begin{aligned}
 \tilde{J}_{\mu,mn}(t_a,t_b;t)
 &= \Omega_{mn}(t_a,t_b)J_{\mu,mn}(t_a,t_b;t),\\
 \Omega_{mn}(t_a,t_b)
 &=
 \begin{cases}
  w_m w_n, & t_a\ne t_b,\\
  w_m w_n, & t_a=t_b,\ r(m)\ne r(n),\\
  d_r/n_r, & t_a=t_b,\ m=n,\ r=r(m),\\
  \dfrac{d_r(d_r-1)}{n_r(n_r-1)}, & t_a=t_b,\ m\ne n,\ r(m)=r(n)=r.
 \end{cases}
\end{aligned}
$$

空间导数用同时间片权重，时间导数四项用不同时间片的一阶权重乘积。每个顶角只加权一次。确定性低模档的权重为 1。高 Nev 档包含完整的存储基底，仍是有限维的随机估计。跨时间乘积依赖随机基底独立的假设。 [Blending B 处方](blending.md) · [权重实现](/public/group/lqcd/donghx/Quark_moments/run.py:78)

活跃夸克线和零动量质子顶角为

$$
\begin{aligned}
 \mathcal{L}_X(t)
 &=\sum_{\mu,t_a,t_b}\mathcal{T}_\ell(t_{\mathrm{snk}},t_a)
 \bigl[G_{\mu X}\otimes\tilde{J}_\mu(t_a,t_b;t)\bigr]
 \mathcal{T}_\ell(t_b,t_{\mathrm{src}}),\\
 B_{mnp}(t)
 &=\sum_{\mathbf{y}}\epsilon^{abc}
 V_m^a(\mathbf{y},t)V_n^b(\mathbf{y},t)V_p^c(\mathbf{y},t).
\end{aligned}
$$

$G_{\mu X}$ 作用于自旋，$\tilde{J}_\mu$ 作用于模式。汇点用 $B$，源点用共轭顶角。质子 $uud$ 的二点函数有两种 Wick 排列，来自两条 $u$ 线的直接与交换配对。把一条线替换为 $\mathcal{L}_X$ 后得到四项连通 $u$ 与两项连通 $d$ 插入。简并轻味 $D_u=D_d$ 下，断开 $u$、$d$ 环逐组态相消，因此 $C_{3,X}^{u-d}=C_{3,X}^{u}-C_{3,X}^{d}$。三个通道共用两点函数、旁观线和质子顶角。 [活跃线与 Wick 收缩](/public/group/lqcd/donghx/Quark_moments/moments.py:103)

| 系综 | 格点 | 确定性源汇 Nev | 插入端 Nev | 高档插入基底 |
|---|---|---:|---:|---|
| C24P29 | $24^3\times72$ | 50 | 50、650 | 50 精确 + 100 压缩 + 500 高模噪声 |
| E32P29 | $32^3\times64$ | 100 | 100、400 | 100 精确 + 100 压缩 + 200 高模噪声 |
| F32P30 | $32^3\times96$ | 100 | 100、400 | 100 精确 + 100 压缩 + 200 高模噪声 |

F32P30 的本征矢文件保存 600 列，普通 perambulator 两个模式轴各有 400 列，使用其配对的前 400 列。当前 C24P29 的普通 light perambulator 来自 BeeGFS，E32P29 和 F32P30 来自 Nexdata。 [基底及传播子文件](blending.md)

## 5. 从相关函数到裸矩

令 $T$ 和 $\tau$ 分别为源汇间隔及离源插入时间，以格点整数计。取质子源点为时间原点，$\chi$ 为采用上述蒸馏顶角的质子插值场。在零空间动量下，

$$
\begin{aligned}
 C_2(T)
 &=\sum_{\mathbf{x}}\operatorname{tr}\!\left[
 P_+\langle \chi(\mathbf{x},T)\overline{\chi}(\mathbf{0},0)\rangle\right],\\
 C_{3,X}(T,\tau)
 &=\sum_{\mathbf{x},\mathbf{y}}\operatorname{tr}\!\left[
 P_X\langle \chi(\mathbf{x},T)\,aO_X(\mathbf{y},\tau)
 \overline{\chi}(\mathbf{0},0)\rangle\right].
\end{aligned}
$$

实际蒸馏源与汇均取零动量，公共的体积归一化在比值中抵消。逐组态先平均源点，再在同一组态索引上分别平均两点和三点。对 bootstrap 副本 $b$，

$$
 R_{X,b}(T,\tau)
 =\frac{\overline{C}_{3,X,u,b}(T,\tau)-\overline{C}_{3,X,d,b}(T,\tau)}
        {\overline{C}_{2,b}(T)}.
$$

比值、两点质量和两档 Nev 的配对差使用同一组态序列和同一套实际 bootstrap 索引。对不同档提取的结果，核对 `boot_indices` 后逐副本相减以保留协方差。 [比值与重采样实现](/public/group/lqcd/donghx/Quark_moments/run.py:284)

当绕时间方向的传播可忽略时，设 $\widehat{E}_n=aE_n$，把态归一化吸收入重叠 $Z_n$ 和矩阵元 $\mathcal{M}_{nm,X}$，则

$$
\begin{aligned}
 C_2(T)&=\sum_n |Z_n|^2e^{-\widehat{E}_n T},\\
 C_{3,X}(T,\tau)&=\sum_{n,m}Z_nZ_m^*
 e^{-\widehat{E}_n(T-\tau)-\widehat{E}_m\tau}\mathcal{M}_{nm,X}.
\end{aligned}
$$

基态项给出 $R_X^{00}=\mathcal{M}_{00,X}$。设 $\Delta\widehat{E}=\widehat{E}_1-\widehat{E}_0$，一个主导激发态的示意式为

$$
 R_X(T,\tau)=R_X^{00}
 +b_Xe^{-\Delta\widehat{E}\tau}
 +b'_Xe^{-\Delta\widehat{E}(T-\tau)}
 +c_Xe^{-\Delta\widehat{E}T}+\cdots .
$$

中点比值的典型领先污染按 $e^{-\Delta\widehat{E} T/2}$ 衰减，系数包含跃迁矩阵元，符号取决于通道。固定插入端点 cut $c$ 后，

$$
 S_X(T;c)=\sum_{\tau=c}^{T-c}R_X(T,\tau),\qquad
 D_X(T_1,T_2;c)=\frac{S_X(T_2;c)-S_X(T_1;c)}{T_2-T_1}.
$$

$S_X$ 的基态贡献为 $R_X^{00}(T-2c+1)$，因此差分的基态贡献为 $R_X^{00}$。求和后的污染仍带有指数项，可伴随 $T$ 的多项式。用同一副本拟合的 $aM_{N,b}$ 构造 $\kappa_{X,b}$，再取 $R_{X,b}^{00}/\kappa_{X,b}$ 得到无量纲裸矩。本批每套系综 20 个组态，每组态两个源点，$T=6,8$ 且 $c=2$，可形成一对求和差分，适合检查信号与 Nev 依赖。定量控制激发态需要比较更多的 $T$、插入 cut 和谱假设。 [Mainz 2024 的求和法与窗口比较](https://arxiv.org/abs/2402.03024v1)

## 6. 重整化与文献比较

统一到 $\overline{\mathrm{MS}}$、$\mu=2\,\mathrm{GeV}$ 时，三个通道各用与作用量、HYP 插入链、导数离散和超立方表示匹配的一导数重整化因子：

$$
 \langle x\rangle_X^{\overline{\mathrm{MS}}}(\mu)
 =
 Z_X^{\overline{\mathrm{MS}}}(\mu,a)\,
 \langle x\rangle_X^{\mathrm{bare}}(a),\qquad X=V,A,T.
$$

同位旋矢量味结构排除了单态夸克与胶子的混合。无导数局域荷和一导数矩对应不同的重整化因子。统一重整化后，跨系综比较还需评估格距、夸克质量和体积效应。本批产物记录逐组态裸相关函数。 [超立方表示与重整化](https://arxiv.org/abs/2401.05360v3) · [项目实现与输出](/public/group/lqcd/donghx/Quark_moments/README.md)
