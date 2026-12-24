# \(P_z=0\) 拟合与 hybrid 矩阵元

## 短距系数与 PV 处方

长度进入 \(\mu_{h,z}\)、指数和对数时转换为 \(\mathrm{GeV}^{-1}\)，\(\hbar c=0.1973269804\,\mathrm{GeV\,fm}\)。标准三套 HYP3D5 ensemble 用 \(P_z=2\pi P\hbar c/(a_{\rm fm}N_s)\)。

设 \(L=\ln(z^2\mu^2e^{2\gamma_E}/4)\)，本地固定阶系数为

\[
C_{0,\Gamma}^{\rm NLO}(z,\mu)=1+\frac{\alpha_s(\mu)C_F}{4\pi}
  \bigl(\ell_\Gamma L+b_\Gamma\bigr),\qquad C_F=4/3 .
\]

| 本地算符通道 | \((\ell_\Gamma,b_\Gamma)\) | 审计要点 |
|---|---|---|
| Vector/unpolarized，\(\gamma^t\) | \((3,5)\) | 归一化用守恒矢量流的反常维数约定 |
| Axial/helicity | \((3,7)\) | 为固定阶本地系数，扩展时核对具体投影及演化 |
| Tensor/transversity | \((4,4)\) | 本地投影用 \(\gamma^t\gamma^j\gamma_5\) 与横向极化子，核对相位及相对符号；归一化系数的 \(d\ln C_0/d\ln\mu\) 使用 \(\gamma_{\rm nonlocal}+\gamma_T\) |

令 \(\mu_{h,z}=2e^{-\gamma_E}/|z|\)、\(\alpha_h=\alpha_s(\mu_{h,z})\)，

\[
C_{0,\Gamma}^{\rm RGR+LRR}(z,\mu_{\rm ref})=
U_\Gamma(\mu_{\rm ref},\mu_{h,z})
\left[C_{0,\Gamma}^{\rm NLO}(z,\mu_{h,z})-\alpha_h r_0(z,\mu_{h,z})+
C_{\rm PV}(z,\mu_{h,z})\right],
\qquad
U_\Gamma=\exp\!\left[\int_{\alpha_h}^{\alpha_s(\mu_{\rm ref})}
\frac{\gamma_\Gamma(\alpha)}{\beta(\alpha)}\,d\alpha\right].
\]

NLO 对照在 \(\mu_{\rm ref}\) 直接求值。RGR 对照在自然尺度求 NLO 并乘 \(U_\Gamma\)，PV 与扣除均置零。领先线质量的 PV 和同阶扣除可在相同直线表示、耦合、\(n_f\) 和有限质量处方下共用，\(C_{0,\Gamma}\) 和 \(\gamma_\Gamma\) 仍按通道取。当前实现固定 \(n_f=3\)、\(\alpha_s(2\,\mathrm{GeV})=0.296\)、两圈 running，短距演化为 NLL。改变参考尺度时按同一 running 更新 \(\alpha_s(\mu_{\rm ref})\)。只有升级固定阶并实现相应去重项时才改变减除阶次。笔记中的 Mathematica notebook 可用于对照公式，须检查实际执行的阶次、阈值、有限项和算符约定。[RGR](https://arxiv.org/abs/2209.01236v2) · [LRR](https://arxiv.org/abs/2305.05212v2)

## \(Z_R\)、有限质量与离散项

以 \(s=|z|\) 和 \(H_0=M_B(0,z)/\operatorname{Re}M_B(0,0)\) 定义模型。拟合的是 \(P_z=0\) 的 \(\ln H_0\)，在进入对数前核对偶实投影、正值及原生支持。\(H_0(0)=1\) 是归一化边界。

\[
\begin{aligned}
A(a)&=\frac{k}{a\ln(a\Lambda)},\qquad \delta m_{\rm UV}(a)=-A(a),\\
\ln Z_R(s,a)&=A(a)s+B(a;\Lambda,d,\mu_{\rm ref})+a^2 f(s)+m_0s,\\
\ln H_0(s,a)-\ln Z_R(s,a)&=
\begin{cases}
\ln C_{0,\Gamma}(s,\mu_{\rm ref}),&s<z_1,\\
g(s)-m_0s,&s\ge z_1 ,
\end{cases}\\
g(z_1)-m_0z_1&=\ln C_{0,\Gamma}(z_1,\mu_{\rm ref}) .
\end{aligned}
\]

\(B\) 包含只依赖格距的运行对数和 \(d\) 项。\(k,\Lambda\) 控制 UV 斜率，\(m_0\) 由短距条件确定，\(a^2f\) 描述离散效应，\(g\) 描述参考态长距有限结构。复现时沿用源码的 \(B\) 与参数单位，保存物理 \(m_0\) 和 \(\log\Lambda\) 的定义。同一批次对各极化分别拟合，当前 smooth 例为 \(g/f\) 的 Chebyshev 次数 \(8/6\) 且在 \(z_1\) 连续。比较逐点 \(f,g\) 或其他基底时检查模型秩和参数抵消。

已存案例逐 replica 在原生 \(H_0\) 上做 PCHIP，再取对数，公共拟合网格 0.15–0.95 fm、步长 0.05 fm。每个 ensemble 先投影到 PCHIP Jacobian 的原生切空间，再估计相关协方差；示例的相对秩阈值为 \(10^{-7}\)，投影后采用 shrinkage。原始多 ensemble 参考态块可独立。记录原生和有效秩、自由度、数据与先验残差、边界和 \(Q\)。扫描 \(z_1\) 时列出各窗实际原生点数，检查 \(m_0\) 与长距因子的配对差。

## 可选 Wilson-loop 相对质量

同一 HYP 处方的基本表示纯空间矩形圈，按组态 ID 与 PDF 样本对齐，再用相同 bootstrap。以 E32P29 为参考时，用共同物理的长边窗口和横向间距，以 \(\tfrac12(E_e-E_{\rm ref})\) 约束 \(\delta m_{\rm UV}(a_e)-\delta m_{\rm UV}(a_{\rm ref})\)。因子 \(1/2\) 对应两条长边。保留两个差值共同参考造成的相关性，以及与 \(P_z=0\) 数据的交叉协方差。开放线的绝对有效斜率、\(a\delta m_{\rm UV}\)、\(k\) 和该相对约束各有不同定义。若输入已做显式线质量减除，先写清其符号和剩余模型，再拟合 \(Z_R\)；同一线指数只减一次。

保留有、无约束及窗口对照的残差。当前归档的 \(z_1=0.225,0.300\) fm 两组有约束的 vector RGR+LRR 拟合均有低 \(Q\)。约束可缩小 \(m_0\) 窗口漂移，仍需检查 Wilson-loop 残差与格距模型是否相容。

## Hybrid 拼接与检查

\[
S(P,z)=\frac{M_B(P,z)}{\operatorname{Re}M_B(P,0)},\qquad
H_{\rm hyb}(P,z)=S(P,z)
\begin{cases}
1/H_0(z,a),& |z|\le z_s,\\
Z_R(z_s,a)/[H_0(z_s,a)Z_R(z,a)],& |z|>z_s .
\end{cases}
\]

同一 \(a\) 的各动量使用逐 replica 对齐的因子，乘于实部与虚部。检查原点 \(H_{\rm hyb}(P,0)=1+0i\)、拼接两侧在 \(z_s\) 取值一致，短距分支在相同 \(H_0\) 下跨处方一致，记录原生点中哪些超出 \(Z_R\) 拟合支持和采用的延伸规则。\(z_s\) 和 \(z_1\) 独立，AIC 的裸拟合 anchor 另记。坐标比较可以画 \(H_0/Z_R\) 与 \(C_0\) 和 \(H_{\rm hyb}(\lambda)\)，前一项检查使用过该 \(C_0\) 的拟合回代。不同方案的近似抵消可分解成 \(A(a)\)、\(m_0\) 与 \(a^2 f\) 对长距 log 因子的差。
