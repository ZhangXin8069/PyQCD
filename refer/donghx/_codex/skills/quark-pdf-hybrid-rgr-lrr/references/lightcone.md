# 从 hybrid 矩阵元到共同尺度 lightcone PDF

## Ioffe-time 尾部与 Fourier

从逐 replica 的复数 \(H_{\rm hyb}\) 和原生 \(\lambda=P_z z\) 开始。用实部和虚部拼接后的联合协方差拟合尾部，记录 SVD 策略、实际窗口、拼接范围、成功掩码、触界比例、\(Z_R\) 延伸点和弱分母风险。归档 AIC 案例从 \(\lambda\ge 5,6,7\) 的首个原生点分别拟合 \(P=3,4,5\)，相对 SVD 阈值 \(10^{-4}\)，用同一尾部模型做截断对照。其模型为

\[
H_{\rm tail}(\lambda)=
\left[A_1(\lambda/7)^{-a_{\rm tail}}e^{-i\pi a_{\rm tail}/2}
+A_2(\lambda/7)^{-b_{\rm tail}}e^{-i\lambda+i\pi b_{\rm tail}/2}\right]
e^{-\gamma(\lambda-7)} .
\]

将原生点的实、虚部 PCHIP 与尾部在有数据重叠的区间平滑拼接，原点保持为 1。使用

\[
\widetilde q(x,P_z)=\frac{1}{\pi}
\int_0^{\lambda_{\rm FT}}\mathrm d\lambda\,
\operatorname{Re}\!\left[e^{ix\lambda}H(\lambda)\right].
\]

归档 AIC 案例用 \(\lambda\) 步长 0.05，保存 \(\lambda_{\rm FT}=25,50,100\)。分别比较积分截断变化与尾部窗口/模型变化。用 \(H(-\lambda)=H(\lambda)^*\) 的双边积分抽查 Fourier 相位，包含正负 \(x\)。检查 quasi 支撑足以覆盖逆核所用 \(y\)，匹配前保留光锥区间外的 quasi 数据。该分布随 \(P_z\)、有限长度与重整化处方变化，记录其 \(\mu_{\rm ref}\) 和 \(z_s\)。

## 逆 hybrid 核与 LRR

若正向核在固定尺度写成 \(\widetilde q=(1+a_s K_\Gamma)q+O(a_s^2)\)，代回一阶展开给出 \(q=(1-a_s K_\Gamma)\widetilde q+O(a_s^2)\)。固定阶同尺度对照在 \(\mu_F\) 求值。RGR 的各输出行在 \(\mu_{h,x}=\max(\mu_{\rm floor},2|x|P_z)\) 求值，本地 \(\mu_{\rm floor}=1\,\mathrm{GeV}\)。行尺度用输出 \(x\)，卷积内 parton 动量用 \(|y|P_z\)。

\[
b_\Gamma(x)=
[1-a_s(\mu_{h,x})K_\Gamma(\mu_{h,x})]\widetilde q(x)
-\Delta m_{\rm LRR}(\mu_{h,x})\,\mathcal F_\lambda[w_\epsilon H](x),
\quad
a_s=\frac{\alpha_s C_F}{2\pi}.
\]

\(\Delta m_{\rm LRR}\) 是 PV 和减去一圈展开后的剩余线质量，以 GeV 记。现有核的虚项采用全实轴约定。对 \(z=\lambda/P_z\) 及 \(z_s\) 使用 \(\mathrm{GeV}^{-1}\)，

\[
w_\epsilon(z;z_s)=\theta(|z|-z_s)
\left(|z|e^{-\epsilon |z|}-z_s e^{-\epsilon z_s}\right).
\]

\(w_\epsilon(0)=0\) 对应全实轴虚项的保荷条件，\(\epsilon=0.06\,\mathrm{GeV}\) 是 AIC 案例设置。保持坐标重整化与匹配核的 Borel 处方、符号及固定阶去重项一致。含 \(x=0\) 缺口的有符号网格，需对两段等步长半轴分别做 CZT 或用适用于任意节点的积分。用直接 Simpson 抽查带权变换，校验 plus 扣除、对角虚项和积分范围。Vector 与 tensor 分别调用对应自旋通道的核。[Hybrid-ratio 一圈核](https://arxiv.org/abs/2204.08343v4) · [动量空间 LRR](https://arxiv.org/abs/2305.05212v2)

从已存 quasi 接续时，为该坐标实现同时读取同一 replica、同一截断的延伸 \(H\) 或其已存带权 Fourier 结果。

## 从逐行自然尺度反解 \(\mu_F\)

在本地 vector/tensor 有符号约定下 \(q(-x)=-\bar q(x)\)。对 \(x>0\) 写 \(b_{\pm}(x)=b_\Gamma(x)\mp b_\Gamma(-x)\)。令共同尺度的 \(f_\pm=q\pm\bar q\)，离散化

\[
b_{\pm}(x_i)
=\int_{x_i}^1\frac{\mathrm dy}{y}\,
U^\mathrm{NS}_{\Gamma,\pm}(x_i/y;\mu_{h,i},\mu_F)f_\pm(y,\mu_F).
\]

构造从同一 \(\mu_F\) 到 \(\mu_{h,i}\) 的演化算子的第 \(i\) 行，根据 \(y\ge x_i\) 的上三角支撑从最大 \(x\) 反代。每条 replica 使用相同的矩阵。两种组合分别求解，再重组 \(q,\bar q\) 和有符号 \(x\) 网格。保留 \(\mathrm d\ln\mu^2=2\,\mathrm d\ln\mu\) 的约定。NLO vector 使用 Moch–Vermaseren–Vogt 的非单态核，系数约定为 \(\alpha_s/(4\pi)\)。NLO tensor 使用 Vogelsang 的非单态核，约定为 \(\alpha_s/(2\pi)\)。核系数和耦合约定配套使用。

验证 \(\mu_{h,i}=\mu_F\) 时为单位行，检查三角结构、对角元、积分精度和演化矩。Vector 价组合的一阶 Mellin 矩守恒，tensor 价组合的首矩随尺度跑动。`mu_GeV` 在最终匹配文件中表示 \(\mu_F\)，坐标文件通常用同名字段记录 \(\mu_{\rm ref}\)。当固定阶直接在 \(\mu_F\) 求值，演化算子是恒等。RGR+LRR 的共同尺度产物已经经过求解，同尺度外部比较直接使用它。只扫 \(\mu_F\) 时从同一 \(b_\Gamma\) 重建演化矩阵，或从已有共同尺度物理 PDF 做一次一致的 DGLAP 演化。扫描 \(\mu_{\rm ref}\) 时回到短距系数、\(Z_R\) 和尾部。[RGR 演化](https://arxiv.org/abs/2209.01236v2) · [Vector splitting](https://arxiv.org/abs/hep-ph/0403192) · [Tensor splitting](https://arxiv.org/abs/hep-ph/9706511)

## 局域荷和参考比较

局域归一化时去掉的幅度在共同尺度结果上逐行恢复，

\[
q_{\rm restored}^{(b)}(x,\mu_F)=q_{\rm normalized}^{(b)}(x,\mu_F)
\,g_\Gamma^{R,(b)}(\mu_F),\qquad
g_\Gamma^{R,(b)}=Z_\Gamma^{(b)}\operatorname{Re}M_B^{(b)}(0,0).
\]

对 vector、axial、tensor 对应 \(Z_V,Z_A,Z_T\)，核对系数的 action、ensemble、方案和尺度，保存来源和不确定度。凡 tensor 输出改用新 \(\mu_F\)，也应给出该尺度的张量荷。归档算法以同一目标尺度的一个常数对所有 \(x\) 定义 shape。若把 shape 定义为随所在尺度运行的 \(q_T(x,\mu)/g_T(\mu)\)，其 DGLAP 生成元还需包含 \(-\mathrm d\ln g_T/\mathrm d\ln\mu^2\) 的对角减项。有限 \(x\) 网格的积分可作为检查，幅度由局域荷给出。

固定阶和重求和结果均与同一 \(Q=\mu_F\) 的外部 PDF 比较。LHAPDF 调用 `xfxQ(pid,x,Q)` 时已返回 \(xf\)，调用 `xfxQ2` 时传 \(Q^2\)。恢复荷曲线与参考的原幅度比较，shape 曲线用各参考 member 自己的净荷归一化。CT18NLO 按 Hessian 置信度处理，JAMDiFF-23 参考用非零编号的 replica 及对应分位数，区分有无 lattice 张量荷约束。对照图保留 scale floor、尾部和 endpoint 状态。若需要坐标伪数据，用对应通道的正向 hybrid 核和实际 \(P_z,z_s\)，先声明匹配阶次及重求和设置，再逐 member 归一化和对齐局域荷。
