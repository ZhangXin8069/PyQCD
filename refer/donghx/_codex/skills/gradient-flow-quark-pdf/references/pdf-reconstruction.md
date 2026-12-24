# 从坐标空间到 lightcone PDF

用本页处理 \(\lambda\) 外推、Fourier、LaMET，或与 hybrid/LHAPDF 对比。输入应明确是哪个 \(a,r_f\) 极限、哪种端点和有限质量处方的复数矩阵元。未满足物理验收时，允许在用户要求下继续做诊断，但必须把失败状态传给最终图和表。

## 重构与匹配

1. 用实际物理 \(P_z\) 计算 \(\lambda=zP_z/(\hbar c)\)；\(n_z\) 是整数 mode，不是 GeV。检查 signed momenta、虚部号和 \(H(-\lambda)=H(\lambda)^*\) 的投影约定。计算 \(a\to0\) 时只固定有限 \(P_z\)，不产生无穷大动量。声明输入是局域归一化 shape 还是恢复了局域荷的绝对矩阵元。
2. 数据区插值与大 \(|\lambda|\) 尾分开。尾部可复用已有两端点复幂律加指数阻尼模型，但先比较有效协方差秩和自由参数数，记录边界命中、各副本收敛率、尾窗起始点、\(z_{\max}\)、阻尼和 cutoff 敏感性。硬性 \(z<z_{\rm cut}\) 是观测输入筛选，不自动截断外推尾部；若只剩一两个复数点，不做五参数自由尾拟合。不要把低 \(\chi^2\) 或满收敛称作已约束的尾部。
3. Fourier 相位与轻锥 kernel 要一致。例如现有 \(+ix\lambda\) 约定及 Hermitian 对称给
   \[
   \tilde q(x,P_z)=\frac1\pi\int_0^\infty d\lambda\,
     [\cos(x\lambda)\operatorname{Re}H(\lambda)-\sin(x\lambda)\operatorname{Im}H(\lambda)] .
   \]
   非局域长线/短距对数不等于局域 \(H(0)=1\) 定义；如用 NLO \(C_0\) 短距拼接，保存首个受用非零点、锚定方式及变体。测试积分上限、步长、拼接和尾模型对 \(q,xq\) 的影响。保留正/负 \(x\)；unpolarized 的标准延拓为 \(q(-x)=-\bar q(x)\)（\(x>0\)），不要把 \(q(x)\)、valence 或 \(xq(x)\) 混读。
4. 用同算符、通道、归一化、有限质量和 scheme 的 LaMET inverse kernel，将 quasi 转成同因子化尺度的 lightcone。GF NLO/NNLO 与 LaMET 阶次独立。历史 unpolarized \(\gamma^0\) 试算用 arXiv:1801.03917v2 Eq. (68) 的直接 \(\overline{\rm MS}\) 一圈逆核（含正负 \(x\) 的卷积）；若输入实际是 hybrid/PV/ratio 方案，不应未经转换直接沿用。保存 plus-prescription 实现、尺度/耦合、积分域及离散化敏感性。若用依 \(x\) 的自然匹配尺度，统一 DGLAP 演化到报告尺度；它不是 GF 端点或短距 \(C_0\) 的 RGR。有限 \(P_z\)、靶质量、高扭度和端点区限制要按批次写明。

## 对照图和验收

- 逐阶段保存复数坐标点、\(\lambda\) 拟合与模型尾、quasi、matched lightcone 以及重采样来源。组内保留配对；独立 ensemble 的非线性合成要说明重组法，不称新增独立数据。拟合失败、回退、模型外推与测量点用不同状态。
- 比较 GF/hybrid 时核对通道、\(P_z\)、归一化、尺度、阶数和显示区间，坐标图中的 hybrid 拼接点 \(z_s\) 以虚线标在 \(z_s\) 或对应 \(\lambda_s=z_sP_z/(\hbar c)\)；不要把它与短距拟合上限 \(z_1\) 或裸拟合 anchor 混同。两种方案相近不证明所有上游处方一致。
- LHAPDF 是外部光锥参考，记录 PDF set/member、\(\mu\) 和 flavor 组合，分别比较 \(q(x)\) 与 \(xq(x)\)。未恢复局域荷时用已声明和核验的同荷归一化参考，不将 shape 当作绝对 PDF，也不事后强制每条曲线面积为 1。最新阶段路径见 [local-products](local-products.md)；hybrid RGR/LRR 和 DGLAP 的独立处方见 [hybrid_renormalization.md](/public/home/donghx/.codex/Markdown/hybrid_renormalization.md) §§16–17。
