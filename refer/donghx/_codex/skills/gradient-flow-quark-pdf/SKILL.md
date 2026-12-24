---
name: gradient-flow-quark-pdf
description: 计算和审计 Donghx 薄链四维梯度流的夸克准 PDF，从 Wilson-line 线性发散、局域归一化和 GF matching，到连续/零流外推、残余质量 m0、Ioffe-time 重构与 LaMET；也用于相应的 C2/C3 生产。不要将有限流矩阵元或未通过筛选的重构当作物理 PDF。
---

# Gradient-flow quark PDF

先确定用户要做的阶段和输入产品；优先从已核验的产物接续，不默认重做裸拟合或补算。解析当前批次的 `config`、manifest、`complete.json` 或 `run_receipt.json`，核对组态、轴、单位、bootstrap 索引、质量标志和已施加的因子。日期和文件名不能替代来源核验。

## 按任务读取

- **生产或补算 C2/C3：**先读 [code-and-data](references/code-and-data.md)、[production-and-validation](references/production-and-validation.md)。这些文件中的具体 L32x96 设置是历史示例，不是当前队列或所有 ensemble 的默认值。用 [theory-and-matching](references/theory-and-matching.md) 核对四维流与绝对 ringed 路线。Blending 权重和 Wick 收缩的源码审查可转交 `lqcddb`。
- **提取线性发散或比较格距：**读 [wilson-line](references/wilson-line.md)；不要把开放线、闭合圈、HYP 或强子有效斜率当成同一个估计量。
- **从裸量走到零流/质量修正：**读 [coordinate-analysis](references/coordinate-analysis.md)；需要重新拟合时再用 `fit-bare`/`quark-pdf-bare-matrix` 核对 ratio 产品、时间窗和回退，统计处理参考 `pyqcd-statistics`。
- **RGR/LRR、重构与方案对照：**GF 端点 RGR 和短距目标见 [coordinate-analysis](references/coordinate-analysis.md)；\(\lambda\) 尾、Fourier、lightcone matching、hybrid 与 LHAPDF 对照见 [pdf-reconstruction](references/pdf-reconstruction.md)。
- **复现现有结果：**[local-products](references/local-products.md) 列出本地 Markdown、源码和已存批次；日期快照不是生产默认值。

## 跨阶段必须保留的约定

1. **算符一致。**四维 thin-link gauge/fermion flow 时，两端点和直线用同一规范流历史，保留两个原始时间求和、APBC 与对应权重。不同流维数、HYP 历史、投影或随机权重定义不得混用。优先使用非单态 unpolarized \(u-d\)；不能把单独 connected \(u,d\) 当作完整 singlet。Transversity 的相对算符符号未经外部核验时保留待确认标记。
2. **先区分归一化路径。**绝对 ringed bilocal 需要独立验证的 \(Z_\chi\)；普通 \(C_3/C_2\) 不会消去它。局域归一化的形状用同通道、flavor、动量和 flow 的 \(z=0\) even-real 分母逐副本相除，共同场因子相消，不等于测得 \(Z_\chi=1\)。形状的 \(H(0)=1+0i\) 是定义，不是可用于长线转换或拟合的额外数据；局域荷已被除掉。
3. **线质量只减一次。**已使用正单线质量 \(m_{\rm line}=d_F/r_f\) 乘 \(e^{+d_F|z|/r_f}\) 后，只乘与该归一化配套的有限 GF 端点因子，不再叠加完整 PT 线指数。PT/NP 有限方案差未经验证时保留诊断状态，不能用一个 \(m_0\) 自动宣布 \(\overline{\rm MS}\) 方案已闭合。
4. **物理坐标和配对不变。**连续外推对齐物理 \(r_f,z,P_z\)（或固定实际 \(P_z\) 与 \(\lambda\)）；同一 \(\tau=t_f/a^2\) 或 \(n_z\) 不等于同一物理半径或动量。保留组内同组态同 bootstrap 行；不同 ensemble 用独立协方差块。插值不增加独立观测，回退值不算通过，缺失不补零。
5. **区分执行与物理验收。**分别保存裸拟合、秩/自由度、拟合优度、尺度层级及窗口稳定性。若可靠短距窗为空，报告未确定 \(m_0\)，不要按最小误差选窗。外部质量仅在用户指定时用于诊断，并标注来源、符号和传播。零流或 \(a\to0\) 都不是 \(P_z\to\infty\)，GF 转换也不是 LaMET。

保存批次配置、输入路径/哈希、组态及重采样索引、逐点诊断表、阶段数组和图。阶段名要区分裸量、归一化形状、线减除、GF 转换、零流、质量修正、quasi-PDF 和 lightcone PDF。图上不要用通过的标记绘制失败/回退点。对历史或排队作业保留原脚本；更改处方时另建输出版本。
