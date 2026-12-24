---
name: quark-pdf-hybrid-rgr-lrr
description: 从 HYP 直 Wilson line 的夸克裸矩阵元计算或审计 hybrid 重整化下的 lightcone PDF，包括按极化拟合 Z_R 和 m_0、RGR、PV LRR、Ioffe-time 尾部、Fourier、LaMET matching、非单态 DGLAP 与局域荷恢复。已有 unpolarized 和 transversity connected u-d 的本地复现入口。
---

# Quark PDF 的 hybrid RGR+LRR 流程

从用户指定的阶段接续。先读配置、输入和完成清单，确认 ensemble、物理动量、极化、flavor、Wilson line 处方、归一化、当前尺度及质量状态。已保存的裸量可直接作为起点。需要从 ratio 提取裸量时使用 `fit-bare`。薄链四维梯度流走 `gradient-flow-quark-pdf`。

## 按阶段读取

- 拟合 \(Z_R\)、重拟参考尺度、应用 hybrid 或检查 Wilson-loop 约束，读 [坐标空间重整化](references/renormalization.md)。
- 从重整化矩阵元、quasi-PDF 或已匹配的 PDF 接续，读 [尾部、Fourier 与 lightcone matching](references/lightcone.md)。
- 复现或改用本地数据时，读 [代码入口与数据契约](references/local-workflow.md)。HYP3D5 的可复现案例是三个 ensemble 的 unpolarized/vector 和 transversity/tensor connected \(u-d\)。helicity 和 \(u,d\) 的现有固定阶产物可作接口参考。扩展 RGR+LRR 时核对对应算符、\(C_0^\Gamma\)、反常维数、逆核与演化通道。常规 flavor 单态演化需要夸克与胶子混合，单个 connected flavor 给出的是该 Wick 收缩的贡献。

## 操作顺序

1. 对齐 \(P_z=0\) 参考态、有限动量裸量和局域荷。用实际 \(P_z\)、物理 \(z\) 与原始 bootstrap 行。各 \(P_z\) 的矩阵元逐样本除以同一动量的局域实部，\(P_z=0\) 参考态也按自己的局域值归一化。保留原始局域荷。
2. 在坐标自然尺度 \(\mu_{h,z}=2e^{-\gamma_E}/|z|\) 计算对应通道的短距系数。LRR 加同一处方的 PV Borel 和并减去已包含的固定阶 renormalon 项，再把系数演化到 \(\mu_{\rm ref}\)。用它重拟 \(P_z=0\) 的 \(Z_R\) 和 \(m_0\)；按 \(z_s\) 拼接短距 ratio 与长距 \(Z_R\) 分支。更换 \(\mu_{\rm ref}\)、短距窗或重求和处方时从这一步重拟。
3. 在 \(\lambda=P_z z\) 上拟合复数尾部，逐样本保留实虚部相关，核对多个 Fourier 截断及大距输入质量。用 \(H(-\lambda)=H(\lambda)^*\) 变换到 quasi-PDF。
4. 在逐行自然尺度 \(\mu_{h,x}\) 用相应逆 hybrid 核和 PV 减除后的线质量做 matching。对非单态 \(q\pm\bar q\) 构造从共同目标 \(\mu_F\) 到各行自然尺度的 DGLAP 算子，再反解共同尺度 PDF。只改变 \(\mu_F\) 时可复用同一重整化与 Fourier 产物；也可从已匹配的共同尺度 PDF 用相同演化约定向新尺度演化一次。
5. 在目标尺度逐样本乘回 \(g_\Gamma^R=Z_\Gamma\operatorname{Re}M_B(0,0)\)。分别保存归一化 shape 与恢复荷的结果，并与同 \(Q=\mu_F\)、相同 flavor 组合、相同归一化的参考 PDF 比较。

## 检查与交付

- 分开记录 \(\mu_{h,z}\)、\(\mu_{\rm ref}\)、\(\mu_{h,x}\) 和 \(\mu_F\)，以及短距 OPE 上限 \(z_1\)、hybrid 拼接点 \(z_s\) 与裸拟合 anchor。保留耦合、\(n_f\)、微扰阶次、PV 处方和单位。Quasi 是给定动量和重整化处方的分布，DGLAP 作用于匹配得到的光锥分布。
- 保留同一 ensemble 内的组态序列、索引和 replica 标签；先做逐样本的乘除、拟合和方案差，再汇总 SD。原始不同 ensemble 数据可独立，联合 \(Z_R\) 或共同荷 nuisance 引入的相关性应沿已有配对传播。插值增加网格点，独立自由度按原生信息秩计数。
- 分别报告裸量和局域分母、\(Z_R\) 数据拟合、尾部窗口、Fourier 截断、matching 数值精度和小 \(|x|\) 尺度下限。已完成的 unpolarized 与 tensor 案例仍含上游质量问题，保留诊断状态。用户要求保留的边缘点可以出图，同时保存质量掩码。
- 随输出保存输入路径与哈希、关键配置、样本数组、逐组质量表及各阶段对照图。已有共同尺度的 lightcone PDF 可交给独立的连续与无穷动量外推步骤。
