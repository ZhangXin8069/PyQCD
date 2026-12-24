---
name: quark-pdf-bare-matrix
description: 构造、拟合或审计 Donghx Diagram_GluonPDF 的 HYP quark PDF 裸矩阵元。涵盖 connected C3/C2 投影、逐方向 ratio、配对 bootstrap、Sumratio 差分、直接与相邻 self ratio、物理锚点 AIC、两态与联合 C2 拟合，也提供本地 quark disconnected 和薄链流化 gluon ratio 的独立入口。
---

# Quark PDF 裸矩阵元

从用户指定的阶段接续。项目根目录为 `/public/group/lqcd/donghx/Diagram_GluonPDF`。本 skill 负责本地收缩产物、投影、ratio、裸量和拟合诊断。需要重整化和 lightcone PDF 时，将裸量移交 `quark-pdf-hybrid-rgr-lrr`。四维薄链 gradient-flow quark 走 `gradient-flow-quark-pdf`。

## 按任务读取

- 读取或构造 C3/C2、检查文件版本、补齐已有物理窗口内的时间片，读 [本地代码与数据](references/local-pipeline.md)。
- 解释极化、gamma、动量方向、VDV 或相对符号，读 [算符与估计量](references/physics-conventions.md)。
- 选择 Ratio、Sumratio、self ratio、AIC 或两态模型，读 [拟合与重建](references/fit-selection.md)。通用窗口、候选、谱拟合与质量字段由 `fit-bare` 定义，按任务读其中对应参考。
- light/strange quark loop、standard/special disconnected，读 [Quark disconnected 入口](references/disconnected-quark.md)。薄链流化 gluon 的 OPE 和 disconnected ratio 读 [独立的 gluon 参考](references/gradient-flow-gluon-ratio.md)。

## 操作顺序

1. **确认数据和估计量。** 核对 ensemble、Wilson-line 处方、算符、flavor、动量标签、源时间平均、组态序列和输入哈希。connected 使用 `c3_ratio_v3` 投影和正确的 `ratio_v4` 估计量或其经核验的派生快照。旧 `c3_ratio_v2` 的 C2 动量轴存在已知错误，仅供追溯。读取 `valid_tau_mask` 与 `ratio_valid_mask` 或派生产品明确记录的掩码，保留无效区的 NaN。
2. **保持逐副本配对。** ensemble 内跨方向、位移、时间、极化、flavor、动量及方法的配对由组态顺序和实际 `boot_indices` 决定。初始汇总用产物声明的样本数。改变统计样本数时从组态级数据重采样，用户要求用前 \(N\) 行时保持父样本原行号。记录中心采用原始 plug-in 估计还是 bootstrap 均值。差值、复除法、递归重建和局域归一化均在同一行上执行，最终误差取样本 SD。
3. **先登记模型、窗口和 cut。** 用实际格距筛选物理时间窗，记录可用 \(T\) 和缺口。AIC 扫描登记每个 cut 的完整可用 \(T\) 窗及连续子窗。固定窗按请求只拟合指定窗口。能隙是否由 \(C_2\) 联合约束、是否跨 \(z\) 共享，以及 Re/Im 是否共享，分别声明。历史批次的质量门和时间设置随原批次保存。
4. **分清可用性与质量。** 保存协方差处理、数据及模型秩、自由度、\(\chi^2/\mathrm{dof}\)、\(Q\)、分母、fallback、能隙约束与触界诊断。相邻方案沿整条路径传播质量。Transversity 的生产配置仍标为 `pending_external_physics_confirmation`，诊断结果保留该标记。通过残差门后仍需单独评估窗口和激发态敏感性。
5. **保存绝对裸量与形状。** 核对每批次的轴标签及由 `M_boot` 到局域归一化形状的关系，保留局域 \(P_z=0,z=0\) 输入以便下游恢复荷。按请求交付 signal、拟合曲线和裸量，附窗口/cut、组态/样本索引、逐点质量表、manifest 和哈希。
