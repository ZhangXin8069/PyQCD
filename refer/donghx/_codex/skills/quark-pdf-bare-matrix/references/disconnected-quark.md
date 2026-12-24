# HYP quark disconnected 裸矩阵元

此路径处理 light/strange 零动量转移 loop 及核子 \(C_2\) 构成的 disconnected \(C_3/C_2\)。保留 standard 与 L24x72 special perambulator 的独立数据及清单。

## Current 来源

- 标准入口 `/public/group/lqcd/donghx/Strange_PDF/Disconneted_Diagram`。查 `README.md`、`loop_config.py` 及当前使用的 profile/manifest，确认 HYP3D5 Wilson line、projected perambulator、本征矢索引、\(\Omega_2\) 随机压缩权重和 current 的 gamma 投影。保存两个 Wilson-line 分支及三个空间方向。单个 light loop 表示一个简并 flavor，是否乘 2 由所报 flavor 定义决定。
- L32x96 正式对照使用和 connected 一致的 400 维 current 子空间，见 `profiles/L32x96_current400_v1/README.md`。本征矢原文件含 600 向量，取显式 400 维前缀并按该 profile 重建配套 \(\Omega_2\)，传播子的 current 维也是 400。使用 current receipt 与时间片覆盖核对实际完成的组态。
- L24x72 special 的旧源位于 `/public/group/lqcd/donghx/Strange_PDF/Strange_PDF_sink_distillation`，只读其 hyp 3D 5 次的目标 current。下游读入与标签核查见 `Fit_SKILL/Disconnected_Bare_Fit_ThreeEnsembles/run_special_peram_L24x72.py`。使用 standard loop 另做对照时分别保存 estimator、支持和产物目录。

## 组态级真空扣除和 ratio

用组态 ID 将 loop 与保存源位置的 nucleon \(C_2(T,P;t_{\rm src})\) 配对。同一 bootstrap 内按 \(t_{\rm ins}=(t_{\rm src}+\tau)\bmod N_t\) 对齐，在每个 \(t_{\rm src}\) 上构造
\[
C_{3,\rm disc}^{(b)}
=-\left(\langle C_2J\rangle_b-\langle C_2\rangle_b\langle J\rangle_b\right)
\]
再作源平均。上式的 Wick 负号对应已存未带负号的 current，整个链只施加一次。源位置、核子极化子、current 的 gamma 顺序、Wilson 位移分支及体积约定以该批次代码为准。后续逐方向除以配对 \(C_2^{\rm nopol}\)，完成 VDV 及方向投影。和 connected 比较时用相同的实际配置序列及索引，必要时以共同组态重建双方的 bootstrap。

`Fit_SKILL/Disconnected_Bare_Fit_ThreeEnsembles/run.py` 保存 standard unpolarized 的 `disconnected_c3_over_c2_post_ratio_vdv_average_v1`，每动量的 ratio 轴为 `(boot,delta_z,tsep,tau)`。逐份检查 `ratio_valid_mask` 与 `ratio_strict_valid_mask`。`Fit_SKILL/AllChannels_P34_20261109` 及 `Fit_SKILL/Special_Helicity_Ratio_Self_L24x72_20261109` 提供 special 多极化和 helicity 对照；`Fit_SKILL/Connected_Disconnected_Comparison_L24x72/README.md` 说明配对 signal。窗口、cut 和有效性按对应产物记录，数据弱时用变窗比较及配对差检验平台稳定性。

局域 unpolarized disconnected 的矢量荷接近零时，用直接 ratio 或求和差分提取幅度。helicity 即使平均局域信号非零，也要检查所选估计量的每个实际分母、各 replica 近零比例及递归风险。局域归一化仅在分母可用域内交付，并与恢复绝对幅度的结果分别标注。[本地 quark self-ratio 对照](/public/home/donghx/.codex/Markdown/self_ratio.md)
