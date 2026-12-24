# 局域归一化对 matching 的影响

## 当前实现包含的内容

输入矩阵元采用逐 bootstrap 副本局域归一化，形式为 `H_A^GF(z)=h_A^GF(z)/D_A^GF(0)`，其中 A 为 T 或 T−S。因此 Fourier 结果对应局域归一化后的相对形状，不含绝对局域矩阵元幅度。当前 LaMET 卷积使用 arXiv:2510.26425v2 式 (14) 的 gluon ratio-scheme 核。该核的选择与局域归一化输入相匹配。正 x 图沿用现有 paper convention，将完整偶延拓 Fourier 结果乘 2。

## 完整 GF matching 仍缺少局域分母转换

局域归一化的 GF 到 ̅MS 比值 matching 必须同时转换非局域分子和局域分母。当前流匹配产品记录的范围是仅对非局域分子施加 (c_{\perp\perp}^{-2})，没有施加局域算符系数。相应的完整结构含有局域转换与混合因子，示意为

\[
H_A^{\overline{\rm MS}}(z)=e^{-\delta m_A|z|}
\,\zeta_{\mathrm{eff},A}\,K_g\,H_A^{GF}(z)+O(t_f).
\]

ζ_eff,A 依赖局域张量投影、局域算符转换和可能的算符混合。T 与 T−S 的局域投影不同，所以不能假定它们自动共享同一个局域系数。当前可复用的 GF matching 尚未给出这些系数及所需矩阵元。

## 本次图中 lightcone matching 的定位

本次结果继续沿用已有流程中的一圈短距补全和 MS-to-hybrid bridge proxy，再施加 NLO gg ratio-scheme LaMET kernel。ratio-scheme 核处理了归一化比值这一选择，但它不能补回缺失的 GF 局域分母转换，也没有纳入胶子—夸克 singlet mixing。因此，当前实现作为相对分布形状的 matching 诊断是自洽的，不能称为已完成的局域归一化 GF 到 ̅MS lightcone PDF matching。

局域归一化会影响 matching。若保持 `H(z)/H(0)` 定义，必须使用对应的 ratio-scheme 系数，并在 GF 到 MSbar 转换中保留局域分母系数。若不做局域归一化，应改用未归一化矩阵元对应的 matching 系数，并保留绝对局域矩阵元归一化。将局域归一化后的输入送入未归一化核，或反过来，都会改变有限项和 Fourier 后的整体分布定义。

## 本次采用的明确范围

- 正 x 展示使用 `2F(x)`，其中 `F(x)=π⁻¹∫₀∞dλ cos(xλ)H(λ)`。
- NLO 与 NNLO 指 GF 非局域分子端点的两种外推分支。两个分支都使用同一个 NLO gg LaMET ratio kernel。
- hybrid bridge 仍是微扰 proxy，`z_s=0.25 fm`。没有非微扰测得的局域 hybrid 分母。
- |x|<0.02 的 kernel gap 保留为 NaN。结果没有做正值截断或单位面积归一。

详细的端点公式、局域分母关系及 T/T−S 投影核查见上级目录中的 `gluon_gf_T_TS_zero_flow_m0_20261213/gf_matching_audit/GF_matching_audit.md`。本次 LaMET 核源码注释将式 (14) 明确标为 ratio-scheme gluon kernel，来源可在 `matching/match_unpolarized_quasi_from_extrap_v1.py` 中复核。
