# 胶子短距 OPE、匹配核与 RGR/LRR（实现参考）

来源：2026-12-25 吸收 `refer/donghx/_codex/Markdown/matching_formulas.md`、
`matching_formulas_all.tex`、`Blending_fix.py` 等（只读参考，独立重写）。
上手先看 [`pyqcd-onboarding`](../../pyqcd-onboarding/SKILL.md)；模块文件头注释含
逐函数公式与约定。

## 1. 约定与单位

- 耦合：匹配核用 `α_s C_A/(2π)`（gg）、`α_s C_F/(2π)`（坐标 gq）、`α_s C_F/(8π)`
  （动量 gq 对称化）；局域 OPE 系数用 `a_s=α_s/(4π)`；`ā=α_s C_A/(2π)`。
- `L_z = ln(μ²z²e^{2γ_E}/4)`，`z` 单位 GeV⁻¹；`ħc=0.1973269804 GeV·fm`。
- 动量核输入 `log_scale = ln(4 x² P_z²/μ²)`（`x` 为输出动量分数），中间区使用
  `log_scale + ln((1−ξ)/ξ)`；与 `ln(4 p_z² ξ(1−ξ)/μ²)`（`p_z=yP_z`）等价。
- 局域短距表是一次性 NLO；`j₁,j₂` 是局域混合 `ζ_eff=1+a_s j₁+a_s²j₂` 输入，参考
  材料未给数值闭式，调用方必须显式传入。

## 2. 局域短距 OPE（`pyqcd/renorm/_gluon_short_distance.py`）

自旋 2 系数（`projection ∈ {'T','S','T-S'}`，兼容 `'T_U'`/`'S_U'`/`'T_U-S_U'`）：

| 投影 | `C_g^{(2)}` | `C_Σ^{(2)}` |
|---|---|---|
| T | `1+a_s(5L_z+20)` | `a_s(40−32L_z)/9` |
| S | `1+a_s(5L_z+12)` | `a_s(24−32L_z)/9` |
| T−S | `1+a_s(5L_z+16)` | `a_s(32−32L_z)/9` |

标量：`C_g^{(0)}=1+a_s C_A(9/2−2L_z)`，`C_m^{(0)}=a_s C_F(L_z−2/3)`。

静止态局域投影关系：
`D_T=2/3 X_g+1/6 Y_g`、`D_S=−2/3 X_g+1/6 Y_g`、`D_{T−S}=4/3 X_g`、
`D_{T+S}=1/3 Y_g`。`h_T^OPE=2/3(C_{g,T}X_g+C_{Σ,T}X_Σ)+1/6 C_g^{(0)}Y_g+2 C_m^{(0)}Y_m`
（`h_S` 同式但 `−2/3` 与 `C_{g,S}`；`h_{T−S}=4/3(C_{g,T−S}X_g+C_{Σ,T−S}X_Σ)`）。
`Z_MS^{norm}=h_OPE/D_A`（T/S 用对应 `D_A`，T−S 用 `D_{T−S}`，亦等于
`C_g+C_Σ X_Σ/X_g`），`Z_MS^{abs}=h_OPE`。

局域混合：
`ζ_eff,T=(4X_{g,f}+Y_{g,f})/(4X_g+Y_g)`、
`ζ_eff,S=(−4X_{g,f}+Y_{g,f})/(−4X_g+Y_g)`、`ζ_eff,T−S=X_{g,f}/X_g`。
归一化端点因子
`K_norm=1+a_s(j1−2b1)+a_s²[j2+3b1²−2b2−2b1 j1]`，
`b1=C_A L_f`，`b2` 沿用 `pyqcd.renorm._nnlo` 两圈闭式；`j1=j2=0` 时等于
`gluon_endpoint_factor('U')`（`K_g`）。

## 3. 胶子短距 `C_0` 与 ratio/direct/hybrid 核

项目 note：
`C_0(z)=1+ā c_0(z)`，`c_0(z)=5/6 L_z+8/3`；hybrid 冻结
`z_eff=min(|z|,z_s)`，`z=0` 返回 `1`。`gluon_short_distance_c0(0.15,2.0,0.296)`
得 `1.4482477114698424`。旧的 `_tmdextract.scheme_c0_coefficient` 返回 `c_0` 且常数
`3/2`，为历史冻结路径，不要在项目 note 表中混用。

`unpolar_c` 动量 ratio 核（`pyqcd.renorm.gluon_ratio_kernel(xi,q_gev,mu_gev)`，
`q_gev=|p_z|`，返回括号内函数、不含 `ā` 与 δ/plus）为三段式：
`ξ>1: 2Q²/(ξ−1)ln((ξ−1)/ξ)+R/(6(ξ−1))`；
`0<ξ<1: 2Q²/(1−ξ)ln(4q²ξ(1−ξ)/μ²)+J/(6(1−ξ))`；
`ξ<0: 2Q²/(1−ξ)ln((1−ξ)/(−ξ))+R/(6(1−ξ))`，
其中 `Q=ξ²−ξ+1`、`R=12ξ³−18ξ²+28ξ−11`、`J=−36ξ⁴+72ξ³−78ξ²+32ξ−3`。
它与统一论文附加投影 `unpolar_c` 核（`gluon_momentum_kernel_gg('unpolar_c', ...)`）
精确差因子 2；比旧 arXiv:2510.26425v2 式(14) 核（`_matching.C_gluon_ratio` 的底核）
在 `0<ξ<1` 多 `2(1−ξ)(1+ξ²)`（契约在三点验证旧核 = 新 ratio+hybrid 的对应关系）。

- 坐标 ratio 括号函数：`gluon_ratio_kernel_coordinate(u,L_z)`；
- direct δ 附加：`gluon_direct_kernel_delta(q,μ)=(5/6)ln(μ²/4q²)+8/3` 及 T₁ 分布项；
- hybrid 附加：`gluon_hybrid_kernel_addition(xi,q,zs_fm)=(5/6)[−1/|1−ξ|+2Si((1−ξ)q z_s/ħc)/(π(1−ξ))]`。

## 4. 统一论文一圈匹配核与 OPE 矩（`pyqcd/renorm/_gluon_matching.py`）

- `gg` 通道：`unpolar`、`unpolar_c`、`unpolar_tijz`、`unpolar_zijz`、
  `helicity`（=`helicity_tijz`）及 4 个 helicity 投影变体、`trans1`、`trans2`、
  `trans_zijz`；坐标与动量空间均有 `gluon_coordinate_kernel_gg` /
  `gluon_momentum_kernel_gg`。
- `gq` 通道：`unpolar`、`unpolar_c`、`unpolar_tijz`、`unpolar_zijz` 与 helicity
  变体；动量核已按文献对 `c(ξ)±c(−ξ)` 对称化（unpolar 偶、helicity 奇），
  transversity 系列为 0。坐标核 `gluon_coordinate_kernel_gq`。
- OPE 矩：`gluon_ope_moment_coefficients(channel,n,alpha_s,L_z)` 返回
  `(C_{n,g/g},C_{n,g/q})`；`gluon_ratio_moment_shift` 给 ratio-scheme 分母
  shift（`unpolar`: `−(α_s C_F/(2π))·ratio·(2−4L_z/3)`；
  `helicity`: `+(α_s C_F/(2π))·(ratio/12)·(5L_z+4)`）；
  `gluon_ratio_moment_coefficients` 组合出 ratio-scheme 矩系数。
- LO 单态 splitting：`lo_splitting_function/delta/moment`；`n=0` 夸克数守恒，
  `n=1` 动量守恒求和规则均在契约中断言。

## 5. RGR/LRR（matching_formulas §5）

- `RGR_P_TILDE2_NF3 = [[-1,16/9],[1,-16/9]]`（仅 `nf=3`），`A_U=3/2 I−P̃₂`，
  `J=(2/β0)ln(α_i/α_μ)`；`singlet_rgr_evolution(α_μ,α_i)` 返回 `A_U,J,expm`。
- `S_APV(α)=−(2π N_A/β0)e^{−s}Re[E_{1+b_R}(−s)+d1 E_{b_R}(−s)]`，
  `s=2π/(β0α)`，`N_A=1.224`, `b_R=32/81`, `d1=−3397/20736`, `r_A0=N_A(1+d1)`；
  `gluon_apv_renormalon_sum(α)` 用收敛级数 `Re E_ν(−s)` 实现（与高精度参考差
  `<1e-12`）。
- `gluon_t_minus_s_rgr_reference(z_fm,mu_gev,alpha_s_mu,mu_init_gev=None,alpha_s_mu_i=...,X_sigma_over_X_g=0,include_lrr=False,scale_c=1)`：
  计算 `Z_{T−S,norm}^{RGR(+LRR)}`；缺省 `mu_init=scale_c·2e^{−γ_E}/|z|`（`scale_c=1`
  时 `L_z(μ_i)=0`）。`include_lrr=True` 在自然尺度加
  `μ_i|z_gev|(S_APV(α_i)−r_A0 α_i)` 到 `(1,0)` 分量。

## 6. 验证、契约与边界

```bash
python -B -m pyqcd.testing._gluon_matching_short_distance_contract  # 15 tests
python -B -m pyqcd.testing._renorm_default_golden_contract
python -B -m pyqcd.testing
```

未适配/待外部输入：局域混合数值 `j₁,j₂`（只实现显式公式）、夸克 hybrid RGR+LRR
（缺 `γ_Γ/β` 显式系数）、RIGR 生产接线；这些属于 reference-only，不得把公式入口
写成已验证物理结果。
