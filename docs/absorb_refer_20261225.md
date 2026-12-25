# 吸收 refer 新增内容：胶子匹配核 / 局域短距 OPE / fit_bare 契约 / Blending BI 筛选（2026-12-25）

## 1. 范围与基线

- 仓库：`/home/zhangxin/PyQCD`，分支 `main`，当前提交 `9c98d9cb`
  （`2026-12-25-04-39-27` 快照，所有新增均位于 `refer/`）。
- 上次吸收基线：标签 `stab54`（`ee8dab82`，2026-11-27 的 NNLO/线质量/解析尾吸收）。
  `stab54..HEAD` 期间触及 `refer/` 的提交为 `f941d8c7`（operations.md 修改）、
  `f9d3400c`（8 个 benchmark-cpu/gpu 脚本）、`69aa7d9e`（6 个 release 基准汇总/表格）
  和 `9c98d9cb`（新增 359 / 修改 38 文件）。
- 清单命令：
  `python3 skills/absorb/scripts/absorb_inventory.py --root . --base stab54 --scope all`
  （脚本来自全局 `configure/skills/absorb/scripts/`；输出保存于
  `data/runs/absorb/20261225-044807/inventory.json`，被 Git 忽略）。
  结果：**390 个 candidate** = 373 个 `refer/` 新增文件 + 17 个非 `refer/` 文件。
  后者是 0.5.20–0.5.22 既有本地任务（`pyqcd/`、`skills/`、`logs/`、`cpp/`）的改动，
  不在本次“refer 新增内容”边界内，未改动、不计入外来吸收处置。
- `refer/` 新增文件的类型：binary 193、python 135、markdown 31、shell 8、
  text 2、yaml 2、cpp 1、tex 1。按目录：
  `refer/donghx/_Gradient_Flow_GluonPDF` 279、`refer/huangcl/_0xxx` 34、
  `refer/donghx/_codex` 24、`refer/sush/runs` 14、`refer/sush/_distillation` 13、
  `refer/sush/_codex` 9。
- 风险信号：`binary/archive-or-binary-suffix` 194、`executable-bit` 28、
  `network-access` 9、`dynamic-execution` 8、`destructive-command` 1、
  `scan-truncated` 1。逐项核对后均为预期静态特征：network 命中主要是 markdown/tex 的
  arXiv URL 与 `compare_paper.py` 清单里的 paper_url；dynamic 是参考脚本里的
  `subprocess`/`pdfunite`/`exec` 驱动；destructive 是
  `submit.C24P29.connected.na100-ins.sh` 的 `trap 'rm -rf "$scratch"' EXIT`；
  **未发现秘密或凭据**，**未执行任何 refer 代码/脚本**。28 MB 的
  `all_stages_numbered.pdf` 超过 4 MiB 扫描上限（`scan_truncated=true`），
  作为二进制参考归档处置（不提交新的大文件）。
- 额外覆盖：`git diff --name-status stab54..HEAD -- refer/` 中的 **37 个修改文件**
  （inventory 只收录新增文件），全部做只读 diff 审查并写入同一 ledger。
- 来源与许可：`refer/` 是项目内部参考代码树（`refer/AGENTS.md` 按贡献者
  donghx/huangcl/sush/zhangxin/zengch 组织；`refer/zhangxin/LICENSE` 为 MIT
  许可）。其余贡献者子目录没有单独 SPDX 文件；本轮沿用只读参考策略，不整树搬运，
  所有适配代码均为独立重写并按 PyQCD 约定与接口测试；固定来源为
  `9c98d9cb`，逐文件 SHA-256 与 blob OID 保存在 inventory.json 与 ledger.csv。
  `refer/` 是仓库内参考目录，不属于第三方分发包。
- 覆盖账本：`data/runs/absorb/20261225-044807/ledger.csv`（427 行 =
  373 refer 新增 + 17 非 refer + 37 修改），每行含 `candidate_id`、`path`、
  `disposition`、`reason`、`target`。**refer 新增候选全部 373/373 有唯一处置**：
  `adapt` 13、`keep` 13、`reference-only` 347、`reject` 0。
  各组分布：
  `_Gradient_Flow_GluonPDF` 279 reference-only；`_codex` 5 adapt + 19 reference-only；
  `huangcl/_0xxx` 34 reference-only；`sush/_codex` 7 adapt + 2 reference-only；
  `sush/_distillation` 1 adapt + 12 reference-only；`sush/runs` 13 keep + 1 reference-only。
  37 个修改文件：3 adapt（`gradient_flow_gluon.md`、`fit-selection.md`、
  `fit_bare/SKILL.md`）+ 34 reference-only。

## 2. 本库既有覆盖盘点

| 能力 | 现状（吸收前） | 与本轮新增的关系 |
|---|---|---|
| 胶子 `T−S` ratio 动量核 | `_matching.C_gluon_ratio` 实现旧 arXiv:2510.26425v2 式(14)+5/6·Si 项 | 新项目 PDF 在 `0<ξ<1` 多 `2(1−ξ)(1+ξ²)`；本轮新增 `gluon_ratio_kernel` 并锁定与旧核的精确差 |
| 胶子端点两圈因子 `K_g/K_H` | `_nnlo.gluon_endpoint_factor` 已有 `U/H/P`（`b₂,p₂` 与 matching_formulas 一致） | 已覆盖；新文档的 `K_g`/`K_H` 闭式与 `_nnlo` 一致，新增 `gluon_normalized_endpoint_factor` 补局域归一化 `j₁,j₂` 形式 |
| 局域短距 OPE / `Z_MS` / `ζ_eff` | 无（只有 `_nnlo.local_ratio_factor` 的 `D_Γ` 与 `_tmdextract.scheme_c0_coefficient` 旧常数 `3/2`） | **缺口**：新 `C_g^{(2)},C_Σ^{(2)}`、标量 `C_g^{(0)},C_m^{(0)}`、`D_T/D_S/D_{T−S}`、`Z_MS^{norm/abs}`、`ζ_eff` 与项目 `C_0`（常数 `8/3`）本轮适配 |
| 单态 RGR/LRR（T−S） | 无（`_nnlo` 只到有限转换因子） | **缺口**：`P̃₂,A_U,J,S_APV` 与 `Z_{T−S}^{RGR+LRR}` 本轮适配 |
| 胶子一圈匹配核（unpolar/helicity/transversity/附加投影） | 只有 `_matching._matching_kernels`（旧 Eq.14+Si）与 `C/C_gluon_ratio`；无 OPE 矩与 LO splitting | **缺口**：统一论文的坐标/动量核、`gq` 核、ratio-scheme 分母 shift、OPE 矩、LO splitting 本轮适配 |
| 两态 C3/C2 拟合 | `_ratio_fit.fit_ratio` 已有对称展开两态（共享 gap 的 2 个 z） | 部分覆盖；新增纯函数 `symmetric_two_state_ratio` 与联合 C2 有理两态模型、参数计数、能隙换算 |
| AIC 窗口与 fallback | `_bare_sumratio` 已有 Sumratio 差分的固定 Tmin、逐 cut Tmax 扫描与 replica fallback | 新增通用省略惩罚 AIC、严格物理开区间、全部连续 T 子窗、quality 平均 + 预计算 SD/raw χ²/单点诊断 fallback 选择器 |
| adjacent self ratio + physical anchor | 无 | **缺口**：`anchor_index` / `adjacent_anchor_factors` / `reconstruct_adjacent_amplitudes` 本轮适配 |
| Blending BI 异常向量筛选 | `_eigcompress.create_omega_accelerate` 已原生支持 `N_sum=[18]*5`、`N_extract=[9]*5` 与 `D_ℓ=N_eigen/2` | 缺索引筛选；新增 `bi_anomaly_indices`/`bi_kept_indices`/`filter_bi_modes` 并用契约锁定 Ω 形状/权重 |
| 夸克 hybrid RGR/LRR 全流程 | 无对应无质量夸克 RGR 演化系数；`_zr`/`_hybrid`/`_tail` 覆盖固定阶部分 | 新 skill 给出 V/A/T NLO 表与流程，但缺 γ_Γ 系数/数据，维持 reference-only |
| 前向局域夸克矩 | 无色散外算符/导数收缩管线 | `quark_moments.md` 的 κ_X 与求和差分保留 reference-only |
| 解析尾 / 线质量 / H3 | `_tail`、`_line_mass` 已在 stab54 覆盖 | 新 donghx `ioffe.py`/`fit_*` 等为批次诊断脚本，reference-only |

## 3. 吸收矩阵（关键项）

| candidate 组 | 正向价值 | 处置 | 目标 | 验证 |
|---|---|---|---|---|
| `refer/donghx/_codex/Markdown/matching_formulas.md`、`matching_formulas.pdf`、`matching_formulas_all.tex` | 统一论文的一圈坐标/动量匹配核（unpolar、helicity、transversity 及 5 个 helicity 投影/附加投影、gq 对称化）；OPE 矩与 ratio-scheme 分母 shift；LO singlet splitting；项目 note 的 `unpolar_c` ratio/direct/hybrid 核、局域短距 OPE、`ζ_eff`、`C_0` 与 T−S RGR/LRR | **adapt** | `pyqcd/renorm/_gluon_matching.py`、`pyqcd/renorm/_gluon_short_distance.py` | 15 个用例：三区域 literal、核差关系、gq 偶/奇对称、旧核交叉对照、OPE 矩/shift、splitting 求和规则、APV 高精度值、RGR/LRR 参照、局域投影与 `Z_MS`、`C_0=1.4482477` |
| `refer/sush/_codex/skills/fit_bare/{SKILL.md,references/*}`、`refer/donghx/_codex/skills/fit_bare/references/adjacent-anchor-aic.md`（及修改版 `fit_bare/SKILL.md`、`fit-selection.md`） | 严格物理时间窗、全部连续子窗、`AIC=χ²+2k+2N_omit`、公共域缺失计数、quality/fallback 选择、adjacent+anchor 商链重建、对称展开两态与联合 C2 有理两态模型、参数数与能隙换算 | **adapt** | `pyqcd/analysis/_bare_fit.py` | 9 个用例：`(7,8)/(8,10)/(9,11)` 窗边界、窗枚举、AIC/权重/NaN/稳定 softmax、4 类 fallback 行、anchor 严格分支与 telescoping 重建、两态模型与计数、能隙换算 |
| `refer/donghx/_codex/Markdown/blending.md`、`Blending_fix.py`、`refer/sush/_distillation/bi_reorder.py` | BI 区域每 10 向量子块剔除首项；C24P29/F32P30 有效维数 640/390（源汇 140/190）；`N_sum=[18]*5, N_extract=[9]*5` 的 Ω 参数 | **adapt** | `pyqcd/vertex/_eigcompress.py`（新增索引/筛选 helper；`create_omega_accelerate` 不改） | 契约：排除索引 `50,60..140`/`100,110..190`、`filter_bi_modes` 三轴语义、C24/F32 Ω 形状与 `D/9`、`D(D−1)/(9·8)`、`D_noise/n` 权重 |
| `refer/huangcl/_0xxx/renormal_tools.py` | `calc_hpert` 的胶子项目常数由旧 `5L+9`（常数 `3/2`）更新为 `5L` 常数 `16/3`（`c_0` 常数 `8/3`） | **adapt**（常数） / reference-only（脚本） | `_gluon_short_distance.gluon_short_distance_c0` | 契约校验 `C_0(0.15 fm,2 GeV,0.296)=1.4482477114698424` 与 pdf 引用的 `1.44825` |
| `refer/sush/runs/benchmark-{cpu,gpu}*.py`、`benchmark-production.py`、`benchmark-stab59-stab60.py`、两份汇总 md | 项目自己在 0.5.20–0.5.22 einsum 任务中产出的基准脚本/汇总（非外来代码） | **keep**（13 项）；xlsx（1 项）reference-only | 原位保留 `refer/sush/runs/` | 静态只读；非外来，不进入运行路径 |
| `refer/donghx/_Gradient_Flow_GluonPDF/*`（279 项：92 py、163 pdf、27 png、4 md、1 cpp） | 数据生产/拟合/Fourier 脚本与图件；关键公式已在上面适配或由 `_nnlo/_line_mass/_tail/_matching` 覆盖；`match_unpolarized_quasi_from_extrap_v2.py` 用旧常数 `3/2` | **reference-only** | — | 静态审查；不执行；大 PDF 28 MB 记 scan-truncated |
| `refer/huangcl/_0xxx/*`（34 项新脚本/配置） | 依赖外部 `/public/home/huangcl/07_pion_gluon_pdf/98_tools`、集群数据路径；Z_R/hybrid/λ 尾逻辑已由 `_zr/_hybrid/_tail` 覆盖 | **reference-only** | — | 静态审查；不执行 |
| `refer/sush/_distillation/*`（12 项，除 `bi_reorder.py`） | 依赖私有 `lqcddb`/MPI、`/nexdata` 与 BeeGFS 路径；含 `rm -rf`/`exec` 的提交脚本 | **reference-only** | — | 未执行；风险行号记录于 ledger |
| 二进制 PDF/PNG（190+）与 `matching_formulas_all.tex` 以外的 tex | 图表与文献/笔记 | **reference-only** | — | 仅哈希/静态检查，不复制进运行路径 |
| `refer/donghx/_codex/Markdown/quark_moments.md` | 前向局域夸克矩：`κ_V/κ_A/κ_T` 运动学、求和差分 `D_X`、HYP3d5 三系综生产 | **reference-only** | — | 本地无色散外矩算符/收缩管线，单独实现会形成无消费者半成品；公式留档 |
| `refer/donghx/_codex/skills/quark-pdf-hybrid-rgr-lrr/*` | 夸克 hybrid RGR+LRR 流程、V/A/T NLO `C_0` 表、PV/DGLAP 递归 | **reference-only** | — | 缺 `γ_Γ/β` 显式系数与数据；不臆造演化核；胶子 T−S RGR 已按 matching_formulas §5 适配 |
| `refer/donghx/_codex/skills/gradient-flow-quark-pdf/references/*`、`quark-pdf-bare-matrix/*`、`outlier*.md`、`submit.md`、`quark_gf_cuda_production.md`、`MATCHING_LOCAL_NORMALIZATION_AUDIT.md` | 方法学/生产/审计/异常记录 | **reference-only** | — | 相关内容由既有 `_nnlo/_line_mass/_tail/_disconnected` 与本轮模块覆盖；异常排查与运维流程仅留档 |

## 4. 改动内容

### 新增模块

1. `pyqcd/renorm/_gluon_matching.py`
   - 投影表与核：`gluon_momentum_kernel_gg/gq`、`gluon_coordinate_kernel_gg/gq`，
     支持 `unpolar`、`unpolar_c`、`unpolar_tijz`、`unpolar_zijz`、`helicity` 及
     `helicity_{tijz,tijz_minus_ijtz,zijt_plus_ijtz,zijz,tijt}`、`trans1`、`trans2`、
     `trans_zijz`；`momentum_scale_log`。
   - 项目 note 核：`gluon_ratio_kernel`（动量）、`gluon_ratio_kernel_coordinate`、
     `gluon_hybrid_kernel_addition`、`gluon_direct_kernel_delta`。
   - OPE 矩：`gluon_ope_moment_coefficients`、`gluon_ratio_moment_shift`、
     `gluon_ratio_moment_coefficients`。
   - LO 单态 splitting：`lo_splitting_function`、`lo_splitting_delta`、
     `lo_splitting_moment`（解析 plus 矩）。
   - RGR/LRR：`gluon_apv_renormalon_sum`（收敛级数 `Re E_ν(−s)`）、
     `singlet_rgr_evolution`、`rgr_natural_scale`、常量
     `APV_N_A/APV_B_R/APV_D1/APV_R_A0`。
2. `pyqcd/renorm/_gluon_short_distance.py`
   - 局域短距：`short_distance_log`、`agl_alpha_factor`、
     `gluon_local_spin2_coefficients`、`gluon_local_scalar_coefficients`、
     `gluon_local_tensor_projections`、`gluon_local_short_distance_ope`、
     `gluon_local_zms_reference`、`gluon_local_mixing_from_projection`。
   - 局域归一化端点：`gluon_normalized_endpoint_factor`、
     `gluon_unpolarized_endpoint_inverse`。
   - 项目 `C_0` 与 RGR 参照：`gluon_short_distance_c0`、
     `gluon_t_minus_s_rgr_reference`。
3. `pyqcd/analysis/_bare_fit.py`
   - `physical_t_separation_interval`、`contiguous_t_windows`、`omission_count`、
     `omission_penalized_aic`、`aic_weights`、`complex_fallback_score`、
     `select_aic_candidates`；
     `anchor_index`、`adjacent_anchor_factors`、`reconstruct_adjacent_amplitudes`；
     `symmetric_two_state_ratio`、`symmetric_two_state_parameter_count`、
     `joint_c2_rational_models`、`joint_c2_rational_parameter_count`、
     `gap_lattice_from_gev`、`gap_gev_from_lattice`。
4. `pyqcd/vertex/_eigcompress.py` 追加
   `bi_anomaly_indices`、`bi_kept_indices`、`filter_bi_modes`（未改动既有压缩
   与 `create_omega_accelerate` 实现）。

### 导出与文档

- `pyqcd/renorm/__init__.py`、`pyqcd/analysis/__init__.py`、
  `pyqcd/vertex/__init__.py` 导出新接口并同步 `__all__`。
- `pyqcd/renorm/AGENTS.md`、`pyqcd/analysis/AGENTS.md`、
  `pyqcd/vertex/AGENTS.md` 记录模块职责、来源与不变量。
- 新增契约：`pyqcd/testing/_gluon_matching_short_distance_contract.py`（15 用例）、
  `pyqcd/testing/_bare_fit_and_blending_contract.py`（9 用例），在
  `pyqcd/testing/__init__.py` 与 `pyqcd/testing/conftest.py` 注册。

## 5. 推理依据（关键物理与数学判断）

1. **`unpolar_c` 核的新旧差**：`matching_formulas.md` 的项目 note 核
   `K_note` 与统一论文附加投影 `unpolar_c` 核满足 `K_note = 2 × paper`
   （逐区、精确到 1e-15）；与旧 arXiv:2510.26425v2 式(14) 核 `C_gluon_ratio`
   在 `0<ξ<1` 相差 `2(1−ξ)(1+ξ²)`。契约在 `-1.7, 0.42, 2.3` 三点复算旧核 =
   新 `ratio + hybrid` 的对应组合，差 <1e-13，证明转写无符号/因子误植。
2. **`C_0` 常数更新**：old `c_0=(5/6)L+3/2` 来自 arXiv:2510.26425v2 Eq.(7)
   常数 3（`a_s C_A` 口径）；项目 PDF 给出 `C_{g,T−S}^{(2)}=1+a_s(5L+16)`
   （`a_s=α_s/4π`），换算 `\bar a=α_s C_A/2π` 后为 `c_0=(5/6)L+8/3`。在
   `z=0.15 fm, μ=2 GeV, α_s=0.296` 得 `1.4482477114698424`，与 note 引用的
   `1.44825` 一致。旧的 `_tmdextract.scheme_c0_coefficient` 保持不动以冻结
   历史 `quasi_tmd` 路径，新入口与之常数差 `7/6` 已写入 docstring。
3. **局域短距关系**：`C_{j,T−S}=(C_{j,T}+C_{j,S})/2` 对胶子与 singlet 系数
   都以 1e-15 验证；`D_T±D_S` 与 `D_{T−S}/D_{T+S}` 恒等式锁定
   `T_U=2ℰ/3`、`S_U=2ℬ/3` 的自旋 2 投影。`h_A^{OPE}` 的 `Y_g,Y_m` 权重为
   `Y_g/6 + 2Y_m`，与标量 OPE 表逐项一致。
4. **LO splitting 求和规则**：由解析 plus 矩得 `P_qq(0)=0`（夸克数守恒）、
   `P_gg(1)+2n_f P_qg(1)=0` 与 `P_gq(1)+P_qq(1)=0`（动量守恒），分别精确
   为 `0.0`（1e-14），独立验证了 `n_f` 权重与 δ 项符号。
5. **APV 主值和**：`Re E_ν(−s)` 用严格解析延拓级数
   `s^{ν−1}cos(π(ν−1))Γ(1−ν) − Σ s^n/[n!(1−ν+n)]` 计算；在 `α_s=0.296、
   0.29812517844614284、0.5` 与高精度参考值差 `<1e-12`。`r_A0=N_A(1+d1)=
   1.023482638888889`。
6. **`K_g/K_H` 与局域归一化**：`b1=C_A L_f`、`b2/p2` 沿用 `_nnlo` 两圈闭式；
   `gluon_normalized_endpoint_factor(j1,j2)` 是 `K_g·ζ_eff` 的严格乘积，
   `j1=j2=0` 时与 `_nnlo.gluon_endpoint_factor('U')` 逐位一致（1e-13 内），
   确认新模块与既有两圈实现的同一套约定。
7. **AIC 与 fallback**：省略惩罚固定为 `2k+2N_omit`，公共域是“最松 cut 的
   完整可用 T 窗”；`N_omit=N_common−N_data` 按 SVD 前实数观测计数。
   逐行选择顺序为 quality 加权平均 → 最小预计算统计 SD（平手 raw χ²、
   再按注册顺序）→ 最小 raw χ²（优先正 dof）→ 登记单点诊断 → `NaN`，
   与 fit_bare 契约逐条对应；复数 fallback 用 `sqrt(SD_Re²+SD_Im²)`。
8. **Anchor 分支**：`n_* = max{n : n a < z_cut}` 严格小于，阈值点归固定锚
   分支；`n ≤ n_*` 用 `R_n/R_{n−1}`，`n > n_*` 用 `R_n/R_{n_*}`。契约验证
   在原始比值无噪声时重建 `M_n` 与原复数比值逐位相等（`n=4` 处使用
   `R_4/R_2` 而非相邻 `R_4/R_3`）。
9. **Blending BI 规则**：默认 5 组 × 20 向量、每 10 向量子块剔除首项得
   `excluded={50,60,…,140}`（C24P29，`N_eff=640`）与
   `{100,110,…,190}`（F32P30，`N_eff=390`；源汇轴 `200/100→190`）。
   `create_omega_accelerate` 的 `D_ℓ=N_eigen/2` 子块权重（`D/9`、`D(D−1)/(9·8)`）
   与 noise 权重 `D_noise/N_noise`（39522/500、96104/200）经契约锁定，
   说明既有 Ω 实现可直接承接修正后的基底参数。

## 6. 验证结果

- 新契约单跑：
  - `python3 -B -m pyqcd.testing._gluon_matching_short_distance_contract`
    → `Ran 15 tests ... OK`；
  - `python3 -B -m pyqcd.testing._bare_fit_and_blending_contract`
    → `Ran 9 tests ... OK`。
- 全量回归：`python -B -m pyqcd.testing` → **162 passed, 1 skipped, 6 failed**
  （日志保存于 `data/tmp/absorb_full_tests.log`）。6 个失败均为既有/环境基线，
  与本次改动无关：
  - `test_renorm_default_golden_contracts`：在干净 `9c98d9cb` 快照（`git archive`
    解到 `data/tmp/pyqcd_base_9c98`，未含本次任何文件）上复跑得到完全相同的
    5 个子失败和逐位偏差（max |Δ|=3.24e-12，相对 3.1e-13），证明是既有数值基线
    漂移（不在 `pyqcd.einsum`），非本轮引入；
  - 其余 5 项为 einsum 环境项：`test_einsum_low_high_contracts`、
    `test_einsum_mixed_contracts`、`test_einsum_tune_equivalence_contracts`、
    `test_einsum_tune_modes_contracts`、`test_einsum_tune_report_contracts`
    （`KernelUnavailableError: 强制内核 low ... kupl_dedicated returned status 1` /
    native kupl unavailable；本轮未改 `pyqcd/einsum`）；
  - skipped 1 项：`test_pipeline_runtime_failure_contracts`（缺 LaTeX `physics.sty`）。
  本轮新增的两个契约（15 + 9 用例）均通过，包含在 162 个 passed 中。
- 结构/格式检查：
  - `bash skills/form/scripts/form-audit.sh --root . --strict --quiet`
    → `PASS form-audit(pyqcd): registered exceptions=18 unexpected=0`（rc=0）；
  - `python3 -B -m py_compile` 新增/修改文件 → rc=0；
  - `git diff --check` → 无输出（0 冲突标记/行尾空白）；
  - 新增 refer 代码仅做 `ast.parse` 静态语法检查（147/147 py 可解析，
    shell `bash -n` 与 yaml 解析均通过；未执行）。
- `refer/` 工作树未改动；未新增大于 10,000,000 字节的待提交文件；
  临时清单/账本位于被忽略的 `data/runs/absorb/20261225-044807/`。

## 7. 遗留与后续

- **未适配项**：`quark_moments.md`（前向局域夸克矩算符/运动学，缺本地管线）、
  `quark-pdf-hybrid-rgr-lrr` 的夸克 RGR+LRR 全流程（缺 γ_Γ/β 显式系数与数据）、
  `MATCHING_LOCAL_NORMALIZATION_AUDIT.md` 中局域混合系数 `j₁,j₂` 的数值输入
  （仅实现显式公式入口）。
- **依赖边界**：`refer/donghx/_Gradient_Flow_GluonPDF` 与 `huangcl/_0xxx` 的
  脚本依赖集群 NPZ/外部 `/98_tools`，本轮只静态阅读，未验证其运行结果。
- **历史约定**：`_tmdextract.scheme_c0_coefficient` 的旧常数 `3/2` 为冻结
  历史路径保留；新 `gluon_short_distance_c0` 采用项目 PDF 常数 `8/3`，两者
  不可混用于同一张表。
- `all_stages_numbered.pdf`（28,468,611 bytes）仍为只读参考；若需完整解码其
  30+ 页内容须另行处理，不纳入代码吸收。
