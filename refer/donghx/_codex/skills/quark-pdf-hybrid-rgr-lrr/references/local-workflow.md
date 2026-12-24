# 本地入口与数据契约

## 路径和输入

项目根目录为 `/public/group/lqcd/donghx/Diagram_GluonPDF`，下文的 `BASE` 为其 `Quark_PDF/Constant_Anchor075_P34_AllStages_20261122`。详细理论、尺度比较和本地笔记见 [hybrid_renormalization.md](/public/home/donghx/.codex/Markdown/hybrid_renormalization.md) 第 15–17 节。Wilson-line 减除的对照见 [linear_devergence.md](/public/home/donghx/.codex/Markdown/linear_devergence.md)。

| Ensemble | 目录常用别名 | \(a\) (fm) | \(N_s\) |
|---|---|---:|---:|
| C24P29 | L24x72 | 0.1050 | 24 |
| E32P29 | L32x64 | 0.0897 | 32 |
| F32P30 | L32x96 | 0.0775 | 32 |

优先从用户指定或已核验产物接续。核对 `manifest.json`、`*.receipt.json` 或 `*.npz.done.json` 中的输入哈希、组态顺序、`boot_indices` 和 `bootstrap_original_row_ids`。`M_boot` 通常是复数的原始裸矩阵元；`H0_boot` 或 `normalized_shape_boot` 的含义随批次变化，使用前核对其分母。只有重新拟合裸量时才回到 ratio 与 AIC。记录参考态与有限动量是否来自不同的时间窗或裸量方案。

## 已跑通的例子

### Unpolarized/vector 与 transversity/tensor 的 AIC 案例

`BASE/AIC_RGR_LRR_P345_Lightcone_20261201/README.md` 是三 ensemble、两通道 \(u-d\)、\(P=3,4,5\) 的全套下游说明。这个例子使用 2000 条逐样本配对数据，\(\mu_{\rm ref}=\mu_F=2\,\mathrm{GeV}\)，\(z_1=0.225\,\mathrm{fm}\)，\(z_s=0.25\,\mathrm{fm}\)。下游输入如下。

| 阶段 | 相对于 `BASE` 的入口 |
|---|---|
| Vector \(P=0\) 与 \(Z_R\) | `06_renorm_RGR_LRR/README.md` 说明 `prepare.py`、`fit_zr.py`、`finalize.py`、`verify.py` 的基线链。相对 WL 约束和短距窗口复现见 `06_renorm_RGR_LRR/m0_window_scan_WL/README.md`，主程序为该目录的 `fit.py`。 |
| Vector 有限动量 AIC 裸量及 hybrid | `Lambda_Hybrid_AIC_RGR_LRR_vs_CT18_Pseudodata_20261201/run.py` 核对并读取已存 AIC 裸量、旧 \(P=0\) 参考态和对应因子，输出 `data/<ensemble_id>_P<n>.npz`。 |
| Tensor \(P=0\) 与 \(Z_R\) | `Transversity_UD_RGR_LRR_P345_JAM_20261130/renorm.py` 用 tensor 短距系数独立重拟。该目录的 README 给出从既有裸量及支持文件起步的顺序。 |
| Tensor 有限动量 AIC 裸量及 hybrid | `Transversity_UD_AIC_RGR_LRR_P345_JAM_20261201/bare.py` 与 `hybrid.py`，输出 `02_hybrid/data/<lattice_name>/P<n>.npz`。使用前者仅在需要重建 AIC 裸量时。 |
| 两通道尾部、Fourier、matching 与出图 | `AIC_RGR_LRR_P345_Lightcone_20261201/compute.py --workers 4`，随后 `plots.py`。该入口读取上述坐标样本，输出 `<channel>/<ensemble_id>/P<n>_tail_quasi.npz` 和 `P<n>_lightcone.npz`。 |

完整复现先阅读各目录 README 的依赖，再按阶段执行。可使用 `/public/home/donghx/AnaConda/bin/python -B`，设置 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1` 和可写的 `MPLCONFIGDIR`。归档脚本有按 `__file__` 定位的固定输入、输出目录和通道常量。复用现有数据可直接读 NPZ；新批次或只需部分动量时，从相应模块复用函数，显式配置任务和输出目录。在改 \(\mu_F\) 时核对函数是否接受目标尺度，当前 AIC 入口与 tensor evolution 的 `rows` 固定 2 GeV。

已有 AIC 裸量示例为 \(0.65<T<0.90\) fm，adjacent self ratio 加 0.60 fm 物理 anchor，cut 2/3/4 参与 AIC。vector 的裸量入口和 F32 的个别来源记录在 `Lambda_Hybrid_AIC_RGR_LRR_vs_CT18_Pseudodata_20261201/manifest.json`。这些范围是案例参数，可依用户指定更改。AIC hybrid 复用了各自既有 \(P=0\) 和局域荷，有限动量 AIC 设置的改变无需重拟同一份 \(P=0\) 因子。

### 同窗对照、能标扫描与其他入口

- **Vector 的 NLO 与 RGR+LRR 配对比较。** `06_renorm_RGR_LRR/Lambda_NLO_vs_RGR_LRR_Matched_z1_225_20261124/` 保存同一 \(z_1\) 的输入，区分 `WL` 和 `free`。在下游目录 `06_renorm_RGR_LRR/Matched_z1_225_Unpolarized_UD_Lightcone_20261124/` 先 `fourier.py`，再 `matching.py` 和 `plots.py`。若复用 matching 实现，以 AIC 和尺度扫描的正负半轴分别 Fourier 的写法为准。
- **只改变输出 \(\mu_F\)。** Vector 的 `06_renorm_RGR_LRR/RGR_LRR_ScaleScan_1_2_4GeV_20261124/compute.py` 是从同一坐标输入做 \(1,2,4\) GeV 的例子。`rgr.evolution_rows(..., mu_target=...)` 显式指定目标。超出 LHAPDF 网格覆盖的尺度比较需单独标注。**改变坐标 \(\mu_{\rm ref}\)** 的例子位于 `06_renorm_RGR_LRR/MuRef4GeV_20261125/`，先 `refit.py`，再 `lightcone.py`，最后 `plot.py`。
- **通用数值模块。** `all_pdf_pipeline/tail_core.py` 的 `fit_tail`、`stitched`，`all_pdf_pipeline/match.py` 的 `fourier`，`all_pdf_pipeline/matching_physics.py` 的 `matching_matrix`。Vector 重求和用同窗下游目录的 `rgr.py`；tensor 用 `Transversity_UD_RGR_LRR_P345_JAM_20261130/downstream.py` 的 `operator` 和同目录 `tensor_evolution.py`。旧 tensor 链的最终 NLO DGLAP 结果由 `rematch_nlo.py` 写出。
- **固定阶及其他通道。** `05_matching/README.md` 和 `all_pdf_pipeline/README.md` 有现成的九种 connected PDF 固定阶 NLO 入口，用于核对其他极化、flavor、局域荷和数组约定。先确认新通道所需的 RGR/演化和正负 \(x\) 约定。
- **连续与无穷动量。** 已匹配共同 \(\mu_F\) 的两通道 \(u-d\) 可按 `AIC_Continuum_InfiniteMomentum_P345_20261202/README.md` 接续。该例 C24P29 取 \(P=3,4\)，另两套取 \(P=3,4,5\)，用论文的 \(a^2,P_z^{-2},a^2P_z^2\) 参数化，省略 \(m_\pi\) 项。[arXiv:2208.08008v2](https://arxiv.org/abs/2208.08008v2)

## AIC 下游数据形状

| 产物 | 字段及含义 |
|---|---|
| 坐标 hybrid | `hybrid_shape_boot[bootstrap,native_z]`、`lambda_native`、`z_fm`、`pz_GeV`、`z1_fm`、`zs_fm`；`mu_GeV` 为坐标 \(\mu_{\rm ref}\)。保存 local charge、裸量质量、弱分母及 `ZR_extension_mask`。 |
| `P<n>_tail_quasi.npz` | `H_native_boot` 和 `H_extended_boot` 为 `(bootstrap,lambda)`，各用自己的网格。`quasi_boot` 为 `(cutoff,bootstrap,x_quasi)`。`fit_json`、`tail_bound_hit`、`replica_success` 标记尾部状态。 |
| `P<n>_lightcone.npz` | `normalized_boot`、`restored_boot` 为 `(bootstrap,x)`；`normalized_cutoff_boot` 为 `(cutoff,bootstrap,x)`，截断值由 `lambda_cutoffs` 给出。`charge_boot` 长度为样本数，核对 `restored_boot == normalized_boot * charge_boot[:,None]`。`mu_GeV` 为 \(\mu_F\)。 |
| 匹配尺度及外部比较 | 该 AIC 产物的 `scale_mu_h_absx` 和 `unregulated_scale_min_mask` 对应有符号 `x`；旧批次可能按正 `abs(x)` 保存尺度，读入时核对长度。外部参照由该案例 `plots.py` 的 `load_references` 核对哈希与成员。 |

`numpy.load(path, allow_pickle=False)` 读取。对齐上游和下游的原始行号与成功掩码，配对比较取逐样本交集，按其有效行数报告。归档 AIC 两通道 \(Z_R\) 未通过拟合质量门。Tensor 的三个 \(P=3\) 及 F32P30 \(P=4\) 尾部 \(Q<10^{-6}\)。归档 tensor 投影相对符号尚待核验，E32P29 的固定 \(Z_T\) 的方案和能标尚待确认。按任务保留各产物原标记；数值复现、统计诊断与能否作为物理结果分别报告。
