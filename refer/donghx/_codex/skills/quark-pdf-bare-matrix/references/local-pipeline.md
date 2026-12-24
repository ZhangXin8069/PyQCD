# 本地生产、投影和 ratio 数据

以下项目内路径相对于 `/public/group/lqcd/donghx/Diagram_GluonPDF`。查拟合入口时转到 [拟合与重建](fit-selection.md)。

## Connected 收缩和原始输入

计算使用 `/public/group/lqcd/donghx/Strange_PDF/Conneted_Diagram_final` 下的已有 distillation 收缩。C24P29、E32P29、F32P30 的对应实现为 `Calc_L24x72_new3.py`、`L32x64/Calc_L32x64_new3.py` 和 `L32x96/Calc_L32x96.py`。实际原始文件根、compact/raw 路由、组态与动量由 `Fit_SKILL/C3_Ratio_Bootstrap/configs/ensembles.json` 决定。当前配置读同源 HYP3D5 的 `C3_current_spin_compact_tau`，L32x96 还可读兼容 full-time raw。收缩保留两个直 Wilson-line 分支及电流自旋指标，投影阶段再根据动量方向施加 \(\Gamma\) 与核子极化子。原输出 `corr_3pt_u`、`corr_3pt_d` 和两点函数可按保存的轴标签核查；向量/传播子配对及 stochastic 权重以对应生产脚本为准。

| Ensemble | \(a\) (fm) | \(N_{\rm cfg}\) | 已登记 \(T/a\) | \(z/a\) | 文件名里的源汇 Nev |
|---|---:|---:|---|---|---:|
| C24P29 / L24x72 | 0.1050 | 199 | 2–12 | 0–15 | 150 |
| E32P29 / L32x64 | 0.0897 | 425 | 5–10 | 0–20 | 200 |
| F32P30 / L32x96 | 0.0775 | 194 | 5–12 | 0–20 | 200 |

F32P30 的 connected 脚本用 400 维 current VdV 和 \(400\times{\rm Nev}_{\rm src}\) perambulator 切片，默认 \({\rm Nev}_{\rm src}=200\)。本征矢文件的总维数、current 子空间和输出文件名中的源汇 Nev 是三个不同的量。L24x72 与 L32x96 的历史组态排除按配置保留。三套当前投影都存 \(P=0,3,4,5,6\) 的轴向动量，\(P=0\) 三个方向标签标识算符方向。新的动量或 \(\Gamma\) 走独立产物，先核对原生覆盖与元数据。

## 投影文件与读数

- `Fit_SKILL/C3_Ratio_Bootstrap/c3ratio/project.py` 写入 `Fit_SKILL/artifacts/c3_ratio_v3/<ensemble>/C3_observables/<conf>/`。以 completion SHA256 核对 `c3_projected_*.npz`。其中 `c3_{u,d,u_minus_d}_avg` 是逐组态源平均，轴为 `(channel,vdv_sign,mom,delta_z,tau)`。`tau` 从 0 到该文件的 \(T/a\)；从 full-time 格式读取时依源位置按模 \(N_t\) 转换。`c2_nopol_source_mean` 的轴只有 `mom`。两阶段索引 `c2[ipol][:,tsrc,tsink]` 保持 \((N_{\rm mom},)\)；v2 的 `c2[ipol,:,tsrc,tsink]` 会把高级索引轴移到前面而平均掉动量。旧 `bare_matrix_fit_v1` 同样仅作追溯。
- `Fit_SKILL/C3_Ratio_Bootstrap/examples/L32x96_unpolarized_ud/read_correlators.py` 支持三套 ensemble、文件内任意已存动量，如 `--ensemble L24x72 --configuration 10000 --tsep 8 --momentum Pp3_y --z 4 --tau 4`。默认校验哈希。文件内动量向量为 `(pz,py,px)`。在该示例的 README 查读取函数和轴定义。

## Configuration bootstrap 与 ratio

`c3ratio/ratio.py` 先在同一配置索引上分别平均源平均 \(C_3,C_2\)，再逐方向做复 \(C_3/C_2\)，作 VDV 偶奇分解、odd 负动量对齐和方向平均。`estimator_id=post_ratio_six_direction_vdv_average_v1`。旧 `Ratio_BS/Save_Ratio_BS.py` 的先方向平均再相除是另一个估计量。比较时固定共同组态、\(T\)、投影、分母取法和实际 bootstrap 索引，并检查旧 C2 是否有换轴错误。

- `Fit_SKILL/artifacts/c3_ratio_v4/<ensemble>/ratios/` 中偶、奇 ratio 分文件保存。`ratio_boot` 的轴是 `(boot,pabs,delta_z,tsep,tau)`；`ratio_original` 少第一轴。`valid_tau_mask` 为 `(tsep,tau)`；`ratio_valid_mask` 为 `(pabs,delta_z,tsep,tau)`。先核对偶奇文件的组态、索引、坐标和掩码，再组合 `even.real + 1j*odd.imag`。原始 `ratio_v4` 会将分母被质量门拒绝的点置 NaN。部分派生快照分别保存 finite 与 strict mask，可以用于诊断，须记录使用哪种掩码。
- bootstrap 默认 iid resample size \(N_{\rm cfg}\)，索引矩阵形状为 `(Nboot,Nconf)`。CLI 历史默认 1500。近期 HYP 常数和 AIC 案例用 2000、seed 1115，也有 1000 与前 100 行的诊断档案。不同批次读取实际计数及索引。若需要补齐某个 \(T\) 的派生 ratio，从哈希核验的 v3 同配置、同投影和同索引重建，同时用已有重叠片检验逐行一致性并写出新快照。
- 分母诊断保留逐方向 \(C_2\) 的有限率、复数 SNR、模长低分位和实际使用的掩码。`--allow-quality-failures` 和 `--allow-pending-transversity` 允许交付带诊断标记的产物。较大 \(P,T\) 下应核对所有注册方向，缺方向会改变估计量。

从 `Fit_SKILL/C3_Ratio_Bootstrap` 检查配置和投影。以下是新目录的 2000 副本例子，动量和 \(T\) 选择按实际任务及参数能力调整。

~~~bash
python -B run.py show-config --ensemble L32x64
python -B run.py validate-conventions --ensemble L32x64
python -B run.py audit-inputs --ensemble L32x64
python -B run.py bootstrap --ensemble L32x64 --channels unpolarized \
  --flavors u_minus_d --nboot 2000 --seed 1115 --c2-mode complex \
  --output-root /tmp/quark_ratio_L32x64_N2000
python -B -m unittest discover -s tests -v
~~~

产生新 C3 投影可按 README 用 `project-one` 做单组态检查，再按请求走 `project-all` 或已登记的 Slurm 生产。核查源码、哈希与 `afterok` 依赖。问题定位优先用读取示例及 `direction-check`，涉及作业提交时沿用用户指定的资源。

## 裸量文件的轴及交接

| 产物类型 | 样本轴 |
|---|---|
| `bare_matrix_fit_v3` 的 2026-09-01 Ratio/Sumratio | fit 通常为 `(component,boot,pabs,delta_z)`；comparison v1.1.0 起配对差为 `(boot,component,pabs,delta_z)` |
| Sumratio difference AIC06 fallback v2 | `M_boot` / `M_boot_filled` 为 `(boot,component,pabs,delta_z)`；分别核对 accepted/filled 状态 |
| 近期逐 \(P\) 的常数、adjacent AIC 及两态 | 复数 `M_boot` 常为 `(bootstrap,z)`，信号 `R_boot` 常为 `(bootstrap,z,T,tau)`；AIC 权重 `(bootstrap,z,candidate)`，个别逐候选表首行另存中心 |

从 metadata、README 和实际数组核对轴。近期 AIC 的 `normalized_shape_boot` 等于同一动量 `M_boot / M_boot[:, :1].real`。某些固定窗 `H0_boot` 也表示这种逐动量的形状，其在 \(P=0\) 时才对应重整化的零动量参考形状。保留 `M_selected` / `M_center`、`M_bootstrap_mean` 或 `M_mean` 的定义与区别，以及局域点、实际 anchor、\(z_{\rm fm},P_z,\lambda\)、质量、fallback 和分母标记。对接 hybrid 时提供 \(P_z=0\) 的原始局域裸荷、参考态 shape 和同 ensemble 的有限动量样本。

