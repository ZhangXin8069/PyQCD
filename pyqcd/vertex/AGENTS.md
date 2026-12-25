# AGENTS.md — pyqcd/vertex

VdV/VVV 顶点构造与相位因子（动量涂抹蒸馏用）；本征模压缩
（`_eigcompress.py`，整合 refer/sush lqcddb vector_creator：内积/正交检查/
归一化/Gram–Schmidt/create_noise + compress_matrix_V1 求和压缩（reshape 快速
路径）/V2 随机抽取/V3 正交投影/V4 Z_N 噪声，seed 可复现跨后端一致；
特征向量布局 (Nev,Nz,Ny,Nx,Nc)；`create_omega_accelerate` Ω 加速权重张量
（exact/块/noise 分区，dim=2/3，conserved/normal——对照 lqcddb 原版实跑
真值逐位一致；契约要求 N_eigen/N_sum/N_extract 三元组））。

Blending BI 异常向量筛选（吸收 refer 20261225 的 blending.md §5 / Blending_fix.py）：
`bi_anomaly_indices(exact)`（5 组×20 向量中每个 10 向量子块首项：C24P29 `50,60..140`；
F32P30 `100,110..190`）、`bi_kept_indices(n_total, exact)`（650/50→640、400/100→390、
源汇 200/100→190）、`filter_bi_modes(data, kind, exact)`（vector 轴 -5 或 0、peram
(-2,-1)、gen -1）；`create_omega_accelerate` 已原生支持新 `N_sum=[18]*5`、
`N_extract=[9]*5` 参数（C24P29→`(640,640)`、F32P30→`(390,390)`），契约
`pyqcd/testing/_bare_fit_and_blending_contract.py` 锁定其权重与形状。
