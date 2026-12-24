# F32P30 异常两点函数记录

F32P30（$32^3\times96$）的 conf26600 在 `momsmear-2x` 下，`Cg5g4` 的 $P_x=-2,-3,-4,-5,-6$ 五档 C2 幅度异常。使用同批输入重算后，$t_{\rm sep}=2$–32 的时间覆盖完整，非极化及三种极化投影均与重算的 $2\times2$ contraction 一致。非极化峰值 $\max|C_2|$ 仍为 $6.24\times10^{87}$ 至 $2.10\times10^{88}$。同组态负 $y$ 方向对应动量的峰值为 $2.46\times10^{-4}$ 至 $4.93\times10^{-3}$。Slurm 作业 `4211308` 因幅度验收失败而标为 `FAILED`。[初次排查](/public/home/donghx/.codex/Markdown/outlier_2pt.md) · [重算日志](/public/group/lqcd/donghx/2pt_gpu_new/outlier_2pt_20261218/logs/F32P30_C2_conf26600_retry_4211308.out)

在 conf26600 的 `mz0_my0_mx2` perambulator 中，$t_{\rm src}=93$、$t_{\rm sink}=21,22$ 的四个源自旋输入文件均发现 $10^{43}$ 量级的元素。相同时间块在相邻组态 conf26550 的同方向输入、以及 conf26600 的负 $y$ 方向输入中约为 $10^{-2}$。恢复该组态前，需修复或重算这批负 $x$ 方向的 perambulator，再对 C2 幅度验收。[异常 perambulator 输入目录](/nexdata/sunpeng/mom_smear_perambulators/beta6.41_mu-0.2295_ms-0.2050_L32x96/output_dir_data/mz0_my0_mx2/26600)

为防止后续误用，按组态清理 conf26600 的 C2 产物。范围涵盖主结果目录中的零相位和六个动量涂抹方向，以及作业 `4211308` 的重算产物。上述异常诊断针对 `momsmear-2x` 的五档动量。[主结果目录](/public/group/lqcd/donghx/2pt_Result/beta6.41_mu-0.2295_ms-0.2050_L32x96) · [重算目录](/public/group/lqcd/donghx/2pt_gpu_new/outlier_2pt_20261218/F32P30/4211308)
