# Quark gradient flow 的 CUDA 生产实现

2026-12-08。覆盖当前大流半径生产批次 C24P29、E32P29、F32P30，使用同一入口 `launch.py ENSEMBLE TASK`。入口按 ensemble 加载已冻结的 manifest、原始输入路径、流积分和算符约定。生产文件从原批次目录读写，使用原任务锁和完成回执，因此续算能跳过已通过校验的组态与源汇组合。

| Ensemble | 格子 | 流化模 | 源汇模 | 线长数 | $P_z$ 的整数编号 |
|---|---|---:|---:|---:|---|
| C24P29 | $24^3\times72$ | 650 | 150 | 16 | ±3、±4、±5 |
| E32P29 | $32^3\times64$ | 400 | 200 | 21 | ±3、±4、±5、±6 |
| F32P30 | $32^3\times96$ | 400 | 200 | 21 | ±3、±4、±5 |

[生产入口](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_optimized_production_20261208/launch.py) · [ensemble 设置](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_optimized_production_20261208/settings.py)

## 流化本征矢和 I/O

- 四张卡各启一个独立进程。原始时间按步长 4 分配，QUDA 用四维 thin-link Wilson flow 和费米子 APBC。每批最多 32 模，只上传单个原始时间面并在 GPU 铺设奇偶布局。C24P29 的最后两个模式以零填充到一个四自旋块。
- 在 GPU 上保留全部时间的平方范数检查，只回传范数和选定插入时刻的 complex64 时间片。每个原始时间的窗外份额、时间片哈希和 QUDA 来源按原批次格式记录。流化基写入原批次的共享目录供续算使用。四卡基准的优化试验另测了把流化基写入节点本地临时盘的效果。
- 按四个插入时刻的待算组合合并 perambulator 文件与内部时间索引，只读取所需模数。节点本地的裁剪文件由四个收缩进程共享，任务结束后清理。按端点生成和缓存 VVV，C2、C3 共用。各动量一次投影，颜色反对称由同一个有序颜色乘积的轴置换得到。

[流化基生成](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_optimized_production_20261208/basis.py) · [暂存与收缩](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_optimized_production_20261208/correlators.py)

## CUDA 收缩

固定流时间及插入时刻，带 B 权重的正向顶点只构造一次。对 $z>0$，反向顶点由交换两个原始时间指标、转置本征矢指标并取复共轭恢复。$z=0$ 保留各有序时间对的原 complex64 乘法。内核在打包到 complex128 GEMM 布局时恢复两个线方向，B 权重施加一次。

按 $t_{\rm sink}$ 分组，63 个源汇组合只有 13 个汇端时间。每组缓存一份 $H=JA$。将源端腿 $B$ 乘入 $H$ 后，六个带符号 Wick 项共用所得插入张量。cuBLAS 用 complex128 执行收缩。按阶段错开旁观夸克、插入张量和布局转换工作区。C2 逐组对照完整旋量，C24P29 和 F32P30 在各插入时刻对一个组合额外检查显式原始时间求和及六个 Wick 项。已保存的结果继续通过原批次的 NPZ reader、散列和回执校验。

[CUDA 张量收缩](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_cuda_contraction_20261208/cuda_contractions.py) · [压缩顶点与汇端复用](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_cuda_F32P30_reuse_20261208/reuse.py)

## 实测范围

- C24P29 单卡测试 4145386 的 C3 收缩从 16.698 秒降到 5.616 秒。VVV 从 3.002 秒降到 0.0625 秒。
- F32P30 单卡 63 组复测 4145841 将收缩从 576.84 秒降到 340.34 秒。压缩 $J$ 的常驻量为 13.24 GiB，收缩采样峰值 49.70 GiB。对原生产数据的最大相对 $L_2$ 差为 $7.34\times10^{-12}$。
- F32P30 四卡基准为 4146103 和 4146104，CPU 汇总为 4146112。两版各重算 conf10000 的一个物理流半径、70 个原始时间和 252 组 C2/C3。已测得 74 份裁剪输入共 55.54 GiB，暂存 390.05 秒。四卡整组态加速比由上述两作业完成后汇总。

[单卡记录](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_cuda_F32P30_reuse_20261208/README.md) · [四卡计时口径和进度](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_cuda_F32P30_four_gpu_20261208/README.md)

## 上线前数值验证

各 ensemble 用已完成的 conf10000、$r_f=0.2498753$ fm 对照流化基及一个源汇组合的生产数据。C24P29 也比较了 650 个模式中的末尾两个填充模式。下表为已保存 C2、C3、六个 Wick 项和适用的通道投影的最大相对 $L_2$ 差。

| Ensemble | Slurm 作业 | 最大相对 $L_2$ 差 | 结果 |
|---|---:|---:|---|
| C24P29 | 4146958 | $1.38\times10^{-11}$ | PASS |
| E32P29 | 4146841 | $1.68\times10^{-12}$ | PASS |
| F32P30 | 4146959 | $1.37\times10^{-12}$ | PASS |

C24P29 首次测试 4146840 对中间张量 $H$ 额外应用了峰值归一化误差判据。复测时中间张量和 Wick 项的代数对照恢复原生产的相对 $L_2$ 阈值 $2\times10^{-10}$，与已保存关联函数的对照仍同时检查相对 $L_2$ 和峰值归一化误差。F32P30 首次测试 4146842 在同一进程运行两个阶段，残留 QUDA 分配导致收缩阶段显存不足。复测按生产流程将流化基和收缩放在独立进程中，各自释放显存。

## 生产接入和续算

从优化生产目录提交 `jobs/run.slurm ENSEMBLE`。脚本按 ensemble 和 Slurm 数组编号从 `jobs/tasks.tsv` 读取任务。表中任务编号来自对应 ensemble 的 `manifest.json`，后两列记录组态和物理流半径，便于提交前核对。节点需提供四张 80 GB GPU。当前批次使用 na100-ins、预约 donghx_250、8 CPU 核和 240 GiB 主机内存，排除 gpu025、gpu028。启动时校验选定源码和输入清单的 SHA-256。

流化基和关联函数继续写入相应 ensemble 的原目录。每个组态与流半径使用同一个任务锁。续算读取已有产物及回执，生成缺失项并验收四个插入时刻的全部 252 个源汇组合。Slurm 日志在优化生产目录的 `logs/`，各 GPU 进程日志在 `runs/<作业ID>/`，完成回执在 `done/`。

此次迁移覆盖 F32P30 在 $r_f=0.2406904$ 和 $0.2498753$ fm 的 19 个组态与流半径组合。9 个来自此前取消的 `4123744_4` 中尚未轮到的任务，10 个来自尚未启动的 `4123744_5`。历史补算留下的 2,431 个 C2/C3 回执继续复用。已启动后被取消的 conf10600、$r_f=0.2498753$ fm（任务 13）另有 12 份流化基回执，本次清单从任务 14 开始。C24P29 和 E32P29 此次没有排队待替换的生产分片。

[Slurm 入口](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_optimized_production_20261208/jobs/run.slurm) · [提交清单](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_optimized_production_20261208/jobs/tasks.tsv) · [迁移前回执盘点](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_optimized_production_20261208/jobs/input_snapshot.json)

12 月 8 日 15:43 CST，旧分片 `4123744_5` 已取消，优化数组 `4146873_[4-5]` 已解除暂挂。`4146873_4` 在 gpu029 运行，`4146873_5` 等待 GPU 资源。原前 50 个组态的 CPU 审计 `4123746` 已加入新数组依赖，完成后会检查逐流半径覆盖率和输出回执。

15:47 CST，首个生产任务 conf10700、$r_f=0.2406904$ fm 已通过验收。该任务复用 247 个源汇组合，新算余下 5 个，并对 252 个组合逐项检查。优化目录的完成回执与原生产目录的同名回执一致。

[提交回执](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_optimized_production_20261208/jobs/submission_4146873.json) · [首个生产任务回执](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_optimized_production_20261208/done/F32P30_task14.json)

## L64x128 C2 的 CUDA 优化

2026-12-09。此节记录 L64x128、Cg5g4、$N_{\rm ev}=300$ 的两点函数实现与验证。当前生产任务通过 `new_confs_cuda_20261208/worker.py` 调用冻结的原核心，并在运行时将 `vvv_from_eigenvectors` 替换为 CUDA 有序颜色实现。物理算符、Fourier 相位、complex128 精度和外部正宇称二维旋量保持原有定义。任务仍用 `fused2` 的 direct/exchange contraction 和显式 `opt_einsum` DP 路径。

[CUDA 试验代码](/public/group/lqcd/donghx/2pt_gpu_new/L64x128/cuda_pilot_20261208/cuda_2pt.py) · [生产 worker](/public/group/lqcd/donghx/2pt_gpu_new/L64x128/new_confs_cuda_20261208/worker.py) · [GPU 基准记录](/public/group/lqcd/donghx/2pt_gpu_new/L64x128/cuda_pilot_20261208/results/benchmark_4148937.json)

### 有序颜色 VVV

空间颜色顶点写为

$$T_{abc}(p)=\sum_x e^{-2\pi i p\cdot x/L}V_{a0}(x)V_{b1}(x)V_{c2}(x).$$

原来的 epsilon 颜色反对称和可由同一个有序乘积的六个模指标置换恢复：

$$W_{abc}=T_{abc}+T_{cab}+T_{bca}-T_{acb}-T_{cba}-T_{bac}.$$

这条恒等式不需要复共轭，也没有 $1/6$ 因子。旧 VVV 内核对每个空间 slab 构造三个颜色 cross-product，并执行三次 complex128 GEMM。新内核将 eigenvector 排为颜色优先的连续 slab，计算 $V_{a0}V_{b1}$，乘入 Fourier phase 后整理成 $[N_{\rm ev}^2,N_{\rm site}]$ 矩阵，与 $V_{c2}^{T}$ 做一次 cuBLAS complex128 GEMM，累加得到 $T$。CuPy elementwise kernel 随后执行六项带符号置换。分块大小仍由 `x_block` 控制，避免创建覆盖整个空间体积的 $N_{\rm ev}^2\times L^3$ 临时量。

在 $L=64$、$N_{\rm ev}=300$、`x_block=1` 时，单个 pair 临时矩阵约为 $5.5$ GiB。调大 block 会按空间 slab 数线性增加该临时量，实际调优需同时记录峰值显存和 kernel 时间。

### 多动量共享平面原型

对同一坐标轴的多个动量，可先对垂直该轴的每个平面计算共同的颜色乘积，再将不同 Fourier phase 应用于各动量累加器。`vvv_axis_batch` 已实现此路径，当前仅作为独立原型，生产 worker 仍逐动量调用有序颜色 VVV。原型会将 eigenvector 按轴连续打包，生产接入前需评估额外重排副本的显存占用。

### 数值和计时

GPU 作业 4148937 在 A100 40 GB 上用 conf1020、源时刻 0 和 127、$dt=5$、$P_y=2,4$、complex128 完成检查。计时包含 GPU 同步边界，排除了 eigenvector 和 perambulator 文件读取。

| 测试阶段 | 原实现 | CUDA 实现 | 加速比 |
|---|---:|---:|---:|
| 单时间片、单动量 VVV | 22.418 s | 5.078 s | 4.415x |
| 单时间片、$P_y=2,4$ 两动量 VVV | 44.747 s | 4.687 s | 9.555x |
| 单源汇对的 direct 与 exchange contraction | 0.4053 s | 0.3889 s | 1.043x |

8 个完整 VVV 的最大相对 $L_2$ 差为 $8.73\times10^{-16}$。4 个 $2\times2$ 最终 C2 与历史结果的最大相对 $L_2$ 差为 $1.06\times10^{-15}$，峰值归一化差为 $1.28\times10^{-15}$，其中包括 $t_{\rm source}=127$ 到 $t_{\rm sink}=4$ 的周期边界案例。direct 和 exchange 分项也分别通过对照。

这些倍率是 VVV 或单个 contraction 阶段的结果。一个 eigenvector 文件读取约需 5–7 秒，完整组态还需处理 128 个时间片、全部源汇对及输出，因此不能将 VVV 的 4.415x 或双动量顶点的 9.555x 直接写成完整 C2 的总加速比。生产批次 `4149208` 使用 na100-ins 和 donghx_250，`4150243` 使用 na800-sug 和 donghx_254，共覆盖 12 个组态的 300 个 conf-动量任务，`4150245` 在两个数组结束后执行覆盖率审计。

### 后续可测的提速方向

1. **按组态和动量轴合并任务。** 目前每个逻辑任务是一个 conf 与一个动量，worker 为逻辑任务启动独立子进程，重复读取共用 eigenvector 和 perambulator。可按 conf 读取一次输入，在同一轴上用 `vvv_axis_batch` 计算多个动量，并逐个动量写回已有结果格式。需要测量读取次数、显存峰值、全组态 wall time 和任务锁下的发布正确性。
2. **调优 slab 与 CUDA 数据搬运。** 以 `x_block=1` 为基线，扫描小范围 block 大小，记录 `pair` 创建、phase 乘入、ZGEMM 和置换各阶段的同步耗时及显存。再评估将 pair 与 phase 融合到 CUDA kernel，减少一次临时数组写读。每种改动需与当前 VVV 和最终 C2 数值逐项对照。
3. **改善动量批处理的重排开销。** 原型为轴向连续访问会生成 eigenvector 重排副本。可以分平面或小批 slab 重排，比较连续访问收益和显存/带宽代价，避免把重排本身变成新的瓶颈。
4. **继续审计 contraction 路径。** 相同显式 DP 路径换成自定义 GEMM 执行器仅约 4% 收益，生产仍采用 `opt_einsum` DP。可针对实际 direct、exchange 方程和固定形状测试 PyQCD specialized contraction 或更合适的 DP 路径，分别校验两项 contraction、最终 C2、内存峰值及多轮端到端耗时后再接入。
5. **用完整任务拆解端到端耗时。** 对一个 conf/动量采集 eigenvector 读取与上传、VVV、perambulator 读取、direct/exchange、输出和等待时间。优先优化总耗时占比高且能在多动量间复用的阶段，并在 A100 与 A800 上分别复测。

试验脚本、冻结清单、数值结果及日志位于 `L64x128/cuda_pilot_20261208/` 和 `L64x128/new_confs_cuda_20261208/`。有序颜色 VVV 是已验证并接入当前补算任务的优化，多动量共享平面、融合 pair/phase 和 contraction 新路径仍属于待测方案。

