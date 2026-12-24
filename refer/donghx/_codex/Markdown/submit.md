# GPU / DCU 作业提交手册

配置核对日期 **2026-12-02（北京时间）**。节点状态和预约会变动，每次提交前重新查询。下面的模板用于逐组态计算、补算和审计，资源档位按具体程序选择。

## 1. 集群、分区和预约

| 调度器入口 | 分区 | 硬件与时限 | 预约与提交配置 |
|---|---|---|---|
| 当前 GPU 集群 | `na100-ins` | `gpu025–029`，每节点 8 张 A100 80 GB，分区时限 3 天 | `donghx_250` 覆盖 `gpu025–027,029`。本次查询 `gpu025` 为 `DOWN`，`gpu028` 为 `MAINT`。此前排除这两台的参数应随节点状态更新。用户要求纳入 `gpu025` 时，确认其恢复可调度并检查脚本和命令行均已去掉对应排除。 |
| 当前 GPU 集群 | `na800-sug` | `gpu043–044`，每节点 8 张 A800，分区时限 3 天 | 当前使用 `#SBATCH --reservation=donghx_254`。调度器显示 `ReservationName=donghx_254`，覆盖 `gpu043–044`。A100 与 A800 的分区、预约分别指定。 |
| `mgmt02`（`cluster_mgmt02`） | `debug`、`normal`、`operation` | `dcu001–004`，每节点 8 张 Hygon DCU。`debug` 1 小时，另两分区 7 天 | 常用 `debug` 做验证、`normal` 做生产。用该集群的 Slurm 查询或提交。任务请求示例为 `--gres=dcu:1`。 |
| 当前 GPU 集群的 CPU 节点 | `cpu6248R,cpueicc,a192c1t,i72c512g` | CPU 拟合、生成清单和验收 | CPU 审计按用户约定避开 `math` 分区，并写 `--exclude=math01`。 |

~~~bash
sinfo -N -p na100-ins,na800-sug -o '%N %P %t %G'
scontrol show reservation donghx_250
scontrol show reservation donghx_254
ssh mgmt02 "sinfo -h -o '%P|%a|%l|%G|%N'"
~~~

## 2. 软件环境

**A100 / A800 的 PyQUDA** 统一通过 `source /public/home/donghx/load_a100_PyQuad.sh`。该脚本加载 `gcc/10.3.0-gcc-4.8.5`、`cuda/12.6.1-gcc-10.3.0` 和 `hpcx/2.14/hpcx`，激活 `PyQuda_a100_2608`，并设置 `QUDA_PATH=/public/home/donghx/PyQuda_a100_2608/quda-build-a100-ninja/usqcd`。近期 A800 夸克生产也使用此脚本。`load_gpu_py310_cupy_mpi.sh` 对应旧的 `PyQuda_v100_2509` 环境，`load_h20.sh` 用于 H20 批次。模板在加载环境后开启 `set -u`，并为每个作业或数组元素分配独立的 QUDA/CuPy 缓存。

**DCU 的 Python/CuPy/MPI** 使用 `source /public/home/donghx/load_dcu_py38_cupy_mpi.sh`。基础脚本加载 `compiler/dtk-23.04`、`compiler/devtoolset/7.3.1`、`hpcx/gcc-7.3.1`，激活 `/public/home/donghx/AnaConda/envs/dcu_py38`。单节点 MPI 使用 `OMPI_MCA_pml=ob1` 与 `OMPI_MCA_btl=self,vader,tcp`。需要 HIP QUDA 的程序还要配套选定的 QUDA 二进制、DTK 运行时和 PyQUDA 绑定。

历史 DCU Landau [环境脚本](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/landau_wilson_L32x96_start0_dcu_allconf_v2_20261111/env_dcu.sh:1) 将 vendor PyQUDA 0.9.5 与 `/public/home/sunp/DCU_2024_11_17/scidac/install/pyquda-gfx906`、DTK `24.04.3` 配套。HSA 库优先从 `/opt/hyhal/lib` 加载，其次查该 DTK 下的 `.hyhal/lib{,64}`。该批设备初始化已通过，随后纯规范 Wilson flow 检查出现 NaN，生产数组因验证失败被取消。涉及这条 HIP QUDA 流化路径时，应在目标节点重跑对应的数值验证。[DCU 验收记录](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/landau_wilson_L32x96_start0_dcu_allconf_v2_20261111/status_audit_20261112.json:1)

## 3. 目录和完成标记

以单个生产批次为根目录，登录节点、计算节点和 CPU 审计均使用同一个共享绝对路径。

~~~text
campaign/
  jobs/
    tasks.tsv                 # 冻结的任务清单，行号和数组索引一一对应
    run_gpu.slurm             # GPU 批脚本，或 run_dcu.slurm
    run_cpu.slurm             # 需要 CPU 审计时使用
    submission.json           # 作业号、集群、分区、预约、数组范围、清单和脚本哈希
    attempts/                 # 按 JobID 保留历次提交与补算索引
  done/
    <task_key>.json           # 数据校验成功后原子写入的完成标记
  logs/                       # Slurm stdout 和 stderr
  locks/                      # 逻辑任务锁
  runs/                       # 按稳定任务键归属的输出和运行记录
  cache/                      # 可重建的缓存，按作业隔离
  worker.py                   # 项目的计算入口
~~~

- `jobs/` 存脚本、待算清单与提交历史。已提交批次读到的脚本、清单和参数保持冻结。补算时在 `jobs/attempts/` 留新提交记录和缺失索引，保留原数组索引与任务键的映射。
- `task_key` 对应一次逻辑计算，例如 `C24P29_conf6050_rf0p12_Landau_start0_v1`。组态、流时间或半径、动量和通道按任务粒度写入清单。若一个任务包含多个 flow 或动量，完成标记要列出并覆盖全部要求的组合。锁用逻辑任务键，避免多个提交同时写同一份结果。
- `done/<task_key>.json` 由应用在写完输出并校验后生成，可直接沿用既有 `complete.json` 的验收逻辑。先用同目录临时文件写标记，再用 `os.replace` 原子发布。记录任务键、组态及参数、输入和脚本身份、Slurm 作业号、输出路径、shape/dtype 或 schema、校验码和关键数值门。重跑时先验证标记仍对应预期输入和实际文件，再跳过。失败、超时、输出不全时，留日志和部分产物，列入缺失清单。
- 以 **Slurm 状态 + 应用产物验收** 决定完成范围。`COMPLETED` 和 `ExitCode=0:0` 用于核对调度层，已通过且与本批配方匹配的 `done/` 标记用于计算完成数。根据有效标记清点缺失组态或数组索引。若要归档提交脚本，可在该批所有引用结束后归档，并保留提交记录和日志路径。

## 4. GPU 单卡数组模板

从生产目录提交。下面适合一组态一 GPU 的 Landau 类任务，以 `worker.py --task-index <index>` 为调用接口。移植时接上项目自己的参数和 `jobs/tasks.tsv` 读取、逻辑键锁及 `done/` 读写。数组索引从 0 开始，清单保留其对应关系。

~~~bash
#!/usr/bin/env bash
#SBATCH --partition=na800-sug
#SBATCH --reservation=donghx_254
#SBATCH --job-name=wl_pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from campaign root}"
source /public/home/donghx/load_a100_PyQuad.sh
set -u
export LC_ALL=C LANG=C PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export MPI4PY_RC_THREAD_LEVEL=serialized OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader OMPI_MCA_coll_hcoll_enable=0
export OMPI_MCA_opal_warn_on_missing_libcuda=0 UCX_TLS=sm,self UCX_MEMTYPE_CACHE=n
cache="$PWD/cache/$SLURM_JOB_ID-$SLURM_ARRAY_TASK_ID"
export QUDA_RESOURCE_PATH="$cache/quda" CUPY_CACHE_DIR="$cache/cupy"
export QUDA_PROFILE_OUTPUT_BASE="$QUDA_RESOURCE_PATH/profile"
mkdir -p "$QUDA_RESOURCE_PATH" "$CUPY_CACHE_DIR"
exec python -B -u worker.py --task-index "$SLURM_ARRAY_TASK_ID"
~~~

用于 `na100-ins` 时，将脚本开头对应两行改为：

~~~bash
#SBATCH --partition=na100-ins
#SBATCH --reservation=donghx_250
~~~

资源有变化时先核对 worker 的进程模型。近期夸克梯度流四卡批次的资源档为 `--nodes=1 --ntasks=4 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=2 --mem=240G`。这批通过项目启动器分配每进程一张卡，在单节点启动四个 ranks 或四个独立设备 worker。绑定应尊重 Slurm 给出的设备可见性，且每项计算的输出须避免写冲突。是否串行处理两个 flow offset，由同一项目的 `run_pair.slurm` 和清单决定。若工作流使用单 rank FFT 规范固定，保持单卡单 rank。[A100 四卡实例](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_l32x64_B_conf101to150_P0456_20261125/run_gpu_gpu025.slurm:1) · [A800 单卡实例](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/landau_wilson_C24_F32_theta_pilot_20261202/run_gpu.slurm:1)

## 5. DCU 单卡模板

此模板使用基础 Python/CuPy/MPI 环境。HIP QUDA 项目可将 `source` 行换为该项目核验过的 `env_dcu.sh`，并设置其要求的根目录变量，例如 Landau 实例中的 `LANDAU_ROOT`。保留项目对验证标记和版本的检查。

~~~bash
#!/usr/bin/env bash
#SBATCH --partition=normal
#SBATCH --job-name=dcu_calc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from campaign root}"
source /public/home/donghx/load_dcu_py38_cupy_mpi.sh
set -u
export LC_ALL=C LANG=C PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cache="$PWD/cache/$SLURM_JOB_ID-$SLURM_ARRAY_TASK_ID"
export CUPY_CACHE_DIR="$cache/cupy" QUDA_RESOURCE_PATH="$cache/quda"
mkdir -p "$CUPY_CACHE_DIR" "$QUDA_RESOURCE_PATH"
exec mpirun -np 1 python -B -u worker.py --task-index "$SLURM_ARRAY_TASK_ID"
~~~

在 `mgmt02` 上从同一个批次目录调用。建议先用 `--partition=debug --time=01:00:00 --array=0` 运行项目验证入口或首个可核验任务，确认 HIP、实际设备数、MPI、文件权限和数值守卫。验证覆盖本批执行所需的操作时，正式任务可以通过同一集群的 `--dependency=afterok:<验证作业号>` 衔接。历史 DCU 大批次按每个数组元素串行处理多组态来减少队列条目，并为每组态启动独立的 `mpirun -np 1` 进程。[DCU 提交实例](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/landau_wilson_L32x96_start0_dcu_allconf_v2_20261111/production.slurm:1)

## 6. 提交、状态和补算

从批次根目录创建 `jobs/ done/ logs/ locks/ runs/ cache/`。提交前核对任务清单、组态路径、数组范围，执行 `bash -n`，并检查脚本中的分区与预约。数组上界以清单为准，以下 24 项和补算索引只是命令示例。

~~~bash
mkdir -p jobs done logs locks runs cache
bash -n jobs/run_gpu.slurm
sbatch --parsable --array=0-23 jobs/run_gpu.slurm
~~~

提交后将 Slurm 返回的作业号记入 `jobs/submission.json`，记录实际参数覆盖及 `jobs/tasks.tsv` 的哈希。数组默认按调度器资源运行，按需设置 `--array=0-23%N` 的并发上限，数值随任务和分区配额确定。

~~~bash
job_id=4095078
squeue -j "$job_id" -o '%i %P %j %T %R'
scontrol show job "$job_id"
sacct -j "$job_id" --format=JobID,Partition,State,ExitCode,Elapsed,NodeList
~~~

DCU 使用对应调度器，例如 `ssh mgmt02 'sacct -j 327851,327852 --format=JobID,Partition,State,ExitCode,Elapsed'`。跨集群的作业号和依赖分别记录。

补算前先将清单与有效的 `done/` 标记对照，核对现有队列上的同一逻辑任务，按实际缺失索引提交。例如 `sbatch --parsable --array=2,8,15-17 jobs/run_gpu.slurm`，并在 `jobs/attempts/` 记录缺失原因、原作业号和新作业号。遇到 `NODE_FAIL` 先核对节点原因，遇到 `TIMEOUT` 检查当前进度和时限，遇到 OOM 检查主机内存、显存和每任务规模。预约资源或任务归属有变化时重新核对可用节点。

CPU 审计可以采用 `--partition=cpu6248R,cpueicc,a192c1t,i72c512g --exclude=math01 --nodes=1 --ntasks=1`，按数据规模申请 CPU 和内存，显式清空 `CUDA_VISIBLE_DEVICES`。如果需在 GPU/DCU 子任务失败后仍生成缺失清单，使用同集群的 `afterany`，并让审计器独立核验每个结果。[CPU 审计脚本实例](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_gf_rf025_front50_20261127/run_cpu.slurm:1)
