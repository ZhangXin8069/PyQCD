---
name: pyqcd-env-scnq
description: |
  当在 SC 集群（登录节点 `login02`、CPU 分区 `kshctest`、DCU 分区 `kshdtest01`、
  Hygon DCU gfx906 / DTK 25.04.2）上准备、构建或运行 PyQCD 时使用；覆盖 base 与
  `venv-torch` 两套解释器的选择、KUPL 原生库的 OpenBLAS 依赖与构建、DCU torch 的
  运行期动态库修复、Slurm 作业模板，以及 `pyqcd.einsum` 的 CPU/DCU 双路径基准口径。
metadata:
  openclaw:
    emoji: 🖥️
---

# pyqcd-env-scnq — SC 集群上的 PyQCD 环境复现

本技能记录 SC（`login02` 登录、`kshctest` CPU 分区、`kshdtest01` DCU 分区）上**已经
实测通过**的 PyQCD 运行环境：既能直接套用（照抄命令与作业模板），也能从零重建
（按 `references/` 装 OpenBLAS、建 KUPL、修 venv-torch）。文中数字都是 2026-12-14
在本机实测，不是推断；未复现的项明确标 `unverified`。

## 先看这里：八条硬约束

0. **`pyqcd.einsum` 的原生内核（KUPL / `dedicated`）在 base 环境默认不可用，
   必须先补 LP64 OpenBLAS 再重建。** 判据一条命令：

   ```bash
   python -c "import pyqcd.einsum as pe; print(pe.build_info()['native_available'])"
   # False = 只有通用路径；True + backend=kupl 才算原生可用
   ```

   **为什么**：`numpy 2.2.6` 带的是 **scipy-openblas64**（`USE64BITINT`，cblas 的
   `int` 实参是 64 位），与 KUPL 源码的 `int` 签名 **ABI 不兼容**，不能拿它当
   `libopenblas`。必须用 conda-forge 的 LP64 `libopenblas`。修法与实测见
   [`references/kupl-build.md`](references/kupl-build.md)。

1. **计算节点才出性能数字，登录节点只做功能验证。** `login02` 是共享节点（64 核、
   实测常有外部负载），同一方程在登录节点上的耗时抖动 2–3 倍（本次实测
   `user13` 实例：登录 0.19–0.53 s，kshctest 0.013 s）。用
   `sbatch --partition=kshctest` 取生产数字；登录节点只跑单元测试与导入自检。

2. **DCU 上只能用 `venv-torch` 的解释器，绝不能用 base `python`。**
   base 的 torch 是 `2.6.0+cu124`（NVIDIA 轮子），在 DCU 上会经 `libcudart` 撞
   DTK 的 `libcuda` 桩、甚至段错误。判据：

   ```bash
   PY=$HOME/quda-build/venv-torch/bin/python
   $PY -c "import torch; print(torch.__version__, torch.version.hip)"
   # 必须输出: 2.1.0 5.7.24164
   ```

3. **`venv-torch` 在登录节点直接 import 会因动态库缺失失败，三处修复缺一不可**
   （2026-12-14 实测，逐条报错递进）：

   | 报错 | 修复 |
   |---|---|
   | `ImportError: libgfortran.so.4` | venv 的 `torch/lib` 里有 `libgfortran.so.4.0.0` 但**没有** `.so.4` 软链：`ln -sf libgfortran.so.4.0.0 $VIRTUAL_ENV/lib/python3.10/site-packages/torch/lib/libgfortran.so.4` |
   | `OSError: libmpi.so.40` | 先 `source ~/env.sh`（它把 conda 的 `lib` 与 openssl-1.1 前缀放进 `LD_LIBRARY_PATH`） |
   | `ImportError: libssl.so.1.1` | 同上，靠 `env.sh` 的 `OPENSSL11_PREFIX`；**不要**把 openssl 1.1 装到系统 |

   完整可复制的启动序列见 §快速套用。

4. **`LD_LIBRARY_PATH` 必须把 `torch/lib` 前置**：`torch/lib` 里有 CUDA 兼容层与
   `libgfortran`，DTK 的 `lib` 里也有同名库；顺序错了会加载到不兼容版本。

5. **KUPL 构建用 `PYQCD_OPENBLAS_LIBRARY=<绝对路径>` 指库**，不要指望
   `-lopenblas` 自动发现。conda 的 `openblas` 包在本机只落了静态 `.a` 与一个
   **悬空**的 `libopenblas.so` 软链（`readlink -f` 指向不存在的
   `libopenblasp-r0.3.34.so`），所以要么从包缓存里直接指 `.so`，要么先把真文件
   复制进 `$CONDA_PREFIX/lib/`（见 `references/kupl-build.md` §2）。

6. **Slurm 作业不读 `~/.bashrc`**：每个脚本自己
   `source $HOME/miniforge3/etc/profile.d/conda.sh && conda activate base`，
   DCU 作业再 `source ~/env.sh`。模板见
   [`scripts/scnq_job_template.sh`](scripts/scnq_job_template.sh)。

7. **分区与资源**（实测 `sinfo`）：`kshctest` 398 节点 / 32 核 / 126.5 GB；
   `kshdtest01` 199 节点 / 每节点 4 DCU / gfx906。DCU 作业必须显式
   `--gres=dcu:N`（不申请会被 per-job max tres 拒绝），`--cpus-per-task` 实测 ≤ 8
   最稳。

8. **不要把 `~/env.sh` 的机器专有内容（`/public/software`、`dtk-25.04.2`、
   Python 3.10 路径）复制到别的机器**：复用时新建 `{name}-vYYYYMMDD` 目录并逐项替换。

## 快速套用（已配置好的机器）

```bash
# ① CPU：base 解释器 + 已建好的 KUPL 原生库
source $HOME/miniforge3/etc/profile.d/conda.sh && conda activate base
cd $HOME/PyQCD
python -c "import pyqcd.einsum as pe; print(pe.build_info()['native_available'])"

# ② DCU：venv-torch + env.sh + torch/lib 前置
source $HOME/env.sh
export LD_LIBRARY_PATH=$HOME/quda-build/venv-torch/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
PY=$HOME/quda-build/venv-torch/bin/python
$PY -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"

# ③ 提交：CPU 基准 / DCU 基准
sbatch --partition=kshctest   --nodes=1 --ntasks=1 --cpus-per-task=8 --time=01:00:00 \
       -o data/tmp/cpu-%j.log  data/tmp/bench_cpu.sh
sbatch --partition=kshdtest01 --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=dcu:1 \
       --time=00:40:00 -o data/tmp/dcu-%j.log data/tmp/bench_dcu.sh
```

## 从零重建

### CPU：让 `pyqcd.einsum` 走原生 KUPL

```bash
source $HOME/miniforge3/etc/profile.d/conda.sh && conda activate base
mamba install -y --no-deps -c conda-forge openblas libopenblas   # 有包缓存即可离线
# 若 mamba 在链接阶段报 "cannot copy symlink"，直接从包缓存复制真文件：
P=$HOME/miniforge3/pkgs/https/conda.anaconda.org/conda-forge/linux-64/libopenblas-0.3.34-pthreads_hf13c14d_2/lib
cp -f $P/libopenblasp-r0.3.34.so $HOME/miniforge3/lib/
ln -sf libopenblasp-r0.3.34.so $HOME/miniforge3/lib/libopenblas.so.0
ln -sf libopenblasp-r0.3.34.so $HOME/miniforge3/lib/libopenblas.so
cd $HOME/PyQCD
PYQCD_OPENBLAS_LIBRARY=$HOME/miniforge3/lib/libopenblas.so.0 bash cpp/kupl/einsum/make.sh
python -c "import pyqcd.einsum as pe; print(pe.build_info()['native_available'])"
```

实测：构建 61 s，产出 `cpp/kupl/einsum/build/libpyqcdeinsum_kupl.so`（4.2 MB，
`ldd` 只依赖 `libopenblas.so.0`/`libstdc++`/`libgomp`），`native_available=True`、
`backend=kupl`。

### DCU：让 `venv-torch` 可用

```bash
ln -sf libgfortran.so.4.0.0 \
  $HOME/quda-build/venv-torch/lib/python3.10/site-packages/torch/lib/libgfortran.so.4
source $HOME/env.sh
export LD_LIBRARY_PATH=$HOME/quda-build/venv-torch/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
$HOME/quda-build/venv-torch/bin/python -c "import torch; print(torch.version.hip)"
```

`torch.cuda.is_available()` 在登录节点是 `False`（无 `/dev/kfd`），**这不是错误**；
真实可用性只在 `kshdtest01` 的作业里判。

## 实测基线（用来判断"是否复现成功"）

| 项 | 值 | 来源 |
|---|---|---|
| 登录节点 | `login02`，Hygon C86 7185 32-core ×2，64 线程，251 GB RAM | `nproc` / `free -g` |
| base Python | 3.10.11，numpy 2.2.6（scipy-openblas 0.3.29，**64 位 int**） | `python -c` |
| base torch | 2.6.0+cu124（**DCU 上不可用**） | `python -c` |
| venv-torch | torch 2.1.0 hip 5.7.24164，numpy 1.26.4 | 实测 import |
| cupy | base 导入失败（`libgalaxyhip.so.5: hip_4.3 not found`）→ DCU 走 torch | `import cupy` |
| KUPL | 构建 61 s；`native_available=True` | 本文件 §从零重建 |
| `kshctest` | 398 节点，32 核，126500 MB/节点 | `sinfo -p kshctest` |
| `kshdtest01` | 199 节点，gfx906 DCU，每节点 4 卡 | `sinfo -p kshdtest01` |
| 单/双精度复数 GEMM（1500²，登录节点单线程） | complex128 3.84 s / complex64 2.27 s = **1.69×** | 本次实测 |
| KUPL 构建 | 61 s；`native_available=True` | `make.sh` |
| CUDA 原生后端（DTK nvcc 交叉编译） | SUCCESS，产出 `libpyqcdeinsum_cuda.so` | `make-nv.sh` |
| DCU 上 CUDA 原生内核（torch 桥接） | `ran (128,128)`、`rel 4.343e-16` | 作业 131306436 |
| `mixed` 内核倍率（vs opt_einsum） | CPU：`distill6` 生产档 **40.7× / 峰值 0.196×**（dedicated+auto 16 块分块）；`production` 分块 cast+3 路并行计算流水线（§13.35）**2.42×/2.17×、峰值 0.369×**（kshctest 8 线程默认路由两次 0.617/0.660 s vs opt 1.493/1.433 s；§13.33 批 3+1 2.09×/0.370×；此前 2 路 2.17×/0.254×、§13.13 2.03×/0.510×）；user13 1.36×；DCU：`distill6` 缺省（auto 3 块 `('m',)`）**2.43× / 峰值 0.433×**，`off` 2.38×（TT 细长 GEMM 优化后，§13.16）；`production` 融合 c128→c64 首步 GEMM + e 轴 4 块切片后 **2.36× / 峰值 0.4976×**（0.010 vs 0.024 s，rel 6.45e-7，§13.19）；DCU `basis_vertex` 批处理色基融合核 `qcd_cuda_batched_basis_c128`（N 行 tile 4）**0.557 ms vs opt 6.537 ms = 11.74×**、rel 1.17e-16（§13.25）；`PYQCD_EINSUM_MIXED_PRECISION=double` 时 `distill6` CPU **22.3× / 0.225× / rel 2.15e-15**；新内核 `low`（单精度 dedicated，精损）/`high`（直指 dedicated），tune 顺序 `low→mixed→high→original→…`，`low`/`mixed` 标 `精度损失=是` 且不更新 `min_wall_ms`（§13.15）；tune=false 未指定 kernel_force 默认 `mixed + optimize=dp`，每进程首次调用输出一次精度损失警告并介绍 `low/mixed/high/original` 四内核优劣（§13.31）；`--tune` 默认模式改为 `k4o4`（裸 `--tune`，继承 pass；`k2o4`/`k4o4_k1o1`/`k2o2_k1o1`/`k7o7`/`k7o7_k1o1`，§13.37） | `bench_mixed` |
| 本会话 shell 的 CPU 亲和性 | 登录节点 shell 可能只有 **2 个 CPU**（`len(os.sched_getaffinity(0))==2`、`nproc=2`；而 `os.cpu_count()=64`）→ 本地测的绝对耗时与线程扩展都失真 | `python -c "import os; print(len(os.sched_getaffinity(0)))"`；要 8 线程必须上 `kshctest --cpus-per-task=8` |

## 误判清单（2026-12-14 实测踩到）

| 症状 | 真实原因 | 正确做法 |
|---|---|---|
| `native_available=False` 但 `.so` 就在 `cpp/kupl/einsum/build/` | 动态库 `libopenblas.so.0 not found`（`ldd` 可证） | 补 `$CONDA_PREFIX/lib/libopenblas.so.0`，不要怀疑源码 |
| `make.sh` 报 `missing: OpenBLAS (cblas)` | 只找了系统路径 / scipy 的 64 位库 | 设 `PYQCD_OPENBLAS_LIBRARY` 指 LP64 `.so` |
| mamba 安装 `libopenblas` 报 `cannot copy symlink: Invalid argument` | 包缓存与目标目录间的软链复制问题 | 从包缓存 `cp` 真文件，别反复重装 |
| venv python `ImportError: libgfortran.so.4` 反复出现 | 软链建在别处 / 没前置 `torch/lib` | 软链必须建在 `torch/lib/` 内，且 `LD_LIBRARY_PATH` 前置 |
| 登录节点测出的倍率每次都不一样 | 共享节点负载，且会话 shell 常被限到 **2 CPU**（`len(os.sched_getaffinity(0))==2`） | 上 `kshctest --cpus-per-task=8` / `kshdtest01 --gres=dcu:1` 作业取数 |
| DCU 上报 `torch.cuda.is_available()==False` | 登录节点无设备 | 在 `kshdtest01` 作业里判 |
| 已在 `kshdtest01` 作业里仍 `No HIP GPUs are available` | 提交时漏了 `--gres=dcu:N`（作业分到无卡节点，如 `e06r4n00`） | 必带 `--gres=dcu:1`；用 `sacct -j <id> --format=AllocTRES` 看有没有 `gres/dcu=1` |
| `kshctest` 作业被 OOM kill（`Detected ... oom-kill event(s)`） | 没写 `--cpus-per-task`，默认 1 CPU → 只分到 3569M 内存 | 按内存需求申请 CPU：`kshctest` 的 `DefMemPerCPU` 是 3569M，`--cpus-per-task=8` 给 28552M（每个 CPU 的内存上限不能再单独抬高：`--mem` 大会被拒 `too much memory was requested relative to the number of CPUs`） |
| GPU 上量到的耗时只有几毫秒、倍率离谱 | torch/hipBLAS **异步下发**，没同步就停了表 | 计时前后各 `torch.cuda.synchronize()`；`bench_mixed._sync` 已内置 |
| `HIPBLAS_STATUS_INTERNAL_ERROR when calling hipblasCgemm` | **不是栈缺陷**：64²/512² complex64 与 complex128 的最小复现全部 `OK`（作业 131296087） | 先跑最小复现；把失败归因到该实例的形状/规模/并发资源（同卡 17 GB），不要声称 "DCU 不支持 complex64" |
| `HIPBLAS_STATUS_ALLOC_FAILED ... hipblasCreate` | 每进程同时持 4.1 GB 输入 + 工作区，17.16 GB 卡上多进程并发会打满 | 内存对照逐个子进程串行跑，或降 `--case` |
| `cupy` 导入即炸 | DTK 的 `libamdhip64` 无 `hip_4.3` 符号 | DCU 用 torch，不要修 cupy |

## 交接

- 收缩语义、内核选择与性能门：`pyqcd-einsum`（本技能只管环境，不改物理或算法口径）。
- 后端/精度/I/O 的统一契约：`pyqcd-infra`。
- 报告与 PDF 验收：`pyqcd-docs`。
- 上游环境快照（模块、DTK、UCX/MPI、PyQUDA）：`configure/lib/scnq-v20261214`。
