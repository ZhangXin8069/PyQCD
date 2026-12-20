# 性能

> **正式使用前强烈建议先跑 `python -m pyqcd.einsum.test --tune`。**
> **任何性能都需以实测为准，本文档不胡言。** 具体加速比与基准表已整体删除：早先那些
> 数字出自已废弃的拓扑步表口径，与现行的 `ROLE_SHAPES` 口径**不可比**。

## 为什么用 tune 而不是信文档

同一个方程在同一个后端上，最快配置取决于**形状、dtype、设备与内核可用性**四件事。
本库不猜：`--tune` 在**你的**形状上真跑一遍，把胜出配置写进
`pyqcd.einsum.profile.csv`；之后普通调用只读这张表，命中即按记录执行。

```bash
python -m pyqcd.einsum.test --equation "ab,bc,cd->ad" \
  --shape "[100,100],[100,100],[100,100]->[100,100]" --tune
```

`--tune` 带取值，不是开关：

| 形态 | 行为 |
|---|---|
| `--tune`（留空）/ `--tune true` / `--tune k4o4` | **默认模式 k4o4**（继承 `pass`）：`[low,mixed,high,original] × [greedy,branch_1,branch_2,dp]`，无分支探测/参照/数值校验 |
| `--tune k2o4` | 继承 `pass`：`[high,original] × [greedy,branch_1,branch_2,dp]` |
| `--tune k4o4_k1o1` | 继承 `all`：k4o4 16 组 + `topology × none`（不支持/未匹配则跳过） |
| `--tune k2o2_k1o1` | 继承 `all`：`[high,original] × [greedy,branch_1,branch_2,dp]` + `topology × none`（按用户显式组清单） |
| `--tune k7o7` / `--tune pass` | 直接指向旧 `pass` 模式（B3 49 组、无 topology、无参照/校验） |
| `--tune k7o7_k1o1` / `--tune all` | 直接指向完整 `all` 模式（B1/B2 50 组、B3 49 组） |
| 不给 `--tune` | 不遍历；无可用配置表时按默认 `mixed + optimize=dp`（首进程调用警告一次并介绍 `low/mixed/high/original` 优劣） |

`k4o4` / `k4o4_k1o1` 的 dtype 规则：单精度输入（`complex64` / `float32`）**跳过**
`low` / `mixed`（显式 skip 行并计数）；双精度输入（`complex128` / `float64`）照测，
但性能数据**仅供参考**：计入 `pyqcd.einsum.record.csv`，**不**计入
`pyqcd.einsum.profile.csv`，**不**作为 `min_wall_ms`，输出 `状态=reference_only(精度损失,仅供参考)`
并在 `原因=` 中明确写明精度损失与参考口径。`k2o4` / `k2o2_k1o1` 只含 `high` / `original`，无此问题。

`all` / `pass`（及别名 `k7o7_k1o1` / `k7o7`）仍按分支走**有序**清单（B1/B2 50 组、B3 49 组），
顺序为 `low` → `mixed` → `high` → `original` → `dedicated` → `generic` →
`topology` → `backend`。任何一组一旦超过
**当前最快耗时本身**（`min_wall_ms`，1×）就被当场终止，被终止那组的 `原因=` 里给出
`wall_ms` 与 `min_wall_ms` 两个数。warmup 调用不参与 `min_wall_ms` 比较（加速设备的
子进程组在 warmup 阶段要付一次性的设备/运行时冷启动开销）；剪枝只作用于正式计时轮次。**每一组跑完就实时打一行 `tune comb :`**（序号/总数
+ 三轴配置 + wall_ms + 峰值 + 状态 + 原因原文），不用等整轮结束就知道跑到哪了。
表里的 `wall_ms` 是**整个** `contract()` 调用的墙钟，因此读到的数就是你程序要付的数。
每组另报**峰值内存/显存**（MB），逐组测量、进下一组前先释放，避免把上一组的占用算到
本组头上；这个数**已扣掉操作数本身**的常驻量（那是输入不是开销）。

### 决定"测什么"的几个选项

| 选项 | 合法取值 | 说明 |
|---|---|---|
| `--backend` | `auto` / `numpy` / `cupy` / `torch` | 只选数组库；强制原生内核用 `--kernel-force`，不是后端 |
| `--compare` | `opt_einsum` / `backend` / `none` | 缺省 **`none`**；"与 numpy 对照"的写法是 `--backend numpy --compare backend` |
| `--optimize` | `greedy` / `optimal` / `dp` / `branch_1` / `branch_2` / `branch_all` / `none` | `auto` 是内置的缺省选择器，**不是**可写取值 |
| `--warmup` | 整数 | 缺省 **1**；明确要把冷启动计入耗时时仍可传 `0`。正数在加速设备上会被抬到 2 |
| `--rounds` | 整数 | 缺省 **3**；报告取最快样本，降低调度抖动掩盖最优观测值的概率 |
| `--kernel-force` | `low` / `mixed` / `high` / `original` / `dedicated` / `generic` / `topology` / `backend` | 只接受单值；未指定且 tune=false 时默认 `mixed + optimize=dp`（首进程调用警告一次精度损失并介绍四内核优劣）；`original` 把收缩交给 `opt_einsum.contract`（同样吃 `--optimize`，`branch_1`/`branch_2`/`branch_all`/`none` 会被转成 `branch-1`/`branch-2`/`branch-all`/`False`）；逗号链式与 `auto` 一律拒绝 |
| `--shape` | `[..],[..]->[..]` | 省略时按该方程在语料里的 roles 反推尺寸 |
| `--explain` | `auto` / `true` / `false` | 省略 `--shape` 且经等价写法命中时，打印 `shape source: corpus(equivalence) via <方程>` |

`--shape` 不限于字面命中：方程可以经等价改写（重排操作数、置换输出轴）到达某条语料
条目。这时 `--explain true` 会点名提供尺寸的那条语料方程，轴序因此不会显得凭空而来。

### 那个计时到底量的是什么（计时同步修复之后）

两条规则让报告里的毫秒与你自己脚本里的数字可比：

- **每个样本前后都做设备同步。** `cupy` 与 CUDA 版 `torch` 是异步下发，只把
  `perf_counter()` 套在 `contract()` 外面，表会停在**入队**那一刻。现在每个被测样本
  进出各同步一次（CPU 上是空操作），所以 GPU 上报的也是计算时间。更早的发布不是这样，
  GPU 耗时因此小了若干个量级——那些历史数字**全部作废**，见
  `docs/ERRATA_gpu_timing_20261119.md`（仓库内，不在本站）。
- **加速设备上的正 `--warmup` 至少抬到 2。** 那里的首调还要建 CUDA 上下文、cuBLAS
  句柄与 workspace，只丢一次仍可能让最快样本混入残余启动成本；显式传 `0` 时保持 `0`。
  报告 `time :` 给的是**实际使用**的值，被抬过时另有一行 `time note:`；`--json`
  里是 `warmup_effective` / `warmup_raised`。

`--compare opt_einsum` 的参照跑在**与操作数同一个后端**上（`backend=` 显式传入并写进
参照行，例如 `opt_einsum.contract(backend='cupy', optimize='greedy')`）。若 `opt_einsum`
没有注册该后端，它会如实报错而不会悄悄改用 numpy 量一遍——跨设备的"参照"不叫参照。

## 怎么读输出

初始化阶段会在任何计量之前先自述过程。它的字段是稳定的机器可读 token，所以这一段
在任何语言下都逐字相同（逐步的 `<n>ms` 耗时在此省略，它每次运行都不同）：

```text
tune init : mode=all  equation=ab,bc,cd->ad  operands=3  dtype=complex128  device=cpu  backend=auto
tune init : shapes ok  total_elements=192  est_bytes=0MiB
tune init : branch probe done  raw_ok=false  equiv_ok=false  branch=B3
tune init : kernel admission done  unavailable=topology
tune axes : kernel_force=low,mixed,high,original,dedicated,generic,backend  as_equivalence=false  optimize=greedy,branch_1,branch_2,dp,branch_all,optimal,none  precision_loss=low,mixed
tune branch: branch=B3  raw_ok=false  equiv_ok=false  target_equation=-
tune plan : planned=49  kept=49  trimmed=0  skipped-kernels=-
```

* `tune axes` —— 本次实际遍历的轴（按模式/准入裁剪后）；`all` 的 `optimize` 只会出现七个叶子
  `greedy` / `optimal` / `dp` / `branch_1` / `branch_2` / `branch_all` / `none`；
  `kernel_force` 只出现清单中实际存在的内核；`low` / `mixed` 带 `精度损失=是`（单精度
  k4o4/k4o4_k1o1 中跳过时为 `-`）。
* `tune branch` —— 方程本身或它的等价写法能否特化，这决定清单里有没有 `topology` 组。
* `tune plan` —— 计划多少组、经内核准入后还剩多少组；对本形状不可用的内核在这里被
  剔除并如实报告一次，因此"少了一组"不会被误读成静默跳过。

之后每个实测组各有一行 `tune comb`（三个轴取值、`wall_ms` 与状态 token），末尾是
`tune best`（胜出组）与 `tune prune`（把慢组截断的动态上界）。状态词表机器可读、
**从不翻译**：`ok`、`pruned`（比当前上界慢而被剪枝）、`timeout`、`error`、
`mismatch`（超出容差）、`skip`（该内核对本形状本质上没有路或被 dtype 规则跳过）、
`reference_only`（双精度有损内核，仅供参考；打印为 `reference_only(精度损失,仅供参考)`）。

## `--tune-timeout` 的执行边界

缺省值是**每次 `contract()` 调用 15 秒**。一组执行
`1 + warmup + rounds` 次调用，所以在缺省 `warmup=1`、`rounds=3` 下，组级预算是
`15 x 5 = 75 秒`。

缺省每组运行在**全新解释器**中，父进程可以 kill 子进程，因此组级预算是能中断原生
C/CUDA 代码的**硬上限**。设 `PYQCD_EINSUM_TUNE_INPROCESS=1` 才切回进程内路线；那时
`SIGALRM` 只是**尽力而为**上限，能中断 Python 长循环，但打不断不返回解释器的原生调用。
GPU 上可保留缺省子进程隔离、增大上限，或先用 `--tune pass` 快速通过。

## 正确性优先于速度

速度只有在数字正确时才有意义。本库的每一段文档示例都以 `assert` 结尾，构建会执行全部
示例，任何一条不再自证就失败。

### 自己验证

三个独立实现、同一批输入，必须逐元素一致：

```python
import numpy as np
import torch
import pyqcd.einsum as pe

rng = np.random.default_rng(0)


def complex_noise(*shape):
    """按给定形状生成复数随机数组（实部与虚部分别采样）。"""
    real_part = rng.standard_normal(shape)
    imag_part = rng.standard_normal(shape)
    return (real_part + 1j * imag_part).astype(np.complex128)


def check(equation, *operands):
    """把一次结果对照两个独立参照。

    - numpy 用 optimize="optimal" 自行规划路径；
    - torch 用原生实现跑同一批操作数；
    三者逐元素一致（rtol 1e-10）才算通过。
    """
    ours = np.asarray(pe.contract(equation, *operands))
    numpy_ref = np.einsum(equation, *operands, optimize="optimal")
    torch_ref = torch.einsum(equation, *[torch.as_tensor(o) for o in operands]).numpy()
    assert np.allclose(ours, numpy_ref, rtol=1e-10, atol=1e-12), "differs from numpy"
    assert np.allclose(ours, torch_ref, rtol=1e-10, atol=1e-12), "differs from torch"
    print(f"{equation:32s} ok  max|d| = {np.max(np.abs(ours - numpy_ref)):.2e}")
```

### 每次改动都会跑的检查

- `python -m pyqcd.testing`：全套契约（数值、分派不变量、配置表语义、CLI 行为）；
  仅源码检出可用；
- `python -m pyqcd.einsum.verify_specialized "<equation>"`：纯查询，告诉你这条方程
  命中哪个形态族、语料来源与被声明的内核——**不构造张量、不调用 `contract()`**；
- `python -m pyqcd.einsum.test --tune ...`：在真实形状上标定一次。

## 关于"快多少"

本文档**不给**具体加速比。原因不是没有数据，而是**数据的口径必须与你的形状一致**：

- 收缩序对形状敏感，同一方程在 `{4,5,40,50}` 这类混杂轴与在等长探针上的最优序不同；
- 内核可用性取决于设备与库（CUDA 步表、KUPL 步表、BLAS 复数支持各不相同）；
- 因此任何"在某某加速卡上快多少"的说法，换到你的机器上通常不成立。

要数字，就自己跑一次 tune——那条命令打印的就是你这台机器、这个形状的最快实测墙钟。

## 分段混合精度（`mixed`）

`kernel_force="mixed"` 在双精度输入（`complex128` / `float64`）上把方程拆成两段：
把"含不参与缩并维度"的子项 `S` 单拎出来留在双精度，其余部分降到低一档精度
（`complex64` / `float32`）交给专用内核执行（在 pack 阶段逐元素转换，不额外复制整份
低精度输入），最后升回双精度与 `S` 收尾。切分由代价模型自动选择，无收益时弃权
（按双精度直跑）。它也已加入 `--tune` 网格（每个分支多 7 组）。

三点必须知道的边界：

- **精度**：缺省单精度中间量的物理下限使相对 diff-norm 在 `5e-7` 量级，达不到 `1e-9`；
  设 `PYQCD_EINSUM_MIXED_PRECISION=double` 可让低精度段不降档（只保留切分/分块/快速
  执行器），实测相对误差可达 `2.15e-15` 且仍保持 22× 加速与 0.225× 峰值内存；
- **收益区间**：中间体主导的收缩受益最大（时间可降一个量级以上）；输入主导的实例
  （如 4.1 GB 大张量主导）也能受益（代价模型计入转置拷贝流量，实测约 2×）；GPU 上
  受显存带宽限制；
- **内存**：低精度段的最大中间体超过 64 MiB 且达到输入总元素数 25% 时会自动**分块**（把一组标签固定为
  标量逐块收缩，先整体 cast 一次再切片），把峰值压到数分之一（实测把 2292 MB 压到
  301 MB，时间基本不变）；可用 `PYQCD_EINSUM_MIXED_BLOCK=off` 关闭。小中间体的方程
  不分块，峰值可能高于或低于 opt_einsum 的缓冲复用；GPU 上每块 launch 有额外开销，
  因此 GPU 的分块目标更小（4 块）。
  需要峰值数字请在 `python -m pyqcd.einsum.bench_mixed --case <实例> --memory` 下实测。
