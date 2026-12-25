---
name: pyqcd-infra
description: |
  Use when a PyQCD task crosses backend selection, tensor I/O, ASCII or VdV/VVV
  readers, local resource detection (CPU/GPU/RAM/disk), memory budgeting,
  storage-bounded comparison-data sampling, or resumable remote downloads;
  not for PyQUDA lattice-domain decomposition or physical-observable definitions.
metadata:
  openclaw:
    emoji: 🧱
---

# pyqcd-infra — 基础设施路由

## 目的与边界

本入口只负责把基础设施问题路由到一个聚焦的契约：计算后端、数据 I/O、本机资源探测，或
跨项目对照数据的盘点与传输。
它不含物理定义、传播子算法和统计拟合，也不把 PyQUDA 的 lattice domain decomposition
与 PyQCD 的元任务调度混为一谈。OPE strict cache 的 artifact 命中、source identity 和
多文件发布由 `pyqcd-pipeline` 负责；本技能只定义 HDF5 等 I/O 的表示、可读性和 round-trip
边界，不把单文件校验或发布后检查扩展解释为锁、完整 ABA 或跨文件线性化保证。数据
取样与下载只处理体积、来源、完整性和传输，不判断 OPE/ratio 等结果的物理含义。

## 代码地图（先看实现再查契约）

| 文件 | 职责与关键 API |
|---|---|
| `pyqcd/tools/_backend.py` | 全局后端/精度状态：`set_backend(name, device=None)`、`get_backend()`、`get_backend_name()`、`set_precision()`、`get_precision()` |
| `pyqcd/tools/_torch_backend.py` | torch 的 numpy-like 适配层（数组创建/`einsum`/`roll`/`take`/复数精度）；仅 `set_backend('torch')` 后由 `get_backend()` 返回 |
| `pyqcd/tools/_io.py` | HDF5 主路径 `save_tensor_h5`/`load_tensor_h5`、L.Liu ASCII `write_data_ascii`/`read_data_ascii`、蒸馏二进制 `readin_eigvecs*`/`readin_peram*`/`readin_vdv_all`/`readin_vvv*` |
| `pyqcd/tools/_base.py` | 通用数组/缓存/切片：`np_broadcast_view`、`cached_contract`、`ArraySlicer`、`levi_civita_tensor`、`creat_mom_list` |
| `pyqcd/tools/_env.py` | 运行环境快照 `dump_env` |
| `pyqcd/parallel/_resources.py` | 只读资源探测 `detect_resources`、`cpu_threads`、`gpu_info`、`total_memory_mb`、`free_disk_mb`；**不调度任务/不起子进程**（旧 MPI 任务并行已删除） |

最小示例：

```python
from pyqcd.tools import set_backend, get_backend, get_backend_name, set_precision
set_backend("numpy")                 # 或 "cupy"/"torch"（需安装 extra）
xp = get_backend()
x = xp.asarray([1.0, 2.0])           # numpy 语义；不要绕过适配层直接 import cupy
print(get_backend_name(), xp)
```

首次上手/模块地图见 [`pyqcd-onboarding`](../pyqcd-onboarding/SKILL.md)，API 速查见
[`pyqcd-onboarding/references/api-cheatsheet.md`](../pyqcd-onboarding/references/api-cheatsheet.md)。

## 按需参考

| 任务信号 | 必读 reference | 交付对象 |
|---|---|---|
| `set_backend`、torch/cupy、精度、`complex64` eigcompress、CPU/GPU 一致性 | [`references/backend.md`](references/backend.md) | backend/precision 与误差证据 |
| h5、npy/npz、ASCII、V†V/VVV、`create_omega_accelerate`、env.json | [`references/io.md`](references/io.md) | 可 round-trip 的文件、元数据与收缩权重契约 |
| 本机资源探测（CPU/GPU/RAM/磁盘）、显存预算、OOM 判据 | [`references/parallel.md`](references/parallel.md) | `detect_resources` 快照与容量判据 |
| `du` 盘点、1–2 TB 预算、组态级分层取样、eigen/perambulator 成本、远程清单和断点下载 | [`references/data-transfer.md`](references/data-transfer.md) | 可审计 manifest、体积闭合、完整性和下载脚本 |

只涉及一个模式时只读对应文件；跨模式任务按“backend → I/O → parallel”依赖顺序读取。

## 跨模式不变量

1. 结果形状、轴名、dtype、backend、设备、seed 和版本必须随产物保存；`complex64` 不得
   被适配层或压缩路径静默升为 `complex128`。
2. 业务代码使用 numpy 语义，后端差异集中在适配层；I/O 转换不得静默丢失复数、精度或轴。
3. 并行前先做 dry-run，运行后核对每个 `(step, conf)` 任务和 rank0 产物；缺失项只能按
   数据守卫重跑，不能用空文件填充。
4. 对照数据清单必须绑定权威组态集合，按实测单组态成本分层，并区分 `complete`、
   `partial`、`inaccessible` 和主动跳过；下载器解析清单并在 dry-run 中闭合条目数与字节。

## 基础设施交接

提交给 `pyqcd-pipeline`、`pyqcd-propagator` 或 `pyqcd-analysis` 时，明确给出：
输入/输出路径、shape/轴序、dtype/backend、进程与设备映射、退出码、round-trip 或数值
对照误差，以及未覆盖的后端/规模。发现接口行为不确定时先查当前源码签名，再引用对应
reference 的 API，不凭旧示例扩展能力。

## 路由

- 传播子求解与 `useGauge` 上下文 → `pyqcd-propagator`；纯规范量 → `pyqcd-gauge`。
- 分析和拟合 → `pyqcd-analysis` / `pyqcd-statistics`；TMD 物理契约 → `pyqcd-tmd-chain`
  / `pyqcd-tmd-algorithm`；全管线编排 → `pyqcd-pipeline`。
- 外部对照数据的物理类别和结果解释 → `pyqcd-tmd-chain` / `pyqcd-analysis`；体积盘点、
  清单和远程传输留在本技能。
