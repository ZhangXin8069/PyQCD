---
name: pyqcd-onboarding
description: |
  Use when a developer or agent is new to PyQCD and needs a fast map of the
  repository, module/API reading order, runnable minimal examples, shared
  conventions, test/demo entry points, or wants to locate where a physics or
  engineering task is implemented before invoking a domain skill.
metadata:
  openclaw:
    emoji: 🧭
---

# pyqcd-onboarding — 开发者与 agent 快速上手路线

## 目的与边界

本技能是 PyQCD 的**入口导航与上手手册**：帮助第一次接触本库的开发者/agent 在几分钟内
知道仓库有什么、核心物理链怎么走、公共 API 在哪里、如何跑测试和最小示例、常见坑及
交付流程。它不替代领域技能的物理与验收权威：

- 物理/数据共享约定 → `pyqcd-conventions`（轴序、DR γ、单位、边界、复数、元数据）
- 核心 TMD-PDF 路线 → `pyqcd-tmd-chain`、`pyqcd-tmd-algorithm`
- 拟合/统计/裸矩阵元 → `pyqcd-statistics`、`pyqcd-bare-matrix`
- 具体算符、传播子、蒸馏、einsum、管线 → 对应 `pyqcd-*` 技能
- 代码注释与实现事实：直接读 `pyqcd/` 源码；各模块文件头已写有详细中文说明

> 阅读顺序建议：先读本技能 → `references/quickstart.md`（命令）→
> `references/module-map.md`（找文件）→ `references/api-cheatsheet.md`（常用 API）→
> 按任务进入对应领域技能。

## 5 分钟定位仓库

| 目录 | 作用 |
|---|---|
| `pyqcd/` | 生产包：格点常数/γ、规范/涂抹、算符/收缩、梯度流与重整化、分析、管线、einsum 引擎 |
| `pyqcd/einsum/` | `opt_einsum` 兼容收缩引擎与原生 KUPL/CUDA 后端（冻结契约见该目录 `AGENTS.md`） |
| `cpp/` | 原生 C++/CUDA/KUPL 收缩与拓扑执行源码（`cpp/{kupl,cuda}/einsum/`） |
| `skills/` | 领域技能与运维技能；本文件所在的 `pyqcd-onboarding` 是总入口 |
| `docs/` | 中文 LaTeX 报告、说明、历史吸收记录与英文/中文 RTD 页面 (`docs/en`, `docs/zh`) |
| `data/` | 历史数据、图像、运行脚本与归档；`data/tmp/` 是**被忽略的临时目录** |
| `logs/` | 纯文本运行日志归档（`logs/AGENTS.md` 为索引） |
| `refer/` | 只读外部参考代码树；`refer/git-rep/` 是固定 commit 的 Git submodule |
| `pyqcd/testing/` | 契约、回归、示例、冻结基线（生产代码不得 import 它） |

权威规则：根 `AGENTS.md`（命名/物理/测试/交付总约定）、`pyqcd/AGENTS.md`（包子包
职责）、`pyqcd/testing/AGENTS.md`（测试与基线）。不要修改 `refer/` 子库工作树。

## 核心物理链（先建立一张图）

本库的核心目标是**梯度流重整化方案下核子胶子 TMD-PDF**：

```text
规范场 U(Nt,Nz,Ny,Nx,4,3,3)
  → Wilson flow（RK3，τ=t/a²）                 pyqcd.renorm._gradient_flow
  → Clover/对偶场强 + 胶子 OPE 算符 O/z 线      pyqcd.operator.*
  → 顶点/蒸馏收缩/2pt/3pt/correlator             pyqcd.vertex / contraction / pipeline
  → 真空扣除 ratio、断连 c0、平台/求和拟合       pyqcd.analysis.*
  → Z_R/局域短距 OPE/hybrid/端点转换             pyqcd.renorm._zr/_hybrid/_nnlo/_gluon_*
  → Fourier/CS 核/NLO-NNLO 匹配/RGR-LRR          pyqcd.renorm._tmdextract/_matching/_gluon_*
  → 连续极限外推                                 pyqcd.renorm._extrapolate
```

与此并行的两条常用支线：

1. **胶子/夸克准 PDF 与光锥匹配**：`_matching.py`、`_gluon_matching.py`、
   `_gluon_short_distance.py`、`_nnlo.py`、`_line_mass.py`、`_tail.py`；
2. **分析链路**：`analysis/_ratio2pt.py`、`_ana_ratio.py`、`_bare_matrix.py`、
   `_proton_energy.py`、`_fh.py`、`_dispersion.py`、`_bare_sumratio.py`、`_bare_fit.py`。

## 推荐阅读顺序（按角色）

| 角色/目标 | 阅读顺序 |
|---|---|
| 第一次接手本库 | 本技能 → `references/quickstart.md` → 根 `README.zh-CN.md` → `pyqcd/__init__.py` → `pyqcd/AGENTS.md` |
| 物理/重整化算法 | `pyqcd/lattice/*` → `pyqcd/renorm/_gradient_flow.py` → `operator/_gluon_ope.py` → `renorm/_tmd.py` → `renorm/_zr.py`/`_hybrid.py`/`_tmdextract.py` → `renorm/_matching.py`/`_gluon_matching.py`/`_gluon_short_distance.py` → `pyqcd-tmd-chain` |
| 数据分析/拟合 | `pyqcd/analysis/_analyse.py`、`_disconnected.py`、`_fitter.py` → `_ratio_fit.py`/`_bare_sumratio.py`/`_bare_fit.py` → `_ratio2pt.py`/`_proton_energy.py`/`_fh.py` → `pyqcd-analysis`/`pyqcd-statistics`/`pyqcd-bare-matrix` |
| 管线与 I/O | `pyqcd/tools/_backend.py`、`_io.py`、`_torch_backend.py` → `pyqcd/pipeline/_config.py`、`_runner.py`、`_steps.py` → `pyqcd-pipeline`/`pyqcd-infra` |
| einsum/原生性能 | `pyqcd/einsum/__init__.py` → `_api.py` → `_plan_py.py`/`_native_plan.py` → `_mixed.py`/`_kernel_*.py` → `pyqcd/einsum/AGENTS.md` → `pyqcd-einsum` → `cpp/kupl/`、`cpp/cuda/` |
| 写文档/报告 | `pyqcd-docs`、`pyqcd-conventions`、`docs/AGENTS.md` |

## 最小可运行示例

先确认安装了什么：

```bash
python -m pyqcd            # 版本、原生后端、可选依赖、子包列表
python -m pyqcd --json     # 机器可读
```

```python
import numpy as np
import pyqcd
import pyqcd.einsum as pe

# 1) 包版本与 einsum（无需导入其它重依赖）
print(pyqcd.__version__)
a = np.arange(6.0).reshape(2, 3)
b = np.arange(12.0).reshape(3, 4)
print(np.allclose(pe.contract("ij,jk->ik", a, b), a @ b))

# 2) 后端切换与基础设施
from pyqcd.tools import get_backend, get_backend_name, set_backend
print(get_backend_name())
set_backend("numpy")
xp = get_backend()

# 3) 格点 γ 矩阵与色因子
from pyqcd.lattice import gamma, sigma
print(gamma(4).shape, sigma(1, 2).shape)

# 4) 胶子短距系数（新增吸收模块，α_s/(4π) 口径）
from pyqcd.renorm import gluon_short_distance_c0
print(gluon_short_distance_c0(0.15, 2.0, 0.296))   # ≈ 1.4482477114698424
```

更多可运行片段（梯度流、I/O、裸矩阵元 AIC、匹配核与管线入口）见
[`references/api-cheatsheet.md`](references/api-cheatsheet.md) 与
[`references/quickstart.md`](references/quickstart.md)。示例只覆盖接口形状与最小数据流；
物理结论必须按领域技能的验收门另行验证。

## 常用入口速查

```bash
# 全量测试（无 pytest 依赖；先跑目标契约，再跑全量）
python -B -m pyqcd.testing
python -B -m pyqcd.testing._production_perf_gate_contract

# 核心示例/冒烟
python -m pyqcd.testing.demos.tmd_gradient_flow
python -m pyqcd.testing.tmd.pdf_workflow --smoke
python -m pyqcd.einsum.test --equation "ij,jk->ik" --shape "[4,4],[4,4]->[4,4]"

# 结构与格式门
bash skills/form/scripts/form-audit.sh --root . --strict --quiet
git diff --check
```

## 共享约定与高频坑（常见错误）

1. **先定轴、单位、符号再写代码**：完整契约见 `pyqcd-conventions`。最短版：
   规范场 `(Nt,Nz,Ny,Nx,4,3,3)`；语义轴 `(t,z,y,x,dir,color,color)`；
   空间链接方向 `d=0,1,2` 对应数组轴 `3-d`；梯度流参数 `tau=t/a²` 无量纲；
   物理流时间 `t=a²τ`；`z` 在 fm 与 GeV⁻¹ 间用 `ħc=0.1973269804 GeV·fm`。
2. **DR γ 基**：`gamma(0)=I`，`gamma(4)=γ_4`（时间），`gamma(5)=γ_1γ_2γ_3γ_4`；
   不要与 PyQUDA `gamma.gamma(bit)` 编号混淆；不要手写“全 +1 转置表”。
3. **复数与 dtype**：保留复数直到宇称/共轭/投影证明可实化；后端切换用
   `pyqcd.tools.set_backend`，不要把 `cupy`/`torch` 写死成直接 import。
4. **I/O**：新管线产物优先 HDF5（`save_tensor_h5`/`load_tensor_h5`），读取层兼容
   `.npy/.npz`；临时文件放 `data/tmp/`（被 `.gitignore` 忽略），不要写到 `/tmp` 跨回合。
5. **禁止反向依赖**：生产代码不 `import refer/`，也不 `import pyqcd.testing`；
   冻结回归基线位于 `pyqcd/testing/regression/baselines/`，不要改它们的“已验证物理结论”。
6. **冻结默认路径**：`pyqcd.renorm` 四个入口的默认路径有逐位黄金契约
   （`_renorm_default_golden_contract.py`）；新增能力只能通过可选参数/新函数进入。
7. **代码注释已齐全但不替代契约**：每个模块文件头有职责/公式/接口/注意；遇到
   描述与源码不一致，以源码+测试为准并顺手修正注释。
8. **修改 `refer/` 之外的技能/代码前先读根 `AGENTS.md` 的约束**；不要修改
   `skills/donghx`、`skills/sush`、`refer/**` 的只读外来内容。

## 验收门与交付检查

- 改动后至少：`python -B -m py_compile <files>`（或 `ast.parse`）、目标契约测试、
  `git diff --check`、`bash skills/form/scripts/form-audit.sh --root . --strict --quiet`。
- 若修改技能：同步 `skills/README.md` 与 `skills/AGENTS.md` 的注册表/链接；入口
  `SKILL.md` 保持 <500 行，长 API/公式放 `references/` 并补 `references/AGENTS.md`。
- 日志/归档：常驻 `log` 技能；若用户要求 push/tag，遵循根 `AGENTS.md` 与
  `tag` 技能（标签消息 `follow <前一标签>, ...; [<agent-name>].`，默认 `stabN`）。
- 运行环境 / EINSUM 调参 / 发布：`pyqcd-env-scnq`、`pyqcd-einsum`、`pypi-release`、
  `readthedocs`。

## 按需参考

| 文档 | 内容 |
|---|---|
| [`references/quickstart.md`](references/quickstart.md) | 环境、最小运行、测试/示例入口、排障与阅读路线 |
| [`references/module-map.md`](references/module-map.md) | 全库文件地图：每个模块职责/关键 API/依赖 |
| [`references/api-cheatsheet.md`](references/api-cheatsheet.md) | 常用导入路径与可复制示例（含新吸收模块） |

## 交接

- 物理/约定冲突 → `pyqcd-conventions`；
- 具体 TMD/重整化/分析/传播子/蒸馏/管线任务 → 对应 `pyqcd-*` 技能（见
  `skills/README.md` 与 `skills/AGENTS.md` 调用链）；
- 代码质量或性能问题 → `review`/`optim`/`debug`/`test`；
- 报告与 LaTeX → `pyqcd-docs`；运行日志 → `log`；命名/格式 → `form`。
