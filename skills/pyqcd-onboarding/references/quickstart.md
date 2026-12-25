# PyQCD 快速上手（环境、运行、测试与调试）

> 所有命令从仓库根目录执行（本机 `/home/zhangxin/PyQCD`）。首次进入先读根
> `AGENTS.md` 的「约定」与 `skills/pyqcd-conventions/SKILL.md`。

## 1. 环境与安装

- 依赖：Python ≥ 3.9；必装 `numpy>=1.23`、`h5py>=3.0`、`scipy>=1.10`；可选 extra：
  `pyqcd[cuda]`（cupy）、`pyqcd[torch]`、`pyqcd[plot]`（matplotlib）、
  `pyqcd[einsum]`（opt_einsum）。
- 若仓库有 `env.sh`，按需 `source ./env.sh` 进入已配置环境；不要修改系统级配置。
- 开发安装（在仓库根）：

  ```bash
  python -m pip install -e .          # 或先 source env.sh
  ```

- 检查装了什么（不主动 import 重依赖）：

  ```bash
  python -m pyqcd                     # version / native backend / subpackages
  python -m pyqcd --json              # 机器可读
  python -m pyqcd --gpu-probe         # CUDA 快路径是否真的可用
  ```

  原生 KUPL/CUDA 缺失时纯 Python 规划器仍可运行；不要只看“安装成功”而忽略原生
  构建提示。SC 集群环境/构建细节见 `skills/pyqcd-env-scnq/SKILL.md`。

## 2. 第一条最小命令

```python
import numpy as np
import pyqcd
import pyqcd.einsum as pe

print(pyqcd.__version__)
a, b = np.ones((2, 3)), np.ones((3, 4))
print(pe.contract("ij,jk->ik", a, b).shape)   # (2, 4)
```

物理模块的最小数据流示例见 `references/api-cheatsheet.md`；更完整的固定示例在
`docs/zh/usage.md` 与 `pyqcd/testing/demos/`。

## 3. 测试与回归入口

仓库不依赖 pytest，统一入口是 `pyqcd.testing`：

```bash
# 单个新契约（快速反馈；本轮新增两个）
python -B -m pyqcd.testing._gluon_matching_short_distance_contract
python -B -m pyqcd.testing._bare_fit_and_blending_contract

# 关键功能契约
python -B -m pyqcd.testing._nnlo_line_mass_tail_contract
python -B -m pyqcd.testing._production_branch_wiring_contract
python -B -m pyqcd.testing._renorm_default_golden_contract
python -B -m pyqcd.testing._tmd_physical_contract
python -B -m pyqcd.testing._gradient_flow_gluon_contract

# 全量（耗时数分钟；会运行 einsum/GPU/LaTeX 等相关环境契约）
python -B -m pyqcd.testing
```

判读规则：

- 退出码非零表示有失败；日志中逐行 `PASS/FAIL/SKIP` 给出契约名。
- 环境项（无 CUDA 驱动、无 LaTeX `physics.sty`、原生 KUPL 库未构建）可能与代码无关；
  先在干净基线对照或看失败原因里的 `KernelUnavailableError` / 缺库提示，再判断是否
  是本轮改动引入。**不要静默跳过失败**；在报告中列出失败集合与证据。
- 单条 einsum 方程/性能验证不是用临时脚本，而是：

  ```bash
  python -m pyqcd.einsum.test --equation "ij,jk->ik" --shape "[4,4],[4,4]->[4,4]"
  python -m pyqcd.einsum.test --equation "<eq>" --shape "<shapes>" --tune
  python -m pyqcd.einsum.verify_specialized "<eq>"   # 纯查询，不计算
  ```

  性能约定（先实测、生产尺寸、冻结默认等）见 `skills/pyqcd-einsum/SKILL.md` 与
  `pyqcd/einsum/AGENTS.md`。

## 4. 示例与管线入口

```bash
python -m pyqcd.testing.demos.tmd_gradient_flow          # 梯度流 TMD 全链示例
python -m pyqcd.testing.tmd.pdf_workflow --smoke         # TMD-PDF 冒烟（1 组态 1 动量）
python -m pyqcd.testing.tmd.pdf_workflow --only-plot --conf-ids 6250
python -m pyqcd.testing.tmd.verify_pdf_workflow <run_dir>
python -m pyqcd.testing.spectrum.effective_mass           # 谱学补充图
python -m pyqcd.testing.regression.consistency            # 冻结基线一致性
```

分析/回归脚本位于 `data/from-logs/logs/` 与 `pyqcd/testing/regression/`；它们通常
依赖历史归档数据，不能在缺数据的机器上直接跑通。新数据/临时文件写 `data/tmp/`
（被 `.gitignore` 忽略），不要写到 `/tmp` 作为跨回合状态。

## 5. 最小物理示例（纯 numpy 结构自检）

以下片段只验证形状/接口契约，不是物理验证结果；每一步的验收门见对应领域技能。

```python
import numpy as np
import pyqcd.gauge as G
import pyqcd.smear as S
import pyqcd.operator as O
import pyqcd.renorm as R
from pyqcd.tools import set_backend, get_backend

set_backend("numpy")
# 平凡规范场：所有链接为单位阵；布局 (Nt,Nz,Ny,Nx,dir,3,3)
U = np.zeros((2, 2, 2, 2, 4, 3, 3), dtype=np.complex128)
U[..., :, :, :] = np.eye(3)

# 1) 纯规范/涂抹
w = G.wilson_loop(U, 1, 1, 0, 1)
assert abs(complex(w) - 1.0) < 1e-12
V = S.stout_smear(U, nstep=1)
assert V.shape == U.shape

# 2) Clover 场强与对偶
F = {(mu, nu): G.clover_field_strength(U, mu, nu)
     for mu in range(4) for nu in range(4) if mu != nu}
dual = O.compute_dual_field_strength(F, 0, 1)
assert dual.shape == (2, 2, 2, 2, 3, 3)

# 3) Wilson flow（参数 tau = t/a^2，无量纲）
Vf = R.wilson_flow(U, tau=0.01, eps=0.01)
assert Vf.shape == U.shape
print("flow ok:", float(np.max(np.abs(Vf - U))))
```

更完整的 OPE/TMD/分析示例以 `docs/zh/usage.md` 和 `pyqcd/testing/demos/` 为准；
例如 `docs/zh/usage.md` 演示了 `gluon_ope_operator_z0`、`gradient_flow_renormalized_tmd`
与 `Bootstrap` 的用法。不要把这些结构自检写成“物理闭合”。

## 6. 读代码的推荐顺序

1. **根与子包规则**：`AGENTS.md` → `pyqcd/AGENTS.md` → 对应子包 `AGENTS.md`。
2. **看文件头**：每个生产模块顶部有中文「定位/背景/约定/接口/数据流/注意事项」；
   每个公开函数有参数、返回值、异常与公式说明。
3. **按数据流追**：
   - TMD/重整化：`lattice` → `gauge`/`smear` → `operator` → `renorm/_tmd.py`
     → `renorm/_zr.py`/`_hybrid.py` → `renorm/_tmdextract.py`/`_matching.py`
     → `renorm/_gluon_*` → `renorm/_extrapolate.py`；
   - 分析：`tools/_io.py` → `analysis/_analyse.py`/`_disconnected.py`/`_fitter.py`
     → `_bare_fit.py`/`_bare_sumratio.py`/`_ratio_fit.py` → `_ratio2pt.py` 等；
   - 管线：`pipeline/_config.py` → `_run_dir.py` → `_runner.py` → `_steps.py`/`_tmd9.py`；
   - 收缩引擎：`einsum/__init__.py` → `_api.py` → `_plan_py.py`/`_native_plan.py`
     → `_mixed.py`/`_kernel_*.py` → `pyqcd/einsum/AGENTS.md` → `cpp/**`。
4. **看测试/契约对照行为**：`pyqcd/testing/` 中同名 contract 文件提供可执行规格；
   先看断言再看实现。
5. **查技能获取领域流程**：`skills/README.md` 找最匹配的 `pyqcd-*` 技能。

## 7. 调试与排障清单

| 现象 | 先检查 |
|---|---|
| `ImportError` / 后端相关 | `pyqcd.tools.get_backend_name()`、是否安装对应 extra、是否误直接 `import cupy/torch` |
| 张量形状错误 | 是否正确遵循 `(Nt,Nz,Ny,Nx,4,3,3)` 与轴映射 `d -> 3-d`；读对应模块文件头的形状约定 |
| 数值/符号不符 | DR γ 约定、Fourier 相位符号、反周期边界符号与复共轭；用小型合成数据检验极限 |
| 拟合不收敛/协方差奇异 | 看 `FitParams`/`fit_identifiability`、SVD cut、自由度、prior；参考 `pyqcd-statistics` |
| 依赖缺失（matplotlib/h5py/scipy） | 确认是必装/可选；不要为测试临时改全局环境或写系统目录 |
| 文件读不了/找不到 | 数据路径参数化（run_dir/data_root），检查 `tools/_io.py` 约定；临时文件放 `data/tmp/` |
| 测试失败但疑似环境 | 看失败原因（GPU/原生/LaTeX）；在干净基线复核失败集合；报告中保留证据 |
| 修改 renorm 默认入口后 golden 失败 | 默认路径冻结；改为可选参数/新函数，并跑 `_renorm_default_golden_contract` |

## 8. 交付前检查

```bash
python -B -m py_compile <changed.py>            # 或 ast.parse
python -B -m pyqcd.testing.<target contract>
python -B -m pyqcd.testing                      # 全量回归（记录失败集合）
git diff --check                                # 冲突标记/行尾空白
bash skills/form/scripts/form-audit.sh --root . --strict --quiet
```

- 新增/改动功能请同时更新模块 docstring、对应技能/README/AGENTS 注册表和测试；
- 修改技能时：保持 `SKILL.md` 入口 < 500 行、长内容放 `references/`、同步
  `skills/README.md` 与 `skills/AGENTS.md`；
- 用户要求提交/推送/标签时遵循根 `AGENTS.md` 与 `tag` 技能；日志归档按 `log` 技能。
