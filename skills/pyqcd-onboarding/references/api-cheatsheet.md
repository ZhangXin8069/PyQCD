# PyQCD API 速查（常用入口与最小示例）

> 所有公开入口也可从顶层子包访问：`import pyqcd.analysis as A`、
> `import pyqcd.renorm as R` 等。下面签名以当前源码为准；完整参数说明看对应函数
> docstring 与文件头注释。示例是接口/形状演示，不作物理验收结论。

## 0. 最常用导入矩阵

| 需求 | 导入 |
|---|---|
| 收缩引擎（opt_einsum 兼容） | `import pyqcd.einsum as pe` |
| 后端/精度/I-O/环境 | `from pyqcd.tools import set_backend, get_backend, get_backend_name, set_precision, save_tensor_h5, load_tensor_h5` |
| 格点常数/γ/σ/CG | `import pyqcd.lattice as L` |
| 规范观测量/涂抹 | `import pyqcd.gauge as G`, `import pyqcd.smear as S` |
| Clover/胶子 OPE | `import pyqcd.operator as O` |
| 梯度流/TMD/匹配/Z_R | `import pyqcd.renorm as R` |
| 分析/拟合/比例/裸矩阵元 | `import pyqcd.analysis as A` |
| 管线编排/配置 | `import pyqcd.pipeline as P` |
| 顶点/本征压缩/Ω | `import pyqcd.vertex as V` |
| Wick/重子算符/动态收缩 | `import pyqcd.contraction as C` |
| 资源探测 | `import pyqcd.parallel as Par` |
| 版本/子包清单 | `import pyqcd; pyqcd.__version__`；CLI `python -m pyqcd` |

## 1. 收缩引擎 `pyqcd.einsum`

```python
import numpy as np
import pyqcd.einsum as pe

a = np.arange(12, dtype=complex).reshape(3, 4)
b = np.arange(20, dtype=complex).reshape(4, 5)
c = pe.contract("ij,jk->ik", a, b)
path, info = pe.contract_path("ij,jk->ik", a, b)
expr = pe.contract_expression("ij,jk->ik", (3, 4), (4, 5))
assert np.allclose(c, a @ b) and np.allclose(expr(a, b), a @ b)

with pe.shared_intermediates() as cache:
    pe.contract("ab,bc->ac", a[:, :3], a[:3, :2])
    pe.contract("ab,bc->ac", a[:, :3], a[:3, :2])
    print(pe.count_cached_ops(cache))

print(pe.build_info())               # backend/native library/build config
rep = pe.query_specialization("ij,jk->ik")   # 纯查询，不执行
print(rep["matched"])

# torch 操作数按类型自动走 torch.einsum；numpy 操作数走原生/规划器路径
import torch
ta = torch.randn(3, 4, dtype=torch.complex128)
tb = torch.randn(4, 5, dtype=torch.complex128)
assert pe.contract("ij,jk->ik", ta, tb).shape == (3, 5)
```

命令行：

```bash
python -m pyqcd.einsum.test --equation "ij,jk->ik" --shape "[3,4],[4,5]->[3,5]"
python -m pyqcd.einsum.test --equation "ij,jk->ik" --shape "[3,4],[4,5]->[3,5]" --tune
python -m pyqcd.einsum.verify_specialized "ij,jk->ik"
```

性能、冻结默认、`kernel_force`、profile/tune、原生 ABI 见
`skills/pyqcd-einsum/SKILL.md` 与 `pyqcd/einsum/AGENTS.md`。

## 2. 后端、精度与 I/O（`pyqcd.tools`）

```python
import numpy as np
from pyqcd.tools import (
    set_backend, get_backend, get_backend_name, get_precision,
    set_precision, save_tensor_h5, load_tensor_h5,
)

set_backend("numpy")                # 也支持 "cupy"、"torch"（需对应 extra）
print(get_backend_name(), get_precision())
xp = get_backend()                  # numpy-like 模块（或 torch 适配层）
x = xp.asarray(np.ones((2, 3), dtype=np.complex128))

# HDF5 是新管线统一持久化入口（支持 numpy/cupy/torch）
save_tensor_h5(x, "data/tmp/demo.h5", dataset="tensor")
y = load_tensor_h5("data/tmp/demo.h5", dataset="tensor", backend="numpy")
assert y.shape == (2, 3)

# torch 全局精度切换仅影响 torch 路径
set_precision("complex64")
set_precision("complex128")
```

签名：

- `set_backend(name, device=None)` → 切换全局后端；`get_backend()`、`get_backend_name()`。
- `set_precision(complex_dtype)` / `get_precision()`（影响 torch 全局复数 dtype）。
- `save_tensor_h5(arr, file_path, dataset='data', verbose=False)`、
  `load_tensor_h5(file_path, dataset='data', backend='numpy', device=None, verbose=False)`。
- 旧数据：`readin_eigvecs`、`readin_peram`、`readin_vdv_all`、`readin_vvv_all`、
  `write_data_ascii`/`read_data_ascii`；环境快照 `dump_env`。

## 3. 格点常数、γ、σ 与 SU(2)（`pyqcd.lattice`）

```python
import pyqcd.lattice as L

assert (L.Nc, L.Nd, L.Ns) == (3, 4, 4)
g4 = L.gamma(4)          # 4x4 时间方向 DR γ4
g5 = L.gamma(5)          # = γ1 γ2 γ3 γ4（DR 基 diag(1,1,-1,-1)）
gg = L.gamma(0)          # 恒等哨兵
cg = L.cg_coefficient(1, 0, 1, 0, 2, 0)   # SU(2) Clebsch-Gordan
c = L.SU2combine([(1, 1), (1, -1)])
```

注意：`gamma(0)=I`；`gamma(4)` 是时间方向 γ4（不是 γ0）；`gamma(5)=γ1γ2γ3γ4`。
`sigma(i)` 返回 Pauli 矩阵；`Mom_times_sigma` / `Mom_cross_sigma` 做动量—σ 缩并。

## 4. 规范观测量与涂抹（`pyqcd.gauge`, `pyqcd.smear`）

```python
import numpy as np
import pyqcd.gauge as G
import pyqcd.smear as S

U = np.zeros((2, 2, 2, 2, 4, 3, 3), dtype=np.complex128)
U[..., :, :, :] = np.eye(3)
print(G.wilson_loop(U, 1, 1, 0, 1))          # ≈ 1
print(G.polyakov_loop(U).shape)
F12 = G.clover_field_strength(U, 1, 2)       # (2,2,2,2,3,3)
q = G.clover_topological_charge(U)           # 拓扑荷密度/总量见 *average 变体
Vstout = S.stout_smear(U, nstep=1)           # 保持 (Nt,Nz,Ny,Nx,4,3,3)
Vhyp = S.hyp_smear(U)
```

布局固定：规范场 `(Nt,Nz,Ny,Nx,4,3,3)`，语义 `(t,z,y,x,dir,color,color)`，
方向标签 `0=x,1=y,2=z,3=t`。`clover_field_strength` 返回 `(Nt,Nz,Ny,Nx,3,3)`。

## 5. 梯度流与胶子/TMD 算符（`pyqcd.renorm`, `pyqcd.operator`）

```python
import numpy as np
import pyqcd.operator as O
import pyqcd.renorm as R

# trivial gauge field (shape (Nt,Nz,Ny,Nx,4,3,3))
U = np.zeros((2, 2, 2, 2, 4, 3, 3), dtype=np.complex128)
U[..., :, :, :] = np.eye(3)

# Wilson flow: tau = t/a^2 (dimensionless), RK3
V = R.wilson_flow(U, tau=0.01, eps=0.01)
E = R.flow_action_density(V)
print(float(np.mean(np.real(E))))

# Clover field strength / dual
F = {(mu, nu): O.plaquette_clover(V, mu, nu)
     for mu in range(4) for nu in range(4) if mu != nu}
Fdual_01 = O.compute_dual_field_strength(F, 0, 1)

# 非局域胶子 OPE（传原始/流化规范场与 Lorentz/方向参数；先读 OPEChannelSpec/校验约束）
# O.gluon_ope_channel(gauge, channel, delta_z, Nt, Nx, ...)

# 胶子 TMD 组合 O = M^{ti;ti}+M^{tj;tj}-2M^{ij;ij}
mat = R.gradient_flow_renormalized_tmd(
    U, tau=1.0, z_list=[0, 2, 4], b_list=[0], z_dir=2, b_dir=0)
assert np.shape(mat) == (3, 1)

# 物理流时间换算：t[GeV^-2] = tau * (a_fm/hbarc)^2
t_gev_m2 = R.flow_time_gev_m2(1.0, a_fm=0.1)
```

`staple_wilson_line`、`gluon_tmd_operator`、`tmd_matrix_elements`、
`full_channel_tmd_ope_time` 等满足同一 `(Nt,Nz,Ny,Nx,...)` 约定；完整几何与
验收门见 `pyqcd-tmd-algorithm`。`R.match_one`、`R.gradient_flow_to_quasi_coefficients`
用于有限流端点转换；默认路径受黄金契约锁定。

## 6. 重整化、匹配、局域短距 OPE 与 RGR/LRR（`pyqcd.renorm`）

```python
import numpy as np
import pyqcd.renorm as R

# 两圈有限转换 / 胶子端点 / 短距 C0
print(R.local_ratio_factor("V", 0.296, L=0.5, order=2))
print(R.gluon_endpoint_factor("U", 0.296, L=0.5, order=2))
print(R.short_distance_c0(0.15, 2.0, 0.296, order=2))

# 新增：胶子 ratio-scheme 匹配核与 OPE 矩
c0 = R.gluon_short_distance_c0(0.15, 2.0, 0.296)     # ≈ 1.4482477114698424
print(c0)
K_raw = R.gluon_ratio_kernel(np.array([-2.0, 0.4, 2.0]), 1.5, 2.0)
print(R.gluon_momentum_kernel_gg("unpolar", 0.4, 1.2, 0.296))
print(R.gluon_momentum_kernel_gq("unpolar", -0.5, 1.2, 0.296))
print(R.gluon_ope_moment_coefficients("unpolar", 0, 0.296, 1.0))
print(R.lo_splitting_moment("P_qq", 1))               # -16/9
print(R.gluon_apv_renormalon_sum(0.296))              # ≈ 0.42695745184
print(R.singlet_rgr_evolution(0.296, 0.35)["J"])

# 局域短距 OPE / Z_MS / ζ_eff / 归一化端点
print(R.gluon_local_spin2_coefficients("T-S", 0.296, 1.0))
print(R.gluon_local_tensor_projections(0.5, 0.2))
print(R.gluon_local_zms_reference("T-S", 0.296, 1.0, X_g=0.5, X_sigma=0.01))
print(R.gluon_normalized_endpoint_factor(0.296, 1.0, j1=0.4, j2=-0.7))
print(R.gluon_t_minus_s_rgr_reference(
    0.15, 2.0, 0.296, alpha_s_mu_i=0.35, scale_c=1.0))

# Z_R / hybrid / λ 外推 / NLO matching 既有入口
# R.fit_ZR(...), R.hR_z_Pz(...), R.fit_hR_lambda(...), R.hR_x(...)
# R.hR_PDF(...), R.tmd_matching_hybrid(...), R.fit_hR_PDF_extrap_boot(...)
```

通道命名：`gg` 支持 `unpolar`、`unpolar_c`、`unpolar_tijz`、`unpolar_zijz`、
`helicity`（=`helicity_tijz`）、`helicity_tijz_minus_ijtz`、
`helicity_zijt_plus_ijtz`、`helicity_zijz`、`helicity_tijt`、`trans1`、`trans2`、
`trans_zijz`；`gq` 支持对应 unpolar/helicity 变体，transversity 为 0。耦合口径：
匹配核内是 `α_s C_A/(2π)` / `α_s C_F/(2π)`（动量 gq 对称化为 `α_s C_F/(8π)`），
而 `a_s=α_s/(4π)` 用于局域 OPE/端点因子/OPE 矩前因子；不要混用旧 `C0` 常数
`3/2`（`R.scheme_c0_coefficient` 是冻结历史入口）与新项目常数 `8/3`
（`R.gluon_short_distance_c0`）。

`R.hR_x`、`R.hR_PDF`、`R.match_one`、`R.tmd_matching_hybrid` 的**默认路径冻结**
（`pyqcd/testing/_renorm_default_golden_contract.py`）；新增能力用可选参数/新函数。

## 7. 分析、拟合与裸矩阵元（`pyqcd.analysis`）

```python
import numpy as np
import pyqcd.analysis as A

rng = np.random.default_rng(0)
data = rng.standard_normal((20, 5))
samples = A.Bootstrap(data, Nconf_axes=0, M=100, N=0)
print(sorted(samples))                       # data_mean/data_err/data_sample

# 新裸拟合契约（无数据依赖的确定性规则）
tmin, tmax = A.physical_t_separation_interval(0.105, 0.65, 0.90)  # (7, 8)
wins = A.contiguous_t_windows([7, 8, 9])      # 全部连续子窗
aic = A.omission_penalized_aic(12.0, 2, 1)   # χ² + 2k + 2 N_omit
w = A.aic_weights(np.array([10.0, 12.0]))
anchor = A.anchor_index(np.arange(5)*0.1, 0.3)  # 2（阈值点归固定锚）
ratio = np.array([1., 2., 4., 6., 8.], dtype=complex)
fac = A.adjacent_anchor_factors(ratio, anchor)
M = A.reconstruct_adjacent_amplitudes(ratio[0], fac, anchor)
assert np.allclose(M, ratio)

print(A.symmetric_two_state_parameter_count(1, 1, False))   # 4
print(A.joint_c2_rational_parameter_count(1, 1, False))     # 7
r = A.symmetric_two_state_ratio(7.0, 3.0, 0.5, 0.2, -0.05, 0.4)
print(A.gap_lattice_from_gev(0.2, 0.105))

# 既有分析入口（需要对应数据目录/参数对象）
# A.fit_ratio(data_for_fit, resam_type='boot')
# A.fit_forward_sumratio_difference(ratio_samples, ratio_original, tmin=6)
# A.run_ratio2pt(...), A.run_energy(...), A.run_fh(...), A.run_bare_matrix(...)
# A.fit_dispersion(...), A.calculate_gradient_flow_tmd_ratios_2d(...)
```

## 8. 顶点/压缩/BI 筛选（`pyqcd.vertex`）

```python
import numpy as np
import pyqcd.vertex as V

# 本征矢正交化/压缩
# V.normalize(vectors), V.orthnormal_append(...), V.compress_matrix_V4(...)
idx = V.bi_anomaly_indices(50)      # [50,60,...,140]（5组×20，每10子块首项）
kept = V.bi_kept_indices(650, 50)   # 640 个保留索引
omega = np.asarray(V.create_omega_accelerate(
    24**3*3, exact=50, N_eigen=[100,200,300,500,800],
    N_sum=[18]*5, N_extract=[9]*5, noise=500, dim=2))
assert omega.shape == (640, 640)
filt = V.filter_bi_modes(np.zeros((650, 1, 1, 1, 1)), "vector", 50)
assert filt.shape[0] == 640
```

也可以直接 `V.filter_bi_modes(data, kind, exact)` 对 `vector`（轴 `-5`，低维时 0）、
`peram`（轴 `-2,-1`）或 `gen`（轴 `-1`）筛选，返回保留原始顺序的副本。

## 9. 收缩与管线（`pyqcd.contraction`, `pyqcd.pipeline`）

```python
import pyqcd.contraction as C
import pyqcd.pipeline as P

# Wick 收缩：operators 由重子/介子 Γ 链等定义，注册表填真实 perambulator/顶点/Γ
# C.wick_contraction(...), C.dynamic_contraction(...), C.identify_equivalent_diagrams(...)
# C.split_hadrons(...), C.conjugate_operator(...), C.parity_and_boundary(...)
# C.seq_peram(...), C.contract_donghx_2pt_pair(...)

# 管线（默认 9 步；实际运行需配置数据路径/组态与后端）
# P.run_pipeline(steps=('env','vertex','2pt','ope','3pt','4pt','analysis','plots','report'),
#                conf_ids=[6250], run_dir=None)
# P.step_tmd(config, run_dir, gauge, tau, z_list, b_list, z_dir=2, ...)
# P.make_run_dir(tag="vYYYYMMDDHHMM"), P.step_env(conf_ids=[...])
# P.check_raw_data(...), P.check_input_arrays(...), P.ProgressLog(...)
```

`pyqcd.pipeline._steps.run_pipeline` 是完整实现，`_runner` 提供兼容入口；
`_tmd9.py` 是 test9 多动量/极化缓存与严格持久化路径。先读 `pyqcd-pipeline` 技能。

## 10. 资源探测（`pyqcd.parallel`）

```python
import pyqcd.parallel as Par
info = Par.detect_resources()
print(Par.cpu_threads(), Par.gpu_info(), Par.total_memory_mb(), Par.free_disk_mb())
```

只读探测，不启动子进程/不调度任务（MPI 任务级并行已删除）。

## 11. 新增吸收模块（2026-12-25）

| 模块 | 用途 | 主要入口 |
|---|---|---|
| `pyqcd/renorm/_gluon_matching.py` | 统一论文胶子一圈坐标/动量匹配核 + OPE 矩 + ratio 分母 shift + LO splitting + 项目 note `unpolar_c` 核 + APV/RGR | `gluon_momentum_kernel_gg/gq`、`gluon_coordinate_kernel_gg/gq`、`gluon_ratio_kernel*`、`gluon_ope_moment_coefficients`、`gluon_ratio_moment_*`、`lo_splitting_*`、`gluon_apv_renormalon_sum`、`singlet_rgr_evolution` |
| `pyqcd/renorm/_gluon_short_distance.py` | 局域短距 OPE/投影/Z_MS/ζ_eff + GF 端点因子 + 项目 C0 + T−S RGR+LRR | `gluon_local_*`、`gluon_normalized_endpoint_factor`、`gluon_short_distance_c0`、`gluon_t_minus_s_rgr_reference` |
| `pyqcd/analysis/_bare_fit.py` | 物理窗/子窗/AIC/fallback/anchor/两态模型 | `physical_t_separation_interval`、`contiguous_t_windows`、`omission_penalized_aic`、`aic_weights`、`select_aic_candidates`、`anchor_index`、`adjacent_anchor_factors`、`reconstruct_adjacent_amplitudes`、`symmetric_two_state_*`、`joint_c2_rational_*` |
| `pyqcd/vertex/_eigcompress.py`（追加） | Blending BI 异常向量筛选 | `bi_anomaly_indices`、`bi_kept_indices`、`filter_bi_modes` |

每个模块顶部 docstring 与函数 docstring 有公式、参数、返回值、异常与边界；对应契约
见 `pyqcd/testing/_gluon_matching_short_distance_contract.py` 与
`pyqcd/testing/_bare_fit_and_blending_contract.py`。
