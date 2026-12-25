---
name: pyqcd-tmd-algorithm
description: |
  Use when implementing, porting, debugging, or validating PyQCD's gradient-flow
  renormalized nucleon gluon TMD-PDF algorithm, especially flowed Clover fields,
  explicit straight-line OPE channel identities, finite staple geometry,
  disconnected matrix elements, soft/rapidity layers, Collins–Soper evolution,
  matching, or continuum-limit tests; keep quasi-PDF prototypes distinct from a
  complete TMD result.
metadata:
  openclaw:
    emoji: 🧬
---

# pyqcd-tmd-algorithm — 物理到实现的算法契约

## 目的与边界

本技能把

\[
f_{g/N}^{[\Gamma]}(x,\boldsymbol b_\perp;\mu,\zeta)
\longleftarrow h_g^{\mathrm{flow}}(z,\boldsymbol b_\perp;P_z,\tau,\ell)
\]

映射为数组、接口、统计量和验证门，要求“方程—离散几何—代码—证据”闭环。它补充
`pyqcd-tmd-chain` 的六步总览；纯算符/关联函数推导转 `pyqcd-physics-correlator`，
纯谱式转 `pyqcd-physics-spectrum`，统计执行转 `pyqcd-statistics`。

参考代码只用于理解；实现必须留在 PyQCD 生产包内，不得反向依赖 `refer/` 或
`pyqcd.testing`。

## 按需参考

| 当前问题 | 必读 reference | 产出 |
|---|---|---|
| `tau/z/b`、Clover、staple、表示、路径、正负方向 | [`references/geometry.md`](references/geometry.md) | 几何与算符契约 |
| `C2*Lg`、soft/Z_R、CS、匹配、外推 | [`references/renormalization.md`](references/renormalization.md) | 重整化与提取方案 |
| 状态升级、门控顺序、失败边界 | [`references/validation.md`](references/validation.md) | 可审计的验收矩阵 |
| 真实 GPU 生产、CUDA 设备映射、C2/1D/2D OPE 批次与成本 | [`references/gpu-production.md`](references/gpu-production.md) | 可复现运行与资源证据 |
| 首次上手/模块地图/最小 API | [`pyqcd-onboarding`](../pyqcd-onboarding/SKILL.md) | 代码阅读路径与示例 |
| 胶子局域短距 OPE/匹配核/RGR-LRR 实现 | [`pyqcd-gluon-renorm/references/gluon-short-distance.md`](../pyqcd-gluon-renorm/references/gluon-short-distance.md) | 短距系数与匹配核映射 |

不涉及对应模式时只读相关 reference；跨层任务依次读取 geometry → renormalization →
validation。涉及真实 GPU、长批次缓存、断点恢复或本机设备映射时，先读
`gpu-production.md`，并在运行前重新探测实际设备能力。

## 四种状态

代码、日志和报告只能使用与证据相符的最高状态：

| 状态 | 最低证据 | 允许的结论 |
|---|---|---|
| 实现存在 | 函数或文件可调用 | 接口存在 |
| 测试通过 | 受控输入满足形状/数值断言 | 该断言通过 |
| 方案闭合 | soft、rapidity、流方案、匹配和尺度明确 | 可讨论方案内物理量 |
| 真实数据验证 | 真实逐组态三点、系统扫描和误差账本完成 | 可报告物理结果 |

当前已有 Wilson flow、Clover/对偶场强、直线 OPE、部分 staple/quasi-TMD、质子 2pt
和 Fourier/matching 原型；接口存在不等于完整核子胶子 TMD-PDF 完成。

## Step 0：先写算法契约

配置或元数据必须先固定：通道与 Lorentz 投影、纵向/横向轴、`z`、`b_perp`、独立
`staple_length`、无量纲 `tau=t/a²`、`Pz`、`mu`、`zeta`、表示、匹配阶数和 Fourier 约定。当前
已有显式 staircase 的二维 `b_perp=(b_x,b_y)` geometry/full-channel OPE producer、
独立 cache、audit v2 与 ratio-v3 统计入口，并已在 11 组态真实诊断子集运行；完整 TMD
方案仍缺 soft/rapidity、匹配和连续极限，也不能把路径顺序不同的离散结果混用。
source-resolved 核子 C2 使用 v3
`nopol/pol35` 极化身份、complex128 `(source,dt)` 与反周期边界；旧 v2 实数
nopol 合同不得迁移为 helicity 输入。ratio-v3 的 nopol 分母现已显式支持
`denominator_mode='complex'|'real'`（默认 complex，real 取 `Re C2`，对应主
`_disconnected`/donghx 约定）；11 组态实测约定差严格等于 `C2/Re C2` 相位因子，
P400 晚 `t_sep` 达 5.7σ（unpolarized），P000/P200 小于 0.2σ，跨约定比较必须声明模式。
中心几何与锚定几何不能混用，复数不能在证明
对称性前取实部或强行偶化。

每个产物记录 `a_fm`、格点体积、`tau`、流步长、`Pz_gev`、`z`、`b_perp`、`staple_length`、
方向、表示、Lorentz 通道、`mu`、`zeta`、阶数、seed、重采样、cov/SVD、命令行和代码版本。
若使用 test9 的持久缓存，还必须记录完整 canonical JSON、其 SHA-256 和 HDF5 属性；缓存
身份不能只由可读文件名或数组 shape 推断，详见 validation reference。

未指定扫描时，用 `b_perp=0`/非零横向向量、两个 `Pz`、两个有限 `ell`、两个邻近 `tau`
组成 smoke 矩阵；它只暴露几何/统计问题，不代表物理结果，且所有格点共享组态索引。

## 推荐数据流

每一步只消费上一步已通过的对象：

1. 输入：验证规范场形状、边界、SU(3) 近似幺正性和元数据。
2. 流化：每个 `tau` 都从同一原始 `U` 独立流化；核心数值调用不隐式跨调用缓存。
   `pipeline.step_tmd` 对一个 `tau` 只流化一次，并让 TMD 与 `t²E` 复用同一 `V_tau`；
   test9 的 `flow_gauge_for_config` 是另行显式校验身份的持久缓存，不得与调用内复用混称。
3. 算符：令 `i,j` 为 `z_dir` 之外的两个空间方向；一次
   `tmd_matrix_elements(_time)` 调用只预计算 `F_ti/F_tj/F_ij`，并在颜色闭合前把
   两端 Clover 场逐点投影到无迹部分。每个 `(z,b)` 只构造一条 staple 并复用于三项；
   该复用不跨调用，复数在最终有依据的投影前保留。
4. 软因子：独立计算同表示、同几何、同流时间的真空对象。
5. 外态：保存逐组态 `C2`、`Lg`、`C2*Lg`，做真空扣除和多个 `t_sep` 平台。
6. 统计：对 `z/b/ell/tau/±z/Pz` 使用共享索引的 block-jackknife/bootstrap。
7. 重整化：按明确方案应用 soft、短距比值、Z_R/混合和流到 MS 的系数
   （局域短距 OPE/端点/匹配核见 `renorm/_gluon_short_distance.py`、`_gluon_matching.py`；
   既有冻结入口与 golden 契约不得静默改写）。
8. 提取：按已证明的偶奇性质做 cos/sin 或复 Fourier，再用两动量提取 CS/匹配。
9. 外推：检查 `ell`、`tau→0`、`Pz→∞`、`a→0`、体积和拟合窗，分离统计/系统误差。
10. 归档：HDF5/JSON 保存数组、维度、单位、参数、seed、命令、版本和每个门的结果；
    test9 持久缓存按 canonical JSON + SHA-256 + HDF5 metadata 规则发布。

## 分析层的四道门

从矩阵元进入物理解读之前，比值/流时/tsep 分析必须依次过四道门；任一道不过，
状态只能停在 `diagnostic_only`：

1. **复数值门**：先取 `Re R`；虚部来自分母 C2 的相位，不是误差也不是信号。
   分母 `complex`/`real` 两种约定要显式声明并比较。
2. **流窗门**：`sqrt(8τ) < |z|,|b|`。窗内无格点时判「不可判定」，
   不能落到默认分支。`b≤4` 的网格上 τ/a²=3 的所有 b≥1 都在窗外；
   把 b 扩到 6 后 τ=2,3 才出现窗内点，且三个流时的**共同窗**只有
   `(z≥5, b=5,6)`——跨流时比较必须先取交集。
3. **功效门**：`σ` 小不等于差值为零。必须同时给出中位 `|ΔR|/|R_ref|`，
   并用**配对** JK（对差值）比较不同流时。
4. **平台门**：tsep 窗口要证明是平台而不是缩小范围的假象。本轮把 tsep 扩到 16
   后发现 P000 的 `|R|` 单调上升，5…10 不是平台。

具体误判实例、零成本 tsep 扩展配方和复用已发布拟合的做法见
[`references/validation.md`](references/validation.md) 的「比值分析层」一节。

要扩的是**几何轴**（`b`、`tau`）而不是分析层参数时，成本与风险都不同：full-channel
OPE 的 contract 键含 `b_list`，必须重新流化并重算，然后用「旧切片与已发布缓存
逐位一致」证明扩轴没有扰动旧区间；混用 P100/CuPy 会把判据降级为
`float32_equivalent`。配方见 `validation.md` 的「需要重算的批次轴扩展」与
`gpu-production.md` 的「混合后端生产」。

## 完整链的停止条件

只有“非零 `b_perp` + 有限 `ell` + 真实核子胶子三点 + 同几何 soft/rapidity 处理 +
胶子匹配 + 多尺度误差验证”全部有证据时，才称第一版完整链。否则使用“梯度流胶子
quasi-PDF 原型”“带 staple 的裸准关联函数”或“接口/测试骨架”等准确名称。逐门证据、
典型错误与当前 API 边界见上述 references。

## 路由与交接

- 统一轴序、单位、γ 和边界 → `pyqcd-conventions`；核子 2pt/3pt/Wick →
  `pyqcd-physics-correlator`；传播子与顺序源 → `pyqcd-propagator`。
- 重采样、协方差和窗口 → `pyqcd-statistics`；批量运行/IO/后端 → `pyqcd-pipeline` /
  `pyqcd-infra`；结果成文 → `pyqcd-docs`。
- 六步物理链和现有入口地图 → `pyqcd-tmd-chain`；首次上手/代码阅读路线 →
  `pyqcd-onboarding`；本技能只在实现契约、几何边界或物理验收需要时被调用。
