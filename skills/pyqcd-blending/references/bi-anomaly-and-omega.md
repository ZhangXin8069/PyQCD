# Blending BI 异常向量筛选与 Ω 权重参考

来源：2026-12-25 吸收 `refer/donghx/_codex/Markdown/blending.md` 与
`Blending_fix.py`、`refer/sush/_distillation/bi_reorder.py`（只读参考，独立实现）。
上手先看 [`pyqcd-onboarding`](../../pyqcd-onboarding/SKILL.md)。

## 1. BI 异常向量规则

- BI 原始基底按时间片组织：每组 20 个向量，分成两个 10 向量子块；修正规则为
  **剔除每个 10 向量子块的第一个向量**（5 组 × 2 子块 = 10 个排除向量）。
- `C24P29/L24x72`：`exact=50`，排除原始索引 `50,60,70,80,90,100,110,120,130,140`；
  保留 `90` 个 BI 向量；若 `noise=500`，有效维数 `50+90+500=640`，noise 原始起点
  `150`（筛选后 `140`）。
- `F32P30/L32x96`：`exact=100`，排除 `100,110,…,190`；保留 `90`；`noise=200`
  时有效维数 `390`（noise 原始起点 `200`→筛选后 `190`）；`noise=400` 时 `590`
  （需覆盖原始 600 维的配套 perambulator）。
- 源汇轴同样按原始有序索引筛选：C24P29 `150→140`，F32P30 `200→190`。
- 必须保持原始文件标签/索引映射并在元数据记录筛选索引和有效维数，不能把筛选后
  数组当作原始 `Nev` 写回上游。

## 2. 代码 API（`pyqcd.vertex._eigcompress`）

```python
import numpy as np
import pyqcd.vertex as V

excluded = V.bi_anomaly_indices(50)     # [50,60,...,140]
kept = V.bi_kept_indices(650, 50)       # 640 indices, sorted
# kind: 'vector'（轴 -5，若数据维数 <5 用轴 0）、'peram'（轴 -2,-1）、'gen'（轴 -1）
filtered = V.filter_bi_modes(data, "vector", 50)   # 返回副本，原顺序保留
```

`filter_bi_modes` 不修改输入数组；各轴分别用 `bi_kept_indices(axis_len, exact)`；
薄链/传播子读取后先筛选基底轴再构造顶角与收缩。`bi_reorder.py` 的“先把排除项排到
前面再切片”的原地技巧未采纳：直接用有序索引筛选更易审计且不改变原文件。

## 3. Ω 加速权重（修正后参数）

在筛选后的子空间上重建 `Ω`：

```python
omega_c24 = V.create_omega_accelerate(
    24**3 * 3, exact=50,
    N_eigen=[100, 200, 300, 500, 800],
    N_sum=[18] * 5, N_extract=[9] * 5,
    noise=500, dim=2)              # shape (640, 640)
omega_f32 = V.create_omega_accelerate(
    32**3 * 3, exact=100,
    N_eigen=[100, 200, 400, 600, 800],
    N_sum=[18] * 5, N_extract=[9] * 5,
    noise=200, dim=2)              # shape (390, 390)
```

- 每个大组含 `18/9=2` 个子块，子块代表原始谱空间维数 `D_ℓ=N_eigen,ℓ/2`：
  C24P29 `[50,100,150,250,400]`；F32P30 `[50,50,100,100,200,200,300,300,400,400]`。
- 对同子块内 `r` 个不同指标（`r≤9`）的联合权重
  `w_r(D)=∏_{j=0}^{r−1}(D−j)/(9−j)=(D)_r/(9)_r`；一阶 `w1(D)=D/9`；
  二维权重对角 `D/9`、非对角 `D(D−1)/(9×8)`；不同子块相乘；exact 区权重 1。
- Noise 补空间维数 `D_noise=3 N_L³−N_exact−Σ_ℓ N_eigen,ℓ`：
  C24P29 `39522`，F32P30 `96104`；按实际 `N_noise` 给权重
  （对角 `D_noise/N_noise`，非对角 `D_noise(D_noise−1)/(N_noise(N_noise−1))`）。
- 权重对所有顶角只施加一次；四维 flow 场景的时间标签、B 方案跨时间片权重与本表
  的采样规则见上游物理参考，需按批次元数据核对，不得混用 A/B 方案。

## 4. 契约与验证

```bash
python -B -m pyqcd.testing._bare_fit_and_blending_contract  # 9 tests
python -B -m pyqcd.testing
```

测试锁定排除索引、各轴筛选后的形状/数值、`Ω` 形状 `(640,640)`/`(390,390)` 与
`D/9`、`D(D−1)/(9·8)`、`D_noise/N_noise` 权重；`create_omega_accelerate` 本身未修改。
