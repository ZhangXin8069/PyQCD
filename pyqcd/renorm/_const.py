"""QCD 常数：色因子、欧拉常数、π 与 1 圈运行耦合 α_s(μ)/(4π)。

本模块在 PyQCD 重整化子包（``pyqcd.renorm``）中的定位
------------------------------------------------------
这是整个 ``renorm`` 链最底层的**常量与耦合定义模块**：只依赖 NumPy，
不依赖任何其他 ``pyqcd`` 子模块，也不触碰格点数据或后端。所有上层模块
（``_matching``、``_zr``、``_nnlo``、``_soft``、``_gluon_matching`` 等）都
通过本模块取得 SU(3) 色因子、欧拉常数与一圈跑动耦合，因此这里也是
**耦合口径约定**（``α_s`` 与 ``A_s = α_s/(4π)`` 的区别）的唯一权威来源。

物理背景与约定
--------------
1. 色群取 ``SU(3)``：
   - 伴随表示（胶子）Casimir ``C_A = N_c = 3``；
   - 基础表示（夸克）Casimir ``C_F = (N_c²−1)/(2N_c) = 4/3``；
   - 活跃夸克味数默认 ``N_f = 3``（对应本库主要研究的 ``nf=3`` 系综）。
2. 一圈 QCD β 函数系数（按 ``dα_s/d ln μ² = −β₀ α_s²/(2π)`` 的常见格点约定）：
   ``b₀ = 11 − 2N_f/3``，对 ``N_f=3`` 得 ``b₀ = 9``。
3. 一圈跑动耦合采用
   ``α_s(μ) = 2π / [b₀ · ln(μ/Λ_QCD)]``，
   要求 ``μ > Λ_QCD > 0`` 且 ``b₀(nf) > 0``；否则直接抛 ``ValueError``
   （不会返回 NaN 或复数）。
4. 两套耦合写法必须严格区分：
   - ``alpha_s(mu)`` 返回**真实耦合** ``α_s(μ)``（无量纲）；
   - ``A_s(mu)`` 返回**zengch 代码惯例**的 ``α_s(μ)/(4π)``。
   两者相差 ``4π``。阴险之处在于 ``refer`` 与部分历史脚本把
   ``A_s`` 直接命名为 ``alpha_s``；本库把真实耦合显式命名为
   ``alpha_s``，需要真耦合时用 ``A_s(...) * 4π`` 还原，需要微扰展开
   参数 ``a_s`` 时用 ``A_s(...)``。上层 ``_matching.hR_PDF``、
   ``_zr.Z_MS``、``_tmdextract.tmd_matching_hybrid`` 均按此约定处理。
5. ``gammaE = 0.5772156649015329`` 是欧拉–马歇罗尼常数（``γ_E``），
   用于流时间对数 ``L_f = ln(2μ²t)+γ_E`` 与坐标空间对数
   ``L_z = ln(z²μ²e^{2γ_E}/4)`` 等组合。

公开 API 一览
-------------
- ``CA``：SU(3) 伴随表示 Casimir（``3.0``）。
- ``CF``：SU(3) 基础表示 Casimir（``4/3``）。
- ``Nf``：默认活跃夸克味数（``3.0``）。
- ``pi``：``numpy.pi``（双精度 π）。
- ``gammaE``：欧拉–马歇罗尼常数 ``γ_E``。
- ``b0(nf=Nf)``：计算一圈 β 函数系数 ``11 − 2nf/3``。
- ``alpha_s(mu, Lambda_QCD=0.23, nf=Nf)``：一圈跑动真实耦合 ``α_s(μ)``。
- ``A_s(mu, Lambda_QCD=0.23, nf=Nf)``：``α_s(μ)/(4π)``（zengch 惯例）。

数据流 / 上下游依赖
-------------------
- 上游：仅标准库与 ``numpy``；无格点/后端依赖。
- 下游：``pyqcd.renorm.__init__`` 原样 re-export 三个色因子、``gammaE``、
  ``pi``、``alpha_s``、``A_s``、``b0``；``_gradient_flow_quasi`` 自行定义了
  数值相同的 ``CA``；``_nnlo``/``_soft``/``_zr``/``_gluon_matching`` 直接
  从本模块导入。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> from pyqcd.renorm._const import CA, CF, alpha_s, A_s
>>> alpha_s(2.0)                 # μ=2 GeV 的一圈真耦合（约 0.3228）
>>> A_s(2.0)                     # 同一耦合除以 4π（约 0.02569，zengch 惯例）
>>> A_s(2.0) * 4 * 3.141592653589793  # 还原真耦合，与 alpha_s(2.0) 一致

注意事项 / 设计边界
-------------------
- ``alpha_s`` 与 ``A_s`` 都显式拒绝 ``bool``/``np.bool_`` 输入，防止
  Python 中 ``True == 1`` 被当成动量或味数悄悄接受。
- 输入统一 ``float`` 转换；非数值、``NaN``、``inf`` 或定义域外（``mu <= 0``、
  ``Lambda_QCD <= 0``、``mu <= Lambda_QCD``、``b0(nf) <= 0``）一律抛
  ``ValueError``，不做静默钳制。
- 本模块只有一圈耦合；更高阶 running 并未实现。若上层物理报告需要
  两圈耦合，必须由调用方显式传入 ``alpha_s`` 或另行实现，不得假定本模块
  给出两圈精度。
"""
import numpy as np

# ── 群论因子 ───────────────────────────────────────────────────────
# SU(3) 伴随表示的二次 Casimir：C_A = N_c = 3。
# 出现在胶子自能、胶子-胶子分裂与许多均匀匹配核的色因子中。
CA = 3.0        # SU(3) 伴随表示 Casimir
# SU(3) 基础表示的二次 Casimir：C_F = (N_c²−1)/(2N_c) = 4/3。
# 出现在夸克端点转换、迹归一化与 gq 匹配核中。
CF = 4.0 / 3.0  # SU(3) 基础表示 Casimir
# 默认活跃夸克味数；本项目主要参考系综均为 nf=3，
# 该值用于 b0()、alpha_s() 与 A_s() 的默认参数。
Nf = 3.0        # 活跃夸克味数（重整化群演化用）

# ── 数学常数 ───────────────────────────────────────────────────────
# 直接用 NumPy 的双精度 π，避免 Python float 与 NumPy 标量混用时出现
# 不同导入路径下的微小差异。
pi = np.pi
# 欧拉–马歇罗尼常数 γ_E（双精度字面值，与 scipy/mpmath 的常规值一致到
# 约 1e-16）；用于流时间对数与坐标空间 MS-bar 对数中的常数偏移。
gammaE = 0.5772156649015329  # 欧拉-马歇罗尼常数

# ── 跑动耦合 ───────────────────────────────────────────────────────
# b0 = 11 − 2 Nf/3（1 圈 β 函数系数）
# 注意：这里的 β₀ 采用常见格点 QCD 记法；上层 _nnlo 中同样以
# β₀ = 11 − 2nf/3 出现，用于 L_f² 系数与 RG 自洽检查。


def b0(nf: float = Nf) -> float:
    """一圈 QCD β 函数系数 ``b₀ = 11 − 2 nf / 3``。

    参数
    ----
    nf : float, 可选
        活跃夸克味数，默认取模块常量 ``Nf = 3.0``。

    返回
    ----
    float
        ``11 − 2·nf/3``。对 ``nf=3`` 为 ``9.0``，对 ``nf=4`` 为
        ``25/3 ≈ 8.3333``，对 ``nf=5`` 为 ``23/3 ≈ 7.6667``。

    说明
    ----
    - 本函数不校验 ``nf`` 的类型或定义域；调用方（如 :func:`alpha_s`）
      需自行保证 ``b0(nf) > 0``。若传 ``nf ≥ 16.5`` 会得到非正 β₀，
      :func:`alpha_s` 会拒绝该输入。
    - 返回值为 Python ``float``，便于与 NumPy 标量混合运算及格式化。
    """
    # 按 1-loop β₀ 公式直接计算；此处保持原式，不做额外取整或截断。
    return 11.0 - 2.0 * nf / 3.0


def alpha_s(mu: float, Lambda_QCD: float = 0.23, nf: float = Nf) -> float:
    """1 圈运行耦合 α_s(μ)（μ, Λ_QCD 单位一致，默认 GeV）。

    α_s(μ) = 2π / [b0 ln(μ/Λ_QCD)]

    参数
    ----
    mu : float
        重整化标度 μ（通常以 GeV 为单位，必须为有限正数）。
    Lambda_QCD : float, 可选
        QCD 标度 Λ_QCD（与 ``mu`` 同单位，默认 ``0.23`` GeV，必须为正）。
    nf : float, 可选
        活跃夸克味数（默认 ``Nf = 3.0``，必须使 :func:`b0` 为正）。

    返回
    ----
    float
        对应的一圈真实耦合 ``α_s(μ)``（无量纲）。默认参数
        ``mu=2.0, Lambda_QCD=0.23, nf=3`` 时约为 ``0.3228``。

    异常
    ----
    ValueError
        - 任一参数是 ``bool``/``np.bool_``；
        - 参数无法转为实数，或 ``mu``/``Lambda_QCD``/``nf`` 非有限；
        - ``mu <= 0`` 或 ``Lambda_QCD <= 0``；
        - ``mu <= Lambda_QCD``（此时对数非正，一圈公式无定义）；
        - ``b0(nf) <= 0``（大 ``nf`` 使渐近自由丧失，分母非正）。

    数值约定
    --------
    ``α_s`` 与 ``A_s`` 的区分见模块文档：本函数返回**真耦合**，
    而 :func:`A_s` 返回本函数结果除以 ``4π``。
    """
    # 显式拒绝布尔值：Python 中 bool 是 int 的子类，若不拦截，
    # True/False 会被当作 1.0/0.0 混入耦合运算。
    if any(isinstance(value, (bool, np.bool_))
           for value in (mu, Lambda_QCD, nf)):
        raise ValueError("mu、Lambda_QCD 与 nf 不得为布尔值")
    # 统一转换到 float；TypeError/ValueError 都归并为带明确信息的 ValueError。
    try:
        mu = float(mu)
        Lambda_QCD = float(Lambda_QCD)
        nf = float(nf)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "mu、Lambda_QCD 与 nf 必须是实数值") from exc
    # 定义域检查：标度必须为有限正数，否则对数或除法会得到 NaN/复数。
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("mu 必须是有限正数")
    if not np.isfinite(Lambda_QCD) or Lambda_QCD <= 0.0:
        raise ValueError("Lambda_QCD 必须是有限正数")
    # 一圈公式 ln(mu/Lambda_QCD) 要求 mu > Lambda_QCD 才得到正耦合。
    if mu <= Lambda_QCD:
        raise ValueError("alpha_s 的一圈定义域要求 mu > Lambda_QCD")
    b0_value = b0(nf)
    # 分母 b0·ln(...) 必须为正，故 b0 必须严格为正。
    if not np.isfinite(b0_value) or b0_value <= 0.0:
        raise ValueError("alpha_s 的定义域要求 b0(nf) > 0")
    # 一圈跑动公式：α_s(μ) = 2π / [b0 · ln(μ/Λ_QCD)]。
    return 2.0 * np.pi / (b0_value * np.log(mu / Lambda_QCD))


def A_s(mu: float, Lambda_QCD: float = 0.23, nf: float = Nf) -> float:
    """α_s(μ)/(4π)——zengch 代码惯例（fit_zr_new.py 用 alpha_s = A_s*4π）。

    参数、定义域与异常行为与 :func:`alpha_s` 完全一致，仅返回值多除以
    一个常数 ``4π``。

    返回
    ----
    float
        微扰展开参数 ``a_s ≡ α_s(μ)/(4π)``（无量纲）。默认参数下约
        ``0.02569``。

    说明
    ----
    - zengch 原版代码中的变量名 ``alpha_s`` 常指本函数的 ``A_s``，
      在 ``_nnlo``、``_zr.Z_MS`` 等位置需要真耦合时必须显式乘 ``4π``。
    - 本函数本身不做任何额外校验，而是直接复用 :func:`alpha_s` 的全部
      布尔/有限性/定义域检查。
    """
    # 复用 alpha_s 的完整输入校验与一圈公式，再除以 4π 转成 a_s 口径。
    return alpha_s(mu, Lambda_QCD, nf) / (4.0 * np.pi)
