"""
流化开放 Wilson 线的局域质量核与 H3 对数差模型。

物理对象
--------
四维 Euclidean、Landau 规范、树级流化传播子

    D̃_{μν}(p;t) = e^{−2tp²}/p² · (δ_{μν} − p_μp_ν/p²)

给出的开放直 Wilson 线 ``W_R(z,t)`` 的局部有效质量

    μ_R(z,r) ≡ −∂_z ln W_R(z,r) = d_R^{(1)} K(r,z) + O(g⁴),
    d_R^{(1)} = α_s C_R/√π,   r ≡ √(8t),
    K(r,z) = (1/r)·F(z/r),

    F(x) = erf(x) + (1/(2√π))[ (2e^{−x²}−3)/x + (1−e^{−x²})/x³ ],

满足 ``F(0)=0``、``F(∞)=1``，故 ``K → 1/r``（有限长度时 ``μ_R`` 取 ``d/r``）。

长距离展开与 H3
---------------
    K(r,z) = 1/r − 3/(2√π z) + r²/(2√π z³) + R_K(r,z),
    R_K = −erfc(z/r)/r + e^{−z²/r²}/(√π z) − r²e^{−z²/r²}/(2√π z³),

对同一表示的两个 flow 半径 ``r_i, r_j`` 取差时共同 ``1/z`` 项相消，剩余幂次
修正从 ``z⁻³`` 开始：

    μ_i − μ_j = d(1/r_i − 1/r_j) + (d/(2√π))(r_i²−r_j²)/z³
                + d[R_K(r_i,z) − R_K(r_j,z)],

积分后得到对数差

    D_i(z) = ln W(z,r_i) − ln W(z,r_ref)
           = −d·z·Δ(1/r)_i + B_i + k₃·Δr_i²/(2z²) + …,

自由模型 ``D_i^{H3}(z) = −d z Δ(1/r)_i + B_i + k₃ Δr_i²/(2z²)`` 只保留该形状、
放开修正幅度；只有在一圈共同幅度近似下才有 ``k₃ = d/(2√π)``，拟合中不施加该
关系、也不限制 ``k₃`` 符号。

局部斜率形式与有限段差分
------------------------
    d_eff,ij(z) = d − k₃·r_i r_j (r_i+r_j)/z³,
    H₃,ij[z_L,z_R] = (r_i²−r_j²)/Δu_ij · (z_L⁻²−z_R⁻²)/(2(z_R−z_L))。

有限长段必须用精确有限差分，不能用中点 ``z⁻³`` 代替。

参数计数
--------
``N_f`` 个 flow 取定一个参考后只有 ``N_f−1`` 组独立对数差，每组一个截距，
外加共同 ``d`` 与 ``k₃``，共 ``N_f+1`` 个参数。两 flow 三长度是 3 数据 / 3 参数
（零自由度，不能作质量检验）。仅依赖 ``z`` 的项 ``c_flow·t_f`` 与 ``d`` 项在单一
两 flow 对上严格共线，不能额外自由拟合来分离。

文献
----
推导见 ``refer/donghx/_codex/Markdown/linear_devergence.md`` §17.1–17.6
（树级流化传播子 → 位置空间 ``D_zz`` → ``F(x)`` 闭式 → H3 形状）。

本模块在 PyQCD 物理链中的定位
----------------------------
这是 ``pyqcd.renorm`` 中**流化开放 Wilson 线局域质量核**的纯解析层：
只做闭式函数求值与模型矩阵构造，不读取数据、不拟合、不依赖后端。
它服务于梯度流重整化 TMD/线性发散分析：由树级流化传播子给出的
``K(r,z)``、长距余项 ``R_K``、H3 对数差模型与有限段差分，供报告与契约
测试核对流时间/长度依赖，亦为 ``_nnlo`` 的流对数口径提供对照。

单位与参数约定
--------------
- 长度输入 ``z_fm, r_fm, r_i_fm, r_j_fm, z_left_fm, z_right_fm`` 均以 **fm**
  输入；物理换算使用 CODATA ``ħc = 0.1973269804 GeV·fm``（函数参数默认值
  ``hbarc_gev_fm=0.1973269804``），与 ``_ensembles.fm_to_GeV=0.197`` 不同。
- 返回物质量 ``line_mass`` 用 GeV；其余核函数为无量纲形状。
- ``one_loop_amplitude`` 返回 ``d^{(1)} = α_s C_R/√π``：
  夸克线取 ``C_R=C_F=4/3``，胶子线取 ``C_A=3``（通过 ``casimir`` 传入）。
- 小 x 稳定分支分界 ``|x| < 0.1`` 走 5 项 Taylor（到 x⁸），避免 erf 与
  有理项相消损失有效位；``x≥0.1`` 用 ``−expm1(−x²)`` 稳定形式。

公开 API 一览
-------------
- ``flow_radius(tau, a_fm, hbarc_gev_fm=...)``：流半径 ``√(8τ)·a``（fm）。
- ``one_loop_amplitude(alpha_s, casimir=CF)``：一圈幅度 ``α_s C_R/√π``。
- ``line_mass_kernel(x)``：``F(x)``，``K(r,z)=(1/r)F(z/r)`` 的形状因子。
- ``line_mass_kernel_remainder(x)``：``R_K`` 的 ``r·R_K`` 无量纲余项。
- ``line_mass(z_fm, r_fm, alpha_s, casimir=CF, hbarc_gev_fm=...)``：
  局域有效质量 ``μ_R(z,r)``（GeV）。
- ``effective_slope(z_fm, r_i_fm, r_j_fm, d, k3)``：
  两 flow 半径差的局部斜率模型 ``d − k₃ r_i r_j (r_i+r_j)/z³``。
- ``finite_segment_kernel(z_left_fm, z_right_fm, r_i_fm, r_j_fm)``：
  有限段差分系数 ``H₃,ij[z_L,z_R]``。
- ``h3_log_difference(z_fm, r_fm, d, k3, reference=0, intercepts=None)``：
  H3 自由模型的 ``N_f−1`` 组对数差 ``D_i(z)``。

数据流 / 上下游依赖
-------------------
- 上游：``math``、``numpy``、``scipy.special.erf/erfc``、``_const.CF/CA/pi``。
- 下游：``_nnlo``/报告与契约测试核对；``__init__`` re-export 8 个公开入口；
  ``_tail`` 与 ``_nnlo`` 在流时间/尾部推导中共享相同 ħc 约定。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> mu = line_mass([0.1, 0.2, 0.3], 0.15, alpha_s=0.296, casimir=CF)
>>> D = h3_log_difference(z_grid, [0.12, 0.18, 0.24], d=0.3, k3=0.1)
>>> H3 = finite_segment_kernel(0.15, 0.25, 0.12, 0.18)

注意事项 / 设计边界
-------------------
- 本模块只给树级闭式与一圈幅度，不含两圈系数、非微扰拟合或数据接口；
  长距展开只在 ``z ≫ r`` 有定义，余项公式在输入 ``x<=0`` 时直接抛错。
- ``line_mass_kernel_remainder`` 要求严格 ``x>0``；而 ``line_mass_kernel``
  支持 x=0（F(0)=0）与负 x（奇函数分支），两者定义域不同，勿混用。
- 拟合模型中 ``k₃`` **不限制符号**，且 ``N_f+1`` 个参数在 2 flow×3 长度
  数据上为零自由度，不能作质量检验；两 flow 对的 ``c_flow·t_f`` 与 ``d``
  项严格共线，不能靠拟合分离。
- 有限长段必须用 ``finite_segment_kernel`` 的精确差分，不能以中点
  ``z⁻³`` 代替。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import erf, erfc

from ._const import CF, CA, pi


def _positive(name, value):
    """把输入校验为有限正实数并返回 Python float。

    拒绝 bool/np.bool_、非数值、NaN/inf 与 ≤0 值；异常信息包含参数名。
    本模块多个物理量（τ、a、α_s、C_R、半径、长度）都要求严格为正，
    故统一使用此 helper 而非散落的重复检查。
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 必须是有限正数")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限正数") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} 必须是有限正数")
    return value


def flow_radius(tau, a_fm, hbarc_gev_fm=0.1973269804):
    """``r_f = √(8τ)·a``，返回 fm。

    参数
    ----
    tau : float
        无量纲流时间 ``t/a²``（严格正）。
    a_fm : float
        格距（fm，严格正）。
    hbarc_gev_fm : float, 可选
        ``ħc``（GeV·fm，默认 CODATA 0.1973269804）；仅用于接口/单位声明
        校验，实际公式只用 a_fm，因为 r_f 与 ħc 单位无关。

    返回
    ----
    float：流半径 ``r_f = sqrt(8·tau)·a_fm``（fm）。与 ``line_mass`` 中的
    无量纲比值 ``x = z/r`` 配合：r 越大涂抹越宽。
    """
    tau = _positive("tau", tau)
    a_fm = _positive("a_fm", a_fm)
    hbarc_gev_fm = _positive("hbarc_gev_fm", hbarc_gev_fm)
    return math.sqrt(8.0 * tau) * a_fm


def one_loop_amplitude(alpha_s, casimir=CF):
    """``d^{(1)} = α_s C_R/√π``（``C_R = C_F`` 基础表示、``C_A`` 伴随表示）。

    参数
    ----
    alpha_s : float
        真耦合 α_s（严格正；不是 A_s）。
    casimir : float, 可选
        色表示 Casimir（默认 ``CF=4/3``；胶子情形传 ``CA=3``）。

    返回
    ----
    float：``α_s·C_R/√π``，即开放 Wilson 线局域质量
    ``μ_R = d^{(1)} F(x)/r`` 的一圈幅度系数。
    """
    alpha_s = _positive("alpha_s", alpha_s)
    casimir = _positive("casimir", casimir)
    return alpha_s * casimir / math.sqrt(pi)


def _kernel_small(x):
    """``F(x)`` 的 ``x→0`` 稳定形式。

    由定义式做 Taylor 展开（``erf`` 与分子抵消到 ``x`` 阶）：

        F(x) = x/√π · (3/4 − x²/12 + x⁴/80 − x⁶/560 + x⁸/4320 + O(x¹⁰))

    五阶截断（到 ``x⁸``）相对误差：``x=0.1`` 时 ~4e-15、``x=0.2`` 时 ~4e-12、
    ``x=0.5`` 时 ~4e-8；直接求值在 ``x=0.1`` 时 ~4e-15、``x=1e-3`` 时 ~1e-10。
    故分界取 0.1：两侧都在双精度级别。直接求值在 ``x ≲ 1e-3`` 会抵消掉有效位。
    """
    x2 = x * x
    return x / math.sqrt(pi) * (
        0.75 + x2 * (-1.0 / 12.0 + x2 * (
            1.0 / 80.0 + x2 * (-1.0 / 560.0 + x2 * (1.0 / 4320.0)))))


def line_mass_kernel(x):
    """``F(x)``：``x = z/r``。返回与输入同形的数组（标量输入返回 float）。

    闭式：``F(x) = erf(x) + (1/(2√π))[(2e^{−x²}−3)/x + (1−e^{−x²})/x³]``。

    参数
    ----
    x : array_like | float
        无量纲比值 ``z/r``（支持负数：F 为奇函数，逐点符号保留）。
        输入须全部有限，否则抛 ``ValueError``。

    返回
    ----
    与 ``x`` 同形的 float 数组；标量输入返回 Python float。边界性质：
    ``F(0)=0``（调用小 x Taylor 分支，不产生 0/0）、``F(∞)=1``；大 x
    渐近 ``1 − 3/(2√π x) + O(x⁻³)``。

    数值实现
    --------
    - ``|x| < 0.1`` 用 :func:`_kernel_small` 的 5 项 Taylor（到 x⁸），
      否则用 ``g=−expm1(−x²)`` 的稳定式：
      ``erf(x) + [g(1−2x²) − x²] / (2√π x³)``（等价于闭式且避免
      ``1−e^{−x²}`` 在 x 小时相消）。注意表达式对负 x 通过 erf/平方/x³
      自动保持奇性。
    - ``values`` 会先 ravel 成一维逐点计算再 reshape 回原形状。
    """
    values = np.asarray(x, dtype=float)
    scalar = values.ndim == 0
    flat = np.atleast_1d(values).ravel()
    if not np.isfinite(flat).all():
        raise ValueError("x 必须是有限实数")
    out = np.empty_like(flat)
    # 直接求值在 x ≲ 3e-3 时相对误差超过 1e-11，故分界放在 0.1
    small = np.abs(flat) < 0.1
    if np.any(small):
        out[small] = [_kernel_small(v) for v in flat[small]]
    if np.any(~small):
        big = flat[~small]
        g = -np.expm1(-big * big)
        out[~small] = erf(big) + (g * (1.0 - 2.0 * big * big) - big * big) / (
            2.0 * math.sqrt(pi) * big ** 3)
    result = out.reshape(values.shape)
    return float(result) if scalar else result


def line_mass_kernel_remainder(x):
    """``R_K``：``K − 1/r + 3/(2√π z) − r²/(2√π z³)`` 的无量纲形式。

    返回 ``r·R_K = −erfc(x) + e^{−x²}/(√π x) − e^{−x²}/(2√π x³)``，
    即 ``K(r,z) = (1/r)[F(x)]`` 与本函数的关系为
    ``r·R_K(x) = F(x) − 1 + 3/(2√π x) − 1/(2√π x³)``。

    参数
    ----
    x : array_like | float
        无量纲比值 ``z/r``；必须为有限**正**数（x=0 处分母奇点；
        x<0 无物理意义）。标量输入返回 float，数组输入返回同形数组。

    返回
    ----
    ``r·R_K(x)``（无量纲），等价于 ``erfc(x)`` 相关闭式的函数求值；
    小 x 时与 ``F(x)`` 合并后数值稳定（由 ``line_mass_kernel`` 的分支保证）。

    异常
    ----
    ValueError: 输入非有限、含 ≤0 或不可转 float（NaN）；标量/数组均检查。
    """
    values = np.asarray(x, dtype=float)
    scalar = values.ndim == 0
    flat = np.atleast_1d(values).ravel()
    if not np.isfinite(flat).all() or np.any(flat <= 0.0):
        raise ValueError("x 必须是有限正数")
    out = (
        line_mass_kernel(flat) - 1.0
        + 3.0 / (2.0 * math.sqrt(pi) * flat)
        - 1.0 / (2.0 * math.sqrt(pi) * flat ** 3))
    result = out.reshape(values.shape)
    return float(result) if scalar else result


def line_mass(z_fm, r_fm, alpha_s, casimir=CF, hbarc_gev_fm=0.1973269804):
    """``μ_R(z,r) = d^{(1)} F(z/r)/r``，返回 GeV（``z, r`` 以 fm 输入）。

    参数
    ----
    z_fm : array_like | float
        纵向分离（fm）；必须有限且非负（函数内部取 |z|，但负输入被拒绝）。
    r_fm : float
        流半径（fm，严格正）。
    alpha_s : float
        真耦合 α_s（严格正，经 ``one_loop_amplitude`` 校验）。
    casimir : float, 可选
        ``C_R``（默认 CF；胶子情形传 CA）。
    hbarc_gev_fm : float, 可选
        ħc（GeV·fm，默认 CODATA），把 r_fm 换算成 GeV⁻¹：公式为
        ``d1 · F(|z|/r) / (r_fm / hbarc_gev_fm)``。

    返回
    ----
    与 ``z_fm`` 同形的 ndarray/标量（GeV）。注意 ``F(0)=0``，故 z=0 处
    局域质量为零；大 z/r 时 F→1，μ_R→d1/r（有限长度极限）。

    异常
    ----
    ValueError: ``z_fm`` 含非有限/负值；r、alpha_s、casimir、hbarc 非正或
        非有限实数。
    """
    z = np.asarray(z_fm, dtype=float)
    r_fm = _positive("r_fm", r_fm)
    hbarc_gev_fm = _positive("hbarc_gev_fm", hbarc_gev_fm)
    if not np.isfinite(z).all() or np.any(z < 0.0):
        raise ValueError("z_fm 必须是有限非负数")
    d1 = one_loop_amplitude(alpha_s, casimir)
    kernel = line_mass_kernel(np.abs(z) / r_fm)
    return d1 * kernel / (r_fm / hbarc_gev_fm)


def effective_slope(z_fm, r_i_fm, r_j_fm, d, k3):
    """``d_eff,ij(z) = d − k₃ r_i r_j (r_i+r_j)/z³``。

    参数
    ----
    z_fm : array_like
        纵向分离（fm），必须有限且严格正（z=0 会出现 z⁻³ 发散）。
    r_i_fm, r_j_fm : float
        两个 flow 半径（fm，严格正）；本函数不要求二者不同。
    d, k3 : float
        共同线性系数与 ``z⁻³`` 修正幅度（k₃ 可任意符号，不施加一圈关系）。

    返回
    ----
    局部斜率模型值（与 d 同单位），形状随 ``z_fm``；不修改输入。
    """
    z = np.asarray(z_fm, dtype=float)
    if not np.isfinite(z).all() or np.any(z <= 0.0):
        raise ValueError("z_fm 必须是有限正数")
    r_i = _positive("r_i_fm", r_i_fm)
    r_j = _positive("r_j_fm", r_j_fm)
    d = float(d)
    k3 = float(k3)
    return d - k3 * r_i * r_j * (r_i + r_j) / z ** 3


def finite_segment_kernel(z_left_fm, z_right_fm, r_i_fm, r_j_fm):
    """``H₃,ij[z_L,z_R]``：有限段差分的 ``z⁻³`` 系数。

    对 ``D_i(z)`` 中 ``k₃ (r_i²−r_j²)/(2z²)`` 项做有限段差分
    ``[φ(z_L)−φ(z_R)]/(z_R−z_L)``，提取出的形状因子：
    ``H₃ = ((r_i²−r_j²)/(1/r_i−1/r_j)) ·
           (z_L⁻² − z_R⁻²)/(2(z_R−z_L))``。

    参数
    ----
    z_left_fm, z_right_fm : float
        段端点（fm）；均须为正且 ``z_right > z_left``。
    r_i_fm, r_j_fm : float
        两个 flow 半径（fm）；均须为正且不得相等（否则
        ``Δ(1/r)=0`` 与 ``r_i²−r_j²=0`` 同为零）。

    返回
    ----
    float：段差分系数（fm² 量纲，或按模型约定与 k₃ 相乘成无量纲斜率差）；
    必须用该精确有限差分，不能以中点 ``z⁻³`` 代替。

    异常
    ----
    ValueError: 端点/半径非正、z_right≤z_left 或两半径相同。
    """
    z_left = _positive("z_left_fm", z_left_fm)
    z_right = _positive("z_right_fm", z_right_fm)
    if z_right <= z_left:
        raise ValueError("z_right_fm 必须大于 z_left_fm")
    r_i = _positive("r_i_fm", r_i_fm)
    r_j = _positive("r_j_fm", r_j_fm)
    if abs(r_i - r_j) <= 0.0:
        raise ValueError("两个 flow 半径不得相同")
    delta_u = 1.0 / r_i - 1.0 / r_j
    return (r_i ** 2 - r_j ** 2) / delta_u * (
        z_left ** -2 - z_right ** -2) / (2.0 * (z_right - z_left))


def h3_log_difference(z_fm, r_fm, d, k3, reference=0, intercepts=None):
    """H3 自由模型的对数差 ``D_i(z)``。

    Args:
        z_fm: 长度数组（fm）。
        r_fm: ``N_f`` 个 flow 半径（fm）。
        d: 共同线性系数。
        k3: 共同 ``z⁻²`` 修正幅度（不限制符号）。
        reference: 作为差分基准的 flow 索引。
        intercepts: ``N_f`` 个截距；``reference`` 项的截距被差掉，可为任意值。
    Returns:
        ``(N_f−1, len(z))`` 数组，第 ``k`` 行对应扣掉 ``reference`` 后的第 ``k`` 个
        （跳过 ``reference`` 本身）。

    Raises:
        ValueError: z_fm 非一维/空/非有限/含≤0；r_fm 非一维、<2 节点、
            非有限或含≤0；reference 越界；intercepts 与 r_fm 不同形或含
            非有限值。

    Notes:
        - 第 k 行公式为
          ``−d·z·(1/r_k − 1/r_ref) + (b_k − b_ref)
            + k₃·(r_k² − r_ref²)/(2 z²)``。
        - ``intercepts`` 为 None 时全部截距取 0；参考项截距被差掉，因此
          其具体值不影响结果（可传任意有限数）。
        - 返回数组按输入半径顺序堆叠（跳过 reference 行），行序与
          ``np.delete(np.arange(N_f), reference)`` 一致。
    """
    z = np.asarray(z_fm, dtype=float)
    if z.ndim != 1 or z.size == 0 or not np.isfinite(z).all() or np.any(z <= 0.0):
        raise ValueError("z_fm 必须是非空、有限、严格正的数组")
    radii = np.asarray(r_fm, dtype=float)
    if radii.ndim != 1 or radii.size < 2:
        raise ValueError("r_fm 至少需要两个 flow 半径")
    if not np.isfinite(radii).all() or np.any(radii <= 0.0):
        raise ValueError("r_fm 必须是有限正数")
    reference = int(reference)
    if not 0 <= reference < radii.size:
        raise ValueError("reference 必须是有效的 flow 索引")
    d = float(d)
    k3 = float(k3)
    if intercepts is None:
        offsets = np.zeros(radii.size)
    else:
        offsets = np.asarray(intercepts, dtype=float)
        if offsets.shape != radii.shape:
            raise ValueError("intercepts 必须与 r_fm 同形")
        if not np.isfinite(offsets).all():
            raise ValueError("intercepts 必须全部有限")

    rows = []
    for index in range(radii.size):
        if index == reference:
            continue
        delta = 1.0 / radii[index] - 1.0 / radii[reference]
        delta_r2 = radii[index] ** 2 - radii[reference] ** 2
        rows.append(
            -d * z * delta
            + (offsets[index] - offsets[reference])
            + k3 * delta_r2 / (2.0 * z ** 2))
    return np.vstack(rows)


__all__ = [
    "flow_radius", "one_loop_amplitude", "line_mass_kernel",
    "line_mass_kernel_remainder", "line_mass", "effective_slope",
    "finite_segment_kernel", "h3_log_difference",
]
