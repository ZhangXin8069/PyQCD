"""胶子短距 OPE、局域归一化与 T−S RGR+LRR 参照（matching_formulas.md）。

本模块在 PyQCD 物理链中的定位
----------------------------
这是 ``pyqcd.renorm`` 的**胶子局域短距 OPE / 局域归一化 / T−S RGR(+LRR)
参照纯代数层**：集中统一论文/项目 note 的 NLO 局域系数、投影关系、
``Z_MS`` norm/abs、``ζ_eff`` 局域混合、归一化 GF 端点因子、胶子 ratio
短距 C₀ 与 T−S 短距参照。它不读取数据、不做拟合、不依赖后端，也不 import
``refer/``；是胶子 ratio-scheme 匹配契约（15 用例）的物理数值核心。

来源：``refer/donghx/_codex/Markdown/matching_formulas.md``（配合
``matching_formulas.pdf``）第 2–6 节与 ``gradient_flow_gluon.md`` 第 7、
9、10 节。本模块只做静态系数代数与投影关系，不读取数据、不 import
``refer/``。

约定
----
- ``a_s ≡ α_s/(4π)``；局域短距对数 ``L_z = ln(μ²z²e^{2γ_E}/4)``，
  ``z`` 单位 GeV⁻¹（用 ``ħc = 0.1973269804 GeV·fm`` 换算）。
- ``T_U/S_U/T_U−S_U`` 的局域短距系数为一次性 NLO（表格值）；
  不把 O(a_s²) 未给出的项外推。
- GF 端点 ``b1,b2,p2`` 与 ``_nnlo`` 同一套公式；``K_norm`` 的
  局域 mixing 输入 ``j1,j2`` 在参考材料中没有数值闭式，因此由
  调用方显式传入。
- ``alpha_s`` 一律为真耦合，内部用 ``agl_alpha_factor`` 取 ``α_s/(4π)``；
  ``L_z`` 处 z 以 fm 传、取绝对值、z=0 对数发散会显式报错。

关键恒等式与数值（契约锁定）
----------------------------
- 局域投影：``D_T = 2/3 X_g + 1/6 Y_g``、``D_S = −2/3 X_g + 1/6 Y_g``、
  ``D_{T-S}=4/3 X_g``、``D_{T+S}=1/3 Y_g``；``C_{T-S}=(C_T+C_S)/2``；
  ``Z_MS^{norm} = Z_MS^{abs}/D_A``（A=T/S/T−S）。
- 胶子 ratio 短距 ``C_0 = 1 + ā[(5/6)L_z + 8/3]``，``ā=α_s C_A/(2π)``；
  在 ``z_fm=0.15, μ=2 GeV, α_s=0.296`` 给出 ``1.4482477114698424``。
  旧常数 ``3/2``（或 C₀ 常数 3）已被新常数 ``8/3``（C₀ 常数 16/3）取代；
  给出 ``zs_fm`` 时冻结 ``z_eff=min(|z|,zs)``（hybrid）。
- T−S 归一化短距参照 ``c @ expm(A_U·J) @ w``：
  ``c=(C_g^{T−S}, C_σ^{T−S})`` 在 μ_i 处、``w=(1, Xσ/Xg)``；
  ``J = (2/β₀)ln(α_s(μ_i)/α_s(μ))``；``A_U = 1.5 I − P̃₂``（nf=3）；
  可选 LRR 加 ``c_g += μ_i z_gev·(S_APV − R_A0 α_s(μ_i))``（APV 项仅加
  到 g 分量）。

公开 API 一览
-------------
- ``short_distance_log(z_fm, mu_gev)``：``L_z``。
- ``agl_alpha_factor(alpha_s)``：校验并返回 ``a_s=α_s/(4π)``。
- ``gluon_local_spin2_coefficients(projection, alpha_s, L_z)``：
  ``(C_g^{(2)}, C_σ^{(2)})``。
- ``gluon_local_scalar_coefficients(alpha_s, L_z)``：``(C_g^{(0)}, C_m^{(0)})``。
- ``gluon_local_tensor_projections(X_g, Y_g)``：``D_T/D_S/D_{T-S}/D_{T+S}``。
- ``gluon_local_short_distance_ope(projection, alpha_s, L_z, X_g, ...)``：
  ``h_A^{OPE}``。
- ``gluon_local_zms_reference(...)``：``Z_MS^{abs}`` 或 norm。
- ``gluon_local_mixing_from_projection(Xf,Yf,X,Y)``：``ζ_eff,T/S/T-S``。
- ``gluon_normalized_endpoint_factor(alpha_s,L_f,j1,j2,order,nf)``：
  ``K_{norm,A}``。
- ``gluon_unpolarized_endpoint_inverse(alpha_s,L_f,order,nf)``：
  U 段严格逆端点因子。
- ``gluon_short_distance_c0(z_fm,mu_gev,alpha_s,zs_fm=None)``：
  ratio 方案短距 C₀。
- ``gluon_t_minus_s_rgr_reference(...)``：T−S 短距 RGR(+LRR) 参照。

数据流 / 上下游依赖
-------------------
- 上游：``numpy``、``math``、``_const.CA/CF/gammaE/pi``、
  ``_gluon_matching``（ħc/APV/RGR）、``_nnlo._gluon_endpoints/
  gluon_endpoint_factor``。
- 下游：胶子短距契约测试、TMD/报告系数引用；``__init__`` re-export
  公开入口；默认路径冻结规则不涉及新增函数（只加不改既有入口）。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> Lz = short_distance_log(0.15, 2.0)
>>> coef = gluon_local_spin2_coefficients('T-S', 0.296, Lz)
>>> h_ope = gluon_local_short_distance_ope('T-S', 0.296, Lz, X_g=1.0)
>>> c0 = gluon_short_distance_c0(0.15, 2.0, 0.296)   # ≈1.44824771146984
>>> ref = gluon_t_minus_s_rgr_reference(
...     0.15, mu_gev=2.0, alpha_s_mu=0.296, alpha_s_mu_i=0.296)

注意事项 / 设计边界
-------------------
- 所有系数只做 NLO（除 T−S RGR 参照的 resummed 演化与可选 LRR）；
  未给出的两圈局域项不做外推，不要在报告里当成 NNLO。
- ``gluon_local_zms_reference(normalized=True)`` 分母 ``D_A`` 可为数组；
  含 0 时抛 ``ZeroDivisionError``（不是 NaN）。``gluon_local_mixing_*``
  三个分母含 0 同样抛错。
- ``gluon_local_short_distance_ope`` 的 projection 别名支持 ``'T_U'``、
  ``'T_U '``（带尾空格）、``'S_U'``、``'T_MINUS_S'``、``'T_U-S_U'``、
  ``'TS'`` 等，经 ``_projection_key`` 归一；非法名抛 ``ValueError``。
- ``gluon_normalized_endpoint_factor`` 支持 L/j1/j2 广播（``np.broadcast_arrays``），
  逐元素调 ``_gluon_endpoints``；标量输入返回 float；order 仅 1/2。
- ``gluon_t_minus_s_rgr_reference`` 必须显式给 ``alpha_s_mu_i``（自然尺度
  处耦合）；``mu_init_gev=None`` 时用 ``rgr_natural_scale(z_fm, c=scale_c)``
  的缺省 ``c=1.0`` 给出自然尺度。数组 z 时对
  ``mu_init``/``alpha_s_mu_i`` 广播后逐元素循环（非向量化 expm）。
- RGR 使用 scipy.linalg.expm 对 2×2 矩阵；nf 仅支持 3（见
  ``_gluon_matching.singlet_rgr_evolution``）。
"""
from __future__ import annotations

import math

import numpy as np

from ._const import CA, CF, gammaE, pi
from ._gluon_matching import (
    HBARC_GEV_FM, APV_R_A0, gluon_apv_renormalon_sum,
    rgr_natural_scale, singlet_rgr_evolution,
)
from ._nnlo import _gluon_endpoints, gluon_endpoint_factor

_PROJECTION_ALIASES = {
    "T": "T", "T_U": "T", "T_U ": "T",
    "S": "S", "S_U": "S",
    "T-S": "T-S", "T_MINUS_S": "T-S", "T_U-S_U": "T-S",
    "TS": "T-S",
}


def _projection_key(projection):
    """把投影别名归一为 ``'T'``/``'S'``/``'T-S'``。

    先 ``str(projection).strip()`` 去空白，再查 ``_PROJECTION_ALIASES``；
    未知名抛 ``ValueError``。
    """
    key = str(projection).strip()
    if key not in _PROJECTION_ALIASES:
        raise ValueError("projection 必须是 T、S 或 T-S（可带 _U 后缀）")
    return _PROJECTION_ALIASES[key]


def _positive(name, value):
    """校验有限正实数并转 float（不拒 bool？此处仅 float() 转换，True→1.0
    会被接受；这是既有行为，调用方传耦合/尺度时应传数值而非 bool）。"""
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} 必须是有限正数")
    return value


def _finite_array(value, name):
    """转换 float ndarray 并检查全部有限，否则抛 ``ValueError``。"""
    raw = np.asarray(value, dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError(f"{name} 必须全部有限")
    return raw


def _out(values, reference):
    """按 ``reference`` 是否标量决定返回 Python float 还是 ndarray。"""
    values = np.asarray(values, dtype=float)
    return float(values) if np.ndim(reference) == 0 else values


def short_distance_log(z_fm, mu_gev):
    """``L_z = ln(μ² z² e^{2γ_E}/4)``，``z_fm`` 单位 fm（取绝对值）。

    参数
    ----
    z_fm : array_like | float
        坐标空间距离（fm）；取绝对值后经 ``HBARC_GEV_FM`` 转 GeV⁻¹。
        不得含精确 0（对数发散，函数会报错）。
    mu_gev : float
        重整化标度 μ（GeV，有限正）。

    返回
    ----
    与 z_fm 同形（标量返回 float）：``ln(z_gev² μ²/4)+2γ_E``。

    异常
    ----
    ValueError: z_fm 含非有限/零；mu_gev 非有限正。
    """
    z_fm = _finite_array(z_fm, "z_fm")
    mu_gev = _positive("mu_gev", mu_gev)
    if np.any(z_fm == 0.0):
        raise ValueError("L_z 在 z=0 处发散；局域点不进入该对数")
    z_gev_inv = np.abs(z_fm) / HBARC_GEV_FM
    return _out(np.log(z_gev_inv ** 2 * mu_gev ** 2 / 4.0)
                + 2.0 * gammaE, z_fm)


def agl_alpha_factor(alpha_s):
    """验证并返回 ``a_s = α_s/(4π)``。

    拒绝 bool/np.bool_、非有限或 ≤0 的 ``alpha_s``（抛 ``ValueError``）。
    本模块所有系数展开使用此 ``a_s`` 口径而非真耦合。

    参数
    ----
    alpha_s : float
        真耦合 α_s（必须有限正；不能传 A_s）。

    返回
    ----
    float：``alpha_s/(4π)``，用于 ``1 + a_s(...) + a_s²(...)`` 展开。
    """
    if isinstance(alpha_s, (bool, np.bool_)):
        raise ValueError("alpha_s 必须是有限正数")
    alpha_s = float(alpha_s)
    if not np.isfinite(alpha_s) or alpha_s <= 0.0:
        raise ValueError("alpha_s 必须是有限正数")
    return alpha_s / (4.0 * pi)


def gluon_local_spin2_coefficients(projection, alpha_s, L_z):
    """自旋 2 局域短距系数 ``(C_g^{(2)}, C_Σ^{(2)})``（NLO 表）。

    参数
    ----
    projection : {'T','S','T-S'}（含 _U 等别名）
        投影；决定常数项：T→(cg=20, cs=40)，S→(12,24)，T-S→(16,32)。
    alpha_s : float
        真耦合（严格正），内部转 ``a_s=α_s/(4π)``。
    L_z : array_like | float
        局域短距对数（有限）；支持数组广播。

    返回
    ----
    dict ``{'C_g': ..., 'C_sigma': ...}``：
    ``C_g = 1 + a_s(5 L_z + cg_const)``，
    ``C_σ = a_s(cs_num − 32 L_z)/9``（T/S/T-S 的 cs_num 分别 40/24/32）。
    标量输入返回 Python float，否则 ndarray。
    """
    key = _projection_key(projection)
    a_s = agl_alpha_factor(alpha_s)
    L_z = _finite_array(L_z, "L_z")
    if key == "T":
        cg_const, cs_num = 20.0, 40.0
    elif key == "S":
        cg_const, cs_num = 12.0, 24.0
    else:
        cg_const, cs_num = 16.0, 32.0
    c_g = 1.0 + a_s * (5.0 * L_z + cg_const)
    c_sigma = a_s * (cs_num - 32.0 * L_z) / 9.0
    return {"C_g": _out(c_g, L_z), "C_sigma": _out(c_sigma, L_z)}


def gluon_local_scalar_coefficients(alpha_s, L_z):
    """标量 OPE 系数 ``(C_g^{(0)}, C_m^{(0)})``（NLO）。

    参数：``alpha_s`` 真耦合（严格正）；``L_z`` 局域短距对数（有限数组/标量）。
    返回 dict：
    ``C_g = 1 + a_s C_A (4.5 − 2 L_z)``，
    ``C_m = a_s C_F (L_z − 2/3)``。
    标量输入返回 float，数组输入返回同形 ndarray。
    """
    a_s = agl_alpha_factor(alpha_s)
    L_z = _finite_array(L_z, "L_z")
    c_g = 1.0 + a_s * CA * (4.5 - 2.0 * L_z)
    c_m = a_s * CF * (L_z - 2.0 / 3.0)
    return {"C_g": _out(c_g, L_z), "C_m": _out(c_m, L_z)}


def gluon_local_tensor_projections(X_g, Y_g):
    """静止态局域 2 阶张量/标量组合关系 ``D_T,D_S,D_{T-S},D_{T+S}``。

    由静态矩阵元分量 X_g（胶子张量）、Y_g（标量）投影：
    ``D_T = 2/3 X_g + 1/6 Y_g``；
    ``D_S = −2/3 X_g + 1/6 Y_g``；
    ``D_{T-S} = 4/3 X_g``（恒等于 D_T−D_S）；
    ``D_{T+S} = 1/3 Y_g``（恒等于 D_T+D_S）。

    参数：X_g、Y_g 为有限实数标量/数组（可广播）。返回对应键名的 dict；
    两者均为标量时值都转为 Python float，否则保留 ndarray 广播结果。
    异常：输入含非有限值抛 ValueError。
    """
    X_g = _finite_array(X_g, "X_g")
    Y_g = _finite_array(Y_g, "Y_g")
    result = {
        "D_T": 2.0 / 3.0 * X_g + 1.0 / 6.0 * Y_g,
        "D_S": -2.0 / 3.0 * X_g + 1.0 / 6.0 * Y_g,
        "D_T_minus_S": 4.0 / 3.0 * X_g,
        "D_T_plus_S": 1.0 / 3.0 * Y_g,
    }
    if X_g.ndim == 0 and Y_g.ndim == 0:
        return {k: float(np.asarray(v)) for k, v in result.items()}
    return result


def gluon_local_short_distance_ope(projection, alpha_s, L_z,
                                   X_g, X_sigma=0.0, Y_g=0.0, Y_m=0.0):
    r"""静止态短距 OPE 矩阵元 ``h_A^{\rm OPE}(z,\mu)``（NLO）。

    公式：
    ``scalar_part = (1/6) C_g^{(0)} Y_g + 2 C_m^{(0)} Y_m``；
    ``T``：``h_T = 2/3 (C_g^{(2)} X_g + C_σ^{(2)} X_σ) + scalar_part``；
    ``S``：``h_S = −2/3 (C_g^{(2)} X_g + C_σ^{(2)} X_σ) + scalar_part``；
    ``T-S``：``h_{T-S} = 4/3 (C_g^{(2)} X_g + C_σ^{(2)} X_σ)``。

    参数
    ----
    projection : T/S/T-S（含别名）。
    alpha_s : 真耦合（严格正）。
    L_z : 局域短距对数（有限，标量或数组）。
    X_g, X_sigma, Y_g, Y_m : 局域矩阵元分量（有限，可广播）；
        默认只 X_g 必填，其余 0。

    返回
    ----
    标量/数组 ``h_A^{OPE}``（形状由广播决定）；T/S 含标量 part，
    T-S 纯张量组合。输入含非有限或 projection 非法抛 ``ValueError``。
    """
    key = _projection_key(projection)
    coef = gluon_local_spin2_coefficients(key, alpha_s, L_z)
    scalar = gluon_local_scalar_coefficients(alpha_s, L_z)
    X_g = _finite_array(X_g, "X_g")
    X_sigma = _finite_array(X_sigma, "X_sigma")
    Y_g = _finite_array(Y_g, "Y_g")
    Y_m = _finite_array(Y_m, "Y_m")
    scalar_part = (1.0 / 6.0 * np.asarray(scalar["C_g"]) * Y_g
                   + 2.0 * np.asarray(scalar["C_m"]) * Y_m)
    if key == "T":
        value = (2.0 / 3.0 * (np.asarray(coef["C_g"]) * X_g
                              + np.asarray(coef["C_sigma"]) * X_sigma)
                 + scalar_part)
    elif key == "S":
        value = (-2.0 / 3.0 * (np.asarray(coef["C_g"]) * X_g
                               + np.asarray(coef["C_sigma"]) * X_sigma)
                 + scalar_part)
    else:
        value = 4.0 / 3.0 * (np.asarray(coef["C_g"]) * X_g
                             + np.asarray(coef["C_sigma"]) * X_sigma)
    return _out(value, L_z)


def gluon_local_zms_reference(projection, alpha_s, L_z, X_g=1.0,
                              X_sigma=0.0, Y_g=0.0, Y_m=0.0,
                              normalized=True):
    """局域短距参照 ``Z_MS^{abs}`` 或 ``Z_MS^{norm} = h_OPE/D_A``。

    参数同 :func:`gluon_local_short_distance_ope`，另加 ``normalized``：
    - False：返回绝对参照 ``h_OPE``；
    - True（默认）：除以对应投影分母
      ``D_T``/``D_S``/``D_{T-S}``（由 ``gluon_local_tensor_projections`` 得，
      其中 D_{T-S}=4/3 X_g）。``D_A`` 含 0 抛 ``ZeroDivisionError``。

    返回标量/数组（形状随广播）；标量输入返回 float。满足
    ``Z_MS^{norm} = Z_MS^{abs}/D_A``。
    """
    key = _projection_key(projection)
    h = gluon_local_short_distance_ope(
        key, alpha_s, L_z, X_g, X_sigma, Y_g, Y_m)
    if not normalized:
        return h
    proj = gluon_local_tensor_projections(X_g, Y_g)
    d_map = {"T": "D_T", "S": "D_S", "T-S": "D_T_minus_S"}
    D_A = proj[d_map[key]]
    D_A = np.asarray(D_A, dtype=float)
    if np.any(D_A == 0.0):
        raise ZeroDivisionError("局域分母 D_A 为零，无法归一化 Z_MS")
    return _out(np.asarray(h) / D_A, D_A)


def gluon_local_mixing_from_projection(X_g_flowed, Y_g_flowed, X_g, Y_g):
    """``ζ_eff,T/S/T−S``（flowed 与 MSbar 局域投影之比）。

    以未归一投影 (X,Y) 构造分母 ``4X+Y``（T）与 ``−4X+Y``（S），
    分子用 flowed (Xf,Yf)：``ζ_T=(4Xf+Yf)/(4X+Y)``、
    ``ζ_S=(−4Xf+Yf)/(−4X+Y)``、``ζ_{T-S}=Xf/X``。
    四个输入须为有限实数（可广播）。
    返回含 ``zeta_eff_T/zeta_eff_S/zeta_eff_T_minus_S`` 的 dict；
    标量输入返回 float。
    异常：输入非有限抛 ValueError；任一分母（4X+Y、−4X+Y、X）为 0
    抛 ``ZeroDivisionError``。
    """
    Xf = _finite_array(X_g_flowed, "X_g_flowed")
    Yf = _finite_array(Y_g_flowed, "Y_g_flowed")
    X = _finite_array(X_g, "X_g")
    Y = _finite_array(Y_g, "Y_g")
    den_t = 4.0 * X + Y
    den_s = -4.0 * X + Y
    if np.any(den_t == 0.0) or np.any(den_s == 0.0) or np.any(X == 0.0):
        raise ZeroDivisionError("局域投影分母为零，无法定义 ζ_eff")
    return {
        "zeta_eff_T": _out((4.0 * Xf + Yf) / den_t, X),
        "zeta_eff_S": _out((-4.0 * Xf + Yf) / den_s, X),
        "zeta_eff_T_minus_S": _out(Xf / X, X),
    }


def gluon_normalized_endpoint_factor(alpha_s, L_f, j1=0.0, j2=0.0,
                                     order=2, nf=3.0):
    """局域归一化 GF 端点因子 ``K_{norm,A}``（含显式 j1,j2）。

    ``L_f = ln(2μ²t_f)+γ_E``；``j_{1,A}, j_{2,A}`` 是
    ``ζ_{eff,A} = 1 + a_s j1 + a_s² j2`` 的局域混合系数（参考材料
    未提供数值，需调用方按通道传入）。

    公式：设 ``ζ_eff = 1 + a_s j1 + a_s² j2``，端点垂直因子
    ``b₁,b₂``（来自 ``_nnlo._gluon_endpoints(L_f,nf)``），则组合
    ``K_norm = ζ_eff · (1/ζ_{U})`` 的严格展开：
    ``order=1``：``1 + a_s(j1 − 2b1)``；
    ``order=2``：再加 ``a_s²[j2 + 3b1² − 2b2 − 2b1 j1]``。
    参数 ``alpha_s`` 真耦合（严格正）；``L_f/j1/j2`` 有限且支持广播；
    order 仅 1/2。返回标量 float（所有输入标量时）或 ndarray。
    异常：非法 order/非有限输入抛 ValueError。
    """
    a_s = agl_alpha_factor(alpha_s)
    order = int(order)
    if order not in (1, 2):
        raise ValueError("order 必须是 1 或 2")
    L_arr, j1_arr, j2_arr = np.broadcast_arrays(
        _finite_array(L_f, "L_f"), _finite_array(j1, "j1"),
        _finite_array(j2, "j2"))
    out = np.empty(L_arr.shape, dtype=float)
    for index in np.ndindex(L_arr.shape):
        _p1, _p2, b1, b2 = _gluon_endpoints(float(L_arr[index]), nf)
        j1_v = float(j1_arr[index])
        j2_v = float(j2_arr[index])
        value = 1.0 + a_s * (j1_v - 2.0 * b1)
        if order == 2:
            value += a_s ** 2 * (
                j2_v + 3.0 * b1 ** 2 - 2.0 * b2 - 2.0 * b1 * j1_v)
        out[index] = value
    return _out(out, np.asarray(L_arr)) if out.ndim else float(out)


def gluon_unpolarized_endpoint_inverse(alpha_s, L_f, order=2, nf=3.0):
    """胶子无极化端点严格逆因子（与 ``_nnlo.gluon_endpoint_factor('U')`` 一致）。

    即调用 ``gluon_endpoint_factor('U', alpha_s, L_f, nf=nf, order=order)``：
    U 段（垂直-垂直对，2b）的严格级数逆 ``1 − 2b₁a_s + (4b₁²−2b₂−b₁²)a_s²``
    = ``1 − 2b₁a_s + (3b₁² − 2b₂)a_s²``。参数与异常语义见 ``_nnlo``。
    """
    return gluon_endpoint_factor("U", alpha_s, L_f, nf=nf, order=order)


def gluon_short_distance_c0(z_fm, mu_gev, alpha_s, zs_fm=None):
    """胶子 ratio 方案短距系数 ``C_0 = 1 + ā c_0``（``unpolar_c``）。

    ``c_0 = (5/6)L_z + 8/3``，``ā = α_s C_A/(2π)``；给出 ``zs_fm``
    时用 hybrid 冻结尺度 ``z_eff = min(|z|, z_s)``。``z=0`` 局域点
    按 ``C_0(0)=1`` 约定返回 1。与旧 arXiv:2510.26425v2 Eq.(7) 的
    常数 ``3``（即 ``c_0`` 常数 ``3/2``）不同，本函数遵循项目 PDF
    的新常数 ``16/3``（对应 ``c_0`` 常数 ``8/3``）。

    参数
    ----
    z_fm : array_like | float
        坐标空间距离（fm）；内部取绝对值，z=0 或经冻结后 z_eff=0 的点按
        局域约定返回 1。支持负 z（取 |z|）。
    mu_gev : float
        重整化标度（GeV，严格正）。
    alpha_s : float
        真耦合（严格正；内部 ``ā=α_s C_A/(2π)``）。
    zs_fm : float | None
        可选 hybrid 冻结尺度（fm，严格正）；给定后
        ``z_eff = min(|z|, zs_fm)``，所有 |z|≥zs 的点使用固定 L_z(zs)。

    返回
    ----
    与 z_fm 同形（标量返回 float）的 ``C_0``；数值示例：
    ``z_fm=0.15, μ=2, α_s=0.296`` → 1.4482477114698424。

    异常
    ----
    ValueError: alpha_s/mu_gev/zs_fm 非有限正；z_fm 含非有限值。
    """
    a_bar = _positive("alpha_s", alpha_s) * CA / (2.0 * pi)
    mu_gev = _positive("mu_gev", mu_gev)
    z_fm = _finite_array(z_fm, "z_fm")
    if zs_fm is not None:
        zs_fm = _positive("zs_fm", zs_fm)
    raw = np.asarray(z_fm, dtype=float)
    z_eff = np.abs(raw)
    if zs_fm is not None:
        z_eff = np.minimum(z_eff, zs_fm)
    flat = np.atleast_1d(z_eff).ravel()
    out = np.ones_like(flat, dtype=float)
    positive = flat > 0.0
    if np.any(positive):
        z_gev = flat[positive] / HBARC_GEV_FM
        L_z = np.log(z_gev ** 2 * mu_gev ** 2 / 4.0) + 2.0 * gammaE
        out[positive] = 1.0 + a_bar * (5.0 / 6.0 * L_z + 8.0 / 3.0)
    out = out.reshape(np.shape(z_eff))
    return _out(out, raw)


def _rgr_reference_scalar(z_fm, mu_gev, alpha_s_mu, mu_init_gev,
                          alpha_s_mu_i, X_sigma_over_X_g, include_lrr):
    """标量版本的 T−S RGR(+LRR) 短距参照，供标量与数组路径逐点复用。

    计算步骤：
    1. z_abs 非零有限，``z_gev=z_abs/HBARC_GEV_FM``；
    2. ``L_z_i = ln((μ_i z_gev)²/4)+2γ_E``（匹配尺度 μ_i 处）；
    3. T−S 自旋 2 系数 ``c=[C_g, C_σ]``（在 α_s(μ_i), L_z_i 处）；
    4. include_lrr 时 c_g += μ_i z_gev (S_APV(α_s(μ_i)) − R_A0 α_s(μ_i))；
    5. 权重 ``w=[1, X_σ/X_g]``；``expm(A_U J)`` 来自
       ``singlet_rgr_evolution(alpha_s_mu, alpha_s_mu_i)``；
    6. 返回 float ``c @ expm @ w``。
    输入校验：z 非零有限；mu_init/alpha_s_mu/alpha_s_mu_i 严格正（经
    ``_positive``），nf=3 由下游 RGR/APV 隐式限制。
    """
    z_abs = abs(float(z_fm))
    if not np.isfinite(z_abs) or z_abs == 0.0:
        raise ValueError("z_fm 必须非零有限")
    z_gev = z_abs / HBARC_GEV_FM
    mu_init_gev = _positive("mu_init_gev", mu_init_gev)
    alpha_s_mu = _positive("alpha_s_mu", alpha_s_mu)
    alpha_s_mu_i = _positive("alpha_s_mu_i", alpha_s_mu_i)
    # 匹配尺度 μ_i 处的 L_z；T−S 自旋 2 系数组分 c=(C_g, C_σ)。
    L_z_i = math.log((mu_init_gev * z_gev) ** 2 / 4.0) + 2.0 * gammaE
    coef = gluon_local_spin2_coefficients(
        "T-S", alpha_s_mu_i, L_z_i)
    c = np.array([coef["C_g"], coef["C_sigma"]], dtype=float)
    # 可选 LRR：APV renormalon 和修正只加在胶子系数 C_g（向量 [1,0]）。
    if include_lrr:
        apv = gluon_apv_renormalon_sum(alpha_s_mu_i)
        lrr = mu_init_gev * z_gev * (apv - APV_R_A0 * alpha_s_mu_i)
        c = c + lrr * np.array([1.0, 0.0])
    # 混合权重 w=(1, X_σ/X_g)，乘 RGR 演化 expm(A_U J) 后取标量。
    w = np.array([1.0, float(X_sigma_over_X_g)], dtype=float)
    evo = singlet_rgr_evolution(alpha_s_mu, alpha_s_mu_i)
    return float(c @ evo["expm"] @ w)


def gluon_t_minus_s_rgr_reference(
        z_fm, mu_gev, alpha_s_mu, mu_init_gev=None, alpha_s_mu_i=None,
        X_sigma_over_X_g=0.0, include_lrr=False, scale_c=1.0):
    """T−S 归一化短距参照 ``Z_{T-S,norm}^{RGR(+LRR)}``（matching_formulas §5）。

    ``mu_gev`` 为演化目标尺度，``mu_init_gev`` 为短距匹配尺度；缺省
    ``mu_init_gev = scale_c · 2 e^{-γ_E}/|z|``（自然尺度；``scale_c=1``
    时 ``L_z(μ_i)=0``）。``alpha_s_mu`` / ``alpha_s_mu_i`` 为两尺度上
    的耦合值（参考材料未给 running 常数，因此要求显式传入）。

    参数
    ----
    z_fm : float | array_like
        坐标空间分离（fm），非零有限；负值取绝对值（由自然尺度与 L_z 定义）。
    mu_gev : float
        演化目标尺度 μ（GeV，严格正）。
    alpha_s_mu : float
        目标尺度处真耦合 α_s(μ)（严格正）。
    mu_init_gev : float | array_like | None
        短距匹配尺度 μ_i（GeV）；None 时取自然尺度
        ``rgr_natural_scale(z_fm, c=scale_c)``。显式给出时须为正有限（标量
        或可广播到 z 形状；标量 zbroadcast 逻辑由代码处理）。
    alpha_s_mu_i : float | array_like
        匹配尺度处真耦合（**必填**，None 抛 ValueError）；数组时按 z 形状
        广播。
    X_sigma_over_X_g : float
        张量/标量矩阵元比 ``X_σ/X_g``（有限；作为演化权重 w 第二分量）。
    include_lrr : bool
        为 True 时在短距系数 c_g 上叠加 LRR APV 项
        ``μ_i z_gev (S_APV(α_s(μ_i)) − R_A0·α_s(μ_i))``（仅 C_g 分量）。
    scale_c : float
        自然尺度系数 c（传给 ``rgr_natural_scale``，严格正，默认 1.0）。

    返回
    ----
    float（标量 z）或与 z 同形 ndarray：``c(μ_i) · expm(A_U J) · w``，
    其中 ``J=(2/β₀)ln(α_s(μ_i)/α_s(μ))``、``A_U=1.5I−P̃₂``。

    异常
    ----
    ValueError: z=0/非有限；mu/alpha_s 非正；alpha_s_mu_i None；
        nf 由内部 RGR 限制为 3；数组广播/逐元素校验失败。注意标量 z 路径
        使用 ``_rgr_reference_scalar`` 的严格校验，数组路径先转 float 广播。
    """
    mu_gev = _positive("mu_gev", mu_gev)
    alpha_s_mu = _positive("alpha_s_mu", alpha_s_mu)
    if mu_init_gev is None:
        mu_init = rgr_natural_scale(z_fm, c=scale_c)
    else:
        mu_init = mu_init_gev
    if alpha_s_mu_i is None:
        raise ValueError("必须提供 alpha_s_mu_i（自然尺度处的 α_s）")
    if np.ndim(z_fm) == 0:
        return _rgr_reference_scalar(
            z_fm, mu_gev, alpha_s_mu, float(np.asarray(mu_init)),
            alpha_s_mu_i, X_sigma_over_X_g, include_lrr)
    z_arr = _finite_array(z_fm, "z_fm")
    mu_arr = np.broadcast_to(np.asarray(mu_init, dtype=float), z_arr.shape)
    alpha_i = np.broadcast_to(np.asarray(alpha_s_mu_i, dtype=float),
                              z_arr.shape)
    result = np.empty(z_arr.shape, dtype=float)
    for index in np.ndindex(z_arr.shape):
        result[index] = _rgr_reference_scalar(
            z_arr[index], mu_gev, alpha_s_mu, mu_arr[index],
            alpha_i[index], X_sigma_over_X_g, include_lrr)
    return result


__all__ = [
    "short_distance_log", "agl_alpha_factor",
    "gluon_local_spin2_coefficients", "gluon_local_scalar_coefficients",
    "gluon_local_tensor_projections", "gluon_local_short_distance_ope",
    "gluon_local_zms_reference", "gluon_local_mixing_from_projection",
    "gluon_normalized_endpoint_factor",
    "gluon_unpolarized_endpoint_inverse",
    "gluon_short_distance_c0", "gluon_t_minus_s_rgr_reference",
]
