"""胶子 PDF 的一圈 ratio-scheme 匹配核、OPE 矩与单态 RGR/LRR 构件。

本模块是 ``refer`` 新增胶子匹配材料的独立实现（不 import 来源），
覆盖三组彼此衔接的公式：

1. ``matching_formulas_all.tex``（统一算符与极化投影论文）给出的
   gluon-in-gluon / gluon-in-quark 一圈坐标空间与动量空间匹配核，
   覆盖 unpolarized、helicity、transversity 以及附加投影；另含
   leading-twist OPE 矩系数、ratio-scheme 分母修正（moment-dependent
   shift）和 LO 单态 DGLAP splitting functions。
2. ``matching_formulas.md`` §6 的 ``unpolar_c = T_U − S_U`` 项目
   动量空间 ratio 核（比 arXiv:2510.26425v2 式 (14) 在 ``0<ξ<1``
   多 ``2(1−ξ)(1+ξ²)``）。
3. ``matching_formulas.md`` §5 的 T−S 单态 RGR+LRR 系数：
   ``P̃₂``、``A_U``、``J`` 与 APV renormalon 主值和 ``S_APV``。

约定
----
- 耦合口径 ``α_s`` 为输入；匹配核里出现的是 ``α_s/(2π)``（gg 带
  ``C_A``、gq 带 ``C_F``，动量空间 gq 对称化时为 ``α_s/(8π)``），
  与 pdf 中的 ``a_s = α_s/(4π)`` 不同，调用时不要混用。
- 坐标空间 ``L_z = ln(z² μ² e^{2γ_E}/4)``（``z`` 单位 GeV⁻¹），
  动量空间输入 ``log_scale = ln(4 x² P_z²/μ²)``（``x`` 为输出
  动量分数），中间区公式使用 ``log_scale + ln((1−ξ)/ξ)``；这与
  ``ln(4 p_z² ξ(1−ξ)/μ²)``（``p_z = yP_z``）完全等价。
- 核函数返回括号内被 plus 处方作用的原始函数值（不含 ``δ(1−ξ)``
  与 plus 减除）；``*_kernel_gg`` / ``*_kernel_gq`` 乘入对应
  ``α_s`` 与色因子，方便直接与文献表核对。

本模块在 PyQCD 物理链中的定位
----------------------------
这是 ``pyqcd.renorm`` 的**胶子 PDF 一圈 ratio-scheme 匹配核与单态 RGR/LRR
构件库**（吸收 refer 20261225 的统一论文/项目 note）：纯函数、无数据 IO、
无后端依赖，也不 import ``refer/``。它为胶子 ratio-scheme/混合匹配、OPE 矩
修正与 T−S 演化提供可逐项核对的解析系数；下游 ``_gluon_short_distance``
复用它提供的 ħc、APV 常数与 RGR 矩阵，契约测试锁定各通道公式。

公开 API 一览
-------------
- ``momentum_scale_log(x, pz_gev, mu_gev)``：``ln(4(xPz)²/μ²)``。
- ``gluon_momentum_kernel_gg(channel, xi, log_scale, alpha_s=0.296)``：
  gg 动量空间一圈核（含 α_s C_A/(2π)）。
- ``gluon_momentum_kernel_gq(channel, xi, log_scale, alpha_s=0.296)``：
  gq 动量空间核（±ξ 对称化，α_s C_F/(8π)）。
- ``gluon_coordinate_kernel_gg(channel, u, L_z, alpha_s=0.296)``：
  gg 坐标空间核（含 α_s C_A/(2π)）。
- ``gluon_coordinate_kernel_gq(channel, u, L_z, alpha_s=0.296)``：
  gq 坐标空间核（含 α_s C_F/(2π)）。
- ``gluon_ratio_kernel(xi, q_gev, mu_gev)``：项目 note §6 的
  ``K^{gg}_ratio`` 括号内函数。
- ``gluon_ratio_kernel_coordinate(u, L_z)``：对应的坐标空间
  ``unpolar_c`` raw 函数。
- ``gluon_hybrid_kernel_addition(xi, q_gev, zs_fm)``：
  ``C_hybrid=C_ratio+ā·[...]`` 的 5/6·Si 附加项。
- ``gluon_direct_kernel_delta(q_gev, mu_gev)``：direct 核相对 ratio 核的
  δ(k) 附加系数。
- ``gluon_ope_moment_coefficients(channel, n, alpha_s, L_z)``：
  leading-twist OPE 矩系数 ``(C_{n,g/g}, C_{n,g/q})``。
- ``gluon_ratio_moment_shift`` / ``gluon_ratio_moment_coefficients``：
  ratio-scheme 分母 moment shift 与矩系数。
- ``lo_splitting_function/delta/moment``：LO 单态 splitting 函数、δ 系数
  与 Mellin 矩。
- ``gluon_apv_renormalon_sum`` / ``singlet_rgr_evolution`` /
  ``rgr_natural_scale``：T−S APV renormalon 和、RGR 演化矩阵与自然尺度。
- 常数：``APV_N_A/APV_B_R/APV_D1/APV_R_A0``、``TR``、``HBARC_GEV_FM``。

数据流 / 上下游依赖
-------------------
- 上游：``math``、``numpy``、``scipy.special.gamma``、``scipy.linalg.expm``
  （延迟）、``_const.CA/CF/pi/gammaE``。
- 下游：``_gluon_short_distance``（导入 HBARC/APV/RGR）、胶子匹配契约测试、
  匹配/PDF 分析报告；``__init__`` re-export 全部公开入口与常数。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> c = gluon_momentum_kernel_gg('unpolar', xi, log_scale, alpha_s=0.296)
>>> m = gluon_ope_moment_coefficients('unpolar', n=2, alpha_s=0.296, L_z=Lz)
>>> p = lo_splitting_moment('P_gg', n=1, nf=3.0)   # 动量守恒校验
>>> evo = singlet_rgr_evolution(alpha_s_mu=0.296, alpha_s_mu_i=0.35)

注意事项 / 设计边界
-------------------
- 耦合口径：动量/坐标核乘入的是 ``α_s C_A/(2π)``（gg）或
  ``α_s C_F/(2π)``（gq 坐标）与 ``α_s C_F/(8π)``（gq 动量对称化）。
  与 ``a_s=α_s/(4π)`` 差因子 2（gg/坐标 gq 为 2a_s C，动量 gq 为 a_s C_F/2），
  调用方不要混用；``alpha_s`` 为真耦合且必须有限正（拒 bool）。
- 定义域：动量核 ξ 不得为 0 或 1（对称 gq 还拒绝 ξ=±1）；坐标核要求
  ``0<u<1``；LO splitting 的 P_gg/P_gq 矩要求 n≥1（n=0 在 x→0 发散）。
- ``unpolar_c`` 项目核与统一论文核精确差因子 2，且 0<ξ<1 比旧
  arXiv:2510.26425v2 式(14) 多 ``2(1−ξ)(1+ξ²)``；该差异由
  ``_gluon_matching_short_distance_contract`` 逐区锁定。
- ``gluon_ratio_moment_shift`` 的 ``moment_ratio`` 含义按通道不同：
  unpolarized 为 ``a_2^Σ/a_2^g``，helicity 为 ``Δa_3^Σ/Δa_3^g``；shift
  与 moments 的组合完全按统一论文表，勿重排符号。
- ``gluon_apv_renormalon_sum``/``singlet_rgr_evolution`` 仅支持 nf=3
  （其他 nf 抛 ValueError）；APV 和用 ``Re E_ν(−s)`` 收敛级数实现，收敛
  容差 1e-17，最多 10000 项，未收敛抛 ``ArithmeticError``。
- 全为标量输入时各核返回 Python float；数组输入保留广播形状。多数核
  不检查输入有限性（仅 ``_validate_alpha``/``_float_array`` 覆盖的入口）；
  下游应保证有限避免生成 NaN 核。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import gamma as _gamma_fn

from ._const import CA, CF, pi, gammaE

TR = 0.5
HBARC_GEV_FM = 0.1973269804

# ── 投影表 ──────────────────────────────────────────────────────────
_HELICITY_R = {
    "tijz": lambda u: 5.0 * u - 2.0 * u * u,
    "tijz_minus_ijtz": lambda u: 4.0 - 3.0 * u + 2.0 * u * u,
    "zijt_plus_ijtz": lambda u: -4.0 + 13.0 * u - 6.0 * u * u,
    "zijz": lambda u: -2.0 + 6.0 * u - 2.0 * u * u,
    "tijt": lambda u: 2.0 + 4.0 * u - 2.0 * u * u,
}
_HELICITY_N = {
    "tijz": lambda u: -30.0 * u ** 3 + 45.0 * u ** 2 - 24.0 * u + 10.0,
    "tijz_minus_ijtz": lambda u: -42.0 * u ** 3 + 69.0 * u ** 2 - 36.0 * u + 10.0,
    "zijt_plus_ijtz": lambda u: -18.0 * u ** 3 + 21.0 * u ** 2 - 12.0 * u + 10.0,
    "zijz": lambda u: -30.0 * u ** 3 + 42.0 * u ** 2 - 18.0 * u + 10.0,
    "tijt": lambda u: -30.0 * u ** 3 + 48.0 * u ** 2 - 30.0 * u + 10.0,
}
_HELICITY_A = {
    "tijz": lambda u: 2.0 * u - 1.0,
    "tijz_minus_ijtz": lambda u: 2.0 * u - 3.0,
    "zijt_plus_ijtz": lambda u: 2.0 * u + 1.0,
    "zijz": lambda u: 2.0 * u,
    "tijt": lambda u: 2.0 * u - 4.0,
}
_HELICITY_B = {
    "tijz": lambda u: 6.0 * u ** 2 - 6.0 * u + 1.0,
    "tijz_minus_ijtz": lambda u: 10.0 * u ** 2 - 14.0 * u + 3.0,
    "zijt_plus_ijtz": lambda u: 2.0 * u ** 2 + 2.0 * u - 1.0,
    "zijz": lambda u: 8.0 * u ** 2 - 6.0 * u,
    "tijt": lambda u: 8.0 * u ** 2 - 14.0 * u + 4.0,
}
_HELICITY_GQ_F = {
    "tijz": lambda u: -2.0 * (1.0 - u),
    "tijz_minus_ijtz": lambda u: -2.0 * u * (1.0 - u),
    "zijt_plus_ijtz": lambda u: -(4.0 - 2.0 * u) * (1.0 - u),
    "zijz": lambda u: -(u + 3.0) * (1.0 - u),
    "tijt": lambda u: (1.0 - u) ** 2,
}

_GG_COORD_CHANNELS = (
    "unpolar", "unpolar_c", "unpolar_tijz", "unpolar_zijz",
    "helicity", "helicity_tijz", "helicity_tijz_minus_ijtz",
    "helicity_zijt_plus_ijtz", "helicity_zijz", "helicity_tijt",
    "trans1", "trans2", "trans_zijz",
)
_GG_MOM_CHANNELS = _GG_COORD_CHANNELS
_GQ_COORD_CHANNELS = _GG_COORD_CHANNELS
_GQ_MOM_CHANNELS = _GG_COORD_CHANNELS


def _helicity_key(channel):
    """提取 helicity 系列通道对应的投影键（如 tijz 等）；非 helicity 返回 None。"""
    if channel == "helicity":
        return "tijz"
    if channel.startswith("helicity_"):
        key = channel[len("helicity_"):]
        if key in _HELICITY_R:
            return key
    return None


def _check_channel(channel, allowed, what):
    """校验 channel 字符串是否在允许集合中；非法时列出可选值并抛 ValueError。"""
    if channel not in allowed:
        raise ValueError(
            f"未知 {what} channel={channel!r}；可选 {allowed}")


def _validate_alpha(alpha_s):
    """校验真耦合 ``alpha_s`` 为有限正实数并返回 float；拒绝 bool/np.bool_。"""
    if isinstance(alpha_s, (bool, np.bool_)):
        raise ValueError("alpha_s 必须是有限正实数")
    value = float(alpha_s)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("alpha_s 必须是有限正数")
    return value


def _float_array(value, name):
    """转换输入为 float ndarray，拒绝布尔并检查全部有限，否则抛 ValueError。"""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 必须是实数")
    raw = np.asarray(value, dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError(f"{name} 必须全部有限")
    return raw


def _out(values, reference):
    """标量 reference → Python float；否则返回 ndarray。"""
    values = np.asarray(values, dtype=float)
    return float(values) if np.ndim(reference) == 0 else values


def _poly_q(x):
    """匹配核公共二次多项式 ``q(x)=x²−x+1``。"""
    return x * x - x + 1.0


def _poly_r(x):
    """匹配核三次多项式 ``r(x)=12x³−18x²+28x−11``（g_1/g_3 与 ratio 核使用）。"""
    return 12.0 * x ** 3 - 18.0 * x ** 2 + 28.0 * x - 11.0


def _poly_j(x):
    """ratio 核中间区四次多项式 ``j(x)=−36x⁴+72x³−78x²+32x−3``。"""
    return -36.0 * x ** 4 + 72.0 * x ** 3 - 78.0 * x ** 2 + 32.0 * x - 3.0


# ═══════════════════════════════════════════════════════════════════
# 动量空间匹配核
# ═══════════════════════════════════════════════════════════════════

def momentum_scale_log(x, pz_gev, mu_gev):
    """``ln(4 (x P_z)² / μ²)``（``x`` 为输出动量分数）。

    参数：x 有限实数标量/数组（可为负，平方后不敏感）；pz_gev、mu_gev
    有限正（GeV）。返回与 x 同形（标量→float）的对数参数。
    异常：x 非有限/布尔；pz 或 mu ≤0/非有限时抛 ValueError。
    """
    x = _float_array(x, "x")
    pz_gev = float(pz_gev)
    mu_gev = float(mu_gev)
    if not (np.isfinite(pz_gev) and pz_gev > 0.0):
        raise ValueError("pz_gev 必须是有限正数")
    if not (np.isfinite(mu_gev) and mu_gev > 0.0):
        raise ValueError("mu_gev 必须是有限正数")
    return _out(np.log(4.0 * (x * pz_gev) ** 2 / mu_gev ** 2), x)


def _momentum_log_middle(xi, log_scale):
    """中间区组合 ``log_scale + ln((1−ξ)/ξ)``（0<ξ<1）。"""
    return log_scale + np.log((1.0 - xi) / xi)


def _gg_momentum_raw(channel, xi, log_scale):
    """返回表内 ``c(ξ, log_scale)``（不含耦合/色因子与 plus）。"""
    _check_channel(channel, _GG_MOM_CHANNELS, "gg momentum")
    xi = _float_array(xi, "xi")
    log_scale = _float_array(log_scale, "log_scale")
    xi, log_scale = np.broadcast_arrays(xi, log_scale)
    if np.any(xi == 0.0) or np.any(xi == 1.0):
        raise ValueError("动量空间核在 ξ=0 或 ξ=1 处无定义")
    # 先按 ξ 的三段定义域分掩码：>1、中间 (0,1)、<0；每区用各自的
    # 对数支路（外层 log((x−1)/x) vs log((1−x)/(−x))）和多项式常数。
    out = np.full(xi.shape, np.nan, dtype=float)
    gt = xi > 1.0
    mid = (xi > 0.0) & (xi < 1.0)
    neg = xi < 0.0

    hel = _helicity_key(channel)
    if channel == "unpolar":
        # ξ>1 与 ξ<0 使用同一 _poly_r 多项式但分母/对数方向按支路翻转；
        # 中间区用 log_scale + ln((1−ξ)/ξ) 与四次多项式 p（与文献表一致）。
        if np.any(gt):
            x = xi[gt]
            out[gt] = (2.0 * _poly_q(x) ** 2 / (x - 1.0)
                       * np.log((x - 1.0) / x)
                       + _poly_r(x) / (6.0 * (x - 1.0)))
        if np.any(mid):
            x = xi[mid]
            p = (13.0 - 8.0 * x - 30.0 * x ** 2
                 + 32.0 * x ** 3 - 20.0 * x ** 4)
            out[mid] = (2.0 * _poly_q(x) ** 2 / (1.0 - x)
                        * _momentum_log_middle(x, log_scale[mid])
                        + p / (6.0 * (1.0 - x)))
        if np.any(neg):
            x = xi[neg]
            out[neg] = (2.0 * _poly_q(x) ** 2 / (1.0 - x)
                        * np.log((1.0 - x) / (-x))
                        + _poly_r(x) / (6.0 * (1.0 - x)))
        return _out(out, xi)
    if channel == "unpolar_c":
        if np.any(gt):
            x = xi[gt]
            out[gt] = (_poly_q(x) ** 2 / (x - 1.0)
                       * np.log((x - 1.0) / x)
                       + _poly_r(x) / (12.0 * (x - 1.0)))
        if np.any(mid):
            x = xi[mid]
            out[mid] = (_poly_q(x) ** 2 / (1.0 - x)
                        * _momentum_log_middle(x, log_scale[mid])
                        + _poly_j(x) / (12.0 * (1.0 - x)))
        if np.any(neg):
            x = xi[neg]
            out[neg] = (_poly_q(x) ** 2 / (1.0 - x)
                        * np.log((1.0 - x) / (-x))
                        + _poly_r(x) / (12.0 * (1.0 - x)))
        return _out(out, xi)
    if channel in ("unpolar_tijz", "unpolar_zijz"):
        outer = _gg_momentum_raw("unpolar_c", xi, log_scale)
        out = np.array(np.broadcast_to(outer, xi.shape), dtype=float, copy=True)
        if np.any(mid):
            x = xi[mid]
            if channel == "unpolar_tijz":
                p = (-24.0 * x ** 4 + 48.0 * x ** 3
                     - 60.0 * x ** 2 + 20.0 * x + 9.0)
            else:
                p = (-20.0 * x ** 4 + 32.0 * x ** 3
                     - 42.0 * x ** 2 + 16.0 * x + 13.0)
            out[mid] = (_poly_q(x) ** 2 / (1.0 - x)
                        * _momentum_log_middle(x, log_scale[mid])
                        + p / (12.0 * (1.0 - x)))
        return _out(out, xi)
    if channel == "trans1":
        if np.any(gt):
            x = xi[gt]
            out[gt] = (2.0 * x ** 2 / (x - 1.0)
                       * np.log((x - 1.0) / x)
                       + (2.0 * x + 1.0) / (x - 1.0))
        if np.any(mid):
            x = xi[mid]
            p = (2.0 * x ** 4 - 2.0 * x ** 3 - 12.0 * x ** 2
                 + 4.0 * x + 5.0)
            out[mid] = (2.0 * x ** 2 / (1.0 - x)
                        * _momentum_log_middle(x, log_scale[mid])
                        + p / (3.0 * (1.0 - x)))
        if np.any(neg):
            x = xi[neg]
            out[neg] = (2.0 * x ** 2 / (1.0 - x)
                        * np.log((1.0 - x) / (-x))
                        + (2.0 * x + 1.0) / (1.0 - x))
        return _out(out, xi)
    if channel == "trans2":
        outer = _gg_momentum_raw("trans1", xi, log_scale)
        out = np.array(np.broadcast_to(outer, xi.shape), dtype=float, copy=True)
        if np.any(mid):
            x = xi[mid]
            out[mid] = (2.0 * x ** 2 / (1.0 - x)
                        * _momentum_log_middle(x, log_scale[mid])
                        + 3.0 * (1.0 + x))
        return _out(out, xi)
    if channel == "trans_zijz":
        if np.any(gt):
            x = xi[gt]
            out[gt] = (x ** 2 / (x - 1.0) * np.log((x - 1.0) / x)
                       + (2.0 * x + 1.0) / (2.0 * (x - 1.0)))
        if np.any(mid):
            x = xi[mid]
            p = (-2.0 * x ** 4 + 2.0 * x ** 3 - 6.0 * x ** 2
                 - 4.0 * x + 13.0)
            out[mid] = (x ** 2 / (1.0 - x)
                        * _momentum_log_middle(x, log_scale[mid])
                        + p / (6.0 * (1.0 - x)))
        if np.any(neg):
            x = xi[neg]
            out[neg] = (x ** 2 / (1.0 - x)
                        * np.log((1.0 - x) / (-x))
                        + (2.0 * x + 1.0) / (2.0 * (1.0 - x)))
        return _out(out, xi)
    if hel is not None:
        if np.any(gt):
            x = xi[gt]
            out[gt] = (2.0 * x * (2.0 * x ** 2 - 3.0 * x + 2.0)
                       / (x - 1.0) * np.log((x - 1.0) / x)
                       + (12.0 * x ** 2 - 12.0 * x + 10.0)
                       / (3.0 * (x - 1.0)))
        if np.any(mid):
            x = xi[mid]
            out[mid] = (2.0 * x * (2.0 * x ** 2 - 3.0 * x + 2.0)
                        / (1.0 - x)
                        * _momentum_log_middle(x, log_scale[mid])
                        + _HELICITY_N[hel](x) / (3.0 * (1.0 - x)))
        if np.any(neg):
            x = xi[neg]
            out[neg] = (2.0 * x * (2.0 * x ** 2 - 3.0 * x + 2.0)
                        / (1.0 - x)
                        * np.log((1.0 - x) / (-x))
                        + (12.0 * x ** 2 - 12.0 * x + 10.0)
                        / (3.0 * (1.0 - x)))
        return _out(out, xi)
    raise ValueError(f"未处理的 gg momentum channel={channel!r}")


def gluon_momentum_kernel_gg(channel, xi, log_scale, alpha_s=0.296):
    """胶子-胶子一圈动量空间匹配核 ``C^{(1)}_{g/g}``（含 α_s C_A/(2π)）。

    输入 ``xi`` 为 momentum fraction ratio，``log_scale`` 为
    ``ln(4 x² P_z²/μ²)``。返回值为被 ``(1−ξ)_+`` 作用的原始函数；
    对角 kernel 的 plus 减除与 helicity 的加权 plus 处方由调用方处理。

    channel 可为 ``unpolar``、``unpolar_c``、``unpolar_tijz``、
    ``unpolar_zijz``、``helicity``、``helicity_*`` 变体、``trans1``、
    ``trans2``、``trans_zijz``（见 ``_GG_MOM_CHANNELS``）。
    xi/log_scale 先转实数并广播，要求全部有限且不含 0、1；返回同广播
    形状数组（标量→float）。异常：channel 非法、xi 含 0/1、alpha_s 非正
    或布尔、输入非有限时抛 ValueError。
    """
    alpha_s = _validate_alpha(alpha_s)
    raw = _gg_momentum_raw(channel, xi, log_scale)
    return _out(alpha_s * CA / (2.0 * pi) * np.asarray(raw), xi)


def _gq_momentum_c_raw(channel, xi, log_scale):
    """g/q 单边 ``c(ξ)``（尚未对 ±ξ 对称化）。"""
    _check_channel(channel, _GQ_MOM_CHANNELS, "gq momentum")
    xi = _float_array(xi, "xi")
    log_scale = _float_array(log_scale, "log_scale")
    xi, log_scale = np.broadcast_arrays(xi, log_scale)
    if np.any(xi == 0.0) or np.any(xi == 1.0):
        raise ValueError("动量空间核在 ξ=0 或 ξ=1 处无定义")
    out = np.full(xi.shape, np.nan, dtype=float)
    gt = xi > 1.0
    mid = (xi > 0.0) & (xi < 1.0)
    neg = xi < 0.0

    if channel.startswith("trans"):
        return np.zeros(xi.shape, dtype=float)
    q2 = lambda x: x * x - 2.0 * x + 2.0  # noqa: E731
    if channel in ("unpolar", "unpolar_c", "unpolar_tijz", "unpolar_zijz"):
        if channel == "unpolar":
            constants_gt, constants_neg = (-2.0, 1.0), (2.0, -1.0)
            mid_poly = lambda x: -2.0 * x + 3.0  # noqa: E731
        elif channel == "unpolar_c":
            constants_gt, constants_neg = (-2.0, 3.0), (2.0, -3.0)
            mid_poly = lambda x: -4.0 * x ** 2 + 6.0 * x + 1.0  # noqa: E731
        elif channel == "unpolar_tijz":
            constants_gt, constants_neg = (-2.0, 1.0), (2.0, -1.0)
            mid_poly = lambda x: -2.0 * x ** 2 + 6.0 * x - 3.0  # noqa: E731
        else:  # unpolar_zijz
            constants_gt, constants_neg = (-2.0, 5.0), (2.0, -5.0)
            mid_poly = lambda x: 6.0 * x - 1.0  # noqa: E731
        if np.any(gt):
            x = xi[gt]
            out[gt] = (-2.0 * q2(x) * np.log((x - 1.0) / x)
                       + constants_gt[0] * x + constants_gt[1])
        if np.any(mid):
            x = xi[mid]
            out[mid] = (2.0 * q2(x)
                        * _momentum_log_middle(x, log_scale[mid])
                        + mid_poly(x))
        if np.any(neg):
            x = xi[neg]
            out[neg] = (2.0 * q2(x) * np.log((1.0 - x) / (-x))
                        + constants_neg[0] * x + constants_neg[1])
        return out
    hel = _helicity_key(channel)
    if hel is not None:
        if np.any(gt):
            x = xi[gt]
            out[gt] = (2.0 * x * (x - 2.0) * np.log((x - 1.0) / x)
                       + _HELICITY_A[hel](x))
        if np.any(mid):
            x = xi[mid]
            out[mid] = (-2.0 * x * (x - 2.0)
                        * _momentum_log_middle(x, log_scale[mid])
                        + _HELICITY_B[hel](x))
        if np.any(neg):
            x = xi[neg]
            out[neg] = (2.0 * x * (2.0 - x)
                        * np.log((1.0 - x) / (-x))
                        - _HELICITY_A[hel](x))
        return out
    raise ValueError(f"未处理的 gq momentum channel={channel!r}")


def gluon_momentum_kernel_gq(channel, xi, log_scale, alpha_s=0.296):
    """胶子-夸克动量空间匹配核（已按文献对 ±ξ 对称化）。

    unpolarized 系列取 ``c(ξ)+c(−ξ)``，helicity 系列取
    ``c(ξ)−c(−ξ)``，transversity 系列恒为 0；公共前因子
    ``α_s C_F/(8π)``。

    参数/异常：channel 同 gg 动量通道集合；xi/log_scale 有限广播且
    ``|xi| ≠ 1`` 与 ``xi ≠ 0``（对称化需要 ±ξ 都非奇点）；alpha_s 有限正。
    transversity 分支在完成 channel/输入轴校验后直接返回 0（标量 0.0
    或同广播形状零数组）；其余通道用 ``c(ξ)±c(−ξ)`` 并乘
    ``α_s C_F/(8π)``。返回同广播形状数组；标量输入返回 float。
    异常：channel 非法、xi 命中 0/±1、alpha_s 非法、输入非有限时抛
    ValueError。
    """
    alpha_s = _validate_alpha(alpha_s)
    _check_channel(channel, _GQ_MOM_CHANNELS, "gq momentum")
    xi = _float_array(xi, "xi")
    log_scale = _float_array(log_scale, "log_scale")
    xi, log_scale = np.broadcast_arrays(xi, log_scale)
    if np.any(np.abs(xi) == 1.0) or np.any(xi == 0.0):
        raise ValueError("对称化动量核在 ξ=0、±1 处无定义")
    if channel.startswith("trans"):
        shape = np.broadcast(xi, log_scale).shape
        return 0.0 if shape == () else np.zeros(shape, dtype=float)
    plus = _gq_momentum_c_raw(channel, xi, log_scale)
    minus = _gq_momentum_c_raw(channel, -xi, log_scale)
    value = plus - minus if _helicity_key(channel) is not None else plus + minus
    return _out(alpha_s * CF / (8.0 * pi) * value, xi)


# ═══════════════════════════════════════════════════════════════════
# 坐标空间匹配核
# ═══════════════════════════════════════════════════════════════════

def _gg_coordinate_raw(channel, u, L_z):
    """坐标空间 gg 括号内函数（不含耦合/色因子与 plus）。"""
    _check_channel(channel, _GG_COORD_CHANNELS, "gg coordinate")
    u = _float_array(u, "u")
    L_z = _float_array(L_z, "L_z")
    u, L_z = np.broadcast_arrays(u, L_z)
    if np.any(u <= 0.0) or np.any(u >= 1.0):
        raise ValueError("坐标核定义域要求 0 < u < 1")
    q2 = _poly_q(u)
    log1 = np.log(1.0 - u)
    if channel == "unpolar":
        return (-2.0 * q2 ** 2 / (1.0 - u) * L_z
                - 4.0 * (1.0 + log1) / (1.0 - u)
                - 4.0 * u ** 3 + 6.0 * u ** 2 - 6.0 * u + 8.0)
    if channel == "unpolar_c":
        return (-2.0 * q2 ** 2 / (1.0 - u) * L_z
                - 4.0 * (1.0 + log1) / (1.0 - u)
                - 4.0 / 3.0 * u ** 3 + 2.0 * u ** 2 - 2.0 * u + 16.0 / 3.0)
    if channel == "unpolar_tijz":
        return (-2.0 * q2 ** 2 / (1.0 - u) * L_z
                - (3.0 + 4.0 * log1) / (1.0 - u)
                + 19.0 / 3.0 - 3.0 * u + 4.0 * u ** 2
                - 10.0 / 3.0 * u ** 3)
    if channel == "unpolar_zijz":
        return (-2.0 * q2 ** 2 / (1.0 - u) * L_z
                - 2.0 * (1.0 + 2.0 * log1) / (1.0 - u)
                - 4.0 * u ** 3 + 6.0 * u ** 2 - 4.0 * u + 6.0)
    if channel == "trans1":
        return (-2.0 * u ** 2 / (1.0 - u) * L_z
                - 4.0 * (1.0 + log1) / (1.0 - u)
                + 14.0 / 3.0 - 2.0 / 3.0 * u ** 3)
    if channel == "trans2":
        return (-2.0 * u ** 2 / (1.0 - u) * L_z
                - (3.0 + 4.0 * log1) / (1.0 - u) + 5.0 - u)
    if channel == "trans_zijz":
        return (-2.0 * u ** 2 / (1.0 - u) * L_z
                - 2.0 * (1.0 + 2.0 * log1) / (1.0 - u)
                + 16.0 / 3.0 - 2.0 * u + 2.0 / 3.0 * u ** 3)
    hel = _helicity_key(channel)
    if hel is not None:
        return (1.0 / u * (
            -2.0 * u ** 2 * (2.0 * u ** 2 - 3.0 * u + 2.0)
            / (1.0 - u) * L_z
            - 4.0 * u * log1 / (1.0 - u)
            - u ** 2 * _HELICITY_R[hel](u) / (1.0 - u)))
    raise ValueError(f"未处理的 gg coordinate channel={channel!r}")


def gluon_coordinate_kernel_gg(channel, u, L_z, alpha_s=0.296):
    """胶子-胶子一圈坐标空间匹配核（含 α_s C_A/(2π)）。

    参数：channel 同 ``_GG_COORD_CHANNELS``；u 为坐标空间分数（必须严格
    ``0<u<1``）；L_z=``ln(z²μ²e^{2γ_E}/4)``（有限）；alpha_s 真耦合（正）。
    u/L_z 广播，返回同形数组（标量→float），为不含 δ(1−u) 的括号内函数。
    异常：channel 非法或 u 越界、alpha_s 非法、L_z 非有限抛 ValueError。
    """
    alpha_s = _validate_alpha(alpha_s)
    raw = _gg_coordinate_raw(channel, u, L_z)
    return _out(alpha_s * CA / (2.0 * pi) * np.asarray(raw), u)


def _gq_coordinate_raw(channel, u, L_z):
    """坐标空间 g/q 括号内函数（不含耦合/色因子）。"""
    _check_channel(channel, _GQ_COORD_CHANNELS, "gq coordinate")
    u = _float_array(u, "u")
    L_z = _float_array(L_z, "L_z")
    u, L_z = np.broadcast_arrays(u, L_z)
    if np.any(u <= 0.0) or np.any(u >= 1.0):
        raise ValueError("坐标核定义域要求 0 < u < 1")
    if channel.startswith("trans"):
        return np.zeros(u.shape, dtype=float)
    q2 = u * u - 2.0 * u + 2.0
    if channel == "unpolar":
        return -q2 * L_z + 3.0 * u ** 2 - 6.0 * u + 4.0
    if channel == "unpolar_c":
        return q2 * (1.0 - L_z)
    if channel == "unpolar_tijz":
        return -q2 * L_z + 2.0 * u ** 2 - 2.0 * u + 1.0
    if channel == "unpolar_zijz":
        return -q2 * L_z + 3.0 * u ** 2 - 2.0 * u
    hel = _helicity_key(channel)
    if hel is not None:
        return -u * (2.0 - u) * L_z + _HELICITY_GQ_F[hel](u)
    raise ValueError(f"未处理的 gq coordinate channel={channel!r}")


def gluon_coordinate_kernel_gq(channel, u, L_z, alpha_s=0.296):
    """胶子-夸克一圈坐标空间匹配核（含 α_s C_F/(2π)）。

    参数/定义域同 gg 坐标核（u∈(0,1)、L_z 有限、alpha_s 正）；transversity
    系列原始函数为 0（返回同形零数组，标量→float）；helicity 系列用
    ``−u(2−u)L_z + F_hel(u)``；unpolarized 系列用 q2=u²−2u+2 组合。
    返回括号内函数（已乘 α_s C_F/(2π)）。
    """
    alpha_s = _validate_alpha(alpha_s)
    raw = _gq_coordinate_raw(channel, u, L_z)
    return _out(alpha_s * CF / (2.0 * pi) * np.asarray(raw), u)


# ═══════════════════════════════════════════════════════════════════
# 项目 note 的 unpolar_c 动量/坐标 ratio 核（matching_formulas.md §6）
# ═══════════════════════════════════════════════════════════════════

def gluon_ratio_kernel(xi, q_gev, mu_gev):
    """``matching_formulas.md`` §6 的 ``K^{gg}_ratio(ξ, μ/q)``。

    返回 plus 前函数（不含 ``δ(1−ξ)`` 与 ``ā = α_s C_A/(2π)``）。
    ``q_gev = |p_z|`` 为 parton 动量（fm 换算后的 GeV）。与统一论文
    附加投影的 ``unpolar_c`` 核相差精确因子 2。

    参数
    ----
    xi : array_like | float
        动量分数比 ξ；按 ξ>1、0<ξ<1、ξ<0 三分区；ξ=0/1 处无定义。
    q_gev : float
        parton 动量（GeV，有限正）；中间区对数用 ``ln(4q²ξ(1−ξ)/μ²)``。
    mu_gev : float
        匹配标度（GeV，有限正）。

    返回
    ----
    括号内函数（未乘耦合/未做 plus）；中间区含 ``2 q²(ξ)/...·log + j/...``
    （与 ``gluon_ratio_kernel_coordinate`` 及契约对照，因子 2 差异锁定）。
    异常：xi 含 0/1、q/mu 非正或非有限、xi 不可转 float 时抛 ValueError
    （xi 转数组未拒 bool？``_float_array`` 会拒 bool）。
    """
    xi = _float_array(xi, "xi")
    q_gev = float(q_gev)
    mu_gev = float(mu_gev)
    if not (np.isfinite(q_gev) and q_gev > 0.0):
        raise ValueError("q_gev 必须是有限正数")
    if not (np.isfinite(mu_gev) and mu_gev > 0.0):
        raise ValueError("mu_gev 必须是有限正数")
    if np.any(xi == 0.0) or np.any(xi == 1.0):
        raise ValueError("ratio 核在 ξ=0 或 ξ=1 处无定义")
    out = np.full(xi.shape, np.nan, dtype=float)
    gt = xi > 1.0
    mid = (xi > 0.0) & (xi < 1.0)
    neg = xi < 0.0
    if np.any(gt):
        x = xi[gt]
        out[gt] = (2.0 * _poly_q(x) ** 2 / (x - 1.0)
                   * np.log((x - 1.0) / x)
                   + _poly_r(x) / (6.0 * (x - 1.0)))
    if np.any(mid):
        x = xi[mid]
        out[mid] = (2.0 * _poly_q(x) ** 2 / (1.0 - x)
                    * np.log(4.0 * q_gev ** 2 * x * (1.0 - x)
                             / mu_gev ** 2)
                    + _poly_j(x) / (6.0 * (1.0 - x)))
    if np.any(neg):
        x = xi[neg]
        out[neg] = (2.0 * _poly_q(x) ** 2 / (1.0 - x)
                    * np.log((1.0 - x) / (-x))
                    + _poly_r(x) / (6.0 * (1.0 - x)))
    return _out(out, xi)


def gluon_ratio_kernel_coordinate(u, L_z):
    """project note 的坐标空间 ``unpolar_c`` ratio 括号内函数。

    直接转发 ``_gg_coordinate_raw('unpolar_c', u, L_z)``：
    ``−2 q²/(1−u)·L_z − 4(1+ln(1−u))/(1−u) − 4/3 u³ + 2u² − 2u + 16/3``；
    定义域 ``0<u<1``。输入有限性由 ``_float_array`` 校验；返回广播数组
    （标量→float），不含耦合/plus。
    """
    return _gg_coordinate_raw("unpolar_c", u, L_z)


def gluon_hybrid_kernel_addition(xi, q_gev, zs_fm):
    """``C_hybrid = C_ratio + ā (5/6)[...]`` 中括号内的附加函数（含 5/6）。

    返回 ``(5/6)(-1/|1−ξ| + 2 Si((1−ξ) q z_s/ħc)/(π(1−ξ)))``；
    ``z_s`` 由 fm 换算到 GeV⁻¹。

    参数：xi 有限实数（ξ=1 处 1−ξ 为零且 |1−ξ| 在分母，显式报错）；
    q_gev 与 zs_fm 必须有限正。内部延迟导入 ``scipy.special.sici`` 取 Si；
    返回与 xi 同形数组（标量→float）。
    """
    from scipy.special import sici

    xi = _float_array(xi, "xi")
    q_gev = float(q_gev)
    zs_fm = float(zs_fm)
    if not (np.isfinite(q_gev) and q_gev > 0.0):
        raise ValueError("q_gev 必须是有限正数")
    if not (np.isfinite(zs_fm) and zs_fm > 0.0):
        raise ValueError("zs_fm 必须是有限正数")
    if np.any(xi == 1.0):
        raise ValueError("hybrid 附加项在 ξ=1 处无定义")
    k = 1.0 - xi
    s_y = q_gev * zs_fm / HBARC_GEV_FM
    si = sici(k * s_y)[0]
    return (5.0 / 6.0) * (-1.0 / np.abs(k)
                          + 2.0 * si / (pi * k))


def gluon_direct_kernel_delta(q_gev, mu_gev):
    """直接核相对 ratio 核的 δ(k) 附加系数 ``(5/6)ln(μ²/4q²)+8/3``。

    参数：q_gev、mu_gev 为有限正 float（GeV）；返回 Python float。
    异常：任一非有限正抛 ValueError（同时拒 bool 经 float 转换后可能接受
    True=1；调用方传物理数值）。
    """
    q_gev = float(q_gev)
    mu_gev = float(mu_gev)
    if not (np.isfinite(q_gev) and q_gev > 0.0):
        raise ValueError("q_gev 必须是有限正数")
    if not (np.isfinite(mu_gev) and mu_gev > 0.0):
        raise ValueError("mu_gev 必须是有限正数")
    return 5.0 / 6.0 * math.log(mu_gev ** 2 / (4.0 * q_gev ** 2)) + 8.0 / 3.0


# ═══════════════════════════════════════════════════════════════════
# Leading-twist OPE 矩与 ratio-scheme 修正
# ═══════════════════════════════════════════════════════════════════

def _harmonic(n, order=1):
    """广义调和数 ``H_n^{(order)} = Σ_{k=1}^n k^{−order}``（逐元素）。

    参数
    ----
    n : array_like | int
        非负整数（浮点整数值会转 int；负值或非整数抛 ValueError）。
    order : int, 默认 1
        幂次（1→H_n，2→H_n^{(2)}）。

    返回
    ----
    ndarray：先预计算到 max(n) 的 cumsum 数组再按 n 索引（O(max n)）。
    空输入返回空数组；n 必须非负。
    """
    n = np.asarray(n)
    if n.dtype.kind not in "iu":
        if not np.all(n == np.floor(n)):
            raise ValueError("n 必须为非负整数")
        n = n.astype(int)
    if np.any(n < 0):
        raise ValueError("n 必须为非负整数")
    max_n = int(np.max(n)) if n.size else 0
    values = np.zeros(max_n + 1, dtype=float)
    if max_n >= 1:
        k = np.arange(1, max_n + 1, dtype=float)
        values[1:] = np.cumsum(k ** (-order))
    return values[n]


def gluon_ope_moment_coefficients(channel, n, alpha_s, L_z):
    """leading-twist OPE 矩系数 ``(C_{n,g/g}, C_{n,g/q})``。

    ``channel='unpolar'`` 或 ``'helicity'``；``n`` 为非负整数（数组
    或标量）。公式为统一论文式 (C_n gg/gq)。

    参数
    ----
    channel : {'unpolar','helicity'}
        投影通道；helicity 的 gq 系数带整体负号与不同分母。
    n : int | array_like[int]
        非负整数矩阶（可为数组）；浮点整数值会转 int，非整数或负值报错。
    alpha_s : float
        真耦合（严格正）；内部以 α_s C_A/(2π) 或 α_s C_F/(2π) 进入。
    L_z : float | array_like
        局域短距对数（有限）。

    返回
    ----
    dict ``{'C_gg': ..., 'C_gq': ...}``；标量 n 返回 float，数组/数组 L_z
    返回 ndarray。`_harmonic(n,1/2)` 提供 H_n 与 H_n^{(2)}。
    异常：channel 非法、n 非整数/负、alpha_s 非法、L_z 非有限时抛错。
    """
    alpha_s = _validate_alpha(alpha_s)
    L_z = _float_array(L_z, "L_z")
    if channel not in ("unpolar", "helicity"):
        raise ValueError("channel 必须是 'unpolar' 或 'helicity'")
    n_arr = np.asarray(n)
    if n_arr.dtype.kind not in "iu":
        if not np.all(n_arr == np.floor(n_arr)):
            raise ValueError("n 必须为非负整数")
        n_arr = n_arr.astype(int)
    if np.any(n_arr < 0):
        raise ValueError("n 必须为非负整数")
    nf_ = n_arr.astype(float)
    H1 = _harmonic(n_arr, 1)
    H2 = _harmonic(n_arr, 2)
    if channel == "unpolar":
        c_gg = 1.0 + alpha_s * CA / (2.0 * pi) * (
            (2.0 * H1 - 1.0 + 4.0 / (nf_ + 2.0) - 2.0 / (nf_ + 3.0)
             + 2.0 / (nf_ + 4.0)) * L_z
            - 2.0 * (H1 ** 2 + H2) + 4.0 * H1 - 2.0
            + 8.0 / (nf_ + 1.0) - 6.0 / (nf_ + 2.0)
            + 6.0 / (nf_ + 3.0) - 4.0 / (nf_ + 4.0))
        c_gq = alpha_s * CF / (2.0 * pi) * (
            (nf_ ** 2 + 5.0 * nf_ + 8.0) * (1.0 - L_z) + 4.0
        ) / ((nf_ + 1.0) * (nf_ + 2.0) * (nf_ + 3.0))
    else:
        c_gg = 1.0 + alpha_s * CA / (2.0 * pi) * (
            (2.0 * H1 - 0.5 + 2.0 / (nf_ + 1.0) - 2.0 / (nf_ + 2.0)
             + 4.0 / (nf_ + 3.0)) * L_z
            - 2.0 * (H1 ** 2 + H2) + 3.0 * H1 - 1.5
            + 3.0 / (nf_ + 1.0) + 3.0 / (nf_ + 2.0)
            - 2.0 / (nf_ + 3.0))
        c_gq = -alpha_s * CF / (2.0 * pi) * (
            (nf_ + 4.0) / ((nf_ + 2.0) * (nf_ + 3.0)) * L_z
            + 2.0 / ((nf_ + 1.0) * (nf_ + 2.0)))
    return {"C_gg": _out(c_gg, n_arr), "C_gq": _out(c_gq, n_arr)}


def gluon_ratio_moment_shift(channel, alpha_s, L_z, moment_ratio):
    """ratio-scheme 胶子分母带来的 moment-independent shift δC。

    ``moment_ratio``：unpolarized 为 ``a_2^Σ/a_2^g``，helicity 为
    ``Δa_3^Σ/Δa_3^g``。返回 ``δC_{g/g}``（单圈）。

    公式：unpolar ``δC = −α_s C_F/(2π)·ratio·(2 − 4/3 L_z)``；
    helicity ``δC = +α_s C_F/(2π)·ratio/12·(5 L_z + 4)``。
    参数：channel 仅两值；alpha_s 严格正；L_z/moment_ratio 有限可广播。
    返回标量 float 或 ndarray；异常为非法 channel/非有限输入。
    """
    alpha_s = _validate_alpha(alpha_s)
    L_z = _float_array(L_z, "L_z")
    moment_ratio = _float_array(moment_ratio, "moment_ratio")
    if channel == "unpolar":
        return _out(-alpha_s * CF / (2.0 * pi) * moment_ratio
                    * (2.0 - 4.0 / 3.0 * L_z), L_z)
    if channel == "helicity":
        return _out(alpha_s * CF / (2.0 * pi) * moment_ratio / 12.0
                    * (5.0 * L_z + 4.0), L_z)
    raise ValueError("channel 必须是 'unpolar' 或 'helicity'")


def gluon_ratio_moment_coefficients(channel, n, alpha_s, L_z, moment_ratio):
    """ratio-scheme 矩系数 ``C_{n,g/g}^{ratio}`` 与 ``C_{n,g/q}``。

    先取 ``gluon_ope_moment_coefficients`` 的 base moments；参考阶
    ``ref_n = 0``（unpolar）或 ``1``（helicity），计算
    ``C_gg^{ratio} = base_C_gg − (base_C_gg(n=ref_n) − 1) + δC``；
    ``C_gq`` 不变。返回 dict ``{'C_gg', 'C_gq', 'delta_gg'}``（标量→float，
    数组→ndarray）。异常同各子函数（非法 channel/n/alpha_s/L_z/ratio）。
    """
    if channel not in ("unpolar", "helicity"):
        raise ValueError("channel 必须是 'unpolar' 或 'helicity'")
    base = gluon_ope_moment_coefficients(channel, n, alpha_s, L_z)
    ref_n = 0 if channel == "unpolar" else 1
    ref = gluon_ope_moment_coefficients(channel, ref_n, alpha_s, L_z)
    shift = gluon_ratio_moment_shift(channel, alpha_s, L_z, moment_ratio)
    c_gg = np.asarray(base["C_gg"]) - (np.asarray(ref["C_gg"]) - 1.0) + shift
    c_gq = np.asarray(base["C_gq"])
    return {"C_gg": _out(c_gg, n), "C_gq": _out(c_gq, n), "delta_gg": shift}


# ═══════════════════════════════════════════════════════════════════
# LO 单态 DGLAP splitting functions
# ═══════════════════════════════════════════════════════════════════

def lo_splitting_function(name, x):
    """LO splitting 正则部分（不含 ``[1/(1−x)]_+`` 与 δ 项）。

    ``name`` ∈ ``P_gg, P_gq, P_qg, P_qq``。``x`` 定义域 ``(0,1)``；
    ``1/(1−x)`` 以 plus 处方理解。

    参数
    ----
    name : str
        splitting 名称。
    x : array_like | float
        动量分数，必须有限且严格 0<x<1。

    返回
    ----
    正则部分（不含 plus 与 δ(1−x)）的 float/数组：
    ``P_gg = 2C_A[x/(1−x)+(1−x)/x+x(1−x)]``；
    ``P_gq = C_F[1+(1−x)²]/x``；
    ``P_qg = T_R[x²+(1−x)²]``（T_R=0.5）；
    ``P_qq = C_F(1+x²)/(1−x)``。
    异常：name 非法或 x 越界/非有限抛 ValueError。
    """
    if name not in ("P_gg", "P_gq", "P_qg", "P_qq"):
        raise ValueError("name 必须是 P_gg/P_gq/P_qg/P_qq")
    x = _float_array(x, "x")
    if np.any(x <= 0.0) or np.any(x >= 1.0):
        raise ValueError("splitting function 定义域要求 0 < x < 1")
    if name == "P_gg":
        return _out(2.0 * CA * (x / (1.0 - x) + (1.0 - x) / x
                                + x * (1.0 - x)), x)
    if name == "P_gq":
        return _out(CF * (1.0 + (1.0 - x) ** 2) / x, x)
    if name == "P_qg":
        return _out(TR * (x ** 2 + (1.0 - x) ** 2), x)
    return _out(CF * (1.0 + x ** 2) / (1.0 - x), x)


def lo_splitting_delta(name, nf=3.0):
    """LO splitting 的 δ(1−x) 系数。

    ``P_gg``：``(11 C_A − 4 T_R nf)/6``；``P_qq``：``3/2 C_F``；
    ``P_gq/P_qg``：0.0。参数 nf 有限非负；name 非法或 nf 非法抛 ValueError。
    返回 float。
    """
    if name not in ("P_gg", "P_gq", "P_qg", "P_qq"):
        raise ValueError("name 必须是 P_gg/P_gq/P_qg/P_qq")
    nf = float(nf)
    if not np.isfinite(nf) or nf < 0.0:
        raise ValueError("nf 必须是非负有限数")
    if name == "P_gg":
        return (11.0 * CA - 4.0 * TR * nf) / 6.0
    if name == "P_qq":
        return 1.5 * CF
    return 0.0


def lo_splitting_moment(name, n, nf=3.0):
    """LO splitting 的 Mellin 矩 ``∫_0^1 x^n P(x) dx``（解析含 plus）。

    对 ``P_gg``/``P_gq`` 的矩要求 ``n>=1``（``n=0`` 在 x→0 发散）。

    参数：name ∈ P_gg/P_gq/P_qg/P_qq；n 非负整数（int 转换）；nf 有限
    非负。返回 float：
    ``P_qq = C_F(−H_n − H_{n+2} + 3/2)``；
    ``P_qg = T_R(2/(n+3) − 2/(n+2) + 1/(n+1))``（由 x^n[x²+(1−x)²] 积分）；
    ``P_gq = C_F(2/n − 2/(n+1) + 1/(n+2))``（n≥1）；
    ``P_gg = 2C_A(−H_{n+1} + 1/n − 1/(n+1) + 1/(n+2) − 1/(n+3))
    + δP_gg``（n≥1，含 δ 项）。
    异常：name 非法、n<0 或 P_gg/P_gq n=0、nf 非法时抛 ValueError。
    """
    if name not in ("P_gg", "P_gq", "P_qg", "P_qq"):
        raise ValueError("name 必须是 P_gg/P_gq/P_qg/P_qq")
    n = int(n)
    if n < 0:
        raise ValueError("n 必须为非负整数")
    nf = float(nf)
    if not np.isfinite(nf) or nf < 0.0:
        raise ValueError("nf 必须是非负有限数")
    if name == "P_qq":
        h_n = float(_harmonic(np.array(n), 1))
        h_n2 = float(_harmonic(np.array(n + 2), 1))
        return CF * (-h_n - h_n2 + 1.5)
    if name == "P_qg":
        # ∫ x^n [x²+(1−x)²] dx = 2/(n+3) - 2/(n+2) + 1/(n+1)
        return TR * (2.0 / (n + 3.0) - 2.0 / (n + 2.0)
                     + 1.0 / (n + 1.0))
    if n < 1:
        raise ValueError(f"{name} 的 n=0 矩在 x→0 发散")
    if name == "P_gq":
        return CF * (2.0 / n - 2.0 / (n + 1.0) + 1.0 / (n + 2.0))
    # P_gg
    h_n1 = float(_harmonic(np.array(n + 1), 1))
    return (2.0 * CA * (-h_n1 + 1.0 / n - 1.0 / (n + 1.0)
                        + 1.0 / (n + 2.0) - 1.0 / (n + 3.0))
            + lo_splitting_delta("P_gg", nf))


# ═══════════════════════════════════════════════════════════════════
# T−S 单态 RGR / LRR
# ═══════════════════════════════════════════════════════════════════

APV_N_A = 1.224
APV_B_R = 32.0 / 81.0
APV_D1 = -3397.0 / 20736.0
APV_R_A0 = APV_N_A * (1.0 + APV_D1)
RGR_P_TILDE2_NF3 = ((-1.0, 16.0 / 9.0), (1.0, -16.0 / 9.0))


def _re_generalized_expint(nu, s):
    """``Re E_ν(−s)``（广义指数积分，解析延拓 Real part）。

    使用 ``E_ν(z)=z^{ν−1}Γ(1−ν)−∑_{n≥0}(−z)^n/[n!(1−ν+n)]``
    在 ``z=−s`` 的实部，级数对 ``s>0`` 收敛。

    参数
    ----
    nu : float
        指数阶 ν（有限正且不得为正整数，否则 Γ(1−ν) 极点）。
    s : float
        正实数（有限正）。

    实现细节
    --------
    令 ``a=1−ν``：解析延拓支项为
    ``s^{ν−1} cos(π(ν−1)) Γ(a)``；级数从 ``1/a`` 开始递推
    ``coeff *= s/n`` 得正项 ``Σ s^n/(n!(a+n))``，返回 ``branch − total``。
    收敛判据：n>s+50 且增量 ≤1e-17·max(|total|,1)；超过 10000 项抛
    ``ArithmeticError``。异常：ν/s 非有限正或 ν 为正整数抛 ValueError。
    """
    nu = float(nu)
    s = float(s)
    if not np.isfinite(nu) or nu <= 0.0:
        raise ValueError("nu 必须是有限正数")
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError("s 必须是有限正数")
    a = 1.0 - nu
    if a == 0.0 or (a < 0.0 and a == math.floor(a)):
        raise ValueError("nu 不得为正整数")
    # E_ν(−s) = (−s)^{ν−1}Γ(1−ν) − Σ s^n/[n!(1−ν+n)]；Re[(−s)^{ν−1}]
    # = s^{ν−1} cos(π(ν−1))，乘 Γ(a) 后得解析延拓支项。a=1−ν。
    branch = s ** (nu - 1.0) * math.cos(math.pi * (nu - 1.0)) * float(_gamma_fn(a))
    # 级数项 s^n/(n!(a+n))：递推 coeff=s^n/n!，逐项累加到 total 后相减。
    total = 1.0 / a
    coeff = 1.0
    n = 0
    while True:
        n += 1
        coeff *= s / n
        term = coeff / (a + n)
        total += term
        if n > s + 50 and abs(term) <= 1e-17 * max(abs(total), 1.0):
            break
        if n > 10000:
            raise ArithmeticError("generalized exponential integral series 未收敛")
    return branch - total


def gluon_apv_renormalon_sum(alpha_s, nf=3.0):
    """``S_APV(α_s)`` 领先 renormalon 主值和（matching_formulas.md §5）。

    公式：
    ``S_APV = −(2π N_A/β₀) e^{−s} [Re E_{1+B_R}(−s) + D₁ Re E_{B_R}(−s)]``，
    其中 ``β₀ = 11 − 2nf/3``、``s = 2π/(β₀ α_s)``，
    常数 ``APV_N_A=1.224``、``APV_B_R=32/81``、``APV_D1=−3397/20736``。

    参数
    ----
    alpha_s : float
        真耦合（有限正，经 ``_validate_alpha`` 拒绝 bool）。
    nf : float, 默认 3.0
        仅支持 ``nf==3.0``（否则 ValueError；常数表只在 nf=3 给出）。

    返回
    ----
    float：re-Sh ``S_APV``（无量纲）；内部 ``_re_generalized_expint`` 可能出现
    级数不收敛的 ``ArithmeticError``。
    异常：nf≠3、alpha_s 非法抛 ValueError；级数超 10000 项抛 ArithmeticError。
    """
    if float(nf) != 3.0:
        raise ValueError("S_APV 常数仅在 nf=3 参考下给出")
    alpha_s = _validate_alpha(alpha_s)
    beta0 = 11.0 - 2.0 / 3.0 * nf
    s = 2.0 * pi / (beta0 * alpha_s)
    e1 = _re_generalized_expint(1.0 + APV_B_R, s)
    e2 = _re_generalized_expint(APV_B_R, s)
    return float(-(2.0 * pi * APV_N_A / beta0) * math.exp(-s)
                 * (e1 + APV_D1 * e2))


def singlet_rgr_evolution(alpha_s_mu, alpha_s_mu_i, nf=3.0):
    """T−S 单态 RGR 矩阵 ``A_U``、``J`` 与 ``exp(A_U J)``（nf=3）。

    参数
    ----
    alpha_s_mu, alpha_s_mu_i : float
        目标尺度 μ 与匹配尺度 μ_i 处真耦合（有限正；经 ``_validate_alpha``）。
    nf : float, 默认 3.0
        仅支持 ``nf==3.0``，否则 ValueError。

    公式与返回
    ----------
    ``β₀=9``；``J = (2/β₀) ln(α_s(μ_i)/α_s(μ))``；
    ``P̃₂`` 为固定 2×2 矩阵 ``RGR_P_TILDE2_NF3 =
    ((−1, 16/9), (1, −16/9))``；``A_U = 1.5 I − P̃₂``；用
    ``scipy.linalg.expm(A_U·J)``。返回 dict
    ``{'A_U': (2,2), 'J': float, 'expm': (2,2)}``。
    异常：nf≠3 或 alpha 非法抛 ValueError；scipy 导入失败抛 ImportError。
    """
    if float(nf) != 3.0:
        raise ValueError("P̃₂ 矩阵仅在 nf=3 参考下给出")
    alpha_s_mu = _validate_alpha(alpha_s_mu)
    alpha_s_mu_i = _validate_alpha(alpha_s_mu_i)
    beta0 = 11.0 - 2.0 / 3.0 * nf
    J = 2.0 / beta0 * math.log(alpha_s_mu_i / alpha_s_mu)
    P = np.array(RGR_P_TILDE2_NF3, dtype=float)
    A_U = 1.5 * np.eye(2) - P
    # exp(A_U J); eigendecomposition analytic for 2x2 via scipy-free series
    # A_U has eigenvalues 1/2 and 2? compute via expm from scipy.linalg
    from scipy.linalg import expm
    return {"A_U": A_U, "J": J, "expm": expm(A_U * J)}


def rgr_natural_scale(z_fm, c=1.0):
    """``μ_i = c · 2 e^{−γ_E}/|z|``（GeV；``z_fm`` 单位 fm）。

    参数
    ----
    z_fm : array_like | float
        坐标分离（fm），必须有限且不含 0（自然尺度在 z=0 发散）；
        ``HBARC_GEV_FM`` 把 fm 换成 GeV⁻¹，使 μ 单位为 GeV。
    c : float, 默认 1.0
        尺度系数（有限正）。

    返回
    ----
    与 z_fm 同形（标量→float）的 μ_i（GeV）。c=1 时
    ``ln(z²μ_i²/4)+2γ_E = 0``（L_z 在自然尺度为零）。
    异常：z 非有限或含 0、c 非有限正时抛 ValueError。
    """
    z_fm = _float_array(z_fm, "z_fm")
    c = float(c)
    if not np.isfinite(c) or c <= 0.0:
        raise ValueError("c 必须是有限正数")
    if np.any(z_fm == 0.0):
        raise ValueError("自然尺度在 z=0 处发散")
    return _out(c * 2.0 * math.exp(-gammaE) * HBARC_GEV_FM
                / np.abs(z_fm), z_fm)


__all__ = [
    "TR", "HBARC_GEV_FM", "momentum_scale_log",
    "gluon_momentum_kernel_gg", "gluon_momentum_kernel_gq",
    "gluon_coordinate_kernel_gg", "gluon_coordinate_kernel_gq",
    "gluon_ratio_kernel", "gluon_ratio_kernel_coordinate",
    "gluon_hybrid_kernel_addition", "gluon_direct_kernel_delta",
    "gluon_ope_moment_coefficients", "gluon_ratio_moment_shift",
    "gluon_ratio_moment_coefficients",
    "lo_splitting_function", "lo_splitting_delta", "lo_splitting_moment",
    "APV_N_A", "APV_B_R", "APV_D1", "APV_R_A0",
    "gluon_apv_renormalon_sum", "singlet_rgr_evolution",
    "rgr_natural_scale",
]
