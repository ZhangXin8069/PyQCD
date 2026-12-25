"""矩形 Wilson 圈与 SDR 软因子入口。

本模块在 PyQCD 物理链中的定位
----------------------------
这是 ``pyqcd.renorm`` 的**软因子 subtract / SDR（short-distance
renormalization）闭环层**：它不做流演化或 TMD 算符构造，而是接收已有
规范场与矩阵元，构造矩形 Wilson 圈 ``Z_E(r,b⊥;1/a)``、其平方根
``sqrt(Z_E)``、rapidity subtraction ``h/sqrt(Z_E)``，并给出 MS-bar 参考
矩阵元、短距离重整化因子 ``Z_O`` 与完整 SDR 链 ``h^{SDR}``。几何构造完全
复用 ``pyqcd.gauge.wilson_rectangle``，因此同样支持 NumPy / CuPy / torch
后端输入。

本模块把文档中记号 ``Z_E(r, b_perp; 1/a)`` 的矩形 Wilson 圈减除因子
显式公开出来，并补齐 SDR 闭环里的 ``Z_O(1/a, mu, Gamma)`` /
``h^{SDR}`` 入口。

物理公式与约定
--------------
1. 矩形 Wilson 圈软因子：``Z_E(r, b_perp; 1/a) = wilson_rectangle(
   gauge, r, b_perp, z_dir, b_dir, average=average)``，由 ``pyqcd.gauge``
   计算（r 为 z 向长度，b_perp 为横向宽度，默认 z_dir=2、b_dir=0、
   ``average=True`` 做空间平均）。``sqrt_Z_E`` 取其逐元素严格正实平方根。
2. Rapidity subtraction：``h_sub = h / sqrt(Z_E)``（输入 ``matrix_element``
   与 ``Z_E`` 可广播）。
3. 一圈 MS-bar 参考矩阵元（文档 Eq. ``MS_matrix``）：
   ``h_MS = 1 + α_s C_F/(2π) · [1/2 + (3/2)ln(μ²(b²+z²)e^{γ_E}/4)
   − 2(z/b) atan(z/b)]``。z、b 默认以 fm 传入（可用
   ``length_unit='gev^-1'`` 直接传 GeV⁻¹）；要求 b_perp>0（短距 TMD 公式），
   μ、Λ_QCD>0，nf 有限；α_s 由 :func:`_const.alpha_s` 一圈公式给出。
4. SDR 因子（Eq. ``SDR_factor``）：
   ``Z_O(1/a,μ,Γ) = h_ref / (sqrt(Z_E_ref) · h_MS_ref)``；
   完整链 ``h^{SDR} = (h_target/sqrt(Z_E_target)) /
   [(h_ref/sqrt(Z_E_ref))/h_MS_ref]``。分母为零会显式抛 ``ValueError``。
5. 所有数值输入要求有限；软因子必须严格正实数（允许带零虚部的复数
   dtype，内部取 real），并校验形状可广播。长度换算用历史
   ``fm_to_GeV=0.197``（与 ``_nnlo`` 的 CODATA ħc 不同）。

公开 API 一览
-------------
- ``Z_E(gauge, r, b_perp, z_dir=2, b_dir=0, *, average=True)``：
  矩形 Wilson 圈软因子。
- ``sqrt_Z_E(...)``：``sqrt(Z_E)``（严格正实校验）。
- ``rapidity_subtraction(matrix_element, gauge, r, b_perp, ...)``：
  ``h / sqrt(Z_E)``。
- ``msbar_tmd_reference_matrix_element(z, b_perp, mu=2.0, *,
  Lambda_QCD=0.23, nf=3.0, length_unit='fm')``：MS-bar 参考矩阵元。
- ``short_distance_renormalization_factor(reference_matrix_element,
  reference_soft_factor, msbar_reference)``：``Z_O``。
- ``sdr_renormalized_tmd(target_matrix_element, reference_matrix_element,
  target_soft_factor, reference_soft_factor, msbar_reference)``：``h^{SDR}``。
- 别名：``soft_factor_rectangle = Z_E``、
  ``soft_subtraction_factor = sqrt_Z_E``、``soft_subtraction =
  rapidity_subtraction``。

数据流 / 上下游依赖
-------------------
- 上游：``pyqcd.gauge.wilson_rectangle``、``pyqcd.tools._backend.get_backend``、
  ``_const``（CF/gammaE/pi/alpha_s）、``_ensembles.fm_to_GeV``、``numpy``。
- 下游：TMD 工作流/报告消费 SDR 闭环；``__init__`` re-export 全部公开名；
  契约/回归测试比对参考值。后端运算使用 ``backend.asarray/log/sqrt/atan/...``，
  兼容 torch/cupy/numpy 张量。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> Z = Z_E(gauge, r=2, b_perp=3)
>>> sub = rapidity_subtraction(h, gauge, r=2, b_perp=3)
>>> href = msbar_tmd_reference_matrix_element(
...     z_fm=0.1, b_perp=0.15, mu=2.0, length_unit='fm')
>>> ZO = short_distance_renormalization_factor(h_ref, Z_ref, href)
>>> h_sdr = sdr_renormalized_tmd(h_t, h_ref, Z_t, Z_ref, href)

注意事项 / 设计边界
-------------------
- ``reference_soft_factor`` / ``target_soft_factor`` 传的是**原始 Z_E**，
  ``short_distance_renormalization_factor`` 与 ``sdr_renormalized_tmd``
  内部会取平方根；不要在外部预先开方，否则重复开方。
- 本模块不验证 gauge 数组布局/幺正性；几何方向由 ``z_dir/b_dir`` 传
  ``wilson_rectangle``，本层只做参数透传。
- ``_ensure_broadcastable`` 只检查 NumPy 广播语义；若后端为 torch，
  实际运算可能要求更严格的同设备/形状规则，错误由后端抛出。
- ``msbar_tmd_reference_matrix_element`` 在一圈 α_s 中对 μ 的依赖与
  ``_zr.Z_MS``/``_nnlo`` 的 a_s 口径不同：此处直接用公式
  ``alpha_s(mu)*CF/(2π)``，不乘/除 4π 的额外因子；实现已按公式逐项写。
- 所有函数对空数组、有非有限值、非正软因子/分母给出 ``ValueError``，
  不静默返回 NaN。
"""
from __future__ import annotations

import numpy as np

from ..gauge import wilson_rectangle
from ..tools._backend import get_backend
from ._const import CF, gammaE, pi, alpha_s
from ._ensembles import fm_to_GeV


def _shape_tuple(value):
    """返回值的形状元组（优先 ``.shape``，标量/无 shape 回退 ``np.shape``）。

    结果统一为 Python int 元组，便于与 ``np.broadcast_shapes`` 及错误信息
    跨 numpy/cupy/torch 一致使用。
    """
    shape = getattr(value, "shape", None)
    if shape is None:
        shape = np.shape(value)
    return tuple(int(dim) for dim in shape)


def _ensure_broadcastable(label, *named_values):
    """校验一组 ``(名称, 值)`` 可按 NumPy 广播规则广播，否则抛带形状详情的错。

    ``label`` 用于错误信息前缀；每个 named_value 为 ``(name, value)``。
    只做形状兼容性检查，不触发实际张量广播或拷贝。
    """
    shapes = [_shape_tuple(value) for _name, value in named_values]
    try:
        np.broadcast_shapes(*shapes)
    except ValueError as exc:
        detail = ", ".join(
            f"{name}={shape}" for (name, _value), shape in zip(named_values, shapes))
        raise ValueError(f"{label} 输入形状不兼容，无法广播: {detail}") from exc


def _finite_array(name, value):
    """转换为当前后端数组，并要求非空、全部有限。

    异常：``ValueError``——无法转数组、任一元为空、无法判有限或含 NaN/inf。
    返回后端数组（不改变输入对象）；标量以 0 维数组形式表示。
    """
    backend = get_backend()
    try:
        array = backend.asarray(value)
    except Exception as exc:
        raise ValueError(f"{name} 必须是数值标量或数组，收到 {value!r}") from exc
    shape = _shape_tuple(array)
    if any(dim == 0 for dim in shape):
        raise ValueError(f"{name} 不能为空，收到形状 {shape}")
    try:
        finite = backend.isfinite(array)
    except Exception as exc:
        raise ValueError(f"{name} 必须是数值标量或数组，收到 {value!r}") from exc
    if not bool(backend.min(finite)):
        raise ValueError(f"{name} 必须全部为有限值，收到 {value!r}")
    return array


def _sqrt_soft_factor(name, value):
    """校验软因子为严格正实数并返回其逐元素平方根（后端张量）。

    处理规则
    --------
    1. ``_finite_array`` 转后端数组并检查有限非空；
    2. 若 dtype 为复数（numpy/cupy/torch 兼容探测），要求虚部严格全零
       （``abs(imag)==0``），再取 ``real``；有非零虚部即报错，不静默丢虚部；
    3. 要求所有元素严格 >0；
    4. 计算后端 ``sqrt``，并再次确认平方根有限且非零。

    异常：任一检查失败抛 ``ValueError``，消息含参数名。
    """
    backend = get_backend()
    array = _finite_array(name, value)
    dtype = getattr(array, "dtype", None)
    is_complex = False
    if dtype is not None:
        try:
            is_complex = np.issubdtype(np.dtype(dtype), np.complexfloating)
        except TypeError:
            is_complex = str(dtype).startswith("complex")
    if is_complex:
        imaginary = backend.imag(array)
        if not bool(backend.min(backend.abs(imaginary) == 0)):
            raise ValueError(
                f"{name} 必须是实数正因子，不能含非零虚部，收到 {value!r}")
        array = backend.real(array)
    if not bool(backend.min(array > 0)):
        raise ValueError(f"{name} 必须是严格正的实数，收到 {value!r}")
    try:
        root = backend.sqrt(array)
    except Exception as exc:
        raise ValueError(f"{name} 的平方根无法计算，收到 {value!r}") from exc
    try:
        finite = backend.isfinite(root)
    except Exception as exc:
        raise ValueError(f"{name} 的平方根必须有限，收到 {value!r}") from exc
    if not bool(backend.min(finite)):
        raise ValueError(f"{name} 的平方根必须有限，收到 {value!r}")
    if not bool(backend.min(backend.abs(root) > 0)):
        raise ValueError(f"{name} 的平方根不能为 0，收到 {value!r}")
    return root


def _nonzero_array(name, value):
    """转后端数组并要求有限非空且每个元素绝对值 >0（用于分母/参考值）。"""
    backend = get_backend()
    array = _finite_array(name, value)
    if not bool(backend.min(backend.abs(array) > 0)):
        raise ValueError(f"{name} 不能为 0，收到 {value!r}")
    return array


def Z_E(gauge, r, b_perp, z_dir=2, b_dir=0, *, average=True):
    """矩形 Wilson 圈软因子 ``Z_E(r, b_perp; 1/a)``。

    直接调用 ``pyqcd.gauge.wilson_rectangle(gauge, r, b_perp, z_dir, b_dir,
    average=average)`` 计算；参数透传，几何/幺正校验由该函数负责。
    ``gauge`` 为后端规范场，``r``/``b_perp`` 为矩形边长参数，``z_dir``/
    ``b_dir`` 指定平面方向，``average`` 控制是否空间平均。返回后端数组
    （与输入 gauge 后端一致）。本函数不额外校验软因子正值（由
    :func:`sqrt_Z_E` 或调用方做）。
    """
    return wilson_rectangle(
        gauge, r, b_perp, z_dir, b_dir, average=average,
    )


def sqrt_Z_E(gauge, r, b_perp, z_dir=2, b_dir=0, *, average=True):
    """返回文档中的 ``sqrt(Z_E)`` 减除因子。

    先经 :func:`Z_E` 得到矩形圈，再调用 ``_sqrt_soft_factor`` 校验其为
    严格正实数（复数需虚部全零）并取后端平方根；非正/非有限/含非零虚部
    抛 ``ValueError``。返回后端数组。

    参数含义与 :func:`Z_E` 完全一致（gauge 为后端规范场，r/b_perp 为
    矩形边长，z_dir/b_dir 为方向，average 控制空间平均）；异常通过
    ``_sqrt_soft_factor`` 统一检查空数组、非有限与平方根非零。
    """
    return _sqrt_soft_factor(
        "Z_E", Z_E(
            gauge, r, b_perp, z_dir=z_dir, b_dir=b_dir, average=average))


def rapidity_subtraction(matrix_element, gauge, r, b_perp, z_dir=2, b_dir=0,
                         *, average=True):
    """按文档公式做 rapidity subtraction：``h / sqrt(Z_E)``。

    参数
    ----
    matrix_element : array_like | 后端张量
        待减除矩阵元（有限、非空；不要求实数，但需与软因子可广播）。
    gauge, r, b_perp, z_dir, b_dir, average :
        透传给 :func:`sqrt_Z_E` 构造并开方矩形圈软因子。

    返回
    ----
    ``backend.asarray(matrix_element) / backend.asarray(sqrt_Z_E(...))``，
    形状按 NumPy 广播；不修改输入。

    异常
    ----
    ValueError: matrix_element 非有限/空/形状不可与 sqrt(Z_E) 广播；
        软因子非正或非有限。
    """
    backend = get_backend()
    matrix_element = _finite_array("matrix_element", matrix_element)
    soft = sqrt_Z_E(gauge, r, b_perp, z_dir=z_dir, b_dir=b_dir, average=average)
    _ensure_broadcastable(
        "rapidity_subtraction",
        ("matrix_element", matrix_element),
        ("sqrt_Z_E", soft),
    )
    return backend.asarray(matrix_element) / backend.asarray(soft)


def msbar_tmd_reference_matrix_element(z, b_perp, mu=2.0, *,
                                       Lambda_QCD=0.23, nf=3.0,
                                       length_unit="fm"):
    """短距离 SDR 参考矩阵元的 1 圈 MSbar 公式。

    文档 Eq. ``MS_matrix``:

    ``h_MS = 1 + alpha_s C_F/(2 pi) * [1/2
             + 3/2 log(mu^2 (b^2+z^2) exp(gammaE)/4)
             - 2 z/b atan(z/b)]``。

    ``z`` 与 ``b_perp`` 默认用 fm 传入，内部换算到 GeV^-1；也可传
    ``length_unit='gev^-1'`` 使用已换算长度。该短距离 TMD 公式要求
    ``b_perp > 0``。

    参数
    ----
    z, b_perp : array_like | float
        坐标空间分离（默认 fm；``length_unit='gev^-1'`` 时直接按 GeV⁻¹）；
        必须以 fm 或 GeV⁻¹ 一致单位传入，允许广播；``b_perp`` 必须全 >0
        （atan/log 几何定义）。z 可为 0（z/b=0, atan(0)=0），但 z 可为负
        （atan 奇函数、log 用平方自动偶）。
    mu : float, 默认 2.0
        重整化标度（GeV，有限正）。
    Lambda_QCD : float, 默认 0.23
        α_s 一圈公式 Λ_QCD（GeV/同单位，有限正）。
    nf : float, 默认 3.0
        活跃味数（有限；传给 ``_const.alpha_s``，须使 b0>0）。
    length_unit : {'fm','fermi','gev^-1','gev-1','gevinv','gev_inv'}
        长度单位（大小写与空格不敏感）；非法值抛 ``ValueError``。

    返回
    ----
    与广播形状一致的后端数组（float），为一圈修正后的 ``h_MS``。
    计算中 ``log_arg = (mu²e^{γ_E}/4)·(b²+z²)`` 必须全 >0（b²+z²>0 时
    成立；若两者同时为 0 则报错）。

    异常
    ----
    ValueError: z/b_perp 非有限/空/形状不兼容；b_perp 含 ≤0；μ/Λ_QCD≤0
        或非有限；nf 非有限；length_unit 非法；log 参数非正；
        α_s 定义域错误（由 ``alpha_s`` 抛）。
    RuntimeError: 后端缺少 ``arctan``/``atan``（以及 torch 回退均不可用）。

    Notes
    ----
    - 若输入已是后端张量，``_finite_array`` 保持后端；但 ``radius2``
      等运算混用 NumPy 标量与后端数组，按各后端广播规则工作。
    - ``atan`` 获取顺序：``backend.arctan`` → ``backend.atan`` →
      ``backend.torch.atan``。
    - α_s 在此处为真耦合 ``alpha_s(mu, Lambda_QCD, nf)``，整体系数
      ``alpha_s·C_F/(2π)``（非 a_s=α_s/4π 直接乘 C_F/π）。
    """
    backend = get_backend()
    mu = float(mu)
    Lambda_QCD = float(Lambda_QCD)
    nf = float(nf)
    if not (np.isfinite(mu) and mu > 0.0):
        raise ValueError("mu 必须是有限正数")
    if not (np.isfinite(Lambda_QCD) and Lambda_QCD > 0.0):
        raise ValueError("Lambda_QCD 必须是有限正数")
    if not np.isfinite(nf):
        raise ValueError("nf 必须是有限数")

    unit = str(length_unit).lower().replace(" ", "")
    if unit in ("fm", "fermi"):
        length_scale = 1.0 / fm_to_GeV
    elif unit in ("gev^-1", "gev-1", "gevinv", "gev_inv"):
        length_scale = 1.0
    else:
        raise ValueError("length_unit 必须是 'fm' 或 'gev^-1'")

    _ensure_broadcastable(
        "msbar_tmd_reference_matrix_element",
        ("z", z),
        ("b_perp", b_perp),
    )
    z_arr = _finite_array("z", z) * length_scale
    b_arr = _finite_array("b_perp", b_perp) * length_scale
    if not bool(backend.min(b_arr > 0)):
        raise ValueError("b_perp 必须全部为正数")

    atan = getattr(backend, "arctan", None)
    if atan is None:
        atan = getattr(backend, "atan", None)
    if atan is None and hasattr(backend, "torch"):
        atan = backend.torch.atan
    if atan is None:
        raise RuntimeError("当前后端缺少 arctan/atan")

    radius2 = b_arr * b_arr + z_arr * z_arr
    log_arg = backend.asarray(mu * mu * np.exp(gammaE) / 4.0) * radius2
    if not bool(backend.min(log_arg > 0)):
        raise ValueError("MSbar 对数参数必须全部为正")
    bracket = (
        0.5
        + 1.5 * backend.log(log_arg)
        - 2.0 * (z_arr / b_arr) * atan(z_arr / b_arr)
    )
    prefactor = alpha_s(mu, Lambda_QCD, nf) * CF / (2.0 * pi)
    return 1.0 + prefactor * bracket


def short_distance_renormalization_factor(reference_matrix_element,
                                          reference_soft_factor,
                                          msbar_reference):
    """文档 Eq. ``SDR_factor`` 的显式入口。

    直接返回

    ``Z_O(1/a, mu, Gamma) = h_ref / (sqrt(Z_E_ref) * h_MSbar_ref)``

    其中 ``reference_matrix_element`` 对应参考点矩阵元，
    ``reference_soft_factor`` 对应参考点 ``Z_E``，``msbar_reference``
    对应 ``\\tilde h^{MSbar}(z_0, b_{\\perp,0}, \\mu)``。

    参数/返回
    ---------
    三者可为标量/后端数组，必须可相互广播；``reference_soft_factor`` 传
    未开方原始 Z_E（函数内部调用 ``_sqrt_soft_factor`` 校验正值并开方）；
    ``msbar_reference`` 必须有限且逐元素非零（``_nonzero_array``）。
    返回后端数组 ``h_ref / (sqrt(Z_E_ref) · h_MS_ref)``。

    异常
    ----
    ValueError: 形状不可广播；任一输入非有限/空；Z_E 非正或含非零虚部；
        h_MS_ref 含 0。
    """
    backend = get_backend()
    _ensure_broadcastable(
        "short_distance_renormalization_factor",
        ("reference_matrix_element", reference_matrix_element),
        ("reference_soft_factor", reference_soft_factor),
        ("msbar_reference", msbar_reference),
    )
    reference_matrix_element = _finite_array(
        "reference_matrix_element", reference_matrix_element)
    reference_soft_root = _sqrt_soft_factor(
        "reference_soft_factor", reference_soft_factor)
    msbar_reference = _nonzero_array("msbar_reference", msbar_reference)
    return backend.asarray(reference_matrix_element) / backend.asarray(
        reference_soft_root) / backend.asarray(msbar_reference)


def sdr_renormalized_tmd(target_matrix_element, reference_matrix_element,
                         target_soft_factor, reference_soft_factor,
                         msbar_reference):
    """文档 Eq. ``full_renorm_chain`` 的显式入口。

    直接实现

    ``h^{SDR} = (h_target / sqrt(Z_E_target)) /``
    ``          (h_ref / sqrt(Z_E_ref)) / h_MSbar_ref``

    其中 ``target_soft_factor`` 与 ``reference_soft_factor`` 都应传入原始
    ``Z_E``，函数内部会自动取平方根。

    参数
    ----
    target_matrix_element, reference_matrix_element : array_like | 后端张量
        目标点与参考点裸矩阵元（有限，可广播）。
    target_soft_factor, reference_soft_factor : array_like | 后端张量
        对应原始 Z_E（严格正实数；函数内部取 sqrt）。
    msbar_reference : array_like | 后端张量
        参考点 MS-bar 参考矩阵元（有限且非零）。

    返回
    ----
    后端数组 ``h^{SDR}``。内部先计算
    ``target_subtracted = h_target/sqrt(Z_E_target)`` 与
    ``reference_factor = (h_ref/sqrt(Z_E_ref))/h_MS_ref``，再检查
    ``reference_factor`` 逐元素非零并返回比值。

    异常
    ----
    ValueError: 五者形状不可广播；任何输入非有限/空；软因子非严格正或
        含非零虚部；``msbar_reference`` 含 0；或最终 ``reference_factor``
        含 0（防止除零/NaN）。注意检查针对 ``reference_factor`` 而非
        ``reference_matrix_element`` 本身，可捕获“参考减除后恰好为零”的
        情形。
    """
    backend = get_backend()
    _ensure_broadcastable(
        "sdr_renormalized_tmd",
        ("target_matrix_element", target_matrix_element),
        ("reference_matrix_element", reference_matrix_element),
        ("target_soft_factor", target_soft_factor),
        ("reference_soft_factor", reference_soft_factor),
        ("msbar_reference", msbar_reference),
    )
    target_matrix_element = _finite_array("target_matrix_element",
                                          target_matrix_element)
    reference_matrix_element = _finite_array("reference_matrix_element",
                                             reference_matrix_element)
    target_soft_root = _sqrt_soft_factor("target_soft_factor",
                                         target_soft_factor)
    reference_soft_root = _sqrt_soft_factor("reference_soft_factor",
                                            reference_soft_factor)
    msbar_reference = _nonzero_array("msbar_reference", msbar_reference)

    target_subtracted = backend.asarray(target_matrix_element) / backend.asarray(
        target_soft_root)
    reference_subtracted = backend.asarray(reference_matrix_element) / \
        backend.asarray(reference_soft_root)
    reference_factor = reference_subtracted / backend.asarray(msbar_reference)
    if not bool(backend.min(backend.abs(reference_factor) > 0)):
        raise ValueError(
            "reference_matrix_element / sqrt(reference_soft_factor) / "
            "msbar_reference 不能为 0")
    return target_subtracted / reference_factor


soft_factor_rectangle = Z_E
soft_subtraction_factor = sqrt_Z_E
soft_subtraction = rapidity_subtraction


__all__ = [
    "Z_E",
    "sqrt_Z_E",
    "rapidity_subtraction",
    "msbar_tmd_reference_matrix_element",
    "short_distance_renormalization_factor",
    "sdr_renormalized_tmd",
    "soft_factor_rectangle",
    "soft_subtraction_factor",
    "soft_subtraction",
]
