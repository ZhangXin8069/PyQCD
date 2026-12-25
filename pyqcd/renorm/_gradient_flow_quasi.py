"""
一圈梯度流 OPE -> MS-bar 准算符转换。

本模块在 PyQCD 物理链中的定位
----------------------------
本模块对应 ``refer/donghx/Gradient_Flow_GluonPDF/gluon_flow_to_quasi.py``。
它只做有限流 bare OPE 的端点小流时间转换，不做 LaMET/PDF 匹配、软因子、
快度演化或连续极限外推。它是 ``_tmd.full_channel_tmd_ope_time`` 产出的
schema-v2 数组与后续匹配/报告之间的**端点转换诊断层**，支持显式 legacy
路径以复现历史产物，但默认 fail-closed（z=0 填 NaN）。

物理公式与约定
--------------
对非零分离 ``z>0``，Wilson 线方向平行/垂直的端点系数采用

    c_parallel = 1,
    c_perp = 1 + alpha_s C_A/(4 pi)
              log(2 mu^2 t exp(gamma_E)),
    delta_m = -alpha_s C_A/(4 pi) sqrt(2 pi/t),

并按通道乘上

    Z_U(z) = exp(-delta_m |z|) / c_perp^2,
    Z_H(z) = exp(-delta_m |z|) / (c_parallel c_perp).

``z=0`` 时 Wilson 线退化，不能沿用非局域端点公式。局域 spin-2 转换来自
``skills/donghx/Markdown/gradient_flow.md:1688-1694``：

    C_loc = 1 + alpha_s C_A/(4 pi)
            [11/3 (log(2 mu^2 t) + gamma_E) + 7/3],
    R_loc,MS = (2 - C_loc) R_loc,flow.

默认对 ``z=0`` 输出 NaN；legacy 端点因子和局域 spin-2 转换都必须显式选择。
输入和输出轴均为
``(field_projection, channel, z_orientation, component, z, t)``。

单位约定：``tau = t/a²`` 无量纲，``a_fm``、``mu_gev`` 分别以 fm 与 GeV 输入；
内部用 ``GEV_FM = 5.067730716`` GeV·fm（≈1/0.19732698）换算
``t_gev = tau * (a_fm * GEV_FM)²``（GeV⁻²），``z_gev = index_z · a_fm · GEV_FM``
（GeV⁻¹）。耦合 ``alpha_s`` 为**真耦合**（非 A_s），核内显式写
``alpha_s*CA/(4π)``；``endpoint_order=2`` 改调 ``_nnlo.gluon_endpoint_factor``
（U/H 段），并复用 ``_nnlo.flow_log`` 的 CODATA ħc。通道定义：
channel 0 为 unpolarized 组合 ``Mtiti − Mijij``，channel 1 为 helicity；
component 0 为组合项，1/2 分别为 ``Mtiti`` 与 ``Mijij``。组合在乘完因子后
由分量 1±2 重建（``helicity_physical`` 取差 = T−S，legacy 取和 = T+S）。
``kappa_F`` 可选绝对场归一化标度，平方后作用于 bilocal；只有当完整验证
证据齐备（全 True 窗口、物理 helicity、非 legacy z=0、非空 provenance）时
才允许 ``physical_acceptance=True``，否则抛错。

公开 API 一览
-------------
- ``coefficients(tau, a_fm, mu_gev, alpha_s, ca=CA)``：
  返回 ``(c_parallel, c_perp, delta_m_GeV, t_GeV⁻²)``。
- ``local_spin2_coefficients(...)``：返回 ``(C_loc, 2−C_loc, t_GeV⁻²)``。
- ``match_one(arr, tau, a_fm, mu_gev, alpha_s, ca=CA, ...)``：
  对 schema-v2 OPE 施加端点转换并返回 ``(matched, metadata)``。
- ``FLOW_TO_QUASI_SCHEMA/FLOW_TO_QUASI_STATUS/Z0_POLICIES/HELICITY_MODES/GEV_FM/CA/EULER_GAMMA``：
  协议与常数。
- 兼容别名：``gradient_flow_to_quasi_coefficients = coefficients``，
  ``match_gradient_flow_ope_to_quasi = match_one``。

数据流 / 上下游依赖
-------------------
- 上游：``numpy``、``math``；``endpoint_order=2`` 延迟导入 ``_const.Nf`` 与
  ``_nnlo.flow_log/gluon_endpoint_factor``。
- 下游：TMD 工作流/测试在构造 OPE 后调用 ``match_one``；``__init__``
  re-export 公开入口与别名。输入数组由 ``_tmd.full_channel_tmd_ope_time``
  组织为六轴复数张量。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> matched, meta = match_one(
...     ope_schema_v2, tau=1.0, a_fm=0.105, mu_gev=2.0, alpha_s=0.296,
...     z0_policy='spin2_local', window_mask=mask,
...     kappa_F=1.0, absolute_normalization_validated=True,
...     normalization_provenance='docs/...', physical_acceptance=True)

注意事项 / 设计边界
-------------------
- ``z0_policy``：``nan``（默认，z=0 输出 NaN）、``reject``（直接拒绝输入）、
  ``spin2_local``（局域自旋 2 转换，仅用于 unpolarized 组合）、
  ``legacy_endpoint``（显式复现旧非局域端点）。``legacy_z0=True`` 仅为
  ``legacy_endpoint`` 的显式布尔别名，传其他显式 policy 会冲突报错。
- ``helicity_mode``：``helicity_physical``（T−S）或
  ``legacy_plus_combined``（T+S，仅诊断）；``legacy_plus_combined=True``
  为旧别名，与显式模式冲突时报错。
- ``endpoint_order``：只接受 1 或 2（拒绝 bool）。order=1 为历史“重求和”
  ``1/c²`` 和 ``1/(c∥c⊥)`` 且与默认路径逐位冻结；order=2 为严格二圈级数逆
  ``1−c₁a_s+(c₁²−c₂)a_s²``。两者差 O(a_s²)，不可混用于同一张表。
- ``window_mask`` 形状须为 ``(z,)`` 或完整六轴；False 位置最终置 NaN。
  窗口 ``all_valid`` 为 ``mask is not None and np.all(mask)``。
- 输入必须 6 维、复数可转 complex128、有限；channel 轴必须为 2、component
  轴至少 3；各轴长度 >0。``legacy_endpoint`` 分支不会自动修改数据，只在
  metadata 标注（调用方需理解该路径使用非局域端点外推 z=0 的风险）。
- ``normalization_provenance`` 只有 ``physical_acceptance=True`` 时才要求
  非空字符串；默认 None 允许非物理诊断调用。
- 输出 metadata 键较多且为下游报告契约；修改默认路径会破坏冻结基线测试。
"""
from __future__ import annotations

import math

import numpy as np


GEV_FM = 5.067730716
CA = 3.0
EULER_GAMMA = 0.5772156649015329
FLOW_TO_QUASI_SCHEMA = "gradient_flow_gluon_flow_to_quasi_v2"
FLOW_TO_QUASI_STATUS = "flow_to_MSbar_quasi_scheme_conversion_diagnostic"

Z0_POLICIES = ("nan", "reject", "spin2_local", "legacy_endpoint")
HELICITY_MODES = ("helicity_physical", "legacy_plus_combined")

_Z0_POLICY_ALIASES = {
    "nan": "nan",
    "reject": "reject",
    "spin2_local": "spin2_local",
    "legacy": "legacy_endpoint",
    "legacy_endpoint": "legacy_endpoint",
}
_HELICITY_MODE_ALIASES = {
    "helicity_physical": "helicity_physical",
    "physical": "helicity_physical",
    "physical_T_minus_S": "helicity_physical",
    "legacy_plus_combined": "legacy_plus_combined",
    "legacy_T_plus_S": "legacy_plus_combined",
}


def _finite_real(name, value):
    """把输入校验为有限实数并返回 Python float。

    拒绝 bool/np.bool_（防止 True 被当作 1 混入动量/耦合），只接受
    int/float/numpy 实数标量；非有限值（NaN/inf）抛 ``ValueError``。
    本函数只负责数值域检查，不检查正负（由调用方按物理含义另行约束）。
    """
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise ValueError(f"{name} 必须是有限实数")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} 必须是有限实数")
    return value


def coefficients(tau, a_fm, mu_gev, alpha_s, ca=CA):
    """返回 ``(c_parallel, c_perp, delta_m_GeV, t_GeV_minus2)``。

    实现一圈非局域 Wilson 线端点系数：
    ``c_parallel = 1``；
    ``c_perp = 1 + α_s C_A/(4π) · ln(2 μ² t e^{γ_E})``；
    ``delta_m = −α_s C_A/(4π) · sqrt(2π/t)``（GeV）。

    参数
    ----
    tau : float
        无量纲流时间 ``t/a²``，必须有限正数。
    a_fm : float
        格距（fm），必须有限正数；与 ``GEV_FM`` 相乘换算 t（GeV⁻²）。
    mu_gev : float
        重整化标度 μ（GeV），必须有限正数。
    alpha_s : float
        真耦合 ``α_s``（非 A_s），必须有限且非负。
    ca : float, 可选
        伴随 Casimir ``C_A``，默认 3.0，必须有限实标量。

    返回
    ----
    tuple ``(c_parallel, c_perp, delta_m, t_gev)``：前两项无量纲，
    ``delta_m`` 单位 GeV（因 ``sqrt(1/t)``），``t_gev = tau(a_fm·GEV_FM)²``
    单位 GeV⁻²。

    异常
    ----
    ValueError: 任一输入为非有限实数/布尔，或 tau/a_fm/mu≤0，或 alpha_s<0。
    """
    tau = _finite_real("tau", tau)
    a_fm = _finite_real("a_fm", a_fm)
    mu_gev = _finite_real("mu_gev", mu_gev)
    alpha_s = _finite_real("alpha_s", alpha_s)
    ca = _finite_real("ca", ca)
    if tau <= 0.0 or a_fm <= 0.0 or mu_gev <= 0.0:
        raise ValueError("tau、a_fm、mu_gev 必须为正")
    if alpha_s < 0.0:
        raise ValueError("alpha_s 必须非负")
    t_gev = tau * (a_fm * GEV_FM) ** 2
    c_parallel = 1.0
    c_perp = 1.0 + alpha_s * ca / (4.0 * math.pi) * math.log(
        2.0 * mu_gev ** 2 * t_gev * math.exp(EULER_GAMMA)
    )
    delta_m = -alpha_s * ca / (4.0 * math.pi) * math.sqrt(
        2.0 * math.pi / t_gev
    )
    return c_parallel, c_perp, delta_m, t_gev


def local_spin2_coefficients(tau, a_fm, mu_gev, alpha_s, ca=CA):
    """返回局域 ``z=0`` 的 ``(C_loc, 2-C_loc, t_GeV_minus2)``。

    公式只来自 donghx 的局域 spin-2 conversion。它在当前接口中只应用于
    unpolarized 的物理组合 ``Mtiti-Mijij``；其它局部分量保持不可判定。

    公式
    ----
    ``C_loc = 1 + α_s C_A/(4π) · [(11/3)(ln(2μ²t)+γ_E) + 7/3]``；
    ``R_loc,MS = (2 − C_loc) R_loc,flow``，因此返回第二项 ``2−C_loc``。

    参数/返回值同 :func:`coefficients`：``tau`` 无量纲、``a_fm`` 以 fm、
    ``mu_gev`` 以 GeV；内部复用 ``coefficients`` 求 ``t_gev``（GeV⁻²）。
    返回 ``(C_loc, 2.0−C_loc, t_gev)``。本函数再次对 alpha_s/ca/mu_gev
    做有限性校验（与 coefficients 一致）。
    """
    _, _, _, t_gev = coefficients(
        tau, a_fm, mu_gev, alpha_s, ca
    )
    alpha_s = _finite_real("alpha_s", alpha_s)
    ca = _finite_real("ca", ca)
    mu_gev = _finite_real("mu_gev", mu_gev)
    log_term = math.log(
        2.0 * mu_gev ** 2 * t_gev
    ) + EULER_GAMMA
    c_loc = 1.0 + alpha_s * ca / (4.0 * math.pi) * (
        11.0 / 3.0 * log_term + 7.0 / 3.0
    )
    return c_loc, 2.0 - c_loc, t_gev


def _normalize_choice(name, value, aliases):
    """把策略/模式字符串按别名表规范化为标准名；非法值报错并列出可选值。

    ``value`` 必须是 ``str``，经 ``aliases[value]`` 映射；未命中时抛出
    ``ValueError``，错误信息包含去重后的合法标准名（保持插入顺序）。
    """
    if not isinstance(value, str):
        raise ValueError(f"{name} 必须是字符串")
    try:
        return aliases[value]
    except KeyError as exc:
        valid = tuple(dict.fromkeys(aliases.values()))
        raise ValueError(f"{name} 必须来自 {valid!r}") from exc


def _broadcast_window_mask(window_mask, shape):
    """把窗口掩码规范为可广播到完整六轴 OPE 形状的布尔数组。

    支持两种输入形状：
    - ``(nz,)``：仅按 z 轴给窗，扩展成 ``(1,1,1,1,nz,1)`` 以便广播；
    - 与 OPE ``shape`` 完全相同的六轴 mask。
    其它形状或非布尔 dtype 抛 ``ValueError``。校验后 dtype 必须恰为
    ``np.dtype(bool)``（整数/浮点掩码不被静默转换）。
    """
    mask = np.asarray(window_mask)
    if mask.shape == (shape[4],):
        mask = mask.reshape((1, 1, 1, 1, shape[4], 1))
    elif mask.shape != shape:
        raise ValueError(
            "window_mask 必须具有形状 (z,) 或完整 OPE 六轴形状，"
            f"收到 {mask.shape!r}"
        )
    if mask.dtype != np.dtype(bool):
        raise ValueError("window_mask 必须是布尔数组")
    return mask


def match_one(arr, tau, a_fm, mu_gev, alpha_s, ca=CA, *,
              z0_policy="nan", helicity_mode="helicity_physical",
              window_mask=None, kappa_F=None,
              absolute_normalization_validated=False,
              normalization_provenance=None,
              physical_acceptance=False,
              legacy_z0=False, legacy_plus_combined=False,
              endpoint_order=1):
    """对一个 schema-v2 OPE 数组施加显式 policy 的端点转换。

    Args:
        z0_policy: ``"nan"``（默认）对 z=0 输出 NaN；``"reject"`` 拒绝
            含 z=0 的输入；``"spin2_local"`` 对 unpolarized 的物理局域
            组合使用 spin-2 转换；``"legacy_endpoint"`` 仅用于显式复现旧
            的非局域端点因子。
        helicity_mode: ``"helicity_physical"`` 生成 ``Mtiti-Mijij``；
            ``"legacy_plus_combined"`` 显式生成旧的 ``Mtiti+Mijij``。
        window_mask: 可选布尔 ``(z,)`` 或完整六轴 mask；False 位置输出 NaN。
        kappa_F: 可选有限正数。提供后按 ``kappa_F**2`` 作用于 bilocal。
        absolute_normalization_validated: 独立验证 kappa_F 后才可设为 True。
        normalization_provenance: 绝对归一化验证来源的非空说明。
        physical_acceptance: 仅当已验证 kappa_F、全 True 窗口、physical
            helicity 且未使用 legacy z=0 时为 True；不满足时抛错。
        legacy_z0: ``z0_policy="legacy_endpoint"`` 的显式布尔别名。
        legacy_plus_combined: ``helicity_mode="legacy_plus_combined"`` 的
            显式布尔别名。
        endpoint_order: 非局域端点因子的展开阶数。

            - ``1``（默认，向后兼容）：用 ``1/c_perp²``、``1/(c∥c⊥)``、
              ``1/c∥²`` 的**重求和**形式，与历史产物逐位一致。
            - ``2``：改用 ``_nnlo.gluon_endpoint_factor`` 的严格级数逆
              ``1 − c₁a_s + (c₁²−c₂)a_s²``（``U/H/P`` 三段），含两圈系数。
              与 ``order=1`` 的严格级数只差 ``O(a_s²)``；与默认的重求和
              形式亦差 ``O(a_s²)``，故两者不能混用于同一张表。

    Returns:
        ``(matched, metadata)``。metadata 将 scheme conversion、window
        validity 和 physical acceptance 分开报告。``matched`` 为与输入同形
        ``(projection,channel,orientation,component,z,t)`` 的 complex128 数组：
        - 所有非局域 z 乘 ``exp(−delta_m·|z|)`` 与通道端点因子
          （channel 0 unpolarized / channel 1 helicity）；
        - ``kappa_F`` 给出时全体再乘 ``kappa_F²``（局域 spin2 分支单独乘，
          因为局部点来自原始 array 而不是已乘因子的 out）；
        - component 0 由 component 1±2 重算；helicity_physical 用差，
          legacy_plus_combined 用和；
        - ``window_mask`` 的 False 位置最终置 NaN。

    Raises:
        ValueError: 策略/模式非法或布尔标志类型错误；``physical_acceptance``
            所需条件未满足（缺 kappa_F / 缺 window_mask / mask 非全 True /
            仍用 legacy T+S 或 legacy z=0 / 未标记绝对归一化已验证 /
            provenance 为空 / z0_policy 不是 spin2_local）；输入不是 6 轴、
            channel≠2、component<3、空轴、含非有限值；kappa_F 非正；
            ``endpoint_order`` 非 1/2 或为 bool。

    Notes:
        - 校验顺序：策略归一化 → 标志冲突检查 → 数组形状/有限性 → kappa_F/
          mask → physical_acceptance 的强门控 → 才能进入数值转换。
        - ``legacy_z0=True`` 与显式非 ``nan`` 的 ``z0_policy`` 冲突；若同时
          传 ``legacy_z0=True`` 且默认 ``nan``，会被改成 ``legacy_endpoint``。
        - ``spin2_local`` 只改 projection_index（优先 1，即若有两个投影，
          假定第 2 个是 traceless 连接场投影；只有一个投影时用 0），其余
          投影的 z=0 保持 NaN。
        - ``physical_acceptance`` 只是声明/门控，不会自动执行物理近似；
          默认诊断值 ``"physical_acceptance": False``，报告不得据此宣称
          已完成完整 LaMET 匹配。
        - metadata 中 ``scheme_conversion`` 按 endpoint_order 与是否给
          kappa_F 分四种字符串；``two_loop`` 仅为端点两圈，匹配核缺口仍在。
        - 所有 dtype 均转为 ``np.complex128`` 再运算；输出也保持 complex128。
    """
    z0_policy = _normalize_choice(
        "z0_policy", z0_policy, _Z0_POLICY_ALIASES
    )
    helicity_mode = _normalize_choice(
        "helicity_mode", helicity_mode, _HELICITY_MODE_ALIASES
    )
    if not isinstance(legacy_z0, (bool, np.bool_)):
        raise ValueError("legacy_z0 必须是布尔值")
    if not isinstance(legacy_plus_combined, (bool, np.bool_)):
        raise ValueError("legacy_plus_combined 必须是布尔值")
    legacy_z0 = bool(legacy_z0)
    legacy_plus_combined = bool(legacy_plus_combined)
    if legacy_z0:
        if z0_policy not in ("nan", "legacy_endpoint"):
            raise ValueError("legacy_z0 与显式 z0_policy 冲突")
        z0_policy = "legacy_endpoint"
    if legacy_plus_combined:
        if helicity_mode not in (
                "helicity_physical", "legacy_plus_combined"):
            raise ValueError(
                "legacy_plus_combined 与显式 helicity_mode 冲突")
        helicity_mode = "legacy_plus_combined"
    if not isinstance(physical_acceptance, (bool, np.bool_)):
        raise ValueError("physical_acceptance 必须是布尔值")
    if not isinstance(
            absolute_normalization_validated, (bool, np.bool_)):
        raise ValueError("absolute_normalization_validated 必须是布尔值")
    physical_acceptance = bool(physical_acceptance)
    absolute_normalization_validated = bool(
        absolute_normalization_validated)

    array = np.asarray(arr, dtype=np.complex128)
    if array.ndim != 6:
        raise ValueError(
            "OPE 必须具有 (projection,channel,orientation,component,z,t) 六轴"
        )
    if array.shape[1] != 2 or array.shape[3] < 3:
        raise ValueError(
            "OPE 必须包含两个 channel 及 combined/Mtiti/Mijij 三个组件"
        )
    if any(int(length) <= 0 for length in array.shape):
        raise ValueError("OPE 各轴长度必须为正")
    if not np.isfinite(array).all():
        raise ValueError("OPE 必须只含有限复数")
    if z0_policy == "reject":
        raise ValueError("z0_policy='reject' 拒绝含 z=0 的 OPE 输入")
    if kappa_F is not None:
        kappa_F = _finite_real("kappa_F", kappa_F)
        if kappa_F <= 0.0:
            raise ValueError("kappa_F 必须为正")
    mask = (
        None if window_mask is None
        else _broadcast_window_mask(window_mask, array.shape)
    )
    window_valid = bool(mask is not None and np.all(mask))
    if physical_acceptance:
        if kappa_F is None:
            raise ValueError(
                "physical_acceptance=True 要求显式 kappa_F")
        if mask is None:
            raise ValueError(
                "physical_acceptance=True 要求显式 window_mask")
        if not window_valid:
            raise ValueError(
                "physical_acceptance=True 要求 window mask 全部为 True")
        if helicity_mode != "helicity_physical":
            raise ValueError(
                "legacy_plus_combined 不能声明 physical_acceptance")
        if z0_policy == "legacy_endpoint":
            raise ValueError(
                "legacy z=0 endpoint factor 不能声明 physical_acceptance")
        if not absolute_normalization_validated:
            raise ValueError(
                "physical_acceptance=True 要求独立验证 "
                "absolute_normalization_validated=True")
        if (not isinstance(normalization_provenance, str)
                or not normalization_provenance.strip()):
            raise ValueError(
                "physical_acceptance=True 要求非空 normalization_provenance")
        if z0_policy != "spin2_local":
            raise ValueError(
                "physical_acceptance=True 要求 z=0 使用 spin2_local；"
                "默认 nan policy 会留下非有限局域点")

    c_parallel, c_perp, delta_m, t_gev = coefficients(
        tau, a_fm, mu_gev, alpha_s, ca
    )
    c_loc, local_factor, _ = local_spin2_coefficients(
        tau, a_fm, mu_gev, alpha_s, ca
    )
    z_gev = (
        np.arange(array.shape[4], dtype=float) * float(a_fm) * GEV_FM
    )
    line = np.exp(-delta_m * z_gev)[None, None, None, None, :, None]
    if isinstance(endpoint_order, (bool, np.bool_)):
        raise ValueError("endpoint_order 必须是整数 1 或 2，不得为布尔值")
    endpoint_order = int(endpoint_order)
    if endpoint_order not in (1, 2):
        raise ValueError("endpoint_order 必须是 1 或 2")
    if endpoint_order == 1:
        factor_unpolarized = 1.0 / (c_perp * c_perp)
        factor_helicity = 1.0 / (c_parallel * c_perp)
        endpoint_form = "resummed_one_loop"
    else:
        # 严格二圈逆：1 - c1 a_s + (c1^2 - c2) a_s^2，段映射
        # U -> 垂直-垂直对（unpolarized 的两个 c_perp），
        # H -> 混合对（c_parallel * c_perp），P -> 平行对。
        from ._const import Nf
        from ._nnlo import flow_log, gluon_endpoint_factor

        L_f = flow_log(tau, a_fm, mu_gev)
        factor_unpolarized = gluon_endpoint_factor(
            "U", alpha_s, L_f, nf=Nf, order=2)
        factor_helicity = gluon_endpoint_factor(
            "H", alpha_s, L_f, nf=Nf, order=2)
        # 平行方向 c_parallel == 1，P 段在 L 上无一圈项，不参与
        # unpolarized/helicity 的组合因子。
        endpoint_form = "strict_two_loop_series"
    factors = np.asarray(
        [factor_unpolarized, factor_helicity], dtype=np.float64
    )

    out = array.copy()
    if kappa_F is not None:
        out *= kappa_F ** 2
    out *= factors[None, :, None, None, None, None]
    out *= line
    out[:, 0, :, 0, :, :] = (
        out[:, 0, :, 1, :, :] - out[:, 0, :, 2, :, :]
    )
    if helicity_mode == "helicity_physical":
        out[:, 1, :, 0, :, :] = (
            out[:, 1, :, 1, :, :] - out[:, 1, :, 2, :, :]
        )
    else:
        out[:, 1, :, 0, :, :] = (
            out[:, 1, :, 1, :, :] + out[:, 1, :, 2, :, :]
        )

    if z0_policy == "nan":
        out[..., 0, :] = np.nan
        z0_status = "nan_fail_closed"
    elif z0_policy == "spin2_local":
        raw_local = (
            array[:, 0, :, 1, 0, :] - array[:, 0, :, 2, 0, :]
        )
        out[..., 0, :] = np.nan
        # The local spin-2 coefficient is derived for the connection-field
        # (traceless) projection.  Do not silently apply it to a legacy
        # untraced projection when both are present.
        projection_index = 1 if array.shape[0] > 1 else 0
        out[projection_index, 0, :, 0, 0, :] = (
            local_factor * raw_local[projection_index])
        if kappa_F is not None:
            out[projection_index, 0, :, 0, 0, :] *= kappa_F ** 2
        z0_status = "spin2_local_unpolarized_combined"
    else:
        z0_status = "legacy_endpoint_factor_explicit_opt_in"

    if mask is not None:
        out[~np.broadcast_to(mask, array.shape)] = np.nan

    helicity_status = (
        "physical_T_minus_S"
        if helicity_mode == "helicity_physical"
        else "legacy_plus_combined_diagnostic"
    )
    scheme_conversion = (
        "two_loop_endpoint_applied_with_kappa_F"
        if (endpoint_order == 2 and kappa_F is not None)
        else "two_loop_endpoint_applied_without_kappa_F"
        if endpoint_order == 2
        else "one_loop_endpoint_applied_with_kappa_F"
        if kappa_F is not None
        else "one_loop_endpoint_applied_without_kappa_F"
    )
    metadata = {
        "schema": FLOW_TO_QUASI_SCHEMA,
        "status": FLOW_TO_QUASI_STATUS,
        "scheme_conversion": scheme_conversion,
        "scheme_conversion_details": {
            "order": "one_loop" if endpoint_order == 1 else "two_loop",
            "endpoint_order": endpoint_order,
            "endpoint_form": endpoint_form,
            "kappa_F": None if kappa_F is None else float(kappa_F),
            "kappa_F_provided": kappa_F is not None,
            "absolute_normalization_validated": (
                absolute_normalization_validated),
            "normalization_provenance": normalization_provenance,
            "absolute_field_normalization_complete": bool(
                kappa_F is not None
                and absolute_normalization_validated
                and isinstance(normalization_provenance, str)
                and normalization_provenance.strip()),
            "z0_policy": z0_policy,
            "helicity_mode": helicity_mode,
            "light_cone_matching": "not_applied",
        },
        "window_valid": window_valid,
        "window": {
            "provided": mask is not None,
            "all_valid": window_valid,
            "shape": None if mask is None else list(np.shape(window_mask)),
            "invalid_count": (
                0 if mask is None else int(np.count_nonzero(~mask))
            ),
        },
        "physical_acceptance": physical_acceptance,
        "acceptance": {
            "accepted": physical_acceptance,
            "requires_kappa_F": True,
            "requires_validated_absolute_normalization": True,
            "requires_normalization_provenance": True,
            "requires_all_true_window_mask": True,
            "requires_helicity_physical": True,
            "legacy_z0_accepted": False,
        },
        "helicity_combination": helicity_mode,
        "helicity_status": helicity_status,
        "helicity_physical": helicity_mode == "helicity_physical",
        "legacy_plus_combined": (
            helicity_mode == "legacy_plus_combined"
        ),
        "combined_definition": {
            "unpolarized": "Mtiti - Mijij = T_U - S_U",
            "helicity": (
                "Mtiti - Mijij = T_H - S_H"
                if helicity_mode == "helicity_physical"
                else "Mtiti + Mijij = T_H + S_H (legacy diagnostic)"
            ),
        },
        "z0_status": z0_status,
        "legacy_z0_endpoint": z0_policy == "legacy_endpoint",
        "local_spin2_conversion": z0_policy == "spin2_local",
        "z0": {
            "policy": z0_policy,
            "status": z0_status,
            "local_spin2_only_for": "unpolarized_combined",
        },
        "c_parallel_perp": float(c_parallel),
        "c_perp_perp": float(c_perp),
        "c_local_spin2": float(c_loc),
        "local_spin2_factor": float(local_factor),
        "delta_m_GeV": float(delta_m),
        "t_GeV_minus2": float(t_gev),
        "line_factor": "exp(-delta_m*|z|)",
        "component_factors_unpolarized": float(factor_unpolarized),
        "component_factors_helicity": float(factor_helicity),
        "component_factors_by_channel": factors.tolist(),
        "light_cone_matching": "not_applied",
    }
    return out, metadata


gradient_flow_to_quasi_coefficients = coefficients
match_gradient_flow_ope_to_quasi = match_one


__all__ = [
    "GEV_FM", "CA", "EULER_GAMMA", "FLOW_TO_QUASI_SCHEMA",
    "FLOW_TO_QUASI_STATUS", "Z0_POLICIES", "HELICITY_MODES",
    "coefficients", "gradient_flow_to_quasi_coefficients",
    "local_spin2_coefficients",
    "match_one", "match_gradient_flow_ope_to_quasi",
]
