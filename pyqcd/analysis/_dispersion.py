"""色散关系拟合（`pyqcd.analysis._dispersion`）
==============================================

一、模块定位
------------
本模块移植参考脚本 ``refer/zengch/fit_E0.py`` 的核心逻辑，提供核子/强子
能量-动量色散关系的参数化、拟合与快速一致性检查。它用于把多动量下的
有效能量 ``E0(Pz)`` 拟合为核子质量 ``m`` 与色散系数 ``k₂``、``k₃``，是
``04_proton_energy`` / 谱学工作流之后的物理核对组件，也可供连续极限/能量
分析脚本直接调用。模块本身不做文件 IO、不读取数据目录，也不画图。

二、物理公式与数值约定
----------------------
* **格点动量到 GeV**：
  ``Pz_gev = Pz · 2π / (nl · a_gev)``，其中 ``Pz`` 为格点动量单位，
  ``nl`` 为空间/时间方向格点数（按 ``conf`` 从
  ``pyqcd.renorm._ensembles.Nl_set`` 查表，缺失或 ``conf=None`` 时默认
  ``24``），``a_gev`` 为格距（GeV⁻¹）。
* **色散关系参数化**：
  ``E(Pz) = sqrt(m² + k₂·Pz² + k₃·Pz⁴·a²)``，其中 ``m`` 单位 GeV，
  ``k₂`` 为相对论色散系数（理想自由粒子时 ``k₂=1``），``k₃`` 表示
  ``O(a²)`` 离散化修正项（无量纲，因乘了 ``a_gev²`` 的 Pz⁴ 项）。
* **拟合变量与似然空间**：优化变量是 ``θ = (m², k₂, k₃)``，预测平方能量
  ``E²_pred = θ₀ + θ₁Pz² + θ₂Pz⁴a²`` 对 ``θ`` 线性；设计矩阵三列为
  ``[1, Pz_gev², Pz_gev⁴·a_gev²]``。但残差在**能量空间**计算：
  ``r_i = (sqrt(max(E²_pred_i, floor)) - E0_i) / errors_i``，目标
  ``0.5·Σr_i²``。这正是参考拟合的似然空间约定（``likelihood_space="energy"``），
  而非对 ``E²`` 的 delta-method 拟合。
* **正定约束**：用 SLSQP 求解，并施加线性不等式约束
  ``θ₀ ≥ floor``（即 ``m²>0``）以及每个动量点
  ``E²_pred_i ≥ floor``，其中
  ``floor = sqrt(eps_float64) · max(E0²)``。初始值
  ``θ_init = (max(0.9², 2·floor), 1.0, 0.0)``，按设计矩阵列范数缩放后优化，
  再还原为物理 ``θ``。
* **可辨识性/病态门**：先按误差加权 ``design / errors[:,None]``，再按列范数
  缩放（``safe_column_scale`` 将零列范数替换为 1）。对缩放后的加权设计矩阵
  做 SVD：若秩 ``< 3``（阈值 ``eps·max(shape)·s_max``）抛 ``ValueError``；
  若缩放条件数 ``s_max/s_min >= 1/sqrt(eps)`` 或非有限，也抛
  ``ValueError``。返回值/诊断中同时给出未缩放和列缩放后的谱与条件数。
* **协方差**：仅当最优点不在不等式边界（无 active constraint）时，以
  ``E`` 空间模型 Jacobian
  ``J[:,0] = m/E_pred``、``J[:,1] = Pz²/(2E_pred)``、
  ``J[:,2] = Pz⁴a²/(2E_pred)``（各行再除以 ``errors``）做 SVD 伪逆：
  ``cov = V·diag(1/s²)·Vᵀ``，对称化。若约束激活，普通逆 Hessian 会把概率
  赋给禁区，故 ``covariance`` 全填 NaN 且 ``covariance_valid=False``。
* **拟合优度**：``chi2 = Σr_i²``，``dof = Ndata - 3``；仅 ``dof > 0`` 时
  ``reduced_chi2 = chi2/dof``，否则为 NaN 且
  ``goodness_of_fit_available=False``。
* **数据类型**：全部输入/输出为 float64（标量或一维 ``np.ndarray``）；
  无复数约定。

三、公开 API 一览
-----------------
* ``pz_to_gev_lattice(pz, nl, a_gev)``：格点动量 → GeV。
* ``th_E0(Pz_gev, m, k2, k3, a_gev)``：色散关系解析式（正向预测）。
* ``fit_dispersion(E0_list, Pz_list, a_gev, errors=None, conf=None,
  return_diagnostics=False)``：拟合 ``(m, k₂, k₃)``，可选返回完整诊断字典。
* ``dispersion_check(E0_P0, E0_P2, pz_gev, m_ref=None)``：两个动量点下的
  有效 ``k₂_eff`` 与对 1 的百分比偏差。
* 内部辅助：``fit_dispersion`` 内嵌的 ``residual`` / ``objective`` /
  ``gradient``（在能量空间定义残差、标量目标与解析梯度）。

四、数据流与上下游
------------------
* **上游**：输入 ``E0_list``（通常来自 ``04_proton_energy`` 的平台拟合结果
  或 ``_extrapolate`` 的连续极限产物）与对应格点动量 ``Pz_list``；格距
  ``a_gev`` 由调用方按系综换算得到。
* **依赖**：``pyqcd.renorm._ensembles.Nl_set``（仅用于按 ``conf`` 查
  ``nl``，在模块导入时导入）；``scipy.optimize.minimize`` 与
  ``LinearConstraint`` 在 ``fit_dispersion`` 内延迟导入。
* **下游**：拟合结果供报告/测试（例如 ``dispersion_check`` 的偏差断言、
  能量链 verify）使用；本模块不写文件。

五、最小使用示例
----------------
.. code-block:: python

    import numpy as np
    from pyqcd.analysis import fit_dispersion, dispersion_check

    # Pz_list 用格点动量单位；E0_list 单位 GeV；a_gev = 0.197 / a_fm
    E0 = np.array([0.94, 1.04, 1.30])
    Pz = np.array([0, 1, 2])
    m, k2, k3 = fit_dispersion(E0, Pz, a_gev=0.5, errors=np.array([.01, .02, .03]))
    fitted, diag = fit_dispersion(
        E0, Pz, a_gev=0.5, return_diagnostics=True)
    print(m, k2, k3, diag["chi2"], diag["covariance_valid"])

    # 两动量快速核对（pz_gev 为物理 GeV 动量）
    k2_eff, dev_pct = dispersion_check(0.94, 1.04, pz_gev=0.5)

六、注意事项、边界与兼容约定
----------------------------
1. **输入校验**：``E0_list``/``Pz_list`` 必须为长度相同的一维非空有限数组；
   ``E0 > 0``；``a_gev`` 有限且为正；``errors`` 形状同 ``E0``、有限且全为正
   （缺省时全 1）。违反分别抛 ``ValueError``。
2. **动量换算依赖 ``conf``**：``nl = Nl_set.get(conf, 24) if conf else 24``；
   若系综不在表中会静默使用 24，调用方需自行保证 ``conf`` 正确或传
   ``Pz_list`` 与 ``nl`` 匹配的格点单位。
3. **不可辨识/病态门先于优化**：样本数不足 3、动量设计矩阵秩不足 3 或列缩放
   后条件数超限时直接 ``ValueError``，不会尝试优化；提示信息建议改用
   ``dispersion_check`` 或提供更多独立动量。
4. **优化失败**：``scipy.optimize.minimize(method="SLSQP", ftol=1e-12,
   maxiter=2000)`` 不成功时抛 ``RuntimeError``，消息含优化器返回信息；若结果
   出现非有限值或预测能量平方非正则抛 ``RuntimeError``。
5. **约束激活的协方差语义**：``constraint_active=True`` 时
   ``covariance`` 是 3×3 全 NaN 数组；诊断字典中
   ``active_constraints`` 为长度 ``Ndata+1`` 的布尔数组（首元素对应
   ``θ₀`` 约束，其后逐动量点），``constraint_slack = constraint_values -
   positive_floor``。只有在内部最优点才返回有限协方差。
6. **``dof<=0``**：例如 3 个数据点拟合 3 参数时 ``dof=0``：拟合仍返回，
   ``reduced_chi2=np.nan`` 且 ``goodness_of_fit_available=False``；协方差
   仍按内部点公式计算（若未触碰约束）。
7. **``dispersion_check`` 的 ``m_ref`` 参数**：签名保留该可选参数以兼容旧
   调用，但当前实现未使用它；函数不校验 ``pz_gev!=0``，若传入0会产生除零
   （inf/nan 并伴随 numpy 警告），调用方需保证 ``pz_gev>0``。
8. **返回类型**：``return_diagnostics=False`` 返回
   ``(m, k2, k3)`` 三元组（Python/numpy 标量）；``True`` 返回
   ``((m, k2, k3), diagnostics_dict)``。诊断字典字段集合见
   ``fit_dispersion`` 文档，不要增删既有键名以免破坏测试。
"""
from __future__ import annotations

import numpy as np

from ..renorm._ensembles import Nl_set


def pz_to_gev_lattice(pz, nl, a_gev):
    """将格点动量转换为物理动量（GeV）。

    Parameters
    ----------
    pz : float or array-like
        格点动量（以 ``2π/(nl·a)`` 为单位的整数/浮点值）。
    nl : int or float
        空间格点数（来自 ``Nl_set`` 或显式传入）。
    a_gev : float
        格距，以 GeV⁻¹ 表示（与 fm 的换算关系为 ``a_gev = a_fm / 0.197``，
        因为 ``1 fm = 1/0.197 GeV⁻¹``；公式本身只使用该尺度）。

    Returns
    -------
    float or np.ndarray
        ``pz * 2.0 * np.pi / (nl * a_gev)``。支持标量与 numpy 数组广播，
        结果类型跟随 ``pz``/``nl``/``a_gev`` 的浮点提升。

    Raises
    ------
    本函数不显式校验参数；``nl==0`` 或 ``a_gev==0`` 时由 numpy 产生
    ``inf``/``nan`` 或除零警告。

    Notes
    -----
    公式与参考脚本一致：格点动量 ``2πn/(N_l a)`` 中 ``n`` 已包含在 ``pz``
    内；``nl`` 缺省查表逻辑在 :func:`fit_dispersion` 中处理。
    """
    return pz * 2.0 * np.pi / (nl * a_gev)


def th_E0(Pz_gev, m, k2, k3, a_gev):
    """色散关系参数化：给定参数返回指定物理动量处的能量。

    Parameters
    ----------
    Pz_gev : float or np.ndarray
        物理动量，单位 GeV。
    m : float
        核子/强子质量，单位 GeV。
    k2 : float
        相对论色散系数（无量纲，自由粒子为 1）。
    k3 : float
        ``O(a²)`` 离散化修正系数（无量纲）。
    a_gev : float
        格距，单位 GeV⁻¹。

    Returns
    -------
    float or np.ndarray
        ``sqrt(m**2 + k2 * Pz_gev**2 + k3 * Pz_gev**4 * a_gev**2)``。
        支持广播；若根号内为负则返回 ``nan``（numpy 警告）。

    Notes
    -----
    与实际拟合的关系：``fit_dispersion`` 在 ``E²`` 空间参数化
    ``θ=(m²,k2,k3)``，但以本式的平方根预测值在能量空间构造残差；本函数
    为正向预测/绘图/核对用途，不做正定保护。
    """
    return np.sqrt(m ** 2 + k2 * Pz_gev ** 2 + k3 * Pz_gev ** 4 * a_gev ** 2)


def fit_dispersion(E0_list, Pz_list, a_gev, errors=None, conf=None,
                   return_diagnostics=False):
    """对多动量下的有效能量拟合色散关系参数 ``(m, k2, k3)``。

    Parameters
    ----------
    E0_list : array-like, shape (Ndata,)
        各动量下的有效能量，单位 GeV；要求一维、非空、有限且全部为正。
    Pz_list : array-like, shape (Ndata,)
        与 ``E0_list`` 一一对应的格点动量（格点单位）；要求一维、有限。
    a_gev : float
        格距，单位 GeV⁻¹；要求有限且 ``> 0``。
    errors : array-like, shape (Ndata,), optional
        逐点能量误差（与 ``E0`` 同单位），用于加权残差与可辨识性矩阵；
        要求有限且全为正。``None`` 时取全 1 向量（等权）。
    conf : object, optional
        系综标识，用于 ``Nl_set.get(conf, 24)`` 查空间格点数 ``nl``；
        为 ``None`` 时默认 ``nl=24``。
    return_diagnostics : bool, default False
        是否额外返回包含谱、条件数、约束、协方差与 chi2 的字典。

    Returns
    -------
    tuple[float, float, float] or tuple[tuple[float, float, float], dict]
        默认返回 ``(m, k2, k3)``（``m`` 单位 GeV，``k2``/``k3`` 无量纲）。
        ``return_diagnostics=True`` 时返回 ``((m, k2, k3), diagnostics)``，
        ``diagnostics`` 键为：

        * ``"success"``：优化器 ``res.success``（恒为 True，否则已抛错）；
        * ``"likelihood_space"``：固定 ``"energy"``；
        * ``"jacobian_rank"``：列缩放加权设计的数值秩；
        * ``"dof"``：``Ndata - 3``；
        * ``"chi2"``、``"reduced_chi2"``、``"goodness_of_fit_available"``；
        * ``"covariance"``：3×3 协方差（内部点有限；约束激活时全 NaN）；
        * ``"covariance_valid"``、``"constraint_active"``；
        * ``"active_constraints"``：长度 ``Ndata+1`` 布尔数组；
        * ``"constraint_slack"``、``"positive_floor"``；
        * ``"predicted_energy"``：拟合后的 ``E``（长度 ``Ndata``）；
        * ``"singular_values"`` / ``"condition"`` / ``"condition_limit"``：
          加权设计的奇异值、条件数与上限 ``1/sqrt(eps)``；
        * ``"column_scale"`` / ``"scaled_singular_values"`` /
          ``"scaled_condition"``：列缩放后的对应量。

    Raises
    ------
    ValueError
        输入维度/长度/有限性/正性不合法（``E0`` 非正、``errors`` 非正、
        ``a_gev`` 非正等）；或列缩放加权设计矩阵秩 ``< 3``；或列缩放条件数
        非有限/达到 ``1/sqrt(eps_float64)``。
    RuntimeError
        SLSQP 优化失败（``not res.success``）；优化结果非有限；或约束导致
        ``θ₀ <= 0`` 或任一预测能量平方 ``<= 0``；或内部点协方差出现非有限值。

    Notes
    -----
    算法步骤：
    1. 校验输入并换算 ``pz_gev = pz_to_gev_lattice(Pz, nl, a_gev)``。
    2. 构造设计矩阵 ``[1, pz_gev², pz_gev⁴·a_gev²]``，除以 ``errors``；
       计算加权设计的 SVD 与按列范数缩放后的 SVD；若数值秩不足 3 或缩放
       条件数超限则拒绝拟合。
    3. 在缩放变量 ``scaled_theta = θ * column_scale`` 下做 SLSQP：
       目标为能量空间加权残差平方和的一半；梯度解析计算
       ``Jᵀr``（``J = scaled_design / (2·E_pred·errors)``）。
       线性约束矩阵行依次为 ``[1/scale[0], 0, 0]``（``θ₀≥floor``）与
       ``scaled_design``（每个预测 ``E²≥floor``）。
    4. 还原 ``θ``，检查正性；以模型 Jacobian 的 SVD 伪逆给出 covariance
       （仅无约束激活时有效）；汇总 chi2 与诊断。
    * 初始 ``θ₀`` 取 ``max(0.9², 2·positive_floor)``，``θ₁=1, θ₂=0``；
      所有不等式下界为 ``positive_floor = sqrt(eps)·max(E0²)``。
    * 约束是否激活按 ``slack <= 10·positive_floor`` 判定（含 ``θ₀`` 与全部
      预测能量平方行）。
    * 本函数不修改输入数组，不写文件。
    """
    E0 = np.asarray(E0_list, dtype=float)
    pz_lat = np.asarray(Pz_list, dtype=float)
    if E0.ndim != 1 or pz_lat.ndim != 1:
        raise ValueError("E0_list and Pz_list must be one-dimensional")
    if E0.size != pz_lat.size:
        raise ValueError("E0_list and Pz_list must have the same length")
    if E0.size == 0:
        raise ValueError("at least one dispersion data point is required")
    if not np.isfinite(E0).all() or not np.isfinite(pz_lat).all():
        raise ValueError("dispersion inputs must be finite")
    if not np.isfinite(a_gev) or a_gev <= 0.0:
        raise ValueError("a_gev must be finite and positive")
    if np.any(E0 <= 0.0):
        raise ValueError("E0_list must contain positive energies")

    # 按系综查空间格点数，查不到或未提供 conf 时沿用默认 24
    nl = Nl_set.get(conf, 24) if conf else 24
    pz_gev = pz_to_gev_lattice(pz_lat, nl, a_gev)
    if not np.isfinite(pz_gev).all():
        raise ValueError("converted dispersion momenta must be finite")

    # 设计矩阵列依次为 [1, Pz_gev^2, Pz_gev^4 * a_gev^2]，对应 (m^2, k2, k3)
    design = np.column_stack(
        (np.ones_like(pz_gev), pz_gev ** 2,
         pz_gev ** 4 * a_gev ** 2))
    if not np.isfinite(design).all():
        raise ValueError("dispersion design matrix must be finite")

    if errors is None:
        errors = np.ones_like(E0)
    errors = np.asarray(errors, dtype=float)
    if errors.shape != E0.shape:
        raise ValueError("errors must have the same one-dimensional shape as E0_list")
    if not np.isfinite(errors).all() or np.any(errors <= 0.0):
        raise ValueError("errors must be finite and positive")

    # 可辨识性取决于动量设计，而不是 E² 空间的 delta-method 似然。
    # 先用给定的 E 空间误差对设计行加权，再在评估秩或条件数之前
    # 对每一列做列缩放。
    # 可辨识性基于按误差加权并列缩放后的设计矩阵：weighted = design/errors
    weighted_design = design / errors[:, None]
    if not np.isfinite(weighted_design).all():
        raise ValueError("weighted dispersion design must be finite")
    singular_values = np.linalg.svd(weighted_design, compute_uv=False)
    n_params = weighted_design.shape[1]
    column_scale = np.linalg.norm(weighted_design, axis=0)
    # 列范数缩放把 Pz^0/Pz^2/Pz^4 的尺度拉到同一量级；零列以 1 代替后再判秩
    safe_column_scale = np.where(column_scale > 0.0, column_scale, 1.0)
    scaled_weighted_design = weighted_design / safe_column_scale
    scaled_singular_values = np.linalg.svd(
        scaled_weighted_design, compute_uv=False)
    precision = np.finfo(weighted_design.dtype)
    rank_tolerance = (
        precision.eps * max(scaled_weighted_design.shape)
        * scaled_singular_values[0]
    )
    jacobian_rank = int(np.count_nonzero(
        scaled_singular_values > rank_tolerance))
    if jacobian_rank < n_params:
        raise ValueError(
            f"dispersion design rank={jacobian_rank} is below 3; use "
            "dispersion_check or provide more independent momenta")
    dof = E0.size - n_params
    condition = float(singular_values[0] / singular_values[-1])
    scaled_condition = float(
        scaled_singular_values[0] / scaled_singular_values[-1])
    condition_limit = float(1.0 / np.sqrt(precision.eps))
    if not np.isfinite(scaled_condition) or \
            scaled_condition >= condition_limit:
        raise ValueError(
            "column-scaled dispersion design is ill-conditioned for double "
            f"precision: condition={scaled_condition:.6e}, "
            f"limit={condition_limit:.6e}; "
            "use dispersion_check or provide better separated momenta")

    # 优化 theta=(m²,k2,k3) 使正定性成为线性约束；
    # 残差仍在 E 空间计算（与参考拟合完全一致）。
    # 优化变量 theta=(m^2, k2, k3)，正定约束 floor 取 eps^0.5 * max(E0^2)，防止预测 E^2<=0
    energy2 = E0 ** 2
    prediction_scale = float(np.max(energy2))
    positive_floor = np.sqrt(precision.eps) * prediction_scale
    initial_theta = np.array([max(0.9 ** 2, 2.0 * positive_floor),
                              1.0, 0.0])
    initial_scaled = initial_theta * safe_column_scale
    scaled_design = design / safe_column_scale

    def residual(scaled_theta):
        """计算缩放参数下能量空间的加权残差向量（内嵌辅助函数）。

        Parameters
        ----------
        scaled_theta : np.ndarray, shape (3,)
            缩放后的参数 ``θ * column_scale``，对应 ``(m², k₂, k₃)``。

        Returns
        -------
        np.ndarray, shape (Ndata,)
            ``(sqrt(max(scaled_design @ scaled_theta, positive_floor)) - E0)
            / errors``；被 ``positive_floor`` 截断保证平方根内非负。

        Notes
        -----
        虽然参数线性且目标可用平方，仍刻意在能量 ``E`` 空间求残差，以匹配
        参考拟合的似然定义。
        """
        predicted_energy2 = scaled_design @ scaled_theta
        predicted_energy = np.sqrt(
            np.maximum(predicted_energy2, positive_floor))
        return (predicted_energy - E0) / errors

    def objective(scaled_theta):
        """目标函数：能量空间加权残差平方和的一半（内嵌辅助函数）。

        Parameters
        ----------
        scaled_theta : np.ndarray, shape (3,)
            缩放后的参数向量。

        Returns
        -------
        float
            ``0.5 * dot(residual(scaled_theta), residual(scaled_theta))``。
        """
        values = residual(scaled_theta)
        return 0.5 * np.dot(values, values)

    def gradient(scaled_theta):
        """目标函数对缩放参数的解析梯度（内嵌辅助函数）。

        Parameters
        ----------
        scaled_theta : np.ndarray, shape (3,)
            缩放后的参数向量。

        Returns
        -------
        np.ndarray, shape (3,)
            ``Jᵀ·residual``，其中
            ``J = scaled_design / (2·E_pred[:,None]·errors[:,None])``，
            ``E_pred = sqrt(max(scaled_design @ scaled_theta, positive_floor))``。

        Notes
        -----
        梯度在 ``E_pred`` 被 ``positive_floor`` 截断处按截断后的值计算（该点
        梯度不连续，由优化器与约束共同处理）。
        """
        predicted_energy2 = scaled_design @ scaled_theta
        predicted_energy = np.sqrt(
            np.maximum(predicted_energy2, positive_floor))
        jacobian = scaled_design / (
            2.0 * predicted_energy[:, None] * errors[:, None])
        return jacobian.T @ residual(scaled_theta)

    from scipy.optimize import LinearConstraint, minimize
    theta0_row = np.array(
        [[1.0 / safe_column_scale[0], 0.0, 0.0]])
    # 线性约束矩阵：第 0 行仅含 theta0/scale0（约束 m^2>=floor），其余行约束每个预测 E^2>=floor
    positive_matrix = np.vstack((theta0_row, scaled_design))
    positive_parameters_and_predictions = LinearConstraint(
        positive_matrix,
        np.full(E0.size + 1, positive_floor),
        np.full(E0.size + 1, np.inf),
    )
    # SLSQP 在缩放参数空间优化；ftol=1e-12、最多 2000 次迭代，失败即抛 RuntimeError
    res = minimize(
        objective, initial_scaled, method="SLSQP", jac=gradient,
        constraints=positive_parameters_and_predictions,
        options={"ftol": 1.0e-12, "maxiter": 2000},
    )
    if not res.success:
        raise RuntimeError(f"dispersion optimization failed: {res.message}")
    theta = res.x / safe_column_scale
    predicted_energy2 = design @ theta
    if not np.isfinite(theta).all() or not np.isfinite(predicted_energy2).all():
        raise RuntimeError("dispersion optimization produced non-finite values")
    if theta[0] <= 0.0 or np.any(predicted_energy2 <= 0.0):
        raise RuntimeError(
            "dispersion optimization did not preserve positive squared "
            "energies")

    mass = np.sqrt(theta[0])
    predicted_energy = np.sqrt(predicted_energy2)
    # 约束激活判定：theta0 与所有预测 E^2 相对 floor 的余量 <= 10*floor 视为触碰边界
    constraint_values = np.concatenate(([theta[0]], predicted_energy2))
    constraint_slack = constraint_values - positive_floor
    active_tolerance = 10.0 * positive_floor
    active_constraints = constraint_slack <= active_tolerance
    constraint_active = bool(np.any(active_constraints))

    # 普通逆曲率协方差只在内部最优点有意义；
    # 若最优解落在不等式边界上，该协方差会把概率赋给禁止的预测区，
    # 因此此时显式暴露 NaN。
    covariance_valid = not constraint_active
    # 仅在约束未激活（内部最优点）时用 E 空间模型 Jacobian 的 SVD 伪逆求协方差
    if covariance_valid:
        model_jacobian = np.column_stack((
            mass / predicted_energy,
            design[:, 1] / (2.0 * predicted_energy),
            design[:, 2] / (2.0 * predicted_energy),
        )) / errors[:, None]
        _, covariance_singular_values, right_vectors = np.linalg.svd(
            model_jacobian, full_matrices=False)
        covariance = (
            right_vectors.T * (1.0 / covariance_singular_values ** 2)
        ) @ right_vectors
        covariance = 0.5 * (covariance + covariance.T)
        if not np.isfinite(covariance).all():
            raise RuntimeError("dispersion covariance is not finite")
    else:
        covariance = np.full((n_params, n_params), np.nan)

    # 在缩放变量 res.x 处计算最终残差与 chi2；dof<=0 时 reduced chi2 记 NaN
    residual_values = residual(res.x)
    chi2 = float(np.dot(residual_values, residual_values))
    goodness_of_fit_available = dof > 0
    reduced_chi2 = chi2 / dof if goodness_of_fit_available else np.nan

    fitted = (mass, theta[1], theta[2])
    if not return_diagnostics:
        return fitted
    return fitted, {
        "success": bool(res.success),
        "likelihood_space": "energy",
        "jacobian_rank": int(jacobian_rank),
        "dof": int(dof),
        "chi2": chi2,
        "reduced_chi2": reduced_chi2,
        "goodness_of_fit_available": goodness_of_fit_available,
        "covariance": covariance,
        "covariance_valid": covariance_valid,
        "constraint_active": constraint_active,
        "active_constraints": active_constraints,
        "constraint_slack": constraint_slack,
        "positive_floor": positive_floor,
        "predicted_energy": predicted_energy,
        "singular_values": singular_values,
        "condition": condition,
        "condition_limit": condition_limit,
        "column_scale": column_scale,
        "scaled_singular_values": scaled_singular_values,
        "scaled_condition": scaled_condition,
    }


def dispersion_check(E0_P0, E0_P2, pz_gev, m_ref=None):
    """两个动量点下的色散关系快速核对（有效 ``k₂`` 与偏差百分比）。

    Parameters
    ----------
    E0_P0 : float
        零动量处的能量（GeV）。
    E0_P2 : float
        非零物理动量 ``pz_gev`` 处的能量（GeV）。
    pz_gev : float
        物理动量，单位 GeV（必须非零）。
    m_ref : float, optional
        兼容保留参数；当前实现未使用，可为 ``None`` 或任意值。

    Returns
    -------
    tuple[float, float]
        * ``k2_eff = (E0_P2**2 - E0_P0**2) / pz_gev**2``；
        * ``dev = abs(k2_eff - 1.0) * 100``，即相对自由色散 ``k₂=1`` 的
          百分比偏差（绝对值的百分数）。

    Raises
    ------
    本函数不显式校验输入；``pz_gev == 0`` 时除零产生 ``inf``/``nan`` 并伴随
    numpy 警告；非数值输入由 numpy 抛出类型错误。

    Notes
    -----
    ``dev`` 以百分比数值（非 0–1 小数）返回；若要判断与 1 的一致性，需结合
    输入的 ``E0`` 误差判断显著性，本函数仅给出点估计偏差。
    """
    k2_eff = (E0_P2 ** 2 - E0_P0 ** 2) / pz_gev ** 2
    dev = abs(k2_eff - 1.0) * 100
    return k2_eff, dev
