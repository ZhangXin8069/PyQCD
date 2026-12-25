"""
混合方案重整化 + λ 外推 + 傅里叶变换（移植 zengch fit_hR_big_lambda_new.py）。

本模块在 PyQCD 物理链中的定位
----------------------------
本模块实现**混合重整化方案、λ 外推与准 PDF 傅里叶变换**三步衔接：

    坐标空间 hB(z,Pz)（_zr 拟合/归一化）→ hR(λ)（比值/自重整化拼接）
    → λ 尾部解析外推 → x 空间准 PDF。

它上承 ``_zr`` 提供的 ``hR_0``、``zr_fit`` 与 bootstrap/系综输入，下接
``_matching.hR_PDF``、``_extrapolate`` 与 TMD 工作流的物理分析。输入多为
NumPy 数组；不做 IO，不依赖后端切换。

混合方案（Ji 2021, arXiv:2105.10539；A Hybrid Renormalization Scheme）：
    |z| < z_s：  hR(z, Pz) = hB(z, Pz) / hB(z, Pz=0)        （比值方案，短距）
    |z| ≥ z_s：  hR(z, Pz) = [hB(z, Pz) / Z_R(z)] · η_s     （自重整化，长距）
    其中 η_s = Z_R(z_s) / hB(z_s, Pz=0) = T_s。

λ 外推：hR(λ) ~ l₁·λ^{−a₁}·e^{−λ/λ₀}（大 λ 的解析尾巴，压制傅里叶截断振荡）。

准 PDF：hR(x, Pz) = (2/(2π))·∫dλ hR(λ)·cos(x·λ)。

关键约定与边界
--------------
- ``z`` 以 fm 输入；``z_gev = z_fm / fm_to_GeV``（遗留 0.197 GeV·fm）；
  ``Pz_GeV = pz_to_gev(Pz_, conf)`` 按系综表换算；无量纲
  ``λ = z_gev · Pz_GeV``。
- 拼接点在 ``|z| < z_s``（严格小于，单位 fm）；长距侧用**第一个**
  ``|z| ≥ z_s`` 节点的 ``zr_fit/hR_0`` 作锚点 ``η_s``（代码顺序索引，非
  插值）；分母为零会抛 ``ValueError``。``hR_pz``/``hR_0`` 支持一维
  ``(nz,)`` 或二维 ``(nz, nboot)``，二维时逐样本列独立拼接。
- ``hR_x`` 默认只积到 ``λ_max = z_data[-1]·Pz``（``tail_model='none'``，
  与历史产物逐位冻结）；可选 ``'power_exp'`` 用已拟合 (l1,a1,λ0) 的
  Gauss–Laguerre 尾部补全，或 ``'la_nla'`` 用解析 E₁ 闭式补 ``(C+B/λ)e^{−ηλ}``。
- ``transform='cos'`` 只接受实 hR（对可观虚部抛错）；``'hermitian'`` 按
  ``h(−λ)=h(λ)*`` 同时使用 ``cos·Re + sin·Im``。
- 傅里叶归一为 ``(1/π) ∫_0^L cos(xλ)hR dλ``（与 ``_tmdextract.quasi_tmd_pdf``
  的 ``1/(2πPz)`` 准 TMD 约定不同，注意不要混用）。

公开 API 一览
-------------
- ``hR_z_Pz(z_, Pz_, hR_pz, hR_0, zs, zr_fit, conf)``：混合方案拼接，
  返回 ``(λ, hR(λ))``。
- ``hR_lambda_fit_form(lambda_, l1_, a1_, lambda0_)``：大 λ 外推解析形式。
- ``fit_hR_lambda(par_ini, lambda_range, lamb, hR_data, cov_kind='diag',
  n_boot=200, seed=0)``：Nelder–Mead 拟合 (l1,a1,λ0)，支持对角/全协方差。
- ``hR_lambda(lambda_, Pz_, lambda_extra_, ..., allow_extrapolation=False)``：
  插值 + 外推尾巴拼接的 hR(λ)。
- ``hR_x(x_, Pz_, ..., transform='cos', tail_model='none', tail_params=None,
  return_metadata=False)``：傅里叶变换到准 PDF，附带尾部补全与 metadata。

数据流 / 上下游依赖
-------------------
- 上游：``_const.pi``、``_ensembles.fm_to_GeV/a_len_set/Nl_set/pz_to_gev``；
  ``_zr.boot_covariance``（boot 协方差）；``_tail.analytic_tail_fourier/
  power_exp_tail_fourier``（尾部补全）；``scipy.interpolate/interp1d``、
  ``scipy.optimize.minimize``。
- 下游：``__init__`` re-export 5 个入口；TMD-PDF 工作流、分析拟合与
  冻结默认路径契约（``hR_x`` cos/hermitian/tail_model='none'）消费。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> lam, hr = hR_z_Pz(z_fm, pz, hR_pz, hR_0, zs=0.3, zr_fit=zr, conf='L24x72')
>>> l1, a1, lam0 = fit_hR_lambda((1, 1, 1), (0.2, 1.5), lam, hr, cov_kind='boot')
>>> x, xg, meta = hR_x(x_grid, pz, lam_extra, l1, a1, lam0, 0.3, z_fm,
...                    hR_pz, hR_0, zr, 'L24x72',
...                    transform='hermitian', return_metadata=True)

注意事项 / 设计边界
-------------------
- ``fit_hR_lambda`` 只接受实数 hR；复通道必须拆开拟合（会显式报错）。
  需要至少 4 个 λ 节点，且拟合节点严格为正；区间为闭区间 [lam_min, lam_max]。
- ``cov_kind='diag'`` 用逐 λ 样本标准差对角权重，且要求二维输入；
  ``'boot'`` 要求二维样本轴 ≥2，用 ``boot_covariance`` 构造全协方差并
  检查秩 ≥3，再用 ``pinv`` 加权；结果还通过 Jacobian 与权重平方根检查
  参数可识别性与半正定。
- ``hR_lambda`` 的默认 ``allow_extrapolation=False`` 对超出实测 λ 支撑的
  输入返回 NaN（显式保护历史行为）；仅显式允许时用 ``fill_value='extrapolate'``。
  ``lambda_extra_`` 必须有限非负；非 allow 时超过 ``lambda_data[-1]`` 报错。
- ``hR_x`` 网格固定 ``n=4096`` 均匀点到 ``λ_max``；积分用左/均匀梯形
  权重 ``dlam``（与历史逐位一致，不要改成变权）。尾部补全后 metadata 中
  ``tail_relative_to_cut`` 给出尾部相对截断主体的最大幅度比；默认
  ``tail_model='none'`` 时该键为 None。
- 默认路径冻结：``hR_x`` 默认 transform/tail_model 与 metadata 既有键值
  不得修改；新能力只能以可选参数加入。
"""
from __future__ import annotations

import numpy as np

from ._const import pi
from ._ensembles import fm_to_GeV, a_len_set, Nl_set, pz_to_gev


def hR_z_Pz(z_, Pz_, hR_pz, hR_0, zs, zr_fit, conf):
    """混合方案拼接：返回 (λ, hR(λ))。

    短距 ``|z| < zs`` 取比值 ``hR_pz / hR_0``；长距用 ``zr_fit`` 与锚点
    ``η_s = zr_fit[0]/hR_0[0]``（取长距侧首个节点）计算
    ``(hR_pz / zr_fit) · η_s``。随后把 ``z`` 换成 ``λ = z_GeV · Pz_GeV``。

    Args:
        z_:    z 数组（fm），一维有限非空；严格按输入顺序使用（不排序）。
        Pz_:   格点单位动量（整数/标量，经 ``pz_to_gev(Pz_, conf)`` 转 GeV）。
        hR_pz: hB(z, Pz) 数组，形状 ``(nz,)`` 或 ``(nz, nboot)``；须有限。
        hR_0:  hB(z, Pz=0) 或参考分母，形状必须与 ``hR_pz`` 相同；须有限。
        zs:    拼接点 z_s（fm），有限正数；短距为严格 ``|z| < zs``。
        zr_fit: 自重整化 Z_R(z) 数组，形状必须为 ``(nz,)``（与 z_ 同形）；
            长距处不得为零。
        conf:  系综名，用于查 ``Nl_set/a_len_set`` 把格点动量转 GeV。
    Returns:
        tuple ``(lambda_, res)``：``lambda_`` 为 ``(nz,)`` 的 GeV 无量纲
        λ 数组；``res`` 与 ``hR_pz`` 同形（若输入为复 dtype 则保留复，
        否则为 float64）。
    Raises:
        ValueError: z_ 非一维有限非空；hR_pz/hR_0 形状与 z_ 不一致或
            hR_pz 与 hR_0 不同形；zr_fit 形状不是 (nz,)；hR_pz/zr_fit 含
            非有限；zs 非有限正数；短距或长距分母为零。
        KeyError: conf 不在系综表中。

    Notes:
        - 二维样本时短距直接按列除；长距锚点 ``zr_fit[~mask][0] /
          hR_0[~mask][0]`` 取首个长距节点，除以逐样本的 hR_pz/zr_fit。
          注意 zr_fit 仍要求为一维 (nz,)，不逐样本变化。
        - 若没有任何节点满足 ``|z| ≥ zs``（全为短距），不会访问长距锚点；
          若全部为长距，短距掩码为空也不做除零检查。
        - 输入 dtype 通过 ``np.result_type`` 决定输出值类型，复数通道保留。
    """
    z_ = np.asarray(z_, dtype=float)
    hR_pz_raw = np.asarray(hR_pz)
    hR_0_raw = np.asarray(hR_0)
    zr_fit_raw = np.asarray(zr_fit)
    raw_dtype = np.result_type(
        hR_pz_raw.dtype, hR_0_raw.dtype, zr_fit_raw.dtype)
    value_dtype = (
        raw_dtype if np.issubdtype(raw_dtype, np.complexfloating)
        else np.float64)
    hR_pz = np.asarray(hR_pz_raw, dtype=value_dtype)
    hR_0 = np.asarray(hR_0_raw, dtype=value_dtype)
    zr_fit = np.asarray(zr_fit_raw, dtype=value_dtype)

    if z_.ndim != 1 or z_.size == 0 or not np.isfinite(z_).all():
        raise ValueError("z_ 必须是非空有限一维数组")
    if hR_pz.shape[0] != z_.size or hR_0.shape != hR_pz.shape:
        raise ValueError("hR_pz/hR_0 的 z 轴必须与 z_ 一致且 shape 相同")
    if zr_fit.shape != z_.shape:
        raise ValueError("zr_fit 必须与 z_ 同形")
    if not np.isfinite(hR_pz).all() or not np.isfinite(zr_fit).all():
        raise ValueError("hR_pz 与 zr_fit 必须全部有限")
    zs = float(zs)
    if not np.isfinite(zs) or zs <= 0.0:
        raise ValueError("zs 必须是有限正数")

    pz_gev = pz_to_gev(Pz_, conf)
    z_gev = z_ / fm_to_GeV
    lambda_ = z_gev * pz_gev

    res = np.zeros_like(hR_pz, dtype=value_dtype)
    mask = np.abs(z_) < zs

    if hR_pz.ndim == 1:
        if np.any(hR_0[mask] == 0):
            raise ValueError("短距 hR_0 分母不得为零")
        res[mask] = hR_pz[mask] / hR_0[mask]
        if np.any(~mask):
            if hR_0[~mask][0] == 0:
                raise ValueError("长距 hR_0 锚点不得为零")
            if np.any(zr_fit[~mask] == 0):
                raise ValueError("长距 Z_R 不得为零")
            eta_s = zr_fit[~mask][0] / hR_0[~mask][0]
            res[~mask] = (hR_pz[~mask] / zr_fit[~mask]) * eta_s
    else:
        if np.any(hR_0[mask] == 0):
            raise ValueError("短距 hR_0 分母不得为零")
        res[mask] = hR_pz[mask] / hR_0[mask, :]
        if np.any(~mask):
            if hR_0[~mask][0] == 0:
                raise ValueError("长距 hR_0 锚点不得为零")
            if np.any(zr_fit[~mask] == 0):
                raise ValueError("长距 Z_R 不得为零")
            eta_s = (zr_fit[~mask][0] / hR_0[~mask][0])
            res[~mask] = (hR_pz[~mask] / zr_fit[~mask][:, None]) * eta_s

    return lambda_, res


def hR_lambda_fit_form(lambda_, l1_, a1_, lambda0_):
    """大 λ 外推解析形式（Eq.8）：``l₁ λ^{−a₁} e^{−λ/λ₀}``。

    参数
    ----
    lambda_ : array_like | float
        无量纲 Ioffe 时间 ``λ = z P_z``（拟合节点须 >0 以避免幂非有限）。
    l1_, a1_, lambda0_ : float
        幅度、幂指数与指数衰减尺度；``lambda0_`` 在物理拟合中须为正，
        此函数本身不做校验（拟合入口已检查）。

    返回
    ----
    与输入广播的模型值；支持 NumPy 数组一次求值。
    """
    return l1_ * lambda_ ** (-a1_) * np.exp(-lambda_ / lambda0_)


def fit_hR_lambda(par_ini, lambda_range, lamb, hR_data, cov_kind='diag',
                  n_boot=200, seed=0):
    """在 [lam_min, lam_max] 区间拟合外推参数 (l1, a1, λ₀)。

    用 Nelder–Mead 最小化加权 χ²：
    ``cost = (model − mean)ᵀ C⁻¹ (model − mean) / N_λ``，其中 ``model =
    l1·λ^{−a1}·e^{−λ/λ0}``。拟合后额外用 Jacobian 与权重平方根检查
    参数可识别性，并验证权重矩阵半正定。

    Args:
        par_ini: (l1, a1, lambda0) 初值，3 个有限实数。
        lambda_range: (lam_min, lam_max)，闭区间且 ``lam_min <= lam_max``；
            只取区间内的数据节点（至少 4 个、且严格为正 λ）。
        lamb:  λ 一维数组（GeV 无量纲 λ，注意不是 fm 的 z）。
        hR_data: hR(λ)，形状 ``(nλ,)`` 或 ``(nλ, nboot)``；必须实数且有限
            （复数会抛错，须拆通道）。非区间节点被掩码掉但形状需与 lamb 等长。
        cov_kind: ``'diag'``（默认）：用逐 λ 样本标准差作对角权重，要求
            二维样本输入且每个 λ 的 std 为有限正数；``'boot'``：用
            ``_zr.boot_covariance(hR_sel, n_rep=n_boot, seed=seed)`` 构造
            全协方差，检查秩 ≥3 后取 ``pinv`` 加权（防奇异）。
        n_boot: bootstrap 重采样次数（仅 cov_kind='boot'）。
        seed: 可复现随机种子（仅 cov_kind='boot'）。

    Returns:
        ndarray, shape (3,)：拟合参数 ``(l1, a1, lambda0)``；已确认
        ``lambda0 > 0`` 与有限值。

    Raises:
        ValueError: 输入形状/有限性非法；区间内节点不足 4；hR 含复数或
            非有限；hR_data 为 1D 却请求 ``cov_kind='boot'``；样本轴 <2；
            对角方差非正；boot 协方差秩 <3；优化失败/非有限/λ0≤0；
            权重矩阵非半正定；Jacobian 平方根矩阵秩不足。

    Notes:
        - 一维 ``hR_data`` 时协方差权重为单位阵（不论 diag/boot；
          boot 对一维直接报错，diag 直接单位权重）。
        - 最终 Jacobian 列分别为 ``∂/∂l1 = base``、
          ``∂/∂a1 = −ln(λ)·l1·base``、``∂/∂λ0 = l1·base·λ/λ0²``；
          用对称化权重平方根检查 ``rank(sqrtW·J)≥3``，防止退化参数组合。
        - 优化器选项 ``maxiter=5000, xatol=1e-6``；不返回 χ² 或协方差。
    """
    lamb = np.asarray(lamb, dtype=float)
    if lamb.ndim != 1 or not np.isfinite(lamb).all():
        raise ValueError("lamb 必须是一维有限数组")
    if len(lambda_range) != 2:
        raise ValueError("lambda_range 必须是 (lam_min, lam_max)")
    lam_min, lam_max = (float(value) for value in lambda_range)
    if not np.isfinite(lam_min) or not np.isfinite(lam_max) or lam_min > lam_max:
        raise ValueError("lambda_range 必须有限且 lam_min <= lam_max")
    mask = (lamb >= lam_min) & (lamb <= lam_max)
    lamb_sel = lamb[mask]
    if lamb_sel.size < 4:
        raise ValueError("fit_hR_lambda 至少需要 4 个 λ 节点")
    if np.any(lamb_sel <= 0.0):
        raise ValueError("fit_hR_lambda 的拟合节点必须为正 λ")
    hR_raw = np.asarray(hR_data)
    if np.iscomplexobj(hR_raw):
        raise ValueError(
            "fit_hR_lambda requires real-valued hR_data; "
            "complex channels must be fitted separately")
    hR_sel = np.asarray(hR_raw, dtype=float)[mask]
    if hR_sel.ndim not in (1, 2) or hR_sel.shape[0] != lamb_sel.size:
        raise ValueError("hR_data 必须与 lamb 等长，形状为 (nλ,) 或 (nλ,nsample)")
    if not np.isfinite(hR_sel).all():
        raise ValueError("hR_data 必须全部有限")

    if cov_kind not in ('diag', 'boot'):
        raise ValueError(f"未知 cov_kind: {cov_kind}")
    if hR_sel.ndim > 1:
        if hR_sel.shape[1] < 2:
            raise ValueError("hR_data 样本轴至少需要 2 个 replica")
        data_mean = hR_sel.mean(axis=1)
        if cov_kind == 'boot':
            from ._zr import boot_covariance
            covariance = boot_covariance(hR_sel, n_rep=n_boot, seed=seed)
            if (not np.isfinite(covariance).all()
                    or np.linalg.matrix_rank(covariance) < 3):
                raise ValueError("bootstrap 协方差秩不足以识别 3 个参数")
            c_inv = np.linalg.pinv(covariance)
        else:
            std = hR_sel.std(axis=1, ddof=1)
            if not np.isfinite(std).all() or np.any(std <= 0.0):
                raise ValueError("diag 协方差要求每个 λ 的正有限样本方差")
            c_inv = np.diag(1.0 / std ** 2)
    else:
        if cov_kind == 'boot':
            raise ValueError("cov_kind='boot' 需要逐样本二维输入 (nz, nsample)")
        data_mean = hR_sel
        c_inv = np.eye(lamb_sel.size)

    par_ini = np.asarray(par_ini, dtype=float)
    if par_ini.shape != (3,) or not np.isfinite(par_ini).all():
        raise ValueError("par_ini 必须是 3 个有限实数")

    def cost(par):
        """加权 χ²/N_λ：模型与均值差经协方差逆加权（供 Nelder–Mead 最小化）。"""
        l1_, a1_, lambda0_ = par
        th = hR_lambda_fit_form(lamb_sel, l1_, a1_, lambda0_)
        del_h = th - data_mean
        return del_h @ c_inv @ del_h / len(lamb_sel)

    from scipy.optimize import minimize
    res = minimize(cost, par_ini, method='Nelder-Mead',
                   options={'maxiter': 5000, 'xatol': 1e-6})
    if (not res.success or not np.isfinite(res.fun)
            or not np.isfinite(res.x).all() or res.x[2] <= 0.0):
        raise ValueError(f"fit_hR_lambda 优化失败: {res.message}")
    l1_fit, a1_fit, lambda0_fit = res.x
    base = lamb_sel ** (-a1_fit) * np.exp(-lamb_sel / lambda0_fit)
    jacobian = np.column_stack((
        base,
        -np.log(lamb_sel) * l1_fit * base,
        l1_fit * base * lamb_sel / lambda0_fit ** 2.0,
    ))
    eigenvalues, eigenvectors = np.linalg.eigh((c_inv + c_inv.T) / 2.0)
    if np.any(eigenvalues < -1e-10 * max(eigenvalues[-1], 1.0)):
        raise ValueError("fit_hR_lambda 协方差权重不是半正定")
    square_root = (
        np.sqrt(np.maximum(eigenvalues, 0.0))[:, None] * eigenvectors.T)
    if np.linalg.matrix_rank(square_root @ jacobian) < 3:
        raise ValueError("fit_hR_lambda 模型 Jacobian 秩不足以识别 3 个参数")
    return res.x


def hR_lambda(lambda_, Pz_, lambda_extra_, l1_fit_, a1_fit_, lambda0_fit_,
              zs, z_data, hR_pz, hR_0, zr_fit, conf,
              allow_extrapolation=False):
    """插值 + 外推拼接的 hR(λ)：λ ≤ λ_extra 用插值，否则用外推尾巴。

    Pz_: 格点单位动量（内部经 pz_to_gev 转换为 GeV，与 zengch 原版一致）。

    Args:
        lambda_: 标量或数组，目标 λ 网格。
        Pz_, zs, z_data, hR_pz, hR_0, zr_fit, conf: 转交 :func:`hR_z_Pz`
            构造 ``lambda_data`` 与数据 hR。
        lambda_extra_: 拼接点 λ_extra，有限非负；插值区 ``λ ≤ λ_extra``，
            之外用 ``hR_lambda_fit_form(λ, l1_fit_, a1_fit_, lambda0_fit_)``。
        l1_fit_, a1_fit_, lambda0_fit_: 外推参数（来自 ``fit_hR_lambda``）。
        allow_extrapolation: 布尔（默认 False）。False 时对超出实测最大
            λ ``lambda_data[-1]`` 的目标返回 NaN；标量超界也直接 NaN。True 时
            线性插值使用 ``fill_value='extrapolate'``，但仍仅对
            ``λ > lambda_extra`` 切换到解析尾巴。

    Returns:
        标量输入的 float/数组标量；数组输入返回与 ``lambda_`` 同形的数组；
        非 allow 时超出实测支撑的位置置 NaN。

    Raises:
        ValueError: allow_extrapolation 非布尔；``lambda_data`` 非一维有限
            严格递增（说明 z_data 顺序须单调）；``lambda_extra_`` 非有限
            非负；非 allow 且 ``lambda_extra_ > lambda_data[-1]``。

    Notes:
        - 插值基于 ``scipy.interpolate.interp1d(kind='linear', axis=0)``，
          对二维 hR_data 逐样本列同时插值。
        - 标量路径返回 Python float（或 NumPy 标量）；数组路径使用副本，
          避免就地修改 interp 结果。
        - 决定是否外推的位置只看 ``lambda_ > lambda_extra``（不是实测上界）；
          对 ``λ`` 在 ``(lambda_data[-1], λ_extra]`` 且非 allow 时，interp
          会返回 NaN（因为 bounds_error=False 且 fill_value=NaN）。
    """
    if not isinstance(allow_extrapolation, (bool, np.bool_)):
        raise ValueError("allow_extrapolation 必须是布尔值")
    allow_extrapolation = bool(allow_extrapolation)
    lambda_data, hR_data = hR_z_Pz(z_data, Pz_, hR_pz, hR_0, zs, zr_fit, conf)
    if (lambda_data.ndim != 1 or lambda_data.size == 0
            or not np.isfinite(lambda_data).all()
            or np.any(np.diff(lambda_data) <= 0.0)):
        raise ValueError("lambda_data 必须是非空、有限且严格递增的一维数组")
    try:
        lambda_extra = float(lambda_extra_)
    except (TypeError, ValueError) as exc:
        raise ValueError("lambda_extra_ 必须是有限非负标量") from exc
    if not np.isfinite(lambda_extra) or lambda_extra < 0.0:
        raise ValueError("lambda_extra_ 必须是有限非负标量")
    if not allow_extrapolation and lambda_extra > float(lambda_data[-1]):
        raise ValueError(
            "lambda_extra_ 超过实测 lambda 支撑；显式允许外推才能继续")

    from scipy.interpolate import interp1d
    interp = interp1d(lambda_data, hR_data, kind='linear', axis=0,
                      bounds_error=False,
                      fill_value='extrapolate' if allow_extrapolation else np.nan)

    if np.ndim(lambda_) == 0:
        lambda_scalar = float(lambda_)
        if not allow_extrapolation and lambda_scalar > float(lambda_data[-1]):
            return np.nan
        if lambda_scalar <= lambda_extra:
            return interp(lambda_)
        return hR_lambda_fit_form(
            lambda_, l1_fit_, a1_fit_, lambda0_fit_)

    lambda_array = np.asarray(lambda_)
    result = np.asarray(interp(lambda_array))
    tail = lambda_array > lambda_extra
    if np.any(tail):
        result = np.array(result, copy=True)
        result[tail] = hR_lambda_fit_form(
            lambda_array[tail], l1_fit_, a1_fit_, lambda0_fit_)
    if not allow_extrapolation:
        result = np.array(result, copy=True)
        result[lambda_array > float(lambda_data[-1])] = np.nan
    return result


def hR_x(x_, Pz_, lambda_extra_, l1_fit_, a1_fit_, lambda0_fit_,
         zs, z_data, hR_pz, hR_0, zr_fit, conf, transform='cos',
         tail_model='none', tail_params=None, return_metadata=False):
    """傅里叶变换 → 准 PDF，并显式声明实/复通道约定与尾部处理。

    ``transform='cos'`` 只接受实数 hR，执行偶 cos 变换：
    ``(1/pi) ∫_0^L cos(xλ) hR(λ) dλ``。
    ``transform='hermitian'`` 接受实或复 hR，并对复 Hermitian 延拓
    ``h(-λ)=h(λ)^*`` 使用
    ``(1/pi) ∫_0^L [cos(xλ) Re hR + sin(xλ) Im hR] dλ``。

    ``tail_model`` 决定 ``λ > λ_max`` 的处理——这是当前生产链的真空缺：
    上游 ``fit_hR_lambda`` 已经把尾形 ``l₁λ^{−a₁}e^{−λ/λ₀}`` 拟好参数，
    但截断在 ``λ_max = z_data[-1]·P_z`` 时整段丢掉，截断误差无法量化。

    - ``'none'``（默认）：与历史行为逐位一致，只积到 ``λ_max``。
    - ``'power_exp'``：把**已拟合的** ``l1_fit_/a1_fit_/lambda0_fit_`` 从
      ``λ_max`` 积到 ∞ 并加上（Gauss–Laguerre）。这就是同一尾部模型的自洽
      补全，因此是当前生产路径的可量化截断误差。
    - ``'la_nla'``：改用长距渐近尾 ``(C+B/λ)e^{−ηλ}`` 的解析闭式
      （``E₁``），由 ``tail_params=(C, B, eta)`` 提供；``C``、``B`` 可为复数，
      实/虚部各带自己的幅度，``transform='hermitian'`` 时 cos 与 sin 通道都补。

    ``return_metadata=True`` 时返回 ``(out, metadata)``，metadata 记录尾部模型、
    补上的量级与所用参数，便于把截断系统误差写进报告。

    Args:
        x_: x 目标网格（数组或可广播为数组；用于构造 cos/sin 外积）。
        Pz_, lambda_extra_, l1_fit_, a1_fit_, lambda0_fit_, zs, z_data,
        hR_pz, hR_0, zr_fit, conf: 与 :func:`hR_z_Pz`/:func:`hR_lambda` 同义。
        transform: ``'cos'`` 或 ``'hermitian'``。
        tail_model: ``'none'`` / ``'power_exp'`` / ``'la_nla'``。
        tail_params: ``'la_nla'`` 时为 ``(C, B, eta)``（长度 3，C/B 可为复）。
        return_metadata: 为 True 返回 ``(out, metadata)``。

    Returns:
        ``out``：``x_`` × 样本的积分结果（输入无样本轴时为一维 x 数组）。
        dtype 由输入 ``hR_pz/hR_0/zr_fit`` 的 result_type 决定：输入为复
        则保留 complex（complex64/complex128），否则 float64；尾部
        ``la_nla`` 复分量加入时按 NumPy 规则提升。
        维度规则：若 ``hr`` 为二维 (nλ,nboot)，逐列积分得 ``(len(x_), nboot)``；
        否则 ``(len(x_),)``。``return_metadata=True`` 时为
        ``(out, metadata_dict)``。

    Raises:
        ValueError: transform 或 tail_model 非法；``transform='cos'`` 遇到
            显著复虚部（阈值 ``1e-12·max(1, max|Re|)``）；``'la_nla'`` 的
            ``tail_params`` 缺失或长度≠3；下游 ``hR_z_Pz``/外推函数报错。

    Notes:
        - 数值积分采用 ``n=4096`` 均匀 λ 节点与固定左端梯形增量
          ``dlam = λ[1]−λ[0]``，归一 ``1/π``；这对应历史实现且被冻结契约锁定，
          不要改成变步长或不一致的归一（注意 ``_tmdextract.quasi_tmd_pdf``
          则用标准梯形权重与 1/(2πPz) 归一）。
        - 默认 ``tail_model='none'`` 时输出与历史（stab56）逐位一致：尾部
          不补、``tail_piece=None``，metadata 的 tail 键为 None。
        - ``'power_exp'`` 调 ``_tail.power_exp_tail_fourier(x, l1, a1, λ0,
          lambda_max)``；``'la_nla'`` 分别求 cos/sin 分量后以 ``cos + 1j·sin``
          合并加入（因此 cos 模式只用 cos_piece，hermitian 模式同时加两项）。
        - metadata 键：``transform/lambda_max/lambda_extra/tail_model/
          tail_applied/tail_max_abs/tail_relative_to_cut/tail_parameters``；
          其中 ``tail_relative_to_cut`` 用补全后的 ``out`（含 tail）与
          ``out−tail``（截断主体）比较，主体幅度下限保护 1e-30。
        - 输入 dtype 由 ``hR_pz/hR_0/zr_fit`` 的 result_type 决定输出；
          若全实数则输出 float64，除非输入本身为复数（保持 complex）。
    """
    if transform not in ('cos', 'hermitian'):
        raise ValueError("transform 必须是 'cos' 或 'hermitian'")
    if tail_model not in ('none', 'power_exp', 'la_nla'):
        raise ValueError(
            "tail_model 必须是 'none'、'power_exp' 或 'la_nla'")
    lambda_data, _ = hR_z_Pz(
        z_data, Pz_, hR_pz, hR_0, zs, zr_fit, conf)
    lambda_max = float(lambda_data[-1])
    lambda_extra = min(float(lambda_extra_), lambda_max)
    n = 4096
    lam = np.linspace(0.0, lambda_max, n)
    dlam = lam[1] - lam[0]

    hr = hR_lambda(lam, Pz_, lambda_extra, l1_fit_, a1_fit_, lambda0_fit_,
                   zs, z_data, hR_pz, hR_0, zr_fit, conf,
                   allow_extrapolation=False)
    input_dtype = np.result_type(
        np.asarray(hR_pz).dtype,
        np.asarray(hR_0).dtype,
        np.asarray(zr_fit).dtype,
    )
    if transform == 'cos' and np.iscomplexobj(hr):
        scale = max(1.0, float(np.max(np.abs(hr.real))))
        if float(np.max(np.abs(hr.imag))) > 1.0e-12 * scale:
            raise ValueError(
                "hR_x(transform='cos') 不接受显著复虚部；"
                "Hermitian 数据请显式选择 transform='hermitian'")
    out_dtype = (
        input_dtype if np.issubdtype(input_dtype, np.complexfloating)
        else np.float64)
    cosine = np.cos(np.outer(x_, lam).T)
    sine = None if transform == 'cos' else np.sin(np.outer(x_, lam).T)
    if hr.ndim > 1:
        out = np.empty(
            (len(x_), hr.shape[1]),
            dtype=out_dtype)
        for j in range(hr.shape[1]):
            if transform == 'cos':
                out[:, j] = (1.0 / pi) * dlam * (
                    hr[:, j] @ cosine)
            else:
                out[:, j] = (1.0 / pi) * dlam * (
                    hr[:, j].real @ cosine + hr[:, j].imag @ sine)
    elif transform == 'cos':
        out = (1.0 / pi) * dlam * (hr @ cosine)
    else:
        out = (1.0 / pi) * dlam * (
            hr.real @ cosine + hr.imag @ sine)
    out = np.asarray(out, dtype=out_dtype)

    tail_piece = None
    if tail_model != 'none':
        from ._tail import analytic_tail_fourier, power_exp_tail_fourier

        x_values = np.asarray(x_, dtype=float)
        if tail_model == 'power_exp':
            tail_piece = power_exp_tail_fourier(
                x_values, l1_fit_, a1_fit_, lambda0_fit_, lambda_max)
        else:
            if tail_params is None or len(tuple(tail_params)) != 3:
                raise ValueError(
                    "tail_model='la_nla' 需要 tail_params=(C, B, eta)")
            C, B, eta = tail_params
            cos_piece = analytic_tail_fourier(
                x_values, C, B, eta, lambda_max, channel='cos')
            if transform == 'cos':
                tail_piece = cos_piece
            else:
                sin_piece = analytic_tail_fourier(
                    x_values, C, B, eta, lambda_max, channel='sin')
                tail_piece = np.asarray(cos_piece) + 1j * np.asarray(sin_piece)
        tail_piece = np.asarray(tail_piece)
        if out.ndim > 1 and tail_piece.ndim == 1:
            tail_piece = tail_piece[:, None]
        out = out + tail_piece
    if not return_metadata:
        return out
    metadata = {
        "transform": transform,
        "lambda_max": lambda_max,
        "lambda_extra": float(lambda_extra),
        "tail_model": tail_model,
        "tail_applied": tail_piece is not None,
        "tail_max_abs": (
            None if tail_piece is None
            else float(np.max(np.abs(tail_piece), initial=0.0))),
        "tail_relative_to_cut": (
            None if tail_piece is None
            else float(np.max(np.abs(tail_piece), initial=0.0) / max(
                float(np.max(np.abs(out - tail_piece), initial=0.0)), 1.0e-30))),
        "tail_parameters": (
            None if tail_model == 'none' else
            ([float(l1_fit_), float(a1_fit_), float(lambda0_fit_)]
             if tail_model == 'power_exp'
             else [complex(value) for value in tuple(tail_params)])),
    }
    return out, metadata
