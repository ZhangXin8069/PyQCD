"""
NLO 匹配：准 PDF → 光锥 PDF（移植 zengch matching.py / matching_cc.py 核心逻辑）。

本模块在 PyQCD 物理链中的定位
----------------------------
本模块是准 PDF → 光锥 PDF 的**一圈 LaMET 匹配核实现**（gluon-in-gluon 与
gluon-in-quark 投影核）及 ratio-scheme 胶子匹配核，位于 ``_hybrid.hR_x``
（坐标空间准 PDF）与连续极限外推/物理分析之间。它只提供匹配核及离散
算法，不读取数据；被 ``_tmdextract.tmd_matching_hybrid`` 复用
``_matching_matrix``/``_matching_kernels``/``_validate_uniform_grid``。
两圈匹配核 g^(2)(ξ) 不在本库：已吸收材料只给有限转换系数 D_Γ、C₀ 与
胶子端点 U/H/P；两圈入口仅限 ``_gradient_flow_quasi.match_one`` 的端点
与 ``_nnlo`` 的局域归一化，不要把一圈近似冒充两圈。

物理公式与约定
--------------
胶子单圈匹配核（LO 非定域算符 → NLO 光锥 PDF）：
    g_1 (ξ<0)、g_2 (0<ξ<1)、g_3 (ξ>1) 与 g_0（Si 函数 + λ_s 截断项）。
    hR_PDF = hR_0 − (α_s C_A/2π)·K·hR_0，其中 K 使用显式
    plus-subtraction；固定一圈阶数不通过矩阵逆引入高阶项。

离散实现：
    (K f)(x) = ∫ dξ [ R(ξ, |x/ξ|P_z) f(x/ξ)/|ξ| − R(ξ, |x|P_z) f(x) ]，
其中 R = g_0 + g_1/g_2/g_3 按 ξ 分区（ξ<0 / 0<ξ<1 / ξ>1），积分用
plus 处方在 y=x 处做减除；``_matching_matrix`` 返回 ``K`` 矩阵，
``hR_PDF`` 只做一次 ``h − (α_s C_A/2π) K h``，不反演矩阵。
坐标 x 与 y 网格必须有限、严格递增、均匀、含 ≥2 节点且无精确零点；
``mu_`` 单位 GeV、``lambda_s`` 为无量纲截断（由 fm 的 ``lambda_s_fm``
乘 Pz 得到）；耦合口径为真耦合 α_s（默认由 ``A_s_run(mu)*4π`` 还原）。

matching_cc.py 的 ``C_gluon_ratio`` 为协变组合（ratio 方案）匹配核，
用于梯度流重整化矩阵元的匹配（TMD 情形需 b_⊥ 依赖，见 _tmd.py）。

公开 API 一览
-------------
- ``Si(x_)``：正弦积分函数 Si(x)（SciPy ``sici`` 的实部）。
- ``_validate_uniform_grid(grid, name)``：均匀严格递增无零网格校验（私有）。
- ``_matching_kernels(cxi, y_matr, Pz_GeV, mu_, lambda_s)``：分区匹配核值。
- ``_linear_interpolation_weights(grid, target)``：网格线性插值索引/权重。
- ``_matching_quadrature(limit, order, extra=())``：分段 Gauss–Legendre 节点。
- ``_matching_matrix(y_grid, x_grid, pz_gev, mu, lambda_s, ...)``：离散 K 矩阵。
- ``hR_PDF(xx, Pz_, conf, hR_tilde_data, mu_=2.0, lambda_s_fm=0.3,
  alpha_s=None, return_metadata=False)``：一圈 plus-subtraction 匹配入口。
- ``C(ksi, m, r, alpha_s=0.296, cf=None)``：比值方案夸克匹配核（三分区）。
- ``C_gluon_ratio(ksi, m, r, alpha_s=0.296)``：胶子 ratio 方案匹配核。

数据流 / 上下游依赖
-------------------
- 上游：``numpy``、``scipy.special.sici``、``_const.CA/CF/pi``、
  ``_ensembles.fm_to_GeV/pz_to_gev``、``_const.A_s``（经 ``A_s_run``）。
- 下游：``_tmdextract`` 导入内部矩阵/核/网格校验；TMD 工作流与契约测试
  调用 ``hR_PDF``/``C_gluon_ratio``；``__init__`` re-export 公开接口。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> matched, meta = hR_PDF(x_grid, Pz=4, conf='L24x72',
...                        hR_tilde_data=h_quasi, mu_=2.0,
...                        lambda_s_fm=0.3, return_metadata=True)
>>> matched.shape == h_quasi.shape; meta['order'] == 'one_loop'

注意事项 / 设计边界
-------------------
- 默认耦合路径 ``alpha_s=None`` 使用 ``A_s_run(mu)*4*pi``（一圈跑动）；
  显式传 ``alpha_s`` 时校验有限非负（拒 bool），并在 metadata 标
  ``alpha_s_source``。全链（端点/归一化/匹配）应传同一 α_s。
- ``C`` 与 ``C_gluon_ratio`` 保留历史默认 ``alpha_s=0.296``；``C`` 的
  ``cf=None`` 默认回退 ``_const.CF``（修复原版未定义全局 Cf 的 bug）。
  ``C_gluon_ratio`` 三分区 + ``5/6·Si`` 项，固定 CA=3。
- ``matching_cc.py`` 的核形式与统一论文 ``unpolar_c`` 核相差精确因子 2，
  与旧 arXiv 式相比在 0<ξ<1 多 ``2(1−ξ)(1+ξ²)``；历史差异被契约逐区锁定，
  请勿随意“统一”这两套核。
- 所有匹配核返回**不含** δ(1−ξ) 与 plus 减除的括号内函数值；plus 处方由
  ``_matching_matrix`` 的固定 ``x`` 减除项实现。
- ``hR_PDF`` 明确声明仅一圈（``order='one_loop'``、
  ``two_loop_kernel='unavailable'``、``physical_acceptance=False``）。
"""
from __future__ import annotations

import numpy as np
from scipy.special import sici

from ._const import CA, pi
from ._ensembles import fm_to_GeV, pz_to_gev


def _validate_uniform_grid(grid, name):
    """校验并返回一维、有限、严格递增、等间距的实数网格。

    参数
    ----
    grid : array_like
        待校验网格；复数数组直接拒绝。
    name : str
        错误信息中的字段名。

    返回
    ----
    ndarray (float64, 1D)，长度 ≥2。例如 x/y 匹配网格须无精确零节点
    （``np.any(values == 0.0)`` 即拒绝，避免 ``matching`` 核的 1/ξ 奇点）。

    异常
    ----
    ValueError: 非实数；非一维或节点 <2；含非有限值；含精确 0；
        非严格递增（diff≤0）；或相邻间距不满足
        ``np.allclose(spacing, spacing[0], rtol=1e-10, atol=1e-14)``。
    """
    raw = np.asarray(grid)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    values = np.asarray(raw, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(f"{name} must be a one-dimensional grid with >= 2 nodes")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    if np.any(values == 0.0):
        raise ValueError(
            f"{name} contains an exact zero node; use an avoid-zero grid")
    spacing = np.diff(values)
    if np.any(spacing <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    if not np.allclose(
            spacing, spacing[0], rtol=1.0e-10, atol=1.0e-14):
        raise ValueError(f"{name} must be uniformly spaced")
    return values


def Si(x_):
    """正弦积分函数 Si(x)。

    定义 ``Si(x) = ∫_0^x sin(t)/t dt``（奇函数）；内部调用
    ``scipy.special.sici(x)[0]``。参数可为实数标量或 NumPy 数组（可广播），
    返回同形数组/标量。用于各匹配核中 ``g_0`` 与 ratio 核的截断 Si 项；
    x 为复数时 SciPy 也支持复值 Si（sici 复返回），本模块不额外限制。
    """
    return sici(x_)[0]


def _matching_kernels(cxi, y_matr, Pz_GeV, mu_, lambda_s):
    """按 ξ=x/y 分区计算匹配核 g_xy（g_0 + 对应分区的 g_1/g_2/g_3）。

    参数
    ----
    cxi, y_matr : ndarray
        同形数组：ξ = x/y 与 y 的物理值（|y| 多处出现）；本函数按
        ``cxi<0``、``0<cxi<1``、``cxi>1`` 三个掩码分区计算。
    Pz_GeV : float
        纵向动量（GeV）。
    mu_ : float
        匹配标度（GeV）。
    lambda_s : float
        大 λ 截断（无量纲，单位同 λ=P_z·z）；用于 ``g_0`` 中的
        ``Si((1−ξ)|y|λ_s)`` 项。

    返回
    ----
    ndarray 同 cxi 形状的匹配核值（float64），ξ=0 或 1 处保持
    未赋值（由调用方网格/掩码避免或结果 NaN）。

    核函数组成
    ----------
    ``g_0(ξ,y) = (5/6)[−1/|1−ξ| + 2·Si((1−ξ)|y|λ_s)/(π(1−ξ))]`` 为所有
    分区共同的 plus 截断项；``g_1``（ξ<0）与 ``g_3``（ξ>1）为共线 log
    + 多项式，``g_2``（0<ξ<1）为含 ``ln(μ²/(4y²Pz²)) + ln(ξ(1−ξ))`` 的
    中间区公式。注意 ``g_1/g_3`` 中分母 ``(1−ξ)`` 在 ξ=1 奇点，但掩码
    按严格 <、> 分区，0<ξ<1 用 g_2；ξ<0/ξ>1 各有自己的对数分支。
    """
    def g_1(xi_, y_):
        """ξ<0 分区匹配核：共线对数 + 三次多项式修正。"""
        return (-2.0 * (1.0 - xi_ + xi_ ** 2.0) ** 2.0 / (1.0 - xi_)
                * np.log(xi_ / (xi_ - 1.0))
                - (11.0 - 28.0 * xi_ + 18.0 * xi_ ** 2.0 - 12.0 * xi_ ** 3.0)
                / (6.0 * (1.0 - xi_)))

    def g_2(xi_, y_):
        """0<ξ<1 分区匹配核：含 μ/(yPz) 与 ξ(1−ξ) 对数及四次多项式。"""
        res = (2.0 * (1.0 - xi_ + xi_ ** 2.0) ** 2.0 / (1.0 - xi_)
               * (-np.log(mu_ ** 2.0 / (4.0 * y_ ** 2.0 * Pz_GeV ** 2.0))
                  + np.log(xi_ * (1.0 - xi_))))
        res -= ((15.0 - 56.0 * xi_ + 102.0 * xi_ ** 2.0
                 - 96.0 * xi_ ** 3.0 + 48.0 * xi_ ** 4.0)
                / (6.0 * (1.0 - xi_)))
        return res

    def g_3(xi_, y_):
        """ξ>1 分区匹配核：与 g_1 同形但对数/多项式符号相反。"""
        return (2.0 * (1.0 - xi_ + xi_ ** 2.0) ** 2.0 / (1.0 - xi_)
                * np.log(xi_ / (xi_ - 1.0))
                + (11.0 - 28.0 * xi_ + 18.0 * xi_ ** 2.0 - 12.0 * xi_ ** 3.0)
                / (6.0 * (1.0 - xi_)))

    def g_0(xi_, y_):
        """全分区共有的 plus 截断项：5/6[−1/|1−ξ| + 2 Si/(π(1−ξ))]。"""
        return (5.0 / 6.0 * (-1.0 / np.abs(1.0 - xi_)
                             + 2.0 * Si(((1.0 - xi_) * np.abs(y_) * lambda_s))
                             / (pi * (1.0 - xi_))))

    mask_1 = (cxi < 0)
    mask_2 = (0 < cxi) & (cxi < 1)
    mask_3 = (cxi > 1)

    g_xy = np.zeros_like(cxi)
    g_xy[mask_1] = g_0(cxi[mask_1], y_matr[mask_1]) + g_1(
        cxi[mask_1], y_matr[mask_1])
    g_xy[mask_2] = g_0(cxi[mask_2], y_matr[mask_2]) + g_2(cxi[mask_2], y_matr[mask_2])
    g_xy[mask_3] = g_0(cxi[mask_3], y_matr[mask_3]) + g_3(cxi[mask_3], y_matr[mask_3])
    return g_xy


def _linear_interpolation_weights(grid, target):
    """计算 target 在网格 grid 上的线性插值括号索引、权重与支撑掩码。

    返回 ``(left, 1−w_right, w_right, valid)``：
    - ``left``：每个 target 左端点索引（clip 到 ``[0, n−2]``）；
    - 权重按 ``w_right = (target − grid[left]) / (grid[left+1] − grid[left])``；
    - ``valid``：target 是否落在闭区间 ``[grid[0], grid[-1]]``。
    越界点仍给出夹紧到边界的插值索引（供调用方仅对 valid 部分写入），
    不会抛错。grid 必须是一维 ≥2 节点；target 可为标量/数组（则返回 0d/同形）。
    """
    values = np.asarray(grid, dtype=float)
    targets = np.asarray(target, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("interpolation grid must be one-dimensional")
    left = np.searchsorted(values, targets, side="right") - 1
    left = np.clip(left, 0, len(values) - 2)
    weight_right = (
        (targets - values[left]) / (values[left + 1] - values[left]))
    valid = (targets >= values[0]) & (targets <= values[-1])
    return left, 1.0 - weight_right, weight_right, valid


def _matching_quadrature(limit, order, extra=()):
    """构造用于 plus 处的分段 Gauss–Legendre 求积节点与权重。

    ξ 积分区间 ``[−limit, limit]`` 先按一组固定断点切分：
    ``[−limit, limit, −10, −5, −2, −1, 0, 1, 2, 5, 10]``，并强制加入
    ``extra``（通常为 ``x/y[0]``、``x/y[-1]``）以及端点/奇点附近的细断点
    ``±1e-6, ±1e-4, ±1e-3, ±1e-2, ±0.05, ±0.1, ±0.25, ±0.5`` 与
    ``1±δ``。断点经裁剪到 ``[−limit, limit]`` 并去重后，每个子区间用
    n=order 点 Gauss–Legendre 高斯求积（变量变换到区间中心/半宽）；返回
    ravel 后的 ``(nodes, weights)`` 两个一维数组。

    参数
    ----
    limit : float
        积分半宽，必须 >0。
    order : int
        每个子区间的 Gauss–Legendre 阶数（至少 2）；默认调用处用 48。
    extra : iterable
        额外断点（如 y 网格端点比值），必须是可转 float 的标量。

    异常
    ----
    ValueError: ``limit<=0`` 或 ``order<2``。
    """
    if limit <= 0.0 or order < 2:
        raise ValueError("matching quadrature requires limit>0 and order>=2")
    bounds = [-limit, limit, -10.0, -5.0, -2.0, -1.0, 0.0,
              1.0, 2.0, 5.0, 10.0]
    bounds.extend(float(value) for value in extra)
    for delta in (1.0e-6, 1.0e-4, 1.0e-3, 1.0e-2, 0.05, 0.1, 0.25, 0.5):
        bounds.extend((-delta, delta, 1.0 - delta, 1.0 + delta))
    bounds = np.unique([
        value for value in bounds if -limit <= value <= limit])
    nodes, weights = np.polynomial.legendre.leggauss(order)
    left = bounds[:-1, None]
    right = bounds[1:, None]
    return (
        ((right - left) * nodes / 2.0 + (right + left) / 2.0).ravel(),
        ((right - left) * weights / 2.0).ravel(),
    )


def _matching_matrix(y_grid, x_grid, pz_gev, mu, lambda_s,
                     xi_max=50.0, quadrature_order=48):
    """Discrete ``K_xy`` with the reference plus subtraction at ``y=x``.

    ``K`` implements

        K f(x) = ∫ dξ [R(ξ,|x/ξ|Pz) f(x/ξ)/|ξ|
                       - R(ξ,|x|Pz) f(x)].

    It is applied as ``f = h - alpha_s C_A/(2π) K h`` at fixed one-loop
    order; no matrix inversion is taken.

    参数
    ----
    y_grid, x_grid : array_like
        均匀、严格递增、无零节点的实数网格（经 ``_validate_uniform_grid``）。
        ``x_grid`` 为目标 x 输出网格；``y_grid`` 为卷积被积函数网格
        （``tmd_matching_hybrid`` 中允许与 x 不同，但当前矩阵结构要求
        二者等维；若不等维，后续矩阵乘会形状失配）。
    pz_gev : float
        纵向动量，有限正数。
    mu : float
        匹配标度，有限正数。
    lambda_s : float
        大 λ 截断，有限非负。
    xi_max : float, 默认 50.0
        ξ 积分截断半宽（plus 处方减除也在同一积分域上做，二者必须一致
        才能使常数函数核积分为零）。
    quadrature_order : int, 默认 48
        每个分段区间 Gauss–Legendre 阶数。

    返回
    ----
    ndarray, shape ``(len(x_grid), len(y_grid))``，即离散 K 矩阵（float64）。
    构造时对每个 x 行在 ξ 节点上求 R(ξ, |x/ξ|Pz)，通过线性插值落到 y 网格
    的相邻节点（``np.add.at`` 累加），再在 y=x 处用固定 ξ 的
    ``−Σ w R(ξ, |x|Pz)`` 做 plus 减除（通过线性插值写入对应矩阵行）。

    异常
    ----
    ValueError: 网格非法；pz/mu/lambda_s 非有限或非正（lambda_s<0）；
        插值支撑不覆盖 x（输出 x 落在 y 网格外）或矩阵含非有限值。

    数值说明
    --------
    - ξ 分区掩码、插值权重与 1/|ξ| Jacobian 均在每个 x 行独立组装；
      所有贡献用 ``np.add.at`` 写入以正确处理重复索引（不同 ξ 节点可能
      落到同一 y 网格区间端点）。
    - 减除项在 ξ 全部求积节点上使用同一 ``|x|``（非随 ξ 变化），确保
      plus 定义的常数抵消；对固定一圈阶数，匹配是线性的一次作用。
    """
    x = _validate_uniform_grid(x_grid, "matching x grid")
    y = _validate_uniform_grid(y_grid, "matching y grid")
    pz_gev = float(pz_gev)
    mu = float(mu)
    lambda_s = float(lambda_s)
    if not np.isfinite(pz_gev) or pz_gev <= 0.0:
        raise ValueError("pz_gev must be finite and positive")
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("mu must be finite and positive")
    if not np.isfinite(lambda_s) or lambda_s < 0.0:
        raise ValueError("lambda_s must be finite and nonnegative")

    matrix = np.zeros((len(x), len(y)), dtype=float)
    for row, x_value in enumerate(x):
        xi, weights = _matching_quadrature(
            xi_max, quadrature_order,
            extra=(x_value / y[0], x_value / y[-1]))
        target = x_value / xi
        index, left_weight, right_weight, valid = (
            _linear_interpolation_weights(y, target))
        coefficient = (
            weights[valid]
            * _matching_kernels(
                xi[valid], target[valid], pz_gev, mu, lambda_s)
            / np.abs(xi[valid])
        )
        np.add.at(
            matrix[row], index[valid], coefficient * left_weight[valid])
        np.add.at(
            matrix[row], index[valid] + 1,
            coefficient * right_weight[valid])

        fixed = _matching_kernels(
            xi, np.full_like(xi, abs(x_value)), pz_gev, mu, lambda_s)
        subtraction = -float(np.sum(weights * fixed))
        centre, centre_left, centre_right, in_support = (
            _linear_interpolation_weights(y, np.array([x_value])))
        if not in_support[0]:
            raise ValueError("matching output lies outside y-grid support")
        matrix[row, centre[0]] += subtraction * centre_left[0]
        matrix[row, centre[0] + 1] += subtraction * centre_right[0]
    if not np.isfinite(matrix).all():
        raise ValueError("matching matrix contains non-finite values")
    return matrix


def hR_PDF(xx, Pz_, conf, hR_tilde_data, mu_=2.0, lambda_s_fm=0.3,
           alpha_s=None, return_metadata=False):
    """胶子准 PDF 的显式一圈 plus-subtraction 匹配。

    Args:
        xx: x 网格（含负值，向量；精确零节点不支持）
        Pz_: 格点单位动量
        conf: 系综名
        hR_tilde_data: hR(x) 数组（与 xx 同形）
        mu_: 匹配标度（GeV，默认 2.0）
        lambda_s_fm: 大 λ 截断（fm，默认 0.3）
        alpha_s: 可选显式固定耦合。生产链要求端点转换、绝对归一化与匹配
            用同一个 ``α_s``；``None`` 回落 ``A_s_run(mu_)*4π``（历史路径）。
            与 :func:`~pyqcd.renorm._tmdextract.tmd_matching_hybrid` 的同名
            参数语义一致——此前本函数无此入口，同一条链上两处耦合可能不同源。
        return_metadata: 为 True 时返回 ``(matched, metadata)``。

    阶数缺口（明确声明，不用近似冒充）：本函数**只有一圈**核 ``g_0..g_3``。
    两圈 LaMET 匹配核 ``g^{(2)}(ξ)`` 不在已吸收的参考材料中——那批给的是有限
    转换系数 ``D_Γ``、短距 ``C₀``、胶子端点 ``U/H/P``。两圈的**端点**修正走
    :func:`~pyqcd.renorm._gradient_flow_quasi.match_one` 的
    ``endpoint_order=2``；两圈的**局域归一化**走 :func:`local_ratio_factor`。

    返回
    ----
    ndarray 或 ``(ndarray, dict)``：默认返回
    ``matched = hR_tilde_data − α_s C_A/(2π) · (K @ hR_tilde_data)``，
    形状与 ``xx`` 相同（float64；若输入含复数，矩阵乘会广播复数，但当前
    ``hR_tilde_data`` shape 校验与矩阵实数相乘可保持复数结果）。
    当 ``return_metadata=True`` 时返回 ``(matched, metadata_dict)``，
    含 order、kernel 描述、alpha_s/source、mu_GeV、Pz_GeV、lambda_s、
    ``two_loop_kernel='unavailable'`` 及原因、``two_loop_endpoint_hook``
    与 ``physical_acceptance=False``。

    异常
    ----
    ValueError: x 网格非均匀/含零/非严格递增/节点<2；``hR_tilde_data``
        形状与 ``xx`` 不同；显式 ``alpha_s`` 为布尔/非有限/负；下游矩阵
        构造校验失败（pz、mu 等）。

    数值约定
    --------
    - ``xx`` 必须均匀、严格递增且无精确零点（核在 ξ=0/1/1 附近有奇点，
      网格须避开），且 x 必须落在 y=xx 网格的插值支撑内。
    - ``Pz_GeV = pz_to_gev(Pz_, conf)``；``lambda_s = lambda_s_fm / fm_to_GeV
      * Pz_GeV``（由 fm 截断换算为无量纲 λ）。
    - 默认耦合 ``A_s_run(mu_)*4π`` 与 zengch 端 ``alpha_s=A_s*4π`` 对齐；
      不传 ``alpha_s`` 时未做端到端同源校验，报告应显式固定同一耦合。
    """
    xx = _validate_uniform_grid(xx, "matching x grid")
    hR_tilde_data = np.asarray(hR_tilde_data)
    if hR_tilde_data.shape != xx.shape:
        raise ValueError(
            f"hR_tilde_data shape {hR_tilde_data.shape} "
            f"does not match x grid {xx.shape}")

    if alpha_s is None:
        # A_s ≡ α_s/(4π)（zengch 惯例），×4π 还原真耦合。
        alpha_s = A_s_run(mu_) * 4.0 * pi
        alpha_s_source = "A_s_run(mu)*4*pi"
    else:
        if isinstance(alpha_s, (bool, np.bool_)):
            raise ValueError("alpha_s 必须是有限非负标量")
        try:
            alpha_s = float(alpha_s)
        except (TypeError, ValueError) as exc:
            raise ValueError("alpha_s 必须是有限非负标量") from exc
        if not np.isfinite(alpha_s) or alpha_s < 0.0:
            raise ValueError("alpha_s 必须是有限非负标量")
        alpha_s_source = "explicit_input"
    Pz_GeV = pz_to_gev(Pz_, conf)
    lambda_s = lambda_s_fm / fm_to_GeV * Pz_GeV

    yy = xx
    matrix = _matching_matrix(yy, xx, Pz_GeV, mu_, lambda_s)
    coupling = alpha_s * CA / (2.0 * pi)
    matched = hR_tilde_data - coupling * (matrix @ hR_tilde_data)
    if not return_metadata:
        return matched
    return matched, {
        "order": "one_loop",
        "matching_kernel": "g0_g1_g2_g3_with_plus_subtraction",
        "alpha_s": float(alpha_s),
        "alpha_s_source": alpha_s_source,
        "mu_GeV": float(mu_),
        "Pz_GeV": float(Pz_GeV),
        "lambda_s": float(lambda_s),
        "two_loop_kernel": "unavailable",
        "two_loop_kernel_reason": (
            "已吸收文献只给有限转换系数（D_Γ、C₀、胶子端点 U/H/P），"
            "未给两圈 LaMET 匹配核 g^(2)(ξ)；不以近似冒充"),
        "two_loop_endpoint_hook": "match_one(endpoint_order=2)",
        "physical_acceptance": False,
    }


def A_s_run(mu, Lambda_QCD=0.23, nf=3.0):
    """一圈跑动 ``A_s = α_s(mu)/(4π)`` 的延迟导入包装。

    延迟导入 ``_const.A_s`` 以避免模块初始化时的循环/导入顺序耦合；参数
    与返回值语义同 :func:`pyqcd.renorm._const.A_s`：``mu``/``Lambda_QCD``
    同单位（默认 GeV），返回无量纲 ``α_s/(4π)``；布尔/非有限/定义域外由
    ``A_s`` 抛 ``ValueError``。上层使用真耦合时须显式乘 ``4π``。
    """
    from ._const import A_s
    return A_s(mu, Lambda_QCD, nf)


# ═══════════════════════════════════════════════════════════════════
# ratio 方案胶子匹配核（matching_cc.py）
# ═══════════════════════════════════════════════════════════════════

def C(ksi, m, r, alpha_s=0.296, cf=None):
    """比值方案夸克匹配核（matching_cc.py 原版 C(ξ,m,r) 三分区）。

    ξ>1、0<ξ<1、ξ<0 三分区 + 共同 Si 项，α_s·C_F/(2π) 归一。
    原版全局 Cf 未定义（调用即 NameError），此处默认取 _const.CF；
    原版固定 α_s=0.296（源注释 #change!）。

    参数
    ----
    ksi : array_like | float
        动量分数比值 ξ；按 ``>1``、``(0,1)``、``<0`` 三分区计算，
        ξ=0 或 1 处按 errstate 产生 NaN/inf（不额外报错）。
    m : array_like | float
        动量尺度参数（原版定义 ``(|x|·Z_s·a·P_z)/ħc`` 类，GeV 或无量纲），
        只通过 ``m_abs = |m|`` 进入 Si 项 ``Si((1−ξ)|m|)``。
    r : array_like | float
        标度比（原版 ``μ/(|x|·P_z)``），仅中间区 ``ln(r²)`` 使用。
    alpha_s : float, 默认 0.296
        真耦合 α_s（内部再乘 ``cf/(2π)``）。
    cf : float | None, 默认 None
        夸克 Casimir；None 时取 ``_const.CF=4/3``。

    返回
    ----
    标量输入返回标量（``out[()]``），数组输入同广播形状；
    核值单位即耦合乘核函数（无量纲），分区共同加 ``3 Si(...)/(π(1−ξ))`` 项。

    实现说明
    --------
    - 三分区核函数 ``k_gt1/k_mid/k_neg`` 与原版 matching_cc 逐项一致，
      ``np.where`` 嵌套选择；除零用 ``np.errstate(divide='ignore',
      invalid='ignore')`` 抑制 NumPy 警告，使结果显式为 NaN/inf。
    - 未做输入有限性校验（保留原版数值行为）；调用方应保证有限。
    """
    from ._const import CF
    cf = CF if cf is None else cf
    ksi = np.asarray(ksi, dtype=float)
    m_abs = np.abs(np.asarray(m, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        k_gt1 = ((1.0 + ksi ** 2.0) / (1.0 - ksi) * np.log(ksi / (ksi - 1.0))
                 + 1.0)
        k_mid = ((1.0 + ksi ** 2.0) / (1.0 - ksi)
                 * (-np.log(r ** 2.0) + np.log(4.0 * ksi * (1.0 - ksi)) - 1.0)
                 + 1.0)
        k_neg = (-(1.0 + ksi ** 2.0) / (1.0 - ksi) * np.log(-ksi / (1.0 - ksi))
                 - 1.0)
        si_term = 3.0 * Si((1.0 - ksi) * m_abs) / (np.pi * (1.0 - ksi))
        ker = np.where(ksi > 1.0, k_gt1,
                       np.where((ksi > 0.0) & (ksi < 1.0), k_mid,
                                np.where(ksi < 0.0, k_neg, np.nan))) + si_term
    out = alpha_s * cf * ker / (2.0 * np.pi)
    return out[()] if np.ndim(out) == 0 else out


def C_gluon_ratio(ksi, m, r, alpha_s=0.296):
    """胶子 ratio 方案匹配核（协变组合，matching_cc.py 原版三分区+Si 项）。

    m: (|x|·Z_s·a·pz)/GeVfm，r: μ/(|x|·pz)；α_s·C_A/(2π) 归一，
    原版固定 α_s=0.296、C_A=3。三分区结构与 _matching_kernels 的
    g_1/g_2/g_3 同型，另加共同 5/6·(−1/|1−ξ|+2Si/π(1−ξ)) 截断项。

    参数
    ----
    ksi : array_like | float
        动量分数比值 ξ；按 ξ>1、0<ξ<1、ξ<0 选择三分区核（ξ=0/1 处按
        errstate 得 NaN/inf）。
    m : array_like | float
        截断参数（只取绝对值进 Si 项 ``Si((1−ξ)|m|)``）。
    r : array_like | float
        标度比 ``μ/(|x|·P_z)``；中间区使用 ``−ln(r²/4)+ln(ξ(1−ξ))``
        （与 ``ln(4ξ(1−ξ)/r²)`` 等价）。
    alpha_s : float, 默认 0.296
        真耦合 α_s；内部乘 ``CA/(2π)``（CA=3 写死）。

    返回
    ----
    标量或数组核值。三分区公式按 matching_cc 原版保留：与统一论文的
    ``unpolar_c`` 核存在精确因子 2 关系（契约 ``_gluon_matching_short_distance_contract``
    逐区锁定），并在所有分区加
    ``(5/6)(−1/|1−ξ| + 2 Si((1−ξ)|m|)/(π(1−ξ)))``。

    说明
    ----
    本函数用 ``np.errstate`` 抑制除零警告，不做 alpha_s 有限性检查；
    与 ``_matching_kernels`` 的关系见模块文档与契约测试（旧版公式差异
    在 0<ξ<1 多 ``2(1−ξ)(1+ξ²)`` 区域被锁定，不可随意替换）。
    """
    ksi = np.asarray(ksi, dtype=float)
    m_abs = np.abs(np.asarray(m, dtype=float))
    poly_hi = ((11.0 - 28.0 * ksi + 18.0 * ksi ** 2.0 - 12.0 * ksi ** 3.0)
               / (6.0 * (1.0 - ksi)))
    pref = 2.0 * (1.0 - ksi + ksi ** 2.0) ** 2.0 / (1.0 - ksi)
    poly_lo = ((15.0 - 56.0 * ksi + 102.0 * ksi ** 2.0
                - 96.0 * ksi ** 3.0 + 48.0 * ksi ** 4.0)
               / (6.0 * (1.0 - ksi)))
    with np.errstate(divide="ignore", invalid="ignore"):
        k_gt1 = pref * np.log(ksi / (ksi - 1.0)) + poly_hi
        k_mid = (pref * (-np.log(np.square(r) / 4.0)
                         + np.log(ksi * (1.0 - ksi))) - poly_lo)
        k_neg = -pref * np.log(ksi / (ksi - 1.0)) - poly_hi
        ker = np.where(ksi > 1.0, k_gt1,
                       np.where((ksi > 0.0) & (ksi < 1.0), k_mid,
                                np.where(ksi < 0.0, k_neg, np.nan)))
        ker = ker + 5.0 / 6.0 * (
            -1.0 / np.abs(1.0 - ksi)
            + 2.0 * Si((1.0 - ksi) * m_abs) / (np.pi * (1.0 - ksi)))
    out = alpha_s * CA * ker / (2.0 * np.pi)
    return out[()] if np.ndim(out) == 0 else out
