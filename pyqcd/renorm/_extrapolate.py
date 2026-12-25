"""
连续极限 / 物理点联合外推（移植 zengch fit_pz_a_extrapolatiing.py 核心逻辑）。

本模块在 PyQCD 重整化链中的定位
-------------------------------
这是 ``pyqcd.renorm`` 的**连续极限（a→0）与物理点（mπ→mπ,phys、L→∞）联合
外推层**：接收 ``_hybrid.hR_x`` 产出的不同格距 a、动量 P_z、π 质量 mπ 与
时间长度 L 下的准 PDF 数据，对每个固定 Bjorken x 拟合外推形式并给出
物理点/连续极限值及误差。它只做设计矩阵构造与线性最小二乘，不读取文件、
不依赖后端或外部数据路径；数据由调用方以 dict 列表提供。

物理背景与拟合公式
------------------
逐 x 联合外推 ansatz（8 参数线性模型）：
    f(x; a, Pz, mπ, L) = xg₀(x) + a²·f(x) + a⁴·l(x) + a²Pz²·h(x)
                         + d(x)/Pz² + b(x)/Pz + k(x)·(mπ² − mπ,phy²)
                         + c(x)·e^{−L·a·mπ}

其中：
- ``a`` 为格距（GeV⁻¹），``Pz`` 为物理动量（GeV，来自 ``_ensembles.pz_to_gev``），
  ``mπ`` 为 π 质量（GeV），``L`` 为空间格点数 N_l；
- ``mπ,phy = MPI_PHYSICAL = 0.135`` GeV；
- 设计行 ``[1, a², a⁴, a²Pz², 1/Pz², 1/Pz, mπ²−mπ,phy², e^{−L·a·mπ}]``
  与参数名 ``(xg0, fx, lx, hx, dx, bx, kx, cx)`` 一一对应；
- 目标输出是 ``x·g(x)``（即 ``xg0``），单位与输入准 PDF 一致，x 无量纲。

两种拟合路径（差异必须明示，不可混用）：
1. :func:`fit_hR_PDF_extrap`：全 8 参数无权重 ``np.linalg.lstsq``，误差由
   残差 χ²/dof 与 ``(AᵀA)⁻¹`` 对角元估计；要求设计满秩且数据自由度 >0。
2. :func:`fit_hR_PDF_extrap_boot`：bootstrap 样本路线。用全体样本协方差的
   Cholesky 白化做加权最小二乘；固定 lx/hx/bx/cx=0，仅 ``xg0/fx/dx/kx`` 四个
   参数自由（与 zengch Minuit fixed 约定一致）；逐样本重拟合得 ``xg0`` 误差带。
   协方差非正定或奇异时发出 ``RuntimeWarning`` 并回退单位阵权重。
两条路径共享输入校验与可识别性检查，但参数数与权重语义不同。

公开 API 一览
-------------
- ``hR_form(var, par)``：8 参数外推线性模型（与设计行逐项对应）。
- ``build_fit_data(conf_set, note_name_set, pz_set, loader)``：通过回调收集
  多系综拟合行 ``dict(x, hR, a, pz, mpi, L)``。
- ``fit_hR_PDF_extrap(rows, x_grid=None, fitter='lm', max_x=1.0)``：逐 x
  全参数加权/无权重拟合，返回 ``(x_grid, xg0, xg0_std)``。
- ``fit_hR_PDF_extrap_boot(rows, x_grid=None, max_x=1.0, return_samples=False)``：
  协方差白化 + 逐样本重拟合，返回均值/标准差（可选逐样本矩阵）。

数据流 / 上下游依赖
-------------------
- 上游：``_ensembles``（``a_len_set`` 等仅用于常规模块导入；
  实际行数据由调用方 loader 提供）；``numpy`` 与 ``scipy``（仅
  ``fit_hR_PDF_extrap_boot`` 通过 ``numpy`` 线性代数与 warning）。
- 下游：``pyqcd.pipeline``/TMD-PDF 工作流在连续极限步骤调用；``__init__``
  re-export 四个公开入口。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> rows = build_fit_data(confs, notes, pz_lists, my_loader)
>>> xg, xg0, xg_std = fit_hR_PDF_extrap(rows, x_grid=xg, max_x=1.0)
>>> xg, xg0, xg_std, samples = fit_hR_PDF_extrap_boot(
...     rows_boot, x_grid=xg, return_samples=True)

注意事项 / 设计边界
-------------------
- **可识别性门控**：设计要求秩满且 ``Ndata − Nparam > 0``，否则抛
  ``ValueError``，禁止用欠定系统给出伪外推。
- ``x_grid`` 只保留 ``0 ≤ x ≤ max_x``；默认取首行数据的 x 网格。
- 数据行必须显式含 ``('x', 'hR', 'a', 'pz', 'mpi', 'L')``；所有数值须有限，
  ``pz ≠ 0``。非 bootstrap 路径 ``hR`` 只能是一维；bootstrap 路径可为
  ``(nx,)`` 或 ``(nx, n_rep)``，且各系综 replica 数须一致。
- ``fit_hR_PDF_extrap`` 的 ``fitter`` 参数仅为接口兼容保留，当前始终走
  ``np.linalg.lstsq``；残差误差假设独立同分布、无协方差权重。
- 历史约定 ``z`` 与 ``a`` 的 fm/GeV⁻¹ 换算沿用 ``_ensembles.fm_to_GeV``，
  不要和 CODATA ħc 模块混用。
"""
from __future__ import annotations

import warnings

import numpy as np

from ._ensembles import a_len_set, Nl_set, pion_mass_set, MPI_PHYSICAL


def _validate_extrap_rows(rows, *, bootstrap):
    """在构造设计矩阵或做任何线性代数前校验外推行数据的完整性。

    参数
    ----
    rows : list[tuple] | tuple
        非空系综数据行序列；每行必须是 ``dict``，且含
        ``('x', 'hR', 'a', 'pz', 'mpi', 'L')``。
    bootstrap : bool
        为 ``True`` 时允许 ``hR`` 为 ``(nx, n_rep)`` 二维（第 1 轴为样本）
        并要求各行 replica 数一致；为 ``False`` 时 ``hR`` 只能一维。

    异常
    ----
    ValueError
        ``rows`` 非序列或为空；行不是 dict/缺字段；``x`` 非一维有限非空；
        ``hR`` 形状/长度不匹配或含非有限值；``a/pz/mpi/L`` 不是有限实标量、
        为布尔值，或 ``pz == 0``。

    说明
    ----
    这是两条拟合路径的公共入口门控，目的是在进入 ``lstsq``/Cholesky 之前
    给出明确的输入错误，避免 NaN 或形状错位静默传播。
    """
    # rows 必须是非空列表/元组（不接受单个 dict 或 numpy 数组）。
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise ValueError("rows 必须是非空系综数据列表")
    replica_count = None
    for row_index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {row_index} 必须是 dict")
        missing = [name for name in ('x', 'hR', 'a', 'pz', 'mpi', 'L')
                   if name not in row]
        if missing:
            raise ValueError(f"row {row_index} 缺少字段 {missing}")
        # x 必须是有限一维非空数组（目标 x 网格的节点匹配依赖此形状）。
        x_values = np.asarray(row['x'], dtype=float)
        if x_values.ndim != 1 or x_values.size == 0 \
                or not np.isfinite(x_values).all():
            raise ValueError(f"row {row_index} x 必须是一维有限非空数组")
        # hR 的合法维度随是否为 bootstrap 路径而不同。
        hR = np.asarray(row['hR'])
        valid_ndim = hR.ndim in ((1, 2) if bootstrap else (1,))
        if not valid_ndim or hR.shape[0] != x_values.size:
            shape = '(nx, n_rep)' if bootstrap else '(nx,)'
            raise ValueError(f"row {row_index} hR 必须为 {shape} 且匹配 x")
        if hR.size == 0 or not np.isfinite(hR).all():
            raise ValueError(f"row {row_index} hR 必须全部有限")
        if bootstrap:
            # 一维 hR 视为单列 replica，统一按样本轴计数；各行须同样本数。
            n_rep = hR.shape[1] if hR.ndim == 2 else 1
            if n_rep == 0:
                raise ValueError(f"row {row_index} replica 轴不得为空")
            if replica_count is None:
                replica_count = n_rep
            elif n_rep != replica_count:
                raise ValueError(
                    f"row {row_index} replica 数 {n_rep} 与 "
                    f"首行 {replica_count} 不一致")
        # 格距、动量、π 质量、空间长度都必须是有限实标量（拒布尔）。
        for name in ('a', 'pz', 'mpi', 'L'):
            value = row[name]
            if (isinstance(value, (bool, np.bool_))
                    or not np.isscalar(value)
                    or not np.isfinite(value)):
                raise ValueError(f"row {row_index} {name} 必须是有限实标量")
        # 1/pz² 与 1/pz 是设计列，pz=0 会造成除零。
        if float(row['pz']) == 0.0:
            raise ValueError(f"row {row_index} pz 不得为零")


def hR_form(var, par):
    """外推形式（在固定 x 处对 a, Pz, mπ, L 做线性拟合）。

    模型
    ----
    ``f = xg0 + a²·fx + a⁴·lx + a²·Pz²·hx + dx/Pz² + bx/Pz
          + kx·(mπ² − mπ,phy²) + cx·e^{−L·a·mπ}``。

    Args:
        var: 四元组 ``(a_, pz_, mpi, L_)``——格距（GeV⁻¹，通常经
            ``a_fm / fm_to_GeV`` 得到）、物理纵向动量（GeV）、π 质量（GeV）、
            空间格点数 N_l（无量纲）。本函数不做输入校验或单位换算。
        par: 八元组 ``(xg0, fx, lx, hx, dx, bx, kx, cx)``，与 ``_extrap_design_row``
            设计的列顺序严格一致。
    Returns:
        模型值（标量或按 NumPy 广播的数组），单位与输入 ``hR`` 相同。

    Notes:
        这是线性模型的参数化写法，与 :func:`fit_hR_PDF_extrap` 的设计矩阵
        ``A @ coef`` 等价；bootstrap 路径固定 ``lx=hx=bx=cx=0``，仅拟合
        ``(xg0, fx, dx, kx)``。外推目标为 ``xg0``（a→0, Pz→∞, mπ→mπ,phy,
        L→∞ 的联合极限）。
    """
    a_, pz_, mpi, L_ = var
    xg0_, fx_, lx_, hx_, dx_, bx_, kx_, cx_ = par
    return (xg0_
            + a_ ** 2 * fx_ + a_ ** 4 * lx_
            + a_ ** 2 * pz_ ** 2 * hx_
            + dx_ / pz_ ** 2 + bx_ / pz_
            + kx_ * (mpi ** 2 - MPI_PHYSICAL ** 2)
            + cx_ * np.exp(-L_ * a_ * mpi))


def build_fit_data(conf_set, note_name_set, pz_set, loader):
    """收集多系综数据（x, hR_PDF, a, Pz_GeV, mπ, L）。

    Args:
        conf_set: 系综名列表（与 ``note_name_set``、``pz_set`` 等长并按位置对齐）。
        note_name_set: 数据备注名列表（如拟合窗口/方案标签），原样传给 loader。
        pz_set: 每系综的动量列表（每个元素是 ``pz`` 列表；格点单位为惯例，
            具体换算由 loader 负责）。
        loader: 回调 ``loader(conf, note_name, pz)``，返回
            ``(xx, hR_PDF, a_GeV⁻¹, Pz_GeV, mπ_GeV, Nl)``；当 ``xx is None``
            时表示该组合无可用数据，跳过不生成行。
    Returns:
        list[dict]：每行含 ``x=xx, hR=hR_PDF, a=a_GeV⁻¹, pz=Pz_GeV,
        mpi=mπ_GeV, L=Nl``，可直接送入两条外推拟合入口。

    Notes:
        - 不校验 loader 返回数组的形状/有限性；这些由拟合入口统一校验。
        - 遍历顺序为外层系综、内层 pz；``zip`` 会按最短序列截断，
          调用方需保证三个集合等长。
    """
    rows = []
    for conf, note, pz_list in zip(conf_set, note_name_set, pz_set):
        for pz in pz_list:
            xx, hR, a_len, pz_gev, mpi, nl = loader(conf, note, pz)
            if xx is None:
                continue
            rows.append(dict(x=xx, hR=hR, a=a_len, pz=pz_gev,
                             mpi=mpi, L=nl))
    return rows


def fit_hR_PDF_extrap(rows, x_grid=None, fitter='lm', max_x=1.0):
    """逐 x 拟合外推参数（8 参数线性拟合，scipy.linalg.lstsq）。

    对每个目标 x 点，收集所有行在 ``|r['x'] − x| < 1e-4`` 内的数据
    （每行取第一个匹配节点），构造 8 列设计矩阵并解最小二乘；返回截距
    ``xg0``（连续/物理点极限）及其由残差 χ² 与 ``(AᵀA)⁻¹`` 估计的标准误差。

    Args:
        rows: :func:`build_fit_data` 的输出（非 bootstrap 行：``hR`` 一维）。
        x_grid: 目标 x 网格（一维有限）；``None`` 时取 ``rows[0]['x']``。
        fitter: 接口兼容参数，当前未使用（始终 ``np.linalg.lstsq``）。
        max_x: x 窗口上限；只保留 ``0 ≤ x ≤ max_x`` 的节点。

    Returns:
        tuple ``(x_grid, xg0, xg0_std)``：过滤后的 x 网格、外推均值、
        外推标准误差（三者同形，``float64``）。

    Raises:
        ValueError: 行数据非法（见 ``_validate_extrap_rows``）；``x_grid``
            非一维有限；某 x 点设计不满秩或数据自由度 ≤0
            （见 ``_require_extrap_identifiable``）。

    Notes:
        - ``A`` 为 ``(N_data, 8)``，列顺序同 ``_EXTRAP_PAR_NAMES``；``xg0``
          对应 ``coef[0]``。
        - ``dof = max(N_data − 8, 1)``；``chi2`` 为残差平方和/dof；
          ``xg0_std = sqrt(chi2) · sqrt(((AᵀA)⁻¹)_{00})``。当 ``N_data=8``
          时 ``_require_extrap_identifiable`` 已因 ``data_dof <= 0`` 拒绝，
          因此该 clamp 只是数值防御。
        - 该路径不对协方差加权，也不做样本重采样；需要 bootstrap 误差带
          请用 :func:`fit_hR_PDF_extrap_boot`。
        - 匹配 x 采用绝对容差 ``1e-4``；若某 x 点没有任何数据行会形成
          空设计（0×8），随后秩检查抛 ``ValueError``。
    """
    _validate_extrap_rows(rows, bootstrap=False)
    if x_grid is None:
        x_grid = rows[0]['x']
    x_grid = np.asarray(x_grid, dtype=float)
    if x_grid.ndim != 1 or not np.isfinite(x_grid).all():
        raise ValueError("x_grid 必须是一维有限数组")
    # 只保留物理 Bjorken x 窗口 [0, max_x]（负 x / 超界节点被裁掉）。
    mask_x = (x_grid >= 0) & (x_grid <= max_x)
    x_grid = x_grid[mask_x]

    xg0 = np.zeros_like(x_grid)
    xg0_std = np.zeros_like(x_grid)

    for i, x_val in enumerate(x_grid):
        A_rows, b_vec = [], []
        for r in rows:
            # 在每行的 x 数据中匹配当前目标 x（首个在 1e-4 内的节点）。
            idx = np.where(np.abs(r['x'] - x_val) < 1e-4)[0]
            if len(idx) == 0:
                continue
            j = idx[0]
            hR_val = np.atleast_1d(r['hR'])[j]
            var = (r['a'], r['pz'], r['mpi'], r['L'])
            A_rows.append(_extrap_design_row(*var))
            b_vec.append(hR_val)

        # 组装设计矩阵 (N_data, 8)，先做满秩+自由度检查再解 lstsq。
        A = np.asarray(A_rows, dtype=float).reshape(-1, len(_EXTRAP_PAR_NAMES))
        _require_extrap_identifiable(
            A, len(_EXTRAP_PAR_NAMES), x_val, "fit_hR_PDF_extrap")
        b = np.array(b_vec)
        # 以最小二乘解 8 参数；rcond=None 使用 numpy 默认截断。
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        resid = b - A @ coef
        dof = max(len(b) - 8, 1)
        chi2 = np.sum(resid ** 2) / dof
        xg0[i] = coef[0]
        # 线性最小二乘截距的方差 = χ² · (AᵀA)⁻¹_{00}；满秩检查已保证可逆。
        xg0_std[i] = np.sqrt(chi2) * np.sqrt(np.linalg.inv(A.T @ A)[0, 0])

    return x_grid, xg0, xg0_std


def _extrap_design_row(a_, pz_, mpi, L_):
    """8 参数线性模型的单个设计行 [1, a², a⁴, a²pz², 1/pz², 1/pz,
    mπ²−mπ,phy², e^{−L·a·mπ}]（与 hR_form 逐项对应）。

    参数依次对应 ``_EXTRAP_PAR_NAMES = (xg0, fx, lx, hx, dx, bx, kx, cx)``：
    常数项（连续/物理外推截距）、a²/a⁴ 格距修正、a²Pz² 混合项、
    1/Pz² 与 1/Pz 高-twist 动量修正、π 质量手征修正、有限体积指数项。
    输入不做有限性检查，调用前须经 ``_validate_extrap_rows``；``pz_=0``
    会造成 ``-2/-1`` 次幂发散，因此校验阶段已拒绝零动量。
    """
    return np.array([
        1.0,
        a_ ** 2, a_ ** 4, a_ ** 2 * pz_ ** 2,
        pz_ ** -2, pz_ ** -1,
        mpi ** 2 - MPI_PHYSICAL ** 2,
        np.exp(-L_ * a_ * mpi),
    ])


_EXTRAP_PAR_NAMES = ('xg0', 'fx', 'lx', 'hx', 'dx', 'bx', 'kx', 'cx')
_EXTRAP_FREE_IDX = (0, 1, 4, 6)   # 原版 Minuit fixed lx/hx/bx/cx → 仅 xg0/fx/dx/kx 自由


def _require_extrap_identifiable(A, n_params, x_val, fit_name):
    """拒绝秩亏或恰好确定（无剩余自由度）的外推设计矩阵。

    参数
    ----
    A : ndarray, shape (N_data, n_params)
        设计矩阵（对 bootstrap 路径传入自由列子矩阵）。
    n_params : int
        拟合自由参数数（全参数路径 8；boot 路径 4）。
    x_val : float
        当前 Bjorken x（仅用于错误报告）。
    fit_name : str
        调用方函数名（用于错误信息）。

    异常
    ----
    ValueError
        当 ``rank(A) < n_params`` 或 ``N_data − n_params <= 0``。两条判据
        分别防止参数不可识别与统计误差/χ² 无定义（零自由度不能做检验）。
    """
    n_data = A.shape[0]
    design_rank = int(np.linalg.matrix_rank(A))
    data_dof = n_data - n_params
    if design_rank < n_params or data_dof <= 0:
        raise ValueError(
            f"{fit_name} statistically unidentifiable at x={x_val:.6g}: "
            f"design rank={design_rank}, required rank={n_params}; "
            f"data dof={data_dof} must be positive "
            f"(Ndata={n_data}, Nparam={n_params})")


def fit_hR_PDF_extrap_boot(rows, x_grid=None, max_x=1.0,
                           return_samples=False):
    """协方差加权 + 逐样本误差带的联合外推拟合
    （照抄 zengch fit_pz_a_extrapolatiing.fit_hR_PDF_extrap 的 boot 路线）。

    与 :func:`fit_hR_PDF_extrap`（无权重 lstsq 全 8 参数、残差 std 误差）
    的三点差异，均忠实原版：
      1. 每个 x 点用全体样本的协方差逆加权（原版 covariance_matrix(·,'boot')
         后取逆；奇异时回退单位阵——原版打印"单位矩阵"但实际保留未逆矩阵，
         此处按其注释意图实现真回退，并发出 RuntimeWarning 显式报告）；
      2. 固定 lx/hx/bx/cx=0，仅 xg0/fx/dx/kx 自由（原版 Minuit fixed 约定）；
         线性模型下闭式 WLS 与 MIGRAD 同一估计量，故用正规方程实现；
      3. 逐样本循环拟合 → 参数与 χ² 样本分布 → xg0(x) 误差带。

    Args:
        rows: build_fit_data 输出；boot 路线要求每行 hR 形状 (nx, n_rep)
            （第 2 维为 bootstrap/jackknife 样本）。
        x_grid: 目标 x 网格（默认数据公共网格，过滤到 [0, max_x]）。
        max_x: x 窗口上限（仅保留 0 ≤ x ≤ max_x）。
        return_samples: True 时额外返回逐样本 xg0 数组 (n_rep, nx)。

    Returns:
        tuple ``(x_grid, xg0_mean, xg0_std)``；``return_samples=True`` 时为
        ``(x_grid, xg0_mean, xg0_std, samples)``。``xg0_std`` 为逐样本
        ``xg0`` 的标准差（``ddof=0``）；仅有 1 个 replica 时为 ``NaN``。

    Raises:
        ValueError: 行校验失败、x_grid 非法，或自由列设计矩阵不可识别
            （见 ``_require_extrap_identifiable``，``n_free=4``）。

    Notes:
        - **加权实现**：用样本协方差 ``cov = np.cov(B, ddof=1)`` 的
          Cholesky 因子 ``L`` 白化设计矩阵与样本矩阵：``A_w = L⁻¹ A_f``，
          ``B_w = L⁻¹ B``。白化后最小二乘残差范数等于 ``Δᵀ C⁻¹ Δ``，等价于
          协方差逆加权，但避免显式求逆；若协方差非正定，捕获
          ``LinAlgError``，发 ``RuntimeWarning`` 并退回单位阵权重。
        - ``B.shape[1] == 1`` 时协方差退化为单位阵（``np.eye(N_data)``），
          这一支不做 Cholesky 失败回退处理。
        - 均值列 ``b_mean`` 的拟合与逐样本列拟合都基于同一白化矩阵；均值
          系数存入 ``xg0_mean``，逐样本截距存入 ``samples_out``（样本不足
          的尾部保持 ``NaN``）。
        - ``chi2_mean`` 内部计算但接口不返回；仅用于调试时阅读代码。
        - 若某 x 点匹配到 0 行，``A`` 形状为 ``(0, 8)``，秩检查抛
          ``ValueError``；``n_rep`` 默认 0 时 ``samples_out`` 为空。
    """
    _validate_extrap_rows(rows, bootstrap=True)
    if x_grid is None:
        x_grid = rows[0]['x']
    x_grid = np.asarray(x_grid, dtype=float)
    if x_grid.ndim != 1 or not np.isfinite(x_grid).all():
        raise ValueError("x_grid 必须是一维有限数组")
    mask_x = (x_grid >= 0) & (x_grid <= max_x)
    x_grid = x_grid[mask_x]

    n_free = len(_EXTRAP_FREE_IDX)

    # 预收集各 x 点的设计矩阵与样本矩阵 b (n_data, n_rep)。
    # 先按 x 点收集并做可识别性门控，随后再统一求均值与逐样本白化拟合。
    per_x = []
    for i, x_val in enumerate(x_grid):
        A_rows, B_rows = [], []
        for r in rows:
            r_hR = np.asarray(r['hR'], dtype=float)
            idx = np.where(np.abs(r['x'] - x_val) < 1e-4)[0]
            if len(idx) == 0:
                continue
            j = idx[0]
            # 一维 hR 补成 (n_rep=1) 列，保持后续 B_rows 二维堆叠。
            hR_j = np.atleast_2d(r_hR.T).T if r_hR.ndim == 1 else r_hR
            var = (r['a'], r['pz'], r['mpi'], r['L'])
            A_rows.append(_extrap_design_row(*var))
            B_rows.append(hR_j[j])
        A = np.asarray(A_rows, dtype=float).reshape(
            -1, len(_EXTRAP_PAR_NAMES))
        # 只检查自由列（xg0/fx/dx/kx）的秩与自由度。
        _require_extrap_identifiable(
            A[:, _EXTRAP_FREE_IDX], n_free, x_val,
            "fit_hR_PDF_extrap_boot")
        per_x.append((A, np.array(B_rows)))

    n_x = len(x_grid)
    used = [pack[1] for pack in per_x if pack is not None]
    n_rep = max((B.shape[1] for B in used), default=0)

    xg0_mean = np.full(n_x, np.nan)
    xg0_std = np.full(n_x, np.nan)
    chi2_mean = np.full(n_x, np.nan)
    samples_out = np.full((n_rep, n_x), np.nan)

    for i, pack in enumerate(per_x):
        if pack is None:
            continue
        A, B = pack
        if B.ndim == 1:
            B = B[:, None]
        b_mean = B.mean(axis=1)

        # 鲁棒加权最小二乘：协方差 Cholesky 白化 + SVD-lstsq
        # （与正规方程 (AfᵀCAf)⁻¹AfᵀCb 同一估计量，但避免显式求逆在
        #   病态条件下的静默失真；白化残差范数² ⇔ ΔᵀC⁻¹Δ）。
        # 协方差非正定（Cholesky 失败）→ 回退单位阵权重（原版注释意图）。
        cov = (np.cov(B, rowvar=True, ddof=1) if B.shape[1] > 1
               else np.eye(A.shape[0]))
        try:
            L = np.linalg.cholesky(cov)
            # 左乘 L⁻¹ 白化：设计、逐样本数据列与均值列共用同一个 L。
            Aw = np.linalg.solve(L, A[:, _EXTRAP_FREE_IDX])
            Bw = np.linalg.solve(L, B)            # 逐样本列批量白化
            bw = np.linalg.solve(L, b_mean)
        except np.linalg.LinAlgError:
            warnings.warn(
                f"fit_hR_PDF_extrap_boot: x={x_grid[i]:.3f} covariance is "
                "not positive definite; falling back to identity weights",
                RuntimeWarning, stacklevel=2)
            Aw = A[:, _EXTRAP_FREE_IDX]
            Bw, bw = B, b_mean

        # 多右端 lstsq：一次解出全部样本列系数 (n_free, n_rep)；
        # 另解均值列系数 (n_free,)。第 0 行即 xg0 截距。
        coef_all, *_ = np.linalg.lstsq(Aw, Bw, rcond=None)    # (n_free, n_rep)
        coef_mean, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
        resid = bw - Aw @ coef_mean
        dof = max(A.shape[0] - n_free, 1)
        chi2_mean[i] = float(resid @ resid / dof)
        xg0_mean[i] = float(coef_mean[0])

        samples_out[:B.shape[1], i] = coef_all[0]             # 逐样本 xg0 带
        # 单样本时标准差无定义，保留 NaN 以显式暴露。
        xg0_std[i] = (float(np.std(samples_out[:B.shape[1], i]))
                      if B.shape[1] > 1 else np.nan)

    if return_samples:
        return x_grid, xg0_mean, xg0_std, samples_out
    return x_grid, xg0_mean, xg0_std
