"""
裸矩阵元 c0(z) 提取（移植 zengch fit_ratio.py 核心逻辑）
=========================================================

比值模型（R(dt, dtau, z)）：
    z = z₀:  R = c0_z0 + c1_z0·(e^{−dE(tsep−ti)} + e^{−dE·ti}) + c2_z0·e^{−dE·tsep}
    z = z₁:  R = c0_z1 + c1_z1·(e^{−dE(tsep−ti)} + e^{−dE·ti}) + c2_z1·e^{−dE·tsep}

c0(z) 即坐标空间裸矩阵元（后续重整化/匹配的输入）。逐重采样样本拟合。

模块定位
--------
本模块属于 ``pyqcd/analysis/``，是把 zengch 的比值拟合脚本
（``fit_ratio.py`` / ``fit_ratio_FeynmenHellman_new.py``）核心数学自包含
移植后的**拟合内核**：它只处理“给定比值数据与重采样样本，如何构造
协方差逆/白化矩阵、如何用解析雅可比做最小二乘、如何从双 z 比值模型
中提取 c0 及能隙、如何在固定 t_sep 窗口做常数加权拟合、如何按 χ²
上限自适应滑动 t_sep 窗”。它不读取文件、不画图、不 import ``refer/``。
与之配合的上层有 ``_ratio2pt.py``（02_ratio 工作流，负责数据准备与
报告/作图）、``renorm._tmd``（staple 平台拟合复用
``fit_constant_window``）以及 ``pyqcd.testing`` 中的契约测试。

物理背景与公式约定
------------------
* **双 z 比值模型**：对 z 列表中的前两个取值 ``z₀=z_list[0]``、
  ``z₁=z_list[1]``（``_ratio_fit_design`` 要求输入所有 z 只能属于这两者），
  每个数据点 ``(z, tsep, ti)`` 的模型为

      R = c0_z + c1_z·(e^{-dE·(tsep-ti)} + e^{-dE·ti}) + c2_z·e^{-dE·tsep}

  两 z 共享同一能隙 ``dE``（参数名 ``deltaE``，拟合参数向量第 7 项），
  共 7 个实参数：
  ``(c0_z0, c1_z0, c2_z0, c0_z1, c1_z1, c2_z1, deltaE)``。
  ``c0_z`` 是扣除激发态后的常数平台，即坐标空间裸矩阵元；z₀/z₁ 为
  ``z_list`` 指定的两个 z 取值，代码不假设它们的具体物理大小关系。
* **时间单位**：``tsep``、``ti``（以及 ``dt = tsep - ti``）为格点时间
  步数，``dE`` 为相应格点单位能隙（无量纲/每格点）；本模块不做 fm/GeV
  换算。
* **数据布局**：拟合点向量长度为 ``n_data = len(z_set)``；重采样样本
  矩阵 ``ratio_samples_fit`` 布局为 ``(n_data, n_sample)``（每列一个
  bootstrap/jackknife 样本），与 ``covariance_matrix_inv`` 的
  ``(n_points, n_samples)`` 约定一致。
* **协方差约定**：``resam_type == 'jack'`` 时按 delete-one jackknife
  均值协方差 ``(n-1)/n * Σ(x_i-x̄)(x_i-x̄)ᵀ`` 构造；其它字符串（包括
  ``'boot'``）落入 bootstrap 公式 ``1/n * Σ(...)``。注意源码只在
  ``'jack'`` 分支乘 ``(n_samples-1)``，未显式校验未知字符串。
* **χ² 与白化**：``_whitener(C^{-1})`` 返回满足 ``WᵀW = C^{-1}`` 的
  矩阵；``least_squares`` 最小化 ``‖W(y-th)‖²``（等价于全协方差 χ²，
  与除以 ``n_data`` 只差常数因子），解析雅可比为
  ``-W ∂th/∂θ``（符号对应 residual ``W(y-th)``）。CHOLESKY 失败时对
  轻微非对称/半正定的逆矩阵用特征分解构造白化；若最小特征值显著为负
  则重新抛出 ``LinAlgError``。
* **常数窗口拟合**：在给定 t_sep 子窗内拟合常数模型 ``R(t_sep)=c0``，
  全协方差加权闭式解为
  ``c0 = (1ᵀ C⁻¹ d̄)/(1ᵀ C⁻¹ 1)``（``d̄`` 为逐样本均值向量），
  ``χ² = (d̄ - c0)ᵀ C⁻¹ (d̄ - c0)/(n-1)``；逐样本重拟合用相同闭式
  ``c0_samples = (1ᵀ C⁻¹ d_i)/(1ᵀ C⁻¹ 1)``。该方法无需迭代优化器，
  与原版 Minuit 数值结果一致。若样本协方差秩不足 n 或逆不可用，返回
  ``fit_status='statistically_unidentifiable'`` 的结构化失败字典，
  不抛 ``LinAlgError``、也不悄悄使用伪逆。

主要公开 API
------------
* :func:`covariance_matrix_inv` — 重采样样本协方差的逆（boot/jack 公式）。
* :func:`R_model` — 双 z 比值模型求值（``(z, tsep, ti) -> R``）。
* :func:`fit_ratio` — 对均值初始化 + 逐样本拟合，返回 7 参数均值/误差。
* :func:`fit_constant_window` — 常数模型全协方差加权拟合（闭式 + 秩门）。
* :func:`fh_adaptive_windows` — χ² 上限驱动的逐 z 自适应 t_sep 窗滑动。
内部辅助：``_ratio_fit_design``（预计算掩码/时间差）、
``_ratio_model_from_design``（批量评估模型）、``_ratio_model_jacobian``
（解析雅可比）、``_whitener``（协方差逆的白化因子）、``_fit_one``
（单组数据最小二乘/兼容 Nelder-Mead）。

数据流与上下游
--------------
上游：``_ratio2pt.run_ratio2pt``（或测试）读取比值数据与重采样样本，
按 :func:`fit_ratio` 的 9 元组打包后调用；TMD/staple 工作流直接调用
:func:`fit_constant_window`；FH 自适应流程用 :func:`fh_adaptive_windows`。
下游：返回的 ``c0_z0/c0_z1`` 及误差进入坐标空间裸矩阵元表、重整化/匹配
输入与报告图；常数拟合结果可交由上层继续做 z 依赖平台/χ² 诊断。本模块
只接受 numpy 数组（内部 ``np.asarray(..., dtype=float)``），不处理
torch/cupy 张量或 HDF5 IO。

最小使用示例
------------
>>> import numpy as np
>>> z = np.array([0, 0, 2, 2]); T = np.array([8, 9, 8, 9]); ti = np.array([3, 3, 3, 3])
>>> truth = [0.5, -0.2, 0.0, 0.4, -0.1, 0.0, 0.3]
>>> y = R_model(z, T, ti, [0, 2], *truth)
>>> samples = np.tile(y[:, None], (1, 8)) + 1e-4 * np.eye(len(y), 8)
>>> data = (z, T, ti, y, None, samples, [0, 2], [], 0)
>>> out = fit_ratio(data, resam_type='boot')          # doctest: +SKIP
>>> rng = np.random.default_rng(0)
>>> cw = fit_constant_window(0.7 + 1e-3 * rng.standard_normal((5, 20)))
>>> cw['fit_status']
'identifiable'

注意事项与边界
--------------
* ``fit_ratio`` 不检查最终拟合的有限性/可辨识性标签：样本不足或协方差
  奇异时由 ``covariance_matrix_inv`` 抛 ``LinAlgError``；逐样本拟合失败
  时 ``least_squares`` 会回退 Nelder-Mead，若仍失败结果可能含非有限值，
  由上层状态门处理。
* ``_ratio_fit_design`` 仅取 ``z_list`` 前两个值；若输入 z 含其它值会
  抛 ``ValueError``。``z_list`` 长度至少 2。
* ``fit_ratio`` 的均值拟合 χ² 判据为 ``χ² / len(z_set) > 2.0`` 时尝试
  备选初值 ``[0.5,-1.5,0.0,0.5,-1.5,0.0,1.02788]``，取 ``delᵀC⁻¹del``
  更小者；该 χ² 未除以自由度，仅作初值比较启发式。
* ``fit_ratio`` 的误差为逐样本拟合结果 ``std``（``ddof=0``），若
  ``resam_type=='jack'`` 再乘 ``sqrt(n_samples-1)`` 做 jackknife 重标定；
  上游均值/误差约定须与此保持一致。
* ``fit_constant_window`` 的 ``seed`` 参数当前不参与任何随机过程（闭式
  确定性实现），仅为接口兼容保留；``kind`` 只接受 ``'boot'``/``'jack'``。
* ``fh_adaptive_windows`` 的 ``t_sep_vals`` 必须与 ``delta`` 第二轴严格
  对应且严格递增；窗口移动按**索引**（固定点数）而非物理宽度，且
  ``z < 6`` 沿用上一 z 窗不滑动。右移超限后若中途遇到不可用拟合会
  提前停止；左移缩小只尝试一步。``z_max`` 截断返回记录条数。
"""
from __future__ import annotations

import numpy as np


def covariance_matrix_inv(samples, resam_type='boot'):
    """重采样样本协方差的逆（samples 布局 (n_points, n_samples)）。

    jackknife：cov = Σ(x̄ − x_i)(x̄ − x_i)ᵀ·(n−1)/n（均值协方差，delete-one 约定）；
    bootstrap：cov = Σ(x̄ − x_i)(x̄ − x_i)ᵀ/n。

    详细说明
    --------
    Args:
        samples: 形状 ``(n_points, n_samples)`` 的数组，每列一个重采样
            样本、每行一个拟合数据点。1D 输入会被 ``s[:, None]`` 改成
            ``(n_points, 1)``（实际退化为单样本列，协方差为零/奇异，
            ``np.linalg.inv`` 通常抛 ``LinAlgError``）。函数用
            ``np.asarray(..., dtype=float)`` 转 float，不保留复数。
        resam_type: 字符串；仅当严格等于 ``'jack'`` 时使用 jackknife
            公式 ``sum/(n_samples) * (n_samples - 1)``，其它值（包括
            ``'boot'`` 或未经验证的拼写）一律按 bootstrap 公式
            ``sum/n_samples``。函数本身**不校验**该字符串取值。
    Returns:
        形状 ``(n_points, n_points)`` 的 float64 协方差逆矩阵
        ``np.linalg.inv(cov)``。
    Raises:
        np.linalg.LinAlgError: 协方差奇异/数值不可逆（例如单样本、全部
            样本相同或参数共线）。
    Notes:
        * 这里协方差围绕样本均值 ``s.mean(axis=1)`` 计算，不包含均值
          估计外的先验项；``(n-1)/n`` 是 delete-one jackknife 对均值
          协方差的标准缩放（样本协方差用 ddof=1 再除 n）。
        * 不检查 ``n_samples`` 与 ``n_points`` 的相对大小、不检查 NaN/
          Inf；非有限输入会传播到 ``cov`` 并在求逆时报错或产生非有限值。
        * 返回逆协方差而非白化矩阵；``_whitener`` 会把此逆矩阵转成
          ``W.T @ W == c_inv`` 的 W。
    """
    s = np.asarray(samples, dtype=float)
    if s.ndim == 1:
        # 1D 退化为单列（单样本），协方差通常奇异；保留该兼容分支。
        s = s[:, None]
    n_samples = s.shape[1]
    mean = s.mean(axis=1)
    # diff 的每一行是一个样本相对均值的偏差，形状 (n_samples, n_points)。
    diff = (s - mean[:, None]).T        # (n_samples, n_points)
    if resam_type == 'jack':
        # delete-one jackknife 均值协方差：Σ 采用 (n-1)/n 缩放（源码原式）。
        cov = np.matmul(diff.T, diff) / n_samples * (n_samples - 1)
    else:   # bootstrap
        cov = np.matmul(diff.T, diff) / n_samples
    # 直接求逆；奇异/病态由 LinAlgError 抛给上层（fit_constant_window 会捕获）。
    return np.linalg.inv(cov)


def _ratio_fit_design(z_, tsep_, ti_, z_list_):
    """预计算比值拟合所需的掩码和时间差。

    Args:
        z_: 每个数据点的 z 值数组（一维，可为整数/浮点；只允许
            ``z_list`` 的前两个取值）。
        tsep_: 每个数据点的源-汇时间 ``tsep``（转 float）。
        ti_: 每个数据点的插入/参考时间 ``ti``（转 float）。
        z_list_: 至少含两个 z 取值的序列；仅使用 ``z_list[0]`` 和
            ``z_list[1]``，其余项不参与模型但保留在返回的 ``z_list``。
    Returns:
        dict：``z``（原始 z 数组）、``tsep``/``ti``（float 数组）、
        ``dt = tsep - ti``、布尔掩码 ``mask0 = (z == z_list[0])``、
        ``mask1 = (z == z_list[1])``、以及转成 tuple 的 ``z_list``。
        模型评估/雅可比据此分区计算，避免每次重复比较 z。
    Raises:
        ValueError: ``z_list`` 少于 2 个元素，或输入 z 中存在不属于
            ``{z_list[0], z_list[1]}`` 的点（``mask0 | mask1`` 非全覆盖）。
    Notes:
        不校验三个数组长度是否一致或是否有限；长度不一致时后续掩码
        索引/矩阵运算由 NumPy 抛错。``z ==`` 使用精确相等比较，z 值
        应来自离散格点位移而非连续近似。
    """
    z_arr = np.asarray(z_)
    tsep_arr = np.asarray(tsep_, dtype=float)
    ti_arr = np.asarray(ti_, dtype=float)
    # z_list 只使用前两项（z0,z1）；后面的项虽保留但模型不消费。
    z_list = tuple(z_list_)
    if len(z_list) < 2:
        raise ValueError('z_list 至少需要两个取值')

    # 精确相等分区掩码；所有数据点必须落入两 z 之一，否则拒绝。
    mask0 = (z_arr == z_list[0])
    mask1 = (z_arr == z_list[1])
    if not np.all(mask0 | mask1):
        raise ValueError(f'z 只允许 {z_list[0]} 或 {z_list[1]}')

    return {
        'z': z_arr,
        'tsep': tsep_arr,
        'ti': ti_arr,
        'dt': tsep_arr - ti_arr,
        'mask0': mask0,
        'mask1': mask1,
        'z_list': z_list,
    }


def _ratio_model_from_design(par, design):
    """按预计算设计评估 R 模型。

    Args:
        par: 长度 7 的参数序列，顺序为
            ``(c0_z0, c1_z0, c2_z0, c0_z1, c1_z1, c2_z1, deltaE)``
            （转 float）。
        design: :func:`_ratio_fit_design` 返回的预计算字典，至少含
            ``ti``、``dt``、``tsep``、``mask0``、``mask1``。
    Returns:
        与 ``design['ti']`` 同形状的 float ndarray（源码以
        ``zeros_like(ti, dtype=float)`` 分配）；``mask0`` 位置用 z0 的
        三参数、``mask1`` 位置用 z1 的三参数，两区共享 ``deltaE``：
        ``c0 + c1*(e^{-dE*dt}+e^{-dE*ti}) + c2*e^{-dE*tsep}``。
    Raises:
        参数长度不符会在解包时由 NumPy 抛 ``ValueError``；其余由
        design 字段/形状不一致时 NumPy 抛错。不检查指数是否溢出。
    Notes:
        掩码以外的位置理论上为空（design 已保证覆盖），若手工构造
        design 留有空位，这些位置保持初始 0.0。
    """
    (c0_z0, c1_z0, c2_z0,
     c0_z1, c1_z1, c2_z1,
     deltaE) = np.asarray(par, dtype=float)
    # 预先计算三类指数因子：dt=tsep-ti 的前向项、ti 项、tsep 反向项。
    res = np.zeros_like(np.asarray(design['ti'], dtype=float))
    exp_dt = np.exp(-deltaE * design['dt'])
    exp_ti = np.exp(-deltaE * design['ti'])
    exp_tsep = np.exp(-deltaE * design['tsep'])

    # 两个 z 分区各自套用 c0/c1/c2，但共享同一个 deltaE。
    mask0 = design['mask0']
    if np.any(mask0):
        res[mask0] = (c0_z0
                      + c1_z0 * (exp_dt[mask0] + exp_ti[mask0])
                      + c2_z0 * exp_tsep[mask0])

    mask1 = design['mask1']
    if np.any(mask1):
        res[mask1] = (c0_z1
                      + c1_z1 * (exp_dt[mask1] + exp_ti[mask1])
                      + c2_z1 * exp_tsep[mask1])
    return res


def _ratio_model_jacobian(par, design):
    """R 模型对参数的解析雅可比（未加白化）。

    Args:
        par: 长度 7 的参数向量，含义同
            :func:`_ratio_model_from_design`。
        design: :func:`_ratio_fit_design` 返回的字典。

    Returns:
        形状 ``(n_data, 7)`` 的 float ndarray，``J[i, j] = ∂R_i/∂θ_j``，
        列顺序与 par 一致：
        * 列 0/1/2（z0 区）：``∂R/∂c0 = 1``、
          ``∂R/∂c1 = e^{-dE·dt}+e^{-dE·ti}``、
          ``∂R/∂c2 = e^{-dE·tsep}``；
        * 列 3/4/5（z1 区）：同结构；
        * 列 6（共享 deltaE）：
          ``-(c1·dt·e^{-dE·dt} + c1·ti·e^{-dE·ti} + c2·tsep·e^{-dE·tsep})``，
          即逐项对 dE 求导 ``-t·e^{-dE·t}`` 后乘系数。
    Raises:
        本函数不显式抛 ValueError；解包/形状错误由 NumPy 传播。
    Notes:
        ``_fit_one`` 中 residual 为 ``W(y-th)``，其雅可比取
        ``-(W @ J)``；该解析导数与有限差分在数学上一致，用于
        ``scipy.optimize.least_squares`` 的 ``jac`` 参数。
    """
    (c0_z0, c1_z0, c2_z0,
     c0_z1, c1_z1, c2_z1,
     deltaE) = np.asarray(par, dtype=float)
    # 7 列参数顺序：c0_z0,c1_z0,c2_z0,c0_z1,c1_z1,c2_z1,deltaE。
    n_data = int(np.asarray(design['ti']).size)
    jac = np.zeros((n_data, 7), dtype=float)
    exp_dt = np.exp(-deltaE * design['dt'])
    exp_ti = np.exp(-deltaE * design['ti'])
    exp_tsep = np.exp(-deltaE * design['tsep'])

    # 对 c0 导数为 1；对 c1/c2 导数为对应指数；对 deltaE 导数为各指数
    # 项乘 -时间（链式法则），两 z 共享第 7 列 deltaE。
    mask0 = design['mask0']
    if np.any(mask0):
        jac[mask0, 0] = 1.0
        jac[mask0, 1] = exp_dt[mask0] + exp_ti[mask0]
        jac[mask0, 2] = exp_tsep[mask0]
        jac[mask0, 6] = -(
            c1_z0 * design['dt'][mask0] * exp_dt[mask0]
            + c1_z0 * design['ti'][mask0] * exp_ti[mask0]
            + c2_z0 * design['tsep'][mask0] * exp_tsep[mask0])

    mask1 = design['mask1']
    if np.any(mask1):
        jac[mask1, 3] = 1.0
        jac[mask1, 4] = exp_dt[mask1] + exp_ti[mask1]
        jac[mask1, 5] = exp_tsep[mask1]
        jac[mask1, 6] = -(
            c1_z1 * design['dt'][mask1] * exp_dt[mask1]
            + c1_z1 * design['ti'][mask1] * exp_ti[mask1]
            + c2_z1 * design['tsep'][mask1] * exp_tsep[mask1])
    return jac


def R_model(z_, tsep_, ti_, z_list_, c0_z0, c1_z0, c2_z0,
            c0_z1, c1_z1, c2_z1, deltaE):
    """比值模型（zengch 公式）。

    Args:
        z_, tsep_, ti_: 逐数据点的 z 值、源-汇时间、插入时间数组
            （长度 n_data；z 只能取 ``z_list_`` 前两项）。
        z_list_: 至少两项的 z 取值序列；仅前两项进入双 z 模型。
        c0_z0, c1_z0, c2_z0: z 取 ``z_list_[0]`` 时的三个模型参数。
        c0_z1, c1_z1, c2_z1: z 取 ``z_list_[1]`` 时的三个模型参数。
        deltaE: 两个 z 共享的格点单位能隙（在指数中与 tsep/ti 相乘）。
    Returns:
        模型预测 ``R`` 的 float ndarray，形状同 ``ti_``（逐数据点）。

    Raises:
        ValueError: ``z_list_`` 少于 2 项、或 z 含非前两项的值（由
            :func:`_ratio_fit_design` 抛出）。
    Notes:
        这是测试与上游最常用的顶层模型入口；内部先构造 design 再调用
        :func:`_ratio_model_from_design`。公式等价于模块 docstring 中
        ``c0_z + c1_z·(e^{−dE(tsep−ti)}+e^{−dE·ti}) + c2_z·e^{−dE·tsep}``。
    """
    design = _ratio_fit_design(z_, tsep_, ti_, z_list_)
    return _ratio_model_from_design(
        [c0_z0, c1_z0, c2_z0, c0_z1, c1_z1, c2_z1, deltaE], design)


def _whitener(c_inv):
    """返回 W，使 ``W.T @ W`` 等于协方差逆矩阵。

    Args:
        c_inv: 形状 ``(n, n)`` 的协方差逆矩阵（``np.asarray(...,
            dtype=float)``）。
    Returns:
        形状 ``(n, n)`` 的 float ndarray W，满足 ``W.T @ W ≈ c_inv``：
        * 正常路径：``np.linalg.cholesky(c_inv).T``（L Lᵀ=c_inv，
          W=Lᵀ ⇒ WᵀW=c_inv）。
        * 回退路径：先对称化 ``sym=(c_inv+c_inv.T)/2``，用
          ``np.linalg.eigh`` 分解；若最小特征值 < ``-1e-10*scale``
          （``scale=max(max|eigval|,1)``）则认为非半正定并重新抛出
          CHOLESKY 的 ``LinAlgError``；否则把负的小特征值截断为 0 后
          返回 ``sqrt(max(eig,0))[:,None] * eigvec.T``（即
          ``diag(sqrt(eig)) @ Vᵀ``）。
    Raises:
        np.linalg.LinAlgError: ``c_inv`` 非正定（CHOLESKY 失败且负特征
            值超容差）。
    Notes:
        回退路径只接受轻微的数值非对称/半正定；它不会修复真正负定的
        协方差逆，也不会使用伪逆。W 若为奇异（截断掉的零模式）则
        ``WᵀW`` 只近似 c_inv，对应最小二乘退化方向不受惩罚。
    """
    c_inv = np.asarray(c_inv, dtype=float)
    try:
        return np.linalg.cholesky(c_inv).T
    except np.linalg.LinAlgError:
        # 允许轻微非对称/半正定的数值协方差；负特征值仍拒绝。
        sym = (c_inv + c_inv.T) / 2.0
        eigval, eigvec = np.linalg.eigh(sym)
        scale = max(float(np.max(np.abs(eigval))), 1.0)
        if np.min(eigval) < -1e-10 * scale:
            raise
        # 构造 W = diag(sqrt(eig)) Vᵀ，使 WᵀW = V diag(eig) Vᵀ ≈ sym。
        return np.sqrt(np.maximum(eigval, 0.0))[:, None] * eigvec.T


def _fit_one(y, z_set, tsep_set, ti_set, z_list, c_inv, par_ini=None,
             optimizer='least_squares', whitener=None, design=None):
    """单组数据（均值或单样本）最小二乘拟合。

    ``least_squares`` 通过协方差白化直接最小化同一个全协方差 χ²；
    ``nelder-mead`` 保留旧实现，便于回归对照和不定协方差的兼容。

    详细说明
    --------
    Args:
        y: 长度 n_data 的目标比值向量（实数组，转 float）。
        z_set, tsep_set, ti_set: 逐数据点 z / tsep / ti（仅当 ``design``
            为 None 时用于构造设计矩阵）。
        z_list: 双 z 取值序列，传给设计构造。
        c_inv: 协方差逆矩阵（Nelder-Mead cost 与白化 least_squares 共用）。
        par_ini: 初始参数，长度 7；``None`` 时取
            ``[0.5, -0.2, 0.0, 0.5, -0.2, 0.0, 0.3]``。
        optimizer: ``'least_squares'``（默认，SciPy TRF）或
            ``'nelder-mead'``（SciPy Nelder-Mead）；其它字符串抛
            ``ValueError``。
        whitener: 可选预计算白化矩阵 W；仅 ``least_squares`` 使用，
            ``None`` 时调用 :func:`_whitener`。
        design: 可选预计算 design，避免同批样本重复构造；``None`` 时
            由 ``z_set,tsep_set,ti_set,z_list`` 构造。
    Returns:
        长度 7 的 float ndarray 最佳参数
        ``(c0_z0,c1_z0,c2_z0,c0_z1,c1_z1,c2_z1,deltaE)``。
    Raises:
        ValueError: ``optimizer`` 不是上述两种。
        ``np.linalg.LinAlgError``: 白化器在协方差逆非半正定时抛出。
    Notes:
        * Nelder-Mead 路径 cost 为 ``del_rᵀ c_inv del_r / n_data``
          （``del_r=y-th``，n_data=design['z'] 长度），参数
          ``maxiter=20000, xatol=1e-8``。
        * least_squares 路径 residual = ``W @ (y - th)``，
          jac = ``-(W @ J)``，TRF, ``max_nfev=2000``，
          ``xtol=ftol=gtol=1e-10``。若 ``not res.success`` 或解含非有限
          值，则递归回退到同一 ``par_ini`` 的 ``nelder-mead``。
        * 两条路径都只做数值求解，不返回 χ²/成功标志；上层取参数后自行
          评估。
    """
    if par_ini is None:
        par_ini = [0.5, -0.2, 0.0, 0.5, -0.2, 0.0, 0.3]
    if design is None:
        design = _ratio_fit_design(z_set, tsep_set, ti_set, z_list)

    if optimizer == 'nelder-mead':
        data_num = len(design['z'])

        # 旧实现：极小化 χ²/n_data（与白化最小二乘同一极小点，尺度差常数）。
        def cost(par):
            th = _ratio_model_from_design(par, design)
            del_r = y - th
            return float(del_r.T @ c_inv @ del_r / data_num)

        from scipy.optimize import minimize
        res = minimize(cost, par_ini, method='Nelder-Mead',
                       options={'maxiter': 20000, 'xatol': 1e-8})
        return res.x

    if optimizer != 'least_squares':
        raise ValueError("optimizer must be 'least_squares' or 'nelder-mead'")

    if whitener is None:
        whitener = _whitener(c_inv)

    y = np.asarray(y, dtype=float)

    # least_squares 目标：residual = W(y-th)，jac 对 par 求导为 -W·J。
    def residual(par):
        th = _ratio_model_from_design(par, design)
        return whitener @ (y - th)

    def jacobian(par):
        return -(whitener @ _ratio_model_jacobian(par, design))

    from scipy.optimize import least_squares
    res = least_squares(
        residual, np.asarray(par_ini, dtype=float), jac=jacobian, method='trf',
        max_nfev=2000, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    if not res.success or not np.all(np.isfinite(res.x)):
        # 保留旧路径作为极端数据/数值退化时的安全回退。
        return _fit_one(y, z_set, tsep_set, ti_set, z_list, c_inv,
                        par_ini=par_ini, optimizer='nelder-mead',
                        design=design)
    return res.x


def fit_ratio(data_for_fit, resam_type='boot', optimizer='least_squares'):
    """逐样本拟合比值，提取 c0(z₀)/c0(z₁) 与 deltaE。

    Args:
        data_for_fit: (z_set, tsep_set, ti_set, ratio_mean, err,
                       ratio_samples, z_list, t_sep_list, n_remove)
        resam_type: 'boot' or 'jack' covariance convention.
        optimizer: 'least_squares' (default) or 'nelder-mead' compatibility path.
    Returns:
        dict: {c0_z0, c1_z0, c2_z0, c0_z1, c1_z1, c2_z1, deltaE,
               c0_z0_err, c0_z1_err, deltaE_err}（逐样本均值与误差）

    详细说明（数据打包与算法）
    --------------------------
    * ``data_for_fit`` 的 9 个元素（按位置解包）：
      0) ``z_set``：长度 n_data 的逐点 z 值（只可含 ``z_list[0]`` 或
         ``z_list[1]``）；
      1) ``tsep_set``：逐点源-汇时间；
      2) ``ti_set``：逐点插入/参考时间；
      3) ``ratio_mean``：长度 n_data 的比值中心值（用于初始化与初值
         选择）；
      4) ``err``：占位/兼容字段，函数体内**未使用**；
      5) ``ratio_samples``：形状 ``(n_data, n_sample)`` 的重采样比值
         矩阵（每列一个样本，与协方差逆布局一致）；
      6) ``z_list``：至少两个 z 取值；
      7) ``t_sep_list``：占位/兼容字段，未使用；
      8) ``n_remove``：占位/兼容字段，未使用。
    * ``resam_type`` 传给 :func:`covariance_matrix_inv`（只有 ``'jack'``
      走 jackknife 缩放）；同时仅在 ``'jack'`` 时对逐样本标准差乘
      ``sqrt(n_sample - 1)`` 做误差重标定。
    * ``optimizer`` 传给 :func:`_fit_one`；``'least_squares'`` 时预计算
      ``whitener`` 并传入所有逐样本拟合，``'nelder-mead'`` 时跳过白化。
    * 算法：
      1. 构造设计矩阵与协方差逆；
      2. 对 ``ratio_mean`` 做一次拟合得到初值 ``par_ini`` 及
         ``chi2_best = delᵀ C⁻¹ del``；
      3. 若 ``chi2_best / n_data > 2.0``，再用备选初值
         ``[0.5,-1.5,0.0,0.5,-1.5,0.0,1.02788]`` 拟合，取
         ``delᵀ C⁻¹ del`` 更小者作为逐样本起点；
      4. 对 ``ratio_samples`` 的每一列独立调用 ``_fit_one``，得到
         ``fits`` 形状 ``(n_sample, 7)``；
      5. 参数均值 ``fits.mean(axis=0)``、误差 ``fits.std(axis=0)``
         （``ddof=0``；若 ``'jack'`` 乘 ``sqrt(n_sample-1)``）；
      6. 按 7 个参数名返回均值与 ``*_err``。
    Raises:
        ValueError: ``z_list`` 少于 2 项或 z 含非法取值（来自设计构造）。
        np.linalg.LinAlgError: 样本协方差奇异不可逆。
        其它数值/形状错误由 NumPy 传播。
    Notes:
        * 函数不做参数非负约束或有界约束（``deltaE`` 允许为任意实数）；
          也不检查拟合样本的 finite/状态标签。
        * 误差是逐样本参数散布而非协方差传播，且 bootstrap 用
          ``ddof=0``（若上游期望 ``ddof=1`` 需由调用方换算）。
        * 代码注释特别说明：均值初始化 + χ²>2 换初值是对照原版
          ``fit_ratio→fit_ratio_mean`` 链的 scipy 等价实现。
    """
    (z_set_, tsep_set_, ti_sep_set_, ratio_mean_set_, err_set,
     ratio_samples_fit_, z_list_, _t_sep_list_, _n_remove_) = data_for_fit
    design = _ratio_fit_design(z_set_, tsep_set_, ti_sep_set_, z_list_)
    c_inv = covariance_matrix_inv(ratio_samples_fit_, resam_type)
    whitener = _whitener(c_inv) if optimizer == 'least_squares' else None

    # 均值初始化 + χ²>2 换初值重试（对照原版 fit_ratio→fit_ratio_mean 链，
    # scipy 等价实现：取两轮初值中 χ² 更优者作为逐样本拟合起点）
    y_mean = np.asarray(ratio_mean_set_, dtype=float)
    par_ini = _fit_one(y_mean, z_set_, tsep_set_, ti_sep_set_, z_list_, c_inv,
                       optimizer=optimizer, whitener=whitener,
                       design=design)
    del_mean = y_mean - _ratio_model_from_design(par_ini, design)
    chi2_best = float(del_mean @ c_inv @ del_mean)
    if chi2_best / len(z_set_) > 2.0:
        alt = _fit_one(y_mean, z_set_, tsep_set_, ti_sep_set_, z_list_,
                       c_inv, par_ini=[0.5, -1.5, 0.0, 0.5, -1.5, 0.0,
                                       1.02788], optimizer=optimizer,
                       whitener=whitener, design=design)
        del_alt = y_mean - _ratio_model_from_design(alt, design)
        if float(del_alt @ c_inv @ del_alt) < chi2_best:
            par_ini = alt

    n_samples = ratio_samples_fit_.shape[1]
    fits = np.zeros((n_samples, 7))
    for sample_i in range(n_samples):
        y = ratio_samples_fit_[:, sample_i]
        fits[sample_i] = _fit_one(y, z_set_, tsep_set_, ti_sep_set_,
                                  z_list_, c_inv, par_ini=list(par_ini),
                                  optimizer=optimizer, whitener=whitener,
                                  design=design)

    mean = fits.mean(axis=0)
    # 逐样本 std 使用 ddof=0；jackknife 约定再乘 √(n−1) 重标定。
    err = fits.std(axis=0)
    if resam_type == 'jack':
        # jackknife 误差重标定 std×√(n−1)（原版 fit_ratio.py 同款）
        err = err * np.sqrt(n_samples - 1)
    keys = ['c0_z0', 'c1_z0', 'c2_z0', 'c0_z1', 'c1_z1', 'c2_z1', 'deltaE']
    return {k: mean[i] for i, k in enumerate(keys)} | \
        {f'{k}_err': err[i] for i, k in enumerate(keys)}


# ═══════════════════════════════════════════════════════════════════
# FH 常数拟合与自适应 t_sep 窗口（整合 zengch fit_ratio_FeynmenHellman_new）
# ═══════════════════════════════════════════════════════════════════

def fit_constant_window(c0_zt, kind='boot', seed=0):
    """常数 c0 的协方差加权窗口拟合（照抄 fit_ratio_mean_FeynmenHellman 核）。

    常数模型的全协方差 χ² 极小化有闭式解：
        c0 = (1ᵀC⁻¹d)/(1ᵀC⁻¹1)，χ² = (d−c0)ᵀC⁻¹(d−c0)/(n−1)
    与原版 Minuit 数值结果一致（无优化器依赖）。

    Args:
        c0_zt: (n_tsep, n_sample) 窗口内比值数据（逐重采样样本）。
        kind: 'boot'|'jack'（covariance_matrix_inv 语义）。
    Returns:
        dict(c0, c0_std(逐样本散布), chi2, chi2_nocov, c0_samples,
        n_data, n_sample, fit_status, fit_reason, sample_rank,
        effective_rank)。

    详细说明与数值步骤
    ------------------
    * 输入校验：``kind`` 必须为 ``'boot'`` 或 ``'jack'``（其它值抛
      ``ValueError``）；``c0_zt`` 必须为二维、两轴长度均 >=2、所有元素
      有限（否则抛 ``ValueError``）。参数 ``seed`` 接受但当前闭式实现
      **不使用**（保留接口兼容）。
    * 样本协方差构造（在尝试求逆前先做，以便奇异样本轴被归类为统计
      失败而非泄漏 ``LinAlgError``）：
      ``centered = d - mean(d, axis=1, keepdims=True)``，
      ``covariance = centered @ centered.T / n_sample``；若
      ``kind == 'jack'`` 再乘 ``n_sample - 1``（与
      ``covariance_matrix_inv`` 的 jackknife 约定一致）。注意这里的
      ``d`` 形状为 ``(n_tsep, n_sample)``，``centered @ centered.T`` 对
      样本轴求和。
    * 秩门：调用 ``_fitter.covariance_sample_rank(covariance)`` 与
      ``covariance_effective_rank(covariance, None)``；若任一小于
      ``n_data = c0_zt.shape[0]``，返回失败字典
      （``fit_status='statistically_unidentifiable'``，原因说明所需
      全秩 n 与当前秩），``c0/chi2/...`` 为 NaN、``c0_samples`` 全 NaN、
      ``sample_rank/effective_rank`` 填实际值。构建秩时若抛出
      ``LinAlgError/ValueError`` 也返回结构化失败（rank 记 0）。
    * 闭式常数拟合：``c_inv = covariance_matrix_inv(d, resam_type=kind)``；
      若求逆抛 ``LinAlgError`` 或结果含非有限值，返回失败字典。令
      ``ones = 1`` 向量，``denom = 1ᵀ C⁻¹ 1``（非有限或 0 时失败），
      ``c0 = (1ᵀ C⁻¹ d̄)/denom``，其中 ``d̄ = d.mean(axis=1)``；
      ``r = d̄ - c0``；``chi2 = rᵀ C⁻¹ r / max(n_data - 1, 1)``；另算
      不相关（对角）版本
      ``chi2_nocov = rᵀ diag(1/max(std²,1e-30)) r / max(n_data-1,1)``，
      其中 ``std = d.std(axis=1)``（ddof=0），仅作诊断对照，不用于
      状态门。
    * 逐样本重拟合：``per = C⁻¹ d``（形状 ``(n_data, n_sample)``），
      ``c0_samples = (1ᵀ per)/denom``（每列一个样本的闭式 c0）；
      ``c0_std = np.std(c0_samples)``（ddof=0）。若 ``c0/chi2/chi2_nocov/
      c0_samples`` 任一含非有限值，返回失败字典（reason 指出 constant
      covariance fit produced non-finite values）。
    * 成功时返回 ``fit_status='identifiable'``、``fit_reason='identifiable'``
      及全部字段；失败时 ``fit_status='statistically_unidentifiable'``，
      不会把奇异协方差静默替换为伪逆。

    Notes:
        * 返回的 ``c0`` 是常数平台均值，``chi2`` 已除以 ``n_data-1``；
          ``effective_rank`` 使用 ``svdcut=None``（不做 SVD 调节）。
        * 该函数在 ``pyqcd.renorm._tmd`` 的 staple 平台拟合中也直接
          被调用，字段名/失败语义属于跨模块契约，修改需同步测试。
    """
    if kind not in ('boot', 'jack'):
        raise ValueError("kind must be either 'boot' or 'jack'")

    d = np.asarray(c0_zt, dtype=float)
    if d.ndim != 2:
        raise ValueError("c0_zt 必须为 (n_tsep, n_sample) 二维数组")
    if d.shape[0] < 2 or d.shape[1] < 2:
        raise ValueError("常数拟合至少需要 2 个 t_sep 和 2 个样本")
    if not np.isfinite(d).all():
        raise ValueError("c0_zt 必须全部有限")

    n, n_sample = d.shape
    resam_type = kind

    def _failure(reason, sample_rank, effective_rank):
        return {
            'c0': np.nan,
            'c0_std': np.nan,
            'chi2': np.nan,
            'chi2_nocov': np.nan,
            'c0_samples': np.full(n_sample, np.nan),
            'n_data': int(n),
            'n_sample': int(n_sample),
            'fit_status': 'statistically_unidentifiable',
            'fit_reason': str(reason),
            'sample_rank': int(sample_rank),
            'effective_rank': int(effective_rank),
        }

    # The sample covariance is formed before attempting the inverse so that a
    # singular sample axis is reported as a statistical failure, rather than
    # leaking ``LinAlgError`` or being silently replaced by a pseudoinverse.
    # 与 covariance_matrix_inv 相同公式：boot=Σ/n，jack=Σ/n*(n-1)。
    centered = d - d.mean(axis=1, keepdims=True)
    covariance = centered @ centered.T / n_sample
    if resam_type == 'jack':
        covariance *= n_sample - 1

    try:
        from ._fitter import covariance_effective_rank, covariance_sample_rank
        sample_rank = int(covariance_sample_rank(covariance))
        effective_rank = int(covariance_effective_rank(covariance, None))
    except (np.linalg.LinAlgError, ValueError) as error:
        return _failure(
            f"sample covariance rank could not be established: {error}",
            0, 0)

    # 常数模型可辨识要求样本轴协方差满秩 n；否则不尝试伪逆。
    if sample_rank < n or effective_rank < n:
        return _failure(
            f"sample covariance rank={sample_rank}, effective rank="
            f"{effective_rank}; full rank {n} is required for the constant "
            "covariance inverse",
            sample_rank, effective_rank)

    try:
        c_inv = covariance_matrix_inv(d, resam_type=resam_type)
    except np.linalg.LinAlgError as error:
        return _failure(
            f"constant covariance inverse is unavailable: {error}",
            sample_rank, effective_rank)
    if not np.isfinite(c_inv).all():
        return _failure(
            "constant covariance inverse contains non-finite values",
            sample_rank, effective_rank)

    # 闭式 GLS：denom=1ᵀ C⁻¹ 1，c0=(1ᵀ C⁻¹ d̄)/denom。
    ones = np.ones(n)
    denom = ones @ c_inv @ ones
    if not np.isfinite(denom) or denom == 0.0:
        return _failure(
            "constant covariance inverse has an invalid constant-model "
            "normalization",
            sample_rank, effective_rank)
    c0 = (ones @ c_inv @ d.mean(axis=1)) / denom
    r = d.mean(axis=1) - c0
    chi2 = float(r @ c_inv @ r) / max(n - 1, 1)
    # 对角（忽略相关）χ² 仅作诊断量；1e-30 防止零方差除零。
    c_inv_nocov = np.diag(1.0 / np.maximum(d.std(axis=1) ** 2, 1e-30))
    chi2_nocov = float(r @ c_inv_nocov @ r) / max(n - 1, 1)
    # 逐样本重拟合（同闭式，逐列）：C⁻¹ d 的第 i 列为样本 i 的加权向量。
    per = c_inv @ d                       # (n, nsam)
    num = ones @ per                      # (nsam,)
    c0_samples = num / denom
    values = (c0, chi2, chi2_nocov, c0_samples)
    if not all(np.isfinite(value).all() for value in values):
        return _failure(
            "constant covariance fit produced non-finite values",
            sample_rank, effective_rank)
    return {'c0': float(c0), 'c0_std': float(np.std(c0_samples)),
            'chi2': chi2, 'chi2_nocov': chi2_nocov,
            'c0_samples': c0_samples, 'n_data': int(n),
            'n_sample': int(n_sample), 'fit_status': 'identifiable',
            'fit_reason': 'identifiable', 'sample_rank': sample_rank,
            'effective_rank': effective_rank}


def fh_adaptive_windows(delta, t_sep_vals, t_do0, t_up0, chi2_limit=1.5,
                        t_floor=None, z_max=None, kind='boot', seed=0,
                        verbose=False, logger=print):
    """χ² 上限驱动的逐 z 自适应 t_sep 窗口滑动（c0_vs_z_FeynmenHellman 语义）。

    每 z 从上一 z 收敛窗起步：窗口宽度取初始窗包含的 t_sep 点数，χ² 超限则
    按严格递增的真实 t_sep 索引右移；未超限则按索引尝试左移一步收紧
    （下界保护 t_floor，仍超限即回退）。
    小 z（< z_direct=6）直接沿用初始窗（原版约定：z≤5 不滑窗）。

    Args:
        delta: (nz, n_tsep, n_sample) 比值数据。
        t_sep_vals: (n_tsep,) 严格递增且无重复的真实 t_sep 值
            （与第二维逐项对应）。
        t_do0/t_up0: 初始窗口 [下, 上]（含端点，按 t_sep_vals 取值）。
        chi2_limit: 右移触发的 χ² 上限。
        t_floor: 窗口下界（None 时取 min(t_sep_vals)）。
    Returns:
        records: [{'z', 't_do', 't_up', 'fit'(fit_constant_window dict),
                  'status'('chi2_accepted'|'chi2_exceeded'|fit status),
                  'fit_status', 'fit_reason'}]

    详细说明（输入/滑动规则/边界）
    ------------------------------
    * 参数补充：``z_max`` 若给定则只处理前 ``min(z_max, nz)`` 个 z
      （None 处理全部 nz）；``kind`` 传给 ``fit_constant_window`` 作为
      covariance 约定（``'boot'``/``'jack'``）；``seed`` 原样传给内部
      拟合（当前闭式实现未使用）；``verbose=True`` 时通过 ``logger``
      打印每个 z 的窗/状态。
    * 输入校验（抛 ``ValueError``）：``delta`` 非三维；
      ``t_sep_vals`` 非一维/含重复或非严格递增；``delta.shape[1]`` 与
      ``t_sep_vals`` 长度不等；``delta`` 含非有限值；初始窗
      ``[t_do0, t_up0]`` 覆盖的 ``t_sep_vals`` 点数不足 2。
    * 窗口表示：``initial = flatnonzero((t_vals >= t_do0) & (t_vals <=
      t_up0))``，固定点数 ``window_size = initial.size``，起始索引
      ``last_start = initial[0]``。窗口边界由 ``_bounds(start)`` 取
      ``(t_vals[start], t_vals[start+window_size-1])``，因此实际物理
      宽度会随 ``t_sep_vals`` 的间距变化，但点数恒定。
    * 逐 z 流程（源码顺序）：
      1. ``start = last_start``（继承上一 z 的起点；z=0 用初始窗起点）；
         先 ``_fit(z, start)`` 并在 ``_fit_is_usable`` 为真（拟合状态为
         ``'identifiable'`` 或 ``'prior_constrained'`` 且 ``chi2``
         有限）时继续；不可用则直接用其 fit_status 作为 record 的
         ``status``，记录并保持 ``last_start`` 不变，跳到下一 z。
      2. 仅当 ``z >= 6`` 才滑动（``z<6`` 直接沿用当前窗，不对 χ² 做
         任何检查/移动）。若 ``fit['chi2'] > chi2_limit``：循环
         ``start += 1`` 右移（每次 ``start + window_size > t_vals.size``
         则停止），重拟合并检查；一旦拟合不可用即 break（此时后续
         状态取 fit_status 而非 chi2_exceeded）。循环条件在本次 fit
         可用但 χ² 仍超限时继续右移；右移到数组末端仍超限则停在最后
         合法窗。
      3. 右移结束且当前 fit 可用、χ² <= limit、``start > 0`` 且
         ``t_vals[start - 1] >= t_floor`` 时，尝试左移一步
         ``trial_start = start - 1``；仅当 trial 可用且
         ``trial['chi2'] <= chi2_limit`` 才接受（否则保持原窗）。
      4. 生成最终 record：``z``、``t_do``/``t_up``、
         ``fit``（含 c0/c0_std/chi2/... 的完整字典）、``status``：
         拟合不可用时为 fit_status，可用时为
         ``'chi2_accepted'``（chi2<=limit）或 ``'chi2_exceeded'``
         （超限但无更优窗可移）；``fit_status`` 与
         ``fit_reason``（取 fit.get('fit_status'/'fit_reason')，缺失则
         'unavailable'）。``last_start = start`` 供下一 z 继承。
    * 返回 ``records`` 列表长度等于处理的 z 数（含失败 z，不丢行），
      顺序从 z=0 递增；调用方可直接遍历做 c0(z) 汇总。

    Notes:
        * 右移增加 ``start``（向更大的 t_sep）以降低短时污染导致的
          高 χ²；左移收紧窗口以保留更多早期时间点；这是工程启发式，
          不是全局最优/无偏窗选择，状态标签要如实传递，不能把
          chi2_exceeded 当作物理有效平台。
        * ``t_floor`` 只限制左移边界，不限制右移；``t_floor`` 若给定
          为 int，即使不在 ``t_sep_vals`` 中也直接按数值比较。
        * 小 z 不滑窗但会继承上一 z 的 ``last_start``：因此 z<6 的窗
          可能因前面 z（若从 z>=6 开始才有滑动）没有变化而等于初始
          窗；文档/源码的“z≤5 不滑窗”指不执行滑动分支，不是重置窗口。
    """
    delta = np.asarray(delta, dtype=float)
    t_vals = np.asarray(t_sep_vals, dtype=int)
    if delta.ndim != 3:
        raise ValueError("delta 必须为 (nz, n_tsep, n_sample) 三维数组")
    if t_vals.ndim != 1 or np.any(np.diff(t_vals) <= 0):
        raise ValueError("t_sep_vals must be one-dimensional and strictly increasing")
    if delta.shape[1] != t_vals.size:
        raise ValueError(
            "delta 的 t_sep 轴必须与 t_sep_vals 长度一致")
    if not np.isfinite(delta).all():
        raise ValueError("delta 必须全部有限")
    t_floor = int(t_floor) if t_floor is not None else int(t_vals.min())
    z_total = delta.shape[0] if z_max is None else min(z_max,
                                                       delta.shape[0])
    records = []
    # 初始窗由真实 t_sep 值范围 [t_do0,t_up0] 筛选，固定点数 window_size；
    # 后续滑动保持点数不变，仅移动 start 索引。
    initial = np.flatnonzero((t_vals >= t_do0) & (t_vals <= t_up0))
    if initial.size < 2:
        raise ValueError(
            f"初始窗口 [{t_do0},{t_up0}] 内不足 2 个 t_sep")
    window_size = int(initial.size)
    last_start = int(initial[0])

    def _bounds(start):
        return (int(t_vals[start]),
                int(t_vals[start + window_size - 1]))

    def _fit(z, start):
        return fit_constant_window(
            delta[z, start:start + window_size], kind=kind, seed=seed)

    def _fit_is_usable(fit):
        return (fit.get('fit_status') in ('identifiable', 'prior_constrained')
                and np.isfinite(fit.get('chi2', np.nan)))

    for z in range(z_total):
        start = last_start
        do, up = _bounds(start)
        fit = _fit(z, start)
        fit_status = str(fit.get('fit_status', 'unavailable'))
        if not _fit_is_usable(fit):
            status = fit_status
            records.append({
                'z': z, 't_do': do, 't_up': up, 'fit': fit,
                'status': status, 'fit_status': fit_status,
                'fit_reason': str(fit.get(
                    'fit_reason', 'fit status is unavailable')),
            })
            if verbose:
                logger(f"z={z}: window=[{do},{up}] status={status} "
                       f"reason={fit.get('fit_reason', 'unavailable')}")
            last_start = start
            continue
        if z >= 6:                        # 小 z 直接用初始/继承窗
            # χ² 超限时右移一格（增大 t_sep 以避开短时污染）；点数固定，
            # 到时间轴末端停止；中途拟合不可用则保持当前窗状态并退出滑动。
            while fit['chi2'] > chi2_limit:
                next_start = start + 1
                if next_start + window_size > t_vals.size:
                    break
                start = next_start
                do, up = _bounds(start)
                fit = _fit(z, start)
                if not _fit_is_usable(fit):
                    break
            # 若当前窗合格则尝试左移一步收紧（更低 t_sep 提供更多数据）；
            # 仅当左移窗仍合格才接受，否则回退原窗。
            if _fit_is_usable(fit) and fit['chi2'] <= chi2_limit \
                    and start > 0 \
                    and t_vals[start - 1] >= t_floor:
                trial_start = start - 1
                trial = _fit(z, trial_start)
                if (_fit_is_usable(trial)
                        and trial['chi2'] <= chi2_limit):
                    start = trial_start
                    do, up = _bounds(start)
                    fit = trial
        fit_status = str(fit.get('fit_status', 'unavailable'))
        if not _fit_is_usable(fit):
            status = fit_status
        else:
            status = ('chi2_accepted' if fit['chi2'] <= chi2_limit
                  else 'chi2_exceeded')
        records.append({'z': z, 't_do': do, 't_up': up, 'fit': fit,
                        'status': status, 'fit_status': fit_status,
                        'fit_reason': str(fit.get(
                            'fit_reason', 'fit status is unavailable'))})
        if verbose:
            if _fit_is_usable(fit):
                logger(f"z={z}: window=[{do},{up}] "
                       f"c0={fit['c0']:.4g}±{fit['c0_std']:.2g} "
                       f"chi2={fit['chi2']:.3g} status={status}")
            else:
                logger(f"z={z}: window=[{do},{up}] status={status} "
                       f"reason={fit.get('fit_reason', 'unavailable')}")
        last_start = start
    return records
