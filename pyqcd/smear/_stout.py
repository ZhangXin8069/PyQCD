"""
Stout 涂抹（Morningstar–Peardon 2004）——空间三方向指数化 UV 正则化
=====================================================================

模块定位
--------
本模块实现 Stout 规范链接涂抹，是 ``pyqcd.smear`` 中与 HYP 并列的
平滑方案。它照抄 ``refer/sush/lqcddb/src/lqcddb/base/smear_gauge.py``
的生产实现逻辑，适配 PyQCD 张量布局 ``(Nt,Nz,Ny,Nx,4,Nc,Nc)`` 与
后端适配层（numpy/cupy/torch 通用，不 import ``refer``）。参考系综
真实蒸馏数据使用 ``nstep=20, ρ=0.12``（``stout_smear_20_0.12``）。

物理背景与公式
--------------
Stout 每步只对**空间方向** ``μ ∈ {0:x, 1:y, 2:z}`` 更新，时间链接
``μ=3`` 保持原样。对每个空间方向，先求两个横向空间方向 ν≠μ 的正反
staple 之和（与 HYP/Stout 相同横向几何，但侧边/中间都取当前 U）::

    C_μ(x) = Σ_{ν≠μ, 空间} [
        U_ν(x) · U_μ(x+ν̂) · U_ν†(x+μ̂)
      + U_ν†(x−ν̂) · U_μ(x−ν̂) · U_ν(x−ν̂+μ̂)
    ]

然后构造（``U†`` 为厄米共轭）::

    Ω = ρ · C_μ · U_μ†
    Q = ½i (Ω† − Ω) − Tr[½i(Ω† − Ω)]/Nc · I      （Hermitian 无迹）

再计算酉矩阵指数 ``exp(iQ)`` 并更新::

    U_μ^new = exp(iQ) · U_μ

``exp(iQ)`` 用 SU(3) Cayley–Hamilton 闭式：对 Hermitian 无迹 Q，
``Q²``/``Q³`` 可由 ``c1=Tr(Q²)/2``、``c0=Tr(Q³)/3`` 参数化，特征值
写成 ``u ± iw``，用 ``θ = arccos(c0/c0_max)`` 得
``u = sqrt(c1/3) cos(θ/3)``、``w = sqrt(c1) sin(θ/3)``，再算系数
``f0,f1,f2``（含小 w 的 sinc 级数与大 w 精确 sin(w)/w 分支），
最终 ``exp(iQ)=f0 I + f1 Q + f2 Q²``。小角 ``c1<1e-30`` 视为
``Q≈0``，强制 ``exp(iQ)=I`` 避免 0/0。该过程无显式重投影，输出
保持在 SU(3)（假设输入为 SU(3)、使用默认 ``traceless=True``）。

张量与方向约定
--------------
* 输入 ``gauge`` 形状 ``(Nt,Nz,Ny,Nx,4,Nc,Nc)``（方向标签
  ``0=x,1=y,2=z,3=t``，轴 ``axis=3−direction``）；默认 Nc=3
  （Cayley–Hamilton 参数化按 3×3 推导，但公式中的 Nc 取自输入
  末轴，物理上仍为 SU(3)）。
* 正反 staple 的平移/共轭规则同 ``_hyp._staple_pair``（但本文件
  独立实现，不跨文件调用）：``roll(-1)`` 取 +1 方向，``roll(+1)``
  取 −1 方向，回程用 ``.conj()`` + einsum 指标交换实现 ``M†``。

公开 API
--------
* ``stout_smear(gauge, nstep=20, rho=0.12, verbose=False, logger=None,
  traceless=True)``：主入口，迭代 nstep 步 Stout 涂抹。

内部辅助
--------
* ``_staple_pair(U, mu, nu)``：计算单个方向 μ 的 ±ν 正反 staple 之和
  （注意与 ``_hyp._staple_pair`` 签名/含义不同：这里从整场 ``U`` 内
  取 ``U_mu/U_nu``，返回 μ 方向 staple）。
* ``_np_view(U)``：后端数组转 numpy 仅用于日志作用量打印。

上下游与调用方
--------------
* 上游：``pyqcd.tools._backend.get_backend``、``pyqcd.lattice._constants.Nc``；
  verbose 且到达日志步时延迟导入
  ``pyqcd.renorm._gradient_flow.flow_action_density`` 计算作用量密度
  用于进度输出（不参与涂抹本身）。
* 下游：``pyqcd.smear.__init__`` 导出 ``stout_smear``；测试覆盖
  SU(3) 保持、平滑场作用量下降、平场不动、时间链不变；部分物理链
  把它作为梯度流之外的涂抹对照。
* 数据流：后端 gauge → 每步新数组 ``U_new`` → 返回最终后端数组；
  不读写文件，不修改输入。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.smear import stout_smear
    U_s = stout_smear(U)                         # 默认 20 步, ρ=0.12
    U_5 = stout_smear(U, nstep=5, rho=0.12, verbose=True)

注意事项与边界
--------------
1. ``nstep`` 必须是非 bool 的 Python/NumPy 整数且 ≥0（否则
   ``ValueError``）；``nstep=0`` 返回 ``U + zeros_like(U)`` 独立副本，
   不修改输入。
2. ``traceless=False`` 是**刻意复刻参考实现的诊断/对照路径**：源码
   把迹扣除语句写在未生效/被丢弃的中间量上，Q 实际保留迹；且
   ``ratio`` 的 clip 也仅在 ``traceless=True`` 时执行。该模式不保证
   酉性/SU(3)，仅用于与冻结参考逐位对照，**不应作为物理涂抹**。
3. 时间方向链接 ``μ=3`` 在每步直接复制到 ``U_new``，不参与 staple，
   保证时间链不变。
4. 日志（``verbose=True``）默认 ``logger=print``，每步更新后按
   ``max(nstep//5, 1)`` 间隔及最后一步打印作用量；其中转 numpy 的
   ``_np_view`` 可能产生设备同步/拷贝开销，仅影响诊断输出。
5. 代码使用 ``np.errstate(invalid='ignore', divide='ignore')`` 抑制
   ``Q≈0`` 格点处 ``f_denom=inf×0`` 的良性警告，随后用
   ``cp.where(small, …)`` 替换为精确 I；数值上不属于错误。
"""
from __future__ import annotations

import numpy as np

from ..tools._backend import get_backend
from ..lattice._constants import Nc


def _staple_pair(U, mu, nu):
    """(μ,ν) 空间平面的前后向 staple 贡献：S(U; μ, ν)。

    计算（注意返回的是 **μ 方向** 的两个横向 ν staple 之和，而非 ν
    方向；与 ``_hyp._staple_pair`` 的参数含义不同）::

        S = U_ν(x)·U_μ(x+ν̂)·U_ν†(x+μ̂)
          + U_ν†(x−ν̂)·U_μ(x−ν̂)·U_ν(x−ν̂+μ̂)

    pyqcd 方向约定：μ∈{0:x,1:y,2:z,3:t}，格点轴 = 3−μ
    （x↔axis3(Nx), y↔axis2(Ny), z↔axis1(Nz), t↔axis0(Nt)，与 _hyp 一致）。

    Parameters
    ----------
    U : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        当前迭代步的完整规范链接场。
    mu, nu : int
        方向标签；本函数由 ``stout_smear`` 在空间方向 ``0..2`` 内调用。

    Returns
    -------
    backend array, shape (Nt,Nz,Ny,Nx,Nc,Nc)
        两条正反 ν staple 之和（未乘 ρ/权重，每个格点 3×3 矩阵）。
    """
    cp = get_backend()
    e = cp.einsum
    a_mu, a_nu = 3 - mu, 3 - nu
    Um = U[..., mu, :, :]
    Un = U[..., nu, :, :]
    # 正向：U_ν(x)·U_μ(x+ν̂)·U_ν†(x+μ̂)
    # Un 取 x；Um 用 roll(-1,axis=a_nu) 取 x+ν；Un† 用 roll(-1,axis=a_mu)
    # 取 x+μ 后 .conj()，并用 "...cb" 模式实现指标转置（M†）。
    t1 = e("...ab,...bc->...ac", Un, cp.roll(Um, -1, axis=a_nu))
    t1 = e("...ab,...cb->...ac", t1, cp.roll(Un, -1, axis=a_mu).conj())
    # 反向：U_ν†(x−ν̂)·U_μ(x−ν̂)·U_ν(x−ν̂+μ̂)
    # roll(+1) 取 x−ν；"...ba" 对首因子转置得到 U_ν†(x−ν)；
    # 最后一项在 x−ν 处再向 +μ roll(-1,axis=a_mu) 得 x−ν+μ。
    t2 = e("...ba,...bc->...ac", cp.roll(Un, 1, axis=a_nu).conj(),
           cp.roll(Um, 1, axis=a_nu))
    t2 = e("...ab,...bc->...ac", t2,
           cp.roll(cp.roll(Un, 1, axis=a_nu), -1, axis=a_mu))
    return t1 + t2


def stout_smear(gauge, nstep=20, rho=0.12, verbose=False, logger=None,
                traceless=True):
    """Stout 规范链接涂抹（空间三方向，时间方向保持）。

    迭代 ``nstep`` 步：每步对 μ=0,1,2 计算两个横向 ν∈{0,1,2}\\{μ} 的
    正反 staple 之和 ``C_μ``，构造 ``Ω=ρ C_μ U_μ†`` 与无迹 Hermitian
    ``Q=½i(Ω†−Ω)−tr(·)/Nc I``，再用 SU(3) Cayley–Hamilton 闭式
    计算 ``exp(iQ)`` 并更新 ``U_new[μ]=exp(iQ)U[μ]``；时间方向 μ=3
    原样复制。具体公式与参数见模块文档。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        输入规范场（通常为 SU(3) 链接）。
    nstep : int, default 20
        迭代步数，必须为非 bool Python/NumPy 整数且 ≥0；默认 20 对齐
        真实系综 ``stout_smear_20_0.12``。
    rho : float, default 0.12
        涂抹权重 ρ，每步乘在 ``C_μ U_μ†`` 上（生产默认 0.12）。
    verbose : bool, default False
        是否打印每步（及最后一步/每约 20% 步）作用量密度进度。
    logger : callable or None, default None
        日志函数（签名同 ``print``）；``None`` 时使用 ``print``。
    traceless : bool, default True
        是否从 Q 中扣除迹（做 su(Nc) 投影）。``False`` 为复刻 sush
        参考实现的诊断路径：其迹扣除未作用于实际 Q（Q 保留迹），并且
        后续 ratio 不做 [0,1] clip；仅用于对照单测逐位复现，不保证
        物理 SU(3) 结果。

    Returns
    -------
    backend array, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        涂抹 ``nstep`` 步后的规范场，与输入同后端；输入 ``gauge`` 不被
        修改（每步构造新的 ``U_new``，返回新数组；``nstep=0`` 也返回
        独立副本）。

    Raises
    ------
    ValueError
        当 ``nstep`` 不是非 bool 整数或为负时抛出。

    Notes
    -----
    * 每步 ``U_new = zeros_like(U)`` 后先复制时间方向 ``U[...,3]``；
      只对空间 μ=0..2 更新，因此时间链接在整次涂抹中严格不变。
    * 数值稳定处理：``small = c1 < 1e-30`` 的格点上 ``Q≈0``，最终
      ``f0=1, f1=f2=0``（I 保护），避免 ``f_denom=1/(9u²−w²)`` 的 0/0
      与 ``0×inf`` NaN；``np.errstate`` 抑制被后续 where 覆盖的警告。
    * 非平凡相位：``c0<0`` 格点做 f0_im/f1_re/f2_im 的符号翻转（与
      sush 生产实现的等价相位修正，见代码注释），不能删除该分支，
      否则大 Q 格点指数化错误。
    * ``logger`` 日志输出中的 ``flow_action_density`` 来自
      ``pyqcd.renorm._gradient_flow``（延迟导入），只用于显示，不参与
      更新。

    Examples
    --------
    >>> U2 = stout_smear(U, nstep=20, rho=0.12)
    >>> U0 = stout_smear(U, nstep=0)   # 独立副本，U0 与 U 数值相同
    """
    cp = get_backend()
    e = cp.einsum
    log = logger or print
    U = cp.asarray(gauge)
    if (isinstance(nstep, (bool, np.bool_))
            or not isinstance(nstep, (int, np.integer))
            or nstep < 0):
        raise ValueError(f"nstep 必须为非负整数，收到 {nstep!r}")
    if nstep == 0:
        # 零步返回独立副本，维持所有权契约（下游可安全原地写）。
        return U + cp.zeros_like(U)
    eye = cp.eye(Nc, dtype=U.dtype)

    for step in range(nstep):
        U_new = cp.zeros_like(U)
        U_new[..., 3, :, :] = U[..., 3, :, :]     # 时间方向不涂抹
        for mu in range(3):                        # 空间 x/y/z
            acc = None
            for nu in range(3):
                if nu == mu:
                    continue
                s = _staple_pair(U, mu, nu)
                acc = s if acc is None else acc + s
            # Ω = ρ·C·U†：C 为两横向 ν staple 之和；einsum "...ab,...cb"
            # 将 U† 的 (c,b) 指标与 acc 的 (a,b) 收缩成 (a,c)。
            Om = rho * e("...ab,...cb->...ac", acc, U[..., mu, :, :].conj())
            # Q = ½i(Ω† − Ω)：先交换最后两轴取 Ω†，保证厄米性（数值上）。
            Q = 0.5j * (Om.conj().swapaxes(-1, -2) - Om)
            if traceless:
                # 减去每格点 Tr(Q)/Nc 的标量单位阵，得到无迹 Hermitian Q。
                tr = e("...aa->...", Q)
                Q = Q - eye * (tr / Nc)[..., None, None]
            # traceless=False：复刻 sush 参照行为（其迹扣除行作用于被丢弃的
            # 临时数组，Q 实际保留迹）——仅用于对照单测逐位复现

            # SU(3) Cayley–Hamilton：exp(iQ) = f0 I + f1 Q + f2 Q²
            # 标记 c1=Tr(Q²)/2、c0=Tr(Q³)/3；对无迹 Hermitian Q 其特征值
            # 为 u±iw（u,w 实数），用于构造 f0/f1/f2。
            # （Q≈0 的 `small` 格点处 f_denom=inf×0 产生 nan，随后被
            #   cp.where(small, …) 替换——errstate 抑制该良性警告）
            Q_sq = Q @ Q
            with np.errstate(invalid='ignore', divide='ignore'):
                c0 = cp.real(e("...aa->...", Q @ Q_sq)) / Nc
                c1 = cp.real(e("...aa->...", Q_sq)) / 2.0
                small = c1 < 1e-30                   # Q≈0 → exp(iQ)=I 保护
                # 特征值幅度上界 c0_max = 2 (c1/3)^{3/2}；θ=arccos(c0/c0_max)。
                c0_max = 2.0 * (c1 / 3.0) ** 1.5
                parity = cp.asarray(c0 < 0)
                c0_abs = cp.abs(c0)
                ratio = c0_abs / cp.maximum(c0_max, 1e-300)
                if traceless:
                    ratio = cp.clip(ratio, 0.0, 1.0)
                theta = cp.arccos(ratio)
                # 特征值参数 u=sqrt(c1/3)cos(θ/3)、w=sqrt(c1)sin(θ/3)。
                u = cp.sqrt(c1 / 3.0) * cp.cos(theta / 3.0)
                w = cp.sqrt(c1) * cp.sin(theta / 3.0)
                u_sq, w_sq = u ** 2, w ** 2
                e_iu_re, e_iu_im = cp.cos(u), cp.sin(u)
                e_2iu_re, e_2iu_im = cp.cos(2 * u), cp.sin(2 * u)
                cos_w = cp.cos(w)
                # sinc(w)=sin(w)/w 的小 w 泰勒级数（避免 0/0；≤ 5 阶项）。
                sinc_w = 1 - w_sq / 6 * (
                    1 - w_sq / 20 * (1 - w_sq / 42 * (1 - w_sq / 72)))
                large = cp.abs(w) > 0.05               # 大角精确 sinc 分支
                if bool(large.any()):
                    wl = w[large]
                    sinc_w[large] = cp.sin(wl) / wl
                # 9u²−w² 是 Cayley–Hamilton 插值分母（特征值差的组合）。
                f_denom = 1.0 / (9.0 * u_sq - w_sq)
                # 以下 f0/f1/f2 的实/虚部由 exp(i(u±iw)) 插值解析式整理；
                # 保持与参考实现逐项相同（括号、系数不做代数化简以免改浮点序）。
                f0_re = ((u_sq - w_sq) * e_2iu_re
                         + e_iu_re * 8 * u_sq * cos_w
                         + e_iu_im * 2 * u * (3 * u_sq + w_sq) * sinc_w) * f_denom
                f0_im = ((u_sq - w_sq) * e_2iu_im
                         - e_iu_im * 8 * u_sq * cos_w
                         + e_iu_re * 2 * u * (3 * u_sq + w_sq) * sinc_w) * f_denom
                f1_re = (2 * u * e_2iu_re - e_iu_re * 2 * u * cos_w
                         + e_iu_im * (3 * u_sq - w_sq) * sinc_w) * f_denom
                f1_im = (2 * u * e_2iu_im + e_iu_im * 2 * u * cos_w
                         + e_iu_re * (3 * u_sq - w_sq) * sinc_w) * f_denom
                f2_re = (e_2iu_re - e_iu_re * cos_w
                         - e_iu_im * 3 * u * sinc_w) * f_denom
                f2_im = (e_2iu_im + e_iu_im * cos_w
                         - e_iu_re * 3 * u * sinc_w) * f_denom
            # c0<0 时 u/w 相位修正（sush 生产实现的等价符号翻转）
            if bool(parity.any()):
                f0_im = cp.asarray(f0_im)
                f1_re = cp.asarray(f1_re)
                f2_im = cp.asarray(f2_im)
                f0_im[parity] *= -1
                f1_re[parity] *= -1
                f2_im[parity] *= -1
            # Q≈0 格点强制 f0=1, f1=f2=0，其余格点保持解析系数；
            # 同时把实/虚部拼回复数系数。
            zero = cp.zeros_like(f0_re)
            one = cp.ones_like(f0_re)
            is_s = bool(small.any())
            f0_r = cp.where(small, one, f0_re) if is_s else f0_re
            f1_r = cp.where(small, zero, f1_re) if is_s else f1_re
            f2_r = cp.where(small, zero, f2_re) if is_s else f2_re
            f0_i = cp.where(small, zero, f0_im) if is_s else f0_im
            f1_i = cp.where(small, zero, f1_im) if is_s else f1_im
            f2_i = cp.where(small, zero, f2_im) if is_s else f2_im

            # exp(iQ) = f0 I + f1 Q + f2 Q²（分量实虚部拼回复数后批量矩阵组合）。
            F = (f2_r + 1j * f2_i)[..., None, None] * Q_sq \
                + (f1_r + 1j * f1_i)[..., None, None] * Q \
                + (f0_r + 1j * f0_i)[..., None, None] * eye
            # U_new[μ] = exp(iQ) U[μ]；"...ab,...bc->...ac" 批量 3×3 乘法。
            U_new[..., mu, :, :] = e("...ab,...bc->...ac",
                                     F, U[..., mu, :, :])
        U = U_new
        if verbose and (step + 1 == nstep or (step + 1) % max(nstep // 5, 1) == 0):
            # 诊断日志：把 U 转 host 后计算 Wilson 作用量密度平均。
            from ..renorm._gradient_flow import flow_action_density
            log(f"  [stout] step {step + 1}/{nstep} "
                f"E={float(np.mean(flow_action_density(_np_view(U)))):.6g}")
    return U


def _np_view(U):
    """后端数组 → numpy（仅日志用）。

    CuPy/部分适配数组有 ``.get()``（同步拷回 host）；numpy 数组直接
    ``np.asarray``；torch Tensor 若无 ``.get`` 经 ``np.asarray`` 可能
    需要 CPU/无 grad（仅在 verbose 诊断路径触发，调用方已确保是
    普通数值张量）。
    """
    if hasattr(U, 'get'):
        return U.get()
    return np.asarray(U)
