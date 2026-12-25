"""
HYP 涂抹（Hasenfratz–Knechtli 2001，四维三级排除方向超立方平滑）
==================================================================

模块定位
--------
实现标准四维 HYP（Hypercubic blocking）规范链接涂抹，是 ``pyqcd.smear``
中与 Stout 并列的 UV 正则化方案；与梯度流不同，HYP 是有限步、无流
时间参数的代数平均，常用于比较涂抹对算符/谱学量的影响。

物理背景与公式
--------------
标准四维 HYP 使用三级嵌套、每级排除已用方向的结构（每一层都以**原始**
``U_μ`` 作为基链接，而不是上一级结果）：

1. 第 3 层 ``\\bar V_{μ;νρ}``（排除 ν、ρ 后剩 1 个方向 η，含 ±η 两个
   staple）::

       \\bar V_{μ;νρ} = Proj[(1−α₃) U_μ
                              + (α₃/2) Σ_{±η, η∉{μ,ν,ρ}} staple]

2. 第 2 层 ``\\tilde V_{μ;ν}``（ρ 遍历另两个方向，共 4 个 staple；
   staple 的“侧边/中间”取第 3 层的 ``\\bar V``）::

       \\tilde V_{μ;ν} = Proj[(1−α₂) U_μ
                              + (α₂/4) Σ_{±ρ, ρ∉{μ,ν}} staple(\\bar V)]

3. 第 1 层 ``V_μ``（ν 遍历其余 3 个方向，共 6 个 staple）::

       V_μ = Proj[(1−α₁) U_μ
                   + (α₁/6) Σ_{±ν, ν≠μ} staple(\\tilde V)]

其中 ``Proj`` 是 ``proj_su3``（极分解到 SU(3)）。标准参数
``(α₁, α₂, α₃) = (0.75, 0.6, 0.3)``；``α₁=0`` 时返回独立副本（恒等）。

张量与方向约定
--------------
* ``U`` 形状 ``(Nt, Nz, Ny, Nx, 4, Nc, Nc)``，方向标签
  ``0=x, 1=y, 2=z, 3=t``；坐标轴 ``axis = 3 − direction``（``_staple_pair``
  中 ``a_mu=3−mu``、``a_nu=3−nu``）。
* 全部运算在 ``pyqcd.tools._backend.get_backend()`` 的活动后端上进行
  （numpy/cupy/torch）；输出与输入同形状、同后端。
* ``V3`` 对排除方向 ``(ν,ρ)`` 对称，故用 ``_v3_key`` 排序后的字典键
  缓存（每对无序排除方向只算一次）。

公开 API
--------
* ``proj_su3(A)``：批量矩阵 SVD 极分解投影到 SU(3)。
* ``hyp_smear(U, alpha1=0.75, alpha2=0.6, alpha3=0.3)``：完整三级 HYP。

上下游与调用方
--------------
* 上游：仅 ``pyqcd.tools._backend``；不依赖 ``operator``/``renorm``。
* 下游：``pyqcd.smear.__init__`` 导出 ``hyp_smear``/``proj_su3``；
  测试与涂抹对比脚本调用；Stout 的 ``_staple_pair`` 与本模块共享
  正反 staple 几何但为独立实现（各自维护，避免跨文件耦合）。
* 数据流：后端 gauge 数组 → 同布局涂抹数组；不读写文件。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.smear import hyp_smear
    V = hyp_smear(U)                       # 标准 α=(0.75, 0.6, 0.3)
    V2 = hyp_smear(U, alpha1=0.5, alpha2=0.5, alpha3=0.25)

注意事项与边界
--------------
1. ``U`` 必须是 7 维规范数组；实现不显式校验 shape（错误 shape 会在
   切片/广播处报错），调用方应保证 ``(Nt,Nz,Ny,Nx,4,Nc,Nc)``。
2. ``proj_su3`` 使用 SVD 而非 eigh：numpy 批量 eigh 的特征向量相位在
   不同数组形状下不一致，SVD 的 ``U·V†`` 构造更稳健；最后乘
   ``det(P)^(-1/3)`` 把 det 归一为 1。
3. ``alpha1=0`` 的快速路径返回 ``U + zeros_like(U)``（独立数组），
   不修改输入；``alpha2=0`` 或 ``alpha3=0`` 时相应层退化为原始
   ``U_mu`` 链接（仍走投影/组合结构）。
4. HYP 每级都调用 ``proj_su3``，输出保持在 SU(3)；不会改变张量布局。
"""
from __future__ import annotations

import numpy as np

from ..tools._backend import get_backend


def proj_su3(A):
    """批量颜色矩阵投影到 SU(3)：SVD 极分解 + 相位/行列式归一。

    对任意可逆 3×3 矩阵（批量最后两轴），计算 SVD
    ``A = U · Σ · V†``，令 ``P = U · V†``（极分解的酉部分，去掉
    Hermitian 正定因子 Σ），再乘 ``det(P)^(−1/3)`` 把 ``det`` 调到 1，
    得到 SU(3) 矩阵。相比基于 ``eigh(A†A)`` 的极分解，SVD 的相位在
    不同批量形状下更一致、数值更稳健。

    Parameters
    ----------
    A : array-like
        任意前导批量轴 + 末尾 ``(3, 3)``（更一般 Nc×Nc 也可）的复数
        颜色矩阵栈，必须为可逆矩阵（SVD 本身总可算，但零奇异值会使
        det(P) 为 0，``0**(−1/3)`` 产生 inf/nan）。

    Returns
    -------
    backend array
        同 ``A`` 形状的 SU(Nc) 投影矩阵；若 ``A`` 本身为 SU(3) 则与
        ``A`` 相等（数值上）。

    Notes
    -----
    * ``det ** (-1.0/3.0)`` 对复数主值取幂；对 3×3 单位行列式复数相位
      该式把 det 归一为 1（结果依赖主值分支，但 3 次方后行列式确为 1）。
    * 批量轴由 ``[..., None, None]`` 广播乘上。
    * 输入 ``A`` 不应为实数 dtype（SVD 返回复数，乘法会提升 dtype）。
    """
    cp = get_backend()
    U, _S, Vh = cp.linalg.svd(A)
    P = cp.matmul(U, Vh)
    det = cp.linalg.det(P)
    return P * (det ** (-1.0 / 3.0))[..., None, None]


def _staple_pair(side, middle, mu, nu):
    """由 ``side``(ν 向) 与 ``middle``(μ 向) 构造正负 ν 方向的 staple 对。

    给定“侧边”链接场 ``side = V_ν``（沿 ν）与“中间”链接场
    ``middle = V_μ``（沿 μ），返回横向平面 (μ,ν) 上两条相反绕行的
    三链接 staple 之和（每个是批量 3×3 矩阵）：

    * 正向（+ν 侧）::

        s₊(x) = V_ν(x) · V_μ(x+ν̂) · V_ν†(x+μ̂)

    * 反向（−ν 侧）::

        s₋(x) = V_ν†(x−ν̂) · V_μ(x−ν̂) · V_ν(x−ν̂+μ̂)

    实现使用 roll 取平移链接：``roll(field,-1,axis=a_d)`` 取坐标 +1
    处，``roll(field,1,axis=a_d)`` 取坐标 −1 处。回程/侧边反向用
    ``.conj()`` 并在 einsum 中交换指标（``...cb`` / ``...ba``）实现
    ``V†``，不做数组反转。

    Parameters
    ----------
    side : array-like, shape (...,Nc,Nc)
        沿 ν 的链接场（用于 staple 的两条侧边）。
    middle : array-like, shape (...,Nc,Nc)
        沿 μ 的链接场（staple 的中间横边）。
    mu, nu : int
        方向标签 0..3；对应轴 ``3−μ``、``3−ν``。

    Returns
    -------
    backend array, shape (...,Nc,Nc)
        ``s₊ + s₋``，即两个 ν 向 staple 之和（未加权）。
    """
    cp = get_backend()
    e = cp.einsum
    a_mu, a_nu = 3 - mu, 3 - nu

    # 正向：side(x) middle(x+nu) side^dagger(x+mu)
    # side 在 x，middle 取 x+ν（roll -1），side† 取 x+μ（roll -1 后共轭转置：
    # einsum "...ab,...cb->...ac" 让第二个矩阵按 (c,b)=M†(a,b)=M*(b,a) 收缩）。
    t1 = e("...ab,...bc->...ac", side, cp.roll(middle, -1, axis=a_nu))
    t1 = e("...ab,...cb->...ac", t1,
           cp.roll(side, -1, axis=a_mu).conj())
    # 反向：side^dagger(x-nu) middle(x-nu) side(x-nu+mu)
    # side_back 取 x−ν 处，共轭后用 "...ba" 转置；middle 也取 x−ν；
    # 最后 side 取 (x−ν)+μ 处（在 side_back 基础上再 roll -1 along μ）。
    side_back = cp.roll(side, 1, axis=a_nu)
    t2 = e("...ba,...bc->...ac", side_back.conj(),
           cp.roll(middle, 1, axis=a_nu))
    t2 = e("...ab,...bc->...ac", t2,
           cp.roll(side_back, -1, axis=a_mu))
    return t1 + t2


def _v3_key(direction, excluded_a, excluded_b):
    """V3 对两个排除方向对称，使用规范化字典键避免稠密空槽。

    第 3 层 ``bar V_{μ;νρ}`` 只依赖无序排除方向集合 ``{ν,ρ}``；把两者
    排序后组成 ``(direction, min, max)`` 作为字典键，可让同一 μ 下
    6 个有序 (ν,ρ) 组合复用 3 个无序结果。所有三个方向标签均为
    Python int（0..3）。
    """
    return (direction,) + tuple(sorted((excluded_a, excluded_b)))


def hyp_smear(U, alpha1=0.75, alpha2=0.6, alpha3=0.3):
    """标准四维 HYP 涂抹（完整三级排除方向结构）。

    按模块文档的三级公式构造 ``V3 → V2 → V1``：每级都以**原始** ``U_mu``
    为基链接，staple 的侧边/中间链接分别取上一级结果；每级最后统一
    ``proj_su3`` 投影（保证 SU(3)）。标准参数 ``(0.75, 0.6, 0.3)``。

    Parameters
    ----------
    U : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组（后端数组或可被 ``backend.asarray`` 转换的对象）。
        方向标签 0=x,1=y,2=z,3=t。
    alpha1, alpha2, alpha3 : float, optional
        第 1/2/3 层混合权重（默认 0.75, 0.6, 0.3）。``alpha1=0`` 走
        恒等副本快速路径；``alpha2=0`` 时第 2 层退化为原始链接
        ``U[...,mu]``，且第 3 层被整体跳过（``V3`` 为空字典但不会
        被访问）；``alpha3=0`` 时 ``v3`` 直接返回原始链接、第 3 层
        同样跳过。上层仍按各自权重与 staple 公式构造。

    Returns
    -------
    backend array, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        涂抹后的规范场 ``V1``（SU(3) 保持），与输入同后端/ dtype
        （由 eigvec/链接 dtype 决定）；``alpha1=0`` 时返回输入副本。

    Notes
    -----
    * 第 3 层遍历 ``mu``，``others`` 其余方向排成列表，取 ``i<`
      的无序对 ``(nu,rho)``，唯一剩余方向 ``eta`` 作为 staple 侧边；
      ``_staple_pair(U[eta], U[mu], mu, eta)`` 给出两个 ±eta staple。
    * 第 2 层对每个有序 ``(mu,nu)`` 遍历另两个 ``rho``（共 4 个 ±rho
      staple），其中侧边用 ``v3(rho,nu,mu)``（方向 rho、排除
      nu/mu），中间用 ``v3(mu,rho,nu)``（方向 mu、排除 rho/nu）。
    * 第 1 层对每个 ``mu`` 遍历其余三个 ``nu``（共 6 个 ±nu staple），
      侧边/中间为第 2 层 ``V2[(nu,mu)]``、``V2[(mu,nu)]``。
    * 所有权：返回新数组，不原地修改 ``U``；``alpha1=0`` 显式加零
      确保独立副本，避免下游原地写输出污染原始规范场。
    """
    cp = get_backend()
    U = cp.asarray(U)
    Nd = 4

    if alpha1 == 0.0:
        # 零操作仍返回独立结果，保持“输入不被修改/输出可安全持有”的
        # 所有权契约；避免下游原地写输出时反向污染原始规范场。
        return U + cp.zeros_like(U)

    # 第 3 层：bar V_{mu;nu rho}。每组排除方向只剩一个 eta，含正反两项。
    V3 = {}
    if alpha2 != 0.0 and alpha3 != 0.0:
        for mu in range(Nd):
            others = [direction for direction in range(Nd) if direction != mu]
            for i, nu in enumerate(others):
                for rho in others[i + 1:]:
                    # 四个方向中除 mu,nu,rho 外唯一剩下的方向即 eta。
                    eta = next(direction for direction in range(Nd)
                               if direction not in (mu, nu, rho))
                    # 以 eta 作为侧边、mu 作为中间链接构造 ±eta staple。
                    staples = _staple_pair(
                        U[..., eta, :, :], U[..., mu, :, :], mu, eta)
                    # 权重 (1-alpha3) U_mu + (alpha3/2)(正+反 staple)
                    # 然后投影回 SU(3)。键用规范化无序排除对。
                    V3[_v3_key(mu, nu, rho)] = proj_su3(
                        (1.0 - alpha3) * U[..., mu, :, :]
                        + (alpha3 / 2.0) * staples)

    def v3(direction, excluded_a, excluded_b):
        """按 (方向, 排除方向对) 取第 3 层结果；alpha3=0 时退回原始 U。"""
        if alpha3 == 0.0:
            return U[..., direction, :, :]
        return V3[_v3_key(direction, excluded_a, excluded_b)]

    # 第 2 层：tilde V_{mu;nu}，rho 遍历另两个方向（共四个正反 staple）。
    V2 = {}
    for mu in range(Nd):
        for nu in range(Nd):
            if nu == mu:
                continue
            if alpha2 == 0.0:
                V2[(mu, nu)] = U[..., mu, :, :]
                continue
            acc = None
            for rho in range(Nd):
                if rho == mu or rho == nu:
                    continue
                # 侧边取 V3(rho; 排除 nu,mu)，中间取 V3(mu; 排除 rho,nu)，
                # 构造 μ 方向、±ρ 绕行的 staple（共 2 个 rho × 2 正反）。
                staples = _staple_pair(
                    v3(rho, nu, mu), v3(mu, rho, nu), mu, rho)
                acc = staples if acc is None else acc + staples
            V2[(mu, nu)] = proj_su3(
                (1.0 - alpha2) * U[..., mu, :, :]
                + (alpha2 / 4.0) * acc)
    del V3

    # 第 1 层：V_mu，nu 遍历其余三个方向（共六个正反 staple）。
    V1 = cp.zeros_like(U)
    for mu in range(Nd):
        acc = None
        for nu in range(Nd):
            if nu == mu:
                continue
            # 侧边 V2[(nu,mu)]（ν 方向，排除 mu 作为第二指标），
            # 中间 V2[(mu,nu)]（μ 方向，排除 nu），构造 μ 方向 ±ν staple。
            staples = _staple_pair(
                V2[(nu, mu)], V2[(mu, nu)], mu, nu)
            acc = staples if acc is None else acc + staples
        V1[..., mu, :, :] = proj_su3(
            (1.0 - alpha1) * U[..., mu, :, :]
            + (alpha1 / 6.0) * acc)
    return V1
