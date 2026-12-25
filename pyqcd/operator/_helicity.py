"""
螺旋度（ΔG）道双场强 Wilson 线算符（梯度流/TMD 螺旋度 OPE 基元）
=====================================================================

模块定位
--------
本模块是 ``pyqcd.operator`` 的螺旋度道专用算符文件，整合
``refer/donghx Operator.py`` 的 ``operators_new_z0_mu2_xy`` /
``operators_new_z0_mz_mu2_xy`` 与 ``plaquette_clover_all_tilde`` 逻辑
（不 import ``refer``；后端适配层通用，numpy/cupy/torch 均可）。
它只负责“已给定 Clover 场强叠/对偶叠 + 规范链接”的逐格点收缩，
不负责读文件、流化、重整化或匹配。梯度流方案的多通道批量版本在
``_gradient_flow_gluon_ope.py``；本文件是可直接按动量(−z/+z)调用的
单道基元。

物理背景与公式
--------------
螺旋度（helicity, ΔG）胶子 OPE 以两个场强插入与 Wilson 线构成规范
不变双局域量（对每个横向位置 x_⊥、z 分离 δz）::

    O(x) = Tr[ F_{μν}(x ± δz·ẑ) · W∓(z→0) · F̃_{μ₂ν₂}(x) · W±(0→z) ]

其中 ``F̃_{μ₂ν₂} = ½ ε_{μ₂ν₂ρσ} F_{ρσ}`` 为对偶场强；``±`` 对应
``minus=False``（+δz 支，原版 ``operators_new_z0_mu2_xy``）与
``minus=True``（−δz 支，原版 ``_mz_mu2_xy``）。沿 ``z_dir`` 的 Wilson
线用逐格 ``roll`` 的链接乘积构造，正向段与反向段分别使用 U 与 U†
（``einsum ...cb`` 实现共轭转置），保持规范协变。±z 两支供下游对称
组合（如 even/odd 或物理 T−S 组合）。

方向/张量与求和约定
-------------------
* 方向标签 ``μ ∈ {0:x,1:y,2:z,3:t}``，格点轴 ``axis = 3 − μ``
  （与 pyqcd 全库一致，donghx 原版 einsum 下标字母直迁）。
* ``z_dir`` 仅允许空间方向 ``0,1,2``（3=t 禁用）；``a_z = 3 − z_dir``
  是 Wilson 线所在格点轴。
* 输入 ``pla`` / ``pla_tilde`` 是字典 ``{(mu,nu): 场强数组}``，场强
  形状 ``(Nt,Nz,Ny,Nx,Nc,Nc)``；也可通过 ``pla_t``/``pla_tilde_t``
  直接给定本次插入的张量（优先于字典，避免重复查表）。
* 求和：``keep_plane=True``（默认，原版 ``_xy`` 语义）只压掉垂直
  ``z_dir`` 的一根轴，保留横向平面，输出形状 ``(Nt, L, L)``；
  ``keep_plane=False`` 对全部空间轴求和，输出 ``(Nt,)``。注意二者
  数值归一化不同（前者是平面场，后者是空间总和）。

公开 API 一览
-------------
=========================================  ================================
名称                                        职责
=========================================  ================================
``plaquette_dual_stack(pla)``              给 (μ,ν) 场强叠 → F̃_{μν} 叠
``helicity_two_field_operator(...)``       双场强插入 + Wilson 线算符
=========================================  ================================

上下游与调用关系
----------------
* 上游：``pyqcd.tools._backend``、``pyqcd.lattice._constants.Nc``
  （本文件导入但仅作为约定/兼容占位，实际 Nc 由数组末轴决定）、
  ``._gluon_ope._TENSOR4``（½ ε 查表），以及调用方预计算的
  ``pla``/``pla_tilde``（通常来自 ``plaquette_clover`` 或
  ``clover_field_strength``）。
* 下游：``pyqcd.operator.__init__`` 导出两个公开函数；
  ``pyqcd.renorm._tmd``/梯度流 schema-v2 的 helicity 通道可复用该
  收缩结构；测试/契约覆盖 ±z 两支与平面/全和形状。
* 数据流：规范场 + 场强字典 → 逐格点颜色矩阵收缩 → 迹 →
  平面/全空间求和 → 输出后端数组；不写盘、不做流化。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.operator import plaquette_dual_stack, helicity_two_field_operator
    pla = {(mu, nu): F[mu, nu] for mu, nu in ...}   # 预计算 Clover 叠
    pla_tilde = plaquette_dual_stack(pla)
    O_plus  = helicity_two_field_operator(
        U, pla, pla_tilde, z_dir=2, delta_z=8,
        mu=3, nu=0, mu2=3, nu2=0, minus=False)       # (Nt,L,L)
    O_minus = helicity_two_field_operator(
        U, pla, pla_tilde, 2, 8, 3, 0, 3, 0, minus=True)

注意事项/边界
--------------
1. **键必须按有序对提供**：``plaquette_dual_stack`` 查表使用精确的
   ``pla[(ρ,σ)]``，``helicity_two_field_operator`` 也按精确
   ``pla[(mu,nu)]`` / ``pla_tilde[(mu2,nu2)]`` 取键（不做 canonical
   回退）。调用方应传入足够的**有序** Lorentz 对（理想情况为全部
   12 个 ``μ≠ν`` 对；若只给 6 个 canonical 对，对偶求和会漏掉反向
   序对的三项贡献并可能得到错误结果）。缺键时字典访问抛 ``KeyError``。
2. ``delta_z`` 必须是非 bool 整数且 ≥0（负数抛 ``ValueError``，布尔/
   非整数抛 ``TypeError``）；``minus`` 必须严格 bool；``z_dir`` 必须
   为 0/1/2，否则 ``ValueError``。
2. 本函数**不**计算 Clover 场强；调用方必须保证 ``pla``/``pla_tilde``
   与传入 ``gauge`` 在同一规范组态/同一流时间/同一格点上，否则结果
   无物理意义。缺键会在字典访问处抛 ``KeyError``。
3. ``minus=True`` 分支按原版把 ``delta_z`` 取负 ``d=-delta_z`` 后以
   负数步长 ``range(0,d,-1)`` 循环；当 ``delta_z=0`` 时两支均退化为
   ``Tr[F1·F2]``（无 Wilson 线），结果一致。
4. 输出 dtype/后端取决于输入场强与 gauge 后端；不自动转换 host。
5. 平面求和轴是垂直 z_dir 的轴（即保留其余两空间轴），不是对整个
   三维空间求和；需要 ``(Nt,)`` 时显式传 ``keep_plane=False``。
"""
from __future__ import annotations

import numpy as np

from ..tools._backend import get_backend
from ..lattice._constants import Nc
from ._gluon_ope import _TENSOR4


def plaquette_dual_stack(pla):
    """对场强叠字典的每个 ``(μ,ν)`` 计算对偶场强
    ``F̃_{μν} = ½ Σ_{ρσ} ε_{μνρσ} F_{ρσ}``。

    照抄 donghx ``plaquette_clover_all_tilde`` 语义：输入是
    ``{(μ,ν): F_{μν}}`` 字典（典型由 6 个独立 Lorentz 对的 Clover
    场强构成），输出字典对每个 ``μ≠ν`` 用查表 ``_TENSOR4 = ½ε`` 线性
    组合存在的 ``F_{ρσ}``。若输入字典缺少某些对，则跳过缺项；某对
    结果完全无可用输入时不在输出中创建该项（不会抛错）。注意本函数
    不利用 F 的反对称性自动补 ``F_{νμ}``——调用方应提供实际存在的
    ``(ρ,σ)`` 键（通常 6 个 canonical 对或有序对）；缺键只意味着该项
    贡献为 0。

    Parameters
    ----------
    pla : dict
        键为 ``(mu, nu)``（0..3 方向标签，对应 t,z,y,x 的 Lorentz
        指标），值为 ``(Nt,Nz,Ny,Nx,Nc,Nc)`` 场强数组（或任何可批量
        相加的后端数组）。

    Returns
    -------
    dict
        ``{(mu, nu): F̃_{mu nu}}``，键为全部 ``mu≠nu`` 且能由输入组合
        出非空结果的项；值数组形状与输入场强相同。

    Notes
    -----
    * 反对称性：F̃_{νμ} = −F̃_{μν}，但本函数按完整 4×4 有序对循环，
      是否得到独立键取决于输入是否含对应有序键；若输入同时含
      ``(ρ,σ)`` 与 ``(σ,ρ)``（例如 ``plaquette_clover`` 的 6 个
      canonical 对只有 μ<ν），线性组合按输入逐项求值。
    * 系数阈值 ``abs(coeff) < 1e-10`` 跳过零元；``rho==sigma`` 跳过
      （Levi-Civita 对角为 0）。
    """
    cp = get_backend()
    result = {}
    for mu in range(4):
        for nu in range(4):
            if mu == nu:
                continue
            acc = None
            for rho in range(4):
                for sigma in range(4):
                    coeff = float(_TENSOR4[mu, nu, rho, sigma])
                    if abs(coeff) < 1e-10 or rho == sigma:
                        continue
                    if (rho, sigma) not in pla:
                        continue
                    term = coeff * cp.asarray(pla[(rho, sigma)])
                    acc = term if acc is None else acc + term
            if acc is not None:
                result[(mu, nu)] = acc
    return result


def helicity_two_field_operator(gauge, pla, pla_tilde, z_dir, delta_z,
                                mu, nu, mu2, nu2, minus=False,
                                keep_plane=True,
                                pla_t=None, pla_tilde_t=None):
    """双场强插入算符 ``Tr[F·W†·F̃·W]``（ΔG 螺旋度 OPE 基元）。

    按 ``z_dir`` 方向以 ``delta_z`` 格距分离 F 与 F̃ 插入，用逐格链接
    乘积构造 Wilson 线，并做颜色矩阵全收缩后取迹；最后按
    ``keep_plane`` 做横向平面求和或全空间求和。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接场。函数只读取 ``gauge[..., z_dir, :, :]`` 作为
        Wilson 线链接，不要求/不校验完整 shape（调用方保证布局）。
    pla : dict
        ``{(mu, nu): F_{μν}}`` 预计算场强叠；仅当 ``pla_t`` 未给出时
        按 ``(mu, nu)`` 查表。值形状应为与 gauge 空间格点一致的
        ``(Nt,Nz,Ny,Nx,Nc,Nc)``。
    pla_tilde : dict
        ``{(mu, nu): F̃_{μν}}`` 对偶场强叠（可由
        ``plaquette_dual_stack`` 生成）；仅当 ``pla_tilde_t`` 未给出时
        按 ``(mu2, nu2)`` 查表。
    z_dir : int
        Wilson 线方向索引，必须为空间方向 0/1/2（x/y/z）；3=t 禁用。
    delta_z : int
        两插入间隔（格点单位），必须为非 bool 整数且 ≥0（负值抛
        ``ValueError``；bool 或非整数抛 ``TypeError``）。
    mu, nu : int
        第一个场强插入的 Lorentz 指标对（用于字典查 ``pla``）。
    mu2, nu2 : int
        第二个对偶场强插入的 Lorentz 指标对（用于字典查
        ``pla_tilde``）。
    minus : bool, default False
        False 走 +δz 支（原版 ``operators_new_z0_mu2_xy``）；True 走
        −δz 支（原版 ``operators_new_z0_mz_mu2_xy``）。必须为严格 bool。
    keep_plane : bool, default True
        True 仅对垂直 ``z_dir`` 的格点轴求和，保留另外两空间轴
        （输出 ``(Nt, L, L)``，原版 ``_xy`` 语义）；False 全空间求和
        输出 ``(Nt,)``（原版非 ``_xy`` 语义）。
    pla_t, pla_tilde_t : array-like or None, default None
        可选直接传入的 F 与 F̃ 场强张量；非 None 时优先于字典查表
        （用于调用方已选好具体 Lorentz 对、避免字典构造的场景）。

    Returns
    -------
    backend array
        复数数组。``keep_plane=True``：``(Nt, L, L)``（L 为被保留的
        两个空间方向长度，若格点非各向同性则形状为 ``Nt + 两个保留
        轴长度``，即删除求和轴后剩余轴）；``keep_plane=False``：
        ``(Nt,)``。具体 dtype/后端跟随输入数组。

    Raises
    ------
    TypeError
        ``delta_z`` 为 bool/非整数，或 ``minus`` 非 bool。
    ValueError
        ``delta_z < 0``，或 ``z_dir`` 不在 ``(0,1,2)``。
    KeyError
        字典中缺少所需的 ``(mu,nu)``/``(mu2,nu2)`` 键。

    Notes
    -----
    * 正向支实现（``minus=False``）：先把 F 沿 +z 轴平移 δz
      （``roll(F1, -delta_z)`` 取 x+δz），乘 ``delta_z`` 个回程
      ``U†(x+δz−1 … x)``，再乘 F̃(x)，最后乘去程
      ``U(x … x+δz−1)``。所有矩阵乘用 ``...ab,...bc->...ac``；
      U† 通过 ``...cb`` + ``.conj()`` 实现转置共轭，不反转数组。
    * 负向支（``minus=True``）让 ``d=−delta_z``，利用 Python 负数
      步长循环重现原版相同结构；当 ``delta_z=0`` 时两支都是
      ``Tr[F1·F2]``。
    * 迹后求和：``_sum_axis(tr, 3−z_dir)`` 删除单轴；``_sum_all``
      先展平为 ``(Nt, -1)`` 再沿空间求和。两种输出归一化不同，
      见模块说明。
    * 本函数不做无迹投影、不做流化/Z_R/匹配，也不检查场强是否来自
      同一规范组态——这些由调用层负责。

    Examples
    --------
    >>> O = helicity_two_field_operator(
    ...     U, pla, pla_tilde, z_dir=2, delta_z=4,
    ...     mu=3, nu=0, mu2=3, nu2=0)       # 默认 +z，保留平面
    """
    cp = get_backend()
    e = cp.einsum
    if isinstance(delta_z, (bool, np.bool_)) or not isinstance(
            delta_z, (int, np.integer)):
        raise TypeError("delta_z must be a non-boolean integer")
    delta_z = int(delta_z)
    if delta_z < 0:
        raise ValueError("delta_z must be >= 0")
    if not isinstance(minus, (bool, np.bool_)):
        raise TypeError("minus must be a boolean")
    minus = bool(minus)
    if z_dir not in (0, 1, 2):
        raise ValueError(f"z_dir 须为 0/1/2（x/y/z），收到 {z_dir}")
    a_z = 3 - z_dir

    F1 = cp.asarray(pla_t if pla_t is not None else pla[(mu, nu)])
    F2 = cp.asarray(pla_tilde_t if pla_tilde_t is not None
                    else pla_tilde[(mu2, nu2)])
    Uz = gauge[..., z_dir, :, :]          # (…,3,3) z_dir 方向链接

    if not minus:
        # 正向支：F(x+δz) ← 链†(回程) — F̃(0) — 链(去程) → trace
        # 取 x+δz 的 F：roll(-delta_z) 使结果[x]=F[x+delta_z]。
        ope = cp.roll(F1, -delta_z, axis=a_z)
        # 回程 Wilson 线 U†：按 δz 段从 x+δz 走回 x；links 位置
        # 依次取 x+δz-1, ..., x，共轭转置通过 "...cb" + conj 实现。
        for _dz in range(delta_z):
            links = cp.roll(Uz, -(delta_z - 1 - _dz), axis=a_z)
            ope = e("...ab,...cb->...ac", ope, links.conj())
        # 插入 F̃(x)
        ope = e("...ab,...bc->...ac", ope, F2)
        # 去程 Wilson 线 U：从 x 走到 x+δz，位置 x, x+1, ..., x+δz-1。
        for _dz in range(delta_z):
            ope = e("...ab,...bc->...ac", ope,
                    cp.roll(Uz, -_dz, axis=a_z))
    else:
        # 反向支（原版把 delta_z 取负后同一结构）
        d = -delta_z
        # -d = +delta_z：取 x-δz 处 F（roll(F1, +delta_z)）。
        ope = cp.roll(F1, -d, axis=a_z)
        # 从 x-δz 走向 x 的正向 U 链（负数步长循环 range(0,d,-1)）。
        for _dz in range(0, d, -1):
            ope = e("...ab,...bc->...ac", ope,
                    cp.roll(Uz, -(d - _dz), axis=a_z))
        ope = e("...ab,...bc->...ac", ope, F2)
        # 从 x 走回 x-δz 的 U† 链。
        for _dz in range(0, d, -1):
            ope = e("...ab,...cb->...ac", ope,
                    cp.roll(Uz, -_dz + 1, axis=a_z).conj())

    tr = e("...aa->...", ope)             # 色迹
    if keep_plane:
        return _sum_axis(tr, a_z)
    return _sum_all(tr)


def _sum_axis(arr, axis):
    """空间单轴求和（保留其余平面）。

    仅沿 ``axis``（在这里是垂直 Wilson 线方向的空间轴）求和，输出保留
    时间轴及其余两个空间轴；不引入额外归一化。
    """
    return get_backend().sum(arr, axis=axis)


def _sum_all(arr):
    """全空间求和 → ``(Nt,)``。

    把形状 ``(Nt, Lz, Ly, Lx)`` 的迹数组展平后三轴为 ``(Nt, -1)``，
    再沿轴 1 求和；等价于对所有空间格点求和，结果每个时间片一个值。
    """
    cp = get_backend()
    flat = arr.reshape(arr.shape[0], -1)
    return cp.sum(flat, axis=1)
