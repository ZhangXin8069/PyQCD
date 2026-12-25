"""
顶点函数：动量相位因子、VdV 介子顶点、VVV 重子顶点与带规范链接 VdV
=====================================================================

模块定位
--------
本模块是 ``pyqcd.vertex`` 的顶点构造核心：由蒸馏本征矢
（布局 ``(Nev, Nz, Ny, Nx, Nc)``）与动量/规范链接构造动量投影顶点
张量，供 ``pyqcd.contraction`` 的 Wick 收缩消费：
* **动量相位因子** ``phase_exp_2pt``/``phase_exp_3pt``：
  ``e^{-i p·x}`` 在格点上的采样（2pt 版带颜色维复制，3pt 版为标量
  空间相位）；
* **介子顶点 VdV** ``Mom_VdV_sink_t``：``V_{mn}(p)=Σ_x e^{-ipx}
  φ_m†(x) φ_n(x)``；
* **重子顶点 VVV** ``Mom_VVV_sink_t``：``V_{mnl}(p)=Σ_x e^{-ipx}
  ε_{abc} φ_m^a(x) φ_n^b(x) φ_l^c(x)``（Levi-Civita 颜色单态）；
* **带规范链接 VdV** ``VdV_sink_t_link``：沿指定空间方向（X/Y/Z/all）
  或时间/守恒流构造带 Wilson 链接输运的 VdV，支持 link_max 正负位移；
* **汇→源 Hermitian 共轭** ``sink2src``（VdV 的转置共轭 / VVV 的复
  共轭）；
* **动量涂抹** ``apply_momentum_smearing``（活动后端上对本征矢逐点
  乘 ``exp(-2πi p·x/L)``，支持矩形格点与展平输入）以及 legacy
  ``momsmear_phase``（host numpy 向量）；
* 组合/排列数辅助 ``perm_comb``。

本模块不读写文件、不做本征模压缩（在 ``_eigcompress``）、不执行收缩
（在 ``contraction``）；逻辑照抄 ``lqcddb eigvectors/vertex.py`` 并
适配 PyQCD 后端（不 import ``refer``）。

物理/数值约定
-------------
* **张量布局**：本征矢 ``(Nev, Lz, Ly, Lx, Nc)``；相位
  ``phase_exp_2pt`` 为 ``(Lz,Ly,Lx,Nc)``（颜色维重复同相位），
  ``phase_exp_3pt`` 为 ``(Lz,Ly,Lx)``；动量为摩尔数
  ``Mom=[pz,py,px]``（物理动量 ``2π p_i / L_i``），分量顺序 z,y,x。
* **VdV 输出** ``(N_mom,Nev,Nev)``（轴 ``M,n,m``，可含批量 N_mom
  来自 ``phase_exp`` 的前导维）；实现用 ``cached_contract`` 一次批量
  einsum：``'nV,MV,mV->Mnm'``（输入本征矢共轭 ``φ_n*``、相位、本征矢
  ``φ_m``）。
* **VVV 输出** ``(N_mom,Nev,Nev,Nev)``（轴 ``M,a,b,c``）；实现用 6 个
  排列项的 ``cached_contract('Mzyx,azyx,bzyx,czyx->Mabc', phase,
  e_c0, e_c1, e_c2)`` 以 ±1 求 Levi-Civita 反对称和；硬编码 Nc=3
  （``e=[eigvecs[..., c] for c in range(3)]``）。
* **带链接 VdV**：``gauge_link`` 期望**链接优先**布局
  ``(Nd=4, Lx, Lx, Lx, Nc, Nc)``（或可 reshape 成该形状的数组，见
  ``VdV_sink_t_link`` 的重要边界）；``link_dir`` 取值
  ``'0'``（无链接）或 ``'X','Y','Z','T','all'``，映射
  ``dir_map={'T':0,'Z':1,'Y':2,'X':3,'all':4}``；``link_max`` 给定位移
  绝对值上界（输出位移轴 ``-link_max..link_max``）。``link_indx<0``
  方向通过乘积后 ``transpose(0,2,1).conj()`` 取路径厄米共轭；``'all'``
  对 3 个空间方向求和并除以 ``A=3``。
* **相位归一/精度**：``apply_momentum_smearing`` 用本征矢自身复数
  dtype（仅 complex64/complex128）计算相位，torch 下保持输入设备的
  张量上下文；零动量直接返回输入对象（不拷贝）。``momsmear_phase``
  始终返回 host numpy complex128 连续向量，Pos 展平索引
  ``z*Nx**2 + y*Nx + x``。

公开 API 一览
-------------
===========================================  ==============================
名称                                         职责
===========================================  ==============================
``phase_exp_2pt(Nx=None, Mom=None, lattice_shape=None)``
                                             2pt 相位 e^{-ipx}（含颜色维）
``phase_exp_3pt(Nx=None, Mom=None, lattice_shape=None)``
                                             3pt/VVV 标量相位
``Mom_VdV_sink_t(phase_exp, eigvecs)``       介子动量投影 VdV
``Mom_VVV_sink_t(phase_exp, eigvecs)``       重子 VVV（Levi-Civita）
``VdV_sink_t_link(eigvecs, phase_exp, link_dir='0', link_max=0,
  gauge_link=None, eigvecs_max=None, conserved=False, Nx=None)``
                                             带规范链接/守恒流 VdV
``sink2src(sink, dtype='VdV')``              汇→源共轭转换
``perm_comb(N, M=1, dtype='perm', renormal=False)``
                                             排列/组合数辅助
``apply_momentum_smearing(eigvecs, momentum, lattice_shape=None)``
                                             本征矢动量涂抹相位乘法
``momsmear_phase(Nx, Mom)``                  legacy numpy 涂抹相位向量
===========================================  ==============================

内部辅助
--------
``_positive_index``、``_host_array``、``_contains_bool``、
``_validate_momentum``、``_validate_lattice_shape``、
``_resolve_phase_shape``、``_exact_cubic_extent``、
``_coerce_active_array``、``_is_supported_complex_dtype``、
``_backend_asarray``、``_backend_arange``、``_phase_device_context``、
``_resolve_eigvec_shape``：输入校验、host 验证视图、活动后端/设备
适配与形状推导。

上下游与调用方
--------------
* 上游：``pyqcd.tools._backend``（get_backend/get_backend_name）、
  ``pyqcd.lattice._constants``（Nc, Nd）、``pyqcd.tools._base``
  （cached_contract；``levi_civita`` 未直接引入）；不 import ``refer``。
* 下游：``pyqcd.vertex.__init__`` 导出全部公开函数；``pyqcd.pipeline``
  的 vertex 步计算 VdV/VVV/相位并保存；``pyqcd.contraction`` 使用生成
  顶点做 Wick 收缩；``pyqcd.analysis``/测试/回归覆盖相位、VdV/VVV
  形状与链接一致性。
* 数据流：本征矢（活动后端）→ 相位/链接相位/收缩 → VdV/VVV 顶点
  数组；不写盘。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.vertex import (
        phase_exp_2pt, Mom_VdV_sink_t, Mom_VVV_sink_t,
        apply_momentum_smearing,
    )
    ph2 = phase_exp_2pt(lattice_shape=(24, 24, 24), Mom=[0, 0, 2])
    vdv = Mom_VdV_sink_t(ph2.reshape(-1, 24*24*24*3), eigvecs)
    ph3 = phase_exp_3pt(lattice_shape=(24, 24, 24), Mom=[0, 0, 2])
    vvv = Mom_VVV_sink_t(ph3, eigvecs)      # (N_mom, Nev, Nev, Nev)
    sm = apply_momentum_smearing(eigvecs, [0, 0, 2])

注意事项/边界
--------------
1. 形状参数兼容三种调用：``phase_exp_*`` 支持 legacy 各向同性
   ``Nx=int``、显式 ``lattice_shape=(Lz,Ly,Lx)``、或把形状序列直接
   传给 ``Nx``；同时给出且不一致会抛 ``ValueError``。
2. 动量必须为长度 3 的有限实向量（``_validate_momentum`` 拒绝 bool、
   复数、非有限与错误形状）；相位按各方向长度归一，不要求整数摩尔
   但物理上通常为整数。
3. ``VdV_sink_t_link`` 的 ``gauge_link``  reshape 到
   ``(Nd,Nx,Nx,Nx,Nc,Nc)``，**不是** PyQCD 常规 t,z,y,x 布局；调用方
   必须按该旧式链接优先/空间立方布局传入（仅元素总数匹配的 reshape
   不校验语义）。输出在 ``link_dir='T'`` 或 ``conserved=True`` 时为
   ``(2,Nev,Nev)``、无链接为 ``(N_mom,1,Nev,Nev)``、空间链接为
   ``(N_mom,2*link_max+1,Nev,Nev)``。
4. ``Mom_VVV_sink_t`` 硬编码 Nc=3 的六个排列项；若输入颜色维不为 3，
   ``eigvecs[..., c] for c in range(3)`` 只取前三色，语义不完整——仅
   对 SU(3) 重子有效。
5. ``apply_momentum_smearing`` 要求输入 dtype 为 complex64/complex128
   （否则 ``TypeError``）；零动量直接返回原对象；``momsmear_phase`` 返回
   numpy host 向量，不随后端；补丁 `_coerce_active_array` 在 numpy
   后端下会显式把 torch/cupy 输入搬 host（见其文档）。
6. 本模块不 import ``refer``/``pyqcd.testing``；高精度相位常量用 numpy
   complex128 标量避免 torch 复数标量经 as_tensor 丢精度（见
   ``apply_momentum_smearing`` 的 coefficient 注释）。
"""

import math
import operator
from contextlib import nullcontext

import numpy as np
from ..tools._backend import get_backend, get_backend_name
from ..lattice._constants import Nc, Nd
from ..tools._base import cached_contract


# ═══════════════════════════════════════════════════════════════════
# Momentum Phase Factors
# ═══════════════════════════════════════════════════════════════════

def phase_exp_2pt(Nx=None, Mom: list = None, lattice_shape=None):
    """计算 2pt 函数用的动量相位因子 ``e^{-ip·x}``（带颜色维复制）。

    The phase factor is a 4D array with shape (Lz, Ly, Lx, Nc),
    where the color dimension (Nc) simply repeats the spatial phase.
    相位在三个空间方向分别归一::

        φ[z,y,x] = exp[-2πi (pz·z/Lz + py·y/Ly + px·x/Lx)]

    其中 ``Mom=[pz,py,px]`` 以 ``2π/L`` 为单位（摩尔数）；整体再沿
    颜色轴复制 Nc 份（值相同，因为实际颜色求和由后续 VdV/VVV 处理，
    此维只是为与 perambulator/顶点张量广播对齐）。

    Parameters
    ----------
    Nx : int or tuple of int, optional
        Legacy isotropic size, or the spatial shape ``(Lz, Ly, Lx)``。
        省略时必须提供 ``lattice_shape``；允许把 ``(Lz,Ly,Lx)`` 直接
        传给 ``Nx``（与 ``lattice_shape`` 同时给出且不一致会抛错）。
    Mom : sequence of real, optional
        Momentum [pz, py, px] in units of 2π/L. Default [0, 0, 0]。
        必须为长度 3 的有限实向量（经 ``_validate_momentum`` 校验；
        拒绝 bool/复/NaN）。
    lattice_shape : tuple of int, optional
        Explicit spatial shape ``(Lz, Ly, Lx)``. This is an alternative to
        passing the shape as ``Nx``；三轴均需为正整数。

    Returns
    -------
    ndarray, shape (Lz, Ly, Lx, Nc), dtype complex128 (or complex)
        e^{-i 2π (pz*z/Lz + py*y/Ly + px*x/Lx)} replicated over color。
        零动量时返回全 1 数组（``dtype=complex``，活动后端）；非零时
        由后端复数运算生成（numpy/cupy complex128；torch 按复数默认）。

    Raises
    ------
    TypeError / ValueError
        形状参数缺失/冲突/非正（来自 ``_resolve_phase_shape``），或
        动量非法（来自 ``_validate_momentum``）。

    Notes
    -----
    * 零动量走快速路径 ``backend.ones(..., dtype=complex)``；非零时
      用广播 ``z[:,None,None]``、``y[None,:,None]``、``x[None,None,:]``
      构造 3D 相位后 ``backend.stack([phase_3d]*Nc, axis=-1)`` 复制
      颜色维（Nc 来自 ``pyqcd.lattice._constants.Nc``，固定 3）。
    * 实现内 ``mom_array = backend.asarray(momentum, dtype=complex)``；
      当活动后端为 torch 时，若全局复数精度与 numpy float64→complex
      转换不一致，可能按 adapter 的 asarray 语义处理；常规路径同后端。
    * 相位不含时间方向（顶点按时间切片调用）；时间相位在
      ``apply_momentum_smearing``/顶点装配外部处理。
    """
    backend = get_backend()
    shape = _resolve_phase_shape(Nx, lattice_shape)
    momentum = _validate_momentum((0, 0, 0) if Mom is None else Mom)
    lz, ly, lx = shape

    if np.all(momentum == 0.0):
        # 零动量：相位恒 1（保留颜色维，值全部为 1）。
        return backend.ones((lz, ly, lx, Nc), dtype=complex)

    mom_array = backend.asarray(momentum, dtype=complex)

    # Create 1D coordinate arrays and broadcast via reshape
    # 1D 坐标 (0..L-1)，转 complex 供相位运算；分别 reshape 成可广播形状。
    z = backend.arange(lz, dtype=complex)
    y = backend.arange(ly, dtype=complex)
    x = backend.arange(lx, dtype=complex)

    # Phase along each direction, broadcast to 3D
    # 每方向相位 exp(-2πi p_d coord_d / L_d)，三个因子相乘得 3D 相位。
    z_phase = backend.exp(
        (-2j * backend.pi / lz) * mom_array[0] * z[:, None, None])
    y_phase = backend.exp(
        (-2j * backend.pi / ly) * mom_array[1] * y[None, :, None])
    x_phase = backend.exp(
        (-2j * backend.pi / lx) * mom_array[2] * x[None, None, :])

    # Combined 3D phase
    phase_3d = z_phase * y_phase * x_phase

    # Replicate over color dimension（沿最后轴堆叠 Nc 份相同 3D 相位）
    phase_exp = backend.stack([phase_3d] * Nc, axis=-1)

    return phase_exp


def phase_exp_3pt(Nx=None, Mom: list = None, lattice_shape=None):
    """计算 3pt/VVV 函数用的动量相位因子 ``e^{-ip·x}``（标量，无颜色维）。

    Returns a scalar (no color) 3D phase array. Used for VVV where
    the color structure is handled by the Levi-Civita contraction.
    公式与 ``phase_exp_2pt`` 相同但省去颜色复制::

        φ[z,y,x] = exp[-2πi (pz·z/Lz + py·y/Ly + px·x/Lx)]

    Parameters
    ----------
    Nx : int or tuple of int, optional
        Legacy isotropic size, or the spatial shape ``(Lz, Ly, Lx)``。
    Mom : sequence of real, optional
        Momentum [pz, py, px] in units of 2π/L。
    lattice_shape : tuple of int, optional
        Explicit spatial shape ``(Lz, Ly, Lx)``（与 ``Nx`` 二选一或一致）。

    Returns
    -------
    ndarray, shape (Lz, Ly, Lx), dtype complex
        e^{-i 2π (pz*z/Lz + py*y/Ly + px*x/Lx)}；零动量返回全 1 数组
        （形状即 ``shape``）。

    Raises
    ------
    TypeError / ValueError
        形状缺失/冲突/非正或动量非法。
    """
    backend = get_backend()
    shape = _resolve_phase_shape(Nx, lattice_shape)
    momentum = _validate_momentum((0, 0, 0) if Mom is None else Mom)
    lz, ly, lx = shape

    if np.all(momentum == 0.0):
        return backend.ones(shape, dtype=complex)

    mom_array = backend.asarray(momentum, dtype=complex)
    z = backend.arange(lz, dtype=complex)
    y = backend.arange(ly, dtype=complex)
    x = backend.arange(lx, dtype=complex)
    # 各方向相位与 2pt 完全相同，只是不再复制颜色维。
    z_phase = backend.exp(
        (-2j * backend.pi / lz) * mom_array[0] * z[:, None, None])
    y_phase = backend.exp(
        (-2j * backend.pi / ly) * mom_array[1] * y[None, :, None])
    x_phase = backend.exp(
        (-2j * backend.pi / lx) * mom_array[2] * x[None, None, :])

    return z_phase * y_phase * x_phase


# ═══════════════════════════════════════════════════════════════════
# VdV: Meson Vertex (2 eigenvectors)
# ═══════════════════════════════════════════════════════════════════

def Mom_VdV_sink_t(phase_exp, eigvecs):
    """计算动量投影的介子顶点 ``V† D V``（VdV）。

    V_{mn}(p) = Σ_x e^{-ip·x} φ_m†(x) φ_n(x)

    Performs the contraction over all momenta at once using a single
    einsum call。相位与颜色空间一起展平为 ``V_full = Lz*Ly*Lx*Nc``，
    用 ``cached_contract('nV,MV,mV->Mnm', φ†, phase, φ)`` 一次得到
    ``(N_mom, Nev, Nev)``。

    Parameters
    ----------
    phase_exp : ndarray, shape (N_mom, V_full)
        Momentum phase factors for all momenta, flattened over spatial+color.
        ``V_full = Nx * Ny * Nz * Nc``。实现会 ``reshape(-1, V_full)``，
        因此也可传 ``(Lz,Ly,Lx,Nc)`` 单动量相位（此时 N_mom=1）。
    eigvecs : ndarray, shape (Nev, Nz, Ny, Nx, Nc)
        Eigenvectors at a given time slice. 实现将空间+颜色展平为
        ``(Nev, V_full)``；Nc 由最后一轴决定。

    Returns
    -------
    ndarray, shape (N_mom, Nev, Nev), dtype complex
        V_{mn}(p) for each momentum（einsum 输出轴顺序 ``M,n,m``：第 2
        轴对应 φ† 的 n、第 3 轴对应 φ 的 m；本函数按参考脚本 einsum
        模式原样输出，调用方按物理约定解释指标顺序）。

    Raises
    ------
    ValueError / TypeError
        输入无法转换为活动后端/相位 dtype 冲突或 reshape 维度不匹配
        （如 phase_exp 元素总数不是 V_full 倍数）时由后端或
        ``_coerce_active_array``/``cached_contract`` 抛出。

    Notes
    -----
    * 输入经 ``_coerce_active_array`` 转到活动后端；若 ``phase_exp``
      dtype 与 ``eigvecs`` 不同，会用 ``backend.asarray(..., dtype=
      eigvecs.dtype)`` 对齐。
    * 收缩式：``eigvecs_conj[n,V] · phase[M,V] · eigvecs_flat[m,V]``
      对 V 求和 → 输出 ``[M,n,m]``（模式 ``'nV,MV,mV->Mnm'``）。
      若按文献定义 ``V_{mn}=Σ φ_m† φ_n``，调用方需注意下标对应；本实现
      忠实复现参考脚本的 index 命名。
    * 单次批量 einsum，不逐动量循环；大批量由后端 einsum 优化。
    """
    backend = get_backend()
    backend_name = get_backend_name()
    eigvecs = _coerce_active_array(eigvecs, backend, backend_name)
    phase_exp = _coerce_active_array(phase_exp, backend, backend_name)
    if phase_exp.dtype != eigvecs.dtype:
        phase_exp = backend.asarray(phase_exp, dtype=eigvecs.dtype)

    Nev = eigvecs.shape[0]
    V_full = math.prod(eigvecs.shape[1:])  # Lz*Ly*Lx*Nc

    eigvecs_flat = eigvecs.reshape(Nev, V_full)    # (Nev, V)
    eigvecs_conj = eigvecs_flat.conj()              # (Nev, V)
    phase_exp = phase_exp.reshape(-1, V_full)       # (N_mom, V)

    # V_{mn}(p) = Σ_x e^{-ipx} φ_m*(x) φ_n(x)
    VdV = cached_contract(
        'nV,MV,mV->Mnm',
        eigvecs_conj, phase_exp, eigvecs_flat
    )

    return VdV


# ═══════════════════════════════════════════════════════════════════
# VVV: Baryon Vertex (3 eigenvectors with Levi-Civita color contraction)
# ═══════════════════════════════════════════════════════════════════

def Mom_VVV_sink_t(phase_exp, eigvecs):
    """计算动量投影的重子顶点 ``VVV``（三本征矢 + 颜色 Levi-Civita 收缩）。

    V_{mnl}(p) = Σ_x e^{-ip·x} ε_{abc} φ_m^a(x) φ_n^b(x) φ_l^c(x)

    where ε_{abc} is the fully antisymmetric Levi-Civita tensor in
    color space, encoding the baryon's color-singlet wavefunction.

    The VVV tensor encodes the gauge-invariant combination of three
    quarks at the same spatial point, projected to a definite momentum.
    实现把 6 个排列项展开为 6 次 ``cached_contract('Mzyx,azyx,bzyx,
    czyx->Mabc', phase, e_i, e_j, e_k)`` 的 +/− 相加：三个偶排列取 +、
    三个奇排列取 −，等价于 ε_{abc} 全反对称收缩（Nc=3）。

    Note: The original lqcddb VVV function sums over all spatial
    directions with a shift. For simplicity and correctness, we use
    a direct Levi-Civita contraction approach that's been validated.

    Parameters
    ----------
    phase_exp : ndarray, shape (N_mom, Nz, Ny, Nx) or (N_mom, V)
        Momentum phase factor e^{-ip·x} (scalar, no color index)；实现
        会 ``reshape(-1, Nz, Ny, Nx)``，因此也可传未带动量轴的
        ``(Nz,Ny,Nx)`` 单相位或元素总数匹配的展平数组。
    eigvecs : ndarray, shape (Nev, Nz, Ny, Nx, Nc)
        Eigenvectors at a given time slice. Nc=3 is the color index
        （代码固定取颜色分量 0,1,2，未校验最后一轴长度）。

    Returns
    -------
    ndarray, shape (N_mom, Nev, Nev, Nev), dtype complex
        V_{mnl}(p) — fully antisymmetric in (m,n,l) by construction
        （轴顺序 M,a,b,c 对应本征矢颜色分量 0/1/2 的排列，ε 符号确保
        交换任意两本征矢指标变号）。

    Raises
    ------
    ValueError / TypeError
        phase/eigvecs 无法 reshape 到 ``(-1,Nz,Ny,Nx)``（元素总数不
        匹配）或后端 dtype/类型错误时抛出。

    Notes
    -----
    * ``Nev,Nz,Ny,Nx = eigvecs.shape[:4]``；颜色维不参与形状分解，
      随后 ``e = [eigvecs[..., c] for c in range(3)]`` 取前三个颜色
      分量（Nc=3 专用）。
    * 输出模式 ``'Mzyx,azyx,bzyx,czyx->Mabc'`` 中 ``M`` 为动量轴，
      ``a,b,c`` 为三本征矢指标；六个排列项（012,120,201 正；
      021,102,210 负）即 Levi-Civita ε 展开。
    * 各项独立收缩后相加（参考脚本原为按 z 切片循环累加，数值上和
      全格点一次求和仅在浮点求和顺序上有差异；本实现用批量 einsum
      并保留六项顺序）。
    """
    backend = get_backend()
    backend_name = get_backend_name()

    eigvecs = _coerce_active_array(eigvecs, backend, backend_name)
    phase_exp = _coerce_active_array(phase_exp, backend, backend_name)
    if phase_exp.dtype != eigvecs.dtype:
        phase_exp = backend.asarray(phase_exp, dtype=eigvecs.dtype)
    Nev, Nz, Ny, Nx = eigvecs.shape[:4]
    # phase 折叠为 (-1,Nz,Ny,Nx)，保持活动 backend/device。
    phase_exp = phase_exp.reshape(-1, Nz, Ny, Nx)
    num_Mom = phase_exp.shape[0]

    def _contract(ph, e0, e1, e2):
        """单个颜色排列项的批量收缩，输出 (num_Mom, Nev, Nev, Nev)。"""
        return cached_contract('Mzyx,azyx,bzyx,czyx->Mabc',
                               ph, e0, e1, e2)

    # 参照按 z 切片循环累加；数学上等价于全格点一次求和（仅浮点求和序差异）
    e = [eigvecs[..., c] for c in range(3)]
    VVV = (_contract(phase_exp, e[0], e[1], e[2])
           + _contract(phase_exp, e[1], e[2], e[0])
           + _contract(phase_exp, e[2], e[0], e[1])
           - _contract(phase_exp, e[0], e[2], e[1])
           - _contract(phase_exp, e[1], e[0], e[2])
           - _contract(phase_exp, e[2], e[1], e[0]))

    return VVV


# ═══════════════════════════════════════════════════════════════════
# Gauge link VdV (Wilson line transport)
# ═══════════════════════════════════════════════════════════════════

def VdV_sink_t_link(eigvecs, phase_exp, link_dir='0', link_max=0,
                     gauge_link=None, eigvecs_max=None, conserved=False,
                     Nx=None):
    """计算带规范链接/时间链输运的动量投影 VdV（V†DV）。

    For link_max > 0, builds gauge transport paths along the specified
    direction and computes
    ``V_{mn}(p, Δx) = Σ_x e^{-ipx} φ_m†(x) U(x→x+Δx) φ_n(x+Δx)``。
    支持三种输出形态（按模式）：无链接 / 守恒流（时间方向二项）/
    空间方向带位移 ``±link_max`` 共 ``2*link_max+1`` 个位移片。

    Parameters
    ----------
    eigvecs : ndarray, shape (Nev, Nx, Nx, Nx, Nc)
        Eigenvectors at sink time slice（空间三轴各为 Nx；Nc 默认 3）。
    phase_exp : ndarray, shape (N_mom, V_full) or None
        Momentum phase factors；``None`` 时用全 1 相位（N_mom=1）。
        实现 reshape(-1, V_full)，V_full=Nx³*Nc。
    link_dir : str, default ``'0'``
        ``'0'``（无链接）、``'X'``、``'Y'``、``'Z'``、``'all'`` 或
        ``'T'``（时间/守恒流）。映射 ``{'T':0,'Z':1,'Y':2,'X':3,'all':4}``；
        非法值抛 ``ValueError("Invalid link_dir: ...")``。
    link_max : int, default 0
        Maximum link displacement（空间分支输出位移轴长度
        ``2*link_max+1``，含正、零、负位移）。
    gauge_link : ndarray or None
        Gauge field, shape (Nd, Nx, Nx, Nx, Nc, Nc) or None/False for no link.
        **重要**：代码对输入执行 ``reshape(Nd,Nx,Nx,Nx,Nc,Nc)``，期望
        **链接优先 + 空间立方**布局（Nd=4 轴在最前），不是 PyQCD
        常规 ``(Nt,Nz,Ny,Nx,4,Nc,Nc)`` 布局；若提供数组元素总数不匹配
        会由 reshape 抛错，匹配但布局不同则语义错误（代码不校验）。
    eigvecs_max : ndarray or None
        Second set of eigenvectors（守恒流/时间分支必需，形状同
        eigvecs）；其他分支不使用。``conserved=True`` 或 ``link_dir=='T'``
        时直接 ``backend.asarray(eigvecs_max)``，None 会触发后端错误。
    conserved : bool, default False
        Whether this is a conserved current calculation；True 或
        ``link_dir=='T'`` 走时间方向二项分支。
    Nx : int, optional
        Spatial lattice size. Auto-detected from eigvecs if None
        （取 ``eigvecs.shape[1]``）。

    Returns
    -------
    ndarray
        VDV array. Shape depends on mode:
        - No link（``gauge_link is None``/bool 或 ``link_dir=='0'``）:
          ``(N_mom, 1, Nev, Nev)``；
        - Conserved/temporal（``conserved=True`` 或 ``link_dir=='T'``）:
          ``(2, Nev, Nev)``（两项时间链接正/厄米共轭收缩）；
        - Spatial link: ``(N_mom, 2*link_max+1, Nev, Nev)``（位移轴
          索引 ``link_indx + link_max``；负位移先构造链接路径再取
          厄米共轭，正位移用正向链接路径；``'all'`` 对三个空间方向
          求和并除以 3）。

    Raises
    ------
    ValueError
        ``link_dir`` 不在 dir_map；或底层 reshape/einsum 维度不匹配。
    TypeError
        输入无法转换为活动后端数组时。

    Notes
    -----
    * 输入 eigvecs/phase 经 ``backend.asarray`` 转换；无链接分支用
      ``eigvecs_conj_T = eigvecs_flat.conj().T`` 与 ``'VN,mV,nV->mNn'``
      一次算出 ``(N_mom,Nev,Nev)`` 并写入 ``VDV[:,0]``。
    * 守恒/时间分支：``gauge_link_t[3]``（链接索引轴 0 下的第 3 项，
      即 t 方向链接；注意这与 ``dir_map['T']=0`` 的校验值无关，分支
      在用到 axis_dir 前已返回）与 ``glink=reshape(Nx³,Nc,Nc)``；
      ``ev=reshape(Nev,Nx³,Nc)``、
      ``ev_max=reshape(Nev,Nx³,Nc)``。第一项
      ``ev.conj() · glink · ev_max``（``'nvc,vcb,Nvb->nN'``），第二项
      ``ev_max.conj() · glink.conj() · ev``（``'nvc,vbc,Nvb->nN'``），
      写入 ``VDV[0]/VDV[1]``，返回 ``(2,Nev,Nev)``。
    * 空间分支：
      - ``'all'``：``gauge_indices=[0,1,2]``、``roll_axes=[1,2,3]``、
        ``A=3.0``；单方向：``B=3-axis_dir``（X→0,Y→1,Z→2）选
        ``gauge_link_t[B]``，``roll_axes=[axis_dir]``，``A=1.0``；
      - 对每个 ``link_indx∈[-link_max, link_max]``：
        ``eig_rolled = roll(eigvecs, -link_indx, axis=roll_ax)``
        把 x+Δx 的本征矢移到 x；位移 0 直接 reshape 成
        ``(Nev,Nx³,Nc)``；
      - 位移非 0：``gauge_path = tile(I_3,(Nx³,1,1))``；负位移循环
        ``step`` 用 ``roll(_gauge_link, steps-step, axis=roll_ax-1)``
        乘链接，再 ``transpose(0,2,1).conj()`` 取厄米共轭；正位移循环
        ``step`` 用 ``roll(_gauge_link, -step, axis=roll_ax-1)`` 乘；
        随后 ``link_rolled = contract('vcb,Nvb->Nvc', gauge_path,
        eig_rolled.reshape(Nev,Nx³,Nc))`` 作用到本征矢颜色；
      - ``link_flat=reshape(Nev,V_full)`` 与 ``eigvecs_conj_T``、
        ``phase_exp`` 做 ``'VN,mV,nV->mNn'`` 得 ``(N_mom,Nev,Nev)``，
        累加到 ``VDV[:, link_indx+link_max]``；
      - 返回 ``VDV / A``。
    * ``roll_ax`` 为 1/2/3 对应 eigvecs 空间轴；``roll(axis=roll_ax-1)``
      作用在 `_gauge_link` 的空间轴 0/1/2（去首轴后）。
    * 本函数不校验 ``Nx`` 与 eigvecs/gauge 空间尺寸一致，也不校验
      ``link_max`` 范围（负数时 range 为空，输出位移轴长度为负会抛错）。
    * 守恒/时间分支忽略 ``phase_exp``，输出一般形状 ``(2,Nev,Nev)``；
      与另外两种分支形状不同，下游须按 ``link_dir``/``conserved`` 判断。
    """
    backend = get_backend()

    if Nx is None:
        Nx = eigvecs.shape[1]

    eigvecs = backend.asarray(eigvecs)
    Nev = eigvecs.shape[0]
    V_full = Nx * Nx * Nx * Nc

    if phase_exp is None:
        phase_exp = backend.ones((Nx, Nx, Nx, Nc), dtype=complex)
    phase_exp = backend.asarray(phase_exp)

    eigvecs_flat = eigvecs.reshape(Nev, V_full)
    eigvecs_conj_T = eigvecs_flat.conj().T
    phase_exp = phase_exp.reshape(-1, V_full)
    N_mom = phase_exp.shape[0]

    # ── Case 1: No gauge link ──
    if gauge_link is None or isinstance(gauge_link, bool) or link_dir == '0':
        # 无链接：形状 (N_mom, 1, Nev, Nev)，位移轴长度为 1（Δx=0）。
        VDV = backend.zeros((N_mom, 1, Nev, Nev), dtype=complex)
        VDV[:, 0, :, :] = cached_contract(
            'VN,mV,nV->mNn',
            eigvecs_conj_T, phase_exp, eigvecs_flat
        )
        return VDV

    # ── Read gauge link ──
    # 注意：期望链接优先布局 (Nd, Lx, Lx, Lx, Nc, Nc)，直接 reshape；
    # 与 PyQCD 常规 (Nt,Nz,Ny,Nx,4,Nc,Nc) 布局不同，不做语义转换。
    gauge_link_t = backend.asarray(gauge_link.copy())
    gauge_link_t = gauge_link_t.reshape(Nd, Nx, Nx, Nx, Nc, Nc)

    # Map direction to axis：link_dir → 方向编号（0..3）或 'all'=4。
    dir_map = {'T': 0, 'Z': 1, 'Y': 2, 'X': 3, 'all': 4}
    if link_dir not in dir_map:
        raise ValueError(f"Invalid link_dir: {link_dir}")
    axis_dir = dir_map[link_dir]

    # ── Case 2: Conserved current / temporal ──
    if conserved or link_dir == 'T':
        # 守恒流/时间方向：
        # VDV[0] = Σ φ†(x) U_t(x) φ_max(x)   （nve,vcb,Nvb -> nN）
        # VDV[1] = Σ φ_max†(x) U_t†(x) φ(x)  （nve,vbc,Nvb -> nN，glink 共轭）
        eigvecs_max = backend.asarray(eigvecs_max)
        _gauge_link = gauge_link_t[3]  # temporal link at Nd-index 3
        glink = _gauge_link.reshape(Nx**3, Nc, Nc)
        ev_max = eigvecs_max.reshape(Nev, Nx**3, Nc)
        ev = eigvecs.reshape(Nev, Nx**3, Nc)

        VDV = backend.zeros((2, Nev, Nev), dtype=complex)
        VDV[0] = cached_contract('nvc,vcb,Nvb->nN', ev.conj(), glink, ev_max)
        VDV[1] = cached_contract('nvc,vbc,Nvb->nN', ev_max.conj(), glink.conj(), ev)
        return VDV

    # ── Case 3: Spatial directions ──
    if axis_dir == 4:  # 'all': sum over X, Y, Z
        # 三个空间方向各算一份后求和，最后除以 3 取平均。
        A = 3.0
        gauge_indices = [0, 1, 2]
        roll_axes = [1, 2, 3]
    else:
        # 单方向：X(axis_dir=3)→gauge[0]/roll轴3；Y(2)→gauge[1]/轴2；
        # Z(1)→gauge[2]/轴1；B=3-axis_dir。
        A = 1.0
        B = 3 - axis_dir  # X(3)→gauge[0], Y(2)→gauge[1], Z(1)→gauge[2]
        gauge_indices = [B]
        roll_axes = [axis_dir]

    VDV = backend.zeros((N_mom, 2 * link_max + 1, Nev, Nev), dtype=complex)
    eye3 = backend.eye(Nc, dtype=complex)

    for g_idx, roll_ax in zip(gauge_indices, roll_axes):
        _gauge_link = gauge_link_t[g_idx]

        for link_indx in range(-link_max, link_max + 1):
            # 把 x+link_indx 的本征矢平移到 x（roll 负向=取正位移）。
            eig_rolled = backend.roll(eigvecs, -link_indx, axis=roll_ax)

            if link_indx == 0:
                # Δx=0：无 Wilson 线，直接展平颜色。
                link_rolled = eig_rolled.reshape(Nev, Nx**3, Nc)
            else:
                # 从逐点单位阵开始累积 Wilson 线链接（颜色矩阵路径）。
                gauge_path = backend.tile(eye3, (Nx**3, 1, 1))

                if link_indx < 0:
                    # 负位移：按正向链接乘积构造路径，最后整体取厄米共轭
                    # （转置最后两色轴并复共轭），实现反向传输。
                    steps = abs(link_indx)
                    for step in range(steps):
                        shift = steps - step
                        U_shifted = backend.roll(
                            _gauge_link, shift, axis=(roll_ax - 1)
                        ).reshape(Nx**3, Nc, Nc)
                        gauge_path = gauge_path @ U_shifted
                    gauge_path = gauge_path.transpose(0, 2, 1).conj()
                else:
                    # 正位移：顺序乘 U(x), U(x+1), ... U(x+link_indx-1)。
                    for step in range(link_indx):
                        U_shifted = backend.roll(
                            _gauge_link, -step, axis=(roll_ax - 1)
                        ).reshape(Nx**3, Nc, Nc)
                        gauge_path = gauge_path @ U_shifted

                # 将颜色空间 Wilson 线作用到本征矢（vcb,Nvb->Nvc）。
                link_rolled = cached_contract(
                    'vcb,Nvb->Nvc', gauge_path,
                    eig_rolled.reshape(Nev, Nx**3, Nc))

            # 与相位、共轭本征矢收缩得 (N_mom,Nev,Nev)，累加到对应位移片。
            link_flat = link_rolled.reshape(Nev, V_full)
            contrib = cached_contract(
                'VN,mV,nV->mNn', eigvecs_conj_T, phase_exp, link_flat)
            VDV[:, link_indx + link_max, :, :] += contrib

    # 'all' 时对 3 个方向平均；单方向 A=1 无变化。
    return VDV / A


# ═══════════════════════════════════════════════════════════════════
# Sink-to-source conversion (Hermitian conjugation)
# ═══════════════════════════════════════════════════════════════════

def sink2src(sink, dtype='VdV'):
    """把 sink 端顶点转换为 source 端顶点（Hermitian 共轭）。

    For VdV: source_{mn} = (sink_{nm})* = swapaxes(conj(sink), -1, -2)
    For VVV: source_{mnl} = (sink_{mnl})* = conj(sink)
    （VdV 转置最后两指标并共轭，VVV 全反对称三线性仅取复共轭。）

    Parameters
    ----------
    sink : ndarray-like
        Sink-side vertex tensor（任意前导批量/动量轴，最后两轴或三轴
        为本征矢指标）。
    dtype : {'VdV','VVV'}, default ``'VdV'``
        顶点类型；其他值抛 ``ValueError("Unknown dtype: ...")``。

    Returns
    -------
    ndarray
        Source-side vertex tensor（活动后端数组）：VdV 为
        ``swapaxes(conj(sink), -1, -2)``；VVV 为 ``conj(sink)``。
        注意 VdV 对最后两轴交换，因此输入若为 ``(N_mom,Nev,Nev)`` 输出
        同形状但二维指标转置；VVV 形状不变。

    Raises
    ------
    ValueError
        ``dtype`` 非 ``'VdV'``/``'VVV'``。
    TypeError
        ``sink`` 不可转为活动后端数组时由 ``backend.asarray`` 抛出。
    """
    backend = get_backend()
    if dtype == 'VdV':
        # VdV†：复共轭并交换最后两本征矢指标。
        return backend.swapaxes(backend.asarray(sink).conj(), axis1=-1, axis2=-2)
    elif dtype == 'VVV':
        # VVV：三线性在 ε 收缩下只需复共轭（无显式指标转置）。
        return backend.asarray(sink).conj()
    else:
        raise ValueError(f"Unknown dtype: {dtype}")


def perm_comb(N, M=1, dtype='perm', renormal=False):
    """排列/组合数（照抄 sush vertex_creator.perm_comb，类方法转函数）。

    对 ``dtype='perm'`` 返回下降排列数
    ``P(N,M) = N·(N−1)···(N−M+1)``（float）；对 ``dtype='comb'`` 返回
    ``C(N,M) = P(N,M)/M!``（float）。使用 ``numpy.prod`` 计算乘积，
    故返回 Python float，可能有极大数溢出为 inf 的风险（常规格点
    规模不会）。

    参数/分支语义（与参考实现逐字一致）：
    * 有效分支条件：``(renormal is False and M >= 0)`` 或
      ``(renormal is True and M >= 1)``：
      - ``dtype == 'perm'``：``np.prod([N-x for x in range(len([N]*M))])``，
        等价 ``∏_{x=0}^{M-1}(N−x)``；``M=0`` 时为空积 1.0；
      - ``dtype == 'comb'``：再除 ``np.prod(range(1,M+1))``（即 M!）。
    * 若 ``M <= 0`` 且 ``renormal is True``：递归
      ``perm_comb(N=N, M=1, dtype=dtype, renormal=False)``（即强制
      M=1 的 perm/comb）。
    * 其余情况（如 ``M<0`` 且 renormal False、未知 dtype）抛
      ``ValueError('mistake')``。

    Parameters
    ----------
    N : int/float
        总数（可参与 numpy 乘积；通常为非负整数）。
    M : int, default 1
        选取个数；合法非负（或 renormal=True 时 0 触发递归）。
    dtype : {'perm','comb'}, default ``'perm'``
        排列或组合。
    renormal : bool, default False
        控制允许的 M 范围与 M≤0 的重整化路径（见上）。

    Returns
    -------
    float
        计算得到的数（通过 ``float(...)`` 转出）。
    """
    import numpy as _npx

    if (renormal is False and M >= 0) or (renormal is True and M >= 1):
        if dtype == 'perm':
            # 下降阶乘 N*(N-1)*...*(N-M+1)（M=0 空积=1.0）。
            return float(_npx.prod([N - x for x in range(len([N] * M))]))
        if dtype == 'comb':
            # 组合数 = 下降阶乘 / M!。
            return float(
                _npx.prod([N - x for x in range(len([N] * M))])
                / _npx.prod([x for x in range(1, M + 1, 1)]))
    if M <= 0 and renormal is True:
        # 重整化路径：M<=0 时退化为 M=1 的单次排列/组合。
        return perm_comb(N=N, M=1, dtype=dtype, renormal=False)
    raise ValueError('mistake')


def _positive_index(value, name):
    """校验 ``value`` 为严格正整数（拒绝 bool），返回 Python ``int``。

    使用 ``operator.index`` 接受 NumPy 整数等整型协议对象，拒绝 float；
    bool/``np.bool_`` 显式抛 ``TypeError``；值 ≤0 抛 ``ValueError``。
    失败消息包含参数名 ``name``。
    """
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive integer, not bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a positive integer") from exc
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return int(result)


def _host_array(value, name):
    """把输入转成 host NumPy 数组用于**校验**（不产生计算输出张量）。

    转换顺序：
    1. 已是 ``np.ndarray`` → 原样返回；
    2. 有 ``detach`` 与 ``cpu``（Torch Tensor）→
       ``value.detach().cpu().numpy()``；
    3. 有 ``get`` 与 ``shape``（CuPy/适配对象）→ ``np.asarray(value.get())``；
    4. 其他 → ``np.asarray(value)``。
    转换失败（不可转换/属性错误等）统一抛
    ``TypeError(f"{name} must be an array-like real vector")``。注意第 2/3
    步可能触发显式设备同步/拷贝，仅用于验证动量等小对象，不用于大数组
    数据路径（``apply_momentum_smearing`` 会另行保留原张量设备）。
    """
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        try:
            return value.detach().cpu().numpy()
        except (AttributeError, TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be an array-like real vector") from exc
    if hasattr(value, "get") and hasattr(value, "shape"):
        try:
            return np.asarray(value.get())
        except (AttributeError, TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be an array-like real vector") from exc
    try:
        return np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be an array-like real vector") from exc


def _contains_bool(value):
    """递归检查 Python list/tuple 中是否含 bool/``np.bool_`` 元素。

    NumPy 常把 bool 与整数/浮点混合序列提升成整数/浮点数组而掩盖
    bool；在 ``np.asarray`` 前先检查能保留严格的“非 bool”约束。
    仅递归 list/tuple（不处理 ndarray/set/dict 内部）；标量直接判断。
    """
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(item) for item in value)
    return False


def _validate_momentum(momentum):
    """校验并返回有限实动量 ``(pz, py, px)``，dtype float64 的 NumPy 数组。

    校验步骤：
    1. 先 ``_contains_bool`` 拒绝 list/tuple 中的 bool；
    2. ``_host_array`` 转 host 数组；
    3. 必须为 1 维且形状恰 ``(3,)``（否则 ``ValueError``）；
    4. dtype kind 不得是 ``'b'``（bool）、``'c'``（复数）或其他非
       ``'i','u','f'`` 类型（字符串/对象等）→ ``TypeError``；
    5. 转 ``np.float64``（失败 ``TypeError``）；
    6. 全部有限（拒绝 NaN/inf）→ 否则 ``ValueError``。

    Parameters
    ----------
    momentum : array-like
        长度 3 的动量分量 ``[pz, py, px]``（以 2π/L 为单位的实数）。

    Returns
    -------
    np.ndarray, shape (3,), dtype float64
        合法的浮点动量副本/视图（host）。

    Raises
    ------
    TypeError
        含 bool、复数、非法 dtype 或不可转换。
    ValueError
        形状不是 (3,) 或含非有限值。
    """
    if _contains_bool(momentum):
        raise TypeError("momentum must contain finite real numbers, not bool")
    values = _host_array(momentum, "momentum")
    if values.ndim != 1 or values.shape != (3,):
        raise ValueError("momentum must have exactly three entries (pz, py, px)")
    if values.dtype.kind == "b":
        raise TypeError("momentum must contain finite real numbers, not bool")
    if values.dtype.kind == "c":
        raise TypeError("momentum must contain real, not complex, numbers")
    if values.dtype.kind not in "iu f":
        raise TypeError("momentum must contain finite real numbers")
    try:
        values = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("momentum must contain finite real numbers") from exc
    if not np.all(np.isfinite(values)):
        raise ValueError("momentum must contain finite real numbers")
    return values


def _validate_lattice_shape(lattice_shape):
    """校验显式空间形状 ``(Lz, Ly, Lx)`` 三个正整数，返回 Python int 元组。

    str/bytes 先拒绝（避免被当作字符序列拆成三字符）；其他可迭代对象
    转 tuple；长度必须恰 3（否则 ``ValueError``）；每个元素经
    ``_positive_index(value, "lattice_shape extent")`` 校验（拒绝 bool/
    float/非正）。
    """
    if isinstance(lattice_shape, (str, bytes)):
        raise TypeError("lattice_shape must contain exactly three extents")
    try:
        shape = tuple(lattice_shape)
    except TypeError as exc:
        raise TypeError("lattice_shape must contain exactly three extents") from exc
    if len(shape) != 3:
        raise ValueError("lattice_shape must contain exactly three extents")
    return tuple(_positive_index(value, "lattice_shape extent") for value in shape)


def _resolve_phase_shape(Nx=None, lattice_shape=None):
    """解析相位函数的空间形状：兼容 legacy 标量 ``Nx`` 与显式 shape。

    规则：
    1. ``lattice_shape is None``：
       - 若 ``Nx is None`` 抛 ``TypeError("Nx or lattice_shape must be
         supplied")``；
       - 先尝试把 ``Nx`` 当正整数（``_positive_index``）→ 各向同性
         ``(nx,nx,nx)``；
       - 若 ``Nx`` 不是整数（如 tuple/list），转交给
         ``_validate_lattice_shape(Nx)`` 得到显式三元组。
    2. ``lattice_shape`` 非 None：先校验三元组 ``shape``；若 ``Nx`` 为
       None 直接返回 ``shape``；否则：
       - ``Nx`` 是整数：要求 ``shape == (nx,nx,nx)``，否则 ``ValueError``；
       - ``Nx`` 非整数：把它作为 legacy shape 校验并要求等于 ``shape``，
         否则 ``ValueError``。
    返回三元组 ``(Lz,Ly,Lx)``（Python int）。

    Raises
    ------
    TypeError
        ``Nx`` 与 ``lattice_shape`` 同时缺省，或形状元素非整数/bool。
    ValueError
        长度非 3、元素非正、或两参数指定的形状不一致。
    """
    if lattice_shape is None:
        if Nx is None:
            raise TypeError("Nx or lattice_shape must be supplied")
        try:
            nx = _positive_index(Nx, "Nx")
        except TypeError:
            # Nx 可能是 (Lz,Ly,Lx)；转交显式形状校验。
            return _validate_lattice_shape(Nx)
        return (nx, nx, nx)

    shape = _validate_lattice_shape(lattice_shape)
    if Nx is None:
        return shape
    try:
        nx = _positive_index(Nx, "Nx")
    except TypeError:
        legacy_shape = _validate_lattice_shape(Nx)
        if legacy_shape != shape:
            raise ValueError(
                "Nx and lattice_shape specify different spatial shapes")
    else:
        if shape != (nx, nx, nx):
            raise ValueError(
                "Nx and lattice_shape specify different spatial shapes")
    return shape


def _exact_cubic_extent(volume):
    """若 ``volume`` 是精确整数立方则返回其立方根，否则返回 ``None``。

    先取 ``round(volume**(1/3))`` 附近窗口 ``[max(1,guess-2), guess+2]``
    做精确整数 ``extent**3 == volume`` 校验（避免浮点开立方误差）；
    ``volume <= 0`` 或非立方返回 ``None``。
    """
    if volume <= 0:
        return None
    guess = max(1, int(round(volume ** (1.0 / 3.0))))
    for extent in range(max(1, guess - 2), guess + 3):
        if extent ** 3 == volume:
            return extent
    return None


def _coerce_active_array(value, backend, backend_name):
    """把输入转换为活动后端数组，同时尽量保留其原生 dtype/设备。

    分后端策略：
    * **torch**：若 ``value`` 已是 ``torch.Tensor`` 直接返回（保留其
      device/dtype，不搬到全局默认设备）；否则 ``backend.asarray``。
    * **numpy**：对带 ``detach``/``cpu`` 的对象显式
      ``value.detach().cpu().numpy()``；对带 ``get``/``shape`` 的对象
      ``np.asarray(value.get())``；其他落到 ``backend.asarray``。
    * **cupy**：先 ``backend.asarray``；若类型/值错误且对象有
      ``detach``/``cpu``，转 host numpy 后再 ``backend.asarray``；
      否则重抛。
    * 其他后端：``backend.asarray(value)``。

    该函数不做 dtype 转换，只做“到正确后端”的转换；供 VdV/VVV 等入口
    接收 NumPy/CuPy/Torch 输入。
    """
    if backend_name == "torch":
        # A Tensor already has an authoritative device.  Do not silently move
        # it to the globally configured device; NumPy/CuPy inputs still follow
        # the Torch adapter's configured device through ``backend.asarray``.
        try:
            import torch
        except ImportError:  # pragma: no cover - active torch implies import
            torch = None
        if torch is not None and isinstance(value, torch.Tensor):
            return value
        return backend.asarray(value)
    if backend_name == "numpy":
        # NumPy forbids implicit conversion of CuPy arrays and may refuse a
        # Torch tensor requiring grad.  Explicit host conversion is confined
        # to the NumPy-active case, where CPU output is the requested backend.
        if hasattr(value, "detach") and hasattr(value, "cpu"):
            return np.asarray(value.detach().cpu().numpy())
        if hasattr(value, "get") and hasattr(value, "shape"):
            return np.asarray(value.get())
    if backend_name == "cupy":
        try:
            return backend.asarray(value)
        except (TypeError, ValueError):
            if hasattr(value, "detach") and hasattr(value, "cpu"):
                return backend.asarray(value.detach().cpu().numpy())
            raise
    return backend.asarray(value)


def _is_supported_complex_dtype(dtype):
    """仅接受 ``complex64``/``complex128``（拒绝隐式提升/其他 dtype）。

    若 ``dtype`` 有 ``is_complex=True`` 属性（Torch dtype），用
    ``str(dtype).endswith('complex64'/'complex128')`` 判定；否则经
    ``np.dtype(dtype)`` 比较两种复数类型。转换失败/其他类型返回 False。
    """
    if getattr(dtype, "is_complex", False):
        name = str(dtype)
        return name.endswith("complex64") or name.endswith("complex128")
    try:
        dtype = np.dtype(dtype)
    except TypeError:
        return False
    return dtype in (np.dtype(np.complex64), np.dtype(np.complex128))


def _backend_asarray(backend, value, *, dtype=None, device=None,
                     backend_name=None):
    """调用后端通用 ``asarray``，仅在 torch 分支传 ``device`` 关键字。

    NumPy/CuPy 的 asarray 没有 ``device`` 参数；Torch 适配层支持
    ``backend.asarray(value, dtype=dtype, device=device)``。该包装避免
    在非 torch 后端传入多余关键字。
    """
    if backend_name == "torch":
        return backend.asarray(value, dtype=dtype, device=device)
    return backend.asarray(value, dtype=dtype)


def _backend_arange(backend, stop, *, dtype, device=None, backend_name=None):
    """调用后端通用 ``arange(stop,dtype=...)``，仅在 torch 分支传 ``device``。"""
    if backend_name == "torch":
        return backend.arange(stop, dtype=dtype, device=device)
    return backend.arange(stop, dtype=dtype)


def _phase_device_context(eigvecs, backend_name):
    """为 CuPy 临时相位数组选择与 ``eigvecs`` 相同的 CUDA 设备上下文。

    非 CuPy 后端返回 ``contextlib.nullcontext()``（无操作）；CuPy 时尝试
    ``cp.cuda.Device(eigvecs.device.id)``，若无法获取（AttributeError/
    ImportError）退回 nullcontext。作为 ``with`` 上下文用于
    ``apply_momentum_smearing`` 中分配 z/y/x/phase 临时数组。
    """
    if backend_name != "cupy":
        return nullcontext()
    try:
        import cupy as cp
        return cp.cuda.Device(eigvecs.device.id)
    except (AttributeError, ImportError):  # pragma: no cover - active CuPy
        return nullcontext()


def _resolve_eigvec_shape(eigvecs, lattice_shape):
    """校验本征矢秩并解析其空间形状 ``(Lz,Ly,Lx)``。

    支持两种布局：
    * 5D ``(Nev,Nz,Ny,Nx,Nc)``：要求 ``Nev>0`` 与 ``Nc>0``；空间
      extent 从 ``shape[1:4]`` 经 ``_positive_index`` 校验。若提供
      ``lattice_shape``，必须与推出形状完全一致，否则 ``ValueError
      ("lattice_shape does not match eigvecs (Nz, Ny, Nx)")``。
    * 3D 展平 ``(Nev,V,Nc)``：要求 ``Nev>0``、``Nc>0``、``V>0``；
      - 无 ``lattice_shape`` 时仅当 ``V`` 是精确立方数才返回
        ``(extent,extent,extent)``（``_exact_cubic_extent``），否则抛
        ``ValueError("flattened eigvecs require lattice_shape unless V is
        an exact cube")``；
      - 给出 ``lattice_shape`` 时校验其体积乘积等于 ``V``，否则
        ``ValueError("lattice_shape volume does not match flattened
        eigvecs")``。

    Raises
    ------
    ValueError
        秩不是 3/5、Nev/Nc/空间维非正、形状不匹配或立方条件不满足。
    TypeError
        ``lattice_shape`` 非形状序列/含 bool/非整数（来自校验函数）。
    """
    if eigvecs.ndim not in (3, 5):
        raise ValueError(
            "eigvecs must have shape (Nev,Nz,Ny,Nx,Nc) or (Nev,V,Nc)")
    if eigvecs.shape[0] <= 0 or eigvecs.shape[-1] <= 0:
        raise ValueError("eigvecs Nev and Nc dimensions must be positive")

    if eigvecs.ndim == 5:
        inferred = tuple(_positive_index(size, "eigvecs spatial extent")
                         for size in eigvecs.shape[1:4])
        if lattice_shape is None:
            return inferred
        explicit = _validate_lattice_shape(lattice_shape)
        if explicit != inferred:
            raise ValueError(
                "lattice_shape does not match eigvecs (Nz, Ny, Nx)")
        return explicit

    # 展平布局 (Nev,V,Nc)：需用显式形状或验证 V 为立方数。
    volume = _positive_index(eigvecs.shape[1], "eigvecs spatial volume")
    if lattice_shape is None:
        extent = _exact_cubic_extent(volume)
        if extent is None:
            raise ValueError(
                "flattened eigvecs require lattice_shape unless V is an exact cube")
        return (extent, extent, extent)
    explicit = _validate_lattice_shape(lattice_shape)
    if math.prod(explicit) != volume:
        raise ValueError("lattice_shape volume does not match flattened eigvecs")
    return explicit


def apply_momentum_smearing(eigvecs, momentum, lattice_shape=None):
    """对蒸馏本征矢逐点乘空间动量涂抹相位（本征矢局部相位乘法）。

    The phase is

    ``exp[-i 2*pi*(pz*z/Lz + py*y/Ly + px*x/Lx)]``

    with coordinates ordered as ``(z, y, x)`` and momentum ordered as
    ``(pz, py, px)``.  This is an eigenvector-local phase multiplication; it
    is distinct from a sink momentum projection or a VdV/VVV contraction.
    逐本征矢（保留 Nev/Nc 维度）把同一空间相位乘入，物理上等价于给
    本征矢以傅里叶动量模式加相位（用于动量涂抹/源相位），不改变颜色
    或本征矢归一。

    Parameters
    ----------
    eigvecs : backend array, complex64 or complex128
        Either ``(Nev, Nz, Ny, Nx, Nc)`` or flattened ``(Nev, V, Nc)``。
        必须已经是活动后端的数组/可转换对象；dtype 必须为
        complex64/complex128（否则 ``TypeError``）。
    momentum : array-like, shape (3,)
        Signed finite Fourier mode numbers ``(pz, py, px)``.  The physical
        lattice momentum is ``a*p_i = 2*pi*momentum_i/L_i``。必须为长度
        3 的有限实数向量（拒绝 bool/复/非有限）。
    lattice_shape : tuple of int, optional
        ``(Lz, Ly, Lx)`` for flattened input.  A five-dimensional input must
        agree with its spatial axes.  It may be omitted only for exact cubic
        flattened volumes (3D 展平时要求 ``lattice_shape`` 明确给出，除非
        体积 V 恰为整数立方；5D 时若给出必须与自身空间维一致)。

    Returns
    -------
    backend array
        Same shape, complex dtype, backend and (where applicable) device as
        the active computation/input backend。零动量时**直接返回输入
        对象本身**（不拷贝，不强制转换）；非零时返回同形状的新乘相位
        数组。

    Raises
    ------
    TypeError, ValueError
        For bool/complex/non-finite momentum, malformed shapes, non-complex
        eigenvectors, unsupported complex precision, or shape mismatches.
        具体：eigvecs dtype 非支持复数 → ``TypeError``；动量非常数 3
        或含 bool/复/NaN/inf → ``TypeError``/``ValueError``；空间形状
        与 5D 本征矢不符或 3D 无法解析 → ``ValueError``。

    Notes
    -----
    * 设备/后端策略：Torch 输入若是 ``torch.Tensor`` 则保留其 ``device``
      （不搬到全局默认设备）；NumPy 输入按当前后端；CuPy 用
      ``_phase_device_context`` 在 ``eigvecs.device.id`` 的 CUDA 设备
      上下文内分配坐标与相位。非 Torch 输入的 ``device`` 参数为 None
      并交给后端 adapter。
    * 高精度常数构造：相位系数 ``-2j*pi`` 先以 host numpy 数组拼成
      ``complex64``（若 dtype 为 complex64）或 ``complex128``，再经
      ``_backend_asarray`` 送入后端；注释说明目的：避免 torch 把 Python
      复标量先以 complex64 生成后再转 complex128 时丢失 π 的数字精度。
    * 形状对齐：5D 输入时相位 reshape ``(1,Lz,Ly,Lx,1)``，3D 展平输入
      时 reshape ``(1,Lz*Ly*Lx,1)``；展平顺序按行主序 ``z,y,x`` 与
      eigvecs ``reshape(Nev,-1,Nc)`` 的空间顺序一致（调用方需保证按
      此顺序展平）。
    * 物理动量以 ``2π/L`` 为单位；若 ``momentum`` 给的是任意实数，
      相位仍按 ``2π*m_i/L_i`` 计算（不取整）。
    * 输出 dtype 与 eigvecs 相同（缩放乘 phase 保持）；后端与（torch）
      设备保持，不隐式 host 往返。
    """
    backend = get_backend()
    backend_name = get_backend_name()
    # 转活动后端并保留原生 dtype/设备；校验仅支持 complex64/complex128。
    eigvecs = _coerce_active_array(eigvecs, backend, backend_name)
    if not _is_supported_complex_dtype(getattr(eigvecs, "dtype", None)):
        raise TypeError("eigvecs dtype must be complex64 or complex128")
    momentum = _validate_momentum(momentum)
    shape = _resolve_eigvec_shape(eigvecs, lattice_shape)

    # Keep a directly supplied Torch tensor's device.  NumPy/CuPy inputs are
    # already placed by the active backend adapter.
    device = getattr(eigvecs, "device", None) if backend_name == "torch" else None
    if np.all(momentum == 0.0):
        # 零动量：相位恒 1，直接返回原对象（不拷贝、不强转）。
        return eigvecs

    complex_dtype = eigvecs.dtype
    # 与复数精度匹配的实数 dtype：complex64↔float32，complex128↔float64。
    real_dtype = np.float32 if str(complex_dtype).endswith("64") else np.float64
    momentum_backend = _backend_asarray(
        backend, momentum.astype(real_dtype, copy=False), dtype=real_dtype,
        device=device, backend_name=backend_name)

    lz, ly, lx = shape
    # 在目标设备上构造 z/y/x 坐标与相位参数 angle = pz*z/lz + ...（无量纲）。
    with _phase_device_context(eigvecs, backend_name):
        z = _backend_arange(backend, lz, dtype=real_dtype, device=device,
                            backend_name=backend_name)
        y = _backend_arange(backend, ly, dtype=real_dtype, device=device,
                            backend_name=backend_name)
        x = _backend_arange(backend, lx, dtype=real_dtype, device=device,
                            backend_name=backend_name)
        angle = (
            momentum_backend[0] * z[:, None, None] / lz
            + momentum_backend[1] * y[None, :, None] / ly
            + momentum_backend[2] * x[None, None, :] / lx
        )
        phase_argument = _backend_asarray(
            backend, angle, dtype=complex_dtype, device=device,
            backend_name=backend_name)
        # Do not pass a Python complex scalar through the Torch adapter:
        # ``torch.as_tensor(complex_scalar)`` starts at complex64 and a later
        # cast to complex128 cannot recover the lost digits of pi.
        # 系数 -2πi 先按目标精度在 host 构造，再送入后端，避免 π 精度损失。
        coefficient_host_dtype = (
            np.complex64 if str(complex_dtype).endswith("64")
            else np.complex128)
        coefficient = _backend_asarray(
            backend,
            np.asarray([-2j * np.pi], dtype=coefficient_host_dtype),
            dtype=complex_dtype, device=device, backend_name=backend_name)[0]
        phase = backend.exp(phase_argument * coefficient)
        phase = _backend_asarray(
            backend, phase, dtype=complex_dtype, device=device,
            backend_name=backend_name)

    # 按输入秩重塑：5D (Nev,Lz,Ly,Lx,Nc) 广播到 (1,Lz,Ly,Lx,1)；
    # 3D (Nev,V,Nc) 展平空间后广播到 (1,Lz*Ly*Lx,1)。
    if eigvecs.ndim == 5:
        phase = phase.reshape((1, lz, ly, lx, 1))
    else:
        phase = phase.reshape((1, lz * ly * lx, 1))
    # 逐元素乘相位（本征矢局部相位，不混合 Nev/Nc/颜色）。
    return eigvecs * phase


def momsmear_phase(Nx: int, Mom):
    """返回 legacy NumPy 涂抹相位向量 ``e^{-i2π Mom·Pos/Nx}``（各向同性）。

    ``Pos=(z,y,x)`` and the returned contiguous vector uses
    ``z*Nx**2 + y*Nx + x``.  This compatibility helper intentionally always
    returns a NumPy complex128 array; use :func:`apply_momentum_smearing` for
    active-backend eigenvector multiplication and rectangular lattices.

    具体：``Nx`` 经 ``_positive_index`` 校验为正整数；``Mom`` 经
    ``_validate_momentum`` 校验为有限实三元组 ``[pz,py,px]``。生成
    ``z,y,x = np.indices((Nx,Nx,Nx),float64)``，计算
    ``pos_dot = (z*pz + y*py + x*px)/Nx``，取 ``np.exp(-2jπ pos_dot)``
    后按行主序展平为长度 ``Nx**3`` 的连续 ``complex128`` 一维向量。

    Parameters
    ----------
    Nx : int
        各向同性空间尺寸，正非 bool 整数。
    Mom : array-like, shape (3,)
        动量摩尔数 ``[pz, py, px]``；有限实数。

    Returns
    -------
    np.ndarray, shape (Nx**3,), dtype complex128 (C-contiguous)
        展平相位（host NumPy，不随活动后端）；索引对应
        ``z*Nx**2 + y*Nx + x``。

    Raises
    ------
    TypeError / ValueError
        ``Nx`` 非正整数/为 bool，或 ``Mom`` 非法（非三元素/含 bool/复/
        非有限等）。
    """
    nx = _positive_index(Nx, "Nx")
    momentum = _validate_momentum(Mom)
    # 构造三维坐标网格 (z,y,x)，展平顺序 z 最慢、x 最快。
    z, y, x = np.indices((nx, nx, nx), dtype=np.float64)
    pos_dot = (z * momentum[0] + y * momentum[1] + x * momentum[2]) / nx
    # exp(-2πi p·x/Nx) 用 complex128 计算，展平并保证 C 连续。
    flat = np.exp(np.asarray(-2j * np.pi * pos_dot, dtype=np.complex128))
    return np.ascontiguousarray(flat.reshape(-1), dtype=np.complex128)
