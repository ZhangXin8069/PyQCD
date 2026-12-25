"""
胶子 TMD-PDF 提取（梯度流重整化方案）——本库核心目标
====================================================

本模块在 PyQCD 物理链中的定位
----------------------------
这是 ``pyqcd.renorm`` 的**胶子 TMD 算符构造与格点矩阵元计算层**，也是本库
物理目标的核心入口：从裸规范场（``(Nt,Nz,Ny,Nx,4,3,3)``）出发，构造 Clover
场强与基础表示 staple Wilson 线，计算局域/时间片/全通道 TMD OPE 张量，
并提供梯度流重整化算符、staple 臂长平台外推、不变振幅 Fourier 与 CS 核
比值提取。它上承 ``pyqcd.operator._gluon_ope``（Clover/对偶场强）与
``_gradient_flow``（Wilson flow），下接 ``_tmdextract`` 的匹配/提取、
TMD 工作流与报告。无文件 IO；支持 numpy/cupy/torch 后端。

参照 `refer/papers/gluon_tmd_gradient_flow_continuum.tex` 构造：

1. 伴随表示下的胶子准 TMD 算符（Eq.:M_adj_tmd）：
       M^{μλ;νρ}(z, b⊥) = F^{μλ}(z, b⊥)·U_{adj}(staple)·F^{νρ}(0)

2. 基础表示格点实现（Eq.:staple_wilson, Eq.:M_fund_tmd）：
       W_⊏(z, b⊥) = U_z†((z+L)n̂_z + b⊥, b⊥)·U_⊥((z+L)n̂_z+b⊥, (z+L)n̂_z)
                     ·U_z((z+L)n̂_z, z n̂_z)
       M(x) = Tr[ F(x)·W_⊏(x,y)·F(y)·W_⊏†(x,y) ],
       y = x + z n̂_z + b⊥

3. 可乘性重整化组合（Eq.:O_mult_tmd）：令 i,j 为 z_dir 之外的两个空间方向，
       O(z, b⊥) = M^{ti;ti} + M^{tj;tj} − 2·M^{ij;ij}
   该组合的一圈 UV 反常量纲使整体（至少一圈水平）乘法可重整化；
   共线极限 b⊥→0 约化为胶子准 PDF 算符。

4. 不变振幅（Eq.:Mpp_extract_tmd, Eq.:Mpp_PDF_tmd）：
       M^{ti;it}(z,b⊥) + M^{ji;ij}(z,b⊥) = 2 p₀² M_pp(ν, b⊥)
       −M_pp(ν, b⊥) = ½ ∫₋₁¹ dx e^{−ixν} x·g(x, b⊥)

5. 梯度流重整化：先用 Wilson flow（_gradient_flow.wilson_flow）把规范场
   演化到无量纲流时间 ``tau=t/a²``（如物理 ``t=3a²`` 对应 ``tau=3``），再计算上述算符——
   Monahan–Orginos 2017 / NieMiera et al. 2025 的自重整化方案。

6. b⊥ 依赖的软函数 / Collins–Soper 核：TMD 重整化需软函数 S(b⊥)，
   本模块提供从准 TMD 矩阵元比值提取 CS 核的框架（LPC 2020 方案）。

张量布局、方向与符号约定
------------------------
- 规范场：``(Nt,Nz,Ny,Nx,4,3,3)``，方向索引 ``0=x,1=y,2=z,3=t``，颜色
  矩阵在最后两轴；Clover 场强由 ``plaquette_clover(U, mu, nu)`` 给出。
- 空间方向 ``z_dir/b_dir`` 只允许 0/1/2（x/y/z）且必须不同；方向 → 数组轴
  映射 ``a_dir = 3 − dir``（因为轴序 t,z,y,x）。横向两方向
  ``i=(z_dir+1)%3``、``j=(z_dir+2)%3``（代码注释：其对称性成立）。
- 规范场场强先逐点投影到 su(Nc) 无迹部分 ``F−Tr(F)/Nc·I``；基础迹
  ``Tr[F(x) W F(y) W†]`` 的颜色归一化因子由 ``color_normalization``：
  ``'fundamental_trace'=1.0``、``'adjoint'=2.0``。
- 全通道 OPE 输出轴（schema-v2）：
  ``(channel,orientation,component,z,b,Nt)``，channel 0=unpolarized、
  1=helicity；orientation 0=+z,1=−z,2=+,−之和,3=+,−之差（无 ½ 因子）；
  component 0=组合,1=Mtiti,2=Mijij,3=ti,4=tj,5=ij；最终 helicity 相位
  投影不在此处施加。``full_channel_tmd_ope_time`` 返回 dtype 为 CPU 端
  U.dtype（若后端张量会自动取 CPU dtype），空间按轴 (1,2,3) 求和保留 Nt。
- ``tmd_matrix_elements`` 的逐点 O 先验证虚部无实质残留（``rtol/atol``），
  再空间求和；``spatial_sum=True`` 对空间**与时间**求和后再取 ``mean``
  （即每时间片空间和的均值）；``False`` 保留逐格点数组。``tmd_matrix_elements_time``
  不做时间平均，返回逐时间片空间和。
- ``fit_staple_plateau`` 用 ``analysis._ratio_fit.fit_constant_window`` 做
  bootstrap/jackknife 常数平台拟合；失败/数据不足时返回统一 NaN 结果字典
  （fit_status='statistically_unidentifiable'），不抛错。

公开 API 一览
-------------
- ``staple_wilson_line(U, z, b_perp, z_dir=2, b_dir=0, L=None)``：
  基础表示 staple Wilson 线（三段路径）。
- ``staple_wilson_line_2d(U, z, b_x, b_y, ..., transverse_order=(0,1))``：
  双分量横向阶梯 staple（显式横向顺序）。
- ``M_mu_lambda_nu_rho(U, mu, lam, nu, rho, z, b_perp, ...)``：
  单分量双场强 TMD 矩阵元（逐格点色迹）。
- ``gluon_tmd_operator(U, z, b_perp, ...)``：可乘性组合 O。
- ``tmd_matrix_elements(...)``：O(z,b) 批量（空间/时间平均）。
- ``tmd_matrix_elements_time(...)``：O(z,b) 逐时间片空间和。
- ``full_channel_tmd_ope_time(...)``：两通道×四方向×六分量×z×b×Nt。
- ``full_channel_tmd_ope_time_2d(...)``：双横向分量版本。
- ``gradient_flow_renormalized_tmd(U, tau, z_list, b_list, ...)``：
  Wilson flow 后计算 TMD 矩阵元。
- ``self_renormalized_ratio(O_z, O_z0, z_s=2)``：自重整化比值 O(z)/O(z_s)。
- ``invariant_amplitude(M_pp, x_grid, b_perp, nu_grid=None)``：
  不变振幅 Fourier → x·g(x,b⊥)。
- ``collins_soper_kernel(R_b, b_list, z_list, pz_gev)``：ln Pz–ln R 线性
  回归提取 CS 核（斜率 + 误差）。
- ``scan_staple_length(...)``：staple 扫描输入规范化/计算。
- ``fit_staple_plateau(...)``：staple 长度平台外推。

数据流 / 上下游依赖
-------------------
- 上游：``pyqcd.tools._backend.get_backend``、``numpy``、
  ``pyqcd.operator._gluon_ope.plaquette_clover/compute_dual_field_strength``、
  ``_gradient_flow.wilson_flow``、``pyqcd.analysis._ratio_fit.fit_constant_window``。
- 下游：``_tmdextract`` 的提取/匹配、TMD 工作流与冻结测试；
  ``__init__`` re-export 全部公开入口。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> W = staple_wilson_line(U, z=2, b_perp=1)
>>> O = gluon_tmd_operator(U, z=2, b_perp=1)       # 逐格点组合
>>> m = tmd_matrix_elements(U, z_list=[2,3], b_list=[0,1])
>>> ope = full_channel_tmd_ope_time(V, [2,3], [0,1])   # 流化后全通道
>>> xg = invariant_amplitude(M_pp, x_grid, b_perp, nu_grid=nu)
>>> gamma, gerr = collins_soper_kernel(R_b, b_list, z_list, pz=[2,4,6])

注意事项 / 设计边界
-------------------
- ``staple_wilson_line`` 的路径从 x 沿 ``−L z_dir`` → ``+b_perp b_dir``
  → ``+(L+z) z_dir`` 连到 ``x + b_perp b̂ + z ẑ``；负步长自动共轭转置链接。
  ``L=None`` 时取 ``abs(z)``；臂长 L 须非负（构建链外的有效长度）。
- **批量 L 约定**：``tmd_matrix_elements``/``tmd_matrix_elements_time``
  在批量内共用同一臂长；``L=None`` 时取 ``max(|z_list|)``。
- **色彩无迹/实部门控**：``M``/``O`` 的逐点结果先经 ``_checked_real_part``
  拒绝实质虚部（complex64 放宽阈值），避免空间求和把交替虚部抵消成看似
  实数；这是防静默错误的关键。
- ``full_channel_tmd_ope_time`` 的 helicity 用对偶场强
  ``dual_fields``（在 origin/第二端点，代码通过 ``compute_dual_field_strength``
  对 pairs (3,i),(3,j),(i,j) 构建 canonical signed dual；与 ``fields``
  作 second_fields 传入），最终 helicity 相位投影需调用方另行施加；
  finite-b helicity 是受控扩展，无独立 finite-b oracle。
- ``invariant_amplitude`` **必须显式提供 nu_grid**（非负、从 0 开始、
  严格递增、与 M_pp 首维等长）；不猜单位动量/周期长度。换元用
  ``np.trapezoid``（旧版回退 ``np.trapz``）。
- ``collins_soper_kernel`` 仅做每 b 的 ``ln R ~ a·ln Pz + b`` 最小二乘，
  误差为残差估计 ``sqrt(SSE/(n−2))``；不处理 z_list 数值（只标记）。
- ``fit_staple_plateau`` 仅接受 (n_L, n_sample) 二维扫描；扫描含实质虚部
  （max|Im|>1e-12）、有限性失败、窗口点 <2、样本 <2 时返回 NaN 诊断字典；
  ``window`` 可为 (L_min,L_max) 含 None 边界（None→±∞）；``sort=True`` 时
  L 不得含重复。
- 后端兼容性：``_normalize_compute_dtype`` 仅允许 complex64/complex128；
  torch 张量按输入 dtype 解析；``_to_cpu`` 依赖后端 ``asnumpy`` 或回退
  ``np.asarray``。Staple/单算符路径直接使用后端张量运算，不自动转 CPU；
  批量汇总路径通过 ``_to_cpu`` 转 NumPy 再求和。
"""
from __future__ import annotations

import numpy as np

from ..tools._backend import get_backend
from ..analysis._ratio_fit import fit_constant_window


def _normalize_compute_dtype(compute_dtype, reference_dtype):
    """Return a supported complex backend dtype without host-only coercion.

    根据 ``reference_dtype`` 所属模块判断后端：torch dtype 需在
    ``(torch.complex64, torch.complex128)`` 中，或把字符串
    ``'complex64'/'complex128'`` 映射到 torch 对应 dtype；numpy/cupy 走
    ``np.dtype`` 并仅接受 complex64/complex128。非法类型/字符串抛
    ``ValueError``。不转换成 NumPy，避免跨设备/host 强制。
    """
    module = type(reference_dtype).__module__.split(".", 1)[0]
    if module == "torch":
        import torch
        allowed = (torch.complex64, torch.complex128)
        if compute_dtype in allowed:
            return compute_dtype
        if isinstance(compute_dtype, torch.dtype):
            raise ValueError("compute_dtype 必须是 complex64 或 complex128")
        try:
            mapped = {
                "complex64": torch.complex64,
                "complex128": torch.complex128,
            }[str(compute_dtype)]
        except KeyError as exc:
            raise ValueError(
                "compute_dtype 必须是 complex64 或 complex128") from exc
        return mapped

    try:
        resolved = np.dtype(compute_dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "compute_dtype 必须是 complex64 或 complex128") from exc
    if resolved not in (np.dtype("complex64"), np.dtype("complex128")):
        raise ValueError("compute_dtype 必须是 complex64 或 complex128")
    return resolved


def _to_cpu(x):
    """后端无关的 GPU→CPU 转换（运行时取后端，兼容 numpy/cupy/torch）。

    优先调用当前后端的 ``asnumpy``（cupy/torch 适配层提供）；若不存在
    （如纯 NumPy 后端）则回退 ``np.asarray(x)``。不做 dtype 变换。
    """
    asnumpy = getattr(get_backend(), 'asnumpy', None)
    if asnumpy is not None:
        return asnumpy(x)
    return np.asarray(x)


def _checked_real_part(values, context, rtol=1.0e-12, atol=1.0e-14):
    """Return the real part after rejecting a material imaginary residual.

    参数
    ----
    values : array_like
        待检验输出（可为实/复合 dtype）。
    context : str
        错误信息中的来源说明。
    rtol, atol : float
        虚部容差（complex64 会自动放宽到 rtol≥1e-5、atol≥1e-6）。

    行为
    ----
    非有限值直接抛 ``ValueError``；实数输入原样返回；复数输入计算
    ``imag_max = max|Im|`` 与 ``scale = max(1, max|Re|)``，仅当
    ``imag_max <= atol + rtol·scale`` 时返回 ``raw.real``，否则抛
    ``ValueError``（拒绝实质虚部，不静默投影）。默认阈值对 float64
    极为严格，用于保证空间求和不把数值噪声/物理非实分量吞掉。
    """
    raw = np.asarray(values)
    if not np.isfinite(raw).all():
        raise ValueError(f"{context} contains non-finite values")
    if not np.iscomplexobj(raw):
        return raw
    if raw.dtype == np.dtype("complex64"):
        rtol = max(float(rtol), 1.0e-5)
        atol = max(float(atol), 1.0e-6)
    imag_max = float(np.max(np.abs(raw.imag)))
    scale = max(1.0, float(np.max(np.abs(raw.real))))
    if imag_max > atol + rtol * scale:
        raise ValueError(
            f"{context} contains a material imaginary residual "
            f"(max|Im|={imag_max:.3g}, scale={scale:.3g})")
    return raw.real


from ..operator._gluon_ope import plaquette_clover, compute_dual_field_strength
from ._gradient_flow import wilson_flow


# ═══════════════════════════════════════════════════════════════════
# 基础表示 staple Wilson 线
# ═══════════════════════════════════════════════════════════════════

def _validate_spatial_directions(z_dir, b_dir):
    """校验并规范化 TMD 的纵向/横向空间方向。

    要求二者为（非 bool）整数且 ∈ {0,1,2}（x/y/z；不含时间方向 3），
    且 ``z_dir != b_dir``。返回 ``(int(z_dir), int(b_dir))``；否则抛
    ``ValueError``。所有公开入口在构造路径前均先调用它。
    """
    directions = []
    for name, value in (("z_dir", z_dir), ("b_dir", b_dir)):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))):
            raise ValueError(
                f"{name} 必须是非布尔空间整数 0=x, 1=y, 2=z")
        value = int(value)
        if value not in (0, 1, 2):
            raise ValueError(
                f"{name} 必须是空间方向 0=x, 1=y, 2=z")
        directions.append(value)
    if directions[0] == directions[1]:
        raise ValueError("staple 的纵向与横向方向必须不同")
    return tuple(directions)


def staple_wilson_line(U, z, b_perp, z_dir=2, b_dir=0, L=None):
    """构造 staple Wilson 线 W_⊏(z, b⊥)（Eq.:staple_wilson）。

    W_⊏ = U_z†((z+L)n̂_z + b⊥, b⊥) · U_⊥((z+L)n̂_z + b⊥, (z+L)n̂_z)
          · U_z((z+L)n̂_z, z n̂_z)

    Args:
        U: 规范场 (Nt,Nz,Ny,Nx,4,3,3)。
        z: 纵向分离（格点单位）。
        b_perp: 横向位移（格点单位）。
        z_dir: 纵向方向（2=z 轴，默认）。
        b_dir: 横向方向（0=x 轴，1=y 轴；默认 0）。
        L: staple 臂长（默认 = z）。
    Returns:
        W_⊏，形状 (Nt,Nz,Ny,Nx,3,3)，逐格点（x 为起点）。

    Raises:
        ValueError: z_dir/b_dir 非空间整数、为布尔、非法或相等；L<0。

    Notes:
        - 路径按 Zhang et al. (2022) Eq.(12) 的三段构造：
          ``−L z_dir`` → ``b_perp b_dir`` → ``(L+z) z_dir``（总位移
          ``(B_perp, B_perp + z·ẑ)``）；每段由 ``_path_product`` 累乘链接，
          负步自动使用共轭转置。
        - 初值 W 为广播的单位矩阵（``U.shape[:4]+(nc,nc)``），颜色维
          ``nc=U.shape[-1]``；支持任意 nc 但下游 su(Nc) 投影默认 Nc=3 的
          约定。
        - 返回后端广播张量（可能非底层可写副本）；函数不重新验证 U 形状，
          U 应按 ``(Nt,Nz,Ny,Nx,4,Nc,Nc)`` 传入。
    """
    cp = get_backend()
    z_dir, b_dir = _validate_spatial_directions(z_dir, b_dir)
    if L is None:
        L = abs(z)
    if L < 0:
        raise ValueError("staple 臂长 L 必须非负")

    # Zhang et al. (2022) Eq. (12):
    #   eta1 = -s L zhat,
    #   eta2 = s b bhat - L zhat,
    #   eta3 = b bhat + [-L + s(L+z)] zhat.
    # 因而 W 从 x 连到 x + b*bhat + z*zhat，按顺序走三段
    # -L zhat -> b bhat -> (L+z) zhat。
    nc = U.shape[-1]
    W = cp.broadcast_to(cp.eye(nc, dtype=U.dtype), U.shape[:4] + (nc, nc))
    displacement = [0, 0, 0]
    for direction, signed_length in (
            (z_dir, -L), (b_dir, b_perp), (z_dir, L + z)):
        W = _path_product(U, W, direction, signed_length, displacement)

    return W


def staple_wilson_line_2d(
        U, z, b_x, b_y, z_dir=2, b_x_dir=0, b_y_dir=1, L=None,
        transverse_order=(0, 1)):
    """Staple with a two-component transverse staircase displacement.

    The path is fixed as ``-L*z_dir``, then the two transverse segments in
    ``transverse_order``, then ``(L+z)*z_dir``.  The contour choice is physical
    at finite lattice spacing, so the order is explicit and must be carried in
    metadata.

    参数
    ----
    U : 后端张量, shape (Nt,Nz,Ny,Nx,4,3,3)
    z, b_x, b_y : int（严格非 bool 整数；z 可为负）
    z_dir, b_x_dir, b_y_dir : 空间方向 0/1/2
        三个方向须两两不同（b_x_dir≠b_y_dir 且均不同于 z_dir；内部用
        ``_validate_spatial_directions`` 两次校验）。
    L : int | None
        臂长；None 取 ``abs(z)``；显式值须非负非布尔整数。
    transverse_order : (0,1) 或 (1,0)
        两个横向段 (b_x_dir,b_x) 与 (b_y_dir,b_y) 的先后顺序；显式携带
        有限格距路径的物理选择。

    返回
    ----
    W (Nt,Nz,Ny,Nx,3,3)：与 :func:`staple_wilson_line` 同结构但横向为
    二维阶梯（先走某横向段再走另一直角段）；终点位移为
    ``b_x·bx̂ + b_y·bŷ + z·ẑ``。

    异常
    ----
    ValueError: 方向非法/重复；z,b_x,b_y,L 含布尔或非整数；L<0；
        transverse_order 不是二排列；z/b 超出 Python int 预期。
    """
    cp = get_backend()
    z_dir, b_x_dir = _validate_spatial_directions(z_dir, b_x_dir)
    z_dir, b_y_dir = _validate_spatial_directions(z_dir, b_y_dir)
    if b_x_dir == b_y_dir:
        raise ValueError("二维横向方向必须互不相同")
    try:
        transverse_order = tuple(transverse_order)
    except TypeError as exc:
        raise ValueError("transverse_order 必须是两个横向轴的排列") from exc
    if transverse_order not in ((0, 1), (1, 0)):
        raise ValueError("transverse_order 必须是 (0,1) 或 (1,0)")
    for name, value in (("z", z), ("b_x", b_x), ("b_y", b_y)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)):
            raise ValueError(f"{name} 必须是非布尔整数")
    z, b_x, b_y = int(z), int(b_x), int(b_y)
    if L is None:
        L = abs(z)
    if isinstance(L, (bool, np.bool_)) or not isinstance(
            L, (int, np.integer)) or int(L) < 0:
        raise ValueError("staple 臂长 L 必须是非负非布尔整数")
    L = int(L)

    transverse = ((b_x_dir, b_x), (b_y_dir, b_y))
    transverse = tuple(transverse[index] for index in transverse_order)
    path = ((z_dir, -L),) + transverse + ((z_dir, L + z),)
    nc = U.shape[-1]
    W = cp.broadcast_to(cp.eye(nc, dtype=U.dtype), U.shape[:4] + (nc, nc))
    displacement = [0, 0, 0]
    for direction, signed_length in path:
        W = _path_product(U, W, direction, signed_length, displacement)
    return W


def _shift_spatial(field, displacement):
    """返回 ``field(x + displacement)``；方向序为 x,y,z。

    ``displacement`` 为长度 3 的整数位移表（对应 x,y,z）；逐轴对称 roll
    ``−offset``（轴映射 ``3 − direction`` 匹配张量轴 t,z,y,x）。Fortran
    式周期边界由 roll 自动实现；不复制未位移分量。
    """
    cp = get_backend()
    shifted = field
    for direction, offset in enumerate(displacement):
        if offset:
            shifted = cp.roll(shifted, -offset, axis=3 - direction)
    return shifted


def _path_product(U, W, direction, signed_length, displacement):
    """从当前位移沿一个有向空间段累乘链接，并原位更新位移。

    步进规则：
    - ``signed_length >= 0``：step=+1，每步取当前位移处链接
      ``U_direction(x+disp)``，右乘到 W，再 ``disp[direction] += 1``；
    - ``signed_length < 0``：step=−1，先 ``disp[direction] -= 1`` 再取
      ``U_direction(x+disp)`` 的**共轭转置**（逆向链接），右乘到 W。
    因此 W 追踪从起点到终点沿路径的有序 Wilson 线乘积；``displacement``
    被就地修改为终点位移。返回更新后的 W（新张量，不就地改旧 W）。
    """
    cp = get_backend()
    step = 1 if signed_length >= 0 else -1
    # 正向步先取当前位移链接再推进位移；负向步先退一位再取共轭转置链接，
    # 使每一步的链接起点都与当前端点严格对齐（周期边界由 roll 实现）。
    for _ in range(abs(signed_length)):
        if step > 0:
            link = _shift_spatial(U[..., direction, :, :], displacement)
            displacement[direction] += 1
        else:
            displacement[direction] -= 1
            link = _shift_spatial(U[..., direction, :, :], displacement)
            # 逆向链接取色矩阵共轭转置（最后两轴），保持路径乘积顺序不反。
            link = cp.swapaxes(link.conj(), -1, -2)
        # W ← W · link：沿路径从起点向终点依次右乘链接矩阵。
        W = cp.einsum("...ab,...bc->...ac", W, link)
    return W


# ═══════════════════════════════════════════════════════════════════
# 基础表示 TMD 矩阵元
# ═══════════════════════════════════════════════════════════════════

def M_mu_lambda_nu_rho(U, mu, lam, nu, rho, z, b_perp, z_dir=2, b_dir=0,
                       L=None, compute_dtype=None,
                       color_normalization='fundamental_trace'):
    """M^{μλ;νρ}(z, b⊥)（Eq.:M_fund_tmd）：逐格点色迹（未空间求和）。

    对 ``y=x+z n̂_z+b⊥``，返回
    ``Tr[F^{νρ}(x) W_⊏(x,y) F^{μλ}(y) W_⊏†(x,y)]``；调用方按需再对
    空间或时空求和。这个顺序显式保留两个端点，Wilson 线不能相邻抵消。

    参数
    ----
    U : 规范场 (Nt,Nz,Ny,Nx,4,3,3)（或可转 compute_dtype 的后端张量）
    mu, lam, nu, rho : int ∈ {0..3}
        场强 Lorentz 指标；F_mu=F^{μλ}(y)（位移终点），F_nu=F^{νρ}(x)
        （起点）。
    z, b_perp : int
        纵向/横向分离（格点单位，可为负但 z_dir/b_dir 须不同）。
    z_dir, b_dir : 空间方向（默认 z/x）。
    L : int | None，staple 臂长。
    compute_dtype : dtype | None
        None 时取 U.dtype；否则先转 U 到该 complex 类型（经
        ``_normalize_compute_dtype``）。输出同样转回 compute_dtype。
    color_normalization : {'fundamental_trace','adjoint'}
        迹归一约定（adjoint 乘 2.0）。

    返回
    ----
    后端的逐格点复数颜色迹数组，形状 ``(Nt,Nz,Ny,Nx)``（已乘归一因子），
    dtype=compute_dtype。异常：方向非法/相同、dtype 不支持、color_normalization
    非法由对应 helper 抛 ValueError。
    """
    cp = get_backend()
    z_dir, b_dir = _validate_spatial_directions(z_dir, b_dir)
    if compute_dtype is None:
        compute_dtype = U.dtype
    else:
        U = cp.asarray(U)
    compute_dtype = _normalize_compute_dtype(compute_dtype, U.dtype)
    U = cp.asarray(U, dtype=compute_dtype)

    F_mu = plaquette_clover(U, mu, lam)
    F_nu = plaquette_clover(U, nu, rho)

    W = staple_wilson_line(U, z, b_perp, z_dir, b_dir, L)

    result = _matrix_element_from_fields(
        F_mu, F_nu, W, z, b_perp, z_dir, b_dir,
        color_normalization=color_normalization)
    return cp.astype(result, compute_dtype)


def _color_normalization_factor(color_normalization):
    """基础迹约定与标准伴随分量约定之间的显式因子。

    ``fundamental_trace`` → 1.0；``adjoint`` → 2.0（Tr_fund 与伴随分量
    的 1/2 归一关系）。其它值抛 ``ValueError``。
    """
    factors = {'fundamental_trace': 1.0, 'adjoint': 2.0}
    try:
        return factors[color_normalization]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "color_normalization 必须是 'fundamental_trace' 或 'adjoint'") \
            from exc


def _matrix_element_from_fields(F_mu, F_nu, W, z, b_perp, z_dir, b_dir,
                                color_normalization='fundamental_trace'):
    """逐点投影 Clover 到 su(Nc)，再闭合双场强颜色迹。

    按 ``z,b_perp,z_dir,b_dir`` 组装 3D 终点位移
    ``endpoint[z_dir]+=z, endpoint[b_dir]+=b_perp``，再转调
    ``_matrix_element_from_fields_at_endpoint``；方向经
    ``_validate_spatial_directions`` 校验。
    """
    z_dir, b_dir = _validate_spatial_directions(z_dir, b_dir)
    endpoint = [0, 0, 0]
    endpoint[z_dir] += z
    endpoint[b_dir] += b_perp
    return _matrix_element_from_fields_at_endpoint(
        F_mu, F_nu, W, endpoint, color_normalization)


def _matrix_element_from_fields_at_endpoint(
        F_mu, F_nu, W, endpoint, color_normalization='fundamental_trace'):
    """Close a bilocal for an explicit three-dimensional lattice endpoint.

    参数：F_mu 为终点场强（将在 x+endpoint 处获取）；F_nu 为起点场强；
    W 为从 x 到 x+endpoint 的 staple Wilson 线；endpoint 为 (dx,dy,dz)
    整数位移。两个场强先投影到无迹部分；W† 取共轭转置。计算
    ``color_factor · Tr[F_nu · W · F_mu(x+endpoint) · W†]``。

    返回后端的逐点复数数组（形状同场强空间轴）；非法 endpoint 长度或
    颜色归一化抛 ValueError。
    """
    cp = get_backend()
    endpoint = tuple(int(value) for value in endpoint)
    if len(endpoint) != 3:
        raise ValueError("endpoint 必须含 x,y,z 三个整数位移")
    # 逐点去掉颜色迹，只保留 su(Nc) 生成元部分；端点场强需先平移再闭合。
    F_mu = _traceless_color_field(F_mu)
    F_nu = _traceless_color_field(F_nu)
    F_mu_shift = _shift_spatial(F_mu, endpoint)
    W_dagger = cp.swapaxes(W.conj(), -1, -2)

    # W 从 x 连到 x+z+b，故闭合颜色指标为
    # Tr[F_nu(x) W(x,x+z+b) F_mu(x+z+b) W†(x,x+z+b)]。
    # 先分别乘两部分矩阵，再用 "ab,ba" einsum 取颜色单圈；顺序不可换，
    # 否则会提前形成 (W†W) 将非相邻端点灾难性抵消。
    t1 = cp.einsum("...ab,...bc->...ac", F_nu, W)
    t2 = cp.einsum("...ab,...bc->...ac", F_mu_shift, W_dagger)
    fundamental_trace = cp.einsum("...ab,...ba->...", t1, t2)
    return (_color_normalization_factor(color_normalization)
            * fundamental_trace)


def _traceless_color_field(field):
    """逐格点投影 ``field`` 到 su(Nc) 的 traceless 色矩阵部分。

    ``field − (Tr field)/Nc · I``，其中 ``Nc=field.shape[-1]``（默认 3）。
    不改变矩阵 dtype/后端；不检查 field 是否厄米。
    """
    cp = get_backend()
    nc = field.shape[-1]
    trace = cp.einsum("...aa->...", field)
    identity = cp.eye(nc, dtype=field.dtype)
    return field - trace[..., None, None] * identity / nc


def _tmd_clover_fields(U, z_dir, b_dir):
    """返回纵向 ``z_dir`` 对应的两个 transverse 场与平面场。

    令 ``i=(z_dir+1)%3``、``j=(z_dir+2)%3``（横平面两方向），返回
    ``(F_{t,i}, F_{t,j}, F_{i,j})`` 三个 Clover 场强（时间方向固定为
    3=t）。这三个场强正是可乘性组合 M^{ti;ti}+M^{tj;tj}−2M^{ij;ij}
    所需；``b_dir`` 只参与方向合法性校验，不影响场强选取。
    """
    z_dir, _ = _validate_spatial_directions(z_dir, b_dir)
    # Use the same cyclic convention as the reference: i=(z_dir+1)%3,
    # j=(z_dir+2)%3.  The combined unpolarized operator is symmetric under
    # i<->j, but the raw ti/tj fields are not.
    i, j = (z_dir + 1) % 3, (z_dir + 2) % 3
    return (
        plaquette_clover(U, 3, i),
        plaquette_clover(U, 3, j),
        plaquette_clover(U, i, j),
    )


def _tmd_field_dictionary(U):
    """Return all canonical Clover fields needed for finite-b dual tensors.

    生成 ``{(mu,nu): plaquette_clover(U, mu, nu)}``，覆盖全部 6 个
    ``mu<nu`` 洛伦兹平面（0..3）。键始终按升序存储，供
    ``_ordered_tmd_field`` 取带符号场强与全通道对偶构造复用。
    """
    return {
        (mu, nu): plaquette_clover(U, mu, nu)
        for mu in range(4)
        for nu in range(mu + 1, 4)
    }


def _ordered_tmd_field(fields, mu, nu):
    """按请求顺序返回反对称场强：``(mu,nu)`` 升序直接取，降序取负。

    ``fields`` 为 ``_tmd_field_dictionary`` 风格的升序键字典；保证
    ``F^{mu,nu} = −F^{nu,mu}`` 约定在组装分量时一致。
    """
    field = fields[(mu, nu) if mu < nu else (nu, mu)]
    return field if mu < nu else -field


def _tmd_channel_components(fields, first_fields, W, endpoint,
                            z_dir, channel,
                            color_normalization='fundamental_trace'):
    """Build the six schema-v2 components for one channel and orientation.

    对 pairs ``((3,i),(3,j),(i,j))`` 计算三个基础矩阵元
    ``ti, tj, ij``（起点用 ``first_fields``，终点用 ``fields``；helicity
    通道起点传入对偶场强字典）。定义
    ``mtiti = ti + tj``、``mijij = 2·ij``，
    ``combined = mtiti − mijij``（unpolarized）或 ``mtiti + mijij``
    （helicity）。返回六元组
    ``(combined, mtiti, mijij, ti, tj, ij)``，对应 schema-v2 component
    轴顺序 0..5（数组形状均为空间四轴 ``(Nt,Nz,Ny,Nx)``）。
    """
    i, j = (z_dir + 1) % 3, (z_dir + 2) % 3
    # 三个基础洛伦兹 pair：两个含时间方向 tx/ty（等价 ti/tj），一个横向 xy=tij。
    pairs = ((3, i), (3, j), (i, j))
    primitives = [
        _matrix_element_from_fields_at_endpoint(
            _ordered_tmd_field(fields, *pair),
            _ordered_tmd_field(first_fields, *pair),
            W, endpoint, color_normalization,
        )
        for pair in pairs
    ]
    ti, tj, ij = primitives
    # 可乘性组合：mtiti=Mtiti+Mtjtj 与 mijij=2Mijij。
    # unpolarized 取差（T_U−S_U），helicity 取和（T_H+S_H）——两者由通道固定。
    mtiti = ti + tj
    mijij = 2.0 * ij
    combined = mtiti - mijij if channel == 'unpolarized' else mtiti + mijij
    return combined, mtiti, mijij, ti, tj, ij


def full_channel_tmd_ope_time(
        U, z_list, b_list, z_dir=2, b_dir=0, L=None,
        color_normalization='fundamental_trace'):
    """Finite-b full-channel TMD OPE, summed in space per time slice.

    Returns a complex array with axes
    ``(channel,orientation,component,z,b,Nt)`` and dimensions
    ``(2,4,6,nz,nb,Nt)``.  Raw plus/minus z orientations are retained;
    even/odd combinations are direct sums/differences without a factor 1/2.
    Helicity uses ``F W dual(F)`` with the dual on the origin endpoint.
    The final helicity phase projection is intentionally not applied here.
    The finite-b helicity branch is a controlled extension of the validated
    straight-OPE convention; no independent finite-b helicity oracle exists.

    参数
    ----
    U : 后端张量, shape (Nt,Nz,Ny,Nx,4,3,3); 必须 7 维、方向轴 4、
        颜色最后两轴相同（函数检查）。
    z_list, b_list : 整数序列
        z 非负、不重复；b 可负但不得重复；均拒绝 bool。
    z_dir, b_dir : 空间方向（默认 2,0）。
    L : int | None
        staple 臂长；None 时取 ``max(|z_list|, default=0)``；显式须非负
        非布尔整数。
    color_normalization : 颜色归一。

    返回
    ----
    ndarray ``(2,4,6,nz,nb,Nt)``，dtype 为 U 的 CPU 端 dtype
    （``_to_cpu(U).dtype``）；空 z/b 列表返回对应零数组（形状含 0）。
    orientation 0=+z,1=−z,2=sum,3=diff；component 0..5 定义见模块文档。
    helicity 使用双场强（起点字典 dual_fields），最终相位投影未施加。

    异常
    ----
    ValueError: U 形状不符；方向非法；z/b 列表含布尔/非整数/重复，
        z 含负；L 非法。注意 z_list 含 0 时 +/-z 两方向相同（代码不会
        去重方向，只要求列表本身无重复）。

    Notes
    ----
    - 每一步依次算 +z 与 −z 的 6 分量，再按 orientation 组装并沿空间轴
      (1,2,3) 求和、保留时间轴；故输出不保留格点空间分辨，只留时间片值。
    - ``dual_fields`` 由 canonical 对偶场强构造，符号随 pair 顺序；对
      canonical 键直接覆写原 field 字典副本，不修改传入 U/fields。
    - 该函数不做最终相位投影或实部检查（结果为复数，保留 helicity 需要
      的相位）；后续 ``match_one`` 等负责投影/组合。
    """
    cp = get_backend()
    z_dir, b_dir = _validate_spatial_directions(z_dir, b_dir)
    z_values = tuple(z_list)
    b_values = tuple(b_list)
    for name, values, nonnegative in (
            ('z_list', z_values, True), ('b_list', b_values, False)):
        if any(isinstance(value, (bool, np.bool_))
               or not isinstance(value, (int, np.integer))
               for value in values):
            raise ValueError(f"{name} 必须是非布尔整数序列")
        if len(set(int(value) for value in values)) != len(values):
            raise ValueError(f"{name} 不得重复")
        if nonnegative and any(int(value) < 0 for value in values):
            raise ValueError(f"{name} 必须为非负整数")
    z_values = tuple(int(value) for value in z_values)
    b_values = tuple(int(value) for value in b_values)
    if L is None:
        L = max((abs(value) for value in z_values), default=0)
    if isinstance(L, (bool, np.bool_)) or not isinstance(
            L, (int, np.integer)):
        raise ValueError("L 必须是非布尔整数")
    if int(L) < 0:
        raise ValueError("L 必须为非负整数")
    L = int(L)
    if U.ndim != 7 or U.shape[4] != 4 or U.shape[5] != U.shape[6]:
        raise ValueError("U 必须具有 (Nt,Nz,Ny,Nx,4,Nc,Nc) 七轴 shape")

    nt = int(U.shape[0])
    output_dtype = np.dtype(_to_cpu(U).dtype)
    output = np.zeros(
        (2, 4, 6, len(z_values), len(b_values), nt),
        dtype=output_dtype,
    )
    if not z_values or not b_values:
        return output

    fields = _tmd_field_dictionary(U)
    i, j = (z_dir + 1) % 3, (z_dir + 2) % 3
    dual_fields = dict(fields)
    for pair in ((3, i), (3, j), (i, j)):
        canonical = (min(pair), max(pair))
        dual = compute_dual_field_strength(fields, *pair)
        dual_fields[canonical] = dual if pair == canonical else -dual

    channels = (
        ('unpolarized', fields),
        ('helicity', dual_fields),
    )
    for channel_index, (channel, second_fields) in enumerate(channels):
        for z_index, z in enumerate(z_values):
            for b_index, b_perp in enumerate(b_values):
                components = []
                for signed_z in (z, -z):
                    W = staple_wilson_line(
                        U, signed_z, b_perp, z_dir, b_dir, L)
                    endpoint = [0, 0, 0]
                    endpoint[z_dir] += signed_z
                    endpoint[b_dir] += b_perp
                    components.append(_tmd_channel_components(
                        fields, second_fields, W, endpoint,
                        z_dir, channel, color_normalization,
                    ))
                plus, minus = components
                for component_index in range(6):
                    plus_value = plus[component_index]
                    minus_value = minus[component_index]
                    # orientation 轴: 0=+z, 1=−z, 2=和, 3=差；不加 1/2 因子，
                    # 最终 even/odd 投影由下游按约定组合。空间四轴中的
                    # (Nz,Ny,Nx) 对应 axis=(1,2,3)，保留时间轴为最后一维。
                    for orientation_index, value in enumerate((
                            plus_value,
                            minus_value,
                            plus_value + minus_value,
                            plus_value - minus_value)):
                        summed = np.sum(
                            _to_cpu(value), axis=(1, 2, 3))
                        output[
                            channel_index, orientation_index,
                            component_index, z_index, b_index, :,
                        ] = np.asarray(summed, dtype=output_dtype)
    return output


def full_channel_tmd_ope_time_2d(
        U, z_list, b_x_list, b_y_list, z_dir=2,
        b_x_dir=0, b_y_dir=1, L=None, transverse_order=(0, 1),
        color_normalization='fundamental_trace'):
    """Two-component transverse full-channel TMD OPE.

    Returns ``(channel,orientation,component,z,b_x,b_y,Nt)``.  The transverse
    staircase order is explicit and is part of the finite-lattice operator
    definition.  No continuum path-independence assumption is made.

    参数
    ----
    U : 后端规范场 7 维 ``(Nt,Nz,Ny,Nx,4,3,3)``。
    z_list, b_x_list, b_y_list : 非重复整数序列（z 非负，b 任意）。
    z_dir, b_x_dir, b_y_dir : 空间方向 0/1/2，横向两方向与纵向互异。
    L : 非负整数或 None（None→max|z|）。
    transverse_order : (0,1) 或 (1,0)，决定双横向段路径顺序。
    color_normalization : 同其它入口。

    返回
    ----
    ndarray ``(2,4,6,nz,nbx,nby,Nt)``（dtype 同 ``full_channel_tmd_ope_time``），
    轴语义与通道/方向/分量定义同前；横向两轴来自独立的 b_x、b_y 列表。
    helicity 同样使用对偶场强；最终相位投影未施加。

    异常
    ----
    ValueError: U 形状错；方向非法或 b_x_dir==b_y_dir；transverse_order 非
        二排列；z/b 列表非法/重复/z 负；L 非法。
    """
    cp = get_backend()
    z_dir, b_x_dir = _validate_spatial_directions(z_dir, b_x_dir)
    z_dir, b_y_dir = _validate_spatial_directions(z_dir, b_y_dir)
    if b_x_dir == b_y_dir:
        raise ValueError("二维横向方向必须互不相同")
    try:
        transverse_order = tuple(transverse_order)
    except TypeError as exc:
        raise ValueError("transverse_order 必须是两个横向轴的排列") from exc
    if transverse_order not in ((0, 1), (1, 0)):
        raise ValueError("transverse_order 必须是 (0,1) 或 (1,0)")

    z_values = tuple(z_list)
    bx_values = tuple(b_x_list)
    by_values = tuple(b_y_list)
    for name, values, nonnegative in (
            ('z_list', z_values, True),
            ('b_x_list', bx_values, False),
            ('b_y_list', by_values, False)):
        if any(isinstance(value, (bool, np.bool_))
               or not isinstance(value, (int, np.integer))
               for value in values):
            raise ValueError(f"{name} 必须是非布尔整数序列")
        if len(set(int(value) for value in values)) != len(values):
            raise ValueError(f"{name} 不得重复")
        if nonnegative and any(int(value) < 0 for value in values):
            raise ValueError(f"{name} 必须为非负整数")
    z_values = tuple(int(value) for value in z_values)
    bx_values = tuple(int(value) for value in bx_values)
    by_values = tuple(int(value) for value in by_values)
    if L is None:
        L = max((abs(value) for value in z_values), default=0)
    if isinstance(L, (bool, np.bool_)) or not isinstance(
            L, (int, np.integer)) or int(L) < 0:
        raise ValueError("L 必须是非负非布尔整数")
    L = int(L)
    if U.ndim != 7 or U.shape[4] != 4 or U.shape[5] != U.shape[6]:
        raise ValueError("U 必须具有 (Nt,Nz,Ny,Nx,4,Nc,Nc) 七轴 shape")

    output_dtype = np.dtype(_to_cpu(U).dtype)
    output = np.zeros(
        (2, 4, 6, len(z_values), len(bx_values), len(by_values),
         int(U.shape[0])),
        dtype=output_dtype,
    )
    if not z_values or not bx_values or not by_values:
        return output
    fields = _tmd_field_dictionary(U)
    i, j = (z_dir + 1) % 3, (z_dir + 2) % 3
    dual_fields = dict(fields)
    for pair in ((3, i), (3, j), (i, j)):
        canonical = (min(pair), max(pair))
        dual = compute_dual_field_strength(fields, *pair)
        dual_fields[canonical] = dual if pair == canonical else -dual
    channels = (('unpolarized', fields), ('helicity', dual_fields))
    for channel_index, (channel, second_fields) in enumerate(channels):
        for z_index, z in enumerate(z_values):
            for bx_index, b_x in enumerate(bx_values):
                for by_index, b_y in enumerate(by_values):
                    components = []
                    for signed_z in (z, -z):
                        W = staple_wilson_line_2d(
                            U, signed_z, b_x, b_y, z_dir=z_dir,
                            b_x_dir=b_x_dir, b_y_dir=b_y_dir, L=L,
                            transverse_order=transverse_order)
                        endpoint = [0, 0, 0]
                        endpoint[z_dir] += signed_z
                        endpoint[b_x_dir] += b_x
                        endpoint[b_y_dir] += b_y
                        components.append(_tmd_channel_components(
                            fields, second_fields, W, endpoint,
                            z_dir, channel, color_normalization,
                        ))
                    plus, minus = components
                    for component_index in range(6):
                        plus_value = plus[component_index]
                        minus_value = minus[component_index]
                        for orientation_index, value in enumerate((
                                plus_value, minus_value,
                                plus_value + minus_value,
                                plus_value - minus_value)):
                            summed = np.sum(
                                _to_cpu(value), axis=(1, 2, 3))
                            output[
                                channel_index, orientation_index,
                                component_index, z_index, bx_index,
                                by_index, :,
                            ] = np.asarray(summed, dtype=output_dtype)
    return output


def _gluon_tmd_operator_from_fields(
        fields, W, z, b_perp, z_dir, b_dir,
        color_normalization='fundamental_trace'):
    """复用 transverse Clover 场与单条 staple 计算非极化 TMD 组合。

    ``fields = (F_ti, F_tj, F_ij)`` 来自 ``_tmd_clover_fields``；分别以同一
    路径参数计算 M_titi、M_tjtj、M_ijij，返回
    ``M_titi + M_tjtj − 2·M_ijij``（逐格点四空间轴张量）。
    """
    F_ti, F_tj, F_ij = fields
    M_titi = _matrix_element_from_fields(
        F_ti, F_ti, W, z, b_perp, z_dir, b_dir, color_normalization)
    M_tjtj = _matrix_element_from_fields(
        F_tj, F_tj, W, z, b_perp, z_dir, b_dir, color_normalization)
    M_ijij = _matrix_element_from_fields(
        F_ij, F_ij, W, z, b_perp, z_dir, b_dir, color_normalization)
    return M_titi + M_tjtj - 2.0 * M_ijij


def gluon_tmd_operator(U, z, b_perp, z_dir=2, b_dir=0, L=None,
                       color_normalization='fundamental_trace'):
    """可乘性组合 O = M^{ti;ti} + M^{tj;tj} − 2M^{ij;ij}。

    ``i,j`` 动态取 ``z_dir`` 之外的两个空间方向；``z_dir=2`` 时即历史
    ``tx/ty/xy`` 组合（Eq.:O_mult_tmd）。

    Returns:
        逐格点 O 值，形状 (Nt,Nz,Ny,Nx)（复数后端张量，逐点颜色迹）。
        注意此函数**不做**空间求和、也不做 ``_checked_real_part`` 实部
        检查；批量入口才做。

    Raises:
        ValueError: 方向非法/相同（由 ``_validate_spatial_directions``）。

    Notes:
        场强由 ``_tmd_clover_fields`` 取当前 ``z_dir`` 对应横向两方向与
        平面场；``b_perp`` 只进入 staple 终点与闭合迹位置；方向约定
        i=(z_dir+1)%3、j=(z_dir+2)%3 与参考实现一致。
    """
    # Lorentz 方向沿用组态链接顺序 0=x, 1=y, 2=z, 3=t。
    z_dir, b_dir = _validate_spatial_directions(z_dir, b_dir)
    fields = _tmd_clover_fields(U, z_dir, b_dir)
    W = staple_wilson_line(U, z, b_perp, z_dir, b_dir, L)
    return _gluon_tmd_operator_from_fields(
        fields, W, z, b_perp, z_dir, b_dir, color_normalization)


def tmd_matrix_elements(U, z_list, b_list, z_dir=2, b_dir=0, L=None,
                        spatial_sum=True,
                        color_normalization='fundamental_trace'):
    """批量计算 O(z, b⊥) 的实数数组。

    ``spatial_sum=True`` 返回 ``(nz,nb)``，每个元素是逐时间片空间和的均值。
    ``spatial_sum=False`` 返回 ``(nz,nb,Nt,Nz,Ny,Nx)``，保留逐格点值。

    胶子 TMD transverse 组合 O = M^{ti;ti} + M^{tj;tj} − 2M^{ij;ij} 为实数值
    （每项 M 的虚部在色迹 + 空间求和后归零）。同一批次必须共享固定
    staple 臂长；``L=None`` 时统一取 ``max(abs(z_list))``。

    Args:
        U: 规范场 (Nt,Nz,Ny,Nx,4,3,3)。
        z_list, b_list: 纵向/横向位移（格点单位）；可为空列表（返回零数组）。
        z_dir, b_dir: 空间方向（默认 z/x，须不同）。
        L: 共享 staple 臂长（None→max(|z_list|)）。
        spatial_sum: True（默认）输出 (nz,nb)（空间与时间求和后取时间均值）；
            False 输出 (nz,nb,Nt,Nz,Ny,Nx) 逐格点 float64 数组。
        color_normalization: 'fundamental_trace' 或 'adjoint'。

    Returns:
        ndarray：``spatial_sum=True`` 时 (nz,nb) float64；否则
        (nz,nb,Nt,Nz,Ny,Nx) float64（逐格点 checked real part）。

    Raises:
        ValueError: 方向非法/相同；某 (z,b) 的局部 O 含非有限或有实质
            虚部（``_checked_real_part`` 在空间求和前拒绝）。

    Notes:
        - 每个 (z,b) 组合独立构造 staple；无空间/时间外推。
        - dtype 结果为 float64（即便输入 complex/complex64）；若 U 为
          torch/GPU 后端，本函数在求和前经 ``_to_cpu`` 转 NumPy，返回
          NumPy 数组而非原后端张量。
    """
    cp = get_backend()
    z_dir, b_dir = _validate_spatial_directions(z_dir, b_dir)
    if spatial_sum:
        out = np.zeros((len(z_list), len(b_list)), dtype=np.float64)
    else:
        out = np.zeros(
            (len(z_list), len(b_list), *U.shape[:4]),
            dtype=np.result_type(U.real.dtype, np.float64),
        )
    if len(z_list) == 0 or len(b_list) == 0:
        return out
    batch_L = max(abs(z) for z in z_list) if L is None else L
    fields = _tmd_clover_fields(U, z_dir, b_dir)
    for i, z in enumerate(z_list):
        for j, b in enumerate(b_list):
            W = staple_wilson_line(U, z, b, z_dir, b_dir, batch_L)
            O = _gluon_tmd_operator_from_fields(
                fields, W, z, b, z_dir, b_dir, color_normalization)
            # Validate the local operator before summing over space.  A
            # spatially alternating material imaginary part must not cancel
            # into an apparently real, summed observable.
            checked = _checked_real_part(
                _to_cpu(O), "tmd_matrix_elements local output")
            checked = np.asarray(checked, dtype=np.float64)
            if spatial_sum:
                out[i, j] = np.mean(
                    np.sum(checked, axis=(1, 2, 3)))
            else:
                out[i, j] = checked
    return out


def tmd_matrix_elements_time(
        U, z_list, b_list, z_dir=2, b_dir=0, L=None,
        color_normalization='fundamental_trace'):
    """批量计算 O(z, b⊥) 逐时间片（空间求和保留 t 轴）：返回 (nz, nb, Nt)。

    与 ``tmd_matrix_elements`` 的区别：不做时间片平均，保留每个 t 的
    空间求和值——供 disconnected 3pt 因子化 C3 = C2(dt)·OPE(dtau, z, b)
    使用（OPE(dtau, z, b) 需要逐时间片的算符矩阵元）。

    Returns:
        out: (nz, nb, Nt) 实数数组（每项为 Σ_{x,y,z} O(z,b⊥)(t)）。

    Raises:
        ValueError: 方向非法/相同；局部 O 含非有限或实质虚部
            （逐点在求和前经 ``_checked_real_part`` 门控）。
        （空 z/b 列表不做循环，直接返回形状含零的全零数组。）

    Notes:
        与 :func:`tmd_matrix_elements` 共用共享臂长约定与局部组合；
        区别是不做时间平均，保留 Nt 轴供 disconnected 3pt 因子化
        C3=C2(dt)·OPE(dτ,z,b) 使用。输入 U 不修改。
    """
    cp = get_backend()
    z_dir, b_dir = _validate_spatial_directions(z_dir, b_dir)
    Nt = U.shape[0]
    out = np.zeros((len(z_list), len(b_list), Nt), dtype=np.float64)
    if len(z_list) == 0 or len(b_list) == 0:
        return out
    batch_L = max(abs(z) for z in z_list) if L is None else L
    fields = _tmd_clover_fields(U, z_dir, b_dir)
    for i, z in enumerate(z_list):
        for j, b in enumerate(b_list):
            W = staple_wilson_line(U, z, b, z_dir, b_dir, batch_L)
            O = _gluon_tmd_operator_from_fields(
                fields, W, z, b, z_dir, b_dir, color_normalization)
            checked = _checked_real_part(
                _to_cpu(O), "tmd_matrix_elements_time local output")
            checked = np.asarray(checked, dtype=np.float64)
            out[i, j] = np.sum(checked, axis=(1, 2, 3))
    return out


# ═══════════════════════════════════════════════════════════════════
# 梯度流重整化流程
# ═══════════════════════════════════════════════════════════════════

def gradient_flow_renormalized_tmd(U, tau, z_list, b_list, z_dir=2, b_dir=0,
                                   L=None, eps=0.01,
                                   color_normalization='fundamental_trace'):
    """梯度流重整化的 TMD 矩阵元（Monahan–Orginos 2017 方案）。

    Args:
        U: 初始规范场。
        tau: 无量纲流时间 ``t/a²``；NieMiera 方案的 ``t=3a²`` 传 3。
        z_list/b_list: 纵向/横向位移列表。
    Returns:
        O(z, b⊥) 矩阵（形状 (nz, nb)）。

    Notes:
        先调用 ``wilson_flow(U, tau, eps=eps)`` 得到流场 V（接口 tau 为
        无量纲 t/a²；物理 t=3a² 传 3），再把 V、z/b 列表、方向与臂长透传
        给 ``tmd_matrix_elements``（默认空间+时间平均）。因此本函数不返回
        Nt 轴、不含时间片分解；需要流化单时间片请自行先 flow 再调
        ``tmd_matrix_elements_time``。
        异常：flow 参数非法（tau/eps）、方向非法、点算符非有限/非实
        同下游函数。
    """
    z_dir, b_dir = _validate_spatial_directions(z_dir, b_dir)
    V = wilson_flow(U, tau, eps=eps)
    return tmd_matrix_elements(
        V, z_list, b_list, z_dir, b_dir, L,
        color_normalization=color_normalization)


def self_renormalized_ratio(O_z, O_z0, z_s=2):
    """自重整化比值：R(z, b⊥) = O(z, b⊥) / O(z_s, b⊥)（Z_R 方案）。

    Args:
        O_z: O(z, b⊥) 数组 (nz, nb)。
        O_z0: O(0 或 z_s, b⊥) 数组（同一 b⊥ 网格）。
        z_s: 参考点 z 索引（默认 2，即短距参考）。
    Returns:
        比值数组（与 O_z 同形）。

    Notes:
        - 使用 ``O_z0[z_s][None, :]`` 沿 z 广播；若 ``O_z0`` 形状与
          ``O_z`` 不同，可能触发广播或报错；调用方应传 (nz_ref,nb) 矩阵。
        - 这是自重整化 Z_R 方案的比值形式（非逐点除以自身 z=0），参考点
          的选择 ``z_s`` 直接影响短距归一；分母为 0 时 NumPy 产生 inf/nan
          不抛错，调用方需自检。
    """
    return O_z / O_z0[z_s][None, :]


# ═══════════════════════════════════════════════════════════════════
# 不变振幅与 CS 核
# ═══════════════════════════════════════════════════════════════════

def invariant_amplitude(M_pp, x_grid, b_perp, nu_grid=None):
    """从不变振幅 M_pp(ν, b⊥) 傅里叶变换到胶子 TMD-PDF x·g(x, b⊥)（Eq.:Mpp_PDF_tmd）。

    −M_pp(ν, b⊥) = ½ ∫₋₁¹ dx e^{−ixν} x·g(x, b⊥)
    → x·g(x, b⊥) = −(2/π)·∫₀^∞ dν cos(xν)·Re[M_pp(ν,b⊥)]

    ``nu_grid`` 是实际 Ioffe-time 节点，必须与 ``M_pp`` 的 ν 轴一一对应。
    函数不猜测“单位动量”或周期长度，省略时直接失败。

    Args:
        M_pp: 不变振幅（随 Ioffe 时间 ν 变化的数组，或 (nν, nb) 矩阵）。
        x_grid: x 网格（(0,1)）。
        b_perp: b⊥ 网格（用于维度标记，不参与计算）。
        nu_grid: 必填一维、严格递增的 Ioffe-time 节点。
    Returns:
        xg(x, b⊥) 数组（形状 (len(x_grid), nb) 或 (len(x_grid),)）。

    Raises:
        ValueError: M_pp 非一维/二维或 ν<2、含非有限；x_grid 非一维/空/
            非有限；nu_grid 为 None/长度不等/非有限/非严格递增/非从 0
            开始或含负。

    Notes:
        - 积分公式：``xg = −(2/π) ∫_0^{ν_max} dν cos(xν) Re M_pp(ν)``，
          使用自写梯形积分（优先 ``np.trapezoid``，NumPy<2 回退
          ``np.trapz``）；核中 ``M_pp.real`` 只取实部。
        - ``b_perp`` 仅为接口标记，不参与计算也不校验。
        - 对 ν=0 首点和截断上界采用标准梯形端点半权；无穷积分域未包含，
          截断误差由调用方评估。
        - 该函数只完成 Fourier 变换，不做归一化因子（如 p₀²）除法，也不
          处理 M_pp 的 ν 轴插值。
    """
    matrix = np.asarray(M_pp)
    if matrix.ndim not in (1, 2):
        raise ValueError("M_pp 必须是一维 ν 数组或 (nν,nb) 二维数组")
    n_nu = matrix.shape[0]
    if n_nu < 2:
        raise ValueError("invariant_amplitude 至少需要两个 Ioffe-time 节点")
    if not np.isfinite(matrix).all():
        raise ValueError("M_pp 必须全部有限")

    x_values = np.asarray(x_grid, dtype=float)
    if x_values.ndim != 1 or x_values.size == 0:
        raise ValueError("x_grid 必须是非空一维数组")
    if not np.isfinite(x_values).all():
        raise ValueError("x_grid 必须全部有限")

    if nu_grid is None:
        raise ValueError("nu_grid 必须显式提供，不能猜测 Ioffe-time 网格")
    nu_values = np.asarray(nu_grid, dtype=float)
    if nu_values.ndim != 1 or nu_values.size != n_nu:
        raise ValueError(
            "nu_grid 必须是一维且与 M_pp 的 ν 轴等长")
    if not np.isfinite(nu_values).all() or np.any(np.diff(nu_values) <= 0):
        raise ValueError("nu_grid 必须有限且严格递增")
    if nu_values[0] != 0.0 or np.any(nu_values < 0.0):
        raise ValueError("invariant_amplitude 的 nu_grid 必须是非负半轴且从 0 开始")

    cosine = np.cos(np.outer(x_values, nu_values))
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = np.trapz
    if matrix.ndim == 1:
        integral = trapezoid(
            cosine * matrix.real[None, :], nu_values, axis=1)
        return -(2.0 / np.pi) * integral

    integrand = cosine[:, :, None] * matrix.real[None, :, :]
    return -(2.0 / np.pi) * trapezoid(
        integrand, nu_values, axis=1)


def collins_soper_kernel(R_b, b_list, z_list, pz_gev):
    """从准 TMD 矩阵元比值提取 Collins–Soper 核（LPC 2020 方案框架）。

    CS 核 γ_ζ(b⊥) 通过不同 P_z 下矩阵元比值的幂律行为提取：
        R(b⊥) = O(Pz₁, b⊥)/O(Pz₂, b⊥) ~ (Pz₁/Pz₂)^{γ_ζ(b⊥)·...}

    这里提供比值—斜率最小二乘框架：
        γ_ζ(b) = d ln R(b) / d ln(Pz)   （逐 b⊥）

    Args:
        R_b: 比值数组（(n_pz, nb)，不同 Pz 下的比值）。
        b_list: b⊥ 网格（fm）。
        z_list: 纵向位移（用于标记，不参与计算）。
        pz_gev: Pz 数组（GeV）。
    Returns:
        (γ_ζ(b), 逐 b 误差) —— 用 ln(Pz) 对 ln R 线性回归。

    Raises:
        ValueError / LinAlgError: 输入数组形状不符或 ln 参数非正/含 0 时
            由 NumPy 抛；本函数未做显式有限性/正性校验（R_b、pz_gev 应由
            调用方保证 >0），pz_gev 全相同会导致设计矩阵秩亏使 lstsq 给出
            最小范数结果而不报错。

    Notes:
        - 对每个 b 列构造 ``A=[ln Pz, 1]`` 解 ``lstsq(A, ln R[:,b])``，
          斜率即 γ；误差用 ``sqrt(Σ residual² / max(n_pz−2, 1))``。
        - ``b_list``/``z_list`` 只作接口标记不参与计算；返回数组长度
          假定为 ``R_b.shape[1]``（若 R_b 一维会索引报错）。
    """
    pz_gev = np.asarray(pz_gev, dtype=float)
    R_b = np.asarray(R_b, dtype=float)
    ln_pz = np.log(pz_gev)
    ln_R = np.log(R_b)  # (n_pz, nb)

    nb = R_b.shape[1]
    gamma = np.zeros(nb)
    gamma_err = np.zeros(nb)
    for j in range(nb):
        A = np.vstack([ln_pz, np.ones_like(ln_pz)]).T
        coef, res, *_ = np.linalg.lstsq(A, ln_R[:, j], rcond=None)
        gamma[j] = coef[0]
        gamma_err[j] = np.sqrt(np.sum(res ** 2) / max(len(ln_pz) - 2, 1))
    return gamma, gamma_err


# ═══════════════════════════════════════════════════════════════════
# staple 长度扫描与 L→∞ 平台外推
# ═══════════════════════════════════════════════════════════════════

def _staple_plateau_failure(reason, n_L, n_sample, L_values=None,
                            window=None):
    """构造可解释的 staple 平台拟合失败结果。

    返回与成功 ``fit_staple_plateau`` 结果键集兼容的字典：
    c0/c0_std/chi2/chi2_nocov/plateau/plateau_std 等为 NaN；
    c0_samples/plateau_samples 为长度 ``max(n_sample,0)`` 的 NaN 数组；
    n_data=max(n_L,0), n_sample=..., fit_status='statistically_unidentifiable',
    fit_reason=str(reason), sample_rank=0, effective_rank=0,
    L_window（数组）, L_window_bounds（None 或 tuple）, n_L_window。
    用于避免 NaN/空窗口时抛异常，让调用方看到可解释失败状态。
    """
    L_values = np.asarray([] if L_values is None else L_values)
    return {
        'c0': np.nan,
        'c0_std': np.nan,
        'chi2': np.nan,
        'chi2_nocov': np.nan,
        'c0_samples': np.full(int(max(n_sample, 0)), np.nan, dtype=float),
        'n_data': int(max(n_L, 0)),
        'n_sample': int(max(n_sample, 0)),
        'fit_status': 'statistically_unidentifiable',
        'fit_reason': str(reason),
        'sample_rank': 0,
        'effective_rank': 0,
        'plateau': np.nan,
        'plateau_std': np.nan,
        'plateau_samples': np.full(int(max(n_sample, 0)), np.nan,
                                   dtype=float),
        'L_window': np.asarray(L_values, dtype=float),
        'L_window_bounds': None if window is None else tuple(window),
        'n_L_window': int(np.asarray(L_values).size),
    }


def _normalize_staple_scan(L_values, values=None, *, measure_fn=None,
                           measure_args=(), measure_kwargs=None,
                           axis=0, sort=True):
    """把 staple 扫描输入规整为 ``(L_values, values)``。

    支持两种来源（互斥）：``values`` 预计算数组（按 axis 把 L 轴移前）
    或 ``measure_fn`` 对每个 L 求值后 stack。校验 L 一维、非空、数值、
    非复、有限；values 首维与 L 等长；``sort=True`` 按 L 稳定排序并检查
    重复，否则要求 L 严格递增。返回 ``(L_arr, values_arr)``；所有失败
    包装为 ``ValueError``（附带具体原因）。
    """
    if measure_kwargs is None:
        measure_kwargs = {}

    L_arr = np.asarray(L_values)
    if L_arr.ndim != 1:
        raise ValueError("L_values 必须是一维数组")
    if L_arr.size == 0:
        raise ValueError("L_values 不能为空")
    if not np.issubdtype(L_arr.dtype, np.number):
        raise ValueError("L_values 必须是数值数组")
    if np.iscomplexobj(L_arr):
        raise ValueError("L_values 不能是复数数组")
    if not np.isfinite(L_arr).all():
        raise ValueError("L_values 必须全部有限")

    if measure_fn is not None and values is not None:
        raise ValueError("measure_fn 与 values 不能同时提供")

    if measure_fn is not None:
        try:
            stacked = [measure_fn(L, *measure_args, **measure_kwargs)
                       for L in L_arr]
        except Exception as exc:
            raise ValueError(
                f"measure_fn 在 staple 扫描中失败: {exc}") from exc
        try:
            values_arr = np.stack(stacked, axis=0)
        except ValueError as exc:
            raise ValueError(
                "measure_fn 在不同 L 上返回了不一致的形状") from exc
    else:
        if values is None:
            raise ValueError("values 与 measure_fn 至少需要提供一个")
        values_arr = np.asarray(values)
        if values_arr.ndim == 0:
            if L_arr.size != 1:
                raise ValueError(
                    "标量 values 只允许与单个 L_values 配对")
            values_arr = values_arr.reshape(1)
        else:
            if not isinstance(axis, (int, np.integer)):
                raise ValueError("axis 必须是整数")
            axis = int(axis)
            if axis < -values_arr.ndim or axis >= values_arr.ndim:
                raise ValueError("axis 超出 values 的维度范围")
            values_arr = np.moveaxis(values_arr, axis, 0)

    if values_arr.shape[0] != L_arr.size:
        raise ValueError(
            "values 的 staple 轴长度必须与 L_values 长度一致")

    if sort:
        order = np.argsort(L_arr, kind='stable')
        L_arr = L_arr[order]
        values_arr = values_arr[order]
        if np.any(np.diff(L_arr) == 0):
            raise ValueError("L_values 不能含有重复项")
    elif np.any(np.diff(L_arr) <= 0):
        raise ValueError("L_values 必须严格递增，或启用 sort=True")

    return L_arr, values_arr


def scan_staple_length(L_values, values=None, *, measure_fn=None,
                       measure_args=(), measure_kwargs=None,
                       axis=0, sort=True):
    """规范化或计算 staple 长度扫描数据。

    两种用法：
        1. 直接传入预计算 ``values``，其中 staple 轴由 ``axis`` 指定；
        2. 传入 ``measure_fn(L, *measure_args, **measure_kwargs)``，对每个
           L 自动计算并堆叠扫描结果。

    Args:
        L_values: 一维 staple 臂长列表。
        values: 预计算扫描值；若使用 ``measure_fn`` 则应为 ``None``。
        measure_fn: 可调用对象，逐个 L 评估并返回标量或数组。
        axis: ``values`` 中对应 L 轴的位置；会被移动到最前面。
        sort: 是否按 L 升序排序并同步重排 values。
    Returns:
        dict:
            - ``L_values``: 形状 ``(n_L,)``。
            - ``values``: 形状 ``(n_L, ...)``。
            - ``n_L``: 扫描点数。
            - ``value_shape``: 单个 L 上的值形状。
            - ``sorted``: 是否按 L 排序（bool）。

    Raises:
        ValueError: L 非一维/空/非数值/复/非有限；measure_fn 与 values
            同时提供；measure_fn 执行失败或各 L 返回形状不一致；values
            缺失；标量 values 配多个 L；axis 非法；staple 轴与 L 不等长；
            sort 后仍有重复 L 或未排序且非严格递增。

    Notes:
        - 走 measure_fn 时逐 L 调 ``measure_fn(L, *measure_args,
          **measure_kwargs)`` 并 ``np.stack(axis=0)``；异常统一包装为
          ValueError（保留原始错误文本）。
        - 走 values 时按 axis 把 L 轴移到 0；标量输入仅允许单个 L，转
          (1,) 后再 stack 维度前置。
        - sort=True 用 stable 排序；重复 L 在排序后报错。
    """
    L_arr, values_arr = _normalize_staple_scan(
        L_values, values, measure_fn=measure_fn,
        measure_args=measure_args, measure_kwargs=measure_kwargs,
        axis=axis, sort=sort)
    return {
        'L_values': L_arr,
        'values': values_arr,
        'n_L': int(L_arr.size),
        'value_shape': tuple(values_arr.shape[1:]),
        'sorted': bool(sort),
    }


def fit_staple_plateau(scan_or_values, L_values=None, *, window=None,
                       kind='boot', seed=0, axis=0, sort=True):
    """对 staple 长度扫描做常数平台拟合，取 ``L→∞`` 外推值。

    Args:
        scan_or_values: ``scan_staple_length`` 返回的字典，或原始扫描数组。
        L_values: 当 ``scan_or_values`` 为数组时提供的一维 L 列表。
        window: ``(L_min, L_max)`` 的闭区间；``None`` 时使用全扫描。
        kind: ``'boot'`` 或 ``'jack'``，传给 ``fit_constant_window``。
        seed: 传给 ``fit_constant_window`` 的随机种子。
        axis: 数组输入时对应 L 轴的位置。
        sort: 数组输入时是否按 L 升序排序。

    Returns:
        与 ``fit_constant_window`` 风格一致的字典，并额外包含：
            - ``plateau`` / ``plateau_std`` / ``plateau_samples`` 别名；
            - ``L_window``：参与拟合的 L 值；
            - ``L_window_bounds``：窗口端点；
            - ``n_L_window``：窗口内点数。

    Raises:
        ValueError: kind 非法；scan 字典缺键/额外传 L_values；数组输入
            缺 L_values；values 非一维/二维；L 与 values 首维不等长；
            L 含复数/非有限；window 非二元或边界非法/lo>hi；底层
            ``fit_constant_window`` 参数问题。

    Notes:
        - 失败关闭：窗口内点数 <2、样本数 <2、窗口值含非有限、或含实质
          虚部（max|Im|>1e-12）时返回 ``_staple_plateau_failure`` 的统一
          NaN 诊断字典（fit_status='statistically_unidentifiable'，附
          fit_reason/sample_rank=0/effective_rank=0 等），而不是抛错。
        - 一维 values 会扩成 ``(n_L,1)`` 单样本；此时样本数 <2 会触发失败。
        - 实质虚部判断仅对窗口内值做（窗口外大虚部不影响）；虚部 ≤1e-12
          时取 real 继续拟合。
        - 结果中 plateau/plateau_std/plateau_samples 是 c0/c0_std/
          c0_samples 的别名（同值）；window=None 时用全扫描并
          L_window_bounds=None。
    """
    if kind not in ('boot', 'jack'):
        raise ValueError("kind 必须是 'boot' 或 'jack'")

    if isinstance(scan_or_values, dict):
        if L_values is not None:
            raise ValueError("scan 字典输入时不应再额外提供 L_values")
        if 'L_values' not in scan_or_values or 'values' not in scan_or_values:
            raise ValueError("scan 字典必须包含 'L_values' 和 'values'")
        L_arr = np.asarray(scan_or_values['L_values'])
        values_arr = np.asarray(scan_or_values['values'])
    else:
        if L_values is None:
            raise ValueError("数组输入时必须提供 L_values")
        L_arr, values_arr = _normalize_staple_scan(
            L_values, scan_or_values, axis=axis, sort=sort)

    if values_arr.ndim == 1:
        values_arr = values_arr[:, None]
    if values_arr.ndim != 2:
        raise ValueError(
            "fit_staple_plateau 仅支持形状 (n_L, n_sample) 的扫描数组")
    if L_arr.ndim != 1 or L_arr.size != values_arr.shape[0]:
        raise ValueError("L_values 与 values 的 staple 轴长度不一致")
    if np.iscomplexobj(L_arr):
        raise ValueError("L_values 不能是复数数组")

    if not np.isfinite(L_arr).all():
        raise ValueError("L_values 必须全部有限")

    if window is None:
        mask = np.ones(L_arr.shape, dtype=bool)
        window_bounds = None
    else:
        if len(window) != 2:
            raise ValueError("window 必须是 (L_min, L_max) 二元组")
        lo, hi = window
        lo = -np.inf if lo is None else float(lo)
        hi = np.inf if hi is None else float(hi)
        if not np.isfinite(lo) and lo != -np.inf:
            raise ValueError("window 下界必须是有限数或 None")
        if not np.isfinite(hi) and hi != np.inf:
            raise ValueError("window 上界必须是有限数或 None")
        if lo > hi:
            raise ValueError("window 下界不能大于上界")
        mask = (L_arr >= lo) & (L_arr <= hi)
        window_bounds = (None if lo == -np.inf else lo,
                         None if hi == np.inf else hi)

    L_window = L_arr[mask]
    values_window = values_arr[mask]
    if np.iscomplexobj(values_window):
        imag_max = float(np.max(np.abs(np.imag(values_window))))
        if imag_max > 1e-12:
            return _staple_plateau_failure(
                f"staple scan window 包含复数值（最大虚部 {imag_max:.3g}）",
                L_window.size, values_window.shape[1], L_window, window_bounds)
        values_window = np.real(values_window)
    values_window = np.asarray(values_window, dtype=float)
    if L_window.size < 2:
        return _staple_plateau_failure(
            "staple plateau fit 至少需要 2 个 L 点",
            L_window.size, values_window.shape[1], L_window, window_bounds)
    if values_window.shape[1] < 2:
        return _staple_plateau_failure(
            "staple plateau fit 至少需要 2 个样本",
            L_window.size, values_window.shape[1], L_window, window_bounds)
    if not np.isfinite(values_window).all():
        return _staple_plateau_failure(
            "staple scan window 包含非有限值",
            L_window.size, values_window.shape[1], L_window, window_bounds)

    fit = fit_constant_window(values_window, kind=kind, seed=seed)
    fit['plateau'] = fit['c0']
    fit['plateau_std'] = fit['c0_std']
    fit['plateau_samples'] = fit['c0_samples']
    fit['L_window'] = L_window
    fit['L_window_bounds'] = window_bounds
    fit['n_L_window'] = int(L_window.size)
    return fit
