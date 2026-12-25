"""
梯度流（Gradient Flow）——Wilson flow 格点演化
================================================

本模块在 PyQCD 物理链中的定位
----------------------------
这是 ``pyqcd.renorm`` 的**规范场梯度流数值引擎**，位于裸格点规范场
（``(Nt,Nz,Ny,Nx,4,3,3)``）与流化观测量（Clover 场强、Wilson 线算符、
胶子 TMD OPE）之间。它被 ``_gradient_flow_quasi.match_one``（流→准转换）、
``_tmd.gradient_flow_renormalized_tmd`` 与 TMD 工作流/测试直接调用；不读取
文件，不依赖物理常数或参考数据。

物理背景与离散约定
------------------
实现 Luescher (2010, JHEP 1008:071) 的 Wilson flow：

    ∂_t B_μ = D_ν G_{νμ},    B_μ(0) = A_μ

格点形式：V̇(x,μ) = −g₀²{∂_{x,μ}S_W(V)}·V(x,μ) = Z(V)(x,μ)·V(x,μ)，
其中 {∂_{x,μ}S_W(V)} 用 6-staple 求和 Ω_μ(x) 构造（Wilson 作用量的流导数），
并投影到无迹反厄米部分以保持 SU(3)：

    Z(V)(x,μ) = P_{ah}[ Ω_μ(x)·V_μ†(x) ]，  P_{ah}[M] = (M−M†)/2 − Tr(M−M†)/(2N)·I

时间积分采用 Luescher 的三阶 Runge–Kutta 格式（Eq.(3.8)）：

    W₀ = V_t
    W₁ = exp( ε/4 · Z(W₀) ) · W₀
    W₂ = exp( 8ε/9·Z(W₁) − 17ε/36·Z(W₀) ) · W₁
    V_{t+ε} = exp( 3ε/4·Z(W₂) − 8ε/9·Z(W₁) + 17ε/36·Z(W₀) ) · W₂

约定：规范场轴序 ``(Nt,Nz,Ny,Nx,4,3,3)``；方向索引 ``0=x,1=y,2=z,3=t``，
物理方向映射为数组轴 ``a_dir = 3 − dir``（x↔轴3，t↔轴0）；链接矩阵在
最后两轴，满足 ``U_μ(x)`` 为幺正 SU(3)。``su3_exp`` 对生成元做 Taylor /
scaling-and-squaring 后再调用 ``proj_su3`` 按行列式归一，确保数值演化始终
留在 SU(3) 内。流作用量密度 ``flow_action_density`` 使用 Clover 场强
（``plaquette_clover``）并显式去除 Su(3) 迹；``wilson_action_density`` 用
Wilson plaquette 平均，两者离散定义不同，判下降性须用后者。

本模块为梯度流重整化（Monahan–Orginos 2017；NieMiera et al. 2025 采用
物理流时间 ``t=3a²``）提供数值引擎。数值接口参数为无量纲
``tau=t/a²``，故该方案传 ``tau=3``；输出流场供胶子算符（场强张量 +
Wilson 线）与核子胶子 TMD-PDF 矩阵元计算使用。

公开 API 一览
-------------
- ``proj_su3(A)``：把矩阵按行列式 ``det^{-1/3}`` 缩放到行列式为 1。
- ``su3_exp(A)``：SU(3) 指数（小范数 Taylor，大范数 scaling-and-squaring）。
- ``staple_6(U, *, precompute_rolls=False)``：6-staple 求和 Ω_μ(x)。
- ``flow_derivative(U)``：流方程右端生成元 Z(V)（无迹反厄米）。
- ``wilson_flow_step(U, eps)``：单步 RK3 演化。
- ``wilson_flow(U, tau, eps=0.01, n_steps=None, verbose=False)``：演化到 τ。
- ``wilson_action_density(U)``：逐点 Wilson plaquette 作用量密度（6 平面平均）。
- ``flow_action_density(U)``：Clover 场强的 ¼G² 能量密度。
- ``scale_setting_t0(U, target=0.3, ...)``：t²⟨E⟩=target 的尺度设定 t₀。

数据流 / 上下游依赖
-------------------
- 上游：当前后端 ``get_backend()``（numpy/cupy/torch 适配）、
  ``numpy``、以及 ``flow_action_density`` 内的
  ``pyqcd.operator._gluon_ope.plaquette_clover``。
- 下游：``_tmd`` 导入 ``wilson_flow``；``_gradient_flow_quasi`` 通过流化场
  构造端点转换；``pyqcd.pipeline``/测试用梯度流驱动 TMD 与观测量；``__init__``
  re-export 本模块全部 API。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> V = wilson_flow(U, tau=3.0, eps=0.01)     # t=3a² 的流场
>>> mu = flow_derivative(V)                   # 生成元 Z(V)，无迹反厄米
>>> E = flow_action_density(V)                # 逐格点 Clover ¼G²
>>> t0 = scale_setting_t0(U, target=0.3)      # 求 t²⟨E(t)⟩=0.3 的 t₀

注意事项 / 设计边界
-------------------
- ``staple_6`` 默认按需 roll 以减少内存；``precompute_rolls=True`` 是等价
  的显存换速度路径，两条路径数学结果一致（历史测试逐项验证）。
- ``su3_exp`` 在 ``max_norm<=0.1`` 时用 4 阶 Taylor 快路径（生产 eps≤0.05
  场景）；更大范数走 12 阶 scaling-and-squaring，每次 exp 后都做
  ``proj_su3``。输入 ``A`` 必须为无迹反厄米才能保持 Taylor 展开幺正。
- ``wilson_flow`` 对 tau/eps/n_steps 做严格有限性/正性校验；``tau=0`` 返回
  原对象；显式 ``n_steps`` 时若实际步长 ``tau/n_steps > eps`` 会抛
  ``ValueError``，不会悄悄放大步长。
- ``scale_setting_t0`` 会多次调用 ``wilson_flow``（每次从初始 U 演化）；
  若范围内未达到 target 会扩大搜索上界，三次扩围仍失败则抛 ``ValueError``。
- ``staple_6``/``flow_derivative`` 使用后端张量广播与 einsum，不强制转为
  NumPy；涉及 dtype 的 ``cp.eye`` 跟随输入 dtype。
"""
from __future__ import annotations

import numpy as np

from ..tools._backend import get_backend


# ═══════════════════════════════════════════════════════════════════
# SU(3) 辅助函数
# ═══════════════════════════════════════════════════════════════════

def proj_su3(A):
    """把矩阵投影到 SU(3)：保持行列式归一（用于 exp 后的重投影）。

    参数
    ----
    A : 后端着色/复数数组, shape (..., 3, 3)
        待投影的 3×3 矩阵（通常来自 Taylor 指数或数值演化）。

    返回
    ----
    同形状矩阵 ``det(A)^{-1/3} · A``：在行列式非零时把每点行列式归一到 1；
    不改变迹或反厄米性（整体标量乘不破坏）。

    异常
    ----
    LinAlgError / 后端等价异常
        若某点矩阵奇异（det=0），负分数幂会产生 NaN/错误，调用方应保证
        输入来自正确指数或幺正链接。

    Notes
    ----
    ``det`` 与缩放沿最后两轴逐点广播，``scale`` 形状 ``(...,)``，
    通过 ``scale[..., None, None]`` 乘入矩阵。此函数只保证 det=1，
    并不把矩阵投影回幺正群；幺正性由无迹反厄米生成元的指数化保证。
    """
    cp = get_backend()
    det = cp.linalg.det(A)
    scale = det ** (-1.0 / 3.0)
    return scale[..., None, None] * A


def su3_exp(A):
    """SU(3) 矩阵指数 exp(A)（A 为无迹反厄米）。

    小步长走四阶 Taylor 快路径；大步长先做 scaling-and-squaring，避免
    固定阶截断在 ``eps`` 较大时破坏幺正性。生产 ``eps<=0.05`` 仍使用快路径。

    参数
    ----
    A : 后端张量, shape (..., 3, 3)
        生成元矩阵，物理上应无迹、反厄米（``A† = −A``）。

    返回
    ----
    同形状指数 ``exp(A) ≈ I + A + A²/2! + …``，最后经 :func:`proj_su3`
    把行列式归一到 1（用于数值演化后重投影）。

    实现细节
    --------
    - 先取 ``max(|A|)``（必要时 detach/转 CPU 后 float 化）判断范数档位；
      这样判断不依赖后端设备且不参与梯度。
    - ``max_norm <= 0.1``：直接做 4 阶 Taylor（eye + A + A²/2 + A³/6 + A⁴/24），
      对应生产小步长快路径。
    - 否则令 ``scale_steps = ceil(log2(max_norm / 0.1))``，把 A 缩到 ≤0.1，
      做 12 阶 Taylor，再平方 ``scale_steps`` 次（scaling-and-squaring），
      最后统一 ``proj_su3``。
    - ``cp.eye`` 通过 ``[None,None,None,None,...]`` 广播到输入矩阵的最后两轴；
      因此支持任意前导批维度。

    Notes
    ----
    不校验 A 是否无迹反厄米；若调用方传入任意矩阵，结果只是通用矩阵指数，
    幺正性无保证。
    """
    cp = get_backend()
    max_norm = cp.max(cp.abs(A))
    if hasattr(max_norm, "detach"):
        max_norm = max_norm.detach().cpu()
    elif hasattr(max_norm, "get"):
        max_norm = max_norm.get()
    max_norm = float(max_norm)

    def taylor(argument, terms):
        """对批矩阵做 ``terms`` 阶 Taylor 指数（单位阵通过前导轴广播到批形状）。"""
        eye = cp.eye(3, dtype=argument.dtype)[None, None, None, None, ...]
        result = eye
        term = eye
        for order in range(1, terms + 1):
            term = argument @ term * (1.0 / order)
            result = result + term
        return result

    if max_norm <= 0.1:
        # Fast production path: |A| is small because eps <= 0.05.
        res = taylor(A, 4)
        return proj_su3(res)

    # Scaling and squaring keeps the truncated exponential accurate for a
    # larger public eps while retaining backend portability.
    scale_steps = int(np.ceil(np.log2(max_norm / 0.1)))
    scaled = A / float(2 ** scale_steps)
    res = taylor(scaled, 12)
    for _ in range(scale_steps):
        res = res @ res
    return proj_su3(res)


# ═══════════════════════════════════════════════════════════════════
# 6-staple（Wilson 作用量流导数）
# ═══════════════════════════════════════════════════════════════════

def staple_6(U, *, precompute_rolls=False):
    """计算 6-staple 求和 Ω_μ(x)（Wilson 作用量 ∂S 的链接求和）。

    Ω_μ(x) = Σ_{ν≠μ} [ U_μ(x,ν) + U_μ(x,−ν) ]，其中
        U_μ(x,ν)  = U_ν(x)·U_μ(x+ν̂)·U_ν†(x+μ̂)
        U_μ(x,−ν) = U_ν†(x−ν̂)·U_μ(x−ν̂)·U_ν(x−ν̂+μ̂)

    默认按 ``mu/nu`` 按需 roll，避免同时常驻 8 个整场平移副本；这在 8 GiB
    GPU 上对 RK3 的 Z0/Z1/Z2 共存场景是必要的。``precompute_rolls=True``
    保留原高速路径，供内存充足环境或数值 oracle 使用。两条路径数学结果
    逐项一致。

    Args:
        U: 规范场 (Nt,Nz,Ny,Nx,4,3,3)（t,z,y,x 序）。须为 SU(3) 链接场，
            函数只做矩阵乘/滚移，不显式校验幺正性。
        precompute_rolls: 关键字布尔。True 时一次滚出 U 的正/负方向
            4 个整场副本 ``Rp/Rm`` 作为高速 oracle；False（默认）按需 roll，
            以时间换显存。
    Returns:
        Ω (Nt,Nz,Ny,Nx,4,3,3)，与 U 同 dtype/后端；Ω_μ 未投影到无迹反厄米，
        仅是所有 6 个 staple 的原始链接和。
    """
    cp = get_backend()
    e = cp.einsum
    res = cp.zeros_like(U)

    Rp = None
    Rm = None
    if precompute_rolls:
        # Memory-rich fast path retained as an exact oracle.
        Rp = [cp.roll(U, -1, axis=a) for a in (0, 1, 2, 3)]
        Rm = [cp.roll(U, 1, axis=a) for a in (0, 1, 2, 3)]

    for mu in range(4):
        a_mu = 3 - mu
        if not precompute_rolls:
            rp_mu = cp.roll(U, -1, axis=a_mu)
        acc = None
        for nu in range(4):
            if nu == mu:
                continue
            a_nu = 3 - nu
            if precompute_rolls:
                rp_mu_nu = Rp[a_mu][..., nu, :, :]
                rp_nu_mu = Rp[a_nu][..., mu, :, :]
                rm_nu = Rm[a_nu]
                rm_nu_mu = cp.roll(rm_nu, -1, axis=a_mu)
            else:
                rp_nu = cp.roll(U, -1, axis=a_nu)
                rm_nu = cp.roll(U, 1, axis=a_nu)
                rp_mu_nu = rp_mu[..., nu, :, :]
                rp_nu_mu = rp_nu[..., mu, :, :]
                rm_nu_mu = cp.roll(rm_nu, -1, axis=a_mu)
            # U_μ(x,ν)：U_ν(x)·U_μ(x+ν̂)·U_ν†(x+μ̂)
            t1 = e("...ab,...bc->...ac", U[..., nu, :, :],
                   rp_nu_mu)
            t1 = e("...ab,...cb->...ac", t1,
                   rp_mu_nu.conj())
            # U_μ(x,−ν)：U_ν†(x−ν̂)·U_μ(x−ν̂)·U_ν(x−ν̂+μ̂)
            t2 = e("...ba,...bc->...ac",
                   rm_nu[..., nu, :, :].conj(),
                   rm_nu[..., mu, :, :])
            t2 = e("...ab,...bc->...ac", t2,
                   rm_nu_mu[..., nu, :, :])
            if acc is None:
                acc = t1 + t2
            else:
                acc += t1
                acc += t2
        res[..., mu, :, :] = acc
        if not precompute_rolls:
            del rp_mu
    return res


# ═══════════════════════════════════════════════════════════════════
# 流方程右端
# ═══════════════════════════════════════════════════════════════════

def flow_derivative(U):
    """流方程右端的生成元 Z(V) = P_{ah}[Ω·V†]（无迹反厄米，∈ su(3)）。

    P_{ah}[M] = (M − M†)/2 − Tr(M − M†)/(2N)·I
    RK 积分中：V(t+ε) = exp(ε·Z)·V(t)。

    参数
    ----
    U : 后端张量, shape (Nt,Nz,Ny,Nx,4,3,3)
        当前时刻的规范场（不要求幺正，但物理上为 SU(3) 链接）。

    返回
    ----
    Z(V) : 同形状后端张量。先算 ``X = Ω·U†``（逐链接矩阵乘），取反厄米
    ``(X − X†)/2``，再减去迹/3·I 使其无迹。生成元为反厄米无迹，
    乘以实数步长后做 ``su3_exp`` 得到幺正演化。

    Notes
    ----
    - 反厄米投影使用 ``X.conj().transpose(0,1,2,3,4,6,5)`` 共轭转置
      （最后两轴转置），显式保留前 5 个批轴。
    - 因子 1/3 写死对应 SU(3)（Nc=3）；若换 Nc 需同步修改投影常数。
    - 内部调用 ``staple_6(U)``，故大场下内存行为同其默认按需 roll 路径。
    """
    cp = get_backend()
    Omega = staple_6(U)
    X = cp.einsum("...ab,...cb->...ac", Omega, U.conj())
    X_ah = 0.5 * (X - X.conj().transpose(0, 1, 2, 3, 4, 6, 5))
    tr = cp.einsum("...aa->...", X_ah)
    return X_ah - (tr / 3.0)[..., None, None] * cp.eye(3, dtype=X_ah.dtype)


def wilson_flow_step(U, eps):
    """单步 RK3（Luescher 2010 Eq.(3.8)）：V(t+ε) = exp(Σ cᵢZᵢ)·V(t)。

    参数
    ----
    U : 后端张量, shape (Nt,Nz,Ny,Nx,4,3,3)
        演化起点规范场。
    eps : float
        RK3 步长（无量纲 ``Δt/a²``）；通常 ≤0.05。本函数不做输入校验，
        由上层 :func:`wilson_flow` 统一检查。

    返回
    ----
    步进后的规范场，形状/dtype/后端与输入一致。

    计算步骤（与模块文档公式一致）
    ------------------------------
    1. ``Z0 = Z(W0)``，``W1 = su3_exp(eps/4·Z0) @ W0``；
    2. ``Z1 = Z(W1)``，
       ``W2 = su3_exp(8eps/9·Z1 − 17eps/36·Z0) @ W1``；
    3. ``Z2 = Z(W2)``，
       返回 ``su3_exp(3eps/4·Z2 − 8eps/9·Z1 + 17eps/36·Z0) @ W2``。
    所有矩阵乘均按最后两轴逐格点。每一步指数化内部会 ``proj_su3``。
    """
    cp = get_backend()
    W0 = U
    Z0 = flow_derivative(W0)
    W1 = su3_exp(0.25 * eps * Z0) @ W0
    Z1 = flow_derivative(W1)
    W2 = su3_exp((8.0 / 9.0) * eps * Z1 - (17.0 / 36.0) * eps * Z0) @ W1
    Z2 = flow_derivative(W2)
    return su3_exp((3.0 / 4.0) * eps * Z2 - (8.0 / 9.0) * eps * Z1
                   + (17.0 / 36.0) * eps * Z0) @ W2


def wilson_flow(U, tau, eps=0.01, n_steps=None, verbose=False):
    """Wilson flow 演化到流时间 tau。

    Args:
        U: 初始规范场 (Nt,Nz,Ny,Nx,4,3,3)（t,z,y,x 序，链接在最后两轴）。
        tau: 无量纲目标流时间 ``t/a²``，必须为有限非负实数；物理方案
            ``t=3a²`` 传 ``tau=3``。``tau=0`` 直接返回 U（同一对象）。
        eps: RK3 最大步长（默认 0.01，Luescher 建议 ε ≲ 0.05）。必须为
            有限正实数。
        n_steps: 显式步数；提供时必须为正整数，且实际步长
            ``tau / n_steps`` 不得超过 ``eps``。None 时自动取
            ``ceil(tau / eps)``。
        verbose: 为 True 时每 10 步及末步打印进度到标准输出。
    Returns:
        流规范场 V_tau（与 U 同形状同 dtype/后端），即 ``V(τ)``；若 tau=0
        则原样返回 U。
    Raises:
        ValueError: tau/eps 非有限实数、含布尔或定义域非法（tau<0、eps≤0）；
            n_steps 非法；或显式 n_steps 导致实际步长超过 eps。

    Notes:
        - 所有步共用一个常数步长 ``tau / n_steps``，循环调用
          :func:`wilson_flow_step`；这是固定步长 RK3 而不是自适应积分。
        - 不改变输入 U（每步返回新张量；具体是否复制取决于后端运算）。
    """
    def _finite_real(name, value):
        """校验 tau/eps 为有限实数非布尔并返回 float；非法则抛 ValueError。"""
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)):
            raise ValueError(f"{name} 必须是有限实标量，收到 {value!r}")
        return float(value)

    tau = _finite_real("tau", tau)
    eps = _finite_real("eps", eps)
    if tau < 0.0:
        raise ValueError(f"tau 必须非负，收到 {tau}")
    if eps <= 0.0:
        raise ValueError(f"eps 必须为正，收到 {eps}")
    if n_steps is not None and (
            isinstance(n_steps, (bool, np.bool_))
            or not isinstance(n_steps, (int, np.integer))
            or n_steps <= 0):
        raise ValueError(f"n_steps 必须为正整数，收到 {n_steps!r}")
    if tau == 0.0:
        return U
    if n_steps is None:
        n_steps = int(np.ceil(tau / eps))
    elif tau / n_steps > eps:
        raise ValueError(
            f"n_steps={n_steps} 使实际步长 {tau / n_steps:g} 超过 eps={eps:g}")

    step_size = tau / n_steps
    V = U
    for k in range(n_steps):
        V = wilson_flow_step(V, step_size)
        if verbose and (k % 10 == 0 or k == n_steps - 1):
            print(f"[wilson_flow] step {k + 1}/{n_steps}, "
                  f"t = {(k + 1) * step_size:.4f}")
    return V


# ═══════════════════════════════════════════════════════════════════
# 流的观测量：Wilson plaquette 作用量与 E(t) = ¼ G²_{μν}
# ═══════════════════════════════════════════════════════════════════

def wilson_action_density(U):
    """逐格点 Wilson plaquette 作用量密度（六个 ``mu<nu`` 平面平均）。

    返回

        ``s_W(x) = (1/6) sum_{mu<nu} [1 - Re Tr P_munu(x) / Nc]``。

    参数
    ----
    U : 后端张量, shape (Nt,Nz,Ny,Nx,4,3,3)
        规范场；``Nc = U.shape[-1]``（默认 3）。方向轴 0=x,1=y,2=z,3=t，
        数组轴通过 ``a_dir = 3 − dir`` 映射。

    返回
    ----
    后端的实数标量场，形状 ``U.shape[:4] = (Nt,Nz,Ny,Nx)``（逐格点）。

    计算约定
    --------
    对每个 ``mu<ν``（共 6 个平面），取 plaquette
    ``U_μ(x) · U_ν(x+μ̂) · U_μ†(x+ν̂) · U_ν†(x)``（按轴 roll 实现平移），
    对颜色取迹并取实部，除以 Nc 后与 1 相减；最后除以平面数 6。
    该量与 ``flow_action_density`` 的 Clover ``G²`` 离散不同；Wilson flow
    的下降性应使用前者判定，尤其不能要求粗糙随机场上的 Clover 观测量
    在有限流时间逐点或整体严格单调。

    Notes:
        - 不校验 U 的幺正性或形状；若形状不符合布局，roll 轴可能越界。
        - 返回实部求和后在 6 平面上取平均，不额外做时间/空间体积平均。
    """
    cp = get_backend()
    nc = U.shape[-1]
    density = cp.zeros(U.shape[:4], dtype=U.real.dtype)
    n_planes = 0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            a_mu, a_nu = 3 - mu, 3 - nu
            u_mu = U[..., mu, :, :]
            u_nu = U[..., nu, :, :]
            plaquette = (
                u_mu
                @ cp.roll(u_nu, -1, axis=a_mu)
                @ cp.roll(u_mu, -1, axis=a_nu).conj().swapaxes(-1, -2)
                @ u_nu.conj().swapaxes(-1, -2)
            )
            density = density + (
                1.0 - cp.einsum("...aa->...", plaquette).real / nc)
            n_planes += 1
    return density / n_planes


def flow_action_density(U):
    """E(t,x) = ¼ G_{μν}^a G_{μν}^a（用 Clover 场强张量近似）。

    采用 Hermitian 生成元 ``Tr(T^a T^b)=δ^{ab}/2``。利用
    ``F_{νμ}=-F_{μν}``，标准归一化等价于

        E = Σ_{μ<ν} Tr[F_{μν} F_{μν}]。

    四叶 ``-i(Q-Q†)/8`` 在有限格距下可能含高阶单位阵分量；能量密度
    使用其 SU(3) 无迹部分，Clover 算符本身的既有约定保持不变。

    参数
    ----
    U : 后端张量, shape (Nt,Nz,Ny,Nx,4,3,3)
        规范场（通常为流化场 V_t）。

    返回
    ----
    实数能量密度场，形状 ``U.shape[:4]``，为六个 ``μ<ν`` 平面的
    ``Re Tr(F_μν F_μν)`` 之和（F 先逐点去除颜色迹）。

    实现步骤
    --------
    1. 对 6 个平面调用 ``plaquette_clover(U, mu, nu)``（复用算子层约定）；
    2. 逐点减去 ``Tr(F)/3 · I`` 得 su(3) 部分；
    3. 计算 ``Re Tr(F²) = einsum('...ab,...ba->...', F, F).real`` 并累加。
    """
    cp = get_backend()
    E = None
    from ..operator._gluon_ope import plaquette_clover
    for mu in range(4):
        for nu in range(mu + 1, 4):
            F = plaquette_clover(U, mu, nu)
            tr_F = cp.einsum("...aa->...", F)
            F = F - (tr_F / 3.0)[..., None, None] * cp.eye(3, dtype=F.dtype)
            term = cp.einsum("...ab,...ba->...", F, F).real
            E = term if E is None else E + term
    return E


def scale_setting_t0(U, target=0.3, tau_min=0.01, tau_max=2.0,
                     n_probe=20, eps=0.01):
    """尺度设定：求流时间 t₀ 使 t²⟨E(t)⟩ = target（Luescher 2010 惯例）。

    若目标值在搜索范围内未达到（t²⟨E⟩ 单调递增但未及 target），
    自动扩大搜索范围并重新探测：代码实际每次把 ``tau_max`` 乘 4，
    最多 3 次扩围（原 docstring 曾写“×8”，以源码 ``*= 4`` 为准）。

    参数
    ----
    U : 初始规范场, shape (Nt,Nz,Ny,Nx,4,3,3)
        每个探针 τ 都从同一个 U 重新演化。
    target : float, 可选
        目标 ``τ²⟨E(τ)⟩``（默认 0.3，Luescher t₀ 常用参考值）。
    tau_min, tau_max : float, 可选
        初始流时间搜索区间（默认 0.01 到 2.0，无量纲 t/a²）。
    n_probe : int, 可选
        每次搜索在区间上的等距探针数（默认 20）。
    eps : float, 可选
        传给 ``wilson_flow`` 的最大 RK3 步长（默认 0.01）。

    返回
    ----
    float
        使外推插值 ``f(target) = t₀`` 的流时间；通过与相邻两探针
        （一正一负偏差）做线性反插值 ``scipy.interpolate.interp1d`` 得到。

    异常
    ----
    ValueError
        扩围最多 3 次（每次 ``tau_max *= 4``，在函数内注释为 ×8 但实际
        代码执行 ``*= 4``）后仍未跨过 target 时抛出。
        （注意：模块文档写“至 tau_max×8”，实际循环每次乘 4，三次即 ×64；
        以代码为准。）

    计算说明
    --------
    1. 在 ``linspace(tau_min, tau_max, n_probe)`` 上逐点演化到 τ 并计算
       ``E2 = τ² · mean(flow_action_density(V))``（全格点平均）；
    2. 利用连续 E2 的符号变化（``(E2−target)(E2_prev−target) < 0``）定位
       区间，再在 ``(E2, τ)`` 上线性反插值得到 τ 精确值；
    3. 若整个区间未跨越 target，则扩大 tau_max 重新探测。注意每次探测
       ``wilson_flow(U, tau)`` 从 t=0 独立演化到 τ，未利用前一步流场。
    """
    taus = np.linspace(tau_min, tau_max, n_probe)
    t_prev, E2_prev = 0.0, 0.0
    for _ in range(3):   # 最多 3 次扩围
        for i, tau in enumerate(taus):
            V = wilson_flow(U, tau, eps=eps)
            E2 = tau ** 2 * flow_action_density(V).mean()
            if i > 0 and (E2 - target) * (E2_prev - target) < 0:
                # 反插值：x=E2, y=tau → f(target_E2) = t₀
                from scipy.interpolate import interp1d
                f = interp1d([E2_prev, E2], [t_prev, tau])
                return float(f(target))
            t_prev, E2_prev = tau, E2
        if E2_prev >= target:
            break
        tau_max *= 4
        taus = np.linspace(tau_min, tau_max, n_probe)
        t_prev, E2_prev = 0.0, 0.0
    raise ValueError(f"target t²⟨E⟩={target} 未在 τ∈[{tau_min},{tau_max}] 内达到")
