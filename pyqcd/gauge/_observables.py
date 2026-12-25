"""纯数组纯规范观测量（Wilson/Polyakov 圈、Clover 场强、拓扑荷）。

模块定位
--------
本模块是 ``pyqcd.gauge`` 的唯一实现文件；它只做规范链接数组到标量/
矩阵场的纯代数计算，不依赖费米子、不读写文件、不启动并行任务。
输入布局固定为 ``(Nt, Nz, Ny, Nx, 4, Nc, Nc)``，四个空间/时间轴顺序
是 ``t,z,y,x``；链接方向标签是 ``0=x, 1=y, 2=z, 3=t``，因此洛伦兹
方向 ``d`` 对应的数组轴是 ``3 − d``（注意轴 0 是 t 而不是 x）。
最后两轴是颜色矩阵 ``(row, col)``；支持 Nc 为任意正整数（默认 3）。

物理约定与公式
--------------
* 后端：所有算术经 ``pyqcd.tools._backend.get_backend()`` 返回的
  numpy/cupy/torch 适配层完成；输入被转换成当前活动后端，输出留在
  活动后端/设备（torch 下输入已是 Tensor 时沿用其 device）。
* Wilson 矩形圈 ``W_{μν}(R,T)``：路径严格为
  ``+μ`` 重复 ``R`` 步 → ``+ν`` 重复 ``T`` 步 → ``−μ`` 重复 ``R`` 步
  → ``−ν`` 重复 ``T`` 步，矩阵按行走顺序左乘（``product @ U``），
  回程链接使用 ``U†``。取 ``Re Tr(W)/Nc``（归一化到 Nc=3 的 1）。
  ``average=True`` 返回所有起点的体积平均；``average=False`` 返回
  逐点场 ``(Nt,Nz,Ny,Nx)``。``R=0`` 或 ``T=0`` 为零面积单位圈
  （逐点值严格为 1）；长度可超过对应格点长度（``roll`` 周期边界）。
* Polyakov 圈：沿 ``time_dir`` 的完整周期 ``L_dir`` 步乘积，取
  ``Tr(W)/Nc``（复数，不取实部以保留中心相位）。默认返回固定时间
  切片上的空间逐点值（沿时间轴的坐标被移除）；``average=True`` 返回
  其空间平均。
* Clover 场强：以每个格点为中心组合四片同向 plaquette
  ``P1..P4``，``F_{μν} = (−i/8) Σ (P_k − P_k†)``。默认再去掉迹
  ``F − Tr(F) I / Nc``，得到 Hermitian 无迹场强（su(Nc)）；输出形状
  ``(Nt,Nz,Ny,Nx,Nc,Nc)``。显式 ``traceless=False`` 复现历史
  ``plaquette_clover`` 未去迹结果。该场强为有限格距 bare 离散量，
  没有流化/``a⁻⁴``/重整化。
* 拓扑荷密度：
  ``q(x) = 1/(32π²) ε_{μνρσ} Tr[F_{μν}F_{ρσ}]``。利用 F 的反对称性
  写成三项式 ``[Tr(F01F23) − Tr(F02F13) + Tr(F03F12)]/(4π²)``
  （``ε^{0123}`` 的符号约定；实数部分输出）。默认用无迹 F；结果
  形状 ``(Nt,Nz,Ny,Nx)``，是逐点无量纲密度（格距 ``a⁴`` 已吸收在
  离散约定中），不做流化、整数量子化或 ensemble 平均。
  API 明确区分逐点密度、体积平均与总和，避免 ``charge``/``density``
  混用。

公开 API 一览
-------------
* ``wilson_rectangle`` / ``wilson_loop``：矩形 Wilson 圈（逐点/平均）。
* ``polyakov_loop`` / ``polyakov_loop_average``：周期 Polyakov 圈。
* ``clover_field_strength``：四叶 Clover ``F_{μν}`` 场。
* ``clover_topological_charge_density``：逐点 ``q(x)``。
* ``clover_topological_charge``：总 ``Q = Σ_x q(x)``。
* ``clover_topological_charge_density_average``：``<q>_V = mean_x q(x)``。
* ``clover_topological_charge_average``：上者的兼容别名。
* 模块底部把 ``topological_charge_density`` 等短名绑定到对应
  ``clover_*`` 函数（纯别名，见 ``__all__``）。

数据流与调用方
--------------
* 上游：仅 ``pyqcd.tools._backend``（``get_backend``）与 numpy（dtype
  白名单、测试/验证辅助）；不 import ``operator``/``renorm``。
* 下游：``pyqcd.gauge.__init__`` 重导出全部公开函数；``pyqcd.testing``
  的 gauge observable 契约测试覆盖三后端；``pyqcd.renorm``/分析脚本
  可选用 Clover 场强/拓扑荷作诊断，但不强制依赖本模块做 OPE。
* 注意与 ``pyqcd.operator._gluon_ope.plaquette_clover`` 的区别：后者
  是 legacy 未去迹 OPE 基元且采用不同 dtype/验证约定；本模块默认
  输出无迹场强，两者不应混用。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.gauge import wilson_rectangle, polyakov_loop
    w = wilson_rectangle(U, R=1, T=1, mu=0, nu=3)       # 标量平均
    w_pt = wilson_rectangle(U, 1, 1, 0, 3, average=False)  # (Nt,Nz,Ny,Nx)
    p = polyakov_loop(U, time_dir=3)                    # 固定时间片，空间点

注意事项/边界
--------------
1. ``_validate_gauge`` 要求输入 ``shape`` 为 7 维、第 4 轴长度 4、
   第 5/6 轴相等且为正、前四轴长度为正，dtype 必须在
   float32/float64/complex64/complex128 白名单内（torch 对应
   float32/float64/complex64/complex128）。
2. 所有方向索引（``mu,nu,time_dir``）必须是非 bool 整数 ``0..3``；
   ``wilson_rectangle`` 与 ``clover_field_strength`` 要求 ``mu != nu``。
3. ``R,T`` 必须是非负整数（非 bool）；``average/traceless`` 必须是
   bool（非 0/1 整数）。
4. 逐段 roll 而非反转数组：回程是显式 ``conj().swapaxes`` 的
   ``U†``，这与“数组反转近似回程”不同，保持严格周期边界。
5. 拓扑荷密度内部循环构造 6 个平面场强（F01,F23,F02,F13,F03,F12），
   每个都是完整 ``(Nt,Nz,Ny,Nx,Nc,Nc)`` 张量；大格点/GPU 上有较高
   临时显存占用（代码用 ``del`` 及时释放前两组）。
"""
from __future__ import annotations

import numbers

import numpy as np

from ..tools._backend import get_backend


_SUPPORTED_NUMPY_DTYPES = frozenset(
    np.dtype(dtype)
    for dtype in (np.float32, np.float64, np.complex64, np.complex128)
)
_SUPPORTED_DTYPE_TEXT = "float32/float64/complex64/complex128"


def _is_supported_dtype(dtype, backend):
    """只接受规范观测量定义的四个精确浮点/复数 dtype。

    torch 后端先比对 ``torch.float32/float64/complex64/complex128``；
    否则回退到 NumPy dtype 白名单（``_SUPPORTED_NUMPY_DTYPES``）。
    该白名单刻意排除 bool、各整数类型、float16/bfloat16/complex32，
    避免隐式精度提升/降级改变观测量数值或触发后端不支持运算。
    """
    torch = getattr(backend, "torch", None)
    if torch is not None:
        torch_dtypes = (
            torch.float32, torch.float64,
            torch.complex64, torch.complex128,
        )
        if any(dtype == candidate for candidate in torch_dtypes):
            return True
    try:
        return np.dtype(dtype) in _SUPPORTED_NUMPY_DTYPES
    except (TypeError, ValueError):
        return False


def _is_current_torch_tensor(value, backend):
    """识别当前 Torch 后端的 Tensor，避免全局 device 覆盖输入设备。"""
    torch = getattr(backend, "torch", None)
    tensor_type = getattr(torch, "Tensor", None)
    return tensor_type is not None and isinstance(value, tensor_type)


def _validate_gauge(gauge):
    """检查并转换规范场到当前数组后端。

    校验项（任一失败抛 ``ValueError``）：
    1. 输入必须有 7 维形状 ``(Nt,Nz,Ny,Nx,4,Nc,Nc)``；
    2. 第 4 轴（链接方向）长度必须为 4，最后两轴相等且 Nc>0；
    3. 前四个格点长度必须为正；
    4. dtype 必须在 ``float32/float64/complex64/complex128`` 白名单内；
    5. 转成当前后端后再次确认布局未变。

    Torch 特例：若活动后端已是 torch 且输入本身就是 ``torch.Tensor``，
    直接沿用其 device/dtype，不调用 ``backend.asarray``（后者可能把
    张量搬到全局默认 device，破坏调用方明确的设备上下文）。其余情况
    用 ``backend.asarray`` 适配到活动后端。

    Returns
    -------
    backend array
        形状 ``(Nt,Nz,Ny,Nx,4,Nc,Nc)`` 的规范链接数组（活动后端）。
    """
    backend = get_backend()
    shape = getattr(gauge, "shape", None)
    if shape is None or len(shape) != 7:
        raise ValueError(
            "gauge 必须具有形状 (Nt,Nz,Ny,Nx,4,Nc,Nc)，"
            f"收到 {shape!r}")
    if (tuple(shape[4:5]) != (4,) or shape[5] != shape[6]
            or int(shape[5]) <= 0):
        raise ValueError(
            "gauge 必须具有形状 (Nt,Nz,Ny,Nx,4,Nc,Nc)，"
            f"收到 {tuple(shape)!r}")
    if any(int(length) <= 0 for length in shape[:4]):
        raise ValueError(f"gauge 的四个格点长度必须为正，收到 {tuple(shape[:4])!r}")
    dtype = getattr(gauge, "dtype", None)
    if not _is_supported_dtype(dtype, backend):
        raise ValueError(
            "gauge dtype 必须是支持的浮点或复数类型；"
            f"仅支持 {_SUPPORTED_DTYPE_TEXT}，"
            "不接受 bool/整数/float16/bfloat16/complex32 等其他 dtype；"
            f"收到 {dtype!r}")

    # Torch adapter 的 asarray 会按全局默认 device 调用 ``.to(...)``。
    # 当前后端已经是 Torch 且输入本身是 Tensor 时，输入的 device/dtype
    # 是更具体的契约，必须直接沿用，不能被 set_backend 的默认值覆盖。
    array = gauge if _is_current_torch_tensor(gauge, backend) \
        else backend.asarray(gauge)
    if array.ndim != 7 or array.shape[4] != 4 or array.shape[-2] != array.shape[-1]:
        raise ValueError(
            "gauge 转换后仍必须具有 (Nt,Nz,Ny,Nx,4,Nc,Nc) 布局，"
            f"收到 {tuple(array.shape)!r}")
    return array


def _nonnegative_int(name, value):
    """校验 ``value`` 为非 bool 的 Python/NumPy 整数且 ≥0，返回 ``int``。"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, numbers.Integral) or int(value) < 0:
        raise ValueError(f"{name} 必须是非负整数，收到 {value!r}")
    return int(value)


def _direction(name, value):
    """校验方向标签为非 bool 整数 ``0..3``（0=x,1=y,2=z,3=t），返回 int。"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, numbers.Integral) or not 0 <= int(value) < 4:
        raise ValueError(f"{name} 必须是 0,1,2,3 之一，收到 {value!r}")
    return int(value)


def _average_flag(value):
    """校验 ``average`` 为严格 bool（拒绝 0/1 整数），返回 Python bool。"""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"average 必须是布尔值，收到 {value!r}")
    return bool(value)


def _traceless_flag(value):
    """校验 ``traceless`` 为严格 bool（拒绝 0/1 整数），返回 Python bool。"""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"traceless 必须是布尔值，收到 {value!r}")
    return bool(value)


def _adjoint(matrix):
    """颜色矩阵厄米共轭 ``M† = conj(M)ᵀ``（交换最后两轴，保持批量轴）。

    所有回程 Wilson 线/Clover plaquette 均用显式 ``M†``，而不是
    反转数组或仅取复共轭；这是保持严格 SU(Nc) 沿负方向传播的关键。
    """
    backend = get_backend()
    return backend.swapaxes(backend.conj(matrix), -1, -2)


def _shift(field, offsets):
    """取 ``field(x+sum_d offsets[d] e_d)``，方向标签映射到 tzyx 轴。

    ``offsets`` 为 ``[(direction, offset), ...]``；每个非零 offset 用
    ``roll(-offset, axis=3-direction)`` 实现周期平移。“x+offset·e”
    对应 roll 负向：正向取 x+1 的链接时等价于把场整体向轴负方向滚。
    函数只读地返回滚动后的视图/结果，不修改输入。
    """
    backend = get_backend()
    shifted = field
    for direction, offset in offsets:
        if offset:
            shifted = backend.roll(shifted, -int(offset), axis=3 - direction)
    return shifted


def _identity_field(gauge):
    """生成与 ``gauge`` 同空间形状/后端/dtype 的逐格点颜色单位阵场。

    返回形状 ``(Nt,Nz,Ny,Nx,Nc,Nc)``，每个格点都是 ``I_{Nc}``；用于
    Wilson 圈/ Polyakov 圈累积矩阵乘的初值。
    """
    backend = get_backend()
    nc = int(gauge.shape[-1])
    # 先取单点单个链接（gauge[0,0,0,0,0]）的 3×3 切片构造单位阵，
    # 以继承实际 gauge 数组的 backend/device/dtype；随后 broadcast 到格点体积。
    identity = _identity_matrix_like(gauge[0, 0, 0, 0, 0, :, :])
    return backend.broadcast_to(identity, tuple(gauge.shape[:4]) + (nc, nc))


def _identity_matrix_like(matrix):
    """生成继承 ``matrix`` backend/device/dtype 的局部单位阵。"""
    backend = get_backend()
    identity = backend.zeros_like(matrix)
    nc = int(matrix.shape[-1])
    # 逐对角元写入 1；避免依赖 backend.eye 的 dtype/device 推断差异。
    for diagonal in range(nc):
        identity[..., diagonal, diagonal] = 1
    return identity


def _normalized_trace(matrix, nc, *, real=True):
    """对批量颜色矩阵取归一化迹 ``Tr(M)/nc``。

    ``real=True``（默认）先取迹的实部（Wilson 圈用 ``Re Tr/Nc``）；
    ``real=False`` 保留复数迹（Polyakov 圈需保留中心相位）。``matrix``
    最后两轴为颜色矩阵，前面可有任意批量轴。返回布尔消去最后两轴后
    的形状（复数/实数），除以 ``float(nc)`` 归一到 SU(Nc) 迹的 1。
    """
    backend = get_backend()
    trace = backend.einsum("...aa->...", matrix)
    if real:
        trace = trace.real
    return trace / float(nc)


def wilson_rectangle(gauge, R, T, mu, nu, *, average=True):
    """计算矩形 Wilson 圈 ``W_{μν}(R,T)``。

    路径严格为（所有偏移相对起点 x，周期边界）

    ``+μ`` 重复 ``R`` 步 → ``+ν`` 重复 ``T`` 步 →
    ``−μ`` 重复 ``R`` 步 → ``−ν`` 重复 ``T`` 步。

    四段链接按物理行走顺序左乘；回程两段显式使用 ``U†``（共轭转置），
    不是数组反转近似。最终取 ``Re Tr[W]/Nc``。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组；方向标签 ``0=x,1=y,2=z,3=t``，轴映射 ``axis=3−dir``。
    R, T : int
        矩形在 μ、ν 方向的步数，必须为非 bool 非负整数。可为 0（此时
        为零面积单位圈，逐点严格为 1）；可持续超过格点长度并由周期
        roll 环绕。
    mu, nu : int
        两个不同的方向标签（0..3）；``mu == nu`` 抛 ``ValueError``。
    average : bool, default True
        True 返回体积平均标量 ``mean_x Re Tr(W)/Nc``；False 返回逐点
        场 ``(Nt,Nz,Ny,Nx)``。必须是严格 bool（拒绝 0/1 整数）。

    Returns
    -------
    backend scalar or ndarray
        ``average=True``：标量（Re Tr/Nc 的体积平均）；
        ``average=False``：形状 ``(Nt,Nz,Ny,Nx)`` 的实数场（若输入为
        complex，``_normalized_trace`` 已取实部）。

    Raises
    ------
    ValueError
        输入布局/dtype/方向/R,T/average 校验失败，或 ``mu == nu``。

    Notes
    -----
    * ``R=0`` 或 ``T=0`` 的快速路径返回 ``ones_like(gauge[...,0,0,0].real)``
      或其平均，结果严格为 1/1.0。
    * 对非零 R,T，累积矩阵初值为逐格点颜色单位阵 ``_identity_field``，
      每一步通过 ``_shift`` 按起始点 x 的相对偏移取链接。所有乘积均为
      ``(Nt,Nz,Ny,Nx,Nc,Nc)`` 的批量矩阵乘（``backend.matmul``）。
    * 归一化除以 ``float(nc)``（Nc=3 时即 Tr/3），与 SU(Nc) 单位圈
      ``W=I`` 对应值 1。
    """
    gauge = _validate_gauge(gauge)
    R = _nonnegative_int("R", R)
    T = _nonnegative_int("T", T)
    mu = _direction("mu", mu)
    nu = _direction("nu", nu)
    average = _average_flag(average)
    if mu == nu:
        raise ValueError(f"mu 与 nu 必须不同，收到 mu=nu={mu}")

    backend = get_backend()
    nc = int(gauge.shape[-1])
    if R == 0 or T == 0:
        # 零面积圈：逐点单位阵的实部迹/Nc 恒为 1。
        local = backend.ones_like(gauge[..., 0, 0, 0].real)
        return backend.mean(local) if average else local

    u_mu = gauge[..., mu, :, :]
    u_nu = gauge[..., nu, :, :]
    product = _identity_field(gauge)

    # 四段路径按物理行走顺序左到右相乘；所有偏移都相对于原起点 x。
    # 段1：+mu 共 R 步，取 x + step*mu 处的 U_mu。
    for step in range(R):
        product = backend.matmul(product, _shift(u_mu, ((mu, step),)))
    # 段2：+nu 共 T 步，起点已偏移 R*mu，再叠加 step*nu。
    for step in range(T):
        product = backend.matmul(
            product, _shift(u_nu, ((mu, R), (nu, step))))
    # 段3：-mu 共 R 步，位置 (R-1-step)*mu + T*nu，取该处 U_mu 的厄米共轭。
    # 注意链路方向必须取反：U_mu(x_step)→x_step 的反向传播是 U_mu†。
    for step in range(R):
        link = _shift(u_mu, ((mu, R - 1 - step), (nu, T)))
        product = backend.matmul(product, _adjoint(link))
    # 段4：-nu 共 T 步，位置 (T-step)*nu，取 U_nu† 回到原点。
    for step in range(T):
        link = _shift(u_nu, ((nu, T - 1 - step),))
        product = backend.matmul(product, _adjoint(link))

    local = _normalized_trace(product, nc)
    return backend.mean(local) if average else local


def wilson_loop(gauge, R, T, mu, nu, *, average=True):
    """``wilson_rectangle`` 的语义明确别名（等价于矩形 Wilson 圈）。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组（方向标签 0=x,1=y,2=z,3=t）。
    R, T : int
        矩形在 ``mu``、``nu`` 方向的非负步数（0 给单位圈）。
    mu, nu : int
        不同方向标签 0..3。
    average : bool, default True
        True 返回体积平均 ``Re Tr(W)/Nc``；False 返回逐点场
        ``(Nt,Nz,Ny,Nx)``。

    Returns
    -------
    backend scalar or ndarray
        同 :func:`wilson_rectangle`。

    Raises
    ------
    ValueError
        输入/方向/步数/布尔标志校验失败或 ``mu == nu``。

    Notes
    -----
    仅转发到 ``wilson_rectangle(gauge, R, T, mu, nu, average=average)``；
    保留该名字是为了明确“矩形圈”语义（与一般 Wilson loop 命名对照）。
    """
    return wilson_rectangle(gauge, R, T, mu, nu, average=average)


def polyakov_loop(gauge, time_dir=3, *, average=False, direction=None):
    """计算完整周期方向的 Polyakov 圈 ``Tr Π_n U_dir(x+n e_dir)/Nc``。

    ``time_dir`` 是链接方向标签，默认 ``3=t``。沿该方向走完整个周期
    长度 ``L_dir``（由 ``gauge.shape[3-time_dir]`` 决定），乘积取复色迹
    除以 Nc（``real=False``），**保留 SU(Nc) 中心相位**，不取实部。
    默认返回固定该方向第 0 个切片上的空间逐点值（沿该方向的坐标被
    移除，输出形状为其余三个空间/时间轴），``average=True`` 时才返回
    这些逐点值的空间平均，避免把单点、空间平均与组态平均混为一谈。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组。
    time_dir : int, default 3
        周期方向标签（0=x,1=y,2=z,3=t）；必须为非 bool 整数 0..3。
    average : bool, default False
        是否对逐点 Polyakov 圈取空间平均；必须为严格 bool。
    direction : int or None, default None
        仅作为 ``time_dir`` 的清晰兼容关键字；非 None 时覆盖
        ``time_dir``。

    Returns
    -------
    backend signal
        * ``average=False``：复数数组，形状为 ``gauge.shape[:4]`` 去掉
          所沿方向轴（例如默认时间方向 → ``(Nz,Ny,Nx)``）；
        * ``average=True``：空间平均后的复数标量（保留相位）。

    Raises
    ------
    ValueError
        输入 gauge/direction/average 校验失败。

    Notes
    -----
    * 沿闭合方向整圈乘积的迹在平移起点时只差循环共轭
      （``Tr(AB)=Tr(BA)``），因此固定该方向坐标 ``index=0`` 即可得到
      所有横向格点的 Polyakov 圈场；代码通过 ``slicer[3-time_dir]=0``
      去掉该轴。
    * 与 Wilson 圈不同，这里不能用 ``real=True``，否则会丢掉 Z_N 中心
      对称性信息。
    """
    gauge = _validate_gauge(gauge)
    if direction is not None:
        time_dir = direction
    time_dir = _direction("time_dir", time_dir)
    average = _average_flag(average)

    backend = get_backend()
    nc = int(gauge.shape[-1])
    length = int(gauge.shape[3 - time_dir])
    links = gauge[..., time_dir, :, :]
    product = _identity_field(gauge)
    # 沿周期方向逐 step 累积；每一步按起点 x 的相对位移取 U_dir(x+step)。
    for step in range(length):
        product = backend.matmul(
            product, _shift(links, ((time_dir, step),)))

    local_full = _normalized_trace(product, nc, real=False)
    # 迹对起始点沿闭合方向只差循环共轭；固定 index=0 即得到逐空间点场。
    slicer = [slice(None)] * 4
    slicer[3 - time_dir] = 0
    local = local_full[tuple(slicer)]
    return backend.mean(local) if average else local


def polyakov_loop_average(gauge, time_dir=3, *, direction=None):
    """返回 ``polyakov_loop(..., average=True)`` 的空间平均（保留中心相位）。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组。
    time_dir : int, default 3
        周期方向标签 0=x,1=y,2=z,3=t。
    direction : int or None, default None
        ``time_dir`` 的兼容关键字；非 None 时覆盖 ``time_dir``。

    Returns
    -------
    backend complex scalar
        固定该方向第 0 切片上逐点 Polyakov 圈的空间平均
        ``⟨Tr Π U/Nc⟩_space``（复数，不取实部）。

    Raises
    ------
    ValueError
        输入 gauge/方向校验失败。

    Notes
    -----
    等价于 ``polyakov_loop(gauge, time_dir=time_dir, average=True,
    direction=direction)``；不把组态/时间平均混入（仅空间平均）。
    """
    return polyakov_loop(gauge, time_dir=time_dir, average=True,
                         direction=direction)


def clover_field_strength(gauge, mu, nu, *, traceless=True):
    """返回四叶 ``su(Nc)``（或可选未去迹）Clover 场强 ``F_{μν}(x)``。

    以每个格点 x 为中心，把四片位于相邻格点平面、取向均为 (μ,ν) 的
    plaquette ``P1..P4`` 做反厄米组合：

        ``F = (−i/8) · [(P1−P1†)+(P2−P2†)+(P3−P3†)+(P4−P4†)]``

    默认再去迹 ``F ← F − Tr(F)·I/Nc``，给出 Hermitian 无迹场强。
    输出是**有限格距 bare Clover 离散**，未做流化/``a⁻⁴``/重整化。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组。
    mu, nu : int
        不同方向标签 0..3；输出张量空间格点与输入相同。
    traceless : bool, default True
        True 去掉单位阵迹分量（su(Nc) 投影）；False 保留历史
        ``plaquette_clover`` 的未去迹结果，仅用于对照/诊断。

    Returns
    -------
    backend array, shape (Nt,Nz,Ny,Nx,Nc,Nc)
        复数 Clover 场强张量（dtype 由输入/后端决定，通常 complex64/128）。

    Raises
    ------
    ValueError
        输入 gauge/mu/nu/traceless 校验失败，或 ``mu == nu``。

    Notes
    -----
    * 四片 plaquette 以 x 周围四个相邻顶点为基准：P1 对应
      ``P_{μν}(x)``，P2/P3/P4 分别对应 ``P_{μν}(x−μ̂)``、
      ``P_{μν}(x−μ̂−ν̂)``、``P_{μν}(x−ν̂)``（矩阵乘积与标准路径可能
      差一个循环轮换，取迹后等价）。实现里
      ``shifted_mu = roll(gauge,1,axis=axis_mu)`` 表示取 x−μ̂ 处的
      链接（``roll(...,-1)`` 回到相对 x 的正向链接）；四个乘积共享
      相同 μν 朝向，构成标准四叶 Clover。
    * 去迹在最后一步用逐格点 trace（einsum ``...aa->...``）实现：
      返回 ``field - (trace/Nc)[...,None,None] * I``；单位阵通过
      ``_identity_matrix_like(field[0,0,0,0])`` 构造，继承后端/dtype。
    * 对输入数组的校验/转换由 ``_validate_gauge`` 统一完成。
    """
    gauge = _validate_gauge(gauge)
    mu = _direction("mu", mu)
    nu = _direction("nu", nu)
    traceless = _traceless_flag(traceless)
    if mu == nu:
        raise ValueError(f"mu 与 nu 必须不同，收到 mu=nu={mu}")

    backend = get_backend()
    axis_mu, axis_nu = 3 - mu, 3 - nu
    # shifted_* 是 gauge 向 +轴 roll 1（即坐标减一）的视图，用于以 x 为
    # 中心访问相邻格点链接；roll(-1) 则取 x+1 方向链接。
    shifted_mu = backend.roll(gauge, 1, axis=axis_mu)
    shifted_nu = backend.roll(gauge, 1, axis=axis_nu)
    shifted_both = backend.roll(shifted_mu, 1, axis=axis_nu)

    # 四个以 x 为中心、同一 (mu,nu) 取向的 plaquette。
    # P1 = P_{μν}(x)：从 x 出发的 +μ,+ν 正向圈
    p1 = backend.matmul(
        gauge[..., mu, :, :],
        backend.roll(gauge, -1, axis=axis_mu)[..., nu, :, :])
    p1 = backend.matmul(
        p1, _adjoint(backend.roll(gauge, -1, axis=axis_nu)[..., mu, :, :]))
    p1 = backend.matmul(p1, _adjoint(gauge[..., nu, :, :]))

    # P2 = P_{μν}(x−μ̂)：起点在 x−μ̂ 的同向 plaquette
    p2 = backend.matmul(
        backend.roll(shifted_mu, -1, axis=axis_mu)[..., nu, :, :],
        _adjoint(backend.roll(shifted_mu, -1, axis=axis_nu)[..., mu, :, :]))
    p2 = backend.matmul(p2, _adjoint(shifted_mu[..., nu, :, :]))
    p2 = backend.matmul(p2, shifted_mu[..., mu, :, :])

    # P3 = P_{μν}(x−μ̂−ν̂)：起点在双负向平移处
    p3 = backend.matmul(
        _adjoint(backend.roll(shifted_both, -1, axis=axis_nu)[..., mu, :, :]),
        _adjoint(shifted_both[..., nu, :, :]))
    p3 = backend.matmul(p3, shifted_both[..., mu, :, :])
    p3 = backend.matmul(
        p3, backend.roll(shifted_both, -1, axis=axis_mu)[..., nu, :, :])

    # P4 = P_{μν}(x−ν̂)：起点在 x−ν̂
    p4 = backend.matmul(
        _adjoint(shifted_nu[..., nu, :, :]), shifted_nu[..., mu, :, :])
    p4 = backend.matmul(
        p4, backend.roll(shifted_nu, -1, axis=axis_mu)[..., nu, :, :])
    p4 = backend.matmul(
        p4, _adjoint(backend.roll(shifted_nu, -1, axis=axis_nu)[..., mu, :, :]))

    # 反厄米部分之和：每片 P 与 P† 相减，保证结果为反厄米，乘 -i 后厄米。
    antihermitian_sum = (
        p1 - _adjoint(p1)
        + p2 - _adjoint(p2)
        + p3 - _adjoint(p3)
        + p4 - _adjoint(p4)
    )
    field = -1j * antihermitian_sum / 8.0
    if not traceless:
        return field
    # su(Nc) 投影：减去每点 Tr(F)/Nc · I，保留 Hermitian 无迹部分。
    nc = int(field.shape[-1])
    trace = backend.einsum("...aa->...", field)
    identity = _identity_matrix_like(field[0, 0, 0, 0, :, :])
    return field - (trace / float(nc))[..., None, None] * identity


def _field_product_trace(left, right):
    """逐点双重矩阵收缩 ``Tr(F_left F_right) = F_left[a,b] F_right[b,a]``。

    输入均形如 ``(...,Nc,Nc)``；输出形状 ``(...)``（每个格点一个复数/实数
    标量），用于拓扑荷密度的 ``Tr(F_{μν}F_{ρσ})`` 项。
    """
    backend = get_backend()
    return backend.einsum("...ab,...ba->...", left, right)


def clover_topological_charge_density(gauge, *, traceless=True):
    r"""返回逐格点 bare Clover 拓扑荷密度 ``q(x)``。

    使用 Euclidean 约定

    ``q(x) = 1/(32 pi^2) eps_{mu nu rho sigma}
    Tr[F_mu_nu(x) F_rho_sigma(x)]``，其中
    ``F_mu_nu = [-i/8 sum_four_plaquettes(P-P^dagger)]_traceless``。由于
    ``F`` 的反对称性，代码以等价的三项式实现：

    ``q = [Tr(F01 F23) - Tr(F02 F13) + Tr(F03 F12)]/(4 pi^2)``.

    返回形状 ``(Nt,Nz,Ny,Nx)``；这是逐点值，不是体积平均。这里的 q 已
    吸收格点单位 ``a^4`` 的无量纲离散约定，未乘物理 ``a^{-4}``，也不做
    流化、整数量子化或 ensemble 平均。默认 ``traceless=True`` 使用标准
    ``su(Nc)`` 场强；``False`` 仅用于复现历史未去迹 bare Clover 离散值。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组。
    traceless : bool, default True
        传给每次 ``clover_field_strength`` 的投影选项。

    Returns
    -------
    ndarray, shape (Nt,Nz,Ny,Nx)
        实数（由 ``density.real`` 后除以 ``4π²``）逐点拓扑荷密度。
        注意返回**不是**复数；中心/虚部在约定中应已消失，代码取实部。

    Notes
    -----
    * 公式展开：``ε_{0123}=+1`` 下
      ``ε_{μνρσ}Tr F_{μν}F_{ρσ}`` 的独立配对为
      ``(01,23)、(02,13)、(03,12)``，各出现 8 次（两两交换 + 反向），
      再除以 ``32π²`` 得 ``1/(4π²) [Tr F01F23 − Tr F02F13 + Tr F03F12]``。
    * 实现先算 ``f01,f23`` 并相加，再算 ``f02,f13`` 相减，最后 ``f03,f12``
      相加；每组用 ``del`` 释放前两项，降低峰值显存（每组仍是完整
      格点场张量）。
    * 若输入含非 SU(Nc) 链接或 ``traceless=False``，数值不再保证拓扑荷
      接近整数；本函数不自动整数量化。
    """
    gauge = _validate_gauge(gauge)
    traceless = _traceless_flag(traceless)

    f01 = clover_field_strength(gauge, 0, 1, traceless=traceless)
    f23 = clover_field_strength(gauge, 2, 3, traceless=traceless)
    density = _field_product_trace(f01, f23)
    del f01, f23

    f02 = clover_field_strength(gauge, 0, 2, traceless=traceless)
    f13 = clover_field_strength(gauge, 1, 3, traceless=traceless)
    density = density - _field_product_trace(f02, f13)
    del f02, f13

    f03 = clover_field_strength(gauge, 0, 3, traceless=traceless)
    f12 = clover_field_strength(gauge, 1, 2, traceless=traceless)
    density = density + _field_product_trace(f03, f12)

    backend = get_backend()
    # 取实部消去数值噪声中的虚部；除以 (4π²) 对应 ε 求和后的归一化。
    return density.real / (4.0 * backend.pi ** 2)


def clover_topological_charge(gauge, *, traceless=True):
    """返回总 bare Clover 拓扑荷 ``Q=sum_x q(x)``，不是体积平均。

    对 :func:`clover_topological_charge_density` 的逐点结果沿所有四个
    格点轴求和。输出为标量（通常 float64），代表整个组态/时间片上的
    总拓扑荷；若需要平均请用 ``clover_topological_charge_density_average``。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组（方向 0=x,1=y,2=z,3=t）。
    traceless : bool, default True
        是否使用无迹场强构造 q(x)；False 仅复刻历史未去迹值。

    Returns
    -------
    backend scalar
        ``Σ_x q(x)``（实数，通常 float64）；不经任何体积归一。

    Raises
    ------
    ValueError
        gauge/traceless 校验失败（来自密度函数）。

    Notes
    -----
    * 与 ``clover_topological_charge_density_average`` 的区别仅是
      ``sum`` 与 ``mean``；两者都基于未乘 ``a⁻⁴`` 的无量纲离散密度。
    * 返回值依赖活动后端（numpy/cupy/torch 标量）。
    """
    backend = get_backend()
    return backend.sum(clover_topological_charge_density(
        gauge, traceless=traceless))


def clover_topological_charge_density_average(gauge, *, traceless=True):
    """返回逐点 Clover 密度的体积平均 ``<q>_V=mean_x q(x)``。

    与总和 ``clover_topological_charge`` 不同，这里除以格点体积
    （若覆盖整个格点则为 ``Nt*Nz*Ny*Nx``），结果无量纲。
    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组。
    traceless : bool, default True
        是否使用无迹场强构造 q(x)。

    Returns
    -------
    backend scalar
        逐点 Topological charge 密度的算术平均（实数）。

    Raises
    ------
    ValueError
        gauge/traceless 校验失败。

    Notes
    -----
    ``mean`` 的轴为全部格点轴（由后端 ``mean`` 默认对所有轴归约）；
    不乘物理 ``a⁻⁴``/不做流化/量子化。
    """
    backend = get_backend()
    return backend.mean(clover_topological_charge_density(
        gauge, traceless=traceless))


def clover_topological_charge_average(gauge, *, traceless=True):
    """``clover_topological_charge_density_average`` 的明确兼容别名。

    语义是体积平均 ``<q>_V``，不是总和、也不是单点值；参数同该函数。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组。
    traceless : bool, default True
        是否使用无迹场强构造 q(x)。

    Returns
    -------
    backend scalar
        ``mean_x q(x)``。

    Raises
    ------
    ValueError
        gauge/traceless 校验失败。

    Notes
    -----
    仅为兼容旧命名保留；新代码优先用
    ``clover_topological_charge_density_average`` 以明确“密度平均”。
    """
    return clover_topological_charge_density_average(
        gauge, traceless=traceless)


# 常见短名保留清晰的一一语义：density 是逐点，charge 是总和。
topological_charge_density = clover_topological_charge_density
topological_charge = clover_topological_charge
total_topological_charge = clover_topological_charge
topological_charge_density_average = clover_topological_charge_density_average


__all__ = [
    "wilson_rectangle", "wilson_loop",
    "polyakov_loop", "polyakov_loop_average",
    "clover_field_strength",
    "clover_topological_charge_density", "clover_topological_charge",
    "clover_topological_charge_density_average",
    "clover_topological_charge_average",
    "topological_charge_density", "topological_charge",
    "total_topological_charge", "topological_charge_density_average",
]
