"""
参考 schema-v2 梯度流胶子 OPE（thin-link → Wilson flow → 多投影/多通道张量）
============================================================================

模块定位
--------
本模块实现参考生产链的 **schema-v2 梯度流胶子 OPE**：给定 thin-link
规范组态与流时间 τ（无量纲 ``t/a²``），先用四维 Wilson flow 流化，再
对同一流化场同时保存两种场强投影、两个通道、四个 z 取向与六个分量的
直线 Wilson 线 OPE，并附带可写 JSON 的元数据与严格校验/原子存取工具。
它与 ``_gluon_ope.py`` 的 docker legacy 单通道算符**保持隔离**：两者的
张量轴序、投影约定、数据容器（本模块返回 host NumPy/`.npy+.json`）和
验证契约均不同，不可混用。

物理背景与关键语义
------------------
1. **输入与流化**：``gradient_flow_gluon_ope`` 接收 thin-link 规范
   组态（不施加 HYP/Stout 涂抹；metadata 记
   ``input_scheme='thin_link_no_hyp_no_smear'``），调用
   ``pyqcd.renorm._gradient_flow.wilson_flow(gauge, tau=tau,
   eps=epsilon, n_steps=n_steps)``。τ 为无量纲 ``t/a²``（生产参考常用
   ``epsilon=0.01``）；``tau=0.0`` 时不流化（非法负 τ/ε 被拒绝）。
2. **场强**：每个 Lorentz 对用 legacy ``plaquette_clover`` 计算
   （有限格距、初始未去迹），再按投影分别保存：
   ``legacy_untraced``（原始 F）与 ``traceless``（逐点减
   ``Tr(F)I/Nc``）。两条投影必须同时保存（schema 固定顺序
   ``FIELD_PROJECTIONS``），便于检验投影效应/复现参考。
3. **直线 Wilson 线**：沿空间方向 ``z_dir``（默认 2=z）保存 ``+z`` 与
   ``−z`` 两个原始方向（各自用前后向 U/U† 链构造，周期边界）；每个
   方向先得到各分量的 ``(z,t)`` raw 数组，再线性组合出
   ``even_sum = plus + minus`` 与 ``odd_difference = plus - minus``。
4. **通道与分量**：``CHANNELS = ('unpolarized', 'helicity')``：
   - unpolarized 的第二插入与第一插入同场强（F·F）；
   - helicity 的第二插入为对偶 F̃（F·F̃）。
   三个横向原语（按 ``z_dir`` 循环指派）：
   ``ti = M_{t,i}``、``tj = M_{t,j}``、``ij = M_{i,j}``，其中
   ``i=(z_dir+1)%3, j=(z_dir+2)%3``（注意 z_dir=1 时 (i,j)=(2,0)，
   非升序；求和不依赖顺序但 raw 分量标签依赖）。分量定义为：
   * ``0 combined``：unpolarized 为 ``Mtiti − Mijij``；helicity 为
     ``Mtiti + Mijij``（**legacy ``T_H+S_H``**，不是物理 T−S！物理
     ``T−S`` 必须用 selector 显式选取）；
   * ``1 Mtiti = ti + tj``；
   * ``2 Mijij = 2·ij``；
   * ``3 ti``、``4 tj``、``5 ij``。
   其中 ``Mtiti``、``ti/tj/ij`` 各自已在 z=0 时为
   ``Σ_x Tr[F·F_second]``，z>0 时为直线 Wilson 线双场强收缩。
5. **输出张量**（host ``np.complex128``）轴序严格为 ``OPE_AXES``::

       (field_projection[2], channel[2], z_orientation[4],
        component[6], z[z_count], t[Nt])

   其中轴标签顺序：
   * field_projection: ``('legacy_untraced','traceless')``；
   * channel: ``('unpolarized','helicity')``；
   * z_orientation: ``('plus_z_raw','minus_z_raw','even_sum',
     'odd_difference')``；
   * component: ``('combined','Mtiti','Mijij','ti','tj','ij_single')``。
6. **有限流时间 bare observable**：本模块**不**包含 Z_R、混合、CS 核、
   LaMET/pseudo-PDF matching、NLO 匹配或连续极限外推；这些在
   ``pyqcd.renorm`` 后续层。helicity ``pol35`` 的复数相位需由 ratio
   统计层保留到最后再投影（selector 的 T±S 显式语义）。

公开 API 一览
-------------
=================================  ======================================
名称                                职责
=================================  ======================================
``flowed_gluon_ope(gauge, z_count, z_dir, field_projections)``
                                    对已流化规范场计算 schema-v2 OPE（不流化）
``gradient_flow_gluon_ope(gauge, tau, epsilon, ...)``
                                    thin-link → Wilson flow → OPE + metadata
``validate_gradient_flow_gluon_ope(data, metadata, ...)``
                                    校验 schema/标签/形状/有限性/群统计/
                                    线性恒等式/可选 conf_id/tau/epsilon
``select_gradient_flow_gluon_component(data, ...)``
                                    按投影/通道/取向/分量选 (z,t) 通道
``save_gradient_flow_gluon_ope(base, data, metadata)``
                                    原子保存配对 base.npy + base.json
``load_gradient_flow_gluon_ope(base, validate=True)``
                                    读取配对 artifact 并可选校验
=================================  ======================================

模块级常量
----------
* ``OPE_SCHEMA = 'gradient_flow_gluon_ope_v2'``：元数据 schema 版本；
* ``OPE_STATUS = 'flowed_bare_ope_observable'``：状态标签（明确是流化
  后裸观测量，非重整化物理结果）；
* ``FIELD_PROJECTIONS``/``CHANNELS``/``ORIENTATIONS``/``COMPONENTS``
  /``OPE_AXES``：输出轴标签闭集；
* ``_PAIRS``：6 个独立 Lorentz 对 ``(mu,nu), mu<nu``（场强计算用）。

上下游与调用方
--------------
* 上游：``pyqcd.tools._backend``（数组计算）、``._gluon_ope``
  （``plaquette_clover``/``compute_dual_field_strength``）、
  ``pyqcd.renorm._gradient_flow``（延迟导入 ``wilson_flow``/
  ``wilson_action_density``）。
* 下游：``pyqcd.operator.__init__`` 以 ``GRADIENT_FLOW_*`` 别名重导出
  常量与函数；``pyqcd.pipeline`` 的梯度流 OPE 步调用
  ``gradient_flow_gluon_ope`` 并保存 artifact；``pyqcd.analysis``/
  ``renorm`` 读取 ``.npy/.json`` 后按 selector 选通道做比值/重整化；
  ``pyqcd.testing`` 契约验证 schema 恒等式与存取。
* 数据流：gauge（活动后端数组）→ 计算 → host complex128 数组
  ``(2,2,4,6,z,t)`` + JSON metadata；磁盘可存为 ``base.npy`` 与
  ``base.json``（原子替换）。``flowed_gluon_ope`` 同样返回 host NumPy
  （经 ``_to_numpy``/``np.empty`` 汇集），不留在 GPU 后端。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.operator import (
        gradient_flow_gluon_ope, validate_gradient_flow_gluon_ope,
        select_gradient_flow_gluon_component, save_gradient_flow_gluon_ope,
    )
    data, meta = gradient_flow_gluon_ope(
        U, tau=1.0, epsilon=0.01, z_count=8, z_dir=2, conf_id="6250")
    validate_gradient_flow_gluon_ope(data, meta, conf_id="6250",
                                     tau=1.0, epsilon=0.01)
    ch = select_gradient_flow_gluon_component(
        data, field_projection="traceless", channel="unpolarized",
        orientation="even_sum", component="combined")   # (z,t)
    save_gradient_flow_gluon_ope("ope/conf6250_tau1", data, meta)

    # 仅对已流化场计算，不重复流化
    data2, meta2 = gradient_flow_gluon_ope(U, tau=0.0)  # 或 flowed_gluon_ope

注意事项与边界
--------------
1. 输出是 **host NumPy**：``flowed_gluon_ope`` 用 ``np.empty``/``_to_numpy``
   汇集；``gradient_flow_gluon_ope`` 的 ``data`` 也是 host 数组，而
   metadata 中 ``raw_gauge_stats``/``flowed_gauge_stats`` 为 Python
   float/普通 dict，可 JSON 序列化。
2. ``field_projections`` 必须严格等于 ``FIELD_PROJECTIONS``（两种投影
   同时按固定顺序保存）；``flowed_gluon_ope`` 显式拒绝自定义/缺项/
   重复/顺序不同，不是可自由裁剪的 selector（裁剪用
   ``select_gradient_flow_gluon_component``）。
3. ``z_count`` 省略时解析为沿 ``z_dir`` 的完整周期长度
   ``gauge.shape[3-z_dir]``；metadata 记录解析后的实际 z 数量
   （``resolved_z_count = data.shape[4]``），而不是调用方的 None。
4. helicity 的 ``combined`` 是 legacy ``T_H + S_H``（``Mtiti+Mijij``）；
   物理目标 ``(Mtiti − Mijij)_odd`` 必须显式用 selector 的
   ``component='helicity_physical_T_minus_S'``（或
   ``'helicity_diagnostic_T_plus_S'``），否则直接取 helicity combined
   会报错。不要把 legacy 加号误当物理定义。
5. ``validate_gradient_flow_gluon_ope`` 要求 ``data`` 为 host
   complex128、``metadata`` 含 schema/status/axes/axis_labels/shape/
   raw_gauge_stats/flowed_gauge_stats 等键；校验项包含
   ``z0_direction_limit``（z=0 时 plus 与 minus raw 相等）、
   ``even/odd`` 定义、``odd_z0_zero``、``Mtiti/Mijij`` 组合、
   ``unpolarized_combined``（差）、``helicity_combined``（和）、
   raw/flowed 群统计阈值（raw<5e-5、flowed<5e-4 幺正性/行列式偏差）、
   流化后 plaquette 不下降（允许 1e-7 容差）等。
6. 元数据 ``smoothing_radius_over_a = sqrt(8·tau)`` 是流化平滑半径
   （格距单位）的参考量；``n_steps`` 为用户参数或
   ``ceil(tau/epsilon)``（tau=0 → 0）。``epsilon`` 只控制积分步长，
   不改变物理 τ 标度。
7. 读取/保存：``save`` 先校验后写临时文件再 ``os.replace``，写入
   ``np.save(..., allow_pickle=False)`` 与 JSON（indent=2, sort_keys,
   末尾换行）；失败时清理临时文件。``load`` 要求两个文件都存在，
   ``np.load(..., allow_pickle=False)`` 且可选用严格校验。
8. 本模块不执行任何重整化/匹配/外推；``status`` 固定
   ``flowed_bare_ope_observable`` 以提醒下游。
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np

from ..tools._backend import get_backend
from ._gluon_ope import compute_dual_field_strength, plaquette_clover


# schema-v2 版本/状态标识：保存进 metadata，validate 严格比对。
OPE_SCHEMA = "gradient_flow_gluon_ope_v2"
OPE_STATUS = "flowed_bare_ope_observable"
# 输出六轴（顺序即数组轴序）的标签闭集；shape 固定为 (2,2,4,6,z,t)。
FIELD_PROJECTIONS = ("legacy_untraced", "traceless")
# 通道：unpolarized = F·F；helicity = F·F̃（对偶插入）。
CHANNELS = ("unpolarized", "helicity")
# z_orientation：两个 raw 方向 + 其偶/奇线性组合（even=plus+minus, odd=plus-minus）。
ORIENTATIONS = ("plus_z_raw", "minus_z_raw", "even_sum", "odd_difference")
# component 轴：combined 在 unpolarized 为 Mtiti-Mijij、helicity 为 Mtiti+Mijij；
# Mtiti=ti+tj，Mijij=2*ij，后三项为原始横向分量。
COMPONENTS = ("combined", "Mtiti", "Mijij", "ti", "tj", "ij_single")
# 输出数组轴名（由 flowed_gluon_ope 的 np.empty 形状直接对应）。
OPE_AXES = ("field_projection", "channel", "z_orientation",
            "component", "z", "t")

# 6 个独立 Lorentz 对 canonical (mu<nu)：场强/对偶字典只按此集合计算。
_PAIRS = tuple(
    (mu, nu) for mu in range(4) for nu in range(mu + 1, 4)
)


def _to_numpy(value):
    """将 NumPy/CuPy/Torch 后端数组显式转回主机 NumPy（host copy）。

    转换顺序：
    1. 有 ``detach`` 方法（Torch Tensor）→ ``detach().cpu().numpy()``；
       这避免梯度图并保证返回的 host numpy 可独立持有；
    2. 当前后端适配层提供 ``asnumpy`` → 调用之（CuPy 走官方 D2H）；
    3. 数组自身有 ``.get()``（CuPy/适配对象）→ 调用之；
    4. 否则 ``np.asarray(value)``（NumPy 输入零拷贝/按需转换）。
    仅用于把最终 ``(z,t)`` 结果、诊断统计搬回 host，不用于搬运整个
    规范场到 CPU（除 ``_gauge_stats`` 的小统计路径）。
    """
    detach = getattr(value, "detach", None)
    if detach is not None:
        return value.detach().cpu().numpy()
    asnumpy = getattr(get_backend(), "asnumpy", None)
    if asnumpy is not None:
        return asnumpy(value)
    getter = getattr(value, "get", None)
    if getter is not None:
        return getter()
    return np.asarray(value)


def _validate_gauge(gauge):
    """校验统一 tzyx 规范场布局、正格点长度与复数 dtype，并适配活动后端。

    校验项（失败抛 ``ValueError``）：
    1. 输入有 7 维形状 ``(Nt,Nz,Ny,Nx,4,Nc,Nc)``；
    2. 第 4 轴长度 4，最后两轴相等（Nc 未要求正数；实际物理上按
       SU(3) 使用，非法 Nc 会在后续 Clover/收缩阶段才出错）；
    3. 前四个格点长度均 >0；
    4. 经 ``backend.asarray`` 转换后 dtype 必须为 ``complex64`` 或
       ``complex128``（Torch 比较 ``torch.complex64/128``；其他后端经
       ``np.dtype`` 比较）。注意本校验**不接受 float 实数组**（与
       ``gauge._validate_gauge`` 的 float 白名单不同）。

    Returns
    -------
    backend array
        适配到当前活动后端、形状相同的规范链接数组。
    """
    shape = getattr(gauge, "shape", None)
    if shape is None or len(shape) != 7:
        raise ValueError(
            "gauge 必须具有形状 (Nt,Nz,Ny,Nx,4,Nc,Nc)，"
            f"收到 {shape!r}")
    if tuple(shape[4:5]) != (4,) or shape[5] != shape[6]:
        raise ValueError(
            "gauge 必须具有形状 (Nt,Nz,Ny,Nx,4,Nc,Nc)，"
            f"收到 {tuple(shape)!r}")
    if any(int(length) <= 0 for length in shape[:4]):
        raise ValueError("gauge 的四个格点长度必须为正")
    backend = get_backend()
    array = backend.asarray(gauge)
    torch = getattr(backend, "torch", None)
    if torch is not None:
        allowed = (torch.complex64, torch.complex128)
        valid_dtype = array.dtype in allowed
    else:
        valid_dtype = np.dtype(array.dtype) in (
            np.dtype("complex64"), np.dtype("complex128")
        )
    if not valid_dtype:
        raise ValueError("gauge dtype 必须是 complex64 或 complex128")
    return array


def _nonnegative_int(name, value, minimum=0):
    """校验非 bool 整数且 ``>= minimum``，返回 Python int。

    拒绝 ``bool``/``np.bool_``（尽管 bool 是 int 子类）与非整数类型；
    失败抛 ``ValueError``，消息含参数名与收到的值。
    """
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))):
        raise ValueError(f"{name} 必须是非布尔整数")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}")
    return value


def _spatial_direction(name, value):
    """校验空间方向标签：非 bool 整数且 0=x,1=y,2=z（拒绝 3=t）。"""
    value = _nonnegative_int(name, value)
    if value > 2:
        raise ValueError(f"{name} 必须是空间方向 0=x, 1=y, 2=z")
    return value


def _finite_real(name, value):
    """校验有限实标量（非 bool、int/float/numpy 整数浮点），返回 Python float。

    排除 bool、复数、字符串、None；转 float 后不是有限值（NaN/inf）
    也抛 ``ValueError``。用于 ``tau``/``epsilon`` 等流化参数。
    """
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise ValueError(f"{name} 必须是有限实标量")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} 必须是有限实标量")
    return value


def _canonical_pair(mu, nu):
    """返回无序 Lorentz 对的 canonical 键 ``(min(mu,nu), max(mu,nu))``。

    本文件内部假定调用方已保证方向合法（0..3 且不同）；因此不做
    范围校验，只做排序规范化（用于按 ``_PAIRS`` 的 mu<nu 字典取值）。
    """
    return (mu, nu) if mu < nu else (nu, mu)


def _ordered_field(fields, mu, nu):
    """从 canonical 场强字典取有序场强 ``F_{mu nu}``（含反对称符号）。

    ``fields`` 仅存 ``mu<nu`` 的键；若请求方向为降序（``mu>nu``），
    返回 ``−F_{nu mu}``；键缺失会抛 ``KeyError``。
    """
    field = fields[_canonical_pair(mu, nu)]
    return field if mu < nu else -field


def _traceless_field(field):
    """逐点去除有限格距 Clover 的单位阵分量 ``F − Tr(F)·I/Nc``。

    对最后两轴为颜色矩阵的批量场张量，取每点迹（einsum ``...aa->...``）
    除以 ``float(nc)``，构造同后端/dtype 的 ``backend.eye(nc)`` 单位阵，
    广播相减。返回新的无迹场强（不修改输入）。用于 schema-v2 的
    ``traceless`` 投影（与 ``legacy_untraced`` 原始 F 并列保存）。
    """
    backend = get_backend()
    nc = int(field.shape[-1])
    trace = backend.einsum("...aa->...", field)
    identity = backend.eye(nc, dtype=field.dtype)
    return field - (trace / float(nc))[..., None, None] * identity


def _field_dictionary(gauge, field_projection):
    """按指定投影计算全部 6 个独立 Lorentz 对的场强字典。

    Parameters
    ----------
    gauge : backend array, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组。
    field_projection : str
        必须为 ``FIELD_PROJECTIONS`` 成员：``'legacy_untraced'`` 保留
        ``plaquette_clover`` 原始场强；``'traceless'`` 再逐点减去迹。

    Returns
    -------
    dict
        ``{ (mu,nu): F }``，键为 ``_PAIRS`` 的 6 个 canonical 对
        （0≤mu<nu≤3），值为同后端/形状的场强数组。

    Raises
    ------
    ValueError
        ``field_projection`` 不在 ``FIELD_PROJECTIONS`` 中。
    """
    if field_projection not in FIELD_PROJECTIONS:
        raise ValueError(
            f"field_projection 必须是 {FIELD_PROJECTIONS!r} 中的字符串")
    fields = {}
    for pair in _PAIRS:
        # 先算 legacy 未去迹 Clover F，再按需做无迹投影（不修改原字段）。
        field = plaquette_clover(gauge, *pair)
        if field_projection == "traceless":
            field = _traceless_field(field)
        fields[pair] = field
    return fields


def _dual(fields, mu, nu):
    """由 canonical 场强字典构造对偶场强 ``F̃_{mu nu}``；失败抛 ValueError。"""
    dual = compute_dual_field_strength(fields, mu, nu)
    if dual is None:
        raise ValueError(f"无法构造 Ftilde_{mu}{nu}")
    return dual


def _spatial_sum_time(matrix):
    """对 ``(t,z,y,x,color,color)`` 矩阵场取颜色迹并作空间和，返回 host ``(t,)``。

    先用 einsum ``...aa->...`` 对最后两色轴取迹得 ``(t,z,y,x)``，再用
    ``backend.sum(trace, axis=(1,2,3))`` 对三个空间轴求和得 ``(t,)``，
    最后 ``_to_numpy`` 转成主机 NumPy 一维数组（dtype 通常 complex128）。
    """
    backend = get_backend()
    trace = backend.einsum("...aa->...", matrix)
    return _to_numpy(backend.sum(trace, axis=(1, 2, 3)))


def _straight_bilocal(gauge, first, second, z_dir, z_count, direction):
    """计算一对有序场强的直线双局域量 ``M(z,t)``（+z 或 −z Wilson 线）。

    对每个 ``z=0..z_count−1`` 在活动后端上构造::

        direction=+1: Σ_x Tr[ first(x+z·ẑ) U†(x+z→x) second(x) U(x→x+z) ]
        direction=−1: Σ_x Tr[ first(x−z·ẑ) U(x−z→x) second(x) U†(x→x−z) ]

    再对空间格点求和得到 ``(z_count, Nt)`` 的 host complex128 数组。

    Parameters
    ----------
    gauge : backend array, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组；仅使用 ``gauge[..., z_dir, :, :]``。
    first, second : backend array, shape (Nt,Nz,Ny,Nx,Nc,Nc)
        有序场强张量（可为 F 或 F̃；若 ``first`` 反向由
        ``_ordered_field`` 处理）。
    z_dir : int
        空间路径方向标签 0=x,1=y,2=z（调用方已校验）。
    z_count : int
        要计算的 z 切片个数（≥1，调用方已校验 ≤ 周期长度）。
    direction : int
        +1 或 −1（函数内部只区分 ``>0`` 与其他；调用方传 ±1）。

    Returns
    -------
    np.ndarray, shape (z_count, Nt), dtype complex128
        host NumPy 数组；每行 z 为空间求和后的复数值。

    Notes
    -----
    * ``axis = 3 − z_dir``；``links = gauge[..., z_dir, :, :]``。
    * ``z=0`` 无 Wilson 线：``contracted = first @ second``。
    * ``direction>0``：``roll(first,-z)`` 取 x+z；回程乘
      ``U†``（``swapaxes(conj(link),-1,-2)``，交换最后两色轴），步序
      ``roll(links, -(z-1-step))``；插入 second 后乘正向
      ``roll(links, -step)``。
    * ``direction<0``：``roll(first,+z)`` 取 x−z；先正向 U
      （``roll(links, z-step)``），插 second，再乘 U†
      （``roll(links, step+1)``）。
    * 每步得到完整格点场后再做迹/空间和并转 host，因此无 ``(z_count,Nt)``
      规模的后端大数组，只有最终 host 小结果。
    """
    backend = get_backend()
    axis = 3 - z_dir
    links = gauge[..., z_dir, :, :]
    result = np.empty((z_count, int(gauge.shape[0])), dtype=np.complex128)
    for z in range(z_count):
        if z == 0:
            # z=0：无 Wilson 线，直接 F(x)·F̃/F(x)。
            contracted = backend.matmul(first, second)
        elif direction > 0:
            # F(x+z) U^dagger(x+z,x) F(0) U(x,x+z).
            # roll(-z) 使结果[x]=first[x+z]；回程 U† 从 x+z 走到 x，
            # 位置序列 x+z-1 ... x（roll 位移 -(z-1-step)）。
            contracted = backend.roll(first, -z, axis=axis)
            for step in range(z):
                link = backend.roll(
                    links, -(z - 1 - step), axis=axis)
                contracted = backend.matmul(
                    contracted,
                    backend.swapaxes(backend.conj(link), -1, -2))
            contracted = backend.matmul(contracted, second)
            # 正向 U 从 x 走到 x+z：位置 x ... x+z-1（roll 位移 -step）。
            for step in range(z):
                contracted = backend.matmul(
                    contracted, backend.roll(links, -step, axis=axis))
        else:
            # F(x-z) U(x-z,x) F(0) U^dagger(x,x-z).
            # roll(+z) 使结果[x]=first[x-z]；正向 U 从 x-z 走到 x，
            # 位置序列 x-z ... x-1（roll 位移 z-step）。
            contracted = backend.roll(first, z, axis=axis)
            for step in range(z):
                link = backend.roll(links, z - step, axis=axis)
                contracted = backend.matmul(contracted, link)
            contracted = backend.matmul(contracted, second)
            # 回程 U† 从 x 回到 x-z：位置 x-1 ... x-z（roll 位移 step+1）。
            for step in range(z):
                link = backend.roll(links, step + 1, axis=axis)
                contracted = backend.matmul(
                    contracted,
                    backend.swapaxes(backend.conj(link), -1, -2))
        result[z] = _spatial_sum_time(contracted)
    return result


def _component_set(gauge, fields, channel, z_dir, z_count):
    """计算单通道、单投影下 6 个分量 × 2 个 z 原始方向的数组。

    对横向循环指标 ``i=(z_dir+1)%3``、``j=(z_dir+2)%3`` 构造三个原语
    ``ti=M_{t,i}``、``tj=M_{t,j}``、``ij=M_{i,j}``（每个含 ``+z/−z``
    两 raw 方向，形状 ``(2,z_count,Nt)``），再线性组合:
    ``Mtiti = ti + tj``、``Mijij = 2*ij``，
    ``combined = Mtiti − Mijij``（unpolarized）或
    ``Mtiti + Mijij``（helicity：legacy T_H + S_H，**非**物理 T−S）。

    返回 ``np.stack((combined, Mtiti, Mijij, ti, tj, ij), axis=1)``，
    形状 ``(2, 6, z_count, Nt)``：轴 0 为 z 原始方向（+,-），轴 1 为
    6 分量（顺序同 ``COMPONENTS``），后两轴为 (z,t)。

    Parameters
    ----------
    gauge : backend array
        当前（流化后）规范链接数组。
    fields : dict
        该投影的 6 对 canonical 场强字典（见 ``_field_dictionary``）。
    channel : str
        ``'unpolarized'``（F·F）或 ``'helicity'``（F·F̃）。
    z_dir : int
        空间方向 0/1/2；循环指派 (i,j) 依赖它（见 Notes）。
    z_count : int
        保存的 z 切片数。

    Returns
    -------
    np.ndarray, shape (2, 6, z_count, Nt), dtype complex128
        两条 z 原始方向的 6 分量 ``(z,t)`` 数据；注意这是 host NumPy
        （``_straight_bilocal`` 返回 host，np.stack 保持 host）。
    """
    # Keep the reference cyclic assignment.  For z_dir=1 this is (i,j)=(2,0),
    # not the ascending (0,2); the sum is invariant but the raw direction
    # component labels are not.
    # i,j 由 z_dir 循环决定：z_dir=0→(1,2)，1→(2,0)，2→(0,1)。
    i, j = (z_dir + 1) % 3, (z_dir + 2) % 3
    use_dual = channel == "helicity"

    def primitive(mu, nu):
        """单个 Lorentz 对的 ±z 直线双局域量，形状 (2,z_count,Nt)。"""
        first = _ordered_field(fields, mu, nu)
        # helicity 通道第二插入用对偶 F̃；unpolarized 用同一个 F。
        second = _dual(fields, mu, nu) if use_dual else first
        plus = _straight_bilocal(gauge, first, second, z_dir, z_count, +1)
        minus = _straight_bilocal(gauge, first, second, z_dir, z_count, -1)
        return np.stack((plus, minus), axis=0)

    ti = primitive(3, i)
    tj = primitive(3, j)
    ij = primitive(i, j)
    # 横向求和：M_{t i}+M_{t j}；以及 2 M_{i j}（对应非极化 transverse 组合）。
    mtiti = ti + tj
    mijij = 2.0 * ij
    # unpolarized 取 T−S；helicity legacy combined 取 T+S（非物理 T−S！）。
    combined = (
        mtiti - mijij if channel == "unpolarized"
        else mtiti + mijij
    )
    # 轴 1 依次：combined, Mtiti, Mijij, ti, tj, ij；轴 0 保持 (+,-) 方向。
    return np.stack(
        (combined, mtiti, mijij, ti, tj, ij), axis=1
    )


def flowed_gluon_ope(gauge, z_count=None, z_dir=2,
                     field_projections=FIELD_PROJECTIONS):
    """在**已给定（通常已流化）**规范场上计算参考 schema-v2 OPE，不执行流化。

    这是纯计算内核：输入规范链接数组，输出完整的六轴 schema-v2 张量。
    它不做 Wilson flow（流化请用 ``gradient_flow_gluon_ope`` 或先自行
    流化后传入本函数）。计算流程：对两种场投影分别构造 6 对场强字典，
    再对两个通道分别用 ``_component_set`` 计算 ``(2,6,z,t)`` raw/组合
    分量，最后填满 ``(2,2,4,6,z_count,Nt)`` 输出。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        （流化后的）规范链接数组，dtype 必须 complex64/128，经
        ``_validate_gauge`` 转活动后端。
    z_count : int or None, default None
        保存的 ``z/a=0..z_count−1`` 数量，必须为 ≥1 的整数且不超过
        ``z_dir`` 方向周期长度 ``gauge.shape[3-z_dir]``；None 时取
        完整周期长度 ``extent``。
    z_dir : int, default 2
        直线 Wilson 线方向：0=x,1=y,2=z（3=t 非法）。
    field_projections : tuple/list of str, default ``FIELD_PROJECTIONS``
        场强投影序列。**硬约束**：必须非空、无重复、每项属于
        ``('legacy_untraced','traceless')``，且必须严格等于
        ``FIELD_PROJECTIONS``（顺序也固定），以便 schema 同时保存两种
        投影；否则逐项抛 ``ValueError``。

    Returns
    -------
    np.ndarray, shape (2, 2, 4, 6, z_count, Nt), dtype complex128
        host NumPy 数组，轴顺序严格为 ``OPE_AXES``：
        ``(field_projection, channel, z_orientation, component, z, t)``。
        轴标签顺序为 ``FIELD_PROJECTIONS``、``CHANNELS``、
        ``ORIENTATIONS``、``COMPONENTS``。

    Raises
    ------
    ValueError
        gauge 布局/dtype 非法；z_dir 非空间方向；z_count 非法或超过周期
        长度；field_projections 为空/重复/含未知项/顺序不等于常量时。

    Notes
    -----
    * ``z_orientation`` 填充规则（``raw = _component_set(...)`` 形状
      ``(2,6,z,t)``）::

          output[ip,ic,0] = raw[0]            # plus_z_raw
          output[ip,ic,1] = raw[1]            # minus_z_raw
          output[ip,ic,2] = raw[0] + raw[1]   # even_sum
          output[ip,ic,3] = raw[0] - raw[1]   # odd_difference

    * 每换一个投影（ip）都重新调用 ``_field_dictionary`` 计算 6 对
      场强：虽然 ``traceless`` 可视为在 legacy 结果上逐点投影，实现
      并未跨投影复用，两个投影会各触发一次 ``plaquette_clover`` 计算
      （实现现状；优化时需保持逐位一致）。
    * 输出为 host complex128；内部 ``_component_set``/``_straight_bilocal``
      已先行转 host 小数组，因此大张量主要在活动后端上逐 z 步骤产生
      并即时做迹/空间和。
    * helicity 的 ``combined`` 分量是 legacy ``Mtiti + Mijij``，非物理
      T−S；读取需用 ``select_gradient_flow_gluon_component`` 显式选择。
    """
    gauge = _validate_gauge(gauge)
    z_dir = _spatial_direction("z_dir", z_dir)
    # z_dir 对应坐标轴 3-z_dir；extent 是该空间方向的周期长度。
    extent = int(gauge.shape[3 - z_dir])
    if z_count is None:
        z_count = extent
    z_count = _nonnegative_int("z_count", z_count, minimum=1)
    if z_count > extent:
        raise ValueError(
            f"z_count={z_count} 超过 z_dir={z_dir} 的周期长度 {extent}")
    projections = tuple(field_projections)
    if not projections:
        raise ValueError("field_projections 不能为空")
    if len(set(projections)) != len(projections):
        raise ValueError("field_projections 不得重复")
    if any(value not in FIELD_PROJECTIONS for value in projections):
        raise ValueError(
            f"field_projections 只能来自 {FIELD_PROJECTIONS!r}")
    if projections != FIELD_PROJECTIONS:
        raise ValueError(
            "参考 schema-v2 必须按 "
            f"{FIELD_PROJECTIONS!r} 同时保存两个 field projection")

    nt = int(gauge.shape[0])
    # 输出为 host complex128：(投影, 通道, 4取向, 6分量, z, t)。
    output = np.empty(
        (len(projections), len(CHANNELS), len(ORIENTATIONS),
         len(COMPONENTS), z_count, nt),
        dtype=np.complex128,
    )
    for ip, projection in enumerate(projections):
        fields = _field_dictionary(gauge, projection)
        for ic, channel in enumerate(CHANNELS):
            raw = _component_set(gauge, fields, channel, z_dir, z_count)
            # raw 形状 (2,6,z,t)：轴0为 (+z, -z) 原始方向，轴1为6分量。
            output[ip, ic, 0] = raw[0]            # plus_z_raw
            output[ip, ic, 1] = raw[1]            # minus_z_raw
            output[ip, ic, 2] = raw[0] + raw[1]   # even_sum
            output[ip, ic, 3] = raw[0] - raw[1]   # odd_difference
    return output


def _gauge_stats(gauge):
    """生成与参考 v5 metadata 对齐的规范场诊断（有限性/幺正性/plaquette）。

    先把 gauge 转 host NumPy，重塑为 ``(-1,Nc,Nc)`` 链接列表：
    * ``max_unitarity_frobenius = max_l ||U_l U_l† − I||_F``（每条链接
      的 Frobenius 偏差取最大）；
    * ``max_abs_det_minus_1 = max_l |det(U_l) − 1|``；
    * ``plaquette = 1 − mean(wilson_action_density(gauge))``，其中
      ``wilson_action_density`` 从 ``pyqcd.renorm._gradient_flow`` 延迟
      导入（返回逐 plaquette 作用量密度），这里取其平均得到平均
      plaquette 值（注意调用传入的是原始后端 ``gauge``，不是 host 视图）。

    Returns
    -------
    dict[str, float]
        三个键 ``'plaquette'``、``'max_unitarity_frobenius'``、
        ``'max_abs_det_minus_1'``，均为 Python float，可直接 JSON 序列化。
    该统计供 ``gradient_flow_gluon_ope`` 记录 raw/flowed 两套值，并由
    ``validate_gradient_flow_gluon_ope`` 做阈值/非下降检查。
    """
    array = _to_numpy(gauge)
    nc = int(array.shape[-1])
    links = array.reshape((-1, nc, nc))
    identity = np.eye(nc, dtype=array.dtype)
    # U U† - I 的逐链接 Frobenius 范数（最后两轴收缩）。
    unitary_error = np.linalg.norm(
        links @ np.swapaxes(links.conj(), -1, -2) - identity,
        axis=(-2, -1),
    )
    determinants = np.linalg.det(links)
    from ..renorm._gradient_flow import wilson_action_density

    # 作用量密度逐 plaquette 求均值，plaquette = 1 − <density>。
    density = np.asarray(_to_numpy(wilson_action_density(gauge)), dtype=float)
    return {
        "plaquette": float(1.0 - np.mean(density)),
        "max_unitarity_frobenius": float(np.max(unitary_error)),
        "max_abs_det_minus_1": float(np.max(np.abs(determinants - 1.0))),
    }


def gradient_flow_gluon_ope(gauge, tau, epsilon=0.01, z_count=None,
                            z_dir=2, conf_id=None, n_steps=None,
                            field_projections=FIELD_PROJECTIONS):
    """thin-link gauge → Wilson flow → schema-v2 OPE，并生成 JSON 元数据。

    物理流程：
    1. 校验输入 gauge/tau/epsilon/n_steps；
    2. 记录流化前规范场统计 ``raw_gauge_stats``；
    3. 调用 ``pyqcd.renorm._gradient_flow.wilson_flow(gauge, tau=tau,
       eps=epsilon, n_steps=n_steps)`` 做四维 Wilson flow（RK3）；
    4. 记录流化后统计并计算完整 schema-v2 OPE（见 ``flowed_gluon_ope``）；
    5. 组装可直接 JSON 序列化的 metadata（含流参数、算符定义、轴标签、
       形状/dtype、未执行项列表）。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        thin-link 规范链接（通常不施加 HYP/Stout；dtype complex64/128）。
    tau : float
        无量纲流时间 ``t/a²``，必须为有限实数且 ≥0；τ=0 不流化（但
        仍走 wilson_flow 调用，metadata effective_steps=0）。
        生产参考常用 τ=1,2,3 等（直接对应格距平方单位）。
    epsilon : float, default 0.01
        流方程积分步长（有限实数 >0）。metadata 记录该值并参与
        ``step_size = tau/effective_steps`` 计算。
    z_count : int or None, default None
        保存的 z 切片数；None 由 ``[3-z_dir]`` 周期长度解析。
    z_dir : int, default 2
        直线 Wilson 线方向 0=x,1=y,2=z。
    conf_id : any or None, default None
        组态标识；metadata 中转为 ``str(conf_id)`` 或保持 None。
    n_steps : int or None, default None
        显式流化步数；None 时由 ``wilson_flow`` 内部按 epsilon 决定。
        若提供，必须为 ≥1 非 bool 整数，且实际步长
        ``tau/n_steps <= epsilon``（否则抛 ``ValueError``）。
    field_projections : tuple, default ``FIELD_PROJECTIONS``
        透传给 ``flowed_gluon_ope``，必须严格等于默认两种投影。

    Returns
    -------
    data : np.ndarray, shape (2,2,4,6,z_count,Nt)
        host complex128 schema-v2 OPE 张量（同 ``flowed_gluon_ope``）。
    metadata : dict
        JSON 可序列化元数据，键包括：
        ``schema``（``gradient_flow_gluon_ope_v2``）、``status``
        （``flowed_bare_ope_observable``）、``conf_id``、``input_scheme``、
        ``flow``（tau_t_over_a2, epsilon, n_steps, step_size,
        smoothing_radius_over_a=sqrt(8τ)）、``operator``（z_dir,
        z_values_a, field_strength, dual, wilson_line）、``axes``、
        ``axis_labels``、``shape``、``dtype``、``raw_gauge_stats``、
        ``flowed_gauge_stats``、``not_applied``。

    Raises
    ------
    ValueError
        gauge 非法；tau<0/tau 非有限；epsilon<=0/非有限；n_steps 非法或
        使步长超过 epsilon；z_count/z_dir/field_projections 非法
        （由子调用抛出）。

    Notes
    -----
    * ``effective_steps`` 仅用于元数据：tau==0 时为 0；否则若给了
      n_steps 用 n_steps，否则用 ``ceil(tau/epsilon)``。它可能与
      ``wilson_flow`` 内部实际步数选择略有差异（当内部采用不同
      取整/自适应策略时），metadata 只是参考记录；步长
      ``step_size=None`` 当 effective_steps==0，否则 tau/effective_steps。
    * ``resolved_z_count = data.shape[4]``：metadata 记录解析后的实际
      z 数而非调用方 None。
    * ``raw_stats``/``flowed_stats`` 都通过 ``_gauge_stats`` 计算
      （非流化输入/输出），并在 validate 中参与阈值检查。
    * ``wilson_flow`` 参数签名以 ``pyqcd.renorm._gradient_flow`` 为准；
      本模块不复制流方程实现。
    * ``not_applied`` 显式列出未执行步骤：renormalization、
      zero_flow_time_extrapolation、gluon_quark_mixing、
      LaMET_or_pseudoPDF_matching、continuum_extrapolation。
    """
    gauge = _validate_gauge(gauge)
    tau = _finite_real("tau", tau)
    epsilon = _finite_real("epsilon", epsilon)
    if tau < 0.0:
        raise ValueError("tau 必须非负")
    if epsilon <= 0.0:
        raise ValueError("epsilon 必须为正")
    if n_steps is not None:
        n_steps = _nonnegative_int("n_steps", n_steps, minimum=1)
        if tau / n_steps > epsilon:
            raise ValueError(
                f"n_steps={n_steps} 使实际步长 {tau / n_steps:g} "
                f"超过 epsilon={epsilon:g}")

    # 流化前群统计（plaquette/幺正性/行列式）用于 metadata 与后验校验。
    raw_stats = _gauge_stats(gauge)
    from ..renorm._gradient_flow import wilson_flow

    # 四维 Wilson flow：tau 是无量纲 t/a²，eps 为积分步长控制。
    flowed = wilson_flow(
        gauge, tau=tau, eps=epsilon, n_steps=n_steps
    )
    flowed_stats = _gauge_stats(flowed)
    data = flowed_gluon_ope(
        flowed, z_count=z_count, z_dir=z_dir,
        field_projections=field_projections,
    )
    # metadata 用的有效步数：tau=0 记 0；显式 n_steps 优先，否则 ceil(tau/eps)。
    effective_steps = (
        0 if tau == 0.0
        else (n_steps if n_steps is not None else int(np.ceil(tau / epsilon)))
    )
    # ``flowed_gluon_ope`` resolves ``z_count=None`` to the full periodic
    # extent.  Metadata must record that resolved extent rather than the
    # caller's sentinel value.
    resolved_z_count = int(data.shape[4])
    metadata = {
        "schema": OPE_SCHEMA,
        "status": OPE_STATUS,
        "conf_id": None if conf_id is None else str(conf_id),
        "input_scheme": "thin_link_no_hyp_no_smear",
        "flow": {
            "tau_t_over_a2": tau,
            "epsilon": epsilon,
            "n_steps": effective_steps,
            "step_size": (
                None if effective_steps == 0
                else float(tau / effective_steps)
            ),
            "smoothing_radius_over_a": float(np.sqrt(8.0 * tau)),
        },
        "operator": {
            "z_dir": int(z_dir),
            "z_values_a": list(range(resolved_z_count)),
            "field_strength": "-i(Q-Qdagger)/8",
            "dual": "0.5*epsilon_E^{munurhosigma}*F_rhosigma",
            "wilson_line": "straight_periodic_plus_minus_z",
        },
        "axes": list(OPE_AXES),
        "axis_labels": {
            "field_projection": list(field_projections),
            "channel": list(CHANNELS),
            "z_orientation": list(ORIENTATIONS),
            "component": list(COMPONENTS),
        },
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "raw_gauge_stats": raw_stats,
        "flowed_gauge_stats": flowed_stats,
        "not_applied": [
            "renormalization", "zero_flow_time_extrapolation",
            "gluon_quark_mixing", "LaMET_or_pseudoPDF_matching",
            "continuum_extrapolation",
        ],
    }
    return data, metadata


def validate_gradient_flow_gluon_ope(data, metadata, *, conf_id=None,
                                     tau=None, epsilon=None):
    """严格验证 schema-v2 OPE 数据与元数据的一致性及线性/局域恒等式。

    校验项（全部通过才返回；任一失败汇总到 ``failed`` 列表并抛
    ``ValueError("schema-v2 OPE validation failed: ...")``）：

    元数据/形状/有限性：
    * ``schema == OPE_SCHEMA``、``status == OPE_STATUS``；
    * ``array.dtype == complex128``（要求 host complex128）；
    * ``axes == list(OPE_AXES)``；
    * ``axis_labels`` 的 field_projection/channel/z_orientation/component
      分别严格等于对应常量列表；
    * ``tuple(metadata['shape']) == array.shape``；
    * ``array.ndim == 6`` 且 ``array.shape[1:4] == (2,4,6)``
      （channel=2, orientation=4, component=6）；
    * ``np.isfinite(array).all()``。

    群统计（来自 metadata 的 raw_gauge_stats/flowed_gauge_stats）：
    * raw：``max_unitarity_frobenius < 5e-5`` 且
      ``max_abs_det_minus_1 < 5e-5``；
    * flowed：两者各 ``< 5e-4``；
    * 两组 ``plaquette`` 均须有限；
    * 流化方向：``flowed.plaquette + 1e-7 >= raw.plaquette``（允许
      数值容差，拒绝流化后 plaquette 明显下降）。

    线性恒等式（``rtol=5e-12, atol=1e-10``）：
    * ``z0_direction_limit``：``array[:,:,0,:,0] ≈ array[:,:,1,:,0]``
      （z=0 时 +z/−z raw 相同，不含 Wilson 线差异）；
    * ``even_definition``：orientation 2 = orientation 0 + 1；
    * ``odd_definition``：orientation 3 = orientation 0 − 1；
    * ``odd_z0_zero``：orientation 3 在 z=0 处 ≈ 0
      （odd = plus−minus，z=0 两者相等）；
    * ``mtiti_definition``：component 1 = component 3 + 4
      （Mtiti = ti + tj）；
    * ``mijij_definition``：component 2 = 2 × component 5
      （Mijij = 2 ij）；
    * ``unpolarized_combined``：channel 0 的 combined = Mtiti − Mijij
      （component 0 = component 1 − component 2）；
    * ``helicity_combined``：channel 1 的 combined = Mtiti + Mijij
      （legacy T_H+S_H，component 0 = component 1 + component 2）。

    可选附加校验（仅当参数非 None 时加入）：
    * ``conf_id``：``str(metadata['conf_id']) == str(conf_id)``；
    * ``tau``：``abs(metadata['flow']['tau_t_over_a2'] − tau) < 1e-12``；
    * ``epsilon``：``abs(metadata['flow']['epsilon'] − epsilon) < 1e-12``。

    Parameters
    ----------
    data : array-like, shape (2,2,4,6,z,t)
        host 可转 complex128 的 schema-v2 OPE 数组（``np.asarray`` 后校验）。
    metadata : dict
        由 ``gradient_flow_gluon_ope`` 生成的 JSON-like 元数据；缺失
        键会被视为失败（使用安全默认值如 inf/nan）。
    conf_id : any, default None
        若给定，核对 metadata 的 ``conf_id`` 字符串表示。
    tau, epsilon : float or None, default None
        若给定，核对 flow 中的 tau/epsilon（绝对误差 <1e-12）。

    Returns
    -------
    dict[str, bool]
        全部检查项名称→是否通过的映射（全部为 True，否则已抛错）。

    Raises
    ------
    ValueError
        任一校验项失败；错误消息列出失败检查名，便于定位。
    """
    array = np.asarray(data)
    checks = {
        "schema": metadata.get("schema") == OPE_SCHEMA,
        "status": metadata.get("status") == OPE_STATUS,
        "dtype": array.dtype == np.dtype("complex128"),
        "axes": metadata.get("axes") == list(OPE_AXES),
        "field_projection_labels": metadata.get("axis_labels", {}).get(
            "field_projection") == list(FIELD_PROJECTIONS),
        "channel_labels": metadata.get("axis_labels", {}).get("channel")
        == list(CHANNELS),
        "orientation_labels": metadata.get("axis_labels", {}).get(
            "z_orientation") == list(ORIENTATIONS),
        "component_labels": metadata.get("axis_labels", {}).get("component")
        == list(COMPONENTS),
        "shape_metadata": tuple(metadata.get("shape", ())) == array.shape,
        "shape_rank": array.ndim == 6 and array.shape[1:4] == (2, 4, 6),
        "finite": bool(np.isfinite(array).all()),
        "raw_group": float(metadata.get("raw_gauge_stats", {}).get(
            "max_unitarity_frobenius", np.inf)) < 5e-5
        and float(metadata.get("raw_gauge_stats", {}).get(
            "max_abs_det_minus_1", np.inf)) < 5e-5,
        "flowed_group": float(metadata.get("flowed_gauge_stats", {}).get(
            "max_unitarity_frobenius", np.inf)) < 5e-4
        and float(metadata.get("flowed_gauge_stats", {}).get(
            "max_abs_det_minus_1", np.inf)) < 5e-4,
        "plaquette_finite": bool(np.isfinite(
            float(metadata.get("raw_gauge_stats", {}).get(
                "plaquette", np.nan))
        ) and np.isfinite(
            float(metadata.get("flowed_gauge_stats", {}).get(
                "plaquette", np.nan))
        )),
        "wilson_flow_direction": float(metadata.get(
            "flowed_gauge_stats", {}).get("plaquette", -np.inf)) + 1e-7
        >= float(metadata.get("raw_gauge_stats", {}).get(
            "plaquette", np.inf)),
        "z0_direction_limit": bool(np.allclose(
            array[:, :, 0, :, 0], array[:, :, 1, :, 0],
            rtol=5e-12, atol=1e-10)),
        "even_definition": bool(np.allclose(
            array[:, :, 2], array[:, :, 0] + array[:, :, 1],
            rtol=5e-12, atol=1e-10)),
        "odd_definition": bool(np.allclose(
            array[:, :, 3], array[:, :, 0] - array[:, :, 1],
            rtol=5e-12, atol=1e-10)),
        "odd_z0_zero": bool(np.allclose(
            array[:, :, 3, :, 0], 0.0, rtol=5e-12, atol=1e-10)),
        "mtiti_definition": bool(np.allclose(
            array[:, :, :, 1], array[:, :, :, 3] + array[:, :, :, 4],
            rtol=5e-12, atol=1e-10)),
        "mijij_definition": bool(np.allclose(
            array[:, :, :, 2], 2.0 * array[:, :, :, 5],
            rtol=5e-12, atol=1e-10)),
        "unpolarized_combined": bool(np.allclose(
            array[:, 0, :, 0], array[:, 0, :, 1] - array[:, 0, :, 2],
            rtol=5e-12, atol=1e-10)),
        "helicity_combined": bool(np.allclose(
            array[:, 1, :, 0], array[:, 1, :, 1] + array[:, 1, :, 2],
            rtol=5e-12, atol=1e-10)),
    }
    if conf_id is not None:
        checks["conf_id"] = str(metadata.get("conf_id")) == str(conf_id)
    if tau is not None:
        checks["tau"] = abs(
            float(metadata.get("flow", {}).get("tau_t_over_a2", np.nan))
            - float(tau)
        ) < 1e-12
    if epsilon is not None:
        checks["epsilon"] = abs(
            float(metadata.get("flow", {}).get("epsilon", np.nan))
            - float(epsilon)
        ) < 1e-12
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError("schema-v2 OPE validation failed: " + ", ".join(failed))
    return checks


def select_gradient_flow_gluon_component(data, field_projection="traceless",
                                         channel="unpolarized",
                                         orientation="even_sum",
                                         component="combined"):
    """从 schema-v2 六轴数组中选择一个物理/诊断通道，返回 ``(z,t)``。

    helicity 的参考生产数组把 ``combined`` 保存为 ``Mtiti + Mijij``
    （legacy ``T_H+S_H``），而物理目标 ``(Mtiti − Mijij)_odd`` 必须
    显式用本 selector 选择，避免把 legacy 加号误当物理定义。因此：
    * helicity 通道的 ``component='combined'`` 被显式拒绝（抛错），
      必须传 ``'helicity_physical_T_minus_S'``（返回 Mtiti−Mijij）或
      ``'helicity_diagnostic_T_plus_S'``（返回 Mtiti+Mijij，诊断对照）；
    * 其余情况按 ``COMPONENTS`` 索引直接取分量。

    Parameters
    ----------
    data : array-like, shape (2,2,4,6,z,t)
        schema-v2 六轴数组（可 ``np.asarray`` 的 host/数组；索引后返回
        原数组视图/切片）。
    field_projection : {'legacy_untraced','traceless'}, default 'traceless'
        场强投影轴标签；不在 ``FIELD_PROJECTIONS`` 抛 ``ValueError``。
    channel : {'unpolarized','helicity'}, default 'unpolarized'
        通道轴标签；不在 ``CHANNELS`` 抛 ``ValueError``。
    orientation : {'plus_z_raw','minus_z_raw','even_sum','odd_difference'},
        default 'even_sum'
        z 取向轴标签；不在 ``ORIENTATIONS`` 抛 ``ValueError``。
    component : str, default 'combined'
        分量名：上述 6 个 ``COMPONENTS`` 之一，或 helicity 专用的
        ``'helicity_physical_T_minus_S'`` / ``'helicity_diagnostic_T_plus_S'``。

    Returns
    -------
    ndarray, shape (z, t)
        选中的通道（对 ``data`` 的切片；complex dtype 依输入）。
        特殊 helicity 组件返回两个分量的差/和，仍是 ``(z,t)``。

    Raises
    ------
    ValueError
        ``data`` 不是 6 维或 ``shape[1:4] != (2,4,6)``；标签未知；
        helicity 专用组件用于非 helicity 通道；helicity 传
        ``component='combined'``；或未知 component 名。

    Notes
    -----
    * ``data`` 的形状检查只验证 6 维与中间三轴 ``(2,4,6)``；不验证
      z/t 轴长度或 dtype/complex128（validate 负责）。
    * 特殊 helicity 组件的分量索引固定为 1（Mtiti）与 2（Mijij）：
      差 = 物理 T−S，和 = 诊断 T+S；与 orientation 的 odd/even 独立
      组合时，理论上物理量通常取 ``orientation='odd_difference'``，
      但本函数不强制。
    """
    array = np.asarray(data)
    if array.ndim != 6 or array.shape[1:4] != (2, 4, 6):
        raise ValueError("data 不是 schema-v2 的六轴数组")
    try:
        ip = FIELD_PROJECTIONS.index(field_projection)
        ic = CHANNELS.index(channel)
        io = ORIENTATIONS.index(orientation)
    except ValueError as exc:
        raise ValueError("未知 field_projection/channel/orientation") from exc
    if component == "helicity_physical_T_minus_S":
        # 物理目标：Mtiti − Mijij（分量 1 − 分量 2）。
        if channel != "helicity":
            raise ValueError("helicity_physical_T_minus_S 只适用于 helicity")
        return array[ip, ic, io, 1] - array[ip, ic, io, 2]
    if component == "helicity_diagnostic_T_plus_S":
        # 诊断对照：Mtiti + Mijij（分量 1 + 分量 2）。
        if channel != "helicity":
            raise ValueError("helicity_diagnostic_T_plus_S 只适用于 helicity")
        return array[ip, ic, io, 1] + array[ip, ic, io, 2]
    if channel == "helicity" and component == "combined":
        raise ValueError(
            "helicity combined 是 legacy T_H+S_H；请显式选择 "
            "helicity_physical_T_minus_S 或 "
            "helicity_diagnostic_T_plus_S")
    try:
        ik = COMPONENTS.index(component)
    except ValueError as exc:
        raise ValueError(f"未知 component: {component}") from exc
    return array[ip, ic, io, ik]


def save_gradient_flow_gluon_ope(base, data, metadata):
    """原子保存 schema-v2 配对 artifact：``base.npy`` 与 ``base.json``。

    保存前先调用 ``validate_gradient_flow_gluon_ope(data, metadata)``
    严格校验；然后在目标目录创建两个临时文件（``.ope.*.npy`` 与
    ``.ope.*.json``，同目录保证 ``os.replace`` 原子性），写入
    ``np.save(..., allow_pickle=False)`` 与 UTF-8 JSON（indent=2,
    sort_keys=True，末尾换行），最后依次 ``os.replace`` 到最终路径。
    ``finally`` 清理未成功的临时文件（忽略 FileNotFoundError）。

    Parameters
    ----------
    base : str or os.PathLike
        输出路径前缀（不含扩展名）；实际写入 ``base + '.npy'`` 与
        ``base + '.json'``。父目录不存在会自动 ``makedirs``。
    data : array-like, shape (2,2,4,6,z,t)
        将强制转为 complex128 后以 ``allow_pickle=False`` 保存。
    metadata : dict
        将 JSON 序列化的元数据（需满足 validate 检查）。

    Returns
    -------
    tuple[str, str]
        ``(npy_path, json_path)`` 两个最终文件路径。

    Raises
    ------
    ValueError
        校验失败（来自 validate）。
    OSError
        文件系统错误（创建/写入/替换失败）。
    TypeError
        metadata 无法 JSON 序列化时由 json.dump 抛出（此时临时文件
        会在 finally 中清理）。

    Notes
    -----
    两个 ``os.replace`` 不是跨文件事务：极端崩溃下可能出现一旧一新的
    配对；读取时 ``load`` 的 validate 会检查形状/恒等式从而发现不一致。
    """
    base = os.fspath(base)
    validate_gradient_flow_gluon_ope(data, metadata)
    directory = os.path.dirname(base) or "."
    os.makedirs(directory, exist_ok=True)
    npy = base + ".npy"
    jsn = base + ".json"
    with tempfile.NamedTemporaryFile(
            dir=directory, prefix=".ope.", suffix=".npy", delete=False) as tmp:
        tmp_npy = tmp.name
    with tempfile.NamedTemporaryFile(
            dir=directory, prefix=".ope.", suffix=".json", mode="w",
            encoding="utf-8", delete=False) as tmp:
        tmp_json = tmp.name
    try:
        np.save(tmp_npy, np.asarray(data, dtype=np.complex128), allow_pickle=False)
        with open(tmp_json, "w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(tmp_npy, npy)
        os.replace(tmp_json, jsn)
    finally:
        for path in (tmp_npy, tmp_json):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
    return npy, jsn


def load_gradient_flow_gluon_ope(base, *, validate=True):
    """读取 schema-v2 的成对 ``.npy/.json`` artifact（可选严格校验）。

    Parameters
    ----------
    base : str or os.PathLike
        路径前缀；读取 ``base + '.npy'`` 与 ``base + '.json'``。
    validate : bool, default True
        读取后是否调用 ``validate_gradient_flow_gluon_ope(data, metadata)``；
        False 时仅加载不校验（诊断/修复场景）。

    Returns
    -------
    tuple[np.ndarray, dict]
        ``(data, metadata)``：data 为 ``np.load(allow_pickle=False)`` 的
        host 数组（通常 complex128）；metadata 为 JSON 解析后的 dict
        （列表/数值；validated 时形状/标签/恒等式须匹配）。

    Raises
    ------
    FileNotFoundError
        ``.npy`` 或 ``.json`` 任一缺失。
    ValueError
        ``validate=True`` 且校验失败。
    OSError / json.JSONDecodeError
        文件损坏/不可读（底层异常）。
    """
    base = os.fspath(base)
    npy = base + ".npy"
    jsn = base + ".json"
    if not os.path.isfile(npy) or not os.path.isfile(jsn):
        raise FileNotFoundError(f"缺少配对 OPE artifact: {base}")
    data = np.load(npy, allow_pickle=False)
    with open(jsn, encoding="utf-8") as stream:
        metadata = json.load(stream)
    if validate:
        validate_gradient_flow_gluon_ope(data, metadata)
    return data, metadata


__all__ = [
    "OPE_SCHEMA", "OPE_STATUS", "FIELD_PROJECTIONS", "CHANNELS",
    "ORIENTATIONS", "COMPONENTS", "OPE_AXES",
    "flowed_gluon_ope", "gradient_flow_gluon_ope",
    "validate_gradient_flow_gluon_ope",
    "select_gradient_flow_gluon_component",
    "save_gradient_flow_gluon_ope", "load_gradient_flow_gluon_ope",
]
