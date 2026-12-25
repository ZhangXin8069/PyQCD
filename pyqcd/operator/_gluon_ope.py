"""
胶子算符：Clover 场强张量 + 直线 Wilson 线的非定域胶子 OPE 算符
=============================================================

模块定位
--------
本模块是 ``pyqcd.operator`` 的核心实现文件，提供：
1. **Clover 场强基元** ``plaquette_clover`` 与其对偶
   ``compute_dual_field_strength``（F̃ = ½ ε F）；
2. **直线 Wilson 线胶子 OPE 内核** ``gluon_ope_operator_z0`` 及通道
   元数据 ``OPEChannelSpec``/``gluon_ope_channel``、固定规范 FF 变体
   ``gluon_ff_operator_z0``、Lorentz 对指派表 ``get_ope_lorentz_pairs``；
3. **场强缓存** ``FieldStrengthCache``（按 gauge/flow_time/后端/设备/
   dtype/shape 绑定，惰性 LRU，反对称对返回 −F 不重复计算）；
4. **ILDG 规范组态读取** ``read_gauge_lime``/``resolve_ildg_binary_record``
   （大端 float64 LIME records → host complex128）；
5. **TMD staple 算符** ``staple_operator``（延迟转发到
   ``pyqcd.renorm._tmd.M_mu_lambda_nu_rho``，避免循环导入）。

实现逻辑照抄 docker-v20260805 ``compute_ope.py`` 的 donghx 算法（不 import
``refer``；生产代码自包含），并在后几轮整合中扩展了独立第二 Lorentz 对、
−z Wilson 线、固定规范 FF 与缓存/元数据契约。模块纯数组运算，后端经
``pyqcd.tools._backend`` 适配 numpy/cupy/torch；读取路径返回 host NumPy。

物理背景与公式
--------------
* **Clover 场强（legacy finite-a，未去迹）**::

      F_{μν}(x) = (-i/8) Σ_{k=1..4} (P_k(x) - P_k(x)†)

  ``P_k`` 是以 x 为不同顶点的四片 plaquette（同 μν 取向），结果形状
  ``(Nt,Nz,Ny,Nx,Nc,Nc)``，无迹投影**不做**。这与
  ``pyqcd.gauge.clover_field_strength`` 默认 ``traceless=True`` 的
  su(Nc) 观测量不同；本模块 ``field_projection='legacy_untraced'`` 显式
  记录此事实。
* **对偶场强**::

      F̃_{μν} = ½ ε_{μνρσ} F_{ρσ}

  系数表 ``_TENSOR4`` 由 ``build_tensor4`` 生成（仅 0, ±½）。
* **直线 Wilson 线 OPE**（默认 +z 支，``delta_z`` 步）::

      O_{μν;μ₂ν₂}(z)
        = Σ_{x⊥} Tr[ F_{μν}(x + z·ẑ) · W†(x+z→x)
                     · F̃_{μ₂ν₂}(x) · W(x→x+z) ]

  ``W`` 沿 ``z_dir`` 由滚动的 ``gauge[..., z_dir]`` 链接乘积构造；
  ``direction=+1`` 为上式，``direction=-1`` 取 −z 镜像变体
  （``F(−z)·W(−z→0)·F̃(0)·W†(0→−z)``）。输出形状 ``(delta_z, Nt)``，
  z 轴取 ``0..delta_z−1``，时间轴长度 Nt 来自调用方显式参数（不自动
  从 gauge 推断，但必须与数组一致）。``z=0`` 时退化为
  ``Σ_x Tr[F·F_second]``。
* **固定规范 FF**（无 Wilson 线）::

      O^FF_{μν;μ₂ν₂}(z) = Σ_x Tr[ F_{μν}(x ± z·ẑ) · F̃_{μ₂ν₂}(x) ]

  仅适用于已固定规范（Coulomb/Landau）的系综，z 方向硬编码为
  ``z_dir=2``（轴 ``3−2=1``）；用于规范协变算符的系统误差对照。
* **TMD staple 算符**：逐点
  ``M^{μν;μν}(x) = Tr[ F^TL(x) W(x,y) F^TL(y) W†(x,y) ]``，其中
  ``y = x + z ẑ + b_⊥ b_dir``，``F^TL = F − tr(F)I/3``，W 为三段路径
  ``−L ẑ → b_⊥ b_dir → (L+z) ẑ``；详细几何/rapidity 由
  ``renorm._tmd.M_mu_lambda_nu_rho`` 定义，本函数只是公开入口转发。

张量布局与指标约定
------------------
* gauge 形状 ``(Nt, Nz, Ny, Nx, 4, Nc, Nc)``，坐标顺序 t,z,y,x；
  链接/Lorentz 方向标签 ``0=x, 1=y, 2=z, 3=t``，对应数组轴
  ``axis = 3 − direction``；颜色矩阵在最后两轴。
* 场强字典 ``F_dict`` 的键为有序 Lorentz 对 ``(mu,nu)``；规范存储
  使用 canonical 键 ``(min,max)``，反向查询返回 ``−F``；``_lookup_field``
  兼容旧式有序键字典。``compute_dual_field_strength`` 要求值是支持
  ``.get`` 的映射（不能是裸列表）。
* OPE 输出 dtype 默认由 gauge dtype 决定并在
  ``_validate_compute_dtype`` 中只允许 ``complex64/complex128``；同对
  +z 且未显式 projection 时 legacy 只保存实部（dtype 内部 float64 →
  astype complex），交叉对或 −z 保留复数。显式 ``output_projection``
  可取 ``'real'`` 或 ``'complex'`` 并覆盖 legacy 推断。
* 单位：z/b 等间距以格点单位 a 计；本模块不做物理单位换算/连续外推。

公开 API 一览
-------------
=====================================  ======================================
名称                                    职责
=====================================  ======================================
``OPEChannelSpec``                      单通道不可变显式元数据（dataclass）
``FieldStrengthCache``                  绑定上下文的惰性 LRU 场强缓存
``build_tensor4()``                     生成 ½ ε 系数表
``plaquette_clover(g, mu, nu)``         四叶 Clover F_{μν}
``compute_dual_field_strength(F_dict, mu, nu)``  对偶 F̃_{μν}
``gluon_ope_operator_z0(...)``          直线 Wilson 线 OPE 内核
``gluon_ope_channel(gauge, channel, ...)``  按 OPEChannelSpec 求值
``gluon_ff_operator_z0(...)``           固定规范无 Wilson 线 FF 关联
``get_ope_lorentz_pairs(zdir, mode)``   Lorentz 对指派表（4 种模式）
``resolve_ildg_binary_record(filepath)`` 解析 .lime 文件或 contents 目录
``read_gauge_lime(filepath, Nt, Nx, Nc)`` 读取 ILDG .lime 组态
``staple_operator(gauge, mu, nu, z, b_perp, ...)``  TMD staple 双场强入口
=====================================  ======================================

（模块还有私有验证/缓存/读取辅助 ``_validate_*``、``_canonical_pair``、
``_lookup_field``、``_canonicalize_pairs``、``_field_strength``、
``_first_link_unitarity``、``_find_lime_payload``、``_gauge_from_raw``、
``_read_gauge_or_skip`` 等，见各函数文档。）

上下游与调用方
--------------
* 上游：``pyqcd.tools._backend``（numpy/cupy/torch 适配）、标准库
  ``os/struct/collections/dataclasses``；``staple_operator`` 延迟导入
  ``pyqcd.renorm._tmd``；不 import ``refer``/``testing``。
* 下游：``pyqcd.operator.__init__`` 重导出；``pyqcd.operator._helicity``
  / ``_gradient_flow_gluon_ope`` 复用 ``_TENSOR4``、``plaquette_clover``、
  ``compute_dual_field_strength``；``pyqcd.pipeline`` 的 OPE 步调用
  ``gluon_ope_operator_z0``/``gluon_ope_channel``/``read_gauge_lime``；
  ``pyqcd.renorm`` 在读取/算符层用 ``FieldStrengthCache`` 降低重复
  Clover 计算；测试契约覆盖缓存上下文、通道校验与读取安全。
* 数据流：``read_gauge_lime`` 产生 host gauge → 转后端 →（可选缓存）
  → 场强/对偶 → OPE ``(delta_z,Nt)``；后续比值/Z_R/混合/匹配在
  ``pyqcd.renorm``/``analysis``。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.operator import (
        read_gauge_lime, FieldStrengthCache, gluon_ope_operator_z0,
        get_ope_lorentz_pairs,
    )
    U = read_gauge_lime("cfg.lime", Nt=72, Nx=24)   # complex128 host
    cache = FieldStrengthCache(U)                   # 绑定 U/后端/设备
    pairs = get_ope_lorentz_pairs(zdir=2, mode="unpol")
    mu, nu, mu2, nu2 = pairs[0]
    O = gluon_ope_operator_z0(U, mu, nu, 2, delta_z=8,
                              Nt=72, Nx=24,
                              field_strength_cache=cache)  # (8,72)

注意事项/边界
--------------
1. 模块不自动做流化：梯度流方案应使用
   ``gradient_flow_gluon_ope``（自带 Wilson flow）或先流化后调用本模块
   的 OPE 内核（需自行确保缓存/链接为流化后场）。
2. legacy 未去迹场强/实部输出是历史契约；不要把它误当作
   ``pyqcd.gauge`` 的无迹观测量或物理 TMD 矩阵元。``OPEChannelSpec``
   用显式字段隔离 mode/方向/投影/归一化语义，禁止隐式推断 +z/−z 关系。
3. 缓存所有权：``FieldStrengthCache`` 强引用构造时的 gauge 与最多
   ``max_entries``（1..6）个完整场强张量；大格点上每个张量约占
   ``Nt*Nz*Ny*Nx*Nc*Nc*sizeof(dtype)`` 字节，应在一个消费步骤后
   ``clear()`` 或让其离开作用域。gauge 必须声明不可变；同形状/ dtype
   原地更新后需调用 ``refresh()``（torch 的 ``_version`` 仅检测部分
   原地写）。缓存绑定活动后端/设备/flow_time token，不匹配会抛
   ``ValueError`` 而非静默复用。
4. ``read_gauge_lime`` 严格解析 LIME records（magic 0x456789AB、记录
   长度边界、payload 精确字节数），并验证首链接幺正性；不接受任意
   偏移猜测。``.lime.contents`` 目录仅选标准
   ``msg02.rec04.ildg-binary-data``。
5. 输入校验：方向/整数/bool/dtype/extent 均严格检查（见各
   ``_validate_*``）；错误输入提前抛 ``ValueError``/``TypeError``，
   不静默回退。
6. 运行期不 import ``refer``/``pyqcd.testing``；测试/回归在
   ``pyqcd.testing`` 中单独调用。
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
import struct

import numpy as np

from ..tools._backend import get_backend, get_backend_name


def _to_cpu(x):
    """后端无关的 GPU→CPU 转换（cupy 禁止 np.asarray 隐式转换，须用 asnumpy/get）。

    转换优先级：
    1. 当前后端适配对象提供 ``asnumpy``：直接调用（CuPy 走 D2H，numpy
       后端通常为 ``np.asarray`` 语义）；
    2. 数组自身有 ``.get()``（CuPy/旧适配对象）：调用之；
    3. 回退 ``np.asarray(x)``（NumPy 输入或已可转换的数组）。
    该函数只用于把 OPE 结果收集到 host 小数组（如 ``(delta_z,Nt)``），
    不用于把整张规范场搬回 CPU。
    """
    b = get_backend()
    asnumpy = getattr(b, 'asnumpy', None)
    if asnumpy is not None:
        return asnumpy(x)
    getter = getattr(x, 'get', None)
    if getter is not None:
        return getter()
    return np.asarray(x)


def _validate_lorentz_direction(direction, name="direction"):
    """校验 Lorentz/链接方向标签：非 bool 整数，取值 0=x,1=y,2=z,3=t。

    拒绝 bool（Python ``True`` 是 ``int`` 子类，必须显式排除）与
    非整数类型；越界抛 ``ValueError``。返回 Python int。
    """
    if (isinstance(direction, (bool, np.bool_))
            or not isinstance(direction, (int, np.integer))):
        raise ValueError(
            f"{name} 必须是非布尔 Lorentz 整数 0=x, 1=y, 2=z, 3=t")
    direction = int(direction)
    if direction not in (0, 1, 2, 3):
        raise ValueError(
            f"{name} 必须属于 0=x, 1=y, 2=z, 3=t")
    return direction


def _validate_lorentz_pair(mu, nu):
    """校验并返回一个非对角 Lorentz 方向对 ``(mu, nu)``（mu≠nu）。

    两方向分别经 ``_validate_lorentz_direction`` 校验（0..3 非 bool
    整数）；相等时抛 ``ValueError("场强 Lorentz 对必须满足 mu != nu")``。
    """
    mu = _validate_lorentz_direction(mu, "mu")
    nu = _validate_lorentz_direction(nu, "nu")
    if mu == nu:
        raise ValueError("场强 Lorentz 对必须满足 mu != nu")
    return mu, nu


def _validate_spatial_direction(direction, name="z_dir"):
    """校验空间路径方向：非 bool 整数且为 0=x,1=y,2=z（禁止 3=t）。

    先按 Lorentz 方向校验 0..3，再拒绝时间方向 3；返回 Python int。
    """
    direction = _validate_lorentz_direction(direction, name)
    if direction == 3:
        raise ValueError(f"{name} 必须是空间方向 0=x, 1=y, 2=z")
    return direction


def _validate_ope_direction(direction, name="direction"):
    """校验直线 Wilson 线的符号方向：非 bool 整数 +1 或 -1。

    +1 表示 +z 支（F(x+z)·W†·F̃(0)·W），-1 表示 −z 支；其他值或 bool
    抛 ``ValueError``。返回 Python int。
    """
    if (isinstance(direction, (bool, np.bool_))
            or not isinstance(direction, (int, np.integer))):
        raise ValueError(f"{name} 必须是非布尔整数 +1 或 -1")
    direction = int(direction)
    if direction not in (-1, 1):
        raise ValueError(f"{name} 必须属于 +1 或 -1")
    return direction


def _validate_ope_enum(value, allowed, name):
    """校验闭集字符串枚举；非法值直接抛 ``ValueError``，不回退默认。

    ``allowed`` 为字符串集合；错误消息按排序列出全部合法取值，便于
    调用方发现拼写/语义错误。返回原字符串（已确认在集合中）。
    """
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"{name} 必须是 {{{choices}}} 中的字符串")
    return value


# ── OPE 通道语义的闭集枚举（显式列出以避免隐式降级/混淆）────────────
# mode: 算符族；legacy_dual/unpolarized/helicity/custom 仅约束插入 family
# second_insert: 第二个插入是 F 还是 Ftilde（F=unpolarized，Ftilde=dual）
# sum_kind/normalization: 当前仅 full / bare_spatial_sum（不做额外归一）
# output_projection: real / complex（省略时走 legacy 推断）
# field_projection: 目前只承认 legacy_untraced（不冒充 gauge 无迹场强）
# pair modes: get_ope_lorentz_pairs 支持的 4 种指派表
_OPE_MODES = frozenset(("legacy_dual", "unpolarized", "helicity", "custom"))
_OPE_INSERTS = frozenset(("F", "Ftilde"))
_OPE_SUM_KINDS = frozenset(("full",))
_OPE_NORMALIZATIONS = frozenset(("bare_spatial_sum",))
_OPE_PROJECTIONS = frozenset(("real", "complex"))
_OPE_FIELD_PROJECTIONS = frozenset(("legacy_untraced",))
_OPE_PAIR_MODES = frozenset((
    "unpol", "helicity", "gauge_fix_unpol", "gauge_fix_helicity"))


@dataclass(frozen=True)
class OPEChannelSpec:
    """单条直线 Wilson 线胶子 OPE 通道的完全显式元数据（不可变 dataclass）。

    该类把 OPE 内核的每个语义维度显式化，构造时在 ``__post_init__`` 中
    全部校验并规范化为 Python int/str（不可变字段）。它用于给
    ``gluon_ope_channel`` 提供无歧义的通道描述，并可直接序列化进
    JSON 元数据。各字段：

    Attributes
    ----------
    mode : str
        算符族/语义标签，合法集合
        ``{'legacy_dual','unpolarized','helicity','custom'}``。
        只约束插入族：``unpolarized`` 要求第二插入为 ``'F'``（F·F），
        ``helicity``/``legacy_dual`` 要求 ``'Ftilde'``（F·F̃）；``custom``
        不在此处约束，需显式给第二插入类型。
    mu, nu : int
        第一个场强 F_{μν} 的 Lorentz 方向对（0=x,1=y,2=z,3=t，mu≠nu）。
    mu2, nu2 : int
        第二个插入 F 或 F̃ 的 Lorentz 方向对（mu2≠nu2），可与 (mu,nu)
        不同（gauge_fix_helicity 的交叉混合）。
    z_dir : int
        Wilson 线方向，仅允许空间 0/1/2（3=t 禁用）。
    second_insert : str
        第二插入类型：``'F'`` 或 ``'Ftilde'``。与 mode 一致性在构造
        时强制检查。
    direction : int
        正负 Wilson 线方向，只能为 +1（+z）或 -1（−z）；不做模式到
        方向关系的隐式推断。
    sum_kind : str
        空间求和类型；本版本只支持 ``'full'``（对所有空间方向求和）。
    normalization : str
        归一化标签；本版本只支持 ``'bare_spatial_sum'``（未加额外
        归一因子/Z_R 的裸空间求和）。
    output_projection : str
        输出投影：``'real'``（legacy 实部）或 ``'complex'``（保留复
        相位/虚部）；必须显式给出，内核不会从 mode 推断。
    field_projection : str
        场强投影；本版本仅支持 ``'legacy_untraced'``——记录有限格距
        ``plaquette_clover`` 原始（未去迹）场强。其他值（如 ``traceless``）
        被拒绝，不把本 legacy OPE 与 ``pyqcd.gauge`` 的无迹观测量或
        TMD bilocal 混同。

    Notes
    -----
    * 方向与输出投影是独立字段：类不根据 mode 推断 +z 与 −z 的物理
      关系，也不自动把 helicity 的 combined 解释为物理 T−S。
    * ``__post_init__`` 通过 ``object.__setattr__`` 写回规范化值，
      规避 frozen dataclass 的赋值限制；规范化后字段均为 Python
      ``int``/``str``。
    * 实例可哈希/可比较（frozen dataclass 默认生成），适合作为缓存键
      或写入报告元数据。
    """

    mode: str
    mu: int
    nu: int
    mu2: int
    nu2: int
    z_dir: int
    second_insert: str
    direction: int
    sum_kind: str
    normalization: str
    output_projection: str
    field_projection: str

    def __post_init__(self):
        """构造后校验所有字段、规范化类型并强制 mode↔second_insert 一致。

        校验失败抛 ``ValueError``：
        * 各枚举字段必须属于对应的闭集常量（``_OPE_*``）；
        * ``(mu,nu)``、``(mu2,nu2)`` 必须为不同方向的 Lorentz 对；
        * ``z_dir`` 必须为空间 0/1/2；
        * ``direction`` 必须为 ±1；
        * ``mode∈{legacy_dual,helicity}`` 时要求 ``second_insert='Ftilde'``，
          ``mode='unpolarized'`` 时要求 ``second_insert='F'``。

        校验通过后用 ``object.__setattr__`` 把规范化后的值写回冻结实例
        （保证外部拿到的是 Python int/str 而不是 numpy 标量）。
        """
        mode = _validate_ope_enum(self.mode, _OPE_MODES, "mode")
        mu, nu = _validate_lorentz_pair(self.mu, self.nu)
        mu2, nu2 = _validate_lorentz_pair(self.mu2, self.nu2)
        z_dir = _validate_spatial_direction(self.z_dir, "z_dir")
        second_insert = _validate_ope_enum(
            self.second_insert, _OPE_INSERTS, "second_insert")
        direction = _validate_ope_direction(self.direction)
        sum_kind = _validate_ope_enum(self.sum_kind, _OPE_SUM_KINDS, "sum_kind")
        normalization = _validate_ope_enum(
            self.normalization, _OPE_NORMALIZATIONS, "normalization")
        output_projection = _validate_ope_enum(
            self.output_projection, _OPE_PROJECTIONS, "output_projection")
        field_projection = _validate_ope_enum(
            self.field_projection, _OPE_FIELD_PROJECTIONS, "field_projection")

        # mode 只限定第二插入的场强族：unpolarized=F·F，dual/helicity=F·F̃。
        expected_insert = {
            "legacy_dual": "Ftilde",
            "unpolarized": "F",
            "helicity": "Ftilde",
        }.get(mode)
        if expected_insert is not None and second_insert != expected_insert:
            raise ValueError(
                f"mode={mode} 与 second_insert={second_insert} 自相矛盾；"
                f"该 mode 要求 {expected_insert}")

        # frozen dataclass 无法普通赋值；用 object.__setattr__ 写回规范值。
        for name, value in (
                ("mode", mode), ("mu", mu), ("nu", nu),
                ("mu2", mu2), ("nu2", nu2), ("z_dir", z_dir),
                ("second_insert", second_insert), ("direction", direction),
                ("sum_kind", sum_kind), ("normalization", normalization),
                ("output_projection", output_projection),
                ("field_projection", field_projection)):
            object.__setattr__(self, name, value)

    def to_dict(self):
        """返回所有通道语义的 JSON 可序列化字典副本。

        键与字段一一对应（12 项）；值均为 Python int/str（由
        ``__post_init__`` 规范化），可直接 ``json.dump`` 进产物元数据。
        返回值是新 dict，修改它不会影响本实例。
        """
        return {
            "mode": self.mode,
            "mu": self.mu,
            "nu": self.nu,
            "mu2": self.mu2,
            "nu2": self.nu2,
            "z_dir": self.z_dir,
            "second_insert": self.second_insert,
            "direction": self.direction,
            "sum_kind": self.sum_kind,
            "normalization": self.normalization,
            "output_projection": self.output_projection,
            "field_projection": self.field_projection,
        }


def _array_backend_name(array):
    """返回具体数组所属的数组族名：``'numpy'``/``'cupy'``/``'torch'``。

    通过 ``isinstance(np.ndarray)`` 识别 NumPy；CuPy/Torch 通过类型
    模块名前缀识别（不 import 它们，避免未安装后端时失败）。未知
    类型返回 ``None``（缓存构造会据此拒绝不匹配的 gauge）。
    """
    if isinstance(array, np.ndarray):
        return "numpy"
    module = type(array).__module__
    if module.startswith("cupy"):
        return "cupy"
    if module.startswith("torch"):
        return "torch"
    return None


def _dtype_token(dtype):
    """把 NumPy/Torch dtype 转成可比较的字符串 token（不转换数组）。

    NumPy 侧用 ``np.dtype(dtype).str``；Torch dtype 不能直接 ``np.dtype``，
    此时退化为 ``str(dtype)``。仅用于缓存绑定上下文比较。
    """
    try:
        return np.dtype(dtype).str
    except TypeError:
        return str(dtype)


def _numpy_output_dtype(dtype):
    """把活动后端 dtype 映射为 OPE 输出用的 NumPy dtype。

    先尝试 ``np.dtype(dtype)``；Torch dtype 无法直接转 NumPy 时取
    ``dtype.name``（如 ``'complex128'``）或字符串末段，再转换为
    ``np.dtype``。无法识别时抛 ``TypeError``。
    """
    try:
        return np.dtype(dtype)
    except (TypeError, ValueError):
        name = getattr(dtype, "name", None)
        if name is None:
            name = str(dtype).rsplit(".", 1)[-1]
        try:
            return np.dtype(name)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Unsupported OPE output dtype: {dtype!r}") from exc


def _validate_compute_dtype(compute_dtype, gauge_dtype):
    """解析并校验 OPE 输出计算 dtype（仅 complex64/complex128）。

    ``compute_dtype`` 为 None 时使用 ``gauge_dtype``；解析后必须严格
    等于 ``complex64`` 或 ``complex128``（不允许 float/整型/complex256
    等）。返回解析后的 ``np.dtype``；非法时抛 ``TypeError``。
    """
    resolved = _numpy_output_dtype(
        gauge_dtype if compute_dtype is None else compute_dtype)
    if resolved not in (np.dtype("complex64"), np.dtype("complex128")):
        raise TypeError(
            "OPE compute_dtype 必须是 complex64 或 complex128；"
            f"收到 {compute_dtype if compute_dtype is not None else gauge_dtype!r}")
    return resolved


def _validate_lattice_extent(value, name, minimum):
    """校验格点范围整数（非 bool 整数且 ≥ minimum），避免非法尺寸进入
    roll/数组分配。

    ``minimum=0``（如 ``delta_z``）时要求 ≥0；``minimum=1``（如
    ``Nt``/``Nx``）时要求 ≥1。错误统一抛 ``ValueError``；返回 Python int。
    """
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))):
        raise ValueError(f"{name} 必须是非布尔整数")
    value = int(value)
    if value < minimum:
        relation = ">= 0" if minimum == 0 else ">= 1"
        raise ValueError(f"{name} 必须 {relation}")
    return value


def _array_device_token(array, backend_name):
    """返回具体 gauge 数组的设备标识 token（用于缓存上下文绑定）。

    Torch 返回 ``str(array.device)``；CuPy 取 ``array.device.id``
    （整数或字符串兜底）；NumPy 无设备概念返回 ``None``。与
    ``_active_device_token`` 的结果可比较。
    """
    if backend_name == "torch":
        return str(getattr(array, "device", "unknown"))
    if backend_name == "cupy":
        device = getattr(array, "device", None)
        return getattr(device, "id", str(device))
    return None


def _torch_version(array):
    """读取 Torch 张量的 O(1) 原地修改计数器 ``_version``（不可用返回 None）。

    用于 ``FieldStrengthCache`` 检测 Torch-tracked 原地写从而失效缓存；
    对非 Torch 数组或不存在的属性返回 ``None``。读取异常安全地降级。
    """
    version = getattr(array, "_version", None)
    try:
        return None if version is None else int(version)
    except (TypeError, ValueError, RuntimeError):
        return None


def _active_device_token(backend_name):
    """返回活动后端默认设备的缓存可比较 token。

    Torch：读取适配层的 ``get_device()``；未配置视为 ``'cpu'``；若为
    未指定 index 的 CUDA 设备则解析成 ``'cuda:<当前设备号>'``。
    CuPy：当前 CUDA 设备 id（int）。NumPy：``None``。用于在缓存构造
    时验证 gauge 所在设备与活动后端一致。
    """
    if backend_name == "torch":
        backend = get_backend()
        configured = backend.get_device()
        if configured is None:
            return "cpu"
        try:
            device = backend.torch.device(configured)
            if device.type == "cuda" and device.index is None:
                return f"cuda:{backend.torch.cuda.current_device()}"
            return str(device)
        except (RuntimeError, TypeError, ValueError):
            return str(configured)
    if backend_name == "cupy":
        return int(get_backend().cuda.Device().id)
    return None


class FieldStrengthCache:
    """规范的 Clover 场强懒惰、有界 LRU 缓存（绑定具体 gauge 上下文）。

    设计目标：在 OPE/对偶/多通道计算中重复访问同一 ``(μ,ν)`` 场强时
    避免重复 Clover 计算，同时严格防止跨 gauge/后端/设备/dtype/shape/
    流时间误用缓存。

    核心语义
    --------
    * **强所有权**：缓存强引用构造时传入的 ``gauge`` 对象（同一性与
      上下文被绑定）；``get(mu,nu,gauge=g,flow_time=t)`` 若传入不同
      gauge 对象或不同 flow_time token 直接抛 ``ValueError``。
    * **规范键**：只存 ``mu < nu`` 的 6 个独立 Lorentz 对；请求反向
      ``(nu,mu)`` 时返回 ``−F_{mu nu}``，不再次计算 Clover。
    * **有界 LRU**：``max_entries``（1..6，默认 6 = 全部独立场）限制
      缓存自己持有的完整场张量个数；命中时 ``move_to_end``；未命中
      先淘汰最旧项再计算（保证瞬态也不超上限）。调用方自己保留的
      引用不计入此上限。
    * **上下文绑定**：构造时绑定活动后端名、gauge 具体数组族、设备
      token、dtype/shape、可选 ``flow_time``；每次 ``get``/``refresh``
      复验活动后端/设备/dtype/shape 仍匹配，否则抛 ``ValueError``，
      不静默复用。
    * **可变性契约**：构造要求 ``gauge_immutable=True``（当前只支持
      声明不可变）。调用者承诺缓存存活期间 gauge 不被修改；若受控地
      原地同形/同 dtype 更新，必须调用 ``refresh()`` 清空。NumPy/
      CuPy 无 O(1) 变更计数，缓存不会每命中扫描整张 gauge；Torch 的
      ``_version`` 计数在每次 get 时 O(1) 检查，若变化则自动清空并
      更新基准（但经外部别名的写入仍需手动 refresh）。

    内存与生命周期
--------------
    缓存张量留在活动 NumPy/CuPy/Torch 后端（设备不迁移）。完整格点
    场强张量大小约 ``Nt*Nz*Ny*Nx*Nc*Nc*sizeof(dtype)`` 字节，6 个张量
    在 GPU 上可能占数百 MB 乃至更多（例如 24³×72×3×3 的 complex128
    约 137 MiB/个，6 个近 0.8 GiB）。消费步骤结束后调用 ``clear()`` 或让 cache 离开作用域
    即可释放这些引用；``del`` 缓存本身不会删除调用方仍持有的场强。

    典型使用
    --------
    .. code-block:: python

        cache = FieldStrengthCache(U, flow_time=1.0)
        F_xy = cache.get(0, 1)          # 惰性计算并缓存规范键 (0,1)
        F_yx = cache.get(1, 0)          # 返回 -F_xy，不重新计算
        cache.get(0, 1, flow_time=2.0)  # flow_time 不匹配 → ValueError
        cache.refresh()                 # 原地更新 U 后手动失效
        cache.clear()                   # 释放缓存持有的场强数组
    """

    def __init__(self, gauge, *, flow_time=None, gauge_immutable=True,
                 max_entries=6):
        """构造绑定 ``gauge`` 上下文的懒惰场强缓存。

        Parameters
        ----------
        gauge : array-like
            规范链接数组，期望为 PyQCD 7 维布局
            ``(Nt,Nz,Ny,Nx,4,Nc,Nc)``；必须已是**当前活动后端**的具体
            数组（numpy/cupy/torch），且设备与活动后端默认设备一致。
            注意构造本身不显式校验 shape 维数/布局或 dtype，只记录
            dtype/shape/后端/设备/version 供后续上下文比对；实际布局
            不合法会在 ``get`` 调用 ``plaquette_clover`` 时暴露。
        flow_time : hashable/optional
            可选的流时间身份 token（任意可比较对象，如 float/字符串）；
            不参与数值计算，仅作为上下文身份绑定。缓存共享要求请求
            携带相同的 ``flow_time``（按 ``==`` 比较，异常安全）。
        gauge_immutable : bool, default True
            调用者声明 gauge 在缓存存活期间不可变；本实现仅支持
            True（False/非 bool 抛 ``ValueError``，提示受控更新时先
            更新 gauge 再调用 ``refresh()``）。
        max_entries : int, default 6
            缓存可驻留的规范场强张量个数，必须为非 bool 整数且
            1..6；6 覆盖全部独立 Lorentz 对，较小值可用于限制显存。

        Raises
        ------
        ValueError
            gauge_immutable 非 True/bool、max_entries 越界或为 bool、
            gauge 具体后端与活动后端不一致、或 gauge 设备与活动设备
            不一致时抛出。

        Notes
        -----
        * 构造时记录 ``_dtype`` 对象、``_dtype_token`` 字符串、shape
          元组与（Torch 的）``_version`` 基准；不复制 gauge。
        * 缓存的字段表初始为空 ``OrderedDict``，首次 ``get`` 才触发
          ``plaquette_clover``。
        """
        if (not isinstance(gauge_immutable, (bool, np.bool_))
                or not bool(gauge_immutable)):
            raise ValueError(
                "FieldStrengthCache 当前只支持 gauge_immutable=True；"
                "可控变更请先更新 gauge 再调用 refresh()")
        if (isinstance(max_entries, (bool, np.bool_))
                or not isinstance(max_entries, (int, np.integer))
                or not 1 <= int(max_entries) <= 6):
            raise ValueError("max_entries 必须是 1..6 的非布尔整数")
        backend_name = get_backend_name()
        concrete_backend = _array_backend_name(gauge)
        if concrete_backend != backend_name:
            raise ValueError(
                "FieldStrengthCache 的 gauge backend 必须与 active backend 一致: "
                f"expected {backend_name}, got {concrete_backend}")
        self._gauge = gauge
        self._flow_time = flow_time
        self._gauge_immutable = bool(gauge_immutable)
        self._max_entries = int(max_entries)
        self._backend_name = backend_name
        self._device = _array_device_token(gauge, backend_name)
        if _active_device_token(backend_name) != self._device:
            raise ValueError(
                "FieldStrengthCache 的 active device 与 gauge device 不一致")
        self._dtype = gauge.dtype
        self._dtype_token = _dtype_token(gauge.dtype)
        self._shape = tuple(gauge.shape)
        # Torch 张量可用 O(1) 的 _version 计数检测原地写；numpy/cupy 为 None。
        self._torch_gauge_version = (
            _torch_version(gauge) if backend_name == "torch" else None)
        self._fields = OrderedDict()

    @property
    def cached_pairs(self):
        """当前驻留的规范场对 ``(mu,nu)``（``mu<nu``），按字典序升序返回。

        返回 tuple（排序后的键），不暴露内部 OrderedDict；用于诊断缓存
        命中/驻留状态。空缓存返回 ``()``；元素个数不超过
        ``max_entries``（缓存自持张量数）。
        """
        return tuple(sorted(self._fields))

    @property
    def gauge(self):
        """缓存绑定的具体 gauge 对象（强引用，原样返回，不拷贝）。

        这是构造时传入的同一个对象；缓存上下文校验以对象恒等
        （``is``）比较它。修改它前须遵守不可变/refresh 契约。
        """
        return self._gauge

    @property
    def flow_time(self):
        """构造时绑定的可选流时间身份 token（未指定为 None）。

        仅作为上下文身份（不参与数值）；请求必须携带相等 token。
        """
        return self._flow_time

    @property
    def backend(self):
        """构造时绑定的具体后端名称（``'numpy'``/``'cupy'``/``'torch'``）。"""
        return self._backend_name

    @property
    def device(self):
        """构造时绑定的 gauge 设备 token（numpy 为 None）。

        Torch 为 ``str(gauge.device)``，CuPy 为设备 id（int 或字符串）。
        """
        return self._device

    @property
    def dtype(self):
        """构造时绑定的 gauge dtype 对象（原 dtype 引用，用于诊断展示）。"""
        return self._dtype

    @property
    def gauge_immutable(self):
        """调用者声明的 gauge 不可变标志（当前构造仅允许 True）。"""
        return self._gauge_immutable

    @property
    def max_entries(self):
        """缓存自己最多驻留的规范完整场强张量个数（1..6，默认 6）。"""
        return self._max_entries

    @property
    def mutation_detection(self):
        """返回该缓存的变更检测模式字符串。

        ``'torch_version'``：构造时有 Torch ``_version`` 计数可用，每次
        ``get`` 会 O(1) 检查并自动失效；``'immutable_refresh'``：无计数
        （numpy/cupy/旧 torch），依赖调用者声明不可变并在受控更新后
        ``refresh()``。
        """
        if self._torch_gauge_version is not None:
            return "torch_version"
        return "immutable_refresh"

    @staticmethod
    def _same_flow_time(expected, actual):
        """比较两个 flow_time token 是否相同（同一对象或 ``==`` 为真）。

        ``is`` 快速路径兼容 NaN/不可哈希对象；``==`` 异常（如数组真值
        歧义）视为不匹配返回 False，不向外泄漏比较异常。
        """
        if expected is actual:
            return True
        try:
            return bool(expected == actual)
        except (TypeError, ValueError):
            return False

    def _validate_context(self, gauge, flow_time):
        """校验请求上下文是否仍与缓存绑定上下文一致。

        检查：可选 ``gauge`` 是否同一对象；``flow_time`` 是否相等；
        活动后端与 gauge 具体数组族是否仍为构造时后端；gauge 与活动
        后端设备是否仍匹配；gauge dtype token 与 shape 是否未变。
        任一不符抛 ``ValueError``（不静默复用跨上下文张量）。
        """
        if gauge is not None and gauge is not self._gauge:
            raise ValueError(
                "FieldStrengthCache 只能用于构造它的同一 gauge 对象")
        if not self._same_flow_time(self._flow_time, flow_time):
            raise ValueError(
                "FieldStrengthCache 的 flow_time 与请求不一致；"
                "请为每个流时间显式创建新 cache")
        concrete_backend = _array_backend_name(self._gauge)
        if (get_backend_name() != self._backend_name
                or concrete_backend != self._backend_name):
            raise ValueError(
                "FieldStrengthCache 的 active/concrete backend 与绑定上下文不一致")
        if _array_device_token(self._gauge, self._backend_name) != self._device:
            raise ValueError("FieldStrengthCache 的 gauge device 与绑定上下文不一致")
        if _active_device_token(self._backend_name) != self._device:
            raise ValueError(
                "FieldStrengthCache 的 active device 与绑定上下文不一致")
        if _dtype_token(self._gauge.dtype) != self._dtype_token:
            raise ValueError("FieldStrengthCache 的 gauge dtype 已改变")
        if tuple(self._gauge.shape) != self._shape:
            raise ValueError("FieldStrengthCache 的 gauge shape 已改变")

    def _check_torch_version(self):
        """若为 Torch 缓存且 gauge 的 ``_version`` 变化，则清空旧场强。

        对非 Torch 缓存（``_torch_gauge_version is None``）直接返回。
        检测到版本变更时调用 ``clear()`` 并把基准更新到当前版本；
        这覆盖 Torch-tracked 原地写，但不覆盖经外部别名绕过版本计数
        的写（那种情况仍需调用者 ``refresh``）。
        """
        if self._torch_gauge_version is None:
            return
        version = _torch_version(self._gauge)
        if version != self._torch_gauge_version:
            self.clear()
            self._torch_gauge_version = version

    def get(self, mu, nu, *, gauge=None, flow_time=None):
        """取回指定 Lorentz 对的 Clover 场强 ``F_{mu nu}``（懒惰计算）。

        请求先校验 ``(mu,nu)`` 为不同方向（否则 ``ValueError``），再验证
        上下文（可选传入 ``gauge`` 必须是同一对象、``flow_time`` 必须
        匹配构造 token），并检查 Torch 版本是否需失效。随后把请求规范
        化为 ``canonical=(min,max)``：命中时更新 LRU 顺序并复用；未命中
        时先按 LRU 淘汰（若已达 ``max_entries``）再调用
        ``plaquette_clover`` 计算规范场并插入。若请求方向为降序
        （``mu>nu``），返回 ``−F_{canonical}``（反对称性，无需再算）。

        Parameters
        ----------
        mu, nu : int
            Lorentz 方向标签 0=x,1=y,2=z,3=t，必须不同且非 bool。
        gauge : array-like or None, default None
            可选；若提供必须与构造时 gauge 是同一对象，仅用于额外
            身份确认（不会切换缓存绑定对象）。
        flow_time : any, default None
            请求上下文流时间 token，必须与构造时 ``flow_time`` 相等
            （None 表示要求构造也是 None）。

        Returns
        -------
        backend array, shape (Nt,Nz,Ny,Nx,Nc,Nc)
            规范键场强或其负值；与 gauge 同后端/设备，dtype 为
            ``plaquette_clover`` 输出 dtype（通常 complex64/128）。

        Raises
        ------
        ValueError
            ``(mu,nu)`` 非法/相同，或上下文不匹配（gauge 对象、flow_time、
            后端、设备、dtype、shape 任一变化）。
        """
        mu, nu = _validate_lorentz_pair(mu, nu)
        self._validate_context(gauge, flow_time)
        self._check_torch_version()
        canonical = (mu, nu) if mu < nu else (nu, mu)
        if canonical in self._fields:
            field = self._fields[canonical]
            # LRU：命中后移到末尾，淘汰时从最旧（开头）弹出。
            self._fields.move_to_end(canonical)
        else:
            # Evict before evaluating the full lattice field, so a miss never
            # makes cache-owned residency exceed max_entries even transiently.
            # 先淘汰再计算，避免未命中时瞬态超过 max_entries 的内存上限。
            if len(self._fields) >= self._max_entries:
                self._fields.popitem(last=False)
            field = plaquette_clover(
                self._gauge, canonical[0], canonical[1])
            self._fields[canonical] = field
        # 场强反对称：F_{nu mu} = -F_{mu nu}，反向请求无需二次计算。
        return field if mu < nu else -field

    def refresh(self, *, gauge=None, flow_time=None):
        """在调用者受控更新 gauge 后使所有缓存场强失效（返回 self）。

        适用场景：NumPy/CuPy 数组没有 O(1) 可读的修改计数器，Torch 通过
        外部别名写入也可能绕过 ``_version``。在保证 gauge 的 dtype/
        shape/device/对象身份均未改变的前提下，更新 gauge 内容后调用
        本方法清空缓存并刷新 Torch 版本基准；若 dtype/shape/device 或
        对象身份改变，必须重新构造缓存（本方法上下文校验会抛
        ``ValueError``）。

        Parameters
        ----------
        gauge : array-like or None, default None
            可选同一性确认：提供且不是构造对象时抛 ``ValueError``。
        flow_time : any, default None
            请求上下文 token，须与构造 token 一致。

        Returns
        -------
        FieldStrengthCache
            ``self``，便于链式调用。

        Raises
        ------
        ValueError
            上下文不一致（对象/flow_time/后端/设备/dtype/shape）。
        """
        self._validate_context(gauge, flow_time)
        self.clear()
        self._torch_gauge_version = _torch_version(self._gauge)
        return self

    def clear(self):
        """清空所有已缓存场强张量（释放对它们的引用），保留绑定元数据。

        不清除 gauge 强引用、flow_time、shape/ dtype/ device 等上下文；
        清空后下一次 ``get`` 会重新触发 Clover 计算。
        """
        self._fields.clear()


# ═══════════════════════════════════════════════════════════════════
# Tensor4 = ½ ε_{μνρσ}（Levi-Civita，系数查表）
# ═══════════════════════════════════════════════════════════════════

def build_tensor4() -> np.ndarray:
    """构造系数表 ``Tensor4[μ,ν,ρ,σ] = ½·ε_{μνρσ}``（donghx Operator.py 原版）。

    通过统计排列逆序数（比较各指标大小并计数）生成 4 维 Levi-Civita
    符号：仅当 ``(i,j,k,l)`` 是 0..3 的排列时非零，偶排列 +1、奇排列
    −1；最后整体乘 ``½``（对应 ``F̃_{μν}=½ ε F``）。返回
    ``np.zeros((4,4,4,4), float64)`` 的常量表，模块加载时调用一次并
    缓存为 ``_TENSOR4``。该 numpy 常量不随后端切换；使用时由各函数
    转换为当前后端标量。
    """
    T = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            a = 1.0 if i > j else 0.0
            for k in range(4):
                b = (1.0 if i > k else 0.0) + (1.0 if j > k else 0.0)
                for l in range(4):
                    c = ((1.0 if i > l else 0.0)
                         + (1.0 if j > l else 0.0)
                         + (1.0 if k > l else 0.0))
                    if len({i, j, k, l}) == 4:
                        # a+b+c 是排列 (i,j,k,l) 的逆序数；偶数→+1，奇数→−1。
                        T[i, j, k, l] = 1.0 if int(a + b + c) % 2 == 0 else -1.0
    return 0.5 * T


_TENSOR4 = build_tensor4()


def plaquette_clover(g, mu: int, nu: int):
    """四叶 Clover 场强 ``F_{μν} = (−i/8) Σ_k (P_k − P_k†)``（legacy 未去迹）。

    以格点 x 为中心，用 ``roll`` 平移分别取 x 周围四个相邻顶点处的
    相同 μν 取向 plaquette 链接组合（代码中记为 P1..P4，均以 x 处
    链接索引表达），每片与其厄米共轭相减后求和，再乘 −i/8 得到
    反厄米组合的厄米化场强。**不扣除颜色迹**（与
    ``pyqcd.gauge.clover_field_strength`` 默认无迹实现不同）；这是
    docker-v20260805/donghx 的原始 OPE 基元，用于 legacy 对照。

    实现把四个 plaquette 显式写为批量 ``matmul``（等价于 cuBLAS，
    与 einsum 逐位一致）；回程使用 ``.conj().transpose(0,1,2,3,5,4)``
    做颜色矩阵共轭转置（``tr=(0,1,2,3,5,4)`` 交换最后两轴）。

    Parameters
    ----------
    g : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组；方向标签 0=x,1=y,2=z,3=t，对应轴 ``3−mu`` /
        ``3−nu``。函数不显式转换/验证 gauge 整体布局（由上层负责）。
    mu, nu : int
        两个不同的 Lorentz 方向标签（非 bool 0..3），分别经
        ``_validate_lorentz_pair`` 校验；若 mu>nu，内部交换为升序计算
        并在返回前取负（利用 F_{νμ}=−F_{μν}）。

    Returns
    -------
    backend array, shape (Nt,Nz,Ny,Nx,Nc,Nc)
        复数 Clover 场强（dtype 由输入 gauge 与乘法提升决定，通常
        complex64/128）。若输入 ``mu>nu``，结果已按反对称性取负。

    Raises
    ------
    ValueError
        方向非法或 mu==nu（由 ``_validate_lorentz_pair`` 抛出）。

    Notes
    -----
    * 平移使用 ``cp.roll(g, 1, axis=...)`` 取 x−方向 链接；随后再
      ``roll(..., -1)`` 回到相对 x 的原位，构成以 x 为中心的四个
      顶点取向。
    * 归一化系数 ``−i/8`` 以 ``cp.array(-1j, dtype=ans.dtype)`` 和
      ``cp.array(8.0, dtype=ans.real.dtype)`` 构造，保持后端/精度；
      输出不做无迹投影、不做任何格距单位换算。
    * 输入 gauge 的 shape/dtype 不在此处校验；对 CuPy/NumPy/Torch
      的适配由 ``get_backend`` 提供。该函数不写盘、不缓存（缓存由
      ``FieldStrengthCache`` 在外层实现）。
    """
    mu, nu = _validate_lorentz_pair(mu, nu)
    # 只按 mu<nu 计算一份，反向请求最后取负（F_{νμ} = -F_{μν}）。
    reverse = mu > nu
    if reverse:
        mu, nu = nu, mu
    cp = get_backend()
    m = cp.matmul
    a_mu = 3 - mu   # 空间轴
    a_nu = 3 - nu

    # g_lu = U(x−μ)，g_rd = U(x−ν)，g_ld = U(x−μ−ν)；roll(+1) 使 result[x]=g[x−1]。
    g_lu = cp.roll(g, 1, axis=a_mu)
    g_rd = cp.roll(g, 1, axis=a_nu)
    g_ld = cp.roll(g_lu, 1, axis=a_nu)

    tr = (0, 1, 2, 3, 5, 4)  # 共轭转置（色指标 Hermitian 共轭，交换最后两轴）

    # P1 = P_{μν}（einsum→cuBLAS matmul 等价改写，逐位一致）
    # 四个因子依次取：U_μ(x)、U_ν(x+μ)、U_μ†(x+ν)、U_ν†(x)。
    p1 = m(g[..., mu, :, :],
           cp.roll(g, -1, axis=a_mu)[..., nu, :, :])
    p1 = m(p1, cp.roll(g, -1, axis=a_nu)[..., mu, :, :].conj()
           .transpose(*tr))
    p1 = m(p1, g[..., nu, :, :].conj().transpose(*tr))

    # P2：roll(g_lu,-1,axis=a_mu)[x]=g[x]，roll(g_lu,-1,axis=a_nu)[x]=g[x−μ+ν]，
    # g_lu[x]=g[x−μ]。故四项为
    # U_ν(x) · U_μ†(x−μ+ν) · U_ν†(x−μ) · U_μ(x−μ)。
    p2 = m(cp.roll(g_lu, -1, axis=a_mu)[..., nu, :, :],
           cp.roll(g_lu, -1, axis=a_nu)[..., mu, :, :].conj()
           .transpose(*tr))
    p2 = m(p2, g_lu[..., nu, :, :].conj().transpose(*tr))
    p2 = m(p2, g_lu[..., mu, :, :])

    # P3：g_ld[x]=g[x−μ−ν]；roll(g_ld,-1,a_nu)[x]=g[x−μ]，
    # roll(g_ld,-1,a_mu)[x]=g[x−ν]。四项为
    # U_μ†(x−μ) · U_ν†(x−μ−ν) · U_μ(x−μ−ν) · U_ν(x−ν)。
    p3 = m(cp.roll(g_ld, -1, axis=a_nu)[..., mu, :, :].conj()
           .transpose(*tr),
           g_ld[..., nu, :, :].conj().transpose(*tr))
    p3 = m(p3, g_ld[..., mu, :, :])
    p3 = m(p3, cp.roll(g_ld, -1, axis=a_mu)[..., nu, :, :])

    # P4：g_rd[x]=g[x−ν]；roll(g_rd,-1,a_mu)[x]=g[x+μ−ν]，
    # roll(g_rd,-1,a_nu)[x]=g[x]。四项为
    # U_ν†(x−ν) · U_μ(x−ν) · U_ν(x+μ−ν) · U_μ†(x)。
    p4 = m(g_rd[..., nu, :, :].conj().transpose(*tr),
           g_rd[..., mu, :, :])
    p4 = m(p4, cp.roll(g_rd, -1, axis=a_mu)[..., nu, :, :])
    p4 = m(p4, cp.roll(g_rd, -1, axis=a_nu)[..., mu, :, :].conj()
           .transpose(*tr))

    # 四片 P − P† 求和：整体为反厄米；乘 −i/8 后为厄米场强。
    ans = (p1 - p1.conj().transpose(*tr)
           + p2 - p2.conj().transpose(*tr)
           + p3 - p3.conj().transpose(*tr)
           + p4 - p4.conj().transpose(*tr))
    field = (cp.array(-1j, dtype=ans.dtype) * ans
             / cp.array(8.0, dtype=ans.real.dtype))
    return -field if reverse else field


def compute_dual_field_strength(F_dict: dict, mu: int, nu: int):
    """计算对偶场强 ``F̃_{μν} = ½ Σ_{ρσ} ε_{μνρσ} F_{ρσ}``。

    利用模块常量 ``_TENSOR4 = ½ε`` 遍历 ``ρ,σ``；对每个非零系数项通过
    ``_lookup_field`` 从字典取有序场强（自动处理 canonical/有序键与
    反对称符号），缺失的分量跳过。若所有所需分量都缺失则抛
    ``ValueError``。

    Parameters
    ----------
    F_dict : Mapping
        键为 ``(mu, nu)`` Lorentz 对的字典/映射，值形状与规范场空间
        格点相同的场强数组（``(Nt,Nz,Ny,Nx,Nc,Nc)``）。必须是带
        ``.get`` 的映射（例如 ``{(0,1): F01, ...}``，可由
        ``plaquette_clover`` 或 ``pyqcd.gauge.clover_field_strength`` 构造）。
    mu, nu : int
        待求对偶场强的 Lorentz 方向标签（不同方向，非 bool 0..3）。

    Returns
    -------
    backend array, shape (Nt,Nz,Ny,Nx,Nc,Nc)
        ``F̃_{mu nu}``；dtype 与输入场强/后端一致（系数 ½ 转换为同
        dtype 后乘加）。

    Raises
    ------
    ValueError
        ``mu==nu``/方向非法；或字典中没有任何构造 F̃ 所需的非零
        Lorentz 分量（错误消息列出全部允许的 ``(rho,sigma)`` 对）。
    TypeError
        ``F_dict`` 不是带 ``.get`` 的映射对象。

    Notes
    -----
    * 因为 ``_TENSOR4`` 已含 ½，循环中的 ``term = coeff * F_rs`` 直接
      累加即为 ``½ Σ ε F``，无需再除 2。
    * 传入的 ``F_dict`` 可在 ``gluon_ope_operator_z0`` 中只含所需
      canonical 键；``_lookup_field`` 对反向键返回负号，确保 F̃ 的
      反对称性正确。
    """
    mu, nu = _validate_lorentz_pair(mu, nu)
    if not hasattr(F_dict, "get"):
        raise TypeError(
            "F_dict must be a mapping keyed by Lorentz pairs (mu, nu); got "
            f"{type(F_dict).__name__}. Build it with "
            "{(mu, nu): pyqcd.gauge.clover_field_strength(U, mu, nu)}."
        )
    cp = get_backend()
    result = None
    for rho in range(4):
        for sigma in range(4):
            coeff = _TENSOR4[mu, nu, rho, sigma]
            if abs(coeff) < 1e-10 or rho == sigma:
                continue
            F_rs = _lookup_field(F_dict, rho, sigma)
            if F_rs is None:
                continue
            term = cp.array(coeff, dtype=F_rs.dtype) * F_rs
            # 首个非零项初始化 result，之后逐项累加（保持逐位一致求和序）。
            result = term if result is None else result + term
    if result is None:
        raise ValueError(
            f"F_dict has none of the components needed for F~_{{{mu}{nu}}}; "
            "it must contain at least one of "
            f"{[(rho, sigma) for rho in range(4) for sigma in range(4) if rho != sigma]}."
        )
    return result


def _canonical_pair(mu, nu):
    """返回反对称 Lorentz 对的唯一规范存储键：``(min(mu,nu), max(mu,nu))``。

    先由 ``_validate_lorentz_pair`` 校验方向合法且不同；返回 Python
    int 二元组，用于字典键/去重。
    """
    mu, nu = _validate_lorentz_pair(mu, nu)
    return (mu, nu) if mu < nu else (nu, mu)


def _lookup_field(F_dict, mu, nu):
    """按有序 Lorentz 对从场强字典取值，并正确处理反对称符号。

    查找优先级（兼容直接构造的 legacy 字典与 canonical 存储）：
    1. 精确有序键 ``(mu,nu)`` 存在 → 原样返回；
    2. canonical 键 ``(min,max)`` 存在 → ``mu<nu`` 返回它，否则返回
       ``-field``；
    3. 反向键 ``(nu,mu)`` 存在 → 返回 ``-reverse``（即补上反对称）
    4. 都没有 → 返回 ``None``（由调用方决定报错/跳过）。

    Parameters
    ----------
    F_dict : Mapping
        键为 Lorentz 对、值为场强数组的映射。
    mu, nu : int
        有序方向标签（不同，经 ``_validate_lorentz_pair`` 校验）。

    Returns
    -------
    backend array or None
        请求的有序场强 ``F_{mu nu}``；缺失返回 ``None``。

    Notes
    -----
    本模块 OPE 内部只存 canonical 键，所以“反向请求”只是符号操作，
    不会触发额外 Clover 计算；第三步的反向键仅为旧字典兼容。
    """
    mu, nu = _validate_lorentz_pair(mu, nu)
    exact = F_dict.get((mu, nu))
    if exact is not None:
        return exact
    canonical = _canonical_pair(mu, nu)
    field = F_dict.get(canonical)
    if field is not None:
        return field if mu < nu else -field
    reverse = F_dict.get((nu, mu))
    if reverse is not None:
        return -reverse
    return None


def _canonicalize_pairs(pairs):
    """把 Lorentz 对集合映射为去重后的 canonical 键集合
    ``{(min,max)}``（经 ``_canonical_pair`` 校验）。

    用于在 OPE 前确定需要从缓存/方法解析的场强对。输入为可迭代的
    ``(mu,nu)`` 对（每个都须合法且不同）。返回 Python set。
    """
    return {_canonical_pair(mu, nu) for mu, nu in pairs}


def _field_strength(gauge, mu, nu, field_strength_cache=None,
                    flow_time=None):
    """解析单个有序场强 ``F_{mu nu}``：有显式缓存走缓存，否则现算。

    Parameters
    ----------
    gauge : array-like
        规范链接数组（传给 ``plaquette_clover`` 或作为缓存上下文校验
        的 gauge 参数）。
    mu, nu : int
        有序 Lorentz 方向（不同）。
    field_strength_cache : FieldStrengthCache or None, default None
        若提供，调用 ``cache.get(mu, nu, gauge=gauge, flow_time=flow_time)``
        并返回（含反对称符号）；否则用 canonical 方向调用
        ``plaquette_clover`` 并在 ``mu>nu`` 时取负（与缓存路径等价）。
    flow_time : any, default None
        仅在缓存路径传给 ``cache.get`` 做上下文 token 匹配。

    Returns
    -------
    backend array, shape (Nt,Nz,Ny,Nx,Nc,Nc)
        有序场强 ``F_{mu nu}``。
    """
    mu, nu = _validate_lorentz_pair(mu, nu)
    if field_strength_cache is None:
        canonical = _canonical_pair(mu, nu)
        field = plaquette_clover(gauge, canonical[0], canonical[1])
        return field if mu < nu else -field
    return field_strength_cache.get(
        mu, nu, gauge=gauge, flow_time=flow_time)


def gluon_ope_operator_z0(gauge, mu: int, nu: int, z_dir: int, delta_z: int,
                          Nt: int, Nx: int, compute_dtype=None, *,
                          mu2: int | None = None, nu2: int | None = None,
                          direction: int = 1,
                          second_insert: str = "Ftilde",
                          field_strength_cache: FieldStrengthCache | None = None,
                          flow_time=None, sum_kind: str = "full",
                          normalization: str = "bare_spatial_sum",
                          output_projection: str | None = None,
                          field_projection: str = "legacy_untraced"):
    """直线 Wilson 线胶子 OPE ``O_{μν;μ₂ν₂}(z)``（z=0..delta_z−1，全部时间片）。

    默认实现（+z 支、双 F̃ 插入）::

        O_{μν;μ₂ν₂}(z)
          = Σ_{x} Tr[ F_{μν}(x+z·ẑ) · W†(x+z→x)
                      · F̃_{μ₂ν₂}(x) · W(x→x+z) ]

    ``z=0`` 退化为 ``Σ_x Tr[F_{μν}(x) F_second(x)]``；``z>0`` 按
    ``z_dir`` 方向用滚动链接构造前后向 Wilson 线。算法照抄
    docker-v20260805 ``compute_ope.py`` 的 donghx roll 实现（不 import
    ``refer``），并扩展了独立第二 Lorentz 对、−z 支、显式缓存/投影/
    元数据参数。

    Parameters
    ----------
    gauge : array-like, shape (Nt0,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组（t,z,y,x 布局；最后两轴颜色）。方向标签
        0=x,1=y,2=z,3=t，轴 ``3−direction``。要求 7 维且颜色维可被
        einsum ``tzyxab,tzyxba->tzyx`` 处理；不在此函数内做完整
        ``_validate_gauge``（只通过场强解析/缓存间接约束）。
    mu, nu : int
        第一个插入的 Lorentz 对（非 bool 0..3，mu≠nu）。
    z_dir : int
        Wilson 线方向，必须为空间 0=x,1=y,2=z（3=t 禁用）。
    delta_z : int
        保存的 z 步数（≥0 非 bool 整数）；输出 z 轴长度即为此值。
        每次 ``zi`` 对应格距 ``zi·a``。
    Nt : int
        时间长度参数（≥1 非 bool 整数）；用于分配输出
        ``(delta_z, Nt)`` 并作为传入元数据/切片长度契约。**应与
        ``gauge.shape[0]`` 一致**——代码不显式比较；不一致时后续
        赋值/广播会失败或产生错误结果。
    Nx : int
        空间长度兼容参数（≥1 非 bool 整数）；在本内核中只做合法性
        校验，不参与求和范围（空间求和通过 ``axis=(1,2,3)`` 自动
        覆盖全部空间格点）。
    compute_dtype : np.dtype/str/None, default None
        输出计算/返回 dtype；None 时跟随 ``gauge.dtype``。只允许
        ``complex64``/``complex128``（由 ``_validate_compute_dtype``
        校验，其他抛 ``TypeError``）。注意输出文件/数组为 host NumPy，
        不是活动后端数组。
    mu2, nu2 : int or None, default None
        第二个插入的 Lorentz 对（可独立于 ``(mu,nu)``，用于
        gauge_fix_helicity 交叉混合如 (3,0;2,1)）；None 时分别沿用
        ``mu``/``nu``。必须为不同方向。
    direction : int, default 1
        Wilson 线方向符号，只能为 +1（+z 支）或 −1（−z 支：仍沿
        ``z_dir`` 轴，但取负间隔；见 Notes）。
    second_insert : str, default ``"Ftilde"``
        第二插入类型：``"Ftilde"``（对偶场强，默认，legacy dual）或
        ``"F"``（同族 F·F）；其他字符串抛 ``ValueError``。
    field_strength_cache : FieldStrengthCache or None, default None
        可选、显式绑定本次 gauge/flow_time 的场强缓存。提供时所有
        所需 Lorentz 对都通过 ``cache.get`` 获取（惰性/LRU/上下文
        校验）；不提供时保留逐对调用 ``plaquette_clover`` 的计算路径。
    flow_time : any, default None
        传给显式缓存的流时间身份 token（不参与数值计算）；缓存
        绑定的 token 不匹配会抛 ``ValueError``。
    sum_kind : str, default ``"full"``
        空间求和类型；当前仅支持 ``"full"``（对全部三个空间轴求和）。
    normalization : str, default ``"bare_spatial_sum"``
        归一化标签；当前仅支持 ``"bare_spatial_sum"``（裸空间求和，
        不叠加额外归一/重整化因子）。
    output_projection : {None, "real", "complex"}, default None
        输出投影：``"real"`` 保留 legacy 实部（输出先写实数再转
        complex dtype），``"complex"`` 保留复数。None 时使用 legacy
        推断：同一 Lorentz 对且 +z（``cross=False, direction>0``）只
        保存实部；交叉对或 −z 保留复数。显式值优先于 legacy 推断。
    field_projection : str, default ``"legacy_untraced"``
        场强投影标签；当前仅支持 ``"legacy_untraced"``（有限格距
        ``plaquette_clover`` 原始未去迹场强）。本函数不冒充
        ``pyqcd.gauge`` 的无迹 SU(N) Clover 观测量。

    Returns
    -------
    np.ndarray, shape (delta_z, Nt), dtype complex64 or complex128
        **host NumPy** 数组（由 ``_to_cpu`` 汇总后构造），轴序
        ``(z, t)``。当 legacy/显式投影为 real 时，数组虚部为 0（值来自
        ``arr_cpu.real`` 写入 float64 后 astype 到目标复数 dtype）；
        complex 时保留虚部。

    Raises
    ------
    TypeError
        ``compute_dtype`` 非法（非 complex64/128）；或 ``field_projection``
        等枚举非法时由 ``_validate_ope_enum`` 抛 ``ValueError``（见下）。
    ValueError
        ``delta_z<0``/``Nt<1``/``Nx<1``、方向非法或相等、第二对非法、
        ``second_insert``/``sum_kind``/``normalization``/
        ``output_projection``/``field_projection`` 不在闭集、或
        ``field_strength_cache`` 上下文不匹配时抛出；``_lookup_field``
        返回 None 的“场强未能解析”也抛 ``ValueError``。

    Notes
    -----
    * **Legacy 实部约定**：``cross=False`` 且 ``direction>0`` 且未给
      ``output_projection`` 时 ``complex_out=False``，``ope`` 为
      float64 host 数组，只保存结果的实部（与原 donghx 脚本一致）；
      ``cross=True`` 或 ``direction<0`` 时保留复数。这并不表示 −z 与
      +z 之间有被证明的共轭关系——只是 legacy 输出行为。
    * **场强集合**：先计算 ``need_pairs``：
      - 若 ``second_insert="F"``：加入 ``(mu,nu)`` 与 ``(mu2,nu2)`` 的
        canonical 键；
      - 若 ``"Ftilde"``：加入 ``(mu,nu)``，并加入 ``_TENSOR4[mu2,nu2]``
        非零项对应的全部 ``(rho,sigma)`` canonical 键，随后
        ``compute_dual_field_strength`` 在该子字典上构造 F̃。因此当
        (mu2,nu2) 与 (mu,nu) 不同时，F_dict 可能含多个对（最多 6 个）。
    * **−z 支的实现**：``direction<0`` 时取 ``F(x−z·ẑ)``，前段乘
      ``U(x−z … x)`` 正向后段乘 ``U†(x … x−z)``；系数用显式
      ``direction`` 控制，不根据模式推断共轭关系。
    * **求值顺序**：z=0 走快速路径（单次 einsum ``tzyxab,tzyxba->tzyx``
      后对空间轴求和）；z>0 逐 ``zi`` 做前后向链乘，最后取颜色迹
      ``...aa->...`` 并对空间轴求和。最终每个 ``(zi,t)`` 写入 host
      数组；因此内存峰值主要是 2 个完整场强张量 + 当前 ope 张量，
      与 ``delta_z`` 无线性增长（输出很小）。
    * ``Nx`` 仅作接口兼容；本内核的求和由 ``spatial_axes=(1,2,3)``
      自动覆盖任意空间尺寸。``z_dir`` 轴为 ``3−z_dir``。
    * 不执行梯度流、Z_R、混合、CS 核/NLO 匹配或连续外推；这些在上层
      ``renorm`` 管线中完成。
    """
    cp = get_backend()
    # 参数校验顺序：先 extent/ dtype，再 Lorentz 对/空间方向/符号/枚举。
    delta_z = _validate_lattice_extent(delta_z, "delta_z", 0)
    Nt = _validate_lattice_extent(Nt, "Nt", 1)
    Nx = _validate_lattice_extent(Nx, "Nx", 1)
    compute_dtype = _validate_compute_dtype(compute_dtype, gauge.dtype)
    mu, nu = _validate_lorentz_pair(mu, nu)
    if mu2 is None:
        mu2 = mu
    if nu2 is None:
        nu2 = nu
    mu2, nu2 = _validate_lorentz_pair(mu2, nu2)
    z_dir = _validate_spatial_direction(z_dir, "z_dir")
    direction = _validate_ope_direction(direction)
    second_insert = _validate_ope_enum(
        second_insert, _OPE_INSERTS, "second_insert")
    _validate_ope_enum(sum_kind, _OPE_SUM_KINDS, "sum_kind")
    _validate_ope_enum(
        normalization, _OPE_NORMALIZATIONS, "normalization")
    if output_projection is not None:
        output_projection = _validate_ope_enum(
            output_projection, _OPE_PROJECTIONS, "output_projection")
    field_projection = _validate_ope_enum(
        field_projection, _OPE_FIELD_PROJECTIONS, "field_projection")

    z_axis = 3 - z_dir   # Wilson 线方向的空间轴（方向标签→tzyx 坐标轴）
    # 交叉对：第二插入 Lorentz 对不同于第一对；legacy 规则下交叉对保留复数。
    cross = (mu2 != mu) or (nu2 != nu)
    # 输出投影优先级：显式 output_projection > legacy 推断（同对 +z 取实部）。
    complex_out = (
        bool(cross or direction < 0)
        if output_projection is None else output_projection == "complex")

    # 决定需要解析哪些 canonical 场强对：
    # - second_insert='F'：只需两对自身的 F；
    # - 'Ftilde'：需要 (mu,nu) 以及 ½ε tensor 非零项涉及的全部 F_{rho sigma}。
    need_pairs = {_canonical_pair(mu, nu)}
    if second_insert == "F":
        need_pairs.add(_canonical_pair(mu2, nu2))
    else:
        dual_pairs = []
        for rho in range(4):
            for sigma in range(4):
                if abs(_TENSOR4[mu2, nu2, rho, sigma]) > 1e-10 \
                        and rho != sigma:
                    dual_pairs.append((rho, sigma))
        need_pairs.update(_canonicalize_pairs(dual_pairs))

    # 逐 canonical 对解析场强：有显式 cache 走 cache，否则现算 Clover。
    # sorted 保证计算/缓存访问顺序确定。
    F_dict = {pair: _field_strength(
                  gauge, pair[0], pair[1], field_strength_cache, flow_time)
              for pair in sorted(need_pairs)}
    F = _lookup_field(F_dict, mu, nu)
    if second_insert == "Ftilde":
        # 对偶插入：由已解析的 canonical 字典线性组合 ½ε F。
        F_second = compute_dual_field_strength(F_dict, mu2, nu2)
    else:
        F_second = _lookup_field(F_dict, mu2, nu2)
    del F_dict

    if F is None or F_second is None:
        raise ValueError("OPE 所需的场强未能从 canonical field dictionary 解析")

    U_z = gauge[..., z_dir, :, :]   # (Nt,Nz,Ny,Nx,3,3)

    spatial_axes = (1, 2, 3)
    # legacy 输出 host 数组：complex 时 complex128；real 路径先存 float64。
    out_dtype = np.complex128 if complex_out else np.float64
    ope = np.zeros((delta_z, Nt), dtype=out_dtype)

    def _store(zi, arr_cpu):
        """把第 zi 个 z 切片的 host 空间和写入输出（real 路径取实部）。"""
        ope[zi] = arr_cpu if complex_out else arr_cpu.real

    for zi in range(delta_z):
        if zi == 0:
            # z=0 快速路径：无 Wilson 线，两场强逐点颜色全收缩后对空间求和。
            # einsum 下标 "tzyxab,tzyxba->tzyx" 要求 gauge 恰为 4 空间轴+2 色轴。
            ope_t = cp.einsum("tzyxab,tzyxba->tzyx", F, F_second)
            _store(0, _to_cpu(cp.sum(ope_t, axis=spatial_axes)))
            continue

        if direction > 0:
            # +z：F(+z)·U† 链 → F_second(0) → U 链（compute_ope.py 原算法）
            # roll(F,-zi)[x]=F[x+zi]；回程段逐步取 U†(x+zi-1 ... x)，
            # transpose(0,1,2,3,5,4) 对 (Nt,Nz,Ny,Nx,Nc,Nc) 交换颜色指标。
            ope_t = cp.roll(F, -zi, axis=z_axis)
            for step in range(zi):
                U_conj = cp.roll(U_z, -(zi - 1 - step), axis=z_axis).conj()
                ope_t = cp.matmul(ope_t, U_conj.transpose(0, 1, 2, 3, 5, 4))
            ope_t = cp.matmul(ope_t, F_second)
            for step in range(zi):
                U_fwd = cp.roll(U_z, -step, axis=z_axis)
                ope_t = cp.matmul(ope_t, U_fwd)
        else:
            # −z（operators_new_z0_mz_mu2）：F(−z)·U 链 → F_second(0)
            # → U† 链。这里只由显式 direction 控制，不推断共轭关系。
            # roll(F,+zi)[x]=F[x−zi]；前段正向 U(x−zi ... x−1)，
            # 后段从 x 返回 x−zi 的 U†。
            ope_t = cp.roll(F, zi, axis=z_axis)
            for step in range(zi):
                U_k = cp.roll(U_z, zi - step, axis=z_axis)
                ope_t = cp.matmul(ope_t, U_k)
            ope_t = cp.matmul(ope_t, F_second)
            for step in range(zi):
                Uc_k = cp.roll(U_z, step + 1, axis=z_axis).conj()
                ope_t = cp.matmul(ope_t, Uc_k.transpose(0, 1, 2, 3, 5, 4))

        # 取颜色迹 ...aa->...，再对三个空间轴求和 → (Nt,)。
        trace = cp.einsum("...aa->...", ope_t)
        _store(zi, _to_cpu(cp.sum(trace, axis=spatial_axes)))

    # 输出统一转换为请求的复数 dtype（host NumPy）。
    return ope.astype(compute_dtype)


def gluon_ope_channel(gauge, channel, delta_z: int, Nt: int, Nx: int,
                      compute_dtype=None, *, field_strength_cache=None,
                      flow_time=None, _operator=None):
    """按完全显式的 :class:`OPEChannelSpec` 求值单条 OPE 通道。

    该包装器把 channel 的**所有**语义字段（含 field_projection 与
    sum_kind/normalization 两个标签）原样转发给 legacy 内核
    ``gluon_ope_operator_z0``，从而保证“元数据描述”和“实际计算”
    不会分叉。它不推断未给出的字段，也不做额外归一化。

    Parameters
    ----------
    gauge : array-like, shape (Nt0,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组；要求当前已为活动后端数组（``gauge.dtype`` 在
        ``_validate_compute_dtype`` 中被读取）。
    channel : OPEChannelSpec
        已经过构造校验的不可变通道描述（方向/Lorentz 对/投影等）。
        非该类型抛 ``TypeError``。
    delta_z, Nt, Nx : int
        透传给内核的 z 步数、时间长度、空间长度参数（校验由内核完成）。
    compute_dtype : np.dtype/str/None, default None
        输出 dtype；None 时取 ``gauge.dtype``；只允许 complex64/128。
        本函数先做一次校验，内核会再解析。
    field_strength_cache : FieldStrengthCache or None, default None
        可选场强缓存，透传给内核；提供时其绑定 gauge/flow_time 必须
        与本次一致。
    flow_time : any, default None
        透传给缓存的流时间 token。
    _operator : callable or None, default None
        内部依赖注入钩子（供 pipeline 兼容契约测试替换内核）；普通
        调用者应保持 None，使用默认 ``gluon_ope_operator_z0``。非
        callable 抛 ``TypeError``。

    Returns
    -------
    np.ndarray, shape (delta_z, Nt), dtype complex64/128
        内核返回的 host 数组；最终投影/实虚部行为由
        ``channel.output_projection`` 决定。

    Raises
    ------
    TypeError
        ``channel`` 非 ``OPEChannelSpec``、``compute_dtype`` 非法或
        ``_operator`` 不可调用。
    ValueError
        内核层参数/上下文校验失败。
    """
    if not isinstance(channel, OPEChannelSpec):
        raise TypeError("channel 必须是 OPEChannelSpec 实例")
    compute_dtype = _validate_compute_dtype(compute_dtype, gauge.dtype)
    operator = gluon_ope_operator_z0 if _operator is None else _operator
    if not callable(operator):
        raise TypeError("_operator 必须是可调用对象")
    # 转发 channel 的全部语义字段（位置参数在前、关键字在后与内核签名一致）。
    return operator(
        gauge, channel.mu, channel.nu, channel.z_dir, delta_z, Nt, Nx,
        compute_dtype,
        mu2=channel.mu2,
        nu2=channel.nu2,
        direction=channel.direction,
        second_insert=channel.second_insert,
        field_strength_cache=field_strength_cache,
        flow_time=flow_time,
        sum_kind=channel.sum_kind,
        normalization=channel.normalization,
        output_projection=channel.output_projection,
        field_projection=channel.field_projection)


def gluon_ff_operator_z0(gauge, mu: int, nu: int, delta_z: int,
                         Nt: int, Nx: int, *, mu2: int | None = None,
                         nu2: int | None = None, direction: int = 1,
                         field_strength_cache: FieldStrengthCache | None = None,
                         flow_time=None):
    """固定规范（无 Wilson 线）FF 关联（照抄 Operator.py operators_FF_z0/_mz）。

    ``F_{μν}(±z·ẑ)`` 与对偶 ``F̃_{μ₂ν₂}(0)`` 逐点颜色收缩后对全空间
    求和，**没有 Wilson 线**；因此仅在已固定规范（Coulomb/Landau）的
    系综上才是规范协变量，用作规范协变 OPE 的系统误差对照通道。
    z 方向按参考实现硬编码为 ``z_dir=2``（即格点轴 ``3−2=1``，z 轴）。

    公式::

        O^FF(z) = Σ_{x} Tr[ F_{μν}(x + direction·z·ẑ) · F̃_{μ₂ν₂}(x) ]

    ``direction=+1`` 取 +z，``direction=-1`` 取 −z；``z=0`` 时
    为 Σ_x Tr[F·F̃]。

    Parameters
    ----------
    gauge : array-like, shape (Nt0,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组。
    mu, nu : int
        第一插入 F_{mu nu} 的 Lorentz 对（不同方向，非 bool 0..3）。
    delta_z : int
        z 步数（非 bool 整数 ≥0）；输出 z 轴长度。
    Nt, Nx : int
        时间/空间长度参数（非 bool 整数 ≥1）；Nt 决定输出第二轴长度，
        应与 gauge.shape[0] 一致；Nx 只做范围校验。
    mu2, nu2 : int or None, default None
        对偶场强 F̃ 的 Lorentz 对；None 时沿用 mu/nu。
    direction : int, default 1
        位移符号 +1 或 −1（必须通过 ``_validate_ope_direction``）。
    field_strength_cache : FieldStrengthCache or None, default None
        可选缓存；提供时所有所需 F 对均经其 ``get`` 获取并校验上下文。
    flow_time : any, default None
        透传给缓存的流时间 token。

    Returns
    -------
    np.ndarray, shape (delta_z, Nt), dtype complex128
        host NumPy 复数数组（不对 +z 取实部；参考实现统一保存复数）。

    Raises
    ------
    ValueError
        参数校验失败、上下文字段非法、所需场强无法从字典解析；以及
        ``mu2/nu2`` 相等/越界。
    TypeError
        缓存上下文/类型错误（由缓存或校验函数抛出）。

    Notes
    -----
    * 实现流程：校验 → 默认 mu2/nu2 → 由第一对与第二对分别枚举
      ``_TENSOR4`` 非零项加入 ``need_pairs``（union）→ 解析 F_dict →
      取 ``F = F_{mu nu}`` 与 ``F_tilde = F̃_{mu2 nu2}`` → 对每个
      ``zi`` 取 ``F(x+direction·zi·ẑ)``（roll 位移 ``−direction*zi``）
      左乘 F̃、取颜色迹、对空间轴 (1,2,3) 求和并搬到 host。
    * z 位移始终沿 z 轴（硬编码 ``z_axis=3-2``），本函数没有 ``z_dir``
      参数；若需要其他方向请用 ``gluon_ope_operator_z0``。
    * ``need_pairs`` 也加入两对各自 F̃ 所需的分量，保证
      ``compute_dual_field_strength`` 有完整输入。
    * 不执行流化/无迹投影/重整化；场强来自 legacy ``plaquette_clover``
      或缓存中同源的规范场强。
    """
    cp = get_backend()
    delta_z = _validate_lattice_extent(delta_z, "delta_z", 0)
    Nt = _validate_lattice_extent(Nt, "Nt", 1)
    Nx = _validate_lattice_extent(Nx, "Nx", 1)
    if mu2 is None:
        mu2 = mu
    if nu2 is None:
        nu2 = nu
    mu, nu = _validate_lorentz_pair(mu, nu)
    mu2, nu2 = _validate_lorentz_pair(mu2, nu2)
    direction = _validate_ope_direction(direction)
    z_axis = 3 - 2   # 参考实现硬编码 z_dir=2

    # 收集所有必需的 canonical 对：两个插入自身 + 两个对偶展开涉及的 ρσ 对。
    need_pairs = _canonicalize_pairs(((mu, nu), (mu2, nu2)))
    for a, b in ((mu, nu), (mu2, nu2)):
        for rho in range(4):
            for sigma in range(4):
                if abs(_TENSOR4[a, b, rho, sigma]) > 1e-10 and rho != sigma:
                    need_pairs.add(_canonical_pair(rho, sigma))
    F_dict = {pair: _field_strength(
                  gauge, pair[0], pair[1], field_strength_cache, flow_time)
              for pair in sorted(need_pairs)}
    F = _lookup_field(F_dict, mu, nu)
    F_tilde = compute_dual_field_strength(F_dict, mu2, nu2)
    del F_dict

    if F is None or F_tilde is None:
        raise ValueError("FF 所需的场强未能从 canonical field dictionary 解析")

    out = np.zeros((delta_z, Nt), dtype=np.complex128)
    for zi in range(delta_z):
        # +direction 时 roll(-zi) 取 x+zi；-direction 时 roll(+zi) 取 x-zi。
        ope_t = cp.roll(F, -direction * zi, axis=z_axis)
        ope_t = cp.matmul(ope_t, F_tilde)
        trace = cp.einsum("...aa->...", ope_t)
        # 对三个空间轴求和 → (Nt,)，再拷回 host 写入 out[zi]。
        out[zi] = _to_cpu(cp.sum(trace, axis=(1, 2, 3)))
    return out


def get_ope_lorentz_pairs(zdir: int, mode: str = "unpol"):
    """返回 OPE 计算的 ``(mu, nu, mu2, nu2)`` Lorentz 对指派表。

    照抄 zhangxin workflow ``get_ope_lorentz_pairs``（源自 donghx
    ``Calc_ope_*`` 的 rank 分派）。给定 Wilson 线方向 ``zdir`` 与算符
    模式，输出一组四元组，每个描述第一插入 ``F_{mu nu}`` 与第二插入
    ``F_{mu2 nu2}/F̃_{mu2 nu2}`` 的 Lorentz 指标（方向标签 0=x,1=y,
    2=z,3=t）。当后续内核使用默认 ``second_insert='Ftilde'`` 时，第二
    对是对偶场强；模式本身不改变这里返回的四元组数值。

    Parameters
    ----------
    zdir : int
        Wilson 线方向，只允许空间方向 0=x,1=y,2=z（3=t 非法）。
    mode : str, default ``"unpol"``
        指派模式，合法集合：
        ``'unpol'`` / ``'helicity'`` / ``'gauge_fix_unpol'`` /
        ``'gauge_fix_helicity'``。

    Returns
    -------
    list of tuple(int,int,int,int)
        每个元素为 ``(mu, nu, mu2, nu2)``。各模式内容：

        * ``unpol`` 与 ``helicity``（同表，后者在后期用对偶叠）：
          取横向两方向 ``i=(zdir+1)%3``、``j=(zdir+2)%3``（注意循环
          相位随 ``zdir`` 变化，并非按数值升序），返回
          ``[(3,i,3,i), (3,j,3,j), (i,j,i,j)]``：
          ``F_{ti}, F_{tj}, F_{ij}``（t=3）。
        * ``gauge_fix_unpol``：固定规范非极化 3 对：
          ``[(3,0,3,0), (3,1,3,1), (0,1,0,1)]``
          即 ``F_{tx}, F_{ty}, F_{xy}``。
        * ``gauge_fix_helicity``：固定规范螺旋度 4 对交叉混合：
          ``[(3,0,2,1), (3,1,0,2), (3,2,0,1), (0,1,3,2)]``
          （第一对与第二对 F̃ 的 Lorentz 对不同）。

    Raises
    ------
    ValueError
        ``zdir`` 非空间方向或 ``mode`` 不在合法闭集时抛出。

    Notes
    -----
    * 该函数只产生元数据表，不做场强计算。
    * 横向循环配对依赖 ``zdir``：``zdir=0`` → (i,j)=(1,2)；
      ``zdir=1`` → (2,0)；``zdir=2`` → (0,1)。下游组件标签可能沿用
      该循环顺序（如 ``_gradient_flow_gluon_ope._component_set``）。
    """
    zdir = _validate_spatial_direction(zdir, "zdir")
    mode = _validate_ope_enum(mode, _OPE_PAIR_MODES, "mode")
    if mode in ("unpol", "helicity"):
        # 横向指标 i,j 由 zdir 循环决定（(zdir+1)%3, (zdir+2)%3），
        # 三个通道：F_{t i}, F_{t j}, F_{i j}（t 方向标签为 3）。
        pairs = [
            (3, (zdir + 1) % 3, 3, (zdir + 1) % 3),
            (3, (zdir + 2) % 3, 3, (zdir + 2) % 3),
            ((zdir + 1) % 3, (zdir + 2) % 3,
             (zdir + 1) % 3, (zdir + 2) % 3),
        ]
    elif mode == "gauge_fix_unpol":
        pairs = [
            (3, 0, 3, 0),   # F_{t,x}
            (3, 1, 3, 1),   # F_{t,y}
            (0, 1, 0, 1),   # F_{x,y}
        ]
    elif mode == "gauge_fix_helicity":
        # 交叉混合：F_{μν} 与 F̃_{μ₂ν₂} 使用不同 Lorentz 对。
        pairs = [
            (3, 0, 2, 1),
            (3, 1, 0, 2),
            (3, 2, 0, 1),
            (0, 1, 3, 2),
        ]
    else:
        raise ValueError(f"Unknown OPE mode: {mode}")
    return pairs


# ═══════════════════════════════════════════════════════════════════
# Gauge reader（ILDG .lime，照抄 compute_ope.py）
# ═══════════════════════════════════════════════════════════════════

def _first_link_unitarity(raw: np.ndarray, Nc: int = 3) -> float:
    """首 3×3 链接的幺正性偏差 ``max|U·U† − I|``（用于 payload 安全校验）。

    从大端双精度扁平数组的前 ``Nc*Nc*2`` 个 double 还原第一链接颜色
    矩阵 ``U = re + i·im``，计算其与单位阵的最大绝对偏差。对乱字节
    偏移（数据起点未对齐时）可能产生 inf/nan，这里用 errstate 抑制
    溢出告警并以 isfinite 兜底，避免刷屏、保证错偏移被正确拒绝。

    Parameters
    ----------
    raw : np.ndarray
        一维大端 float64 数组（``np.fromfile(..., dtype='>f8')``）。
    Nc : int, default 3
        颜色数。

    Returns
    -------
    float
        幺正性偏差（有限非负数）；若计算过程非有限/异常返回 ``inf``
        以便调用方以阈值拒绝。

    Notes
    -----
    ``read_gauge_lime`` 用阈值 ``1e-3`` 判断首链接是否单位（足够宽松
    以容纳 float 存储误差，又能拒绝明显错位字节）。
    """
    U = raw[:Nc * Nc * 2].reshape(Nc, Nc, 2)
    Uc = U[..., 0] + 1j * U[..., 1]
    with np.errstate(over='ignore', invalid='ignore'):
        try:
            dev = float(np.abs(Uc @ Uc.conj().T - np.eye(Nc)).max())
        except (FloatingPointError, ValueError):
            return float('inf')
    return dev if np.isfinite(dev) else float('inf')


def resolve_ildg_binary_record(filepath):
    """解析 ILDG ``.lime`` 文件路径或解包后的 ``.lime.contents`` 目录。

    - 若 ``filepath`` 是文件：返回其规范化绝对 realpath；
    - 若 ``filepath`` 是目录：只接受其中标准的
      ``msg02.rec04.ildg-binary-data`` 记录文件，返回该文件的 realpath；
    - 目录中没有该标准记录则抛 ``ValueError``，**不**静默挑选目录内
      其他文件。

    返回的 realpath 同时用于读取与来源身份（source identity）比较。
    路径支持 ``os.PathLike``/bytes（经 ``os.fsdecode(os.fspath(...))``）。

    Parameters
    ----------
    filepath : str or os.PathLike
        ILDG 容器文件或 ``.lime.contents`` 目录。

    Returns
    -------
    str
        解析后的绝对 realpath 文件路径（该文件应是原始大端 payload
        或 LIME 记录容器）。

    Raises
    ------
    ValueError
        ``filepath`` 是目录但缺少
        ``msg02.rec04.ildg-binary-data``。
    """
    filepath = os.path.realpath(os.path.abspath(os.fsdecode(os.fspath(filepath))))
    if not os.path.isdir(filepath):
        return filepath
    record = os.path.join(filepath, "msg02.rec04.ildg-binary-data")
    if os.path.isfile(record):
        return os.path.realpath(record)
    raise ValueError(
        f"ILDG contents directory has no msg02.rec04.ildg-binary-data: "
        f"{filepath}"
    )


def _resolve_ildg_binary_record(filepath):
    """``resolve_ildg_binary_record`` 的向后兼容私有别名（同参数/返回）。"""
    return resolve_ildg_binary_record(filepath)


def _find_lime_payload(filepath, expected_bytes):
    """遍历 LIME records，返回唯一 ``ildg-binary-data`` payload 的字节偏移。

    LIME 记录格式（本解析器读取的字段）：每条记录头部 144 字节：
    * ``[0:4]`` 大端 uint32 magic，必须为 ``0x456789AB``；
    * ``[4:8]`` 为头部的一部分（未用于长度解析）；
    * ``[8:16]`` 大端 uint64 payload 长度 ``length``；
    * ``[16:144]`` 128 字节类型串，以 NUL 截断（如
      ``b"ildg-binary-data"``）；
    * payload 从 ``pos+144`` 开始，长度 ``length``，记录间按 8 字节
      对齐（``padded = (length+7) & ~7``）。

    检查每条记录不越过文件尾部、下一条偏移必须前进（防止死循环），
    并要求找到的 ``ildg-binary-data`` 长度精确等于 ``expected_bytes``；
    找不到或长度不符均抛 ``ValueError``。

    Parameters
    ----------
    filepath : str
        已解析的 LIME 容器文件路径（非裸 payload）。
    expected_bytes : int
        期望的格点数组字节数
        ``Nt*Nx*Nx*Nx*4*Nc*Nc*2*8``。

    Returns
    -------
    int
        ``ildg-binary-data`` payload 起始文件偏移（供 ``seek``）。

    Raises
    ------
    ValueError
        magic 非法、记录越界、记录不前进、payload 长度不匹配或未找到
        该类型记录。
    """
    file_size = os.path.getsize(filepath)
    with open(filepath, "rb") as stream:
        pos = 0
        while pos + 144 <= file_size:
            stream.seek(pos)
            header = stream.read(144)
            if len(header) != 144:
                break
            magic = struct.unpack(">I", header[:4])[0]
            if magic != 0x456789AB:
                raise ValueError(
                    f"invalid LIME magic at offset {pos} in {filepath}")
            # The 4-byte field at [4:8] is part of the LIME record header;
            # the payload length is the big-endian 64-bit word at [8:16].
            length = struct.unpack(">Q", header[8:16])[0]
            record_type = header[16:144].split(b"\0", 1)[0]
            data_offset = pos + 144
            if data_offset + length > file_size:
                raise ValueError(
                    f"LIME record exceeds file size at offset {pos} in {filepath}")
            if record_type == b"ildg-binary-data":
                if length != expected_bytes:
                    raise ValueError(
                        "ILDG payload bytes mismatch: "
                        f"got {length}, expected {expected_bytes}")
                return data_offset
            padded = (length + 7) & ~7
            next_pos = data_offset + padded
            if next_pos <= pos:
                raise ValueError(f"non-advancing LIME record in {filepath}")
            pos = next_pos
    raise ValueError(f"LIME ildg-binary-data record not found in {filepath}")


def read_gauge_lime(filepath: str, Nt: int, Nx: int, Nc: int = 3) -> np.ndarray:
    """读取 ILDG ``.lime`` 规范组态 → complex128
    ``(Nt,Nx,Nx,Nx,4,Nc,Nc)``。

    ILDG ``.lime`` 为大端 float64 LIME records（每格点 4×Nc×Nc 个
    复链接，每个复数用连续 re,im 两个 f8 存储）。实现严格遍历 record
    magic、length、128 字节 type，并要求唯一的 ``ildg-binary-data``
    payload 精确等于格点数组字节数；**不再**用首链接幺正性猜测任意
    偏移。得到 payload 后再用 ``_first_link_unitarity < 1e-3`` 做安全
    校验，拒绝错位/损坏数据。

    输入兼容两种形态：
    * 裸 payload 文件（大小恰等于 ``expected_bytes``）：直接从头读取；
    * LIME 容器文件：由 ``_find_lime_payload`` 定位记录；
    * 解包后的 ``.lime.contents`` 目录：由 ``resolve_ildg_binary_record``
      解析到其中标准 ``msg02.rec04.ildg-binary-data`` 记录，再按上述
      规则读取（该记录本身可以是裸 payload 或带 LIME 头的记录）。

    Parameters
    ----------
    filepath : str or os.PathLike
        ILDG .lime 文件、标准 payload 文件或 ``.lime.contents`` 目录。
    Nt, Nx : int
        时间长度与各空间方向等长尺寸（布局为
        ``(Nt, Nx, Nx, Nx, 4, Nc, Nc)``；第一个空间轴为 Nz）。注意：
        本项目读取路径通常对应各向同性空间 ``Nx=Nz=Ny``；若实际格点
        空间非立方，本函数接口无法表示，需要外部预处理。
    Nc : int, default 3
        颜色数。

    Returns
    -------
    np.ndarray, shape (Nt,Nx,Nx,Nx,4,Nc,Nc), dtype complex128
        host NumPy 规范场；复链接由 ``raw[...,0] + 1j*raw[...,1]`` 还原
        （``_gauge_from_raw``），轴顺序 t,z,y,x,方向(4),color,color。

    Raises
    ------
    ValueError
        payload 大小不符、LIME magic/长度/记录类型非法、首链接幺正性
        偏差 ≥1e-3、或目录缺少标准记录。
    OSError
        文件不存在/不可读（底层 open/getsize 抛出）。

    Notes
    -----
    * 预期 double 个数为
      ``Nt*Nx*Nx*Nx*4*Nc*Nc*2``（每复数 2 个 f8），字节数为其 8 倍；
      文件大小恰等于字节数时视为裸 payload（offset=0），否则按 LIME
      容器解析；不存在“用首链接试探偏移”的模糊回退。
    * 返回的是 host 数组，不随活动后端；调用方需自行 ``backend.asarray``
      或交给 OPE 层（其内部按活动后端转换）。
    * 该函数不读 HDF5/npy；只处理 ILDG/LIME 与裸 payload。
    """
    filepath = resolve_ildg_binary_record(filepath)
    # 每个复数存为 2 个大端 float64（re, im）：元素数 = 格点数×方向×色×色×2。
    expected_elems = Nt * Nx * Nx * Nx * 4 * Nc * Nc * 2
    expected_bytes = expected_elems * 8
    file_size = os.path.getsize(filepath)
    if file_size == expected_bytes:
        # 裸 payload：无 LIME 头，直接从文件起始读取。
        payload_offset = 0
    else:
        payload_offset = _find_lime_payload(filepath, expected_bytes)
    with open(filepath, "rb") as stream:
        stream.seek(payload_offset)
        raw = np.fromfile(stream, dtype=">f8", count=expected_elems)
    if raw.size != expected_elems:
        raise ValueError(
            f"ILDG payload read mismatch in {filepath}: "
            f"got {raw.size} doubles, expected {expected_elems}")
    if _first_link_unitarity(raw, Nc) >= 1e-3:
        raise ValueError(
            f"ILDG payload first link is not unitary in {filepath}")
    return _gauge_from_raw(raw, Nt, Nx, Nc)


def _gauge_from_raw(raw: np.ndarray, Nt: int, Nx: int, Nc: int = 3) -> np.ndarray:
    """把大端 float64 扁平 payload 还原为 complex128 规范场。

    重塑为 ``(Nt,Nx,Nx,Nx,4,Nc,Nc,2)``，末轴 ``re, im`` 合成
    ``re + 1j*im``，转成 ``complex128``（若已连续则 ``copy=False``
    不额外拷贝）。返回值是 host NumPy 数组，轴序 t,z,y,x,方向,行,列。
    """
    raw = raw.reshape(Nt, Nx, Nx, Nx, 4, Nc, Nc, 2)
    tg = raw[..., 0] + 1j * raw[..., 1]
    return tg.astype(np.complex128, copy=False)


def _read_gauge_or_skip(filepath: str, Nt: int, Nx: int, Nc: int = 3):
    """尝试读组态；文件不存在返回 None（供管线占位）。

    若 ``filepath`` 为空或路径不存在，直接返回 ``None``；若存在但
    ``read_gauge_lime`` 抛 ``ValueError``（格式/幺正性错误）或
    ``OSError``（读取失败），同样返回 ``None`` 而非中断流程。成功则
    返回 ``read_gauge_lime`` 的 complex128 数组。仅供内部/管线占位
    使用；需要严格报错的调用方应直接调用 ``read_gauge_lime``。
    """
    if not filepath or not os.path.exists(filepath):
        return None
    try:
        return read_gauge_lime(filepath, Nt, Nx, Nc)
    except (ValueError, OSError):
        return None


# ═══════════════════════════════════════════════════════════════════
# TMD staple 型双场强算符（本库新增）
# ═══════════════════════════════════════════════════════════════════

def staple_operator(gauge, mu: int, nu: int, z: int, b_perp: int,
                    z_dir: int = 2, b_dir: int = 0, L: int | None = None,
                    color_normalization: str = 'fundamental_trace'):
    """同 Lorentz 对的规范不变 staple 双场强双局域量（逐格点）。

    对 ``y = x + z·z_dir + b_perp·b_dir``（格点单位），返回逐格点

    ``M^{mu nu;mu nu}(x,y) =
    Tr[ F_{mu nu}^TL(x) · W(x,y) · F_{mu nu}^TL(y) · W†(x,y) ]``

    其中 ``F^TL = F − Tr(F)·I/3`` 由共享 TMD bilocal 实现逐格点投影
    （无迹化），``W`` 使用 TMD 模块已验证的三段 staple 路径
    ``−L·z_dir → b_perp·b_dir → (L+z)·z_dir``。``L`` 显式固定
    rapidity-regulator 臂长；单点调用省略（None）时沿用 ``L=abs(z)``
    （由被调用方实现）。扫描多个 ``z`` 时调用者应传**同一个** ``L``
    以保证 rapidity 几何一致。

    该函数是 ``pyqcd.operator`` 对 ``pyqcd.renorm._tmd.M_mu_lambda_nu_rho``
    的公开薄封装：采用函数内延迟导入避免 ``operator`` 与 ``renorm``
    的模块初始化循环，并确保只有一份 TMD 几何实现（不复制算法）。
    完整的非极化 transverse 组合
    ``M^{ti;ti} + M^{tj;tj} − 2 M^{ij;ij}`` 由 ``renorm._tmd`` 组装。

    Parameters
    ----------
    gauge : array-like, shape (Nt,Nz,Ny,Nx,4,Nc,Nc)
        规范链接数组（方向标签 0=x,1=y,2=z,3=t）。
    mu, nu : int
        两插入的 Lorentz 指标对（0..3，mu≠nu）；本封装固定另一对为
        同一个 ``(mu,nu)``（同 Lorentz 对算符）。
    z : int
        沿 ``z_dir`` 的分离格数（可正可负，决定 y 与 x 的差）。
    b_perp : int
        横向冲击参数（沿 ``b_dir``）的格数（可正可负）。
    z_dir : int, default 2
        纵向分离方向（默认 z=2；空间方向 0/1/2）。
    b_dir : int, default 0
        横向分离方向（默认 x=0；应与 z_dir 不同成横向平面）。
    L : int or None, default None
        rapidity-regulator 臂长（格点单位）；None 表示由底层实现按
        ``abs(z)`` 取值。批量扫描 z 时显式传同一个 L。
    color_normalization : {'fundamental_trace','adjoint'}, default
        ``'fundamental_trace'``
        ``'fundamental_trace'`` 与 refer 算符一致（基本表示色迹）；
        ``'adjoint'`` 返回其 2 倍，对应 ``Tr(T^aT^b)=δ^{ab}/2`` 归一
        下的 ``F^a W^{ab}_adj F^b``。其他值由底层实现拒绝。

    Returns
    -------
    backend array, shape (Nt,Nz,Ny,Nx), dtype complex
        逐格点复数色迹；**不做空间求和**，也不乘以任何整体归一/重整化
        因子。返回数组留在活动后端（底层实现决定）。

    Raises
    ------
    ValueError / TypeError
        参数（Lorentz 对、方向、z/b 范围、color_normalization 等）
        非法时由 ``renorm._tmd.M_mu_lambda_nu_rho`` 校验抛出。

    Notes
    -----
    * 这是 operator 层的 TMD staple 入口；与 ``_gluon_ope`` 的直线
      （无横向 b）Wilson 线 OPE 不同，这里含横向位移 b_perp 与三段
      staple（含 rapidity 臂 L）。
    * ``_tmd.M_mu_lambda_nu_rho`` 的场强先做无迹投影（F^TL），与本
      模块 legacy ``plaquette_clover`` 未去迹 OPE 不同；不要混用两者
      的数值期望。
    * 该函数不做梯度流/混合/匹配/连续外推，只是有限格距裸算符。
    """
    from ..renorm._tmd import M_mu_lambda_nu_rho

    return M_mu_lambda_nu_rho(
        gauge, mu, nu, mu, nu, z, b_perp, z_dir, b_dir, L=L,
        color_normalization=color_normalization)
