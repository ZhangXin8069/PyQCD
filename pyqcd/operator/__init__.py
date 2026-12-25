"""胶子算符：Clover 场强、对偶场强 F̃、直线 Wilson 线 OPE 与梯度流 OPE 导出。

模块定位
========
``pyqcd.operator`` 是梯度流重整化胶子 TMD-PDF 物理链的算符层，提供
三类内容：
1. **场强基元**：有限格距 Clover 场强 ``plaquette_clover``（legacy
   未去迹基元）与对偶场强 ``compute_dual_field_strength``；另提供
   ``FieldStrengthCache`` 缓存规范场上的 6 个独立 Lorentz 对。
2. **非定域 OPE 算符**：沿 z 方向直线 Wilson 线的双场强算符
   ``gluon_ope_operator_z0``（支持独立 F̃ Lorentz 对、±z Wilson 线、
   显式元数据 ``OPEChannelSpec`` 与通道包装 ``gluon_ope_channel``）、
   固定规范无 Wilson 线的 FF 关联 ``gluon_ff_operator_z0``、Lorentz
   指派表 ``get_ope_lorentz_pairs``，以及 TMD staple 型算符
   ``staple_operator``。
3. **数据读取与梯度流 OPE**：ILDG ``.lime`` 规范组态读取
   （``read_gauge_lime``/``resolve_ildg_binary_record``）、螺旋度 ΔG
   双场强算符（``_helicity``）、参考 schema-v2 梯度流 OPE
   （``_gradient_flow_gluon_ope``：thin-link → Wilson flow → 多投影
   多通道张量）。

物理背景与核心公式
------------------
* 场强定义（legacy finite-a、未去迹）：
  ``F_{μν} = (−i/8) Σ_{四叶 plaquette} (P_k − P_k†)``，见
  ``plaquette_clover``。注意本模块的 legacy OPE 使用**未去迹**原始场强；
  ``pyqcd.gauge.clover_field_strength`` 默认输出无迹 su(N) 场强，两者
  不可混同（本模块以 ``field_projection='legacy_untraced'`` 显式记录）。
* 对偶场强：``F̃_{μν} = ½ ε_{μνρσ} F_{ρσ}``，其中 ``_TENSOR4`` 为
  ``½ ε``（查表实现，见 ``build_tensor4``）。
* 直线 OPE（默认 +z 支）：
  ``O_{μν;μ₂ν₂}(z) = Σ_{x} Tr[ F_{μν}(x+ẑ) · W†(x+ẑ→x)
  · F̃_{μ₂ν₂}(x) · W(x→x+ẑ) ]``；``direction=-1`` 为 −z 变体。
  默认对所有空间方向求和（`sum_kind='full'`）得到形状
  ``(delta_z, Nt)``，z 取 ``0..delta_z−1``。同 Lorentz 对且 +z 时
  legacy 输出实部，交叉对或 −z 保留复数；可用 ``output_projection``
  显式覆盖。
* 固定规范 FF：``F_{μν}(±z ẑ) F̃_{μ₂ν₂}(0)`` 收缩（无 Wilson 线），
  仅作固定规范系综的系统误差对照。
* 螺旋度道（``_helicity``）：
  ``Tr[F_{μν}(±δz ẑ) W∓ F̃_{μ₂ν₂}(0) W±]``，默认保留横向平面。
* 梯度流 schema-v2（``_gradient_flow_gluon_ope``）：输入 thin-link
  规范组态 → Wilson flow（τ 无量纲 ``t/a²``）→ 同时保留
  ``legacy_untraced`` 与 ``traceless`` 两种场投影、``unpolarized`` /
  ``helicity`` 两通道、``+z/−z/even/odd`` 四取向与 6 分量组合，输出
  轴序 ``(field_projection, channel, z_orientation, component, z, t)``，
  并附可写 JSON 的 metadata / 严格线性恒等式验证。
* 张量约定：规范场 ``(Nt, Nz, Ny, Nx, 4, Nc, Nc)``；方向标签
  ``0=x, 1=y, 2=z, 3=t``，轴映射 ``3−direction``；颜色矩阵最后两轴
  ``(Nc,Nc)``，默认 Nc=3。所有数组运算经 ``pyqcd.tools._backend``
  在 numpy/cupy/torch 后端执行。
* 该层输出是**有限流时间/有限格距 bare observable**，不包含 Z_R、
  混合、CS 核、LaMET/pseudo-PDF matching 或连续极限外推（这些位于
  ``pyqcd.renorm``/``pyqcd.analysis``）。

公开导出（``__all__``）与来源模块
=================================
``_gluon_ope.py``：
  * ``FieldStrengthCache``：固定 gauge/flow_time 的懒惰 LRU 场强缓存；
  * ``OPEChannelSpec``：单通道全部语义（mode/Lorentz 对/方向/投影等）的
    不可变显式元数据；
  * ``plaquette_clover``：四叶 Clover 场强基元；
  * ``compute_dual_field_strength``：对偶场强 F̃；
  * ``gluon_ope_operator_z0`` / ``gluon_ope_channel``：直线 Wilson 线
    OPE 内核与通道包装；
  * ``gluon_ff_operator_z0``：固定规范 FF 关联；
  * ``get_ope_lorentz_pairs``：z 方向/模式 → Lorentz 对指派表；
  * ``staple_operator``：TMD staple 双场强逐格点算符；
  * ``read_gauge_lime`` / ``resolve_ildg_binary_record``：ILDG .lime
    读取与二进制记录解析。

``_helicity.py``：
  * ``plaquette_dual_stack``：由 Clover 场强叠生成 F̃ 叠；
  * ``helicity_two_field_operator``：螺旋度双场强 Wilson 线算符。

``_gradient_flow_gluon_ope.py``（以 ``GRADIENT_FLOW_*`` 别名重导出）：
  * ``OPE_SCHEMA``、``OPE_STATUS``、``FIELD_PROJECTIONS``、``CHANNELS``、
    ``ORIENTATIONS``、``COMPONENTS``、``OPE_AXES``：schema-v2 常量；
  * ``flowed_gluon_ope``：对已流化 gauge 计算 schema-v2 OPE（不流化）；
  * ``gradient_flow_gluon_ope``：thin-link → Wilson flow → schema-v2 OPE；
  * ``validate_gradient_flow_gluon_ope``：元数据与线性恒等式校验；
  * ``select_gradient_flow_gluon_component``：按物理/诊断语义选通道；
  * ``save_gradient_flow_gluon_ope`` / ``load_gradient_flow_gluon_ope``：
    成对 ``.npy/.json`` artifact 原子读写。

数据流与上下游
--------------
* 上游：``pyqcd.tools._backend``（数组适配）、``pyqcd.lattice``（常数/
  γ 矩阵，间接）、``pyqcd.renorm._gradient_flow``（flowed 路径延迟导入）、
  ``pyqcd.renorm._tmd``（``staple_operator`` 延迟导入以避免循环）。
* 下游：``pyqcd.pipeline`` 的 OPE 步骤、``pyqcd.renorm`` 的重整化/
  匹配链、``pyqcd.analysis`` 的比值/TMD 分析、``pyqcd.testing`` 契约
  与示例。下游把 ``(delta_z,Nt)`` OPE 输出与 2pt/比值层结合，再作
  Z_R/混合/傅里叶/NLO 匹配；本模块不执行这些后续步骤。
* 读取路径：``read_gauge_lime`` 返回 numpy complex128 规范场（host），
  之后通常经后端转换进入 OPE/流化。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.operator import (
        FieldStrengthCache, plaquette_clover, gluon_ope_operator_z0,
        gradient_flow_gluon_ope,
    )
    F01 = plaquette_clover(gauge, 0, 1)               # (Nt,Nz,Ny,Nx,3,3)
    cache = FieldStrengthCache(gauge)                 # 同 gauge/上下文内复用
    ope = gluon_ope_operator_z0(gauge, 3, 0, 2, 8, Nt, Nx,
                                field_strength_cache=cache)  # (8,Nt)
    data, meta = gradient_flow_gluon_ope(gauge, tau=1.0, epsilon=0.01)

注意事项/边界
-------------
1. 文件顶部本段为真正的模块 docstring；原历史说明字符串（内容为模块
   摘要）仍保留在 ``from argparse import Namespace`` 之后，不构成模块
   ``__doc__``。两段内容都保留以免改变历史 AST 结构。
2. 原文件保留 ``from argparse import Namespace`` 的重复导入（一条在
   模块说明字符串之前，一条紧随其后），以及 ``Namespace.__module__``
   兼容元数据；导入顺序与可执行语句保持历史原样。
3. ``_gluon_ope`` 的 legacy OPE 不自动做无迹投影/Z_R/匹配；不要把它
   作为物理 TMD-PDF 直接使用。物理链的后续步骤在 ``pyqcd.renorm``。
4. 若需要梯度流方案，使用 ``gradient_flow_gluon_ope``（内置 Wilson
   flow）或先自行调用 ``renorm._gradient_flow.wilson_flow`` 后再用
   ``flowed_gluon_ope``；二者轴序/元数据契约不同。
5. ``refer/`` 仅作只读参考，生产代码不 import ``refer``；本模块逻辑
   照抄冻结参考脚本但保持自包含。
"""
from argparse import Namespace
"""胶子算符：Clover 场强张量 + Wilson 线的非定域胶子 OPE 算符（梯度流 TMD-PDF 的核心）。

本模块实现 donghx 的胶子 OPE 构造（``compute_ope.py`` 照抄逻辑），
并扩展提供 ``staple`` 型 Wilson 线算符（TMD 用，b_⊥ 方向位移）。
"""
from ._gluon_ope import (
    FieldStrengthCache, OPEChannelSpec, plaquette_clover,
    compute_dual_field_strength, gluon_ope_operator_z0, gluon_ope_channel,
    gluon_ff_operator_z0,
    get_ope_lorentz_pairs, staple_operator,
    read_gauge_lime, resolve_ildg_binary_record,
)
from ._helicity import (
    plaquette_dual_stack, helicity_two_field_operator,
)
from ._gradient_flow_gluon_ope import (
    OPE_SCHEMA as GRADIENT_FLOW_OPE_SCHEMA,
    OPE_STATUS as GRADIENT_FLOW_OPE_STATUS,
    FIELD_PROJECTIONS as GRADIENT_FLOW_FIELD_PROJECTIONS,
    CHANNELS as GRADIENT_FLOW_CHANNELS,
    ORIENTATIONS as GRADIENT_FLOW_ORIENTATIONS,
    COMPONENTS as GRADIENT_FLOW_COMPONENTS,
    OPE_AXES as GRADIENT_FLOW_OPE_AXES,
    flowed_gluon_ope, gradient_flow_gluon_ope,
    validate_gradient_flow_gluon_ope,
    select_gradient_flow_gluon_component,
    save_gradient_flow_gluon_ope, load_gradient_flow_gluon_ope,
)

__all__ = [
    "FieldStrengthCache", "OPEChannelSpec", "plaquette_clover",
    "compute_dual_field_strength", "gluon_ope_operator_z0",
    "gluon_ope_channel",
    "gluon_ff_operator_z0", "get_ope_lorentz_pairs", "staple_operator",
    "read_gauge_lime", "resolve_ildg_binary_record",
    "plaquette_dual_stack", "helicity_two_field_operator",
    "GRADIENT_FLOW_OPE_SCHEMA", "GRADIENT_FLOW_OPE_STATUS",
    "GRADIENT_FLOW_FIELD_PROJECTIONS", "GRADIENT_FLOW_CHANNELS",
    "GRADIENT_FLOW_ORIENTATIONS", "GRADIENT_FLOW_COMPONENTS",
    "GRADIENT_FLOW_OPE_AXES", "flowed_gluon_ope",
    "gradient_flow_gluon_ope", "validate_gradient_flow_gluon_ope",
    "select_gradient_flow_gluon_component",
    "save_gradient_flow_gluon_ope", "load_gradient_flow_gluon_ope",
]

Namespace.__module__ = "pyqcd.operator"
