"""格点基础：物理常数、DeGrand–Rossi 基 γ 矩阵、Pauli σ 矩阵与 SU(2) CG 系数。

模块定位
========
``pyqcd.lattice`` 是整个 PyQCD 最底层的“无格点数组依赖”基础子包：
它只提供数学常数、4×4 Dirac/γ 矩阵、2×2 Pauli/σ 矩阵以及 SU(2)
Clebsch–Gordan（CG）系数。上游的 ``pyqcd.vertex``（相位/顶点）、
``pyqcd.operator``（Clover 场强与 OPE 算符）、``pyqcd.contraction``
（Wick 缩并的费米子符号与 γ 结构）都直接或间接消费这里的对象；
本子包不依赖 ``vertex/operator/contraction``，也不做任何文件 IO。

物理约定
========
* 颜色数 ``Nc = 3``（SU(3) 规范群），Dirac 自旋维数 ``Ns = 4``，
  时空维数 ``Nd = 4``（坐标序 ``t, z, y, x``）。
* γ 矩阵采用 **DeGrand–Rossi（DR）基**：``gamma(0) = I``（单位阵哨兵，
  不是额外的欧氏 γ 矩阵），``gamma(1..3)`` 为空间方向，``gamma(4)`` 为
  时间方向，``gamma(5) = γ₁γ₂γ₃γ₄ = diag(1,1,-1,-1)``。
  ``gamma(16)/(17)`` 是带宇称投影的 ``γ₃γ₁·(1±γ₄)/2``。
* 单位换算：``fm2GeV = 0.1973269804 GeV·fm``（即 ℏc），
  ``LATTICE_SPACING = 0.1053 fm``，因此 ``a⁻¹ ≈ 1.874 GeV``。
* ``sigma(i)`` 是标准表示的 Pauli 矩阵（``i=0..3``，索引 0 为单位阵）。
  ``Mom_times_sigma`` 内部按 ``[pz, py, px]`` 与
  ``[σ₃, σ₂, σ₁]`` 配对收缩，即 ``p·σ = p_x σ_x + p_y σ_y + p_z σ_z``。
* CG 系数内部把半整数角动量映射为整数倍数 ``2j, 2m``，用 ``Fraction``
  精确计算 Racah 闭式，符号采用 Condon–Shortley 约定。

公开 API 一览
=============
``__all__`` 导出项按用途分组：

=====================================  ==========================================
名称                                    职责
=====================================  ==========================================
``Nc, Ns, Nd``                          颜色/自旋/时空维数常数（3, 4, 4）
``fm2GeV``                              能量-长度换算因子（GeV·fm）
``LATTICE_SPACING, INV_LATTICE_SPACING`` 格距 a（fm）与 a⁻¹（GeV）
``gamma(i)``                            第 i 个 DR γ 组合矩阵（4×4 复数）
``GAMMA_PROPERTIES``                    18 个 γ 矩阵的转置宇称表
``tran_indx_to_gamma(indx)``            指标/指标数组 → γ 矩阵/矩阵栈
``sigma(i)``                            第 i 个 Pauli 矩阵（2×2 复数）
``Mom_times_sigma(Mom, upto4dim)``      归一化动量 p·σ（2×2 或 4×4 分块对角）
``cg_coefficient(j1,m1,j2,m2,J,M)``     单个 SU(2) CG 系数
``SU2combine(states)``                  多粒子级联耦合 → 耦合态系数表
``SU2decompose(j_list, target, ...)``   耦合态 → 直积基展开系数表
=====================================  ==========================================

除上述列表外，``_gamma.py`` 还向同包/调用方提供 ``gamma_index``、
``PFF_Mom_to_gamma_new``、``proton_interpolator``；它们不在本文件
``__all__`` 中，但属于 ``pyqcd.lattice._gamma`` 的模块级 API。

数据流与调用关系
================
* 上游（外部参考逻辑）：本子包常量与矩阵布局照抄冻结蒸馏基线以及
  ``refer/sush``、``refer/donghx`` 对应实现，但运行期不 import ``refer``。
* 下游消费者：
  - ``pyqcd.vertex`` 使用 ``gamma(5)`` 构造顺序传播子、使用相位与顶点；
  - ``pyqcd.operator`` 使用 γ/σ 矩阵定义 Clover 场强与算符；
  - ``pyqcd.contraction`` 使用 γ 矩阵、``GAMMA_PROPERTIES`` 计算
    Hermitian/转置/电荷共轭符号以及双宇称投影；
  - ``pyqcd.gauge`` / ``pyqcd.smear`` 只使用 ``Nc`` / ``Nd`` 常数。
* 所有返回数组都通过 ``pyqcd.tools._backend.get_backend()`` 生成，
  因此输出跟随当前 numpy/cupy/torch 后端；后端切换不影响本模块的
  常量定义。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.lattice import gamma, sigma, SU2combine
    g5 = gamma(5)                 # 4×4 复数数组，diag(1,1,-1,-1)
    s3 = sigma(3)                 # 2×2 Pauli σ_z
    coupled = SU2combine([(0.5, 0.5), (0.5, -0.5)])  # {(1.0, 0.0, ()): ...}

注意事项与边界
==============
1. ``gamma(0)`` 是单位阵哨兵；不要把它当作欧氏 γ₀ 使用，因为 DR 基中
   时间方向 γ 对应索引 4。
2. ``gamma(i)`` 只接受整数索引 ``0..17``；越界抛 ``ValueError``
   （旧文档中的 ``SystemExit`` 已与实现对齐为 ``ValueError``）。
3. torch 后端下 ``gamma``/``sigma`` 会自动把常量数组转换成全局复数精度
   （``complex64`` 或 ``complex128``），避免与数据数组混算时 dtype 冲突。
4. 本文件中的 ``Namespace.__module__`` 赋值是历史兼容语句，不参与数值计算。
"""

from argparse import Namespace

from ._constants import Nc, Ns, Nd, fm2GeV, LATTICE_SPACING, INV_LATTICE_SPACING
from ._gamma import gamma, GAMMA_PROPERTIES, tran_indx_to_gamma
from ._sigma import sigma, Mom_times_sigma
from ._cg import cg_coefficient, SU2combine, SU2decompose

__all__ = [
    "Nc", "Ns", "Nd", "fm2GeV", "LATTICE_SPACING", "INV_LATTICE_SPACING",
    "gamma", "GAMMA_PROPERTIES", "tran_indx_to_gamma",
    "sigma", "Mom_times_sigma",
    "cg_coefficient", "SU2combine", "SU2decompose",
]

Namespace.__module__ = "pyqcd.lattice"
