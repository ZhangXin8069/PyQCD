"""
物理与格点 QCD 基础常数（PyQCD 全局约定）
=========================================

模块定位
--------
本模块是 ``pyqcd.lattice`` 的最底层常量源，只定义模块级不可变常量，
不导入任何后端/数组库、不执行计算，因此在任何后端（numpy/cupy/torch）
初始化之前即可安全导入。``vertex``、``operator``、``smear``、``gauge``
和 ``contraction`` 等子包均从这里取得颜色数、自旋数、时空维数以及
能量单位换算因子。

物理背景与约定
--------------
* ``Nc = 3``：QCD 规范群 SU(3) 的颜色数；颜色指标在规范场张量中位于
  最后两轴 ``(..., Nc, Nc)``，即色空间矩阵元 ``U_{ab}``。
* ``Ns = 4``：Dirac 旋量分量数；γ 矩阵为 4×4（DeGrand–Rossi 基，
  见 ``pyqcd.lattice._gamma``）。
* ``Nd = 4``：欧氏时空维数，PyQCD 全库坐标轴序为 ``(t, z, y, x)``；
  链接方向标签统一为 ``0=x, 1=y, 2=z, 3=t``（方向标签与坐标轴关系为
  ``axis = 3 - direction``，见 ``_gluon_ope._validate_lorentz_direction``
  与 ``_hyp`` 等实现）。
* 单位换算：采用 CODATA 值 ``ℏc = 0.1973269804 GeV·fm``。物理量在
  “fm⁻¹”和“GeV”之间换算时乘 ``fm2GeV``；反之除之。
* 格距：参考系综为 CLQCD ``L24×72``、``β = 6.20``（``μ = -0.2770``,
  ``m_s = -0.2400`` 的蒸馏基线），取 ``a = 0.1053 fm``；对应
  ``a⁻¹ = fm2GeV / a ≈ 1.874 GeV``（用于把格点单位换算到物理 GeV，例如
  有效质量图 ``GeV`` 轴与连续极限外推）。

公开 API 一览
-------------
===============  ==========================================================
常量             含义
===============  ==========================================================
``Nc``           颜色数 = 3（SU(3)）
``Ns``           自旋/Dirac 维数 = 4
``Nd``           时空维数 = 4（t, z, y, x）
``fm2GeV``       ℏc = 0.1973269804 GeV·fm
``LATTICE_SPACING``       格距 a = 0.1053 fm
``INV_LATTICE_SPACING``   a⁻¹ = fm2GeV / a ≈ 1.874 GeV
===============  ==========================================================

上下游与调用者
--------------
* 被 ``pyqcd.vertex``（``VdV/VVV`` 颜色/时空收缩）、``pyqcd.operator``
  （Clover 3×3 颜色矩阵与四维 Lorentz 指标）、``pyqcd.smear``（HYP/Stout
  的 ND=4 与 SU(3) 投影）、``pyqcd.gauge``（默认 ``Nc=3``）、
  ``pyqcd.contraction``（Wick 缩并中的颜色迹/费米子结构）导入。
* 仅依赖 Python 标量，不产生数组数据流；下游以只读方式引用。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.lattice import Nc, Nd, fm2GeV, INV_LATTICE_SPACING
    print(Nc, Nd)                       # 3 4
    energy_GeV = 0.5 * INV_LATTICE_SPACING  # 0.5 格点单位 → GeV

注意事项与边界
--------------
1. 这些常量视为不可变；不要在运行时按系综修改它们（其他系综应通过
   函数参数传入格距或形状，而不是改写模块全局变量）。
2. ``LATTICE_SPACING`` 只对应 β=6.20 参考系综；做物理外推时请显式记录
   所用 a 值，不能把该常量隐式套用到其他系综。
3. ``fm2GeV`` 是 ℏc 而非 1 fm⁻¹ 的纯数值倒数；PyQCD 中 z、b 等长度
   以 fm 为单位，转 GeV⁻¹ 时乘 ``fm2GeV``。
"""

# ── Group theory constants ─────────────────────────────────────────
Nc = 3    # Number of colors (SU(3) QCD)
Ns = 4    # Number of spin (Dirac) components
Nd = 4    # Number of spacetime dimensions (t, z, y, x)

# ── Unit conversion ────────────────────────────────────────────────
# ℏc = 0.1973269804 GeV·fm  →  1 fm⁻¹ = 0.1973269804 GeV
fm2GeV = 0.1973269804

# ── Lattice ensemble parameters (L24x72, β=6.20) ──────────────────
# Lattice spacing a ≈ 0.105 fm at β=6.20 for the CLQCD ensemble
# a⁻¹ ≈ 1.88 GeV
LATTICE_SPACING = 0.1053   # fm
INV_LATTICE_SPACING = fm2GeV / LATTICE_SPACING  # ≈ 1.874 GeV
