"""顶点函数与蒸馏降维：VdV/VVV 动量投影、相位因子、本征模压缩与 Ω 加速张量。

模块定位
========
``pyqcd.vertex`` 是蒸馏（distillation）管线中“从本征矢构造顶点”和
“本征矢空间降维”的数值层：输入蒸馏本征矢数组（典型布局
``(Nev, Nz, Ny, Nx, Nc)``）与规范链接/动量，产生
* 动量相位因子 ``e^{-i p·x}``（2pt/3pt 顶点用；2pt 带颜色维复制、
  3pt 为标量空间相位）；
* 介子顶点 ``V† D V``（VdV）与重子顶点 ``VVV``（颜色 Levi-Civita 收缩）；
* 带规范链接的动量投影 VdV（含 VdV\\_sink\\_t\\_link 的空间位移/守恒流
  分支）与汇→源 Hermitian 共轭转换 ``sink2src``；
* 动量涂抹相位 ``apply_momentum_smearing``/``momsmear_phase``；
* 本征模压缩方案 V1–V4（``compress_matrix_V1..V4``）、随机正交补噪声
  ``create_noise``、内积/正交归一检查/Gram–Schmidt 追加；
* Ω 加速权重张量 ``create_omega_accelerate``（exact/块压缩/噪声分区
  的方差压缩权重，dim=2/3，conserved/normal 模式）；
* Blending BI 异常向量筛选 ``bi_anomaly_indices``/``bi_kept_indices``/
  ``filter_bi_modes``（从 blend 文件剔除异常子块首向量）。

物理/数值约定
-------------
* 本征矢布局：``(Nev, Nz, Ny, Nx, Nc)``（蒸馏降维约定；动量顺序
  ``[pz, py, px]`` 与坐标序 ``(z,y,x)`` 配套）；二维时间/本征矢切片
  可通过 ``peram`` 约定。颜色矩阵 Nc=3（一般由末轴长度决定）。
* 相位：2pt/3pt 相位为 ``exp(-i 2π (pz z/Lz + py y/Ly + px x/Lx))``，
  动量以 ``2π/L`` 为单位（格点摩尔动量整数）；``phase_exp_2pt`` 返回
  ``(Lz,Ly,Lx,Nc)``（颜色维重复），``phase_exp_3pt`` 返回
  ``(Lz,Ly,Lx)`` 标量空间相位。
* VdV：``V_{mn}(p) = Σ_x e^{-ipx} φ_m†(x) φ_n(x)``（批量 einsum
  ``nV,MV,mV->Mnm``）；VVV：
  ``V_{mnl}(p) = Σ_x e^{-ipx} ε_{abc} φ_m^a φ_n^b φ_l^c``（用 6 个
  全反对称项展开，直接批量收缩）。
* 带链接 VdV（``VdV_sink_t_link``）：沿指定方向（X/Y/Z/all/T）用
  规范链接输运本征矢，构造
  ``V_{mn}(p, Δx)=Σ_x e^{-ipx} φ_m†(x) U(x→x+Δx) φ_n(x+Δx)``；
  时间/守恒流分支输出 ``(2,Nev,Nev)``（正反时间链接项），无链接
  ``(N_mom,1,Nev,Nev)``，空间链接 ``(N_mom,2*link_max+1,Nev,Nev)``。
* γ₅ Hermitian/自旋：``sink2src`` 对 VdV 取 ``swapaxes(conj, -1,-2)``
  （V† 的转置共轭），对 VVV 取 ``conj``（全反对称三线性）。
* 压缩方案：``Ctype='I'`` 交错分组（索引 j::N_sum）、``'B'`` 连续块
  （array_split）；V1 组内求和÷√组大小（保持正交归一），V2 组内无放回
  随机抽取 N_extract 个，V3 随机正交投影，V4 可切噪声策略
  （``'orthnormal'`` 生产路径 / legacy ``'Z_2'..'Z_8'`` 诊断）。随机性
  统一用 numpy Generator（seed 可复现、跨后端一致）。
* Ω 加速张量：按 ``[exact] + 压缩块 + noise`` 分区，权重
  ``(ev_space_i − j)/(ev_sum_i − j)``，叠加同一分区在多个维度的对角
  重叠修正（conserved 模式退化为 ``ev_space/ev_sum`` 无对角修正）；
  ``normal=True`` 且 dim=2 时做 DΩD 对称平衡使每行和 = Nev。
* BI 异常筛选：每组 20 向量按 10 向量子块，剔除每子块首向量（5 组
  ⇒ 5 个剔除位置，默认 C24P29 exact=50 → [50,60,…,140]；F32P30
  exact=100 → [100,110,…,190]）；``filter_bi_modes`` 按 vector/peram/
  gen 轴选择在模式轴上剔除以保留向量。

公开导出（``__all__`` 与来源模块）
==================================
``_vertex.py``（VdV/VVV/相位/链接/涂抹）：
  * ``phase_exp_2pt(Nx=None, Mom=None, lattice_shape=None)``：2pt 相位
    （含颜色维复制）；
  * ``phase_exp_3pt(Nx=None, Mom=None, lattice_shape=None)``：3pt/VVV
    标量相位；
  * ``Mom_VdV_sink_t(phase_exp, eigvecs)``：介子动量投影 VdV；
  * ``Mom_VVV_sink_t(phase_exp, eigvecs)``：重子 VVV 颜色 ε 收缩；
  * ``VdV_sink_t_link(eigvecs, phase_exp, link_dir='0', link_max=0,
    gauge_link=None, eigvecs_max=None, conserved=False, Nx=None)``：
    带规范链接 VdV；
  * ``sink2src(sink, dtype='VdV')``：汇→源 Hermitian 共轭；
  * ``momsmear_phase(Nx, Mom)``：legacy numpy 涂抹相位向量；
  * ``apply_momentum_smearing(eigvecs, momentum, lattice_shape=None)``：
    对活动后端本征矢乘涂抹相位（支持 5D/展平 3D 形状与矩形格点）。

``_eigcompress.py``（本征模压缩/Ω/BI 筛选）：
  * ``inner_product``/``check_orthonormal``/``normalize``/
    ``orthnormal_append``/``create_noise``：特征向量基础操作；
  * ``compress_matrix_V1``/``V2``/``V3``/``V4``：四种压缩方案；
  * ``create_omega_accelerate``：Ω 权重张量；
  * ``bi_anomaly_indices``/``bi_kept_indices``/``filter_bi_modes``：
    Blending BI 异常向量索引与剔除。

数据流与上下游
--------------
* 上游：``pyqcd.tools._backend``（numpy/cupy/torch 适配与 `cached_contract`）、
  ``pyqcd.lattice._constants``（Nc/Nd）、``pyqcd.tools._base``（einsum
  缓存与 Levi-Civita）；不 import ``refer``。
* 下游：``pyqcd.pipeline`` 的 vertex/压缩步骤、``pyqcd.contraction``
  消费生成的 VdV/VVV 顶点与 perambulator、``pyqcd.analysis``/测试/
  回归契约调用压缩与 Ω/BI 工具。数据通常 originate 于上游蒸馏产物
  （本征矢/规范组态），经本模块降维后供 ``contraction`` 使用。
* 数据流：本征矢 +（规范链接/动量）→ 相位/顶点/压缩后本征矢/Ω 权重；
  不读写文件（日志/输出由外部 pipeline 负责），除 matplotlib 无关。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.vertex import (
        phase_exp_2pt, Mom_VdV_sink_t, compress_matrix_V1,
        apply_momentum_smearing,
    )
    ph = phase_exp_2pt(lattice_shape=(24, 24, 24), Mom=[0, 0, 2])
    vdv = Mom_VdV_sink_t(ph, eigvecs)       # (N_mom, Nev, Nev)
    comp = compress_matrix_V1(eigvecs, N_sum=50, Ctype='I')
    smeared = apply_momentum_smearing(eigvecs, [0, 0, 2])

注意事项/边界
--------------
1. 原文件首行是 ``from argparse import Namespace``，其后才是字符串
   表达式；为使模块拥有真正的 ``__doc__``（且位于任何 ``__future__``
   导入之前），本版把详细模块文档置于文件最顶部，同时原样保留原导入
   语句与旧字符串表达式（二者现位于顶部文档之后）。剥离/新增 docstring
   后的可执行语句与历史 AST 保持等价。
2. 所有数组输出经 ``pyqcd.tools._backend`` 留在活动后端（除
   ``momsmear_phase`` 明确返回 numpy complex128）；输入校验/形状规则
   见各函数文档。
3. 随机压缩 V2–V4/噪声生成接受 ``seed``（int/Generator）；同 seed 在
   同一 numpy 版本/调用顺序下可复现；不同后端通过先生成 numpy 随机
   数再转换，保持跨后端数值一致。
4. 不 import ``refer``/``pyqcd.testing``；物理常量与 γ 矩阵来自
   ``pyqcd.lattice``（经 ``_vertex`` 的导入链）。
"""
from argparse import Namespace
"""顶点函数：VdV / VVV 动量投影顶点、相位因子；本征模压缩（蒸馏降维）。"""
from ._vertex import (
    phase_exp_2pt, phase_exp_3pt, Mom_VdV_sink_t, Mom_VVV_sink_t,
    VdV_sink_t_link, sink2src, momsmear_phase, apply_momentum_smearing,
)
from ._eigcompress import (
    inner_product, check_orthonormal, normalize, orthnormal_append,
    create_noise, compress_matrix_V1, compress_matrix_V2,
    compress_matrix_V3, compress_matrix_V4, create_omega_accelerate,
    bi_anomaly_indices, bi_kept_indices, filter_bi_modes,
)

__all__ = [
    "phase_exp_2pt", "phase_exp_3pt", "Mom_VdV_sink_t", "Mom_VVV_sink_t",
    "VdV_sink_t_link", "sink2src", "momsmear_phase",
    "apply_momentum_smearing",
    "inner_product", "check_orthonormal", "normalize", "orthnormal_append",
    "create_noise", "compress_matrix_V1", "compress_matrix_V2",
    "compress_matrix_V3", "compress_matrix_V4", "create_omega_accelerate",
    "bi_anomaly_indices", "bi_kept_indices", "filter_bi_modes",
]

Namespace.__module__ = "pyqcd.vertex"
