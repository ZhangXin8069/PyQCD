"""格点涂抹：HYP 涂抹（Hasenbusch 2001）与 Stout 涂抹（Morningstar–Peardon 2004）。

模块定位
========
``pyqcd.smear`` 提供规范链接的 UV 正则化/平滑算法，作为梯度流之外的
备选方案：HYP（三级排除方向超立方涂抹）与 Stout（空间三方向指数化
涂抹）。两者都是**纯规范场操作**，不依赖费米子/本征矢；输入输出均
使用 PyQCD 统一规范场布局 ``(Nt, Nz, Ny, Nx, 4, Nc, Nc)``（后两轴为
颜色矩阵），方向标签 ``0=x, 1=y, 2=z, 3=t`` 对应坐标轴 ``3−dir``。
所有运算通过 ``pyqcd.tools._backend.get_backend()`` 在 numpy/cupy/torch
后端完成（与上游相同，返回活动后端数组）。

物理背景与约定
--------------
* **HYP**（Hasenfratz–Knechtli 2001，``_hyp.py``）：三级嵌套“排除
  方向”平均。每层的基链接都使用原始 ``U_μ``，按
  ``bar V_{μ;νρ}``（第 3 层，剩 1 个 η 方向，2 个正反 staple）→
  ``tilde V_{μ;ν}``（第 2 层，ρ 另两方向，4 个 staple）→
  ``V_μ``（第 1 层，ν 其余 3 方向，6 个 staple）逐级投影到 SU(3)。
  标准参数 ``(alpha1, alpha2, alpha3) = (0.75, 0.6, 0.3)``；
  ``proj_su3`` 用 SVD 极分解 ``A=UΣV† → UV†`` 再 det 归一，稳定得到
  SU(3)。
* **Stout**（Morningstar–Peardon 2004，``_stout.py``）：只涂抹空间
  三个方向 ``μ∈{0,1,2}``，时间链接 ``μ=3`` 保持不变。每步对每方向
  构造两个空间横向方向 ν≠μ 的正反 staple 之和 ``C_μ``，
  ``Ω=ρ·C·U†``，取反厄米无迹 ``Q=½i(Ω†−Ω) − tr[½i(Ω†−Ω)]/Nc·I``，
  用 SU(3) Cayley–Hamilton 解析计算 ``exp(iQ)``，更新
  ``U_new = exp(iQ)·U``。真实蒸馏数据使用 ``nstep=20, ρ=0.12``
  （``stout_smear_20_0.12`` 系综约定）。
* 约定：无显式重投影（Stout 指数化保持 SU(3)）；输入应是 SU(3)
  组态，非 SU(3) 输入可能使反厄米/迹扣除行为偏离预期。HYP 输出也
  通过每次 ``proj_su3`` 保持 SU(3)。

公开导出（``__all__``）
======================
============================  ============================================
名称                          职责
============================  ============================================
``hyp_smear(U, alpha1, alpha2, alpha3)``
                              标准四维 HYP 完整三级涂抹
``proj_su3(A)``               批量颜色矩阵的 SU(3) 极分解投影
``stout_smear(gauge, nstep, rho, verbose, logger, traceless)``
                              空间三方向 Stout 指数化涂抹
============================  ============================================

上下游与调用关系
----------------
* 上游：仅 ``pyqcd.tools._backend``；``_stout`` 在 verbose 时延迟导入
  ``pyqcd.renorm._gradient_flow.flow_action_density`` 打印作用量监视。
* 下游：``pyqcd.smear.__init__`` 重导出；测试/示例、
  ``pyqcd.testing`` 的 ``test_hyp_vs_flow_consistent``、
  ``test_stout_smear``（SU(3) 保持、平滑场作用量下降、平场不动、时间
  链不变）等调用；分析/重整化管线在流化之外的涂抹方案中使用。
* 数据流：输入 gauge（后端数组）→ 输出同形状/同后端涂抹场；不写盘、
  不做费米子收缩。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.smear import hyp_smear, stout_smear
    U_hyp = hyp_smear(U)                    # 默认 alpha=(0.75, 0.6, 0.3)
    U_stout = stout_smear(U, nstep=20, rho=0.12)  # 空间三方向，时间不变

注意事项与边界
--------------
1. 输入/输出布局固定为 ``(Nt,Nz,Ny,Nx,4,Nc,Nc)``；颜色维默认
   ``Nc=3``（HYP 的 ``proj_su3`` 逻辑对一般方块矩阵也可做极分解，
   但物理约定是 SU(3)）。
2. HYP 零参数（``alpha1=0``）与 Stout 的 ``nstep=0`` 都返回与输入
   独立的副本（不共享存储），保证“输入不可变/输出可安全持有”的
   所有权契约。
3. Stout 的 ``traceless=False`` 是刻意复刻参考实现的诊断路径（迹扣除
   未生效，Q 保留迹），仅用于逐位对照，不应作为物理涂抹使用。
4. 涂抹不是梯度流：没有流时间 τ 的概念；Stout 的 nstep、ρ 与 HYP 的
   alpha 参数需按系综/测试契约固定，不能与流时间混写。
"""
from argparse import Namespace

from ._hyp import hyp_smear, proj_su3
from ._stout import stout_smear

__all__ = ["hyp_smear", "proj_su3", "stout_smear"]

Namespace.__module__ = "pyqcd.smear"
