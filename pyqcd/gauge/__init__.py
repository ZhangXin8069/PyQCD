"""纯数组纯规范观测量：Wilson/Polyakov 圈、Clover 场强与拓扑荷。

模块定位
========
``pyqcd.gauge`` 提供仅依赖规范链接数组的“纯规范”观测量。它不包含
费米子、不读取文件、不做 MPI 调度，也不依赖 ``operator``/``vertex``
等上层子包（只使用 ``pyqcd.tools._backend`` 的当前后端）。输入统一
为 PyQCD 规范场布局 ``(Nt, Nz, Ny, Nx, 4, Nc, Nc)``，其中方向标签
为 ``0=x, 1=y, 2=z, 3=t``，故坐标轴 ``axis = 3 − direction``；
``Nt,Nz,Ny,Nx`` 是四个格点方向长度，第 5 轴固定长度 4（链接方向），
最后两轴是 SU(Nc) 颜色矩阵 (行, 列)。输出保留当前 NumPy/CuPy/Torch
后端与设备（除验证/元数据需要外不做隐式 host 转换）。

物理约定与边界
--------------
* 支持 dtype 明确限定为 ``float32/float64/complex64/complex128``；
  bool、整数、float16/bfloat16/complex32 等一律拒绝（见
  ``_observables._SUPPORTED_NUMPY_DTYPES``）。规范链接通常为复数。
* 周期边界：沿每个方向用 ``roll`` 实现；回程链接一律取 ``U†``
  （共轭转置），不使用数组反转近似。
* Wilson 圈：``W_{μν}(R,T)`` 沿四段路径
  ``+μ (R 步) → +ν (T 步) → −μ (R 步) → −ν (T 步)`` 相乘后取
  ``Re Tr / Nc``。``average=True`` 返回体积平均，``False`` 返回逐点
  场 ``(Nt,Nz,Ny,Nx)``；``R=0`` 或 ``T=0`` 为零面积单位圈（逐点为 1）。
* Polyakov 圈：沿完整周期方向（默认时间方向 ``3``）乘积取
  ``Tr / Nc``（保留 SU(3) 中心相位，因此**不取实部**）；默认返回固定
  时间切片上的空间逐点值，``average=True`` 才给空间平均。
* Clover 场强：四叶 plaquette 组合
  ``F_{μν} = (−i/8) Σ(P − P†)``；默认 ``traceless=True`` 再减去
  ``Tr(F) I / Nc``，得到 Hermitian 无迹的 su(Nc) 场强。该实现是
  **有限格距 bare Clover 离散**，未做梯度流涂抹、未乘 ``a⁻⁴``、
  未做重整化/连续外推。
* 拓扑荷密度：
  ``q(x) = 1/(32π²) ε_{μνρσ} Tr[F_{μν}F_{ρσ}]``，代码化为三项式
  ``[Tr(F01F23) − Tr(F02F13) + Tr(F03F12)]/(4π²)``，无量纲（已吸收
  ``a⁴`` 的格点约定）。API **严格区分**：
  逐点密度 ``*_density`` → ``(Nt,Nz,Ny,Nx)``；
  体积平均 ``*_density_average``/``*_average`` → 标量 ``<q>_V``；
  总和 ``*_charge``/``total_*`` → 标量 ``Q=Σ_x q(x)``。
  三者不可混称 ``charge``/``density``。

公开导出（``__init__.__all__``，均来自 ``_observables.py``）
==========================================================
===========================================  ================================
名称                                         返回值/语义
===========================================  ================================
``wilson_rectangle(gauge,R,T,mu,nu,*,average=True)``
                                             矩形 Wilson 圈（逐点或平均）
``wilson_loop(gauge,R,T,mu,nu,*,average=True)``
                                             上者的语义别名
``polyakov_loop(gauge,time_dir=3,*,average=False,direction=None)``
                                             周期 Polyakov 圈（逐点或平均）
``polyakov_loop_average(gauge,time_dir=3,*,direction=None)``
                                             Polyakov 空间平均
``clover_field_strength(gauge,mu,nu,*,traceless=True)``
                                             四叶 Clover F_{μν}（3×3 场）
``clover_topological_charge_density(gauge,*,traceless=True)``
                                             逐点 q(x)
``clover_topological_charge(gauge,*,traceless=True)``
                                             总 Q=Σq
``clover_topological_charge_density_average(gauge,*,traceless=True)``
                                             体积平均 <q>_V
``clover_topological_charge_average(gauge,*,traceless=True)``
                                             density_average 的兼容别名
``topological_charge_density``               ``clover_..._density`` 短别名
``topological_charge``                       ``clover_..._charge`` 短别名
``total_topological_charge``                 ``clover_..._charge`` 短别名
``topological_charge_density_average``       ``clover_..._density_average`` 短别名
===========================================  ================================

下游与调用关系
--------------
* ``pyqcd.operator`` 的旧版 OPE 使用自己的 ``plaquette_clover``（有限
  格距未去迹）与别处 ``clover_field_strength``（无迹）不可混同；若
  需要无迹场强可在算子层按显式投影处理（见 ``_gradient_flow_gluon_ope``）。
* ``pyqcd.testing`` 的规范观测量契约测试对 numpy/cupy/torch 三后端
  检查本模块的数值一致性与输入验证。
* 本子包不直接读写 HDF5/lime；读取由 ``pyqcd.tools``/``operator`` 做。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.gauge import wilson_rectangle, clover_field_strength
    # U: (Nt,Nz,Ny,Nx,4,Nc,Nc) 规范链接
    w_avg = wilson_rectangle(U, 1, 1, 0, 3)          # x-t plaquette 平均
    w_pt = wilson_rectangle(U, 1, 1, 0, 3, average=False)  # 逐点
    F_xy = clover_field_strength(U, 0, 1)            # (Nt,Nz,Ny,Nx,Nc,Nc)

注意事项/兼容性
---------------
1. 所有公开入口都会先``_validate_gauge`` 校验形状/正长度/支持 dtype，
   非法输入统一抛 ``ValueError``；方向索引必须为 0..3 的整数（非 bool）。
2. ``average`` 必须是 Python/NumPy bool 值；整数 0/1 会被拒绝。
3. ``polyakov_loop`` 的 ``direction`` 只是 ``time_dir`` 的清晰兼容关键字；
   同时传入时 ``direction`` 覆盖 ``time_dir``。
4. ``clover_topological_charge_*`` 的 ``traceless=False`` 仅用于复现
   历史未去迹 bare Clover 离散值；默认 ``traceless=True`` 才是标准
   su(Nc) 场强约定。
"""

from ._observables import (
    clover_field_strength,
    clover_topological_charge,
    clover_topological_charge_average,
    clover_topological_charge_density,
    clover_topological_charge_density_average,
    polyakov_loop,
    polyakov_loop_average,
    topological_charge,
    topological_charge_density,
    topological_charge_density_average,
    total_topological_charge,
    wilson_loop,
    wilson_rectangle,
)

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
