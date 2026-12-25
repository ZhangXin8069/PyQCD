"""PyQCD 管线子包：集中配置 + 9 步管线调度（蒸馏→OPE→分析→梯度流 TMD）。

中文说明（模块级）
------------------
1. 模块定位
   ``pyqcd.pipeline`` 是本库的工程编排层：把格点系综参数、蒸馏/OPE/分析/
   报告参数集中在 :mod:`pyqcd.pipeline._config`，把分步计算与断点续跑放在
   :mod:`pyqcd.pipeline._steps`，并由 :mod:`pyqcd.pipeline._runner` 与
   :mod:`pyqcd.pipeline._validate` 提供统一的调度入口、运行目录分配、环境快照、
   原始数据守卫和进度日志。本 ``__init__`` 只做显式 re-export，本身不执行计算。

2. 背景与算法/工程约定
   - 默认系综：``beta6.20_mu-0.2770_ms-0.2400_L24x72``（24³×72，a≈0.1053 fm）；
     10 组态默认列表来自 ``_config.CONF_IDS``。
   - 步骤序列（默认 9 步）：``env`` → ``vertex`` → ``2pt`` → ``ope`` → ``3pt``
     → ``4pt`` → ``analysis`` → ``plots`` → ``report``；另有 ``tmd`` 步用于
     梯度流重整化胶子 TMD-PDF 诊断入口。
   - 运行目录：由 ``_run_dir.reserve_unique_run_dir`` 在 ``output/`` 下原子创建，
     内部标准子目录 ``data/``、``analysis/``、``plots/``；产物优先写 HDF5
     （``.h5``），读取层兼容旧 ``.npy/.npz``。
   - 数据守卫：``check_raw_data`` 检查 eigensystem/perambulators/configurations
     三类原始文件齐全度；``check_input_arrays`` 检查分析输入数组存在性、形状与
     有限性；``check_files_existence`` 做模板占位符组合式存在性与大小一致性检查。
   - 进度日志：``ProgressLog`` 结合 ``progress_log``（HH:MM:SS 时间戳 + flush）
     输出完成进度与 ETA；``tlog`` 语义适合服务器 nohup/tee 实时落盘。
   - 后端与精度：管线配置携带 ``backend``（默认 ``'cupy'``，可选 ``'torch'``）
     与 ``precision``（``'complex64'``/``'complex128'``），由步骤函数统一调用
     ``pyqcd.tools.set_backend/set_precision``。

3. 主要公开 API 一览
   配置常量（来自 ``_config``）：
   - ``ENSEMBLE``、``NX``/``NY``/``NZ``/``NT``、``ALttc``、``A_INV``、``FM2GEV``；
   - ``CONF_IDS``、``NEV``、``NEV1``、``MOM_SINK_VDV``、``MOM_SINK_VVV``；
   - ``DELTA_Z``、``Z_DIR``、``OPE_COMPONENTS``、``PRECISION``、``T_SEP``、
     ``T_SEP_3PT``；
   - 强子算符 DSL 常量：``PION_SINK/SRC``、``PROTON_SINK/SRC``、
     ``NEUTRON_SINK/SRC``、``PP_SINK/SRC``、``PN_SINK/SRC``、``PJN_*``。
   调度与守卫函数：
   - ``make_run_dir(tag=None)``：原子创建唯一运行目录及标准子目录；
   - ``step_env(conf_ids)``：环境检查（cupy/numpy 探测与路径快照）；
   - ``step_tmd(config, run_dir, gauge, tau, z_list, b_list, ...)``：
     梯度流 + 胶子 TMD 算符矩阵元并写 ``tmd_gluon_flow.json``；
   - ``run_pipeline(...)``：完整 9 步（+tmd）调度入口，委托 ``_steps.run_pipeline``；
   - ``run_gradient_flow_gluon_ope(...)``：读取 ILDG 组态并生成 schema-v2
     OPE ``.npy/.json`` 配对产物；
   - ``progress_log`` / ``ProgressLog``、``check_raw_data``、
     ``check_input_arrays``、``check_files_existence``：日志与数据守卫。

4. 数据流 / 上下游
   上游：外部原始数据目录（``/public/group/lqcd/...``）与 :mod:`pyqcd.tools`
   的 I/O/后端；内部：``_runner`` 调度 ``_steps``，``_steps`` 调用
   :mod:`pyqcd.vertex`、:mod:`pyqcd.contraction`、:mod:`pyqcd.operator`、
   :mod:`pyqcd.analysis`、:mod:`pyqcd.renorm`；下游：``pyqcd.testing`` 的
   回归/工作流测试与命令行脚本消费 ``pyqcd.pipeline`` 导出。产物写入
   ``<run_dir>/data/...``、``<run_dir>/analysis/...``、``<run_dir>/plots/...``。

5. 最小使用示例
   ::

       from pyqcd.pipeline import run_pipeline, progress_log
       result = run_pipeline(
           steps=('env', 'vertex', '2pt', 'analysis'),
           conf_ids=[6250], logger=progress_log)
       print(result['run_dir'], result['timing'])

6. 注意事项与边界
   - 本模块导入时会导入 ``_config``、``_runner``、``_steps`` 等重模块
     （含 numpy/h5py 等依赖），不适合在要求轻量的顶层场景反复 import；
   - 导出顺序：本文件的 ``from ._runner import ...`` 依赖 ``_steps``；
     修改导出名时需同步 ``__all__`` 与各测试契约；
   - ``__all__`` 末尾的 ``Namespace.__module__`` 赋值只为兼容旧 pickle 路径/
     对象归属标识，不改变 argparse.Namespace 行为；
   - ``run_pipeline`` 的 ``steps`` 参数若含未知步骤且未设 ``skip_missing=True``
     会抛 ``ValueError``；默认 ``backend='cupy'``，无 CUDA 环境请显式传
     ``backend='torch'`` 或 ``'numpy'``（部分 OPE 步骤要求 GPU 后端）。
"""
from argparse import Namespace
"""管线编排：集中配置 + 步骤调度（蒸馏→OPE→分析→梯度流 TMD）。"""
# 配置常量 re-export（系综/格点/算符 DSL/OPE/精度）
from ._config import (
    ENSEMBLE, NX, NY, NZ, NT, ALttc, A_INV, FM2GEV, CONF_IDS,
    NEV, NEV1, MOM_SINK_VDV, MOM_SINK_VVV, DELTA_Z, Z_DIR, OPE_COMPONENTS,
    PRECISION, T_SEP, T_SEP_3PT, PION_SINK, PION_SRC, PROTON_SINK, PROTON_SRC,
    NEUTRON_SINK, NEUTRON_SRC, PP_SINK, PP_SRC, PN_SINK, PN_SRC,
    PJN_SINK, PJN_CURR, PJN_SRC,
)
# 调度门面：运行目录/环境/TMD 步/9 步管线
from ._runner import make_run_dir, step_env, step_tmd, run_pipeline
# 单组态梯度流胶子 OPE 驱动（ILDG -> schema-v2）
from ._gradient_flow_gluon import run_gradient_flow_gluon_ope
# 数据守卫与进度日志
from ._validate import (
    progress_log, ProgressLog, check_raw_data, check_input_arrays,
    check_files_existence,
)

__all__ = [
    "check_files_existence",
    "ENSEMBLE", "NX", "NY", "NZ", "NT", "ALttc", "A_INV", "FM2GEV", "CONF_IDS",
    "NEV", "NEV1", "MOM_SINK_VDV", "MOM_SINK_VVV", "DELTA_Z", "Z_DIR",
    "OPE_COMPONENTS", "PRECISION", "T_SEP", "T_SEP_3PT",
    "PION_SINK", "PION_SRC", "PROTON_SINK", "PROTON_SRC",
    "NEUTRON_SINK", "NEUTRON_SRC", "PP_SINK", "PP_SRC", "PN_SINK", "PN_SRC",
    "PJN_SINK", "PJN_CURR", "PJN_SRC",
    "make_run_dir", "step_env", "step_tmd", "run_pipeline",
    "run_gradient_flow_gluon_ope",
    "progress_log", "ProgressLog", "check_raw_data", "check_input_arrays",
]

# 兼容历史对象归属标识：让 argparse.Namespace 的 module 名指向本包（不影响行为）
Namespace.__module__ = "pyqcd.pipeline"
