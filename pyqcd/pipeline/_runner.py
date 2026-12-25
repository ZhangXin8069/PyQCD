"""管线：蒸馏计算 + 胶子 OPE + 统计分析 + 梯度流重整化 TMD 的 9 步调度。

编排实现见 ``_steps.py``（照抄冻结蒸馏基线逻辑、
自包含调用 pyqcd 子包）；本模块提供向后兼容的调度入口：

    1. env     环境检查
    2. vertex  顶点函数（VdV/VVV）
    3. 2pt     2pt 关联函数（pp/pn/pion）
    4. ope     胶子 OPE 算符（Clover F̃ + Wilson 线）
    5. 3pt     PJN 3pt
    6. 4pt     PJNNJNp 4pt
    7. analysis Jackknife/meff/ratio
    8. plots   绘图
    9. report  LaTeX 报告
    10. tmd    梯度流重整化胶子 TMD-PDF（本库核心目标，新增）

中文说明（模块级）
------------------
1. 模块定位
   本模块是 ``pyqcd.pipeline`` 的编排门面（facade）：向调用方暴露
   ``make_run_dir``、``step_env``、``step_tmd``、``run_pipeline`` 四个入口，
   内部把完整 9 步实现委托给 :mod:`pyqcd.pipeline._steps` 与
   :mod:`pyqcd.pipeline._run_dir`。它本身不实现蒸馏/OPE/拟合细节，只负责
   运行目录初始化、环境信息探测、TMD 矩阵元步进以及参数转发。

2. 背景与算法/约定
   - ``step_env``：不启动计算，仅探测 GPU 后端是否可用（尝试 import cupy；
     成功记 ``'cupy'``，失败记 ``'numpy'``，不实际初始化 CUDA）并汇总默认
     系综/精度/格点/规范目录信息。
   - ``step_tmd``：物理链核心小步：解析 staple 臂长 → 对规范场做 Wilson flow
     （``wilson_flow(gauge, tau, eps)``）→ 在 flowed gauge 上计算胶子 TMD
     矩阵元 ``tmd_matrix_elements(V, z_list, b_list, z_dir, b_dir=0, L=...)``
     → 同时统计流作用量密度 ``t2E = tau² * <E>`` → 写
     ``<run_dir>/tmd_gluon_flow.json``（含 tau、tau_convention='t/a^2'、
     flow_eps、t2E、z/b 列表、staple_length、color_normalization、O_z_b）。
     同一流场供 TMD 与 t²E 共享，避免重复积分成本。
   - ``run_pipeline``：参数转发给 ``_steps.run_pipeline``；默认步骤序列为
     ``env, vertex, 2pt, ope, 3pt, 4pt, analysis, plots, report``；``tmd`` 需
     调用方在 ``steps`` 中显式指定。精度、组态、后端等通过关键字参数传递。
   - 输出产物约定：新产物优先 HDF5，读取层兼容旧 ``.npy/.npz``；LaTeX 报告由
     ``report`` 步调用 xelatex 两遍生成 ``physics_report.pdf``。

3. 主要公开 API 一览
   - ``make_run_dir(tag: str = None) -> str``：在 ``_config.OUTPUT_DIR`` 下
     原子分配唯一运行目录并创建 ``data/``、``plots/``、``analysis/`` 子目录。
   - ``step_env(conf_ids=CONF_IDS) -> dict``：环境检查与摘要字典。
   - ``step_tmd(config, run_dir, gauge, tau, z_list, b_list, z_dir=Z_DIR,
     eps=0.01, staple_length=None, color_normalization='fundamental_trace')``：
     计算并保存单组态梯度流胶子 TMD 矩阵元，返回矩阵元数组。
   - ``run_pipeline(steps=..., conf_ids=None, run_dir=None, logger=print, **kw)``：
     9 步（+tmd）管线总调度，返回 ``_steps.run_pipeline`` 的结果字典
     ``{'run_dir', 'timing', 'summary', 'meff', 'ratio_conn', 'env'}``。

4. 数据流 / 上下游
   上游：``_config`` 的常量与路径函数；``_steps`` 提供完整步骤实现；
   ``_tmd9._resolve_staple_length`` 只做参数归一化时被延迟导入（避免重依赖）。
   ``step_tmd`` 调用 :mod:`pyqcd.renorm._gradient_flow`（Wilson flow 与流作用量
   密度）和 :mod:`pyqcd.renorm._tmd`（TMD 算符矩阵元）；输出写运行目录 JSON。
   ``run_pipeline`` 由 CLI 脚本、测试套件（如蒸馏回归与工作流冒烟）调用。

5. 最小使用示例
   ::

       from pyqcd.pipeline import run_pipeline, make_run_dir
       run_dir = make_run_dir('smoke')
       result = run_pipeline(
           steps=('env',), conf_ids=[6250], run_dir=run_dir,
           logger=print)
       print(result['timing'])

       # 单组态 TMD 矩阵元步（需已有 gauge 数组）
       # out = step_tmd(config, run_dir, gauge, tau=3.0,
       #                z_list=[0, 1, 2], b_list=[0, 1, 2])

6. 注意事项与边界
   - ``make_run_dir`` 保证唯一目录名并创建三个标准子目录；若传入已存在路径给
     ``run_pipeline(run_dir=...)`` 则会直接复用并 ``makedirs(exist_ok=True)``，
     不做覆盖保护。
   - ``step_env`` 的 ``gpu`` 字段只是 ``cupy`` import 可用性，不等于 flow/
     OPE 可运行；实际设备可用性由计算步骤的后端检查决定。
   - ``step_tmd`` 的 ``tau`` 约定为格点单位 ``t/a^2``（JSON 中显式记录
     ``tau_convention``）；``t2E`` 是流作用量密度 tau²⟨E⟩，不是物理单位能量。
   - ``staple_length`` 未给出时由 ``z_list`` 最大绝对值推导；必须保证同一
     批 z 共享唯一臂长。
   - ``step_tmd`` 会覆盖同名 ``tmd_gluon_flow.json``；返回的数组为
     ``tmd_matrix_elements`` 原始对象，未做重算/缓存检查。
   - ``run_pipeline`` 通过 ``**kw`` 透传，不要传入与 ``_steps.run_pipeline``
     签名冲突的已由本函数显式传参的关键字。
"""
from __future__ import annotations

import json
import os

from . import _config as _pipeline_config
from ._config import (
    CONF_IDS, NEV, NEV1, PRECISION, NT, NX, ALttc, FM2GEV, T_SEP,
    DELTA_Z, Z_DIR, OPE_COMPONENTS, LOGS_DIR, PLOTS_DIR,
    get_gauge_path,
)
from ._steps import run_pipeline as _run_pipeline_full
from ._run_dir import reserve_unique_run_dir


def make_run_dir(tag: str = None) -> str:
    """原子创建本轮唯一输出目录并初始化标准子目录。

    目的
    ----
    为一次管线运行分配唯一根目录（在 ``pyqcd.pipeline._config.OUTPUT_DIR``
    下，按时间/纳秒/PID/随机令牌防冲突），并预先建好 ``data/``、``plots/``、
    ``analysis/`` 三个标准子目录，供后续步骤直接写入。

    参数
    ----
    tag : str or None, optional
        追加在运行目录名末尾的可读标签（如测试名/任务名）；须为单个路径
        分量字符串，``None``/空串表示无标签。

    返回
    ----
    str
        新创建的唯一运行目录绝对/相对路径字符串。

    异常
    ----
    - ``ValueError``：``tag`` 非法（非字符串或含路径分隔符/NUL）；
    - ``OSError``：输出根或子目录无法创建；
    - ``FileExistsError``：底层 ``reserve_unique_run_dir`` 16 次重试均冲突。

    关键步骤
    --------
    1. 调 ``reserve_unique_run_dir(OUTPUT_DIR, tag=tag)`` 原子抢占根目录；
    2. 依次 ``os.makedirs`` 创建 ``data``、``plots``、``analysis``（幂等）；
    3. 返回 ``run_dir``。

    Notes
    -----
    只创建目录，不写 ``run_config.json`` 或 ``env.json``；这些由
    ``_steps.run_pipeline`` 的调度流程完成。目录布局与冻结基线保持一致。
    """
    run_dir = reserve_unique_run_dir(_pipeline_config.OUTPUT_DIR, tag=tag)
    os.makedirs(os.path.join(run_dir, 'data'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'plots'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'analysis'), exist_ok=True)
    return run_dir


def step_env(conf_ids=CONF_IDS):
    """环境检查：GPU/数据路径。返回环境信息 dict。

    目的
    ----
    在真实计算前给出轻量环境摘要，供日志/报告记录本次运行的系综/格点/精度
    以及可用的 GPU 后端线索。

    参数
    ----
    conf_ids : sequence, optional
        组态 ID 列表，默认 ``_config.CONF_IDS``（10 个默认组态）。仅用
        ``conf_ids[0]`` 推导规范组态目录。

    返回
    -------
    dict
        键：
        - ``conf_ids``：传入的组态列表（原样引用）；
        - ``precision``：默认精度 ``PRECISION``（complex64）；
        - ``nx`` / ``nt``：空间边长/时间长度；
        - ``gauge_dir``：首个组态规范文件所在目录
          ``os.path.dirname(get_gauge_path(conf_ids[0]))``；
        - ``gpu``：若 ``import cupy`` 成功为 ``'cupy'``，否则 ``'numpy'``。

    异常
    ----
    - ``ImportError`` 已被捕获（cupy 不存在时降级）；
    - 若 ``conf_ids`` 为空序列，访问 ``conf_ids[0]`` 会抛 ``IndexError``。

    Notes
    -----
    1. 这里只探测 cupy 可导入性，不调用 CUDA runtime、不初始化设备，也
       不探测 torch 后端；实际能否用 GPU 由各计算步骤自己处理。
    2. 不读取任何数据文件，不创建目录。
    """
    info = {
        'conf_ids': conf_ids,
        'precision': PRECISION,
        'nx': NX, 'nt': NT,
        'gauge_dir': os.path.dirname(get_gauge_path(conf_ids[0])),
    }
    try:
        import cupy  # noqa: F401
        info['gpu'] = 'cupy'
    except ImportError:
        info['gpu'] = 'numpy'
    return info


def step_tmd(config, run_dir, gauge, tau, z_list, b_list,
             z_dir=Z_DIR, eps=0.01, staple_length=None,
             color_normalization='fundamental_trace'):
    """梯度流重整化胶子 TMD-PDF 矩阵元（核心目标）。

    目的
    ----
    对给定规范组态执行 Wilson flow（RK3 梯度流），在流场上计算胶子 TMD
    矩阵元 ``O(z,b)``，并把参数、流作用量诊断与矩阵元写入运行目录的
    ``tmd_gluon_flow.json``，返回原始矩阵元数组。

    参数
    ----
    config : dict
        管线配置字典；本函数当前不使用其字段，保留为统一步骤签名。
    run_dir : str
        本轮运行根目录；JSON 写入 ``<run_dir>/tmd_gluon_flow.json``。
    gauge : ndarray
        规范场数组，形状按 reader 约定 ``(Nt, Nz, Ny, Nx, 4, 3, 3)``；
        支持 numpy/cupy/torch（由当前全局后端与 ``wilson_flow`` 决定）。
    tau : float
        梯度流时间（格点单位 ``t/a²``；物理方案对应 ``tau=3a²``，即 t=3）。
    z_list : sequence of int
        Wilson 线/算符空间位移 z 采样点列表（格点单位）。
    b_list : sequence of int
        横向位移 b 采样点列表（格点单位）。
    z_dir : int, optional
        算符 z 方向索引（0=x, 1=y, 2=z），默认 ``_config.Z_DIR=2``。
    eps : float, optional
        RK3 流积分步长，默认 0.01；传给 ``wilson_flow``。
    staple_length : int or None, optional
        Wilson 线 staple 臂长（格点单位）；``None`` 时由
        ``_resolve_staple_length`` 取 ``max(abs(z))``。
    color_normalization : str, optional
        color 结构归一化选择，默认 ``'fundamental_trace'``；传给
        ``tmd_matrix_elements``。

    返回
    -------
    ndarray
        ``tmd_matrix_elements`` 返回的胶子 TMD 矩阵元数组（形状由 z/b 列表与
        算符实现决定，通常含流时间与 z/b 轴；未强制转 numpy）。

    异常
    ----
    - ``ValueError``：``z_list`` 为空或 ``staple_length`` 非非负整数；
    - 后端/显存/流积分异常：由 ``wilson_flow``、``flow_action_density`` 或
      ``tmd_matrix_elements`` 抛出；
    - ``OSError``：运行目录不可写/JSON 写入失败。

    公式与算法步骤
    --------------
    1. 解析统一 staple 臂长 ``L = _resolve_staple_length(z_list, staple_length)``；
    2. 执行 Wilson flow：``V = wilson_flow(gauge, tau, eps=eps)``；
    3. 在 ``V`` 上计算 TMD 矩阵元：
       ``out = tmd_matrix_elements(V, z_list, b_list, z_dir=z_dir, b_dir=0,
       L=L, color_normalization=...)``；
    4. 计算流作用量密度诊断：``t2E = tau² · mean(flow_action_density(V))``
       （平均按全部格点，``flow_action_density`` 的 Clover 能量密度定义）；
    5. 组装结果字典：``O_z_b``（``out.tolist()``，转嵌套列表以支持 JSON）、
       ``tau``、``tau_convention='t/a^2'``、``flow_eps``、``t2E``、``z_list``、
       ``b_list``、``staple_length``、``color_normalization``；
    6. 写 ``tmd_gluon_flow.json``（indent=2）并返回 ``out``。

    Notes
    -----
    - 同一次 flowed gauge ``V`` 同时用于 TMD 算符与 t²E，避免重复流积分；
    - ``b_dir`` 当前固定为 0（x 方向），因为 z_dir 默认 2；若请求 z_dir=0
      与 b_dir=0 重合，``tmd_matrix_elements`` 内部会校验方向合法性；
    - ``out.tolist()`` 要求 ``out`` 支持该方法（numpy/cupy/torch 张量均可）；
      若为标量或特殊对象需由调用方保证；
    - ``t2E`` 使用 float() 强制转 Python float 以便 JSON 序列化，单位为格点
      无量纲（``tau`` 以 ``t/a²`` 计）；
    - 该步只做单组态一次性的矩阵元计算，不执行不连同比值/拟合/匹配等后续
      统计链（那些由 ``_tmd9`` 及分析/renorm 模块完成）。
    """
    from ..renorm._gradient_flow import flow_action_density, wilson_flow
    from ..renorm._tmd import tmd_matrix_elements
    from ._tmd9 import _resolve_staple_length

    # Wilson flow 是本步骤的主导成本；同一流场同时供 TMD 与 t²E 使用。
    # 先统一 staple 臂长，确保同一批 (z,b) 使用同一个 Wilson 线几何。
    staple_length = _resolve_staple_length(z_list, staple_length)
    V = wilson_flow(gauge, tau, eps=eps)
    # 在 flowed gauge 上求 O(z,b) 胶子 TMD 矩阵元（空间求和、指定 z 方向）。
    out = tmd_matrix_elements(
        V, z_list, b_list, z_dir=z_dir, b_dir=0, L=staple_length,
        color_normalization=color_normalization)
    # 流作用量密度诊断：t²⟨E⟩（tau 为 t/a² 格点流时间）。
    t2E = tau ** 2 * flow_action_density(V).mean()
    result = {
        'O_z_b': out.tolist(),
        'tau': tau,
        'tau_convention': 't/a^2',
        'flow_eps': eps,
        't2E': float(t2E),
        'z_list': z_list,
        'b_list': b_list,
        'staple_length': staple_length,
        'color_normalization': color_normalization,
    }
    # 矩阵元与参数快照一并落盘，便于诊断/复现（覆盖同名文件）。
    with open(os.path.join(run_dir, 'tmd_gluon_flow.json'), 'w') as f:
        json.dump(result, f, indent=2)
    return out


def run_pipeline(steps=('env', 'vertex', '2pt', 'ope', '3pt', '4pt',
                        'analysis', 'plots', 'report'),
                 conf_ids=None, run_dir=None, logger=print, **kw):
    """9 步（+tmd）管线调度，委托 _steps.run_pipeline 完整实现。

    与冻结蒸馏基线 run_pipeline.py 输出结构一致；
    计算全部调用 pyqcd 子包（自包含）。返回 dict:
    {'run_dir', 'timing', 'summary', 'meff', 'ratio_conn'}。

    目的
    ----
    作为 ``pyqcd.pipeline`` 的公开调度门面，转发步骤列表/组态/运行目录/日志
    与透传关键字到 ``_steps.run_pipeline``，完成 9 步（可含 tmd）管线编排并
    返回统一结果 dict。

    参数
    ----
    steps : tuple[str, ...], optional
        要执行的步骤序列；默认 9 步
        ``('env','vertex','2pt','ope','3pt','4pt','analysis','plots','report')``。
        可显式追加 ``'tmd'``；未知步骤在未传 ``skip_missing=True`` 时抛
        ``ValueError``。
    conf_ids : sequence or None, optional
        组态 ID 列表；``None`` 或空序列时回退 ``_config.CONF_IDS``。
    run_dir : str or None, optional
        已有/指定运行目录；``None`` 时由 ``_steps.run_pipeline`` 内部原子
        分配新目录。指定后直接复用，不检查是否已有同名产物。
    logger : callable, optional
        兼容 ``print`` 与 ``logging.Logger`` 风格的消息输出函数，默认
        ``print``。
    **kw
        其余关键字原样透传给 ``_steps.run_pipeline``，例如 ``precision``、
        ``backend``、``device``、``channels``、``recompute_2pt``、``preflight``/
        ``input_guard``、``skip_missing`` 等。

    返回
    -------
    dict
        来自 ``_steps.run_pipeline`` 的结果字典：
        ``{'run_dir', 'timing', 'summary', 'meff', 'ratio_conn', 'env'}``。

    异常
    ----
    由 ``_steps.run_pipeline`` 抛出，包括未知步骤 ``ValueError``、输入守卫
    失败 ``RuntimeError``、LaTeX 编译失败 ``RuntimeError``、计算/IO 异常等；
    本函数不捕获。

    Notes
    -----
    - ``conf_ids = conf_ids or CONF_IDS`` 的语义意味着传入空列表也会回退到
      默认组态；需要显式报错请直接调用 ``_steps.run_pipeline``（它对空
      ``conf_ids`` 抛 ``ValueError``）。
    - ``tmd`` 步的实现位于 ``_steps.run_pipeline`` 内部（读取第一个组态的
      gauge 调 ``gradient_flow_renormalized_tmd``）；本模块的 ``step_tmd`` 是
      另一个可直接调用的单独入口。
    - 默认 ``steps`` 不包含 ``tmd``，避免自动加载额外组态做完整 TMD 诊断。
    """
    conf_ids = conf_ids or CONF_IDS
    return _run_pipeline_full(steps=steps, conf_ids=conf_ids,
                              run_dir=run_dir, logger=logger, **kw)
