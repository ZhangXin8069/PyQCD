"""
9 步管线计算编排（pyqcd/pipeline/_steps）
==========================================

照抄冻结蒸馏基线的 compute_vertex/compute_contraction/
compute_ope/analyze/report/run_pipeline 编排逻辑（成功实例基线），
但所有计算调用 pyqcd 子包（lattice/tools/vertex/contraction/operator/
analysis），自包含且不反向依赖测试包。

步骤与逻辑输出沿用基线；张量新产物统一为 `.h5`，读取时兼容旧 `.npy/.npz`：

    data/conf{id}/VdV_mom_{id}.h5, VVV_mom_{id}.h5
    data/conf{id}/corr_{ch}_{P0|P2}_{id}.h5
    data/conf{id}/ops_mu{mu}_nu{nu}_dz{dz}_conf{id}.h5, ope_combined_conf{id}.h5
    data/conf{id}/{proton|pion}_{P0|P2}_3pt_{id}.h5, pjnnjnp_4pt_{id}.h5
    data/analysis/{meff|corr}_{had}_{mom}_{mean|err}.h5
    data/analysis/ratio_{had}_{mom}_{mean|err}.h5
    analysis/disconnected/{ratio,0_fit_data,1_fit_report,c0/chi2/ratio png}
    plots/{meff_all_channels,correlators_all_channels,ratio_3pt_all_channels}.png
    physics_report.tex/pdf（xelatex 两遍）
    analysis_summary.json, run_config.json

中文说明（模块级）
------------------
1. 模块定位
   ``pyqcd.pipeline._steps`` 是 PyQCD 9 步管线（+ 可选 tmd 步）的**完整计算
   编排实现**，由 ``pyqcd.pipeline._runner.run_pipeline`` 委托调用。它自包含地
   调用 pyqcd 的物理子包完成：
   ``env``（环境快照）→ ``vertex``（VdV/VVV）→ ``2pt``（pp/pn/pion 关联函数）
   → ``ope``（胶子 OPE 算符与组合）→ ``3pt``（PJN）→ ``4pt``（PJNNJNp）→
   ``analysis``（Jackknife/meff/ratio/disc）→ ``plots``（matplotlib 图）→
   ``report``（LaTeX/xelatex 报告）；另支持 ``tmd`` 诊断步（读取首组态 gauge
   做梯度流重整化 TMD）。本模块不反向依赖 ``pyqcd.testing``。

2. 背景与算法/约定
   - 后端/精度：所有计算函数开头按 ``get_backend_name()`` 若为 torch 则
     ``set_precision(precision)``；dtype 由 ``precision`` 映射
     ``complex64→np.complex64``、``complex128→np.complex128``。步骤函数
     （``step_*``）接收 ``config['backend']``（默认 ``'cupy'``）与
     ``config['device']``，调用 ``set_backend``。
   - 张量布局：规范场 ``(Nt, Nz, Ny, Nx, 4, 3, 3)``；顶点 VdV
     ``(Nt, n_mom, NEV, NEV)``，VVV ``(Nt, n_mom, NEV1, NEV1, NEV1)``；
     peram 时间片 ``(Nt_sink, 4, 4, Nev1, Nev1)``；2pt 源分辨
     ``(Nt_src, Nt_dt)`` 或源平均 ``(Nt_dt,)``；3pt ``(Ntau, 4)`` (gamma_mu
     分量)，4pt ``(Ntau, n_mom, 4)``。
   - 缓存/归档契约：核心产物写 HDF5 并附 canonical JSON attrs
     （``pyqcd_cache_contract_json`` + ``pyqcd_cache_contract_sha256``）与
     OPE payload SHA-256；严格缓存读取会校验契约/SHA/shape/dtype/有限性/
     顶层仅 ``data`` dataset，任一不符则忽略重算。同一请求的缓存键包含
     组态/精度/delta_z/z_dir/通道 specs/combined spec 与 gauge source 的
     stat 身份（dev/inode/size/mtime_ns/ctime_ns），防错读/串数据。
   - 断点续跑：``step_2pt`` 在 ``recompute_2pt=False`` 时对某组态若所有
     ``corr_{ch}_{P0,P2}`` 精确缓存均命中则跳过（按组态级续跑）；
     ``compute_vertices_for_config`` 支持动量指纹缓存与 strict cache；
     ``compute_ope_for_config`` 支持完整 strict OPE 缓存。
   - OPE 组合：光锥/胶子 TMD 常用算符组合 ``O = -O_{30} - O_{31} + 2O_{01}``
     （``_LEGACY_OPE_COMBINATION``，分量顺序对应 ``M^{ty;ty}``/``M^{tx;tx}``
     等）；channel 规范为 ``legacy_dual``（第二插入 Ftilde、direction=1、
     full spatial sum、bare_spatial_sum、real 投影、legacy_untraced）。
   - 并发/发布完整性：``save_array``、``_publish_ope_artifacts`` 先写临时
     文件再 ``os.replace`` 原子发布；发布前后校验 gauge source 身份未变，
     临时文件清理为 best-effort 不覆盖主异常。
   - 日志：模块提供 ``_info``/``_warn`` 兼容 ``print`` 与 ``logging.Logger``
     风格；``ProgressLog`` 用于阶段进度/ETA；GPU 内存清理/日志 best-effort。
   - 报告：``build_tex`` 生成中文 LaTeX（Fandol 字体 + 物理表格/讨论），
     ``step_report`` 调 ``xelatex`` 两遍，检查返回码、log/stdout/stderr 中
     ``Overfull``/``Float too large``/``Missing character``，并校验 PDF 新
     生成（签名变化）；失败抛包含尾部片段的 ``RuntimeError``。
   - 绘图：matplotlib 强制 Agg 后端，输出到 ``<run_dir>/plots/*.png``
     （meff/correlators/ratio_3pt）。

3. 主要公开 API 一览（本模块无 __all__，按功能分组）
   通用/统计工具：``free_gpu_memory``、``log_gpu_memory``、``save_array``、
   ``conf_data_dir``、``dump_config_snapshot``。
   步骤核心计算：
   - ``compute_vertices_for_config(conf_id, run_dir, logger,
     precision='complex64', recompute=False, mom_sink_vdv=None,
     mom_sink_vvv=None, strict_cache=None) -> {'VdV','VVV'}``；
   - ``compute_2pt_for_config(conf_id, run_dir, logger, vertices,
     precision=PRECISION, channels=('pp','pn','pion')) -> acc dict``；
   - ``compute_2pt_for_config_multi(conf_id, run_dir, logger, vertices,
     momenta=..., precision=PRECISION, channels=..., v_kind='VVV',
     strict_cache=None, recompute=False, source_resolved=False) -> acc``；
   - ``compute_2pt_polarizations_for_config_multi(...) -> {pol: {key: arr}}``；
   - ``compute_3pt_for_config(conf_id, run_dir, logger, vertices,
     precision=PRECISION, t_sep=T_SEP) -> acc``；
   - ``compute_4pt_for_config(conf_id, run_dir, logger, vertices,
     precision=PRECISION, t_sep=FOURPT_TSEP, nev1=FOURPT_NEV1,
     momenta=FOURPT_MOM, src_step=FOURPT_SRC_STEP) -> acc``；
   - ``compute_ope_for_config(conf_id, run_dir, logger,
     precision='complex64', delta_z=DELTA_Z, z_dir=Z_DIR,
     components=OPE_COMPONENTS, recompute=False) -> dict``。
   阶段调度：``step_vertex/step_2pt/step_ope/step_3pt/step_4pt``、
   ``step_analysis``、``step_plots``、``step_report``、``run_pipeline``。
   分析/绘图辅助：``load_2pt/load_3pt/load_ope``、``plot_meff_results``、
   ``plot_correlators``、``plot_connected_ratio``、``build_tex``。
   内部缓存/校验/工具（以 ``_`` 前缀）：严格契约序列化与解析、strict
   cache spec/load、OPE source 身份与状态、metadata 校验、数组规则、GPU 同
   步计时器、动量标签等。

4. 数据流 / 上下游
   上游：``_config`` 路径/参数、``_run_dir`` 唯一目录、``_validate`` 进度/
   守卫、``pyqcd.tools`` 后端/IO、``pyqcd.vertex`` 顶点与相位、``pyqcd.
   contraction`` 动态 Wick 收缩、``pyqcd.operator`` .lime reader/胶子 OPE、
   ``pyqcd.analysis`` 拟合/分析、``pyqcd.renorm`` TMD。下游：``_runner.
   run_pipeline`` 与测试/回归入口；产物落在 ``<run_dir>/data/conf{cid}/*.h5``、
   ``<run_dir>/data/analysis/``、``<run_dir>/analysis/disconnected/``、
   ``<run_dir>/plots/``、``<run_dir>/physics_report.{tex,pdf,log}``、
   ``analysis_summary.json``、``run_config.json``、``env.json``。

5. 最小使用示例
   ::

       from pyqcd.pipeline._steps import run_pipeline, progress_log
       result = run_pipeline(
           steps=('env', 'analysis', 'plots', 'report'),
           conf_ids=[6250], logger=progress_log,
           backend='numpy')
       print(result['run_dir'], result['timing'])

       # 单独计算某组态顶点（需已放置原始数据/路径配置）
       # from pyqcd.pipeline._steps import compute_vertices_for_config
       # v = compute_vertices_for_config(6250, run_dir, print)

6. 注意事项与边界
   - **GPU 依赖**：``OPE`` 要求 ``HAS_CUPY`` 或 torch 后端，否则
     ``compute_ope_for_config`` 抛 ``RuntimeError("OPE requires a GPU backend
     (torch/cupy)")``；默认 ``backend='cupy'``，无 CUDA/无 cupy 环境请
     显式传 ``backend='torch'``（并保证 torch 可用）或在独立 GPU 节点跑。
   - 内存：全量 peram 极大，``_load_peram_set`` 用 OrderedDict 缓存最近
     ``2*(T_SEP+1)+1`` 个时间片防止显存爆；3pt/4pt 按需加载；调用间
     ``free_gpu_memory`` 清理。
   - 2pt 通道 ``pn`` 因质子(uud)与中子(udd)味结构不同，``_run_2pt`` 对
     ``(PN_SINK, PN_SRC)`` 直接返回 0.0（味守恒的物理零，非计算失败）。
   - 缓存契约非常严格：把旧 HDF5 手工改名/删 attrs 会导致缓存被忽略并重算；
     若手工修改合约中的任何字段（含 shape/algorithm_version），旧数据不再
     命中。缓存写入不覆盖既有不同契约文件（路径含 contract sha256）。
   - ``run_pipeline`` 的 ``run_dir=None`` 才自动分配唯一目录；传入已有
     ``run_dir`` 会复用并覆盖同名产物。未知步骤默认抛 ValueError，除非
     ``skip_missing=True``（打 warn 跳过）。
   - 绘图/报告依赖 matplotlib/xelatex/Fandol 字体；字体/LaTeX 缺失会报错，
     源码不静默降级。报告日期取 ``datetime.now()``。
   - 部分遗留实现细节（与参考一致）：``compute_2pt_for_config`` 输出
     ``np.float64`` 源平均关联；``compute_2pt_for_config_multi`` 对源分辨
     输出 complex128 或 float64 视分支；3pt/4pt 取 ``np.real`` 累加；
     ``load_2pt/load_3pt/load_ope`` 依赖文件名模式，改名需同步。
   - 本模块不 import ``refer/`` 或 ``pyqcd.testing``；修改时应保持自包含。
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from collections import OrderedDict
from datetime import datetime

import h5py
import numpy as np

from ..tools import (
    dump_env, set_backend, get_backend, get_backend_name, set_precision,
)
from ..tools._io import (
    readin_eigvecs_gpu, readin_peram_time_slice,
    save_tensor_h5, load_tensor_h5,
)
from ..lattice import gamma
from ..vertex import phase_exp_2pt, phase_exp_3pt, Mom_VdV_sink_t
from ..contraction import (
    PeramRegistry, VRegistry, GammaRegistry, dynamic_contraction,
    clear_plan_cache, seq_peram, contract_donghx_2pt_pair,
)
from ..operator import (
    read_gauge_lime, gluon_ope_operator_z0, gluon_ope_channel,
    FieldStrengthCache, OPEChannelSpec, plaquette_clover,
    resolve_ildg_binary_record,
)
from . import _config as _pipeline_config
from ._config import (
    NT, NX, NEV, NEV1, ALttc, CONF_IDS, PRECISION,
    MOM_SINK_VDV, MOM_SINK_VVV, ANALYSIS_MOMENTA,
    PP_SINK, PP_SRC, PN_SINK, PN_SRC, PION_SINK, PION_SRC,
    PJN_SINK, PJN_SRC, PJN_CURR, PION3_SINK, PION3_SRC, PION3_CURR,
    PJNNJNP_SINK, PJNNJNP_SRC, PJNNJNP_CURR,
    FOURPT_NEV1, FOURPT_TSEP, FOURPT_MOM, FOURPT_SRC_STEP,
    T_SEP, T_SEP_3PT, DELTA_Z, Z_DIR, OPE_COMPONENTS,
    get_eigen_path, get_peram_dir, get_gauge_path,
)
from ._run_dir import reserve_unique_run_dir
from ._validate import ProgressLog

try:  # GPU 内存探测（仅 try/except，遵守 pyqcd 反模式约定）
    import cupy as _cp
    HAS_CUPY = True
except ImportError:
    _cp = None
    HAS_CUPY = False


# ═══════════════════════════════════════════════════════════════════
# 通用工具（照抄 docker-v20260805/utils.py 的用时部分）
# ═══════════════════════════════════════════════════════════════════

def _info(logger, msg):
    """兼容 print 与 logging.Logger。

    目的
    ----
    统一日志输出入口：支持两类 logger——标准库 ``logging.Logger``（有
    ``info`` 方法，调用 ``logger.info(msg)``）或普通可调用对象（如
    ``print`` / 自定义函数，直接 ``logger(msg)``）；``logger is None`` 时
    静默丢弃消息，便于静默运行/测试。

    参数
    ----
    logger : callable, logging.Logger, or None
        日志目标；None 不输出。
    msg : object
        消息内容（通常已 f-string 格式化为 str）。

    返回
    ----
    None

    异常
    ----
    不抛（但 logger 自身执行异常会传播；如 logger.info 不存在且不可调用时
    调用 ``logger(msg)`` 抛 TypeError）。

    Notes
    -----
    - 判断仅看 ``hasattr(logger, 'info')``：若传入具有 info 属性的非 logger
      对象也会被当 logging 用；若传入的 logging.Logger 方法因 level 被过滤，
      消息可能不显示（由 logging 配置决定）；
    - 本模块所有函数都用此 helper 而非直接 print（除绘图/报告细节）。
    """
    if logger is None:
        return
    if hasattr(logger, 'info'):
        logger.info(msg)
    else:
        logger(msg)


def _momentum_tag(momentum):
    """边界明确的三分量动量标签；保留常用单数字 ``P200``。

    目的
    ----
    把 ``(pz, py, px)`` 格点动量整数映射为唯一、cache/文件名安全的字符串
    标签，并与 ``_tmd9.parse_momentum_tag`` 互逆；让不同动量（含负值/多位
    数字）不会因直接拼接产生歧义（如 1,23 vs 12,3）。

    参数
    ----
    momentum : sequence[int] length 3
        动量三分量（顺序 pz,py,px），每项须为非布尔 ``int``/``np.integer``
        （bool 被拒绝，因 bool 是 int 子类）。

    返回
    ----
    str
        - 当三个分量都在 0..9 之间：紧凑格式 ``"P" + 三个数字``，如
          ``(0,0,0) -> "P000"``、``(2,0,0) -> "P200"``；
        - 否则：下划线分隔 ``"P" + str(pz)_str(py)_str(px)``，如
          ``(10,-2,0) -> "P10_-2_0"``（负号直接保留）。

    异常
    ----
    ``ValueError``：
    - momentum 不可迭代（TypeError 被包装为带中文说明的 ValueError）；
    - 长度≠3；
    - 任一分量不是整数或为 bool（消息 ``momentum 必须恰含三个非布尔整数``）。

    Notes
    -----
    - 规则保证与 ``parse_momentum_tag`` 双向一致（canonical 输出）；
    - 仅非负且每位 0..9 时使用紧凑格式；只要有一个分量 >9 或 <0 或两位数
      （如 (0,0,10)）则全部使用下划线格式，避免 ``P010`` 歧义；
    - numpy int 会被转为 Python int 再格式化；列表/元组/tuple 均可。
    """
    try:
        components = tuple(momentum)
    except TypeError as exc:
        raise ValueError("momentum 必须恰含三个整数") from exc
    # 严格拒绝 bool（Python bool 是 int 子类）与非整数（浮点/字符串等）
    if (len(components) != 3
            or any(isinstance(value, (bool, np.bool_))
                   or not isinstance(value, (int, np.integer))
                   for value in components)):
        raise ValueError("momentum 必须恰含三个非布尔整数")
    components = tuple(int(value) for value in components)
    # 0..9 单数字分量保留历史紧凑 P000/P200 格式；否则用下划线防歧义
    if all(0 <= value <= 9 for value in components):
        return "P" + "".join(str(value) for value in components)
    return "P" + "_".join(str(value) for value in components)


def _warn(logger, msg):
    """兼容 print 与 logging.Logger 的警告输出 helper。

    目的
    ----
    与 :func:`_info` 对应的警告通道：若 logger 有 ``warning`` 方法则调用
    ``logger.warning(msg)``（logging.Logger 风格），否则当作可调用对象并加
    ``"[warn] "`` 前缀输出；``logger is None`` 静默忽略。

    参数
    ----
    logger : callable, logging.Logger, or None
        日志目标；None 不输出。
    msg : object
        警告消息文本。

    返回
    ----
    None

    异常
    ----
    logger 不可调用且无 warning 时抛 TypeError；logger 内部异常透传。

    Notes
    -----
    - 与 ``_info`` 不同，非 logging 分支会添加 ``[warn]`` 前缀；
    - 用于优雅跳过/缓存忽略等非致命情况（如 3pt 数据缺失、Nconf<2 跳过
      disconnected 拟合、未知步骤 skip_missing）。
    """
    if logger is None:
        return
    if hasattr(logger, 'warning'):
        logger.warning(msg)
    else:
        logger(f"[warn] {msg}")


def _backend_synchronizer():
    """Capture the configured GPU backend's synchronization callback.

    目的
    ----
    为 ``_timer`` 提供与当前 GPU 后端匹配的设备同步回调，使计时覆盖异步
    CUDA kernel 真正完成时间（否则 perf_counter 只测到入队时间）；也保证
    发生异常前后设备状态一致。

    返回
    ----
    callable or None
        - cupy 后端：``cupy.cuda.Stream.null.synchronize``（默认流同步函数）；
        - torch 后端：若全局 torch 设备字符串以 ``'cuda'`` 开头，返回
          ``lambda: torch.cuda.synchronize(device)``；设备为 None/CPU 时返回
          None（CPU 无需同步）；
        - numpy/其它后端：None。

    异常
    ----
    一般不抛；若后端名被强行设为 cupy 但 ``_cp`` 为 None（HAS_CUPY 假时
    极端情形），访问 ``_cp.cuda`` 会抛 AttributeError（源码无保护）。torch
    分支要求 backend 有 ``get_device``/``torch`` 属性（torch 适配层具备）。

    Notes
    -----
    - 只在被计时函数前后调用；torch CPU 或 numpy 路径无同步开销；
    - torch 同步使用设备字符串参数；若 device 是 torch.device 对象
      ``str(device).startswith('cuda')`` 仍可识别（如 'cuda:0'）。
    """
    backend_name = get_backend_name()
    if backend_name == 'cupy':
        # cupy：同步默认流（null stream）
        return _cp.cuda.Stream.null.synchronize
    if backend_name == 'torch':
        backend = get_backend()
        device = backend.get_device()
        if device is not None and str(device).startswith('cuda'):
            # torch CUDA：同步指定设备（闭包捕获 device）
            return lambda: backend.torch.cuda.synchronize(device)
    return None


def _timer(name, logger, fn, *args, **kw):
    """带计时地执行 fn(*args, **kw)，返回 (结果, 秒数)。

    目的
    ----
    对单个计算阶段（顶点/2pt/OPE/3pt/4pt）做统一计时与日志记录，并在 GPU
    后端前后同步设备，确保计时准确且失败时清理同步状态。

    参数
    ----
    name : str
        计时项显示名（如 ``"  Vertices conf=6250"``、``"  OPE mu=0,nu=1
        conf=6250"``），会写入日志。
    logger : callable or logging.Logger or None
        ``_info`` 兼容日志目标。
    fn : callable
        实际计算的函数。
    *args, **kw
        原样传给 ``fn`` 的位置/关键字参数。

    返回
    -------
    tuple
        ``(res, elapsed_seconds)``：``fn`` 返回值与 ``time.perf_counter()``
        测得的耗时秒数（float）。

    异常
    ----
    - 若 fn 抛异常：先尽量同步设备（同步异常被吞掉以保留 fn 的原始异常/
      KeyboardInterrupt），然后原样重新抛出；
    - 若 fn 成功但前后同步抛异常：异常直接传播（注释说明：结果未可靠完成，
      应视为失败）；
    - logger 异常向上传播。

    步骤与同步语义
    --------------
    1. ``synchronize = _backend_synchronizer()``（numpy/CPU 为 None）；
    2. 若有同步器，先同步一次（清除此前异步工作，避免污染计时）；
    3. ``t0 = perf_counter()``；
    4. 调 ``fn(*args, **kw)``：
       - 异常路径：尝试同步（异常忽略）后 ``raise`` 原始异常；
       - 成功路径：必须同步一次（不吞异常），确保 GPU 工作完成；
    5. 计算 elapsed，``_info(logger, f"{name}: {el:.3f} s")``；
    6. 返回 ``(res, el)``。

    Notes
    -----
    - 同步失败在异常路径被刻意忽略（保留主异常），但在成功路径不忽略（避免
      谎报完成/错误耗时）；
    - 计时包含设备同步等待与 CPU 计算；
    - ``fn`` 的返回值不做任何检查/转换。
    """
    synchronize = _backend_synchronizer()
    if synchronize is not None:
        synchronize()
    t0 = time.perf_counter()
    try:
        res = fn(*args, **kw)
    except BaseException:
        if synchronize is not None:
            try:
                synchronize()
            except BaseException:
                # 保留计算/用户中断作为主异常；后同步仅属清理路径。
                pass
        raise
    else:
        # 计算成功时，同步失败意味着结果尚未可靠完成，必须上抛。
        if synchronize is not None:
            synchronize()
    el = time.perf_counter() - t0
    _info(logger, f"{name}: {el:.3f} s")
    return res, el


def free_gpu_memory():
    """释放 GPU 内存（cupy 内存池 / torch 缓存，按当前后端）。

    目的
    ----
    在组态/步骤之间回收 GPU 缓存，降低峰值显存与 OOM 风险：torch 清理
    CUDA caching allocator 的缓存块（``torch.cuda.empty_cache``），cupy 调用
    默认内存池 ``free_all_blocks()`` 归还所有池化块；numpy/未知后端无操作。

    参数
    ----
    无。

    返回
    ----
    None

    异常
    ----
    不抛出：两分支的导入/调用异常均被宽泛 ``except Exception`` 吞掉
    （best-effort 清理；注释约定清理失败不得覆盖主流程异常）。

    Notes
    -----
    - 只归还缓存池中空闲块，不会释放仍被张量/数组引用的内存；
    - 调用后重新分配会重新申请 CUDA 内存，可能稍慢；
    - 不调用 ``gc.collect()``（由 ``run_pipeline`` finally 另行处理）；
    - HAS_CUPY 为 False 时不尝试 cupy 分支；torch 分支即使后端为 torch 但
      torch 不存在（理论上不可能）也被吞掉。
    """
    if get_backend_name() == 'torch':
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    if get_backend_name() == 'cupy' and HAS_CUPY:
        try:
            _cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


def log_gpu_memory(logger, label: str = ''):
    """按当前后端记录 GPU 显存使用情况（best-effort，不抛异常）。

    目的
    ----
    在关键阶段后打印显存 used/free/total（MB），供长跑监控显存峰值/泄漏与
    OOM 排查；支持 torch.cuda（``mem_get_info``）与 cupy
    （``runtime.memGetInfo()``），非 GPU 后端输出 ``N/A``。

    参数
    ----
    logger : callable, logging.Logger, or None
        ``_info`` 兼容日志目标；None 静默。
    label : str, optional
        追加在 "GPU memory" 后的标签（如 ``" after vertices"``），默认空。

    返回
    ----
    None

    异常
    ----
    不抛出：torch/cupy 探测与格式化异常均被捕获；成功分支的 ``_info``
    logger 自身异常（如回调抛错）可能传播。

    关键步骤与源码行为
    ------------------
    1. 若当前后端是 torch：尝试 import torch；若 ``torch.cuda.is_available()``
       则 ``free, total = torch.cuda.mem_get_info()``，按
       ``used=total-free`` 输出 used/free/total（MB，//2**20）后 ``return``；
       若不可用或抛异常则跳过此段继续向下；
    2. 若当前后端 cupy 且 HAS_CUPY：``total, used =
       _cp.cuda.runtime.memGetInfo()``，随后按 ``used=(total-used)``、
       ``free=used``、``total=total`` 格式化输出 MB（单位换算 //2**20）；
       **注意**：源码沿用历史变量命名/公式；cupy 常见 memGetInfo() 返回
       (free, total)，此处仅用于日志显示，具体数值解释以所用 cupy 版本为准，
       不影响任何计算逻辑；若查询异常被捕获（本分支无 else 日志）；
    3. 仅当第 2 个 `if`（cupy 条件）为假时执行其 ``else``：
       ``_info(logger, "GPU memory{label}: N/A")``。因此：
       - torch 后端且 CUDA 可用：已在步骤1 return，不打印 N/A；
       - torch 后端但 CUDA 不可用/查询失败：第2个 if 为假 → 打印 N/A；
       - cupy 后端且 HAS_CUPY=True：进入第2个 if（查询成功则输出；异常被
         吞掉且因进入 if 不打印 N/A）；
       - numpy/其他后端：打印 N/A。

    Notes
    -----
    - 输出单位为 MB（整除 ``2**20``）；
    - 不改变任何后端/设备状态，不抛异常（除 logger 回调自身）。
    """
    if get_backend_name() == 'torch':
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                _info(logger, f"GPU memory{label}: used={(total - free)/2**20:.0f} MB, "
                              f"free={free/2**20:.0f} MB, total={total/2**20:.0f} MB")
                return
        except Exception:
            pass
    if get_backend_name() == 'cupy' and HAS_CUPY:
        try:
            # 注意：源码变量命名为 total, used = memGetInfo()，随后按
            # used=(total-used)、free=used、total=total 打印；实际语义请
            # 以所用 cupy 版本 memGetInfo 返回顺序为准（此处忠实保留源码行为）。
            total, used = _cp.cuda.runtime.memGetInfo()
            _info(logger, f"GPU memory{label}: used={(total - used)/2**20:.0f} MB, "
                          f"free={used/2**20:.0f} MB, total={total/2**20:.0f} MB")
        except Exception:
            pass
    else:
        _info(logger, f"GPU memory{label}: N/A")


_STRICT_CONTRACT_JSON_ATTR = "pyqcd_cache_contract_json"
_STRICT_CONTRACT_SHA_ATTR = "pyqcd_cache_contract_sha256"
_OPE_PAYLOAD_SHA_ATTR = "pyqcd_ope_payload_sha256"

_OPE_METADATA_SCHEMA = "1"
_OPE_METADATA_SCHEMA_ATTR = "pyqcd_ope_metadata_schema"
_OPE_CHANNEL_SPECS_ATTR = "pyqcd_ope_channel_specs_json"
_OPE_COMBINED_SPEC_ATTR = "pyqcd_ope_combined_spec_json"
_OPE_CHANNEL_FIELDS = frozenset((
    "mode", "mu", "nu", "mu2", "nu2", "z_dir", "second_insert",
    "direction", "sum_kind", "normalization", "output_projection",
    "field_projection"))
_OPE_COMBINED_FIELDS = frozenset((
    "mode", "components", "coefficients", "z_dir", "second_insert",
    "direction", "sum_kind", "normalization", "output_projection",
    "field_projection"))
_OPE_SHARED_FIELDS = (
    "mode", "z_dir", "second_insert", "direction", "sum_kind",
    "normalization", "output_projection", "field_projection")


def _strict_contract_payload(contract):
    """把物理契约 dict 序列化为 canonical JSON 字符串。

    目的
    ----
    生成跨进程/跨版本稳定的唯一 JSON 表示，供 HDF5 attrs 存储与 SHA-256
    摘要；canonical 规则保证同样内容的 dict（键顺序无关）得到相同字节串。

    参数
    ----
    contract : dict
        契约内容（组态、精度、shape、通道、算法版本、gauge source 身份等）。

    返回
    ----
    str
        ``json.dumps(contract, sort_keys=True, separators=(',',':'),
        ensure_ascii=True, allow_nan=False)`` 结果：键排序、无多余空白、
        非 ASCII 转义、拒绝 NaN/Infinity 字面量。

    异常
    ----
    - ``TypeError``：contract 含不可 JSON 序列化对象（如未转换的 numpy
      标量/dtype/路径对象等；需先转内置类型）；
    - ``ValueError``：含 NaN/Inf（allow_nan=False）或循环引用。

    Notes
    -----
    - ``allow_nan=False`` 使非有限浮点（NaN/Inf）无法写入契约（避免 JSON
      非标准表示导致跨解析器不一致）；
    - 该函数的输出还要作为 SHA 原像；修改序列化参数会使所有旧缓存 SHA
      不匹配（破坏兼容），不可随意改动；
    - 不排序 list（保持 list 顺序，如 components/momenta 顺序有意义）。
    """
    return json.dumps(
        contract, sort_keys=True, separators=(',', ':'),
        ensure_ascii=True, allow_nan=False)


def _strict_contract_attrs(contract):
    """把契约编码为写入 HDF5 attrs 的一对字段（canonical JSON + SHA-256）。

    目的
    ----
    为严格缓存产物生成自描述完整性属性：``pyqcd_cache_contract_json`` 存
    canonical JSON，``pyqcd_cache_contract_sha256`` 存其 UTF-8 字节的 SHA-256
    hex；读取端重算哈希并与请求契约比对，防止数据错配/篡改/半写文件。

    参数
    ----
    contract : dict
        契约 dict（需可被 ``_strict_contract_payload`` 序列化）。

    返回
    -------
    dict[str, str]
        两个键：
        - ``pyqcd_cache_contract_json``：canonical JSON 字符串；
        - ``pyqcd_cache_contract_sha256``：SHA-256 十六进制摘要。

    异常
    ----
    同 ``_strict_contract_payload``（TypeError/ValueError）。

    Notes
    -----
    - 返回 dict 供 ``save_array(..., attrs=...)`` 或 ``_publish_ope_artifacts``
      写入 h5py attrs；
    - 读取端使用 ``_load_strict_cache_spec`` / ``_load_strict_cache_mapping``
      校验，两侧必须使用同一序列化规则。
    """
    payload = _strict_contract_payload(contract)
    return {
        _STRICT_CONTRACT_JSON_ATTR: payload,
        _STRICT_CONTRACT_SHA_ATTR: hashlib.sha256(
            payload.encode('utf-8')).hexdigest(),
    }


def _ope_payload_sha256(array):
    """Hash an OPE payload using its canonical C-order byte representation."""
    if hasattr(array, 'detach'):
        array = array.detach().cpu().numpy()
    elif hasattr(array, 'get') and callable(array.get):
        array = array.get()
    array = np.ascontiguousarray(np.asarray(array))
    return hashlib.sha256(array.tobytes(order='C')).hexdigest()


def _ope_payload_attrs(array):
    """Return the OPE-only payload integrity attribute."""
    return {_OPE_PAYLOAD_SHA_ATTR: _ope_payload_sha256(array)}


def _strict_attr_text(value):
    """把 h5py 属性值安全解码为 str（非字符串返回 None）。

    目的
    ----
    h5py 读出的字符串 attrs 可能是 bytes、np.bytes_、str 或 np.str_（依
    h5py 版本/编码方式而定）；本函数统一解码为 Python str，供契约 JSON/
    SHA 校验；其它类型（数字、None、数组）返回 None 表示“不是文本属性”。

    参数
    ----
    value : object
        h5py attrs 取出的原始值。

    返回
    ----
    str or None
        bytes/np.bytes_ → UTF-8 解码 str；str/np.str_ → str；其他 → None。

    异常
    ----
    ``UnicodeDecodeError``：bytes 不是合法 UTF-8 时本函数不捕获、直接向上
    抛；``_load_strict_cache_spec`` 的 except 集合不含该异常，损坏属性可能
    直接抛出 UnicodeDecodeError；``_read_ope_metadata`` 与
    ``_read_ope_source_identity_status`` 则捕获 UnicodeError 并返回状态。

    Notes
    -----
    - ``bytes(value)`` 对 np.bytes_ 安全取字节串；
    - 注意末尾判断 ``return value if isinstance(value, str) else None`` 在
      前面已处理 str/np.str_ 后其实是冗余兜底；
    - 不 strip 空白（canonical JSON 不应有额外空白，stripping 会掩盖不匹配）。
    """
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode('utf-8')
    if isinstance(value, (str, np.str_)):
        return str(value)
    return value if isinstance(value, str) else None


def _ope_metadata_attrs(channel_metadata, combined_spec):
    """Encode OPE channel identity as canonical JSON HDF5 attributes."""
    return {
        _OPE_METADATA_SCHEMA_ATTR: _OPE_METADATA_SCHEMA,
        _OPE_CHANNEL_SPECS_ATTR: _strict_contract_payload(channel_metadata),
        _OPE_COMBINED_SPEC_ATTR: _strict_contract_payload(combined_spec),
    }


def _validate_ope_metadata_payloads(channel_text, combined_text):
    """Validate and decode the complete OPE metadata contract.

    Validation is deliberately independent of filenames, array shapes, and
    the current pipeline defaults.  A valid payload must describe one
    internally consistent insertion family; in particular a combined
    contract cannot mix F and Ftilde channel metadata.
    """
    if not isinstance(channel_text, str) or not isinstance(combined_text, str):
        raise ValueError("OPE metadata JSON attrs 必须是 UTF-8 字符串")
    try:
        channel_payload = json.loads(channel_text)
        combined_payload = json.loads(combined_text)
    except (TypeError, ValueError) as exc:
        raise ValueError("OPE metadata JSON 不可解析") from exc

    if channel_text != _strict_contract_payload(channel_payload):
        raise ValueError("channel_specs JSON 不是 canonical JSON")
    if combined_text != _strict_contract_payload(combined_payload):
        raise ValueError("combined_spec JSON 不是 canonical JSON")
    if (not isinstance(channel_payload, list) or not channel_payload
            or any(not isinstance(item, dict) for item in channel_payload)):
        raise ValueError("channel_specs 必须是非空对象列表")
    if (not isinstance(combined_payload, dict)
            or set(combined_payload) != _OPE_COMBINED_FIELDS):
        raise ValueError("combined_spec 字段集合不完整或含未知字段")

    specs = []
    for item in channel_payload:
        if set(item) != _OPE_CHANNEL_FIELDS:
            raise ValueError("channel spec 字段集合不完整或含未知字段")
        try:
            spec = OPEChannelSpec(**item)
        except (TypeError, ValueError) as exc:
            raise ValueError("channel spec 未通过 OPEChannelSpec 校验") from exc
        if spec.to_dict() != item:
            raise ValueError("channel spec 规范化后与 JSON 不一致")
        specs.append(spec)

    components = combined_payload["components"]
    coefficients = combined_payload["coefficients"]
    if (not isinstance(components, list)
            or len(components) != len(specs)
            or not isinstance(coefficients, list)
            or len(coefficients) != len(specs)):
        raise ValueError("combined_spec components/coefficients 长度不一致")

    component_pairs = []
    for component in components:
        if (not isinstance(component, list) or len(component) != 2
                or any(isinstance(value, (bool, np.bool_))
                       or not isinstance(value, (int, np.integer))
                       for value in component)):
            raise ValueError("combined_spec components 必须是二元整数列表")
        component_pairs.append(tuple(int(value) for value in component))
    spec_pairs = [(spec.mu, spec.nu) for spec in specs]
    if (len(set(component_pairs)) != len(component_pairs)
            or len(set(spec_pairs)) != len(spec_pairs)
            or set(component_pairs) != set(spec_pairs)):
        raise ValueError("combined_spec components 与 channel_specs 不一致")

    for coefficient in coefficients:
        if (isinstance(coefficient, (bool, np.bool_))
                or not isinstance(coefficient, (int, float, np.integer,
                                                np.floating))
                or not np.isfinite(coefficient)):
            raise ValueError("combined_spec coefficients 必须是有限实数")

    first = specs[0]
    try:
        # Reuse the public channel validator for all combined shared fields,
        # including strict bool rejection and mode/insertion consistency.
        OPEChannelSpec(
            mode=combined_payload["mode"], mu=first.mu, nu=first.nu,
            mu2=first.mu2, nu2=first.nu2,
            z_dir=combined_payload["z_dir"],
            second_insert=combined_payload["second_insert"],
            direction=combined_payload["direction"],
            sum_kind=combined_payload["sum_kind"],
            normalization=combined_payload["normalization"],
            output_projection=combined_payload["output_projection"],
            field_projection=combined_payload["field_projection"])
    except (TypeError, ValueError) as exc:
        raise ValueError("combined_spec 共享字段未通过 OPEChannelSpec 校验") \
            from exc
    for spec in specs:
        for field in _OPE_SHARED_FIELDS:
            if getattr(spec, field) != combined_payload[field]:
                raise ValueError(
                    f"combined_spec 与 channel_specs 的 {field} 不一致")

    return [spec.to_dict() for spec in specs], combined_payload


def _strict_array(value, name, spec):
    """验证 strict cache 的完整数组边界，不执行隐式 dtype 转换。

    目的
    ----
    在写出/返回严格缓存产物前，确保数组（可来自 torch/cupy/numpy）的形状、
    dtype 与有限性完全符合 spec 契约；不做任何隐式 cast/reshape，契约不符
    立即抛 ValueError，避免写入污染缓存。

    参数
    ----
    value : array-like
        待校验数组/张量：
        - 有 ``detach``（torch.Tensor）：``detach().cpu().numpy()``；
        - 有可调用 ``get``（cupy.ndarray 等）：``.get()``；
        - 否则直接 ``np.asarray``。
    name : str
        错误消息中的数组标识（如 ``'VdV'``、``'combined OPE'``）。
    spec : dict
        缓存规格，至少含：
        - ``'shape'``：期望形状（tuple/list of int）；
        - ``'dtype'``：期望 dtype（numpy dtype-like，如 ``np.complex64``）。

    返回
    -------
    numpy.ndarray
        经转换后的 CPU numpy 数组（已校验 shape/dtype/有限性）。

    异常
    ----
    - ``ValueError``：shape 不匹配、dtype 不等于期望（无隐式转换，如
      complex128 vs complex64 即失败）、不能执行有限性检查（对象/字符串
      dtype 等）、或含 NaN/Inf；
    - ``TypeError``/``AttributeError``：value 转换失败等；某些转换异常的
      类型可能直接冒泡（如 dtype 不可比较）。

    关键步骤与源码细节
    ------------------
    1. 把 torch/cupy 数组转 numpy（优先 detach 分支，其次 get 分支）；
    2. ``np.asarray(value)``；
    3. 取出 ``expected_shape = tuple(spec['shape'])`` 与
       ``expected_dtype = np.dtype(spec['dtype'])``；
    4. shape 不等于 expected → ValueError（含 expected/got）；
    5. dtype != expected_dtype → ValueError（**不**允许隐式转换，如 int 到
       float、complex128 到 complex64 均失败）；
    6. 调 ``_array_all_finite(array)``，TypeError/ValueError 包装成带上下文
       的 ValueError；返回 False → ValueError 含 NaN/Inf 提示；
    7. 返回 array。

    Notes
    -----
    - 输入若已是 numpy 且类型正确，返回同一数组（不复制）；
    - 对 object/结构化 dtype，np.isfinite 可能抛 TypeError 被包装；
    - 校验按 shape → dtype → finite 顺序，首个失败即抛；
    - 被 ``compute_vertices_for_config`` 写出前、``compute_2pt_for_config_multi``
      等使用，保证 strict cache 契约一致。
    """
    # 先把后端张量转成 CPU numpy；顺序：torch detach 优先，其次 cupy get。
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    elif hasattr(value, 'get') and callable(value.get):
        value = value.get()
    array = np.asarray(value)
    expected_shape = tuple(spec['shape'])
    expected_dtype = np.dtype(spec['dtype'])
    if array.shape != expected_shape:
        raise ValueError(
            f"{name} shape 契约不匹配: expected {expected_shape}, "
            f"got {array.shape}")
    if array.dtype != expected_dtype:
        raise ValueError(
            f"{name} dtype 契约不匹配: expected {expected_dtype}, "
            f"got {array.dtype}")
    try:
        finite = _array_all_finite(array)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 不能执行有限性检查: {exc}") from exc
    if not finite:
        raise ValueError(f"{name} 必须全部有限，不能含 NaN 或 Inf")
    return array


def _array_all_finite(array):
    """等价于 ``isfinite(...).all()``，但限制大型张量临时布尔内存。

    目的
    ----
    对大数组（如 OPE/顶点）分首轴块执行有限性检查，避免一次性生成与整个
    数组同形的布尔临时数组，降低峰值内存；语义等价于
    ``np.isfinite(array).all()``。

    参数
    ----
    array : array-like
        任意 numpy 可转换数组（通常数值/复数）；0 维标量也可以。

    返回
    ----
    bool
        True 表示所有元素有限（非 NaN/Inf）；False 表示至少一个非有限。

    异常
    ----
    - 0 维分支：``np.isfinite`` 对标量/不支持的 object dtype 可能抛
      TypeError；
    - 非 0 维分块：``np.isfinite(array[index]).all()`` 对 object/不支持
      dtype 抛 TypeError；由调用方捕获/包装（如 ``_strict_array``、
      ``_load_exact_cache_array``、``_load_strict_cache_spec``）。

    算法
    ----
    1. ``array = np.asarray(array)``；
    2. 若 ndim==0：返回 ``bool(np.isfinite(array))``；
    3. 否则 for index in range(array.shape[0])：若
       ``not np.isfinite(array[index]).all()`` 提前返回 False；
    4. 全部通过返回 True。

    Notes
    -----
    - 逐首轴分块仍会为每块申请 shape[1:] 的布尔数组，峰值显著低于全数组；
    - 对空数组（shape[0]==0）循环不执行，返回 True（vacuous truth，与
      numpy all 语义一致）；
    - 对结构化/字符串/object dtype 会抛 TypeError/ValueError（不做类型
      兼容降级）；调用方决定如何处理；
    - 若 array 是 torch 张量，``np.asarray(torch_cpu_tensor)`` 可用，
      CUDA 张量可能失败——调用方通常先经 ``detach().cpu().numpy()``。
    """
    array = np.asarray(array)
    if array.ndim == 0:
        return bool(np.isfinite(array))
    # 按第 0 轴逐片检查，限制临时布尔掩码内存
    for index in range(array.shape[0]):
        if not np.isfinite(array[index]).all():
            return False
    return True


def _load_strict_cache_spec(spec, payload_sha_attr=None):
    """只读加载单个 canonical HDF5；可在同一次读取中校验 payload。"""
    path = os.fspath(spec['path'])
    if not os.path.isfile(path):
        return None, 'canonical 文件不存在'
    expected_attrs = _strict_contract_attrs(spec['contract'])
    try:
        with h5py.File(path, 'r') as handle:
            payload = _strict_attr_text(
                handle.attrs.get(_STRICT_CONTRACT_JSON_ATTR))
            digest = _strict_attr_text(
                handle.attrs.get(_STRICT_CONTRACT_SHA_ATTR))
            if payload is None or digest is None:
                return None, '缺少完整物理契约元数据'
            actual_digest = hashlib.sha256(
                payload.encode('utf-8')).hexdigest()
            if digest != actual_digest:
                return None, 'HDF5 契约 SHA-256 与 JSON 不一致'
            if (payload != expected_attrs[_STRICT_CONTRACT_JSON_ATTR]
                    or digest != expected_attrs[_STRICT_CONTRACT_SHA_ATTR]):
                return None, 'HDF5 物理契约与请求不一致'
            if set(handle.keys()) != {'data'}:
                return None, 'HDF5 顶层数据集必须只有 data'
            dataset = handle['data']
            if not isinstance(dataset, h5py.Dataset):
                return None, 'HDF5 data 不是数据集'
            if tuple(dataset.shape) != tuple(spec['shape']):
                return None, 'data 完整 shape 不匹配'
            if dataset.dtype != np.dtype(spec['dtype']):
                return None, 'data dtype 不匹配'
            array = dataset[...]
            try:
                finite = _array_all_finite(array)
            except (TypeError, ValueError) as exc:
                return None, f'data 不能执行有限性检查: {exc}'
            if not finite:
                return None, 'data 含 NaN 或 Inf'
            if payload_sha_attr is not None:
                payload_digest = _strict_attr_text(
                    handle.attrs.get(payload_sha_attr))
                if payload_digest is None:
                    return None, f'缺少 payload SHA-256 属性 {payload_sha_attr}'
                actual_payload_digest = _ope_payload_sha256(array)
                if payload_digest != actual_payload_digest:
                    return None, 'data payload SHA-256 不匹配'
            return array, None
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return None, f'HDF5 不可读: {exc}'


def _load_strict_cache_mapping(specs, logger, payload_sha_attr=None):
    """仅当一组 canonical artifact 全部匹配时返回。"""
    loaded = {}
    for name, spec in specs.items():
        array, reason = _load_strict_cache_spec(
            spec, payload_sha_attr=payload_sha_attr)
        if array is None:
            _info(logger, f"  ignored incompatible strict cache: "
                          f"{spec['path']} ({reason})")
            return None
        loaded[name] = array
    return loaded


def save_array(filepath, arr, logger=None, attrs=None):
    """保存数组（GPU → CPU 转换后 .h5；h5py 为唯一读写工具）。

    兼容旧调用：传入 .npy 路径时自动改存 .h5；旧 .npy 产物的
    读取由 ``_load_any`` 回退支持。

    目的
    ----
    管线步骤的统一原子写盘入口：把（可能是 numpy/cupy/torch 的）数组写到
    HDF5 的 dataset ``'data'``，可选附加 h5py attrs（如 strict 契约与 payload
    SHA-256 属性），并通过“同目录临时文件 + os.replace”原子发布，避免中断
    留下半写文件。

    参数
    ----
    filepath : str or os.PathLike
        目标路径：
        - 以 ``.npy``/``.npz`` 结尾 → 自动改为去掉该扩展 + ``'.h5'``；
        - 不以 ``.h5`` 结尾 → 追加 ``'.h5'``；
        - 父目录不存在会自动 ``makedirs(exist_ok=True)``。
    arr : array-like
        要保存的数组/张量：numpy/cupy/torch 均可；经 ``save_tensor_h5``
        内部 ``_to_numpy`` 转 CPU numpy 并写入 dataset ``'data'``。
    logger : callable, logging.Logger, or None, optional
        成功后通过 ``_info`` 输出文件名/形状/dtype/大小摘要。
    attrs : dict or None, optional
        额外 h5py 属性（键强制 ``str(key)``，值直接赋给 h5py attrs，应
        为 str/bytes/数字/数组等 h5py 支持类型）；写入前校验顶层只有
        ``data`` 且它是 h5py.Dataset；失败会删除临时文件并使原目标不变。

    返回
    ----
    None

    异常
    ----
    - ``OSError``：目录创建/临时文件创建/写入/替换失败；``os.replace``
      同文件系统原子性依赖临时文件位于目标同目录（源码已保证）；
    - ``ValueError``：attrs 校验失败（顶层 keys 非 {'data'}，或 data 非
      Dataset）；
    - ``TypeError``/``ValueError``：attrs 值 h5py 不可写、数组 dtype 不支持
      等由 h5py 抛出；
    - ``RuntimeError`` 等由 ``save_tensor_h5``/_to_numpy 设备转换抛出。

    关键步骤
    --------
    1. 规范化路径（.npy/.npz→.h5，无扩展名补 .h5），确保目录存在；
    2. 用 ``tempfile.NamedTemporaryFile(dir=directory, prefix=f'.{basename}.',
       suffix='.tmp.h5', delete=False)`` 建同目录临时名并关闭句柄（保留路径）；
    3. ``save_tensor_h5(arr, temporary_path)`` 写临时 h5；
    4. 若 attrs 非 None：以 ``'r+'`` 打开临时 h5，校验顶层仅 data 且为
       Dataset，写入所有 attrs 并 flush；
    5. ``os.replace(temporary_path, filepath)`` 原子替换最终文件；
    6. ``finally`` 中尝试 ``os.unlink(temporary_path)``，失败（已 replace 后
       不存在或清理权限）静默忽略，不覆盖主异常；
    7. 计算 arr_np（cupy .get() 或 np.asarray）取 dtype，日志输出文件大小 KB。

    Notes
    -----
    - 临时文件与目标同目录保证 os.replace 原子（跨文件系统 replace 会失败）；
    - 覆盖已有目标文件是预期行为（替换），但若写临时/attrs 阶段失败不会
      破坏旧目标；
    - 不写契约 JSON 本身；调用方需通过 ``attrs=`` 传 ``_strict_contract_attrs``
      等；
    - 写盘成功后的日志摘要用 ``arr_np = arr.get() if hasattr(arr,'get') else
      np.asarray(arr)`` 取 dtype；本库 torch 适配层为 Tensor 提供 get()，
      通常可安全转换；若传入无 get 的 CUDA 张量，np.asarray 失败会抛错；
    - 删除临时文件 ``except OSError`` 只捕获 OSError；其它异常（罕见）传播。
    """
    filepath = os.fspath(filepath)
    if filepath.endswith(('.npy', '.npz')):
        # 旧扩展名产物按新规范落为同名 .h5
        filepath = filepath.rsplit('.', 1)[0] + '.h5'
    elif not filepath.endswith('.h5'):
        filepath += '.h5'
    directory = os.path.dirname(filepath) or '.'
    os.makedirs(directory, exist_ok=True)
    # 在目标同目录创建临时文件，保证 os.replace 原子（并避免跨 FS）
    with tempfile.NamedTemporaryFile(
            dir=directory, prefix=f'.{os.path.basename(filepath)}.',
            suffix='.tmp.h5', delete=False) as temporary:
        temporary_path = temporary.name
    try:
        save_tensor_h5(arr, temporary_path)
        if attrs is not None:
            # attrs 只允许写在仅含 data 的规范 h5 上（strict cache 约定）
            with h5py.File(temporary_path, 'r+') as handle:
                if set(handle.keys()) != {'data'}:
                    raise ValueError(
                        "strict HDF5 顶层数据集必须只有 data")
                if not isinstance(handle['data'], h5py.Dataset):
                    raise ValueError("strict HDF5 data 必须是 Dataset")
                for key, value in dict(attrs).items():
                    handle.attrs[str(key)] = value
                handle.flush()
        # 原子发布：写完整后才替换最终目标
        os.replace(temporary_path, filepath)
    finally:
        try:
            # replace 成功后临时路径已不存在；清理失败不得覆盖主异常
            os.unlink(temporary_path)
        except OSError:
            # 临时文件清理是 best-effort，不能覆盖写入或发布异常。
            pass
    arr_np = arr.get() if hasattr(arr, 'get') else np.asarray(arr)
    _info(logger, f"Saved {os.path.basename(filepath)} "
                  f"shape={np.shape(arr)} dtype={getattr(arr_np, 'dtype', '?')} "
                  f"({os.path.getsize(filepath)/1024:.1f} KB)")


def _array_stem(path):
    """去掉受支持的数组后缀，统一生产者与兼容读取器的路径语义。"""
    path = os.fspath(path)
    for ext in ('.h5', '.npy', '.npz'):
        if path.endswith(ext):
            return path[:-len(ext)]
    return path


def _existing_array_path(path_without_ext):
    """Return the preferred existing array path for a stem, if any."""
    stem = _array_stem(path_without_ext)
    for ext in ('.h5', '.npy', '.npz'):
        path = stem + ext
        if os.path.exists(path):
            return path
    return None


def _array_exists(path):
    """规范 HDF5 或旧 NumPy 产物是否存在。"""
    stem = _array_stem(path)
    return any(os.path.exists(stem + ext) for ext in ('.h5', '.npy', '.npz'))


def _read_ope_metadata(path_without_ext):
    """Read OPE identity only from a complete, validated HDF5 attr set.

    Legacy NumPy/NPZ files and HDF5 files without all three OPE attrs remain
    readable as arrays, but they are never assigned the current default
    channel semantics.
    """
    h5_path = _array_stem(path_without_ext) + '.h5'
    if not os.path.isfile(h5_path):
        return 'missing', None
    try:
        with h5py.File(h5_path, 'r') as handle:
            present = tuple(
                key in handle.attrs for key in (
                    _OPE_METADATA_SCHEMA_ATTR,
                    _OPE_CHANNEL_SPECS_ATTR,
                    _OPE_COMBINED_SPEC_ATTR))
            schema = _strict_attr_text(
                handle.attrs.get(_OPE_METADATA_SCHEMA_ATTR))
            channel_text = _strict_attr_text(
                handle.attrs.get(_OPE_CHANNEL_SPECS_ATTR))
            combined_text = _strict_attr_text(
                handle.attrs.get(_OPE_COMBINED_SPEC_ATTR))
    except (OSError, RuntimeError, TypeError, UnicodeError, ValueError):
        return 'invalid', None

    if not any(present):
        return 'missing', None
    if (not all(present) or schema != _OPE_METADATA_SCHEMA
            or channel_text is None or combined_text is None):
        return 'invalid', None
    try:
        metadata = _validate_ope_metadata_payloads(
            channel_text, combined_text)
    except (TypeError, ValueError, UnicodeError):
        return 'invalid', None
    return 'validated', metadata


def _read_ope_source_identity_status(path_without_ext, conf_id):
    """Classify current-source freshness for a canonical combined OPE.

    This is a provenance snapshot for ``load_ope`` rather than a cache-hit
    decision.  Legacy artifacts have no strict contract and therefore report
    ``missing``; a source recorded without positive stat evidence reports
    ``unverified``.  Callers must not interpret the result as a lock or a
    byte-level immutability guarantee.
    """
    h5_path = _array_stem(path_without_ext) + '.h5'
    if not os.path.isfile(h5_path):
        return 'missing'
    try:
        with h5py.File(h5_path, 'r') as handle:
            present = tuple(
                key in handle.attrs for key in (
                    _STRICT_CONTRACT_JSON_ATTR,
                    _STRICT_CONTRACT_SHA_ATTR))
            payload = _strict_attr_text(
                handle.attrs.get(_STRICT_CONTRACT_JSON_ATTR))
            digest = _strict_attr_text(
                handle.attrs.get(_STRICT_CONTRACT_SHA_ATTR))
    except (OSError, RuntimeError, TypeError, UnicodeError, ValueError):
        return 'invalid'

    if not any(present):
        return 'missing'
    if not all(present) or payload is None or digest is None:
        return 'invalid'
    if hashlib.sha256(payload.encode('utf-8')).hexdigest() != digest:
        return 'invalid'
    try:
        contract = json.loads(payload)
        canonical = _strict_contract_payload(contract)
    except (TypeError, ValueError, UnicodeError):
        return 'invalid'
    if (not isinstance(contract, dict) or payload != canonical
            or contract.get('artifact') != 'ope_combined'
            or contract.get('conf_id') != int(conf_id)):
        return 'invalid'

    source = contract.get('gauge_source')
    if (not isinstance(source, dict)
            or not isinstance(source.get('path'), str)
            or not isinstance(source.get('stat_available'), bool)):
        return 'invalid'
    if not source['stat_available']:
        return 'unverified'
    try:
        current_path = _canonical_gauge_input(get_gauge_path(int(conf_id)))
        current = _gauge_source_identity(current_path)
    except (KeyError, OSError, TypeError, ValueError):
        return 'unavailable'
    if not current.get('stat_available', False):
        return 'unavailable'
    return 'validated' if current == source else 'stale'


def _load_any(path_without_ext, dataset='data'):
    """读取数组：优先 .h5（新格式），回退 .npy/.npz（旧产物兼容）。

    目的
    ----
    为分析阶段/旧缓存提供“不感知存储格式”的加载入口：新管线产物是 HDF5，
    历史产物可能是 .npy 或 .npz；按固定优先级 h5 → npy → npz 探测同一基路径
    并返回对应数组。

    参数
    ----
    path_without_ext : str or os.PathLike
        基路径（可带 .h5/.npy/.npz，内部 ``_array_stem`` 会先剥离）。
    dataset : str, optional
        HDF5 dataset 名称（默认 ``'data'``）；对 .npy 无效；对 .npz 固定按
        历史约定读取键 ``'ops'``（注意：不使用此参数）。

    返回
    ----
    ndarray
        - h5 分支：``load_tensor_h5(h5p, dataset=dataset)``（默认 numpy 数组）；
        - npy 分支：``np.load(p)``；
        - npz 分支：``np.load(p)['ops']``（固定键；键不存在会 KeyError）。

    异常
    ----
    - ``FileNotFoundError``：三种扩展名文件均不存在（消息含基路径）；
    - ``KeyError``：npz 文件存在但缺少 ``'ops'`` 键；
    - ``OSError``/h5py 错误：文件损坏/不可读；
    - ``ImportError``：h5py 缺失（但模块顶层已 import h5py，通常更早失败）。

    关键步骤
    --------
    1. ``_array_stem`` 去扩展名；
    2. 若 ``.h5`` 存在 → 直接 load_tensor_h5 返回（不继续探测）；
    3. 依次检查 ``.npy``（np.load）、``.npz``（取 ``['ops']``）；
    4. 全不存在抛 FileNotFoundError。

    Notes
    -----
    - 优先级保证存在同名 .h5 与 .npy 时读 .h5（新格式优先）；
    - npz 历史键固定 ``'ops'``（与 test0 旧 ops 产物对应），不是通用 npz；
    - 不做 shape/dtype/有限性校验，纯加载；需要严格校验用
      ``_load_exact_cache_array``；
    - h5 文件存在但 dataset 缺失会由 h5py 抛 KeyError。
    """
    path_without_ext = _array_stem(path_without_ext)
    h5p = path_without_ext + '.h5'
    if os.path.exists(h5p):
        return load_tensor_h5(h5p, dataset=dataset)
    for ext, ds in (('.npy', None), ('.npz', 'ops')):
        p = path_without_ext + ext
        if os.path.exists(p):
            if ext == '.npy':
                return np.load(p)
            return np.load(p)[ds]
    raise FileNotFoundError(f"no data file for {path_without_ext}")


def _load_exact_cache_array(path_without_ext, expected_shape,
                            expected_dtype):
    """读取 resume artifact，并严格核验 schema/shape/dtype/finite。

    目的
    ----
    断点续跑/缓存命中判定的严格读取器：只有 HDF5（仅允许 dataset ``data``）
    或旧 .npy 文件，且 shape、dtype、有限性全部与期望完全一致时才返回数组；
    否则返回 None 与原因，让调用方安全回退重算。

    参数
    ----
    path_without_ext : str or os.PathLike
        基路径（可带扩展名，内部会用 ``_array_stem`` 剥离）。
    expected_shape : tuple[int,...]
        期望的完整 shape（必须精确相等，不做广播/reshape）。
    expected_dtype : numpy dtype-like
        期望 dtype（如 ``np.complex64``/``np.float64``）；必须精确相等，
        不做隐式转换。

    返回
    -------
    tuple[ndarray or None, str or None]
        - 成功：``(array, None)``，array 为 numpy 数组（HDF5 读取或 np.load）；
        - 失败：``(None, reason)``，reason 说明失败阶段（文件不存在/HDF5
          结构错误/shape/dtype/有限性）。

    异常
    ----
    不向外抛读取异常（捕获 ``KeyError, OSError, RuntimeError, TypeError,
    ValueError`` 返回原因）；但 ``np.asarray`` 与 ``np.dtype(expected_dtype)``
    位于 try 块之外，若 expected_dtype 非法或输入对象不可转数组，相关
    TypeError/ValueError 会直接向上抛。

    关键步骤
    --------
    1. stem = _array_stem(path_without_ext)；
    2. 若 ``stem+'.h5'`` 存在：
       a. 以只读打开 h5，检查顶层 keys 恰为 ``{'data'}``，否则 reason；
       b. handle['data'] 必须是 ``h5py.Dataset``，否则 reason；
       c. 检查 shape & dtype 与期望相等；
       d. ``dataset[...]`` 读入内存；
    3. elif ``stem+'.npy'`` 存在：``np.load(npy, allow_pickle=False)``；
    4. else：返回 ``(None, 'artifact 不存在')``；
    5. 读取异常 → ``(None, f'artifact 不可读: {exc}')``；
    6. 转 np.asarray 后再校验 shape/dtype（覆盖旧 npy 分支）；
    7. 用 ``_array_all_finite`` 检查有限性，异常包装成原因；
       非有限 → ``(None, 'array 含 NaN 或 Inf')``；
    8. 返回 ``(array, None)``。

    Notes
    -----
    - 若同时存在 .h5 与 .npy，优先检查 .h5；.h5 不匹配时**不会**回退 .npy
      （源码分支直接走 h5 并在失败时返回 reason）；
    - npz 不在本函数支持范围（resume artifact 旧格式为 npy）；
    - ``allow_pickle=False`` 对含 object 的旧 npy 文件加载失败被捕获；
    - 无 attrs/contract 检查（这是旧 resume 兼容路径；严格 contract 检查
      在 ``_load_strict_cache_spec``/``_tmd9._load_contract_h5``）；
    - 返回的 h5 array 已复制到内存，不持有文件句柄。
    """
    stem = _array_stem(path_without_ext)
    h5_path = stem + '.h5'
    npy_path = stem + '.npy'
    try:
        if os.path.exists(h5_path):
            with h5py.File(h5_path, 'r') as handle:
                if set(handle.keys()) != {'data'}:
                    return None, 'HDF5 顶层数据集必须只有 data'
                dataset = handle['data']
                if not isinstance(dataset, h5py.Dataset):
                    return None, 'HDF5 data 不是 Dataset'
                if tuple(dataset.shape) != tuple(expected_shape):
                    return None, 'data shape 不匹配'
                if dataset.dtype != np.dtype(expected_dtype):
                    return None, 'data dtype 不匹配'
                array = dataset[...]
        elif os.path.exists(npy_path):
            array = np.load(npy_path, allow_pickle=False)
        else:
            return None, 'artifact 不存在'
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return None, f'artifact 不可读: {exc}'

    array = np.asarray(array)
    if array.shape != tuple(expected_shape):
        return None, 'array shape 不匹配'
    if array.dtype != np.dtype(expected_dtype):
        return None, 'array dtype 不匹配'
    try:
        finite = _array_all_finite(array)
    except (TypeError, ValueError) as exc:
        return None, f'array 不能执行有限性检查: {exc}'
    if not finite:
        return None, 'array 含 NaN 或 Inf'
    return array, None


def conf_data_dir(run_dir, conf_id):
    """创建并返回某组态的数据输出目录 ``<run_dir>/data/conf<conf_id>``。

    目的
    ----
    统一管线步骤的组态存储位置；所有 VdV/VVV、2pt/3pt/4pt、OPE 等 h5 文件
    均写入该目录。与 ``_step_tmd9._strict_conf_path`` 不同，本函数有创建
    目录副作用。

    参数
    ----
    run_dir : str or os.PathLike
        本轮运行根目录。
    conf_id : int or str
        组态编号。

    返回
    ----
    str
        目录路径字符串（已存在或已创建）。

    异常
    ----
    ``OSError``：目录创建失败（权限/磁盘/路径冲突等）。

    Notes
    -----
    - ``os.makedirs(..., exist_ok=True)`` 幂等；
    - 不写任何文件；调用方可在此目录创建 h5/npy 产物；
    - ``_tmd9.compute_*`` 也导入本函数作为缓存路径基础目录。
    """
    d = os.path.join(run_dir, 'data', f'conf{conf_id}')
    os.makedirs(d, exist_ok=True)
    return d


def dump_config_snapshot(config: dict, filepath: str, logger=None):
    """把本轮运行配置字典写入 JSON 快照文件（run_config.json）。

    目的
    ----
    在 ``run_pipeline`` 启动时记录全部运行参数（精度、组态、通道、后端、
    preflight 状态等），供复现审计与后续步骤读取；使用 ``default=str`` 以
    容忍路径/枚举/非 JSON 对象。

    参数
    ----
    config : dict
        配置字典（含 conf_ids/precision/backend/preflight 等）。
    filepath : str
        输出 JSON 路径（通常 ``<run_dir>/run_config.json``）；父目录自动创建。
    logger : callable, logging.Logger, or None, optional
        ``_info`` 兼容日志目标；记录写入路径。

    返回
    ----
    None

    异常
    ----
    - ``OSError``：父目录创建失败（注意 ``os.path.dirname(filepath)`` 为空时
      ``makedirs('')`` 抛 FileNotFoundError）或文件写入失败；
    - ``TypeError``：对象既非 JSON 可序列化且 ``str()`` 转换也失败；
      含循环引用等 json 错误。

    Notes
    -----
    - 写文件用 ``json.dump(..., indent=2, default=str)``，非 ASCII 是否转义
      由默认 ensure_ascii=True 控制；
    - 直接覆盖同名快照（非原子 temp+replace）；
    - ``filepath`` 建议提供绝对路径/带目录；传入裸文件名会因空 dirname 抛错。
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2, default=str)
    _info(logger, f"Config snapshot -> {filepath}")


# ═══════════════════════════════════════════════════════════════════
# Step 1 — 顶点函数 VdV / VVV（照抄 compute_vertex.py）
# ═══════════════════════════════════════════════════════════════════

def _compute_vvv_single_t_gpu(ev_t_gpu, ph_gpu, Nx, Nev1):
    """单时间片 VVV —— x-slice 分解（比单 einsum 快 ~20×）。

    目的
    ----
    计算单个时间片的 VVV 三夸克顶点张量
    ``V_{abc}(p) = Σ_x e^{-ip·x} ε_{def} v^d_a(x) v^e_b(x) v^f_c(x)``。
    利用 x 方向切片的稀疏/局部性把三维空间求和拆成 Nx 个 x 切片，每片先做
    三个二维“abx”中间张量再对 c 缩并，相比一次性大 einsum 显著降低中间
    张量体积（基准约快 20×）。

    参数
    ----
    ev_t_gpu : array (Nev, Nx³, 3)
        该时间片本征矢（当前后端张量），最后一轴为 color 0/1/2；函数只用前
        ``Nev1`` 个模（切片 ``[:Nev1]``）。
    ph_gpu : array (Nx³,)
        该动量对应的三维空间相位因子 ``e^{-ip·x}``（已拉到后端，顺序与
        ``ev_t_gpu`` 第 1 轴 site 展平一致：site = x*Nx² + y*Nx + z 类似布局
        由 phase_exp_3pt 决定；本函数只按连续切片读）。
    Nx : int
        空间每维长度（切 x 方向为 Nx 片，每片长度 L=Nx²）。
    Nev1 : int
        输出与参与计算的截断本征模数（应 ≤ ev_t_gpu.shape[0]）。

    返回
    ----
    backend tensor (Nev1, Nev1, Nev1)
        dtype 与 ev_t_gpu 相同（通常 complex64/complex128）；当前后端上的
        VVV 单时间片/单动量张量。

    异常
    ----
    - ``IndexError``/``ValueError``：Nev1 > ev_t_gpu.shape[0] 或 ph 长度与
      Nx³ 不符导致 einsum 维度不匹配；
    - 后端 einsum/加法的设备/类型错误（如 cupy/torch 混用）向上抛；
    - 不检查设备类型，调用方需保证 ev/ph 与全局 backend 一致。

    公式与符号约定（与源码 einsum 顺序严格对应）
    --------------------------------------------
    对每个 x 切片 es = ev[:Nev1, s:e, :] (shape Nev1×L×3), ps=ph[s:e] (L,)：
      + einsum('x,ax,bx->abx', ps, es[...,0], es[...,1]) 再 * es[...,2]（+）
      + (ps, es[...,1], es[...,2]) ⊗ es[...,0]（+）
      + (ps, es[...,2], es[...,0]) ⊗ es[...,1]（+）
      - (ps, es[...,0], es[...,2]) ⊗ es[...,1]（-）
      - (ps, es[...,1], es[...,0]) ⊗ es[...,2]（-）
      - (ps, es[...,2], es[...,1]) ⊗ es[...,0]（-）
    即色空间全反对称 ε_{abc} 的六个排列（+ 偶排列 / - 奇排列）逐切片累加。

    Notes
    -----
    - 中间 T = einsum('x,ax,bx->abx',...) 形状 (Nev1,Nev1,L)；再
      einsum('abx,cx->abc', T, es[...,k]) 对 L 维求和加到 VVV_t；
    - 源码使用 x-slice 同一切片内 site 顺序，依赖 ev/ph 在第 1 轴上的布局
      一致（两者都来自同格点 X³ 展平）；切片长度 L=Nx² 正确要求 x 为最
      外层维度（与 readin/reshape(Nx,Nx,Nx,3) 的 C 顺序一致）；
    - 返回新分配的 ``VVV_t``，不修改输入；
    - 初始化为后端 zeros（dtype 跟 ev_t_gpu）；每次 += 可能触发新分配/原地
      运算由后端实现决定（cupy/torch 通常 in-place 语义）；
    - 不进行 GPU 同步/内存清理；由外层循环按 t 汇总并最后释放。
    """
    backend = get_backend()
    VVV_t = backend.zeros((Nev1, Nev1, Nev1), dtype=ev_t_gpu.dtype)
    L = Nx * Nx
    for xi in range(Nx):
        s, e = xi * L, (xi + 1) * L
        es = ev_t_gpu[:Nev1, s:e, :]
        ps = ph_gpu[s:e]
        # ε_{abc} 六个排列：正号 (0,1,2),(1,2,0),(2,0,1)
        T = backend.einsum('x,ax,bx->abx', ps, es[..., 0], es[..., 1])
        VVV_t += backend.einsum('abx,cx->abc', T, es[..., 2])
        T = backend.einsum('x,ax,bx->abx', ps, es[..., 1], es[..., 2])
        VVV_t += backend.einsum('abx,cx->abc', T, es[..., 0])
        T = backend.einsum('x,ax,bx->abx', ps, es[..., 2], es[..., 0])
        VVV_t += backend.einsum('abx,cx->abc', T, es[..., 1])
        # 负号 (0,2,1),(1,0,2),(2,1,0)
        T = backend.einsum('x,ax,bx->abx', ps, es[..., 0], es[..., 2])
        VVV_t -= backend.einsum('abx,cx->abc', T, es[..., 1])
        T = backend.einsum('x,ax,bx->abx', ps, es[..., 1], es[..., 0])
        VVV_t -= backend.einsum('abx,cx->abc', T, es[..., 2])
        T = backend.einsum('x,ax,bx->abx', ps, es[..., 2], es[..., 1])
        VVV_t -= backend.einsum('abx,cx->abc', T, es[..., 0])
    return VVV_t


def _vertex_momentum_fingerprint(mom_vdv, mom_vvv):
    """为两类顶点的完整动量集合生成边界明确、可读的缓存键。

    目的
    ----
    把 VdV 与 VVV 两组动量列表编码为文件名可读的指纹，防止不同动量配置
    复用同一缓存路径导致串数据（例如默认单动量与 test9 多动量混用）。

    参数
    ----
    mom_vdv : sequence[sequence[int]]
        VdV 动量列表，每项为 [pz,py,px]。
    mom_vvv : sequence[sequence[int]]
        VVV 动量列表，每项为 [pz,py,px]。

    返回
    ----
    str
        格式 ``"vdv-p<pz>_<py>_<px>-p...__vvv-p...__..."``；空列表编码为
        ``"none"``；例如 ``vdv-p0_0_0-p0_0_2__vvv-p0_0_0-p0_0_2``。

    异常
    ----
    momentum 项不可迭代/分量不可 ``str`` 时由 join/生成器抛异常（源码不做
    整数校验；非法类型生成奇怪字符串而不是报错）。

    Notes
    -----
    - 这是**可读性缓存键**而非密码学边界；因此 compute_vertices_for_config
      在自定义动量时将其用于旧式（非 strict_cache）文件名
      ``VdV_{mom_fp}_{conf_id}`` / ``VVV_{mom_fp}_{conf_id}``；
    - strict_cache 路径另有 SHA-256 contract 键，不依赖本指纹命名；
    - 编码不含 ``Nev``/精度，但这些由文件内容严格 shape/dtype 校验与请求
      参数区分（非 strict 缓存读取用 _load_exact_cache_array 检查 shape/dtype）；
    - 列表为空输出 ``none``（源码 ``or 'none'``）。
    """
    def encode(momenta):
        """把动量列表编码为 ``pz_py_px`` 段以 ``-`` 连接的字符串。

        参数：``momenta`` 为序列[[pz,py,px]]（可空）。返回：字符串；空列表
        返回 ``''``（由外层 ``or 'none'`` 转成 ``'none'``）。异常：分量不可
        str 时抛异常。Notes：仅用于可读缓存键，不保证数学双射。"""
        return '-'.join(
            'p' + '_'.join(str(component) for component in momentum)
            for momentum in momenta
        ) or 'none'

    return f"vdv-{encode(mom_vdv)}__vvv-{encode(mom_vvv)}"


def compute_vertices_for_config(conf_id, run_dir, logger,
                                precision='complex64', recompute=False,
                                mom_sink_vdv=None, mom_sink_vvv=None,
                                strict_cache=None):
    """一个组态的 VdV/VVV（缓存命中则直接读取）。

    动量列表可自定义（默认用全局 MOM_SINK_VDV/MOM_SINK_VVV），
    供 test9 等多动量物理链复用；缓存路径带动量指纹避免串数据。

    目的
    ----
    计算/读取某组态全部时间片的蒸馏顶点：VdV（轻夸克两点顶点，shape
    ``(NT, n_mom_vdv, NEV, NEV)``）与 VVV（三夸克顶点，shape
    ``(NT, n_mom_vvv, NEV1, NEV1, NEV1)``）。流程包含立方体相位因子、
    逐时间片读取 eigvecs、GPU einsum 收缩、日志/显存诊断、缓存读取与原子
    保存（strict 或旧式）。是管线第一步 ``vertex`` 的核心。

    参数
    ----
    conf_id : int or str
        组态编号（用于 eigen 路径与输出文件名）。
    run_dir : str
        本轮运行根目录；输出写 ``<run_dir>/data/conf{conf_id}/``。
    logger : callable or logging.Logger or None
        日志目标（_info/_warn 兼容）。
    precision : {'complex64','complex128'}, optional
        计算/存储精度，默认 complex64；torch 后端会 ``set_precision`` 同步，
        并映射到 numpy dtype 用于输出与缓存契约。
    recompute : bool, optional
        为 True 时忽略所有缓存（strict 与非 strict），强制重新计算并覆盖；
        默认 False 允许命中。
    mom_sink_vdv : sequence[[pz,py,px]] or None, optional
        自定义 VdV 动量列表；None 用 ``MOM_SINK_VDV``（默认 [[0,0,0],[0,0,2]]）。
    mom_sink_vvv : sequence[[pz,py,px]] or None, optional
        自定义 VVV 动量列表；None 用 ``MOM_SINK_VVV``。
    strict_cache : dict or None, optional
        严格缓存规格（通常来自 ``_tmd9._vertex_cache_specs``），结构为
        ``{'VdV': {'path','shape','dtype','contract'}, 'VVV': {...}}``；
        非 None 时：
        - 命中时不使用旧式文件名回退，只读 strict 映射；命中直接返回缓存；
        - 未命中/重算时**不**回退读旧路径，也不以旧式路径保存；改为按
          strict spec 保存并附加契约 attrs（`_strict_contract_attrs`）；
        - 计算后还会用 ``_strict_array`` 强校验 shape/dtype/有限性。
        None 时走传统路径 ``VdV_{mom_fp}_{conf_id}.h5``。

    返回
    -------
    dict[str, numpy.ndarray]
        ``{'VdV': VdV, 'VVV': VVV}``：
        - VdV shape ``(NT, len(mom_vdv), NEV, NEV)``，dtype 为 precision；
        - VVV shape ``(NT, len(mom_vvv), NEV1, NEV1, NEV1)``，dtype 为
          precision；数组始终为 CPU numpy（即使从 GPU 计算后 ``.get()``）。

    异常
    ----
    - ``ValueError``：strict_cache 契约不符（_strict_array）、eigen 读取
      reshape/文件元素不整除、动量/相位长度不符（einsum 维度）；
    - ``FileNotFoundError``：eigen 文件缺失；
    - 后端/显存异常：``_compute_vvv_single_t_gpu``/``Mom_VdV_sink_t`` 抛出；
    - ``OSError``：保存失败。
    - strict_cache 若缺少 'VdV'/'VVV' 键会 KeyError。

    关键步骤与缓存逻辑
    ------------------
    1. 若 ``strict_cache 非 None 且 not recompute``：调
       ``_load_strict_cache_mapping`` 读取全部 canonical 文件（含 contract/
       payload 校验）；全部匹配直接返回，任一失败打印 ignored 并继续计算；
    2. 根据后端名（torch）设置全局精度；确定 dtype；
    3. 解析 mom_vdv/mom_vvv（None→全局默认）；
    4. 建组态目录；计算旧式路径（仅当自定义动量时附精确动量指纹，默认用
       ``'mom'`` 保持历史文件名 ``VdV_mom_<cid>``）；
    5. 仅当 ``strict_cache is None`` 且两文件存在且 not recompute：用
       ``_load_exact_cache_array`` 校验 shape
       ``(NT,len,Nev,...)``、dtype、有限性；都通过则返回；失败打印
       ignored 原因并回退计算；**strict_cache 非 None 时跳过此旧式读取**；
    6. 计算相位：
       - p2f[i] = phase_exp_2pt(Nx,mom) 展平成 (Nx³*3,) 存 complex128 再转
         dtype 搬到 backend（``p2f_gpu``）；
       - p3_list：phase_exp_3pt(Nx,mom) 展平数组列表（保持 CPU numpy）；
    7. 分配 CPU 输出 VdV/VVV；
    8. 对 t in range(NT)：
       a. ``readin_eigvecs_gpu(path,NX,NEV)`` 读本征矢（依后端可能 GPU/CPU），
          reshape 为 (NEV, NX,NX,NX,3) 并 astype(dtype)；
       b. ``Mom_VdV_sink_t(p2f_gpu, ev)`` 计算 VdV_t，写回 numpy CPU 数组
          （有 .get() 时调 .get()）；
       c. 展平 ``ev_flat = ev.reshape(NEV, NX³, 3)``；对每个 VVV 动量：
          把相位转后端，``_compute_vvv_single_t_gpu(..., NX, NEV1)`` 算
          VVV_t，写回 VVV[t,m]；
       d. 每 12 个时间片或最后一片打印 elapsed；
    9. ``free_gpu_memory()`` 与 ``log_gpu_memory(" after vertices")``；
    10. 若 strict_cache 非 None：用 ``_strict_array`` 校验输出对每类 spec；
    11. 诊断日志：VdV(P=0,t=0) 对角模范围（≈1 表示正交归一性）；
        VVV(P=0,t=0) 幅度范围；
    12. 保存：
        - strict_cache None：``save_array(vdv_path, VdV)``/``save_array(vvv_path,
          VVV)``（旧式 h5 路径无契约 attrs）；
        - 否则按 spec['path'] 保存并附 ``attrs=_strict_contract_attrs(contract)``；
    13. 返回 {'VdV','VVV'}。

    Notes
    -----
    - 缓存读取返回的数组可能是 strict 加载的 numpy（strict 路径），或旧式
      exact load 的 numpy；均未转回 GPU/全局 backend；
    - ``recompute=True`` 跳过所有缓存读取但仍按原目标保存（strict 或旧式）；
    - 自定义动量列表时旧式文件名带动量指纹；若只自定义其中一个（如仅
      mom_sink_vdv）仍会生成两类统一指纹（源码判断 or 条件）；
    - p3_list 相位在循环内每次 ``backend.asarray(...astype(dtype))`` 搬迁
      （每 t×动量一次），若多次循环有优化空间但本实现忠实保留以便对齐参考；
    - VdV 计算直接用后端 ``Mom_VdV_sink_t(p2f_gpu, ev)``，注意 p2f shape
      (n_mom, NX³*3) 与 ev (NEV,NX,NX,NX,3) 的维度布局由该函数约定；
    - ``diag = np.abs(np.diag(VdV[0, 0])).real`` 假设 VdV[0,0] 为方阵
      (NEV×NEV)；无动量时 len=0 会在索引处失败（不常见，动量列表不应为空）；
    - strict_cache 命中打印 shape 并**直接返回**缓存 dict；``_load_strict_
      cache_mapping`` 按 specs 键返回，即 {'VdV','VVV'}。
    """
    if strict_cache is not None and not recompute:
        # strict 缓存：所有 canonical 文件必须完整且契约匹配，否则返回 None
        cached = _load_strict_cache_mapping(strict_cache, logger)
        if cached is not None:
            _info(logger, f"  conf={conf_id}: loaded strict cached vertices "
                          f"VdV{cached['VdV'].shape} "
                          f"VVV{cached['VVV'].shape}")
            return cached

    backend = get_backend()
    if get_backend_name() == 'torch':
        set_precision(precision)
    dtype = np.complex64 if precision == 'complex64' else np.complex128

    mom_vdv = list(mom_sink_vdv) if mom_sink_vdv is not None else list(MOM_SINK_VDV)
    mom_vvv = list(mom_sink_vvv) if mom_sink_vvv is not None else list(MOM_SINK_VVV)

    cdir = conf_data_dir(run_dir, conf_id)
    # 旧式缓存名：默认动量保持历史 `_mom_`；自定义时附加完整动量指纹
    mom_fp = _vertex_momentum_fingerprint(mom_vdv, mom_vvv) \
        if mom_sink_vdv is not None or mom_sink_vvv is not None else 'mom'
    vdv_path = os.path.join(cdir, f'VdV_{mom_fp}_{conf_id}')
    vvv_path = os.path.join(cdir, f'VVV_{mom_fp}_{conf_id}')

    # 旧式缓存读取仅在 strict_cache 为 None 时启用（strict 走单独 canonical 路径）
    if (strict_cache is None and _array_exists(vdv_path)
            and _array_exists(vvv_path) and not recompute):
        VdV, vdv_reason = _load_exact_cache_array(
            vdv_path, (NT, len(mom_vdv), NEV, NEV), dtype)
        VVV, vvv_reason = _load_exact_cache_array(
            vvv_path, (NT, len(mom_vvv), NEV1, NEV1, NEV1), dtype)
        if VdV is not None and VVV is not None:
            _info(logger, f"  conf={conf_id}: loaded cached vertices "
                          f"VdV{VdV.shape} VVV{VVV.shape}")
            return {'VdV': VdV, 'VVV': VVV}
        _info(logger, f"  conf={conf_id}: ignored incompatible vertex cache "
                      f"(VdV: {vdv_reason}; VVV: {vvv_reason})")

    _info(logger, f"  conf={conf_id}: computing vertices over {NT} time slices "
                  f"(VdV {len(mom_vdv)} mom, VVV {len(mom_vvv)} mom, "
                  f"Nev={NEV}, Nev1={NEV1}, dtype={dtype.__name__})")

    # 2pt 相位因子：每动量展平为 (NX³*3,) 后搬到后端（一次搬运，逐 t 复用）
    p2f = np.zeros((len(mom_vdv), NX * NX * NX * 3), dtype=np.complex128)
    for i, mom in enumerate(mom_vdv):
        _ph = phase_exp_2pt(NX, mom)
        _ph_np = _ph.get() if hasattr(_ph, 'get') else np.asarray(_ph)
        p2f[i] = _ph_np.reshape(-1)
    p2f_gpu = backend.asarray(p2f.astype(dtype))
    # 3pt 相位：先存 CPU 数组列表，逐 t 逐动量在循环内搬迁并计算
    p3_list = []
    for mom in mom_vvv:
        _ph = phase_exp_3pt(NX, mom)
        p3_list.append(_ph.get() if hasattr(_ph, 'get') else np.asarray(_ph))

    VdV = np.zeros((NT, len(mom_vdv), NEV, NEV), dtype=dtype)
    VVV = np.zeros((NT, len(mom_vvv), NEV1, NEV1, NEV1), dtype=dtype)

    t0 = time.perf_counter()
    for t in range(NT):
        # 读取时间片 t 本征矢并 reshape 成格点立方 + color
        ev = readin_eigvecs_gpu(get_eigen_path(conf_id, t), NX, NEV)
        ev = ev.reshape(NEV, NX, NX, NX, 3).astype(dtype)
        vdv_t = Mom_VdV_sink_t(p2f_gpu, ev)
        VdV[t] = vdv_t.get() if hasattr(vdv_t, 'get') else vdv_t
        ev_flat = ev.reshape(NEV, NX * NX * NX, 3)
        for m, ph_np in enumerate(p3_list):
            ph_gpu = backend.asarray(ph_np.reshape(-1).astype(dtype))
            vvv_t = _compute_vvv_single_t_gpu(ev_flat, ph_gpu, NX, NEV1)
            VVV[t, m] = vvv_t.get() if hasattr(vvv_t, 'get') else vvv_t
        if t % 12 == 0 or t == NT - 1:
            _info(logger, f"    t={t:3d}/{NT}  elapsed={time.perf_counter()-t0:.0f}s")

    free_gpu_memory()
    log_gpu_memory(logger, " after vertices")

    if strict_cache is not None:
        # strict 写入前强校验 shape/dtype/有限性
        VdV = _strict_array(VdV, 'VdV', strict_cache['VdV'])
        VVV = _strict_array(VVV, 'VVV', strict_cache['VVV'])

    # 诊断：VdV 在 P=0,t=0 的对角应近似 1（本征矢正交归一性校验）
    diag = np.abs(np.diag(VdV[0, 0])).real
    _info(logger, f"    VdV(P=0,t=0) diagonal: [{diag.min():.3f}, {diag.max():.3f}]  "
                  f"(≈1 ⇒ orthonormal)")
    _info(logger, f"    VVV(P=0,t=0) |v|: [{np.abs(VVV[0,0]).min():.3e}, "
                  f"{np.abs(VVV[0,0]).max():.3e}]")

    if strict_cache is None:
        save_array(vdv_path, VdV, logger)
        save_array(vvv_path, VVV, logger)
    else:
        # strict 发布：按 spec 路径写，并在 h5 attrs 附加完整物理契约
        save_array(
            strict_cache['VdV']['path'], VdV, logger,
            attrs=_strict_contract_attrs(strict_cache['VdV']['contract']))
        save_array(
            strict_cache['VVV']['path'], VVV, logger,
            attrs=_strict_contract_attrs(strict_cache['VVV']['contract']))
    _info(logger, f"    Saved VdV{VdV.shape} VVV{VVV.shape} for conf={conf_id}")
    return {'VdV': VdV, 'VVV': VVV}


def step_vertex(config, run_dir, logger, progress=None):
    """阶段调度：对 config 中每个组态计算/缓存 VdV/VVV 顶点。

    目的
    ----
    ``run_pipeline`` 的 ``vertex`` 步骤入口：切换统一后端后逐组态调用
    ``compute_vertices_for_config``（经 ``_timer`` 计时），每完成一个组态
    清理 GPU 内存并调用 ``_record_stage_completion`` 更新进度/ETA。

    参数
    ----
    config : dict
        管线配置，至少含 ``conf_ids``、``precision``；可选 ``backend``
        （默认 ``'cupy'``）与 ``device``。
    run_dir : str
        运行根目录（传给 compute_* 作为输出位置）。
    logger : callable or logging.Logger or None
        日志目标。
    progress : ProgressLog or None, optional
        阶段进度记录器；非 None 时每完成一个组态调用其 step 记录耗时/ETA。

    返回
    ----
    None（结果写盘，不返回 dict；调用方如需数组需自行调用核心函数）。

    异常
    ----
    - ``set_backend`` 的 ImportError/ValueError：后端不可用；
    - ``compute_vertices_for_config`` 的读取/计算/保存异常向上传播；
    - ``progress`` 回调异常传播。

    关键步骤
    --------
    1. ``set_backend(config.get('backend','cupy'), device=config.get('device'))``；
    2. for cid in config['conf_ids']：
       a. started=perf_counter()；
       b. ``_timer("  Vertices conf=<cid>", logger, compute_vertices_for_config,
          cid, run_dir, logger, config['precision'], False)``（recompute=False）；
       c. ``free_gpu_memory()``；
       d. ``_record_stage_completion(progress,'vertex',cid,started)``；
    3. 记录处理组态总数日志（不打印每个已耗时，_timer 已打印）。

    Notes
    -----
    - 该阶段没有组态级“命中即跳过”提前判断，命中逻辑在
      ``compute_vertices_for_config`` 内部（仍会读取/校验缓存）；
    - 固定传 ``recompute=False``，不支持从 config 控制强制重算顶点（如需
      强制重算请直接调用核心函数或清理缓存/加新 contract）；
    - 不传 strict_cache（管线默认使用旧式顶点缓存路径）。
    """
    set_backend(config.get('backend', 'cupy'),
                device=config.get('device'))
    for cid in config['conf_ids']:
        started = time.perf_counter()
        _timer(f"  Vertices conf={cid}", logger,
               compute_vertices_for_config, cid, run_dir, logger,
               config['precision'], False)
        free_gpu_memory()
        _record_stage_completion(progress, 'vertex', cid, started)
    _info(logger, f"Vertices computed & saved for {len(config['conf_ids'])} configs")


# ═══════════════════════════════════════════════════════════════════
# Step 2/4/5 — 2pt / 3pt / 4pt 关联函数（照抄 compute_contraction.py）
# ═══════════════════════════════════════════════════════════════════

def _contraction_array(val, expected_shape, label):
    """将收缩结果转为 NumPy，并严格核验调用方约定的自由指标。

    目的
    ----
    动态 Wick 收缩引擎 ``dynamic_contraction.calculate_all()`` 可能返回
    numpy/cupy/torch 张量（甚至封装对象）；本函数把它转为 CPU numpy、检查
    shape 完全符合契约（如 2pt 的 Oindex='M' 应得 shape (1,)；3pt/4pt 的
    Oindex='GM' 应得 (4,1)），不符立即抛带上下文的 ValueError 避免后续
    索引错位/静默广播。

    参数
    ----
    val : array-like
        收缩结果：若对象有 ``.get()`` 方法（cupy）先调用取 numpy；
        否则直接 ``np.asarray``（torch CPU 张量可经 np.asarray，CUDA 张量
        需调用方先转 CPU——本函数未 detach/cpu）。
    expected_shape : tuple[int,...]
        期望形状（精确相等）。
    label : str
        错误消息中的收缩名称（如 ``"2pt Oindex='M'"``）。

    返回
    ----
    numpy.ndarray
        转换并校验后的数组。

    异常
    ----
    - ``ValueError``：实际 shape ≠ expected_shape（含期望/实际）；
    - 类型转换异常（如 CUDA torch 张量 np.asarray 失败）向上传播。

    Notes
    -----
    - 不检查 dtype/有限性；
    - 对返回标量 0 维的情况 expected_shape 需为 ()；
    - ``.get()`` 优先级：仅检测是否存在属性，不检查 callable（与参考一致）；
      若 val 是带 get 的非 cupy 对象可能误调用。
    """
    v = val.get() if hasattr(val, 'get') else val
    arr = np.asarray(v)
    if arr.shape != expected_shape:
        raise ValueError(
            f"{label} contraction expected shape {expected_shape}, "
            f"got {arr.shape}")
    return arr


def _load_peram_set(backend, peram_dir, conf_id, times, dtype, nev1=None,
                    cache=None, max_size=None):
    """读取 peram 时间片集合（可选外部 cache 增量复用：滑动窗口只补新 t）。

    cache 为 OrderedDict；超过 ``max_size`` 时淘汰最旧时间片，防止
    全 NT 时间片驻留 GPU 显存（72×2×88MB ≈ 12.7GB 不可接受）。

    目的
    ----
    为 3pt/4pt 循环按需加载并缓存传播子时间片：每个 t 只从磁盘读取一次，
    缓存值同时保存后端张量 ``peram_t`` 与其序列化/预处理版本
    ``seq_peram(peram_t)``，并周期性淘汰最久未用项控制显存峰值。

    参数
    ----
    backend : module
        当前后端对象（numpy/cupy/torch 适配层），用于 ``asarray`` 上传。
    peram_dir : str
        组态传播子目录。
    conf_id : str or int
        组态编号（传给 readin_peram_time_slice 时 str() 化）。
    times : iterable[int]
        本次需要的时间片索引（可无序/含重复；命中缓存不重复加载）。
    dtype : numpy dtype-like
        计算 dtype（complex64/complex128）；读入 float64 复数数组后 astype。
    nev1 : int or None, optional
        截断本征模数；None 用全局 ``NEV``。
    cache : collections.OrderedDict or None, optional
        外部缓存；None 时新建。命中项 ``move_to_end`` 更新 LRU 顺序。
    max_size : int or None, optional
        缓存最大时间片数；None 为 ``2*(T_SEP+1)+1``（覆盖 3pt/4pt 窗口及
        相邻源汇所需）；超过则从最旧（popitem(last=False)）淘汰。

    返回
    -------
    collections.OrderedDict
        ``{t: (peram_t, seq_peram(peram_t))}``：peram_t 当前后端张量，
        形状 ``(Nt, 4, 4, nev1, nev1)``（单时间源；见 readin_peram_time_slice
        docstring）；seq_peram 返回值（供收缩注册的预处理/序列化对象）。

    异常
    ----
    - ``FileNotFoundError``/``ValueError``：perams 文件缺失或 reshape 失败；
    - 后端 ASR array / seq_peram / astype 异常。

    Notes
    -----
    - 缓存键是时间片 t，不同组态调用应传新 cache（或外层确保 conf_id 不变；
      cache 不含 conf_id 键，跨组态复用会串数据，调用方必须每次新建）；
    - 读取时用全局 ``NEV`` 反推文件布局（readin_peram_time_slice 的
      ``Nev1=None``），再截断 ``[:nev1]``；
    - ``max_size`` 至少要覆盖当前 ``times`` 否则刚加载的片可能立即被淘汰
      导致同轮重复读（性能问题而非错误）；
    - 返回的缓存对象可直接作为下一轮调用的 cache 参数增量复用。
    """
    from collections import OrderedDict
    if nev1 is None:
        nev1 = NEV
    if cache is None:
        cache = OrderedDict()
    if max_size is None:
        # 3pt/4pt 滑动窗口所需时间片数上界（源、汇、中间 tau 及其衔接）
        max_size = 2 * (T_SEP + 1) + 1
    for t in times:
        if t in cache:
            # 命中：移到末尾以维持 LRU 顺序
            cache.move_to_end(t)
            continue
        peram_cpu = readin_peram_time_slice(peram_dir, str(conf_id), t, NT, NEV)
        # 截断 Nev1 并上传当前后端；seq_peram 结果一同缓存避免重复计算
        peram_t = backend.asarray(peram_cpu[:, :, :, :nev1, :nev1].astype(dtype))
        cache[t] = (peram_t, seq_peram(peram_t))
        while len(cache) > max_size:
            # 淘汰最久未访问时间片，控制显存峰值
            cache.popitem(last=False)
    return cache


def _run_2pt(backend, sink_op, src_op, peram_t, peram_seq_t,
             t_src, t_sink, v_src, v_sink, v_kind, gamma_name, gamma_val,
             projector, Vindex=('M', 'M')):
    """执行单个 ``(t_src, t_sink)`` 的两点 Wick 收缩并返回实标量。

    目的
    ----
    组装动态收缩注册表（传播子 PR、顶点 VR、γ 矩阵 GR），对给定汇/源强子
    算符对 ``(sink_op, src_op)`` 做 2pt 收缩（Cpt='2pt'，Oindex='M'，
    Projection=True），取 real 部分返回；供
    ``compute_2pt_for_config(_multi)` 在 t_src/t_sink/channel/momentum
    四重循环中调用。

    参数
    ----
    backend : module
        当前数组后端（供后端相关注册/计算；本函数内部注册使用传入的张量）。
    sink_op, src_op : list[str]
        强子算符 DSL（如 PP_SINK/PP_SRC、PION_SINK/PION_SRC、PN_*）。
    peram_t : dict/array
        时间片映射：实现按 ``peram_t[t_src]``/``peram_t[t_sink]`` 取传播子
        （源码如此；调用方传入的是按时间索引的数组/映射，见调用处传入
        ``peram_t`` 为 readin_peram_time_slice 的数组，其 [t_sink] 取的是该
        时间源的全部 sink 片）。
    peram_seq_t : array or seq_peram 结果
        顺序化传播子 ``peram_seq_t[t_sink]``（用于 (tsrc,tsink) 槽）。
    t_src, t_sink : int
        源/汇时间片。
    v_src, v_sink : array-like
        对应动量/时间片的顶点（源侧已 conj 传入；VdV 或 VVV）。
    v_kind : {'VVV','VDV'}
        顶点类型，决定注册到 ``VVV_0`` 还是 ``VDV_0`` 注册表。
    gamma_name : str
        介入 γ 矩阵名（如 ``'gamma_7'``/``'gamma_5'``）。
    gamma_val : array-like
        γ 矩阵值（后端张量）。
    projector : array-like
        宇称投影矩阵（通常 ``(γ0+γ4)/2``）注册为 ``'Projector'``。
    Vindex : sequence[str], optional
        顶点自由指标（默认 ``('M','M')``；列表化后传给 dynamic_contraction）。

    返回
    ----
    float
        收缩结果的实部（``float(np.real(value[0]))``，value shape (1,)）。

    异常
    ----
    - ``ValueError``：_contraction_array 检查 shape != (1,)；
    - ``dynamic_contraction`` / 注册表的 KeyError/形状/后端异常向上传播；
    - 物理零分支直接返回 0.0 不触发上述。

    关键逻辑
    --------
    1. **味守恒零通道**：若 ``sink_op == PN_SINK and src_op == PN_SRC``
       （质子 uud 汇 + 中子 udd 源/或交叉 p-n）直接返回 0.0；注释强调在
       构造 Wick 收缩前显式裁决，避免把实现任意 KeyError 误当物理零；
    2. 新建 PR/VR/GR；GR 注册 gamma_name（gamma_val）与 'Projector'
       （(projector,projector) 二元组）；
    3. 按 v_kind 注册 VVV_0 或 VDV_0 的 'tsrc'/'tsink'；
    4. PR 注册 light 传播子三个槽：
       - ('tsrc','tsrc') ← peram_t[t_src]
       - ('tsink','tsrc') ← peram_t[t_sink]
       - ('tsrc','tsink') ← peram_seq_t[t_sink]
    5. dynamic_contraction([...], ..., Cpt='2pt', Vindex=list(Vindex),
       use_equivalence=False, ignore_dis=False, Projection=True, Oindex='M',
       verbose=False)；
    6. calculate_all() → _contraction_array(..., (1,), "2pt Oindex='M'")
       → return float(real(value[0]))。

    Notes
    -----
    - 注释中把 PN_SINK/PN_SRC 称为“p(uud) 与 n(udd) 的两点交叉通道”，
      按味守恒为零；
    - 返回强制 float（丢弃虚部），上游再按需要累加/输出；
    - 函数内频繁创建 registry（每次 t_src/t_sink/channel/mom 调用都新建），
      是历史/参考结构，逻辑清晰但有小开销；
    - ``peram_t[t_sink]`` 重复使用同一时间片数组而 ``peram_seq_t[t_sink]``
      取序列化版，二者差别见 seq_peram；不要交换。
    """
    # p(uud) 与 n(udd) 的两点交叉通道由味守恒严格为零；在构造动态
    # Wick 缩并前显式裁决，避免把注册表或实现中的任意 KeyError 误报为物理零。
    if sink_op == PN_SINK and src_op == PN_SRC:
        return 0.0

    PR = PeramRegistry(); VR = VRegistry(); GR = GammaRegistry()
    GR.register(gamma_name, gamma_val)
    GR.register('Projector', (projector, projector))
    if v_kind == 'VVV':
        VR.register('VVV_0', 'tsrc', v_src)
        VR.register('VVV_0', 'tsink', v_sink)
    else:
        VR.register('VDV_0', 'tsrc', v_src)
        VR.register('VDV_0', 'tsink', v_sink)
    PR.register('light', ('tsrc', 'tsrc'), peram_t[t_src])
    PR.register('light', ('tsink', 'tsrc'), peram_t[t_sink])
    PR.register('light', ('tsrc', 'tsink'), peram_seq_t[t_sink])
    dc = dynamic_contraction(
        [(sink_op, src_op)],
        peram_registry=PR, v_registry=VR, gamma_registry=GR,
        Cpt='2pt', Vindex=list(Vindex),
        use_equivalence=False, ignore_dis=False,
        Projection=True, Oindex='M', verbose=False)
    value = _contraction_array(
        dc.calculate_all(), (1,), "2pt Oindex='M'")
    return float(np.real(value[0]))


# 支持的两点“源分辨”投影极化标签：无极化（P+ = (γ0+γ4)/2）与 pol35
# （P+·(1j γ3 γ5)，来自 donghx Cg5g4 约定）。
TWO_POINT_POLARIZATIONS = ('nopol', 'pol35')


def _host_gamma_matrix(index):
    """Return one gamma matrix as a host NumPy array under any backend.

    目的
    ----
    把 DeGrand-Rossi γ 矩阵（`pyqcd.lattice.gamma(index)`，可能为 numpy/
    cupy/torch 后端数组）统一转成 host CPU complex128 numpy 矩阵，供构造
    极化投影矩阵（nopol/pol35）时做矩阵乘法与 np.stack，不依赖当前后端。

    参数
    ----
    index : int
        DeGrand-Rossi γ 矩阵编号（0..4 为 γ0..γ4 或 0/3/4/5 按库约定，
        源码调用 ``gamma(0), gamma(3), gamma(4), gamma(5)``）。

    返回
    ----
    numpy.ndarray
        形状 (4,4)、dtype complex128 的 CPU 矩阵。

    异常
    ----
    - ``gamma(index)`` 对非法索引抛出的异常；
    - 设备转换异常（如 CUDA torch 张量 .detach().cpu() 失败）；
    - 值无法转 complex128 时 np.asarray 抛 TypeError/ValueError。

    Notes
    -----
    - 转换顺序：先看是否具有 ``get`` 属性（cupy/custom 对象→调用它），
      否则若有 ``detach``（torch→detach().cpu().numpy()），最后 np.asarray；
    - 与标准 torch.Tensor：本库 torch 后端补丁提供 ``get()`` 方法，所以
      torch 张量通常走第一个分支；Numpy 数组无 get/detach，直接 asarray；
    - 返回强转 complex128，即使原 gamma 为 complex64 也会提升。
    """
    value = gamma(index)
    getter = getattr(value, 'get', None)
    if getter is not None:
        value = getter()
    elif hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.complex128)


def _two_point_polarization_projectors(polarizations):
    """构造 nopol/pol35 的 4×4 极化投影矩阵及其堆叠数组。

    目的
    ----
    根据库内约定定义两点插值子投影：
    - ``nopol = 0.5*(γ0 + γ4)``（P+ 宇称投影）；
    - ``pol35 = P+ @ (1j * γ3 @ γ5)``（附加 γ3γ5 的极化投影，来自 donghx
      Cg5g4 已验证约定）；
    返回映射 dict 与按请求顺序堆叠的数组供批量 einsum 投影。

    参数
    ----
    polarizations : sequence[str]
        请求的极化标签序列（应为 ``'nopol'``/``'pol35'``；函数本身不校验，
        未知标签会在 dict 索引处 KeyError）。

    返回
    -------
    tuple[dict[str, ndarray], ndarray]
        ``(definitions, stacked)``：
        - definitions：{'nopol': 4×4 complex128, 'pol35': 4×4 complex128}；
        - stacked：形状 ``(len(polarizations), 4, 4)`` 的 complex128 数组，
          顺序与输入 polarizations 一致。

    异常
    ----
    - 未知 polarization 标签：``KeyError``；
    - 空序列：``np.stack([])`` 抛 ValueError。

    Notes
    -----
    - 所有 γ 矩阵经 ``_host_gamma_matrix`` 在 CPU numpy 构造，结果为
      host numpy 数组；
    - 公式中 pol35 先算 ``γ3 @ γ5`` 再乘 ``1j`` 再左乘 P+（矩阵左乘顺序
      按源码 ``pplus @ (1j * g3 @ g5)``）；
    - 奇偶/投影符号约定与 donghx 参考一致。
    """
    g0 = _host_gamma_matrix(0)
    g3 = _host_gamma_matrix(3)
    g4 = _host_gamma_matrix(4)
    g5 = _host_gamma_matrix(5)
    pplus = 0.5 * (g0 + g4)
    definitions = {
        'nopol': pplus,
        'pol35': pplus @ (1j * g3 @ g5),
    }
    return definitions, np.stack(
        [definitions[polarization] for polarization in polarizations])


def compute_2pt_polarizations_for_config_multi(
        conf_id, run_dir, logger, vertices, momenta,
        precision=PRECISION, channels=('pp',),
        polarizations=TWO_POINT_POLARIZATIONS,
        strict_cache_by_polarization=None, recompute=False):
    """Compute source-resolved ``(source,dt)`` nopol/pol35 in one pass.

    The shared Dirac matrix uses the explicitly verified donghx ``Cg5g4``
    contraction.  Both polarizations are projected from that matrix, retain
    their complex phase, and receive the anti-periodic boundary sign before
    being stored as separate canonical artifacts.

    目的
    ----
    在一次收缩遍历中同时计算两套源分辨 2pt（``nopol``/``pol35``）：对每个
    ``(t_src, t_sink)`` 用 donghx ``Cg5g4`` 收缩得到共享 4×4 Dirac 矩阵，
    再用两个投影子对其求迹投影，保留复数相位并乘反周期边界符号；结果写为
    按极化分开的 canonical HDF5 缓存（strict contract），供不连同比值等
    分析按源协方差使用。

    参数
    ----
    conf_id : int or str
        组态编号。
    run_dir : str
        运行根目录（缓存路径位于 ``data/conf{cid}/``）。
    logger : callable/logging.Logger/None
        日志目标。
    vertices : dict
        含 ``'VVV'``（可能也含 VdV）的顶点字典；本函数只使用 ``VVV``
        （形状 ``(NT, n_mom, Nev, Nev, Nev)``；momentum 数须与 momenta 长度
        一致）。
    momenta : sequence[[pz,py,px]]
        动量列表（标签由 ``_momentum_tag`` 生成，用于缓存键）。
    precision : {'complex64','complex128'}, optional
        计算/缓存 dtype（默认 complex64；torch 后端下同步精度）。
    channels : tuple[str], optional
        仅支持 ``('pp',)``；其他值抛 ValueError。
    polarizations : sequence[str], optional
        需计算的极化标签子集（默认 ('nopol','pol35')）；须非空、无重复、
        每个在 TWO_POINT_POLARIZATIONS 中。
    strict_cache_by_polarization : dict[str, dict]
        必填且不能为 None；键集合必须与 polarizations 完全相同；每项为
        ``_tmd9._multi_2pt_cache_specs`` 生成的 strict specs（形如
        ``{key: {'path','shape','dtype','contract'}}``，key 为
        ``corr_pp_<tag>``）。用于命中读取与结果发布（不能为 None，否则
        ValueError）。
    recompute : bool, optional
        为 True 时跳过缓存读取强制重算；默认 False。

    返回
    -------
    dict[str, dict[str, ndarray]]
        ``{polarization: {key: array}}``：
        - key 为 ``corr_pp_<momentum_tag>``；
        - array 形状 ``(NT, NT)``（轴顺序 source,dt，即 [t_src, dt]），
          dtype complex128（保留相位，含 boundary sign；不取实部）。

    异常
    ----
    - ``ValueError``：
      * channels != ('pp',)；
      * polarizations 不可迭代/为空/含非法或重复标签；
      * strict_cache_by_polarization is None 或键集合不匹配；计算后
        validated 结果 keys 与 specs 不一致；
    - ``KeyError``：vertices 缺 'VVV' 或 spec 缺字段；
    - 严格缓存读取全部匹配时直接返回 cached（shape/dtype/finite 校验失败
      会忽略并重算，不抛；但 I/O 之外异常可能传播）；
    - ``FileNotFoundError``：perams 文件缺失；
    - 计算/保存/严格数组校验异常（_strict_array、_contraction_array）。

    关键步骤
    --------
    1. 校验 channels/polarizations/strict_cache_by_polarization 参数；
    2. 若 not recompute：对每个极化调用 ``_load_strict_cache_mapping``
       读取 canonical 缓存；**全部**极化都命中才直接返回 loaded dict；
       任一未命中则继续完整重算（每套重算后全部覆盖）；
    3. 设置 torch 精度（若适用），dtype 映射；
    4. ``VVV = backend.asarray(vertices['VVV'], dtype=dtype)`` 一次上传/驻留
       （避免每步切片 PCIe 拷贝——源码注释强调）；
    5. 构造动量 tags/keys = corr_pp_<tag>；构造投影子 definitions 与
       stacked 数组（host numpy）；
    6. 分配 acc[pol][key] = zeros((NT,NT), complex128)；
    7. 双重循环 t_src,t_sink：
       a. 读该 t_src 的 peram_t = readin_peram_time_slice(...，
          astype(dtype) 后后端 asarray)；
       b. dt=(t_sink - t_src + NT) % NT（反周期/环形时间差）；
       c. boundary_sign = -1.0 if t_sink < t_src else 1.0（费米子反周期
          时间边界符号）；
       d. 对每个动量 mi/tag：
          - v_src = VVV[t_src, mi:mi+1].conj() → 后端 asarray(dtype)；
          - v_sink = VVV[t_sink, mi:mi+1] → 后端 asarray(dtype)；
          - contract = contract_donghx_2pt_pair(peram_t[t_sink], v_sink,
            v_src, variant='Cg5g4')；
          - matrix = _contraction_array(contract, (4,4), ...)；
          - values = boundary_sign * np.einsum('pli,il->p', projector_stack,
            matrix)（对投影矩阵做 4×4 双指标投影，得每个极化一个复标量）；
          - acc[pol][key][t_src, dt] = values[index]；
       e. 每 12 个 t_src 或最后打印进度（含 nopol0 样本与 keys）；
       f. `del peram_t` 及时释放该时间片显存；
    8. 对每个极化：核对 values keys 与 spec keys 一致；用 ``_strict_array``
       校验每个数组；按 spec['path'] 写 HDF5 并附 ``_strict_contract_attrs``；
       结果写入 result[pol]=validated；
    9. 日志输出各极化投影子形状；`del VVV, v_src, v_sink, contract`；
       ``free_gpu_memory()``；返回 result。

    Notes
    -----
    - **反周期边界**：boundary_sign 只按 t_sink < t_src 取 -1，dt 用模 NT
      环形差；该符号针对两点插入子时间边界，与 3pt 的 P± 投影类似但此处
      仅乘在两点结果上；
    - ``np.einsum('pli,il->p',...)`` 对每个极化 p、矩阵元素 (i,l) 求和
      投影矩阵（4×4）与 Dirac 矩阵，注意下标顺序 'pli,il->p' 中矩阵
      matrix 是 (4,4) [i,l]，projector_stack 是 (npol,4,4)；
    - 投影子堆叠/计算始终用 host numpy；`values` 为 numpy complex 数组；
    - 结果保留复数（不取 real），与 legacy 2pt 的 float 平均不同；下游
      `self_renormalize` 等按需要处理复数；
    - strict 缓存路径是服务 test9/TMD 链的 canonical 产物；每个极化单独
      文件、contract 含 source_resolved/antiperiodic_boundary/polarization
      定义等；
    - 所有极化必须同时命中才走缓存；不会混合复用部分极化；
    - 函数内注释说明：不切片 host-resident VVV 可以避免重复 PCIe 拷贝。
    """
    if tuple(channels) != ('pp',):
        raise ValueError(
            "polarized source-resolved 2pt currently supports channels=('pp',)")
    try:
        polarizations = tuple(polarizations)
    except TypeError as exc:
        raise ValueError("polarizations 必须是极化标签序列") from exc
    if not polarizations:
        raise ValueError("polarizations 不能为空")
    if any(value not in TWO_POINT_POLARIZATIONS for value in polarizations):
        raise ValueError("polarizations 只能包含 nopol/pol35")
    if len(set(polarizations)) != len(polarizations):
        raise ValueError("polarizations 不得重复")
    if strict_cache_by_polarization is None:
        raise ValueError("strict_cache_by_polarization 不能为空")
    if set(strict_cache_by_polarization) != set(polarizations):
        raise ValueError(
            "strict_cache_by_polarization 必须与 polarizations 一一对应")

    if not recompute:
        loaded = {
            polarization: _load_strict_cache_mapping(
                strict_cache_by_polarization[polarization], logger)
            for polarization in polarizations
        }
        if all(value is not None for value in loaded.values()):
            _info(logger, f"  conf={conf_id}: loaded strict cached polarized "
                          "multi-2pt")
            return loaded

    backend = get_backend()
    if get_backend_name() == 'torch':
        set_precision(precision)
    dtype = np.complex64 if precision == 'complex64' else np.complex128
    # Keep the full vertex tensor resident once.  Slicing a host-backed 1.7 GB
    # VVV inside every (source, sink, momentum) step would otherwise dominate
    # runtime with repeated PCIe copies.
    VVV = backend.asarray(vertices['VVV'], dtype=dtype)
    peram_dir = get_peram_dir(conf_id)
    tags = [_momentum_tag(momentum) for momentum in momenta]
    keys = [f'corr_pp_{tag}' for tag in tags]
    definitions, projector_stack = _two_point_polarization_projectors(
        polarizations)
    acc = {
        polarization: {
            key: np.zeros((NT, NT), dtype=np.complex128) for key in keys
        }
        for polarization in polarizations
    }
    _info(logger, "  polarized 2pt: channels=['pp'], "
                  f"momenta={list(momenta)}, polarizations={list(polarizations)}")
    t_start = time.perf_counter()

    for t_src in range(NT):
        peram_cpu = readin_peram_time_slice(
            peram_dir, str(conf_id), t_src, NT, NEV)
        peram_t = backend.asarray(peram_cpu.astype(dtype))
        for t_sink in range(NT):
            dt = (t_sink - t_src + NT) % NT
            boundary_sign = -1.0 if t_sink < t_src else 1.0
            for mi, tag in enumerate(tags):
                v_src = backend.asarray(
                    VVV[t_src, mi].conj(), dtype=dtype)
                v_sink = backend.asarray(VVV[t_sink, mi], dtype=dtype)
                contract = contract_donghx_2pt_pair(
                    peram_t[t_sink], v_sink, v_src, variant='Cg5g4')
                matrix = _contraction_array(
                    contract, (4, 4), "polarized 2pt Cg5g4 contract")
                values = boundary_sign * np.einsum(
                    'pli,il->p', projector_stack, matrix)
                key = keys[mi]
                for index, polarization in enumerate(polarizations):
                    acc[polarization][key][t_src, dt] = values[index]

        if t_src % 12 == 0 or t_src == NT - 1:
            nopol = acc.get('nopol')
            sample = (
                f"nopol0={np.real(nopol[keys[0]][t_src, 0]):.4e} "
                if nopol is not None else "")
            _info(logger, f"    t_src={t_src:3d}/{NT} "
                          f"elapsed={time.perf_counter()-t_start:.0f}s "
                          f"{sample}keys={keys}")
        del peram_t

    result = {}
    for polarization in polarizations:
        values = acc[polarization]
        specs = strict_cache_by_polarization[polarization]
        if set(values) != set(specs):
            raise ValueError(
                "polarized 2pt strict cache keys 与计算输出不一致")
        validated = {
            key: _strict_array(array, key, specs[key])
            for key, array in values.items()
        }
        for key, array in validated.items():
            spec = specs[key]
            save_array(
                spec['path'], array, logger,
                attrs=_strict_contract_attrs(spec['contract']))
        result[polarization] = validated
    _info(logger, "  polarized 2pt saved: "
                  + ", ".join(f"{pol}:{definitions[pol].shape}"
                              for pol in polarizations))
    del VVV, v_src, v_sink, contract
    free_gpu_memory()
    return result


def compute_2pt_for_config(conf_id, run_dir, logger, vertices,
                           precision=PRECISION, channels=('pp', 'pn', 'pion')):
    """计算某组态源平均的两点关联函数（pp / pn / pion 通道）。

    目的
    ----
    传统 2pt 管线（test0/冻结基线）：对给定通道分别在默认动量
    P=(0,0,0)/P=(0,0,2) 上，对全部 t_src 遍历、t_sink 遍历计算
    ``_run_2pt`` 并做时间源平均 ``acc[dt] += val / NT``，最终得到每个通道
    每个动量的长度 NT 的关联函数数组并写盘（float64）。

    参数
    ----
    conf_id : int or str
        组态编号（peram 路径与输出文件名）。
    run_dir : str
        本轮运行根目录；输出到 ``<run_dir>/data/conf{cid}/corr_{ch}_{mom}_{cid}.h5``。
    logger : callable/logging.Logger/None
        日志目标。
    vertices : dict
        顶点 dict，需含 ``'VdV'`` 与 ``'VVV'``；VdV shape
        ``(NT, n_mom, NEV, NEV)``，VVV shape
        ``(NT, n_mom, NEV1, NEV1, NEV1)``；本函数按索引 mi=0,1 对应
        P0,P2，因此 n_mom 至少 2。
    precision : {'complex64','complex128'}, optional
        计算/存储 dtype（默认全局 PRECISION）；torch 后端同步精度。
    channels : tuple[str,...], optional
        要计算的通道子集，默认 ``('pp','pn','pion')``；允许值见 op_cfg：
        - ``pp``：PP_SINK/PP_SRC，顶点 VVV，γ7；
        - ``pn``：PN_SINK/PN_SRC，顶点 VVV，γ7（味守恒→结果恒 0）；
        - ``pion``：PION_SINK/PION_SRC，顶点 VdV，γ5。

    返回
    -------
    dict[str, numpy.ndarray]
        键 ``corr_{ch}_{P0|P2}``，每个值为 shape ``(NT,)``、dtype float64
        的源平均关联函数；数组也写入 h5 磁盘文件（文件名同键加 _{conf_id}）。

    异常
    ----
    - ``KeyError``：channels 含未知标签（op_cfg 索引）或 vertices 缺键；
    - perams 文件/读取异常、动态收缩异常、形状异常、保存 IO 异常；
    - 若 VdV/VVV 动量维不足 2，索引 ``[:1]`` / ``mi:mi+1`` 会静默得空或
      形状不符→_contraction_array/shape 错误。

    算法步骤
    --------
    1. 若 torch 后端设置精度；dtype 映射；``cdir=conf_data_dir``；
    2. 取 VdV/VVV/peram_dir；构造投影算子
       ``projector=(gamma(0)+gamma(4))/2``、g7、g5（均经 backend.asarray）；
    3. 初始化 acc：对每个 ch×('P0','P2') 建 float64 zero(NT,)；
    4. op_cfg 定义每通道的 (sink,src,vkind,gamma_val,gamma_name)，按
       channels 过滤；
    5. 双重循环 t_src in range(NT)、t_sink in range(NT)：
       a. 读 t_src 的 peram 片并 seq_peram；
       b. dt=(t_sink-t_src+NT)%NT；
       c. 对每个通道与动量 mi/tag ('P0'→0,'P2'→1)：
          - 若 vkind='VVV'：从 VVV[t_src,mi:mi+1] 取共轭为 v_src，
            VVV[t_sink,mi:mi+1] 为 v_sink；否则从 VdV 同样取；
          - val=_run_2pt(...)（float）；
          - acc[key][dt] += val / NT（源平均）；
       d. 每 12 个 t_src 或最后打印各通道 P0[0] 进度；
       e. del peram_t/peram_seq_t；
    6. 对 acc 每项写盘：``save_array(<cdir>/{key}_{conf_id}.npy, arr,
       logger)``——注意源码传入 .npy 基名，save_array 规范化后实际写为
       ``.h5``（同 stem 的 .h5 文件）；
    7. 日志输出每个键的 ``v[0]`` 值；返回 acc。

    Notes
    -----
    - **源平均**：外层循环所有 t_src、内层 t_sink，dt 取模 NT，最终每个
      dt 累积 NT 个源贡献再除以 NT；
    - 每个通道/动量的收缩调用次数 NT×NT×n_ch×2，是较昂贵的传统流程；
      高动量/源分辨需求请用 ``compute_2pt_for_config_multi``；
    - 输出 acc 是 numpy float64（由 _run_2pt 返回 float 累加而来）；
    - 文件保存路径源码为带 ``.npy`` 的 basename，但 save_array 会改写成
      ``.h5``；读取层（load_2pt/_load_any）能兼容两种扩展名；
    - ``pn`` 通道因 _run_2pt 中味守恒判断恒为 0；
    - 动量索引硬编码 P0→0、P2→1，依赖 compute_vertices_for_config 默认
      MOM_SINK_* 顺序为 [[0,0,0],[0,0,2]]；
    - g5/g7 在 torch 后端下经 backend.asarray 已是张量；_run_2pt 内部再
      注册到 GammaRegistry。
    """
    backend = get_backend()
    if get_backend_name() == 'torch':
        set_precision(precision)
    dtype = np.complex64 if precision == 'complex64' else np.complex128
    cdir = conf_data_dir(run_dir, conf_id)

    VdV = vertices['VdV']
    VVV = vertices['VVV']
    peram_dir = get_peram_dir(conf_id)

    projector = backend.asarray((gamma(0) + gamma(4)) / 2.0, dtype=dtype)
    g7 = backend.asarray(gamma(7), dtype=dtype)
    g5 = backend.asarray(gamma(5), dtype=dtype)

    acc = {f'corr_{ch}_{mom}': np.zeros(NT, dtype=np.float64)
           for ch in channels for mom in ('P0', 'P2')}
    op_cfg = {
        'pp':   (PP_SINK, PP_SRC, 'VVV', g7, 'gamma_7'),
        'pn':   (PN_SINK, PN_SRC, 'VVV', g7, 'gamma_7'),
        'pion': (PION_SINK, PION_SRC, 'VDV', g5, 'gamma_5'),
    }
    op_cfg = {ch: op_cfg[ch] for ch in channels}

    _info(logger, f"  2pt channels: {list(op_cfg.keys())} at P=(0,0,0),(0,0,2)")
    t_start = time.perf_counter()

    for t_src in range(NT):
        peram_cpu = readin_peram_time_slice(peram_dir, str(conf_id), t_src,
                                            NT, NEV)
        peram_t = backend.asarray(peram_cpu.astype(dtype))
        peram_seq_t = seq_peram(peram_t)

        for t_sink in range(NT):
            dt = (t_sink - t_src + NT) % NT
            for ch, (sink_op, src_op, vkind, gval, gname) in op_cfg.items():
                for mi, mom_tag in enumerate(('P0', 'P2')):
                    if vkind == 'VVV':
                        v_src = backend.asarray(
                            VVV[t_src, mi:mi + 1].conj(), dtype=dtype)
                        v_sink = backend.asarray(
                            VVV[t_sink, mi:mi + 1], dtype=dtype)
                    else:
                        v_src = backend.asarray(
                            VdV[t_src, mi:mi + 1].conj(), dtype=dtype)
                        v_sink = backend.asarray(
                            VdV[t_sink, mi:mi + 1], dtype=dtype)
                    val = _run_2pt(backend, sink_op, src_op,
                                   peram_t, peram_seq_t,
                                   t_src, t_sink, v_src, v_sink, vkind,
                                   gname, gval, projector)
                    acc[f'corr_{ch}_{mom_tag}'][dt] += val / NT

        if t_src % 12 == 0 or t_src == NT - 1:
            _info(logger, f"    t_src={t_src:3d}/{NT} "
                          f"elapsed={time.perf_counter()-t_start:.0f}s "
                          + " ".join(
                              f"{ch}0={acc[f'corr_{ch}_P0'][0]:.4e}"
                              for ch in channels))
        del peram_t, peram_seq_t

    for key, arr in acc.items():
        save_array(os.path.join(cdir, f'{key}_{conf_id}.npy'), arr, logger)
    _info(logger, f"  2pt saved: " + ", ".join(
        f"{k}={v[0]:.3e}" for k, v in acc.items()))
    return acc


def compute_2pt_for_config_multi(conf_id, run_dir, logger, vertices,
                                 momenta=((0, 0, 0), (0, 0, 2), (0, 0, 4)),
                                 precision=PRECISION,
                                 channels=('pp', 'pn', 'pion'),
                                 v_kind='VVV', strict_cache=None,
                                 recompute=False, source_resolved=False):
    """多动量 2pt（test9 胶子 TMD 物理链用）：按 (pz,py,px) 列表逐动量计算。

    momenta: 形如 [(pz,py,px), ...] 的动量列表（格点单位 2π/L）。
    输出键：单数字分量保持 corr_pp_P000/P200/P400；多位或负分量
    使用边界明确格式（如 corr_pp_P10_-2_0）。
    顶点由 compute_vertices_for_config 的 mom_sink_vdv/vvv 提供对应索引。

    目的
    ----
    通用多动量两点计算器：支持任一组 3 整数动量（顺序 [pz,py,px]）、
    可选源分辨输出 ``(NT, NT)``（source,dt）或源平均 ``(NT,)``、可选
    VVV/VDV 顶点、可选 strict canonical HDF5 缓存，是 test9/TMD 物理链
    2pt 的主实现；传统固定 P0/P2 亦可由它覆盖。

    参数
    ----
    conf_id : int or str
        组态编号。
    run_dir : str
        运行根目录（输出/缓存目录 ``data/conf{cid}/``）。
    logger : callable/logging.Logger/None
        日志目标。
    vertices : dict
        含 ``'VdV'`` 与 ``'VVV'`` 的顶点字典，形状与
        ``compute_vertices_for_config`` 对应（动量维须覆盖 len(momenta)）。
    momenta : sequence[[pz,py,px]], optional
        动量列表，默认 ((0,0,0),(0,0,2),(0,0,4))；标签由 ``_momentum_tag``
        生成（见上）。
    precision : {'complex64','complex128'}, optional
        精度；决定 dtype 并同步 torch 精度。
    channels : sequence[str], optional
        通道子集（'pp','pn','pion' 中任意；不校验去重，重复通道会覆盖同一
        acc 槽），默认全部三个。
    v_kind : {'VVV','VDV'}, optional
        指定使用 VVV（核子默认）或 VdV 顶点；任何非 'VVV' 值走 VdV 分支
        （注意源码未校验取值，仅 `if v_kind == 'VVV'`）。
    strict_cache : dict or None, optional
        strict 缓存 specs（``_tmd9._multi_2pt_cache_specs`` 输出），键为
        ``corr_{ch}_{tag}``，每项含 path/shape/dtype/contract；非 None 时
        先尝试全部命中读取，计算后再用 _strict_array 校验并附契约 attrs
        写盘。None 时使用旧式路径
        ``<cdir>/corr_{ch}_{tag}_{conf_id}.npy`` → save_array 改存 .h5。
    recompute : bool, optional
        为 True 跳过 strict 缓存读取强制重算；默认 False。
    source_resolved : bool, optional
        若为 True，输出 shape ``(NT, NT)``（[t_src, dt]）；否则 ``(NT,)``
        源平均（dt 累加 val/NT）。必须是 bool（或 np.bool_），否则
        ValueError。

    返回
    -------
    dict[str, numpy.ndarray]
        ``{corr_{ch}_{tag}: array}``：
        - source_resolved=False：float64 shape (NT,)（源码 acc 初始化
          float64，累加 np.real）；
        - source_resolved=True：float64 shape (NT,NT)（源码同样用
          np.zeros(..., dtype=np.float64) 初始化，写入 float 实部；
          尽管保留 dt 轴，**只存实部**；若需复数相位请用
          ``compute_2pt_polarizations_for_config_multi`` 或专门复数路径）。
        同时函数内最终校验源数组有限性/虚部残差（数学上极小的虚部会被
        tolerance 检查并可能抛错）。

    异常
    ----
    - ``ValueError``：source_resolved 非 bool；strict_cache keys 与 acc
      不一致；multi-2pt contraction 出现显著虚部残差（
      ``max|imag| > tolerance * max(1, max|real|)``，tolerance=1e-5 对
      complex64、1e-12 对 complex128）；_strict_array 契约不符；
    - ``KeyError``：channels 非法或 vertices 缺键、strict spec 缺字段；
    - 读取/收缩/保存异常。

    算法步骤
    --------
    1. 校验 source_resolved bool；
    2. 若 strict_cache 非 None 且 not recompute：``_load_strict_cache_mapping``
       全匹配则直接返回缓存；
    3. （torch）同步精度；dtype 映射；分配 acc（shape 依 source_resolved）；
    4. 构造 projector/g7/g5 与 op_cfg（通道→(sink,src,gval,gname)）；
    5. 双重循环 t_src/n t_sink：
       a. 读 t_src 的 peram 时间片 + seq_peram；
       b. dt 环形差；
       c. 每通道每动量：按 v_kind 从 VVV/VDV 取 v_src（共轭）与 v_sink；
          _run_2pt 得 val；
          d. 虚部残差检查：转 numpy（可能经 .detach/.cpu/.numpy 或 .get）；
             提取 real，若 |imag| > tol*max(1,max|real|) 抛 ValueError；
          e. 若 source_resolved：acc[key][t_src, dt] = real；否则
             acc[key][dt] += real / NT；
       d2. 每 12 个 t_src 或最后打印进度（sample_index=(0,0) 或 0）；
       e. del peram 临时；
    6. 若 strict_cache 非 None：核对 acc keys 与 strict_cache keys 相等；
       对每个数组 _strict_array 校验；
    7. 保存：strict None → 旧式 ``<cdir>/corr_{ch}_{tag}_{conf_id}.npy``
       （save_array 实际写同名 .h5）；strict 非 None → spec['path'] +
       _strict_contract_attrs；
    8. 日志输出各键 [sample_index] 值；返回 acc。

    Notes
    -----
    - acc dtype 始终 float64 且写入时只存 real（``np.real``），不保留复数
      相位；需要复数的源分辨结果请调用
      ``compute_2pt_polarizations_for_config_multi``；
    - 实部残差检查使用 val_array；当前 ``_run_2pt`` 返回 Python float，
      因此 ``np.iscomplexobj(val_array)`` 为 False，该检查当前不会触发，
      属于为未来可能返回复数结果预留的防御性代码；
    - 默认 momenta 三个（P000/P200/P400），标签为紧凑/下划线混合；
    - 顶点动量索引 mi 直接按 momenta 顺序；要求 vertices 动量列表与
      momenta 完全一致（compute_vertices_for_config 用同一 momenta 调用）；
    - v_kind 未做严格校验（如传小写 'vvv' 会走 VdV 分支，可能引发形状错）；
    - strict cache 命中要求所有 key 全部匹配，否则全部重算；
    - 文件命名与 legacy 2pt 一致（corr_{ch}_{tag}）；source_resolved=False
      输出 (NT,) 源平均，与 legacy 同形；source_resolved=True 输出 (NT,NT)
      但只保存实部。
    """
    if not isinstance(source_resolved, (bool, np.bool_)):
        raise ValueError("source_resolved 必须是布尔值")
    source_resolved = bool(source_resolved)
    if strict_cache is not None and not recompute:
        cached = _load_strict_cache_mapping(strict_cache, logger)
        if cached is not None:
            _info(logger, f"  conf={conf_id}: loaded strict cached multi-2pt "
                          f"({len(cached)} artifacts)")
            return cached

    backend = get_backend()
    if get_backend_name() == 'torch':
        set_precision(precision)
    dtype = np.complex64 if precision == 'complex64' else np.complex128
    cdir = conf_data_dir(run_dir, conf_id)

    VdV = vertices['VdV']
    VVV = vertices['VVV']
    peram_dir = get_peram_dir(conf_id)
    n_mom = len(momenta)
    tags = [_momentum_tag(momentum) for momentum in momenta]

    projector = backend.asarray((gamma(0) + gamma(4)) / 2.0, dtype=dtype)
    g7 = backend.asarray(gamma(7), dtype=dtype)
    g5 = backend.asarray(gamma(5), dtype=dtype)

    op_cfg = {
        'pp':   (PP_SINK, PP_SRC, g7, 'gamma_7'),
        'pn':   (PN_SINK, PN_SRC, g7, 'gamma_7'),
        'pion': (PION_SINK, PION_SRC, g5, 'gamma_5'),
    }
    op_cfg = {ch: op_cfg[ch] for ch in channels}

    output_shape = (NT, NT) if source_resolved else (NT,)
    acc = {f'corr_{ch}_{tag}': np.zeros(output_shape, dtype=np.float64)
           for ch in channels for tag in tags}
    _info(logger, f"  2pt multi: channels={list(op_cfg.keys())}, "
                  f"momenta={list(momenta)}, v_kind={v_kind}")
    t_start = time.perf_counter()

    for t_src in range(NT):
        peram_cpu = readin_peram_time_slice(peram_dir, str(conf_id), t_src,
                                            NT, NEV)
        peram_t = backend.asarray(peram_cpu.astype(dtype))
        peram_seq_t = seq_peram(peram_t)

        for t_sink in range(NT):
            dt = (t_sink - t_src + NT) % NT
            for ch, (sink_op, src_op, gval, gname) in op_cfg.items():
                for mi in range(n_mom):
                    tag = tags[mi]
                    if v_kind == 'VVV':
                        v_src = backend.asarray(
                            VVV[t_src, mi:mi + 1].conj(), dtype=dtype)
                        v_sink = backend.asarray(
                            VVV[t_sink, mi:mi + 1], dtype=dtype)
                    else:
                        v_src = backend.asarray(
                            VdV[t_src, mi:mi + 1].conj(), dtype=dtype)
                        v_sink = backend.asarray(
                            VdV[t_sink, mi:mi + 1], dtype=dtype)
                    val = _run_2pt(backend, sink_op, src_op,
                                   peram_t, peram_seq_t,
                                   t_src, t_sink, v_src, v_sink, v_kind,
                                   gname, gval, projector)
                    val_value = val
                    if hasattr(val_value, 'detach'):
                        val_value = val_value.detach().cpu().numpy()
                    elif hasattr(val_value, 'get') and callable(val_value.get):
                        val_value = val_value.get()
                    val_array = np.asarray(val_value)
                    if np.iscomplexobj(val_array):
                        imaginary = float(np.max(np.abs(val_array.imag)))
                        scale = max(1.0, float(np.max(np.abs(val_array.real))))
                        tolerance = (
                            1e-5 if val_array.dtype == np.dtype('complex64')
                            else 1e-12)
                        if imaginary > tolerance * scale:
                            raise ValueError(
                                "multi-2pt contraction has a material imaginary residual")
                    val_real = float(np.real(val_array))
                    if source_resolved:
                        # First axis is the nucleon source, second is the
                        # source-sink separation.  This preserves the source
                        # covariance needed by the disconnected estimator.
                        acc[f'corr_{ch}_{tag}'][t_src, dt] = val_real
                    else:
                        acc[f'corr_{ch}_{tag}'][dt] += val_real / NT

        if t_src % 12 == 0 or t_src == NT - 1:
            sample_index = (0, 0) if source_resolved else 0
            progress = " ".join(
                f"{ch}{tags[0]}="
                f"{acc[f'corr_{ch}_{tags[0]}'][sample_index]:.4e}"
                for ch in channels)
            _info(logger, f"    t_src={t_src:3d}/{NT} "
                          f"elapsed={time.perf_counter()-t_start:.0f}s "
                          + progress)
        del peram_t, peram_seq_t

    if strict_cache is not None:
        if set(acc) != set(strict_cache):
            raise ValueError(
                "multi-2pt strict cache keys 与计算输出不一致")
        acc = {
            key: _strict_array(array, key, strict_cache[key])
            for key, array in acc.items()
        }

    for key, arr in acc.items():
        if strict_cache is None:
            save_array(
                os.path.join(cdir, f'{key}_{conf_id}.npy'), arr, logger)
        else:
            spec = strict_cache[key]
            save_array(
                spec['path'], arr, logger,
                attrs=_strict_contract_attrs(spec['contract']))
    _info(logger, f"  2pt multi saved: " + ", ".join(
        f"{k}={v[(0, 0) if source_resolved else 0]:.3e}"
        for k, v in acc.items()))
    return acc


def _2pt_all_present(cdir, conf_id, channels):
    """仅当每个 2pt 产物满足精确 float64/schema 契约才命中。

    目的
    ----
    断点续跑的快速组态级判定：对 channels 中每个通道分别检查 P0 与 P2 两个
    动量产物；只有**全部**通过 ``_load_exact_cache_array`` 的严格校验
    （文件存在、h5 顶层仅 data（若 h5）或旧 npy、shape==(NT,)、
    dtype==float64、全部有限）才返回 True，否则返回 False（触发重算）。

    参数
    ----
    cdir : str
        组态数据目录（``<run_dir>/data/conf{cid}``）。
    conf_id : int or str
        组态编号，用于拼基文件名 ``corr_{ch}_{mom}_{conf_id}``。
    channels : iterable[str]
        通道序列（如 ('pp','pn','pion')）；逐个检查 P0 与 P2，遇第一个失败
        立即返回 False（短路）。

    返回
    ----
    bool
        True 表示全部 2pt 产物严格命中缓存；False 表示至少一个缺失/不匹配。

    异常
    ----
    本函数不抛读取异常（_load_exact_cache_array 内部捕获并返回 None）；
    但若 channels 含不可哈希/格式异常对象在 f-string 时可能抛异常。

    Notes
    -----
    - 只检查传统 legacy 2pt 命名 ``corr_{ch}_{P0|P2}_{cid}``（stem 不含扩展
      名，内部同时探测 .h5/.npy）；不检查源分辨多动量或 strict canon 缓存；
    - 判定规则与写端一致：若之前计算产物为 complex、shape 非 (NT,)、含
      NaN 或只写了一半，将判为不命中并重算；
    - 若 channels 为空，循环不执行直接返回 True（vacuous true）——调用方
      需保证 channels 非空；
    - 文件候选：h5 优先；若同时存在损坏 h5 与完好 npy，判定以 h5 为失败
      来源，不会回退 npy（_load_exact_cache_array 行为），确保严格。
    """
    for ch in channels:
        for mom in ('P0', 'P2'):
            base = os.path.join(cdir, f'corr_{ch}_{mom}_{conf_id}')
            arr, _reason = _load_exact_cache_array(
                base, (NT,), np.float64)
            if arr is None:
                return False
    return True


def step_2pt(config, run_dir, logger, progress=None):
    """阶段调度：多组态源平均 2pt 计算，支持组态级断点续跑。

    目的
    ----
    ``run_pipeline`` 的 ``2pt`` 步骤入口：逐组态判断是否已有完整且严格
    匹配的 legacy 2pt 缓存（``_2pt_all_present``）；命中则跳过该组态节省
    数小时 GPU 工作，否则加载（或读取/重算）顶点并调用
    ``compute_2pt_for_config`` 计算 pp/pn/pion 的 P0/P2 关联函数；全程计时、
    清理显存并更新进度日志。

    参数
    ----
    config : dict
        管线配置，必需键 ``conf_ids``、``precision``；可选：
        - ``backend``（默认 ``'cupy'``）、``device``；
        - ``channels``（默认 ``('pp','pn','pion')``）；
        - ``recompute_2pt``（bool，默认 False；为 True 时强制重算）。
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None
        日志目标。
    progress : ProgressLog or None, optional
        组态级进度/ETA 记录器。

    返回
    ----
    None（产物写盘；无返回值）。

    异常
    ----
    - ``set_backend`` 的 ImportError/ValueError；
    - ``_load_vertices_one`` 的文件读取/格式错误（触发计算时）；
    - ``compute_2pt_for_config`` 的 peram/收缩/保存异常；
    - progress/logger 异常。

    关键步骤与断点续跑逻辑
    ----------------------
    1. 按 config 设置后端；
    2. 读取 channels 与 recompute_2pt；n_hit 计数命中的组态数；
    3. for cid in config['conf_ids']：
       a. started=perf_counter()；打印组态标题；
       b. **断点续跑**：若 not recompute 且
          ``_2pt_all_present(conf_data_dir(run_dir,cid), cid, channels)`` 为
          True → 打印“2pt 缓存命中，跳过（recompute_2pt=True 强制重算）”，
          n_hit += 1，记录该组态阶段完成（耗时含命中判定），continue；
            说明：vertex/OPE 缓存由 pyqcd 内部处理，而 2pt 级此前无缓存，
            此法弥补服务器长跑中断后的重跑代价（日志注释）；
       c. 否则 ``_load_vertices_one(run_dir,cid)`` 加载 VdV/VVV（旧式
          ``VdV_mom_{cid}``/``VVV_mom_{cid}`` 缓存，不存在会抛错，不会自动
          重算顶点——需 ensure vertex 步骤先跑）；
       d. ``_timer("  2pt conf=<cid>", logger, compute_2pt_for_config, cid,
          run_dir, logger, verts, config['precision'], channels)``；
       e. `del verts`；``free_gpu_memory()``；
       f. ``_record_stage_completion(progress,'2pt',cid,started)``；
    4. 若 n_hit == len(conf_ids) 且 n_hit>0：日志汇总全部缓存命中。

    Notes
    -----
    - 断点续跑是**组态级**：只要某组态 2pt 全部产物严格匹配就直接跳过该
      组态（即使 vertices 尚未加载，也不加载）；
    - 不自动补算顶点；若顶点缓存缺失而 2pt 未命中，_load_vertices_one 会
      抛 FileNotFoundError，需先运行 vertex 步骤；
    - ``recompute_2pt=True`` 会绕过跳过判定并重算（并覆盖已有产物）；
    - 若 channels 在 config 中为空，_2pt_all_present 恒 True → 所有组态被
      当作缓存命中跳过（实际什么也不做）；通常 config 默认非空；
    - 命中也会调用 ``_record_stage_completion``，进度记录该组态完成但耗时
      很短；
    - 日志注释说明此机制来自 data/from-logs/logs/test8 的整合。
    """
    set_backend(config.get('backend', 'cupy'),
                device=config.get('device'))
    channels = config.get('channels', ('pp', 'pn', 'pion'))
    recompute = config.get('recompute_2pt', False)
    n_hit = 0
    for cid in config['conf_ids']:
        started = time.perf_counter()
        _info(logger, f"\n─── 2pt: conf {cid} ───")
        # 断点续跑（整合 data/from-logs/logs/test8）：该组态 corr_{ch}_{P0,P2} 全存在则跳过
        # （vertex/OPE 缓存由 pyqcd 内部处理，2pt 级此前缺失——服务器长跑
        #   中断后重跑可跳过已完成组态，节省数小时）
        if not recompute and _2pt_all_present(
                conf_data_dir(run_dir, cid), cid, channels):
            _info(logger, f"  conf={cid}: 2pt 缓存命中，跳过"
                          "（recompute_2pt=True 强制重算）")
            n_hit += 1
            _record_stage_completion(progress, '2pt', cid, started)
            continue
        verts = _load_vertices_one(run_dir, cid)
        _timer(f"  2pt conf={cid}", logger, compute_2pt_for_config,
               cid, run_dir, logger, verts, config['precision'],
               channels)
        del verts
        free_gpu_memory()
        _record_stage_completion(progress, '2pt', cid, started)
    if n_hit == len(config['conf_ids']) and n_hit > 0:
        _info(logger, f"2pt 全部缓存命中（{n_hit}/{n_hit}），无需重算")


def _run_3pt(backend, sink_op, src_op, curr_op, PR, VR, GR, Vindex, Gindex):
    """执行一次三点 Wick 收缩（``Oindex='GM'``）并返回 (4,) 复数向量。

    目的
    ----
    在已由调用方组装好 PR（传播子注册表）/VR（顶点注册表）/GR（γ 矩阵
    注册表）的基础上，调用 ``dynamic_contraction`` 对三元算符
    ``(sink_op, src_op, curr_op)`` 做 3pt 收缩，抽取形状 ``(4,1)`` 的
    ``GM`` 指标结果并压成 shape ``(4,)`` 返回（4 对应 gamma_mu 四个分量）。

    参数
    ----
    backend : module
        当前后端对象；本函数当前未直接使用（保留签名统一）。
    sink_op, src_op, curr_op : list[str]
        汇强子、源强子、插入流算符 DSL（如 PJN_SINK/PJN_SRC/PJN_CURR 或
        PION3_*）。
    PR : PeramRegistry
        已注册 light 传播子时间槽（tsink/tsrc/tcur0 等组合）的注册表。
    VR : VRegistry
        已注册 VVV_0/VDV_0 顶点于 'tsrc'/'tsink'/'tcur0' 的注册表。
    GR : GammaRegistry
        已注册 gamma_7/gamma_5/gamma_mu/Projector 的 γ 注册表。
    Vindex : sequence[str]
        顶点指标列表（如 ['M','M','M']），转 list 传入。
    Gindex : sequence[str]
        γ 矩阵指标列表（如 ['', 'G', '']），决定 Oindex 中 G 的位置。

    返回
    ----
    numpy.ndarray
        形状 ``(4,)``（取自 calculate_all() shape (4,1) 的 [:,0]），
        dtype 通常 complex128（_contraction_array 转 numpy 后）；代表四个
        γ_mu 插入的 3pt 收缩值（可能保留相位/复数）。

    异常
    ----
    - ``ValueError``：_contraction_array 发现 shape 不是 (4,1)；
    - dynamic_contraction/注册表 KeyError/形状/后端错误向上传播。

    Notes
    -----
    - 固定 ``Cpt='3pt'``、``use_equivalence=False``、``ignore_dis=False``、
      ``Projection=True``、``Oindex='GM'``、verbose=False；
    - 返回复数数组（不取 real）；上游 compute_3pt_for_config 在累加时取
      ``np.real(vn)/NT``；
    - 4 个分量由 Vindex/Gindex 的 'G' 槽（gamma_mu）产生；调用方传入的
      gmu 为 [gamma(1),gamma(2),gamma(3),gamma(4)] 四个分量。
    """
    dc = dynamic_contraction(
        [(sink_op, src_op, curr_op)],
        peram_registry=PR, v_registry=VR, gamma_registry=GR,
        Cpt='3pt', Vindex=list(Vindex), Gindex=list(Gindex),
        use_equivalence=False, ignore_dis=False,
        Projection=True, Oindex='GM', verbose=False)
    value = _contraction_array(
        dc.calculate_all(), (4, 1), "3pt Oindex='GM'")
    return value[:, 0]


def compute_3pt_for_config(conf_id, run_dir, logger, vertices,
                           precision=PRECISION, t_sep=T_SEP):
    """计算某组态的 PJN 三点关联函数（质子/pion，P0/P2，四 γ_mu 分量）。

    目的
    ----
    对每个源时间 t_src 与 sink 时间 t_sink=(t_src+t_sep)%NT，沿插入流
    τ=0..t_sep 遍历，在 t_cur=(t_src+τ)%NT 处组装 3pt 传播子槽与顶点，
    计算质子与 pion 的 γ_mu 三点函数（4 分量）并做全时间源平均，最终得到
    ``proton_{P0,P2}``/``pion_{P0,P2}`` 四个 (Ntau, 4) 实数数组并保存。

    参数
    ----
    conf_id : int or str
        组态编号。
    run_dir : str
        运行根目录；输出到 ``<run_dir>/data/conf{cid}/``。
    logger : callable/logging.Logger/None
        日志目标。
    vertices : dict
        含 ``'VdV'`` 与 ``'VVV'``，动量维至少 2（P0/P2）。
    precision : {'complex64','complex128'}, optional
        计算精度（默认 PRECISION）；torch 后端同步。
    t_sep : int, optional
        源汇时间间隔（默认 T_SEP=12）；Ntau=t_sep+1。

    返回
    -------
    dict[str, numpy.ndarray]
        键为 ``proton_P0``、``proton_P2``、``pion_P0``、``pion_P2``；
        每个值 shape ``(Ntau, 4)``、dtype float64（实部源平均结果）。
        注意保存文件名是 ``{key}_3pt_{conf_id}.npy``（save_array→.h5）。

    异常
    ----
    - peram 文件读取/reshape 错误；
    - 动态收缩/注册表 KeyError/形状错误；
    - 保存 OSError；
    - vertices 缺键或动量维不足 2。

    关键步骤
    --------
    1. （torch）同步精度；dtype 映射；Ntau=t_sep+1；
    2. 取 VdV/VVV/peram_dir；构造投影算子 projector、gamma_mu 四分量数组
       gmu=[γ1,γ2,γ3,γ4]、g7、g5（均后端张量）；
    3. acc 初始化：对 had in ('proton','pion')、mom in ('P0','P2') 建
       zero((Ntau,4), float64)；
    4. 创建 peram_cache=OrderedDict；循环 t_src in range(NT)：
       a. t_sink=(t_src+t_sep)%NT；
       b. 计算 need_times = 排序去重的 {t_src, t_sink} ∪ {(t_src+τ)%NT
          for τ in range(Ntau)}；
       c. ``_load_peram_set(..., cache=peram_cache)`` 增量加载，取
          p_src,p_srcS = pc[t_src]；p_snk,p_snkS = pc[t_sink]；
       d. 对 τ in range(Ntau)：
          - t_cur=(t_src+τ)%NT；p_cur,p_curS = pc[t_cur]；
          - 建 PR 并注册 12 个 light 传播子槽：
            (tsink,tsrc)←p_src[t_sink]、(tcur0,tsrc)←p_src[t_cur]、
            (tsrc,tsrc)←p_src[t_src]、(tsink,tcur0)←p_cur[t_sink]、
            (tcur0,tcur0)←p_cur[t_cur]、(tsrc,tcur0)←p_cur[t_src]、
            (tcur0,tsink)←p_snk[t_cur]、(tsink,tsink)←p_snk[t_sink]、
            (tsrc,tsink)←p_srcS[t_sink]、(tsrc,tcur0)←p_srcS[t_cur]、
            (tcur0,tsink)←p_curS[t_sink]、(tsink,tcur0)←p_snkS[t_cur]；
          - 建 GRp（gamma_7、gamma_mu、Projector）与 GRpi（gamma_5、
            gamma_mu、Projector）；
          - 质子通道：对 mi/tag in (('P0',0),('P2',1))：建 VR 注册
            VVV_0 的 tsrc（VVV[t_src,mi:mi+1].conj()）、tcur0
            （VdV[t_cur,mi:mi+1]）、tsink（VVV[t_sink,mi:mi+1]）；调
            ``_run_3pt(..., PJN_SINK, PJN_SRC, PJN_CURR, PR, VR, GRp,
            ['M','M','M'], ['','G',''])`` → 取 real / NT 累加到
            ``acc[f'proton_{tag}'][τ]``；
          - pion 通道：对 mi/tag in (('P0',0),('P2',1))：建 VR 注册
            VDV_0 的 tsrc（VdV[t_src,mi:mi+1].conj()）、tcur0
            （VdV[t_cur,mi:mi+1]）、tsink（VdV[t_sink,mi:mi+1]）；调
            ``_run_3pt(..., PION3_*, PR, VR, GRpi, ['M','M','M'],
            ['','G',''])`` → real/NT 累加到 ``acc[f'pion_{tag}'][τ]``；
          - del p_cur,p_curS；
       e. 每 12 个 t_src 或最后打印进度（含 proton_P0[0,3]/pion_P0[0,3]）；
       f. del p_src,p_snk,p_srcS,p_snkS；
    5. 对 acc 每键 save_array(``<cdir>/{key}_3pt_{conf_id}.npy``, ...)（实际
       写 .h5）；日志输出各键 ``v[0,3]``；返回 acc。

    Notes
    -----
    - **时间平均**：外层 NT 个源、每个源 Ntau 个 τ；acc 累加 real/NT，
      即每个 τ 取全 NT 源时间平均；输出 float64 (Ntau,4)；
    - PR 注册 12 个槽对应三种插入子位置（tsink/tsrc/tcur0）组合和
      peram（p[.]）与 seq_peram（pS[.]）的搭配，供算符 DSL 的缩并引用；
      具体槽顺序/配对必须与动态收缩的引力/序列化规则一致，改动需谨慎；
    - 质子用 VVV+VdV 混合：源/汇 VVV（共轭/正），插入处 VdV；pion 三点
      全部用 VdV（源/插入/汇），流算符为 PION3_CURR（gamma_mu）；
    - 每个 t_src 需要 t_sep+1 个中间时间片（t_src..t_src+t_sep 模 NT）+
      汇片；peram_cache 用 OrderedDict 跨 t_src 复用，减少磁盘读；
    - 所有数组都是后端张量（VdV/VVV 已在 compute_vertices_for_config 返回
      CPU numpy，这里每次切片 asarray 到后端）；
    - t_sink 与 t_sep 不要求 t_sink>t_src（模 NT 环绕）；没有边界符号翻转
      （源码中 3pt 仅通过 Projector 注册施加 P+ 投影，无额外边界符号翻转）；
    - 保存文件命名带 3pt；不含 4pt（pjnnjnp 单独命名）。
    """
    backend = get_backend()
    if get_backend_name() == 'torch':
        set_precision(precision)
    dtype = np.complex64 if precision == 'complex64' else np.complex128
    cdir = conf_data_dir(run_dir, conf_id)
    Ntau = t_sep + 1

    VdV = vertices['VdV']; VVV = vertices['VVV']
    peram_dir = get_peram_dir(conf_id)

    projector = backend.asarray((gamma(0) + gamma(4)) / 2.0, dtype=dtype)
    gmu = backend.asarray([gamma(1), gamma(2), gamma(3), gamma(4)],
                          dtype=dtype)
    g7 = backend.asarray(gamma(7), dtype=dtype)
    g5 = backend.asarray(gamma(5), dtype=dtype)

    acc = {f'{had}_{mom}': np.zeros((Ntau, 4), dtype=np.float64)
           for had in ('proton', 'pion') for mom in ('P0', 'P2')}

    _info(logger, f"  3pt PJN: t_sep={t_sep}, Ntau={Ntau}, gamma_mu=4 components")
    t_start = time.perf_counter()

    peram_cache = OrderedDict()
    for t_src in range(NT):
        t_sink = (t_src + t_sep) % NT
        need_times = sorted(set([t_src, t_sink] + [(t_src + tau) % NT
                                                   for tau in range(Ntau)]))
        pc = _load_peram_set(backend, peram_dir, str(conf_id), need_times,
                             dtype, cache=peram_cache)
        p_src, p_srcS = pc[t_src]
        p_snk, p_snkS = pc[t_sink]

        for tau in range(Ntau):
            t_cur = (t_src + tau) % NT
            p_cur, p_curS = pc[t_cur]

            PR = PeramRegistry()
            PR.register('light', ('tsink', 'tsrc'), p_src[t_sink])
            PR.register('light', ('tcur0', 'tsrc'), p_src[t_cur])
            PR.register('light', ('tsrc', 'tsrc'),  p_src[t_src])
            PR.register('light', ('tsink', 'tcur0'), p_cur[t_sink])
            PR.register('light', ('tcur0', 'tcur0'), p_cur[t_cur])
            PR.register('light', ('tsrc', 'tcur0'),  p_cur[t_src])
            PR.register('light', ('tcur0', 'tsink'), p_snk[t_cur])
            PR.register('light', ('tsink', 'tsink'), p_snk[t_sink])
            PR.register('light', ('tsrc', 'tsink'),  p_srcS[t_sink])
            PR.register('light', ('tsrc', 'tcur0'),  p_srcS[t_cur])
            PR.register('light', ('tcur0', 'tsink'), p_curS[t_sink])
            PR.register('light', ('tsink', 'tcur0'), p_snkS[t_cur])

            GRp = GammaRegistry()
            GRp.register('gamma_7', g7)
            GRp.register('gamma_mu', gmu)
            GRp.register('Projector', (projector, projector))
            GRpi = GammaRegistry()
            GRpi.register('gamma_5', g5)
            GRpi.register('gamma_mu', gmu)
            GRpi.register('Projector', (projector, projector))

            for mi, mom_tag in enumerate(('P0', 'P2')):
                VR = VRegistry()
                VR.register('VVV_0', 'tsrc',
                            backend.asarray(VVV[t_src, mi:mi + 1].conj(), dtype=dtype))
                VR.register('VDV_0', 'tcur0',
                            backend.asarray(VdV[t_cur, mi:mi + 1], dtype=dtype))
                VR.register('VVV_0', 'tsink',
                            backend.asarray(VVV[t_sink, mi:mi + 1], dtype=dtype))
                vn = _run_3pt(backend, PJN_SINK, PJN_SRC, PJN_CURR,
                              PR, VR, GRp, ['M', 'M', 'M'], ['', 'G', ''])
                acc[f'proton_{mom_tag}'][tau] += np.real(vn) / NT

            for mi, mom_tag in enumerate(('P0', 'P2')):
                VR = VRegistry()
                VR.register('VDV_0', 'tsrc',
                            backend.asarray(VdV[t_src, mi:mi + 1].conj(), dtype=dtype))
                VR.register('VDV_0', 'tcur0',
                            backend.asarray(VdV[t_cur, mi:mi + 1], dtype=dtype))
                VR.register('VDV_0', 'tsink',
                            backend.asarray(VdV[t_sink, mi:mi + 1], dtype=dtype))
                vn = _run_3pt(backend, PION3_SINK, PION3_SRC, PION3_CURR,
                              PR, VR, GRpi, ['M', 'M', 'M'], ['', 'G', ''])
                acc[f'pion_{mom_tag}'][tau] += np.real(vn) / NT

            del p_cur, p_curS

        if t_src % 12 == 0 or t_src == NT - 1:
            _info(logger, f"    t_src={t_src:3d}/{NT} "
                          f"elapsed={time.perf_counter()-t_start:.0f}s "
                          f"protP0[0,3]={acc['proton_P0'][0,3]:.3e} "
                          f"piP0[0,3]={acc['pion_P0'][0,3]:.3e}")
        del p_src, p_snk, p_srcS, p_snkS

    for key, arr in acc.items():
        save_array(os.path.join(cdir, f'{key}_3pt_{conf_id}.npy'), arr, logger)
    _info(logger, f"  3pt saved: " + ", ".join(
        f"{k}={v[0,3]:.3e}" for k, v in acc.items()))
    return acc


def step_3pt(config, run_dir, logger, progress=None):
    """阶段调度：逐组态计算 PJN 三点关联函数（含量子计时/显存清理）。

    目的
    ----
    ``run_pipeline`` 的 ``3pt`` 步骤入口：设置后端后对 config 的全部组态
    依次加载顶点（``_load_vertices_one``）、调用
    ``compute_3pt_for_config`` 计算 PJN（质子/pion P0/P2）三点函数并写盘；
    每完成一组态清理 GPU 内存并更新阶段进度。

    参数
    ----
    config : dict
        管线配置，必需 ``conf_ids``、``precision``；可选：
        - ``backend``（默认 ``'cupy'``）、``device``；
        - ``t_sep``（默认 ``T_SEP``=12）。
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None
        日志目标。
    progress : ProgressLog or None, optional
        阶段进度记录器。

    返回
    ----
    None（结果落盘）。

    异常
    ----
    - ``set_backend`` 后端不可用异常；
    - ``_load_vertices_one`` 缺顶点缓存（FileNotFoundError 等）；
    - ``compute_3pt_for_config`` 的 peram/收缩/保存异常；
    - logger/progress 异常。

    关键步骤
    --------
    1. 设置后端；
    2. for cid in config['conf_ids']：
       a. started 计时；打印 ``3pt PJN`` 组态标题；
       b. ``verts = _load_vertices_one(run_dir, cid)``（读 VdV/VVV 旧式缓存，
          若不存在则抛错，不会自动重算）；
       c. ``_timer("  3pt conf=<cid>", logger, compute_3pt_for_config, cid,
          run_dir, logger, verts, config['precision'],
          config.get('t_sep', T_SEP))``（返回被 _timer 接收但不使用）；
       d. `del verts`；``free_gpu_memory()``；
       e. ``_record_stage_completion(progress,'3pt',cid,started)``。

    Notes
    -----
    - 无 3pt 缓存/断点续跑逻辑：每次都会重算并覆盖 ``*_3pt_*.h5``（若需
      跳过已完成组态请由调用方裁剪 conf_ids 或自行加缓存）；
    - 必须已有 vertex 步骤产物（``VdV_mom_{cid}.h5``/``VVV_mom_{cid}.h5``），
      否则加载失败；多动量顶点缓存（含动量指纹命名的旧式文件）也可能兼容
      （_load_vertices_one 读的是固定 ``_mom_`` 名，若是自定义动量请直接
      调 compute_3pt_for_config 传 vertices）；
    - 传入 compute 的 t_sep 可被 config['t_sep'] 覆盖。
    """
    set_backend(config.get('backend', 'cupy'),
                device=config.get('device'))
    for cid in config['conf_ids']:
        started = time.perf_counter()
        _info(logger, f"\n─── 3pt PJN: conf {cid} ───")
        verts = _load_vertices_one(run_dir, cid)
        _timer(f"  3pt conf={cid}", logger, compute_3pt_for_config,
               cid, run_dir, logger, verts, config['precision'],
               config.get('t_sep', T_SEP))
        del verts
        free_gpu_memory()
        _record_stage_completion(progress, '3pt', cid, started)


def compute_4pt_for_config(conf_id, run_dir, logger, vertices,
                           precision=PRECISION, t_sep=FOURPT_TSEP,
                           nev1=FOURPT_NEV1, momenta=FOURPT_MOM,
                           src_step=FOURPT_SRC_STEP):
    """计算某组态的 PJNNJNp 四点关联函数（多动量、按源步长采样）。

    目的
    ----
    在两核子算符（质子 + π/反质子相关）的四点插入结构中，对 t_src 按
    ``src_step`` 稀疏采样、t_sink=t_src+t_sep、τ=0..t_sep 逐点构造 4 个
    传播子槽与 VVV/VDV 顶点，调用 dynamic_contraction（Cpt='3pt' 引擎，
    四条 peram 线路，Oindex='GM' 四 γ 分量）计算四点收缩，取实部并按采样
    源数平均，输出 shape ``(Ntau, N_mom, 4)`` float64 数组并保存。

    参数
    ----
    conf_id : int or str
        组态编号。
    run_dir : str
        运行根目录；输出 ``<run_dir>/data/conf{cid}/pjnnjnp_4pt_{cid}.h5``。
    logger : callable/logging.Logger/None
        日志目标。
    vertices : dict
        ``{'VdV','VVV'}`；函数对 VVV 取 ``[:, :mi+1, :nev1,:nev1,:nev1]``、
        对 VdV 取 ``[:, :mi+1, :nev1,:nev1]``，因此传入顶点需至少覆盖
        len(momenta) 个动量及 nev1 个模。
    precision : {'complex64','complex128'}, optional
        计算精度（默认全局 PRECISION）。
    t_sep : int, optional
        源汇间隔（默认 FOURPT_TSEP=6）；Ntau=t_sep+1。
    nev1 : int, optional
        4pt 使用的本征模截断数（默认 FOURPT_NEV1=60）；同时传给
        ``_load_peram_set(..., nev1=nev1)`` 并截断顶点。
    momenta : sequence[int], optional
        动量索引列表（默认 FOURPT_MOM=[0]）；源码直接把每个 mi 当作 VdV/VVV
        的动量轴索引（``mi:mi+1``），因此这里实际是**顶点动量索引**（格点
        整数列表意义下：0 表示索引 0），输出按该列表顺序存 N_mom 轴。
    src_step : int, optional
        源时间采样步长（默认 FOURPT_SRC_STEP=2）；sources=range(0,NT,src_step)。

    返回
    -------
    numpy.ndarray
        shape ``(Ntau, len(momenta), 4)``、dtype float64 的四点关联函数
        （各采样源实时平均：acc[τ,imi] += real(value[:,0])/nsrc）。

    异常
    ----
    - peram 缺失 Nt/nev1 下读取/reshape 错误；_load_peram_set 的 FileNotFound；
    - dynamic_contraction 的 KeyError/形状/后端异常；
    - _contraction_array 发现 shape != (4,1)；
    - OSError 保存失败；
    - ``src_step<=0`` 时 range 抛 ValueError。

    算法步骤
    --------
    1. （torch）同步精度；dtype 映射；Ntau=t_sep+1；N_mom=len(momenta)；
       sources=list(range(0,NT,src_step))；
    2. 取 VdV/VVV/peram_dir；投影子 projector=g(0)+g(4)/2；gmu四分量、g7、
       g5 后端张量；
    3. acc = zeros((Ntau, N_mom, 4), float64)；nsrc=len(sources)；
    4. for t_src in sources：
       a. t_sink=(t_src+t_sep)%NT；
       b. need_times = {t_src,t_sink}∪{(t_src+τ)%NT for τ in 0..t_sep}；
       c. ``_load_peram_set(..., nev1=nev1, cache=peram_cache)``；
          p_src,p_srcS=pc[t_src]；p_snk,p_snkS=pc[t_sink]；
       d. for τ in range(Ntau):
          - t_cur=(t_src+τ)%NT；p_cur,p_curS=pc[t_cur]；
          - 建 PR 注册 12 槽（与 3pt 相同的 peram/seqperam 槽组合）；
          - GR 注册 gamma_7、gamma_5、gamma_mu、Projector；
          - for imi,mi in enumerate(momenta)：
            * 建 VR 注册 VVV_0('tsink'←VVV[t_sink,mi].截断 nev1)、
              VDV_0('tcur0'←VdV[t_cur,mi].截断)、VVV_0('tsrc'←VVV[t_src,mi].conj()),
              VDV_0('tsrc'←VdV[t_src,mi].conj())；
            * dynamic_contraction([(PJNNJNP_SINK,PJNNJNP_SRC,
              PJNNJNP_CURR)], Cpt='3pt', Vindex=['M','M','M','M'],
              Gindex=['','G','',''], ... Oindex='GM')；
            * r=calculate_all(); value=_contraction_array(r,(4,1),...);
              acc[τ,imi] += np.real(value[:,0]) / nsrc；
          - del p_cur,p_curS；
       e. 每 12 个源（相对首个源）或最后打印进度（acc[0,0,3] 样本）；
       f. del p_src,p_snk,p_srcS,p_snkS；
    5. save_array(``<cdir>/pjnnjnp_4pt_{conf_id}.npy``, acc, logger)（实际
       save_array 规范化为 .h5）；日志打印 shape；返回 acc。

    Notes
    -----
    - 四点算符为 ``PJNNJNp``（四夸克/PJNN 结构）；收缩仍使用 Cpt='3pt'
      引擎的通用动态收缩器，因为通过注册表给出四条 peram 线路与 4 个
      Vindex 槽（'M','M','M','M'），Gindex 中 G 位于第二槽（插入 gamma_mu）；
    - ``momenta`` 是顶点动量**索引**而非数字动量坐标（源码直接 mi:mi+1），
      默认 FORUPT_MOM=[0] 对应顶点第 0 个动量；
    - **源采样**：只在 sources=range(0,NT,src_step) 的源上计算，累加按
      1/nsrc 平均（采样源平均，不是全 NT）；τ 轴为插入流到源/汇的相对
      时间（0..t_sep）；
    - 顶点 VDV/VVV 在每次 (t_src,τ,mi) 内重复 ``backend.asarray(...)``
      切片（可能较慢/显存占用），Peram 缓存仍按 OrderedDict 复用；
    - 结果只保留 np.real（不保留虚部），与 3pt 一致；
    - 保存文件名不带动量维度区分（单一 array 含 N_mom 轴）；
    - 若 sources 为空（src_step>NT），外层 t_src 循环不执行，acc 保持全零
      并被保存（不会发生除零，因为内层累加不执行）；调用方应保证 src_step
      合法。
    """
    backend = get_backend()
    if get_backend_name() == 'torch':
        set_precision(precision)
    dtype = np.complex64 if precision == 'complex64' else np.complex128
    cdir = conf_data_dir(run_dir, conf_id)
    Ntau = t_sep + 1
    N_mom = len(momenta)
    sources = list(range(0, NT, src_step))

    VdV = vertices['VdV']; VVV = vertices['VVV']
    peram_dir = get_peram_dir(conf_id)

    projector = backend.asarray((gamma(0) + gamma(4)) / 2.0, dtype=dtype)
    gmu = backend.asarray([gamma(1), gamma(2), gamma(3), gamma(4)], dtype=dtype)
    g7 = backend.asarray(gamma(7), dtype=dtype)
    g5 = backend.asarray(gamma(5), dtype=dtype)

    acc = np.zeros((Ntau, N_mom, 4), dtype=np.float64)
    nsrc = len(sources)

    _info(logger, f"  4pt PJNNJNp: n(sink) — J — [p̄ + π](src), t_sep={t_sep}, "
                  f"Nev1={nev1}, mom={momenta}, src_step={src_step} "
                  f"({nsrc}/{NT} sources)")
    t_start = time.perf_counter()
    peram_cache = OrderedDict()

    for t_src in sources:
        t_sink = (t_src + t_sep) % NT
        need_times = sorted(set([t_src, t_sink] + [(t_src + tau) % NT
                                                   for tau in range(Ntau)]))
        pc = _load_peram_set(backend, peram_dir, str(conf_id), need_times,
                             dtype, nev1=nev1, cache=peram_cache)
        p_src, p_srcS = pc[t_src]
        p_snk, p_snkS = pc[t_sink]

        for tau in range(Ntau):
            t_cur = (t_src + tau) % NT
            p_cur, p_curS = pc[t_cur]

            PR = PeramRegistry()
            PR.register('light', ('tsink', 'tsrc'), p_src[t_sink])
            PR.register('light', ('tcur0', 'tsrc'), p_src[t_cur])
            PR.register('light', ('tsrc', 'tsrc'),  p_src[t_src])
            PR.register('light', ('tsink', 'tcur0'), p_cur[t_sink])
            PR.register('light', ('tcur0', 'tcur0'), p_cur[t_cur])
            PR.register('light', ('tsrc', 'tcur0'),  p_cur[t_src])
            PR.register('light', ('tcur0', 'tsink'), p_snk[t_cur])
            PR.register('light', ('tsink', 'tsink'), p_snk[t_sink])
            PR.register('light', ('tsrc', 'tsink'),  p_srcS[t_sink])
            PR.register('light', ('tsrc', 'tcur0'),  p_srcS[t_cur])
            PR.register('light', ('tcur0', 'tsink'), p_curS[t_sink])
            PR.register('light', ('tsink', 'tcur0'), p_snkS[t_cur])

            GR = GammaRegistry()
            GR.register('gamma_7', g7)
            GR.register('gamma_5', g5)
            GR.register('gamma_mu', gmu)
            GR.register('Projector', (projector, projector))

            for imi, mi in enumerate(momenta):
                VR = VRegistry()
                VR.register('VVV_0', 'tsink',
                            backend.asarray(VVV[t_sink, mi:mi + 1, :nev1, :nev1, :nev1],
                                            dtype=dtype))
                VR.register('VDV_0', 'tcur0',
                            backend.asarray(VdV[t_cur, mi:mi + 1, :nev1, :nev1],
                                            dtype=dtype))
                VR.register('VVV_0', 'tsrc',
                            backend.asarray(VVV[t_src, mi:mi + 1, :nev1, :nev1, :nev1].conj(),
                                            dtype=dtype))
                VR.register('VDV_0', 'tsrc',
                            backend.asarray(VdV[t_src, mi:mi + 1, :nev1, :nev1].conj(),
                                            dtype=dtype))
                dc = dynamic_contraction(
                    [(PJNNJNP_SINK, PJNNJNP_SRC, PJNNJNP_CURR)],
                    peram_registry=PR, v_registry=VR, gamma_registry=GR,
                    Cpt='3pt', Vindex=['M', 'M', 'M', 'M'],
                    Gindex=['', 'G', '', ''],
                    use_equivalence=False, ignore_dis=False,
                    Projection=True, Oindex='GM', verbose=False)
                r = dc.calculate_all()
                value = _contraction_array(
                    r, (4, 1), "4pt Oindex='GM'")
                acc[tau, imi] += np.real(value[:, 0]) / nsrc

            del p_cur, p_curS

        if (t_src - sources[0]) % 12 == 0 or t_src == sources[-1]:
            _info(logger, f"    t_src={t_src:3d} "
                          f"elapsed={time.perf_counter()-t_start:.0f}s "
                          f"acc[0,0,3]={acc[0,0,3]:.3e}")
        del p_src, p_snk, p_srcS, p_snkS

    save_array(os.path.join(cdir, f'pjnnjnp_4pt_{conf_id}.npy'), acc, logger)
    _info(logger, f"  4pt PJNNJNp saved: shape={acc.shape}")
    return acc

def step_4pt(config, run_dir, logger, progress=None):
    """阶段调度：逐组态计算 PJNNJNp 四点关联函数。

    目的
    ----
    ``run_pipeline`` 的 ``4pt`` 步骤入口：设置后端后遍历组态，加载旧式顶点
    缓存并调用 ``compute_4pt_for_config``（参数可由 config 覆盖），计时、
    清显存、记进度；结果写 ``data/conf{cid}/pjnnjnp_4pt_{cid}.h5``。

    参数
    ----
    config : dict
        管线配置，必需 ``conf_ids``、``precision``；可选：
        - ``backend``（默认 ``'cupy'``）、``device``；
        - ``fourpt_tsep``→t_sep（默认 FOURPT_TSEP=6）；
        - ``fourpt_nev1``→nev1（默认 FOURPT_NEV1=60）；
        - ``fourpt_mom``→momenta（默认 FOURPT_MOM=[0]）；
        - ``fourpt_src_step``→src_step（默认 FOURPT_SRC_STEP=2）。
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None
        日志目标。
    progress : ProgressLog or None, optional
        阶段进度记录器。

    返回
    ----
    None（结果落盘）。

    异常
    ----
    - ``set_backend`` 异常；
    - ``_load_vertices_one`` 读取异常；
    - ``compute_4pt_for_config`` 的 peram/收缩/保存异常；
    - logger/progress 异常。

    关键步骤
    --------
    1. set_backend；
    2. for cid in config['conf_ids']：
       a. started；打印 4pt 标题；
       b. verts=_load_vertices_one(run_dir,cid)；
       c. _timer(..., compute_4pt_for_config, cid, run_dir, logger, verts,
          precision, fourpt_tsep, fourpt_nev1, fourpt_mom, fourpt_src_step)；
       d. del verts；free_gpu_memory()；
       e. _record_stage_completion(progress,'4pt',cid,started)。

    Notes
    -----
    - 无 4pt 断点续跑/缓存命中逻辑：每次都重算并覆盖；
    - 注意配置键是小写 ``fourpt_tsep``/``fourpt_nev1``/``fourpt_mom``/
      ``fourpt_src_step``（与 compute 参数命名 t_sep/nev1/momenta/src_step
      不同），run_pipeline 透传时需匹配；
    - 需要 vertex 旧式缓存存在；自定义多动量顶点时 _load_vertices_one
      可能读不到（固定 ``_mom_`` 名），需直接调用核心函数。
    """
    set_backend(config.get('backend', 'cupy'),
                device=config.get('device'))
    for cid in config['conf_ids']:
        started = time.perf_counter()
        _info(logger, f"\n─── 4pt PJNNJNp: conf {cid} ───")
        verts = _load_vertices_one(run_dir, cid)
        _timer(f"  4pt conf={cid}", logger, compute_4pt_for_config,
               cid, run_dir, logger, verts, config['precision'],
               config.get('fourpt_tsep', FOURPT_TSEP),
               config.get('fourpt_nev1', FOURPT_NEV1),
               config.get('fourpt_mom', FOURPT_MOM),
               config.get('fourpt_src_step', FOURPT_SRC_STEP))
        del verts
        free_gpu_memory()
        _record_stage_completion(progress, '4pt', cid, started)


# ═══════════════════════════════════════════════════════════════════
# Step 3 — OPE 胶子算符（照抄 compute_ope.py，调用 pyqcd.operator）
# ═══════════════════════════════════════════════════════════════════

def _validate_gauge(gauge, logger):
    """对读入的规范场做抽样幺正性与 plaquette 迹诊断（仅日志，不抛错）。

    目的
    ----
    在 OPE/梯度流等计算前对原始 gauge 数组做轻量健康检查：随机抽样 link
    的幺正性偏差 ``max|U U† - I|`` 与 (y,z) 平面 plaquette 的平均迹实部，
    同时可隐式检验文件格点布局/字节序是否正确；结果只写日志，不修改数组、
    不阻断流程（异常/不合格不抛）。

    参数
    ----
    gauge : numpy.ndarray
        规范场数组，要求 7 维 ``(Nt, Nz, Ny, Nx, 4, Nc, Nc)``；函数解包
        ``Nt,Nz,Ny,Nx,Nd,Nc,_`` 并假设最后两维方阵 Nc×Nc。
    logger : callable/logging.Logger/None
        ``_info`` 兼容日志目标。

    返回
    ----
    None

    异常
    ----
    - ``ValueError``：gauge 维数不是恰好 7 维（解包失败）；
    - 随机抽样/矩阵乘若 dtype 不支持（如 object）或维度非方阵会抛异常；
    - 数组字段缺失/非 array（例如 list）在 shape/索引处报错。

    算法与诊断含义
    --------------
    1. 用固定种子 ``np.random.default_rng(42)`` 保证可复现的抽样集合；
    2. 60 次随机 (t,z,y,x,direction) 抽样，计算
       ``max|U U† - I|`` 收集到 devs，最终取 np.max(devs)（最优情况 ~1e-7
       complex64 / ~1e-15 complex128）；
    3. 30 次随机格点 (ti,zi,yi,xi)，固定 μ=1,ν=2（y-z 方向平面）：
       U1=gauge[ti,zi,yi,xi,mu]
       U2=gauge[ti,zi,(yi+1)%Ny,xi,nu]
       U3=gauge[ti,zi,(yi+1)%Ny,xi,mu].conj().T
       U4=gauge[ti,zi,yi,xi,nu].conj().T
       plaquette trace = tr(U1 U2 U3 U4)；平均实部记录
       ``plaq_trace_re``（规范健康时接近 3.0，即 Nc；各点可 hr 复数值）；
    4. 日志一行输出 unitarity_dev 与 plaq_trace_re。

    Notes
    -----
    - 固定 42 种子、60/30 次抽样是有意轻量抽查，不保证发现所有格点坏 link；
    - 只使用了方向索引 0..Nd-1（Nd 通常 4；μ=1,ν=2 要求 Nd≥3）；
    - 不检查 p 方向边界/antiperiodic 权重（仅裸矩阵乘积），也不对 gauge
      做任何归一化/修复；
    - 该函数只在 compute_ope_for_config 中调用（fresh gauge 读入后），
      由外层在 strict source 校验前后分别做一致性保护。
    """
    rng = np.random.default_rng(42)
    Nt, Nz, Ny, Nx, Nd, Nc, _ = gauge.shape
    devs = []
    for _ in range(60):
        t = rng.integers(0, Nt); z = rng.integers(0, Nz)
        y = rng.integers(0, Ny); x = rng.integers(0, Nx)
        U = gauge[t, z, y, x, rng.integers(0, Nd)]
        devs.append(np.abs(U @ U.conj().T - np.eye(Nc)).max())
    plaq = []
    for _ in range(30):
        ti, zi, yi, xi = (rng.integers(0, Nt), rng.integers(0, Nz),
                          rng.integers(0, Ny), rng.integers(0, Nx))
        mu, nu = 1, 2
        # (y,z) 平面 plaquette：沿 μ(y)、ν(z)、-μ、-ν 方向闭合
        U1 = gauge[ti, zi, yi, xi, mu]
        U2 = gauge[ti, zi, (yi + 1) % Ny, xi, nu]
        U3 = gauge[ti, zi, (yi + 1) % Ny, xi, mu].conj().T
        U4 = gauge[ti, zi, yi, xi, nu].conj().T
        plaq.append(np.trace(U1 @ U2 @ U3 @ U4))
    _info(logger, f"  Gauge: unitarity_dev={np.max(devs):.2e}, "
                  f"plaq_trace_re={np.real(np.mean(plaq)):.6f}")


_LEGACY_OPE_COMBINATION = (
    ((3, 0), -1.0),
    ((3, 1), -1.0),
    ((0, 1), 2.0),
)
_OPE_CACHE_SCHEMA = "pyqcd-ope-cache-v2"
_OPE_ALGORITHM_VERSION = "docker-v20260805-legacy-dual-v2-payload-sha256"


def _legacy_ope_channel_spec(component, z_dir):
    """Build the exact docker-v20260805 channel contract for one component."""
    try:
        mu, nu = tuple(component)
    except (TypeError, ValueError) as exc:
        raise ValueError("OPE component 必须是二元 Lorentz 对") from exc
    return OPEChannelSpec(
        mode="legacy_dual",
        mu=mu,
        nu=nu,
        mu2=mu,
        nu2=nu,
        z_dir=z_dir,
        second_insert="Ftilde",
        direction=1,
        sum_kind="full",
        normalization="bare_spatial_sum",
        output_projection="real",
        field_projection="legacy_untraced")


def _legacy_ope_metadata(channel_specs, z_dir):
    """Return JSON-safe metadata for component and combined legacy OPE."""
    combined = {
        "mode": "legacy_dual",
        "components": [list(component) for component, _ in
                        _LEGACY_OPE_COMBINATION],
        "coefficients": [coefficient for _, coefficient in
                         _LEGACY_OPE_COMBINATION],
        "z_dir": int(z_dir),
        "second_insert": "Ftilde",
        "direction": 1,
        "sum_kind": "full",
        "normalization": "bare_spatial_sum",
        "output_projection": "real",
        "field_projection": "legacy_untraced",
    }
    return [spec.to_dict() for spec in channel_specs], combined


def _validate_legacy_ope_request(precision, delta_z, components):
    """Canonicalize the docker-compatible OPE request before any cache IO."""
    if precision not in ('complex64', 'complex128'):
        raise ValueError("precision 必须是 'complex64' 或 'complex128'")
    if (isinstance(delta_z, (bool, np.bool_))
            or not isinstance(delta_z, (int, np.integer))
            or int(delta_z) <= 0):
        raise ValueError("delta_z 必须是正的非布尔整数")
    try:
        normalized = tuple(tuple(component) for component in components)
    except (TypeError, ValueError) as exc:
        raise ValueError("components 必须是 Lorentz 对序列") from exc
    expected = tuple(component for component, _ in _LEGACY_OPE_COMBINATION)
    if (len(normalized) != len(expected)
            or any(len(component) != 2 for component in normalized)
            or len(set(normalized)) != len(normalized)
            or set(normalized) != set(expected)):
        raise ValueError(
            "legacy OPE components 必须恰为 (3,0)、(3,1)、(0,1)")
    return str(precision), int(delta_z), normalized


def _gauge_source_identity(path):
    """Return a cheap conservative identity for the immutable gauge input.

    Full-file hashing would add an avoidable multi-GB read to every cache
    probe.  The shared ILDG resolver first maps a ``.lime.contents``
    directory to its real binary record.  Resolved path plus stat identity
    makes replacement or mutation a cache miss; when the source is
    unavailable, it is never eligible for a strict cache hit.
    """
    try:
        resolved = resolve_ildg_binary_record(path)
    except (OSError, TypeError, ValueError):
        try:
            resolved = os.path.realpath(
                os.path.abspath(os.fsdecode(os.fspath(path))))
        except (OSError, TypeError, ValueError):
            resolved = str(path)
        return {'path': resolved, 'stat_available': False}
    identity = {'path': resolved, 'stat_available': False}
    try:
        stat = os.stat(resolved)
    except OSError:
        return identity
    identity.update({
        'stat_available': True,
        'device': int(stat.st_dev),
        'inode': int(stat.st_ino),
        'size': int(stat.st_size),
        'mtime_ns': int(stat.st_mtime_ns),
        'ctime_ns': int(stat.st_ctime_ns),
    })
    return identity


def _canonical_gauge_input(path):
    """Pass the same resolved record to the reader when it is available."""
    try:
        return resolve_ildg_binary_record(path)
    except (OSError, TypeError, ValueError):
        return os.fspath(path)


def _assert_gauge_source_unchanged(expected, path, phase):
    """Raise before publication when the source stat identity changed."""
    current = _gauge_source_identity(path)
    if current != expected:
        raise RuntimeError(
            "OPE gauge source changed during "
            f"{phase} (stat identity mismatch): "
            f"expected={expected!r}, current={current!r}")


def _combine_legacy_ope(ops):
    """Apply the exact docker ``-O30-O31+2O01`` linear combination."""
    expected = {component for component, _ in _LEGACY_OPE_COMBINATION}
    if set(ops) != expected:
        raise ValueError("legacy OPE 分量集合不完整或含未知通道")
    combined = None
    for component, coefficient in _LEGACY_OPE_COMBINATION:
        term = coefficient * ops[component]
        combined = term if combined is None else combined + term
    return combined


def _ope_cache_specs(conf_id, paths, combined_path, precision, delta_z,
                     z_dir, channel_metadata, combined_spec, gauge_file):
    """Build strict component/combined artifact contracts for one request."""
    shape = (int(delta_z), int(NT))
    common = {
        'schema': _OPE_CACHE_SCHEMA,
        'algorithm_version': _OPE_ALGORITHM_VERSION,
        'conf_id': int(conf_id),
        'delta_z': int(delta_z),
        'z_dir': int(z_dir),
        'lattice': {'nt': int(NT), 'nx': int(NX)},
        'precision': precision,
        'compute_dtype': precision,
        'output_dtype': np.dtype(precision).name,
        'shape': list(shape),
        'gauge_source': _gauge_source_identity(gauge_file),
        'channel_specs': channel_metadata,
        'combined_spec': combined_spec,
    }
    specs = {}
    component_contracts = []
    for component, channel_spec in zip(paths, channel_metadata):
        mu, nu = component
        contract = dict(common)
        contract.update({
            'artifact': 'ope_component',
            'component': [int(mu), int(nu)],
            'channel_spec': channel_spec,
        })
        key = f'component_{mu}_{nu}'
        specs[key] = {
            'path': _array_stem(paths[component]) + '.h5',
            'shape': shape,
            'dtype': np.dtype(precision),
            'contract': contract,
        }
        component_contracts.append({
            'component': [int(mu), int(nu)],
            'contract_sha256': hashlib.sha256(
                _strict_contract_payload(contract).encode('utf-8')).hexdigest(),
        })
    combined_contract = dict(common)
    combined_contract.update({
        'artifact': 'ope_combined',
        'component_contracts': component_contracts,
    })
    specs['combined'] = {
        'path': _array_stem(combined_path) + '.h5',
        'shape': shape,
        'dtype': np.dtype(precision),
        'contract': combined_contract,
    }
    return specs


def _load_strict_ope_cache(specs, components, channel_metadata,
                           combined_spec, logger):
    """Load a complete OPE set and verify metadata plus linear consistency."""
    gauge_source = specs['combined']['contract']['gauge_source']
    if (not isinstance(gauge_source, dict)
            or not gauge_source.get('stat_available', False)):
        _info(logger, "  ignored strict OPE cache: gauge source identity "
                      "cannot be stat-validated")
        return None
    cached = _load_strict_cache_mapping(
        specs, logger, payload_sha_attr=_OPE_PAYLOAD_SHA_ATTR)
    if cached is None:
        return None
    if _gauge_source_identity(gauge_source['path']) != gauge_source:
        _info(logger, "  ignored strict OPE cache: gauge source identity "
              "changed while loading cache")
        return None
    metadata_status, cached_metadata = _read_ope_metadata(
        specs['combined']['path'])
    if (metadata_status != 'validated'
            or cached_metadata != (channel_metadata, combined_spec)):
        _info(logger, "  ignored incompatible strict OPE cache: "
                      "combined channel metadata mismatch")
        return None
    ops = {
        component: cached[f'component_{component[0]}_{component[1]}']
        for component in components
    }
    recombined = _combine_legacy_ope(ops)
    if not np.array_equal(recombined, cached['combined']):
        _info(logger, "  ignored incompatible strict OPE cache: "
              "combined data differs from cached components")
        return None
    if _gauge_source_identity(gauge_source['path']) != gauge_source:
        _info(logger, "  ignored strict OPE cache: gauge source identity "
              "changed before cache return")
        return None
    return {
        'components': ops,
        'combined': recombined,
        'metadata_status': 'validated',
        'channel_specs': channel_metadata,
        'combined_spec': combined_spec,
    }


def _publish_ope_artifacts(artifacts, source_identity, gauge_file, logger):
    """Stage a complete OPE set, recheck the source, then publish each file."""
    _assert_gauge_source_unchanged(
        source_identity, gauge_file, "OPE computation before cache publish")
    staged = []
    try:
        for final_path, array, attrs in artifacts:
            final_path = os.fspath(final_path)
            directory = os.path.dirname(final_path) or '.'
            os.makedirs(directory, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                    dir=directory, prefix=f'.{os.path.basename(final_path)}.',
                    suffix='.stage.h5', delete=False) as temporary:
                staged_path = temporary.name
            staged.append((staged_path, final_path))
            save_array(staged_path, array, logger, attrs=attrs)

        _assert_gauge_source_unchanged(
            source_identity, gauge_file, "OPE cache staging before publish")
        for staged_path, final_path in staged:
            os.replace(staged_path, final_path)
        _assert_gauge_source_unchanged(
            source_identity, gauge_file, "OPE cache publication completion")
    finally:
        for staged_path, _final_path in staged:
            try:
                os.unlink(staged_path)
            except BaseException:
                # staging 清理不得覆盖 source-race 或写入主异常。
                pass


def compute_ope_for_config(conf_id, run_dir, logger, precision='complex64',
                           delta_z=DELTA_Z, z_dir=Z_DIR,
                           components=OPE_COMPONENTS, recompute=False):
    """计算/读取某组态的胶子 OPE 分量与 ``-O30-O31+2O01`` 组合。

    目的
    ----
    实现冻结蒸馏基线 docker-v20260805 的 legacy_dual 胶子 OPE 流程：
    读取 ILDG 规范组态 → 构造 Clover/对偶场强与 staple 算符（调用
    ``pyqcd.operator.gluon_ope_channel`` + ``gluon_ope_operator_z0``）→
    得到三个分量数组及组合 ``-O_{3,0} - O_{3,1} + 2 O_{0,1}``，并以严格
    canonical HDF5 缓存（带契约/SHA/payload SHA/source 身份/metadata）
    原子发布；支持命中读取与 recompute。

    参数
    ----
    conf_id : int or str
        组态编号。
    run_dir : str
        运行根目录（组态数据写 ``<run_dir>/data/conf{cid}/``）。
    logger : callable/logging.Logger/None
        日志目标。
    precision : {'complex64','complex128'}, optional
        计算/缓存精度（默认 complex64）；torch 后端同步。
    delta_z : int, optional
        z 方向格点数/输出 shape 的第一维（默认 DELTA_Z=24；须正整数）。
    z_dir : int, optional
        算符 z 方向索引（0=x,1=y,2=z；默认 Z_DIR=2）。
    components : sequence[(mu,nu)], optional
        三个 Lorentz 分量对（默认 OPE_COMPONENTS=[(0,1),(3,0),(3,1)]）；
        必须恰为这三者（顺序任意，重复/缺失/其它值抛 ValueError）。
    recompute : bool, optional
        为 True 时跳过缓存读取强制重算并覆盖发布；默认 False。

    返回
    -------
    dict
        ``{'components': {(mu,nu): ndarray}, 'combined': ndarray,
        'metadata_status': 'validated', 'channel_specs': list[dict],
        'combined_spec': dict}``：
        - components/combined 均为 shape ``(delta_z, NT)``、dtype=precision
          的 numpy 数组（从 strict cache 读或刚计算）；
        - channel_specs/combined_spec 为写入 metadata 的规范 OPE 描述；
        - metadata_status 固定为 'validated'（缓存命中或新发布）。

    异常
    ----
    - ``ValueError``：参数校验失败（precision/delta_z/components）；
    - ``RuntimeError``：
      * 后端既非 torch 且 HAS_CUPY=False（无 GPU 后端）：
        "OPE requires a GPU backend (torch/cupy)"；
      * ``_publish_ope_artifacts`` 检测 gauge source 在读取/校验/暂存/发布
        阶段被改动（stat 身份不一致）抛出的 RuntimeError；
    - ``OSError``/``FileNotFoundError``：gauge/lime 读取失败、gauge 文件
      缺失、临时文件写入/替换失败；
    - 缓存读取失败不会抛（ignored 并重算），但契约构建/校验结构性异常
      （如 Gauge source 解析异常）按源码传播；
    - ``MemoryError``/GPU OOM/后端错误由 gluon_ope_channel 抛出。

    缓存/源一致性算法（与本文件顶部契约约定一致）
    --------------------------------------------
    1. 校验请求参数（``_validate_legacy_ope_request``）；
    2. 若后端非 torch 且无 cupy → RuntimeError（OPE 强制 GPU）；
    3. torch 设置精度；dtype=precision；cdir=conf_data_dir；
    4. 构造 channel_specs（每个 component 用 ``_legacy_ope_channel_spec``
       生成 mode='legacy_dual', mu/nu=component, mu2/nu2=同值,
       z_dir=z_dir, second_insert='Ftilde', direction=1, sum_kind='full',
       normalization='bare_spatial_sum', output_projection='real',
       field_projection='legacy_untraced'）；
       ``_legacy_ope_metadata`` 生成 (channel_metadata, combined_spec)；
    5. 计算旧式路径 stems:
       - 分量 ``ops_mu{mu}_nu{nu}_dz{delta_z}_conf{conf_id}``；
       - 组合 ``ope_combined_conf{conf_id}``；
       gauge_file = ``_canonical_gauge_input(get_gauge_path(conf_id))``
       （解析 .lime.contents→真实记录路径）；
       ``_ope_cache_specs`` 构建 strict specs（含 gauge source stat 身份
       device/inode/size/mtime_ns/ctime_ns、common 契约字段、组件/组合
       contract 与 component_contracts SHA 链）；
    6. 若 not recompute：``_load_strict_ope_cache`` 校验：
       - gauge source 可 stat 且身份与请求一致；
       - 所有文件经 strict cache 读取（contract JSON+SHA、shape/dtype、
         有限、顶层只有 data、payload_sha256 属性）；
       - combined 文件必须带合法 OPE metadata 且与请求 (channel_metadata,
         combined_spec) 相同；
       - 重新由组件线性组合的 combined 必须与文件逐元素相等；
       - 加载前后与返回前多次复核 gauge source 身份未变；
       全部通过则日志 loaded complete strict OPE cache 并直接返回结果字典；
    7. 未命中/重算：
       a. 记录 source_identity = _gauge_source_identity(gauge_file)；
       b. _timer 读 gauge（read_gauge_lime(gauge_file, NT, NX)）并检查
          source identity 未变；
       c. ``_validate_gauge``（随机幺正/plaquette 诊断），再次检查身份；
       d. gauge 上传到当前后端 dtype，释放 cpu 引用；
       e. 创建 ``FieldStrengthCache(gauge_gpu, gauge_immutable=True,
          max_entries=2)`` 复用 Clover/对偶场强；
       f. 对每个 channel spec（component）：
          - ``_timer("  OPE mu=..,nu=.. conf=..", logger,
            gluon_ope_channel, gauge_gpu, spec, delta_z, NT, NX, dtype,
            field_strength_cache=..., _operator=gluon_ope_operator_z0)``；
          - 用 ``_strict_array`` 校验 shape/dtype/有限性（按 cache spec）；
          - 存 ops[(mu,nu)] 和待发布 artifact（attrs=contract attrs +
            component payload SHA-256）；
          - 日志 prepared 形状与 |O| 范围；
       g. 计算 combined = ``_combine_legacy_ope(ops)`` 并用 ``_strict_array``
          校验 against combined spec；attrs=contract attrs + OPE metadata
          三元组 + combined payload SHA；加入待发布 artifacts；
       h. ``_publish_ope_artifacts(pending_artifacts, source_identity,
          gauge_file, logger)``：先确认 source 未变→逐个写临时文件并附
          attrs→发布前再确认 source→os.replace 原子替换每个最终文件→发布后
          再确认 source；finally 清理残留临时文件（best-effort）；
       i. 日志 saved 每个组件；
       j. finally 中清理 field_strength_cache（best-effort）、置 None 引用、
          释放 gauge_gpu/cpu、``free_gpu_memory()``（各清理异常不覆盖主异常）；
    8. ``log_gpu_memory(logger, " after OPE")``；返回结果 dict。

    Notes
    -----
    - **GPU 限制**：源码仅允许 torch 后端或 HAS_CUPY（cupy 可用），numpy
      后端直接 RuntimeError；无 CUDA 设备的 "torch CPU" 可能在此算子实现
      内部也受限（本函数只查后端名不查设备类型）；
    - **源一致性**：gauge source 身份是 stat 元组（dev,inode,size,mtime_ns,
      ctime_ns）+ 解析路径；若读取/发布被并发修改会 RuntimeError，防止把
      基于旧 gauge 的 OPE 缓存在新规范组态下标记为有效；不计算全文件哈希；
    - **legacy_dual 组合**：``_LEGACY_OPE_COMBINATION`` 固定
      ((3,0),-1),((3,1),-1),((0,1),2)，即 -O30 - O31 + 2 O01；输出 real 投影
      见 channel spec；
    - **缓存关键词**：manifest 语义（integration/legacy）写在
      ``_OPE_CACHE_SCHEMA / _OPE_ALGORITHM_VERSION``；任何参数/recompute 变更
      不会改旧路径（同一组态固定 ops_... 路径），因此 recompute 是覆盖写，
      不是新文件；契约不符时旧缓存被忽略并重写；
    - 返回的 ops/combined 数组为 numpy（_strict_array 转换后或 strict 加载），
      不被拷贝到 GPU；形状 (delta_z, NT)（源码固定 2D 输出约定）；
    - field_strength_cache max_entries=2 暗示 OPE 每分量最多同时缓存 2 个
      场强，减少重算又限显存；清理放 finally；
    - bench/log 中的计时使用 _timer，会在成功时输出秒数。
    """
    precision, delta_z, components = _validate_legacy_ope_request(
        precision, delta_z, components)
    if not HAS_CUPY and get_backend_name() != 'torch':
        raise RuntimeError("OPE requires a GPU backend (torch/cupy)")

    if get_backend_name() == 'torch':
        set_precision(precision)
    dtype = np.dtype(precision).type
    cdir = conf_data_dir(run_dir, conf_id)
    channel_specs = tuple(
        _legacy_ope_channel_spec(component, z_dir)
        for component in components)
    channel_metadata, combined_spec = _legacy_ope_metadata(
        channel_specs, z_dir)
    paths = {c: os.path.join(cdir, f'ops_mu{c[0]}_nu{c[1]}_dz{delta_z}_conf{conf_id}')
             for c in components}
    combined_path = os.path.join(
        cdir, f'ope_combined_conf{conf_id}')
    gauge_file = _canonical_gauge_input(get_gauge_path(conf_id))
    strict_cache = _ope_cache_specs(
        conf_id, paths, combined_path, precision, delta_z, z_dir,
        channel_metadata, combined_spec, gauge_file)
    if not recompute:
        cached = _load_strict_ope_cache(
            strict_cache, components, channel_metadata, combined_spec, logger)
        if cached is not None:
            _info(logger, f"  conf={conf_id}: loaded complete strict OPE cache")
            return cached

    _info(logger, f"  conf={conf_id}: OPE from {gauge_file} "
                  f"(dz={delta_z}, z_dir={z_dir}, {precision})")

    ops = {}
    pending_artifacts = []
    gauge_cpu = None
    gauge_gpu = None
    field_strength_cache = None
    source_identity = _gauge_source_identity(gauge_file)
    try:
        gauge_cpu, _t = _timer(f"  read gauge conf={conf_id}", logger,
                               read_gauge_lime, gauge_file, NT, NX)
        _assert_gauge_source_unchanged(
            source_identity, gauge_file, "fresh gauge reader")
        _validate_gauge(gauge_cpu, logger)
        _assert_gauge_source_unchanged(
            source_identity, gauge_file, "fresh gauge validation")
        backend = get_backend()
        gauge_gpu = backend.asarray(gauge_cpu.astype(dtype))
        gauge_cpu = None
        field_strength_cache = FieldStrengthCache(
            gauge_gpu, gauge_immutable=True, max_entries=2)
        for spec in channel_specs:
            mu, nu = spec.mu, spec.nu
            o, _t2 = _timer(f"  OPE mu={mu},nu={nu} conf={conf_id}", logger,
                            gluon_ope_channel, gauge_gpu, spec,
                            delta_z, NT, NX, dtype,
                            field_strength_cache=field_strength_cache,
                            _operator=gluon_ope_operator_z0)
            cache_spec = strict_cache[f'component_{mu}_{nu}']
            o = _strict_array(o, f'OPE component ({mu},{nu})', cache_spec)
            ops[(mu, nu)] = o
            component_attrs = _strict_contract_attrs(cache_spec['contract'])
            component_attrs.update(_ope_payload_attrs(o))
            pending_artifacts.append(
                (cache_spec['path'], o, component_attrs))
            _info(logger, f"    prepared ops_mu{mu}_nu{nu}: shape={o.shape}, "
                          f"|O|∈[{np.abs(o).min():.2e},{np.abs(o).max():.2e}]")
        combined_cache = strict_cache['combined']
        combined = _strict_array(
            _combine_legacy_ope(ops), 'combined OPE', combined_cache)
        combined_attrs = _strict_contract_attrs(combined_cache['contract'])
        combined_attrs.update(
            _ope_metadata_attrs(channel_metadata, combined_spec))
        combined_attrs.update(_ope_payload_attrs(combined))
        pending_artifacts.append(
            (combined_cache['path'], combined, combined_attrs))
        _publish_ope_artifacts(
            pending_artifacts, source_identity, gauge_file, logger)
        for spec in channel_specs:
            mu, nu = spec.mu, spec.nu
            _info(logger, f"    saved ops_mu{mu}_nu{nu}")
    finally:
        try:
            if field_strength_cache is not None:
                field_strength_cache.clear()
        except BaseException:
            # 清理必须是 best-effort，不能覆盖 OPE/save 的原始异常。
            pass
        field_strength_cache = None
        gauge_gpu = None
        gauge_cpu = None
        try:
            free_gpu_memory()
        except BaseException:
            pass
    log_gpu_memory(logger, " after OPE")
    return {
        'components': ops,
        'combined': combined,
        'metadata_status': 'validated',
        'channel_specs': channel_metadata,
        'combined_spec': combined_spec,
    }


def step_ope(config, run_dir, logger, progress=None):
    """阶段调度：逐组态计算/缓存胶子 OPE 分量与组合。

    目的
    ----
    ``run_pipeline`` 的 ``ope`` 步骤入口：设置后端后遍历组态调用
    ``compute_ope_for_config``（默认 precision、delta_z/z_dir/components
    使用模块级默认，不接受 config 中的覆盖），并记录进度；每个组态内部
    自带 strict 缓存命中判断。

    参数
    ----
    config : dict
        管线配置，必需 ``conf_ids``、``precision``；可选 ``backend``
        （默认 ``'cupy'``）、``device``。
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None
        日志目标。
    progress : ProgressLog or None, optional
        阶段进度记录器。

    返回
    ----
    None（结果经 compute_ope_for_config 写盘）。

    异常
    ----
    - ``set_backend`` 后端错误；
    - ``compute_ope_for_config`` 的 RuntimeError（无 GPU 后端）/读取/计算/
      发布异常；
    - logger/progress 异常。

    关键步骤
    --------
    1. set_backend；
    2. for cid in conf_ids：
       a. started；打印 OPE 标题；
       b. ``compute_ope_for_config(cid, run_dir, logger,
          config['precision'])``（不使用返回值；缓存命中/重算由内部决定）；
       c. ``_record_stage_completion(progress,'ope',cid,started)``。

    Notes
    -----
    - 本步骤**不传** delta_z/z_dir/components 的 config 覆盖（固定模块
      默认 OPE_COMPONENTS/DELTA_Z/Z_DIR）；
    - 缓存完全由 compute_ope_for_config 的 strict cache 逻辑处理；
    - 需要 GPU 后端（cupy 或 torch），否则抛 RuntimeError；
    - 无显式 ``del``/free_gpu_memory（compute 内部 finally 已释放其场强
      缓存和 gauge 引用并调用 free_gpu_memory）。
    """
    set_backend(config.get('backend', 'cupy'), device=config.get('device'))
    for cid in config['conf_ids']:
        started = time.perf_counter()
        _info(logger, f"\n─── OPE: conf {cid} ───")
        compute_ope_for_config(cid, run_dir, logger, config['precision'])
        _record_stage_completion(progress, 'ope', cid, started)


# ═══════════════════════════════════════════════════════════════════
# 分析层（照抄 run_pipeline.py step_analysis + analyze.py 保存逻辑）
# ═══════════════════════════════════════════════════════════════════

def _load_vertices_one(run_dir, cid):
    """从旧式缓存路径读取某组态的 VdV/VVV 顶点字典。

    目的
    ----
    为 2pt/3pt/4pt 阶段按需加载已保存的顶点数组；从
    ``<run_dir>/data/conf{cid}/`` 下固定基名 ``VdV_mom_{cid}`` 与
    ``VVV_mom_{cid}`` 通过 ``_load_any`` 自动兼容 .h5/.npy/.npz 读取。

    参数
    ----
    run_dir : str
        运行根目录。
    cid : int or str
        组态编号。

    返回
    -------
    dict[str, ndarray]
        ``{'VdV': array, 'VVV': array}``（_load_any 读出的 numpy 数组）。

    异常
    ----
    - ``FileNotFoundError``：任一顶点文件不存在（三种扩展名均无）；
    - ``KeyError``：旧 .npz 缺 'ops' 键等；
    - ``OSError``：文件损坏/不可读。

    Notes
    -----
    - 固定名 ``_mom_`` 只匹配默认动量顶点（compute_vertices_for_config 在
      未自定义动量时的命名）；若顶点由自定义动量/指纹命名生成（如
      VdV_vdv-p...__vvv-p...），本函数**找不到**，需要调用方自行读取并
      传入 compute_*；
    - 不校验 shape/dtype/有限性；若缓存损坏可能到收缩阶段才报错；
    - 返回数组为 CPU numpy（_load_any 行为）；
    - 本函数不触发重算顶点。
    """
    cdir = conf_data_dir(run_dir, cid)
    return {
        'VdV': _load_any(os.path.join(cdir, f'VdV_mom_{cid}')),
        'VVV': _load_any(os.path.join(cdir, f'VVV_mom_{cid}')),
    }


def load_2pt(run_dir, logger=None):
    """扫描运行目录并加载所有组态的两点关联函数。

    目的
    ----
    分析阶段的数据装配：遍历 ``<run_dir>/data/conf*`` 目录，匹配以
    ``corr_`` 开头的 .h5/.npy 文件（2pt 产物，如 corr_pp_P0_6250.h5），
    用 ``_load_any`` 读取，规范化键为 ``corr_<channel>_<mom>``，返回按组态
    编号索引的嵌套字典。

    参数
    ----
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None, optional
        日志目标（_info 兼容）；None 时静默但不报错。

    返回
    -------
    dict[int, dict[str, ndarray]]
        ``{conf_id(int): {'corr_pp_P0': array, ...}}``；仅包含至少读到一个
        corr 文件的组态；目录不存在返回 ``{}``。

    异常
    ----
    - ``OSError``：listdir/读取失败（损坏 h5 可能从 _load_any 冒出）；
    - ``ValueError``：目录名 ``conf<非整数>`` 在 ``int(cid)`` 处失败；
    - 文件名以 ``corr_`` 开头但非 .h5/.npy 被忽略；.npz 旧产物**不**在
      匹配范围（虽然 _load_any 支持 npz，但筛选只认 .h5/.npy）。

    算法细节（与文件名契约）
    ------------------------
    1. 若 data_dir 不存在直接返回 {}（不打日志）；
    2. 对每个目录项以 ``conf`` 开头：
       - cid = name[4:]（去掉 'conf' 前缀）；
       - 遍历 cdir 中文件名：
         * 条件 ``f.startswith('corr_') and (f.endswith('.h5') or
           f.endswith('.npy'))``；
         * base 去掉扩展名（h5 去 3 字符、npy 去 4 字符）；
         * key = base[5:].replace(f'_{cid}','')（去 'corr_' 前缀及
           ``_<cid>`` 后缀）；
         * entry[f'corr_{key}'] = _load_any(os.path.join(cdir, base))；
       - 若 entry 非空，corr[int(cid)] = entry；
    3. 日志 ``Loaded 2pt correlators for N configs``；返回 corr。

    Notes
    -----
    - 若某目录含多个后缀同名（如 .h5 与 .npy 共存），两者会按 os.listdir
      顺序覆盖同一 key（base 相同）；_load_any 优先 .h5，但后遍历者可能
      覆盖，依赖目录顺序；
    - ``replace(f'_{cid}','')`` 会删除 key 中所有该子串（发生在后缀之前
      的第一次/全部匹配），若通道名含同数字段可能误删，属历史命名约定；
    - 不校验数组 shape/dtype；3pt/4pt 文件因前缀不是 corr_ 被排除；
    - 目录名不满足 conf+数字 会 int() 失败，调用方需保证目录布局。
    """
    corr = {}
    data_dir = os.path.join(run_dir, 'data')
    if not os.path.isdir(data_dir):
        return corr
    for name in os.listdir(data_dir):
        if not name.startswith('conf'):
            continue
        cid = name[4:]
        cdir = os.path.join(data_dir, name)
        entry = {}
        for f in os.listdir(cdir):
            if f.startswith('corr_') and (f.endswith('.h5') or f.endswith('.npy')):
                base = f[:-3] if f.endswith('.h5') else f[:-4]
                key = base[5:].replace(f'_{cid}', '')
                entry[f'corr_{key}'] = _load_any(os.path.join(cdir, base))
        if entry:
            corr[int(cid)] = entry
    _info(logger, f"Loaded 2pt correlators for {len(corr)} configs")
    return corr


def load_3pt(run_dir, logger=None):
    """扫描运行目录并加载所有组态的 3pt 关联函数文件。

    目的
    ----
    为 connected ratio 分析装配 3pt 数据：遍历 ``data/conf*``，匹配文件名
    含 ``_3pt_`` 的 .h5/.npy 文件且排除 4pt（``pjnnjnp``），读取为
    ``{conf_id: {key: array}}``（key 去掉 ``_{cid}`` 后缀，例如
    ``proton_P0_3pt``）。

    参数
    ----
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None, optional
        日志目标。

    返回
    -------
    dict[int, dict[str, ndarray]]
        ``{conf_id: {key: array}}``；无 3pt 文件/目录不存在返回 ``{}``；
        仅当日志有内容时打印已加载组态数。

    异常
    ----
    - ``OSError``：目录读取/文件损坏；
    - ``ValueError``：conf 目录名非整数；
    - 筛选只认 .h5/.npy，不包含旧 .npz（与 load_2pt 相同）。

    算法
    ----
    1. data_dir 不存在 → 返回 {}；
    2. 遍历 conf* 目录：
       - 文件名条件：``'_3pt_' in f`` 且后缀 .h5/.npy 且
         ``'pjnnjnp' not in f``（排除 4pt 产物
         ``pjnnjnp_4pt_{cid}.h5``，它不含 _3pt_ 但显式排除更保险）；
       - base 去后缀；key = base.replace(f'_{cid}','')；
       - entry[key] = _load_any(join(cdir, base))；
       - 有 entry 则 corr[int(cid)] = entry；
    3. 若 corr 非空打日志；返回 corr。

    Notes
    -----
    - key 未加 ``corr_`` 前缀（与 load_2pt 不同），典型键为
      ``proton_P0_3pt``；run_3pt_ratio 输入字典需与此匹配；
    - 若目录下存在 pjnnjnp_4pt 虽不含 _3pt_ 被过滤；若未来 4pt 文件命名含
      _3pt_ 也被显式排除；
    - 与 load_2pt 一样按 os.listdir 顺序覆盖同名 base（.h5/.npy）；
    - 不校验 shape。
    """
    corr = {}
    data_dir = os.path.join(run_dir, 'data')
    if not os.path.isdir(data_dir):
        return corr
    for name in os.listdir(data_dir):
        if not name.startswith('conf'):
            continue
        cid = name[4:]
        cdir = os.path.join(data_dir, name)
        entry = {}
        for f in os.listdir(cdir):
            if '_3pt_' in f and (f.endswith('.h5') or f.endswith('.npy')) \
                    and 'pjnnjnp' not in f:
                base = f[:-3] if f.endswith('.h5') else f[:-4]
                key = base.replace(f'_{cid}', '')
                entry[key] = _load_any(os.path.join(cdir, base))
        if entry:
            corr[int(cid)] = entry
    if corr:
        _info(logger, f"Loaded 3pt correlators for {len(corr)} configs")
    return corr


def load_ope(run_dir, logger=None):
    """扫描并加载各组态的 combined OPE 产物及其元数据/源状态。

    目的
    ----
    为 disconnected ratio 分析装配胶子 OPE 数据：对每个组态读取
    ``ope_combined_conf{cid}``（priority .h5/.npy），同时解析其 OPE 元数据
    属性（channel/combined spec）与 gauge source 身份状态（用于区分当前
    缓存快照与历史陈旧产物），返回带状态标签的嵌套字典。

    参数
    ----
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None, optional
        日志目标。

    返回
    -------
    dict[int, dict]
        ``{conf_id: entry}``，entry 含：
        - ``combined``：combined OPE 数组（_load_any 加载）；
        - ``metadata_status``：``'validated'``（属性完整合法且源未 stale）、
          ``'missing'``（无属性）、``'invalid'``（属性损坏/不一致）、
          ``'stale'``（metadata 合法但 source_identity 为 stale/unavailable
          时被降级标记）；
        - ``source_identity_status``：_read_ope_source_identity_status 的值
          （``missing/invalid/unverified/validated/stale/unavailable``）；
        - 若元数据状态为 'validated'（按源码判断在 stale 降级**之前**的
          metadata_status）则附 ``channel_specs``（metadata[0]）与
          ``combined_spec``（metadata[1]）；
        - 若 metadata_status 为 validated 但 source_status 属
          stale/unavailable：源码先算出 `metadata_valid = (metadata_status
          == 'validated')`，再把 metadata_status 改为 'stale' 并 warn；
          仍会按 metadata_valid 附 specs（历史产物可读但**不**视为缓存命中）。

    异常
    ----
    - 损坏 HDF5 可能在 _load_any 读取 combined 时抛 OSError；
      _read_ope_metadata/_read_ope_source_identity_status 内部捕获异常并
      返回状态字符串，通常不抛；
    - conf 目录名非整数；
    - 注意 _read_ope_metadata/_read_ope_source_identity_status 内部捕获
      异常返回状态字符串，一般不抛。

    算法步骤
    --------
    1. data_dir 不存在返回 {};
    2. 每个 conf* 目录：构造 comb 基路径；仅当 comb+'.h5' 或 comb+'.npy'
       存在时：
       a. entry={'combined': _load_any(comb)}；
       b. metadata_status, metadata = _read_ope_metadata(comb)（只读 HDF5
          属性；旧 npy 无 h5 → 'missing'）；
       c. metadata_valid = (metadata_status == 'validated')；
       d. source_status = _read_ope_source_identity_status(comb, int(cid))；
       e. entry['source_identity_status']=source_status；
       f. 若 metadata_status=='validated' 且 source_status in ('stale',
          'unavailable')：metadata_status='stale' 并 warn 日志（说明读的是
          历史产物、不当作缓存命中）；
       g. entry['metadata_status']=metadata_status；
       h. 若 metadata_valid：附 channel_specs/combined_spec；
       i. ope[int(cid)]=entry；
    3. 若 ope 非空打印加载组态数；返回。

    Notes
    -----
    - 与 load_2pt/3pt 不同，这里只加载 combined OPE，不加载三个分量；
    - metadata_status 的降级仅影响返回字典标签与 warning，不会拒绝加载
      combined 数组（分析层可自行检查状态决定是否使用）；
    - 缓存路径基于旧式 ``ope_combined_conf{cid}``（非 strict cache hash
      命名），读取不校验契约/SHA；仅做 metadata/源状态**分类**；
    - 旧 .npy 产物 metadata_status='missing'、source_status='missing'，
      仍会被加载 combined（保持向后兼容）；
    - 组态目录中若没有 combined 文件（例如只算过分量）将被跳过；
    - metadata tuple 顺序为 (channel_metadata(list), combined_spec(dict))。
    """
    ope = {}
    data_dir = os.path.join(run_dir, 'data')
    if not os.path.isdir(data_dir):
        return ope
    for name in os.listdir(data_dir):
        if not name.startswith('conf'):
            continue
        cid = name[4:]
        cdir = os.path.join(data_dir, name)
        comb = os.path.join(cdir, f'ope_combined_conf{cid}')
        if os.path.exists(comb + '.h5') or os.path.exists(comb + '.npy'):
            entry = {
                'combined': _load_any(comb),
            }
            metadata_status, metadata = _read_ope_metadata(comb)
            metadata_valid = metadata_status == 'validated'
            source_status = _read_ope_source_identity_status(comb, int(cid))
            entry['source_identity_status'] = source_status
            if (metadata_status == 'validated'
                    and source_status in ('stale', 'unavailable')):
                metadata_status = 'stale'
                _warn(
                    logger,
                    f"conf={cid}: canonical OPE gauge source identity is "
                    f"stale ({source_status}); loading the historical "
                    "combined artifact without treating it as a cache hit")
            entry['metadata_status'] = metadata_status
            if metadata_valid:
                entry['channel_specs'] = metadata[0]
                entry['combined_spec'] = metadata[1]
            ope[int(cid)] = entry
    if ope:
        _info(logger, f"Loaded combined OPE for {len(ope)} configs")
    return ope


def step_analysis(config, run_dir, logger):
    """分析阶段：有效质量 Jackknife、连通 3pt ratio 与不相连胶子 ratio。

    目的
    ----
    ``run_pipeline`` 的 ``analysis`` 步骤入口：加载 2pt/3pt/OPE 数据，调用
    ``pyqcd.analysis`` 的 Jackknife/拟合例程，产出有效质量/关联函数均值
    与误差、连通三点比值（若 3pt 存在）、不相连比值拟合（若 OPE 存在且
    组态数 ≥2），并将每组量以 HDF5（save_array 规范化）存到
    ``<run_dir>/data/analysis/``；返回供后续 plots/report 使用的字典。

    参数
    ----
    config : dict
        管线配置，必需 ``conf_ids``；其他字段不在此函数使用。
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None
        日志目标。

    返回
    -------
    dict
        ``{'meff': meff_res, 'connected_ratio': ratio_conn,
        'disconnected_ratio': ratio_disc}``：
        - meff：``run_meff_jackknife(corr2, conf_ids, NT=NT, ALttc=ALttc,
          logger=logger)`` 的返回值（含每粒子/动量 meff_mean/err、plateau、
          E0/E0_err 等键）；
        - connected_ratio：``run_3pt_ratio(corr2, corr3, conf_ids,
          logger=logger)`` 结果（空 dict 若无 3pt）；键如 proton_P0；
        - disconnected_ratio：``run_disconnected_ratio(corr2, ope, conf_ids,
          run_dir, logger=logger, NT=NT, NX=NX)`` 结果（空 dict 若无 OPE
          或 Nconf<2）。

    异常
    ----
    - ``FileNotFoundError``/``OSError``：load_* 读取产物失败；
    - ``run_meff_jackknife``/``run_3pt_ratio``/``run_disconnected_ratio``
      的拟合/形状/输入异常（如某组态缺失通道键）；
    - ``save_array`` IO 异常；
    - ``KeyError``：config 缺 'conf_ids'；
    - load_ope/load_3pt 无数据不会抛，但日志 warn 并跳过对应步骤。

    关键步骤
    --------
    1. 创建 ``data/analysis`` 目录；
    2. 延迟 import 三个分析函数（避免导入包时的重依赖/循环）；
    3. corr2=load_2pt；对 conf_ids 调
       ``run_meff_jackknife(..., NT=NT, ALttc=ALttc, logger=logger)``；
    4. 对定义的四通道映射：
       ``('proton','P0','corr_pp_P0'), ('proton','P2','corr_pp_P2'),
       ('pion','P0','corr_pion_P0'), ('pion','P2','corr_pion_P2')``
       取 meff_res[f'{particle}_{mom}']，循环 q/base:
       meff_mean→meff_<p>_<m>_mean, meff_err→..._err,
       corr_mean→corr_<p>_<m>_mean, corr_err→..._err；写
       ``save_array(an_dir/{base}_{particle}_{mom}_{tag}.npy, res[q], logger)``
       （实际 .h5）；
       （注意第三列 key 变量未用于取帧，仅固定遍历四通道；若 meff_res 缺
       某键会 KeyError）；
    5. corr3=load_3pt；若非空：``run_3pt_ratio(corr2, corr3, conf_ids,
       logger=logger)``；对四个 (had,mom) 取 res=ratio_conn.get(...)，存在
       则保存 ratio_{had}_{mom}_mean.npy/err.npy；空则 warn "No 3pt data —
       skipping connected ratio"；
    6. ope=load_ope；若非空：
       - 若 len(conf_ids) >= 2 → run_disconnected_ratio(corr2, ope,
         conf_ids, run_dir, logger=logger, NT=NT, NX=NX)；
       - 否则 warn "Nconf<2 —— 不相连 ratio 拟合统计上无意义，跳过（全量
         ≥2 组态时启用，与基线一致）"；
       若空 warn "No OPE data — skipping disconnected ratio"；
    7. 返回三字典。

    Notes
    -----
    - 所有保存路径以 ``.npy`` 传入 save_array，实际写入同名 ``.h5``；后续
      step_plots/step_report 用 _array_exists/_load_any 兼容两种格式；
    - 若 corr2 缺少某通道（例如 config['channels'] 只跑了部分通道），
      run_meff_jackknife 可能不返回对应键，随后
      ``meff_res[f'{particle}_{mom}']`` 直接索引会 KeyError 使整个分析步
      失败；调用方应保证四通道 2pt 数据齐全；
    - 组态数 <2 时跳过 disconnected（Jackknife 协方差无统计意义），与
      基线行为一致；
    - 不检查 OPE metadata_status/source_identity_status；即使 stale 仍传入
      分析（load_ope 已加载历史产物）；
    - 计算出的 meff_res 等均为 numpy 数组/标量，通过 return 交给
      step_plots/step_report；step_report 还会从磁盘再读 ratio/OPE fit。
    """
    an_dir = os.path.join(run_dir, 'data', 'analysis')
    os.makedirs(an_dir, exist_ok=True)

    from ..analysis import (
        run_meff_jackknife as _run_meff_jackknife,
        run_3pt_ratio as _run_3pt_ratio,
        run_disconnected_ratio as _run_disconnected_ratio,
    )

    corr2 = load_2pt(run_dir, logger)
    meff_res = _run_meff_jackknife(corr2, config['conf_ids'], NT=NT,
                                   ALttc=ALttc, logger=logger)
    for particle, mom, key in [
        ('proton', 'P0', 'corr_pp_P0'), ('proton', 'P2', 'corr_pp_P2'),
        ('pion', 'P0', 'corr_pion_P0'), ('pion', 'P2', 'corr_pion_P2'),
    ]:
        res = meff_res[f'{particle}_{mom}']
        for q, base in [('meff_mean', 'meff'), ('meff_err', 'meff'),
                        ('corr_mean', 'corr'), ('corr_err', 'corr')]:
            tag = 'mean' if q.endswith('mean') else 'err'
            save_array(os.path.join(an_dir, f'{base}_{particle}_{mom}_{tag}.npy'),
                       res[q], logger)

    ratio_conn = {}
    corr3 = load_3pt(run_dir, logger)
    if corr3:
        ratio_conn = _run_3pt_ratio(corr2, corr3, config['conf_ids'],
                                    logger=logger)
        for had, mom in [('proton', 'P0'), ('proton', 'P2'),
                         ('pion', 'P0'), ('pion', 'P2')]:
            res = ratio_conn.get(f'{had}_{mom}')
            if res is None:
                continue
            save_array(os.path.join(an_dir, f'ratio_{had}_{mom}_mean.npy'),
                       res['R'], logger)
            save_array(os.path.join(an_dir, f'ratio_{had}_{mom}_err.npy'),
                       res['R_err'], logger)
    else:
        _warn(logger, "No 3pt data — skipping connected ratio")

    ratio_disc = {}
    ope = load_ope(run_dir, logger)
    if ope:
        if len(config['conf_ids']) >= 2:
            ratio_disc = _run_disconnected_ratio(corr2, ope, config['conf_ids'],
                                                  run_dir, logger=logger, NT=NT,
                                                  NX=NX)
        else:
            _warn(logger, "Nconf<2 —— 不相连 ratio 拟合统计上无意义，跳过"
                          "（全量 ≥2 组态时启用，与基线一致）")
    else:
        _warn(logger, "No OPE data — skipping disconnected ratio")

    return {'meff': meff_res, 'connected_ratio': ratio_conn,
            'disconnected_ratio': ratio_disc}


# ═══════════════════════════════════════════════════════════════════
# 绘图（照抄 analyze.py plot_meff_results / plot_correlators /
#       plot_connected_ratio）
# ═══════════════════════════════════════════════════════════════════

def _plot_style_common(fig):
    """保留的绘图样式钩子（当前为 no-op）。

    目的
    ----
    占位函数：历史/接口预留的公共 matplotlib 样式设置入口，当前实现仅
    ``pass`` 不做任何事；调用方即使调用也不影响图。

    参数
    ----
    fig : matplotlib.figure.Figure
        目标图对象（未使用）。

    返回
    ----
    None

    异常
    ----
    不抛出。

    Notes
    -----
    - 不修改 fig 的布局/字体/颜色；如需样式请直接在各 plot_* 函数设置；
    - 保留该函数是为了与历史参考代码函数签名兼容，删除/改变可能影响
      import 方。
    """
    pass


def plot_meff_results(meff_results, run_dir, logger):
    """绘制四通道有效质量图 ``plots/meff_all_channels.png``。

    目的
    ----
    把 ``step_analysis``/``step_plots`` 得到的 meff 结果画成 2×2 面板：
    质子 P0/P2 与 pion P0/P2，含 Jackknife 误差棒、平台阴影、E0 拟合线、
    期望能量参考虚线；强制 matplotlib Agg 后端（无显示环境可用）。

    参数
    ----
    meff_results : dict
        ``{'{particle}_{mom}': res}``，res 至少含 ``meff_mean``、
        ``meff_err``（1D 数组），可选 ``plateau=(ps,pe)``、``E0``、
        ``E0_err``、``E_exp``；缺某通道则对应面板留空（不画）。
    run_dir : str
        运行根目录；图保存到 ``<run_dir>/plots/meff_all_channels.png``。
    logger : callable/logging.Logger/None
        日志目标（保存路径输出）。

    返回
    ----
    None

    异常
    ----
    - ``ImportError``：matplotlib 不可用；
    - ``KeyError``：存在的 res 缺 meff_mean/meff_err/E0/plateau；
    - ``OSError``：目录创建/保存失败；
    - 长度不一致导致 errorbar/axvspan 等 numpy/matplotlib 报错。

    绘图细节
    --------
    - 2×2 figure(12,9)，通道顺序 proton_P0,proton_P2,pion_P0,pion_P2；
    - 对每通道：t=arange(len(m))；errorbar(t,m,yerr=e,fmt='o',ms=4,capsize=2)；
    - 平台阴影 axvspan(ps, pe-1, alpha=0.15, color='C1')（注意右侧 pe-1
      是闭区间视觉约定，对应离散时间格点 ps..pe-1）；
    - 水平线 E0（C3 虚线）与 E_exp（C4 点线，缺省 0）；
    - 标题含 E0±E0_err 与 exp；x 轴 t，y 轴 ``$m_{\rm eff}$ [GeV]``；
    - suptitle 'Effective masses (Jackknife, 10 configs)'（固定文本，不随
      实际组态数变化）；grid(alpha=0.3)；tight_layout；
      savefig(dpi=150)；close(fig)。

    Notes
    -----
    - 若 meff_results 为 None/空，仍生成四留白面板并保存；
    - 使用 ``matplotlib.use('Agg')`` 设置全局后端（进程级副作用），适合无
      GUI 服务器；
    - 通道 res 不存在时 continue，面板坐标保持空白但不报错。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pdir = os.path.join(run_dir, 'plots')
    os.makedirs(pdir, exist_ok=True)
    channels = [('proton', 'P0'), ('proton', 'P2'),
                ('pion', 'P0'), ('pion', 'P2')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (particle, mom) in zip(axes.ravel(), channels):
        res = meff_results.get(f'{particle}_{mom}')
        if res is None:
            continue
        m, e = res['meff_mean'], res['meff_err']
        t = np.arange(len(m))
        ps, pe = res['plateau']
        ax.errorbar(t, m, yerr=e, fmt='o', ms=4, capsize=2)
        ax.axvspan(ps, pe - 1, alpha=0.15, color='C1')
        ax.axhline(res['E0'], color='C3', ls='--', lw=1)
        ax.axhline(res.get('E_exp', 0), color='C4', ls=':', lw=1)
        ax.set_title(f'{particle} P={mom}  E0={res["E0"]:.3f}±{res["E0_err"]:.3f} '
                     f'(exp {res.get("E_exp", 0):.2f})')
        ax.set_xlabel('t'); ax.set_ylabel(r'$m_{\rm eff}$ [GeV]')
        ax.grid(alpha=0.3)
    fig.suptitle('Effective masses (Jackknife, 10 configs)')
    fig.tight_layout()
    out = os.path.join(pdir, 'meff_all_channels.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    _info(logger, f"  Saved {out}")


def plot_correlators(meff_results, run_dir, logger):
    """绘制四通道两点关联函数对数图 ``plots/correlators_all_channels.png``。

    目的
    ----
    将各道 2pt 关联函数（Jackknife 均值与误差）画成 2×2 对数坐标图，用于
    检查指数衰减/有效质量平台质量；缺通道留白。

    参数
    ----
    meff_results : dict
        每个通道 res 需含 ``corr_mean``、``corr_err``（1D 数组，长度 NT）；
        可选其他键未使用。
    run_dir : str
        运行根目录；输出 ``<run_dir>/plots/correlators_all_channels.png``。
    logger : callable/logging.Logger/None
        日志目标。

    返回
    ----
    None

    异常
    ----
    - ``ImportError``：matplotlib 缺失；
    - ``KeyError``：res 缺 corr_mean/corr_err；
    - ``OSError``：目录/保存失败；
    - 空数组 c[0] 会 IndexError（标题访问 c[0]）。

    绘图细节
    --------
    - 2×2、figsize(12,9)、通道同上；
    - errorbar(t, |c|, yerr=ce, fmt='.', ms=4, capsize=0)；y 轴 log 刻度；
    - 标题 ``particle P=mom C(0)={c[0]:.4e}``（注意取原始 c[0] 而非 |c|）；
    - ylabel '|C(t)|'；grid(alpha=0.3, which='both')；
    - suptitle '2pt correlators (Jackknife mean)'；
    - tight_layout，savefig(dpi=150)，close。

    Notes
    -----
    - 对 c 取绝对值画图，若 c 含 0/NaN 对数轴会留空/警告；误差棒 ce 未
      取绝对值，若 ce 在某点大于 |c| 可在 log 轴下方延伸（matplotlib 行为）；
    - 同样固定 Agg 后端并生成空面板（若 dict 缺通道）。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pdir = os.path.join(run_dir, 'plots')
    os.makedirs(pdir, exist_ok=True)
    channels = [('proton', 'P0'), ('proton', 'P2'),
                ('pion', 'P0'), ('pion', 'P2')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (particle, mom) in zip(axes.ravel(), channels):
        res = meff_results.get(f'{particle}_{mom}')
        if res is None:
            continue
        c, ce = res['corr_mean'], res['corr_err']
        t = np.arange(len(c))
        ax.errorbar(t, np.abs(c), yerr=ce, fmt='.', ms=4, capsize=0)
        ax.set_yscale('log')
        ax.set_title(f'{particle} P={mom}  C(0)={c[0]:.4e}')
        ax.set_xlabel('t'); ax.set_ylabel('|C(t)|')
        ax.grid(alpha=0.3, which='both')
    fig.suptitle('2pt correlators (Jackknife mean)')
    fig.tight_layout()
    out = os.path.join(pdir, 'correlators_all_channels.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    _info(logger, f"  Saved {out}")


def plot_connected_ratio(ratio_results, run_dir, logger):
    """绘制连通三点/两点比值图 ``plots/ratio_3pt_all_channels.png``。

    目的
    ----
    展示 PJN/γ3 连通三点比值 R(τ) 与误差棒、0 与 1 参考线，验证 3pt/2pt
    比例归一/平台行为；四通道 2×2 面板。

    参数
    ----
    ratio_results : dict
        ``{'{had}_{mom}': res}``，每项需含 ``R``、``R_err``（1D 数组）及
        ``t_sep``；缺通道留白。
    run_dir : str
        运行根目录；输出 ``<run_dir>/plots/ratio_3pt_all_channels.png``。
    logger : callable/logging.Logger/None
        日志目标。

    返回
    ----
    None

    异常
    ----
    - ``ImportError``：matplotlib 缺失；
    - ``KeyError``：res 缺 R/R_err/t_sep；
    - ``OSError``：目录/保存失败。

    绘图细节
    --------
    - 2×2、figsize(12,9)、pairs proton_P0/P2,pion_P0/P2；
    - errorbar(τ,r,yerr=e,fmt='o',ms=4,capsize=2)；
    - 水平参考线 y=0（灰线）与 y=1（黑虚线）；
    - 标题含 had/P/mom、R(τ)、t_sep；
    - suptitle 'Connected 3pt/2pt ratios (PJN, γ₃)'（字体需支持下标 γ₃，
      缺失字形 matplotlib 可能 warning）；
    - tight_layout/savefig/close。

    Notes
    -----
    - 只有当 ``step_plots`` 传入非空 ratio_conn 时才会调用；若 ratio_conn
      为空 dict/None 则跳过，与 meff/correlators 始终生成不同；
    - 不检查 res 的 t_sep 与 R 长度是否一致。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pdir = os.path.join(run_dir, 'plots')
    os.makedirs(pdir, exist_ok=True)
    pairs = [('proton', 'P0'), ('proton', 'P2'), ('pion', 'P0'), ('pion', 'P2')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (had, mom) in zip(axes.ravel(), pairs):
        res = ratio_results.get(f'{had}_{mom}')
        if res is None:
            continue
        r, e = res['R'], res['R_err']
        tau = np.arange(len(r))
        ax.errorbar(tau, r, yerr=e, fmt='o', ms=4, capsize=2)
        ax.axhline(0, color='gray', lw=0.8)
        ax.axhline(1, color='k', ls='--', lw=0.8)
        ax.set_title(f'{had} P={mom}  R(τ)  (t_sep={res["t_sep"]})')
        ax.set_xlabel('τ'); ax.set_ylabel('R(τ)')
        ax.grid(alpha=0.3)
    fig.suptitle('Connected 3pt/2pt ratios (PJN, γ₃)')
    fig.tight_layout()
    out = os.path.join(pdir, 'ratio_3pt_all_channels.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    _info(logger, f"  Saved {out}")


def step_plots(config, run_dir, logger, meff_res=None, ratio_conn=None):
    """阶段调度：生成有效质量/关联函数/连通比值图，必要时从磁盘重建输入。

    目的
    ----
    ``run_pipeline`` 的 ``plots`` 步骤入口：优先使用 analysis 步骤内存中的
    meff_res/ratio_conn 画图；若未提供 meff_res（例如单独运行 plots 或
    从磁盘恢复），则从 ``data/analysis/`` 读取已保存的 meff/corr 数组，
    按预定平台窗重新计算加权 E0/E0_err 构造 meff 字典，然后统一调用三个
    绘图函数；返回（重建或传入的）meff_res 供 report 使用。

    参数
    ----
    config : dict
        管线配置；本函数未使用其字段（保留统一签名）。
    run_dir : str
        运行根目录；图写到 ``<run_dir>/plots/``。
    logger : callable/logging.Logger/None
        日志目标。
    meff_res : dict or None, optional
        若给出则视为已验证的 meff 字典直接用于画图；None 时触发磁盘重建。
        注意：空 dict ``{}`` 也视为“已提供”（不会重建，因为判断 is None）。
    ratio_conn : dict or None, optional
        连通 3pt 比值结果；仅在真值（非空）时调用 plot_connected_ratio。

    返回
    -------
    dict
        meff 字典（可能为新重建或原样返回传入对象）；供 step_report 使用。

    异常
    ----
    - ``ImportError``：matplotlib 不可用；
    - 磁盘重建时 ``_load_any`` 读取错误/缺 corr 数组 FileNotFoundError；
    - 画图内的 KeyError/OSError/数值索引错误（如平台窗空导致除零/空均值
      NaN 等；空 mask sum(w)=0 时 E0 变 nan 不抛，但 np.sqrt(0) 除法 warning）；
    - config 未使用，因此缺键不会在此抛错。

    磁盘重建算法（仅 meff_res is None）
    -----------------------------------
    1. an_dir=<run_dir>/data/analysis；
    2. 对四通道 (particle,mom)：
       - fm=an_dir/meff_{particle}_{mom}_mean，fe=..._err；仅当
         ``_array_exists`` 两者均真才处理，否则跳过该通道；
       - 读取 m,e（_load_any，支持 h5/npy/npz）；
       - 平台窗硬编码：proton→(4, min(NT-2,14))；pion→(5, min(NT-2,18))；
       - mask = isfinite(m[ps:pe]) & (e[ps:pe] > 0) & (m[ps:pe] > 0.01)；
       - w = 1/(e[ps:pe][mask]^2 + 1e-10)（反方差加权，1e-10 防零）；
       - E0 = sum(m*mask*w)/sum(w)（float）；E0_err = 1/sqrt(sum(w))；
       - E_exp：proton→1.0，pion→0.30；
       - corr_mean/err 从 disc 读取 corr_{particle}_{mom}_{mean,err}（无论
         文件是否存在；缺则此处 FileNotFoundError 会传播）；
       - 存入 meff_res[f'{particle}_{mom}']。
    3. 顺序调用 plot_meff_results、plot_correlators，若 ratio_conn 真值调用
       plot_connected_ratio；
    4. 返回 meff_res。

    Notes
    -----
    - 磁盘重建的 E0 是不确定度反方差加权平台均值（非 jackknife 拟合的输出
      复现，但与报告表格一致的再计算）；平台窗硬编码与历史报告一致；
    - 若 mask 全 False，sum(w)=0 → E0=0/0 产生 nan 与 warning，E0_err
      inf/nan，但不抛错（数组 mean 空除以 0 在 numpy 为 nan）；绘图标题
      格式仍可输出；
    - ``step_plots`` 不检查 config['conf_ids']；重建基于磁盘上实际存在的
      文件；
    - 返回的 meff_res 会被 step_report 用于摘要/报告；若传入空 dict 且
      ratio_conn None，则只保存空白图并返回空 dict（不重建）。
    """
    if meff_res is None:
        an_dir = os.path.join(run_dir, 'data', 'analysis')
        meff_res = {}
        for particle, mom in [('proton', 'P0'), ('proton', 'P2'),
                              ('pion', 'P0'), ('pion', 'P2')]:
            fm = os.path.join(an_dir, f'meff_{particle}_{mom}_mean')
            fe = os.path.join(an_dir, f'meff_{particle}_{mom}_err')
            if _array_exists(fm) and _array_exists(fe):
                m = _load_any(fm); e = _load_any(fe)
                # 平台窗口：proton [4,14)，pion [5,18)，上限不超 NT-2
                ps, pe = (4, min(NT - 2, 14)) if particle == 'proton' \
                    else (5, min(NT - 2, 18))
                mask = np.isfinite(m[ps:pe]) & (e[ps:pe] > 0) & (m[ps:pe] > 0.01)
                # 反方差权重（+1e-10 防除零）
                w = 1.0 / (e[ps:pe][mask] ** 2 + 1e-10)
                meff_res[f'{particle}_{mom}'] = {
                    'meff_mean': m, 'meff_err': e, 'plateau': (ps, pe),
                    'E0': float(np.sum(m[ps:pe][mask] * w) / np.sum(w)),
                    'E0_err': float(1 / np.sqrt(np.sum(w))),
                    'E_exp': 1.0 if particle == 'proton' else 0.30,
                    'corr_mean': _load_any(os.path.join(
                        an_dir, f'corr_{particle}_{mom}_mean')),
                    'corr_err': _load_any(os.path.join(
                        an_dir, f'corr_{particle}_{mom}_err')),
                }
    plot_meff_results(meff_res, run_dir, logger)
    plot_correlators(meff_res, run_dir, logger)
    if ratio_conn:
        plot_connected_ratio(ratio_conn, run_dir, logger)
    return meff_res


# ═══════════════════════════════════════════════════════════════════
# Step 8 — LaTeX 报告（照抄 report.py build_tex + step_report）
# ═══════════════════════════════════════════════════════════════════

_CHANNELS = [('proton', 'P0'), ('proton', 'P2'), ('pion', 'P0'), ('pion', 'P2')]


def _fmt(v, e):
    """把数值±误差格式化为 LaTeX 表格单元字符串。

    目的
    ----
    报告表格统一格式化：处理 None/NaN 与缺误差的显示；避免在 LaTeX 中出现
    ``nan``/``None``。

    参数
    ----
    v : float, int, or None
        中心值（如 E0）；None 或 ``float('nan')`` 时返回破折号。
    e : float, int, or None
        误差；None 或 NaN（Python float / 当前 NumPy 中作为 float 子类的
        np.float64）时只显示中心值（不带 ±）。其它无法被 NaN 判定捕获的
        非有限类型会被直接按 .3f 格式化（可能输出 'nan'）。

    返回
    ----
    str
        - 缺值：``'—'``（em dash）；
        - 只有值：``f'{v:.3f}'``；
        - 值±误差：``f'{v:.3f} ± {e:.3f}'``。

    异常
    ----
    - ``ValueError``/``TypeError``：v/e 非数值（非 None/float NaN）且不能
      格式化为 .3f；
    - 不会被 NaN 检查捕获的 numpy NaN 会格式化为 'nan' 而非 '—'（源码边界）。

    Notes
    -----
    - 输出单位由表头/调用处隐含（GeV），本函数不加单位；
    - 使用 Unicode '—'（要求 LaTeX 源 UTF-8 + ctex 支持）；
    - 字符串/列表等非数值会格式化失败。
    """
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    if e is None or (isinstance(e, float) and np.isnan(e)):
        return f'{v:.3f}'
    return f'{v:.3f} ± {e:.3f}'


# LaTeX 编译质量检查：诊断项名称 → 正则；出现在 xelatex stdout/stderr/log 中
# 任一文本则视为编译质量问题并抛 RuntimeError（严格验收要求）。
_LATEX_DIAGNOSTICS = (
    ('Overfull', re.compile(r'Overfull')),
    ('Float too large', re.compile(r'Float too large')),
    ('Missing character', re.compile(r'Missing character')),
)
# 错误消息中 tail 截断长度（保留末尾以便看到致命错误上下文）
_LATEX_OUTPUT_TAIL = 4000


def _latex_text(value):
    """将 subprocess 输出安全转换为可扫描文本。

    目的
    ----
    把 ``subprocess.run`` 返回的 stdout/stderr（可能是 bytes、None、str）
    统一转成可被正则搜索、可切尾的 str，并替换非法 UTF-8 字节，确保错误
    报告与诊断扫描不因解码问题崩溃。

    参数
    ----
    value : bytes, str, None, or object
        subprocess 输出或任何可 str 化的值。

    返回
    ----
    str
        - None → ``''``；
        - bytes → UTF-8 解码（``errors='replace'``，非法字节替换为 U+FFFD）；
        - 其他 → ``str(value)``。

    异常
    ----
    不抛出（除极端 object __str__ 异常）。

    Notes
    -----
    - ``bytes`` 分支统一 UTF-8；若 xelatex 输出本地编码（如 GBK）可能产生
      替换字符，但仅用于诊断消息/扫描；
    - 返回的文本可能非常大（整份 LaTeX log），后续用 ``_latex_tail`` 截断。
    """
    if value is None:
        return ''
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    return str(value)


def _latex_tail(value):
    """返回文本末尾 ``_LATEX_OUTPUT_TAIL``（4000）字符的尾部片段。

    目的
    ----
    在 xelatex 失败/诊断异常消息中只保留最后 4000 字符（错误通常位于 log
    末尾），避免抛出巨长消息；空文本用 ``'<empty>'`` 标记。

    参数
    ----
    value : bytes, str, None, or object
        输入文本/输出；先经 ``_latex_text`` 转 str。

    返回
    ----
    str
        非空文本返回 ``text[-4000:]``；空文本返回 ``'<empty>'``。

    异常
    ----
    不抛出（除 _latex_text 极端异常）。

    Notes
    -----
    - Unicode 字符按码点切，可能切开字形但不影响文本诊断；
    - 纯展示 helper，不参与编译成功判定。
    """
    text = _latex_text(value)
    return text[-_LATEX_OUTPUT_TAIL:] if text else '<empty>'


def _report_log_contents(path):
    """读取本遍生成的 log；首次编译尚未创建 log 属正常情况。

    目的
    ----
    在每遍 xelatex 后捕获 ``physics_report.log`` 的完整内容，用于扫描
    Overfull/Float too large/Missing character 诊断及失败时附 log tail。

    参数
    ----
    path : str
        日志文件路径（通常 ``<run_dir>/physics_report.log``）。

    返回
    ----
    str
        文件内容（UTF-8，非法字节 replace）；文件不存在（首次编译前/未产生
        log）返回空字符串。

    异常
    ----
    - ``FileNotFoundError`` 被捕获返回 ``''``；
    - 其他 OSError（权限/IO 错误）在源码中**未捕获**（只 except
      FileNotFoundError），会向上传播；
    - 解码错误被 ``errors='replace'`` 吞掉。

    Notes
    -----
    - 每遍编译后读一次 log（同一路径被 xelatex 覆盖）；返回值被存入
      latex_outputs 列表用于后续诊断；
    - 若 log 不是 UTF-8 会替换非法字节；不做大小限制（tex 报告 log 可能
      数 MB，但此处仅在内存扫描）。
    """
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as log:
            return log.read()
    except FileNotFoundError:
        return ''


def _report_file_signature(path):
    """返回文件身份/时间快照，用于拒绝沿用旧 PDF。

    目的
    ----
    在运行 xelatex 前后各取一次 PDF 的 stat 签名，确认两遍编译后确实产生了
    新 PDF（而非旧文件残留/LaTeX 未写成功）；相同则报告失败。

    参数
    ----
    path : str
        PDF 路径。

    返回
    -------
    tuple or None
        文件存在时返回 ``(st_dev, st_ino, st_size, st_mtime_ns)`` 四元组用于
        相等性比较；不存在返回 None。

    异常
    ----
    - ``FileNotFoundError`` 被捕获→None；
    - 其他 OSError（权限等 stat 失败）向上传播。

    Notes
    -----
    - 签名含 dev/ino（inode 变化表示重建文件）、size、mtime_ns；即使旧 PDF
      在同纳秒被覆盖且大小相同，inode 也可能变化（若非原地覆写）；但 xelatex
      可能原地写相同 inode/大小且 mtime_ns 精度不足——实际作为“未重新生成”
      的启发式判断；
    - 调用逻辑：step_report 先 `pdf_before = signature(pdf)`，两遍成功且 pdf
      存在后，若 `pdf_before is not None and signature(pdf)==pdf_before` 则
      RuntimeError；
    - 若编译前 PDF 不存在（pdf_before=None），只要求两遍后文件存在即可。
    """
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _report_plateau_cell(meff):
    """返回平台表格单元格及点数，缺平台时不构造数值区间。

    目的
    ----
    为报告有效质量表格安全生成平台区间 LaTeX（如 ``$[4,14]$``）与点数：
    对缺失/非法 plateau（None、长度非 2、非有限、pe<=ps）返回占位
    ``'无平台数据'`` 和 ``'—'``，避免生成无效 LaTeX。

    参数
    ----
    meff : dict
        meff 结果字典；读取 ``'plateau'`` 与可选 ``'npts'``。

    返回
    -------
    tuple[str, object]
        ``(平台单元格文本, 点数)``：
        - 正常：``(f'$[{ps},{pe}]$', meff.get('npts', '—'))``；
        - 异常：``('无平台数据', '—')``。

    异常
    ----
    不抛出 ValueError/TypeError（try 块内捕获）；但 ``plateau =
    meff.get('plateau')`` 位于 try 之前，若传入非 dict 对象会在该行抛
    AttributeError（正常 meff 为 dict 不触发）。

    Notes
    -----
    - 区间文本输出 ``$[ps,pe]$``（闭区间标签；图中 axvspan(ps,pe-1)
      视觉覆盖 ps..pe-1 格点，与半开平台窗口约定对应）；
    - 不做类型强转：ps/pe 若为 numpy 标量会原样格式化进字符串（如 np.int64
      显示数字），若为 float（如 4.0）则显示 4.0；
    - pe<=ps 视为非法平台返回占位。
    """
    plateau = meff.get('plateau')
    try:
        if plateau is None or len(plateau) != 2:
            raise ValueError
        ps, pe = plateau
        if not bool(np.isfinite(ps) and np.isfinite(pe) and pe > ps):
            raise ValueError
    except (TypeError, ValueError):
        return '无平台数据', '—'
    return f'$[{ps},{pe}]$', meff.get('npts', '—')


def build_tex(summary, run_dir, meff_vals, connected_ratio, disconn,
              conf_corrs):
    """生成中文物理分析报告 ``physics_report.tex`` 的完整 LaTeX 源串。

    目的
    ----
    依据本轮运行摘要/有效质量/连通比值/不相连拟合/组态关联函数一致性，
    填充冻结基线模板（article + ctex/Fandol 字体 + booktabs 表格 + 公式），
    生成中文物理分析报告文本（test0 风格），由 ``step_report`` 落盘并用
    xelatex 编译两遍。

    参数
    ----
    summary : dict
        运行摘要字典（来自 ``step_report``）：
        - ``conf_ids``（缺省 CONF_IDS）、``precision``（缺省 'complex64'）、
          ``nev1``（缺省 100）、``timing_s``（{step: 秒}）；本函数通过
          ``summary.get(...)`` 读取这些字段。
    run_dir : str
        运行目录（当前 build_tex 函数体内**未使用**，保留接口统一）。
    meff_vals : dict
        ``{f'{had}_{mom}': {'E0','E0_err','E_exp','plateau','npts'}}``；
        用于有效质量表行；缺键用空 dict 产生占位/破折号。
    connected_ratio : dict
        ``{f'{had}_{mom}': {'R','R_err',...}}``；有 R 时取 ``t_mid = min(len(R)-1, 4)``
        的 R[t_mid] ± R_err[t_mid] 构造连通比值表行；缺通道不产生行。
    disconn : dict
        不相连分析结果 dict：若含 ``'proton'`` 键，则取
        {'c0','c1','dE','chi2'}（各为数组，shape 的轴1为 z），对
        z in [0,4,8,12,16,20] 且 z < c0.shape[1] 的列取各数组[:, z] 的均值
        构造表格行（c0/c1/dE/chi2 均值）。
    conf_corrs : dict
        ``{cid: {'corr_pp_P0': arr, ...}}`` 组态 2pt 数组；用于计算每个
        通道 C(0) 的组态均值/相对离散度（std/|mean|*100%）构造一致性表；
        通道选择规则：质子读 ``corr_pp``，pion 读 ``corr_pion``；取
        c[mom][0]。

    返回
    -------
    str
        完整 LaTeX 源码（含文档类/宏包/标题/摘要/目录/理论/结果表格/讨论/
        结论/参考文献），可写入 ``physics_report.tex``。报告日期用
        ``datetime.now().strftime('%Y年%m月%d日')`` 动态生成嵌入。

    异常
    ----
    - ``KeyError``/``IndexError``：disconn['proton'] 缺子键、数组列越界
      （源码仅按 c0.shape[1] 检查，若 c1/dE/chi2 更窄会 IndexError）、
      R 或 R_err 长度不匹配；
    - 数值警告：conf_corrs 相对离散度 ``std/abs(mean)*100`` 在均值为 0 时
      np.mean 返回 numpy 浮点，除零产生 inf/nan（numpy warning，不抛
      ZeroDivisionError）；
    - ``ValueError``/TypeError：meff_vals 中某字段类型不支持 :.3f（如字符串）。

    关键组装步骤
    ------------
    1. 从 summary 取 conf_ids/precision/nev1；
    2. meff_rows：四通道读取 E0/E0_err/E_exp，用 ``_fmt`` 和
       ``_report_plateau_cell`` 拼 booktabs 行；
    3. ratio_rows：四通道若 R 非 None，取 t_mid=min(len(R)-1,4) 处值与误差
       拼行；
    4. disc_rows：若 disconn['proton'] 存在，取 c0/c1/dE/chi2 对 z 采样列
       均值拼行（c0/c1/dE 用 %.3f，chi2 用 mean %.2g）；
    5. timing_rows：summary.timing_s 排序后每步骤一行（%.1f s）；
    6. cfg_rows：conf_corrs 按通道收集各 cid 的 C(0)，计算 mean、
       std/abs(mean)*100% 行；
    7. 返回拼接好的 LaTeX 原始字符串（模板中包含动态数字/表格行/日期）。

    Notes
    -----
    - 函数内 LaTeX 模板是**巨大 f-string/原始字符串拼接体**，输出的每个
      字符都进入最终 .tex；修改报告内容需保持 LaTeX 可编译（xelatex 两遍、
      Overfull=0 等检查由 step_report 执行）；
    - ``run_dir`` 与 ``summary['run_dir']`` 在当前实现未出现在模板正文中
      （路径不打印进报告）；
    - `summary` 的版本固定写 'test0' 由 step_report 设置，不在本函数；
    - 参考文献为固定 4 条（zhang2019/fan2021/ji2013/peardon2009）；
    - 表格行生成使用本函数外闭合变量（meff_rows 等）通过字符串拼接 + 嵌入
      模板；模板内不执行逻辑，只替换文本；
    - 缺平台等场景依赖 `_report_plateau_cell` 返回占位字符串，保证 LaTeX
      不出现 nan/None；
    - 本函数不读写文件（纯字符串构造）。
    """
    conf_ids = summary.get('conf_ids', CONF_IDS)
    precision = summary.get('precision', 'complex64')
    nev1 = summary.get('nev1', 100)

    meff_rows = []
    for had, mom in _CHANNELS:
        m = meff_vals.get(f'{had}_{mom}', {})
        e0 = m.get('E0'); e0e = m.get('E0_err'); ee = m.get('E_exp')
        plateau_cell, npts = _report_plateau_cell(m)
        meff_rows.append(
            f"    {had} & $P={{{mom}}}$ & {_fmt(e0, e0e)} & {_fmt(ee, None)}"
            f" & {plateau_cell} & {npts} \\\\")

    ratio_rows = []
    for had, mom in _CHANNELS:
        r = connected_ratio.get(f'{had}_{mom}', {})
        R = r.get('R'); Re = r.get('R_err')
        if R is not None:
            t_mid = min(len(R) - 1, 4)
            ratio_rows.append(
                f"    {had} & $P={{{mom}}}$ & ${R[t_mid]:+.4f} \\pm {Re[t_mid]:.4f}$ \\\\")

    disc_rows = []
    disc = disconn.get('proton') if isinstance(disconn, dict) else None
    if disc:
        c0, c1, dE = disc['c0'], disc['c1'], disc['dE']
        chi2 = disc['chi2']
        for z in [0, 4, 8, 12, 16, 20]:
            if z >= c0.shape[1]:
                continue

            def s(arr):
                """对数组第 z 列取均值并按 3 位小数格式化（build_tex 内部 helper）。

                参数：``arr`` 二维（或多维首轴为样本、第 1 轴为 z）数组。
                返回：字符串均值（%.3f）。异常：列越界/非数值抛 IndexError/
                TypeError。Notes：闭包捕获循环变量 z；仅用于生成 LaTeX 表格
                单元格。"""
                return f"{arr[:, z].mean():.3f}"
            disc_rows.append(
                f"    {z} & ${s(c0)}$ & ${s(c1)}$ & ${s(dE)}$ & ${chi2[:, z].mean():.2g}$ \\\\")

    timing = summary.get('timing_s', {})
    timing_rows = "\n".join(
        f"    {step} & {t:.1f} s \\\\" for step, t in sorted(timing.items()))

    cfg_rows = []
    if conf_corrs:
        for had, mom in _CHANNELS:
            vals = []
            for cid in conf_ids:
                c = conf_corrs.get(cid, {}).get(
                    'corr_pp' if had == 'proton' else 'corr_pion')
                if c is not None and mom in c and len(c[mom]):
                    vals.append(c[mom][0])
            if vals:
                mean, std = np.mean(vals), np.std(vals)
                cfg_rows.append(
                    f"    {had} P{mom} & {mean:.4e} & {std/abs(mean)*100:.1f}\\% \\\\")

    tex = r"""% ===========================================================================
%  格点QCD GPU蒸馏计算管线 — 物理分析报告 (test0 / pyqcd)
%  Physical Analysis Report — test0 (pyqcd 调用)
% ===========================================================================
\documentclass[11pt,a4paper]{article}
\usepackage[UTF8]{ctex}
\setCJKmainfont{FandolSong-Regular.otf}[BoldFont=FandolSong-Bold.otf,ItalicFont=FandolKai-Regular.otf]
\setCJKsansfont{FandolHei-Regular.otf}[BoldFont=FandolHei-Bold.otf]
\setCJKmonofont{FandolFang-Regular.otf}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{physics}
\usepackage{braket}
\usepackage{bm}
\usepackage[margin=2.5cm]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
\usepackage{enumitem}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{multirow}
\usepackage{array}

\newcommand{\gev}{\;\mathrm{GeV}}
\newcommand{\fm}{\;\mathrm{fm}}
\newcommand{\fmto}{\;\mathrm{fm}^{-1}}
\newcommand{\meff}{m_{\mathrm{eff}}}
\newcommand{\Nconf}{N_{\mathrm{conf}}}
\newcommand{\Nev}{N_{\mathrm{ev}}}
\newcommand{\Nt}{N_t}
\newcommand{\Nx}{N_x}
\newcommand{\tsep}{t_{\mathrm{sep}}}
\newcommand{\Ctwo}{C^{(2)}}
\newcommand{\Cthree}{C^{(3)}}
\newcommand{\Em}{E^{(0)}}
\newcommand{\pmom}{p_z}
\newcommand{\apm}{a^{-1}}
\newcommand{\jack}{\mathrm{JK}}
\newcommand{\gmu}{\gamma_\mu}

\title{\textbf{格点QCD GPU蒸馏计算管线物理分析报告}\\[0.3em]
       \large 顶点函数、Wick收缩、动态收缩与关联函数分析 (test0 — pyqcd)}
\author{张鑫\thanks{中国科学院近代物理研究所 (IMP, CAS)}}
\date{""" + datetime.now().strftime('%Y年%m月%d日') + r"""}

\begin{document}
\maketitle

\begin{abstract}
本报告基于格点QCD蒸馏(Distillation)框架，在GPU (CUDA) 上实现了完整的关联函数计算管线：
顶点函数($VdV$/$VVV$)、Wick收缩分析、动态收缩、以及两点($pp$/$pn$)、OPE、三点($PJN$)、
四点($PJNNJNp$)关联函数，并进行Jackknife/有效质量/三点比值($ratio_{3p}$)统计分析。
本运行由 `pyqcd.testing.regression.distillation` 调用 pyqcd 包完成。
计算使用CLQCD合作组的规范组态
($\beta=6.20$, $24^3\times72$, $a\approx0.1053\;\fm$, $\apm\approx1.874\;\gev$)，
共 """ + str(len(conf_ids)) + r""" 个组态（""" + ', '.join(map(str, conf_ids)) + r"""），
计算精度 """ + precision + r"""。
\end{abstract}

\tableofcontents
\newpage

\section{引言}
LaMET (Large Momentum Effective Theory) 计算大动量下的准分布 (quasi-distribution)
关联函数并做微扰匹配，得到光锥 parton 分布函数。胶子 PDF 涉及不相连(disconnected)图，
其中三点函数可分解为质子两点函数与胶子算符 (OPE) 两部分的乘积。本报告由 test0 套件
调用 pyqcd 包实现（逻辑照抄成功实例 docker-v20260805，自包含）。

\section{理论框架}
\subsection{格点系综参数}
\begin{table}[h]
\centering
\caption{格点系综参数 (表~\ref{tab:ensemble})}
\label{tab:ensemble}
\begin{tabular}{ll}
\toprule
参数 & 值 \\
\midrule
$\beta$ & 6.20 (Clover Wilson) \\
格点 & $24^3\times72$ \\
格距 $a$ & 0.1053 fm \\
逆格距 $\apm$ & $\approx 1.874$ GeV \\
本征矢数 $\Nev$ / $N_{\mathrm{ev,1}}$ & 100 / """ + str(nev1) + r""" \\
动量 & $P=(0,0,0)$, $P=(0,0,2)$ \\
组态数 $\Nconf$ & """ + str(len(conf_ids)) + r""" \\
精度 & """ + precision + r""" \\
\bottomrule
\end{tabular}
\end{table}

\subsection{蒸馏方法与顶点函数}
蒸馏 (distillation) 方法把夸克传播子投影到拉普拉斯算符的低模空间：
\[ \tau_{ij}(t_s,t_f) = v^\dagger_i(t_s)\, M^{-1}(t_s,t_f)\, v_j(t_f). \]
两点关联函数所需的顶点函数为
\begin{equation}
V^{VdV}_{mn}(\mathbf{p}) = \sum_{\mathbf{x}} e^{-i\mathbf{p}\cdot\mathbf{x}}\,
    v^\dagger_m(\mathbf{x})\, v_n(\mathbf{x}),
\label{eq:VdV}
\end{equation}
\begin{equation}
V^{VVV}_{m n l}(\mathbf{p}) = \sum_{\mathbf{x}} e^{-i\mathbf{p}\cdot\mathbf{x}}\,
    \varepsilon_{abc}\, v^a_m(\mathbf{x})\, v^b_n(\mathbf{x})\, v^c_l(\mathbf{x}),
\label{eq:VVV}
\end{equation}
其中 $VdV$ 用于介子，$VVV$ 用于重子（质子/中子）。

\subsection{两点关联函数与有效质量}
源平均后的两点函数为
\[ C(t) = \frac{1}{\Nt}\sum_{t_s} C(t_s,\, t_s + t). \]
有效质量的对数形式与双曲余弦形式为
\begin{equation}
\meff(t) = \ln\frac{C(t)}{C(t+1)}\cdot\frac{\hbar c}{a}, \qquad
\meff(t) = \operatorname{arccosh}\frac{C(t+2)+C(t)}{2C(t+1)}\cdot\frac{\hbar c}{a}.
\label{eq:meff}
\end{equation}

\subsection{三点/两点比值}
连通的三点函数 $C^{(3)}(\tau)$（质子-矢量流-核子）与两点函数 $C^{(2)}$ 的比值采用
lqcddb 的 $ratio_{3p}$ 公式，包含 $\sqrt{\cdots}$ 因子。不相连胶子比值则按
huangcl 的 code\_1.py 算法构造：
\begin{equation}
C^{(3)}(t, \tau, z) = C^{(2)}(t)\, O(z,\tau),
\qquad R(t,\tau,z) = \frac{C^{(3)} - C^{(2)}\braket{O}}{C^{(2)}},
\end{equation}
并对每个 $z$ 做关联拟合 $R(t,\tau) = c_0 + c_1 e^{-dE\,\tau} + c_1 e^{-dE\,(t-\tau)}$。

\section{计算方法 (GPU管线)}
管线步骤：
\begin{enumerate}
    \item 顶点函数：$VdV$/$VVV$（GPU，按时间片流式计算）
    \item Wick收缩分析 + 动态收缩（lqcddb 引擎，注册表 + einsum 计划缓存）
    \item 关联函数：2pt ($pp$/$pn$/pion)、OPE (胶子算符)、3pt ($PJN$)、4pt ($PJNNJNp$)
    \item 统计分析：Jackknife、有效质量、$ratio_{3p}$（code\_1.py 形式）
    \item 绘图与 LaTeX 报告
\end{enumerate}
全部中间结果与日志均保存在版本目录中。

\section{结果与分析}
\subsection{两点关联函数与有效质量}
表~\ref{tab:meff} 给出各道的有效质量（Jackknife，加权平台）。
\begin{table}[h]
\centering
\caption{有效质量 (加权平台) (表~\ref{tab:meff})}
\label{tab:meff}
\begin{tabular}{llccccl}
\toprule
粒子 & 动量 & $E_0$ [GeV] & 期望 [GeV] & 平台 & 点数 \\
\midrule
""" + '\n'.join(meff_rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\subsection{三点/两点连通比值}
表~\ref{tab:ratio} 给出 $\gamma_3$（$z$方向）分量的比值 $R(\tau)$。
\begin{table}[h]
\centering
\caption{连通三点/两点比值 (表~\ref{tab:ratio})}
\label{tab:ratio}
\begin{tabular}{llc}
\toprule
粒子 & 动量 & $R(\tau{\approx}4)$ \\
\midrule
""" + '\n'.join(ratio_rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\subsection{不相连胶子比值与拟合}
表~\ref{tab:disc} 给出质子 $P_z=2$ 道不相连比值按 code\_1.py 拟合的参数。
\begin{table}[h]
\centering
\caption{不相连比值拟合参数 $R=c_0+c_1e^{-dE\,\tau}+c_1e^{-dE\,(t-\tau)}$ (表~\ref{tab:disc})}
\label{tab:disc}
\begin{tabular}{lcccc}
\toprule
$z$ & $c_0$ & $c_1$ & $dE$ & $\chi^2/\mathrm{dof}$ \\
\midrule
""" + '\n'.join(disc_rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\subsection{组态一致性}
表~\ref{tab:config} 给出各道 $C(0)$ 的组态间离散程度。
\begin{table}[h]
\centering
\caption{各道 $C(0)$ 组态一致性 (表~\ref{tab:config})}
\label{tab:config}
\begin{tabular}{lcc}
\toprule
道 & $\braket{C(0)}$ & 相对离散度 \\
\midrule
""" + '\n'.join(cfg_rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\subsection{计算耗时}
\begin{table}[h]
\centering
\caption{分步耗时 (表~\ref{tab:timing})}
\label{tab:timing}
\begin{tabular}{lr}
\toprule
步骤 & 耗时 \\
\midrule
""" + timing_rows + r"""
\bottomrule
\end{tabular}
\end{table}

\section{讨论与展望}
当前运行使用单精度 (complex64)、$\Nev=100$、$\Nconf=""" + str(len(conf_ids)) + r"""$。
$pn$（质子-中子）两点函数因味守恒而恒为零（质子 $uud$ 与中子 $udd$ 味结构不同），
这与理论预期一致。动量 $P=(0,0,2)$ 对应物理动量
$p_z = \frac{2\pi\cdot 2}{24\,a}\approx 0.981\;\gev$。后续工作可增加本征矢数目、
组态数目、动量涂抹、多源与 GEVP 以改善激发态污染。

\section{结论}
\begin{enumerate}
    \item 完整实现了从顶点函数到四点关联函数的 GPU 蒸馏管线（pyqcd 调用）。
    \item 两点函数与有效质量分析通过 Jackknife 获得统计误差。
    \item 三点 ($PJN$) 与四点 ($PJNNJNp$) 关联函数及比值分析完成。
    \item OPE 胶子算符按 donghx 算法计算并与两点函数组合成不相连比值。
\end{enumerate}

\begin{thebibliography}{9}
\bibitem{zhang2019} J.-H. Zhang et al., PRL 122, 142001 (2019).
\bibitem{fan2021} Z. Fan et al., PRD 104, 074502 (2021).
\bibitem{ji2013} X. Ji, PRL 110, 262002 (2013).
\bibitem{peardon2009} M. Peardon et al., PRD 80, 054506 (2009).
\end{thebibliography}

\end{document}
"""
    return tex


def step_report(config, run_dir, logger, meff_res, timing, env=None):
    """报告阶段：落盘 analysis_summary.json / physics_report.tex 并编译 PDF。

    目的
    ----
    ``run_pipeline`` 的 ``report`` 步骤入口：汇总运行参数/有效质量/timing/
    env 写 ``analysis_summary.json``；从磁盘收集连通比值、不相连拟合
    （analysis/disconnected/0_fit_data.npz）与各道 C(0) 组态数据；调用
    ``build_tex`` 生成 ``physics_report.tex``；运行 xelatex 两遍并做完整
    编译质量检查（返回码、Overfull/Float too large/Missing character、
    PDF 是否新生成），成功后返回 summary。

    参数
    ----
    config : dict
        管线配置：``conf_ids``、``precision``；可选 ``Nev1``（默认 NEV1）。
    run_dir : str
        运行根目录（所有读取/写入均相对于此）。
    logger : callable/logging.Logger/None
        日志目标。
    meff_res : dict
        step_analysis/step_plots 返回的有效质量结果 dict；写入摘要时仅保留
        每通道的 ('E0','E0_err','E_exp','dev','plateau','npts') 字段并转可
        JSON 标量/列表；必须为 dict（None 会在 ``meff_res.items()`` 处抛
        AttributeError）。run_pipeline 中 analysis/plots 步骤后通常已有 dict。
    timing : dict[str, float]
        各步骤耗时（秒）；写入 summary['timing_s']。
    env : dict or None, optional
        环境快照（step_env 返回）；非 None 写入 summary['env']。

    返回
    -------
    dict
        写入的 summary 字典（键：version='test0'、conf_ids、precision、
        nev、nev1、lattice、alttc、meff（筛选字段）、timing_s、run_dir；
        可选 env）。

    异常
    ----
    - ``OSError``：JSON/tex/子进程写入失败；physics_report.log 存在但不可读
      的非 FileNotFound 错误；
    - ``RuntimeError``：
      * 两遍 xelatex 任一返回码非 0（消息含 pass、returncode、stdout/stderr/
        log 尾部）；
      * xelatex 启动失败（OSError 包装为 RuntimeError 并附日志 tail）；
      * 任一 pass 的 stdout/stderr/log 命中 Overfull/Float too large/
        Missing character 诊断；
      * 两遍完成但 ``physics_report.pdf`` 不存在；
      * 编译前已存在 PDF 且编译后 stat 签名未变（旧 PDF 未更新）；
    - ``AttributeError``/``KeyError``：meff_res 结构不符/为 None；
    - ``TypeError``：summary 序列化失败等。

    关键步骤
    --------
    1. 组装 summary：
       - 固定 version='test0'、conf_ids=config['conf_ids']、
         precision=config['precision']、nev=NEV、nev1=config.get('Nev1',NEV1)、
         lattice=[NT,NX,NX,NX]、alttc=ALttc、timing_s=timing、
         run_dir=run_dir；
       - meff：对 meff_res.items()，仅保留 kk in ('E0','E0_err','E_exp',
         'dev','plateau','npts')，值转换规则：int/float/np.floating→float，
         tuple→list，其他→None（因此若 plateau/字段为 list 而非 tuple 会被
         置 None）；
       - 若 env truthy 则加入 summary['env']；
    2. 写 ``<run_dir>/analysis_summary.json``（json.dump indent=2, default=str）；
    3. 读取 ``data/analysis``：
       - meff_vals：四通道从 summary['meff'].get(...).get('E0'/'E0_err'/
         'E_exp'/'plateau'/'npts')（report 表格输入）；
       - connected_ratio：四通道若 ratio_{had}_{mom}_mean/err 文件存在
         （_array_exists 兼容 h5/npy/npz），加载 {'R','R_err'}；
    4. disconn：若 ``<run_dir>/analysis/disconnected/0_fit_data.npz`` 存在，
         加载 c0/c1/dE/chi2 放入 disconn['proton']；
    5. conf_corrs：对 summary['conf_ids'] 逐组态读 data/conf{cid} 下所有
       corr_*.h5/.npy 文件，key=去扩展名后的 base[5:]（去掉 "corr_"），供
       report 的 C(0) 组态一致性表使用；
    6. tex=build_tex(summary, run_dir, meff_vals, connected_ratio, disconn,
       conf_corrs)；写 ``<run_dir>/physics_report.tex``（UTF-8 默认 open）；
    7. PDF 编译与验证：
       a. pdf_before = _report_file_signature(pdf)；
       b. 执行两遍命令
          ``['xelatex','-interaction=nonstopmode','-halt-on-error',
          'physics_report.tex']``（cwd=run_dir，capture_output=True）；
          - OSError（可执行不存在等）→ 包装为 RuntimeError，消息带 pass 号
            与 stdout/stderr/log tail（此时 stdout/stderr 为 <empty>）；
          - 每遍读取 physics_report.log 并保存
            {stdout,stderr,physics_report.log} 到 latex_outputs；
          - **先记录输出再检查 returncode**：即使某遍失败，也将该遍输出收集
            后再抛 RuntimeError（错误含 returncode 与三路 tail）；
          - 只有两遍都 returncode==0 才会继续诊断扫描；
       c. 对每遍每类输出（stdout/stderr/log）用 _LATEX_DIAGNOSTICS 正则扫描；
          命中任一诊断项（不论大小）立即 RuntimeError，消息含 pass 号、
          诊断名与文本 tail；
       d. 校验 PDF 存在（不存在 RuntimeError）；
       e. 若编译前存在 PDF 且 compile 后 stat 签名未变 → RuntimeError
          （“not newly produced”）；
    8. 日志打印 PDF 路径；返回 summary。

    Notes
    -----
    - ``-halt-on-error`` 使首错即止；两遍用于交叉引用/目录稳定；每遍都做
      质量诊断扫描（故第一遍的 Overfull 等也会导致失败，不宽容）；
    - 错误消息中的 tail 使用 ``_latex_tail``（4000 字符）；启动失败包装保留
      原异常链 ``from exc``；
    - summary['meff'] 筛选只保留 6 个键，其他字段（如 corr_mean）不进 JSON；
      且对值类型处理较严格（见上 plateau 若为 list 会被置 None）；
    - 读取 connected_ratio/disconn/conf_corrs 失败（文件 I/O 非缺失）会传播；
      缺失文件被静默跳过（0_fit_data 不存在 disconn 为空 dict；conf 目录
      不存在跳过）；
    - xelatex 调用依赖 PATH 中 xelatex 与 Fandol 字体（ctex）；无字体时可能
      Missing character 诊断；
    - 报告 .tex 写入后即落盘，编译失败也会留下 tex 便于排查（PDF 旧文件
      仍在时不会删除，但函数会抛错）；
    - 不清理中间 .aux/.log/.toc 文件。
    """
    # 汇总 JSON（照抄 run_pipeline.py step_report）
    summary = {
        'version': 'test0',
        'conf_ids': config['conf_ids'],
        'precision': config['precision'],
        'nev': NEV, 'nev1': config.get('Nev1', NEV1),
        'lattice': [NT, NX, NX, NX], 'alttc': ALttc,
        'meff': {k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating))
                          else (list(vv) if isinstance(vv, tuple) else None))
                     for kk, vv in v.items()
                     if kk in ('E0', 'E0_err', 'E_exp', 'dev', 'plateau', 'npts')}
                 for k, v in meff_res.items()},
        'timing_s': timing,
        'run_dir': run_dir,
    }
    if env:
        summary['env'] = env
    with open(os.path.join(run_dir, 'analysis_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    _info(logger, f"Analysis summary -> {run_dir}/analysis_summary.json")

    an_dir = os.path.join(run_dir, 'data', 'analysis')
    meff_vals = {f'{had}_{mom}': {
        'E0': summary['meff'].get(f'{had}_{mom}', {}).get('E0'),
        'E0_err': summary['meff'].get(f'{had}_{mom}', {}).get('E0_err'),
        'E_exp': summary['meff'].get(f'{had}_{mom}', {}).get('E_exp'),
        'plateau': summary['meff'].get(f'{had}_{mom}', {}).get('plateau'),
        'npts': summary['meff'].get(f'{had}_{mom}', {}).get('npts'),
    } for had, mom in _CHANNELS}

    connected_ratio = {}
    for had, mom in _CHANNELS:
        fm = os.path.join(an_dir, f'ratio_{had}_{mom}_mean')
        fe = os.path.join(an_dir, f'ratio_{had}_{mom}_err')
        if _array_exists(fm) and _array_exists(fe):
            connected_ratio[f'{had}_{mom}'] = {'R': _load_any(fm),
                                               'R_err': _load_any(fe)}

    disconn = {}
    disc_dir = os.path.join(run_dir, 'analysis', 'disconnected')
    fp = os.path.join(disc_dir, '0_fit_data.npz')
    if os.path.exists(fp):
        d = np.load(fp)
        disconn['proton'] = {'c0': d['c0'], 'c1': d['c1'], 'dE': d['dE'],
                             'chi2': d['chi2']}

    conf_corrs = {}
    for cid in summary['conf_ids']:
        cdir = os.path.join(run_dir, 'data', f'conf{cid}')
        entry = {}
        for f in os.listdir(cdir) if os.path.isdir(cdir) else []:
            if f.startswith('corr_') and f.endswith(('.h5', '.npy')):
                base = _array_stem(f)
                key = base[5:]
                entry[key] = _load_any(os.path.join(cdir, base))
        if entry:
            conf_corrs[cid] = entry

    tex = build_tex(summary, run_dir, meff_vals, connected_ratio,
                    disconn, conf_corrs)
    tex_path = os.path.join(run_dir, 'physics_report.tex')
    with open(tex_path, 'w') as f:
        f.write(tex)
    _info(logger, f"Wrote {tex_path}")

    pdf = os.path.join(run_dir, 'physics_report.pdf')
    # 编译前记录 PDF stat 签名：若两遍后签名不变说明旧 PDF 未被重写
    pdf_before = _report_file_signature(pdf)
    log_path = os.path.join(run_dir, 'physics_report.log')
    latex_outputs = []
    command = ['xelatex', '-interaction=nonstopmode',
               '-halt-on-error', 'physics_report.tex']
    # 两遍 xelatex 以稳定目录/交叉引用；每遍收集 stdout/stderr/log 备查
    for pass_number in (1, 2):
        try:
            completed = subprocess.run(
                command, cwd=run_dir, capture_output=True)
        except OSError as exc:
            # 启动失败（xelatex 不存在/权限等）：包装错误并附已有 log 尾
            raise RuntimeError(
                f"XeLaTeX pass {pass_number} could not start; "
                f"stdout tail: <empty>; stderr tail: <empty>; "
                f"log tail: {_latex_tail(_report_log_contents(log_path))}") \
                from exc

        stdout = _latex_text(getattr(completed, 'stdout', None))
        stderr = _latex_text(getattr(completed, 'stderr', None))
        log_contents = _report_log_contents(log_path)
        # 先缓存本遍输出，即使 returncode 非零也能在错误消息中给出尾部
        latex_outputs.append({
            'stdout': stdout,
            'stderr': stderr,
            'physics_report.log': log_contents,
        })
        returncode = getattr(completed, 'returncode', None)
        _info(logger, f"XeLaTeX pass {pass_number}: returncode={returncode}")
        if returncode != 0:
            raise RuntimeError(
                f"XeLaTeX pass {pass_number} failed "
                f"(returncode={returncode}); "
                f"stdout tail: {_latex_tail(stdout)}; "
                f"stderr tail: {_latex_tail(stderr)}; "
                f"log tail: {_latex_tail(log_contents)}")

    # 编译质量门：扫描两遍的 stdout/stderr/log，禁止 Overfull/Float too
    # large/Missing character 三类诊断输出
    for pass_number, outputs in enumerate(latex_outputs, 1):
        for source, text in outputs.items():
            for diagnostic, pattern in _LATEX_DIAGNOSTICS:
                if pattern.search(text):
                    raise RuntimeError(
                        f"XeLaTeX pass {pass_number} reported {diagnostic} "
                        f"in {source}; output tail: {_latex_tail(text)}")

    # 校验 PDF 确实产生且是本次新写（避免复用旧文件/LaTeX 失败但返回0）
    if not os.path.isfile(pdf):
        raise RuntimeError(
            "XeLaTeX completed two passes but physics_report.pdf "
            "was not produced")
    if (pdf_before is not None
            and _report_file_signature(pdf) == pdf_before):
        raise RuntimeError(
            "XeLaTeX completed two passes but physics_report.pdf "
            "was not newly produced")
    _info(logger, f"PDF: {pdf}")
    return summary


# ═══════════════════════════════════════════════════════════════════
# 调度（照抄 run_pipeline.py main 循环）
# ═══════════════════════════════════════════════════════════════════

_PROGRESS_STEPS = frozenset(('vertex', '2pt', 'ope', '3pt', '4pt'))


def _run_preflight_hook(hook, config, steps):
    """运行显式输入守卫，并返回可 JSON 序列化的状态记录。

    ``run_pipeline`` 的默认路径不推断任何外部数据布局；只有调用方传入
    hook 时才执行输入检查。hook 的稳定调用契约是
    ``hook(config, steps) -> (n_ok, bad_list)``。
    """
    if hook is None:
        return {
            'requested': False,
            'status': 'not_requested',
            'n_ok': None,
            'bad_list': [],
        }
    if not callable(hook):
        raise TypeError('preflight/input_guard 必须是可调用对象或 None')

    result = hook(config, steps)
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise TypeError(
            'preflight/input_guard 必须返回 (n_ok, bad_list)')
    n_ok, bad = result
    try:
        n_ok = int(n_ok)
    except (TypeError, ValueError) as exc:
        raise TypeError('preflight n_ok 必须是整数') from exc
    if n_ok < 0:
        raise ValueError('preflight n_ok 不能为负数')

    if bad is None:
        bad_list = []
    elif isinstance(bad, (str, bytes)):
        bad_list = [bad.decode('utf-8', errors='replace')
                    if isinstance(bad, bytes) else bad]
    else:
        try:
            bad_list = list(bad)
        except TypeError as exc:
            raise TypeError('preflight bad_list 必须是可迭代对象') from exc
        bad_list = [str(item) for item in bad_list]

    if bad_list:
        preview = '; '.join(bad_list[:8])
        if len(bad_list) > 8:
            preview += f'; ...（另有 {len(bad_list) - 8} 项）'
        raise RuntimeError(
            f'pipeline preflight failed: n_ok={n_ok}; '
            f'bad_list[{len(bad_list)}]={preview}')

    return {
        'requested': True,
        'status': 'passed',
        'n_ok': n_ok,
        'bad_list': [],
    }


def _dump_pipeline_env(config, run_dir, conf_ids):
    """调用公共环境快照器并补充本次运行的非机密身份字段。"""
    path = os.path.join(run_dir, 'env.json')
    info = dump_env(path)
    if info is None:
        info = {}
    if not isinstance(info, dict):
        raise TypeError('dump_env 必须返回 dict 或 None')
    info = dict(info)
    identity = {
        'conf_ids': list(conf_ids),
        'precision': config['precision'],
        'backend': config.get('backend'),
        'device': config.get('device'),
        'NT': int(NT),
        'NX': int(NX),
        # 保留旧快照使用的小写字段，便于旧报告读取。
        'nt': int(NT),
        'nx': int(NX),
        'gauge_dir': os.path.dirname(get_gauge_path(conf_ids[0])),
    }
    info.update(identity)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False, default=str)
    return info


def _new_stage_progress(step, config, logger):
    """为一个计算阶段建立 logger 适配后的逐组态 ETA 记录器。"""
    return ProgressLog(
        len(config['conf_ids']), label=f'stage={step}', every=1,
        logger=lambda message: _info(logger, message))


def _record_stage_completion(progress, step, conf_id, started):
    """在组态成功完成后写入阶段、组态、耗时和 ETA。"""
    if progress is None:
        return
    elapsed = time.perf_counter() - started
    progress.step(extra=f'step={step} conf={conf_id} '
                  f'elapsed={elapsed:.3f}s')

def run_pipeline(steps=('env', 'vertex', '2pt', 'ope', '3pt', '4pt',
                        'analysis', 'plots', 'report'),
                 conf_ids=None, run_dir=None, logger=print,
                 precision=PRECISION, nev1=None, channels=('pp', 'pn', 'pion'),
                 fourpt_nev1=None, fourpt_tsep=None, fourpt_mom=None,
                 fourpt_src_step=None, t_sep=None, skip_missing=False,
                 backend='cupy', device=None, recompute_2pt=False,
                 preflight=None, input_guard=None):
    """9 步管线调度（pyqcd 自包含实现，与 docker-v20260805 输出一致）。

    backend: 'cupy'（默认，旧行为）或 'torch'（PyTorch，device='cuda' 走 GPU）。
    preflight/input_guard: 可选输入守卫，调用为
        ``hook(config, steps) -> (n_ok, bad_list)``；未传入时不访问外部数据。
    返回 dict: {'run_dir', 'timing', 'summary', 'meff', 'ratio_conn', 'env'}

    目的
    ----
    PyQCD 管线的总入口：校验输入守卫（可选）、分配/准备运行目录、落盘
    run_config.json 与 env.json，按 ``steps`` 顺序执行各阶段（env / vertex
    / 2pt / ope / 3pt / 4pt / analysis / plots / report / tmd），记录每步
    耗时与异常，最后 best-effort 清理 GPU 内存与 GC，返回结果字典。与冻结
    蒸馏基线 docker-v20260805 的输出结构/目录布局保持一致。

    参数
    ----
    steps : sequence[str], optional
        要执行的步骤序列（可任意子集/顺序），默认 9 步
        ``('env','vertex','2pt','ope','3pt','4pt','analysis','plots','report')``。
        额外支持 ``'tmd'`` 步；未知步骤在 skip_missing=False 时抛 ValueError。
    conf_ids : sequence or None, optional
        组态 ID 列表；None 用 ``CONF_IDS``；显式传入空序列抛 ValueError。
        会被 list 化并写入 config['conf_ids']。
    run_dir : str or None, optional
        运行目录；None 时用 ``reserve_unique_run_dir(OUTPUT_DIR)`` 原子分配
        唯一目录；给定路径则直接使用（并 makedirs data/analysis/plots）。
    logger : callable/logging.Logger/None, optional
        日志目标（默认 print；_info/_warn 兼容）。
    precision : {'complex64','complex128'}, optional
        全局计算精度（默认 PRECISION）；传给各步 config/precision。
    nev1 : int or None, optional
        会写入 ``config['Nev1'] = min(nev1, NEV) if nev1 else NEV1``，供
        report 摘要等读取（当前各计算步使用模块全局 NEV/NEV1 或
        fourpt_nev1，而非 config['Nev1']）。
    channels : sequence[str], optional
        2pt 通道子集（默认 ('pp','pn','pion')）；传入 config['channels']。
    fourpt_nev1 / fourpt_tsep / fourpt_mom / fourpt_src_step : optional
        非假值时分别写入 config['fourpt_nev1'/'fourpt_tsep'/'fourpt_mom'/
        'fourpt_src_step']（源码用 ``if value:``，0/空值不会写入，保留默认
        FOURPT_*）；供 step_4pt 读取。
    t_sep : int or None, optional
        非假值写入 config['t_sep']（供 step_3pt 使用，默认 T_SEP）。
    skip_missing : bool, optional
        仅当遇到未知步骤时：True 则 _warn 跳过；False（默认）抛
        ``ValueError("unknown step '<step>'")``。
    backend : {'cupy','torch','numpy'}, optional
        数组后端，写入 config['backend']（默认 'cupy'，旧行为）；实际
        set_backend 在 step_* 开头执行。OPE 要求 GPU（cupy 或 torch）。
    device : str/torch.device or None, optional
        torch 后端设备（写入 config['device']；如 'cuda'/'cuda:0'/'cpu'）。
    recompute_2pt : bool, optional
        写入 config['recompute_2pt']，控制 step_2pt 断点续跑强制重算。
    preflight, input_guard : callable or None, optional
        二选一的输入守卫回调（同时传两者抛 ValueError）。调用契约
        ``hook(config, steps) -> (n_ok, bad_list)``；在创建运行目录/写任何
        持久化副作用之前执行；bad_list 非空抛 RuntimeError（含前 8 条预览）；
        结果记录到 config['preflight']（requested/status/n_ok/bad_list）。
        None 时不推断外部数据布局、不访问外部数据。

    返回
    -------
    dict
        ``{'run_dir', 'timing', 'summary', 'meff', 'ratio_conn', 'env'}``：
        - run_dir：本次运行目录；
        - timing：``{step: 耗时秒(round 1 位)}``（按实际执行步骤更新）；
        - summary：report 步骤返回的摘要 dict（未执行 report 时为 None）；
        - meff：analysis/plots 得到的有效质量结果（未执行相关步为 None）；
        - ratio_conn：connected ratio 结果（未执行/无 3pt 为空 dict 或 None）；
        - env：env 步返回的环境快照（未执行 env 时为 None）。

    异常
    ----
    - ``ValueError``：steps 含未知步骤（且未 skip_missing）；conf_ids 空；
      同时指定 preflight 与 input_guard；preflight hook 返回值结构非法
      （非二元组/`n_ok` 非整或负数/`bad_list` 不可迭代，TypeError 或
      ValueError 由 _run_preflight_hook 抛）；
    - ``RuntimeError``：preflight 发现 bad_list 非空；LaTeX/报告失败；OPE
      无 GPU 后端；等各步骤内部 RuntimeError；
    - ``TypeError``：hook 非法类型；
    - 各步骤自身 I/O/后端/拟合异常；
    - 异常路径会记录 `PIPELINE FAILED` + traceback，重抛原异常，finally
      清理后不再爬升清理异常。

    关键步骤
    --------
    1. 参数预处理：
       - ``steps=tuple(steps)``；
       - preflight 与 input_guard 互斥校验 → guard；
       - conf_ids None→list(CONF_IDS)，否则 list 且非空校验；
       - 组装 config：precision、Nev1（`min(nev1, NEV)` if nev1 else NEV1）、
         channels tuple、conf_ids、backend、device、recompute_2pt，以及
         非假值的 fourpt_*/t_sep 覆盖；
    2. **唯一前置检查点**：``config['preflight'] = _run_preflight_hook(
       guard, config, steps)`` —— 在任何 reserve/mkdir/JSON 写入之前执行；
    3. 运行目录：若 run_dir None → ``reserve_unique_run_dir(OUTPUT_DIR)``；
       创建 data/analysis/plots 子目录；记录目录/config；写
       ``<run_dir>/run_config.json``（含 config 与 preflight 状态）；
    4. 初始化 timing={}、meff_res/ratio_conn/env/summary=None、total_start；
    5. try 逐 step 执行（每步计 t0；完成后 timing[step]=round(elapsed,1) 并
       记录 ``STEP ... done in ...s``）：
       - 'env'：``_dump_pipeline_env`` 写 env.json（含 conf_ids/precision/
         backend/device/NT/NX/gauge_dir 等）并返回 env；
       - 'vertex'：``step_vertex`` + 新建 ``_new_stage_progress('vertex',...)``；
       - '2pt'：``step_2pt`` + 新 progress；
       - 'ope'：``step_ope`` + 新 progress；
       - '3pt'：``step_3pt`` + 新 progress；
       - '4pt'：``step_4pt`` + 新 progress；
       - 'analysis'：调用 step_analysis → 从结果解析出
         meff_res=analysis['meff']、ratio_conn=analysis['connected_ratio']；
         （disconnected_ratio 不在此保存到返回 dict，但分析内部已写盘）
       - 'plots'：``step_plots(config, run_dir, logger, meff_res, ratio_conn)``
         返回的 meff_res 覆盖；
       - 'report'：``step_report(config, run_dir, logger, meff_res, timing,
         env)`` 返回 summary；
       - 'tmd'：延迟 import ``gradient_flow_renormalized_tmd`` 与
         ``read_gauge_lime``；读取首组态 gauge（get_gauge_path(conf_ids[0])），
         若 gauge is not None：固定 tau=3.0、z=0..DELTA_Z-1、b=0..5、
         staple_length=max|z|，调用 gradient_flow_renormalized_tmd(...),
         写 ``<run_dir>/tmd_gluon_flow.json``（tau/tau_units/tau_convention/
         physical_flow_time/flow_eps/staple_length/O_shape）；**若 gauge 为
         None 则静默跳过**（不写文件）。注意该 tmd 分支不更新 meff/summary；
       - 未知步骤：若 skip_missing → _warn；否则抛 ValueError；
    6. 成功：记录总耗时（秒与分钟）；
    7. except Exception：记录 PIPELINE FAILED 与 traceback 后 re-raise；
    8. finally：best-effort ``free_gpu_memory()`` 与 ``gc.collect()``（各自
       try/except 吞异常，不覆盖主异常/KeyboardInterrupt）；
    9. 返回结果 dict。

    Notes / 边界
    -----------
    - **tmd 步**：读首组态 gauge 后若为 None 只跳过不报错；固定与 pipeline
      _config 不同的默认 tau=3.0/z 0..23/b 0..5；写 JSON 的 O_shape 只是
      shape 列表（不存 O 本身）；且该分支不做 GPU 释放/异常包装（共享外层）；
    - **preflight**：仅在 hook 传入时检查；返回值 'n_ok' 被 int() 强转，
      0 负值/不可转抛错；bad_list 是 str/bytes 会被当作单条处理；列表元素
      强转 str；只有 bad_list 为空才放行；异常信息含前 8 条；
    - **四舍五入**：timing 是 round(...,1)；total 日志保留 0 位/1 位分钟；
    - **env 步**：`_dump_pipeline_env` 复用 dump_env 写 JSON 后再补字段；
    - **异常语义**：任何步骤异常都会使 run_pipeline 抛出，不会继续后续步；
      summary 可能为 None（若 report 之前失败）；finally 清理异常被吞；
    - **前置副作用顺序**：preflight 后才有目录创建/JSON 快照（源码注释强调
      这是唯一前置检查点）；steps 中含 'env' 时 env.json 在对应步写；
    - 该函数不显式调用 set_backend（由各 step_* 各自调用），但 tmd 分支
      直接调 gradient_flow_renormalized_tmd 且未 set_backend，可能依赖
      前一步或调用方已设置后端；
    - preflight 的 n_ok 仅记录不用于判断（判据是 bad_list 非空）。
    """
    steps = tuple(steps)
    if preflight is not None and input_guard is not None:
        raise ValueError('preflight 与 input_guard 只能指定一个')
    guard = preflight if preflight is not None else input_guard
    if conf_ids is None:
        conf_ids = list(CONF_IDS)
    else:
        conf_ids = list(conf_ids)
        if not conf_ids:
            raise ValueError('conf_ids must not be empty')
    config = {
        'precision': precision,
        'Nev1': min(nev1, NEV) if nev1 else NEV1,
        'channels': tuple(channels),
        'conf_ids': conf_ids,
        'backend': backend,
        'device': device,
        'recompute_2pt': recompute_2pt,
    }
    if fourpt_nev1:
        config['fourpt_nev1'] = fourpt_nev1
    if fourpt_tsep:
        config['fourpt_tsep'] = fourpt_tsep
    if fourpt_mom:
        config['fourpt_mom'] = fourpt_mom
    if fourpt_src_step:
        config['fourpt_src_step'] = fourpt_src_step
    if t_sep:
        config['t_sep'] = t_sep

    # 这是唯一的入口前置检查点：在 reserve_unique_run_dir、mkdir、JSON
    # 快照等任何持久化副作用之前执行。默认 guard=None 不猜测数据布局。
    config['preflight'] = _run_preflight_hook(guard, config, steps)

    if run_dir is None:
        run_dir = reserve_unique_run_dir(_pipeline_config.OUTPUT_DIR)
    for d in ['data', 'analysis', 'plots']:
        os.makedirs(os.path.join(run_dir, d), exist_ok=True)
    _info(logger, f"Run directory: {run_dir}")
    _info(logger, f"Config: {config}")
    dump_config_snapshot(config, os.path.join(run_dir, 'run_config.json'), logger)

    timing = {}
    meff_res, ratio_conn, env = None, None, None
    summary = None
    total_start = time.perf_counter()
    try:
        # 逐步骤执行：每步独立计时，未知步骤按 skip_missing 策略处理
        for step in steps:
            t0 = time.perf_counter()
            if step == 'env':
                env = _dump_pipeline_env(config, run_dir, conf_ids)
                _info(logger, f"env: {env}")
            elif step == 'vertex':
                step_vertex(config, run_dir, logger,
                            progress=_new_stage_progress(step, config, logger))
            elif step == '2pt':
                step_2pt(config, run_dir, logger,
                         progress=_new_stage_progress(step, config, logger))
            elif step == 'ope':
                step_ope(config, run_dir, logger,
                         progress=_new_stage_progress(step, config, logger))
            elif step == '3pt':
                step_3pt(config, run_dir, logger,
                         progress=_new_stage_progress(step, config, logger))
            elif step == '4pt':
                step_4pt(config, run_dir, logger,
                         progress=_new_stage_progress(step, config, logger))
            elif step == 'analysis':
                analysis = step_analysis(config, run_dir, logger)
                meff_res = analysis['meff']
                ratio_conn = analysis['connected_ratio']
            elif step == 'plots':
                meff_res = step_plots(config, run_dir, logger,
                                      meff_res, ratio_conn)
            elif step == 'report':
                summary = step_report(config, run_dir, logger,
                                      meff_res, timing, env)
            elif step == 'tmd':
                # 诊断性 TMD 步：读取首组态 gauge，做梯度流重整化 TMD 矩阵元；
                # 仅记录元数据/形状到 tmd_gluon_flow.json（不保存 O 数组）。
                from ..renorm._tmd import gradient_flow_renormalized_tmd
                from ..operator import read_gauge_lime as _rgl
                gauge = _rgl(get_gauge_path(conf_ids[0]), NT, NX)
                if gauge is not None:
                    tau = 3.0  # 数值接口使用 t/a^2；方案为物理 tau=3a^2
                    z_values = list(range(DELTA_Z))
                    b_values = list(range(0, 6))
                    staple_length = max(abs(z) for z in z_values)
                    O = gradient_flow_renormalized_tmd(
                        gauge, tau, z_values, b_values,
                        L=staple_length)
                    with open(os.path.join(run_dir, 'tmd_gluon_flow.json'),
                              'w') as f:
                        json.dump({
                            'tau': tau,
                            'tau_units': 'dimensionless',
                            'tau_convention': 't/a^2',
                            'physical_flow_time': 'tau*a^2',
                            'flow_eps': 0.01,
                            'staple_length': staple_length,
                            'O_shape': list(np.shape(O)),
                        }, f)
            elif skip_missing:
                _warn(logger, f"step '{step}' unknown — skipped")
            else:
                raise ValueError(f"unknown step '{step}'")
            timing[step] = round(time.perf_counter() - t0, 1)
            _info(logger, f"STEP {step} done in {timing[step]}s")
        total_t = time.perf_counter() - total_start
        _info(logger, f"Pipeline Complete! Total {total_t:.0f}s "
                      f"({total_t/60:.1f} min)")
    except Exception as e:
        import traceback
        _info(logger, f"PIPELINE FAILED: {e}")
        _info(logger, traceback.format_exc())
        raise
    finally:
        # 资源回收是 best-effort；清理异常不得覆盖原始计算异常或用户中断。
        try:
            free_gpu_memory()
        except BaseException:
            pass
        try:
            gc.collect()
        except BaseException:
            pass
    return {'run_dir': run_dir, 'timing': timing, 'summary': summary,
            'meff': meff_res, 'ratio_conn': ratio_conn, 'env': env}
