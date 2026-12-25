"""
test9 梯度流核子胶子 TMD-PDF 诊断链（pyqcd 核心模块）
====================================================

从真实蒸馏数据（eigvec/peram/gauge）出发执行以下诊断步骤：

    1. 蒸馏 2pt：源分辨 C2(t_src,dt)（多动量 Pz=0,2,4 或全方向）
    2. 梯度流：gauge → wilson_flow(τ=3a²) → flowed gauge V_tau
    3. 胶子 TMD 算符：在 flowed gauge 上逐时间片计算
       O(z,b⊥) = M^{tx;tx}+M^{ty;ty}−2M^{xy;xy}（空间求和）→ (nz,nb,Nt)
       可选 full-channel schema 同时保存 unpolarized/helicity 的
       (2,4,6,nz,nb,Nt) 原始 orientation/components。
    4. 不相连协方差：在逐 replica 的 ensemble 均值上计算
       C3=<C2·OPE>−<C2><OPE>
    5. 比值 R=mean_t0(C3)/mean_t0(Re C2)
    6. 逐 (z,b) 拟合 c0(z,b) → 裸矩阵元 hB(z,b,Pz)
    7. 自重整化（梯度流方案）：hR(z,b,Pz) = hB(z,b,Pz)/hB(0,b,Pz=0)
    8. λ 外推 + 傅里叶 → 准 TMD-PDF
    9. 一圈 gg-only 匹配诊断 + CS proxy

当前数据尺度与 soft/rapidity、胶子-夸克混合、连续极限尚未闭合，因此
本模块产物只能作为诊断；不得仅凭函数可执行就称为物理 TMD-PDF。

本模块只放"物理链计算"函数（数据读取、算符、统计、重整化），
顶层编排（配置/目录/CLI/并行）在
`pyqcd/testing/tmd/pdf_workflow.py`。

中文说明（模块级）
------------------
1. 模块定位
   ``pyqcd.pipeline._tmd9`` 是 test9 梯度流核子胶子 TMD-PDF 诊断链的**物理
   计算核心**：提供带严格物理契约（canonical JSON + SHA-256）的顶点/2pt/
   梯度流/TMD OPE 计算与缓存读写函数，以及自重整化/混合重整化辅助。顶层
   编排（配置、目录、CLI、并行、分析工作流）在
   ``pyqcd/testing/tmd/pdf_workflow.py``；本模块本身不依赖 testing 包、
   不执行 CLI，也不写报告/图表。

2. 背景与算法/约定
   - **严格物理缓存契约**：每个产物写入 HDF5 dataset ``data``，并在文件
     attrs 写入 canonical JSON 契约 ``pyqcd_cache_contract_json`` 与
     ``pyqcd_cache_contract_sha256``。契约包含 algorithm_version、artifact、
     conf_id、dtype/precision、lattice(nt/nx/nev/nev1)、shape、momenta/
     z_list/b_list/z_dir/b_dir/staple_length/color_normalization、可选
     flow_contract_sha256 等。读取时逐字段重算哈希/比对 JSON/shape/dtype/
     有限性/顶层仅 data；任一不符即忽略并重算（不抛错、不返回坏数据）。
   - **缓存路径**：文件基名编码关键参数与完整契约 SHA-256
     （如 ``corr_pp_P200_tmd9-strict-v1_nm3_nc1_pcomplex64_vVVV_sha256-..._conf6250.h5``；
     OPE 名为 ``tmd_ope_v1_..._sha256-..._conf<h5>`` 或
     ``tmd_ope_v2_full_...`` / ``tmd_ope_2d_v3_full_2d_...``）。路径包含
     摘要，故不同请求天然不冲突；旧式文件名（无 sha 的 legacy OPE 命名）
     仅作为只读探测候选（``_tmd_ope_cache_paths`` 返回 canonical + legacy
     candidates；**但** ``_load_first_matching_cache`` 对非 .h5 候选会忽略
     并记录日志“without provable HDF5 metadata”，故 legacy .npy 不被接受）。
   - **顶点（多动量）**：``compute_vertices_multi`` 调
     ``_steps.compute_vertices_for_config``（strict_cache=按组态/动量/精度
     生成的 canonical specs），输出 VdV ``(NT,nmom,NEV,NEV)``、
     VVV ``(NT,nmom,NEV1,NEV1,NEV1)``，dtype=precision。
   - **多动量 2pt**：``compute_2pt_multi`` 支持源平均或源分辨；源分辨
     ``compute_2pt_polarizations_for_config_multi`` 仅支持 pp 通道、输出
     ``(NT,NT)`` complex128（nopol/pol35 极化投影 Cg5g4 收缩、含反周期
     边界符号与相位）；非源分辨调用 ``_steps.compute_2pt_for_config_multi``
     （输出 float64，源平均 (NT,) 或 source_resolved (NT,NT) 实部）。
   - **梯度流**：``flow_gauge_for_config`` 读取 ILDG 组态，按精度转后端，
     记录流前 Clover 能量密度 E(t=0)，调用 ``wilson_flow(G,tau,eps)`` 做
     RK3 Wilson flow，记录 E(t=tau)，并可把 flowed gauge 写 contract HDF5
     （``save_gauge`` 控制是否落盘；默认 True）。输入规范文件身份
     ``_gauge_source_identity(conf_id)`` 含 path/size/mtime_ns/sha256，
     写入 flow contract 并在 OPE contract 中记录其 flow_contract_sha256，
     形成 gauge→ flowed gauge→OPE 的溯源链。
   - **TMD OPE**：
     * 基础（``full_channels=False``）：调用
       ``tmd_matrix_elements_time``，输出 ``('tmd')`` shape
       ``(nz,nb,NT)`` float64（源文档：O= M^{tx;tx}+M^{ty;ty}−2M^{xy;xy}
       空间求和逐时间片）；
     * full-channel：调用 ``full_channel_tmd_ope_time``，输出
       ``('tmd_full')`` shape ``(2,4,6,nz,nb,NT)``、dtype=precision；
       轴依次为 channel（GRADIENT_FLOW_CHANNELS，2 个：unpolarized/
       helicity）、orientation（4 个：GRADIENT_FLOW_ORIENTATIONS：±z raw 与
       even/odd）、component（6 个：GRADIENT_FLOW_COMPONENTS）；
     * 2D full-channel：``compute_tmd_ope_time_2d`` 调用
       ``full_channel_tmd_ope_time_2d``，输出 ``('tmd_full_2d')`` shape
       ``(2,4,6,nz,nbx,nby,NT)``，支持两分量 finite-b 与 transverse_order
       (0,1)/(1,0)，z/bx/by 方向必须互异；
     * OPE 计算时若 gauge 输入存在，会先构造 flow contract SHA 作为
       ``flow_contract_sha256`` 写入 OPE contract；OPE 函数调用 flow 时
       传入 ``save_dir=gauge_flow_dir`` 且 ``save_gauge=False``：因此
       ``gauge_flow_dir`` 只用于**探测/读取**已存在的 canonical flow 缓存，
       新算出的流场不会在该目录落盘（flow contract 仍由 gauge identity
       推导）。
   - **动量标签**：canonical 格式——三分量都在 0..9 → ``P000``/``P200`` 紧凑；
     否则下划线 ``P10_-2_0``；``parse_momentum_tag`` 严格校验 round-trip。
     ``MOMENTA_Z`` 定义 z 向 [0,2,4]，``MOMENTA_ALL`` 定义 {0,2}³ 八方向。
   - **重整化**：
     * ``self_renormalize(c0)``：``hR(z,b)=c0(z,b)/c0(z=0,b)``（逐样本、逐 b
       归一化；z=0 是 shape-normalization 诊断，不是零动量混合方案分母）；
     * ``tmd_renormalize_hybrid(c0_pz,c0_pz0,zs,z_s,zr_fit)``：短距
       ``z<z_s`` 用 ``c0_pz/c0_pz0``；长距用
       ``(c0_pz / Z_R) * (Z_R[i_s] / c0_pz0[i_s])`` 与差分离散拼接口径一致。

3. 主要公开 API 一览
   - 严格输入规范化：``momentum_tag``、``parse_momentum_tag``、
     ``z_direction_momenta``、``MOMENTA_Z``、``MOMENTA_ALL``。
   - 顶点与 2pt：
     * ``compute_vertices_multi(conf_id, run_dir, logger, momenta,
       precision=PRECISION, recompute=False) -> dict``；
     * ``compute_2pt_multi(conf_id, run_dir, logger, vertices, momenta,
       precision=PRECISION, channels=('pp',), v_kind='VVV',
       recompute=False, source_resolved=False, polarization='nopol') -> dict``；
     * ``compute_2pt_polarizations_multi(conf_id, run_dir, logger, vertices,
       momenta, precision=PRECISION, channels=('pp',),
       polarizations=TWO_POINT_POLARIZATIONS, recompute=False) -> dict``。
   - 梯度流与 OPE：
     * ``flow_gauge_for_config(conf_id, tau=3.0, eps=0.05,
       precision=PRECISION, save_dir=None, logger=print, save_gauge=True,
       input_source_identity=None) -> ndarray``；
     * ``compute_tmd_ope_time(conf_id, run_dir, logger, z_list, b_list,
       tau=3.0, eps=0.05, precision=PRECISION, z_dir=2, b_dir=0,
       recompute=False, gauge_flow_dir=None, staple_length=None,
       color_normalization='fundamental_trace', full_channels=False) -> dict``；
     * ``compute_tmd_ope_time_2d(conf_id, run_dir, logger, z_list, b_x_list,
       b_y_list, tau=3.0, eps=0.05, precision=PRECISION, z_dir=2,
       b_x_dir=0, b_y_dir=1, transverse_order=(0,1), recompute=False,
       gauge_flow_dir=None, staple_length=None,
       color_normalization='fundamental_trace') -> dict``。
   - 严格缓存加载：
     * ``load_multi_2pt(run_dir, conf_ids, momentum_tag_list,
       channels=('pp',), logger=print, *, momenta=None, precision=PRECISION,
       v_kind='VVV', source_resolved=False, polarization='nopol') -> dict``；
     * ``load_multi_2pt_polarizations(...) -> dict``；
     * ``load_tmd_ope_all(...) -> {cid: {'tmd': arr}}``；
     * ``load_full_channel_tmd_ope_all(...) -> {cid: {'tmd_full': arr}}``；
     * ``load_full_channel_tmd_ope_2d_all(...) -> {cid: {'tmd_full_2d': arr}}``。
   - 重整化：``self_renormalize(c0)``、``tmd_renormalize_hybrid(...)``。
   - 内部（``_`` 前缀）：参数/契约校验、canonical JSON/SHA、HDF5 契约保存/
     加载、路径/tag 生成、gauge source/flow contract 构造、缓存 spec 构造、
     staple/color 校验等。

4. 数据流 / 上下游
   上游：``pyqcd.pipeline._config``（NT/NX/NEV/NEV1/PRECISION/get_gauge_path）、
   ``pyqcd.pipeline._steps``（顶点/2pt 实现与 _info/_momentum_tag）、
   ``pyqcd.renorm``（wilson_flow/flow_action_density/tmd_matrix_elements_time/
   full_channel_tmd_ope_time(_2d)）、``pyqcd.operator``（GRADIENT_FLOW_CHANNELS/
   ORIENTATIONS/COMPONENTS、read_gauge_lime）、``pyqcd.tools``（后端/精度/
   save_tensor_h5）。下游：``pyqcd/testing/tmd/pdf_workflow.py`` 编排调用；
   产物写 ``<run_dir>/data/conf{cid}/*.h5``（strict canonical）；flow gauge 写
   ``save_dir/flowed_gauge_<tag>_conf<cid>.h5``。本模块不调用 refer/。

5. 最小使用示例
   ::

       from pyqcd.pipeline._tmd9 import (
           momentum_tag, parse_momentum_tag, self_renormalize,
       )
       assert parse_momentum_tag(momentum_tag((0, 0, 2))) == (0, 0, 2)

       # 顶点 + 多动量 2pt（需运行目录及可访问的原始数据）
       # from pyqcd.pipeline._tmd9 import compute_vertices_multi, compute_2pt_multi
       # v = compute_vertices_multi(6250, run_dir, print, [(0,0,0),(0,0,2)])
       # c2 = compute_2pt_multi(6250, run_dir, print, v,
       #                        [(0,0,0),(0,0,2)],
       #                        source_resolved=True)

       # TMD OPE 与重整化
       # ope = compute_tmd_ope_time(6250, run_dir, print,
       #                            z_list=[0,1,2], b_list=[0,1],
       #                            full_channels=True)
       # hR, norm = self_renormalize(c0_array)  # c0: (Nsample, nz, nb)

6. 注意事项与边界
   - **诊断定位**：模块顶部明确当前缺少 soft/rapidity、胶子-夸克混合、连续
     极限闭合；产物只能作为诊断，不是最终物理 TMD-PDF；
   - **规格严格性**：参数校验拒绝 bool（Python bool 是 int 子类）、重复动量/
     通道/极化/方向、空列表、非法方向（z_dir/b_dir 必须 ∈ {0,1,2} 且互异；
     2D 中 z_dir/b_x_dir/b_y_dir 三者互异）、非有限标量、非正 eps、负 tau、
     越界/非法标签；修改契约字段会使旧缓存全部失效（路径含 SHA）；
   - ``compute_2pt_multi`` 的 ``polarization`` 仅在 source_resolved=True 时
     生效；source_resolved=False 时必须是 'nopol' 否则 ValueError；
   - source_resolved 2pt 仅支持 channels=('pp',)、精度/形状固定为
     (NT,NT) complex128、反周期边界符号与 donghx Cg5g4 收缩；非源分辨
     走 ``_steps.compute_2pt_for_config_multi``，输出 float64（源平均/源分辨
     目前均存实部）；
   - **缓存命中规则**：
     * ``_load_first_matching_cache`` 仅接受存在且带正确契约的 `.h5`；
       非 `.h5`（如 legacy .npy）一律记日志 ignored（无 metadata 可证）；
       候选路径中若一个 .h5 校验失败会继续尝试后续候选，不抛错；没有
       命中返回 (None,None)；
     * 读取顺序为 canonical 路径优先，再 legacy 路径候选；但 legacy 目前
       多为 .npy 或无 contract，因此实际仅 canonical .h5 可命中；
     * flow_gauge_for_config 的候选包含 legacy_base + '.h5'/'.npy'，但
       legacy .h5 也缺 contract → 被忽略；故旧 flow 文件不会被盲目复用；
   - **流条目/参数**：``tau`` 是格点时间 t/a²（方案物理约定 τ=3a² 对应
     t=3.0）；``eps`` RK3 步长默认 0.05（模块函数默认；Notes 源码 doc 有
     0.05；pipeline step_tmd 默认 eps=0.01）；流诊断 E0/E1 是 Clover 作用量
     密度均值（无量纲）；
   - **保存方式**：canonical HDF5 通过 ``_save_contract_h5`` 先写同目录临时
     文件、data 写入后补 contract attrs、``os.replace`` 原子发布；finally
     尝试删除临时文件（仅忽略 FileNotFoundError，其它清理异常可能传播）；
   - **内存/后端**：``flow_gauge_for_config`` 读取整组态并做 wilson_flow，
     返回张量保留在当前后端（torch 时可能 CUDA）；计算 OPE 时
     ``Vg = backend.asarray(V)`` 后 del V 再计算；不主动 free GPU memory
     （由编排/调用方清理）；
   - ``self_renormalize``：要求 c0 3 维 (Nsample,nz,nb)、各轴非空、全有限、
     z=0 分母全非零；保留复数 dtype（dtype = result_type(c0.dtype, float64)）；
     归一化分母是 z=0 切片而不是零动量混合方案分母，调用方必须在产物状态
     中注明；
   - ``tmd_renormalize_hybrid``：输入强制 float；zs 必须严格递增且位于
     [zs[0],zs[-1]] 闭区间（z_s 可给标量，默认 zs[nz//2]）；短距/长距分母
     及 Z_R 相关分母为零时 ValueError；使用 ``np.errstate(ignore)`` 后统一
     检查结果有限；返回值仅 hR（不返回 eta/Z_R 中间量）；
   - **gauge source 身份**：``_gauge_source_identity`` 只做文件存在检查，
     计算 sha256（整文件流式读取）与 size/mtime；gauge 不存在返回 None，
     此时 flow/OPE contract 不含 input_source/flow_contract_sha256（缓存
     不绑定源内容，存在重用风险——调用方应保证 gauge 可用或提供
     input_source_identity 显式覆盖）；
   - ``MOMENTA_ALL`` 用 ``_MOM_DIRS=(0,2)`` 产生 8 个含全零；``MOMENTA_Z``
     是独立常量 [0,2,4]；两者不是所有可能动量（只是 test9 默认集合）；
   - 本模块顶层的 ``_CACHE_SCHEMA`` 及算法版本字符串是契约 SHA 的输入，
     修改会让所有现存缓存失效；不要随意改版本号。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time

import h5py
import numpy as np

from ..tools import get_backend, get_backend_name, set_precision
from ..tools._io import save_tensor_h5
from ..pipeline._config import (
    NT, NX, NEV, NEV1, PRECISION, get_gauge_path,
)
from ..pipeline._steps import (
    compute_vertices_for_config, compute_2pt_for_config_multi,
    compute_2pt_polarizations_for_config_multi,
    TWO_POINT_POLARIZATIONS,
    _info, _momentum_tag,
)
from ..renorm import (
    wilson_flow, flow_action_density, tmd_matrix_elements_time,
    full_channel_tmd_ope_time, full_channel_tmd_ope_time_2d,
)
from ..operator import (
    read_gauge_lime, GRADIENT_FLOW_CHANNELS,
    GRADIENT_FLOW_ORIENTATIONS, GRADIENT_FLOW_COMPONENTS,
)


_CACHE_SCHEMA = "pyqcd.physical-cache.v1"
_CONTRACT_JSON_ATTR = "pyqcd_cache_contract_json"
_CONTRACT_SHA_ATTR = "pyqcd_cache_contract_sha256"
_VERTEX_ALGORITHM_VERSION = "pyqcd.pipeline.vertex-multi.v1"
_MULTI_2PT_ALGORITHM_VERSION = "pyqcd.pipeline.multi-2pt.v1"
_POLARIZED_2PT_ALGORITHM_VERSION = (
    "pyqcd.pipeline.multi-2pt.v3-source-resolved-polarized")
_FLOW_ALGORITHM_VERSION = "pyqcd.renorm.wilson-flow.v1"
_OPE_ALGORITHM_VERSION = "pyqcd.pipeline.tmd-ope-time.v1"
_FULL_OPE_ALGORITHM_VERSION = (
    "pyqcd.pipeline.tmd-ope-time-full-channel.v2")
_FULL_2D_OPE_ALGORITHM_VERSION = (
    "pyqcd.pipeline.tmd-ope-time-full-channel-2d.v3")


def _cache_float(value, name):
    """把物理浮点参数规范化为有限 Python float。"""
    array = np.asarray(value)
    if array.ndim != 0:
        raise ValueError(f"{name} 必须为有限标量")
    result = float(array)
    if not np.isfinite(result):
        raise ValueError(f"{name} 必须为有限标量")
    return result


def _cache_int(value, name):
    """把格点整数规范化，同时拒绝 bool 与有损浮点转换。"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)):
        raise ValueError(f"{name} 必须为非布尔格点整数")
    return int(value)


def _cache_int_list(values, name):
    """把输入转成非空格点整数列表（元素经 ``_cache_int`` 严格校验）。

    目的
    ----
    统一校验 z_list/b_list/b_x_list/b_y_list 等离散格点坐标输入：拒绝标量
    str/bytes（避免被逐字符迭代）、拒绝空序列、逐元素拒绝 bool 与浮点，
    保证后续 contract/shape/tag 的语义明确。

    参数
    ----
    values : iterable[int]
        待规范化的坐标值序列；不能是 str/bytes（虽然可迭代但语义错误）。
    name : str
        字段名，用于错误消息（如 ``"z_list"``）。

    返回
    ----
    list[int]
        保序的 Python int 列表（长度与输入一致）。

    异常
    ----
    - ``ValueError``：不可迭代、为空、或任一元素非整数/bool（_cache_int
      抛出中文消息并带 name 元素定位；str/bytes 可迭代但元素为字符，会在
      _cache_int 处以非整数报错——源码未显式 reject str，但最终 ValueError）。

    Notes
    -----
    - 不做去重或排序；重复检查由调用方（如 _validate_tmd_2d_request 对
      z/b 列表做 set 检查）；
    - 生成器会被一次性消费为 list；
    - 不做范围/符号校验（负 z 允许性由具体请求校验决定）。
    """
    try:
        values = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} 必须为非空格点整数列表") from exc
    if not values:
        raise ValueError(f"{name} 不能为空")
    return [_cache_int(value, f"{name} 元素") for value in values]


def _validate_flow_controls(tau, eps):
    """验证流控制量，且在任何流场 IO 前拒绝非法请求。"""
    tau = _cache_float(tau, "tau")
    eps = _cache_float(eps, "eps")
    if tau < 0.0:
        raise ValueError("tau 必须为非负有限标量")
    if eps <= 0.0:
        raise ValueError("eps 必须为正有限标量")
    return tau, eps


def _validate_precision(precision):
    """缓存与 gauge API 仅接受两种显式复数精度标签。"""
    if (not isinstance(precision, (str, np.str_))
            or str(precision) not in ("complex64", "complex128")):
        raise ValueError("precision 必须是 'complex64' 或 'complex128'")
    return str(precision)


def _validate_2pt_polarization(polarization):
    """Validate the two supported source-resolved baryon polarizations."""
    if (not isinstance(polarization, (str, np.str_))
            or str(polarization) not in TWO_POINT_POLARIZATIONS):
        raise ValueError(
            "polarization 必须是 'nopol' 或 'pol35'")
    return str(polarization)


def _validate_momenta(momenta):
    """保序规范化非空三整数动量列表，拒绝 bool 与歧义结构。"""
    if isinstance(momenta, (str, bytes)):
        raise ValueError("momenta 必须为非空三整数动量列表")
    try:
        requested = list(momenta)
    except TypeError as exc:
        raise ValueError("momenta 必须为非空三整数动量列表") from exc
    if not requested:
        raise ValueError("momenta 不能为空")
    normalized = []
    seen = set()
    for index, momentum in enumerate(requested):
        if isinstance(momentum, (str, bytes)):
            raise ValueError(f"momentum[{index}] 必须恰含三个整数")
        try:
            components = list(momentum)
        except TypeError as exc:
            raise ValueError(
                f"momentum[{index}] 必须恰含三个整数") from exc
        if len(components) != 3:
            raise ValueError(f"momentum[{index}] 必须恰含三个整数")
        normalized_momentum = tuple(
            _cache_int(component, f"momentum[{index}] 分量")
            for component in components)
        if normalized_momentum in seen:
            raise ValueError(
                f"momenta 含重复动量 {normalized_momentum}，会合并输出槽")
        seen.add(normalized_momentum)
        normalized.append(normalized_momentum)
    return normalized


def _validate_channels(channels):
    """保序验证 multi-2pt 通道，并拒绝会覆盖输出键的重复项。"""
    if isinstance(channels, (str, bytes)):
        raise ValueError("channels 必须为非空通道列表")
    try:
        requested = list(channels)
    except TypeError as exc:
        raise ValueError("channels 必须为非空通道列表") from exc
    if not requested:
        raise ValueError("channels 不能为空")
    supported = {"pp", "pn", "pion"}
    for channel in requested:
        if not isinstance(channel, (str, np.str_)) or str(channel) not in supported:
            raise ValueError("channels 仅支持 pp、pn、pion")
    normalized = [str(channel) for channel in requested]
    if len(normalized) != len(set(normalized)):
        raise ValueError("channels 不得包含重复通道")
    return normalized


def _validate_v_kind(v_kind):
    """校验顶点类型标签必须为 ``'VDV'`` 或 ``'VVV'``。

    目的
    ----
    规范化 2pt 缓存契约/分派使用的顶点种类（VdV 两点顶点 vs VVV 三夸克
    顶点），防止非法字符串导致契约或分支歧义。

    参数
    ----
    v_kind : str or np.str_
        顶点类型标签；仅大写 ``'VDV'``/``'VVV'`` 被接受（小写不自动转换）。

    返回
    ----
    str
        Python str 形式（'' 校验通过后返回值）。

    异常
    ----
    ``ValueError``：非 str 或值不在 {'VDV','VVV'}（消息列出合法值）。

    Notes
    -----
    - 与 ``_steps.compute_2pt_for_config_multi`` 的 v_kind 语义对应
      （后者只判断 == 'VVV'，非 VVV 走 VdV；本模块先严格校验）；
    - np.str_ 被接受并转 Python str。
    """
    if not isinstance(v_kind, (str, np.str_)) or str(v_kind) not in (
            "VDV", "VVV"):
        raise ValueError("v_kind 必须是 'VDV' 或 'VVV'")
    return str(v_kind)


def _validate_tmd_directions(z_dir, b_dir):
    """验证 TMD 的两个不同、受支持的空间方向。"""
    directions = []
    for name, value in (("z_dir", z_dir), ("b_dir", b_dir)):
        value = _cache_int(value, name)
        if value not in (0, 1, 2):
            raise ValueError(
                f"{name} 必须是受支持的空间方向 0=x, 1=y, 2=z")
        directions.append(value)
    if directions[0] == directions[1]:
        raise ValueError("z_dir 与 b_dir 必须是不同的空间方向")
    return tuple(directions)


def _validate_tmd_request(tau, eps, precision, z_dir, b_dir,
                          z_list, b_list):
    """规范化 OPE 请求，独立于组态目录和缓存存在性。"""
    tau, eps = _validate_flow_controls(tau, eps)
    precision = _validate_precision(precision)
    z_dir, b_dir = _validate_tmd_directions(z_dir, b_dir)
    z_list = _cache_int_list(z_list, "z_list")
    b_list = _cache_int_list(b_list, "b_list")
    return tau, eps, precision, z_dir, b_dir, z_list, b_list


def _validate_tmd_2d_request(
        tau, eps, precision, z_dir, b_x_dir, b_y_dir,
        z_list, b_x_list, b_y_list, transverse_order):
    """Validate two-component finite-b OPE requests."""
    tau, eps = _validate_flow_controls(tau, eps)
    precision = _validate_precision(precision)
    directions = []
    for name, value in (
            ("z_dir", z_dir), ("b_x_dir", b_x_dir),
            ("b_y_dir", b_y_dir)):
        value = _cache_int(value, name)
        if value not in (0, 1, 2):
            raise ValueError(
                f"{name} 必须是受支持的空间方向 0=x, 1=y, 2=z")
        directions.append(value)
    if len(set(directions)) != 3:
        raise ValueError("z_dir、b_x_dir、b_y_dir 必须互不相同")
    try:
        transverse_order = tuple(transverse_order)
    except TypeError as exc:
        raise ValueError(
            "transverse_order 必须是 (0,1) 或 (1,0)") from exc
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer))
           for value in transverse_order):
        raise ValueError("transverse_order 必须含非布尔整数")
    transverse_order = tuple(int(value) for value in transverse_order)
    if transverse_order not in ((0, 1), (1, 0)):
        raise ValueError("transverse_order 必须是 (0,1) 或 (1,0)")
    z_list = _cache_int_list(z_list, "z_list")
    b_x_list = _cache_int_list(b_x_list, "b_x_list")
    b_y_list = _cache_int_list(b_y_list, "b_y_list")
    if any(value < 0 for value in z_list):
        raise ValueError("z_list 必须为非负整数")
    for name, values in (
            ("z_list", z_list), ("b_x_list", b_x_list),
            ("b_y_list", b_y_list)):
        if len(values) != len(set(values)):
            raise ValueError(f"{name} 不得重复")
    return (
        tau, eps, precision, directions[0], directions[1], directions[2],
        z_list, b_x_list, b_y_list, transverse_order,
    )


def _canonical_contract_json(contract):
    """稳定、无空白、键排序的 UTF-8 JSON 物理契约。

    目的
    ----
    将契约 dict 编码为跨进程一致的 canonical JSON 字符串（键排序、无空白、
    ensure_ascii、拒绝 NaN），用于 HDF5 attrs 保存与 SHA-256 摘要；任意字段
    顺序变化不会改变摘要，而任何值/字段变化都会改变摘要（缓存边界）。

    参数
    ----
    contract : dict
        物理契约（算法版本、artifact、conf_id、lattice、shape、precision、
        momenta/z_list/b_list、flow_contract_sha256 等）。

    返回
    ----
    str
        canonical JSON 文本。

    异常
    ----
    - ``TypeError``：含不可 JSON 序列化对象（如 numpy 整数/dtype 未转）；
    - ``ValueError``：含 NaN/Inf（allow_nan=False）或循环引用。

    Notes
    -----
    - 序列化参数是契约 SHA 计算依据，修改会导致所有既有缓存失效；
    - list 顺序不排序（保持 z_list/b_list/momenta 语义顺序）；
    - 所有契约构造处需把 numpy 标量转成 Python 原生类型（int/float/list）
      后再写入，否则 json.dumps 可能抛 TypeError。
    """
    return json.dumps(
        contract, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False)


def _contract_sha256(contract):
    """计算 canonical JSON 契约的 SHA-256 十六进制摘要。

    目的
    ----
    为 strict canonical 文件命名（文件名包含 ``sha256-<digest>``）与 HDF5
    ``pyqcd_cache_contract_sha256`` 属性提供一致摘要；读取端用同样函数重算
    校验请求契约与文件契约是否完全一致。

    参数
    ----
    contract : dict
        契约 dict（会经 ``_canonical_contract_json`` 序列化）。

    返回
    ----
    str
        64 字符小写 hex SHA-256（对 UTF-8 encoded canonical JSON 计算）。

    异常
    ----
    同 ``_canonical_contract_json``（TypeError/ValueError）。

    Notes
    -----
    - 同一 contract 每次结果确定（无时间/随机成分）；
    - 摘要用于“可证伪的 metadata”而非安全签名，防误读/篡改非恶意；
    - 计算成本小（纯 json+hash），在读路径可频繁重算。
    """
    payload = _canonical_contract_json(contract)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _attr_text(value):
    """把 HDF5 属性值解码为 Python str；非文本返回 None。

    目的
    ----
    统一处理 h5py 可能返回的 bytes/np.bytes_/str 三种文本表示，用于读取
    contract JSON 与 SHA 属性；非文本属性（数字/数组/None）返回 None 以便
    上层将其判定为“缺少完整契约元数据”。

    参数
    ----
    value : object
        h5py attrs 取出的原始值。

    返回
    ----
    str or None
        bytes/np.bytes_ → UTF-8 解码 str；str 或 np.str_（np.str_ 是 str
        子类）→ 原样返回；其他（数字/数组/None 等）→ None。

    异常
    ----
    - ``UnicodeDecodeError``：bytes 非合法 UTF-8 时未捕获，会传播；
    - 调用方 ``_load_contract_h5`` 的 except 未包含 UnicodeDecodeError，
      因此损坏属性若含非法 UTF-8 会直接抛（不是返回 reason）。

    Notes
    -----
    - 与 ``_steps._strict_attr_text`` 类似但更窄（不显式处理 np.str_ 分支）；
    - 不 strip 空白；canonical JSON 校验对空白敏感。
    """
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    if isinstance(value, str):
        return value
    return None


def _save_contract_h5(array, path, contract):
    """把数据和契约写入同一临时 HDF5，再原子发布最终文件。

    目的
    ----
    canonical HDF5 产物的原子写入实现：在目标同目录创建临时文件，经
    ``save_tensor_h5`` 写 dataset ``data``，再以 ``r+`` 附加契约 JSON/SHA
    attrs 并 flush，最后 ``os.replace`` 原子替换最终路径；中断时删除临时
    文件，避免留下半写文件或只有数据无契约的文件被读取。

    参数
    ----
    array : array-like
        要保存的数组（numpy/cupy/torch 均可；save_tensor_h5 转换 CPU numpy）。
    path : str or os.PathLike
        最终 HDF5 文件路径；父目录自动 makedirs。
    contract : dict
        物理契约；编码为 canonical JSON 与 SHA-256 写入文件 attrs。

    返回
    ----
    None

    异常
    ----
    - ``ValueError``：临时 h5 顶层 keys 不是恰好 {'data'} 或 data 非 Dataset；
    - ``OSError``：目录创建、临时文件创建、save_tensor_h5 写入、h5py 打开
      附加 attrs、os.replace 失败；
    - ``TypeError``/``ValueError``：contract 序列化失败；源码先计算
      payload/digest 再创建临时文件，因此序列化失败时不会留下临时文件；
    - finally 清理只捕获 ``FileNotFoundError``（os.replace 成功后会触发这个
      正常路径）；其它清理错误可能覆盖主异常（源码行为）。

    关键步骤
    --------
    1. ``path=os.fspath(path)``、取 directory 并 makedirs（空 dirname 用 '.'）；
    2. 先算 payload 与 digest（若 contract 非法此刻即抛，不创建临时文件）；
    3. 创建同目录 ``tempfile.NamedTemporaryFile(prefix=f'.{basename}.',
       suffix='.tmp.h5', delete=False)``，记录路径；
    4. ``save_tensor_h5(array, temporary_path)``；
    5. 打开临时 h5 r+：校验顶层仅 {'data'} 且为 Dataset；写
       ``_CONTRACT_JSON_ATTR``/``_CONTRACT_SHA_ATTR`` 两 attrs 并 flush；
    6. ``os.replace(temporary_path, path)`` 原子发布；
    7. finally 尝试 unlink temporary_path，仅忽略 FileNotFoundError。

    Notes
    -----
    - 临时文件同目录保证跨文件系统 replace 失败不会发生；
    - 发布后目标文件顶层只有 data（attrs 不计入 keys）；读取端
      ``_load_contract_h5`` 同规则校验；
    - 不写 flow/OPE 专用 payload SHA 属性（由 _steps 的 OPE 写入路径另行
      处理；本模块产物仅契约两属性）；
    - 若 os.replace 后 finally unlink 抛 PermissionError 等会干扰返回/覆盖
      原流程；正常本地文件系统 unlink 原路径已不存在 → FileNotFoundError
      被吞。
    """
    path = os.fspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    # 先构造/校验契约，失败时不留下空临时文件
    payload = _canonical_contract_json(contract)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    with tempfile.NamedTemporaryFile(
            dir=directory, prefix=f".{os.path.basename(path)}.",
            suffix=".tmp.h5", delete=False) as temporary:
        temporary_path = temporary.name
    try:
        save_tensor_h5(array, temporary_path)
        with h5py.File(temporary_path, "r+") as handle:
            # 强制规范布局：顶层只允许 data 数据集（契约放 attrs）
            if set(handle.keys()) != {"data"}:
                raise ValueError("canonical HDF5 顶层数据集必须只有 data")
            if not isinstance(handle["data"], h5py.Dataset):
                raise ValueError("canonical HDF5 data 必须是 Dataset")
            handle.attrs[_CONTRACT_JSON_ATTR] = payload
            handle.attrs[_CONTRACT_SHA_ATTR] = digest
            handle.flush()
        # 原子发布：可被读取方看到时已含完整 data+attrs
        os.replace(temporary_path, path)
    finally:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass


def _as_numpy_contract_array(value):
    """把后端数组转为 NumPy 视图/副本以执行持久化边界检查。"""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "get") and callable(value.get):
        value = value.get()
    return np.asarray(value)


def _validate_contract_array(value, name, expected_shape, expected_dtype):
    """严格验证待返回或写入的数组，不做隐式 cast。

    目的
    ----
    canonical 持久化/返回前的守卫：把任意后端数组转 numpy 后，要求 shape、
    dtype 与有限性完全满足契约；任一不符立即抛带名称与期望值的 ValueError，
    防止写出/返回与 contract 不一致的数据。

    参数
    ----
    value : array-like
        待校验数组/张量（torch detach/cpu/numpy、cupy .get() 或其它 np.asarray
        可处理对象）。
    name : str
        错误消息中的对象名（如 ``"flowed gauge"``/``"TMD OPE"``/
        ``"2D TMD OPE"``）。
    expected_shape : sequence[int]
        期望精确形状（转 tuple 比较）。
    expected_dtype : numpy dtype-like
        期望精确 dtype（np.dtype 化后比较；不做隐式 cast，complex128 与
        complex64 不等即失败）。

    返回
    -------
    numpy.ndarray
        转换后的 CPU numpy 数组（shape/dtype 已确认且有限）。

    异常
    ----
    - ``ValueError``：数组无法转换（TypeError/ValueError/RuntimeError 包装
      成中文消息）；shape 不匹配；dtype 不匹配；不能执行有限性检查（包装）
      或含 NaN/Inf；
    - ``AttributeError``：value 为不支持对象时 _as_numpy_contract_array
      可能抛（若 np.asarray 失败抛的是 TypeError/ValueError 会被包装）。

    关键步骤
    --------
    1. ``_as_numpy_contract_array(value)``（异常包装 ValueError）；
    2. 比较 ``array.shape == tuple(expected_shape)``；
    3. 比较 ``array.dtype == np.dtype(expected_dtype)``；
    4. ``_array_all_finite(array)`` 分块检查有限性，非有限抛 ValueError；
    5. 返回 array。

    Notes
    -----
    - 转换返回的 numpy 与输入若已是同形同 type numpy 则为同一对象（无复制）；
    - 不检查 attrs/契约 JSON（那是读写层的职责）；
    - torch CPU tensor 经 ``_as_numpy_contract_array`` detach/cpu/numpy；
      CUDA tensor 会搬到 CPU（代价高但保证验证）；
    - 有限性检查按首轴分块，控制临时布尔数组内存。
    """
    try:
        array = _as_numpy_contract_array(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} 无法转换为可验证数组: {exc}") from exc
    expected_shape = tuple(expected_shape)
    if array.shape != expected_shape:
        raise ValueError(
            f"{name} shape 契约不匹配: expected {expected_shape}, "
            f"got {array.shape}")
    expected_dtype = np.dtype(expected_dtype)
    if array.dtype != expected_dtype:
        raise ValueError(
            f"{name} dtype 契约不匹配: expected {expected_dtype}, "
            f"got {array.dtype}")
    try:
        finite = _array_all_finite(array)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 不能执行有限性检查: {exc}") from exc
    if not finite:
        raise ValueError(f"{name} 必须全部有限")
    return array


def _array_all_finite(array):
    """分首轴执行有限性检查，避免大规范场/顶点的全尺寸布尔副本。"""
    array = np.asarray(array)
    if array.ndim == 0:
        return bool(np.isfinite(array))
    for index in range(array.shape[0]):
        if not np.isfinite(array[index]).all():
            return False
    return True


def _load_contract_h5(path, contract, *, expected_shape,
                      expected_dtype):
    """仅在 JSON、SHA-256 与数组边界都精确一致时读取缓存。

    目的
    ----
    严格读取 canonical HDF5：核验请求契约与文件 attrs 中的 canonical JSON/
    SHA-256 完全一致（含 JSON 自身哈希自洽），顶层只允许 dataset ``data``，
    并检查 shape/dtype/有限性；任何不满足返回 ``(None, reason)`` 而不抛错，
    由调用方决定忽略并重算。

    参数
    ----
    path : str or os.PathLike
        候选 HDF5 文件路径（要求为 .h5 由上层筛选/本函数直接打开）。
    contract : dict
        请求端期望的物理契约（与写入时保存的 dict 等值，顺序无关）。
    expected_shape : sequence[int]
        期望 dataset 完整 shape。
    expected_dtype : numpy dtype-like
        期望 dataset dtype。

    返回
    -------
    tuple[numpy.ndarray or None, str or None]
        - 成功：``(data, None)``，data 为 ``dataset[...]`` 读入内存的 numpy
          数组；
        - 失败：``(None, reason)``，reason 为中文原因（缺少属性/哈希不一致/
          契约不一致/布局错误/shape/dtype 不匹配/有限性失败/不可读等）。

    异常
    ----
    本函数捕获 ``KeyError, OSError, RuntimeError, TypeError, ValueError``
    转为 reason；**不捕获** UnicodeDecodeError（若 attrs 非法 UTF-8 由
    _attr_text 抛出会直接向上传播——这是源码边界）。

    关键步骤
    --------
    1. 预期 payload = ``_canonical_contract_json(contract)``；
       expected_digest = sha256(expected_payload)；
    2. 打开 h5：读取两个 attrs 并 ``_attr_text`` 解码；任一 None →
       ``(None, '缺少完整物理契约元数据')``；
    3. 计算 payload 自身 SHA 摘要，若与存储 digest 不等 →
       'HDF5 契约 SHA-256 与 JSON 不一致'；
    4. 若 payload/digest 与请求期望不等 → 'HDF5 物理契约与请求不一致'；
    5. 检查顶层 keys 恰为 {'data'}；缺少 data / 非 Dataset → reason；
    6. shape/dtype 与 expected 比较；不符 → reason；
    7. ``data = dataset[...]``；``_array_all_finite`` 检查（异常包装）；
       非有限 → reason 'data 含 NaN 或 Inf'；
    8. 返回 (data, None)。

    Notes
    -----
    - **只读验证**，不修改文件；读取 data 是内存复制，不持有句柄；
    - 先校验 payload 自洽（防 attrs 半写/手工改 JSON 不更新 SHA），再与
      请求契约比对；
    - 错误不抛而是返回原因，配合 ``_load_first_matching_cache`` 多候选探测；
    - 不检查 dataset 的其它 attrs 是否存在或多余（仅契约两属性 + 布局）；
    - 不检查文件是否有额外根组/链接（keys 检查覆盖顶层项目）。
    """
    expected_payload = _canonical_contract_json(contract)
    expected_digest = hashlib.sha256(
        expected_payload.encode("utf-8")).hexdigest()
    try:
        with h5py.File(path, "r") as handle:
            payload = _attr_text(handle.attrs.get(_CONTRACT_JSON_ATTR))
            digest = _attr_text(handle.attrs.get(_CONTRACT_SHA_ATTR))
            if payload is None or digest is None:
                return None, "缺少完整物理契约元数据"
            actual_digest = hashlib.sha256(
                payload.encode("utf-8")).hexdigest()
            if digest != actual_digest:
                return None, "HDF5 契约 SHA-256 与 JSON 不一致"
            if payload != expected_payload or digest != expected_digest:
                return None, "HDF5 物理契约与请求不一致"
            if set(handle.keys()) != {"data"}:
                return None, "HDF5 顶层数据集必须只有 data"
            if "data" not in handle:
                return None, "HDF5 缺少 data 数据集"
            dataset = handle["data"]
            if not isinstance(dataset, h5py.Dataset):
                return None, "HDF5 data 不是数据集"
            shape = tuple(dataset.shape)
            if shape != tuple(expected_shape):
                return None, (
                    f"data 完整 shape 不匹配: expected {tuple(expected_shape)}, "
                    f"got {shape}")
            if dataset.dtype != np.dtype(expected_dtype):
                return None, f"data dtype 不匹配: {dataset.dtype}"
            data = dataset[...]
            try:
                finite = _array_all_finite(data)
            except (TypeError, ValueError) as exc:
                return None, f"data 不能执行有限性检查: {exc}"
            if not finite:
                return None, "data 含 NaN 或 Inf"
            return data, None
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return None, f"HDF5 不可读: {exc}"


def _load_first_matching_cache(paths, contract, logger, *, expected_shape,
                               expected_dtype):
    """只读探测新旧路径；没有可证 HDF5 元数据的候选一律跳过。

    目的
    ----
    按候选顺序（canonical 优先，随后 legacy）寻找第一个“可证”的 canonical
    HDF5 缓存：文件必须存在且以 ``.h5`` 结尾（非 .h5 如旧 .npy/.npz 无
    contract 元数据，直接忽略并记日志），并通过 ``_load_contract_h5`` 的
    contract JSON/SHA/shape/dtype/有限性全部校验；失败候选记日志 ignored 后
    继续下一个，全部失败返回 ``(None, None)``。

    参数
    ----
    paths : iterable[str or os.PathLike]
        候选文件路径序列（可包含重复/非 h5）；按顺序探测。
    contract : dict
        期望物理契约（传给 _load_contract_h5 比对）。
    logger : callable/logging.Logger/None
        ``_info`` 兼容日志目标；记录 ignored 原因。
    expected_shape : sequence[int]
        期望数组完整 shape。
    expected_dtype : numpy dtype-like
        期望 dtype。

    返回
    -------
    tuple[numpy.ndarray or None, str or None]
        - 命中：``(array, path)``，path 为命中的候选路径（原始路径值）；
        - 未命中：``(None, None)``。

    异常
    ----
    本函数自身不抛读取/校验异常（_load_contract_h5 返回 reason；非 .h5 只
    日志）；但 ``os.fspath(path)`` 对非法类型 TypeError，``_load_contract_h5``
    中未捕获的 UnicodeDecodeError 可能传播（attrs 非 UTF-8 损坏时）。

    算法步骤
    --------
    1. seen=set() 去重（相同路径只探测一次，保留首次出现顺序语义）；
    2. for path in paths：
       a. 转 os.fspath；若已见或文件不存在（os.path.exists False）→ 跳过
          （不存在不记 ignored，避免探测噪音）；
       b. 加入 seen；
       c. 若不以 '.h5' 结尾 → 日志 "ignored cache without provable HDF5
          metadata: <path>" 并 continue（**legacy .npy 永不命中**）；
       d. 调 ``_load_contract_h5(path, contract, expected_shape=...,
          expected_dtype=...)``；
       e. 若返回 array 非 None → 立即返回 (array, path)（命中第一个）；
         否则日志 "ignored incompatible cache: <path> (<reason>)" 并继续；
    3. 返回 (None, None)。

    Notes
    -----
    - 探测过程**只读**，不修复/不重算；命中判断完全依赖契约；
    - 路径存在性用 ``os.path.exists``；若路径是名字以 .h5 结尾的目录，
      会进入 _load_contract_h5 打开失败并返回 reason 后继续下一个候选；
    - 日志消息由调用方 logger 控制，None 时静默；
    - 候选重复会去重；返回的命中 path 是循环中经 ``os.fspath`` 化后的
      字符串（调用方传 Path 时返回 str）；
    - 多候选时前一个 .h5 损坏不会阻止后一个有效候选命中（依次尝试）。
    """
    seen = set()
    for path in paths:
        path = os.fspath(path)
        if path in seen or not os.path.exists(path):
            continue
        seen.add(path)
        if not path.endswith(".h5"):
            _info(logger, f"  ignored cache without provable HDF5 metadata: "
                          f"{path}")
            continue
        array, reason = _load_contract_h5(
            path, contract, expected_shape=expected_shape,
            expected_dtype=expected_dtype)
        if array is not None:
            return array, path
        _info(logger, f"  ignored incompatible cache: {path} ({reason})")
    return None, None


def _float_tag(value):
    """生成简短可读标签；精确身份由完整 SHA-256 保证。

    目的
    ----
    把浮点参数（tau/eps）编码为文件名安全的短串（负号→m、加号→p、小数点→p，
    去掉无意义的尾 ".0"），用于人类可读缓存 tag；精确身份由完整契约 SHA
    保证，因此此编码无需单射。

    参数
    ----
    value : float-like
        数值（float 强转；NaN/inf 会得 'nan'/'inf' 字符串，但上游
        _validate_flow_controls 已保证有限）。

    返回
    ----
    str
        例：3.0→'3'、0.05→'0p05'、-1.5→'m1p5'、1e-06→'1em06'
        （按 repr(float) 后依次做 -.+ 替换与去掉尾 '.0'）；仅作可读展示，
        不保证对任意 float repr 形式都直观。

    异常
    ----
    ``TypeError``/``ValueError``：value 不可 float 转换。

    Notes
    -----
    - 仅用于显示/文件名可读段；不同浮点 repr 可能碰撞（如 1e-6 与 0.000001
      的即便写入不同契约 SHA 也会区分文件）；
    - 不做非有限拦截（由调用方保证）。
    """
    text = repr(float(value))
    if text.endswith(".0"):
        text = text[:-2]
    return (text.replace("-", "m").replace("+", "p")
            .replace(".", "p"))


def _int_tag(value):
    """把整数编码为文件名安全短标签（负号写成 ``m<abs>``）。

    目的：为 z_dir/b_dir/staple_length 等整数字段生成可读且安全的 tag
    （避免文件名中以 '-' 开头的歧义/跨平台问题）；正数直接十进制，负数
    用 ``m`` 前缀 + 绝对值。

    参数：``value`` 整数（可负）。
    返回：str（如 0→'0'、2→'2'、-1→'m1'）。
    异常：不可与 0 比较/格式化时抛 TypeError（通常只传 int）。
    Notes：精确身份仍由完整 contract SHA 保证，此编码非单射需求。
    """
    return f"m{abs(value)}" if value < 0 else str(value)


def _sequence_tag(prefix, values):
    """把离散采样列表编码为 ``<prefix><len>_<first>to<last>`` 短标签。

    目的
    ----
    为 z_list/b_list/b_x_list/b_y_list 等列表生成读取友好的文件 tag（包含
    长度与首尾值便于人工辨识），列表为空时给 ``<prefix>0_empty``（虽然上游
    校验 reject 空列表，此处仍防御）。

    参数
    ----
    prefix : str
        字段前缀（如 ``'z'``、``'b'``、``'bx'``、``'by'``）。
    values : sequence[int]
        非空整数值列表（保序；首/尾用于展示）。

    返回
    ----
    str
        - 空：``f"{prefix}0_empty"``；
        - 非空：``f"{prefix}{len}_<first_tag>to<last_tag>"``，首尾经
          ``_int_tag`` 处理负号。

    异常
    ----
    values 无 len/索引/不可比较格式化时抛 TypeError/IndexError；通常传已
    规范化 list[int]。

    Notes
    -----
    - 只编码首尾，不反映中间元素；精确身份由契约 SHA 保证；
    - 中间值变化会改变契约 SHA → 文件名变化，不会误命中。
    """
    if not values:
        return f"{prefix}0_empty"
    return (f"{prefix}{len(values)}_{_int_tag(values[0])}"
            f"to{_int_tag(values[-1])}")


def _safe_tag_text(value):
    """把字符过滤成文件名安全片段（仅保留字母数字与下划线，其余替换 ``-``）。

    目的：为 precision/color_normalization 等文本字段生成安全文件名段，
    防止路径分隔符/空格/特殊字符破坏路径；用于 tag 仅辅助可读性。

    参数：``value`` 任意转 str 的对象。
    返回：str，仅含 ``isalnum()`` 或 ``_`` 的字符，其余逐字符替换为 ``-``
    （Unicode 字母数字按 Python isalnum 保留，如中文/希腊字母可能保留）。
    异常：value 的 __str__ 异常可能传播。
    Notes：不处理空串（返回空串会形成连续下划线）；不限制长度；替换不是
    可逆编码（仅展示用）。
    """
    return "".join(
        char if char.isalnum() or char == "_" else "-"
        for char in str(value))


def _sha256_file(path):
    """按 1 MiB 分块计算文件 SHA-256 十六进制摘要。

    目的：为 ILDG gauge 源文件生成内容身份（写入 flow/OPE contract 与
    flow_cache_tag），探测缓存是否基于同一规范组态；分块流式读取避免大文件
    一次性载入内存。

    参数
    ----
    path : str or os.PathLike
        待哈希文件路径。

    返回
    ----
    str
        64 字符小写 hex SHA-256。

    异常
    ----
    - ``FileNotFoundError``/``OSError``：打开/读取失败（_gauge_source_identity
      先 isfile 检查，但并发删除仍可触发）；
    - PermissionError 等 OSError 向上传播（gauge_source 函数未捕获）。

    Notes
    -----
    - 读取块大小 1 MiB；对大 EOS/数百 MB gauge 文件计算需秒级 IO，故每次
      调用 flow/OPE 都重算（缓存命中路径也会算一次以构造契约）——是本模块
      的潜在 IO 成本；
    - lambda 使用 stream.read(1MiB) 直到返回 b''；
    - 不处理符号链接特殊语义（open 跟随）。
    """
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _gauge_source_identity(conf_id):
    """Return a content identity for production gauge input when available.

    目的
    ----
    为某组态生产 gauge 文件生成内容身份 dict（路径绝对化 + 大小 + mtime +
    SHA-256），写入 flow/OPE 物理契约以实现规范组态溯源与缓存拒绝错配；
    文件不存在返回 None 表示无源身份可绑定。

    参数
    ----
    conf_id : int or str
        组态编号（用于 get_gauge_path）。

    返回
    -------
    dict or None
        文件存在：``{'path': abspath, 'size_bytes': int, 'mtime_ns': int,
        'sha256': hex}``；不存在：None。

    异常
    ----
    - ``OSError``：isfile/stat/open 读取失败（权限/IO 错误）时可能向上抛
      （isfile 对不存在返回 False；但 stat 竞态/temp 权限异常不被捕获）；
    - get_gauge_path 构造异常（极端 config 错误）。

    Notes
    -----
    - **不检查 ``.lime.contents`` 目录解析**：本函数只检查 ``get_gauge_path``
      返回的路径（通常 .lime 文件；若真实数据以 .lime.contents 目录存在且
      .lime 不是文件，则返回 None → 无输入源绑定）；
    - 每次调用重算整文件 SHA-256（流式）→ 在大 gauge 上开销明显；
    - path 用 os.path.abspath（不 realpath 解 symlink），因此 symlink 目标
      变化但链接路径不变时 size/mtime（跟随 stat）与 sha 仍会变；
    - 返回 dict 会被 json 序列化进 contract，字段顺序不影响 canonical JSON。
    """
    path = get_gauge_path(conf_id)
    if not os.path.isfile(path):
        return None
    stat = os.stat(path)
    return {
        'path': os.path.abspath(path),
        'size_bytes': int(stat.st_size),
        'mtime_ns': int(stat.st_mtime_ns),
        'sha256': _sha256_file(path),
    }


def _flow_cache_contract(conf_id, tau, eps, precision, input_source=None):
    """构造 flowed gauge canonical 缓存契约 dict。

    目的
    ----
    依据请求参数（conf_id/tau/eps/precision）与可选输入源身份，生成完整
    flow 契约：algorithm_version、artifact='flowed_gauge'、schema、lattice、
    shape=(NT,NX,NX,NX,4,3,3)、dtype/precision、tau/eps，并把 input_source
    （若给出且非 None）纳入；该 dict 决定 flow 缓存文件名 SHA 与验收条件。

    参数
    ----
    conf_id : int
        组态编号（_cache_int 校验非 bool 整数）。
    tau : float
        流时间（非负有限，经 _validate_flow_controls）。
    eps : float
        RK3 步长（正有限）。
    precision : {'complex64','complex128'}
        精度标签（决定 dtype）。
    input_source : dict or None, optional
        输入规范组态身份（通常 ``_gauge_source_identity(conf_id)``）；
        ``None`` 时**不写入** input_source 字段（契约不含源身份，缓存不绑定
        源内容）。

    返回
    -------
    dict
        含键：algorithm_version、artifact、conf_id、dtype、eps、lattice、
        precision、schema、shape、tau，以及可选 input_source。

    异常
    ----
    - ``ValueError``/``TypeError``：来自 _validate_flow_controls/_validate_
      precision/_cache_int（非法 tau/eps/precision/conf_id）。

    Notes
    -----
    - lattice 固定用模块常量 NT/NX（非参数化，单系综假设）；
    - tau/eps 已通过验证会被 float 化（_validate_flow_controls 返回 float）；
    - 契约 dict 的字段值均为 json 可序列化原始类型（_cache_int 转 int，
      precision str，input_source 通常含 str/int）。
    """
    tau, eps = _validate_flow_controls(tau, eps)
    precision = _validate_precision(precision)
    contract = {
        "algorithm_version": _FLOW_ALGORITHM_VERSION,
        "artifact": "flowed_gauge",
        "conf_id": _cache_int(conf_id, "conf_id"),
        "dtype": precision,
        "eps": eps,
        "lattice": {"nt": int(NT), "nx": int(NX)},
        "precision": precision,
        "schema": _CACHE_SCHEMA,
        "shape": [int(NT), int(NX), int(NX), int(NX), 4, 3, 3],
        "tau": tau,
    }
    if input_source is not None:
        contract["input_source"] = input_source
    return contract


def _flow_cache_tag(contract):
    """由 flow 契约生成 canonical 文件名标签（可读参数 + 完整 SHA）。

    目的
    ----
    生成 flowed gauge 缓存文件名的核心 tag：
    ``v1_tau<f>_eps<f>_p<precision>_sha256-<digest>``；其中参数段便于人工
    浏览，缩短的精度/_ 过滤，完整契约 SHA 保证精确唯一性。

    参数
    ----
    contract : dict
        由 ``_flow_cache_contract`` 构造的 flow 契约（至少含 tau、eps、
        precision 字段）。

    返回
    ----
    str
        形如 ``v1_tau3_eps0p05_pcomplex64_sha256-<64hex>`` 的 tag。

    异常
    ----
    - ``KeyError``：contract 缺 tau/eps/precision；
    - 序列化/哈希异常：contract 含不可 JSON 类型等（来自 _contract_sha256）。

    Notes
    -----
    - 含 v1 前缀（flow 缓存版本）；契约变化/参数变化都会改变 SHA；
    - 文件名中还由调用方追加 ``_conf{conf_id}.h5``；
    - 该 tag 同时可用于其他展示（日志/缓存路径）。
    """
    return (
        f"v1_tau{_float_tag(contract['tau'])}_"
        f"eps{_float_tag(contract['eps'])}_"
        f"p{_safe_tag_text(contract['precision'])}_"
        f"sha256-{_contract_sha256(contract)}")


# ═══════════════════════════════════════════════════════════════════
# 动量集合（[pz, py, px]，格点单位 2π/L）
# ═══════════════════════════════════════════════════════════════════

# 集合 A：z 方向 [0,2,4]，其余为 0
MOMENTA_Z = [(0, 0, 0), (2, 0, 0), (4, 0, 0)]
# 集合 B：所有方向 (x,y,z) ∈ {0,2}³（8 个组合，含全零）
_MOM_DIRS = (0, 2)
MOMENTA_ALL = [(pz, py, px)
               for pz in _MOM_DIRS for py in _MOM_DIRS for px in _MOM_DIRS]


def momentum_tag(mom):
    """动量 → 单射标签；单个非负数字保持 ``P200`` 兼容格式。

    目的
    ----
    规范化动量三元组 ``(pz,py,px)`` 为 canonical 字符串标签（与
    ``_steps._momentum_tag`` 完全一致的规则）：三分量均在 0..9 时生成紧凑
    ``P000``/``P200``/``P400``，否则生成下划线分隔 ``P10_-2_0``；保证标签
    与动量一一可逆（由 parse_momentum_tag 验证 round-trip）。

    参数
    ----
    mom : sequence[int] length 3
        格点动量 [pz,py,px]（单位 2π/L 的整数分量，可为负）；须为长度 3
        的非布尔整数序列（经 _validate_momenta 校验，重复/长度/类型错误抛
        ValueError）。

    返回
    ----
    str
        canonical 动量标签。

    异常
    ----
    ``ValueError``：mom 不可迭代/长度≠3/含 bool 或非整数/重复分量（单元素
    列表不会重复，但 _validate_momenta 校验元素）；_momentum_tag 的错误
    消息。

    Notes
    -----
    - 与 ``_steps._momentum_tag`` 使用同一底层实现，保证 2pt 文件名/缓存
      key 跨模块一致；
    - 单动量输入也会经 ``_validate_momenta([mom])``，若 mom 本身是 str/bytes
      会被拒绝为非法（不是合法的三分量整数）；
    - 返回字符串即缓存 key/文件名片段，改格式会破坏旧缓存兼容。
    """
    momentum = _validate_momenta([mom])[0]
    return _momentum_tag(momentum)


def parse_momentum_tag(tag):
    """解析 ``momentum_tag`` 的 canonical 输出，不接受歧义别名。

    目的
    ----
    将 canonical 动量标签反转回 ``(pz,py,px)`` 整数三元组，并强制 round-trip
    校验（解析结果重新 momentum_tag 必须等于原串），拒绝非规范变体（如
    ``P0000``、``P02_0_0``、多余前导零/大小写/非整数），防止不同字符串映射
    同一动量导致缓存键歧义。

    参数
    ----
    tag : str or np.str_
        待解析标签；必须是 momentum_tag 的输出。

    返回
    ----
    tuple[int, int, int]
        解析出的 (pz,py,px) 元组。

    异常
    ----
    ``ValueError``：
    - tag 非 str/np.str_；
    - 不匹配紧凑形式（长度4且P+3数字）或下划线形式（P 后按 '_' 恰 3 段且
      非空）；
    - 段不能 int 转换（含空字符串/非数字）；
    - round-trip ``momentum_tag(momentum) != text``（非 canonical，例如
      ``P02_...``、多余字符/前导零/紧凑形式里非一位数字等）；
    所有解析错误统一包装为中文 ValueError（含示例 P200/P10_-2_0）。

    解析规则
    --------
    1. 若 len==4 且以 'P' 开头且后 3 字符全是数字 → 每字符作分量
       （形成紧凑 P000..P999）；
    2. elif 以 'P' 开头 → 去 P 后按 '_' split，须 3 段且非空，逐段 int；
    3. else 抛错；
    4. 校验 momentum_tag(momentum) == text；不符抛“不是 canonical”。

    Notes
    -----
    - 紧凑分支 ``text[1:].isdigit()`` 对 Unicode 数字（如全角）也可能为真，
      随后 int() 可解析，但 round-trip 会失败（momentum_tag 输出 ASCII）→
      最终仍拒绝；
    - 负号只能出现在下划线形式，紧凑分支 ``-`` 非 digit → 走下划线分支；
    - 不接受 tuple/list 输入，必须是字符串；
    - 与 ``_validate_momenta`` 一致，分量是任意 Python int（无范围限制）。
    """
    if not isinstance(tag, (str, np.str_)):
        raise ValueError("动量标签必须是 canonical 字符串")
    text = str(tag)
    try:
        if len(text) == 4 and text.startswith("P") and text[1:].isdigit():
            momentum = tuple(int(component) for component in text[1:])
        elif text.startswith("P"):
            fields = text[1:].split("_")
            if len(fields) != 3 or any(field == "" for field in fields):
                raise ValueError
            momentum = tuple(int(field) for field in fields)
        else:
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            "动量标签必须是 canonical P200 或 P10_-2_0 形式") from exc
    # round-trip 强制 canonical：拒绝前导零/多余别名等歧义形式
    if momentum_tag(momentum) != text:
        raise ValueError(
            "动量标签不是 canonical 形式；请使用 momentum_tag 生成")
    return momentum


def z_direction_momenta(pz_list=(0, 2, 4)):
    """z 方向动量集合（其余分量为 0）。

    目的
    ----
    构造仅沿 z 方向（顺序 [pz,py,px]，py=px=0）的动量列表，供 test9 的
    z-方向 TMD 2pt/OPE 扫描使用。

    参数
    ----
    pz_list : iterable[int], optional
        z 方向格点动量整数集合，默认 (0,2,4)（对应 P000/P200/P400）。

    返回
    -------
    list[tuple[int, int, int]]
        ``[(pz, 0, 0) for pz in pz_list]``，保持输入顺序；输入可为 tuple/
        list/range/生成器一次消费。

    异常
    ----
    ``TypeError``：pz_list 不可迭代；元素不校验整数（原样放入 tuple）。

    Notes
    -----
    - 不校验 pz 是否整数/范围；后续传入 compute_*/validate 时才严格检查；
    - 不做去重；返回 tuple 列表（与 _validate_momenta 兼容）。
    """
    return [(pz, 0, 0) for pz in pz_list]


def _lattice_cache_contract():
    """返回当前格点/蒸馏维度的公共契约片段。

    目的
    ----
    把模块级常量 (NEV, NEV1, NT, NX) 打包为 contract 中的 lattice 字段，
    避免每个契约构造处重复；写入产物后若这些全局配置变化会使契约不符而
    重新计算。

    参数：无。
    返回：dict ``{'nev':int,'nev1':int,'nt':int,'nx':int}``（新 dict，数值
    为 Python int）。
    异常：无（NT/NX/NEV/NEV1 若被 monkeypatch 为非整型会抛 int 错误）。
    Notes：只含 4 个字段（模块契约惯例；不含 Ny/Nz，因为该系综/测试假设
    Nx=Ny=Nz 且仅定义 nev/nev1/nt/nx）；返回 dict 会被各 contract 以
    ``dict(lattice)`` 复制或引用。
    """
    return {
        "nev": int(NEV),
        "nev1": int(NEV1),
        "nt": int(NT),
        "nx": int(NX),
    }


def _strict_conf_path(run_dir, conf_id):
    """只构造路径，不创建目录。

    目的
    ----
    严格缓存路径构造助手：返回 ``<run_dir>/data/conf<int(conf_id)>``，与
    ``_steps.conf_data_dir`` 布局一致但**无文件系统副作用**（不 mkdir），
    适用于只读缓存探测/契约构造/测试隔离。

    参数
    ----
    run_dir : str or os.PathLike
        运行根目录。
    conf_id : int-like
        组态编号；源码直接 ``int(conf_id)``（注意 bool 会被 int 成 0/1，
        但上游 _cache_int 已拒绝 bool；若直接调用本函数传 bool 不报错）。

    返回
    ----
    str
        组态数据目录路径（未创建）。

    异常
    ----
    - ``TypeError``/``ValueError``：run_dir 不可 fspath 或 conf_id 不可 int。

    Notes
    -----
    - 与 ``_steps.conf_data_dir(run_dir, conf_id)`` 的区别：后者会
      ``os.makedirs(exist_ok=True)``；本函数无副作用；
    - 路径分隔由 os.path.join 处理，run_dir 可为相对/绝对。
    """
    return os.path.join(
        os.fspath(run_dir), "data", f"conf{int(conf_id)}")


def _strict_cache_spec(path, contract):
    """把路径 + 契约包装成统一 strict cache spec 字典。

    目的
    ----
    为读取/写入函数提供一致的 spec 结构：``{'contract','dtype','path',
    'shape'}``，其中 dtype 与 shape 从 contract 派生（所以 contract 必须含
    ``dtype``/``shape`` 字段），用于 ``_load_contract_h5``/``_strict_array``
    等接口。

    参数
    ----
    path : str or os.PathLike
        canonical HDF5 文件路径。
    contract : dict
        物理契约，必须含 ``'dtype'`` 与 ``'shape'`` 键。

    返回
    -------
    dict
        键：``contract``（原 dict 引用）、``dtype``（contract['dtype']）、
        ``path``（os.fspath 后的 str）、``shape``（tuple(contract['shape'])）。

    异常
    ----
    - ``KeyError``：contract 缺 dtype/shape；
    - ``TypeError``：path 不可 fspath、contract['shape'] 不可迭代。

    Notes
    -----
    - 返回的 shape 转 tuple 便于比较；dtype 保留 contract 中的字符串
      （如 'complex64'），Reader 用 np.dtype 解析；
    - 不检查 contract 其它字段；spec 与 contract 共享引用（勿原地修改）。
    """
    return {
        "contract": contract,
        "dtype": contract["dtype"],
        "path": os.fspath(path),
        "shape": tuple(contract["shape"]),
    }


def _vertex_cache_specs(conf_id, run_dir, momenta, precision):
    """构造某组态多动量 VdV/VVV 的 strict canonical 缓存 specs。

    目的
    ----
    为 ``_steps.compute_vertices_for_config(... strict_cache=...)`` 生成两类
    顶点产物的路径/形状/dtype/contract：VdV shape
    ``(NT, nmom, NEV, NEV)``、VVV shape ``(NT, nmom, NEV1, NEV1, NEV1)``；
    文件名编码 kind、模态数 nmom、精度与完整契约 SHA，避免不同动量/精度/
    算法版本串缓存。

    参数
    ----
    conf_id : int
        组态编号（_cache_int 严格非 bool 整数）。
    run_dir : str
        运行根目录。
    momenta : sequence[[pz,py,px]]
        动量列表；长度决定 nmom；每项转 list 写入契约（调用方应先经
        _validate_momenta 校验，函数内不复验元素整数性）。
    precision : {'complex64','complex128'}
        顶点 dtype（未经 _validate_precision 就地校验；非法值将导致
        dtype 字段错误/后续失败，调用方已校验）。

    返回
    -------
    dict[str, dict]
        ``{'VdV': spec, 'VVV': spec}``，每个 spec 来自 _strict_cache_spec：
        - path：``<cdir>/{kind}_tmd9-strict-v1_nm<nmom>_p<precision>_
          sha256-<digest>_conf<conf_id>.h5``；
        - shape/dtype/contract。

    异常
    ----
    - ``ValueError``：conf_id 非非布尔 int（_cache_int）；
    - ``TypeError``：momenta 项不可迭代/转 list 失败；contract 不可序列化。

    契约字段
    --------
    每类 artifact:
    ``{'algorithm_version': _VERTEX_ALGORITHM_VERSION ('pyqcd.pipeline.vertex-multi.v1'),
    'artifact': 'tmd9_vertex_vdv'|'tmd9_vertex_vvv', 'conf_id': int,
    'dtype': precision, 'lattice': {nev,nev1,nt,nx}, 'momenta': list[list],
    'precision': precision, 'schema': _CACHE_SCHEMA, 'shape': [...]}``。

    Notes
    -----
    - VdV/VVV 用同一个 ``momenta`` 列表（调用方传同一 momenta 给
      compute_vertices_for_config 的 mom_sink_vdv/mom_sink_vvv）；
    - 文件长度/形状依赖全局 NEV/NEV1/NT；修改这些常量会让旧缓存不匹配；
    - contract 中 momenta 为 list-of-list 以 JSON 序列化（numpy int 需先
      Python 化——调用方 validate 已转 int）。
    """
    conf_id = _cache_int(conf_id, "conf_id")
    cdir = _strict_conf_path(run_dir, conf_id)
    lattice = _lattice_cache_contract()
    momenta_json = [list(momentum) for momentum in momenta]
    specs = {}
    for kind in ("VdV", "VVV"):
        if kind == "VdV":
            artifact = "tmd9_vertex_vdv"
            shape = [
                lattice["nt"], len(momenta),
                lattice["nev"], lattice["nev"],
            ]
        else:
            artifact = "tmd9_vertex_vvv"
            shape = [
                lattice["nt"], len(momenta), lattice["nev1"],
                lattice["nev1"], lattice["nev1"],
            ]
        contract = {
            "algorithm_version": _VERTEX_ALGORITHM_VERSION,
            "artifact": artifact,
            "conf_id": conf_id,
            "dtype": precision,
            "lattice": dict(lattice),
            "momenta": [list(momentum) for momentum in momenta_json],
            "precision": precision,
            "schema": _CACHE_SCHEMA,
            "shape": shape,
        }
        digest = _contract_sha256(contract)
        filename = (
            f"{kind}_tmd9-strict-v1_nm{len(momenta)}_"
            f"p{precision}_sha256-{digest}_conf{conf_id}.h5")
        specs[kind] = _strict_cache_spec(
            os.path.join(cdir, filename), contract)
    return specs


def _multi_2pt_cache_specs(conf_id, run_dir, momenta, channels,
                            precision, v_kind, source_resolved=False,
                            polarization='nopol'):
    """构造某组态多动量 2pt（含源分辨极化）的 strict canonical 缓存 specs。

    目的
    ----
    为 ``_steps.compute_2pt_for_config_multi``（普通 2pt）或
    ``_steps.compute_2pt_polarizations_for_config_multi``（源分辨极化 2pt）
    生成按 ``(channel,momentum)`` 展开的 specs 集；每个 key
    ``corr_{channel}_{momentum_tag}`` 对应一个 canonical HDF5 契约，并将
    顶点契约的 SHA 写入其中（依赖关系记录：顶点变了 2pt 契约变）。

    参数
    ----
    conf_id : int
        组态编号（_cache_int）。
    run_dir : str
        运行根目录。
    momenta : sequence[[pz,py,px]]
        动量列表（已校验）。
    channels : sequence[str]
        通道列表（已校验，如 ('pp',)）；源分辨极化仅允许 ('pp',)（本函数
        不校验 channels 值，由调用方 _validate_channels 保证）。
    precision : str
        精度标签（未显式 _validate_precision，调用方已校验）。
    v_kind : {'VDV','VVV'}
        顶点类型（决定依赖顶点 artifact 与 shape key；未在此复验大小写，
        调用方 _validate_v_kind 已保证）。
    source_resolved : bool, optional
        默认 False：
        - False：artifact='tmd9_multi_2pt'，dtype='float64'，shape=(NT,)，
          precision 字段记录请求精度；不支持 pol35（抛 ValueError）；
        - True：artifact='tmd9_multi_2pt_polarized'，
          algorithm_version=_POLARIZED_2PT_ALGORITHM_VERSION，dtype=
          'complex128'，shape=(NT,NT)，附加 antiperiodic_boundary=True、
          dirac_interpolator='Cg5g4'、polarization 及其定义字符串、
          source_resolved=True、source_axis_order='source,dt'、
          time_axis_order='source,sink'。
    polarization : {'nopol','pol35'}, optional
        极化标签；默认 'nopol'；source_resolved=False 时必须为 'nopol'，
        否则 ValueError（pol35 必须保留 source/dt 轴）。

    返回
    -------
    dict[str, dict]
        ``{'corr_{channel}_{tag}': spec}``，按 channels 外层、momenta 内层
        顺序；spec 含 path（文件名
        ``{key}_tmd9-{'strict-v3' if source_resolved else 'strict-v1'}_nm<nmom>_
        nc<nchan>_p<precision>_v<v_kind>_<polarization_tag>sha256-<digest>_
        conf<id>.h5``：非源分辨时 polarization_tag='' → 形如
        ``_vVVV_sha256-...``；源分辨时 polarization_tag='_polnopol' →
        形如 ``_vVVV__polnopolsha256-...``），以及 shape/dtype/contract。

    异常
    ----
    - ``ValueError``：source_resolved 非 bool；polarization 非法；非源分辨
      且 polarization != 'nopol'；conf_id 非整数；
    - ``KeyError``/``TypeError``：channels/momenta 元素不可迭代、v_kind/
      precision 非法导致构造/哈希错误。

    关键契约字段（source_resolved=False）
    ------------------------------------
    algorithm_version=_MULTI_2PT_ALGORITHM_VERSION（'pyqcd.pipeline.multi-2pt.v1'），
    artifact='tmd9_multi_2pt'，channel、channels、conf_id、dtype='float64'、
    lattice、momentum（单个 list）、momenta（全部）、precision、schema、
    shape=[NT]、v_kind、vertex_algorithm_version/vertex_artifact/
    vertex_contract_sha256（对 VdV/VVV 契约算 SHA），保证 2pt 缓存与顶点
    缓存一致性绑定。

    Notes
    -----
    - vertex_kind 映射：v_kind=='VDV' → 'VdV'，其他（含 'VVV'）→ 'VVV'；
    - 底层依赖调用 _vertex_cache_specs(conf_id, run_dir, momenta, precision)
      然后取对应 kind 的 contract 计算 vertex_digest；
    - 每个 channel×momentum 一个 spec（不是单一聚合文件）；
    - 文件名中的 digest 使用本 spec 的 contract（含 vertex digest），
      所以改顶点算法/动量也会改变 2pt 缓存路径；
    - 源分辨文件版本标记 strict-v3（相对 strict-v1 旧版），并带 _pol 前缀。
    """
    if not isinstance(source_resolved, (bool, np.bool_)):
        raise ValueError("source_resolved 必须是布尔值")
    source_resolved = bool(source_resolved)
    polarization = _validate_2pt_polarization(polarization)
    # 非源分辨（源平均）的 legacy 2pt 没有极化轴，只允许 nopol
    if not source_resolved and polarization != 'nopol':
        raise ValueError(
            "source_resolved=False 只支持 nopol；pol35 必须保留 source/dt 轴")
    conf_id = _cache_int(conf_id, "conf_id")
    cdir = _strict_conf_path(run_dir, conf_id)
    lattice = _lattice_cache_contract()
    momenta_json = [list(momentum) for momentum in momenta]
    channels_json = list(channels)
    vertex_kind = "VdV" if v_kind == "VDV" else "VVV"
    # 2pt 契约记录其依赖的顶点契约摘要（顶点变化会传导到 2pt 缓存键）
    vertex_contract = _vertex_cache_specs(
        conf_id, run_dir, momenta, precision)[vertex_kind]["contract"]
    vertex_digest = _contract_sha256(vertex_contract)
    specs = {}
    for channel in channels:
        for momentum in momenta:
            tag = momentum_tag(momentum)
            key = f"corr_{channel}_{tag}"
            contract = {
                "algorithm_version": _MULTI_2PT_ALGORITHM_VERSION,
                "artifact": "tmd9_multi_2pt",
                "channel": channel,
                "channels": list(channels_json),
                "conf_id": conf_id,
                "dtype": "float64",
                "lattice": dict(lattice),
                "momentum": list(momentum),
                "momenta": [
                    list(requested) for requested in momenta_json
                ],
                "precision": precision,
                "schema": _CACHE_SCHEMA,
                "shape": [lattice["nt"]],
                "v_kind": v_kind,
                "vertex_algorithm_version":
                    vertex_contract["algorithm_version"],
                "vertex_artifact": vertex_contract["artifact"],
                "vertex_contract_sha256": vertex_digest,
            }
            if source_resolved:
                # 源分辨极化 2pt：复数、保留 source/dt 轴、含反周期边界与
                # Cg5g4 插值器说明及极化投影定义
                contract.update({
                    "algorithm_version":
                        _POLARIZED_2PT_ALGORITHM_VERSION,
                    "artifact": "tmd9_multi_2pt_polarized",
                    "antiperiodic_boundary": True,
                    "dirac_interpolator": "Cg5g4",
                    "dtype": "complex128",
                    "polarization": polarization,
                    "polarization_definition": {
                        "nopol":
                            "0.5*(gamma_0+gamma_4)",
                        "pol35":
                            "0.5*(gamma_0+gamma_4)@"
                            "(1j*gamma_3@gamma_5)",
                    }[polarization],
                    "source_resolved": True,
                    "source_axis_order": "source,dt",
                    "shape": [lattice["nt"], lattice["nt"]],
                    "time_axis_order": "source,sink",
                })
            digest = _contract_sha256(contract)
            cache_version = "strict-v3" if source_resolved else "strict-v1"
            polarization_tag = (
                f"_pol{polarization}" if source_resolved else "")
            filename = (
                f"{key}_tmd9-{cache_version}_nm{len(momenta)}_"
                f"nc{len(channels)}_p{precision}_v{v_kind}_"
                f"{polarization_tag}"
                f"sha256-{digest}_conf{conf_id}.h5")
            specs[key] = _strict_cache_spec(
                os.path.join(cdir, filename), contract)
    return specs

# ═══════════════════════════════════════════════════════════════════
# 1. 蒸馏顶点 + 2pt（多动量）
# ═══════════════════════════════════════════════════════════════════

def compute_vertices_multi(conf_id, run_dir, logger, momenta,
                           precision=PRECISION, recompute=False):
    """多动量 VdV/VVV 顶点（test9 strict canonical cache）。

    目的
    ----
    以 ``momenta`` 为源/汇动量列表，在严格 canonical 缓存契约下计算（或
    读取）某组态的 VdV/VVV 顶点；内部委托
    ``pyqcd.pipeline._steps.compute_vertices_for_config``（传入
    strict_cache=_vertex_cache_specs），保证与 test9/TMD 物理链其他 2pt/OPE
    产物的契约/精度/命名体系一致。

    参数
    ----
    conf_id : int or str
        组态编号（内部传给 _vertex_cache_specs，严格转 int 校验）。
    run_dir : str
        运行根目录（缓存目录 ``<run_dir>/data/conf<cid>/``）。
    logger : callable/logging.Logger/None
        日志目标。
    momenta : sequence[[pz,py,px]]
        动量列表（非空、无重复、每项恰三非布尔整数；_validate_momenta 严格
        校验并保序规范化 Python tuple）。
    precision : {'complex64','complex128'}, optional
        顶点计算/缓存精度，默认 PRECISION；先经 _validate_precision 校验。
    recompute : bool, optional
        为 True 时跳过 strict 缓存命中并强制重算；默认 False。

    返回
    -------
    dict[str, numpy.ndarray]
        ``{'VdV': array (NT,nmom,NEV,NEV), 'VVV': array
        (NT,nmom,NEV1,NEV1,NEV1)}``（由底层函数返回的 CPU numpy，dtype=
        precision）；命中缓存或新算均返回此结构。

    异常
    ----
    - ``ValueError``：precision/momenta 非法；
    - 底层 ``compute_vertices_for_config`` 的 strict 数组校验/读取/eigen
      文件/保存异常；
    - recompute 非 bool 不单独校验（truthy 即重算；若传字符串等会按真值）。

    关键步骤
    --------
    1. ``_validate_precision(precision)``；
    2. ``_validate_momenta(momenta)``；
    3. ``strict_cache = _vertex_cache_specs(conf_id, run_dir, momenta,
       precision)`` 得 VdV/VVV 两类路径/契约（含完整 contract SHA）；
    4. 调 ``compute_vertices_for_config(conf_id, run_dir, logger,
       precision, recompute, mom_sink_vdv=momenta, mom_sink_vvv=momenta,
       strict_cache=strict_cache)``——VdV 与 VVV 使用同一动量列表；
    5. 返回其结果。

    Notes
    -----
    - 与默认 ``_steps.compute_vertices_for_config`` 的区别：固定使用
      strict canonical 缓存（非旧式 ``VdV_mom_...`` 路径）；首次写入会写
      带 contract attrs 的哈希文件名，不再写旧式文件；
    - ``momenta`` 必须是同一套 VdV/VVV 动量（此处一个列表传给两者）；若需
      不同动量请直接调用底层并自备 strict specs；
    - 缓存命中/忽略逻辑完全由底层严格契约校验决定；
    - 结果数组为 CPU numpy（底层跨后端 .get()）。
    """
    precision = _validate_precision(precision)
    momenta = _validate_momenta(momenta)
    strict_cache = _vertex_cache_specs(
        conf_id, run_dir, momenta, precision)
    return compute_vertices_for_config(
        conf_id, run_dir, logger, precision, recompute,
        mom_sink_vdv=momenta, mom_sink_vvv=momenta,
        strict_cache=strict_cache)


def compute_2pt_multi(conf_id, run_dir, logger, vertices, momenta,
                      precision=PRECISION, channels=('pp',),
                      v_kind='VVV', recompute=False,
                      source_resolved=False, polarization='nopol'):
    """多动量核子 2pt（test9 strict canonical cache）。

    目的
    ----
    test9/TMD 物理链的统一 2pt 入口：校验参数并按 source_resolved 分派——
    源分辨（True）走 ``compute_2pt_polarizations_for_config_multi``（仅 pp、
    单极化、输出 complex128 (NT,NT)，含反周期边界）；源平均/非分辨（False）
    走 ``_steps.compute_2pt_for_config_multi``（float64，弃虚部），两者都使用
    ``_multi_2pt_cache_specs`` 生成的严格 canonical HDF5 缓存。

    参数
    ----
    conf_id : int or str
        组态编号。
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None
        日志目标。
    vertices : dict
        顶点 dict（需含底层所需 'VVV'（以及 v_kind='VDV' 时的 'VdV'）；
        动量顺序/数目须与 momenta 一致）。
    momenta : sequence[[pz,py,px]]
        动量列表（_validate_momenta 校验非空/无重复/三整数）。
    precision : {'complex64','complex128'}, optional
        精度标签（_validate_precision）。
    channels : sequence[str], optional
        通道子集（默认 ('pp',)；_validate_channels 支持 pp/pn/pion，无重复）；
        源分辨模式实际只允许 ('pp',)（由底层 polarized 函数二次校验）。
    v_kind : {'VVV','VDV'}, optional
        非源分辨模式使用的顶点类型（_validate_v_kind）；注意 source_resolved
        模式路径固定使用共享 VVV Cg5g4 收缩（底层函数只读 vertices['VVV']），
        传入 'VDV' 仍会生成对应 VDV 依赖的 strict_cache 契约（契约
        vertex_kind 反映 VDV），但底层 polarized 计算固定读取
        ``vertices['VVV']``，可能造成契约与实际数据不一致；因此源分辨模式
        应保持 ``v_kind='VVV'``；
    recompute : bool, optional
        强制重算（传给底层）。
    source_resolved : bool, optional
        默认 False；必须是 bool/np.bool_（否则 ValueError）。
    polarization : {'nopol','pol35'}, optional
        默认 'nopol'；source_resolved=True 时选择极化；False 时只允许
        'nopol'（_multi_2pt_cache_specs 校验，否则 ValueError）。

    返回
    -------
    dict[str, numpy.ndarray]
        - source_resolved=True：``result[polarization]``，即
          ``{'corr_{ch}_{tag}': complex128 (NT,NT)}``（源、dt 轴，保留相位）；
        - source_resolved=False：底层结果 ``{'corr_{ch}_{tag}': float64
          (NT,)}``（源平均实部）。

    异常
    ----
    - ``ValueError``：source_resolved 非 bool；precision/momenta/channels/
      v_kind/polarization 非法；source_resolved=False 且 polarization!='nopol'；
      channels 与源分辨限制冲突（底层 ValueError）；strict_cache 契约不符
      （_strict_array）；
    - 顶点/读取/收缩/保存异常。

    关键步骤
    --------
    1. 校验 source_resolved bool 并 bool 化；
    2. 依次校验 precision/momenta/channels/v_kind/polarization；
    3. ``strict_cache = _multi_2pt_cache_specs(conf_id, run_dir, momenta,
       channels, precision, v_kind, source_resolved=..., polarization=...)``；
    4. 若 source_resolved：调
       ``compute_2pt_polarizations_for_config_multi(..., polarizations=
       (polarization,), strict_cache_by_polarization={polarization:
       strict_cache}, recompute=recompute)`` 并返回 result[polarization]；
    5. 否则调 ``compute_2pt_for_config_multi(..., strict_cache=strict_cache,
       recompute=recompute, source_resolved=False)`` 返回结果。

    Notes
    -----
    - 源分辨模式每次只计算一个极化（单极化调用；批量极化用
      ``compute_2pt_polarizations_multi``）；
    - 源分辨模式下底层 polarized 函数只支持 channels=('pp',)、只用 VVV；
      若传 v_kind='VDV'，缓存 spec 记录的是 VDV 顶点依赖，而计算读取的
      是 VVV，契约/数据依赖可能不一致；source_resolved 时应保持
      v_kind='VVV'；
    - 非源分辨输出 float64 实部（源平均 (NT,)）；不保留复数相位；
    - recompute 为 truthy 即透传，未单独类型校验。
    """
    if not isinstance(source_resolved, (bool, np.bool_)):
        raise ValueError("source_resolved 必须是布尔值")
    source_resolved = bool(source_resolved)
    precision = _validate_precision(precision)
    momenta = _validate_momenta(momenta)
    channels = _validate_channels(channels)
    v_kind = _validate_v_kind(v_kind)
    polarization = _validate_2pt_polarization(polarization)
    strict_cache = _multi_2pt_cache_specs(
        conf_id, run_dir, momenta, channels, precision, v_kind,
        source_resolved=source_resolved, polarization=polarization)
    if source_resolved:
        # 源分辨极化分支：单极化、保留 source/dt 轴与相位
        result = compute_2pt_polarizations_for_config_multi(
            conf_id, run_dir, logger, vertices, momenta,
            precision=precision, channels=channels,
            polarizations=(polarization,),
            strict_cache_by_polarization={polarization: strict_cache},
            recompute=recompute,
        )
        return result[polarization]
    return compute_2pt_for_config_multi(
        conf_id, run_dir, logger, vertices, momenta,
        precision=precision, channels=channels, v_kind=v_kind,
        strict_cache=strict_cache, recompute=recompute,
        source_resolved=False)


def compute_2pt_polarizations_multi(
        conf_id, run_dir, logger, vertices, momenta,
        precision=PRECISION, channels=('pp',),
        polarizations=TWO_POINT_POLARIZATIONS, recompute=False):
    """Compute source-resolved ``nopol`` and ``pol35`` in one contraction pass.

    目的
    ----
    源分辨极化 2pt 的批量入口：一次参数校验，为请求的全部极化构建 strict
    canonical specs（每个极化独立文件），再调用
    ``compute_2pt_polarizations_for_config_multi`` 在单次收缩遍历中共享
    Dirac 矩阵并投影出各极化（效率：Cg5g4 收缩只做一次），返回按极化分组
    的结果。

    参数
    ----
    conf_id : int or str
        组态编号。
    run_dir : str
        运行根目录。
    logger : callable/logging.Logger/None
        日志目标。
    vertices : dict
        含 'VVV' 的顶点字典（`(NT,nmom,NEV1,NEV1,NEV1)`）。
    momenta : sequence[[pz,py,px]]
        动量列表（_validate_momenta 校验非空/无重复/三整数）。
    precision : {'complex64','complex128'}, optional
        精度标签（_validate_precision）。
    channels : sequence[str], optional
        通道列表（_validate_channels）；底层 polarized 仅支持 ('pp',)，
        其他会在其入口抛 ValueError。
    polarizations : sequence[str], optional
        极化子集，默认 TWO_POINT_POLARIZATIONS=('nopol','pol35')；须非空、
        无重复、每个合法（二重校验底层也会）。
    recompute : bool, optional
        为 True 强制重算（不读 strict 缓存）；默认 False。

    返回
    -------
    dict[str, dict[str, numpy.ndarray]]
        ``{polarization: {corr_key: complex128 (NT,NT)}}``；底层返回结构。

    异常
    ----
    - ``ValueError``：precision/momenta/channels/polarizations 非法；channels
      非 ('pp',)（底层抛）；strict_cache 契约不符；
    - 读取/计算/保存异常。

    关键步骤
    --------
    1. 校验 precision/momenta/channels；
    2. ``polarizations = tuple(polarizations)``（TypeError→ValueError），非空
       校验；逐个 ``_validate_2pt_polarization``；去重校验；
    3. 对每个 polarization 调 ``_multi_2pt_cache_specs(conf_id, run_dir,
       momenta, channels, precision, 'VVV', source_resolved=True,
       polarization=pol)`` 得到 specs dict；
    4. 调 ``compute_2pt_polarizations_for_config_multi(..., polarizations=
       polarizations, strict_cache_by_polarization=specs,
       recompute=recompute)`` 并返回结果。

    Notes
    -----
    - 固定使用 v_kind='VVV'（源分辨 Cg5g4 收缩基于 VVV）；
    - 缓存命中要求所有请求极化文件全部严格匹配，否则全部重算（底层逻辑）；
    - 返回值保留复数相位，轴顺序 [t_src, dt]，并包含反周期边界符号；
    - polarizations 若为 str，会被 tuple() 拆成单字符并逐个校验，因均非
      合法标签（'nopol' 拆成 5 个字符）最终抛 ValueError。
    """
    precision = _validate_precision(precision)
    momenta = _validate_momenta(momenta)
    channels = _validate_channels(channels)
    try:
        polarizations = tuple(polarizations)
    except TypeError as exc:
        raise ValueError("polarizations 必须是极化标签序列") from exc
    if not polarizations:
        raise ValueError("polarizations 不能为空")
    polarizations = tuple(
        _validate_2pt_polarization(value) for value in polarizations)
    if len(set(polarizations)) != len(polarizations):
        raise ValueError("polarizations 不得重复")
    specs = {
        polarization: _multi_2pt_cache_specs(
            conf_id, run_dir, momenta, channels, precision, 'VVV',
            source_resolved=True, polarization=polarization)
        for polarization in polarizations
    }
    return compute_2pt_polarizations_for_config_multi(
        conf_id, run_dir, logger, vertices, momenta,
        precision=precision, channels=channels,
        polarizations=polarizations,
        strict_cache_by_polarization=specs,
        recompute=recompute,
    )


# ═══════════════════════════════════════════════════════════════════
# 2. 梯度流 + 胶子 TMD 算符矩阵元
# ═══════════════════════════════════════════════════════════════════

def flow_gauge_for_config(conf_id, tau=3.0, eps=0.05, precision=PRECISION,
                          save_dir=None, logger=print, save_gauge=True,
                          input_source_identity=None):
    """读组态 → Wilson flow → flowed gauge（h5 缓存，可复现）。

    Args:
        conf_id: 组态号
        tau: 流时间（格点单位，τ=3a² → t=3）
        eps: RK3 步长（默认 0.05，Luescher ≤0.05 保证 O(ε³)，60 步）
        precision: complex64/complex128
        save_dir: 非 None 时保存 flowed gauge 到 h5（供并行/复用）
        save_gauge: True 时保存 flowed gauge 到 h5；False 时仅返回
            （避免 GPU→CPU 大拷贝 + swap，用于内存紧张环境）
    Returns:
        flowed gauge V (Nt,Nz,Ny,Nx,4,3,3)，torch 张量（torch 后端时）

    目的
    ----
    读取某组态规范场并执行 Wilson flow（RK3 梯度流）得到 flowed gauge，作为
    TMD/OPE 算符的流场输入；支持严格 canonical 缓存复用与落盘（save_dir），
    并以 Clover 能量密度均值 E(t=0)→E(t=tau) 诊断流作用量变化。

    参数
    ----
    conf_id : int or str
        组态编号（契约中经 _cache_int 转非 bool 整数；用于 get_gauge_path）。
    tau : float, optional
        流时间（格点单位 ``t/a²``；物理方案 τ=3a² 对应数值 tau=3.0）；
        非负有限，经 _validate_flow_controls。
    eps : float, optional
        RK3 积分步长（正有限）；默认 0.05（Luescher ≤0.05 保证 O(ε³) 误差，
        通常约 60 步；pipeline step_tmd 用 0.01 更细）。eps 越小越精确越慢。
    precision : {'complex64','complex128'}, optional
        计算/缓存精度，默认 PRECISION；torch 后端会同步 set_precision。
    save_dir : str or None, optional
        非 None 时启用流场缓存：在该目录探测/写入
        ``flowed_gauge_<tag>_conf<cid>.h5``（tag 含 tau/eps/precision/契约
        SHA）；目录不存在会 makedirs。None 时不读不写缓存。
    logger : callable/logging.Logger/None, optional
        ``_info`` 兼容日志目标（默认 print）。
    save_gauge : bool, optional
        仅在 save_dir 非 None 时有意义：True（默认）把新算流场写盘；False
        只算/返回不写（避免大数组 GPU→CPU 拷贝与磁盘占用，用于内存紧张或
        OPE 内部调用）。
    input_source_identity : dict or None, optional
        覆盖默认的 ``_gauge_source_identity(conf_id)``（如调用方已预先计算/
        传自定义身份）；None 时由本函数调用 _gauge_source_identity。

    返回
    -------
    ndarray or torch.Tensor
        flowed gauge V，形状 ``(NT, NX, NX, NX, 4, 3, 3)``（即
        (Nt,Nz,Ny,Nx,4,3,3) 在 Nz=Ny=Nx=NT 约定下），dtype 由 precision 决定；
        位于当前后端（torch 时可能 CUDA 张量；numpy/cupy 相应数组），即
        ``backend.asarray(V)`` 的结果。若从缓存命中，返回 ``backend.asarray(缓存numpy)``。

    异常
    ----
    - ``ValueError``/``TypeError``：tau/eps/precision/conf_id 校验失败
      （_flow_cache_contract 抛出）；
    - ``FileNotFoundError``/``OSError``：gauge 文件缺失/读取失败；
      save_dir 创建失败/写盘失败；
    - 后端/流积分/显存异常：read_gauge_lime、wilson_flow、flow_action_density
      或保存 contract h5 抛出；
    - 缓存命中失败不会抛（_load_first_matching_cache 忽略不匹配候选），
      仅日志 ignored 后回退计算；
    - ``RuntimeError``：_validate_contract_array 发现流场 shape/dtype/
      有限性不符新契约（极少见，通常是 bug/数值爆炸）。

    关键步骤与缓存语义
    ------------------
    1. 解析输入源身份：
       ``input_source = _gauge_source_identity(conf_id) if
       input_source_identity is None else input_source_identity``；
    2. 构造 flow 契约 ``contract = _flow_cache_contract(conf_id, tau, eps,
       precision, input_source=input_source)``；取出规范化后的
       tau/eps/precision（已过校验）；
    3. 若 ``save_dir is not None``：
       a. 创建 save_dir；``tag=_flow_cache_tag(contract)``；
       b. canonical 路径 h5p=``<save_dir>/flowed_gauge_<tag>_conf<cid>.h5``；
          legacy_base=``<save_dir>/flowed_gauge_<cid>``；
       c. 候选顺序 ``(h5p, h5p[:-3]+'.npy', legacy_base+'.h5', legacy_base+'.npy')``；
          期望 shape=(NT,NX,NX,NX,4,3,3)、dtype 与 precision 匹配；
       d. ``_load_first_matching_cache`` 只可能命中带契约的 .h5；命中则日志
          loaded flowed gauge 并返回 ``backend.asarray(V)``；
    4. 未命中/无缓存：``gauge_cpu=read_gauge_lime(get_gauge_path(conf_id),
       NT, NX)``；
    5. 按 precision 映射 numpy dtype；若 torch 后端同步 set_precision；
       ``G=backend.asarray(gauge_cpu.astype(dtype))``；del gauge_cpu；
    6. 诊断：``E0=float(flow_action_density(G).mean())``；
    7. 计时执行 ``V = wilson_flow(G, tau=tau, eps=eps)``；
    8. ``_validate_contract_array(V, "flowed gauge", (NT,NX,NX,NX,4,3,3),
       dtype)`` 强校验 shape/dtype/有限性；
    9. 计算 ``E1=float(flow_action_density(V).mean())``；计 dt=perf_counter
       差；del G；
    10. 日志 ``conf=<id>: wilson_flow tau=... (<dt>s), Clover E diagnostic:
        E(t=0)=E0; E(t=tau)=E1``；
    11. 若 h5p 非 None 且 save_gauge True：
        ``_save_contract_h5(V, h5p, contract)``（原子写 data+契约投影）并日志
        文件大小 MB；
    12. 返回 V。

    Notes
    -----
    - 返回的 V 在 torch 后端可能是 CUDA 张量，未自动转 CPU；需要 CPU 时
      调用方用 asnumpy/.get()。save_contract_h5 内部会转 numpy 写盘；
    - 缓存契约包含 input_source（若 gauge 存在）：gauge 内容/大小/mtime 变
      化都会改变契约目录/路径 tag，旧流场不会被错误复用；若 gauge 不存在
      则 input_source=None，契约不含源绑定（此时若 save_dir 中已存在
      无源绑定的匹配缓存可能被读取；未命中时随后的 read_gauge_lime 会因
      gauge 缺失报错）——调用方应保证 gauge 可读；
    - 流场缓存文件名 tag 仅含 v1+tau/eps/precision+契约 SHA；保存 contract
      未保存高精度 tau repr 但 contract 内含原 float，读取端需完全同参；
    - save_gauge=False 时即使 save_dir 非 None 也会**读**缓存（命中直接
      返回）但新算不写盘；OPE 路径利用该行为：先尝试读 canonical
      flowed gauge 避免重复流积分（其 flow 契约与单算 flow 时相同，若此前
      落盘过可直接命中）；
    - 日志 E0/E1 是 Clover 作用量密度在全部格点的均值，无量纲；不返回；
    - Euler/RK3 细节在 pyqcd.renorm.wilson_flow；本函数不检查 eps 稳定性
      （过大 eps 可能数值发散，有限性校验能捕获 NaN/Inf）。
    """
    # 输入源身份（gauge sha256/size/mtime）默认由当前组态文件计算；写入
    # flow 契约以把缓存与具体规范场内容绑定。
    input_source = (
        _gauge_source_identity(conf_id)
        if input_source_identity is None else input_source_identity)
    contract = _flow_cache_contract(
        conf_id, tau, eps, precision, input_source=input_source)
    backend = get_backend()
    tau = contract["tau"]
    eps = contract["eps"]
    precision = contract["precision"]
    h5p = None
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        # canonical 流场文件名由参数 tag + 完整契约 SHA 组成；legacy 文件名
        # 仅作只读探测（缺契约元数据会被 _load_first_matching_cache 忽略）
        tag = _flow_cache_tag(contract)
        h5p = os.path.join(
            save_dir, f"flowed_gauge_{tag}_conf{contract['conf_id']}.h5")
        legacy_base = os.path.join(
            save_dir, f"flowed_gauge_{contract['conf_id']}")
        dtype = {
            'complex64': np.complex64,
            'complex128': np.complex128,
        }[precision]
        V, cache_path = _load_first_matching_cache(
            (h5p, h5p[:-3] + '.npy',
             legacy_base + '.h5', legacy_base + '.npy'),
            contract, logger,
            expected_shape=(int(NT), int(NX), int(NX), int(NX), 4, 3, 3),
            expected_dtype=dtype)
        if V is not None:
            _info(logger, f"  conf={conf_id}: loaded flowed gauge "
                          f"{V.shape} {V.dtype} from cache {cache_path}")
            return backend.asarray(V)
    # 未命中缓存：读规范组态，按 precision 转后端数组后进行 Wilson flow
    gauge_cpu = read_gauge_lime(get_gauge_path(conf_id), NT, NX)
    dtype = {
        'complex64': np.complex64,
        'complex128': np.complex128,
    }[precision]
    if get_backend_name() == 'torch':
        set_precision(precision)
    G = backend.asarray(gauge_cpu.astype(dtype))
    del gauge_cpu
    # 流前 Clover 作用量密度诊断
    E0 = float(flow_action_density(G).mean())
    t0 = time.perf_counter()
    V = wilson_flow(G, tau=tau, eps=eps)
    # 强校验流场形状/dtype/有限性（NaN/Inf 会在此被拒）
    _validate_contract_array(
        V, "flowed gauge",
        (int(NT), int(NX), int(NX), int(NX), 4, 3, 3), dtype)
    # 流后作用量密度与耗时（E1 应小于 E0，流使场平滑）
    E1 = float(flow_action_density(V).mean())
    dt = time.perf_counter() - t0
    del G
    _info(logger, f"  conf={conf_id}: wilson_flow tau={tau} ({dt:.0f}s), "
                  f"Clover E diagnostic: E(t=0)={E0:.4f}; "
                  f"E(t={tau})={E1:.4f}")
    if h5p is not None and save_gauge:
        # 原子写 canonical HDF5（data + 契约 attrs），供后续复用
        _save_contract_h5(V, h5p, contract)
        _info(logger, f"  conf={conf_id}: saved flowed gauge -> {h5p} "
                      f"({os.path.getsize(h5p)/2**20:.0f} MB)")
    return V


def _resolve_staple_length(z_list, staple_length):
    """为一批 z 固定唯一 staple 臂长并校验格点整数语义。"""
    if not z_list:
        raise ValueError('z_list 不能为空')
    if staple_length is None:
        staple_length = max(abs(z) for z in z_list)
    if (isinstance(staple_length, (bool, np.bool_))
            or not isinstance(staple_length, (int, np.integer))
            or staple_length < 0):
        raise ValueError('staple_length 必须是非负非布尔格点整数')
    return int(staple_length)


def _validate_color_normalization(color_normalization):
    """校验 color 归一化约定只允许 ``'fundamental_trace'``/``'adjoint'``。

    目的
    ----
    防止 OPE/TMD 算符 color 归一化选项拼写错误或未实现值进入计算与契约；
    该标签会写入 contract 并影响算法分支。

    参数
    ----
    color_normalization : str
        归一化标签；仅接受精确小写 ``'fundamental_trace'``（默认基本表示
        求迹）与 ``'adjoint'``（伴随表示归一）。

    返回
    ----
    str
        原样返回的标签（校验通过后）。

    异常
    ----
    ``ValueError``：不在允许集合（含 None/非 str/大小写不符），消息说明
    合法值。

    Notes
    -----
    - 使用 ``in`` 判断，若传入 numpy 字符串数组/列表可能触发歧义/返回 False
      并抛 ValueError；调用方应传 str；
    - 不剥离空白/不自动小写。
    """
    if color_normalization not in ('fundamental_trace', 'adjoint'):
        raise ValueError(
            "color_normalization 必须是 'fundamental_trace' 或 'adjoint'")
    return color_normalization


def _tmd_ope_contract(conf_id, tau, eps, precision, z_dir, b_dir,
                      z_list, b_list, staple_length, color_normalization,
                      flow_contract_sha256=None, full_channels=False):
    """构造逐时间片 TMD OPE（基础或 full-channel）的 canonical 契约。

    目的
    ----
    统一规范化并记录一次 ``compute_tmd_ope_time`` 请求的全部物理/数值参数
    与输出 shape/dtype，形成决定缓存文件名 SHA 与严格读取验证的 contract；
    支持基础 3 维输出与 full-channel 6 维输出。

    参数
    ----
    conf_id : int
        组态编号（_cache_int）。
    tau : float
        流时间（非负有限，经 _validate_tmd_request）。
    eps : float
        RK3 步长（正有限）。
    precision : {'complex64','complex128'}
        计算精度（经校验）。
    z_dir, b_dir : int
        空间方向（0=x,1=y,2=z），必须不同（_validate_tmd_directions 经
        _validate_tmd_request 校验）。
    z_list, b_list : sequence[int]
        非空格点整数列表（保序）；_validate_tmd_request 经 _cache_int_list
        只校验整数性、不限制符号，因此基础 1D 请求允许 z_list/b_list 含
        负值；2D 版本额外限制 z_list 非负。
    staple_length : int
        Wilson staple 臂长（非 bool 整数；本函数 _cache_int 校验；调用方
        _resolve_staple_length 已确保非负整数）。
    color_normalization : str
        'fundamental_trace'/'adjoint'。
    flow_contract_sha256 : str or None, optional
        若提供（通常由 gauge source 构造 flow 契约的 SHA）写入契约
        ``flow_contract_sha256`` 字段，绑定流场参数/源身份；None 不写。
    full_channels : bool, optional
        默认 False；必须为 bool/np.bool_（否则 ValueError）。

    返回
    -------
    dict
        契约字段：
        - 公共：algorithm_version（full→_FULL_OPE_ALGORITHM_VERSION
          'pyqcd.pipeline.tmd-ope-time-full-channel.v2'；基础→
          _OPE_ALGORITHM_VERSION 'pyqcd.pipeline.tmd-ope-time.v1'）、
          artifact（'tmd_ope_time_full_channel' / 'tmd_ope_time'）、b_dir、
          b_list、color_normalization、conf_id、dtype（full→precision；
          基础→'float64'）、eps、lattice(nt,nx)、precision、schema、shape、
          staple_length、tau、z_dir、z_list；
        - full 额外：shape=[2,4,6,len(z),len(b),NT]，channel_labels=list
          (GRADIENT_FLOW_CHANNELS)、orientation_labels=list(
          GRADIENT_FLOW_ORIENTATIONS)、component_labels=list(
          GRADIENT_FLOW_COMPONENTS)；
        - 可选 flow_contract_sha256。
        基础 shape=[len(z),len(b),NT]。

    异常
    ----
    - ``ValueError``：tau/eps/precision/z_dir/b_dir/z_list/b_list 校验失败
      （_validate_tmd_request）；full_channels 非 bool；color_normalization
      非法；conf_id/staple_length 非整数（_cache_int）；
    - ``TypeError``：长列表元素不可转 int。

    Notes
    -----
    - z_dir/b_dir 保存在契约中；基础插件目前把输出 (nz,nb,NT) 顺序按传入
      z_list/b_list 排列，但方向值仅影响算符计算；
    - full-channel 契约额外记录三组标签列表，绑定算符 schema 的轴语义，
      标签定义改变（库常量变化）会使旧缓存无法匹配；
    - shape 由列表长度与全局 NT 决定；注意 z_list/b_list 的具体元素影响
      长度与缓存 SHA，但若仅中间元素变化长度不变，SHA 仍会变化（z_list/
      b_list 完整存入契约）；
    - tau/eps 等由 validation 返回 float；z_dir/b_dir/z_list/b_list 为
      int/list[int] 可直接 JSON 化；
    - flow_contract_sha256 只存字符串；本函数不验证其 hex 格式。
    """
    tau, eps, precision, z_dir, b_dir, z_list, b_list = (
        _validate_tmd_request(
            tau, eps, precision, z_dir, b_dir, z_list, b_list))
    if not isinstance(full_channels, (bool, np.bool_)):
        raise ValueError("full_channels 必须是布尔值")
    full_channels = bool(full_channels)
    artifact = (
        "tmd_ope_time_full_channel" if full_channels else "tmd_ope_time")
    algorithm_version = (
        _FULL_OPE_ALGORITHM_VERSION if full_channels
        else _OPE_ALGORITHM_VERSION)
    # 基础 TMD 输出为实数 float64；full-channel 保留原始复数精度
    output_dtype = (
        precision if full_channels else "float64")
    output_shape = (
        [2, 4, 6, len(z_list), len(b_list), int(NT)]
        if full_channels else [len(z_list), len(b_list), int(NT)]
    )
    contract = {
        "algorithm_version": algorithm_version,
        "artifact": artifact,
        "b_dir": b_dir,
        "b_list": b_list,
        "color_normalization": _validate_color_normalization(
            color_normalization),
        "conf_id": _cache_int(conf_id, "conf_id"),
        "dtype": output_dtype,
        "eps": eps,
        "lattice": {"nt": int(NT), "nx": int(NX)},
        "precision": precision,
        "schema": _CACHE_SCHEMA,
        "shape": output_shape,
        "staple_length": _cache_int(staple_length, "staple_length"),
        "tau": tau,
        "z_dir": z_dir,
        "z_list": z_list,
    }
    if full_channels:
        # full-channel 轴语义标签写入契约，保证 schema/标签变动可检测
        contract["channel_labels"] = list(GRADIENT_FLOW_CHANNELS)
        contract["orientation_labels"] = list(GRADIENT_FLOW_ORIENTATIONS)
        contract["component_labels"] = list(GRADIENT_FLOW_COMPONENTS)
    if flow_contract_sha256 is not None:
        contract["flow_contract_sha256"] = flow_contract_sha256
    return contract


def _tmd_ope_tag(contract):
    """由 TMD OPE 契约生成可读文件名 tag（含版本/列表首尾/参数/完整 SHA）。

    目的
    ----
    把契约关键参数编码成人类可读前缀并附加完整 contract SHA，使 canonical
    缓存文件名既便于浏览（版本 v1/v2_full、z/b 列表长度与首尾、tau/eps/
    precision/方向/臂长/归一化）又严格唯一（SHA 覆盖中间元素等全部契约）。

    参数
    ----
    contract : dict
        由 ``_tmd_ope_contract`` 构造的契约；需含 artifact、z_list、
        b_list、tau、eps、precision、z_dir、b_dir、staple_length、
        color_normalization 等字段。

    返回
    ----
    str
        形如
        ``v1_z3_0to0_b3_0to2_tau3_eps0p05_pcomplex64_zd2_bd0_L0_Cfundamental_trace_sha256-<64hex>``
        （v2_full 时首段为 v2_full）；注意 b 标签前缀为 'b'。

    异常
    ----
    - ``KeyError``：contract 缺字段；
    - ``TypeError``/``ValueError``：字段类型不可迭代/序列化/哈希失败。

    Notes
    -----
    - 版本判定严格看 ``contract['artifact'] == 'tmd_ope_time_full_channel'``，
      其他值按 v1（即便非法 artifact 也生成 v1 tag）；
    - 列表用 ``_sequence_tag``（长度+首尾），中间元素/顺序仍由完整 contract
      SHA 覆盖；
    - 颜色归一化与 precision 经 _safe_tag_text 过滤，可能将 '_' 保留字母数字；
    - 完整文件名还会由调用方追加 ``_{tag}`` 与 ``conf<id>`` 等。
    """
    version = (
        "v2_full"
        if contract["artifact"] == "tmd_ope_time_full_channel"
        else "v1"
    )
    return (
        f"{version}_{_sequence_tag('z', contract['z_list'])}_"
        f"{_sequence_tag('b', contract['b_list'])}_"
        f"tau{_float_tag(contract['tau'])}_"
        f"eps{_float_tag(contract['eps'])}_"
        f"p{_safe_tag_text(contract['precision'])}_"
        f"zd{_int_tag(contract['z_dir'])}_"
        f"bd{_int_tag(contract['b_dir'])}_"
        f"L{_int_tag(contract['staple_length'])}_"
        f"C{_safe_tag_text(contract['color_normalization'])}_"
        f"sha256-{_contract_sha256(contract)}")


def _tmd_ope_cache_paths(cdir, contract):
    """返回规范路径及两代旧标签的只读探测候选。

    目的
    ----
    为某组态/契约生成 canonical TMD OPE 路径（当前写入目标），同时列出
    两代历史命名（legacy）的只读探测候选，保持旧产物可被识别（尽管因
    缺契约元数据通常会被上层忽略）并便于迁移/诊断。

    参数
    ----
    cdir : str
        组态数据目录（``_strict_conf_path`` 结果）。
    contract : dict
        TMD OPE 契约（含 conf_id/artifact/z_list/b_list/staple_length/
        color_normalization 等）。

    返回
    -------
    tuple[str, list[str]]
        ``(canonical_base, candidates)``：
        - canonical_base：``<cdir>/tmd_ope_{_tmd_ope_tag(contract)}_
          conf{conf_id}``（**不含扩展名**）；
        - 若 artifact == 'tmd_ope_time_full_channel'：candidates 仅
          ``[canonical_base + '.h5']``（full-channel 无 legacy 前缀）；
        - 否则：additional legacy bases：
          * ``tmd_ope_z<zlegacy>_b<blegacy>_L<staple>_C<color>_conf<id>``
            （z/b 为各元素十进制直接拼接的"无分隔"串）；
          * ``tmd_ope_z<zlegacy>_b<blegacy>_conf<id>``；
          candidates 为 [canonical_base, legacy1, legacy2] 各自 + '.h5' 与
          '.npy'（按 base 顺序，h5 在前 npy 在后）。

    异常
    ----
    - ``KeyError``：contract 缺字段；_tmd_ope_tag 序列化失败；
    - ``TypeError``：os.path.join 参数非法。

    Notes
    -----
    - legacy z/b 拼接直接 ``''.join(str(v) for v in list)``：负值会带 '-'，
      多位数会产生歧义（如 [1,23] 与 [12,3] 同串），仅作旧文件兼容探测；
    - 上层 ``_load_first_matching_cache`` 会跳过非 .h5 候选（legacy .npy），
      且 legacy .h5 缺 contract attrs 也会因契约校验失败被忽略——因此
      candidates 实际只有 canonical .h5 可能命中，legacy 项主要用于日志/
      向后诊断；
    - full-channel 分支直接早返回仅 canonical .h5，不探测 legacy（避免与
      基础输出 shape 语义混淆）。
    """
    conf_id = contract["conf_id"]
    canonical_base = os.path.join(
        cdir, f"tmd_ope_{_tmd_ope_tag(contract)}_conf{conf_id}")
    if contract["artifact"] == "tmd_ope_time_full_channel":
        return canonical_base, [canonical_base + '.h5']
    z_legacy = ''.join(str(value) for value in contract["z_list"])
    b_legacy = ''.join(str(value) for value in contract["b_list"])
    legacy_tags = (
        f"z{z_legacy}_b{b_legacy}_L{contract['staple_length']}_"
        f"C{contract['color_normalization']}",
        f"z{z_legacy}_b{b_legacy}",
    )
    bases = [canonical_base]
    bases.extend(os.path.join(
        cdir, f"tmd_ope_{tag}_conf{conf_id}") for tag in legacy_tags)
    candidates = []
    for base in bases:
        candidates.extend((base + '.h5', base + '.npy'))
    return canonical_base, candidates


def _tmd_ope_2d_contract(
        conf_id, tau, eps, precision, z_dir, b_x_dir, b_y_dir,
        z_list, b_x_list, b_y_list, transverse_order, staple_length,
        color_normalization, flow_contract_sha256=None):
    """构造两分量有限 b 的 full-channel TMD OPE 2D 契约。

    目的
    ----
    规范化并记录 ``compute_tmd_ope_time_2d`` 请求的全套参数（含 z_dir、
    两个横向方向 b_x_dir/b_y_dir 与 transverse_order），生成 7 维输出
    ``(2,4,6,nz,nbx,nby,NT)`` 的 canonical 契约，决定缓存路径 SHA 与验收
    规则。

    参数
    ----
    conf_id : int
        组态编号（_cache_int）。
    tau, eps : float
        流时间（非负有限）与 RK3 步长（正有限）。
    precision : {'complex64','complex128'}
        计算/输出精度。
    z_dir, b_x_dir, b_y_dir : int
        三个空间方向（0=x,1=y,2=z），**必须三者互异**（_validate_tmd_2d_
        request 校验）。
    z_list, b_x_list, b_y_list : sequence[int]
        非空、无重复格点坐标列表；**且 z_list 必须全非负**（2D validation
        限制；b 列表无显式非负限制）。
    transverse_order : (0,1) or (1,0)
        横向两方向在算符/坐标轴中的排列顺序（validation 严格检查二元组非
        bool int）。
    staple_length : int
        staple 臂长（非 bool int）。
    color_normalization : str
        fundamental_trace/adjoint。
    flow_contract_sha256 : str or None, optional
        流契约摘要，若给则写入 contract。

    返回
    -------
    dict
        契约含：algorithm_version=_FULL_2D_OPE_ALGORITHM_VERSION
        ('pyqcd.pipeline.tmd-ope-time-full-channel-2d.v3')、
        artifact='tmd_ope_time_full_channel_2d'、b_x_dir/b_x_list/
        b_y_dir/b_y_list、channel_labels/orientation_labels/component_labels
        （库常量列表）、color_normalization、conf_id、dtype=precision、
        eps、lattice(nt,nx)、precision、schema、shape=[2,4,6,
        len(z_list),len(b_x_list),len(b_y_list),NT]、staple_length、tau、
        transverse_order=list、z_dir、z_list，以及可选 flow_contract_sha256。

    异常
    ----
    - ``ValueError``/``TypeError``：来自 _validate_tmd_2d_request（tau/eps/
      precision/方向互异/transverse_order/列表非空去重/z 非负等）、
      _validate_color_normalization、_cache_int(conf_id/staple_length)。

    Notes
    -----
    - 2D 输出轴顺序为 (channel,orientation,component,z,bx,by,time)；
    - 方向三者互异是物理要求（z 与两个横向 b 张成三维空间）；
    - z_list 限制为非负（基础 1D 未限制）；b_x_list/b_y_list 经
      _cache_int_list 只校验整数、不限制符号（可为负）；三者均要求非空、
      无重复（shape 轴长度为正）。
    """
    request = _validate_tmd_2d_request(
        tau, eps, precision, z_dir, b_x_dir, b_y_dir,
        z_list, b_x_list, b_y_list, transverse_order)
    tau, eps, precision, z_dir, b_x_dir, b_y_dir, z_list, b_x_list, \
        b_y_list, transverse_order = request
    contract = {
        "algorithm_version": _FULL_2D_OPE_ALGORITHM_VERSION,
        "artifact": "tmd_ope_time_full_channel_2d",
        "b_x_dir": b_x_dir,
        "b_x_list": b_x_list,
        "b_y_dir": b_y_dir,
        "b_y_list": b_y_list,
        "channel_labels": list(GRADIENT_FLOW_CHANNELS),
        "color_normalization": _validate_color_normalization(
            color_normalization),
        "component_labels": list(GRADIENT_FLOW_COMPONENTS),
        "conf_id": _cache_int(conf_id, "conf_id"),
        "dtype": precision,
        "eps": eps,
        "lattice": {"nt": int(NT), "nx": int(NX)},
        "orientation_labels": list(GRADIENT_FLOW_ORIENTATIONS),
        "precision": precision,
        "schema": _CACHE_SCHEMA,
        "shape": [
            2, 4, 6, len(z_list), len(b_x_list), len(b_y_list), int(NT)],
        "staple_length": _cache_int(staple_length, "staple_length"),
        "tau": tau,
        "transverse_order": list(transverse_order),
        "z_dir": z_dir,
        "z_list": z_list,
    }
    if flow_contract_sha256 is not None:
        contract["flow_contract_sha256"] = flow_contract_sha256
    return contract


def _tmd_ope_2d_tag(contract):
    """由 2D full-channel OPE 契约生成文件名 tag（v3_full_2d + 可读参数 + SHA）。

    目的
    ----
    生成 canonical 2D 缓存文件名核心标签：包含版本 ``v3_full_2d``、z/bx/by
    列表长度与首尾、tau/eps/precision、三个方向、transverse_order 连接串、
    臂长、color 归一化以及完整契约 SHA，用于安全且可读的文件命名。

    参数
    ----
    contract : dict
        ``_tmd_ope_2d_contract`` 产出的契约（含 z_list/b_x_list/b_y_list/
        tau/eps/precision/z_dir/b_x_dir/b_y_dir/transverse_order/
        staple_length/color_normalization 等）。

    返回
    ----
    str
        形如
        ``v3_full_2d_z3_0to2_bx2_0to1_by2_0to1_tau3_eps0p05_pcomplex64_zd2_bxd0_byd1_order01_L2_Cfundamental_trace_sha256-<hex>``。

    异常
    ----
    ``KeyError``/类型错误：契约缺字段或不可序列化/哈希。

    Notes
    -----
    - order 用无分隔拼接（(0,1)→'01', (1,0)→'10'），因合法组合仅两种无
      歧义；
    - 与 1D tag 风格一致但前缀/字段名（bx/by/bxd/byd/order）不同。
    """
    order = "".join(str(value) for value in contract["transverse_order"])
    return (
        f"v3_full_2d_{_sequence_tag('z', contract['z_list'])}_"
        f"{_sequence_tag('bx', contract['b_x_list'])}_"
        f"{_sequence_tag('by', contract['b_y_list'])}_"
        f"tau{_float_tag(contract['tau'])}_"
        f"eps{_float_tag(contract['eps'])}_"
        f"p{_safe_tag_text(contract['precision'])}_"
        f"zd{_int_tag(contract['z_dir'])}_"
        f"bxd{_int_tag(contract['b_x_dir'])}_"
        f"byd{_int_tag(contract['b_y_dir'])}_order{order}_"
        f"L{_int_tag(contract['staple_length'])}_"
        f"C{_safe_tag_text(contract['color_normalization'])}_"
        f"sha256-{_contract_sha256(contract)}")


def _tmd_ope_2d_cache_paths(cdir, contract):
    """返回 2D full-channel OPE 的 canonical 基路径与唯一候选 [.h5]。

    目的
    ----
    生成 2D OPE 缓存路径：``<cdir>/tmd_ope_2d_<tag>_conf<conf_id>``（无
    扩展名）及候选列表 ``[base + '.h5']``；2D 是较新 schema，无 legacy 命名
    探测。

    参数
    ----
    cdir : str
        组态数据目录。
    contract : dict
        2D TMD OPE 契约（需含 conf_id 与 _tmd_ope_2d_tag 所需字段）。

    返回
    -------
    tuple[str, list[str]]
        ``(base, [base + '.h5'])``。

    异常
    ----
    ``KeyError``/类型/哈希错误（同 _tmd_ope_2d_tag）。

    Notes
    -----
    路径不含 .h5 扩展名的主 base 供调用方追加；这里候选已唯一锁定 .h5。
    """
    base = os.path.join(
        cdir,
        f"tmd_ope_2d_{_tmd_ope_2d_tag(contract)}_"
        f"conf{contract['conf_id']}")
    return base, [base + '.h5']


def compute_tmd_ope_time(conf_id, run_dir, logger, z_list, b_list,
                         tau=3.0, eps=0.05, precision=PRECISION,
                         z_dir=2, b_dir=0, recompute=False,
                         gauge_flow_dir=None, staple_length=None,
                         color_normalization='fundamental_trace',
                         full_channels=False):
    """单组态梯度流 TMD OPE 逐时间片矩阵元。

    默认输出 ``'tmd': (nz,nb,Nt)`` 实数。``full_channels=True`` 时输出
    ``'tmd_full': (2,4,6,nz,nb,Nt)`` 复数，保留 unpolarized/helicity 的
    ±z raw 与 even/odd、六个 component。两者使用独立 canonical cache contract。

    目的
    ----
    对某组态规范组态执行 Wilson flow 并在 flowed gauge 上逐时间片计算胶子
    TMD/OPE 算符矩阵元（基础实数或 full-channel 复数完整通道），结果以严格
    canonical HDF5 缓存（契约+路径 SHA）写盘/读取；是 test9 梯度流 TMD-PDF
    诊断链的 OPE 产物生成核心。

    参数
    ----
    conf_id : int or str
        组态编号。
    run_dir : str
        运行根目录（输出 ``<run_dir>/data/conf<cid>/tmd_ope_...h5``）。
    logger : callable/logging.Logger/None
        日志目标。
    z_list, b_list : sequence[int]
        非空格点整数采样列表（保序）；shape 的 z/b 轴长度与顺序按其决定。
    tau : float, optional
        流时间（格点单位 t/a²），默认 3.0（方案物理 τ=3a²）；非负有限。
    eps : float, optional
        Wilson flow RK3 步长，默认 0.05；正有限。
    precision : {'complex64','complex128'}, optional
        计算/输出精度；基础模式输出强制 float64（precision 仍入契约），
        full-channel 输出 dtype=precision。
    z_dir, b_dir : int, optional
        空间方向（0=x,1=y,2=z），默认 z_dir=2（z 向）、b_dir=0（x 向），
        必须互异。
    recompute : bool, optional
        True 跳过 strict 缓存读取并重算；默认 False。
    gauge_flow_dir : str or None, optional
        传给 ``flow_gauge_for_config(save_dir=gauge_flow_dir,
        save_gauge=False)``：非 None 时会在该目录**探测**已有 flowed gauge
        缓存（命中可复用、跳过流积分），但新算流场不落盘（save_gauge=False）。
    staple_length : int or None, optional
        Wilson staple 臂长；None 时由 ``_resolve_staple_length`` 取 z_list
        最大绝对值；必须非负非 bool 整数。
    color_normalization : {'fundamental_trace','adjoint'}, optional
        color 结构归一化，默认 fundamental_trace。
    full_channels : bool, optional
        默认 False：
        - False → 调 ``tmd_matrix_elements_time``，输出键 ``'tmd'``，
          shape ``(nz,nb,NT)``、dtype float64；
        - True → 调 ``full_channel_tmd_ope_time``，输出键 ``'tmd_full'``，
          shape ``(2,4,6,nz,nb,NT)``、dtype=precision（channel=unpolarized/
          helicity；orientation=±z raw 与 even/odd；component 六种）。

    返回
    -------
    dict[str, numpy.ndarray]
        命中缓存或新算后返回 ``{'tmd': array}``（基础）或
        ``{'tmd_full': array}``（full）；数组在 CPU numpy，已通过
        ``_validate_contract_array`` 校验 shape/dtype/有限性。

    异常
    ----
    - ``ValueError``：参数校验失败（tau/eps/precision/方向互异/列表非空/
      staple_length/color_normalization）；full_channels 非 bool；输出数组
      shape/dtype/有限性契约不符；
    - ``FileNotFoundError``/``OSError``：gauge 文件缺失/读取、缓存/结果
      写入失败；
    - 后端/流积分/OPE 计算异常（wilson_flow、full_channel_tmd_ope_time 等）；
    - 缓存不匹配不抛（会忽略并重算）。

    关键步骤
    --------
    1. 校验并规范化请求：_validate_tmd_request → tau/eps/precision/z_dir/
       b_dir/z_list/b_list；full_channels bool 校验；_resolve_staple_length
       统一 L；_validate_color_normalization；
    2. 计算输入源身份 input_source=_gauge_source_identity(conf_id)（无 gauge
       则 None）；若存在，构造 flow 契约
       ``_flow_cache_contract(conf_id,tau,eps,precision,
       input_source=input_source)`` 并算流契约 SHA 作为
       flow_contract_sha256；
    3. 构造 OPE 契约 contract=_tmd_ope_contract(... full_channels=...)，
       并从中取回规范化字段（conf_id/tau/.../full_channels 由 artifact 判定）；
    4. 路径与 shape：
       - cdir 通过 _steps.conf_data_dir（**会创建组态目录**）；
       - ``path, candidates = _tmd_ope_cache_paths(cdir, contract)``；
       - output_key='tmd_full' if full else 'tmd'；
       - expected_shape=(2,4,6,nz,nb,NT) 或 (nz,nb,NT)；
       - expected_dtype=np.dtype(precision) 或 np.float64；
    5. 若 not recompute：``_load_first_matching_cache(candidates, contract,
       logger, expected_shape=..., expected_dtype=...)``；命中日志 loaded
       cached TMD OPE 并返回 ``{output_key: tmd}``；
    6. 计算流场：
       ``V = flow_gauge_for_config(conf_id, tau, eps, precision,
       save_dir=gauge_flow_dir, logger=logger, save_gauge=False,
       input_source_identity=input_source)``；
    7. 若 torch 后端 set_precision；``Vg = backend.asarray(V)``；del V；
    8. 计时并计算 OPE：
       - full → full_channel_tmd_ope_time(Vg, z_list, b_list, z_dir=z_dir,
         b_dir=b_dir, L=staple_length, color_normalization=...)；
       - else → tmd_matrix_elements_time(同上)；
    9. ``_validate_contract_array(tmd, "TMD OPE", expected_shape,
       expected_dtype)``；记录耗时/输出 shape 日志；
    10. ``_save_contract_h5(tmd, path + '.h5', contract)`` 原子写 canonical；
        del Vg；返回 ``{output_key: tmd}``。

    Notes
    -----
    - 缓存路径 canonical 为 ``tmd_ope_<tag>..._conf<cid>.h5``；基础模式候选
      含旧命名 h5/npy（通常因缺契约被忽略）；full-channel 只 canonical；
    - gauge_flow_dir 仅用于读已有 flow 缓存（save_gauge=False），不会在该
      目录写新流场（尽管 flow 函数内部仍会创建目录/构造路径用于读探测）；
    - 本函数**不保存** flowed gauge 本体，仅用其计算 OPE；若需保存/复用
      flow 请单独调 flow_gauge_for_config(save_dir=..., save_gauge=True)；
    - V 转 Vg 后 del V 释放原引用，但若 V 是 backend.asarray 原始对象可能
      同一对象/仍占用直到函数返回（取决于引用）；不主动 free GPU memory；
    - 基础模式 tmd 输出实数 float64；full 复数 precision；两者 cache 契
      约/路径独立（artifact 不同）；
    - 缓存命中返回的是读取的 numpy 副本；新算的 tmd 若为 torch/cupy 张量：
      ``_validate_contract_array(tmd, ...)`` 的校验虽会转 numpy 验证，但源码
      **未将返回值赋回** tmd；随后 ``_save_contract_h5(tmd, ...)`` 与
      ``return {output_key: tmd}`` 仍使用原 tmd 对象（可能为后端张量）。
      需注意：返回的可能是 torch/cupy 张量而非 numpy，虽然保存成功；本
      docstring 按源码实际说明：返回原 tmd（校验通过但其 numpy 转换结果
      未替换原变量）；若 consumers 期望 numpy 请自行转。
    """
    tau, eps, precision, z_dir, b_dir, z_list, b_list = (
        _validate_tmd_request(
            tau, eps, precision, z_dir, b_dir, z_list, b_list))
    if not isinstance(full_channels, (bool, np.bool_)):
        raise ValueError('full_channels 必须是布尔值')
    full_channels = bool(full_channels)
    staple_length = _resolve_staple_length(z_list, staple_length)
    color_normalization = _validate_color_normalization(color_normalization)
    # 若 gauge 存在，计算 flow 契约摘要写入 OPE 契约（源绑定）
    input_source = _gauge_source_identity(conf_id)
    flow_contract_sha256 = None
    if input_source is not None:
        flow_contract = _flow_cache_contract(
            conf_id, tau, eps, precision, input_source=input_source)
        flow_contract_sha256 = _contract_sha256(flow_contract)
    # 构造 OPE canonical 契约（含 full_channels 输出 shape/dtype/labels）
    contract = _tmd_ope_contract(
        conf_id, tau, eps, precision, z_dir, b_dir,
        z_list, b_list, staple_length, color_normalization,
        flow_contract_sha256=flow_contract_sha256,
        full_channels=full_channels)
    conf_id = contract["conf_id"]
    tau = contract["tau"]
    eps = contract["eps"]
    precision = contract["precision"]
    z_dir = contract["z_dir"]
    b_dir = contract["b_dir"]
    z_list = contract["z_list"]
    b_list = contract["b_list"]
    staple_length = contract["staple_length"]
    color_normalization = contract["color_normalization"]
    full_channels = contract["artifact"] == "tmd_ope_time_full_channel"
    from ..pipeline._steps import conf_data_dir as _cdir
    cdir = _cdir(run_dir, conf_id)
    # canonical 路径 + 兼容候选（基础模式含 legacy 名；full 模式仅 canonical）
    path, candidates = _tmd_ope_cache_paths(cdir, contract)
    output_key = 'tmd_full' if full_channels else 'tmd'
    expected_shape = (
        (2, 4, 6, len(z_list), len(b_list), int(NT))
        if full_channels else (len(z_list), len(b_list), int(NT))
    )
    expected_dtype = (
        np.dtype(precision) if full_channels else np.dtype(np.float64))
    if not recompute:
        # 严格 cache 命中：契约/JSON/SHA/shape/dtype/有限性全部匹配才复用
        tmd, cache_path = _load_first_matching_cache(
            candidates, contract, logger,
            expected_shape=expected_shape,
            expected_dtype=expected_dtype)
        if tmd is not None:
            _info(logger, f"  conf={conf_id}: loaded cached TMD OPE "
                          f"{tmd.shape} from {cache_path}")
            return {output_key: tmd}

    # 未命中/强制重算：计算（或从 gauge_flow_dir 读缓存）flowed gauge，
    # 注意 save_gauge=False 表示不在此处落盘新 flow 文件
    V = flow_gauge_for_config(conf_id, tau, eps, precision,
                              save_dir=gauge_flow_dir, logger=logger,
                              save_gauge=False,
                              input_source_identity=input_source)
    backend = get_backend()
    if get_backend_name() == 'torch':
        set_precision(precision)
    Vg = backend.asarray(V)
    del V

    # 在 flowed gauge 上计算 OPE 矩阵元（full-channel 或基础实数通道）
    t0 = time.perf_counter()
    if full_channels:
        tmd = full_channel_tmd_ope_time(
            Vg, z_list, b_list, z_dir=z_dir, b_dir=b_dir,
            L=staple_length, color_normalization=color_normalization)
    else:
        tmd = tmd_matrix_elements_time(
            Vg, z_list, b_list, z_dir=z_dir, b_dir=b_dir,
            L=staple_length, color_normalization=color_normalization)
    # 校验输出契约（注意返回值未赋回 tmd，见 docstring Notes）
    _validate_contract_array(
        tmd, "TMD OPE", expected_shape, expected_dtype)
    dt = time.perf_counter() - t0
    _info(logger, f"  conf={conf_id}: TMD OPE z={len(z_list)} b={len(b_list)} "
                  f"({dt:.0f}s) -> {tmd.shape}")
    # 原子写 canonical HDF5（data + 契约 JSON/SHA attrs）
    _save_contract_h5(tmd, path + '.h5', contract)
    del Vg
    return {output_key: tmd}


def compute_tmd_ope_time_2d(
        conf_id, run_dir, logger, z_list, b_x_list, b_y_list,
        tau=3.0, eps=0.05, precision=PRECISION,
        z_dir=2, b_x_dir=0, b_y_dir=1, transverse_order=(0, 1),
        recompute=False, gauge_flow_dir=None, staple_length=None,
        color_normalization='fundamental_trace'):
    """Compute and persist a two-component finite-b full-channel TMD OPE.

    目的
    ----
    计算/读取两分量有限 b 的 full-channel 胶子 TMD OPE 矩阵元：输出 7 维
    ``(2,4,6,nz,nbx,nby,NT)`` 复数数组（通道/取向/分量/z/bx/by/时间），
    以 v3 2D canonical 契约 HDF5 缓存（含契约 JSON/SHA、路径 SHA）原子落盘；
    是 test9 2D finite-b 诊断链的核心 OPE 生成器。

    参数
    ----
    conf_id : int or str
        组态编号。
    run_dir : str
        运行根目录（输出 ``<run_dir>/data/conf<cid>/tmd_ope_2d_...h5``）。
    logger : callable/logging.Logger/None
        日志目标。
    z_list, b_x_list, b_y_list : sequence[int]
        非空、无重复的格点采样列表；**z_list 必须全非负**（b 列表不限符号）；
        shape 对应 nz,nbx,nby。
    tau : float, optional
        流时间 t/a²，默认 3.0；非负有限。
    eps : float, optional
        RK3 步长，默认 0.05；正有限。
    precision : {'complex64','complex128'}, optional
        计算/输出 dtype，默认 PRECISION。
    z_dir, b_x_dir, b_y_dir : int, optional
        三空间方向（0=x,1=y,2=z），默认 z_dir=2,b_x_dir=0,b_y_dir=1；
        必须三者互不相同（ValueError 否则）。
    transverse_order : tuple, optional
        横向顺序，默认 (0,1) 或 (1,0)；必须为含两个非 bool 整数的 tuple/
        list，且严格等于 (0,1)/(1,0)。
    recompute : bool, optional
        强制重算（忽略缓存）；默认 False。
    gauge_flow_dir : str or None, optional
        传给 flow_gauge_for_config 作为 save_dir（只读探测已有 flow 缓存，
        save_gauge=False 不写新 flow）。
    staple_length : int or None, optional
        staple 臂长；None 取 max|z|（_resolve_staple_length），须非负整数。
    color_normalization : {'fundamental_trace','adjoint'}, optional
        color 归一化，默认 fundamental_trace。

    返回
    -------
    dict[str, numpy.ndarray or backend array]
        ``{'tmd_full_2d': array}``，shape ``(2,4,6,nz,nbx,nby,NT)``、
        dtype=precision；缓存命中返回加载的 numpy；新算返回原
        full_channel_tmd_ope_time_2d 结果对象（注意 _validate_contract_array
        校验结果被丢弃未替换原变量，故新算可能为后端张量而非 numpy，需调用
        方自行转）。

    异常
    ----
    - ``ValueError``：参数校验失败（tau/eps/precision/方向互异/
      transverse_order/z 非负/列表非空去重/staple_length/color_norm）；
      输出 shape/dtype/有限性契约不符；
    - ``FileNotFoundError``/``OSError``：gauge 读取、缓存/结果写入失败；
    - 后端流积分/2D OPE 计算异常；
    - 缓存不匹配不抛（忽略并重算）。

    关键步骤
    --------
    1. ``_validate_tmd_2d_request(...)`` 校验并规范化全部请求参数，返回
       (tau,eps,precision,z_dir,b_x_dir,b_y_dir,z_list,b_x_list,b_y_list,
       transverse_order)；
    2. staple_length=_resolve_staple_length(z_list, staple_length)；
       color_normalization=_validate_color_normalization(...)；
    3. input_source=_gauge_source_identity(conf_id)；若非 None 构造 flow
       契约并算 flow_contract_sha256；
    4. contract=_tmd_ope_2d_contract(... flow_contract_sha256=...)；
       conf_id=contract['conf_id']；
    5. cdir=conf_data_dir(run_dir, conf_id)；path,candidates=
       _tmd_ope_2d_cache_paths(cdir, contract)（候选仅 canonical .h5）；
    6. expected_shape=(2,4,6,len(z_list),len(b_x_list),len(b_y_list),NT)，
       expected_dtype=np.dtype(precision)；
    7. if not recompute：_load_first_matching_cache；命中日志 loaded cached
       2D TMD OPE 并返回 {'tmd_full_2d': tmd}；
    8. V=flow_gauge_for_config(...)；torch 后端同步精度；Vg=backend.asarray(V)；
       del V；
    9. tmd=full_channel_tmd_ope_time_2d(Vg, z_list, b_x_list, b_y_list,
       z_dir=contract['z_dir'], b_x_dir=..., b_y_dir=...,
       L=staple_length, transverse_order=tuple(contract['transverse_order']),
       color_normalization=color_normalization)；
    10. _validate_contract_array(tmd, "2D TMD OPE", expected_shape,
        expected_dtype)（与 1D 一样丢弃返回）；_save_contract_h5(tmd,
        path + '.h5', contract)；del Vg；返回 {'tmd_full_2d': tmd}。

    Notes
    -----
    - 无 legacy 路径候选（2D 为 v3 新 schema）；path 文件名以
      ``tmd_ope_2d_v3_full_2d_...`` 开头；
    - 方向三者互异、z 非负、列表去重/非空等约束比 1D 更严格；
    - 与 compute_tmd_ope_time 一样：不会落盘 flowed gauge；每次新算都会执行
      流积分（若 gauge_flow_dir 无匹配 flow 缓存）；
    - 返回值可能为原后端张量（校验未替换）；若需要 numpy，使用
      pyqcd.tools.asnumpy 或 dt.to_numpy 等。
    """
    request = _validate_tmd_2d_request(
        tau, eps, precision, z_dir, b_x_dir, b_y_dir,
        z_list, b_x_list, b_y_list, transverse_order)
    tau, eps, precision, z_dir, b_x_dir, b_y_dir, z_list, b_x_list, \
        b_y_list, transverse_order = request
    staple_length = _resolve_staple_length(z_list, staple_length)
    color_normalization = _validate_color_normalization(color_normalization)
    # gauge 内容身份 → flow 契约摘要（与 1D 版本相同的源绑定方式）
    input_source = _gauge_source_identity(conf_id)
    flow_contract_sha256 = None
    if input_source is not None:
        flow_contract = _flow_cache_contract(
            conf_id, tau, eps, precision, input_source=input_source)
        flow_contract_sha256 = _contract_sha256(flow_contract)
    # 2D 契约：v3 版本、三方向、transverse_order、7 维 shape 与标签
    contract = _tmd_ope_2d_contract(
        conf_id, tau, eps, precision, z_dir, b_x_dir, b_y_dir,
        z_list, b_x_list, b_y_list, transverse_order, staple_length,
        color_normalization, flow_contract_sha256=flow_contract_sha256)
    conf_id = contract["conf_id"]
    from ..pipeline._steps import conf_data_dir as _cdir
    cdir = _cdir(run_dir, conf_id)
    path, candidates = _tmd_ope_2d_cache_paths(cdir, contract)
    expected_shape = (
        2, 4, 6, len(z_list), len(b_x_list), len(b_y_list), int(NT))
    expected_dtype = np.dtype(precision)
    if not recompute:
        # 2D canonical cache 仅有一个 candidate（.h5）
        tmd, cache_path = _load_first_matching_cache(
            candidates, contract, logger,
            expected_shape=expected_shape,
            expected_dtype=expected_dtype)
        if tmd is not None:
            _info(logger, f"  conf={conf_id}: loaded cached 2D TMD OPE "
                          f"{tmd.shape} from {cache_path}")
            return {'tmd_full_2d': tmd}

    # 未命中：取得 flowed gauge（不在此落盘，save_gauge=False）
    V = flow_gauge_for_config(
        conf_id, tau, eps, precision, save_dir=gauge_flow_dir,
        logger=logger, save_gauge=False,
        input_source_identity=input_source)
    backend = get_backend()
    if get_backend_name() == 'torch':
        set_precision(precision)
    Vg = backend.asarray(V)
    del V
    # 在 flowed gauge 上计算 2D full-channel OPE（7 轴输出）
    tmd = full_channel_tmd_ope_time_2d(
        Vg, z_list, b_x_list, b_y_list,
        z_dir=contract["z_dir"], b_x_dir=contract["b_x_dir"],
        b_y_dir=contract["b_y_dir"], L=staple_length,
        transverse_order=tuple(contract["transverse_order"]),
        color_normalization=color_normalization)
    # 校验（结果未回写）后原子写 canonical HDF5
    _validate_contract_array(tmd, "2D TMD OPE", expected_shape, expected_dtype)
    _save_contract_h5(tmd, path + '.h5', contract)
    del Vg
    return {'tmd_full_2d': tmd}


# ═══════════════════════════════════════════════════════════════════
# 3. 分析链（比值 → 裸矩阵元 → 重整化 → 匹配 → PDF）
# ═══════════════════════════════════════════════════════════════════

def _momenta_from_tags(momentum_tag_list):
    """解析 compact 或分隔式 canonical 动量标签列表。

    目的
    ----
    把调用方给出的 canonical 动量标签列表（如 ``['P000','P200','P10_-2_0']``）
    逐项解析并校验为动量 tuple 列表，供 ``load_multi_2pt`` 在
    ``momenta=None`` 时反推动量集合；同时返回规范化字符串标签与去重校验后
    的动量列表。

    参数
    ----
    momentum_tag_list : iterable[str]
        非空动量标签序列；不能是 str/bytes（会被当作单标签而非字符迭代）。

    返回
    -------
    tuple[list[str], list[tuple[int,int,int]]]
        ``(tags_str, momenta)``：
        - tags_str：各标签 ``str(tag)``（保持原顺序）；
        - momenta：``parse_momentum_tag`` 解析结果经 ``_validate_momenta``
          规范化（长度/整数/重复检查）后的列表。

    异常
    ----
    - ``ValueError``：输入为 str/bytes、不可迭代、为空、含非法/非 canonical
      标签（parse_momentum_tag 抛）、解析后动量重复（_validate_momenta 抛）；
    - ``TypeError``：极少数对象的 __str__ 不可用（正常字符串标签不出现）。

    Notes
    -----
    - 解析顺序与去重依据标签；两个不同 canonical 标签不可能对应同一动量
      （parse 含 round-trip 校验），但重复标签会被 _validate_momenta 以重复
      动量拒绝；
    - 返回的 tags_str 与 momenta 等长一一对应。
    """
    if isinstance(momentum_tag_list, (str, bytes)):
        raise ValueError("momentum_tag_list 必须为非空动量标签列表")
    try:
        tags = list(momentum_tag_list)
    except TypeError as exc:
        raise ValueError(
            "momentum_tag_list 必须为非空动量标签列表") from exc
    if not tags:
        raise ValueError("momentum_tag_list 不能为空")
    momenta = [parse_momentum_tag(tag) for tag in tags]
    return [str(tag) for tag in tags], _validate_momenta(momenta)


def load_multi_2pt(run_dir, conf_ids, momentum_tag_list, channels=('pp',),
                   logger=print, *, momenta=None, precision=PRECISION,
                   v_kind='VVV', source_resolved=False,
                   polarization='nopol'):
    """严格读取多动量 2pt canonical HDF5。

    既有 ``P000``/``P200``/``P400`` 调用保持可用；多位/负分量使用
    ``P10_-2_0`` canonical 格式，也可通过 ``momenta=`` 显式校验。

    目的
    ----
    按 ``_multi_2pt_cache_specs`` 生成的严格契约逐组态、逐
    ``(channel,momentum)`` 读取 2pt canonical HDF5，验证每个文件的契约
    JSON/SHA、shape、dtype、有限性；只有某组态**全部** key 校验通过才放入
    返回结果（任一失败该组态整体丢弃并日志 ignored），保证下游
    TMD/比值分析只消费契约完整的数据。

    参数
    ----
    run_dir : str
        运行根目录。
    conf_ids : sequence[int]
        组态编号序列（每个走自己的 specs 路径）。
    momentum_tag_list : sequence[str]
        动量 canonical 标签列表（顺序即动量顺序）；既可用
        ``momenta=None`` 时自动解析，也可在提供 ``momenta`` 时必须与其
        canonical 标签列表完全一致（顺序一致）。
    channels : sequence[str], optional
        通道列表（默认 ('pp',)；_validate_channels 校验非空/无重复/合法）。
    logger : callable/logging.Logger/None, optional
        日志目标（记录 ignored incompatible cache 与最终加载统计）。
    momenta : sequence[[pz,py,px]] or None, optional
        显式动量列表；提供时必须与 momentum_tag_list 精确对应（两个条件：
        长度+逐项 momentum_tag 输出==给定 tags；且 tags 非空）；用于避免
        从标签反推或强制校验标签语义。
    precision : {'complex64','complex128'}, optional
        精度契约（校验并用于生成 specs）。
    v_kind : {'VVV','VDV'}, optional
        顶点类型（缓存契约依赖的 vertex kind）。
    source_resolved : bool, optional
        默认 False；决定读取普通（float64 shape (NT,)）还是源分辨极化
        （complex128 shape (NT,NT)）缓存。
    polarization : {'nopol','pol35'}, optional
        默认 'nopol'；source_resolved=False 时只允许 nopol，否则 ValueError。

    返回
    -------
    dict[int, dict[str, numpy.ndarray]]
        ``{conf_id: {key: array}}``，key 形如
        ``corr_{channel}_{momentum_tag}``；仅包含所有 key 全部严格校验通过
        的组态。数组经 _load_contract_h5 读取为 numpy，shape (NT,) 或
        (NT,NT)（源分辨），dtype float64 或 complex128（依 source_resolved）。

    异常
    ----
    - ``ValueError``：source_resolved 非 bool；precision/channels/v_kind/
      polarization 非法；非源分辨且 polarization != 'nopol'；
      momentum_tag_list/momenta 结构错误或二者不一致（tags 空/顺序不符）；
    - 缓存文件问题不抛（_load_contract_h5 返回 reason；该组态被整体跳过）；
    - conf_ids 不可迭代等 TypeError；
    - 注意 spec 构造中 conf_id 非整数（_cache_int）在 _multi_2pt_cache_specs
      处抛 ValueError。

    算法步骤
    --------
    1. 校验 source_resolved 并 bool 化；校验 precision/channels/v_kind/
       polarization；非源分辨时拒绝 polarization!='nopol'；
    2. 若 momenta is None：tags,momenta = _momenta_from_tags(
       momentum_tag_list)（解析+去重校验）；
       否则：momenta=_validate_momenta(momenta)；校验 momentum_tag_list 非
       str/bytes 且可迭代；tags=[str(tag) for tag in momentum_tag_list]；
       expected_tags=[momentum_tag(m) for m in momenta]；要求 tags 非空且
       tags == expected_tags，否则 ValueError（"必须与完整有序 momenta
       精确一致"）；
    3. corr={}；for cid in conf_ids：
       a. specs=_multi_2pt_cache_specs(cid, run_dir, momenta, channels,
          precision, v_kind, source_resolved=..., polarization=...)；
       b. entry={}；对 specs.items() 每个 key/spec：
          - array,reason=_load_contract_h5(spec['path'], spec['contract'],
            expected_shape=spec['shape'], expected_dtype=spec['dtype'])；
          - 若 None：日志 ignored incompatible multi-2pt cache（含 path/
            reason）；entry={}；break（丢弃整组态）；
          - 否则 entry[key]=array；
       c. 若 len(entry)==len(specs)（空 specs 时也成立）：执行
          ``corr[_cache_int(cid, "conf_id")] = entry``；
    4. 日志 Loaded multi-momentum 2pt for N configs (K momenta)；返回 corr。

    Notes
    -----
    - 校验 scope 是“整个组态”：任一 key 失败即丢弃该组态全部已读数组（破坏
      性丢弃），不做部分返回；
    - 若 channels 为空（_validate_channels 拒绝空），specs 非空；conf_ids
      可为空 → 返回空 dict；
    - 缓存文件不存在/契约不符都返回 reason 并跳过，不抛异常，便于部分组态
      数据缺失时下游只处理完整组态；
    - 返回键为 int(conf_id)（_cache_int 校验）；传入字符串数字可转 int；
    - tags 返回值仅用于日志计数（len(tags)），不参与路径 key 构造（specs
      用自身 momentum_tag）。
    """
    if not isinstance(source_resolved, (bool, np.bool_)):
        raise ValueError("source_resolved 必须是布尔值")
    source_resolved = bool(source_resolved)
    precision = _validate_precision(precision)
    channels = _validate_channels(channels)
    v_kind = _validate_v_kind(v_kind)
    polarization = _validate_2pt_polarization(polarization)
    if not source_resolved and polarization != 'nopol':
        raise ValueError(
            "source_resolved=False 只支持 nopol；pol35 必须保留 source/dt 轴")
    if momenta is None:
        tags, momenta = _momenta_from_tags(momentum_tag_list)
    else:
        momenta = _validate_momenta(momenta)
        if isinstance(momentum_tag_list, (str, bytes)):
            raise ValueError(
                "momentum_tag_list 必须为非空动量标签列表")
        try:
            tags = [str(tag) for tag in momentum_tag_list]
        except TypeError as exc:
            raise ValueError(
                "momentum_tag_list 必须为非空动量标签列表") from exc
        expected_tags = [momentum_tag(momentum) for momentum in momenta]
        if not tags or tags != expected_tags:
            raise ValueError(
                "momentum_tag_list 必须与完整有序 momenta 精确一致")

    corr = {}
    for cid in conf_ids:
        # 每组态按 (channel,momentum) 展开 spec，逐个严格校验契约
        specs = _multi_2pt_cache_specs(
            cid, run_dir, momenta, channels, precision, v_kind,
            source_resolved=source_resolved,
            polarization=polarization)
        entry = {}
        for key, spec in specs.items():
            array, reason = _load_contract_h5(
                spec['path'], spec['contract'],
                expected_shape=spec['shape'],
                expected_dtype=spec['dtype'])
            if array is None:
                # 任一 key 失败 → 整组态丢弃（不返回部分数据）
                _info(logger, f"  ignored incompatible multi-2pt cache: "
                              f"{spec['path']} ({reason})")
                entry = {}
                break
            entry[key] = array
        if len(entry) == len(specs):
            corr[_cache_int(cid, "conf_id")] = entry
    _info(logger, f"  Loaded multi-momentum 2pt for {len(corr)} configs "
                  f"({len(tags)} momenta)")
    return corr


def load_multi_2pt_polarizations(
        run_dir, conf_ids, momentum_tag_list, channels=('pp',),
        logger=print, *, momenta=None, precision=PRECISION,
        v_kind='VVV', polarizations=TWO_POINT_POLARIZATIONS):
    """Strictly load a shared set of source-resolved polarizations.

    目的
    ----
    批量读取多个源分辨极化（nopol/pol35）的 2pt canonical 缓存，并取各
    极化的**共同组态交集**返回嵌套结构，便于后续物理链对同一批组态比较
    不同极化结果（避免不同极化组态集合不齐导致逐组态对齐错误）。

    参数
    ----
    run_dir : str
        运行根目录。
    conf_ids : sequence[int]
        组态编号序列。
    momentum_tag_list : sequence[str]
        动量 canonical 标签列表（传给 load_multi_2pt）。
    channels : sequence[str], optional
        通道列表（默认 ('pp',)；源分辨实际要求 ('pp',)，否则 load_multi_2pt
        底层最终抛 ValueError）。
    logger : callable/logging.Logger/None, optional
        日志目标。
    momenta : sequence[[pz,py,px]] or None, optional
        显式动量列表（传给 load_multi_2pt 精确校验）。
    precision : {'complex64','complex128'}, optional
        精度标签（契约生成用）。
    v_kind : {'VVV','VDV'}, optional
        顶点类型（默认 VVV；传 VDV 时契约/路径不同）。
    polarizations : sequence[str], optional
        极化子集，默认 ('nopol','pol35')；须非空、无重复、每个合法。

    返回
    -------
    dict[int, dict[str, dict[str, numpy.ndarray]]]
        ``{conf_id: {polarization: {corr_key: array}}}``；**仅保留所有请求
        极化都成功加载（契约全部通过）的组态**（交集），按 conf_id 升序
        排列。每个 array 为 complex128 (NT,NT) 源分辨矩阵。

    异常
    ----
    - ``ValueError``：polarizations 不可迭代/空/非法/重复；load_multi_2pt 的
      参数错误（precision/channels/v_kind/momenta/tags）；
    - 单个极化的缓存 miss/不符被 load_multi_2pt 跳过组态，不抛；但若
      load_multi_2pt 内部结构性错误（如 conf_id 非整数）仍可能抛；
    - 日志/迭代等常规异常。

    关键步骤
    --------
    1. 校验 polarizations：tuple()（TypeError→ValueError）；非空；逐项
       _validate_2pt_polarization；去重；
    2. nested={}、common=None；
    3. 对每个 polarization：
       a. loaded=load_multi_2pt(run_dir, conf_ids, momentum_tag_list,
          channels=..., logger=..., momenta=momenta, precision=precision,
          v_kind=v_kind, source_resolved=True, polarization=pol)；
       b. current=set(loaded)；common = current if first else common &
          current（组态交集）；
       c. 对 loaded 中每个 conf_id/entry：nested.setdefault(conf_id,{})[pol]
          = entry（保留该极化成功明细）；
    4. common=common or set()；result={cid: nested[cid] for cid in
       sorted(common)}（**只返回交集**）；
    5. 日志 Loaded polarized multi-2pt for N configs (P channels)；返回。

    Notes
    -----
    - 返回数据结构比单极化 load_multi_2pt 多一层 polarization；不存在的
      极化组态不会出现在结果；
    - 交集为空返回 {}（即使某极化单独有数据）；
    - 保存到 nested 的条目包含所有成功加载组态，但返回时按 common 过滤；
    - 迭代 polarizations 顺序决定 nested 内键插入顺序（返回 dict 键顺序）；
    - 注意：load_multi_2pt 返回空 dict（所有组态失败）会使 common 立刻变
      为空集，最终结果 {}；
    - 不支持通道/极化不匹配的自动过滤（参数校验/底层抛错）。
    """
    try:
        polarizations = tuple(polarizations)
    except TypeError as exc:
        raise ValueError("polarizations 必须是极化标签序列") from exc
    if not polarizations:
        raise ValueError("polarizations 不能为空")
    polarizations = tuple(
        _validate_2pt_polarization(value) for value in polarizations)
    if len(set(polarizations)) != len(polarizations):
        raise ValueError("polarizations 不得重复")

    nested = {}
    common = None
    for polarization in polarizations:
        # 每个极化独立严格读取；记录成功组态集合做交集
        loaded = load_multi_2pt(
            run_dir, conf_ids, momentum_tag_list, channels=channels,
            logger=logger, momenta=momenta, precision=precision,
            v_kind=v_kind, source_resolved=True,
            polarization=polarization)
        current = set(loaded)
        common = current if common is None else common & current
        for conf_id, entry in loaded.items():
            nested.setdefault(conf_id, {})[polarization] = entry

    # 只返回所有极化都严格加载成功的组态（交集），按 conf_id 排序
    common = common or set()
    result = {
        conf_id: nested[conf_id] for conf_id in sorted(common)
    }
    _info(logger, "  Loaded polarized multi-2pt for "
                  f"{len(result)} configs ({len(polarizations)} channels)")
    return result


def load_tmd_ope_all(run_dir, conf_ids, z_list, b_list, logger=print,
                     staple_length=None,
                     color_normalization='fundamental_trace',
                     tau=3.0, eps=0.05, precision=PRECISION,
                     z_dir=2, b_dir=0):
    """读取 TMD OPE：{conf_id: {'tmd': (nz, nb, Nt)}}。

    目的
    ----
    批量严格读取基础（非 full-channel）TMD OPE canonical 缓存：按请求参数
    重建每个组态的契约（含 gauge source 身份 → flow_contract_sha256，保证
    缓存绑定当前规范组态），经 ``_load_first_matching_cache`` 验证后返回
    ``{conf_id: {'tmd': float64 (nz,nb,Nt)}}``；缺失/契约不符的组态被跳过。

    参数
    ----
    run_dir : str
        运行根目录。
    conf_ids : sequence[int]
        组态编号序列。
    z_list, b_list : sequence[int]
        非空格点整数列表（_validate_tmd_request 校验）。
    logger : callable/logging.Logger/None, optional
        日志目标。
    staple_length : int or None, optional
        staple 臂长；None 取 max|z_list|。
    color_normalization : {'fundamental_trace','adjoint'}, optional
        color 归一化。
    tau : float, optional
        流时间（默认 3.0）。
    eps : float, optional
        RK3 步长（默认 0.05）。
    precision : {'complex64','complex128'}, optional
        精度（默认 PRECISION；基础输出仍 float64）。
    z_dir, b_dir : int, optional
        方向（默认 2、0，须互异）。

    返回
    -------
    dict[int, dict[str, numpy.ndarray]]
        ``{int(conf_id): {'tmd': array}}``，array shape
        ``(len(z_list), len(b_list), NT)``、dtype float64；只包含缓存契约
        完全匹配（且当前 gauge 源身份一致）的组态。

    异常
    ----
    - ``ValueError``：tau/eps/precision/方向/列表/staple/color_norm 校验失败；
      conf_id 非整数（_tmd_ope_contract）；
    - ``OSError``：_gauge_source_identity 计算（gauge 文件 stat/哈希读取）
      异常可能传播；单个缓存读取不符只日志不抛；
    - 无其他计算异常（本函数只读缓存）。

    关键步骤
    --------
    1. _validate_tmd_request 规范化请求；_resolve_staple_length；校验
       color_normalization；
    2. ope={}；对每个 cid：
       a. input_source=_gauge_source_identity(cid)（gauge 不存在 → None）；
       b. 若非 None：构造 flow 契约并算 flow_contract_sha256；
       c. contract=_tmd_ope_contract(cid, tau,eps,precision,z_dir,b_dir,
          z_list,b_list,staple_length,color_normalization,
          flow_contract_sha256=...);
       d. cdir=_strict_conf_path(run_dir, contract['conf_id'])（无副作用）；
       e. candidates=_tmd_ope_cache_paths(cdir, contract) 的候选列表；
       f. tmd,_=_load_first_matching_cache(candidates, contract, logger,
          expected_shape=(len(z_list),len(b_list),NT),
          expected_dtype=np.float64)；
       g. 命中则 ope[contract['conf_id']]={'tmd': tmd}；
    3. 日志 Loaded TMD OPE for N configs；返回 ope。

    Notes
    -----
    - **gauge 源依赖**：若 gauge 文件当前可读，flow_contract_sha256 被写入
      契约，因此只有基于相同 gauge（sha/size/mtime）计算的 OPE 才能命中；
      gauge 文件被替换/改动后旧 OPE 缓存会 miss（即使路径旧候选存在）；
    - 若 gauge 不存在，input_source=None，contract 不含该绑定（详见
      flow_contract 文档）；
    - 与 compute_tmd_ope_time 的契约构造完全对称，确保读取命中条件一致；
    - 日志对每个不匹配候选由 _load_first_matching_cache 输出 ignored；
    - 返回值为 numpy 数组（_load_contract_h5 加载）。
    """
    tau, eps, precision, z_dir, b_dir, z_list, b_list = (
        _validate_tmd_request(
            tau, eps, precision, z_dir, b_dir, z_list, b_list))
    staple_length = _resolve_staple_length(z_list, staple_length)
    color_normalization = _validate_color_normalization(color_normalization)
    ope = {}
    for cid in conf_ids:
        # 绑定当前规范组态内容身份（不可用则 None）到 flow 契约摘要
        input_source = _gauge_source_identity(cid)
        flow_contract_sha256 = None
        if input_source is not None:
            flow_contract = _flow_cache_contract(
                cid, tau, eps, precision, input_source=input_source)
            flow_contract_sha256 = _contract_sha256(flow_contract)
        contract = _tmd_ope_contract(
            cid, tau, eps, precision, z_dir, b_dir,
            z_list, b_list, staple_length, color_normalization,
            flow_contract_sha256=flow_contract_sha256)
        cdir = _strict_conf_path(run_dir, contract["conf_id"])
        _base, candidates = _tmd_ope_cache_paths(cdir, contract)
        tmd, _cache_path = _load_first_matching_cache(
            candidates, contract, logger,
            expected_shape=(len(z_list), len(b_list), int(NT)),
            expected_dtype=np.float64)
        if tmd is not None:
            ope[contract["conf_id"]] = {'tmd': tmd}
    _info(logger, f"  Loaded TMD OPE for {len(ope)} configs")
    return ope


def load_full_channel_tmd_ope_all(
        run_dir, conf_ids, z_list, b_list, logger=print,
        staple_length=None, color_normalization='fundamental_trace',
        tau=3.0, eps=0.05, precision=PRECISION,
        z_dir=2, b_dir=0):
    """Read six-axis full-channel TMD OPE caches keyed by configuration.

    目的
    ----
    批量严格读取 full-channel（六轴）TMD OPE canonical 缓存：
    ``(2,4,6,nz,nb,NT)`` 复数数组，键为 ``{cid: {'tmd_full': array}}``；
    契约与 ``compute_tmd_ope_time(..., full_channels=True)`` 对称（含
    channel/orientation/component 标签与 flow 源摘要绑定），缺失/不符组态
    跳过。

    参数
    ----
    run_dir : str；conf_ids : sequence[int]；z_list, b_list : sequence[int]；
    logger : callable/None；staple_length : int|None；color_normalization :
    str；tau, eps : float；precision : str；z_dir, b_dir : int。含义与校验同
    :func:`load_tmd_ope_all` / :func:`compute_tmd_ope_time`，区别是这里读取
    full-channel 契约（full_channels=True），expected_shape 为
    ``(2,4,6,len(z_list),len(b_list),NT)``、expected_dtype=precision。

    返回
    -------
    dict[int, dict[str, numpy.ndarray]]
        ``{conf_id: {'tmd_full': array}}``；只含契约完整匹配组态。

    异常
    ----
    参数校验 ValueError（含非法 z/b 列表、方向互异等）；_gauge_source_identity
    的 OS 异常；缓存不符不抛。

    关键步骤
    --------
    1. 校验请求参数同 load_tmd_ope_all；
    2. expected_shape=(2,4,6,len(z),len(b),NT)，expected_dtype=np.dtype(
       precision)；
    3. 对每个 cid 重建 flow 摘要 → full_channels=True 的 _tmd_ope_contract
       → _strict_conf_path → _tmd_ope_cache_paths → _load_first_matching_cache；
    4. 命中写 ope[conf_id]={'tmd_full': tmd}；
    5. 日志 Loaded full-channel TMD OPE for N configs；返回。

    Notes
    -----
    - 与基础版不同，full-channel 契约额外包含 labels 列表（来自
      pyqcd.operator 常量），标签变化会使旧缓存无法命中；
    - 数组轴语义：channel(2: unpolarized/helicity)、orientation(4: ±z raw/
      even/odd)、component(6)、z、b、time；
    - 基础版与 full 版输出键名不同（'tmd' vs 'tmd_full'），避免混用；本函数
      不会回退读基础版。
    """
    tau, eps, precision, z_dir, b_dir, z_list, b_list = (
        _validate_tmd_request(
            tau, eps, precision, z_dir, b_dir, z_list, b_list))
    staple_length = _resolve_staple_length(z_list, staple_length)
    color_normalization = _validate_color_normalization(color_normalization)
    expected_shape = (2, 4, 6, len(z_list), len(b_list), int(NT))
    expected_dtype = np.dtype(precision)
    ope = {}
    for cid in conf_ids:
        input_source = _gauge_source_identity(cid)
        flow_contract_sha256 = None
        if input_source is not None:
            flow_contract = _flow_cache_contract(
                cid, tau, eps, precision, input_source=input_source)
            flow_contract_sha256 = _contract_sha256(flow_contract)
        contract = _tmd_ope_contract(
            cid, tau, eps, precision, z_dir, b_dir,
            z_list, b_list, staple_length, color_normalization,
            flow_contract_sha256=flow_contract_sha256,
            full_channels=True)
        cdir = _strict_conf_path(run_dir, contract["conf_id"])
        _base, candidates = _tmd_ope_cache_paths(cdir, contract)
        tmd, _cache_path = _load_first_matching_cache(
            candidates, contract, logger,
            expected_shape=expected_shape,
            expected_dtype=expected_dtype)
        if tmd is not None:
            ope[contract["conf_id"]] = {'tmd_full': tmd}
    _info(logger, f"  Loaded full-channel TMD OPE for {len(ope)} configs")
    return ope


def load_full_channel_tmd_ope_2d_all(
        run_dir, conf_ids, z_list, b_x_list, b_y_list, logger=print,
        staple_length=None, color_normalization='fundamental_trace',
        tau=3.0, eps=0.05, precision=PRECISION,
        z_dir=2, b_x_dir=0, b_y_dir=1, transverse_order=(0, 1)):
    """Read two-component finite-b full-channel TMD OPE caches.

    目的
    ----
    批量严格读取 2D full-channel TMD OPE canonical 缓存：shape
    ``(2,4,6,nz,nbx,nby,NT)``、dtype=precision，返回
    ``{cid: {'tmd_full_2d': array}}``；契约与
    ``compute_tmd_ope_time_2d`` 完全对称（三方向互异、z 非负、列表去重、
    transverse_order、flow 源摘要）。

    参数
    ----
    run_dir, conf_ids, z_list, b_x_list, b_y_list, logger, staple_length,
    color_normalization, tau, eps, precision, z_dir, b_x_dir, b_y_dir,
    transverse_order —— 含义与校验均同 :func:`compute_tmd_ope_time_2d`
    （_validate_tmd_2d_request 严格校验 z_dir/b_x_dir/b_y_dir 三者互异、
    z_list 非负等）；默认值也相同（z_dir=2,b_x_dir=0,b_y_dir=1,
    transverse_order=(0,1)）。

    返回
    -------
    dict[int, dict[str, numpy.ndarray]]
        ``{conf_id: {'tmd_full_2d': array}}``；只含契约完整匹配组态。

    异常
    ----
    - ``ValueError``：参数校验失败（方向/z 负/transverse_order 非法/
      staple/color 等）；
    - ``OSError``：_gauge_source_identity 读取异常；
    - 缓存不符组态静默跳过（日志 ignored）。

    关键步骤
    --------
    1. _validate_tmd_2d_request 校验/规范化并解包；
    2. _resolve_staple_length、_validate_color_normalization；
    3. expected_shape=(2,4,6,len(z),len(bx),len(by),NT)，
       expected_dtype=np.dtype(precision)；
    4. 对每个 cid：重建 gauge 源身份→flow 契约 SHA→
       _tmd_ope_2d_contract→_strict_conf_path→_tmd_ope_2d_cache_paths（仅
       canonical .h5）→_load_first_matching_cache；命中写
       ope[conf_id]={'tmd_full_2d': tmd}；
    5. 日志 Loaded 2D full-channel TMD OPE for N configs；返回。

    Notes
    -----
    - 2D 缓存无 legacy 候选；契约含 v3 版本+三方向+transverse_order；
    - 返回键为 'tmd_full_2d'，与 1D 'tmd'/'tmd_full' 区分；
    - 与 compute 对称，缺失 gauge 时 flow_contract_sha256 不写入（可能复用
      无源绑定的缓存，调用方需知）。
    """
    request = _validate_tmd_2d_request(
        tau, eps, precision, z_dir, b_x_dir, b_y_dir,
        z_list, b_x_list, b_y_list, transverse_order)
    tau, eps, precision, z_dir, b_x_dir, b_y_dir, z_list, b_x_list, \
        b_y_list, transverse_order = request
    staple_length = _resolve_staple_length(z_list, staple_length)
    color_normalization = _validate_color_normalization(color_normalization)
    expected_shape = (
        2, 4, 6, len(z_list), len(b_x_list), len(b_y_list), int(NT))
    expected_dtype = np.dtype(precision)
    ope = {}
    for cid in conf_ids:
        input_source = _gauge_source_identity(cid)
        flow_contract_sha256 = None
        if input_source is not None:
            flow_contract = _flow_cache_contract(
                cid, tau, eps, precision, input_source=input_source)
            flow_contract_sha256 = _contract_sha256(flow_contract)
        contract = _tmd_ope_2d_contract(
            cid, tau, eps, precision, z_dir, b_x_dir, b_y_dir,
            z_list, b_x_list, b_y_list, transverse_order, staple_length,
            color_normalization, flow_contract_sha256=flow_contract_sha256)
        cdir = _strict_conf_path(run_dir, contract["conf_id"])
        _base, candidates = _tmd_ope_2d_cache_paths(cdir, contract)
        tmd, _cache_path = _load_first_matching_cache(
            candidates, contract, logger,
            expected_shape=expected_shape,
            expected_dtype=expected_dtype)
        if tmd is not None:
            ope[contract["conf_id"]] = {'tmd_full_2d': tmd}
    _info(logger, f"  Loaded 2D full-channel TMD OPE for {len(ope)} configs")
    return ope


def self_renormalize(c0):
    """梯度流自重整化：hR(z,b) = c0(z,b) / c0(z=0,b)。

    c0: (Nsample, nz, nb) 逐样本裸矩阵元。
    Returns: (hR, norm) 逐样本。

    这里的 ``z=0`` 比值是 shape-normalization 诊断，不是零动量混合方案
    分母；调用方必须把这一事实写入产物状态。复数通道保留复数 dtype，
    不得静默取实部。

    目的
    ----
    实现梯度流方案下的“自重整化”诊断：逐 sample、逐横向 b，把每个 z 的
    裸矩阵元 c0(sample,z,b) 除以同一样本 z=0 的矩阵元 c0(sample,0,b)，
    消除 z 无关的整体乘性因子；返回 hR 与分母 norm 供误差/诊断检查（注意
    该归一化按约定是 shape-normalization，不是混合方案的零动量/短距混合
    分母）。

    参数
    ----
    c0 : array-like, shape (Nsample, nz, nb)
        逐样本裸矩阵元张量：轴0 sample（协方差/JK 副本等）、轴1 z 网格
        （**首元素必须对应 z=0**，因为分母取 ``c0[:, 0:1, :]``）、轴2 b 横向
        位移；可为实数或复数 numpy 数组/可转换对象。

    返回
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        - ``hR``：形状同 c0，dtype = ``np.result_type(c0.dtype, np.float64)``
          （即实数/float32→float64，complex64→complex128，complex128→
          complex128；保留复数不取实部），每个 sample/z/b 为归一化结果；
        - ``norm``：形状 ``(Nsample, 1, nb)``，即 z=0 切片
          ``c0[:, 0:1, :]``（dtype 同 hR），供调用方乘回/误差传播；
        计算公式 ``hR = c0 / norm``（广播轴1）。

    异常
    ----
    - ``ValueError``：
      * c0 不是 3 维（ndim != 3）；
      * 任一轴为 0（空数组）；
      * c0 含 NaN/Inf（np.isfinite 全部检查，不通过即抛）；
      * z=0 分母切片含任何 0（``np.any(norm == 0)``，含复数 0）；
    - ``TypeError``/``ValueError``：c0 不可转数组/非数值 dtype（astype/
      isfinite 失败）。

    算法步骤
    --------
    1. c0 = np.asarray(c0)；检查 ndim==3、无空轴；
    2. dtype = np.result_type(c0.dtype, np.float64)（至少 float64 精度）；
       c0 = c0.astype(dtype, copy=False)；
    3. 全量有限性检查：``np.isfinite(c0).all()``（会分配同形 bool，若 c0
       超大注意内存；此处为源码实现）；
    4. norm = c0[:, 0:1, :]（每样本、每 b 的 z=0 值）；
       若任何 norm == 0（精确 0，不设容差）抛 ValueError；
    5. return c0 / norm, norm。

    Notes
    -----
    - 分母是 z=0（**不是** Pz=0 或零动量混合方案）；调用方必须在产物
      metadata/状态注明其为 shape-normalization 诊断；
    - 不做零/近零容差保护（仅 ==0 精确检查；极小分母会产生大数/数值不稳定，
      需调用方/Downstream 检查）；
    - 保留复数 dtype 与相位；不取实部；
    - 返回值 norm 是 numpy 视图（共享转换后 c0 的对应 z=0 存储）；修改
      norm 会改动 c0 对应位置，而 hR 是独立新数组（已算完不受影响）；保存
      前如需固定副本可显式 copy；
    - 不检查 z 是否单调/首元素确为 z=0——依赖调用方 z_list 约定顺序；
    - 无 NaN 容忍（NaN 视作非有限直接拒绝）。
    """
    c0 = np.asarray(c0)
    if c0.ndim != 3:
        raise ValueError("c0 必须具有 (Nsample,nz,nb) 三轴")
    if any(size == 0 for size in c0.shape):
        raise ValueError("c0 的各轴均不得为空")
    # 至少提升到 float64 精度；保留复数类型
    dtype = np.result_type(c0.dtype, np.float64)
    c0 = c0.astype(dtype, copy=False)
    if not np.isfinite(c0).all():
        raise ValueError("c0 必须全部有限")
    norm = c0[:, 0:1, :]           # z=0 每样本每 b
    if np.any(norm == 0):
        raise ValueError("c0 的 z=0 归一化分母不得为零")
    # 广播：c0 (S,nz,nb) / norm (S,1,nb)
    return c0 / norm, norm


def tmd_renormalize_hybrid(c0_pz, c0_pz0, zs, z_s=None, *, zr_fit):
    """混合方案拼接（短距比值 + 长距 ``Z_R``），逐 sample、逐 b。

    目的
    ----
    在梯度流重整化诊断中把两种归一化拼接成完整 z 网格的 hR：短距 z<z_s
    使用逐 sample/b 的比值 c0_pz/c0_pz0；长距使用 Z_R(z) 修正并吸收拼接点
    的 shape-normalization，保持逐 sample、逐 b 的一致连续。

    短距 ``z < z_s`` 使用 ``c0_pz / c0_pz0``；令 ``i_s`` 为首个
    ``zs[i_s] >= z_s`` 的格点，长距使用
    ``(c0_pz / Z_R) * (Z_R[i_s] / c0_pz0[i_s])``，与
    :func:`pyqcd.renorm._hybrid.hR_z_Pz` 的离散拼接定义一致。

    Args:
        c0_pz: ``(Nsample, nz, nb)`` 的非零动量裸矩阵元。
        c0_pz0: 与 ``c0_pz`` 同形的零动量裸矩阵元。
        zs: 严格递增且有限的 ``(nz,)`` z 网格。
        z_s: 拼接坐标；允许闭区间 ``[zs[0], zs[-1]]``，默认取中点
            网格 ``zs[nz // 2]``。
        zr_fit: 强制关键字参数，有限的 ``Z_R(z)``，shape ``(nz,)``；
            在 sample 与 b 轴上共享并显式广播。

    Returns:
        ``(Nsample, nz, nb)`` 的有限重整化矩阵元。

    异常
    ----
    - ``ValueError``：
      * c0_pz/c0_pz0 不是 3 维或 shape 不同，或任一轴为空；
      * zs/zr_fit 不是 1 维或长度 ≠ nz；
      * 任一输入（c0/c00/zs/zr）含 NaN/Inf；
      * zs 非严格递增（``np.diff(zs) <= 0`` 任一）；
      * z_s 非标量/非有限/超出 [zs[0], zs[-1]] 闭区间；
      * 短距或拼接点处的 c0_pz0 分量为 0，或长距 Z_R[long_mask] 为 0；
      * 最终 hR 含非有限值（计算过程在 ``np.errstate(... 'ignore')``
        下进行，最后统一检查并抛，可能来自除零/溢出）；
    - ``TypeError``：输入无法转 float 数组。

    关键步骤
    --------
    1. 强制 ``np.asarray(..., dtype=float)``：丢弃复数虚部（**只支持实数
       输入语义**；若输入复数会被转 float 丢弃虚部并可能告警/报错），
       zs/zr 亦转 float；
    2. 形状校验：c0/c00 均 3 维且 shape 相同且各轴非空；zs/zr 1 维长为 nz；
    3. 有限性校验：四个输入全 ``np.all(np.isfinite)``；
    4. ``zs`` 严格递增校验；
    5. 确定拼接点：
       - z_s=None → ``float(zs[nz // 2])``（中点 ax）；
       - 否则要求 ``np.asarray(z_s, dtype=float)`` 为 0 维标量（否则
         ValueError），转 float；
       - z_switch 必须有限且位于 [zs[0], zs[-1]]（含端点）；
    6. 掩码：short_mask = zs < z_switch；long_mask = ~short_mask；
       switch_index = 第一个 long_mask 为真的索引（即首个 zs>=z_switch）；
       （若 z_switch 在区间内，short/long 均非空，switch_index 在 1..nz-1）；
    7. 分母零检查：
       - 短距 c00[:, short_mask, :] 任何 0 → ValueError；
       - 拼接点 c00[:, switch_index, :] 任何 0 → ValueError；
       - 长距 zr[long_mask] 任何 0 → ValueError；
       （注意长距公式用的是拼接点 c00[:,switch_index,:] 组成 eta_s，不用
       每个长距 z 的 c00，因为拼接定义复用 switch 点）
    8. 在 ``np.errstate(divide='ignore', invalid='ignore', over='ignore')``
       上下文分配 hR=empty_like(c0)：
       - 短距：``hR[:,short,:] = c0[:,short,:] / c00[:,short,:]``；
       - 长距：``eta_s = zr[switch_index] / c00[:,switch_index,:]``
         （shape (S,nb)，广播到长距 z）；
         ``hR[:,long,:] = c0[:,long,:] / zr[None,long,None] * eta_s[:,None,:]``；
       等价于 ``(c0_pz/Z_R) * (Z_R[i_s]/c0_pz0[i_s])``；
    9. 检查 hR 全有限，否则 ValueError；返回 hR。

    Notes
    -----
    - **逐 sample 逐 b 的拼接**：Z_R 在 sample 与 b 轴共享（``zr[None,
      long, None]``），而 c0/c00 是逐 sample/b 的；短距与长距的阈值统一由
      z 网格与 z_s 决定；
    - 返回值**仅 hR**（不返回 eta_s/norm/掩码）；长距分支在首个长距格点
      i_s=switch_index 处给出
      ``(c0_pz/Z_R[i_s])*(Z_R[i_s]/c00[i_s]) = c0_pz/c00[i_s]``，与短距
      公式在拼接点连续（源码用 switch_index 的 Z_R/c00 构造 eta_s，并令
      long_mask 从 i_s 开始，保证拼接口一致）；
    - ``z_s`` 允许等于 zs[0] 时 short_mask 全 False、switch_index=0；允许
      等于 zs[-1] 时 long_mask 只有最后一点；源码仅校验区间与 strict
      increasing，不检查两段非空；
    - 输入强制 float：``np.asarray(..., dtype=float)`` 对复数输入在当前
      NumPy 中抛出 ``TypeError``（不会静默取实部/丢虚部）；调用方应确保
      传入实数数组；
    - 不验证 Z_R 物理合理性（|Z_R|≤1 等）；
    - 本函数不持久化产物；调用方负责写入状态/contract；
    - 例子：见模块 docstring 最小示例。
    """
    c0 = np.asarray(c0_pz, dtype=float)
    c00 = np.asarray(c0_pz0, dtype=float)
    z_values = np.asarray(zs, dtype=float)
    zr = np.asarray(zr_fit, dtype=float)

    if c0.ndim != 3 or c00.ndim != 3:
        raise ValueError("c0_pz 与 c0_pz0 必须为 (Nsample, nz, nb) 三维数组")
    if c0.shape != c00.shape:
        raise ValueError("c0_pz 与 c0_pz0 shape 必须完全相同")
    if any(size == 0 for size in c0.shape):
        raise ValueError("c0_pz 与 c0_pz0 的各轴均不得为空")

    nz = c0.shape[1]
    if z_values.ndim != 1 or z_values.shape != (nz,):
        raise ValueError(f"zs 必须为与 z 轴一致的 ({nz},) 数组")
    if zr.ndim != 1 or zr.shape != (nz,):
        raise ValueError(f"zr_fit 必须为与 z 轴一致的 ({nz},) 数组")

    for name, values in (
            ("c0_pz", c0), ("c0_pz0", c00),
            ("zs", z_values), ("zr_fit", zr)):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} 必须全部有限")
    if np.any(np.diff(z_values) <= 0.0):
        raise ValueError("zs 必须严格递增")

    if z_s is None:
        z_switch = float(z_values[nz // 2])
    else:
        z_switch_array = np.asarray(z_s, dtype=float)
        if z_switch_array.ndim != 0:
            raise ValueError("z_s 必须为有限标量")
        z_switch = float(z_switch_array)
    if not np.isfinite(z_switch):
        raise ValueError("z_s 必须为有限标量")
    if z_switch < z_values[0] or z_switch > z_values[-1]:
        raise ValueError("z_s 必须位于 zs 的闭区间内")

    short_mask = z_values < z_switch
    long_mask = ~short_mask
    switch_index = int(np.flatnonzero(long_mask)[0])
    if np.any(c00[:, short_mask, :] == 0.0):
        raise ValueError("短距 c0_pz0 分母不得为零")
    if np.any(c00[:, switch_index, :] == 0.0):
        raise ValueError("拼接点 c0_pz0 分母不得为零")
    if np.any(zr[long_mask] == 0.0):
        raise ValueError("长距 zr_fit 分母不得为零")

    hR = np.empty_like(c0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # 短距 z<z_s：直接取同样本短距比值 c0_pz/c0_pz0（逐 sample×b）
        hR[:, short_mask, :] = (
            c0[:, short_mask, :] / c00[:, short_mask, :])
        # 拼接系数 eta_s = Z_R[i_s] / c0_pz0[i_s]（在首个长距格点 i_s
        # 计算，逐 sample×b 广播到长距 z 段）
        eta_s = zr[switch_index] / c00[:, switch_index, :]
        # 长距： (c0_pz / Z_R) * eta_s，与 hR_z_Pz 离散拼接定义一致
        hR[:, long_mask, :] = (
            c0[:, long_mask, :] / zr[None, long_mask, None]
            * eta_s[:, None, :])
    if not np.all(np.isfinite(hR)):
        raise ValueError("混合重整化结果必须全部有限")
    return hR
