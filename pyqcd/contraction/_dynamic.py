"""
动态收缩系统：注册表 + 分析计划 + 批量 einsum 执行（蒸馏 2pt/3pt/4pt 核心）
============================================================================

模块定位
--------
``_dynamic`` 是 ``pyqcd.contraction`` 的执行编排层，把 ``_autowick`` 的
纯组合 Wick 结果字典与真实张量数据（perambulator、VVV/VDV 顶点、γ 矩阵）
连接起来：
1. **数据注册表**：``PeramRegistry`` 按 ``(flavor, time_labels)`` 存
   peram 数组引用；``VRegistry`` 按 ``(v_name, time_label)`` 存 V 顶点；
   ``GammaRegistry`` 按名字存 γ 矩阵（及 ``'Projector'`` 列表）。
2. **分析与计划**：``run_wick_analysis(operator_groups, ...)`` 对每组算符
   调用 ``_autowick.wick_contraction``，可选 ``identify_equivalent_diagrams``
   合并等价图、过滤断开图，生成扁平“收缩计划”``plan``；结果按输入参数
   键缓存在模块级 ``_plan_cache``。
3. **执行**：``calculate_contraction(entry, ...)`` 按计划项解析所有张量，
   组装 einsum 输入（peram、γ、V；可选自旋投影器），加权求和系数后用
   ``cached_contract`` 执行一次批量收缩；``dynamic_contraction`` 类把
   “分析→注册校验→逐图/全部计算” 封装为对象接口。
4. **诊断**：``_analyze_contraction_path``/``_format_cost`` 用
   ``opt_einsum.contract_path`` 估计朴素/优化路径 FLOPs、加速比与最大
   中间张量（仅诊断，不改变实际收缩路径）；``_build_projection_einsum``
   构造双边自旋投影的 einsum 下标。

模块照抄 ``lqcddb contraction/dynamic.py`` 的逻辑并适配 PyQCD 后端
（numpy/cupy/torch，经 ``cached_contract`` 与注册表传入的数组）；不
import ``refer``。

物理/张量约定
-------------
* **perambulator（peram）**：蒸馏传播子张量，典型形状
  ``(..., 4, 4, Nev, Nev)``，轴含义 ``(d_sink, d_source,
  ev_sink, ev_source)``（若带时间轴则在前）。注册表只按引用保存，不做
  拷贝/校验 dtype。
* **顶点 V**：``VVV_k``（重子，3 个本征矢指标）或 ``VDV_k``（介子，
  2 个本征矢指标），首位常为动量轴；注册名由 ``_per_region_v_names``
  按时间区间重新从 0 编号（sink/current/source 各区独立）。
* **γ 矩阵**：按名字从 ``GammaRegistry`` 取（如 ``'gamma_5'``、
  ``'gamma_7'``），形状通常 ``(4,4)``；在 einsum 中按 autowick 的
  ``gamma_pos`` 顺序插在 peram 因子与 V 因子之间。
* **时间标签**：``wick_contraction`` 产出 peram 时间对
  ``(t_quark, t_antiquark)``，可为 ``'tsink'``/``'tsrc'``/``'tcurN'``；
  V 顶点时间标签为所属区间标签。注册表键与查询返回需逐字匹配。
* **断开图**：peram 的 ``t_q == t_aq`` 表示自缩并（断开）图；默认
  ``ignore_dis=True`` 跳过这些图（不进入计划）。``use_equivalence=True``
  时用 ``identify_equivalent_diagrams`` 把等价图合并为一组（系数求和）。
* **投影（Projection）**：可选双边自旋投影。``Projection=False`` 不投影；
  ``True`` 使用计划中记录的投影前缀 ``_proj_label``（来自 ``Gindex`` 第
  n_gammas 项）；字符串值则直接作为前缀标签。投影器从
  ``GammaRegistry.resolve('Projector')`` 取，必须是长度 2 的
  ``[proj_sink, proj_src]``；``_build_projection_einsum`` 在 einsum
  右侧自由自旋指标（rhs 前 n_lower 个小写指标）恰为 2 时追加左右投影
  因子并扩展输出指标（``oindex_given`` 决定输出标签布局）。
* **einsum 输入顺序**：与 ``wick_contraction`` 的 ``result_indx`` 一致：
  peram 条目（按 peram 列表顺序）→ γ 条目（按 gamma_pos 顺序）→ V 条目
  （按 `_per_region_v_names(w['V'])` 顺序）；``calculate_contraction``
  必须按同一顺序拼接 ``tensors``。

计划（plan）结构与缓存
----------------------
``run_wick_analysis`` 返回 ``list[list]``，每个计划项::

    [equiv_list, group_idx, wick_dict, diag_idx,
     proj_label, output_labels, oindex_given]

* ``equiv_list``：``[(dict_idx, diag_idx, coeff), ...]``（非等价模式为
  单元素 ``[(group_idx, diag_idx, result_sign)]``）；
* ``group_idx``/``wick_dict``/``diag_idx``：代表图所在组、其 Wick 结果
  字典及图索引；
* ``proj_label``：投影前缀（仅 Projection 且 Gindex 有余项时非空）；
* ``output_labels``：显式 Oindex 或从 einsum rhs 提取的大写指标串；
* ``oindex_given``：是否用户给了 Oindex。

模块级 ``_plan_cache`` 以
``(_make_hashable(operator_groups), Cpt, _make_hashable(Pindex),
_make_hashable(Vindex), _make_hashable(Gindex), use_equivalence,
ignore_dis, Projection, _make_hashable(Oindex))`` 为键；**不包含**
``verbose``/``max_detail``/``optimize``/registry（故计划本身可跨注册表
复用；verbose 的 FLOPs 诊断仅在首次（未命中缓存）调用时输出）。
``clear_plan_cache()`` 清空全局缓存。

公开 API 一览
-------------
==================================  ====================================
名称                                 职责
==================================  ====================================
``PeramRegistry``                   peram 数据注册表（register/resolve）
``VRegistry``                       V 顶点注册表
``GammaRegistry``                   γ 矩阵/投影器注册表
``run_wick_analysis(operator_groups, ...)``
                                    分析算符组并构建计划（可缓存）
``calculate_contraction(entry, ...)``
                                    执行单个计划项（加权 einsum）
``validate_plan(plan, ...)``        预检计划所有注册查询是否缺失
``dynamic_contraction(...)``        工作流类：计划+校验+calculate/全部
``clear_plan_cache()``              清空全局计划缓存
==================================  ====================================

内部辅助
--------
``_log``（打印封装，默认 flush=True）、``_check_not_none``/
``_check_min_ndim``（注册参数校验）、``_per_region_v_names``（全局→
分区 V 编号）、``_make_hashable``/``_plan_cache_key``（缓存键）、
``_build_projection_einsum``（投影 einsum 构造）、``_format_cost``/
``_analyze_contraction_path``（FLOPs 诊断）。

上下游与调用方
--------------
* 上游：``_autowick``（``wick_contraction``/``identify_equivalent_diagrams``）、
  ``pyqcd.tools._base.cached_contract``（einsum 执行/路径缓存）、
  ``opt_einsum.contract_path`` 或 ``pyqcd.einsum.contract_path``（诊断）。
* 下游：``pyqcd.contraction.__init__`` 导出注册表、``dynamic_contraction``
  与 ``clear_plan_cache``；``pyqcd.pipeline._steps`` 的 2pt/3pt/4pt 收缩
  步骤、测试契约与回归调用；``_wickplot`` 与执行链无直接依赖。
* 数据流：算符组（token 列表）→ ``wick_contraction`` 字符串/索引/符号
  → ``run_wick_analysis`` 计划 → 注册表解析真实数组 → einsum 收缩 →
  每个计划项一个结果（数组或标量 0）；``calculate_all`` 累加。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.contraction import dynamic_contraction
    from pyqcd.contraction._dynamic import (
        PeramRegistry, VRegistry, GammaRegistry,
    )
    sink = ["|", "u", "gamma_5", "d^d", "|"]
    src  = ["|", "u^d", "gamma_5", "d", "|"]
    peram_reg = PeramRegistry()
    peram_reg.register("u", ("tsink", "tsrc"), peram_ud)  # (4,4,Nev,Nev)
    peram_reg.register("d", ("tsrc", "tsink"), peram_du)
    v_reg = VRegistry(); v_reg.register("VDV_0", "tsink", vdv_sink)
    gamma_reg = GammaRegistry()
    gamma_reg.register("gamma_5", gamma_5_matrix)
    calc = dynamic_contraction(
        [(sink, src)], peram_registry=peram_reg,
        v_registry=v_reg, gamma_registry=gamma_reg, Cpt="2pt",
        verbose=False)
    corr = calc.calculate_all()

注意事项/边界
--------------
1. ``run_wick_analysis`` 假设 ``operator_groups`` 非空，且每项为
   2 元组 ``(sink_tokens, source_tokens)`` 或 3 元组
   ``(sink_tokens, source_tokens, curr_tokens)``；空列表会在
   ``operator_groups[0]`` 处抛 ``IndexError``。
2. ``PeramRegistry.resolve`` 先按 ``combined_type[0]``（首位夸克味）
   查精确键，再试 ``'light'`` 键；不会做 u/d 互换。注册重复键会覆盖
   （后注册者生效）；数组引用不拷贝。``register`` 对 peram 要求
   ndim≥4 且非 None；V 只查非 None；γ 只查非 None。
3. ``run_wick_analysis`` 中记录到局部 ``errors`` 的未知 Oindex 目前
   **不会**抛错（该列表未被后续使用），调用方需自行确保 Oindex 合法。
4. 计划缓存不感知注册表数据与 ``verbose``/``optimize``；首次调用后
   同键再次调用直接返回缓存计划（即使上一次使用不同注册表或
   verbose=True 的诊断也不会重跑）。修改算符组/选项或需重新分析时
   调用 ``clear_plan_cache()``。
5. ``calculate_contraction`` 若 ``abs(total_coeff) < 1e-12`` 直接返回
   ``complex(0)``（跳过张量解析/收缩）；这会丢失 dtype/后端信息。
   ``calculate_all`` 对纯标量结果只在非零时累加（0 不加），数组直接
   相加；空计划返回整数 ``0``。
6. ``Projection`` 模式要求注册表提供 ``'Projector'`` 两项列表；若
   自由自旋指标个数既非 0 又非 2，``_build_projection_einsum`` 抛
   ``ValueError``；可用大写指标不足（26 个）时抛 ``IndexError``。
7. ``_log`` 始终 ``print``（无静默级别），``verbose=False`` 时不调用；
   诊断路径的 ``_analyze_contraction_path`` 在 opt_einsum 不可用时
   记日志并返回 ``(0,0,1.0,0,'N/A')``；最大中间张量按 complex128
   （16 字节）估算，仅相对比较用。
"""

import numpy as np
from ..tools._base import cached_contract
from ._autowick import wick_contraction, identify_equivalent_diagrams


# ═══════════════════════════════════════════════════════════════════
# Logging (single-GPU path)
# ═══════════════════════════════════════════════════════════════════

def _log(*args, **kwargs):
    """简单打印封装：始终输出到 stdout（``flush=True`` 默认）。"""
    kwargs.setdefault('flush', True)
    print(*args, **kwargs)


def _check_not_none(data, what):
    """断言 ``data is not None``，否则抛 ``ValueError``（带上下文 ``what``）。"""
    if data is None:
        raise ValueError(f'{what} cannot be None. Check registration or data loading.')


def _check_min_ndim(data, min_ndim, what):
    """断言 ``data.ndim >= min_ndim``，否则抛 ``ValueError``（带 shape 信息）。"""
    if data.ndim < min_ndim:
        raise ValueError(
            f'{what} insufficient dimensions: need ≥{min_ndim}, got shape={data.shape}')


# ═══════════════════════════════════════════════════════════════════
# PeramRegistry
# ═══════════════════════════════════════════════════════════════════

class PeramRegistry:
    """Perambulator（蒸馏传播子）数据注册表。

    以 ``(flavor, time_labels)`` 为键保存数组**引用**（不拷贝/不复制
    设备）。时间标签：``'tsink'``、``'tsrc'``、``'tcur0'``、
    ``'tcur1'`` 等；查询时以 ``combined_type[0]``（Wick 味组合的首
    字符，如 ``'uu^d'`` 的首字符 ``'u'``）为主风味键，若未命中再尝试
    特殊风味键 ``'light'``（同时服务 u/d 的轻味传播子）。

    Methods
    -------
    register(flavor, time_labels, data)
        Register a peram array. Overwrites on duplicate key.
    resolve(combined_type, time_labels)
        Look up peram by Wick output flavor and time labels.

    Notes
    -----
    * ``register`` 校验 ``data`` 非 None 且 ``ndim >= 4``（典型
      ``(...,4,4,Nev,Nev)``），但不校验 dtype/shape/设备；键中的
      ``time_labels`` 会转成 tuple。
    * 重复键静默覆盖（后注册生效），不提供删除/列举 API（``_entries``
      为私有 dict，可在诊断时访问）。
    """

    def __init__(self):
        """初始化空注册表（内部 ``dict``，键为 ``(flavor, tuple(time_labels))``）。

        构造不接受参数；注册/查询分别通过 ``register``/``resolve``。
        """
        self._entries = {}

    def register(self, flavor, time_labels, data):
        """注册一个 peram 数组（保存引用，不拷贝）。

        Parameters
        ----------
        flavor : str
            味标签：``'u'``、``'d'``、``'s'`` 或 ``'light'``（匹配任意
            ``resolve`` 的 u/d 回退）。
        time_labels : tuple/list of str
            ``(t_quark, t_antiquark)`` 时间标签对（注册时转 tuple）。
        data : ndarray-like
            Peram 数组，形状至少 4 维，典型 ``(..., 4, 4, Nev, Nev)``；
            存储原对象引用。

        Raises
        ------
        ValueError
            ``data`` 为 None 或维数 < 4。
        """
        _check_not_none(data, f'peram({flavor},{time_labels})')
        _check_min_ndim(data, 4, f'peram({flavor},{time_labels})')
        self._entries[(flavor, tuple(time_labels))] = data

    def resolve(self, combined_type, time_labels):
        """按 Wick 输出味组合与时间标签解析 peram 数组。

        先取 ``qf = combined_type[0]`` 与 ``tk = tuple(time_labels)``
        查 ``(qf, tk)``；未命中再查 ``('light', tk)``；仍无则抛
        ``KeyError``（消息列出当前已注册键列表）。

        Parameters
        ----------
        combined_type : str
            Wick 输出中的味组合串（如 ``'uu^d'``；只使用首字符）。
        time_labels : list/tuple of str
            ``[t_quark, t_antiquark]`` 时间标签。

        Returns
        -------
        ndarray-like
            注册时保存的原始 peram 对象（引用）。

        Raises
        ------
        KeyError
            对应风味/时间键（含 ``'light'`` 回退）均未注册。
        """
        qf = combined_type[0]
        tk = tuple(time_labels)
        key = (qf, tk)
        if key in self._entries:
            return self._entries[key]
        key_light = ('light', tk)
        if key_light in self._entries:
            return self._entries[key_light]
        raise KeyError(
            f'Peram not registered: flavor={qf}, time={tk}. '
            f'Registered: {list(self._entries.keys())}')


# ═══════════════════════════════════════════════════════════════════
# VRegistry
# ═══════════════════════════════════════════════════════════════════

class VRegistry:
    """V 顶点张量注册表（VVV 重子 / VDV 介子顶点）。

    以 ``(v_name, time_label)`` 为键保存数组引用。``v_name`` 形如
    ``'VVV_0'``/``'VDV_0'``（由 ``_per_region_v_names`` 在每个时间
    区间内从 0 独立编号）；``time_label`` 为该区间时段标签
    （``'tsink'``/``'tsrc'``/``'tcurN'``）。``register`` 只检查非 None，
    不检查维数/dtype/形状。

    Methods
    -------
    register(v_name, time_label, data)
        Register a V tensor（覆盖同键）。
    resolve(v_name, time_label)
        Look up by name and time label.
    """

    def __init__(self):
        """初始化空注册表（内部 dict 键 ``(v_name, time_label)``）。

        不接收参数；V 顶点数据通过 ``register(v_name, time_label, data)``
        注入，查询用 ``resolve(v_name, time_label)``。
        """
        self._entries = {}

    def register(self, v_name, time_label, data):
        """注册一个 V 顶点张量（保存引用，不拷贝）。

        Parameters
        ----------
        v_name : str
            ``'VVV_0'``（重子顶点）或 ``'VDV_0'``（介子顶点）。
        time_label : str
            ``'tsink'``、``'tsrc'``、``'tcur0'`` 等区间时间标签。
        data : ndarray-like
            V 张量数组；首位通常为动量轴；形状应与 einsum 指标串
            ``x[2]``（``Vindex+字母``）的指标数一致。

        Raises
        ------
        ValueError
            ``data`` 为 None。
        """
        _check_not_none(data, f'V({v_name}@{time_label})')
        self._entries[(v_name, time_label)] = data

    def resolve(self, v_name, time_label):
        """按名称与时间标签解析 V 顶点张量。

        Returns
        -------
        ndarray-like
            匹配的 V 张量（注册时引用）。

        Raises
        ------
        KeyError
            键不存在（消息列出已注册键列表）。
        """
        k = (v_name, time_label)
        if k in self._entries:
            return self._entries[k]
        raise KeyError(
            f'V not registered: {v_name}@{time_label}. '
            f'Registered: {list(self._entries.keys())}')


# ═══════════════════════════════════════════════════════════════════
# GammaRegistry
# ═══════════════════════════════════════════════════════════════════

class GammaRegistry:
    """γ 矩阵与自旋投影器注册表。

    把算符字符串中的 γ 名（如 ``'gamma_5'``、``'gamma_7'``）映射到实际
    复数数组。自旋投影器按约定存于键 ``'Projector'``：值为长度 2 的
    ``[proj_sink, proj_src]`` 列表/元组（见 ``calculate_contraction``
    Projection 分支）。名称冲突时后注册覆盖；不校验形状。

    Methods
    -------
    register(name, data)
        Register a gamma matrix（或 'Projector'）。
    resolve(name)
        Look up by name.
    """

    def __init__(self):
        """初始化空注册表（内部 dict 键为 γ 名/``'Projector'``）。"""
        self._entries = {}

    def register(self, name, data):
        """注册 γ 矩阵或投影器（保存引用，不拷贝）。

        Parameters
        ----------
        name : str
            γ 名（如 ``'gamma_5'``、``'gamma_7'``）或 ``'Projector'``。
        data : ndarray-like or sequence
            复数数组（任意形状；典型 ``(4,4)``）；``'Projector'`` 时为
            长度 2 的 ``[proj_sink, proj_src]``，元素需带前两维自旋形状
            供 Projection 的 einsum 使用。

        Raises
        ------
        ValueError
            ``data`` 为 None。
        """
        _check_not_none(data, f'gamma({name})')
        self._entries[name] = data

    def resolve(self, name):
        """按名称解析 γ 矩阵或投影器（注册时保存的引用）。

        Parameters
        ----------
        name : str
            γ 名（如 ``'gamma_5'``）或 ``'Projector'``。

        Returns
        -------
        ndarray-like or sequence
            已注册对象（不复制）。

        Raises
        ------
        KeyError
            未注册名称（消息列出已注册键列表）。
        """
        if name in self._entries:
            return self._entries[name]
        raise KeyError(
            f'Gamma not registered: {name}. '
            f'Registered: {list(self._entries.keys())}')


# ═══════════════════════════════════════════════════════════════════
# V name renumbering (global → per-region)
# ═══════════════════════════════════════════════════════════════════

def _per_region_v_names(v_info):
    """把全局顺序编号的 V 列表转换为“按时间区间独立编号”的查询键列表。

    ``wick_contraction`` 的 ``param['V']`` 全局顺序编号为 ``VVV_0``、
    ``VDV_1``、``VVV_2`` …；本函数按 ``(time_label, vtype)`` 分别维护
    计数器，把每个区间内的 VVV 与 VDV 各自从 0 重新编号，输出
    ``[(v_name, time_label), ...]`` 列表（顺序与输入一致）。

    Parameters
    ----------
    v_info : list
        ``wick_contraction`` 产出的 ``V`` 列表，每项形如
        ``[(low, high), 'VVV_k'/'VDV_k', index_string, time_label]``。
        ``vtype`` 判定由 ``'VVV' in v[1]`` 决定，其余归为 ``'VDV'``；
        ``time_label = v[3]``。

    Returns
    -------
    list[tuple[str, str]]
        ``[(f'{vtype}_{idx}', time_label), ...]``，可直接传给
        ``VRegistry.resolve(vn, vt)``，且与 ``calculate_contraction``
        拼接 V 张量的顺序一致。
    """
    counters = {}
    result = []
    for v in v_info:
        vtype = 'VVV' if 'VVV' in v[1] else 'VDV'
        vtime = v[3]
        key = (vtime, vtype)
        idx = counters.get(key, 0)
        counters[key] = idx + 1
        result.append((f'{vtype}_{idx}', vtime))
    return result


# ═══════════════════════════════════════════════════════════════════
# Plan cache
# ═══════════════════════════════════════════════════════════════════

_plan_cache = {}


def _make_hashable(obj):
    """递归把 list（及 tuple）转为 tuple，使嵌套结构可作缓存哈希键。

    非 list/tuple 元素（str/int/bool/None 等）原样返回；若含 dict/set
    等不可哈希对象则不会被转换（可能导致 ``_plan_cache_key`` 不可哈希
    报错）——当前计划键只含算符字符串列表与选项标量。
    """
    if isinstance(obj, list):
        return tuple(_make_hashable(x) for x in obj)
    if isinstance(obj, tuple):
        return tuple(_make_hashable(x) for x in obj)
    return obj


def _plan_cache_key(operator_groups, Cpt, Pindex, Vindex, Gindex,
                    use_equivalence, ignore_dis,
                    Projection=False, Oindex=None):
    """构造分析计划缓存键（9 元组，列表转 tuple 后可哈希）。

    依次包含：可哈希化的 ``operator_groups``、``Cpt``、Pindex、Vindex、
    Gindex、``use_equivalence``、``ignore_dis``、``Projection``、
    ``Oindex``。不包含 ``verbose``/``max_detail``/``optimize`` 或注册表
    引用（计划本身只依赖算符与选项）。
    """
    return (_make_hashable(operator_groups), Cpt,
            _make_hashable(Pindex), _make_hashable(Vindex),
            _make_hashable(Gindex),
            use_equivalence, ignore_dis,
            Projection, _make_hashable(Oindex))


def clear_plan_cache():
    """清空全局分析计划缓存 ``_plan_cache``（下次调用重新分析）。

    无参数/返回值；清除后 ``run_wick_analysis`` 与
    ``dynamic_contraction`` 不会命中旧计划，verbose 诊断也会重新输出。
    典型用于修改算符组选项、切换注册表或测试隔离。
    """
    _plan_cache.clear()


# ═══════════════════════════════════════════════════════════════════
# run_wick_analysis — analyze and build contraction plan
# ═══════════════════════════════════════════════════════════════════

def run_wick_analysis(operator_groups, *,
                      Cpt='2pt',
                      Pindex=None, Vindex=None, Gindex=None,
                      use_equivalence=False,
                      ignore_dis=True,
                      verbose=True, max_detail=3,
                      Projection=False,
                      Oindex=None,
                      optimize='auto',
                      peram_registry=None, v_registry=None,
                      gamma_registry=None):
    """对算符组运行 Wick 收缩分析，返回扁平收缩计划（带全局缓存）。

    四个阶段：
    1. **收集**：对每组算符调用 ``wick_contraction``，提取首个非空结果
       的输出指标（Oindex 或 einsum rhs 大写指标）、peram 查询类型集合、
       γ 名/时间、分区 V 名/时间、断开图（``p[4][0]==p[4][1]``）信息；
    2. **等价图检测**（``use_equivalence=True`` 时）：调用
       ``identify_equivalent_diagrams(*wick_results)`` 并建立
       ``equiv_lookup[(group,diag)] -> (representative_group, diag)``；
    3. **可选 verbose 输出**：打印每组统计、每个图（前 ``max_detail``
       个；-1 显示全部）的 sign/free/einsum/等价标注；当三个注册表都
       提供时，尝试解析张量形状并调用 ``_analyze_contraction_path``
       打印朴素/优化 FLOPs、加速比、最大中间张量 GB（complex128 假设）
       与最优 optimize 名（异常只记录日志不中断）；
    4. **构建计划**：``use_equivalence=True`` 时每个等价类一个计划项
       （系数列表为整个等价类），否则每张非断开图一个计划项（系数
       列表为其自身 result_sign）。``ignore_dis=True`` 时：非等价
       分支逐图跳过 disconnected 图；等价分支只检查每个等价类的
       代表图 ``eq[0]`` 是否 disconnected 来决定整类是否跳过，成员
       不再单独剔除（等价图通常共享连通性；若混入断开成员会保留在
       ``equiv_list`` 中）。

    Parameters
    ----------
    operator_groups : list of tuple
        每组算符的 token 列表元组：
        2pt: ``[(sink_op, src_op), ...]``；
        3pt: ``[(sink_op, src_op, curr_op), ...]``。
        元组长度必须为 2 或 3；第一个元素用于推断全局 γ 数
        ``n_gammas = #(sink+src+curr token 中以 'gamma_' 开头的字符串)``。
    Cpt : str, default ``'2pt'``
        关联类型标签（透传 ``wick_contraction``；``'2pt'`` 清空 current）。
    Pindex, Vindex, Gindex : list of str, optional
        外部指标前缀字母；``_gindex_w`` 按第一组 gamma 数补空串；
        ``Gindex`` 若比 ``n_gammas`` 多且有 ``Projection``，第
        ``n_gammas`` 项作为投影标签 ``_proj_label``。
    use_equivalence : bool, default False
        True 时调用 ``identify_equivalent_diagrams`` 合并等价图。
    ignore_dis : bool, default True
        True 时跳过断开图（``t_q == t_aq``）。
    verbose : bool, default True
        打印分析/诊断信息（首次调用；缓存命中不打印）。
    max_detail : int, default 3
        每组 verbose 显示的最大图数；``!=0`` 时生效，正数取
        ``min(shown, max_detail)``，负数显示全部（``limit=shown``）。
    Projection : bool, default False
        启用自旋投影时，从 ``Gindex[n_gammas]`` 取投影前缀并影响
        verbose 形状诊断（追加 ``'Projector'`` 两形状）；计划中把
        ``_proj_label`` 写入每项。
    Oindex : str or None, default None
        显式输出大写指标串；非 None 时计划项 ``oindex_given=True`` 并
        用 Oindex 作为 ``output_labels``。Oindex 中未知指标会追加到局部
        ``errors``（注意：该列表目前未抛出/返回）。
    optimize : str/bool/None, default ``'auto'``
        仅用于 verbose 的 FLOPs 诊断，透传 ``_analyze_contraction_path``；
        不影响计划结构或实际执行。
    peram_registry, v_registry, gamma_registry : Registry or None
        可选注册表；三者均非 None 且 verbose 时才会计算 FLOPs 诊断。

    Returns
    -------
    list of list
        每个计划项为
        ``[equiv_list, group_idx, wick_dict, diag_idx, proj_label,
        output_labels, oindex_given]``；``equiv_list`` 为
        ``[(dict_idx, diag_idx, coeff), ...]``。返回对象同时按
        ``_plan_cache_key`` 存入模块级 ``_plan_cache``（后续同键直接
        返回同一 list 对象）。

    Raises
    ------
    IndexError
        ``operator_groups`` 为空（``operator_groups[0]``）。
    ValueError
        元组长度既非 2 也非 3（拆包失败）；或内部 Wick 分析错误。
    KeyError
        verbose FLOPs 诊断中形状解析失败会被内层 ``except Exception``
        捕获并仅记日志，不向外抛出。

    Notes
    -----
    * 缓存键不含 ``verbose``/``max_detail``/``optimize``/注册表；命中
      缓存时直接返回旧计划（不再输出 verbose 诊断，即使本次不同）。
      修改选项或需重跑时用 ``clear_plan_cache()``。
    * ``_output_labels`` 只在首个非空 wick 结果处由
      ``_get_output_labels(rhs)`` 设置；若所有组结果为空则保持 None。
    * 计划项中的 ``wick_dict`` 直接引用 ``wick_contraction`` 返回
      dict（同一对象跨计划项共享）；下游 ``calculate_contraction``
      会按需解析注册表。
    * 断开判定只检查 peram 条目的时间标签对是否相等，不分析图的
      连通拓扑（与参考实现一致）。
    * 若 ``use_equivalence=True`` 且 ``identify_equivalent_diagrams``
      返回空列表（如输入 dict 无等价项），走非等价分支（``eqs`` 为空）。
    """
    cache_key = _plan_cache_key(operator_groups, Cpt,
                                Pindex, Vindex, Gindex,
                                use_equivalence, ignore_dis,
                                Projection, Oindex)
    if cache_key in _plan_cache:
        # 缓存命中：直接返回既有计划（不做 verbose/诊断/重新分析）。
        return _plan_cache[cache_key]

    wick_results = []
    all_peram_types = set()
    all_gamma_names = set()
    all_v_names = set()
    errors = []
    disconnected = set()

    # Gamma count from first group：仅从第一组算符统计 gamma_ 字符串数量，
    # 用于补齐 Gindex 与提取 Projection 标签。
    _first = operator_groups[0]
    if len(_first) == 2:
        _s0, _s1, _s2 = _first[0], _first[1], []
    else:
        _s0, _s1, _s2 = _first
    n_gammas = sum(1 for x in _s0 + _s1 + _s2
                   if isinstance(x, str) and x.startswith('gamma_'))

    _gindex_w = list(Gindex) if Gindex else []
    if len(_gindex_w) < n_gammas:
        _gindex_w += [''] * (n_gammas - len(_gindex_w))
    _proj_label = ''
    if Projection and Gindex and len(Gindex) > n_gammas:
        _proj_label = Gindex[n_gammas]

    _output_labels = None

    def _get_output_labels(einsum_rhs):
        """从 einsum 右侧提取自由大写指标，或用显式 Oindex（校验允许集）。"""
        _upper = ''.join(c for c in einsum_rhs if c.isupper())
        if Oindex is not None:
            _allowed = _upper + (_proj_label if Projection else '')
            _unknown = [c for c in Oindex if c not in _allowed]
            if _unknown:
                # 注意：仅记录到局部 errors，目前不中断/不返回给调用方。
                errors.append(
                    f'Oindex={Oindex!r} contains unknown indices {_unknown}')
            return Oindex
        return _upper

    # Phase 1: Collect all Wick results
    group_info = []
    for idx, item in enumerate(operator_groups):
        if len(item) == 2:
            sink_op, src_op = item
            curr_op = []
        else:
            sink_op, src_op, curr_op = item

        # 调用自动 Wick 枚举（可返回 dict；若含通配符则返回 list，但此
        # 调用假设算符字符串已固定味、返回单 dict）。
        w = wick_contraction(
            sink_operators=sink_op, source_operators=src_op,
            Cpt=Cpt, curr_operators=curr_op,
            Pindex=Pindex, Vindex=Vindex, Gindex=_gindex_w)
        wick_results.append(w)

        if _output_labels is None and w:
            _rhs = w['result_indx'][0][0].split('->')[1]
            _output_labels = _get_output_labels(_rhs)

        nd = len(w['result_indx'])
        sink_seps = sum(1 for x in w['sink_operators'] if x == '|')
        src_seps = sum(1 for x in w['source_operators'] if x == '|')

        # 收集该组所有 peram 注册查询键 (味首字母, (t_q,t_aq))。
        ptypes = set()
        for di in range(nd):
            for p in w['peram'][di]:
                pt = (p[2][0], tuple(p[4]))
                ptypes.add(pt)
                all_peram_types.add(pt)

        gnames = [(g[1], g[3]) for g in w['gamma_pos']]
        vnames_per_region = _per_region_v_names(w['V'])
        for gn, _ in gnames:
            all_gamma_names.add(gn)
        for vn, vt in vnames_per_region:
            all_v_names.add((vn, vt))

        # Detect disconnected：peram 两端时间标签相等（自缩并）。
        dis_info = []
        for di in range(nd):
            dis_perams = []
            for p in w['peram'][di]:
                if p[4][0] == p[4][1]:
                    dis_perams.append((p[3], p[4][0], p[4][1]))
            if dis_perams:
                dis_info.append((di, dis_perams))
                if ignore_dis:
                    disconnected.add((idx, di))

        n_dis = len(dis_info)
        n_con = nd - n_dis
        group_info.append((idx, w, nd, sink_seps, src_seps, ptypes, gnames,
                          vnames_per_region, dis_info, n_dis, n_con))

    # Phase 2: Equivalent diagram detection
    equiv_lookup = {}
    eqs = None
    if use_equivalence and len(wick_results) > 0:
        eqs = identify_equivalent_diagrams(*wick_results)
        for eq in eqs:
            equiv_list = [(d, di, coeff) for d, di, coeff in eq]
            rd, rdi, _ = eq[0]
            if ignore_dis and (rd, rdi) in disconnected:
                continue
            for gidx, di, _ in equiv_list:
                if ignore_dis and (gidx, di) in disconnected:
                    continue
                if (gidx, di) != (rd, rdi):
                    equiv_lookup[(gidx, di)] = (rd, rdi)

    # Phase 3: Verbose output
    if verbose:
        for (idx, w, nd, sink_seps, src_seps, ptypes, gnames,
             vnames_per_region, dis_info, n_dis, n_con) in group_info:
            dis_str = f' (disconnected: {n_dis}, ignored)' if ignore_dis and n_dis else ''
            shown = nd if not ignore_dis else n_con
            _log(f'\n{"─"*60}')
            _log(f'Group {idx:2d}  sink|={sink_seps} src|={src_seps}  '
                 f'diagrams={nd}  valid={shown}{dis_str}')
            _log(f'  Register peram (flavor,time): {sorted(ptypes)}')
            _log(f'  Register gamma: {gnames}')
            _log(f'  Register V (per-region): {vnames_per_region}')

            if max_detail != 0:
                limit = min(shown, max_detail) if max_detail > 0 else shown
                shown_count = 0
                for di in range(nd):
                    if ignore_dis and any(d == di for d, _ in dis_info):
                        continue
                    if shown_count >= limit:
                        break
                    s = w['result_sign'][di]
                    e = w['result_indx'][di][0]
                    rhs = e.split('->')[1]
                    free = ''.join(c for c in rhs if c.islower())
                    eq_note = ''
                    if use_equivalence and (idx, di) in equiv_lookup:
                        rg, rd = equiv_lookup[(idx, di)]
                        eq_note = f'  ≡ group{rg} diag{rd}'
                    cost_note = ''
                    if None not in (peram_registry, v_registry,
                                    gamma_registry):
                        # FLOPs 诊断（照抄 lqcddb run_wick_analysis 的
                        # cost_note 块：registry 形状 → 路径分析）
                        try:
                            _p_shapes = [peram_registry.resolve(
                                p[2], p[4]).shape for p in w['peram'][di]]
                            _v_names = _per_region_v_names(w['V'])
                            _v_shapes = [v_registry.resolve(vn, vt).shape
                                         for vn, vt in _v_names]
                            _g_shapes = [gamma_registry.resolve(g[1]).shape
                                         for g in w['gamma_pos']]
                            _shapes = _p_shapes + _g_shapes + _v_shapes
                            if Projection:
                                _proj = gamma_registry.resolve('Projector')
                                _shapes = _shapes + [_proj[0].shape,
                                                     _proj[1].shape]
                            nf, of, sp, li, opt_name = \
                                _analyze_contraction_path(e, _shapes,
                                                          optimize)
                            cost_note = (
                                f'  朴素 FLOP={_format_cost(nf)}'
                                f'  优化 FLOP={_format_cost(of)}'
                                f'  加速比={_format_cost(sp)}x'
                                f'  中间最大张量数据={li / 1e9:.2f}GB(cpx)'
                                f'  最优optimize={opt_name}')
                        except Exception as _e:
                            _log(f'    [FLOP分析失败] '
                                 f'{type(_e).__name__}: {_e}')
                    _log(f'  Diag{di}: sign={s.real:+.1f} '
                         f'free={free}{eq_note}{cost_note}')
                    _log(f'    einsum: {e}')
                    shown_count += 1

        if ignore_dis and disconnected:
            _log(f'\n⚠ {len(disconnected)} disconnected diagrams ignored')

        _log(f'\n{"─"*60}')
        _log(f'Global registration needed:')
        _log(f'  peram: {sorted(all_peram_types)}')
        _log(f'  gamma: {sorted(all_gamma_names)}')
        _log(f'  V: {sorted(all_v_names)}')

    # Phase 4: Build plan
    plan = []
    total_raw = 0

    if use_equivalence and eqs:
        for eq in eqs:
            equiv_list = [(d, di, coeff) for d, di, coeff in eq]
            rd, rdi, _ = eq[0]
            if ignore_dis and (rd, rdi) in disconnected:
                continue
            plan.append([
                equiv_list, rd, wick_results[rd], rdi,
                _proj_label, _output_labels, Oindex is not None,
            ])
            total_raw += len(equiv_list)

        if verbose:
            nu = len(plan)
            nr = total_raw
            pct = 100 - nu * 100 // nr if nr else 0
            _log(f'\nEquivalence: {nr}→{nu} unique ({pct}% reduction)')
    else:
        for gidx, w in enumerate(wick_results):
            for di in range(len(w['result_indx'])):
                if ignore_dis and (gidx, di) in disconnected:
                    continue
                plan.append([
                    [(gidx, di, w['result_sign'][di])],
                    gidx, w, di,
                    _proj_label, _output_labels, Oindex is not None,
                ])
                total_raw += 1

    _plan_cache[cache_key] = plan
    return plan


# ═══════════════════════════════════════════════════════════════════
# Projection einsum builder
# ═══════════════════════════════════════════════════════════════════

def _build_projection_einsum(ein, proj_label, output_labels, oindex_given=False):
    """构造双边自旋投影的 einsum 字符串（在已有收缩上追加两个投影器）。

    规则：``ein`` 形如 ``"lhs->rhs"``；rhs 中的小写字母为自由自旋指标。
    * 若自由自旋指标数为 0（介子情形，自旋已被 γ 插入全缩并）：原样
      返回 ``ein``（不追加投影器）；
    * 若不为 2：抛 ``ValueError``（双边投影只支持 0 或 2 个自由自旋
      指标）；
    * 否则取 ``a=spin_out[0]``、``s=spin_out[1]``，从 unused 大写字母中
      选新指标：
      - ``oindex_given=True``：只选一个新指标 ``z``，返回
        ``f'{lhs},{proj_label}{a}{z},{proj_label}{s}{z}->{output_labels}'``
        （两个投影器共享 z，输出保持显式 Oindex 标签）；
      - ``oindex_given=False``：选两个新指标 ``x,y``，返回
        ``f'{lhs},{proj_label}{a}{x},{proj_label}{s}{y}->{x}{y}{proj_label}{output_labels}'``
        （两个投影器各自指标带出到输出）。
    ``used`` 为 ``ein``、``proj_label``、``output_labels`` 中出现过的
    全部字符；若 A–Z 中可用字母不足会抛 ``IndexError``。

    Parameters
    ----------
    ein : str
        原始 einsum 字符串（必含 ``->``）。
    proj_label : str
        投影器张量的指标串前缀（通常为空串或单字母；投影器形状
        ``(4,4)`` 对应前缀 + 两个自旋指标）。
    output_labels : str
        自由输出大写指标串（由 Oindex 或原 rhs 大写提取）。
    oindex_given : bool, default False
        是否使用显式 Oindex 输出布局。

    Returns
    -------
    str
        追加了两个投影因子后的 einsum 字符串（或原字符串当 0 个自由
        自旋指标）。

    Raises
    ------
    ValueError
        rhs 中自由小写指标数不是 0 或 2。
    IndexError
        可用大写指标字母不足（A–Z 共用尽）。
    """
    lhs, rhs = ein.split('->')
    n_lower = sum(1 for ch in rhs if ch.islower())
    spin_out = rhs[:n_lower]

    if len(spin_out) == 0:
        # No free spin indices — projection is already handled by gamma
        # insertions (meson case). Return original einsum.
        return ein

    if len(spin_out) != 2:
        raise ValueError(
            f'Bilateral projection requires 0 or 2 output spin indices, '
            f'got spin_out={spin_out!r}')

    used = set(ein) | set(proj_label) | set(output_labels)
    a, s = spin_out[0], spin_out[1]

    if oindex_given:
        # 输出保持显式 Oindex：两投影器共享新指标 z（从可用大写字母取首个）。
        z = [c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if c not in used][0]
        return f'{lhs},{proj_label}{a}{z},{proj_label}{s}{z}->{output_labels}'

    # 默认输出：两投影器各用独立新指标 x,y，并把投影前缀带回输出串。
    x, y = [c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if c not in used][:2]
    return f'{lhs},{proj_label}{a}{x},{proj_label}{s}{y}->{x}{y}{proj_label}{output_labels}'


# ═══════════════════════════════════════════════════════════════════
# calculate_contraction — execute a single diagram contraction
# ═══════════════════════════════════════════════════════════════════

def calculate_contraction(entry, *,
                          peram_registry, v_registry, gamma_registry,
                          optimize='auto',
                          Projection=False):
    """执行单个计划项的批量张量收缩（可选 Oindex 覆盖与自旋投影）。

    执行步骤：
    1. 合并等价类系数 ``total_coeff = Σ coeff``（来自 ``equiv_list``）；
       ``abs(total_coeff) < 1e-12`` 时直接返回 ``complex(0)``（跳过解析）；
    2. 从计划项取代表 Wick dict 与 ``diag_idx`` 的 einsum 串
       ``ein = wick['result_indx'][diag_idx][0]``、peram 条目、gamma_pos、
       V 列表；按 **peram → γ → V** 顺序解析注册表得到 ``tensors``
       （与 wick result_indx 因子顺序一致）；V 名经
       ``_per_region_v_names`` 逐区间重新编号；
    3. 若计划项长度 >5（含 ``output_labels``/``oindex_given``），改写
       ``ein`` 的 rhs 为 ``spin_out + output_labels``（保留低自由自旋
       指标）；
    4. ``Projection is not False`` 时：若 True 用计划项 ``entry[4]``
       作投影前缀，否则用 ``str(Projection)``；若改写后 rhs 仍有自由
       小写指标（``_n_lower>0``），解析 ``'Projector'``（必须长度为 2
       的 ``[proj_sink, proj_src]``），调用 ``_build_projection_einsum``
       改写 einsum 并追加两个投影张量到 ``tensors``；
    5. 校验 einsum 输入因子个数 == ``len(tensors)``，不等抛
       ``RuntimeError``；最后返回 ``total_coeff *
       cached_contract(ein, *tensors, optimize=optimize)``。

    Parameters
    ----------
    entry : list
        ``run_wick_analysis`` 输出的计划行（7 项）或旧 5 项格式。
    peram_registry, v_registry, gamma_registry : Registry
        数据注册表（须已 ``register`` 对应条目）。
    optimize : str/bool/None, default ``'auto'``
        传给 ``cached_contract`` 的 einsum 路径优化选项。
    Projection : bool or str, default False
        ``False`` 不投影；``True`` 使用计划项前缀；其他非 False 值转
        ``str`` 作为投影前缀（可用于指定新标签）。

    Returns
    -------
    ndarray-like or complex
        加权收缩结果（``total_coeff * cached_contract(...)``）；系数
        近零时返回 ``complex(0)``。

    Raises
    ------
    KeyError
        注册表缺少所需 peram/V/γ 条目（``resolve`` 抛出）。
    ValueError
        ``'Projector'`` 解析结果长度不为 2，或 ``_build_projection_einsum``
        的自由自旋指标数不合法（非 0/2）。
    RuntimeError
        einsum 输入张量数量与下标因子数不一致。
    IndexError
        投影 einsum 构造时大写指标字母耗尽。
    """
    equiv_list = entry[0]
    total_coeff = sum(coeff for _, _, coeff in equiv_list)
    if abs(total_coeff) < 1e-12:
        return complex(0)

    _, _, wick, diag_idx, *_ = entry
    _output_labels = entry[5] if len(entry) > 5 else ''
    _oindex_given = entry[6] if len(entry) > 6 else False
    ein = wick['result_indx'][diag_idx][0]
    perams = wick['peram'][diag_idx]
    v_info = wick['V']
    g_info = wick['gamma_pos']

    # 按 autowick 因子顺序解析真实张量：peram → gamma → V。
    p_vars = [peram_registry.resolve(p[2], p[4]) for p in perams]
    v_names = _per_region_v_names(v_info)
    v_vars = [v_registry.resolve(vn, vt) for vn, vt in v_names]
    g_vars = [gamma_registry.resolve(g[1]) for g in g_info]

    tensors = p_vars + g_vars + v_vars

    # Oindex override：把 rhs 改写为 自由小写自旋指标 + 显式大写输出标签。
    if len(entry) > 5:
        lhs, rhs = ein.split('->')
        n_lower = sum(1 for ch in rhs if ch.islower())
        spin_out = rhs[:n_lower]
        ein = f'{lhs}->{spin_out}{_output_labels}'

    # Projection：仅在仍有自由自旋指标时追加左右投影器。
    if Projection is not False:
        if Projection is True:
            _proj_label = entry[4] if len(entry) > 4 else ''
        else:
            _proj_label = str(Projection)

        # Check if we have spin indices to project
        _lhs, _rhs = ein.split('->')
        _n_lower = sum(1 for ch in _rhs if ch.islower())
        if _n_lower > 0:
            proj = gamma_registry.resolve('Projector')
            if len(proj) != 2:
                raise ValueError("Projector must be [proj_sink, proj_src]")
            ein = _build_projection_einsum(ein, _proj_label, _output_labels,
                                           oindex_given=_oindex_given)
            tensors = tensors + [proj[0], proj[1]]

    # Validate tensor count：einsum 左侧逗号因子数必须等于张量个数。
    n_parts = len(ein.split('->')[0].split(','))
    if len(tensors) != n_parts:
        raise RuntimeError(
            f'Tensor count mismatch: {len(tensors)} vs {n_parts} in einsum')

    return total_coeff * cached_contract(ein, *tensors, optimize=optimize)


# ═══════════════════════════════════════════════════════════════════
# validate_plan — pre-check all registry lookups
# ═══════════════════════════════════════════════════════════════════

def validate_plan(plan, *, peram_registry, v_registry, gamma_registry):
    """预检计划中每个图所需的全部注册表查询是否可解析。

    逐计划项解析代表图的 peram、按区间编号的 V、γ 条目；捕获
    ``KeyError`` 并收集为 ``(plan_index, str(keyerror))`` 列表，不因
    单个缺失中断。其他异常（如计划项格式错误导致索引/属性错误）不
    捕获，直接向上传播。

    Parameters
    ----------
    plan : list
        ``run_wick_analysis`` 的计划。
    peram_registry, v_registry, gamma_registry : Registry
        待校验注册表。

    Returns
    -------
    list[tuple[int, str]]
        缺失项列表；为空表示全部可解析。顺序按计划索引升序。
    """
    missing = []
    for i, entry in enumerate(plan):
        try:
            _, _, wick, diag_idx, *_ = entry
            for p in wick['peram'][diag_idx]:
                peram_registry.resolve(p[2], p[4])
            for vn, vt in _per_region_v_names(wick['V']):
                v_registry.resolve(vn, vt)
            for g in wick['gamma_pos']:
                gamma_registry.resolve(g[1])
        except KeyError as e:
            missing.append((i, str(e)))
    return missing


# ═══════════════════════════════════════════════════════════════════
# dynamic_contraction — main workflow class
# ═══════════════════════════════════════════════════════════════════

class dynamic_contraction:
    """动态 Wick 收缩计算器（分析→注册校验→逐图/全部计算的面向对象封装）。

    构造时根据 ``operator_groups`` 与选项调用 ``run_wick_analysis``
    生成 ``self.plan``（可能来自全局计划缓存），随后**总是**调用
    ``validate_plan`` 校验三个注册表是否覆盖计划中所有查询；若有缺失
    立即抛 ``RuntimeError``（消息逐条列出 ``plan[i]: ...``），否则
    保存计划并可用 ``calculate(i)``/``calculate_all()`` 按需收缩。

    Parameters
    ----------
    operator_groups : list of tuple
        Same as ``run_wick_analysis``（每组 2/3 元组算符 token 列表）。
    peram_registry, v_registry, gamma_registry : Registry
        Data registries with registered arrays（peram/V/γ 注册表）。
    Cpt : str, default ``'2pt'``
        ``'2pt'``、``'3pt'``、``'4pt'``（透传 Wick 分析）。
    use_equivalence : bool, default False
        Merge equivalent diagrams（等价图合并）。
    Pindex, Vindex, Gindex : list of str, optional
        External index prefixes（外部指标前缀）。
    ignore_dis : bool, default True
        跳过断开图。
    verbose : bool, default True
        Print analysis details（并打印注册校验成功提示，仅在本次未命中
        计划缓存时打印 "✓ All registrations validated"）。
    max_detail : int, default 3
        Max diagrams to show per group。
    Projection : bool, default False
        Enable spin projection（也可传字符串作为前缀；保存到
        ``self._projection`` 供 ``calculate`` 使用）。
    optimize : str, default ``'auto'``
        Einsum optimization strategy（保存到 ``self._optimize``）。
    Oindex : str, optional
        Explicit output uppercase indices。

    Attributes
    ----------
    plan : list
        ``run_wick_analysis`` 返回的计划（引用，可能是缓存对象）。
    missing : list
        构造期 ``validate_plan`` 结果；成功时为空列表。

    Methods
    -------
    calculate(index)
        Contract one diagram from the plan（越界抛 IndexError）。
    calculate_all()
        Contract all diagrams and sum（从 int 0 起累加；空计划返回 0）。
    __len__()
        Number of unique diagrams in the plan（计划项数）。
    __getitem__(index)
        返回原始计划项 list[index]。

    Raises
    ------
    RuntimeError
        注册校验发现缺失条目（``self.missing`` 非空）时构造失败。
    IndexError
        ``calculate`` 的 index 不在 ``[0, len(plan))``。
    """

    def __init__(self, operator_groups, *,
                 peram_registry, v_registry, gamma_registry,
                 Cpt='2pt',
                 Pindex=None, Vindex=None, Gindex=None,
                 use_equivalence=False,
                 ignore_dis=True,
                 verbose=True,
                 max_detail=3,
                 Projection=False,
                 optimize='auto',
                 Oindex=None):
        """构造计算器：分析计划并校验注册表完整性（详见类文档）。

        Parameters
        ----------
        operator_groups : list of tuple
            每组 sink/source(/current) 算符 token 列表；传给
            ``run_wick_analysis``。
        peram_registry, v_registry, gamma_registry : Registry
            已注册数据的三个注册表；构造时只做存在性校验（不读取张量
            内容），实际张量在 ``calculate`` 时解析。
        Cpt, Pindex, Vindex, Gindex, use_equivalence, ignore_dis, verbose,
        max_detail, Projection, optimize, Oindex
            分析/执行选项，含义同 ``run_wick_analysis``；``Projection``
            与 ``optimize`` 保存到实例供每次 ``calculate`` 使用。

        Raises
        ------
        RuntimeError
            ``validate_plan`` 发现缺失注册项（逐项列出 ``plan[i]: ...``）。
        """
        self._peram_registry = peram_registry
        self._v_registry = v_registry
        self._gamma_registry = gamma_registry
        self._projection = Projection
        self._optimize = optimize

        # 先记录命中前缓存状态，用于决定是否打印“注册校验成功”提示。
        _cache_key = _plan_cache_key(operator_groups, Cpt,
                                     Pindex, Vindex, Gindex,
                                     use_equivalence, ignore_dis,
                                     Projection, Oindex)
        _is_cached = _cache_key in _plan_cache

        self.plan = run_wick_analysis(
            operator_groups,
            Cpt=Cpt,
            Pindex=Pindex, Vindex=Vindex, Gindex=Gindex,
            use_equivalence=use_equivalence,
            ignore_dis=ignore_dis,
            verbose=verbose, max_detail=max_detail,
            Projection=Projection,
            Oindex=Oindex,
        )

        # 即使计划来自缓存，也必须针对当前 registries 做完整性校验。
        self.missing = validate_plan(
            self.plan,
            peram_registry=peram_registry,
            v_registry=v_registry,
            gamma_registry=gamma_registry,
        )
        if self.missing:
            msg = '\n'.join(f'  plan[{i}]: {m}' for i, m in self.missing)
            raise RuntimeError(f'Registration validation failed ({len(self.missing)} missing):\n{msg}')
        elif verbose and not _is_cached:
            _log('✓ All registrations validated')

    def calculate(self, index):
        """收缩计划中的第 ``index`` 张图（等价类计划项）。

        Parameters
        ----------
        index : int
            计划索引；必须满足 ``0 <= index < len(self.plan)``。

        Returns
        -------
        ndarray or complex
            ``calculate_contraction`` 的加权结果（数组或零标量）。

        Raises
        ------
        IndexError
            ``index`` 越界（负数或 ≥ 计划项数）。
        """
        if index < 0 or index >= len(self.plan):
            raise IndexError(f'index={index} out of range [0, {len(self.plan)})')
        return calculate_contraction(
            self.plan[index],
            peram_registry=self._peram_registry,
            v_registry=self._v_registry,
            gamma_registry=self._gamma_registry,
            optimize=self._optimize,
            Projection=self._projection,
        )

    def calculate_all(self):
        """收缩计划中所有图并累加（总关联函数）。

        逐项调用 ``calculate(i)``：若结果是 Python ``int/complex/float``
        且为 0 则不加（避免不必要的类型运算），非零标量或数组直接
        ``total = total + result``。初值 ``total = 0``（空计划返回整数
        0）；最终 dtype/后端由第一个非零数组结果决定。

        Returns
        -------
        ndarray-like or complex
            Total correlation function (sum of all diagrams × coefficients).
        """
        total = 0
        for i in range(len(self.plan)):
            result = self.calculate(i)
            if isinstance(result, (int, complex, float)):
                if result != 0:
                    total = total + result
            else:
                total = total + result
        return total

    def __len__(self):
        """返回计划项数（唯一/代表图数量）。"""
        return len(self.plan)

    def __getitem__(self, index):
        """返回 ``self.plan[index]`` 原始计划项（不拷贝）。"""
        return self.plan[index]


# ═══════════════════════════════════════════════════════════════════
# 收缩路径 FLOPs 诊断（整合 lqcddb dynamic._analyze_contraction_path）
# ═══════════════════════════════════════════════════════════════════

def _format_cost(n):
    """把 MAC/FLOP 数格式化为人类可读短串（照抄 dynamic._format_cost）。

    分级规则：≥1e15 用 ``Decimal(n)`` 的 ``'.3e'`` 科学计数（保留 3 位
    小数）；≥1e12 后缀 ``T``（1e12）；≥1e9 ``G``；≥1e6 ``M``；≥1e3
    ``K``（均保留 2 位小数）；更小直接 ``f'{n:.0f}'``（四舍五入到整数）。
    首先 ``int(n)``，因此浮点/NumPy 标量会被截断为整数再格式化。
    """
    from decimal import Decimal
    n = int(n)
    if n >= 1e15:
        return f"{format(Decimal(n), '.3e')}"
    elif n >= 1e12:
        return f'{n / 1e12:.2f}T'
    elif n >= 1e9:
        return f'{n / 1e9:.2f}G'
    elif n >= 1e6:
        return f'{n / 1e6:.2f}M'
    elif n >= 1e3:
        return f'{n / 1e3:.2f}K'
    else:
        return f'{n:.0f}'


def _analyze_contraction_path(einsum_str, shapes, optimize='auto'):
    """诊断收缩路径的朴素/优化 FLOPs 与最大中间张量（照抄 dynamic 同名函数）。

    使用 ``opt_einsum.contract_path``（缺失时尝试 ``pyqcd.einsum``
    的 ``contract_path``）对**零内存占位符**做路径分析：
    * 占位符为 ``np.broadcast_to(np.empty((), float64), s)``（每个
      形状一个零步长广播视图，不实际分配元素数组）；
    * **朴素路径**：强制左到右顺序配对 ``optimize=[(0,1)]*(n-1)``，
      得 ``naive_info.opt_cost``（整数，记为 naive_flops）；
    * **优化路径**：按 ``optimize`` 参数决定候选策略：字符串 → 只试
      该字符串；``optimize is True`` → 依次试
      ``['auto','greedy','optimal','dp']``；list → 逐项尝试；其他 →
      ``['auto']``。对每个候选调用 ``contract_path``，以
      ``(opt_cost, largest_intermediate)`` 字典序最小者为最优，记录
      其 ``opt_cost``/``largest_intermediate`` 与策略名；
    * 输出 ``li_bytes = largest_intermediate × 16``（按 complex128
      元素 16 字节估算，仅诊断相对量）；``speedup = naive_flops /
      max(opt_flops, 1)``。

    Returns:
        (naive_flops, opt_flops, speedup, largest_intermediate_bytes,
         opt_name)；失败返回 (0, 0, 1.0, 0, 'N/A')。
        （对原版的唯一偏离：opt_einsum 缺失时亦返回该兜底而非 ImportError。）

    Notes
    -----
    * 若 ``len(shapes) < 2`` 直接返回兜底 5 元组（无收缩可分析）。
    * 朴素路径失败时 ``naive_flops=0`` 并记日志，仍继续优化候选；
      所有候选失败或 ``best_path_info is None`` 时返回
      ``(naive_flops, 0, 1.0, 0, 'N/A')``（保留朴素值）。
    * 该函数只做诊断/日志展示（供 ``run_wick_analysis`` 的 verbose
      cost_note 使用），不返回或改变实际 einsum 执行路径；也不缓存
      结果。
    """
    try:
        try:
            from opt_einsum import contract_path
        except ImportError:
            from ..einsum import contract_path
    except ImportError as _e:
        _log(f'    [FLOP分析] opt_einsum 不可用: {_e}')
        return 0, 0, 1.0, 0, 'N/A'
    import numpy as np

    n = len(shapes)
    if n < 2:
        return 0, 0, 1.0, 0, 'N/A'

    # 零步长广播占位符：只携带 shape/dtype，不分配实际元素内存。
    placeholders = [
        np.broadcast_to(np.empty((), dtype=np.float64), s)
        for s in shapes
    ]

    try:
        # 朴素顺序路径：连续 (0,1) 配对即从左到右折叠。
        _, naive_info = contract_path(
            einsum_str, *placeholders,
            optimize=[(0, 1)] * (n - 1))
        naive_flops = int(naive_info.opt_cost)
    except Exception as _e:
        _log(f'    [FLOP naive path 失败] {type(_e).__name__}: {_e}')
        naive_flops = 0

    # 候选优化策略列表（字符串/True/list/其他）。
    if isinstance(optimize, str):
        candidate_opts = [optimize]
    elif optimize is True:
        candidate_opts = ['auto', 'greedy', 'optimal', 'dp']
    elif isinstance(optimize, list):
        candidate_opts = optimize
    else:
        candidate_opts = ['auto']

    best_path_info = None
    best_cost = (float('inf'), float('inf'))
    best_opt_name = 'N/A'

    for opt in candidate_opts:
        try:
            _, path_info = contract_path(
                einsum_str, *placeholders, optimize=opt)
            # 先比 opt_cost，再比 largest_intermediate；更小者胜出。
            cost = (int(path_info.opt_cost),
                    int(path_info.largest_intermediate))
            if cost < best_cost:
                best_cost = cost
                best_path_info = path_info
                best_opt_name = opt
        except Exception as _e:
            _log(f'    [FLOP optimize={opt} 失败] {type(_e).__name__}: {_e}')
            continue

    if best_path_info is None:
        return naive_flops, 0, 1.0, 0, 'N/A'

    opt_flops = int(best_path_info.opt_cost)
    largest_intermediate = int(best_path_info.largest_intermediate)
    speedup = naive_flops / max(opt_flops, 1)
    li_bytes = largest_intermediate * 16   # complex128

    return naive_flops, opt_flops, speedup, li_bytes, best_opt_name
