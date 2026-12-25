"""收缩成本顾问核心：解析 einsum 下标并估算 FLOPs/访存/缓存惩罚。

模块定位
--------
本模块是 ``pyqcd.contraction`` 的轻量性能模型子集，照抄
``refer/sush/lqcddb contraction/contractadviser.py`` 的**成本模型层**：
``HardwareSpec``（硬件峰值/带宽/缓存规格）、``ParsedContraction``（下标
解析结果）、``parse_subscript``（opt_einsum 风格下标解析）、
``ContractionCost``（成本结果）、``_estimate_cost_simple``（≤2 输入的
闭式估算）、``_estimate_cost_via_opt_einsum``（>2 输入经 opt_einsum
路径估算）、``estimate_cost``（综合入口 + 缓存抖动惩罚）及两个缓存
惩罚指数常量。

**未移植（登记）**：``SlicingSuggestion``/``UpsizingSuggestion``/
``BandwidthAnalysis``/``analyze_bandwidth``/``quick_check``/
``printGPUinfo``（Roofline 瓶颈判定与张量切分建议层）。本模块只做
解析与代价估算，不自动改写 einsum 或调度任务。

物理/数学背景与约定
-------------------
* **einsum 下标**：借鉴 opt_einsum 语法 ``"ij,jk->ik"``；输入以逗号
  分隔，``->`` 后为输出下标；省略 ``->`` 时按 Einstein 求和约定把
  恰好出现一次的指标按字母排序作为输出（与
  ``Counter`` + ``sorted`` 实现一致）。支持 ``'...'`` 省略号占位，
  按对应 shape 的维度数展开为内部占位符 ``'⋯'``（哨兵，不进入
  ``index_size`` 也不参与冲突检查；多于一个 ``'...'``/维度不足时
  代码未显式校验，可能产生负展开长度）。
* **收缩代价模型**：对输入张量形状，``contracted_size`` 为所有被
  求和指标（不在输出）大小之积，``output_size`` 为所有自由指标
  大小之积；解释器估算 ``total_flops = flops_per_madd × output_size
  × contracted_size``（``flops_per_madd=2`` 把一次乘加计为 2 FLOPs，
  这是默认值；输出 dtype 的字节数由调用方传 ``dtype_bytes``，默认 4
  即 fp32 大小）。简单模型假设一次把所有输入读入并写出输出：
  ``read = Σ_i ∏ shape_i × dtype_bytes``，
  ``write = output_size × dtype_bytes``，``peak_working = read + write``。
* **多输入（>2）模型**：优先调用 ``opt_einsum.contract_path``
  （缺省时回退到 ``pyqcd.einsum`` 提供的同名接口）得到最优/指定
  ``optimize`` 的路径信息：``opt_cost``（以乘法次数计）、
  ``size_list``（各中间/最终张量元素数）、``largest_intermediate``。
  代码把 ``size_list`` 求和视为总中间元素、末项视为输出（因此中间
  写字节 = ``(Σ size_list − size_list[-1]) × dtype_bytes``），读取按
  输入元素 + 中间元素计；峰值工作集按输入元素 + 最大中间元素计。
  若 opt_einsum 导入/路径计算失败，回退 ``_estimate_cost_simple``。
* **缓存惩罚（cache penalty）**：当提供 ``hw`` 且 ``hw.l2_cache_bytes
  > 0`` 时，若 ``peak_working_bytes > l2``，令
  ``cache_ratio = peak_working_bytes / l2_cache_bytes``，
  ``cache_penalty = cache_ratio ** exponent``；指数对 ≤2 输入取
  ``_CACHE_PENALTY_EXPONENT_SIMPLE = 0.25``，对 >2 输入取
  ``_CACHE_PENALTY_EXPONENT_MULTI = 0.40``。有效访存字节数 =
  ``(read + write + intermediate_write) × cache_penalty``（注意代码
  对读、写分别乘同一惩罚后相加），有效算术强度
  ``arithmetic_intensity = total_flops / effective_bytes``（分母 0
  时为 inf）；``ideal_arithmetic_intensity`` 则不计缓存惩罚。
* **硬件规格**：``HardwareSpec`` 存储 fp16/fp32/fp64 峰值算力
  （通常 FLOP/s）、显存带宽（GB/s）、总内存/ L2 字节数及效率因子；
  ``peak_compute``/``effective_compute``/``effective_bandwidth``
  提供按 dtype 选择峰值与效率折算。注意当前 ``estimate_cost`` 只
  使用 ``hw.l2_cache_bytes``；峰值/带宽/效率方法供外部 Roofline
  分析使用，不参与本函数返回值。
* **回归/缓存**：本模块无全局可变状态；下标解析与估价均为纯函数
  （除可选依赖 opt_einsum 的内部缓存外），可重复调用。

公开 API 一览
-------------
==============================  ==========================================
名称                            职责
==============================  ==========================================
``HardwareSpec``                硬件规格 dataclass（峰值/带宽/缓存/效率）
``ParsedContraction``           解析后的下标/形状/自由与缩并指标
``parse_subscript(subscript, shapes)``
                                解析 explicit/implicit/省略号下标
``ContractionCost``             估价结果 dataclass（FLOPs/字节/强度/惩罚）
``estimate_cost(parsed, hw=None, dtype_bytes=4, flops_per_madd=2, optimize='auto')``
                                综合估价入口（含缓存惩罚）
==============================  ==========================================

内部/私有辅助
-------------
``_estimate_cost_simple``（简单估价 5 元组）、
``_estimate_cost_via_opt_einsum``（路径估价 5 元组）、
``_DTYPE_TABLE``（dtype → 计算类/字节数，供 HardwareSpec 峰值选择）。

数据流与上下游
--------------
* 上游：标准库 ``dataclasses``/``typing``、``numpy``（仅类型/乘除算术），
  可选 ``opt_einsum`` 或 ``pyqcd.einsum``（仅在 >2 输入估价时）；不
  import ``refer``。
* 下游：本模块目前独立于 ``_dynamic`` 的计划主流程（``_dynamic`` 有
  自己的轻量 ``_analyze_contraction_path`` 诊断）；测试/契约或性能
  分析脚本直接 import 本模块做成本估算。它不执行任何张量运算、
  不修改收缩计划。
* 数据流：einsum 字符串 + shapes → ``ParsedContraction`` →
  ``estimate_cost(..., HardwareSpec)`` → ``ContractionCost`` 数值报告。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.contraction._contract_adviser import (
        HardwareSpec, parse_subscript, estimate_cost,
    )
    hw = HardwareSpec(name="gpu", l2_cache_bytes=4 * 1024**2)
    parsed = parse_subscript("abc,cd->abd",
                             [(4, 4, 4), (4, 4)])
    cost = estimate_cost(parsed, hw, dtype_bytes=16, flops_per_madd=2)
    print(cost.total_flops, cost.arithmetic_intensity, cost.cache_penalty)

注意事项/边界
--------------
1. 省略 ``->`` 时要求至少有一个只出现一次的指标；若所有指标都出现
   多次抛 ``ValueError``（提示显式 ``->``）。省略号展开在实现中不
   校验展开数与 ``...`` 唯一性，调用方应传规范下标。
2. ``parse_subscript`` 的 explicit 输出不检查输出指标是否存在于输入
   （未知名不会进入 ``free_indices``/``contracted_indices``，导致的
   ``output_size`` 可能不完整）；``batch_indices`` 字段始终为空 dict
   （为未来扩展保留）。
3. ``estimate_cost`` 不读取 ``HardwareSpec`` 的峰值/带宽字段，只读
   ``l2_cache_bytes``；若需 Roofline 判定请另外调用
   ``hw.effective_compute``/``effective_bandwidth`` 并结合成本。
4. 所有字节数/元素数默认以“元素 × dtype_bytes”估算；性能分析时应
   显式传真实 dtype 字节（如 complex128=16），不要把默认 4 当复合
   精度。
5. 大张量时整数可能溢出固定宽度环境；Python int 通常无界，但若
   shapes 为 numpy 整数，中间量可能是 numpy 标量（返回值字段通常为
   int 或 numpy 整数；dataclass 未强制转换）。本模块不分配张量内存，
   仅算数字。
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ---- 常量（照抄）----
# 缓存抖动指数：≤2 输入用 0.25，>2 输入用 0.40；cache_penalty = ratio**exponent。
_CACHE_PENALTY_EXPONENT_SIMPLE = 0.25
_CACHE_PENALTY_EXPONENT_MULTI = 0.40

# dtype → (峰值计算类别, 元素字节数) 查表：complex64 复用 fp32 峰值但占 8 字节，
# complex128 复用 fp64 峰值且占 16 字节。
_DTYPE_TABLE = {
    'float16': {'compute_class': 'fp16', 'bytes': 2},
    'float32': {'compute_class': 'fp32', 'bytes': 4},
    'float64': {'compute_class': 'fp64', 'bytes': 8},
    'complex64': {'compute_class': 'fp32', 'bytes': 8},
    'complex128': {'compute_class': 'fp64', 'bytes': 16},
}


@dataclass
class HardwareSpec:
    """硬件规格：存储各精度峰值算力/内存带宽/缓存与效率因子。

    所有字段都有默认值（数值型默认 0.0/0，效率默认 1.0），因此可只
    提供本题关心的字段（如只设 ``l2_cache_bytes`` 供 ``estimate_cost``
    缓存惩罚使用）。各字段含义：

    Attributes
    ----------
    name : str
        硬件名称标签（仅记录/展示，不参与计算）。
    peak_fp16, peak_fp32, peak_fp64 : float
        各精度峰值算力（通常 FLOP/s；默认 0.0）。
    memory_bandwidth_gbs : float
        显存/内存峰值带宽（GB/s，默认 0.0）。
    total_memory_bytes : int
        总内存/显存字节数（默认 0）。
    l2_cache_bytes : int
        L2 缓存字节数（默认 0；``estimate_cost`` 仅用此字段判定
        是否触发 cache penalty）。
    compute_efficiency : float
        算力效率因子（默认 1.0）。
    memory_efficiency : float
        带宽效率因子（默认 1.0）。
    complex_compute_eff : float
        复数运算相对实数的效率因子（默认 1.0；仅对 dtype 含
        ``'complex'`` 时在 ``effective_compute`` 中额外相乘）。

    Notes
    -----
    dataclass 不做字段验证（负数/未知 dtype 由调用方负责）。``bytes``
    查表字段存在但本类方法未使用；``estimate_cost`` 接收显式
    ``dtype_bytes`` 参数而不是查表（默认 4）。
    """
    name: str
    peak_fp16: float = 0.0
    peak_fp32: float = 0.0
    peak_fp64: float = 0.0
    memory_bandwidth_gbs: float = 0.0
    total_memory_bytes: int = 0
    l2_cache_bytes: int = 0
    compute_efficiency: float = 1.0
    memory_efficiency: float = 1.0
    complex_compute_eff: float = 1.0

    def peak_compute(self, dtype: str) -> float:
        """按 dtype 字符串查 ``_DTYPE_TABLE`` 返回对应峰值算力字段。

        ``float16→peak_fp16``、``float32/complex64→peak_fp32``、
        ``float64/complex128→peak_fp64``。未知 dtype 会因
        ``_DTYPE_TABLE[dtype]`` 抛 ``KeyError``。

        Parameters
        ----------
        dtype : str
            ``_DTYPE_TABLE`` 的键（如 ``'float32'``、``'complex128'``）。

        Returns
        -------
        float
            对应峰值算力（字段单位同构造 HardwareSpec；通常 FLOP/s）。

        Raises
        ------
        KeyError
            dtype 不在 ``_DTYPE_TABLE``。
        """
        compute_class = _DTYPE_TABLE[dtype]['compute_class']
        return getattr(self, f'peak_{compute_class}')

    def effective_compute(self, dtype: str) -> float:
        """返回考虑效率因子后的有效算力：峰值 × compute_efficiency，
        若 dtype 名含 ``'complex'`` 再乘 ``complex_compute_eff``。

        Parameters
        ----------
        dtype : str
            精度名（须在 ``_DTYPE_TABLE``）。

        Returns
        -------
        float
            ``peak_compute(dtype)·compute_efficiency·[complex_compute_eff]``。

        Raises
        ------
        KeyError
            dtype 未知。
        """
        base_eff = self.peak_compute(dtype) * self.compute_efficiency
        if 'complex' in dtype:
            base_eff *= self.complex_compute_eff
        return base_eff

    def effective_bandwidth(self) -> float:
        """返回考虑效率后的有效带宽：memory_bandwidth_gbs × memory_efficiency。

        Returns
        -------
        float
            有效带宽（GB/s 乘以无量纲效率因子）。
        """
        return self.memory_bandwidth_gbs * self.memory_efficiency


@dataclass
class ParsedContraction:
    """解析后的 einsum 收缩结构（下标、形状与指标分类）。

    由 ``parse_subscript`` 构造；下标字符串保存在 ``subscript``，输入
    子串为 ``input_subs``，输出子串为 ``output_subs``；``index_size``
    记录每个非省略号指标字符的大小；``free_indices`` 为输出中出现的
    指标及其大小；``contracted_indices`` 为被求和（不在输出）的指标
    及其大小；``batch_indices`` 保留给未来批量轴分类（目前总为空
    dict）。``n_inputs``/``n_free``/``n_contracted`` 为对应数量只读
    属性。
    """
    subscript: str
    input_subs: List[str]
    output_subs: str
    shapes: List[Tuple[int, ...]]
    index_size: Dict[str, int]
    free_indices: Dict[str, int]
    contracted_indices: Dict[str, int]
    batch_indices: Dict[str, int] = field(default_factory=dict)

    @property
    def n_inputs(self) -> int:
        """输入张量个数（= ``len(input_subs)``）；1 表示一元 einsum。"""
        return len(self.input_subs)

    @property
    def n_free(self) -> int:
        """自由（输出）指标个数（= ``len(free_indices)``）。"""
        return len(self.free_indices)

    @property
    def n_contracted(self) -> int:
        """被求和（缩并）指标个数（= ``len(contracted_indices)``）。"""
        return len(self.contracted_indices)


def parse_subscript(subscript: str,
                    shapes: List[Tuple[int, ...]]) -> ParsedContraction:
    """解析 opt_einsum 风格下标（显式/隐式/省略号），照抄参照。

    行为细节：
    * 若含 ``'->'``：输入部分在前、输出部分在后；否则 ``output_part=None``
      并按“只出现一次的指标按字母排序”自动推导输出（与 numpy/opt_einsum
      的隐式输出约定一致；全指标均出现多次时抛 ``ValueError``）。
    * 输入子串按逗号分割并 ``strip()``；个数必须等于 ``shapes`` 个数，
      否则 ``ValueError("输入数量不匹配...")``。
    * 对每个输入子串：若含 ``'...'``，按 ``n_ellipsis = len(shape) −
      (len(sub) − 3)`` 把 ``...`` 替换为 ``'⋯'`` 重复串（``−3`` 假定
      恰一个三字符省略号；实现不校验 n_ellipsis 非负和多省略号）；否则
      要求下标字符数等于该 shape 维度数，否则抛 ``ValueError("指标
      数量与形状维度不匹配...")``。
    * 逐指标字符记录大小：若同一指标在别处已记录不同大小，抛
      ``ValueError("指标 'x' 大小不一致...")``；占位符 ``'⋯'`` 跳过。
    * 自由/缩并指标：输出中出现的指标进 ``free_indices``，其他
      ``index_size`` 指标进 ``contracted_indices``；``batch_indices``
      恒为 ``{}``。显式输出不校验输出字符是否在输入集合中。

    Parameters
    ----------
    subscript : str
        einsum 下标字符串，例如 ``"ij,jk->ik"``、``"ij,jk"``（隐式）、
        ``"...ij,...jk->...ik"``（省略号）。
    shapes : list of tuple of int
        各输入张量的形状，顺序与逗号分隔的输入子串一一对应。

    Returns
    -------
    ParsedContraction
        解析结果（原始 ``subscript`` 原样保存于字段）。

    Raises
    ------
    ValueError
        输入个数与 shapes 不匹配、无省略号时下标长度与 shape 维数不等、
        同一指标大小冲突、或隐式输出无法推导（没有只出现一次的指标）。
    """
    if '->' in subscript:
        inputs_part, output_part = subscript.split('->')
    else:
        inputs_part = subscript
        output_part = None

    input_subs = [s_.strip() for s_ in inputs_part.split(',')]
    if len(input_subs) != len(shapes):
        raise ValueError(
            f"输入数量不匹配: 下标有 {len(input_subs)} 个输入, "
            f"但提供了 {len(shapes)} 个形状")

    index_size: Dict[str, int] = {}
    for sub, shape in zip(input_subs, shapes):
        if '...' in sub:
            # 展开省略号：去掉 3 字符 '...' 后剩余显式字符数，差值即省略维数。
            n_ellipsis = len(shape) - (len(sub) - 3)
            sub_expanded = sub.replace('...', '⋯' * n_ellipsis)
        else:
            sub_expanded = sub
            if len(sub_expanded) != len(shape):
                raise ValueError(
                    f"指标数量与形状维度不匹配: '{sub}' 有 {len(sub)} 个指标, "
                    f"但形状是 {shape} ({len(shape)} 维)")

        # 逐维记录指标大小；'⋯' 是省略维占位符，不参与大小冲突检查。
        for idx_char, size in zip(sub_expanded, shape):
            if idx_char == '⋯':
                continue
            if idx_char in index_size:
                if index_size[idx_char] != size:
                    raise ValueError(
                        f"指标 '{idx_char}' 大小不一致: "
                        f"{index_size[idx_char]} vs {size}")
            else:
                index_size[idx_char] = size

    if output_part is None:
        from collections import Counter
        all_indices = ''.join(input_subs)
        counter = Counter(all_indices.replace(',', '').replace(' ', ''))
        output_part = ''.join(sorted(
            c for c, count in counter.items() if count == 1))
        if not output_part:
            raise ValueError("无法自动推断输出指标: 所有指标都出现了多次。"
                             "请使用 '->' 显式指定输出。")

    all_input_indices = set()
    for sub in input_subs:
        all_input_indices.update(sub)
    output_indices = set(output_part)

    # 输出指标为自由指标；其余为缩并（求和）指标。
    free_indices = {idx: sz for idx, sz in index_size.items()
                    if idx in output_indices}
    contracted_indices = {idx: sz for idx, sz in index_size.items()
                          if idx not in output_indices}

    return ParsedContraction(
        subscript=subscript, input_subs=input_subs,
        output_subs=output_part, shapes=shapes, index_size=index_size,
        free_indices=free_indices, contracted_indices=contracted_indices,
        batch_indices={})


@dataclass
class ContractionCost:
    """单次张量收缩的代价估算结果（FLOPs、访存字节与算术强度）。

    字段含义（单位与约定见 ``estimate_cost``）：
    ``total_flops``：估算的总浮点运算量（乘法次数 × flops_per_madd）；
    ``total_read_bytes`` / ``total_write_bytes``：理想读取/写出字节数
    （不含缓存惩罚；多输入路径的读取含中间张量元素）；``
    intermediate_write_bytes``：多输入路径的中间张量写字节（简单模型
    为 0）；``peak_working_bytes``：峰值工作集字节（输入+输出或输入+
    最大中间）；``arithmetic_intensity``：有效算术强度（FLOPs / 含
    缓存惩罚后的有效字节）；``ideal_arithmetic_intensity``：无缓存
    惩罚的 FLOPs / (读+写+中间写)；``output_size``：输出元素数；
    ``cache_penalty``：缓存抖动惩罚因子（≥1；未触发为 1.0）。
    """
    total_flops: int
    total_read_bytes: int
    total_write_bytes: int
    arithmetic_intensity: float
    ideal_arithmetic_intensity: float
    output_size: int
    cache_penalty: float
    intermediate_write_bytes: int = 0
    peak_working_bytes: int = 0


def _estimate_cost_simple(parsed: ParsedContraction, dtype_bytes: int,
                          flops_per_madd: int):
    """简单（单步、无中间张量）收缩代价模型，返回 5 元组。

    计算：
    * ``contracted_size = ∏ contracted_indices.values()``；
    * ``output_size = ∏ free_indices.values()``；
    * ``total_input_elements = Σ_i ∏ shape_i``（标量 shape 空积为 1）；
    * ``total_flops = flops_per_madd × output_size × contracted_size``；
    * 读字节 = 总输入元素 × dtype_bytes；写字节 = output_size ×
      dtype_bytes；峰值工作集 = 读 + 写；中间写字节 = 0。

    返回 ``(total_flops, total_read_bytes, total_write_bytes,
    peak_working_bytes, 0)``。用于 ≤2 输入或 opt_einsum 不可用回退。
    """
    contracted_size = 1
    for size in parsed.contracted_indices.values():
        contracted_size *= size
    output_size = 1
    for size in parsed.free_indices.values():
        output_size *= size
    total_input_elements = sum(int(np.prod(s)) if len(s) else 1
                               for s in [tuple(x) for x in parsed.shapes])
    total_flops = flops_per_madd * output_size * contracted_size
    total_read_bytes = total_input_elements * dtype_bytes
    total_write_bytes = output_size * dtype_bytes
    peak_working_bytes = total_read_bytes + total_write_bytes
    return (total_flops, total_read_bytes, total_write_bytes,
            peak_working_bytes, 0)


def _estimate_cost_via_opt_einsum(parsed: ParsedContraction,
                                  dtype_bytes: int, flops_per_madd: int,
                                  optimize: str = 'auto'):
    """经 ``opt_einsum.contract_path`` 估算多输入收缩路径代价（5 元组）。

    优先 ``import opt_einsum as oe``，缺失时回退 ``from .. import einsum
    as oe``（PyQCD 自带/适配模块）。调用
    ``oe.contract_path(parsed.subscript, *parsed.shapes, shapes=True,
    optimize=optimize)``；任何异常（含 opt_einsum 不可用/下标不支持）
    均回退 ``_estimate_cost_simple``。

    成功时：
    * ``total_flops = int(path_info.opt_cost * flops_per_madd)``
      （opt_cost 以乘法/收缩计，乘 flops_per_madd）；
    * 输入元素数同简单模型；``intermediate_elements = sum(size_list)``
      （代码将 ``size_list`` 全部项求和作为中间元素总数）；
      ``peak_intermediate = max(size_list)``（空则 0）；
    * 读字节 = (输入元素 + 中间元素) × dtype_bytes；
    * 写字节 = output_size × dtype_bytes；
    * 中间写字节 = (intermediate_elements − size_list[-1]) ×
      dtype_bytes（size_list 空则 0；把末项当作最终输出）；
    * 峰值工作集 = (输入元素 + 最大中间元素) × dtype_bytes。

    返回 ``(total_flops, total_read_bytes, total_write_bytes,
    peak_working_bytes, intermediate_write_bytes)``。
    """
    try:
        import opt_einsum as oe
    except ImportError:
        from .. import einsum as oe

    try:
        _, path_info = oe.contract_path(
            parsed.subscript, *parsed.shapes, shapes=True,
            optimize=optimize)
    except Exception:
        # 路径分析失败（下标/形状不兼容等）时退回闭式简单模型。
        return _estimate_cost_simple(parsed, dtype_bytes, flops_per_madd)

    total_flops = int(path_info.opt_cost * flops_per_madd)

    total_input_elements = sum(int(np.prod(s)) if len(s) else 1
                               for s in [tuple(x) for x in parsed.shapes])
    # size_list：路径中各中间/输出张量的元素数；求和计入读与中间写。
    intermediate_elements = sum(path_info.size_list)
    peak_intermediate = max(path_info.size_list) if path_info.size_list else 0

    total_io_elements = total_input_elements + intermediate_elements
    total_read_bytes = total_io_elements * dtype_bytes

    output_size = 1
    for size in parsed.free_indices.values():
        output_size *= size
    total_write_bytes = output_size * dtype_bytes

    intermediate_write_elements = (
        intermediate_elements - path_info.size_list[-1]
        if path_info.size_list else 0)
    intermediate_write_bytes = int(intermediate_write_elements * dtype_bytes)
    peak_working_bytes = int((total_input_elements + peak_intermediate)
                             * dtype_bytes)

    return (total_flops, total_read_bytes, total_write_bytes,
            peak_working_bytes, intermediate_write_bytes)


def estimate_cost(parsed: ParsedContraction, hw: HardwareSpec = None,
                  dtype_bytes: int = 4, flops_per_madd: int = 2,
                  optimize: str = 'auto') -> ContractionCost:
    """估算张量收缩的计算与搬运成本（照抄参照，含缓存抖动模型）。

    流程：
    1. 计算 ``output_size = ∏ free_indices.values()``；
    2. 若 ``parsed.n_inputs <= 2`` 使用 ``_estimate_cost_simple``；否则
       尝试 ``_estimate_cost_via_opt_einsum``，任何异常再回退简单模型；
    3. 计算理想数据字节（读+写+中间写）与理想算术强度
       ``ideal_ai = total_flops / ideal_data_bytes``（分母 0 → inf）；
    4. 缓存惩罚：默认 1.0；仅当 ``hw`` 提供且 ``hw.l2_cache_bytes > 0``
       且 ``peak_working_bytes > hw.l2_cache_bytes`` 时，
       ``penalty = (peak_working_bytes / l2_cache_bytes) ** exponent``，
       指数为 ``_CACHE_PENALTY_EXPONENT_SIMPLE (0.25)``（≤2 输入）或
       ``_CACHE_PENALTY_EXPONENT_MULTI (0.40)``（>2 输入）；
    5. 有效读 = 理想读 × penalty；有效写 = (写 + 中间写) × penalty；
       ``effective_ai = total_flops / effective_data_bytes``（分母 0 →
       inf）；
    6. 返回 ``ContractionCost``（``total_read_bytes``/``total_write_bytes``
       保留理想值，不乘惩罚；惩罚只体现于 ``arithmetic_intensity`` 与
       ``cache_penalty`` 字段；``intermediate_write_bytes``/
       ``peak_working_bytes`` 转 int）。

    Parameters
    ----------
    parsed : ParsedContraction
        ``parse_subscript`` 的解析结果。
    hw : HardwareSpec or None, default None
        可选硬件规格；仅 ``hw.l2_cache_bytes`` 被本函数读取以判定缓存
        惩罚（峰值算力/带宽等字段不参与返回值）。
    dtype_bytes : int, default 4
        每个张量元素的字节数（默认 4 对应 fp32；complex128 应传 16）。
    flops_per_madd : int, default 2
        每次乘加计的 FLOPs（默认 2；纯乘法可传 1）。
    optimize : str, default ``'auto'``
        传给 ``opt_einsum.contract_path`` 的路径优化策略（仅 >2 输入
        路径使用）；失败自动回退。

    Returns
    -------
    ContractionCost
        包含 FLOPs、理想/有效字节、算术强度、缓存惩罚、输出大小与峰值
        工作集字节数的结果对象。

    Raises
    ------
    通常不抛出：>2 输入路径的内部异常被捕获并回退简单模型；除非
    ``parsed`` 字段缺失/类型不可运算（AttributeError/TypeError）。
    """
    output_size = 1
    for size in parsed.free_indices.values():
        output_size *= size

    if parsed.n_inputs <= 2:
        (total_flops, ideal_read_bytes, total_write_bytes,
         peak_working_bytes, intermediate_write_bytes) = \
            _estimate_cost_simple(parsed, dtype_bytes, flops_per_madd)
    else:
        try:
            (total_flops, ideal_read_bytes, total_write_bytes,
             peak_working_bytes, intermediate_write_bytes) = \
                _estimate_cost_via_opt_einsum(parsed, dtype_bytes,
                                              flops_per_madd,
                                              optimize=optimize)
        except Exception:
            # 任何路径分析/导入/属性错误都在此回退简单模型，保证估价不中断。
            (total_flops, ideal_read_bytes, total_write_bytes,
             peak_working_bytes, intermediate_write_bytes) = \
                _estimate_cost_simple(parsed, dtype_bytes, flops_per_madd)

    # 理想数据流量（不含缓存）：读 + 写 + 中间写。
    ideal_data_bytes = (ideal_read_bytes + total_write_bytes
                        + intermediate_write_bytes)
    ideal_ai = total_flops / ideal_data_bytes if ideal_data_bytes > 0 \
        else float('inf')

    # 缓存抖动模型：峰值工作集超过 L2 时按指数放大访存字节。
    cache_penalty = 1.0
    cache_exponent = (_CACHE_PENALTY_EXPONENT_MULTI if parsed.n_inputs > 2
                      else _CACHE_PENALTY_EXPONENT_SIMPLE)
    if hw is not None and hw.l2_cache_bytes > 0:
        if peak_working_bytes > hw.l2_cache_bytes:
            cache_ratio = peak_working_bytes / hw.l2_cache_bytes
            cache_penalty = cache_ratio ** cache_exponent

    # 有效访存 = 理想流量 × penalty（读与写分别乘同一因子后相加）。
    effective_read_bytes = ideal_read_bytes * cache_penalty
    effective_write_bytes = (total_write_bytes
                             + intermediate_write_bytes) * cache_penalty
    effective_data_bytes = effective_read_bytes + effective_write_bytes
    effective_ai = total_flops / effective_data_bytes \
        if effective_data_bytes > 0 else float('inf')

    return ContractionCost(
        total_flops=total_flops,
        total_read_bytes=ideal_read_bytes,
        total_write_bytes=total_write_bytes,
        intermediate_write_bytes=int(intermediate_write_bytes),
        arithmetic_intensity=effective_ai,
        ideal_arithmetic_intensity=ideal_ai,
        output_size=output_size,
        cache_penalty=cache_penalty,
        peak_working_bytes=int(peak_working_bytes),
    )

