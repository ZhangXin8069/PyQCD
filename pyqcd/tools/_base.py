"""
Base Utility Functions
======================

Core utilities used throughout the pipeline:
- ``cached_contract``: LRU-cached einsum with opt_einsum fallback
- ``ArraySlicer``: Multi-dimensional array slicing with assignment
- ``levi_civita_tensor``: Levi-Civita symbol in N dimensions
- ``creat_mom_list``: Generate momentum lists for given Q² shells

Adapted from lqcddb base/base_functions.py.

中文说明（模块级）
------------------
1. 模块定位
   ``pyqcd.tools._base`` 提供跨子包复用的基础数值/数组工具：带全局编译表达式
   缓存的 einsum（``cached_contract``）、多维按索引切片/赋值（``ArraySlicer``）、
   Levi-Civita 全反对称张量（``levi_civita_tensor``）、格点动量壳层枚举
   （``creat_mom_list``），以及测试/缓存清理与元信息辅助
   （``clear_cache``、``get_cache_keys``）。不包含格点物理算符本身。

2. 背景与算法/约定
   - 收缩缓存：``_expr_cache`` 是模块级 dict，键为
     ``(einsum_str, tuple(input_shapes), opt_key)``，值为
     ``opt_einsum.contract_expression``；同一组下标+形状+优化策略的后续调用
     直接执行已编译表达式，避免重复寻路。torch 张量绕过 opt_einsum 直接走
     ``backend.einsum``（由 torch 自身优化）。
   - 冷路径寻路：``optimize`` 可为字符串、``True``（尝试 ``_AUTO_OPTIMIZERS =
     ('auto','greedy','optimal','dp')`` 并取 (FLOPs, 最大中间张量) 字典序最小者）
     或 list/tuple；先用 ``contract_path`` 评优，再用 ``contract_expression``
     编译；寻路用 numpy 零拷贝 broadcast 占位（``np_broadcast_view``），因为
     cupy 数组不能直接参与 numpy 版 path 评分，且占位不复制真实数据。
   - 形状校验：冷路径先 ``_validate_einsum_shapes`` 检查下标数量与张量 ndim
     匹配（含 ``...`` 时跳过严格 ndim 检查），错误信息可读。
   - ``ArraySlicer``：``slice`` 逐维用 ``take(axis=)`` 选索引；``assign`` 用基本
     索引（slices/整数/数组）写入；``get_slices`` 构造 ``np.ix_`` 网格支持
     负维号、int/list/ndarray/range/slice 语义；``keep_dims`` 用参考实现的
     广播 reshape 规则。输入数组不复制，赋值原地修改。
   - ``levi_civita_tensor(ndim=3)``：枚举所有排列，奇偶性（逆序数奇偶）决定
     ±1，其余位置 0；返回当前后端数组（float dtype，由 asarray 转换）。
   - ``creat_mom_list``：对每个输入动量（长度为 3 的 [pz,py,px] 或扁平列表/
     ndarray），在 [min,max] 立方枚举所有格点，再对所有非零分量做 ± 符号展开；
     ``fix_Q2=True`` 仅保留 sum(x²)==Q² 的点（Q² 由输入动量计算），
     ``only_g0=True`` 仅保留全分量 >=0 的点；最后 ``sorted``。
   - 后端：模块顶层通过 ``get_backend()`` 动态取后端；``ArraySlicer`` 内部
     对非 cupy 输入强制用 numpy ``take`` 避免后端/数组类型混杂。

3. 主要公开 API 一览
   - ``cached_contract(einsum_str, *tensors, optimize='auto') -> ndarray``：
     缓存编译表达式的 einsum 收缩。
   - ``clear_cache() -> None``：清空 ``_expr_cache``。
   - ``get_cache_keys() -> list``：返回当前缓存键列表（对照 sush 接口）。
   - ``np_broadcast_view(shape, dtype)``：构建零拷贝 numpy 广播视图（内部占位）。
   - ``ArraySlicer(arr)``：多维数组读/写切片封装；方法 ``slice``、``assign``、
     ``get_slices``、``get_slice_shape``、``get_info``。
   - ``levi_civita_tensor(ndim=3)``：N 维 Levi-Civita 符号张量。
   - ``creat_mom_list(Mom=None, fix_Q2=False, only_g0=False)``：格点动量枚举。

4. 数据流 / 上下游
   由 ``pyqcd.tools.__init__`` re-export；被 ``pyqcd.contraction``（动态收缩
   计划/缓存表达式）、``pyqcd.vertex``/``pyqcd.analysis``（数组切片）以及
   ``pyqcd.testing`` 契约测试调用。``_expr_cache`` 是进程级全局状态，需在
   计划变更后 ``clear_cache()``。本模块不读写文件。

5. 最小使用示例
   ::

       import numpy as np
       from pyqcd.tools import cached_contract, ArraySlicer, creat_mom_list
       a = np.arange(6.0).reshape(2, 3)
       b = np.arange(12.0).reshape(3, 4)
       c = cached_contract('ij,jk->ik', a, b)
       s = ArraySlicer(np.zeros((3, 4)))
       s.assign(dims=[0], indices=[[0, 2]], values=np.ones((2, 4)))
       print(len(creat_mom_list([[0, 0, 2]], fix_Q2=True)))

6. 注意事项与边界
   - 缓存键只含形状/下标/优化参数，不含张量 dtype/值：同一形状但不同 dtype
     的后续调用会复用已编译表达式的路径（实际执行时由 einsum 按输入 dtype
     计算），若形状相同但 dtype 改变需自行评估结果 dtype；
   - ``cached_contract`` 只支持单输出带 ``->`` 的显式下标式（
     ``einsum_str.split('->')`` 需要恰好两段）；不带 ``->`` 的隐式式会抛
     ValueError；
   - ``ArraySlicer.slice`` 的 ``indices`` 用 ``take`` 逐维压缩，返回的是选定
     子数组副本（非视图）；``assign`` 才是原地写入；
   - ``ArraySlicer.get_slices`` 返回的是 ``np.ix_`` 网格元组，可用于 numpy
     高级索引但 cupy/后端差异由调用方负责；
   - ``creat_mom_list`` 的立方枚举是 (max-min+1)³ 且每个点再做 2^{非零分量数}
     符号展开，输入跨度大会爆炸；``only_g0`` 在展开后过滤；
   - ``_expr_cache`` 无容量上限（docstring 历史上写 LRU，实际是 dict 无淘汰），
     长时进程形状多样时需定期 ``clear_cache()`` 控内存。
"""

from ._backend import get_backend

import numpy as _np


def np_broadcast_view(shape, dtype):
    """Zero-memory broadcast view with the given shape/dtype.

    Used as a placeholder in ``contract_path`` for path scoring — carries
    shape and dtype metadata only, never copies data.

    目的
    ----
    在 ``cached_contract`` 冷路径做 ``opt_einsum.contract_path`` 寻路评分时，
    为 cupy/torch 张量构造 numpy 侧的**只读形状占位数组**：只保留 shape 与
    dtype 元数据，不复制任何真实数据，也不依赖输入所在设备。

    参数
    ----
    shape : tuple of int
        目标广播形状。
    dtype : numpy dtype-like
        占位数组 dtype（用于让 opt_einsum 推断结果 dtype/成本）。

    返回
    ----
    numpy.ndarray
        由标量空数组 ``np.broadcast_to`` 得到的指定 shape/dtype 零内存视图；
        只读（不可写入真实数据）。

    异常
    ----
    形状/类型非法时由 numpy 抛出 ``ValueError``/``TypeError``。

    Notes
    -----
    - 底层 ``np.empty((), dtype=dtype)`` 是 0 维未初始化标量，只取 shape/dtype
      元数据；broadcast_to 不分配 stride 数据副本；
    - 视图数据内容未定义，禁止用于数值计算或读取；
    - cupy 数组不能直接传给 numpy 版 path 评分，因此统一用本函数占位；
    - 对含 0 维/大 shape 的广播可能因 stride 0 正常工作，但 numpy 对
      ``broadcast_to`` 返回只读视图（writeable=False）。
    """
    return _np.broadcast_to(_np.empty((), dtype=dtype), shape)


# ═══════════════════════════════════════════════════════════════════
# Cached Einsum
# ═══════════════════════════════════════════════════════════════════

# Module-level compiled-expression cache.
# Key = (einsum_str, input_shapes, optimizer_key); value = a compiled
# opt_einsum.contract_expression. The compiled expression is reusable for
# ANY input arrays with those shapes (numpy OR cupy), so the cache works
# with GPU backends even though cupy arrays themselves are unhashable.
_expr_cache: dict = {}

# Candidate optimizers tried on the cold path when optimize=True.
_AUTO_OPTIMIZERS = ('auto', 'greedy', 'optimal', 'dp')


def _validate_einsum_shapes(einsum_str: str, shapes: tuple):
    """Early shape validation for the cold (cache-miss) path.

    Confirms each operand's ndim matches its subscript labels and that
    repeated labels have consistent sizes, producing a readable error
    message instead of a cryptic opt_einsum failure.

    目的
    ----
    在冷路径调用 ``opt_einsum.contract_path`` 前做输入下标/ndim 一致性检查，
    把晦涩的 opt_einsum 内部错误转换成带方程与形状的可读 ``ValueError``。
    注意：源码实现仅校验 ``->`` 切分、操作数个数与每个操作数的非省略号
    标签数是否等于对应张量 ndim，并未检测重复标签的大小一致（docstring
    上文的“repeated labels have consistent sizes”是历史描述，实际由后续
    opt_einsum/numpy 校验）。

    参数
    ----
    einsum_str : str
        Einstein 求和下标串，必须包含 ``->`` 显式输出段。
    shapes : tuple of tuple[int, ...]
        各输入张量的形状元组，长度须与逗号分隔的输入操作数个数一致。

    返回
    ----
    None
        校验通过时无返回值。

    异常
    ----
    - ``ValueError``：``einsum_str`` 不含 ``->`` 或含多个 ``->``（
      ``split('->')`` 解包失败）/ 操作数个数与 ``shapes`` 数量不一致 /
      某操作数下标标签数（去掉 ``.`` 与 ``-`` 后）不等于对应张量 ndim；
    - ``TypeError``：``shapes`` 元素不可求长度等异常情况。

    Notes
    -----
    - 含 ``...``（Ellipsis 广播）的操作数跳过严格 ndim 检查；
    - 标签过滤规则 ``c not in '.-'`` 允许旧式子列表语法中的 '.' 分隔符；
    - 只在缓存 miss 的冷路径调用，热路径不重复校验以省开销。
    """
    lhs, rhs = einsum_str.split('->')
    operands = lhs.split(',')
    if len(operands) != len(shapes):
        raise ValueError(
            f"cached_contract: {len(operands)} subscripts but "
            f"{len(shapes)} tensors: {einsum_str} {shapes}")
    for sub, shape in zip(operands, shapes):
        if '...' in sub:
            continue   # broadcast ellipsis — skip the strict ndim check
        labels = [c for c in sub if c not in '.-']
        if len(labels) != len(shape):
            raise ValueError(
                f"cached_contract: subscript '{sub}' has {len(labels)} "
                f"indices but tensor has ndim {len(shape)}: {einsum_str} {shapes}")


def cached_contract(einsum_str: str, *tensors, optimize='auto'):
    """Tensor contraction with a compiled-expression LRU cache.

    目的
    ----
    为反复同形收缩（Wick 引擎/格点张量运算）提供缓存化 einsum：按
    (下标串, 输入 shapes, optimizer) 复用已编译 opt_einsum 表达式，避免重复
    寻路与编译；无 opt_einsum 时回退后端 einsum，torch 张量直接走 torch.einsum。

    Reuses an ``opt_einsum.contract_expression`` for repeated
    (subscripts, shapes, optimizer) keys so the contraction path is found
    only once — essential for the many repeated same-shape contractions
    in the Wick engine. Falls back to ``backend.einsum`` if opt_einsum is
    unavailable.

    torch tensors (torch backend) bypass opt_einsum and use
    ``torch.einsum`` directly (torch's own path optimizer applies).

    Parameters
    ----------
    einsum_str : str
        Einstein summation subscript string, e.g. ``'ab,bc->ac'``.
    *tensors : ndarray
        Input arrays (numpy, cupy or torch). Shapes, not values, form the key.
    optimize : str, bool, or list of str
        Path-optimization strategy. ``True`` tries a preset list and keeps
        the cheapest path.

    Returns
    -------
    ndarray
        Contraction result in the active backend.

    参数补充
    --------
    einsum_str : str
        显式输出下标表达式（必须含 ``->``），如 ``'ij,jk->ik'``。
    *tensors : array-like
        输入张量（numpy ndarray / cupy ndarray / torch.Tensor）。缓存键由
        它们的 **shape**（非数值）决定；torch 张量路径要求所有输入经
        ``backend.einsum`` 可处理。
    optimize : {'auto','greedy','optimal','dp', True, list[str]}
        寻路优化策略。``True`` 尝试 ``('auto','greedy','optimal','dp')``
        全部并按 (opt_cost, largest_intermediate) 选最小者；list 提供候选
        优化器序列；字符串直接作为唯一候选。其他类型抛 ``TypeError``。

    返回
    ----
    ndarray or torch.Tensor
        在活跃后端上的收缩结果；torch 张量输入时返回 ``backend.einsum``
        结果（当前后端必须为 torch 适配层，否则可能类型不匹配）。

    异常
    ----
    - ``TypeError``：``optimize`` 不是 str/bool/list；或 torch 路径下当前
      后端为 numpy 而传入 torch 张量（由 backend.einsum 报错）；
    - ``ValueError``：``einsum_str`` 缺 ``->`` 或操作数数量/ndim 不匹配
      （冷路径校验）；
    - ``ImportError``：既无 opt_einsum 又无法导入 ``..einsum`` 回退引擎时
      （事实上 模块顶部导入就会失败，但延迟导入保证提示位置）。

    算法步骤
    --------
    1. 延迟导入 opt_einsum 的 ``contract_expression``/``contract_path``；
       缺少时改从 ``pyqcd.einsum`` 导入（native/兼容实现）；
    2. 取当前后端与各输入 shape；
    3. 若任一输入模块名以 ``'torch'`` 开头：直接
       ``backend.einsum(einsum_str, *tensors)``（torch 自行优化路径）；
    4. 归一化 ``optimize`` → 缓存键 ``opt_key``（True→固定四元组，
       list→tuple，str→原串；其它 TypeError）；
    5. 查 ``_expr_cache[(einsum_str, shapes, opt_key)]``；命中即执行
       ``expr(*tensors)``；
    6. 冷路径：导入 opt_einsum.contract 判断是否有 opt_einsum；无则回退
       ``backend.einsum(..., optimize=optimize)``；有则解析候选优化器；
    7. ``_validate_einsum_shapes`` 做早校验；用 ``np_broadcast_view`` 为每个
       输入造零内存 numpy 形状占位；
    8. 遍历候选优化器（去重），对每个调用 ``contract_path`` 得到路径信息，
       以 ``(opt_cost, largest_intermediate)`` 打分；更优者用
       ``contract_expression(einsum_str, *shapes, optimize=path_info.path)``
       编译并记录；任何候选异常跳过；
    9. 全部失败（best_expr=None）则 ``contract_expression(einsum_str, *shapes)``
       走默认优化器；写入缓存并执行返回。

    Notes
    -----
    - 缓存是模块级普通 dict（无容量上限/无淘汰，尽管 docstring 历史用
      “LRU”措辞）；长跑且形状组合多时调用 :func:`clear_cache` 释放内存。
    - 缓存键不含 dtype 与设备：同形状不同 dtype/设备的后续调用会复用同一
      编译表达式（execution 按实际输入 dtype/设备执行）；若路径选择依赖
      dtype 成本，可能不是全局最优但正确。
    - 热路径只做元组构造+dict 查询，没有 shape 校验开销，适合 Wick 收缩
      循环里的高频同形收缩。
    - torch 张量路径不建缓存、不校验形状；路径优化完全交给 torch。
    - ``optimize=True`` 的缓存键使用共享常量 ``_AUTO_OPTIMIZERS`` 元组，
      保证不同调用命同一键。
    - 冷路径的 ``contract_path`` 若因 cupy 形状 dtype 特殊抛异常，该候选
      会被 try/except 跳过并尝试其他优化器/默认。
    """
    try:                                   # opt_einsum 不是依赖
        from opt_einsum import contract_expression, contract_path
    except ImportError:
        from ..einsum import contract_expression, contract_path

    backend = get_backend()
    shapes = tuple(t.shape for t in tensors)

    # ── torch path: torch.einsum handles path optimization itself ──
    # torch 张量不进入 opt_einsum 缓存：直接经后端适配层调用 torch.einsum。
    if any(type(t).__module__.startswith('torch') for t in tensors):
        return backend.einsum(einsum_str, *tensors)

    # ── Parse optimize → cache key (hot path: only builds the key) ──
    # 热路径只做轻量类型归一化与字典查询，不复制/计算张量。
    if isinstance(optimize, str):
        opt_key = optimize
    elif optimize is True:
        opt_key = _AUTO_OPTIMIZERS
    elif isinstance(optimize, list):
        opt_key = tuple(optimize)
    else:
        raise TypeError(
            f"optimize must be str, bool, or list, got {type(optimize)}")

    key = (einsum_str, shapes, opt_key)
    expr = _expr_cache.get(key)
    if expr is not None:
        return expr(*tensors)

    # ════════════════════════════════════════════════════════════════
    # Cold path — first call for this (subscripts, shapes) combination
    # ════════════════════════════════════════════════════════════════
    try:
        from opt_einsum import contract as opt_contract
        _HAS_OPT = True
    except ImportError:
        _HAS_OPT = False

    if not _HAS_OPT:
        return backend.einsum(einsum_str, *tensors, optimize=optimize)

    # Resolve candidate optimizers
    if isinstance(optimize, str):
        candidate_opts = [optimize]
    elif optimize is True:
        candidate_opts = list(_AUTO_OPTIMIZERS)
    else:
        candidate_opts = list(optimize)

    _validate_einsum_shapes(einsum_str, shapes)

    # Build zero-memory broadcast placeholders for path scoring.
    # cupy arrays can't be used as placeholders in numpy contract_path,
    # so we always use numpy views (dtype/shape only — no data copied).
    placeholders = tuple(
        np_broadcast_view(t.shape, t.dtype) for t in tensors
    )

    best_expr, best_score = None, None
    tried = set()
    for opt in candidate_opts:
        key_opt = opt if not isinstance(opt, list) else tuple(opt)
        if key_opt in tried:
            continue
        tried.add(key_opt)
        try:
            _, path_info = contract_path(einsum_str, *placeholders,
                                         optimize=opt)
            # Score by (FLOPs, largest intermediate) — cheapest path wins
            score = (path_info.opt_cost, path_info.largest_intermediate)
            if best_score is None or score < best_score:
                best_expr = contract_expression(einsum_str, *shapes,
                                                optimize=path_info.path)
                best_score = score
        except Exception:
            continue

    if best_expr is None:
        # Fallback: let opt_einsum decide
        expr = contract_expression(einsum_str, *shapes)
    else:
        expr = best_expr

    _expr_cache[key] = expr
    return expr(*tensors)


def clear_cache():
    """Clear the compiled-expression cache (e.g. after a plan change).

    目的
    ----
    清空模块级 ``_expr_cache``，释放已编译 ``opt_einsum`` 表达式与路径计划
    占用的内存；典型场景是 Wick 收缩计划切换、测试隔离或长时间运行后形状
    组合过多导致缓存膨胀。

    参数
    ----
    无。

    返回
    ----
    None

    异常
    ----
    不抛出（``dict.clear`` 本身无异常）。

    Notes
    -----
    - 只清空 ``pyqcd.tools._base`` 的缓存，不影响 ``pyqcd.einsum`` 或
      ``opt_einsum`` 内部缓存；
    - 清空后下次同形调用会重新走冷路径寻路并编译，耗时增加但结果一致；
    - 不重置任何后端或精度状态。
    """
    _expr_cache.clear()

def get_cache_keys():
    """返回 cached_contract 当前缓存键列表（对照 sush base_functions 补齐）。

    目的
    ----
    供调试、测试或 agent 观测 ``cached_contract`` 当前已编译了哪些
    (einsum_str, shapes, optimizer) 组合，也可用于断言缓存命中共用行为。

    参数
    ----
    无。

    返回
    ----
    list
        ``list(_expr_cache.keys())`` 的浅拷贝列表；元素形如
        ``(einsum_str, shapes_tuple, opt_key)``。顺序为 dict 插入顺序。

    异常
    ----
    不抛出。

    Notes
    -----
    - 返回新列表，外部修改列表不影响缓存；但列表元素内的 shapes/opt 元组
      与缓存共享引用，勿原地修改；
    - 仅用于观测，不提供过期时间或大小统计（可用 ``len(get_cache_keys())``）。
    """
    return list(_expr_cache.keys())



# ═══════════════════════════════════════════════════════════════════
# ArraySlicer — Multi-dimensional slicing with assignment
# ═══════════════════════════════════════════════════════════════════

class ArraySlicer:
    """Multi-dimensional array slicing utility with assignment support.

    Provides ``slice()`` for reading and ``assign()`` for writing to
    specific dimensions by index lists. Works with both numpy and cupy arrays.

    Parameters
    ----------
    arr : ndarray
        The array to slice/assign on. Not copied — operations modify
        the original array in-place on assign.

    Examples
    --------
    >>> a = backend.zeros((3, 4, 5))
    >>> sl = ArraySlicer(a)
    >>> sl.assign(dims=[0], indices=[[0, 2]], values=backend.ones((2, 4, 5)))
    >>> sl.slice(dims=[0], indices=[[0, 2]])  # read back

    中文说明
    --------
    目的
    ----
    为多维数组提供“按维度索引列表读取/写入子块”的轻量封装，服务 Wick 收缩
    与关联函数分析中按颜色/自旋/时间轴批量取值的重复模式；支持 numpy 与
    cupy 数组，赋值原地修改不复制容器。

    构造参数
    --------
    arr : ndarray
        被操作的数组对象；构造时保存引用（``self.arr``），不复制。若为
        cupy 数组则后续 ``slice`` 会走 cupy.take，其余（numpy）强制 numpy。

    主要属性
    --------
    arr : ndarray
        原始数组引用；``assign`` 直接写入该对象并返回它。

    主要方法
    --------
    - ``slice(dims, indices)``：逐维 ``take`` 读取子数组（返回副本）；
    - ``assign(dims, indices, values, keep_dims=None)``：按切片区域写值；
    - ``get_slices(dims, indices)``：构造 ``np.ix_`` 高级索引网格（支持负维）；
    - ``get_slice_shape(dims, indices)``：按 ``np.ix_`` 语义返回切片形状；
    - ``get_info()``：返回 shape/ndim/dtype 元信息字典。

    注意事项
    --------
    - 本类没有越界/负索引归一化（除 ``get_slices`` 对 dim 取模外）；
      ``slice`` 的负索引由 ``take`` 支持，但索引列表越界会抛异常。
    - ``slice`` 通过多次 ``take`` 沿不同轴压缩，若 dims 中有重复维度会按
      顺序重复压缩同一轴，调用方应避免重复 dim。
    - ``assign`` 使用普通基础索引（slices/整数数组）+ 直接赋值，不适用于
      cupy 多高级数组混合场景时可能触发设备同步；dtype 隐式转换遵循目标
      数组 dtype。
    - ``get_slices``/``get_slice_shape`` 总是用 numpy 执行，不保证 cupy/
      torch 高级索引行为一致；它们只用于 numpy 语义的索引设计。

    最小示例
    --------
    ::

        a = np.zeros((2, 5))
        s = ArraySlicer(a)
        s.assign(dims=[0], indices=[[0, 1]], values=np.ones((2, 5)))
        sub = s.slice(dims=[1], indices=[[0, 2]])  # shape (2, 2)
        print(s.get_info())
    """

    def __init__(self, arr):
        """保存待操作数组引用。

        参数
        ----
        arr : ndarray
            目标多维数组（numpy/cupy 等支持 .shape/.ndim/.dtype 的对象）。
            不复制；后续 ``assign`` 会原地修改它。

        返回
        ----
        None

        异常
        ----
        不抛出（不校验类型；非法对象在后续方法访问属性时才报错）。

        Notes
        -----
        仅保存引用，构造阶段不触碰数据，也不检查 arr 的维数。
        """
        self.arr = arr

    def slice(self, dims, indices):
        """Read a sub-array by slicing specified dimensions at given indices.

        Parameters
        ----------
        dims : list of int
            Dimensions to slice along (0-indexed).
        indices : list of list of int
            For each dim in ``dims``, a list of indices to select.
            Must have same length as ``dims``.

        Returns
        -------
        ndarray
            The sliced sub-array. Shape: original shape with sliced
            dimensions replaced by the number of selected indices.

        目的
        ----
        按给定维度及其索引列表依次抽取子数组，等价于对每个 dim 做
        ``np.take(arr, ind, axis=dim)`` 的链式操作；适合按格点/颜色索引
        批量读取而不构造巨型布尔掩码。

        参数
        ----
        dims : sequence of int
            要切片的轴编号（0-indexed，必须落在 ``0..arr.ndim-1``；本函数
            不做取模）。
        indices : sequence of sequence of int
            与 ``dims`` 等长的索引列表；第 k 项用于 ``dims[k]`` 轴，元素可为
            list/ndarray/int 等 ``take`` 支持的索引，长度决定该轴保留数。

        返回
        ----
        ndarray
            抽取结果；原形状中被选中轴的维被各索引列表长度替换，其余轴不变。
            **返回的是新数组（Non-view）**，修改它不会回写 ``self.arr``。

        异常
        ----
        - 轴越界/索引越界：由后端 ``take`` 抛 ``IndexError``/``AxisError``；
        - 后端与输入类型不匹配时（如 torch 数组走 numpy.take）可能抛类型
          错误或 AttributeError。

        Notes
        -----
        - 后端选择规则：若 ``type(self.arr).__module__`` 不以 ``'cupy'``
          开头则强制用 numpy.take（即 numpy 数组与其它输入走 numpy）；
          否则用全局 ``get_backend()`（通常为 cupy）的 take；这样避免全局
          backend 与输入数组类型不一致导致 numpy/cupy 混杂。
        - ``idx`` 列表构造在源码中存在但未直接用于切片（实际用循环 take）；
          保留它是历史结构，不参与计算。
        - 逐轴 take 会按顺序压缩已处理轴；dims 不应重复同一轴。
        """
        backend = get_backend()
        # 与输入数组类型一致（numpy 数组用 numpy.take，cupy 数组用 cupy.take），
        # 避免全局 backend 与输入类型不一致导致 cupy/numpy 数组混杂。
        if not type(self.arr).__module__.startswith('cupy'):
            backend = _np
        # 历史占位索引构造（后续逐轴 take 不使用该 idx）。
        idx = [slice(None)] * self.arr.ndim
        for d, ind in zip(dims, indices):
            idx[d] = ind
        # Use take for each sliced dimension to handle both numpy and cupy
        # 逐轴 take：每次沿 axis=d 选出索引集合，得到子数组副本。
        result = self.arr
        for d, ind in zip(dims, indices):
            result = backend.take(result, ind, axis=d)
        return result

    def assign(self, dims, indices, values, keep_dims=None):
        """Assign values to a sub-array at specified dimension indices.

        Parameters
        ----------
        dims : list of int
            Dimensions to assign along.
        indices : list of list of int
            For each dim, a list of indices to write to.
        values : ndarray
            Values to assign. Shape must match the sliced region.
        keep_dims : list of int, optional
            照抄参考语义：给出时按目标形状将 values 中未列入 keep_dims
            （含负号约定）的维度压缩为 1 后广播写入。

        Returns
        -------
        ndarray
            The modified array (same object, modified in-place).

        目的
        ----
        将 ``values`` 写入 ``self.arr[dims/indices 选择的子块]``，原地修改
        数组并返回 ``self.arr``；支持 ``keep_dims`` 广播语义用于把默认按
        保留维度排列的 values 自动 reshape 到目标子块形状。

        参数
        ----
        dims : sequence of int
            要写入的轴编号（0-indexed，应合法）。
        indices : sequence of sequence of int
            与 ``dims`` 对应的索引列表；构建基础索引 ``idx[d] = ind``。
        values : array-like
            写入数据。``keep_dims`` 为 None 时须能广播/精确匹配目标切片；
            给出时按目标切片 shape 将 values reshape：目标轴序号 x_indx 若
            在 keep_dims 中（或 ``x_indx - arr.ndim`` 在 keep_dims 中，支持
            负号写法）则保留长度 x，否则强制为 1 后 broadcast。
        keep_dims : sequence of int or None, optional
            需保持非 1 的目标轴序号列表（支持负索引约定）；None/空表示不
            做 reshape，直接把 values 赋给目标切片。

        返回
        ----
        ndarray
            ``self.arr`` 本身（已原地更新）。若 values 不可转换/广播失败，
            异常前可能已部分写入（numpy 赋值非事务性）。

        异常
        ----
        - 索引越界/维度错误：由 numpy/cupy 索引抛 ``IndexError``；
        - 形状/广播不匹配：赋值抛 ``ValueError``；
        - ``keep_dims`` 非法类型：在 ``in``/算术处抛 ``TypeError``。

        Notes
        -----
        - 这里始终用 ``_np.asarray(values)`` 转换 values 后按 ``newshape``
          reshape，再赋给数组；若 self.arr 是 cupy 数组，numpy values 赋值
          给 cupy 切片可能依赖 cupy 的隐式拷贝/报错，调用方应保证类型兼容
          （参考用法主要面向 numpy 数组）。
        - 目标切片 ``tgt = self.arr[tuple(idx)]`` 用基础索引；``indices``
          通常为整数列表/数组，若混用多组高级索引可能触发 numpy 拷贝而非
          视图，导致赋值不生效；建议沿用参考的列表式单轴索引。
        - ``keep_dims`` 判定使用 ``x_indx in keep_dims or x_indx - arr.ndim
          in keep_dims``，因此对 3 维数组 keep_dims=[-2] 等价保留轴 1。
        - 返回原数组引用，方便链式调用/与参考实现保持一致。
        """
        idx = [slice(None)] * self.arr.ndim
        for d, ind in zip(dims, indices):
            idx[d] = ind
        if keep_dims:
            # 先取目标切片形状，据此把 values 压缩到仅保留 keep_dims 轴。
            tgt = self.arr[tuple(idx)]
            newshape = [x if (x_indx in keep_dims
                             or x_indx - self.arr.ndim in keep_dims)
                        else 1
                        for x_indx, x in enumerate(tgt.shape)]
            # reshape 到广播形状后写入（未列入 keep_dims 的轴长度变 1）。
            self.arr[tuple(idx)] = _np.asarray(values).reshape(newshape)
        else:
            self.arr[tuple(idx)] = values
        return self.arr

    def get_slices(self, dims, indices):
        """照抄参考：构建 np.ix_ 索引网格（支持负维号与 int/list/slice）。

        目的
        ----
        把“按维度给出索引/切片”的抽象描述转换成可用于 numpy 高级索引的
        ``np.ix_`` 网格元组：返回的网格可直接写 ``arr[grid]`` 得到按各轴
        给定序列的笛卡尔积子块（保持轴顺序，不压扁）。

        参数
        ----
        dims : sequence of int
            轴编号列表；函数内用 ``dim % arr.ndim`` 归一化，因此支持负维号
            （如 -1 表示最后一维）。
        indices : sequence
            与 ``dims`` 等长的索引描述列表，每个元素可为：
            ``list``/``np.ndarray``（直接作为该轴下标序列，允许布尔/整数/
            重复/越界由 numpy 后续索引时校验）、``int``（包装为 [idx]）、
            ``slice(None)``（保持整轴）、``range``（转 list）、一般
            ``slice``（展开为 ``range(start, stop, step)`` 的 list，缺省
            start=0、stop=arr_shape[dim]、step=1）。

        返回
        ----
        tuple[np.ndarray, ...]
            ``np.ix_(*slices)`` 生成的网格元组，长度等于 ``arr.ndim``；
            每个元素形状在该轴上为 len(slices[k])、其余轴为 1，可直接用于
            ``arr[grid]`` 索引。若某轴未被指定，slices 为完整 range。

        异常
        ----
        - ``ValueError``：``len(dims) != len(indices)``，或索引类型不在
          支持集合（list/ndarray/int/slice/range/slice(None)）；
        - 轴越界（取模后正常，不会越界，但非法非整数 dim 会在 ``%`` 处
          抛 TypeError）；索引元素含非法值在后续 ``np.ix_`` 或实际索引时
          报错。

        Notes
        -----
        - 对一般 ``slice`` 会展开成完整 list，负 start/stop/step 未做归一化
          （直接交给 ``range``，可能与 numpy 切片负索引语义不同，例如
          ``slice(-3, None)`` 会因 stop=arr_shape 与 range 负数起点组合产生
          非预期结果；调用方宜显式传非负语义或用 list）。
        - 返回的是 numpy 网格（与输入数组后端无关），用于 numpy 索引语义；
          cupy/torch 后端的高级索引行为需调用方自行适配。
        - ``idx == slice(None)`` 在源码中的判断位于 isinstance(idx, int/list)
          之后，但处理效果与保持整轴一致（不修改 slices[dim]）。
        """
        arr_shape = self.arr.shape
        if len(dims) != len(indices):
            raise ValueError('Dimension and index lists must have the same '
                             'length')
        # 默认每轴取全部索引（list(range(shape))），未指定轴保持整轴。
        slices = [list(range(x)) for x in arr_shape]
        for dim, idx in zip(dims, indices):
            # 负维号归一化到 0..ndim-1。
            dim = dim % self.arr.ndim
            if isinstance(idx, (list, _np.ndarray)):
                slices[dim] = idx
            elif isinstance(idx, int):
                slices[dim] = [idx]
            elif idx == slice(None):
                pass
            elif isinstance(idx, range):
                slices[dim] = list(idx)
            elif isinstance(idx, slice):
                # 将一般 slice 展开为显式索引列表，缺省值按轴长度补齐。
                start = idx.start if idx.start is not None else 0
                stop = idx.stop if idx.stop is not None else arr_shape[dim]
                step = idx.step if idx.step is not None else 1
                slices[dim] = list(range(start, stop, step))
            else:
                raise ValueError(f'Unsupported index type: {type(idx)}')
        return _np.ix_(*slices)

    def get_slice_shape(self, dims, indices):
        """目标切片形状（经 np.ix_ 语义）。

        目的
        ----
        在不动用真实数据的情况下，按 :meth:`get_slices` 的 ``np.ix_`` 语义
        预测切片结果的形状，供写入前形状校验/调试。

        参数
        ----
        dims : sequence of int
            轴编号列表（同 :meth:`get_slices`）。
        indices : sequence
            与 dims 等长的索引描述（同 :meth:`get_slices`）。

        返回
        ----
        tuple[int, ...]
            与 ``arr.ndim`` 等长的子块形状：对每个轴，若在 dims 中被指定则
            长度为对应索引集合长度（int 为 1），否则为原轴长度。

        异常
        ----
        同 :meth:`get_slices`（参数长度/类型错误抛 ``ValueError``，轴归一化
        异常等）。

        Notes
        -----
        实现在原数组形状上创建全零 ``np.zeros(self.arr.shape)`` 占位再取
        ``dummy[slices].shape``；对于大数组/高维数组该临时全零数组会真实分配
        内存（虽只用于取 shape 元数据），大张量场景应注意开销。也可以改用
        纯长度计算，但当前实现保留参考行为。
        """
        slices = self.get_slices(dims, indices)
        # 用与 arr 同形的零数组计算高级索引结果形状（只取 .shape）。
        dummy = _np.zeros(self.arr.shape)
        return dummy[slices].shape

    def get_info(self):
        """数组基本信息。

        目的
        ----
        返回 ``self.arr`` 的轻量元信息快照，便于日志、断言或调试时快速查看
        当前被封装数组的 shape/ndim/dtype，而不暴露原始数据本身。

        参数
        ----
        无（使用当前 ``self.arr``）。

        返回
        ----
        dict
            键固定为：
            - ``'shape'``：``self.arr.shape``（tuple）；
            - ``'ndim'``：``self.arr.ndim``（int）；
            - ``'dtype'``：``self.arr.dtype``（numpy dtype 或后端 dtype）。

        异常
        ----
        不抛出（要求 arr 至少具有 shape/ndim/dtype 属性；否则 Access 时抛
        AttributeError）。

        Notes
        -----
        返回的是新建 dict，但内部 shape/dtype 对象与 arr 共享（元数据不可变，
        无需深拷贝）。不包含设备/存储位置/数值统计。
        """
        return {'shape': self.arr.shape, 'ndim': self.arr.ndim,
                'dtype': self.arr.dtype}


# ═══════════════════════════════════════════════════════════════════
# Levi-Civita Tensor
# ═══════════════════════════════════════════════════════════════════

def levi_civita_tensor(ndim: int = 3):
    """Generate the fully antisymmetric Levi-Civita symbol.

    Parameters
    ----------
    ndim : int
        Number of dimensions. Default 3 (for SU(3) color).

    Returns
    -------
    ndarray
        Levi-Civita tensor of shape ``(ndim,) * ndim``, dtype int.
        Values are +1 for even permutations, -1 for odd, 0 otherwise.

    目的
    ----
    构造 N 维全反对称 Levi-Civita 张量 ε_{i₁…i_N}，用于 SU(N) 结构常数、
    γ/σ 代数恒等式或 Wick 收缩中的符号约定（默认 3 维对应 SU(3) 色空间）。

    参数
    ----
    ndim : int, optional
        维度 N（默认 3）。元素总数 N^N（N=3 → 27），通过枚举 N! 个排列填充
        非零项。

    返回
    ----
    ndarray
        形状 ``(ndim,) * ndim`` 的张量，数值为 ±1/0，dtype 为 float64 的
        后端数组（源码先生成 numpy int 数组再 ``astype(float)`` 并经
        ``get_backend().asarray`` 转到当前后端，因此在 cupy/torch 后端返回
        对应设备/类型张量）。

    异常
    ----
    - 非整数 ``ndim``：``tuple([ndim] * ndim)``/``np.zeros`` 等抛
      ``TypeError``；
    - 负数 ``ndim``：不受支持。例如 ``ndim=-1`` 时 ``[ndim] * ndim`` 为空
      元组，zeros 得到 shape=() 的 0 维数组，permutations(range(-1)) 为空，
      结果是没有实际意义的 0 维数组（源码不报错）；调用方应传正整数。

    算法步骤
    --------
    1. 创建全零 int 数组 ``arr`` 形状 ``(ndim,)*ndim``；
    2. 遍历 ``itertools.permutations(range(ndim))`` 所有排列；
    3. 对每个排列计算逆序数 inv（双重循环 i<j 且 perm[i]>perm[j]）；
    4. 偶排列置 1，奇排列置 -1（``arr[perm]``）；
    5. 转为 float 并经当前后端 asarray 返回（其他未排列位置保持 0）。

    Notes
    -----
    - 输出 dtype 为浮点而非整数（源码 ``astype(float)``），尽管 docstring
      历史写 dtype int；下游若依赖整型请注意实际是 float64/float32 后端转换；
    - 经 ``get_backend().asarray`` 转换，故在 torch 后端返回 torch.Tensor，
      在 cupy 后端返回 cupy.ndarray；返回形状与数值规则一致；
    - 复杂度 O(N!·N²)，仅适合小 N（N≤5）；N=0 时 permutations 给一个空排列，
      逆序 0，``arr[()] = 1``，实际可运行但无物理意义；
    - 不设置 device/dtype，后端默认精度/设备生效（numpy 下为 float64）。
    """
    import numpy as np

    arr = np.zeros(tuple([ndim] * ndim), dtype=int)
    from itertools import permutations
    for perm in permutations(range(ndim)):
        # Count inversions to determine sign（逆序数奇偶 → 排列符号）
        inv = 0
        for i in range(ndim):
            for j in range(i + 1, ndim):
                if perm[i] > perm[j]:
                    inv += 1
        arr[perm] = 1 if inv % 2 == 0 else -1
    # 参考实现统一转 float 后交给当前后端（numpy/cupy/torch adapt）。
    return get_backend().asarray(arr.astype(float))


# ═══════════════════════════════════════════════════════════════════
# Momentum List Generation
# ═══════════════════════════════════════════════════════════════════

def creat_mom_list(Mom=None, fix_Q2: bool = False,
                   only_g0: bool = False):
    """Generate momentum triples [pz, py, px]（对照 sush base_functions 忠实移植）.

    对每个输入动量：在 [min, max] 立方内枚举全部格点，再做非零分量符号
    全展开；fix_Q2=True 时仅保留 sum(x²)==Q² 的壳层；only_g0=True 时仅保留
    全非负分量子集。支持平铺 [pz,py,px]、嵌套 [[..],..] 与 ndarray 输入。

    Returns
    -------
    list of list of int
        sorted 后的全部动量三元组。

    目的
    ----
    为格点动量求和/插值/壳层分析生成动量三元组列表（按库内约定顺序
    ``[pz, py, px]``，单位 2π/L 的整数分量）。输入每个动量给出一个盒范围
    ``[min, max]³``，函数枚举盒内全部格点，并对非零分量做全部 ± 符号展开
    （等价于对每个非零分量取 ±|值|），可选按 Q² 壳层过滤和只保留全非负
    分量。

    参数
    ----
    Mom : None, list[int] length 3, list[list[int]], or ndarray, optional
        输入动量或动量列表；默认 ``[0, 0, 0]``。
        - 单动量形如 ``[pz, py, px]``（长度 3 的序列）；
        - 多动量形如 ``[[...], [...]]``；
        - numpy ndarray 会先 ``.tolist()``。
        注意判断使用 ``type(Mom[0]) == list``：若输入元组/其它序列类型，
        会被当作单动量（可能出错）；建议使用 list 或 ndarray。
    fix_Q2 : bool, optional
        若为 True，只保留满足 ``sum(x**2) == Q2`` 的三元组，其中
        ``Q2 = sum(x**2 for x in _Mom)`` 由**原始输入动量**计算（而非展开盒
        枚举所有壳，而是筛选该 Q² 壳层）；默认 False 保留全部展开点。
    only_g0 : bool, optional
        若为 True，在（可选 Q² 过滤后的）结果上只保留所有分量 >=0 的点
        （即非负动量象限）；默认 False 保留符号展开全部点。

    返回
    -------
    list[list[int]]
        **不去重**：若输入多个动量其展开盒重叠，结果会包含重复三元组；最后
        按 Python 默认升序 ``sorted`` 返回（先比第 0 分量 pz，再 py，再 px）。

    异常
    ----
    - ``TypeError``/``IndexError``：``Mom`` 为空列表/非法长度时（如
      ``Mom[0]`` 索引空列表、min/max 空序列）；
    - 非数值分量会在 ``min``/``**2`` 等运算抛 ``TypeError``；
    - 不校验分量必须为非负或整数；负 min/max 也能枚举。

    算法步骤
    --------
    1. ``Mom`` 缺省 ``[0,0,0]``；ndarray 转 list；
    2. 若 ``Mom[0]`` 为 list 则视为多动量 ``_num=len(Mom)``，否则包装成
       单元素列表（因此嵌套 tuple 结构不会被识别为多动量，需注意）；
    3. 对每个输入动量 ``_Mom``：
       a. 取 ``min_Mom=min(_Mom)``、``max_Mom=max(_Mom)``、
          ``len_Mom=max_Mom-min_Mom+1``、``Q2=sum(x²)``；
       b. 对 ``j in range(len_Mom**3)`` 用混合进制解码出立方内三点
          ``[(j // len_Mom²) % len_Mom + min_Mom, ...]``（顺序 pz,py,px）；
       c. ``_add_negative_signs`` 对非零分量做 ``itertools.product([1,-1],
          repeat=非零数)`` 全符号展开；
       d. ``fix_Q2`` 时只收 ``sum(x²) == Q2`` 的点，否则全收；
    4. ``only_g0`` 时过滤全分量 >=0；
    5. ``sorted`` 返回。

    Notes
    -----
    - 展开的是“盒内全部点 + 非零符号”而非“原动量各分量的 ± 组合”，因此
      ``Mom=[0,0,2]`` 的盒是 (0..2)³，扩展符号后点很多；默认 ``Mom=[0,0,0]``
      只给 ``[[0,0,0]]``；
    - 当 ``_Mom`` 含 0 以外最小值/负值时，盒枚举的 min_Mom 偏移与符号展开会
      产生“超盒”的负分量比值；``Q2`` 过滤用原始动量平方和，可能筛掉所有点
      （结果 []）；
    - 结果可能含重复项（不同输入动量/不同符号路径生成同一点），本函数不
      做去重，调用方若做 map 键需自行 set 去重；
    - 复杂度随盒跨度立方 × 2^非零分量数增长，格点动量跨度应控制较小；
    - 输出为嵌套 list（元素为 Python int），可用于 JSON 序列化/调试；
      若输出直接喂给 ``set`` 或 numpy 需自行转换。
    """
    import itertools

    if Mom is None:
        Mom = [0, 0, 0]

    def _add_negative_signs(lst):
        """枚举非零分量所有 ± 符号组合（零分量保持 0）。

        参数
        ----
        lst : list[int]
            单个动量三元组（长度 3）。

        返回
        ----
        list[list[int]]
            对 ``lst`` 中每个非零位置取 ± 后的所有组合（2^{#nonzero} 个
            新列表）；全部为 0 时返回 ``[lst.copy()]``（product repeat=0
            给一个空元组，组合出原件副本）。

        异常
        ----
        对非数值元素会在 ``val != 0`` 或乘法处抛 ``TypeError``。

        Notes
        -----
        每个组合都复制原列表 ``lst.copy()``，不修改输入列表；顺序由
        itertools.product 字典序决定。
        """
        nonzero_indices = [i for i, val in enumerate(lst) if val != 0]
        result = []
        for signs in itertools.product([1, -1],
                                       repeat=len(nonzero_indices)):
            new_list = lst.copy()
            for idx, sign in zip(nonzero_indices, signs):
                new_list[idx] = lst[idx] * sign
            result.append(new_list)
        return result

    if 'array' in str(type(Mom)):
        # ndarray（或名称含 array 的类型）转 Python 嵌套 list，统一后续判断。
        Mom = Mom.tolist()

    if type(Mom[0]) == list:
        # 多动量：列表的列表；其它序列类型可能被误判为单动量，调用方注意。
        _num = len(Mom)
    else:
        # 单动量 [pz, py, px] 包装为单一元素的列表，统一循环。
        _num = 1
        Mom = [Mom]

    Mom_list_all = []

    for k in range(_num):
        _Mom = Mom[k]

        min_Mom = min(_Mom)
        max_Mom = max(_Mom)

        len_Mom = max_Mom - min_Mom + 1

        # 目标壳层平方由输入动量本身决定（fix_Q2 过滤基准）。
        Q2 = sum(x ** 2 for x in _Mom)

        for j in range(len_Mom ** 3):
            # 混合进制枚举 [min_Mom, max_Mom]^3，输出顺序为 (pz, py, px)。
            Mom_list = [(j // (len_Mom ** 2)) % len_Mom + min_Mom,
                        (j // (len_Mom ** 1)) % len_Mom + min_Mom,
                        (j // (len_Mom ** 0)) % len_Mom + min_Mom]
            # 全符号展开（非零分量 ±）。
            Mom_list = _add_negative_signs(Mom_list)

            if fix_Q2:
                # 仅保留与原动量同 Q² 壳层的点。
                Mom_list_all += [m for m in Mom_list
                                 if Q2 == sum(x ** 2 for x in m)]
            else:
                Mom_list_all += Mom_list

    if only_g0:
        # 非负象限子集（全分量 >=0）。
        return sorted([x for x in Mom_list_all if all(y >= 0 for y in x)])

    return sorted(Mom_list_all)
