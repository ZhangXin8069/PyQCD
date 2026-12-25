"""
DeGrand–Rossi（DR）基 γ 矩阵与项目常用 γ 组合（PyQCD 自旋代数核心）
=====================================================================

模块定位
--------
本模块集中构造 DeGrand–Rossi 基（chiral-variant）下的 4×4 γ 矩阵，
并预计算 OPE/顶点/收缩脚本使用的 18 个 γ 组合（索引 0..17）。
``pyqcd.vertex``、``pyqcd.operator``、``pyqcd.contraction`` 的旋量指标
代数均以此为唯一来源；模块不依赖任何其他 PyQCD 子包（仅取后端与常量），
也不 import ``refer``。

物理背景与约定
--------------
* 坐标/指标约定：``gamma(0)`` 是**单位阵哨兵**，不是额外的欧氏 Dirac
  矩阵；欧氏空间方向为 ``gamma(1..3)``，时间方向为 ``gamma(4)``。
  这是 donghx/蒸馏脚本沿用的编号，区别于物理教材中常见的 γ₀=γ⁰。
* ``gamma(5) ≡ γ₁γ₂γ₃γ₄``，在 DR 基中 ``= diag(1, 1, -1, -1)``；
  ``gamma(5)`` 用于时间反演顺序传播子
  ``τ_seq = γ₅ τ† γ₅`` 与手征投影。
* 电荷共轭矩阵（见 ``contraction/_baroperator.py``）取
  ``C = γ₄γ₂``，是 DR 基下的常用选择。
* 矩阵全部为 4×4 复数组，dtype 为 ``complex128``（在 torch 后端下
  ``gamma`` 会按全局复数精度转换成 ``complex64/complex128``）。
* 所有矩阵均为**常量**；返回的是后端数组或常量副本，调用方不应原地
  修改它们（``gamma`` 返回从缓存构造的后端数组）。

γ 索引参考表（``_GAMMA_CACHE`` 逐项对应）
------------------------------------------
====  ================================  ==================================
索引   数学表达式                         用途/说明
====  ================================  ==================================
0     I                                单位阵哨兵（投影器 (I±γ₄)/2 使用）
1     γ₁                               空间 x 方向
2     γ₂                               空间 y 方向
3     γ₃                               空间 z 方向
4     γ₄                               时间方向（欧氏第四方向）
5     γ₅ = γ₁γ₂γ₃γ₄                    手征矩阵 diag(1,1,-1,-1)
6     γ₂γ₃ = -γ₁γ₄γ₅                  空间双指标组合
7     γ₃γ₁ = -γ₂γ₄γ₅                  空间双指标组合
8     γ₁γ₂ = -γ₃γ₄γ₅                  空间双指标组合
9-11  γ₁γ₄, γ₂γ₄, γ₃γ₄             暂态-空间组合（对应 γ₅σ 投影）
12-15 γ₁γ₅, γ₂γ₅, γ₃γ₅, γ₄γ₅       手征旋转组合
16    γ₃γ₁ · (1+γ₄)/2                 正宇称投影算符
17    γ₃γ₁ · (1-γ₄)/2                 负宇称投影算符
====  ================================  ==================================

公开 API 一览
-------------
=====================================  =========================================
名称                                    职责
=====================================  =========================================
``gamma(i)``                            返回第 i 个 DR γ 组合（后端数组 4×4）
``tran_indx_to_gamma(indx)``            标量/列表/数组索引 → γ 矩阵或矩阵栈
``GAMMA_PROPERTIES``                    ``gamma_{i}`` 的转置宇称表（T=±1）
``gamma_index(g)``                      γ 稀疏分解 (value,row,col)（同 sush）
``PFF_Mom_to_gamma_new(Mom, allow_t)``  PFF 动量 → γ 指标组合表
``proton_interpolator(variant)``        质子插值算符 (Γ_src, Γ_sink) 变体表
=====================================  =========================================

下游与调用关系
--------------
* ``pyqcd.vertex._vertex``：``sink2src``/相位顶点收缩中以 γ₅ 做时间反演；
* ``pyqcd.contraction._baroperator``：以 ``gamma(0..5)`` 构造
  ``GAMMA_PROPERTIES``（H/T/C 符号）、``DIQUARK_TRANSPOSE_SIGN`` 及
  双宇称投影 ``P±=½(γ₀±γ₄)``；
* ``pyqcd.contraction._dynamic``/``_autowick``：收缩中按名字解析 γ 插入；
* ``pyqcd.operator``：OPE/Clover 指标与 γ 代数的约定来源；
* ``pyqcd.lattice.__init__``：导出 ``gamma``、``GAMMA_PROPERTIES``、
  ``tran_indx_to_gamma``。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.lattice import gamma, tran_indx_to_gamma
    g5 = gamma(5)                       # diag(1,1,-1,-1), (4,4)
    stack = tran_indx_to_gamma([1, 2, 3])  # (3,4,4) 矩阵栈
    assert gamma(0).shape == (4, 4)

注意事项与边界
--------------
1. 索引合法范围严格为 ``0..17``；越界抛 ``ValueError``（旧注释中的
   ``SystemExit`` 与实现不符，已在本版本修正为 ``ValueError``）。
2. ``GAMMA_PROPERTIES`` 只覆盖 ``gamma_1``..``gamma_17``（不含 ``gamma_0``），
   每项形如 ``{'T': (±1,)}``；转置宇称由 ``_transpose_sign`` 对实际矩阵
   逐位精确比较（``atol=0``）得到，若矩阵既非对称也非反对称会抛
   ``ValueError``。
3. torch 后端下返回的数组 dtype 跟随全局复数精度（``complex64/128``），
   与 torch 数据数组混算不会因 dtype 不同报错；numpy/cupy 固定
   ``complex128``。
4. ``gamma_index``/``PFF_Mom_to_gamma_new``/``proton_interpolator`` 为
   兼容冻结参考脚本而保留在私有 ``_gamma.py``；它们不改变 ``gamma``
   的主体语义，也不在包级 ``__all__`` 中。
"""

import numpy as np
from ..tools._backend import get_backend, get_backend_name

# ── Define gamma matrices in numpy (constant, never changes) ────────

# γ₀ (identity in DR basis: diag(1,1,1,1))
_g0 = np.zeros((4, 4), dtype=complex)
_g0[0, 0] = 1.0
_g0[1, 1] = 1.0
_g0[2, 2] = 1.0
_g0[3, 3] = 1.0

# γ₁ (spatial x)
_g1 = np.zeros((4, 4), dtype=complex)
_g1[0, 3] = 1j
_g1[1, 2] = 1j
_g1[2, 1] = -1j
_g1[3, 0] = -1j

# γ₂ (spatial y)
_g2 = np.zeros((4, 4), dtype=complex)
_g2[0, 3] = -1.0
_g2[1, 2] = 1.0
_g2[2, 1] = 1.0
_g2[3, 0] = -1.0

# γ₃ (spatial z)
_g3 = np.zeros((4, 4), dtype=complex)
_g3[0, 2] = 1j
_g3[1, 3] = -1j
_g3[2, 0] = -1j
_g3[3, 1] = 1j

# γ₄ (temporal)
_g4 = np.zeros((4, 4), dtype=complex)
_g4[0, 2] = 1.0
_g4[1, 3] = 1.0
_g4[2, 0] = 1.0
_g4[3, 1] = 1.0

# γ₅ = γ₁γ₂γ₃γ₄
_g5 = np.zeros((4, 4), dtype=complex)
_g5[0, 0] = 1.0
_g5[1, 1] = 1.0
_g5[2, 2] = -1.0
_g5[3, 3] = -1.0

# Pre-compute all 18 gamma combinations
_GAMMA_CACHE = {}

def _init_gamma_cache():
    """在模块导入时一次性预计算 18 个 DR γ 组合并写入 ``_GAMMA_CACHE``。

    该函数只在模块级调用一次（位于定义之后立即执行）；缓存键为整数
    索引 0..17，值为 numpy complex128 4×4 常量矩阵。``gamma()`` 每次
    从缓存复制/转成当前后端数组，因此调用方无法通过修改返回值污染
    全局缓存。此处所有矩阵乘法均为 4×4 常量的精确复数乘法（无浮点
    误差源，矩阵元仅为 0, ±1, ±i）。
    """
    _GAMMA_CACHE[0] = _g0.copy()                             # identity（单位阵哨兵）
    _GAMMA_CACHE[1] = _g1.copy()                             # γ₁（空间 x）
    _GAMMA_CACHE[2] = _g2.copy()                             # γ₂（空间 y）
    _GAMMA_CACHE[3] = _g3.copy()                             # γ₃（空间 z）
    _GAMMA_CACHE[4] = _g4.copy()                             # γ₄（时间方向）
    _GAMMA_CACHE[5] = _g5.copy()                             # γ₅ = γ₁γ₂γ₃γ₄
    _GAMMA_CACHE[6] = _g2 @ _g3                              # γ₂γ₃ (=-γ₁γ₄γ₅)
    _GAMMA_CACHE[7] = _g3 @ _g1                              # γ₃γ₁ (=-γ₂γ₄γ₅)
    _GAMMA_CACHE[8] = _g1 @ _g2                              # γ₁γ₂ (=-γ₃γ₄γ₅)
    _GAMMA_CACHE[9] = _g1 @ _g4                              # γ₁γ₄
    _GAMMA_CACHE[10] = _g2 @ _g4                             # γ₂γ₄
    _GAMMA_CACHE[11] = _g3 @ _g4                             # γ₃γ₄
    _GAMMA_CACHE[12] = _g1 @ _g5                             # γ₁γ₅
    _GAMMA_CACHE[13] = _g2 @ _g5                             # γ₂γ₅
    _GAMMA_CACHE[14] = _g3 @ _g5                             # γ₃γ₅
    _GAMMA_CACHE[15] = _g4 @ _g5                             # γ₄γ₅
    # 16: γ₃γ₁ · (1+γ₄)/2  (positive parity projector)
    # 先算宇称投影 (I+γ₄)/2 再左乘 γ₃γ₁，保持与参考脚本的乘法次序一致。
    _GAMMA_CACHE[16] = (_g3 @ _g1) @ (0.5 * (_g0 + _g4))
    # 17: γ₃γ₁ · (1-γ₄)/2  (negative parity projector)
    _GAMMA_CACHE[17] = (_g3 @ _g1) @ (0.5 * (_g0 - _g4))

_init_gamma_cache()


def gamma(i: int):
    """返回 DeGrand–Rossi 基下第 ``i`` 个 γ 组合矩阵。

    该函数是 PyQCD 自旋代数的公共入口：按索引 ``0..17`` 从预计算缓存
    取出常量 4×4 复数矩阵，并转换成**当前全局后端**（numpy/cupy/torch）
    的数组。返回值是后端数组（可能是拷贝），而不是模块内部缓存本身，
    因此下游对它做运算或临时修改不会影响后续调用。

    Parameters
    ----------
    i : int
        整数索引，合法范围 ``0..17``；含义见模块级“γ 索引参考表”。
        其中 ``0`` 是单位阵哨兵、``1..3`` 空间 γ、``4`` 时间 γ、
        ``5`` 手征 γ₅、``16/17`` 带宇称投影的 γ₃γ₁ 组合。

    Returns
    -------
    ndarray
        形状 ``(4, 4)`` 的复矩阵（numpy/cupy 后端为 ``complex128``；
        torch 后端按全局复数精度取 ``complex64`` 或 ``complex128``）。
        矩阵元只取 0、±1、±i，无舍入误差。

    Raises
    ------
    ValueError
        当 ``i`` 不在 ``0..17`` 范围内时抛出
        ``"Invalid gamma index {i}. Must be 0..17."``。

    Notes
    -----
    * ``gamma(0)`` 不是欧氏 γ₀；DR 基的时间方向是 ``gamma(4)``。
      ``(I+γ₄)/2`` 这类投影必须写成 ``gamma(0) + gamma(4)``。
    * torch 分支只在当前后端为 torch 且全局复数精度与 ``complex128``
      不一致时做一次 ``.to(complex_dtype())``，保证与 torch 数据数组
      （可能为 complex64）混合 einsum 时不报 dtype 冲突。
    * 缓存 ``_GAMMA_CACHE`` 在模块导入时由 ``_init_gamma_cache`` 填满，
      本函数只读，不做动态计算。

    Examples
    --------
    >>> g5 = gamma(5)          # diag(1, 1, -1, -1)
    >>> g5.shape
    (4, 4)
    """
    backend = get_backend()
    if i not in _GAMMA_CACHE:
        raise ValueError(f"Invalid gamma index {i}. Must be 0..17.")
    # 从常量缓存构造当前后端数组；backend.asarray 负责设备/精度适配。
    t = backend.asarray(_GAMMA_CACHE[i])
    if get_backend_name() == 'torch' and t.dtype.is_complex:
        from ..tools._torch_backend import complex_dtype  # torch 按需引入
        if t.dtype != complex_dtype():
            # 跟随全局复数精度（complex64/complex128），避免与数据数组混合报错。
            t = t.to(complex_dtype())
    return t


def _transpose_sign(matrix):
    """返回实/复矩阵的转置宇称：``Mᵀ = +M`` → +1，``Mᵀ = -M`` → -1。

    仅供 ``GAMMA_PROPERTIES`` 构造使用（模块导入期，对 numpy 常量矩阵
    逐元素精确比较，``rtol=atol=0``）。DR 基 γ 矩阵除单位阵外通常为
    反对称（或对称），因此该符号就是转置反交换/对易关系的编码。

    Raises
    ------
    ValueError
        当矩阵既非严格对称也非严格反对称时抛出。
    """
    transposed = np.asarray(matrix).T
    if np.allclose(transposed, matrix, rtol=0.0, atol=0.0):
        return 1
    if np.allclose(transposed, -matrix, rtol=0.0, atol=0.0):
        return -1
    raise ValueError("gamma matrix is neither symmetric nor antisymmetric")


# ── Gamma properties: transpose sign for each gamma ─────────────────
# 由实际 DR 常量矩阵逐位计算（而非硬编码表），避免常量矩阵修改后表失同步。
# 结构：'gamma_{i}' -> {'T': (+1 或 -1,)}，i = 1..17（不含单位阵 gamma_0）。
# 下游 contraction/_baroperator 与 _autowick 读取 ['T'][0] 作为转置/交换符号。
GAMMA_PROPERTIES = {
    f'gamma_{i}': {'T': (_transpose_sign(_GAMMA_CACHE[i]),)}
    for i in range(1, 18)
}


# ═══════════════════════════════════════════════════════════════════
# Utility: Map index list to gamma array stack
# ═══════════════════════════════════════════════════════════════════

def tran_indx_to_gamma(indx):
    """把 γ 索引（标量、列表或数组）映射为 γ 矩阵或矩阵栈。

    该工具主要用于 ``PFF_Mom_to_gamma_new`` 返回的指标组合表批量转成
    实际 γ 矩阵数组，也供下游按张量形状的索引数组取 γ。

    Parameters
    ----------
    indx : int, list of int, or ndarray
        γ 索引。Python 标量整数直接返回单个矩阵；列表/数组按原 shape
        批量映射。数组元素应位于 0..17（越界由 ``gamma`` 抛
        ``ValueError``）。

    Returns
    -------
    ndarray
        * ``indx`` 为标量整数：形状 ``(4, 4)``；
        * ``indx`` 为 array-like：形状 ``(*indx.shape, 4, 4)``，
          最后一维 4 是 γ 的行，倒数第二维 4 是列，前面的轴与输入
          索引数组一一对应。

    Notes
    -----
    实现上对非标量输入先用 ``numpy.asarray`` 统一，再逐个调用 ``gamma``
    后 stack；因此当后端的 γ 为 torch 复数数组时，numpy.asarray 会按
    numpy 转换规则处理（通常仍得到 numpy 矩阵栈，用于静态指标表）。
    """
    import numpy as _np

    if isinstance(indx, list):
        indx = _np.asarray(indx)

    if isinstance(indx, (int, _np.integer)):
        return gamma(int(indx))

    indx_shape = list(indx.shape)
    indx_flat = indx.reshape(-1)
    # 展平后逐个取 γ，再还原为 (*idx_shape, 4, 4) 的矩阵栈。
    _gamma_stack = _np.asarray([gamma(int(x)) for x in indx_flat])
    return _gamma_stack.reshape(indx_shape + [4, 4])


def gamma_index(g):
    """γ 矩阵稀疏分解 ``(value,row,col)``（照抄 sush gamma_matrix.gamma_index）。

    对 4×4 复数矩阵按行主序提取非零元，最多记录 4 个（DR γ 组合最多
    4 个非零元）；不足 4 个的位置在输出尾部补零（value=0,row=0,col=0）。
    用于把稀疏 γ 矩阵压缩为等长数组以便批量运算/参考脚本兼容。

    Parameters
    ----------
    g : array-like, shape (4, 4)
        γ 矩阵（复数或实数）。

    Returns
    -------
    tuple(np.ndarray, np.ndarray, np.ndarray)
        ``(value, row, col)``：长度均为 4；``value`` dtype complex，
        ``row``/``col`` dtype int；非零元按行主序排列，尾部零填充。
        若 ``g`` 有超过 4 个非零元，超出部分会在 ``count`` 索引处越界
        （调用方应只传稀疏 γ 结构）。

    Notes
    -----
    * 判定条件为 ``abs(g[i,j]) != 0.0``（精确非零）。
    * 本函数返回 numpy 数组，不随后端；输入可被转换为 ``g[i,j]``
      索引的对象。``g`` 超过二维时按前两维索引（未校验）。
    """
    value = np.zeros((4), dtype=complex)
    row = np.zeros((4), dtype=int)
    col = np.zeros((4), dtype=int)
    count = 0
    # 按行主序遍历 4×4 矩阵；前 4 个非零元依次写入 value/row/col。
    # DR γ 矩阵最多 4 个非零元（单位阵/稀疏组合），故数组长度固定为 4。
    for i in range(4):
        for j in range(4):
            if np.abs(g[i, j]) != 0.0:
                value[count] = g[i, j]
                row[count] = i
                col[count] = j
                count += 1
    return value, row, col


def PFF_Mom_to_gamma_new(Mom, allow_t: bool = False):
    """PFF 投影的 γ 指标组合表（照抄 sush gamma_matrix.PFF_Mom_to_gamma_new）。

    根据给定动量（每个动量只保留非零分量方向），用 Levi-Civita 张量的
    非零元生成对应的 γ 指标对（两个指标描述一个 γ 组合）及其矩阵栈。
    这是冻结参考脚本中“动量 → Dirac 结构基”的静态映射，列于私有
    ``_gamma.py`` 以兼容上游调用。

    Parameters
    ----------
    Mom : list of list of int/float
        动量列表，每个动量形如 ``[pz, py, px]``（注意源码会把每个动量
        ``x[::-1]``，再与 ``[1,2,3,4]`` 的 DR 指标约定对应）。
    allow_t : bool, default False
        False 时使用 3 维 Levi-Civita（空间动量，``Mom_list`` 直接逆序）；
        True 时把时间分量 1 前置后再逆序，使用 4 维 Levi-Civita
        （``[1] + x`` 的逆序）。

    Returns
    -------
    tuple
        ``(gamma_indx_list_matrix, gamma_matrix_stack,
        gamma_indx_list_all, gamma_all_matrix_stack)``：

        * ``gamma_indx_list_matrix``：每个动量/组合的 γ 指标矩阵/数组，
          形状通常为 ``(N_mom*N_comb, 2, 2)`` 或零动量特例
          ``(1, 16, 2)``（所有 ``(x,y), x,y∈1..4`` 指标对）；
        * ``gamma_matrix_stack``：对应 ``tran_indx_to_gamma`` 后的各
          γ 矩阵（形状 ``(..., 4, 4)``）；
        * ``gamma_indx_list_all``：每个动量用到了哪些 DR 指标 ``1..4``
          （按出现顺序过滤）；
        * ``gamma_all_matrix_stack``：上述指标集合对应的 γ 矩阵栈。

    Notes
    -----
    * 源码中的 ``from . import _cg  # noqa: F401`` 是为保持模块依赖/
      导入顺序的显式占位，不参与计算。
    * 对零动量 ``[[0,0,0]]``（或 ``allow_t`` 下所有分量为零的等价
      情况）走特例分支：直接枚举 ``x,y = 1..4`` 的 16 个指标对，而不是
      用 Levi-Civita 组合。
    * 对非零动量，``k`` 是非零分量位置；``combinations(k, ndim-2)`` 取
      所有方向子集，再查 Levi-Civita 非零元生成 γ 指标对。最后统一
      reshape 为 ``(-1, n_comb*2, 2)``。
    """
    from itertools import combinations

    from . import _cg  # noqa: F401  占位保持模块依赖显式
    from ..tools._base import levi_civita_tensor

    gamma_indx_list_matrix = [[[]]]

    if allow_t is False:
        # 空间 3 维：直接逆序动量，与 DR 指标 1..4 的排列约定对齐。
        lc_tensor = levi_civita_tensor(3)
        Mom_list = [x[::-1] for x in Mom]
    else:
        # 含时间：前置时间分量 1，再整体逆序后使用 4 维 Levi-Civita。
        lc_tensor = levi_civita_tensor(4)
        Mom_list = [([1] + x)[::-1] for x in Mom]

    if Mom_list == [[0, 0, 0]]:
        # 零动量特例：所有 (1..4, 1..4) 的 γ 指标对（16 对）。
        gamma_indx_list_matrix = np.asarray(
            [[[x, y] for x in range(1, 5) for y in range(1, 5)]])
    else:
        for _Mom in Mom_list:
            # 只保留非零动量分量所在的方向索引。
            k = [x_indx for x_indx, x in enumerate(_Mom) if x != 0]

            for l in np.asarray(list(combinations(k, lc_tensor.ndim - 2))):
                gamma_indx_list = [[]]
                if lc_tensor.ndim - 2 == 1:
                    gamma_indx_matrix = lc_tensor[..., l[0]]
                elif lc_tensor.ndim - 2 == 2:
                    gamma_indx_matrix = lc_tensor[..., l[0], l[1]]

                # Levi-Civita 非零元位置 +1 映射到 γ 指标编号 1..4。
                gamma_indx = np.argwhere(gamma_indx_matrix != 0) + 1
                for i in list(gamma_indx):
                    i = [int(x) for x in i]
                    gamma_indx_list += [i]

                gamma_indx_list_matrix += [gamma_indx_list[1:]]

        n_comb = len(list(combinations(k, lc_tensor.ndim - 2)))
        # 去掉初始占位 [[]]，规整为 (总组合数, n_comb*2, 2)。
        gamma_indx_list_matrix = np.asarray(
            gamma_indx_list_matrix[1:]).reshape(-1, n_comb * 2, 2)

    # 每个动量实际用到的 DR 指标集合（按 1..4 顺序过滤出现过的值）。
    gamma_indx_list_all = np.asarray(
        [[x for x in [1, 2, 3, 4] if x in gamma_indx_list_matrix[y]]
         for y in range(len(Mom))])

    return (gamma_indx_list_matrix,
            tran_indx_to_gamma(gamma_indx_list_matrix),
            gamma_indx_list_all,
            tran_indx_to_gamma(gamma_indx_list_all))


def proton_interpolator(variant: str = "Cg5"):
    """质子插值算符对 ``(Γ_src, Γ_sink)``（照抄 donghx 2pt_proton_* L105--138）。

    返回质子两夸克插值旋量结构（sink/source 两侧的 Dirac 矩阵），用于
    2pt 顶点收缩。变体表与 refer/donghx 的 ``interProject1/2`` 一致：

    ============  ==========================  ==========================
    variant       Γ_src                        Γ_sink
    ============  ==========================  ==========================
    ``Cg5``       ``γ₇ = γ₃γ₁``               ``γ₇``
    ``Cg5g3``     ``γ₇ γ₃``                   ``γ₇ γ₃``
    ``Cg5g4``     ``γ₇ γ₄``                   ``γ₇ γ₄``
    ``offdiag01`` ``γ₇ γ₃``                   ``γ₇``
    ``offdiag02`` ``γ₇ γ₄``                   ``γ₇``
    ``offdiag12`` ``γ₇ γ₃``                   ``γ₇ γ₄``
    ============  ==========================  ==========================

    Parameters
    ----------
    variant : str, default ``"Cg5"``
        上述 6 种插值变体之一（大小写敏感）。

    Returns
    -------
    tuple of ndarray
        ``(G_source, G_sink)``，每个为 ``(4, 4)`` 复矩阵（当前后端数组）。
        注意 donghx 的 ``Cγ₅`` 在本 DR 编号表中对应 ``gamma(7)``
        （即 ``γ₃γ₁``），不是 ``gamma(5)``。

    Raises
    ------
    ValueError
        当 ``variant`` 不在上表时抛出 ``unknown interpolator variant``。
    """
    g3, g4, g7 = gamma(3), gamma(4), gamma(7)
    table = {
        "Cg5": (g7, g7),
        "Cg5g3": (g7 @ g3, g7 @ g3),
        "Cg5g4": (g7 @ g4, g7 @ g4),
        "offdiag01": (g7 @ g3, g7),
        "offdiag02": (g7 @ g4, g7),
        "offdiag12": (g7 @ g3, g7 @ g4),
    }
    if variant not in table:
        raise ValueError(f"unknown interpolator variant: {variant}")
    return table[variant]
