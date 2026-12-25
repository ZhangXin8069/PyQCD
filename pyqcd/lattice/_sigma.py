"""
Pauli（σ）矩阵：2×2 标准表示与动量收缩（PyQCD 自旋/动量代数辅助）
=========================================================================

模块定位
--------
本模块定义 2×2 Pauli 矩阵 ``σ₀..σ₃``（标准表示），并提供两类
“动量 × σ 矩阵”收缩工具：``Mom_times_sigma``（p·σ，含归一化与可选
4×4 分块对角嵌入）与 ``Mom_cross_sigma``（P×σ 叉积矩阵，三方向分量
``[Z,Y,X]``）。它与 ``_gamma.py`` 同属 ``pyqcd.lattice`` 的基础矩阵层；
主要服务顶点/相位和自旋投影辅助计算，本身不读文件、不做格点求和。

物理约定
--------
* 索引：``0 → σ₀ = I``，``1 → σ₁ = σₓ``，``2 → σ₂ = σ_y``，
  ``3 → σ₃ = σ_z``（标准 Pauli 基）。
* 动量分量序统一为 ``[pz, py, px]``（与 ``_vertex``/``_gluon_ope`` 的
  坐标序 t,z,y,x 对应），因此 ``Mom_times_sigma`` 内部按
  ``σ_array = [σ₃, σ₂, σ₁]`` 与动量分量配对，计算
  ``p·σ = p_x σ_x + p_y σ_y + p_z σ_z``。
* ``Mom_times_sigma`` 会先把动量按模长归一化（``‖p‖ > 1e-12`` 时用
  ``p/‖p‖``，零模返回零矩阵）；这是“单位方向上的 p·σ”，不是原始
  未归一化动量收缩。
* ``upto4dim=True`` 时把 2×2 结果按两块对角嵌入 4×4（``diag(A,A)``），
  用于需要 4 分量 Dirac 结构但实际作用在 Weyl/子块上的场合。
* 所有返回数组由当前全局后端（numpy/cupy/torch）构造，torch 下跟随
  全局复数精度；常量矩阵为 complex128。

公开 API 一览
-------------
==============================  ==========================================
名称                            职责
==============================  ==========================================
``sigma(i)``                    第 i 个 Pauli 矩阵（2×2 后端数组）
``Mom_times_sigma(Mom, upto4dim)``   归一化 ``p·σ``（2×2 或 4×4 块对角）
``Mom_cross_sigma(Mom, upto4dim)``   ``P×σ`` 三方向叉积矩阵
==============================  ==========================================

上下游与调用关系
----------------
* 上游：仅依赖 ``pyqcd.tools._backend.get_backend`` 与 ``_base`` 中的
  ``cached_contract``/``levi_civita_tensor``（延迟导入）。
* 下游：``pyqcd.lattice.__init__`` 导出 ``sigma`` 与
  ``Mom_times_sigma``；自旋投影、顶点动量结构与部分参考脚本调用
  ``Mom_cross_sigma``。``_gamma._transpose_sign`` 等不依赖本模块。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.lattice import sigma, Mom_times_sigma
    sx = sigma(1)                          # [[0,1],[1,0]]
    ps = Mom_times_sigma([0, 0, 1])        # 归一化 (pz=0, py=0, px=1)
    ps4 = Mom_times_sigma([0, 0, 1], upto4dim=True)  # 4×4 diag(ps,ps)

注意事项与边界
--------------
1. ``sigma(0)`` 是单位阵；索引越界抛 ``ValueError``。
2. ``Mom_times_sigma`` 对零动量返回 ``2×2`` 零矩阵（或 4×4 零矩阵），
   而不是 ``I`` 或原始 ``Mom``；这是因为实现中 ``Mom / norm`` 用
   ``norm > 1e-12`` 保护，且不允许 ``0/0`` 产生 NaN。
3. ``Mom_cross_sigma`` 的 ``einsum('...j,kbc,ijk->...ibc')`` 中
   ``sigma_array`` 顺序为 ``[σ₃, σ₂, σ₁]``，与动量 ``[Z,Y,X]`` 一致；
   结果分量 ``i`` 也按 ``[Z,Y,X]`` 排列，下游若需要 xyz 顺序请显式
   重排。
4. 与 ``_gamma.py`` 一样，torch 后端下常量矩阵会自动转成全局复数精度，
   避免与 torch 数据张量混算时 dtype 不匹配。
"""

import numpy as np
from ..tools._backend import get_backend, get_backend_name

# ── Pauli matrices in standard representation ──────────────────────

# σ₀ (identity)
_s0 = np.zeros((2, 2), dtype=complex)
_s0[0, 0] = 1.0
_s0[1, 1] = 1.0

# σ₁ (x)
_s1 = np.zeros((2, 2), dtype=complex)
_s1[0, 1] = 1.0
_s1[1, 0] = 1.0

# σ₂ (y)
_s2 = np.zeros((2, 2), dtype=complex)
_s2[0, 1] = -1j
_s2[1, 0] = 1j

# σ₃ (z)
_s3 = np.zeros((2, 2), dtype=complex)
_s3[0, 0] = 1.0
_s3[1, 1] = -1.0


def sigma(i: int):
    """返回标准表示的 Pauli 矩阵 / 单位阵（当前后端 2×2 复数组）。

    Parameters
    ----------
    i : int
        矩阵索引：
        ``0`` → ``σ₀ = I``；``1`` → ``σ₁ = σₓ``；``2`` → ``σ₂ = σ_y``；
        ``3`` → ``σ₃ = σ_z``。必须为 Python/NumPy 整数，非整数键会因
        字典查找失败同样抛 ``ValueError``。

    Returns
    -------
    ndarray
        形状 ``(2, 2)`` 的复数矩阵；numpy/cupy 为 ``complex128``，
        torch 为全局复数精度（``complex64/complex128``）。

    Raises
    ------
    ValueError
        ``i`` 不在 ``0..3`` 时抛出。

    Notes
    -----
    矩阵常量在模块导入时以 ``complex128`` 定义；本函数用
    ``backend.asarray`` 转成活动后端，并在 torch 下做精度对齐。与
    ``gamma`` 一样返回后端数组（缓存对象的转换结果），调用方不应
    依赖原地修改的持久性。
    """
    backend = get_backend()
    # 局部字典把索引映射到模块级 numpy 常量；未命中即非法索引。
    matrices = {0: _s0, 1: _s1, 2: _s2, 3: _s3}
    if i not in matrices:
        raise ValueError(f"Invalid sigma index {i}. Must be 0..3.")
    t = backend.asarray(matrices[i])
    if get_backend_name() == 'torch' and t.dtype.is_complex:
        from ..tools._torch_backend import complex_dtype  # torch 按需引入
        if t.dtype != complex_dtype():
            t = t.to(complex_dtype())   # 跟随全局复数精度（与数据数组混合不报 dtype 错）
    return t


def Mom_times_sigma(Mom: list = None, upto4dim: bool = False):
    """计算归一化动量的 ``p·σ = p_x σ_x + p_y σ_y + p_z σ_z``。

    输入动量分量按 ``[pz, py, px]`` 排列。实现先把动量除以其欧氏模
    ``‖p‖``（当 ``‖p‖ > 1e-12``；否则置零），再与
    ``[σ₃, σ₂, σ₁]`` 做 einsum 收缩，因此得到的不是未归一化的 p·σ，
    而是方向单位矢量对应的 Weyl 哈密顿量块。

    Parameters
    ----------
    Mom : array-like, shape (..., 3), optional
        动量分量 ``[pz, py, px]``，支持批量前置轴（最后一维长度 3）。
        省略/``None`` 时取 ``[0, 0, 0]``，结果为零矩阵。
    upto4dim : bool, default False
        为 True 时把 ``(..., 2, 2)`` 结果放到 4×4 的分块对角两个 2×2
        块中（``diag(A, A)``），空白处为零；为 False 时直接返回 2×2。

    Returns
    -------
    ndarray
        形状 ``(..., 2, 2)``（``upto4dim=False``）或 ``(..., 4, 4)``
        （``upto4dim=True``），dtype 与动量/后端复数类型一致（实现中
        由 ``sigma_array`` 与动量运算决定，通常为 complex128）。

    Notes
    -----
    * 归一化在 ``norm > 1e-12`` 时进行；零动量不使用 ``0/0``，而是
      ``backend.where`` 选 ``zeros_like(Mom)``，避免 NaN。
    * 收缩模式 ``'...a,abc->...bc'``：``a`` 是动量分量轴（按
      ``Mom=[pz,py,px]`` 与 ``σ_array=[σ₃,σ₂,σ₁]`` 配对），``b,c`` 是
      结果 2×2 自旋指标。这与 ``p·σ = p_xσ_x + p_yσ_y + p_zσ_z`` 等价。
    * 4×4 扩展是纯分块对角嵌入，不涉及 γ 矩阵的 4 分量结构。

    Examples
    --------
    >>> Mom_times_sigma([0, 0, 1]).shape
    (2, 2)
    >>> Mom_times_sigma([0, 0, 1], upto4dim=True).shape
    (4, 4)
    """
    from ..tools._base import cached_contract

    if Mom is None:
        Mom = [0, 0, 0]
    backend = get_backend()
    Mom_array = backend.asarray(Mom)

    # Normalize momentum：计算欧氏模，零模用 eps 阈值保护避免 0/0 产生 NaN。
    norm = backend.sqrt(backend.sum(Mom_array ** 2, axis=-1, keepdims=True))
    eps = 1e-12
    Mom_normalized = backend.where(
        norm > eps,
        Mom_array / norm,
        backend.zeros_like(Mom_array),
    )

    # σ matrices in order: σ_z, σ_y, σ_x（与 Mom=[pz,py,px] 的轴序对齐）
    sigma_array = backend.asarray([sigma(3), sigma(2), sigma(1)])
    result = cached_contract('...a,abc->...bc', Mom_normalized, sigma_array)

    if upto4dim:
        # 分块对角嵌入：把同一个 2×2 结果复制到 (0:2,0:2) 与 (2:4,2:4)。
        shape = result.shape[:-2] + (4, 4)
        expanded = backend.zeros(shape, dtype=result.dtype)
        expanded[..., :2, :2] = result
        expanded[..., 2:, 2:] = result
        return expanded

    return result


def Mom_cross_sigma(Mom=None, upto4dim: bool = False):
    """计算 ``P×σ`` 叉积矩阵的三方向分量（照抄 sush sigma_matrix.Mom_cross_sigma）。

    用三维 Levi-Civita 张量收缩动量与 Pauli 矩阵：
    ``(P×σ)_i = ε_{ijk} P_j σ_k``。内部 ``sigma_array`` 顺序为
    ``[σ₃, σ₂, σ₁]``，动量分量序为 ``[Z, Y, X]``，返回结果分量 ``i``
    同样按 ``[Z, Y, X]`` 排列，而不是通常的 xyz 顺序。

    Parameters
    ----------
    Mom : array-like, shape (..., 3), optional
        动量分量 ``[pz, py, px]``（组件标签 Z,Y,X）。省略时取
        ``[0, 0, 0]``（返回全零）。
    upto4dim : bool, default False
        为 True 时把 ``(..., 3, 2, 2)`` 中每个 2×2 块对角嵌入 4×4，
        得到 ``(..., 3, 4, 4)``；为 False 时返回 ``(..., 3, 2, 2)``。

    Returns
    -------
    ndarray
        形状 ``(..., 3, 2, 2)`` 或 ``(..., 3, 4, 4)`` 的复数组；
        轴 ``-3`` 是叉积分量（Z,Y,X），最后两轴是 Pauli 自旋矩阵指标。

    Notes
    -----
    收缩模式 ``'...j,kbc,ijk->...ibc'``：``j`` 为动量轴，``i`` 为
    Levi-Civita 第一指标（结果叉积分量），``k`` 为 Pauli 矩阵索引，
    ``b,c`` 为自旋矩阵行/列。这里**不**对动量做归一化，与
    ``Mom_times_sigma`` 的单位方向约定不同。
    """
    backend = get_backend()
    from ..tools._base import cached_contract, levi_civita_tensor

    if Mom is None:
        Mom = [0, 0, 0]
    sigma_array = backend.asarray([sigma(3), sigma(2), sigma(1)])
    levi = levi_civita_tensor(3)

    PSigma = cached_contract('...j,kbc,ijk->...ibc',
                             backend.asarray(Mom), sigma_array, levi)

    if upto4dim:
        # 每个 2×2 分量块都嵌到 4×4 的对角两块；注意此时结果轴顺序为
        # (..., 3, 4, 4)，轴 -3 仍是叉积分量而不是 4×4 的行。
        PSigma_shape = PSigma.shape[:-2] + (4, 4)
        result = backend.zeros(PSigma_shape, dtype=PSigma.dtype)
        result[..., :, :2, :2] = PSigma
        result[..., :, 2:, 2:] = PSigma
    else:
        result = PSigma

    return result
