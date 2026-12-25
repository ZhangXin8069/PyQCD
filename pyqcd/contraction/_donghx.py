"""donghx 质子 2pt 显式缩并适配层（固定时间对的参考实现等价复现）。

模块定位
--------
donghx 的质子 2pt 实现先把一个 light perambulator 左右夹上插值矩阵
（``Cγ₅`` 等旋量结构），随后用两项颜色 ε 收缩（VVV 重子顶点）得到
固定 ``(t_sink, t_source)`` 的 Dirac 矩阵。该排列与通用 Wick 字符串
的 gamma 插入位置并不相同，因此这里保留一个小而明确的**参考适配层**：
它逐字复现 refer/donghx 2pt 脚本的 einsum 收缩顺序/形状约定，供
``cross-check`` 与回归使用；它不改变通用 ``contraction._dynamic`` 的
费米子约定，也不 import ``refer``。

物理背景与公式
--------------
对固定时间对 ``(t_sink, t_source)``，质子插值旋量结构用两个插值矩阵
``Γ₁, Γ₂``（由 variant 选，如 ``Γ = γ₇` 表示 ``Cγ₅`` 类比）夹住
light perambulator ``τ``，再做两个颜色 ε（VVV 顶点）收缩::

    transformed = Σ_{g,h,k,...} Γ₁_{g h} τ_{h k b e} Γ₂_{j k}
    term1 = Σ_{a,b,c,d,e,f,j,...} VVV_sink_{a b c} τ_{g j a d}
              transformed_{g j b e} τ_{i l c f} VVV_source_{d e f}
    term2 = Σ ... VVV_sink_{a b c} τ_{g l a f} transformed_{g j b e}
              τ_{i j c d} VVV_source_{d e f}
    result_{i l} = term1_{i l} − term2_{i l}

（具体 einsum 下标见 ``contract_donghx_2pt_pair`` 的 Notes。）
物理上两项对应重子颜色 ε 收缩的两种 Wick 配对（费米子反交换导致
差号），结果仍是未投影的 ``(i,l)`` 的 Dirac 矩阵，后续由
``_baroperator.parity_and_boundary`` 做双宇称投影。

输入/输出约定（固定一个时间对）
-------------------------------
* ``peram``：``(4, 4, Nev, Nev)``，轴为
  ``(d_sink, d_source, ev_sink, ev_source)``；注意这里**不是**完整
  带时间轴的 perambulator，而是单个 (t_sink,t_source) 切片。若误传
  ``(4,4,T,Nev,Nev)`` 之类会被形状校验拒绝。
* ``vvv_sink`` / ``vvv_source``：``(Nev, Nev, Nev)``，分别是 sink 与
  source 重子顶点；**本函数不对两个 VVV 做任何共轭或变换**，源顶点
  是否已按参考实现预先取共轭（如 ``VVV[t_source].conj()``）完全由
  调用方决定并负责，以显式保留参考脚本的复共轭语义。
* 返回 ``(4, 4)``，轴为 ``(i, l)``。
* ``variant`` 与 refer/donghx 插值矩阵选择一致：``Cg5``、``Cg5g3``、
  ``Cg5g4``、``offdiag01``、``offdiag02``、``offdiag12``；对应
  ``(interProject1, interProject2)`` 见 ``_interpolator_pair``。

公开 API
--------
* ``contract_donghx_2pt_pair(peram, vvv_sink, vvv_source, variant='Cg5g4',
  optimize='auto')``：返回固定时间对的 ``(4,4)`` Dirac 矩阵。

内部辅助
--------
``_interpolator_pair(variant)``（插值矩阵对与 variant 校验）、
``_validate_shapes(peram, vvv_sink, vvv_source)``（轴序/形状校验）。

上下游与调用方
--------------
* 上游：``pyqcd.lattice._gamma.gamma``（取 DR γ 组合 3/4/7）、
  ``pyqcd.tools._backend.get_backend``（转换数组到活动后端）、
  ``pyqcd.tools._base.cached_contract``（批量 einsum）。
* 下游：``pyqcd.contraction.__init__`` 导出
  ``contract_donghx_2pt_pair``；回归/契约测试与 2pt 交集核对脚本调用。
  动态收缩主链路不依赖本模块（它是显式适配层）。
* 数据流：单时间对 peram + 两 VVV → 夹插值矩阵的中间张量 → 两项
  收缩差 → ``(4,4)`` 后端矩阵；不写盘。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.contraction import contract_donghx_2pt_pair
    D = contract_donghx_2pt_pair(
        peram_ts,                 # (4,4,Nev,Nev) 单个 (t_sink,t_source)
        VVV[t_sink],              # (Nev,Nev,Nev)
        VVV[t_source].conj(),     # 按参考实现预共轭
        variant="Cg5g4",
    )                              # 返回 (4,4) 未投影 Dirac 矩阵 (i,l)
    # 如需双宇称投影，先按时间轴组装 (..., Nt, Nt, i, l) 再交给
    # parity_and_boundary(matrix, Nt)；D 本身只对应一个 (t_sink,t_source) 对。

注意事项/边界
--------------
1. 形状校验（``_validate_shapes``）要求 ``peram.ndim==4`` 且前两轴
   恰为 ``(4,4)``；``vvv_sink``/``vvv_source`` 必须 3 维且与
   ``Nev=peram.shape[2]`` 匹配（三个 ``Nev`` 轴相等且
   ``peram.shape[2]==peram.shape[3]``）。不满足抛 ``ValueError``。
2. ``variant`` 必须属于 6 个已知名，否则 ``ValueError``（错误消息
   列出可选值）。
3. 本函数不检查输入/输出的后端 dtype 是否一致（``backend.asarray``
   统一转换；混用 torch 时按 adapter 规则）；``optimize`` 原样传给
   ``cached_contract`` 的 einsum 路径参数。
4. 结果仅两项差，不含 γ₅ 共轭/宇称投影；且本函数不消费完整时间轴，
   调用方需自行按 ``(t_sink,t_source)`` 切片组装。
5. 该适配层是“参考实现排列”的独立复现，可能与通用 ``dynamic_contraction``
   的符号/缩并顺序不同；对比时需使用相同的 VVV 数据与共轭约定。
"""

from __future__ import annotations

from ..lattice._gamma import gamma
from ..tools._backend import get_backend
from ..tools._base import cached_contract


_VARIANT_NAMES = {
    "Cg5",
    "Cg5g3",
    "Cg5g4",
    "offdiag01",
    "offdiag02",
    "offdiag12",
}


def _interpolator_pair(variant):
    """返回 refer/donghx 的插值矩阵对 ``(interProject1, interProject2)``。

    矩阵由 DR γ 组合构造（``g7=gamma(7)=γ₃γ₁`` 对应 ``Cγ₅`` 类比、
    ``g3=γ₃``、``g4=γ₄``），变体表：

    ============  ==================  ==================
    variant       interProject1       interProject2
    ============  ==================  ==================
    ``Cg5``       ``γ₇``              ``γ₇``
    ``Cg5g3``     ``γ₇ γ₃``           ``γ₇ γ₃``
    ``Cg5g4``     ``γ₇ γ₄``           ``γ₇ γ₄``
    ``offdiag01`` ``γ₇ γ₃``           ``γ₇``
    ``offdiag02`` ``γ₇ γ₄``           ``γ₇``
    ``offdiag12`` ``γ₇ γ₃``           ``γ₇ γ₄``
    ============  ==================  ==================

    Parameters
    ----------
    variant : str
        上述 6 个名称之一（大小写敏感）。

    Returns
    -------
    tuple[ndarray, ndarray]
        两个 ``(4,4)`` γ 结构矩阵（当前后端数组，由 ``@`` 乘法组合）。

    Raises
    ------
    ValueError
        ``variant`` 不在 ``_VARIANT_NAMES`` 时抛，消息列出全部可选值。
    """
    if variant not in _VARIANT_NAMES:
        choices = ", ".join(sorted(_VARIANT_NAMES))
        raise ValueError(f"unknown donghx 2pt variant {variant!r}; choose {choices}")

    g7 = gamma(7)
    g3 = gamma(3)
    g4 = gamma(4)
    if variant == "Cg5":
        return g7, g7
    if variant == "Cg5g3":
        projector = g7 @ g3
        return projector, projector
    if variant == "Cg5g4":
        projector = g7 @ g4
        return projector, projector
    if variant == "offdiag01":
        return g7 @ g3, g7
    if variant == "offdiag02":
        return g7 @ g4, g7
    return g7 @ g3, g7 @ g4


def _validate_shapes(peram, vvv_sink, vvv_source):
    """校验固定时间对 peram/VVV 的轴序与特征矢维一致，避免把完整时间轴
    误当作 Dirac 轴。

    校验项（失败抛 ``ValueError``）：
    1. ``peram.ndim == 4`` 且前两轴恰为 ``(4, 4)``
       （``(d_sink,d_source,Nev,Nev)``）；
    2. ``vvv_sink``/``vvv_source`` 均为 3 维；
    3. ``peram`` 后两轴相等（``Nev,Nev``）且两 VVV 形状都为
       ``(Nev,Nev,Nev)``；
    4. 上述任一不满足即抛错并给出实际 shape。

    返回 None；只在被 ``contract_donghx_2pt_pair`` 校验后调用。
    """
    if len(peram.shape) != 4 or peram.shape[:2] != (4, 4):
        raise ValueError(
            "peram must have shape (4, 4, Nev, Nev), "
            f"got {peram.shape}"
        )
    if len(vvv_sink.shape) != 3 or len(vvv_source.shape) != 3:
        raise ValueError(
            "vvv_sink and vvv_source must have shape (Nev, Nev, Nev), "
            f"got {vvv_sink.shape} and {vvv_source.shape}"
        )
    nev = peram.shape[2:]
    expected = (nev[0], nev[0], nev[0])
    if nev[0] != nev[1] or vvv_sink.shape != expected \
            or vvv_source.shape != expected:
        raise ValueError(
            "peram and VVV eigenvector axes are incompatible: "
            f"peram={peram.shape}, vvv_sink={vvv_sink.shape}, "
            f"vvv_source={vvv_source.shape}"
        )


def contract_donghx_2pt_pair(peram, vvv_sink, vvv_source,
                             variant="Cg5g4", optimize="auto"):
    """复现 donghx 固定时间对的两项质子 2pt 缩并，返回未投影 Dirac 矩阵。

    收缩流程（固定一个 ``(t_sink,t_source)`` 对，去掉了参考脚本的
    时间轴前沿）：
    1. 取 variant 对应的插值矩阵对 ``Γ₁,Γ₂``；
    2. 夹住 perambulator：
       ``transformed[g,j,b,e] = Σ_{h,k} Γ₁[g,h] peram[h,k,b,e] Γ₂[j,k]``
       （einsum ``"gh,hkbe,jk->gjbe"``）；
    3. 计算两项颜色 ε/顶点收缩：

       * ``term1 = contract("abc,gjad,gjbe,ilcf,def->il", vvv_sink,
         peram, transformed, peram, vvv_source)``；
       * ``term2 = contract("abc,glaf,gjbe,ijcd,def->il", vvv_sink,
         peram, transformed, peram, vvv_source)``；

    4. 返回 ``term1 − term2``，形状 ``(4,4)``（轴 ``(i,l)``）。

    Parameters
    ----------
    peram : ndarray-like, shape (4, 4, Nev, Nev)
        一个 ``(t_sink, t_source)`` 时间对的 light perambulator；
        轴序 ``(d_sink, d_source, ev_sink, ev_source)``。
    vvv_sink, vvv_source : ndarray-like, shape (Nev, Nev, Nev)
        汇、源重子顶点。源顶点是否共轭由调用方决定，以显式保留参考
        实现的 ``np.conj(VVV_sink[t_source])`` 语义（本函数不自动共轭）。
    variant : str, default ``"Cg5g4"``
        插值矩阵变体，见模块说明与 ``_interpolator_pair``。
    optimize : str or bool, default ``"auto"``
        传给 ``cached_contract`` 的 einsum 路径选项。

    Returns
    -------
    ndarray-like, shape (4, 4)
        ``term1 − term2`` 的未投影 Dirac 矩阵（活动后端数组；dtype 由
        输入与插值矩阵运算决定，通常 complex128）。

    Raises
    ------
    ValueError
        形状不符合 ``_validate_shapes`` 契约，或 ``variant`` 未知。

    Notes
    -----
    公式直接对应 refer/donghx 2pt 脚本：

    ``CG5peram_uCG5 = contract("gh,hkbe,jk->gjbe", ...)``（固定一个
    ``t_sink`` 时间对后去掉脚本中的首个 ``t`` 轴）；

    ``term1 = contract("abc,gjad,gjbe,ilcf,def->il", ...)``；

    ``term2 = contract("abc,glaf,gjbe,ijcd,def->il", ...)``。

    输入先经 ``backend.asarray`` 适配活动后端；两次 einsum 通过
    ``cached_contract`` 缓存路径规划/批量执行。``term1 - term2`` 的
    差号来自重子颜色 ε 缩并中两种夸克配对的重排（费米子反交换）。
    """
    backend = get_backend()
    peram = backend.asarray(peram)
    vvv_sink = backend.asarray(vvv_sink)
    vvv_source = backend.asarray(vvv_source)
    _validate_shapes(peram, vvv_sink, vvv_source)

    inter_projector1, inter_projector2 = _interpolator_pair(variant)
    # 夹住 perambulator：Γ₁ (g,h) · peram (h,k,b,e) · Γ₂ (j,k) → (g,j,b,e)。
    transformed = cached_contract(
        "gh,hkbe,jk->gjbe",
        inter_projector1,
        peram,
        inter_projector2,
        optimize=optimize,
    )
    # 第一项颜色/顶点收缩：VVV_sink[abc] peram[g j a d] transformed[g j b e]
    # peram[i l c f] VVV_source[d e f] → (i,l)。
    term1 = cached_contract(
        "abc,gjad,gjbe,ilcf,def->il",
        vvv_sink,
        peram,
        transformed,
        peram,
        vvv_source,
        optimize=optimize,
    )
    # 第二项：交换 f/d 等指标的配对（费米子反交换），同样缩到 (i,l)。
    term2 = cached_contract(
        "abc,glaf,gjbe,ijcd,def->il",
        vvv_sink,
        peram,
        transformed,
        peram,
        vvv_source,
        optimize=optimize,
    )
    # 两项之差即重子 2pt 的未投影 Dirac 矩阵。
    return term1 - term2


__all__ = ["contract_donghx_2pt_pair"]
