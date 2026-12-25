"""
SU(2) Clebsch–Gordan 系数（自旋/同位旋角动量代数）
====================================================

模块定位
--------
本模块是 ``pyqcd.lattice`` 的纯 Python 角动量代数层：计算 SU(2) 的
Clebsch–Gordan（CG）系数，并提供多粒子耦合/分解工具。它不依赖任何
数组后端或格点数据，也不 import ``refer``；整合
``refer/sush/lqcddb/src/lqcddb/base/cg_coeff.py``（SU2combine /
SU2decompose）的语义，改用 **Racah 闭式公式** 实现——不依赖 sympy。
阶乘比经 ``fractions.Fraction`` 精确有理运算，最后只做一次开方取
双精度浮点（精度 ~1e-15）。

物理背景与约定
--------------
* CG 系数 ``⟨j₁ m₁; j₂ m₂ | J M⟩`` 描述两个角动量耦合为总角动量
  的基变换。符号采用 Condon–Shortley（Edmonds）约定；本实现由 Racah
  求和式中的交替符号自然给出（公式见 ``_cg_two``）。
* **半整数角动量** 在内部统一表示为**两倍整数**
  （``j₂ = 2j``、``m₂ = 2m``，故均为整数），避免浮点比较与奇偶性
  判断误差；外部公开 API 仍接受半整数 float（如 0.5, 1.5）或
  int，并会校验其确为半整数（``|2x − round(2x)| ≤ 1e-9``，否则抛
  ``ValueError``）。
* 物理允许条件：``|m₁|≤j₁``、``|m₂|≤j₂``、``|M|≤J``、``m₁+m₂=M``、
  ``|j₁−j₂|≤J≤j₁+j₂``，且 ``j₁+j₂+J`` 为整数（倍数域为偶数）；任一
  不满足则 CG 系数为 0。
* 多粒子耦合有路径简并（相同 ``(J,M)`` 可由不同中间角动量得到）；
  ``SU2combine`` 的键包含中间 J 元组以唯一标识正交耦合路径，
  ``SU2decompose`` 在 N>2 时也必须显式给出 ``intermediate_Js``。

用途
----
多重态/isospin 组合插值算符对（如 I=0/1/5 重子道）收缩的前置权重表：
把风味/同位旋耦合态展开到直积基，或反之合并多粒子态。

公开 API 一览
-------------
=====================================  ======================================
名称                                    职责
=====================================  ======================================
``cg_coefficient(j1,m1,j2,m2,J,M)``     单个 SU(2) CG 系数（float）
``SU2combine(states)``                  多粒子级联耦合：
                                        ``[(j,m),...] -> {(J,M,中间Js): 系数}``
``SU2decompose(j_list,target,intermediate_Js)``
                                        耦合态分解到直积基：
                                        ``-> {(m_1,...,m_N): 系数}``
=====================================  ======================================

数据流与调用方
--------------
* 上游：仅 Python 标准库 ``fractions``/``functools.lru_cache``/``math``。
* 下游：``pyqcd.lattice.__init__`` 导出三个公开函数；多重态算符与
  同位旋组合权重查询直接调用；``_gamma.py`` 中保留了
  ``from . import _cg  # noqa: F401`` 的显式依赖占位（不参与数值）。
* 本模块输出为纯 Python float/dict，不产生后端数组。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.lattice import cg_coefficient, SU2combine, SU2decompose

    # 两个 spin-1/2 耦合到 J=1, M=0 的 CG 系数（= 1/√2）
    c = cg_coefficient(0.5, 0.5, 0.5, -0.5, 1.0, 0.0)
    coupled = SU2combine([(0.5, 0.5), (0.5, -0.5)])
    # {(1.0, 0.0, ()): 0.707106..., (0.0, 0.0, ()): 0.707106...}
    expanded = SU2decompose([0.5, 0.5], (1.0, 0.0))

注意事项与边界
--------------
1. 半整数判定用近似阈值 ``1e-9``；传入 NaN/inf 或非半整数（如 0.3）
   会在 ``_two`` 中抛 ``ValueError``（NaN 的 round 转换可能先抛
   ``ValueError``/``OverflowError``，同样视为非法输入）。
2. ``_cg_two`` 是带 ``@lru_cache(maxsize=None)`` 的纯函数缓存，输入
   为倍数整数；缓存会随调用增长但只包含小整数元组，常用于格点角动量
   谱（j ≤ 数），无显式清理接口。
3. ``SU2combine`` 对 N=1 直接返回 ``{(j1,m1,()): 1.0}``；N≥2 时中间
   耦合 J 键为除最后一步外（``step_i < len(parsed)-1``）的中间 J 元组
   （注意 N=2 时键的中间元组为空 ``()``，因为唯一一步就是最后一步）。
4. ``SU2decompose`` 当 N>2 且未提供 ``intermediate_Js`` 时抛
   ``ValueError("N>2 时必须提供 intermediate_Js")``；N=2 时内部
   ``int_two=[]``，相当于无中间 J。
5. 多个路径得到相同基矢键时会累加系数（如 ``results[key] = ... +``），
   零系数项在返回前被过滤。
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import factorial, sqrt

__all__ = ["cg_coefficient", "SU2combine", "SU2decompose"]


def _two(x):
    """把外部半整数角动量/磁量子数 x 转成内部两倍整数 ``2x``。

    采用四舍五入取整后回验 ``|2x − round(2x)| ≤ 1e-9``；这样可以统一
    用整数做奇偶性与组合判断，避免 ``0.5+0.5==1.0`` 类浮点比较问题。
    对 NaN/inf 或 0.3 这类非半整数输入抛 ``ValueError``（NaN 在
    ``round``/``int`` 处先抛错，同样表示非法输入）。
    """
    t = int(round(2 * float(x)))
    if abs(2 * float(x) - t) > 1e-9:
        raise ValueError(f"非半整数角动量: {x}")
    return t


@lru_cache(maxsize=None)
def _cg_two(j1, m1, j2, m2, J, M):
    """倍数整数参数的 Racah 公式（Fraction 精确求和，带符号）。

    输入为 2j/2m 倍数域；Racah 公式的全部阶乘宗量
    （j1+j2−J、j1±m1、J±M 等）在物理域恒为非负整数，
    即倍数域偶数——以 F(n2)=((n2/2)!) 求值；k 以物理步长（倍数域 2）循环。

    CG = √pref · Σ_k (−1)^k / [k!(j1+j2−J−k)!(j1−m1−k)!(j2+m2−k)!
                                (J−j2+m1+k)!(J−j1−m2+k)!]
    pref = (2J+1)·Δ(j1,j2,J)·Π(m 相关阶乘)，恒正 ⇒ 符号由级数给出。

    计算步骤
    --------
    1. 物理选择定则过滤（|m|≤j、m₁+m₂=M、三角不等式、
       j₁+j₂+J 为偶倍数）；不满足直接返回 0.0，避免后续出现负阶乘。
    2. 用 ``Fraction(factorial(n2//2), 1)`` 定义 ``F(n2)``，把三角
       Δ 因子与 m 相关阶乘以有理数精确相乘得 ``pref``。
    3. 在 k∈[k_lo, k_hi] 以倍数域步长 2（= 物理步长 1）累加
       Racah 级数项；每项分母为 6 个阶乘因子。
    4. ``pref * total²`` 非负，最后一次性浮点开方；符号取
       ``total`` 的符号（Condon–Shortley 约定）。
    """
    if not (abs(m1) <= j1 and abs(m2) <= j2 and abs(M) <= J):
        return 0.0
    if m1 + m2 != M:
        return 0.0
    if not (abs(j1 - j2) <= J <= j1 + j2):
        return 0.0
    if (j1 + j2 + J) % 2:
        return 0.0          # 物理域 j1+j2+J 非整数（倍数域为奇）→ 禁戒耦合

    def F(n2):
        """倍数域表达式 n2 → 物理整数阶乘（n2//2!）。"""
        return Fraction(factorial(n2 // 2), 1)

    # 三角系数 Δ(j1,j2,J) = (j1+j2-J)!(j1-j2+J)!(-j1+j2+J)! / (j1+j2+J+1)!
    tri = F(j1 + j2 - J) * F(j1 - j2 + J) * F(-j1 + j2 + J) \
        / F(j1 + j2 + J + 2)
    # 前置因子 pref = (2J+1)·Δ·Π(j±m)·Π(J±M)，恒非负
    pref = Fraction(J + 1, 1) * tri \
        * F(j1 + m1) * F(j1 - m1) \
        * F(j2 + m2) * F(j2 - m2) \
        * F(J + M) * F(J - M)
    total = Fraction(0)
    # k 的上下界由所有阶乘宗量非负约束取 max/min，与参考实现逐项一致：
    # k ≥ max(0, j2−j1−M, j1+m2−J)，k ≤ min(j1+j2−J, j1−m1, j2+m2)。
    k_lo = max(0, j2 - j1 - M, j1 + m2 - J)
    k_hi = min(j1 + j2 - J, j1 - m1, j2 + m2)
    for k2 in range(k_lo, k_hi + 1, 2):          # 倍数域步长 2 = 物理步长 1
        total += Fraction((-1) ** (k2 // 2), 1) / (
            F(k2) * F(j1 + j2 - J - k2)
            * F(j1 - m1 - k2) * F(j2 + m2 - k2)
            * F(J - j2 + m1 + k2) * F(J - j1 - m2 + k2))
    if total == 0:
        return 0.0
    val_sq = float(pref * total * total)
    sgn = 1.0 if total > 0 else -1.0
    return sgn * val_sq ** 0.5


def cg_coefficient(j1, m1, j2, m2, J, M):
    """单个 SU(2) CG 系数 ``⟨j1 m1; j2 m2 | J M⟩``（float，精确到 ~1e-15）。

    符号约定为 Condon–Shortley（Edmonds）。输入可以是整数或半整数
    Python 数（如 ``0.5, 1.5``）；内部先由 ``_two`` 转成两倍整数再查
    缓存的 ``_cg_two``，因此重复调用相同耦合参数不会重复做阶乘/求和。

    Parameters
    ----------
    j1, m1 : float or int
        第一个角动量及其投影；要求 ``|m1|≤j1`` 且为半整数。
    j2, m2 : float or int
        第二个角动量及其投影；要求 ``|m2|≤j2``。
    J, M : float or int
        耦合后总角动量及投影；必须满足三角不等式与
        ``m1+m2=M``，否则返回 ``0.0``。

    Returns
    -------
    float
        CG 系数（Condon–Shortley 相位）。禁戒耦合返回精确 ``0.0``。

    Raises
    ------
    ValueError
        任一输入不是半整数（经 ``_two`` 校验）。

    Notes
    -----
    返回值不是后端数组；不依赖 numpy/torch。物理上
    ``Σ_{m1,m2} |CG|² = 1``（固定 j1,j2,J），可用于自检。
    """
    return _cg_two(_two(j1), _two(m1), _two(j2), _two(m2),
                   _two(J), _two(M))


def SU2combine(states):
    """多粒子级联耦合：输入 ``[(j1,m1),(j2,m2),...]``，
    输出 ``{(J, M, 中间J元组): 系数}``。

    从左到右逐粒子做角动量加法：每一步把当前已有态的 ``(jp, mp)``
    与下一个粒子的 ``(j2, m2)`` 通过 CG 系数耦合，遍历所有允许的
    中间总角动量 ``J``（倍数域步长 2），系数进行路径累乘；相同
    ``(J, M)`` 的多条耦合路径会叠加。与 lqcddb 一致：N>2 时键中记录
    **除最后一步外** 的全部中间 J 元组（以半整数 float 表示），用于
    唯一标识简并的正交耦合态；N=2 时中间元组为空 ``()``；N=1 时
    返回 ``{(j1, m1, ()): 1.0}``（同样无中间 J）。

    Parameters
    ----------
    states : list of tuple(float/int, float/int)
        各粒子的 ``(j_i, m_i)``。空列表返回空字典。

    Returns
    -------
    dict
        键为 ``(J, M, intermediate_Js)``（J/M 为半整数 float，
        ``intermediate_Js`` 为 float 元组）；值为 float 系数
        （零系数项已过滤）。

    Raises
    ------
    ValueError
        任一 ``j_i``/``m_i`` 非半整数（来自 ``_two``）。

    Notes
    -----
    * 内部以两倍整数保存当前中间 ``(J, M)`` 与中间 J 元组，
      仅在返回时统一除以 2，避免反复走浮点分支。
    * 在循环中 ``new_int = int_js + (J,) if step_i < len(parsed)-1 else
      int_js``：最后一步耦合得到的 J 不写入中间元组，因此 N=2 的
      键中 intermediate_Js 为空，N=3 记录第一步后的中间 J。
    """
    if not states:
        return {}
    parsed = [(_two(j), _two(m)) for j, m in states]
    j1, m1 = parsed[0]
    # 初始态：单粒子直接作为当前 (J,M)，尚无中间 J。
    current = {(j1, m1, ()): 1.0}

    for step_i in range(1, len(parsed)):
        j2, m2 = parsed[step_i]
        nxt = {}
        for (jp, mp, int_js), coeff_prev in current.items():
            # 两倍整数域中 J 从 |jp-j2| 到 jp+j2，步长为 2。
            for J in range(abs(jp - j2), jp + j2 + 1, 2):
                c = cg_coefficient(jp / 2, mp / 2, j2 / 2, m2 / 2,
                                   J / 2, (mp + m2) / 2)
                if c != 0.0:
                    new_int = int_js + (J,) if step_i < len(parsed) - 1 \
                        else int_js
                    key = (J, mp + m2, new_int)
                    nxt[key] = nxt.get(key, 0.0) + coeff_prev * c
        current = nxt
    # 两倍整数还原为半整数 float；过滤数值上为零的路径。
    return {(J / 2, M / 2, tuple(x / 2 for x in int_js)): c
            for (J, M, int_js), c in current.items() if c != 0.0}


def SU2decompose(j_list, target, intermediate_Js=None):
    """将级联耦合态分解到直积基：
    输入各粒子角动量与目标 ``(J, M)``，输出 ``{(m_1,...,m_N): 系数}``。

    这是 ``SU2combine`` 的逆过程：固定目标耦合态 (J,M) 与耦合路径
    （由 ``intermediate_Js`` 指定），逐个求出各粒子磁量子数组合的
    展开系数。实现按递归方式从最后一个粒子开始枚举
    ``m_N ∈ [-j_N, j_N]``（倍数域步长 2），令
    ``m_prev = M - m_N``，由 CG 系数
    ``⟨j_prev m_prev; j_N m_N | J M⟩`` 连接前 N-1 个粒子的耦合态
    ``(j_prev, m_prev)``，再递归分解前 N-1 个粒子。

    Parameters
    ----------
    j_list : sequence of float/int
        各粒子总角动量 ``[j_1, ..., j_N]``。
    target : tuple(float/int, float/int)
        目标耦合态 ``(J, M)``。
    intermediate_Js : sequence of float/int, optional
        中间耦合角动量序列；按递推方向，最后一项是前 N-1 个粒子的
        耦合角动量 ``j_prev``。N>2 时必须提供；N=2 时省略等价于空列表；
        N=1 时忽略（只判断 ``J==j_1`` 且 ``|M|≤J``）。

    Returns
    -------
    dict
        键为长度 N 的磁量子数元组 ``(m_1, ..., m_N)``（float），
        值为展开系数；零系数项被过滤。N=1 时返回 ``{(M,): 1.0}``
        或空字典（J 不匹配时）。

    Raises
    ------
    ValueError
        N>2 且 ``intermediate_Js is None``；或角动量非半整数。

    Notes
    -----
    * 递归调用自身时传入 ``j_list[:-1]`` 与
      ``intermediate_Js[:-1]``，因此 ``intermediate_Js`` 应覆盖
      N-2 个中间耦合（最后一项是 j_1..j_{N-1} 的合成角动量）。
      当 N=2 时内部把 ``int_two`` 设为 ``[]``，后续递归 N=1 时
      ``intermediate_Js`` 为空/None 均可。
    * ``j_prev`` 在 N=2 时取 ``j_two[0]``；N>2 时取 ``int_two[-1]``。
    * 多个分解路径（若同键）会累加，最后过滤掉零系数。
    """
    j_two = [_two(j) for j in j_list]
    J_t, M_t = _two(target[0]), _two(target[1])
    int_two = None if intermediate_Js is None \
        else [_two(j) for j in intermediate_Js]

    if len(j_two) == 1:
        # 单粒子情形：仅当目标 J 与粒子 j 相同且投影合法时有单位系数。
        if J_t == j_two[0] and abs(M_t) <= J_t:
            return {(M_t / 2,): 1.0}
        return {}
    if len(j_two) > 2 and int_two is None:
        raise ValueError("N>2 时必须提供 intermediate_Js")
    if len(j_two) == 2:
        int_two = []

    j_last = j_two[-1]
    j_prev = int_two[-1] if int_two else j_two[0]
    results = {}

    # 枚举最后一个粒子的磁量子数（两倍整数步长 2）。
    for two_m_last in range(-j_last, j_last + 1, 2):
        m_prev = M_t - two_m_last
        if abs(m_prev) <= j_prev:
            cg = cg_coefficient(j_prev / 2, m_prev / 2, j_last / 2,
                                two_m_last / 2, J_t / 2, M_t / 2)
            if cg != 0.0:
                # 递归分解前 N-1 个粒子到 (j_prev, m_prev) 耦合态。
                prev = SU2decompose(
                    [x / 2 for x in j_two[:-1]], (j_prev / 2, m_prev / 2),
                    [x / 2 for x in int_two[:-1]] if int_two else None)
                for m_tuple, coeff_prev in prev.items():
                    key = m_tuple + (two_m_last / 2,)
                    results[key] = results.get(key, 0.0) + coeff_prev * cg
    return {k: v for k, v in results.items() if v != 0.0}
