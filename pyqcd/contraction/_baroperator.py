"""
强子算符 Hermitian 共轭与 γ 代数符号（电荷共轭/转置/双夸克对称性）
=====================================================================

模块定位
--------
本模块为 ``pyqcd.contraction`` 提供**算符层代数**：
* 解析强子算符 token 列表（夸克/反夸克、γ 插入、``'|'`` 分隔）；
* 计算强子/多强子算符的 Hermitian 共轭（``conjugate_operator`` 等）；
* 由实际 DR γ 矩阵**运行时计算**（而非硬编码）``GAMMA_PROPERTIES``
  （H/T/C 变换符号）与 ``DIQUARK_TRANSPOSE_SIGN``（双夸克转置对称性）；
* 提供双宇称投影 + 反周期时间边界符号翻转 ``parity_and_boundary``。

本模块不接触数据数组（除 parity_and_boundary 的小矩阵收缩），不做
Wick 枚举（在 ``_autowick``）或动态张量收缩（在 ``_dynamic``）。逻辑
照抄 ``lqcddb contraction/baroperator.py``（不 import ``refer``）。

物理背景与约定
--------------
* γ 矩阵取 ``pyqcd.lattice._gamma`` 的 DeGrand–Rossi（DR）基：
  ``gamma(0)=I``、``gamma(1..3)`` 空间、``gamma(4)`` 时间、``gamma(5)``
  手征；模块导入时取 ``_g0.._g5`` 的类 NumPy 版本做离线性质计算
  （torch/cupy 输入经 ``.get()`` 转 host）。
* 电荷共轭矩阵：``C = γ₄ γ₂``（DR 基生产约定），``C⁻¹ = C†``。
* 三个基本变换（对 4×4 矩阵 M 定义，返回符号 s∈{+1,−1} 或 0 哨兵）：
  - ``_H``：Hermitian 共轭 ``Γ^H = γ₄ Γ† γ₄``；
  - ``_T``：转置 ``Γ^T``；
  - ``_C``：电荷共轭 ``C⁻¹ Γ C``。
  符号由 ``_sign(M_ref, M_result)`` 用迹内积判定：若
  ``M_result = s·M_ref``（s=±1）取 s；非比例（如宇称投影 γ16/γ17 在
  C 下 P₊↔P₋、内积为零）返回 0 哨兵。
* ``GAMMA_PROPERTIES``：映射 γ 名 → ``{'H': (sign, name), 'T':
  (sign, name), 'C': (sign, name)}``。覆盖 ``_MAT`` 中的命名结构
  （``"1"``、``"gamma_5"``、``"gamma_0"``..``"gamma_4"``、
  ``"gamma_6"``..``"gamma_8"``、``"gamma_mu"``、
  ``"gamma_5 * gamma_mu"``、``"sigma_mu_nu"``、``"C"`` 及其组合）
  以及自动补齐的 ``"gamma_0".."gamma_17"``（循环后去重）。注意
  ``"gamma_0"`` 的矩阵是 ``_g4_np``（DR 中时间方向 γ₄；沿用参考命名
  把物理 γ₀ 记为 ``gamma_0``/``gamma_4`` 都指向同一矩阵）。
* ``DIQUARK_TRANSPOSE_SIGN``：对 5 个双夸克结构（``C``、``C gamma_5``、
  ``C gamma_mu``、``C gamma_5 * gamma_mu``、``C sigma_mu_nu``）判定
  ``(CΓ)^T = η (CΓ)`` 的 η∈{+1,−1}。
* 强子算符共轭规则：
  - 介子 ``q̄ Γ q``：``q̄ Γ q → q̄ Γ^H q``，按 γ 链逆序取 H 符号；
  - 重子（双夸克型）``(q₁^T C Γ q₂) q₃ → (q̄₁ C Γ q̄₂) q̄₃``：带额外
    负号（重子双夸克转置）+ γ H 符号 + 各双夸克结构转置 η；
  - 一般多夸克：γ 链逆序 H 符号，夸克列表反序并各自翻转 ``^d``。
* 双宇称投影 + 反周期边界（``parity_and_boundary``）::

      P± = ½ (γ₀ ± γ₄) = ½ (I ± γ₄)     （DR 基 gamma(0)=I、gamma(4)=γ₄）
      pp = Σ_{l,i} (P₊)_{l i} M_{... i l}
      pm = Σ_{l,i} (P₋)_{l i} M_{... i l}

  反周期时间边界符号：``t_sink < t_source`` 时 pp 翻号（×−1），
  ``t_sink > t_source`` 时 pm 翻号；输入收缩矩阵末两轴为自旋
  ``(i,l)``，前导轴可批量，输出 ``(..., Nt, Nt)``。

公开 API 一览
-------------
=====================================  ====================================
名称                                    职责
=====================================  ====================================
``Gamma(expr)``                         γ 结构包装：.H()/.T()/.C() 查询
``is_separator(x)``                     是否 ``'|'`` 分隔符
``is_gamma(x)``                         是否已知 γ 结构名
``is_quark(x)``                         是否夸克 token（非分隔/非 γ）
``dagger_quark(q)``                     翻转 ``^d`` 后缀
``split_hadrons(tokens)``               按 ``|`` 切分为强子列表
``classify_structure(body)``            2q→meson / 3q→baryon / 其他 generic
``hermitian_gamma_chain(gammas)``       γ 链 Hermitian 共轭符号与逆序链
``conjugate_meson(quarks,gammas)``      介子共轭
``conjugate_baryon(quarks,gammas)``     重子共轭
``conjugate_generic(quarks,gammas)``    一般多夸克共轭
``conjugate_single_hadron(tokens)``     单个强子共轭
``conjugate_operator(tokens)``          完整算符（多强子）共轭
``transpose_gamma(expr)``               转置符号 (sign,name)
``charge_conjugation_gamma(expr)``      电荷共轭符号 (sign,name)
``diquark_symmetry(expr)``              双夸克转置对称性 η
``parity_and_boundary(M, Nt)``          双宇称投影+反周期边界符号
=====================================  ====================================

内部辅助
--------
``_H``/``_T``/``_C``/``_sign``/``_sigma`` 以及模块常量
``C_mat``/``C_inv``/``_MAT``/``_gamma_vec``。

数据流与上下游
--------------
* 上游：``pyqcd.lattice._gamma.gamma``（DR 矩阵）；仅模块导入时做
  一次矩阵构造（4×4 小矩阵，成本可忽略）。
* 下游：``_autowick.identify_equivalent_diagrams`` 读取
  ``GAMMA_PROPERTIES[gname]['T'][0]`` 计算 γ 交换符号；
  ``_dynamic`` 在 Projection 模式读取 ``GammaRegistry('Projector')``；
  ``parity_and_boundary`` 用于 2pt/3pt 关联函数末端双宇称投影；
  测试/回归覆盖符号表与算符共轭。
* 本模块不 import ``operator``/``renorm``，不写文件。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.contraction import conjugate_operator, parity_and_boundary
    from pyqcd.contraction._baroperator import Gamma, transpose_gamma
    conj = conjugate_operator(['|', 'u^d', 'gamma_5', 'd', '|'])
    # 返回 [sign, '|', 'd^d', 'gamma_5', 'u', '|'] 形式
    print(Gamma('gamma_5').H())        # (sign, name) 元组
    pp, pm = parity_and_boundary(C, Nt=72)  # C shape (..., Nt, Nt, i, l)

注意事项与边界
--------------
1. 本模块在 import 时执行矩阵/符号表构造；要求 ``gamma(0..17)`` 可用
   （后端默认 numpy 或可 ``.get()`` 为 numpy）。若在导入本模块时活动
   后端为 torch 且返回张量不支持 ``.get()``/numpy 转换，则 ``_g*_np``
   仍为 torch 张量，后续 numpy 矩阵运算可能不兼容——常规应在 numpy
   后端下导入（或用可转换 host 的后端配置），或直接使用已构造表。
2. ``GAMMA_PROPERTIES`` 的键集包含 ``_MAT`` 全部命名 + ``gamma_0``..
   ``gamma_17``；``gamma_0`` 同名覆盖（``_MAT`` 初值 gamma_0→_g4_np，
   循环中 ``if gname not in _MAT`` 不再覆盖），因此 ``gamma_0`` 与
   ``gamma_4`` 都对应时间 γ₄。
3. ``_sign`` 对非比例矩阵返回 0 哨兵（如 γ16/γ17 的 C 变换）；这种
   结构不用于实际 Wick 图 γ 插入（仅作自旋投影登记），但调用
   ``Gamma(...).C()`` 时可能得到 ``(0, name)``。
4. ``conjugate_operator`` 返回首元素为 ``float(total_sign)``，其后为
   扁平化 token（强子之间依旧保留 ``|`` 分隔符）；``conjugate_meson``/
   ``conjugate_baryon``/``conjugate_generic`` 返回 list，首项可能为
   int 符号。多强子总符号相乘后转 float。
5. ``parity_and_boundary`` 不检查 ``Nt`` 与输入时间轴长度一致（依赖
   广播；若不一致会报错或产生意外结果）；输入末两轴必须是
   ``(i,l)`` 自旋指标。投影矩阵由 ``gamma(0)/gamma(4)``（当前后端）
   构造并交给 ``backend.einsum``，而时间轴符号矩阵用 numpy
   ``arange/where`` 生成，因此该函数预期在 numpy 后端/同族数组下
   使用；其他后端混算需调用方保证类型兼容，函数未做跨后端转换。
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from ..lattice._gamma import gamma


# ── Charge conjugation matrix in DR basis: C = γ₄ γ₂ ──────────────

# Get the underlying numpy arrays for computation
_g0 = gamma(0)  # identity
_g1 = gamma(1)  # γ₁
_g2 = gamma(2)  # γ₂
_g3 = gamma(3)  # γ₃
_g4 = gamma(4)  # γ₄
_g5 = gamma(5)  # γ₅

# Move to numpy for offline computation of properties
_g0_np = _g0.get() if hasattr(_g0, 'get') else _g0
_g1_np = _g1.get() if hasattr(_g1, 'get') else _g1
_g2_np = _g2.get() if hasattr(_g2, 'get') else _g2
_g3_np = _g3.get() if hasattr(_g3, 'get') else _g3
_g4_np = _g4.get() if hasattr(_g4, 'get') else _g4
_g5_np = _g5.get() if hasattr(_g5, 'get') else _g5

C_mat = _g4_np @ _g2_np           # Charge conjugation matrix C = γ₄ γ₂
C_inv = C_mat.conj().T             # C^{-1} = C† (C is unitary)


def _H(M):
    """Dirac Hermitian 共轭 ``Γ^H = γ₄ Γ† γ₄``（Euclidean DR 基）。

    先取矩阵复共轭转置 ``M†``，再左右乘时间 γ 矩阵 ``γ₄``。对 DR 基
    的 γ 结构，这给出正确的 ``Γ^H = γ₄ Γ† γ₄``；用于 ``GAMMA_PROPERTIES``
    的 H 符号与 ``hermitian_gamma_chain``。
    """
    return _g4_np @ M.conj().T @ _g4_np


def _T(M):
    """普通矩阵转置 ``Γ^T``（无额外 γ 因子）。"""
    return M.T


def _C(M):
    """电荷共轭变换 ``C⁻¹ Γ C``（``C = γ₄γ₂``，``C⁻¹=C†``）。"""
    return C_inv @ M @ C_mat


def _sign(M_ref, M_result):
    """判定 ``M_result`` 是否为 ``M_ref`` 的 ±1 倍，返回符号或 0 哨兵。

    用复矩阵内积 (Hilbert–Schmidt) 比：
    ``ratio = Tr(M_ref† M_result) / Tr(M_ref† M_ref)``；若实部为 +1
    返回 +1、为 −1 返回 −1（阈值 1e-12），否则返回 0。

    For non-proportional cases (e.g. parity projectors γ16/γ17 under charge
    conjugation, where C maps P₊→P₋ and the overlap vanishes), returns 0.
    Such matrices never appear as operator gamma insertions in the Wick
    contractions used here (they are only registered as spin projectors), so
    the 0 sentinel is never consulted for actual diagram equivalence.

    分母接近 0（病态/零矩阵）也返回 0，避免除零。
    """
    num = np.trace(M_ref.conj().T @ M_result)
    den = np.trace(M_ref.conj().T @ M_ref)
    if abs(den) < 1e-12:
        return 0
    ratio = num / den
    if np.abs(ratio.real - 1.0) < 1e-12:
        return +1
    if np.abs(ratio.real + 1.0) < 1e-12:
        return -1
    return 0


# Gamma vector for index-parametrised structures
# 顺序 [γ₄, γ₁, γ₂, γ₃]：索引 0 对应时间，1..3 对应空间 x,y,z。
_gamma_vec = [_g4_np, _g1_np, _g2_np, _g3_np]


def _sigma(mu, nu):
    """Euclidean σ_{μν} = ½[γ_μ, γ_ν]（``γ_vec`` 按 [t,x,y,z] 索引）。"""
    return 0.5 * (_gamma_vec[mu] @ _gamma_vec[nu]
                  - _gamma_vec[nu] @ _gamma_vec[mu])


# Mapping: name → representative 4×4 complex matrix
_MAT = {
    "1":                      _g0_np,
    "gamma_5":                _g5_np,
    "gamma_0":                _g4_np,
    "gamma_1":                _g1_np,
    "gamma_2":                _g2_np,
    "gamma_3":                _g3_np,
    "gamma_4":                _g4_np,
    "gamma_6":                _g2_np @ _g3_np,
    "gamma_7":                _g3_np @ _g1_np,
    "gamma_8":                _g1_np @ _g2_np,
    "gamma_mu":               _g4_np,                    # μ = 0 (time)
    "gamma_5 * gamma_mu":     _g5_np @ _g4_np,           # μ = 0
    "sigma_mu_nu":            _sigma(0, 1),              # (μ,ν) = (0,1)
    "C":                      C_mat,
    "C * gamma_5":            C_mat @ _g5_np,
    "C * gamma_mu":           C_mat @ _g4_np,            # μ = 0
    "C * gamma_5 * gamma_mu": C_mat @ _g5_np @ _g4_np,   # μ = 0
    "C * sigma_mu_nu":        C_mat @ _sigma(0, 1),      # (μ,ν) = (0,1)
}

# Also add gamma_X names that wick_contraction might generate
for i in range(18):
    gname = f"gamma_{i}"
    if gname not in _MAT:
        _MAT[gname] = gamma(i).get() if hasattr(gamma(i), 'get') else gamma(i)

# Compute GAMMA_PROPERTIES: H/T/C transformation signs
GAMMA_PROPERTIES = {}
for name, M in _MAT.items():
    GAMMA_PROPERTIES[name] = {
        "H": (_sign(M, _H(M)), name),
        "T": (_sign(M, _T(M)), name),
        "C": (_sign(M, _C(M)), name),
    }

# Compute DIQUARK_TRANSPOSE_SIGN: (C*Γ)^T = η * (C*Γ)
DIQUARK_TRANSPOSE_SIGN = {}
_diquark_names = [
    "C", "C * gamma_5", "C * gamma_mu",
    "C * gamma_5 * gamma_mu", "C * sigma_mu_nu",
]
for name in _diquark_names:
    D = _MAT[name]
    DIQUARK_TRANSPOSE_SIGN[name] = _sign(D, D.T)


@dataclass
class Gamma:
    """按名字查询 γ 结构 Hermitian/转置/电荷共轭性质的包装类。

    ``expr`` 为 ``GAMMA_PROPERTIES`` 的键（如 ``'gamma_5'``、
    ``'C'``、``'C * gamma_5'``、``'sigma_mu_nu'`` 等）。三个方法均返回
    ``(sign, name)`` 元组（``sign ∈ {+1,-1,0}``；0 为非比例哨兵），
    ``name`` 为规范化后的结构名（当前就是 ``expr``）。

    Raises
    ------
    ValueError
        查询未知结构名（不在 ``GAMMA_PROPERTIES``）时抛
        ``"Unknown gamma structure: ..."``。

    Notes
    -----
    dataclass 只承载 ``expr`` 字段；不存储矩阵，不修改全局表。
    """
    expr: str

    def H(self):
        """返回 Hermitian 共轭性质 ``(sign, name)``（``Γ^H = sign·Γ``）。

        ``sign`` 为 +1/−1，非比例结构可能为 0 哨兵；``name`` 为
        ``GAMMA_PROPERTIES`` 中记录的规范名。未登记结构抛
        ``ValueError("Unknown gamma structure: ...")``。无参数。
        """
        if self.expr not in GAMMA_PROPERTIES:
            raise ValueError(f"Unknown gamma structure: {self.expr}")
        return GAMMA_PROPERTIES[self.expr]["H"]

    def T(self):
        """返回转置性质 ``(sign, name)``（``Γ^T = sign·Γ``）。

        ``sign`` ∈ {+1,−1,0}（0 为非比例哨兵）；未登记结构抛
        ``ValueError``。无参数。
        """
        if self.expr not in GAMMA_PROPERTIES:
            raise ValueError(f"Unknown gamma structure: {self.expr}")
        return GAMMA_PROPERTIES[self.expr]["T"]

    def C(self):
        """返回电荷共轭性质 ``(sign, name)``（``C⁻¹ΓC = sign·Γ``）。

        ``sign`` ∈ {+1,−1,0}（0 如宇称投影 P± 互换的非比例情形）；
        未登记结构抛 ``ValueError``。无参数。
        """
        if self.expr not in GAMMA_PROPERTIES:
            raise ValueError(f"Unknown gamma structure: {self.expr}")
        return GAMMA_PROPERTIES[self.expr]["C"]


# ═══════════════════════════════════════════════════════════════════
# Operator parsing utilities
# ═══════════════════════════════════════════════════════════════════

def is_separator(x: str) -> bool:
    """判断 token 是否为强子分隔符 ``'|'``（精确字符串相等）。

    Parameters
    ----------
    x : str
        单个算符 token。

    Returns
    -------
    bool
        ``x == '|'`` 时为 True。
    """
    return x == "|"


def is_gamma(x: str) -> bool:
    """判断 token 是否为已知 γ 结构名（成员在 ``GAMMA_PROPERTIES``）。

    Parameters
    ----------
    x : str
        单个算符 token（如 ``'gamma_5'``、``'C * gamma_mu'``）。

    Returns
    -------
    bool
        是否为 ``GAMMA_PROPERTIES`` 的键。
    """
    return x in GAMMA_PROPERTIES


def is_quark(x: str) -> bool:
    """判断 token 是否按“夸克”处理（非分隔符且非已知 γ 结构名）。

    注意：本判定不检查是否为合法味名，任何其他字符串（例如未登记的
    γ 名或拼写错误）都会被当作夸克；这是参考实现的宽松约定。

    Parameters
    ----------
    x : str
        单个算符 token。

    Returns
    -------
    bool
        若既不是 ``'|'`` 也不在 ``GAMMA_PROPERTIES`` 则 True。
    """
    if is_separator(x):
        return False
    if is_gamma(x):
        return False
    return True


def dagger_quark(q: str) -> str:
    """翻转夸克 token 的 dagger 标记：``'q' ↔ 'q^d'``。

    若字符串中含 ``'^d'`` 则删除所有 ``'^d'`` 子串（``str.replace``
    替换全部）；否则在末尾追加 ``'^d'``。例如 ``'u'→'u^d'``、
    ``'u^d'→'u'``、``'d^d^d'→'d'``（极端情形按 replace 语义）。

    Parameters
    ----------
    q : str
        夸克/反夸克 token。

    Returns
    -------
    str
        翻转 dagger 后的 token；不修改原字符串。
    """
    if "^d" in q:
        return q.replace("^d", "")
    return q + "^d"


def split_hadrons(tokens: List[str]) -> List[List[str]]:
    """把扁平 token 列表按成对 ``'|'`` 切分为强子列表。

    状态机：遇到第一个 ``'|'`` 开始一个强子（``current=['|']``），
    遇到下一个 ``'|'`` 时加入该强子并结束；每个强子保留首尾 ``'|'``。
    若输入以非分隔符开头（在首个 ``'|'`` 前有 token），这些 token 会
    附加到 ``current=[]`` 中，直到遇到 ``'|'`` 被重置（可能丢失前导
    杂项——输入应规范地以 ``'|'`` 开头/结尾）。未闭合的强子不会加入
    结果。返回 ``list[list[str]]``。
    """
    hadrons = []
    current = []
    inside = False
    for x in tokens:
        if x == "|" and not inside:
            current = ["|"]
            inside = True
        elif x == "|" and inside:
            current.append("|")
            hadrons.append(current)
            inside = False
        else:
            current.append(x)
    return hadrons


def classify_structure(body: List[str]) -> str:
    """按强子内部（去掉 ``|`` 的 body）夸克数分类，决定共轭分支。

    夸克由 ``is_quark`` 判定（非 ``|`` 非 γ 名）。返回 ``'meson'``
    （2 夸克）、``'baryon'``（3 夸克）或 ``'generic'``（其他数量，
    含 0/1/4+）。

    Parameters
    ----------
    body : list of str
        单个强子去掉首尾 ``'|'`` 的 token 列表。

    Returns
    -------
    str
        ``'meson'`` / ``'baryon'`` / ``'generic'`` 之一。

    Notes
    -----
    仅按夸克数判定，不检查是否有双夸克/γ 结构；供
    ``conjugate_single_hadron`` 分派。
    """
    n_quark = sum(is_quark(x) for x in body)
    if n_quark == 2:
        return "meson"
    if n_quark == 3:
        return "baryon"
    return "generic"


def hermitian_gamma_chain(gammas: List[str]) -> Tuple[int, List[str]]:
    """γ 链的 Hermitian 共轭：``(G₁G₂…Gₙ)^H = Gₙ^H … G₂^H G₁^H``。

    逆序遍历 γ 链，每次查 ``Gamma(g).H()`` 得 ``(sign, name)``，把符号
    相乘、把规范化后的结构名按逆序追加。返回
    ``(total_sign, new_chain)``。

    Parameters
    ----------
    gammas : list of str
        γ 结构名序列（可为空；空则返回 ``(1, [])``）。

    Returns
    -------
    tuple[int, list[str]]
        ``(符号乘积, 共轭后的 γ 链)``。

    Raises
    ------
    ValueError
        任一 γ 名不在 ``GAMMA_PROPERTIES``（来自 ``Gamma.H()``）。
    """
    sign = 1
    new_chain = []
    for g in gammas[::-1]:
        GG = Gamma(g)
        s, gg = GG.H()
        sign *= s
        new_chain.append(gg)
    return sign, new_chain


# ═══════════════════════════════════════════════════════════════════
# Hadron operator conjugation
# ═══════════════════════════════════════════════════════════════════

def conjugate_meson(quarks, gammas):
    """介子算符 Hermitian 共轭：``q̄ Γ q → q̄ Γ^H q``。

    对双夸克介子，共轭交换正反夸克位置（把 quarks[1] 变 dagger 后放
    在 γ 前、quarks[0] 变 dagger 后放在 γ 后），γ 链按
    ``hermitian_gamma_chain`` 逆序取 H；总符号为 H 符号乘积（初值 +1）。

    Parameters
    ----------
    quarks : sequence of str, length 2
        介子内部按序的夸克 token（第一个为 q，第二个为 q̄）。
    gammas : list of str
        γ 插入结构名列表。

    Returns
    -------
    list
        ``[sign, '|', qbar, *new_gammas, q, '|']``，sign 为 int。
    """
    sign = 1
    gamma_sign, new_gammas = hermitian_gamma_chain(gammas)
    sign *= gamma_sign
    qbar = dagger_quark(quarks[1])
    q = dagger_quark(quarks[0])
    return [sign] + ["|", qbar] + new_gammas + [q, "|"]


def conjugate_baryon(quarks, gammas):
    """重子（双夸克型）算符 Hermitian 共轭：
    ``(q₁^T C Γ q₂) q₃ → (q̄₁ C Γ q̄₂) q̄₃``。

    初始符号 ``-1``（重子双夸克反对称/费米子置换约定），乘 γ 链 H
    符号，再对每个 γ 结构若在 ``DIQUARK_TRANSPOSE_SIGN`` 中则乘其
    ``(CΓ)^T`` 转置对称性 η。夸克重排：quarks[1]→q1、quarks[2]→q2、
    quarks[0]→q3（各自 dagger）；新 γ 链插在 q1 与 q2,q3 之间。

    Parameters
    ----------
    quarks : sequence of str, length 3
        重子内部按序的三个夸克 token。
    gammas : list of str
        γ 插入结构名列表。

    Returns
    -------
    list
        ``[sign, '|', q1, *new_gammas, q2, q3, '|']``。
    """
    sign = -1
    gamma_sign, new_gammas = hermitian_gamma_chain(gammas)
    sign *= gamma_sign
    for g in gammas:
        if g in DIQUARK_TRANSPOSE_SIGN:
            sign *= DIQUARK_TRANSPOSE_SIGN[g]
    q1 = dagger_quark(quarks[1])
    q2 = dagger_quark(quarks[2])
    q3 = dagger_quark(quarks[0])
    return [sign] + ["|", q1] + new_gammas + [q2, q3, "|"]


def conjugate_generic(quarks, gammas):
    """一般多夸克算符 Hermitian 共轭（非 2/3 夸克的 generic 分支）。

    初始符号 +1，乘 γ 链 H 符号；把所有夸克 token 反向排列并各自翻转
    dagger，γ 链放在所有夸克之后、尾 ``|`` 之前。

    Parameters
    ----------
    quarks : sequence of str
        任意长度夸克 token 列表（第 0 个对应原算符最左夸克）。
    gammas : list of str
        γ 插入结构名列表。

    Returns
    -------
    list
        ``[sign, '|', *reversed_daggered_quarks, *new_gammas, '|']``，
        sign 为 int。

    Raises
    ------
    ValueError
        ``gammas`` 含未登记 γ 结构名（来自 ``hermitian_gamma_chain``）。

    Notes
    -----
    该分支不做颜色/双夸克转置修正（仅重排夸克与 γ H 符号），因此
    只对不含重子双夸克结构的通用算符保持参考语义。
    """
    sign = 1
    gamma_sign, new_gammas = hermitian_gamma_chain(gammas)
    sign *= gamma_sign
    new_quarks = [dagger_quark(q) for q in quarks[::-1]]
    return [sign] + ["|"] + new_quarks + new_gammas + ["|"]


def conjugate_single_hadron(tokens: List[str]):
    """对单个强子 token 列表做 Hermitian 共轭。

    要求首尾为 ``'|'``；内部逐个 token 分类为夸克（``is_quark``）或
    γ（``is_gamma``），其他 token 抛 ``ValueError``。按内部夸克数
    （``classify_structure``）分派到 ``conjugate_meson``（2q）、
    ``conjugate_baryon``（3q）或 ``conjugate_generic``。

    Parameters
    ----------
    tokens : list of str
        必须以 ``'|'`` 开头和结尾的单个强子 token 列表。

    Returns
    -------
    list
        共轭后的强子 token 列表（首元素为 int 符号）。

    Raises
    ------
    ValueError
        首尾非 ``'|'`` 或遇到未知 token（既非夸克也非已知 γ）。
    """
    if tokens[0] != "|" or tokens[-1] != "|":
        raise ValueError("Hadron must start/end with '|'")
    body = tokens[1:-1]
    quarks = []
    gammas = []
    for x in body:
        if is_quark(x):
            quarks.append(x)
        elif is_gamma(x):
            gammas.append(x)
        else:
            raise ValueError(f"Unknown token: {x}")
    structure = classify_structure(body)
    if structure == "meson":
        return conjugate_meson(quarks, gammas)
    elif structure == "baryon":
        return conjugate_baryon(quarks, gammas)
    else:
        return conjugate_generic(quarks, gammas)


def conjugate_operator(tokens: List[str]):
    """对完整（可含多个强子的）算符表达式做 Hermitian 共轭。

    Example: ``conjugate_operator(['|', 'u^d', 'gamma_5', 'd', '|'])``
    returns ``[1.0, '|', 'd^d', 'gamma_5', 'u', '|']``

    流程：``split_hadrons`` 按 ``|`` 切分 → 对每个强子调用
    ``conjugate_single_hadron`` → 符号相乘（初值 1）→ 拼接各结果的
    token 部分（保留各自 ``|`` 分隔符）→ 返回 ``[float(total_sign)] +
    final_tokens``。

    Parameters
    ----------
    tokens : list of str
        Operator token list with '|' delimiters.

    Returns
    -------
    list
        ``[sign, token1, token2, ...]`` — conjugate operator with overall
        sign（整体符号为 Python float）。空输入/无完整强子返回 ``[1.0]``。

    Raises
    ------
    ValueError
        某强子首尾缺 ``|`` 或含未知 token（来自 ``conjugate_single_hadron``）。
    """
    hadrons = split_hadrons(tokens)
    total_sign = 1
    final_tokens = []
    for hadron in hadrons:
        result = conjugate_single_hadron(hadron)
        total_sign *= result[0]
        final_tokens.extend(result[1:])
    return [float(total_sign)] + final_tokens


def transpose_gamma(gamma_expr: str):
    """返回 γ 结构的转置符号：``Gamma(gamma_expr).T() -> (sign, name)``。

    Parameters
    ----------
    gamma_expr : str
        已登记的 γ 结构名。

    Returns
    -------
    tuple[int or float, str]
        ``('T' 变换符号, 规范化名称)``。

    Raises
    ------
    ValueError
        未登记结构名。
    """
    G = Gamma(gamma_expr)
    return G.T()


def charge_conjugation_gamma(gamma_expr: str):
    """返回 γ 结构的电荷共轭符号：``Gamma(gamma_expr).C() -> (sign, name)``。"""
    G = Gamma(gamma_expr)
    return G.C()


def diquark_symmetry(gamma_expr: str):
    """返回双夸克结构转置对称性符号 η：``(C*Γ)^T = η·(C*Γ)``。

    ``DIQUARK_TRANSPOSE_SIGN`` 仅登记 5 个双夸克名（``'C'``、
    ``'C * gamma_5'``、``'C * gamma_mu'``、``'C * gamma_5 * gamma_mu'``、
    ``'C * sigma_mu_nu'``）。

    Parameters
    ----------
    gamma_expr : str
        双夸克结构名。

    Returns
    -------
    int
        η（+1 或 -1；若为 0 表示非比例——当前 5 个结构均为 ±1）。

    Raises
    ------
    ValueError
        ``gamma_expr`` 不在 ``DIQUARK_TRANSPOSE_SIGN`` 时抛
        ``"{gamma_expr} is not a diquark structure"``。
    """
    if gamma_expr not in DIQUARK_TRANSPOSE_SIGN:
        raise ValueError(f"{gamma_expr} is not a diquark structure")
    return DIQUARK_TRANSPOSE_SIGN[gamma_expr]


def parity_and_boundary(contrac_nucl_matrix, Nt: int):
    """双宇称投影 + 反周期边界符号翻转（照抄 zhangxin workflow
    ``apply_parity_and_boundary``，源出 donghx 2pt 代码）。

    P± = ½(γ₀ ± γ₄)（DR 基 gamma(0)=identity、gamma(4)=temporal）；
    收缩矩阵按 "li,...il->..." 收缩后得 pp/pm 两组投影关联。
    反周期时间边界约定：t_sink < t_source 时 pp 翻号，
    t_sink > t_source 时 pm 翻号。

    Args:
        contrac_nucl_matrix: (..., t_sink, t_source, i, l) 收缩矩阵
            （末两轴为自旋指标 i,l；支持批量前置维）。
        Nt: 时间格点数。
    Returns:
        (pp, pm)，形状 (..., Nt, Nt)。

    Parameters
    ----------
    contrac_nucl_matrix : array-like, shape (..., Nt, Nt, 4, 4)
        收缩得到的核子矩阵；最后两轴为自旋指标 ``(i,l)``，倒数第 3/4
        轴为 ``(t_sink, t_source)``；可带任意前导批量轴。einsum
        ``"li,...il->..."`` 只要求末两轴长度 4（与 4×4 投影矩阵匹配），
        t 轴长度需与 ``Nt`` 一致以广播符号矩阵。
    Nt : int
        时间格点数（正整数）；生成 ``0..Nt−1`` 的
        ``t_sink<t_source`` / ``t_sink>t_source`` 符号矩阵。

    Returns
    -------
    tuple(ndarray, ndarray)
        ``(pp, pm)``，各与输入去掉末两轴后的形状相同
        （通常 ``(..., Nt, Nt)``）；dtype 由输入与投影矩阵运算决定
        （通常复数）。

    Raises
    ------
    ValueError
        einsum 维度不匹配（末两轴不是 4 或前导轴冲突）等底层错误。

    Notes
    -----
    * 投影矩阵在 DR 基下 ``P± = ½(γ₀ ± γ₄) = ½(I ± γ₄)``，由
      ``gamma(0)±gamma(4)`` 构造（返回当前后端数组）。
    * einsum 模式 ``"li,...il->..."`` 中投影矩阵指标顺序为 ``(l,i)``
      与收缩矩阵末两轴 ``(i,l)`` 按 ``M_{l i} X_{... i l}`` 收缩，
      等价于取 ``Tr(P X)``（矩阵内积，非矩阵乘法），保留所有前导轴
      （含 t_sink,t_source）。
    * 反周期边界符号：``t_sink < t_source`` 的格点位置 pp 乘 −1；
      ``t_sink > t_source`` 的 pm 乘 −1；对角（相等）不翻号。随后
      ``pp * sign_pp`` / ``pm * sign_pm`` 广播到前导批量轴。
    * 该函数不做任何归一化（如除以 2 已在 P± 中）也不做 Γ 链共轭；
      它假设输入已是适当收缩的核子矩阵。
    """
    from ..tools._backend import get_backend

    cp = get_backend()
    # 双宇称投影 P± = ½(γ₀ ± γ₄)；DR 基 gamma(0)=I、gamma(4)=γ₄。
    matrix_pplus = 0.5 * (gamma(0) + gamma(4))
    matrix_pminus = 0.5 * (gamma(0) - gamma(4))

    # 取迹型收缩：P_{l i} X_{... i l}，保留全部前导轴 (..., t_sink, t_source)。
    pp = cp.einsum("li,...il->...", matrix_pplus, contrac_nucl_matrix)
    pm = cp.einsum("li,...il->...", matrix_pminus, contrac_nucl_matrix)

    # 反周期时间边界符号矩阵：t_sink<t_source → pp ×−1；t_sink>t_source → pm ×−1。
    t_sink = np.arange(Nt).reshape(Nt, 1)
    t_source = np.arange(Nt).reshape(1, Nt)
    sign_pp = np.where(t_sink < t_source, -1.0, 1.0)
    sign_pm = np.where(t_sink > t_source, -1.0, 1.0)
    pp = pp * sign_pp
    pm = pm * sign_pm
    return pp, pm
