"""
顺序传播子/时间反演 perambulator（γ₅ 共轭）
============================================

模块定位
--------
``_seqperam`` 提供蒸馏收缩中的**顺序传播子（sequential perambulator）**
构造：用 γ₅-Hermiticity 把源→汇方向的 perambulator 反转为汇→源方向，
供 Wick 缩并中源汇时间顺序互换（如 2pt 的 ``t_source`` 在
``t_sink`` 之后、或 3pt 连接子需要反向传播）时使用。它只做单个数组的
批量张量代数，不读写文件、不做组合枚举；实现照抄
``lqcddb contraction/seqperam.py``（不 import ``refer``）。

物理背景与公式
--------------
在蒸馏/格点 QCD 中，Dirac 传播子的 γ₅-Hermiticity 给出::

    τ_seq(t_sink, t_source) = γ₅ · τ(t_source, t_sink)† · γ₅

（具体时间切片对若传入的是完整 ``(T, d_sink, d_source, ev_sink, ev_source)``
数组，则对本函数而言只是对**每个元素独立**做 γ₅† 夹乘与 Dirac/特征矢
轴交换；时间轴反演由调用方在传入前/后选取正确时间对完成，函数本身
不重排时间轴。）由于 γ₅ 为厄米且 ``γ₅²=I``，该变换对传播子满足
``γ₅ τ γ₅ = τ†`` 的约束，正是时间反演顺序传播子的定义。

张量布局与收缩约定
------------------
* 输入 ``peram`` 典型形状 ``(…, d_sink=4, d_source=4, ev_sink=Nev,
  ev_source=Nev)``；``…`` 可为时间轴 ``T`` 或任意前导批量维。注意
  perambulator 在 PyQCD 蒸馏约定中的标准轴序为
  ``(t_sink, d_sink, d_source, ev_sink, ev_source)``，但本函数只按
  **位置**识别：紧邻最后两维之前的两轴是 Dirac 指标（4×4），最后
  两轴是特征矢空间（Nev×Nev）。
* 实现用单次批量 einsum::

      'ab,...bcef,cd->...dafe'

  以 ``gamma(5)``（DR 基 ``diag(1,1,-1,-1)``）左右夹乘 ``peram.conj()``：
  ``b`` 与左 γ₅ 的列指标收缩，``c`` 与右 γ₅ 的行指标收缩，输出把
  Dirac 轴写为 ``(d,a)``、特征矢轴写为 ``(f,e)``，即同时实现
  Dirac 指标转置/交换与 ``ev_sink↔ev_source`` 交换、并共轭；这正是
  ``γ₅ P† γ₅`` 在批量指标上的显式写法（见 ``seq_peram`` 的 Notes）。
* 输出形状：前导轴与 Dirac 两轴同为 ``(...,4,4)``，最后两轴为
  ``(f,e)`` 即 ``(ev_source, ev_sink)``（与输入最后两轴 ``(e,f) =
  (ev_sink, ev_source)`` 交换）。标准 Nev×Nev 时最后两轴等长，故输出
  与输入形状相同；若 ev_sink/ev_source 长度不同，则输出最后两轴尺寸
  互换。

公开 API
--------
* ``seq_peram(peram)``：返回 γ₅ 共轭后的顺序 perambulator 数组。

上下游与调用方
--------------
* 上游：``pyqcd.tools._base.cached_contract``（带缓存的批量 einsum）、
  ``pyqcd.lattice._gamma.gamma``（DR γ₅ 矩阵）。
* 下游：``pyqcd.contraction.__init__`` 导出 ``seq_peram``；动态缩并
  （按时间标签索引 perambulator，源汇顺序反转时）与测试/回归调用。
* 数据流：输入 perambulator 张量 → 共轭/γ₅ 夹乘/einsum → 同形输出
  张量（活动后端，dtype 由输入与 γ₅ 决定）；不写盘、不做缓存。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.contraction import seq_peram
    P_rev = seq_peram(P)   # P: (...,4,4,Nev,Nev) → 同形 τ_seq
    # 若需对完整时间轴反演，调用方在外部按 t' = -t (mod T) 取切片。

注意事项与边界
--------------
1. 输入必须支持 ``.conj()`` 且末四轴依次为 ``(4,4,Nev,Nev)``；形状
   不匹配会在 ``cached_contract`` 的 einsum 维度检查处报错（本函数
   不做显式 shape 校验）。
2. 本函数**不**重排时间轴，也不检查时间方向；时间反演选择由调用方
   负责（传入的 peram 切片应已是需反转的 (t_source,t_sink) 对或整
   时间数组按时间轴对齐）。
3. 输出为活动后端数组；torch 后端下 ``gamma(5)`` 会按全局复数精度
   适配，但若 ``peram`` 是 torch tensor 且后端未设为 torch（或 dtype
   不匹配），``cached_contract`` 可能出现混合类型错误，调用方需保持
   ``peram`` 与活动后端一致。
4. 该变换不引入额外符号（γ₅ 自伴且为实对角），但会交换 Dirac 指标
   的次序（``(d,a)`` 而非 ``(a,d)``）与特征矢轴次序（``(f,e)``），
   下游继承时需按此轴序解释。
"""

from ..tools._base import cached_contract
from ..lattice._gamma import gamma


def seq_peram(peram):
    """计算顺序（时间反演）perambulator：``γ₅ · peram† · γ₅`` 的批量实现。

    Applies γ₅-Hermiticity to reverse the source→sink direction:

        peram_seq(t_sink, t_source) = γ₅ · peram(t_source, t_sink)† · γ₅

    输入数组按位置解释最后四轴：紧邻最后两轴的两个 4 维轴是 Dirac
    指标 ``(d_sink, d_source)``，最后两轴是特征矢 ``(ev_sink, ev_source)``；
    其前可有时间轴或任意批量维。函数用一次 ``cached_contract`` 完成
    复数共轭、左右 γ₅ 夹乘以及 Dirac/特征矢指标的交换转置。

    The perambulator convention is:
        peram[t_sink, d_sink, d_source, ev_sink, ev_source]
    where the first axis (t_sink) varies with sink time for fixed source.
    （本函数不依赖也不重排时间轴；时间切片选择由调用方完成。）

    Parameters
    ----------
    peram : ndarray-like, shape (..., 4, 4, Nev, Nev)
        Original perambulator. The time axis is the first (or second-to-last
        of the leading batch dimensions) axis.
        Dirac indices: (d_sink=4, d_source=4).
        必须支持 ``.conj()``（NumPy/CuPy/Torch 数组均可）。

    Returns
    -------
    ndarray-like, shape (..., 4, 4, Nev_source, Nev_sink)
        Sequential perambulator: γ₅ · peram† · γ₅（活动后端数组）。
        Hermitian conjugation swaps ev_sink↔ev_source and Dirac indices,
        while γ₅ multiplication handles the spin structure。标准
        ``Nev_sink == Nev_source == Nev`` 时与输入同形状；末两轴不等长
        时输出最后两轴尺寸互换（见 Notes）。

    Raises
    ------
    ValueError
        einsum 维度不匹配（例如最后四轴不是 ``(4,4,Nev,Nev)`` 或
        ``gamma(5)`` 不是 4×4）时由 ``cached_contract``/后端抛出。

    Notes
    -----
    The einsum pattern ``'ab,...bcef,cd->...dafe'`` with inputs
    ``gamma(5), peram.conj(), gamma(5)`` computes::

        out[..., d, a, f, e]
          = Σ_{b,c} (γ₅)_{a,b} · peram*[..., b, c, e, f] · (γ₅)_{c,d}

    where:
        * ``b, c``：被收缩的 Dirac 指标（b 为输入 d_sink、c 为
          d_source）；
        * ``a, d``：左右 γ₅ 留下的指标；输出把 ``d`` 放在 Dirac 轴 1、
          ``a`` 放在 Dirac 轴 2（即输出 Dirac 轴为 ``(d,a)``）；
        * ``e, f``：输入特征矢轴 ``(ev_sink, ev_source)``；输出为
          ``(f, e)``（交换）。

    因为 γ₅ 为实对称对角阵（``diag(1,1,-1,-1)``），上述表达式等价于
    矩阵形式 ``(γ₅ (peram*)[..., :, :, e, f] γ₅)`` 并同时交换 Dirac
    轴与特征矢轴；``peram.conj()`` 提供厄米共轭的复共轭部分，指标
    交换/转置由 einsum 输出模式 ``...dafe`` 完成。
    本函数不引入额外符号，也不修改输入数组。
    """
    return cached_contract(
        'ab,...bcef,cd->...dafe',
        gamma(5), peram.conj(), gamma(5)
    )
