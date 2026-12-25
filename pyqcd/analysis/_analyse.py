"""统计分析核心模块（`pyqcd.analysis._analyse`）
===============================================

一、模块定位
------------
本模块是 ``pyqcd.analysis`` 的基础统计/关联函数工具层，逻辑移植并自包含改写
自参考实现 ``lqcddb analyse/analyse.py``，提供：

* 格点动量 → GeV 能量换算 ``Mom2GeV``；
* Jackknife / Bootstrap 重采样（可选协方差）``Jackknife`` / ``Bootstrap``；
* 有效质量提取 ``meff``（log / cosh / GEVP 形式）；
* 3pt/2pt 比值 ``ratio_3pt``（1D 与带源时 2D 两种模式、Wilson link 折叠）；
* 源时平移平均 ``loop_tsrc``（周期/反周期边界）；
* 广义本征值问题 ``solve_gevp``；
* 分组聚合基元 ``mean_over_array_of_list`` / ``sum_over_array_of_list``；
* disconnected 矩阵元构造 ``dis_connect``（PDF / PFF 两模式）；
* 2pt 切片边界符号翻转 ``twopt_slice_boundary``。

本模块不读写文件、不画图、不依赖 ``refer/``；上层工作流（``_ratio2pt``、
``_bare_matrix``、``_proton_energy``、``_tmd_ratio`` 等）与测试通过
``pyqcd.analysis`` 的 re-export 使用这些基元。

二、后端、物理公式与数值约定
----------------------------
* **数组后端**：可选 numpy / cupy（由 ``pyqcd.tools.set_backend`` 设置）。
  ``Jackknife``/``meff``/``ratio_3pt``/``_move_axis_values`` 通过输入对象
  ``type(data).__module__.startswith("cupy")`` 自动识别 cupy，否则按 numpy；
  ``Bootstrap``/``solve_gevp``/``mean_over_array_of_list``/
  ``sum_over_array_of_list``/``dis_connect`` 直接使用 ``get_backend()``。
  原生 numpy 数组在 cupy 全局后端下可能需要先转换，调用方需保持输入与
  后端一致。``ArraySlicer``（``pyqcd.tools._base``）用于任意轴索引/赋值，
  避免不同后端的 API 差异。
* **能量换算**：``single_Q2 = 2π/Nx · (fm2GeV/alttc)`` 是格点动量
  ``2π/Nx`` 对应的物理动量（GeV）；``fm2GeV = 0.197 GeV·fm``，``alttc`` 为
  格距（fm）。``Mom2GeV`` 返回 ``E = sqrt(Q²·p² + M₀²)``。注意历史接口的
  ``Mom`` 约定：**标量按已平方的 ``p²`` 处理**；一维列表
  ``[p0, p1, ...]`` 先求 ``Σp_i²``；二维列表对每行求 ``Σp_i²``。若 ``M0``
  为列表，则对每个质量分支的能量求和（``Σ_m sqrt(Q²p²+m²)``），空质量列表
  返回 0。
* **Jackknife 公式**（``Jackknife``）：对 ``Nconf`` 个样本，第 i 个
  delete-one 样本为 ``(Σall x - x_i)/(N-1)``（axis ``Nconf_axes``）。返回
  ``data_mean = mean(x)``、``data_err = sqrt(N-1)·std(sample)``（后端 std
  默认 ddof=0），可选协方差
  ``cov = (N-1)/N · Σ_i (sample_i-mean)(sample_i-mean)^T``（对 ``cov_axes``
  指定的轴元素展平后形成块矩阵；默认沿去除 ``Nconf_axes`` 与 ``cov_axes``
  的轴广播）。``Nconf=1`` 未做保护，会产生除以零/非有限值。
* **Bootstrap 公式**（``Bootstrap``）：默认每个重采样抽
  ``M = max(Nconf-5, 1)`` 个组态（有放回），共 ``N = Nconf*4`` 个样本。
  **第 0 个样本固定为全部组态的原顺序均值**，第 1..N-1 个样本为
  ``random.choice(Nconf, size=M, replace=True)`` 抽取的均值；输出数组 dtype
  固定为 complex，样本轴放在第 0 维。``data_mean``/``data_err`` 为沿样本轴
  （包含第 0 个全样本均值）的均值与 ddof=0 标准差；可选协方差
  ``cov = (1/N)·Σ_n r_n r_n^T``（中心化用全部 N 个样本的均值）。
* **有效质量**（``meff``）：输入通常为重采样样本数组，输出同形状
  ``meff_sample``（trailing 位置按分支保持 0）与沿配置轴的 ``mean``、
  ``err = std·sqrt(Nconf-1)``（Spearman/jackknife 标准误）：
  * ``'log'``：``m_eff(t) = ln(C(t)/C(t+1)) · (fm2GeV/alttc)``，填充
    ``t=0..Nt-2``（最后一点保持 0）；
  * ``'cosh'``：
    ``m_eff(t) = arccosh((C(t+2)+C(t))/(2C(t+1)))·(fm2GeV/alttc)``，填充
    ``t=0..Nt-3``（最后两点保持 0）；分母加 ``1e-30``，比值 ``<1`` 的位置
    先 clamp 到 1 计算再置 0；
  * ``'GEVP'``：当前实现与 ``'log'`` 完全相同（未调用 ``solve_gevp``）；
  * 未知 ``meff_type`` 不报错，结果保持全 0（无分支命中）。
  复数输入必须显式指定 ``projection``：``'abs'``（模）/``'real'``（实部）/
  ``'imag'``（虚部）；``None`` 时抛 ``ValueError``。实数输入忽略
  ``projection``。
* **3pt/2pt 比值**（``ratio_3pt``）：
  ``R = C₃ / C₂^F(t_sep) · sqrt( C₂^I(t_sep−τ)·C₂^F(τ)·C₂^F(t_sep)
  / [C₂^F(t_sep−τ)·C₂^I(τ)·C₂^I(t_sep)] )``。
  其中 ``C₂^F`` 缺省复用 ``C₂^I``；``sqrt`` 前对 ``num/den`` 做
  ``nan_to_num(nan=0.0)`` 与 ``maximum(...,0)`` 防负值/NaN。两种模式：
  * **1D 模式**（``t_src_axes is None``）：``tau`` 轴长度记为 ``Ntau``，
    2pt 在 ``t_sink`` 轴取 ``t_sep − τ``、``τ``、``t_sep`` 三个切片后与
    3pt 逐元素相乘相除；适用 3pt 无源时维度（源时已平均）的数组。
  * **2D 模式**（给定 ``t_src_axes``）：对每个 ``t_src ∈ [0,Nt_src)``，
    在周期性边界下用模运算定位 ``t_sep_time=(t_src+t_sep)%Nt_src``、
    ``t_ops=(t_src+τ)%Nt_src``、``t_diffs=(t_src+t_sep−τ)%Nt_src``，
    逐源时切片计算比值并回填到 ``ratio_sample`` 的源时位置；输出保留源时
    轴。注意这里假定时间长度为 ``Nt_src`` 且为周期网格。
  * **link 折叠**：若 ``link_fold=True`` 且 ``link_axes is not None``，
    沿 ``link_axes`` 以中心为对称轴，对左右两半（含中心）求平均（参考实现
    ``_fold``），再对 3pt 与两个 2pt 数组同样处理。
  最终返回 ``{'data_sample': ratio_sample, 'data_mean':
  mean(ratio_sample.real, axis=Nconf_axes), 'data_err': std(...)·
  sqrt(Nconf-1)}``（均值/误差均取实部）。
* **源时平移平均**（``loop_tsrc``）：把 ``(tsrc, tsink)`` 二维时间矩阵按
  ``dt = (tsink − tsrc) mod Nt`` 映射到相对时间轴，输出在 ``tsrc`` 轴上长度
  为 1、``tsink`` 轴上长度 ``Nt`` 且坐标为 ``dt`` 的数组。边界符号：
  * ``Ctype='3pt'`` 且 ``Boundary_Conditions='Antiperiodic'``：源时落在最后
    ``t_sep`` 个时间片的行整体乘 ``−1``（``tsrc ∈ [Nt−t_sep, Nt)``）；
  * 其他数组当 ``Boundary_Conditions='Antiperiodic'``：对所有
    ``tsink < tsrc`` 的元素乘 ``−1``（按原索引比较）；
  其他 Boundary/Ctype 组合不翻转。实现在 numpy 副本上操作，不修改输入；
  输入为 cupy 时返回后端 cupy 数组。
* **GEVP**（``solve_gevp``）：对每个时间片 ``t`` 解广义本征方程
  ``C(t) v_n = λ_n C(t₀) v_n``（scipy ``eigh``），特征值取实部；排序规则为
  ``t < t₀`` 升序、``t ≥ t₀`` 降序；随后把每个本征向量按 Euclidean 范数
  归一化（``v / sqrt(diag(V†V))``）再存储。返回特征值 ``(N,Nt)`` 与
  本征向量 ``(N,N,Nt)``。
* **分组聚合**（``mean_over_array_of_list``/``sum_over_array_of_list``）：
  对每个指定轴，把原指标按 ``groupings`` 分组（每组保留组内顺序），
  先 ``take`` 再沿轴求均值/和，最后 ``stack`` 回该轴；验证每组索引在范围
  内、无重复、所有指标恰好覆盖一次。按 ``axes`` 顺序依次处理；后端适配层
  没有 ``reduceat``，故采用 take+stack 的等价语义。
* **disconnected 矩阵元**（``dis_connect``）：把 2pt 与 bubble 样本分别沿
  组态轴减去均值，然后按源时循环做 ``np.roll`` 对齐（2pt 沿去除源轴后的
  sink 轴滚 ``−t``，bubble 沿其源轴滚 ``−t``）；取 ``sink=tsep`` 的 2pt 与
  full bubble 相乘得到 ``term1``；``dtype='PFF'`` 时再构造交换项
  ``term2 = bubble[sink=tsep]·2pt``，在 ``sink=0..tsep`` 填 ``term1``、在
  ``sink=tsep..min(2·tsep+1,Nt)-1`` 填 ``term2``（重叠点在先填后覆盖下取
  ``term2``）；否则（包含 ``'PDF'`` 或任意其它字符串）所有 sink 位置填
  ``term1``。最后沿源时轴求和并保持维度（长度 1）。实现基于 numpy
  （``np.array``/``np.roll``），变量 ``backend`` 仅在源文件末尾一条不可达
  ``return`` 中出现。
* **2pt 切片边界符号**（``twopt_slice_boundary``）：对 ``(Nt,Nt)`` 数组
  ``pp`` 在 ``t_sink < t_source`` 处乘 ``−1``，对 ``pm`` 在
  ``t_sink > t_source`` 处乘 ``−1``，原地修改并返回二元组。

三、公开 API 一览
-----------------
* ``Mom2GeV(Nx, alttc, Mom, M0)``：格点动量/质量 → 能量（GeV）。
* ``Jackknife(data, Nconf_axes=0, only_sample=False, cov_axes=None)``：
  delete-one Jackknife 重采样与可选协方差。
* ``Bootstrap(data, Nconf_axes=0, only_sample=False, cov_axes=None, M=0,
  N=0)``：Bootstrap 重采样（首样本为全样本均值）与可选协方差。
* ``meff(data_sample, alttc, Nconf_axes=0, Nt_axes=1, meff_type='log',
  projection=None)``：有效质量。
* ``ratio_3pt(data_3pt_sample, data_2ptI_sample, data_2ptF_sample=None,
  t_sep=12, Nconf_axes=0, tau_axes=-1, t_sink_axes=-1, t_src_axes=None,
  link_axes=None, link_fold=False)``：3pt/2pt 比值。
* ``loop_tsrc(data, indx=None, Boundary_Conditions='Periodic',
  Ctype='2pt', t_sep=0)``：源时平移平均与边界符号。
* ``solve_gevp(C, t0)``：GEVP 求解（返回特征值、本征向量）。
* ``mean_over_array_of_list(arr, axes, groupings)`` /
  ``sum_over_array_of_list(arr, axes, groupings)``：按索引分组聚合。
* ``dis_connect(data_2pt_sample, data_bubble_sample, Nconf_axes, t_src_axes,
  t_sink_axes, tsep, dtype='PDF')``：disconnected 矩阵元构造。
* ``twopt_slice_boundary(pp, pm)``：twopt 切片边界符号翻转（原地）。
* 模块常量 ``plot_analyse_marker`` / ``plot_analyse_color``：旧分析脚本
  使用的标记与配色表。
* 私有辅助：``_errstate(backend)``、``_move_axis_values(values, source_axis,
  target_axis)``，以及 ``ratio_3pt`` 内嵌的 ``_fold``。

四、数据流与上下游
------------------
* **上游**：本模块只接收 numpy/cupy 数组与标量参数，不读取文件；输入通常
  来自 ``pyqcd.vertex``/``pyqcd.contraction`` 的关联函数产物或测试合成数据。
* **下游**：``pyqcd.analysis.__init__`` 把全部公开函数 re-export 到
  ``pyqcd.analysis``；``_ratio2pt``/``_bare_matrix``/``_tmd_ratio`` 等模块
  以及 ``pyqcd.pipeline``/``pyqcd.testing`` 调用这些基元。返回值统一为
  ``dict``（键 ``data_sample``/``data_mean``/``data_err``/可选
  ``data_cov``）或数值/数组/二元组。

五、最小使用示例
----------------
.. code-block:: python

    import numpy as np
    from pyqcd.analysis import (
        Mom2GeV, Jackknife, meff, ratio_3pt, loop_tsrc, solve_gevp,
    )

    # 1) 动量→能量（标量 Mom 按 p^2 解释）
    E = Mom2GeV(Nx=24, alttc=0.1053, Mom=[0, 0, 2], M0=0.938)

    # 2) Jackknife 样本与协方差
    corr = np.random.default_rng(0).normal(size=(20, 72, 2))
    out = Jackknife(corr, Nconf_axes=0, cov_axes=(2,))
    print(out["data_sample"].shape, out["data_cov"].shape)

    # 3) 有效质量（实数输入，log 约定）
    m = meff(out["data_sample"], alttc=0.1053, meff_type="log")

    # 4) 3pt/2pt ratio（1D 模式，t_src_axes=None）
    ratio = ratio_3pt(c3, c2, t_sep=12, tau_axes=-1, t_sink_axes=-1)

六、注意事项、边界与兼容约定
----------------------------
1. **后端与类型**：不是所有函数都接受任意后端输入；cupy 自动识别只覆盖
   ``Jackknife``/``meff``/``ratio_3pt``/``_move_axis_values``，其余使用
   全局后端。``Bootstrap`` 输出 dtype 固定 complex（实输入虚部为 0）；
   ``mom2gev``/``loop_tsrc``/``dis_connect`` 在内部使用 numpy，注意后端
   混用。
2. **有效质量尾点**：``meff`` 的 ``zeros_like`` 输出使未计算位置为 0：
   ``log``/``GEVP`` 最后 1 点为 0；``cosh`` 最后 2 点为 0；比值未定义/
   ``ratio<1`` 的 cosh 点被显式置 0。``'GEVP'`` 当前不执行 GEVP 求解，
   仅复用 log 分支。
3. **3pt ratio 的索引边界与域**：1D 模式用 ``t_sep − arange(Ntau)`` 直接
   索引 2pt 时间轴，当该索引为负时依 posterior 后端语义可能是负索引回绕，
   调用方应保证 ``t_sep``/``Ntau`` 范围合法；2D 模式按 ``Nt_src`` 取模，
   假定周期时间轴。``sqrt`` 前已做 NaN→0 与负值→0 截断，因此缺失/负比值
   会表现为 0 而非异常。``link_fold`` 的 ``_fold`` 按 ``lm=shape[ax]//2``
   取上段 ``[lm:2lm+1]`` 与下段反转 ``[lm..0]`` 平均，要求该轴长度至少
   ``2lm+1``（通常为奇数）且 ``link_axes`` 不是配置轴。
4. **loop_tsrc 的边界约定**：``Ctype='3pt'`` 时仅反周期下对
   ``tsrc >= Nt - t_sep`` 整行乘负号；其他 Ctype 反周期下对所有
   ``tsink < tsrc`` 元素乘负号。实现先在 numpy 副本上做符号与累积
   （``np.zeros`` 默认 float64），cupy 输入经 ``backend.asarray`` 返回；
   输入数组本身不会被就地修改。
5. **GEVP 定义**：``solve_gevp`` 先用 ``(C† + C)/2`` 做 Hermitian 化，
   每个时间片调用 scipy ``eigh(C(t), C(t0))``；返回的本征向量随后按
   Euclidean 列范数归一化（不是 ``C(t0)`` 加权范数），特征值已取实部并按
   ``t<t0`` 升序/``t≥t0`` 降序排列。若 ``C(t0)`` 非正定/奇异，scipy 会抛
   ``LinAlgError``。
6. **分组聚合校验**：``mean/sum_over_array_of_list`` 对每个轴要求组列表
   覆盖原轴全部索引且不重复，任何越界/重复/缺失均抛 ``ValueError``；
   空组未禁止（均值可能产生 NaN）。负轴号未统一归一化，传入负轴会触发
   ``axis out of range`` 校验（与 numpy 不同）。
7. **dis_connect 约定**：数组形状按 2pt 的 ``ndim`` 处理；2pt 与 bubble
   的组态轴均值扣除都直接用 ``Nconf_axes``（未再归一化），若 bubble 维度
   与 2pt 不同可能出错。``dtype`` 只有精确等于 ``"PFF"`` 才走双乘积窗；
   任何其他字符串（含 ``"PDF"``）走单乘积全窗。``tsep`` 未做范围校验，
   越界会在索引时抛 ``IndexError``。源文件末尾
   ``return backend.sum(data_2pt_bubble_matrix, ...)`` 位于主 ``return``
   之后、变量未定义，是保留的不可达死代码，**不会执行**，不应被调用方
   依赖或“修复”时误改主返回。
8. **Jackknife/Bootstrap 边界**：``Nconf=1`` 的 jackknife 未拦截（除零），
   而 bootstrap 默认 ``M=max(Nconf-5,1)`` 在 Nconf 较小时仍为 1；两函数均
   未检查空配置轴、非 numeric dtype、``Nconf_axes``/``cov_axes`` 越界等；
   默认 ddof=0 的标准差，误差缩放因子分别为 ``sqrt(Nconf-1)``（jackknife
   分支）与无额外因子（bootstrap 分支，仅 std 与 /N 协方差）。
9. **Mom2GeV 兼容语义**：标量 ``Mom`` 被当作 ``p²``，而列表 ``Mom`` 被当
   作分量并先平方求和；``M0`` 为列表时返回各质量能量之和而非 sqrt 和；
   空 ``M0`` 列表返回 0（或对应列表的 0）。仅接受 Python ``int/float/list``
   及其嵌套，numpy 数组输入不会被识别并会抛 ``TypeError``。
10. **旧版函数与常量**：``plot_analyse_marker``/``plot_analyse_color`` 为
   参考脚本遗留的可视化常量，本模块不直接绘图，保留供外部/兼容导入；
   ``twopt_slice_boundary`` 原地修改 ``pp``/``pm`` 并假设二者为同尺寸方阵
   ``(Nt,Nt)``。
"""

import numpy as np
from ..tools._backend import get_backend
from ..lattice._constants import fm2GeV
from ..tools._base import ArraySlicer


def _errstate(backend):
    """返回后端无关的除法/无效值忽略上下文管理器（私有辅助）。

    Parameters
    ----------
    backend : module
        计算后端（numpy 或 pyqcd 后端适配层）。

    Returns
    -------
    context manager
        若 ``backend`` 具有 ``errstate`` 属性，返回
        ``backend.errstate(divide='ignore', invalid='ignore')``；
        否则返回 ``contextlib.nullcontext()``（例如 cupy 后端没有 numpy 风格
        errstate 时）。

    Notes
    -----
    调用方统一用 ``with _errstate(backend):`` 包裹可能产生 log(0)/除零的
    计算，避免告警噪声并容忍 NaN/Inf；本函数仅构造上下文，不实际进入。
    """
    ctx = getattr(backend, 'errstate', None)
    if ctx is not None:
        return ctx(divide='ignore', invalid='ignore')
    from contextlib import nullcontext
    return nullcontext()


# ═══════════════════════════════════════════════════════════════════
# 格点动量 → 能量换算（GeV）
# ═══════════════════════════════════════════════════════════════════

def Mom2GeV(Nx: int, alttc: float, Mom, M0):
    """将格点动量/质量换算为能量（GeV）。

    Parameters
    ----------
    Nx : int
        空间格点尺寸；动量量子为 ``Q = 2π/Nx · (fm2GeV / alttc)`` GeV。
    alttc : float
        格距，单位 fm；``fm2GeV=0.197 GeV·fm`` 来自
        ``pyqcd.lattice._constants``。
    Mom : int | float | list
        动量输入（历史兼容约定）：
        * 标量（``int``/``float``）：直接作为已平方的格点动量 ``p²`` 使用
          （**不再平方**）；
        * 一维列表元素为数值：计算 ``p² = Σ x²``（分量平方和）；
        * 二维列表（首元素为 list）：对每个子列表计算一行的平方和，
          返回逐行能量列表；
        * 空列表：视作 ``p²=0.0``。
        其它类型（含 numpy 数组）抛 ``TypeError``。
    M0 : float | list[float]
        质量（GeV）：
        * 标量：返回单一能量 ``sqrt(Q²·p² + M0²)``（``p²`` 为列表时返回
          列表）；
        * 列表：对每个 ``p²``（或标量）计算 ``Σ_{m∈M0} sqrt(Q²·p² + m²)``，
          即对多个质量分支求和；空列表返回 0（或全 0 列表）。其它类型抛
          ``TypeError``。

    Returns
    -------
    float or list[float]
        能量（GeV）。输入 ``p²`` 为列表时返回等长列表；否则标量。

    Raises
    ------
    TypeError
        ``Mom`` 类型不支持/第 0 元素类型不支持，或 ``M0`` 类型不支持，
        消息形如 ``Unsupported Mom type: ...`` / ``Unsupported M0 type:
        ...``。

    Notes
    -----
    1. 公式 ``E = sqrt((2π/(Nx·a))² · p² + M0²)``，其中
       ``a = alttc fm``、``2π/(Nx·a) = 2π/Nx · fm2GeV/alttc``。
    2. 标量 ``Mom`` 被当作 ``p²`` 是历史接口约定（参考脚本如此）；若你
       有分量列表请传入 ``[pz, py, px]``。
    3. ``M0`` 为列表时的“能量求和”对应多处简并质量分量；不是质量求和后
       再开方。
    4. 返回值为 numpy 标量/列表；函数不做输入有限性或 ``Nx/alttc>0`` 校验。
    """
    # 动量量子 Q = 2π/(Nx·a)；a 由 fm 换算为 GeV^-1，故 2π/(Nx a) 单位 GeV
    single_Q2 = 2 * np.pi / Nx * (fm2GeV / alttc)

    # 历史兼容语义：标量 Mom 直接当作已平方的格点动量 p^2 使用
    if isinstance(Mom, (int, float)):
        mom_sq = Mom
    # 列表动量按分量处理：一维求和平方；二维逐行求和平方（空列表为 0）
    elif isinstance(Mom, list):
        if not Mom:
            mom_sq = 0.0
        elif isinstance(Mom[0], (int, float)):
            mom_sq = sum(x**2 for x in Mom)
        elif isinstance(Mom[0], list):
            mom_sq = [sum(x**2 for x in sub) for sub in Mom]
        else:
            raise TypeError(f"Unsupported Mom type: {type(Mom[0])}")
    else:
        raise TypeError(f"Unsupported Mom type: {type(Mom)}")

    # 标量质量：逐 p^2 计算 E=sqrt(Q^2 p^2 + M0^2)；列表质量则对各分支能量求和
    if isinstance(M0, (int, float)):
        if isinstance(mom_sq, list):
            return [(single_Q2**2 * msq + M0**2)**0.5 for msq in mom_sq]
        else:
            return (single_Q2**2 * mom_sq + M0**2)**0.5
    elif isinstance(M0, list):
        if not M0:
            return [0.0] * len(mom_sq) if isinstance(mom_sq, list) else 0.0
        if isinstance(mom_sq, list):
            result = []
            for msq in mom_sq:
                total = sum((single_Q2**2 * msq + m**2)**0.5 for m in M0)
                result.append(total)
            return result
        else:
            return sum((single_Q2**2 * mom_sq + m**2)**0.5 for m in M0)
    else:
        raise TypeError(f"Unsupported M0 type: {type(M0)}")


# ═══════════════════════════════════════════════════════════════════
# Jackknife 重采样
# ═══════════════════════════════════════════════════════════════════

def Jackknife(data, Nconf_axes=0, only_sample: bool = False, cov_axes=None):
    """Delete-one Jackknife 重采样（可选协方差矩阵）。

    Parameters
    ----------
    data : ndarray
        输入数据数组；配置/样本轴由 ``Nconf_axes`` 指定，必须非空且通常
        ``Nconf >= 2``（``Nconf=1`` 未保护，会除以零）。
    Nconf_axes : int, default 0
        配置轴索引（自动按 ``% ndim`` 归一化）。
    only_sample : bool, default False
        为 True 时只返回 ``{'data_sample': ...}``，跳过均值/误差/协方差。
    cov_axes : int | tuple[int, ...] | list | None, default None
        需要形成协方差块的轴编号（原数据轴；非样本轴）；``None`` 不计算
        ``data_cov``。

    Returns
    -------
    dict
        * ``"data_sample"``：形状同 ``data`` 的 delete-one 样本数组
          （第 i 个切片 = 去掉第 i 个组态后的均值
          ``(Σall - x_i)/(Nconf-1)``）；
        * ``"data_mean"``：沿 ``Nconf_axes`` 均值（去该轴）；
        * ``"data_err"``：``sqrt(Nconf-1) * std(data_sample, axis=Nconf_axes)``
          （ddof=0 的 std）；
        * ``"data_cov"``（仅 ``cov_axes is not None``）：
          ``(Nconf-1)/Nconf · Σ_i (sample_i-mean)(sample_i-mean)^T``；
          轴顺序为先 ``other_axes``（除配置轴与 cov 轴外的所有轴），再
          ``cov_axes`` 的 shape 再重复一次（协方差块位于末尾）。

    Raises
    ------
    本函数无显式校验异常；``data`` 无 ``ndim``/shape 或轴越界时由 numpy/
    后端抛出；``Nconf=1`` 会产生除零 inf/nan（并可能触发 numpy 告警）。

    Notes
    -----
    1. 后端自动检测：仅当
       ``type(data).__module__.startswith("cupy")`` 时使用
       ``pyqcd.tools.get_backend()``，否则使用 numpy（torch 张量不会被
       自动识别，需先转 numpy）。
    2. 协方差计算通过 ``transpose`` 把样本轴放首、其余轴放中间、协方差轴
       放末尾，reshape 展平协方差轴后用 ``einsum('n...i,n...j->...ij')``
       一次算完，最后 reshape 回 ``shape_other + shape_cov + shape_cov``。
    3. ``data_cov`` 中的中心化残差用 ``data_sample - data_mean``（广播依赖
       原轴布局）；若配置轴不在 0，需注意 ``data_mean`` 的轴数少一，
       numpy 广播按右对齐。本实现保留了参考脚本的行为。
    4. ``only_sample=True`` 优先于 ``cov_axes``：即使传入 ``cov_axes`` 也
       不会计算协方差。
    5. 公式与 ``sem``/``cov_mat`` 的 jackknife 语义对应；cf. ``_disconnected``。
    """
    # 按输入数据类型自动识别后端
    is_cupy = type(data).__module__.startswith('cupy')
    if is_cupy:
        backend = get_backend()
    else:
        import numpy as _np
        backend = _np

    ndim = data.ndim
    Nconf_axes = Nconf_axes % ndim
    Nconf = data.shape[Nconf_axes]

    # Jackknife 样本：对除当前组态外的其余组态求均值
    data_sum = backend.sum(data, axis=Nconf_axes, keepdims=True)
    # delete-one 样本：第 i 个切片 = (全部之和 - x_i)/(Nconf-1)
    data_sample = -(data - data_sum) / (Nconf - 1)

    if only_sample:
        return {'data_sample': data_sample}

    # 均值与标准误
    data_mean = backend.mean(data, axis=Nconf_axes)
    # 后端 std 默认 ddof=0，乘 sqrt(Nconf-1) 得到 jackknife 标准误
    data_err = np.sqrt(float(Nconf - 1)) * backend.std(data_sample, axis=Nconf_axes)

    result = {'data_sample': data_sample, 'data_mean': data_mean, 'data_err': data_err}

    if cov_axes is not None:
        if isinstance(cov_axes, int):
            cov_axes = (cov_axes % ndim,)
        else:
            cov_axes = tuple(ax % ndim for ax in cov_axes)

        residual = data_sample - data_mean
        all_axes = list(range(ndim))
        other_axes = [ax for ax in all_axes
                      if ax != Nconf_axes and ax not in cov_axes]
        new_order = [Nconf_axes] + other_axes + list(cov_axes)
        r = backend.transpose(residual, new_order)

        shape_other = [residual.shape[ax] for ax in other_axes]
        shape_cov = [residual.shape[ax] for ax in cov_axes]
        N_cov = int(np.prod(shape_cov))
        r_flat = r.reshape([Nconf] + shape_other + [N_cov])

        cov_sum = backend.einsum('n...i,n...j->...ij', r_flat, r_flat, optimize=True)
        # jackknife 协方差：sum((sample_i - mean)(sample_i - mean)^T) * (N-1)/N
        cov = cov_sum * (Nconf - 1) / Nconf
        result['data_cov'] = cov.reshape(shape_other + shape_cov + shape_cov)

    return result


# ═══════════════════════════════════════════════════════════════════
# Bootstrap 重采样
# ═══════════════════════════════════════════════════════════════════

def Bootstrap(data, Nconf_axes=0, only_sample=False, cov_axes=None,
              M=0, N=0):
    """Bootstrap 重采样（可选协方差矩阵）。

    Parameters
    ----------
    data : ndarray
        输入数据数组（shape 至少含配置轴）。
    Nconf_axes : int, default 0
        配置轴索引（按 ``% ndim`` 归一化）。
    only_sample : bool, default False
        为 True 时只返回样本数组字典。
    cov_axes : int | tuple[int, ...] | list | None, default None
        需要形成协方差块的原始数据轴（相对输入 ``ndim``）。
    M : int, default 0
        每个 bootstrap 样本抽取的组态数（有放回）；``0`` 表示自动
        ``max(Nconf - 5, 1)``。
    N : int, default 0
        生成的重采样样本总数；``0`` 表示自动 ``Nconf * 4``。

    Returns
    -------
    dict
        * ``"data_sample"``：形状 ``(N,) + data.shape 去掉配置轴``，**dtype
          固定为 complex**；第 0 个样本为全部组态的原顺序均值，其余样本
          为按 ``M`` 个有放回随机组态求均值；
        * ``"data_mean"``：沿样本轴的均值与 ``"data_err"``：沿样本轴的
          ddof=0 标准差（均包含第 0 个样本）；
        * ``"data_cov"``（当 ``cov_axes`` 非空）：``(1/N)·Σ_n r_n r_n^T``，
          ``r_n = data_sample[n] - mean(data_sample, axis=0)``，形状为
          ``shape_other + shape_cov + shape_cov``（轴顺序按样本数组索引）。

    Raises
    ------
    本函数无显式校验；空配置轴、非整数参数、后端不支持随机采样等会由
    numpy/后端抛出；``Nconf=0`` 默认 ``M=1, N=0`` 后续形状/统计可能异常。

    Notes
    -----
    1. 使用 ``get_backend()``（受 ``pyqcd.tools.set_backend`` 影响），
       不按输入类型自动切换；默认后端为 numpy。
    2. 随机抽样使用 ``backend.random.choice(Nconf, size=M, replace=True)``；
       未设显式 seed（随机状态由后端 RNG 决定，调用方可预先播种）。
    3. ``sample_shape`` 是原数组移除配置轴后的形状，样本轴始终为 0；
       ``cov_axes`` 会按
       ``ax + 1 if ax < Nconf_axes else ax`` 映射到样本数组轴编号
       （样本轴插入/移除造成的位移）。
    4. ``M`` 与 ``N`` 的显式值不做正整数校验；若传入 0 自动默认。
    5. 与 ``Jackknife`` 不同，本函数误差没有 ``sqrt(N-1)`` 额外因子，
       协方差分母为 ``N`` 而不是 ``N-1``；第 0 个全样本样本会参与均值/
       误差/协方差统计。
    """
    backend = get_backend()
    ndim = data.ndim
    Nconf_axes = Nconf_axes % ndim
    Nconf = data.shape[Nconf_axes]

    # 默认每次有放回抽 max(Nconf-5,1) 个组态，共 Nconf*4 个 bootstrap 样本
    if M == 0:
        M = max(Nconf - 5, 1)
    if N == 0:
        N = Nconf * 4

    sample_shape = tuple(list(data.shape[:Nconf_axes]) + list(data.shape[Nconf_axes+1:]))
    # 样本轴放在最前，dtype 固定 complex；sample_shape 保留其余轴顺序
    data_sample = backend.zeros((N,) + sample_shape, dtype=complex)

    # 第 0 个样本：全部组态（原顺序）均值
    indices = backend.arange(Nconf)
    selected = backend.take(data, indices, axis=Nconf_axes)
    data_sample[0] = backend.mean(selected, axis=Nconf_axes)

    # 第 0 个样本是全部组态的原顺序均值（见上），其余为有放回随机子样本均值
    for i in range(1, N):
        indices = backend.random.choice(Nconf, size=M, replace=True)
        selected = backend.take(data, indices, axis=Nconf_axes)
        data_sample[i] = backend.mean(selected, axis=Nconf_axes)

    if only_sample:
        return {'data_sample': data_sample}

    data_mean = backend.mean(data_sample, axis=0)
    data_err = backend.std(data_sample, axis=0)

    result = {'data_sample': data_sample, 'data_mean': data_mean, 'data_err': data_err}

    if cov_axes is not None:
        if isinstance(cov_axes, int):
            cov_axes = (cov_axes % ndim,)
        else:
            cov_axes = tuple(ax % ndim for ax in cov_axes)

        cov_axes_r = tuple(ax + 1 if ax < Nconf_axes else ax for ax in cov_axes)
        residual = data_sample - backend.mean(data_sample, axis=0, keepdims=True)
        ndim_sample = residual.ndim
        all_axes = list(range(ndim_sample))
        other_axes = [ax for ax in all_axes if ax != 0 and ax not in cov_axes_r]
        new_order = [0] + other_axes + list(cov_axes_r)
        r = backend.transpose(residual, new_order)

        shape_other = [residual.shape[ax] for ax in other_axes]
        shape_cov = [residual.shape[ax] for ax in cov_axes_r]
        N_cov = int(np.prod(shape_cov))
        r_flat = r.reshape((N,) + tuple(shape_other) + (N_cov,))

        # bootstrap 协方差分母为 N（含第 0 个全样本点），轴顺序同样本数组
        cov = backend.einsum('n...i,n...j->...ij', r_flat, r_flat) / N
        result['data_cov'] = cov.reshape(tuple(shape_other) + tuple(shape_cov) + tuple(shape_cov))

    return result


# ═══════════════════════════════════════════════════════════════════
# 有效质量
# ═══════════════════════════════════════════════════════════════════

def meff(data_sample, alttc, Nconf_axes: int = 0, Nt_axes: int = 1,
         meff_type: str = 'log', projection=None):
    """由重采样关联函数样本计算有效质量（log / cosh / GEVP 形式）。

    Parameters
    ----------
    data_sample : ndarray
        关联函数样本数组（实数；若为复数必须给 ``projection``），形状至少
        包含 ``Nconf_axes`` 与 ``Nt_axes``。
    alttc : float
        格距（fm）；能量换算因子 ``fm2GeV / alttc``（GeV）。
    Nconf_axes : int, default 0
        配置/样本轴索引（输出 mean/err 沿该轴约化）。
    Nt_axes : int, default 1
        时间轴索引（有效质量逐相邻时间片计算）。
    meff_type : {'log', 'cosh', 'GEVP'}, default 'log'
        有效质量定义：
        * ``'log'``：``ln(C(t)/C(t+1)) * unit``；
        * ``'cosh'``：``arccosh((C(t+2)+C(t))/(2C(t+1))) * unit``；
        * ``'GEVP'``：当前实现与 ``'log'`` 相同（不调用 GEVP 求解器）。
        其他字符串不报错，所有输出保持 0。
    projection : {None, 'abs', 'real', 'imag'}, default None
        复数输入到实数的显式投影方式；输入为实数时该参数被忽略。

    Returns
    -------
    dict
        * ``"data_sample"``：与输入同形状（投影后）的 ``meff_sample``；
          未填充的时间位置保持 ``zeros_like`` 的 0；
        * ``"data_mean"``：沿 ``Nconf_axes`` 的均值；
        * ``"data_err"``：``std(meff_sample, axis=Nconf_axes) *
          sqrt(Nconf - 1)``（ddof=0 std × jackknife 因子）。

    Raises
    ------
    ValueError
        * ``projection`` 不在允许集合；
        * 输入为复数且 ``projection is None``（提示显式指定
          ``'abs'/'real'/'imag'``）。
    IndexError/其他
        轴越界或时间长度不足（例如 cosh 需要 ``Nt>=3``）时由后端/ArraySlicer
        抛出；本函数无额外长度校验。

    Notes
    -----
    1. 复数处理：仅当 ``np.iscomplexobj(data_sample)`` 为真时执行
       ``data_sample = getattr(backend, projection)(data_sample)``；
       实数输入即使传 ``projection='abs'`` 也不改动。
    2. ``meff_sample = backend.zeros_like(data_sample)`` 先全填 0；随后通过
       ``ArraySlicer(meff_sample).assign(dims=[Nt_axes], indices=[...],
       values=...)`` 写入前 ``Nt-1``（log/GEVP）或 ``Nt-2``（cosh）个位置：
       * ``'log'``/``'GEVP'``：``backend.log(C[t]/C[t+1]) * (fm2GeV/alttc)``，
         索引 ``t=0..Nt-2``；
       * ``'cosh'``：``ratio=(C[t+2]+C[t])/(2*C[t+1]+1e-30)``；
         ``ratio_clamped=where(ratio>=1, ratio, 1)``；
         ``meff_val=arccosh(ratio_clamped)*unit``；再
         ``where(ratio>=1, meff_val, 0)`` 写回 ``t=0..Nt-2?`` 实际为
         ``0..Nt-3``（因为用到 t+2）。因此 ``ratio<1`` 的噪声尾部输出 0，
         不产生 NaN 告警。
    3. 计算整体包裹在 ``_errstate(backend)`` 内忽略除零/非法值告警；
       ``zeros_like`` 输出 dtype 跟随投影后的输入（实数）。
    4. 返回值单位：若 ``alttc`` 为 fm，则 ``fm2GeV/alttc`` 为 GeV，有效质量
       为 GeV；若输入是未单位化的格点关联函数，结果直接是格点时间倒数
       乘该因子。
    5. 注意输入通常是 ``Jackknife``/``Bootstrap`` 的 ``data_sample``
       （样本轴为 0），或是其它带配置轴的数组；mean/err 沿 ``Nconf_axes``。
    """
    # 自动识别后端
    is_cupy = type(data_sample).__module__.startswith('cupy')
    if is_cupy:
        backend = get_backend()
    else:
        import numpy as _np
        backend = _np

    if projection not in (None, 'abs', 'real', 'imag'):
        raise ValueError(
            "projection must be one of None, 'abs', 'real', or 'imag'")
    if np.iscomplexobj(data_sample):
        if projection is None:
            raise ValueError(
                "meff received complex data; pass projection='abs', "
                "'real', or 'imag' explicitly")
        # 仅复数输入要求显式投影；实数输入即使传 projection 也不改动
        data_sample = getattr(backend, projection)(data_sample)

    Nconf = data_sample.shape[Nconf_axes]
    Nt = data_sample.shape[Nt_axes]

    meff_sample = backend.zeros_like(data_sample)

    with _errstate(backend):
        # log 分支：m_eff(t)=ln(C(t)/C(t+1))*unit，写 t=0..Nt-2
        if meff_type == 'log':
            ArraySlicer(meff_sample).assign(
                dims=[Nt_axes],
                indices=[[x for x in range(Nt - 1)]],
                values=backend.log(
                    ArraySlicer(data_sample).slice(
                        dims=[Nt_axes],
                        indices=[[x for x in range(Nt - 1)]]
                    ) / ArraySlicer(data_sample).slice(
                        dims=[Nt_axes],
                        indices=[[x + 1 for x in range(Nt - 1)]]
                    )
                ) * (fm2GeV / alttc)
            )

        elif meff_type == 'cosh':
            # m_eff(t) = arccosh[(C(t+2) + C(t)) / (2*C(t+1))] / a
            # 处理 ratio < 1 的噪声主导尾部：
            # 有效值按 arccosh(max(ratio, 1.0)) 计算，无效值显式置 0
            C_t = ArraySlicer(data_sample).slice(
                dims=[Nt_axes], indices=[[x for x in range(Nt - 2)]])
            C_t1 = ArraySlicer(data_sample).slice(
                dims=[Nt_axes], indices=[[x + 1 for x in range(Nt - 2)]])
            C_t2 = ArraySlicer(data_sample).slice(
                dims=[Nt_axes], indices=[[x + 2 for x in range(Nt - 2)]])

            # cosh 分支：分母加 1e-30 保护；ratio<1 的噪声点先 clamp 后置 0
            ratio = (C_t2 + C_t) / (2 * C_t1 + 1e-30)
            # 将 ratio 下限截到 1（arccosh 对 <1 无定义）
            ratio_clamped = backend.where(ratio >= 1.0, ratio, 1.0)
            meff_val = backend.arccosh(ratio_clamped) * (fm2GeV / alttc)
            # 原 ratio < 1 的位置显式置 0（无效信号）
            meff_val = backend.where(ratio >= 1.0, meff_val, 0.0)

            ArraySlicer(meff_sample).assign(
                dims=[Nt_axes],
                indices=[[x for x in range(Nt - 2)]],
                values=meff_val
            )

        # GEVP 分支在本函数内复用与 log 相同的比值公式（不做矩阵对角化）
        elif meff_type == 'GEVP':
            ArraySlicer(meff_sample).assign(
                dims=[Nt_axes],
                indices=[[x for x in range(Nt - 1)]],
                values=backend.log(
                    ArraySlicer(data_sample).slice(
                        dims=[Nt_axes],
                        indices=[[x for x in range(Nt - 1)]]
                    ) / ArraySlicer(data_sample).slice(
                        dims=[Nt_axes],
                        indices=[[x + 1 for x in range(Nt - 1)]]
                    )
                ) * (fm2GeV / alttc)
            )

    meff_mean = backend.mean(meff_sample, axis=Nconf_axes)
    # 输出沿配置轴的 jackknife 标准差（ddof=0 * sqrt(Nconf-1)）
    meff_err = backend.std(meff_sample, axis=Nconf_axes) * backend.sqrt(Nconf - 1)

    return {
        'data_sample': meff_sample,
        'data_mean': meff_mean,
        'data_err': meff_err,
    }


# ═══════════════════════════════════════════════════════════════════
# 3pt/2pt 比值
# ═══════════════════════════════════════════════════════════════════

def _move_axis_values(values, source_axis, target_axis):
    """在一次数组操作后把某个轴移到目标位置，保持其余轴顺序不变（私有辅助）。

    Parameters
    ----------
    values : ndarray
        输入数组（numpy 或 cupy；其它类型按 numpy 处理）。
    source_axis : int
        当前轴索引（支持负数，按 ``% ndim`` 归一化）。
    target_axis : int
        目标轴位置（同样支持负数归一化）。

    Returns
    -------
    ndarray
        轴重排后的数组；当归一化后 ``source_axis == target_axis`` 时原样
        返回 ``values``（不复制）。等价于 ``np.moveaxis(values,
        source_axis, target_axis)`` 的轴顺序效果。

    Raises
    ------
    ValueError / TypeError
        轴越界或 `values` 无 `.ndim` 时由 numpy/后端抛出（本函数自身只做
        ``% ndim``）。

    Notes
    -----
    实现：构造 ``order=list(range(ndim))``，从 ``source_axis`` 弹出并插入
    ``target_axis``；若输入类型模块名以 ``cupy`` 开头则用
    ``pyqcd.tools.get_backend().transpose``，否则用 ``np.transpose``。
    ``ratio_3pt`` 用它在切片/取轴后对齐 2pt 与 3pt 的时间轴。
    """
    ndim = values.ndim
    source_axis %= ndim
    target_axis %= ndim
    if source_axis == target_axis:
        return values
    order = list(range(ndim))
    moved_axis = order.pop(source_axis)
    order.insert(target_axis, moved_axis)
    backend = get_backend() if type(values).__module__.startswith('cupy') \
        else np
    return backend.transpose(values, order)


def ratio_3pt(data_3pt_sample, data_2ptI_sample, data_2ptF_sample=None,
              t_sep=12, Nconf_axes=0,
              tau_axes=-1, t_sink_axes=-1,
              t_src_axes=None,
              link_axes=None, link_fold=False):
    """计算 3pt/2pt 比值 R(τ)（支持 1D 平均模式与 2D 源时保留模式）。

    Parameters
    ----------
    data_3pt_sample : ndarray
        3pt 关联函数样本（可复数组；含配置轴、τ/插入时间轴等）。
    data_2ptI_sample : ndarray
        初态/源端 2pt 样本（含配置轴、t_sink 轴）。
    data_2ptF_sample : ndarray | None, default None
        终态/汇端 2pt 样本；``None`` 时直接复用 ``data_2ptI_sample``。
    t_sep : int, default 12
        源-汇时间间隔；1D 模式用于索引 ``t_sep − τ`` 与 ``t_sep``，2D 模式
        用于周期回绕定位。
    Nconf_axes : int, default 0
        配置轴索引；输出 mean/err 沿该轴。
    tau_axes : int, default -1
        3pt 的插入时间 τ 轴（也是 1D 模式输出比值的作用轴）。
    t_sink_axes : int, default -1
        2pt 的汇时间（t_sink）轴。
    t_src_axes : int | None, default None
        3pt/2pt 的源时间轴；``None`` 时进入 1D 模式（源时已平均）；给定
        时进入 2D 模式，逐源时切片计算并保留源时轴。
    link_axes : int | None, default None
        Wilson link 轴索引；仅在 ``link_fold=True`` 时用于折叠。
    link_fold : bool, default False
        是否对 3pt 与两个 2pt 数组沿 ``link_axes`` 做对称折叠平均。

    Returns
    -------
    dict
        * ``"data_sample"``：与 ``data_3pt_sample`` 同形状的比值数组
          （2D 模式以 zeros_like 初始化；1D 模式为逐元素运算结果）；
        * ``"data_mean"``：``mean(ratio_sample.real, axis=Nconf_axes)``；
        * ``"data_err"``：``std(ratio_sample.real, axis=Nconf_axes) *
          sqrt(Nconf - 1)``。

    Raises
    ------
    本函数没有显式输入校验；轴索引非法、形状无法广播、索引越界（尤其 1D
    模式中 ``t_sep − τ`` 超出 2pt 时间轴，负值按后端负索引语义回绕或报错）
    由后端抛出。``sqrt`` 前已 ``nan_to_num(nan=0)`` 与 ``maximum(0)``，
    不会因负比值/NaN 产生 sqrt 域错误。

    Notes
    -----
    1. **公式**：
       ``R = C3 / C2F(t_sep) * sqrt[ C2I(t_sep−τ)·C2F(τ)·C2F(t_sep) /
       (C2F(t_sep−τ)·C2I(τ)·C2I(t_sep)) ]``；
       实现里 ``num = C2I_tshift * C2F_tau * C2F_tsep``、
       ``den = C2F_tshift * C2I_tau * C2I_tsep``，
       ``sqrt_term = sqrt(max(nan_to_num(num/den, nan=0), 0))``，
       ``ratio = C3 / C2F_tsep * sqrt_term``。
    2. **后端检测**：以 ``data_3pt_sample`` 类型判断 cupy：若 cupy 用
       ``get_backend()``，否则 numpy。三个输入应来自同一后端。
    3. **link 折叠**（``link_fold and link_axes is not None``）：调用内嵌
       ``_fold(d, ax)``：``lm = d.shape[ax] // 2``，取 ``[lm : 2lm+1]`` 与
       ``[lm..0]`` 两段逐元素平均；对 3pt、2ptI、2ptF 都处理。要求该轴长度
       至少 ``2lm+1``（通常为奇数）；折叠在配置轴以外进行。
    4. **1D 模式**（``t_src_axes is None``）：
       * ``Ntau = data_3pt_sample.shape[tau_axes]``；
       * ``idx_tshift = t_sep - backend.arange(Ntau)``；
       * 2pt 沿 ``t_sink_axes`` 用 ArraySlicer 取
         ``t_sep−τ`` 与 ``τ=0..Ntau-1`` 切片，并经 ``_move_axis_values``
         对齐到 ``tau_axes``；
       * ``t_sep`` 处单个时间片用 ``take(t_sep, axis=t_sink_axes)`` 后
         ``expand_dims(axis=tau_axes)`` 广播；最终 ``ratio_sample`` 与 3pt
         同形。
    5. **2D 模式**（给定 ``t_src_axes``）：
       * 先按 ``t_src_axes`` 取源时，则 sink/tau 轴位置在剩余数组中按
         ``_sink = _sink_pos - 1 if _sink_pos > _src_pos else _sink_pos``
         等调整（代码中 ``_tau`` 同理）；
       * ``ratio_sample = zeros_like(data_3pt_sample)``；对每个
         ``t_src ∈ [0,Nt_src)``：
         ``t_sep_time=(t_src+t_sep)%Nt_src``、
         ``t_ops=(t_src+arange(Ntau))%Nt_src``、
         ``t_diffs=(t_src+t_sep-arange(Ntau))%Nt_src``；
         从 2pt 取对应时间片并移到 ``_tau`` 轴；
         计算 ``ratio_slice`` 后用
         ``t_ops_inv=(arange(Ntau)-t_src)%Nt_src`` 重索引，并写回
         ``ratio_sample`` 的 ``t_src_axes=t_src`` 切片。
       * 该模式假定源时/时间轴为长度为 ``Nt_src`` 的周期网格；输出保留
         源时轴。
    6. 均值/误差只取 ``ratio_sample.real``（即使输入复数，结果 mean/err 为
       实数）；``data_sample`` 本身保持原 dtype（2D 模式为
       ``zeros_like`` 的 dtype）。
    """
    # 按输入自动识别后端，避免 cupy/numpy 混用
    is_cupy = type(data_3pt_sample).__module__.startswith('cupy')
    if is_cupy:
        backend = get_backend()
    else:
        import numpy as _np_backend
        backend = _np_backend

    if data_2ptF_sample is None:
        data_2ptF_sample = data_2ptI_sample

    # link 轴折叠
    if link_fold and link_axes is not None:
        def _fold(d, ax):
            """沿指定 link 轴对数组做对称折叠平均（``ratio_3pt`` 内嵌辅助）。

            Parameters
            ----------
            d : ndarray
                待折叠数组（3pt 或 2pt）。
            ax : int
                link 轴索引。

            Returns
            -------
            ndarray
                形状与原数组在该轴上缩短为 ``lm+1``（``lm = d.shape[ax] // 2``）的
                数组，元素为
                ``(d[..., lm+k, ...] + d[..., lm-k, ...]) / 2``（k=0..lm）；
                实现取 ``idx_u = [lm..2lm]``、``idx_l = [lm..0][::-1]`` 后相加
                除 2。

            Raises
            ------
            IndexError
                当该轴长度不足 ``2*lm+1``（例如偶数长度时 ``2lm == shape``）或轴号
                越界时，由 NumPy 索引抛出。

            Notes
            -----
            中心元素 ``k=0`` 在上下两段中各出现一次，被计入两次后除 2，仍等于
            原中心值；其余元素为关于中心对称两点的平均。折叠前三个输入数组的
            其它轴布局须一致。
            """
            lm = d.shape[ax] // 2
            idx_u = [slice(None)] * d.ndim
            idx_u[ax] = [x for x in range(lm, 2*lm+1)]
            idx_l = [slice(None)] * d.ndim
            idx_l[ax] = [x for x in range(lm+1)][::-1]
            return (d[tuple(idx_u)] + d[tuple(idx_l)]) / 2
        # link_fold=True 且给定 link_axes 时，三个输入沿 link 轴做对称折叠平均
        data_3pt_sample = _fold(data_3pt_sample, link_axes)
        data_2ptI_sample = _fold(data_2ptI_sample, link_axes)
        data_2ptF_sample = _fold(data_2ptF_sample, link_axes)

    Nconf = data_3pt_sample.shape[Nconf_axes]

    if t_src_axes is None:
        # 1D 模式：每个数组各有一条时间轴
        Ntau = data_3pt_sample.shape[tau_axes]
        # 1D 模式：2pt 时间切片对齐到 τ 轴（t_sep-τ、τ、t_sep 三处）
        idx_tshift = t_sep - backend.arange(Ntau)

        C2F_tsep_minus_tau = ArraySlicer(data_2ptF_sample).slice(
            dims=[t_sink_axes], indices=[list(idx_tshift)])
        C2I_tsep_minus_tau = ArraySlicer(data_2ptI_sample).slice(
            dims=[t_sink_axes], indices=[list(idx_tshift)])
        C2F_tsep_minus_tau = _move_axis_values(
            C2F_tsep_minus_tau, t_sink_axes, tau_axes)
        C2I_tsep_minus_tau = _move_axis_values(
            C2I_tsep_minus_tau, t_sink_axes, tau_axes)

        C2F_tsep = data_2ptF_sample.take(t_sep, axis=t_sink_axes)
        C2F_tsep = backend.expand_dims(C2F_tsep, axis=tau_axes)
        C2I_tsep = data_2ptI_sample.take(t_sep, axis=t_sink_axes)
        C2I_tsep = backend.expand_dims(C2I_tsep, axis=tau_axes)

        # 为比值公式取 C₂^F(τ) 与 C₂^I(τ)：按 t=τ 从 2pt 切片
        C2F_tau_idx = backend.arange(Ntau)
        C2F_at_tau = ArraySlicer(data_2ptF_sample).slice(
            dims=[t_sink_axes], indices=[list(C2F_tau_idx)])
        C2I_at_tau = ArraySlicer(data_2ptI_sample).slice(
            dims=[t_sink_axes], indices=[list(C2F_tau_idx)])
        C2F_at_tau = _move_axis_values(C2F_at_tau, t_sink_axes, tau_axes)
        C2I_at_tau = _move_axis_values(C2I_at_tau, t_sink_axes, tau_axes)

        # sqrt 内分子/分母；nan_to_num(nan=0) 与 maximum(0) 避免负值/NaN 域错误
        num = C2I_tsep_minus_tau * C2F_at_tau * C2F_tsep
        den = C2F_tsep_minus_tau * C2I_at_tau * C2I_tsep
        with _errstate(backend):
            sqrt_term = backend.sqrt(backend.maximum(
                backend.nan_to_num(num / den, nan=0.0), 0))
        # R = C3 / C2F(t_sep) * sqrt(num/den)
        ratio_sample = data_3pt_sample / C2F_tsep * sqrt_term

    else:
        # 2D 模式：保留源时 + tau/sink 轴
        Nt_src = data_3pt_sample.shape[t_src_axes]
        Ntau = data_3pt_sample.shape[tau_axes]
        ndim = data_3pt_sample.ndim
        _src_pos = t_src_axes if t_src_axes >= 0 else ndim + t_src_axes
        _sink_pos = t_sink_axes if t_sink_axes >= 0 else ndim + t_sink_axes
        _tau_pos = tau_axes if tau_axes >= 0 else ndim + tau_axes
        _sink = (_sink_pos - 1) if _sink_pos > _src_pos else _sink_pos
        _tau = (_tau_pos - 1) if _tau_pos > _src_pos else _tau_pos

        # 2D 模式：逐源时 t_src 计算并回填；zeros_like 保留源时轴与 dtype
        ratio_sample = backend.zeros_like(data_3pt_sample)

        for t_src in range(Nt_src):
            t_sep_time = (t_src + t_sep) % Nt_src
            t_ops = (t_src + backend.arange(Ntau)) % Nt_src
            t_diffs = (t_src + t_sep - backend.arange(Ntau)) % Nt_src

            C3_slice = data_3pt_sample.take(t_src, axis=t_src_axes)
            C3_by_tau = ArraySlicer(C3_slice).slice(
                dims=[_tau], indices=[list(t_ops)])

            C2F_tsep = data_2ptF_sample.take(t_src, axis=t_src_axes)
            C2F_tsep = C2F_tsep.take(t_sep_time, axis=_sink)
            C2F_tsep = backend.expand_dims(C2F_tsep, axis=_tau)

            C2F_tau_src = data_2ptF_sample.take(t_src, axis=t_src_axes)
            C2F_tau = ArraySlicer(C2F_tau_src).slice(
                dims=[_sink], indices=[list(t_ops)])
            C2F_tau = _move_axis_values(C2F_tau, _sink, _tau)
            C2F_tshift_src = data_2ptF_sample.take(t_src, axis=t_src_axes)
            C2F_tshift = ArraySlicer(C2F_tshift_src).slice(
                dims=[_sink], indices=[list(t_diffs)])
            C2F_tshift = _move_axis_values(C2F_tshift, _sink, _tau)

            C2I_tsep = data_2ptI_sample.take(t_src, axis=t_src_axes)
            C2I_tsep = C2I_tsep.take(t_sep_time, axis=_sink)
            C2I_tsep = backend.expand_dims(C2I_tsep, axis=_tau)
            C2I_tau_src = data_2ptI_sample.take(t_src, axis=t_src_axes)
            C2I_tau = ArraySlicer(C2I_tau_src).slice(
                dims=[_sink], indices=[list(t_ops)])
            C2I_tau = _move_axis_values(C2I_tau, _sink, _tau)
            C2I_tshift_src = data_2ptI_sample.take(t_src, axis=t_src_axes)
            C2I_tshift = ArraySlicer(C2I_tshift_src).slice(
                dims=[_sink], indices=[list(t_diffs)])
            C2I_tshift = _move_axis_values(C2I_tshift, _sink, _tau)

            num = C2I_tshift * C2F_tau * C2F_tsep
            den = C2F_tshift * C2I_tau * C2I_tsep
            with _errstate(backend):
                sqrt_term = backend.sqrt(backend.maximum(
                    backend.nan_to_num(num / den, nan=0.0), 0))

            ratio_slice = C3_by_tau / C2F_tsep * sqrt_term

            # 把按 t_ops 选取的 τ 顺序还原为相对 τ 索引后写入源时切片
            t_ops_inv = (backend.arange(Ntau) - t_src) % Nt_src
            ratio_slice_abs = ArraySlicer(ratio_slice).slice(
                dims=[_tau], indices=[list(t_ops_inv)])

            idx_assign = [slice(None)] * ratio_sample.ndim
            idx_assign[t_src_axes] = t_src
            ratio_sample[tuple(idx_assign)] = ratio_slice_abs

    # 比值均值/误差取实部，样本统计沿 Nconf_axes（ddof=0 * sqrt(Nconf-1)）
    ratio_mean = backend.mean(ratio_sample.real, axis=Nconf_axes)
    ratio_err = backend.std(ratio_sample.real, axis=Nconf_axes) * backend.sqrt(Nconf - 1)

    return {
        'data_sample': ratio_sample,
        'data_mean': ratio_mean,
        'data_err': ratio_err,
    }


# ═══════════════════════════════════════════════════════════════════
# 源时平移平均
# ═══════════════════════════════════════════════════════════════════

def loop_tsrc(data, indx: list = None, Boundary_Conditions: str = 'Periodic',
              Ctype: str = '2pt', t_sep: int = 0):
    """将关联函数按源时平移求和平均（输出相对时间 ``dt`` 轴）。

    Parameters
    ----------
    data : ndarray
        含源时与汇时两轴的关联函数（可含任意其它轴）。
    indx : list[int] | None, default None
        ``[tsrc_axis, tsink_axis]``；默认 ``[-2, -3]``（倒数第 2 轴为
        源时、倒数第 3 轴为汇时）。支持负索引，内部 ``% nd`` 归一化。
    Boundary_Conditions : str, default "Periodic"
        边界条件；仅识别 ``"Antiperiodic"``，其余按周期处理。
    Ctype : str, default "2pt"
        关联函数类型；``"3pt"`` 时反周期符号作用于末尾 ``t_sep`` 个源时
        行，其它类型反周期符号作用于 ``tsink < tsrc`` 元素。
    t_sep : int, default 0
        3pt 反周期翻转的源时尾段长度：对 ``tsrc ∈ [Nt−t_sep, Nt)`` 整行
        乘 ``-1``；为 0 时不翻转。

    Returns
    -------
    ndarray
        源时轴（原 ``a0``）长度变为 1、汇时轴（原 ``a1``）长度保持 ``Nt``
        且坐标为 ``dt=(tsink−tsrc) mod Nt`` 的数组；其它轴长度/顺序不变。
        元素为所有满足相对时间 ``dt`` 的 ``(tsrc, tsink)`` 之和（含边界
        符号）。若输入为 cupy 数组，返回 ``get_backend().asarray(...)``
        结果；否则 numpy ndarray。

    Raises
    ------
    ValueError
        两时间轴尺寸不一致：``data[indx] must have the same size``。
        （注意 ``indx`` 两个轴都被归一化后只比较 ``a0``/``a1`` 长度。）

    Notes
    -----
    1. 先复制为 numpy：cupy 用 ``data.get()``，否则
       ``np.array(data)``（默认 copy），后续符号翻转/累加不会修改调用方
       原数组。
    2. 边界处理顺序：
       * ``Ctype == '3pt'``：``sign = -1 if Antiperiodic else 1``（周期时
         乘 1 无变化），对 ``a0 ∈ [Nt−t_sep, Nt)`` 的整行乘 ``sign``；
       * 否则若 ``Boundary_Conditions == 'Antiperiodic'``：遍历所有
         ``(tsrc, tsink)``，对 ``tsink < tsrc`` 的元素乘 ``-1.0``。
    3. 累积实现：``data_looped`` 形状中原 ``a0`` 轴长度为 1、``a1`` 轴保持
       ``Nt``，其余轴同输入；默认 ``np.zeros``（float64）。双层循环计算
       ``dt=(tsink-tsrc+Nt)%Nt``，把 ``data_np[tsrc, tsink]`` 沿 ``a0``
       展开后累加到 ``data_looped[..., dt, ...]``；展开位置为
       ``a0 - (a1 < a0)`` 以补偿取走两个轴后的轴号变化。
    4. 回到 cupy 时调用 ``backend.asarray(data_looped)``；若全局后端不是
       cupy（输入是 cupy 但 set_backend 非 cupy），``asarray`` 可能仍返回
       numpy，调用方需保持后端一致。
    5. 函数未校验 ``indx`` 两值互异、``Nt>0`` 或 ``t_sep`` 非负；非法输入
       由 numpy 索引/循环行为决定。
    """
    if indx is None:
        indx = [-2, -3]

    backend = get_backend()
    type_cupy = type(data).__module__.startswith('cupy')
    data_np = data.get() if type_cupy else np.array(data)

    nd = data_np.ndim
    a0, a1 = indx[0] % nd, indx[1] % nd
    Nt = data_np.shape[a0]
    if data_np.shape[a1] != Nt:
        raise ValueError('data[indx] must have the same size')

    # 边界符号：3pt 反周期翻转末尾 t_sep 个源时行；其他类型翻转 tsink<tsrc
    if Ctype == '3pt':
        sign = -1.0 if Boundary_Conditions == 'Antiperiodic' else 1.0
        tail = [slice(None)] * nd
        tail[a0] = slice(Nt - t_sep, Nt)
        # 3pt 反周期：源时落在最后 t_sep 片（跨越边界）的行整体乘 -1
        data_np[tuple(tail)] *= sign
    elif Boundary_Conditions == 'Antiperiodic':
        for tsrc in range(Nt):
            for tsink in range(Nt):
                if tsink < tsrc:
                    idx = [slice(None)] * nd
                    idx[a0] = tsrc
                    idx[a1] = tsink
                    # 2pt 反周期：所有 tsink < tsrc 元素乘 -1
                    data_np[tuple(idx)] *= -1.0

    data_looped = np.zeros([(1 if i == a0 else (Nt if i == a1 else d))
                            for i, d in enumerate(data_np.shape)])
    for tsrc in range(Nt):
        for tsink in range(Nt):
            # 累积到相对时间 dt=(tsink-tsrc) mod Nt，源时轴被求和压成长度 1
            dt = (tsink - tsrc + Nt) % Nt
            sel = [slice(None)] * nd
            sel[a0] = tsrc
            sel[a1] = tsink
            vin = np.expand_dims(data_np[tuple(sel)],
                                 a0 - (a1 < a0))
            tgt = [slice(None)] * nd
            tgt[a1] = dt
            # vin 沿源时轴展开为长度 1，与 data_looped 的源时轴对齐
            data_looped[tuple(tgt)] += vin

    if type_cupy:
        return backend.asarray(data_looped)
    return data_looped


# ═══════════════════════════════════════════════════════════════════
# GEVP 求解器
# ═══════════════════════════════════════════════════════════════════

def solve_gevp(C, t0):
    """求解关联矩阵的广义本征值问题（GEVP）。

    Parameters
    ----------
    C : ndarray, shape (N, N, Nt)
        关联函数矩阵数组（第三轴为时间片）；可为复数。
    t0 : int
        参考时间片索引，要求 ``0 <= t0 < Nt``。

    Returns
    -------
    eigenvalues : ndarray, shape (N, Nt)
        各时间片的本征值（实数，按后端数组返回）；排序规则：``t < t0``
        升序（``np.argsort``），``t >= t0`` 降序（``argsort()[::-1]``）。
    eigenvectors : ndarray, shape (N, N, Nt)
        对应本征向量；dtype 为 ``complex128``（输入复数）或 ``float``
        （输入实数）。每个时间片的列向量先由 scipy 广义 eigh 得到，再按
        Euclidean 列范数归一化：
        ``v_norm = v / sqrt(diag(V†V))[:,None]``（逐列除以列 2-范数）。

    Raises
    ------
    ValueError
        ``C`` 非三维（``C must be 3D, got shape ...``）；前两维不相等
        （``C first two dims must match, got ...``）；或
        ``t0`` 超出 ``[0, Nt-1]``。
    numpy.linalg.LinAlgError / scipy.linalg.LinAlgError
        ``C(t0)`` 奇异/非正定或数值问题（来自 scipy ``eigh``；本函数不捕获）。
    ImportError
        scipy 不可用。

    Notes
    -----
    1. 方程：``C(t) v_n = λ_n(t,t0) C(t0) v_n``，理想情况下
       ``λ_n(t,t0)=exp(-E_n(t−t0))``。
    2. 先做 Hermitian 化：
       ``C_hermitian = (C.conj().transpose(1,0,2) + C) / 2``，不丢弃复数
       非对角元；若对象有 ``.get()``（cupy）先转 numpy，再用
       ``scipy.linalg.eigh(C_np[...,t], C_np[...,t0])`` 逐时间片求解。
    3. 对每个 ``t``：特征值取 ``.real``；按 ``t<t0`` 升序否则降序排列；
       重排特征值与对应特征向量列；``coeff = V†V``，
       ``norm = sqrt(diag(coeff).real).reshape(1,-1)``，
       ``V = V / norm`` 后写回后端数组。
    4. ``C_GEVP`` 以 ``backend.zeros((N,Nt))`` 初始化（默认实数 dtype），
       ``C_eigvecs`` 的 dtype 由 ``np.iscomplexobj(C_np)`` 决定；后端为
       ``pyqcd.tools.get_backend()``，支持 numpy/cupy（torch 若 scipy 传入
       numpy 也可，但输出由后端包装）。
    5. 排序在 ``t0`` 两侧方向相反（便于按能量升序读点）；对角化每步独立，
       不跨时间传播。
    """
    backend = get_backend()
    from scipy.linalg import eigh

    if C.ndim != 3:
        raise ValueError(f"C must be 3D, got shape {C.shape}")
    if C.shape[0] != C.shape[1]:
        raise ValueError(f"C first two dims must match, got {C.shape[:2]}")

    N = C.shape[0]
    Nt = C.shape[2]

    if t0 < 0 or t0 >= Nt:
        raise ValueError(f"t0={t0} out of range [0, {Nt-1}]")

    # Hermitian 化，同时保留合法的复非对角元
    # Hermitian 化：(C^† + C)/2，保留复非对角元；随后逐时间片用 scipy eigh
    C_hermitian = (C.conj().transpose(1, 0, 2) + C) / 2

    # 转成 numpy 供 scipy 使用
    C_np = (C_hermitian.get() if hasattr(C_hermitian, 'get')
            else C_hermitian)

    C_GEVP = backend.zeros((N, Nt))
    eigvec_dtype = np.complex128 if np.iscomplexobj(C_np) else float
    C_eigvecs = backend.zeros((N, N, Nt), dtype=eigvec_dtype)

    for t in range(Nt):
        # 广义本征方程 C(t)v = λ C(t0)v；t<t0 升序、t>=t0 降序
        eigenvalues, eigenvectors = eigh(C_np[..., t], C_np[..., t0])
        eigenvalues = eigenvalues.real

        if t < t0:
            order = np.argsort(eigenvalues)
        else:
            order = np.argsort(eigenvalues)[::-1]

        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        # 本征向量归一化
        coeff = eigenvectors.conj().T @ eigenvectors
        norm = np.sqrt(np.diagonal(coeff).real).reshape(1, -1)
        eigenvectors = eigenvectors / norm

        # 本征向量按 Euclidean 列范数归一化后写回后端数组
        C_GEVP[:, t] = backend.asarray(eigenvalues)
        C_eigvecs[..., t] = backend.asarray(eigenvectors)

    return C_GEVP, C_eigvecs


# ═══════════════════════════════════════════════════════════════════
# 分组聚合基元 + disconnected 矩阵元构造（整合 lqcddb analyse.py）
# ═══════════════════════════════════════════════════════════════════

def mean_over_array_of_list(arr, axes, groupings):
    """按索引分组沿指定轴求均值。

    Parameters
    ----------
    arr : array-like
        任意形状输入；内部 ``backend.asarray(arr)`` 转换（默认 numpy 后端）。
    axes : list[int] | tuple[int, ...]
        待聚合轴编号（0 起；不支持负数，越界抛错）。
    groupings : list[list[list[int]]] | sequence
        与 ``axes`` 等长；每个元素是一组“组列表”：
        ``groupings[k][g]`` 为第 k 个轴上第 g 个分组的原指标列表；
        全部组的指标并集必须恰好覆盖该轴 ``0..shape[ax)-1`` 且不重复。
        组的顺序决定输出该轴上的元素顺序。

    Returns
    -------
    ndarray
        原形状但每个聚合轴长度缩为对应组数（其余轴不变）的数组；对每个轴
        依次做 ``take(indices=group, axis=ax).mean(axis=ax)`` 后
        ``stack(axis=ax)``。

    Raises
    ------
    ValueError
        * ``len(axes) != len(groupings)``；
        * ``ax < 0 or ax >= arr.ndim``（消息 ``axis {ax} out of range``）；
        * 指标越界 ``index {i} out of range on axis {ax}``；
        * 重复指标 ``duplicate index {i} on axis {ax}``；
        * 未覆盖全部原指标 ``axis {ax}: indices {missing} not covered``。
    后端/其他异常
        组非可迭代、空组求均值等由 Python/后端抛出（空组均值会产生 NaN）。

    Notes
    -----
    1. 这是参考 ``lqcddb analyse.mean_over_array_of_list`` 的等价实现：
       原版用排序+``reduceat`` 分块；pyqcd 后端适配层没有 ``reduceat``，
       改用逐组 ``take`` + 归约再 ``stack``，分组次序与结果语义等价。
    2. 会先对所有轴做完整校验，再执行聚合；若某轴组列表为空列表
       （``groups=[]``）且原轴长度为 0，长度可能匹配，但后续 stack 会失败；
       常规使用保证非空组。
    3. 若 ``axes`` 重复或未按顺序导致后续索引失效，本函数不额外检查。
    4. 保留组内原始顺序对均值/求和结果无影响（数学上可交换），但输出轴
       位置由组列表顺序决定。
    """
    backend = get_backend()
    arr = backend.asarray(arr)

    if len(axes) != len(groupings):
        raise ValueError("axes and groupings must have same length")

    for ax, groups in zip(axes, groupings):
        if ax < 0 or ax >= arr.ndim:
            raise ValueError(f"axis {ax} out of range")
        all_idx = set()
        for g in groups:
            for i in g:
                if i < 0 or i >= arr.shape[ax]:
                    raise ValueError(f"index {i} out of range on axis {ax}")
                if i in all_idx:
                    raise ValueError(f"duplicate index {i} on axis {ax}")
                all_idx.add(i)
        if len(all_idx) != arr.shape[ax]:
            missing = set(range(arr.shape[ax])) - all_idx
            raise ValueError(f"axis {ax}: indices {missing} not covered")

    for ax, groups in zip(axes, groupings):
        # 原版为 sort+reduceat 分块归并；pyqcd 后端适配层无 reduceat，
        # 改为逐组 take+归约再 stack——分组次序与结果语义等价。
        red = [backend.mean(backend.take(arr, list(g), axis=ax), axis=ax)
               for g in groups]
        arr = backend.stack(red, axis=ax)
    return arr


def sum_over_array_of_list(arr, axes, groupings):
    """按索引分组沿指定轴求和（与 ``mean_over_array_of_list`` 同构）。

    Parameters
    ----------
    arr : array-like
        任意形状输入；经全局后端转换。
    axes : sequence[int]
        待聚合轴编号（0 起）。
    groupings : sequence
        与 ``axes`` 对齐的每轴分组列表；每组为原指标列表，必须无重复且
        恰好覆盖该轴全部指标。

    Returns
    -------
    ndarray
        按组对每个轴求和并 ``stack`` 回原轴位置；各聚合轴长度变为组数，
        其余轴不变。实现为逐组
        ``backend.sum(backend.take(arr, list(g), axis=ax), axis=ax)``。

    Raises
    ------
    ValueError
        校验消息与 :func:`mean_over_array_of_list` 完全一致：长度不等、
        轴越界、指标越界、重复指标、未覆盖全部指标。

    Notes
    -----
    与均值版本共享全部索引覆盖/重复/范围校验，仅最后归约算子从 ``mean``
    变成 ``sum``（不做组内除法）；空组求和返回 0；后端/栈行为同上。
    """
    backend = get_backend()
    arr = backend.asarray(arr)

    if len(axes) != len(groupings):
        raise ValueError("axes and groupings must have same length")
    for ax, groups in zip(axes, groupings):
        if ax < 0 or ax >= arr.ndim:
            raise ValueError(f"axis {ax} out of range")
        all_idx = set()
        for g in groups:
            for i in g:
                if i < 0 or i >= arr.shape[ax]:
                    raise ValueError(f"index {i} out of range on axis {ax}")
                if i in all_idx:
                    raise ValueError(f"duplicate index {i} on axis {ax}")
                all_idx.add(i)
        if len(all_idx) != arr.shape[ax]:
            missing = set(range(arr.shape[ax])) - all_idx
            raise ValueError(f"axis {ax}: indices {missing} not covered")

    for ax, groups in zip(axes, groupings):
        # 逐组 take 后求和、按组顺序 stack；语义等价于原排序+reduceat 分组
        red = [backend.sum(backend.take(arr, list(g), axis=ax), axis=ax)
               for g in groups]
        arr = backend.stack(red, axis=ax)
    return arr


def dis_connect(data_2pt_sample, data_bubble_sample, Nconf_axes: int,
                t_src_axes: int, t_sink_axes: int, tsep: int,
                dtype: str = 'PDF'):
    """由 2pt 样本与 bubble 样本构造 disconnected 矩阵元（PDF / PFF 模式）。

    Parameters
    ----------
    data_2pt_sample : ndarray
        2pt 样本数组（可复/实数），包含组态轴 ``Nconf_axes``、源时轴
        ``t_src_axes``、汇时轴 ``t_sink_axes`` 及其他可选轴。
    data_bubble_sample : ndarray
        bubble 样本数组；通常与 2pt 同形状/同轴布局（实现假设其沿
        ``Nconf_axes`` 做均值扣除、按 ``t_src_axes % bubc.ndim`` 沿源轴
        roll）。
    Nconf_axes : int
        组态轴索引（用于沿该轴减去样本均值）。
    t_src_axes : int
        源时轴索引。
    t_sink_axes : int
        汇时轴索引。
    tsep : int
        源-插算符分离：取汇时轴索引 ``tsep`` 作为乘积的汇点；PFF 模式下
        还决定 ``sink ∈ [0, tsep]`` 与 ``[tsep, 2·tsep+1)`` 的填充窗口。
    dtype : str, default "PDF"
        模式选择：仅当精确等于 ``"PFF"`` 时构造双乘积分段窗；其余任何值
        （含 ``"PDF"``）使用单乘积全窗 ``term1``。

    Returns
    -------
    ndarray
        形状与原数组相同但源时轴长度保持为 1（``sum(axis=t_src_axes,
        keepdims=True)``）：沿源时轴对矩阵元求和后的 disconnected 矩阵元
        （其余轴长度不变）。dtype 来自 ``np.zeros_like(outb)``；内部使用
        numpy 运算，输出为 numpy 数组。

    Raises
    ------
    IndexError
        ``tsep`` 超出汇时轴范围（``ksel[a_k]=[tsep]`` 或 PFF 的
        ``range(tsep+1)`` 索引越界）时抛出。
    ValueError
        2pt 与 bubble 形状不匹配导致广播/赋值失败时由 numpy 抛出。
    KeyError/TypeError
        ``dtype`` 等非预期参数类型通常不触发显式错误（只比较是否等于
        ``"PFF"``）；轴索引越界由 numpy 抛出。

    Notes
    -----
    实现步骤（按源码顺序）：
    1. ``nd = data_2pt_sample.ndim``；``a_s=t_src_axes%nd``、
       ``a_k=t_sink_axes%nd``、``Nt=data_2pt_sample.shape[a_s]``；
    2. ``m2p = np.array(data_2pt_sample)`` 沿 ``Nconf_axes`` 减去均值；
       ``bubc = np.array(data_bubble_sample)`` 同样减均值；
    3. 源时循环 ``t ∈ [0,Nt)``：
       * 取 2pt 源时 ``t`` 的块 ``m2p[sel]``（去掉源轴），沿
         ``kshift = a_k - (a_k > a_s)`` 轴 ``np.roll(blk, -t)`` 写入
         ``out2``；
       * 对 bubble 沿 ``a_s_bub = t_src_axes % bubc.ndim`` 轴
         ``np.roll(bubc, -t)`` 得 ``val``；若 ``val.shape == slot.shape``
         （``slot = outb[sel]``），按 C 序 ``val.reshape(slot.shape)`` 写入
         ``outb[sel]``；否则取 ``val[tuple(sel)]``（预期与 slot 形状一致，
         否则赋值报错）；
    4. ``ksel`` 取汇时 ``tsep`` 的切片：``term1 = out2[ksel] * outb``
       （汇时单点与整幅 bubble 广播乘积）；
    5. ``matrix = zeros_like(outb)``：
       * ``dtype == "PFF"``：``term2 = outb[ksel] * out2``；
         ``fid`` 汇时 ``0..tsep`` 填 ``term1``；``bid`` 汇时
         ``tsep..min(2*tsep+1, Nt)-1`` 填 ``term2``；重叠点 ``tsep`` 后写
         的 ``term2`` 覆盖 ``term1``；
       * 否则 ``matrix[:] = term1``（全汇时轴）；
    6. 返回 ``matrix.sum(axis=a_s, keepdims=True)``（对源时求和，保留长度
       1 的源轴）。
    * 实现内部主要使用 numpy（``np.array``/``np.roll``/``np.zeros_like``/
      ``np.zeros``）；文件末尾 ``backend = get_backend()`` 仅服务于主
      ``return`` 之后的一条**不可达** ``return backend.sum(
      data_2pt_bubble_matrix, axis=t_src_axes, keepdims=True)``（该变量未
      定义，永不会执行），保留以维持源码兼容，不应据此推断存在第二条
      计算路径。
    * 注意：2pt 与 bubble 减均值都使用传入的 ``Nconf_axes``，若 bubble
      维度布局不同需自行确保轴号有效；``dtype`` 仅做相等比较，不做合法性
      校验；``PFF`` 模式要求 ``tsep < Nt`` 且 ``tsep < 2*tsep+1`` 窗口
      截断由 ``min`` 处理。
    """
    backend = get_backend()

    nd = data_2pt_sample.ndim
    a_s = t_src_axes % nd
    a_k = t_sink_axes % nd
    Nt = data_2pt_sample.shape[a_s]

    # 2pt 与 bubble 各自沿组态轴减均值（numpy 副本，后续 roll 不修改输入）
    m2p = np.array(data_2pt_sample)
    m2p = m2p - m2p.mean(axis=Nconf_axes, keepdims=True)
    bubc = np.array(data_bubble_sample)
    bubc = bubc - bubc.mean(axis=Nconf_axes, keepdims=True)

    out2 = np.zeros_like(m2p)
    outb = np.zeros_like(m2p)
    kshift = a_k - (a_k > a_s)
    a_s_bub = t_src_axes % bubc.ndim
    for t in range(Nt):
        sel = [slice(None)] * nd
        sel[a_s] = t
        blk = m2p[tuple(sel)]
        # 固定源时 t，2pt 沿汇轴 roll(-t) 对齐（kshift 补偿源轴移除后的轴位移）
        out2[tuple(sel)] = np.roll(blk, -t, axis=kshift)
        slot = outb[tuple(sel)]
        # bubble 沿源轴 roll(-t)；等尺寸时 C 序 reshape，否则按同位 sel 切片
        val = np.roll(bubc, -t, axis=a_s_bub)
        if val.shape == slot.shape:
            # 参照语义：等尺寸时平坦重解释（C 序）
            outb[tuple(sel)] = val.reshape(slot.shape)
        else:
            # 等秩输入（bubble 与 2pt 同形）：按意图取对齐后同位切片
            outb[tuple(sel)] = val[tuple(sel)]
    del m2p, bubc

    ksel = [slice(None)] * nd
    ksel[a_k] = [tsep]
    # 取 2pt 汇时 tsep 切片与整幅 bubble 广播相乘（term1 保留汇时轴）
    term1 = out2[tuple(ksel)] * outb

    matrix = np.zeros_like(outb)
    # PFF 模式：对称构造 term2，fid 填 [0..tsep]、bid 填 [tsep..min(2tsep+1,Nt))
    if dtype == 'PFF':
        term2 = outb[tuple(ksel)] * out2
        fid = [slice(None)] * nd
        fid[a_k] = list(range(tsep + 1))
        bid = [slice(None)] * nd
        bid[a_k] = list(range(tsep, min(2 * tsep + 1, Nt)))
        matrix[tuple(fid)] = term1[tuple(fid)]
        matrix[tuple(bid)] = term2[tuple(bid)]
    else:
        matrix[:] = term1

    del out2, outb
    # 沿源时轴对 disconnected 矩阵元求和，保留长度 1 的源轴
    return matrix.sum(axis=a_s, keepdims=True)

    # 不可达遗留 return：变量 data_2pt_bubble_matrix 从未定义，主 return 在上方已返回
    return backend.sum(data_2pt_bubble_matrix, axis=t_src_axes, keepdims=True)


# 旧参考脚本（lqcddb analyse.py）遗留的绘图标记与配色表，本模块不直接使用
plot_analyse_marker = ['s', '*', '+', 'x', 'p', 'h', 'v', 'X', 'D', 'P',
                       'H', 'o']
plot_analyse_color = ['#3498DB', '#ff7f0e', '#2ECC71', '#E74C3C',
                      '#9467bd', '#8c564b', '#CB4335', '#e377c2',
                      '#7f7f7f', '#F1C40F', '#17becf', '#2ca02c']


def twopt_slice_boundary(pp, pm):
    """对 twopt 切片数组做边界符号翻转（原地修改 ``pp``/``pm``）。

    Parameters
    ----------
    pp : np.ndarray, shape (Nt, Nt)
        第一个 2pt 切片矩阵；在 ``t_sink < t_source`` 处乘 ``-1``。
    pm : np.ndarray, shape (Nt, Nt)
        第二个 2pt 切片矩阵；在 ``t_sink > t_source`` 处乘 ``-1``。
        二者通常为复数组（按 ``pp.shape[0]`` 取 ``Nt``）。

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(pp, pm)`` 原对象（已原地翻转符号）。

    Raises
    ------
    IndexError
        若 ``pm`` 行/列尺寸小于 ``pp.shape[0]`` 或维数不足时，索引赋值抛出；
        ``pp`` 非二维时 ``shape[0]``/索引行为可能导致错误或意外。

    Notes
    -----
    实现双循环 ``t_source, t_sink ∈ [0,Nt)``：
    * ``t_sink < t_source``：``pp[t_sink, t_source] *= -1.0``；
    * ``t_sink > t_source``：``pm[t_sink, t_source] *= -1.0``；
    对角线（``t_sink == t_source``）不翻转。该约定照抄 donghx
    ``2pt_proton_*`` 的边界符号装配段；``Nt=pp.shape[0]``，假设两矩阵
    同尺寸方阵。原地修改，不返回拷贝。
    """
    nt = pp.shape[0]
    for t_source in range(nt):
        for t_sink in range(nt):
            if t_sink < t_source:
                # pp：t_sink < t_source 区域取负（边界符号装配约定）
                pp[t_sink, t_source] *= -1.0
            if t_sink > t_source:
                # pm：t_sink > t_source 区域取负；对角线保持不变
                pm[t_sink, t_source] *= -1.0
    return pp, pm
