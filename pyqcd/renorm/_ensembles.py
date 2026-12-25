"""系综参数表：格距 a、格点尺寸 Nl、π 介子质量（照抄 zengch hB_data_FeynmenHellman.py 数据）。

本模块在 ``pyqcd.renorm`` 中的定位
---------------------------------
这是**系综元数据查询表**：把历史分析用到的 9 个格点系综（如 ``L24x72``、
``L32x64``、``L48x144`` 等）的格距 ``a``、空间格点数 ``Nl`` 与 π 介子
质量 ``m_π`` 硬编码为模块级常量字典，并提供格点单位动量到物理 GeV 的
换算 :func:`pz_to_gev`。上层外推（``_extrapolate``）、混合方案（``_hybrid``）、
匹配（``_matching``）直接按系综名查这些表，因此它是跨模块共享的
**常数数据源**，不依赖格点数组、后端或外部文件。

物理背景与约定
--------------
1. 单位换算固定使用 ``fm_to_GeV = 0.197`` GeV·fm（zengch 遗留的两位/三位
   有效数字约定）。注意 CODATA 精确值为 ``0.1973269804``；``_nnlo``、
   ``_line_mass``、``_gluon_matching`` 等高精度模块改用 CODATA 值。
   把两套 ħc 混用于同一个对数（如 ``L_f``）会产生约 0.17% 的系数偏移。
2. 格距字典 ``a_len_set`` 的值以 ``fm / fm_to_GeV`` 给出，即单位为
   **GeV⁻¹**（格距的倒数即格点动量单位 ``2π/(N_l a)`` 中的 ``1/a``）。
3. ``Nl_set`` 记录的是**空间方向**格点数 ``L``。在 LaMET 历史约定中，
   时间方向格点数为 ``N_t = 3 × N_l``（如 ``L24x72`` 表示空间 24、时间 72）；
   名称中的 ``L24x72`` 等为不可变系综标识，不是可变尺寸角色。
4. ``pion_mass_set`` 给出各系综的 π 介子质量（GeV）。外推模型
   （``_extrapolate.hR_form``）使用 ``m_π² − m_{π,phys}²`` 的线性项，
   其中物理点 π 质量取 ``MPI_PHYSICAL = 0.135`` GeV。
5. ``pz_to_gev(pz, conf)`` 把格点单位的纵向动量 ``P_z`` 换成物理动量：
   ``P_z[GeV] = pz · 2π / (N_l · a_GeV⁻¹)``。这里 ``pz`` 为整数格点单位
   （如 2、4、6），必须与 ``conf`` 同名表中的 ``N_l``、``a`` 匹配。

公开 API 一览
-------------
- ``fm_to_GeV``：遗留换算常数 ``0.197`` GeV·fm。
- ``a_len_set``：``dict[str, float]``，系综名 → 格距 ``a``（GeV⁻¹）。
- ``Nl_set``：``dict[str, int]``，系综名 → 空间格点数 ``N_l``。
- ``pion_mass_set``：``dict[str, float]``，系综名 → ``m_π``（GeV）。
- ``MPI_PHYSICAL``：物理 π 介子质量 ``0.135`` GeV。
- ``pz_to_gev(pz, conf)``：格点单位 ``P_z`` → 物理动量（GeV）。

数据流 / 上下游依赖
-------------------
- 上游：仅 ``numpy``（标量 π 的使用），无外部数据文件。
- 下游：``_extrapolate`` 导入 ``a_len_set/Nl_set/pion_mass_set/MPI_PHYSICAL``
  构建外推设计矩阵；``_hybrid`` 与 ``_matching`` 导入 ``fm_to_GeV/pz_to_gev``
  做 ``z·P_z = λ`` 换算；``_zr`` 导入 ``fm_to_GeV`` 做 z 单位转换；
  ``_soft`` 导入 ``fm_to_GeV``；``__init__`` 重新导出全部公开项。

最小使用示例（文档示意，不自动执行）
------------------------------------
>>> from pyqcd.renorm._ensembles import pz_to_gev, a_len_set
>>> pz_to_gev(2, 'L24x72')        # 约 0.982 GeV（格点单位 P_z=2）
>>> a_len_set['L24x72']           # 0.105 / 0.197 ≈ 0.53299 GeV⁻¹

注意事项 / 设计边界
-------------------
- 查表函数 :func:`pz_to_gev` 对未知系综名会按 Python 字典语义直接抛
  ``KeyError``，本模块不做额外别名或回退；新增系综必须同时补齐
  ``a_len_set``、``Nl_set``、``pion_mass_set`` 三张表。
- 表中数值是历史分析（zengch）的冻结合同数据，不应随手改动；若需新
  系综参数，应新增条目而非覆盖旧条目，以免破坏已发布产物的复现性。
- 注意 ``fm_to_GeV=0.197`` 与 ``_nnlo.HBARC_GEV_FM=0.1973269804`` 不同；
  跨模块组合公式时需明确各自使用的 ħc。
"""
import numpy as np

# 1 fm⁻¹ = 0.197 GeV（zengch 用 0.197）
# 这是历史两位有效数字约定；高精度模块 _nnlo/_line_mass/_gluon_matching
# 使用 CODATA 值 0.1973269804 GeV·fm。不同模块混用时需显式注意差异。
fm_to_GeV = 0.197

# a 的单位：GeV⁻¹（= 0.105 fm / 0.197）
# 各系综的格距 a 由物理格距（fm，注释给出）除以遗留 fm_to_GeV 得到；
# 例如 0.105 fm / 0.197 GeV·fm = 0.533 GeV⁻¹。
a_len_set = {
    'C24P29':        0.105 / fm_to_GeV,
    'L24x72':        0.105 / fm_to_GeV,
    'L32x64':        0.0897 / fm_to_GeV,
    'L32x96':        0.0775 / fm_to_GeV,
    'L48x144':       0.0519 / fm_to_GeV,
    'L36x108':       0.0688 / fm_to_GeV,
    'L32x64_C32P23': 0.105 / fm_to_GeV,
    'L32x64_C32P29': 0.105 / fm_to_GeV,
    'L48x96_C48P14': 0.105 / fm_to_GeV,
}

# 时间方向格点数（空间为 L，时间 = Nl × 3，LaMET 惯例）
# 下游 pz_to_gev 只用空间格点数 Nl 计算动量量子化 2π/(Nl·a)；
# 时间长度信息体现在系综名（如 L24x72 的 72）中，此表不再重复。
Nl_set = {
    'C24P29': 24, 'L24x72': 24, 'L32x64': 32, 'L32x96': 32,
    'L48x144': 48, 'L36x108': 36, 'L32x64_C32P23': 32,
    'L32x64_C32P29': 32, 'L48x96_C48P14': 48,
}

# π 介子质量（GeV）
# 用于 _extrapolate 外推中 (mπ² − MPI_PHYSICAL²) 手征修正项。
pion_mass_set = {
    'C24P29': 0.293, 'L24x72': 0.293, 'L32x64': 0.285, 'L32x96': 0.303,
    'L36x108': 0.297, 'L48x144': 0.317, 'L32x64_C32P23': 0.228,
    'L32x64_C32P29': 0.292, 'L48x96_C48P14': 0.136,
}

# 物理点 π 质量（GeV）
# 外推模型中的手征参考点；与上表系综 mπ 同单位。
MPI_PHYSICAL = 0.135


def pz_to_gev(pz: int, conf: str) -> float:
    """格点单位动量 P_z → GeV：P_z·(2π)/(N_l · a)。

    参数
    ----
    pz : int
        以格点动量单位表示的纵向动量大小（通常为偶整数，如 2、4、6）。
        本函数不对 ``pz`` 做类型/符号校验，按数值直接参与乘法。
    conf : str
        系综名，必须同时出现在 ``Nl_set`` 与 ``a_len_set`` 中
        （如 ``'L24x72'``）。

    返回
    ----
    float
        物理动量 ``P_z[GeV] = pz · 2π / (N_l · a[GeV⁻¹])``。
        对 ``'L24x72'``、``pz=2``：``2 · 2π / (24 · 0.105/0.197) ≈ 0.982`` GeV。

    异常
    ----
    KeyError
        当 ``conf`` 不在 ``Nl_set`` 或 ``a_len_set`` 中时由字典查找直接抛出。

    说明
    ----
    - 分母中的 ``N_l · a`` 即空间盒长 ``L_phys``（单位 GeV⁻¹）；因此该式
      等价于离散动量 ``2π n / L_phys``。
    - ``a`` 来自历史遗留 ``fm_to_GeV=0.197`` 表，精度受该约定限制。
    """
    # 离散动量量子化：p = n · (2π/L)，L = N_l · a；a 物理解释为 GeV⁻¹。
    return pz * 2.0 * np.pi / (Nl_set[conf] * a_len_set[conf])
