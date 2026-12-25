"""蒸馏收缩引擎：自动 Wick 收缩、强子算符共轭、顺序传播子与动态收缩编排。

模块定位
========
``pyqcd.contraction`` 是蒸馏（distillation）关联函数计算的核心编排层：
给定 sink/source（可选 current）夸克算符字符串，自动枚举满足味守恒的
Wick 缩并（费米子符号、perambulator/顶点/γ 插入指派），并提供数据注册表
与动态收缩执行器把收缩计划映射到实际张量数组。它还包含重子/介子算符
Hermitian 共轭、双宇称投影+反周期边界符号、donghx 专用 2pt 适配、顺序
传播子（γ₅ 时间反演）以及 Wick 图 QC 可视化。

本子包不负责生成数据（perambulator/VdV/VVV 由 ``pyqcd.vertex`` 及上游
蒸馏产物提供），也不做 `refer` 导入或文件 IO；它消费:
* ``pyqcd.lattice._gamma``：DR γ 矩阵与组合（``gamma`` 等）；
* ``pyqcd.tools._base.cached_contract``：带缓存的批量 einsum；
* ``matplotlib``（仅 ``_wickplot``，可选依赖）。

核心物理约定
------------
* 算符字符串：quark token（``'u','d','s','c','b','t'`` 及其反夸克
  ``'...^d'``）、γ 插入名（如 ``'gamma_5','gamma_7','gamma_mu'`` 等，
  集合见 ``_baroperator.GAMMA_PROPERTIES``）、强子分隔符 ``'|'``；
  一个强子由两个 ``|`` 包围，可含 2 夸克（介子）、3 夸克（重子）或
  一般多夸克。数值首项可携带整体复系数。
* 自动缩并：按味配对（夸克与反夸克数量必须相等），生成全部完美匹配；
  每个匹配的费米子符号为 ``(-1)^{#inversions}``，来自把旋量场重排到
  配对顺序的置换宇称，再乘算符整体系数与 γ/重子顶点的交换反交换符号。
* perambulator 约定：``(t_sink, t_source, ...)`` 时间片之间蒸馏传播子
  经本征矢空间压缩；``PeramRegistry`` 存数组引用、按
  ``(flavor, time_labels)`` 查表，``'light'`` 同时匹配 u/d。
* 张量布局：格点蒸馏数组沿用 PyQCD 约定，eigenvector
  ``(Nev, Nz, Ny, Nx, Nc)``；perambulator 典型
  ``(4,4,Nev,Nev)``（固定时间对）或含时间轴；V 顶点首轴为动量
  ``(N_mom,...)``；γ 为 ``(4,4)``。本子包统一通过
  ``cached_contract`` 做批量 einsum，避免逐点 Python 循环。
* 双宇称投影（``_baroperator.parity_and_boundary``）：
  ``P± = ½(γ₀ ± γ₄)``（DR 基 ``gamma(0)=I``、``gamma(4)=γ₄``），并按
  反周期时间边界在 ``t_sink < t_source`` 时对 pp 翻号、
  ``t_sink > t_source`` 时对 pm 翻号。
* 费米子/γ 代数符号：``_baroperator`` 由实际 DR 矩阵直接计算
  ``GAMMA_PROPERTIES[name] = {'H':(sign,name),'T':...,'C':...}`` 及
  ``DIQUARK_TRANSPOSE_SIGN``（``(CΓ)^T = η CΓ``），而非硬编码表。

公开导出（``__init__.__all__`` 及来源）
=======================================
* ``_autowick``：``wick_contraction``（主收缩枚举）、
  ``identify_equivalent_diagrams``（等价图识别/合并）；
* ``_baroperator``：``split_hadrons``（按 ``|`` 拆强子）、
  ``classify_structure``（meson/baryon/generic）、``conjugate_operator``
  （算符 Hermitian 共轭）、``dagger_quark``（翻转 ``^d`` 标记）、
  ``parity_and_boundary``（双宇称+反周期边界）；
* ``_seqperam``：``seq_peram``（γ₅ 顺序传播子 τ_seq=γ₅τ†γ₅）；
* ``_donghx``：``contract_donghx_2pt_pair``（donghx 固定时间对 2pt 适配）；
* ``_wickplot``：``plot_figure_wick``（Wick 缩并图 QC 可视化）；
* ``_dynamic``：``PeramRegistry``、``VRegistry``、``GammaRegistry``
  （数据注册表）、``dynamic_contraction``（计划+执行工作流）、
  ``clear_plan_cache``（清空分析计划缓存）。

此外包内工具（未在 ``__all__``）：
* ``_dynamic``：``run_wick_analysis``、``calculate_contraction``、
  ``validate_plan``、内部 ``_analyze_contraction_path``/``_format_cost``
  （FLOPs 诊断）；
* ``_contract_adviser``：成本模型 ``parse_subscript``/``estimate_cost``/
  ``HardwareSpec``/``ParsedContraction``/``ContractionCost``；
* ``_autowick`` 内部等价图辅助；``_baroperator`` 的算符解析/共轭子函数
  与 ``Gamma`` 包装类。

数据流与上下游
--------------
* 上游：``pyqcd.lattice``（γ 矩阵），``pyqcd.tools``（`_base`/
  `cached_contract`），调用方提供的算符字符串与注册表数据（来自
  ``vertex``/蒸馏管线数组）。
* 典型流程：``wick_contraction`` 生成结果字典 →
  ``run_wick_analysis``/``dynamic_contraction`` 构建计划（可选等价图
  合并、忽略断连图）→ 将 peram/V/γ 数据注册进 Registry →
  ``calculate_contraction``/``calculate_all`` 执行批量 einsum 收缩 →
  可选 ``parity_and_boundary`` 得到 ``(pp,pm)`` 关联函数。
* 下游：``pyqcd.pipeline._steps`` 的 2pt/3pt/4pt 步骤、``pyqcd.testing``
  回归/契约、分析层（``pyqcd.analysis``）消费关联函数结果。
* 不 import ``refer``；算法逻辑自包含地照抄参考脚本。``_donghx`` 是
  参考实现的小适配层，不改变通用动态收缩的费米子约定。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.contraction import wick_contraction, dynamic_contraction
    from pyqcd.contraction._dynamic import (
        PeramRegistry, VRegistry, GammaRegistry,
    )
    w = wick_contraction(["|", "u", "gamma_5", "d^d", "|"],
                         ["|", "u^d", "gamma_5", "d", "|"], Cpt="2pt")
    peram_reg, v_reg, gamma_reg = PeramRegistry(), VRegistry(), GammaRegistry()
    # ... register arrays ...
    calc = dynamic_contraction(
        [(w["sink_operators"], w["source_operators"])],
        peram_registry=peram_reg, v_registry=v_reg, gamma_registry=gamma_reg,
        Cpt="2pt", verbose=False)
    corr = calc.calculate_all()

注意事项/边界
--------------
1. 文件保留历史重复导入 ``from argparse import Namespace``（原文件
   第 1 行与第 3 行各一条）以及位于 import 之后的原字符串表达式，
   仅为不改变历史 AST/可执行语句；真正的模块文档是本段最顶部字符串。
2. ``wick_contraction`` 支持通配符 ``'q','q^d'``（六味）与
   ``'l','l^d'``（u,d 轻味），输出随通配符展开为 list[dict] 或单 dict；
   未匹配味平衡的替换会被跳过（可能返回空列表）。
3. ``dynamic_contraction`` 默认 ``ignore_dis=True`` 跳过断开图（如
   ``t_q == t_aq``），默认 ``use_equivalence=False``；计划缓存以
   operator_groups/Cpt/索引/等价选项/Projection/Oindex 为键，跨调用
   复用需注意注册表数据变化不影响计划（计划只含索引结构）。
4. ``_wickplot`` 需可选依赖 matplotlib；缺失时抛带安装提示的
   ``ImportError("...pip install \"pyqcd[plot]\"")``。
5. 运行期不 import ``refer`` 或 ``pyqcd.testing``。
"""
from argparse import Namespace
"""蒸馏收缩引擎：自动 Wick 收缩、重子算符、顺序传播子、动态收缩。"""
from argparse import Namespace

from ._autowick import wick_contraction, identify_equivalent_diagrams
from ._baroperator import (
    split_hadrons, classify_structure, conjugate_operator, dagger_quark,
    parity_and_boundary,
)
from ._seqperam import seq_peram
from ._donghx import contract_donghx_2pt_pair
from ._wickplot import plot_figure_wick
from ._dynamic import PeramRegistry, VRegistry, GammaRegistry, dynamic_contraction, clear_plan_cache

__all__ = [
    "wick_contraction", "identify_equivalent_diagrams",
    "split_hadrons", "classify_structure", "conjugate_operator", "dagger_quark",
    "parity_and_boundary",
    "seq_peram", "contract_donghx_2pt_pair", "plot_figure_wick",
    "PeramRegistry", "VRegistry", "GammaRegistry", "dynamic_contraction",
    "clear_plan_cache",
]

Namespace.__module__ = "pyqcd.contraction"
