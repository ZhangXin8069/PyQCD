"""PyQCD — lattice-QCD toolkit with a native, `opt_einsum`-compatible engine.

The top-level package is intentionally almost empty: subpackages are imported on
demand so that a plain ``import pyqcd`` stays cheap and never pulls a heavy
dependency (torch, matplotlib, cupy, h5py ...) unless the module that needs it is
actually used.

Subpackages
-----------
``pyqcd.lattice``      constants, DeGrand–Rossi gamma matrices, SU(2) algebra
``pyqcd.gauge``        Wilson/Polyakov loops, Clover field strength, topology
``pyqcd.smear``        HYP and Stout smearing, SU(3) projection
``pyqcd.operator``     Clover / dual field strength, flowed gluon OPE operators
``pyqcd.vertex``       VdV/VVV vertices, momentum smearing, eigenvector compression
``pyqcd.contraction``  Wick contraction, baryon operators, distillation contractions
``pyqcd.renorm``       gradient flow, Z_R, hybrid scheme, NLO matching
``pyqcd.tools``        backend switching, I/O, slices, environment capture
``pyqcd.analysis``     resampling, fits, ratio / effective-mass / energy helpers
``pyqcd.pipeline``     configuration and the multi-step pipeline
``pyqcd.parallel``     resource detection (CPU/GPU/RAM/disk snapshot)
``pyqcd.einsum``       contraction engine (``opt_einsum``-compatible API)

Examples
--------
>>> import numpy as np
>>> import pyqcd.einsum as pe
>>> a = np.arange(6.0).reshape(2, 3)
>>> b = np.arange(12.0).reshape(3, 4)
>>> bool(np.allclose(pe.contract("ij,jk->ik", a, b), a @ b))
True

``python -m pyqcd`` prints the version, the active native backend, the optional
dependencies and the subpackage list; ``python -m pyqcd --version`` prints the
version only.

中文说明（面向二次开发者与 agent）
--------------------------------
1. 模块定位
   ``pyqcd`` 是整个格点 QCD 研究仓库的顶层 Python 包，核心物理目标是计算
   「使用梯度流重整化方案的核子中的胶子 TMD-PDF」。本文件只承担包级导出与
   惰性加载，不执行任何物理计算，也不在导入时初始化 GPU/CUDA、matplotlib
   绘图后端或 HDF5 文件句柄，因此适合被脚本、测试和 agent 快速 import。

2. 背景与约定
   - 物理链：规范组态 -> 梯度流（Wilson flow，RK3）-> Clover/对偶场强与
     staple 胶子算符 -> 蒸馏 2pt/3pt 关联函数和不连同比值 -> 混合方案/自重整化
     Z_R -> 傅里叶变换与 NLO 匹配 -> 连续极限外推。
   - 张量约定：规范场 ``(Nt, Nz, Ny, Nx, 4, 3, 3)``；γ 矩阵采用
     DeGrand–Rossi 基；格距/动量换算常量放在 :mod:`pyqcd.lattice`。
   - 后端约定：数组后端由 :mod:`pyqcd.tools` 的 ``set_backend`` 切换
     （numpy / cupy / torch），生产代码不直接 import cupy 做计算；精度由
     ``set_precision('complex64'|'complex128')`` 控制。
   - 导入约定：生产代码不得 import ``refer/``（只读参考）或
     ``pyqcd.testing``（测试归属包），依赖方向保持单向。

3. 主要公开 API 一览
   - ``__version__``：安装包版本字符串（当前 ``"0.5.22"``）。
   - ``__all__``：允许按属性访问的子包名列表。
   - ``__getattr__(name)``：PEP 562 惰性导入口，按需 import 子包并缓存。
   - ``__dir__()``：返回全局名称与 ``__all__`` 的并集，便于交互式补全。

4. 数据流 / 上下游
   下游脚本/测试/CLI 通过 ``import pyqcd`` 取得版本或访问 ``pyqcd.<子包>``；
   ``pyqcd.pipeline`` 与 ``pyqcd.testing`` 是最主要的调用方；``pyqcd.renorm``、
   ``pyqcd.operator``、``pyqcd.contraction`` 等子包之间通过显式函数调用与
   h5/npy 产物文件衔接，不在顶层包建立全局状态。

5. 最小使用示例
   ::

       import pyqcd
       print(pyqcd.__version__)
       import pyqcd.einsum as pe
       c = pe.contract("ij,jk->ik", a, b)  # 与 numpy/opt_einsum 兼容

6. 注意事项与边界
   - 顶层包不预导入子包，因此 ``dir(pyqcd)`` 与属性访问会触发按需导入；
     首次访问 torch 类子包时可能较慢或触发可选依赖 ImportError。
   - 不支持的属性访问抛出 ``AttributeError``，不会静默返回 ``None``。
   - 修改 ``__version__`` 应与发布标签/版本管理保持同步。
   - 本文件不含数值逻辑，禁止在此添加隐式副作用或后端初始化代码。
"""
from __future__ import annotations

# 顶层公开子包清单：__getattr__ 只对列出的名称做惰性导入，__dir__ 也会并入
__all__ = [
    "analysis",
    "contraction",
    "einsum",
    "gauge",
    "lattice",
    "operator",
    "parallel",
    "pipeline",
    "renorm",
    "smear",
    "tools",
    "vertex",
]

# 当前发布版本（与仓库 tag/release 保持同步）
__version__ = "0.5.22"

# 私有别名导入：避免在包命名空间暴露 "importlib" 作为公开属性
import importlib as _importlib


def __getattr__(name: str):
    """Import a subpackage on first attribute access (PEP 562).

    ``import pyqcd`` stays cheap; ``pyqcd.einsum`` and friends resolve lazily so
    that ``dir(pyqcd)`` and attribute access both work as users expect.

    目的
    ----
    实现 PEP 562 的模块级惰性属性解析：只有真正访问 ``pyqcd.<name>`` 时才
    import 对应子包，避免顶层导入连带加载 torch/cupy/matplotlib 等重依赖。

    参数
    ----
    name : str
        请求的属性名。若在 ``__all__`` 中，则按 ``pyqcd.<name>`` 导入子包并
        写回模块全局字典缓存，后续访问直接命中字典。

    返回
    ----
    module
        已导入并缓存的子包对象。

    异常
    ----
    AttributeError
        当 ``name`` 不在 ``__all__`` 中（包括私有名称或拼写错误）时抛出，
        错误消息明确给出模块名与属性名。

    Notes
    -----
    - Python 模块的 ``from pyqcd import einsum`` 与 ``pyqcd.einsum`` 都会
      触发本函数（在属性缺失时），因此需要同时保证 ``__all__`` 与命名一致。
    - 只缓存成功导入的子包；若子包内部因缺可选依赖抛 ImportError，该异常
      会原样向上传播，不会被吞掉。
    - 不要在 ``__all__`` 中列入不存在或带副作用的名称。
    """
    # 仅允许 __all__ 中的公开子包；首次访问 import 后写回 globals 缓存
    if name in __all__:
        module = _importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    # 私有名/未知属性严格抛 AttributeError，保持标准模块语义
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """返回已加载全局名称与公开子包名的排序并集。

    目的
    ----
    供交互式 ``dir(pyqcd)`` 与 IDE/agent 自动补全使用，未加载的子包也会出现，
    避免用户必须先 import 才能在补全列表中看到 ``pyqcd.pipeline`` 等名称。

    返回
    ----
    list[str]
        去重并升序排序后的名称列表：``globals()`` 的键与 ``__all__`` 的并集。

    Notes
    -----
    本函数不触发任何子包导入，纯元数据操作，无副作用。
    """
    # globals 键与公开子包清单取并集，不触发任何子包导入
    return sorted(set(globals()) | set(__all__))
