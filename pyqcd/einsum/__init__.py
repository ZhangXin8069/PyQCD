"""Optimized Einstein summation for :mod:`pyqcd`.

This package is a self-contained reimplementation of ``opt_einsum``'s public
API: :func:`contract_path` finds a cost minimizing contraction order,
:func:`contract` evaluates it, and :func:`contract_expression` caches the
resulting contraction list for repeated evaluation.

Only re-exports live here; the implementation is in the private modules.

Stability: the qcd-einsum stable line has been frozen since tag ``stab31``
(first frozen release 0.4.1; 0.4.2 only fixes documentation wording and keeps
code and numerics unchanged). Behaviour-changing edits are disallowed by
default until the next qcd-einsum stable release; see ``AGENTS.md`` §0.

速览（给新读者 / Agent 的阅读路线）
-----------------------------------
* **定位**：本文件是 ``pyqcd.einsum`` 的**纯再导出层**。实现全部位于
  ``_api.py``（``contract`` / ``contract_path`` / 缓存与选路）、``_expr.py``
  （``contract_expression``）、``_plan_py.py`` / ``paths.py``（规划器）、
  ``_native.py`` 与 ``_kernel_kupl.py`` / ``_kernel_cuda.py``（原生与专用内核）、
  ``_profile_cache.py``（配置表）等私有模块；这里只负责把稳定公共名摆到包顶层。
* **数据流**：``contract_path`` 解析方程 → 规划/查表得到 contraction list；
  ``contract`` 先走默认/配置表选路（elementwise → cupy 委派 → 原生执行器 →
  Python 分步），必要时由专用内核接管；``contract_expression`` 把同一方程与形状
  的规划结果固化为可复用对象；``shared_intermediates`` 提供公共子表达式中介缓存。
* **懒加载**：``helpers`` / ``blas`` / ``parser`` 三个子模块以及 ``BranchBound`` /
  ``DynamicProgramming`` / ``RandomGreedy`` / ``linear_to_ssa`` / ``ssa_to_linear``
  不在 import 期立即导入，而是由 ``__getattr__`` 按需解析并写回 ``globals()``。
  这样导入本包时不必连带加载规划器与外部依赖，同时保持在 ``__all__`` 中的名字面。
* **最小使用示例**（仅文档说明）::

      import numpy as np
      from pyqcd import einsum
      a = np.ones((2, 3))
      b = np.ones((3, 4))
      out = einsum.contract("ij,jk->ik", a, b)       # 数值收缩
      path, info = einsum.contract_path("ij,jk->ik", a, b)
      expr = einsum.contract_expression("ij,jk->ik", (2, 3), (3, 4))
      expr(a, b)                                     # 复用规划结果

* **边界 / 冻结**：稳定版本自 ``stab31``（首个冻结版 0.4.1）起冻结；不得改变
  公共签名、分派链、缓存/线程语义与数值行为。生产代码不 import ``refer/`` 或
  ``pyqcd.testing``；测试契约在 ``pyqcd/testing/_einsum_*_contract.py`` 与
  包内契约测试中核对。模块顶部的 ``_threads_module.apply()`` 只按物理核数初始化
  默认线程配置，显式环境变量可覆盖。
"""

from __future__ import annotations
import os

import importlib
from typing import Any

from . import backends, paths
from ._api import (cache_clear, cache_stats, contract, contract_path, last_kernel,
                   last_profile)
from ._expr import ContractExpression, contract_expression, format_const_einsum_str, shape_only
from ._pathinfo import PathInfo
from ._specialize import describe as specializations
from ._native import build_info
from ._sharing import count_cached_ops, shared_intermediates
from .backends.dispatch import (
    get_func,
    has_backend,
    has_einsum,
    has_tensordot,
    infer_backend,
    parse_backend,
)
from .paths import PATH_OPTIONS, PathOptimizer, get_path_fn, register_path_fn

from . import _threads as _threads_module

# 默认按物理核数配置 OpenMP 与 BLAS 线程（可用环境变量覆盖，见 _threads 文档）。
_threads_module.apply()

__all__ = [
    "configure_threads",
    "thread_info",
    "thread_profiles",
    "probe",
    "format_report",
    "backends",
    "build_info",
    "blas",
    "ContractExpression",
    "cache_clear",
    "cache_stats",
    "contract",
    "contract_expression",
    "contract_path",
    "count_cached_ops",
    "format_const_einsum_str",
    "get_func",
    "get_path_fn",
    "get_symbol",
    "has_backend",
    "has_einsum",
    "has_tensordot",
    "helpers",
    "infer_backend",
    "last_kernel",
    "last_profile",
    "parse_backend",
    "parser",
    "PATH_OPTIONS",
    "PathInfo",
    "PathOptimizer",
    "paths",
    "query_specialization",
    "register_path_fn",
    "shape_only",
    "shared_intermediates",
    "specializations",
]

# 以下三个模块与五个规划器类按需懒加载：保持包顶层导出名字面稳定，同时把
# 导入成本（规划器及其可选依赖）推迟到真正访问时。`__getattr__` 解析一次后会
# 写回 globals()，后续访问不再进入 Python 的 module getattr 慢路径。
_LAZY_MODULES = ("helpers", "blas", "parser")
_LAZY_PATH_ATTRS = (
    "BranchBound",
    "DynamicProgramming",
    "RandomGreedy",
    "linear_to_ssa",
    "ssa_to_linear",
)


def __getattr__(name: str) -> Any:
    """按需解析懒加载的兄弟模块与规划器类（PEP 562 模块级 ``__getattr__``）。

    参数
    ----
    name:
        调用方以 ``pyqcd.einsum.<name>`` 访问的属性名（仅在该名字未存在于模块
        字典时才会进入本函数）。

    返回
    ----
    Any
        解析到的子模块对象、函数或规划器类；解析成功后会写回 ``globals()``，
        从而保证同一进程内只解析一次。

    异常
    ----
    AttributeError
        名字不在懒加载清单里（或 ``paths`` 中确实没有对应规划器类），抛出标准
        ``AttributeError``，不会伪造 ``None``。

    说明
    ----
    ``helpers`` / ``blas`` / ``parser`` 三个模块整体懒加载；``get_symbol`` 单独
    从 ``parser`` 取函数；五个规划器类（``BranchBound`` 等）取自 ``paths``。
    该函数只做解析，不改变任何执行路径或全局选路状态。
    """
    if name in _LAZY_MODULES:
        module = importlib.import_module(f".{name}", __package__)
        globals()[name] = module
        return module

    if name == "get_symbol":
        # parser 属于懒加载模块，单独取函数时避免把整个子模块名暴露为已解析属性。
        value = importlib.import_module(".parser", __package__).get_symbol
        globals()["get_symbol"] = value
        return value

    if name in _LAZY_PATH_ATTRS:
        try:
            value = getattr(paths, name)
        except AttributeError:
            pass
        else:
            globals()[name] = value
            return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def thread_profiles() -> dict:
    """返回本机自动解析出的两档线程配置（``kernel`` / ``generic``）。

    参数
    ----
    无。

    返回
    ----
    dict
        含 ``kernel`` 与 ``generic`` 两档的线程参数字典（OpenMP / BLAS 线程数、
        来源等，具体字段见 :mod:`._threads` 的 ``profiles``）。

    说明
    ----
    只读查询，不应用配置、不写环境变量；需要实际改线程数请用
    :func:`configure_threads`。
    """
    return _threads_module.profiles()


def thread_info() -> dict:
    """返回当前生效的 OpenMP / BLAS 线程配置及其解析来源。

    参数
    ----
    无。

    返回
    ----
    dict
        当前生效值以及每个值来自默认自动解析、环境变量还是运行时覆盖的说明
        （与 :func:`configure_threads` 的返回值同源）。

    说明
    ----
    纯查询，不触发重新应用线程配置。
    """
    return _threads_module.current()


def configure_threads(omp: int | None = None, blas: int | None = None,
                      force: bool = False) -> dict:
    """在运行时覆盖 OpenMP / BLAS 线程数并立即应用。

    参数
    ----
    omp:
        OpenMP 线程数（正整数）；``None`` 表示保留当前环境 / 自动解析值，
        不写入 ``OMP_NUM_THREADS``。
    blas:
        BLAS 线程数（正整数）；``None`` 表示保留当前环境 / 自动解析值，
        不写入 ``OPENBLAS_NUM_THREADS``。
    force:
        传给 :func:`._threads.apply` 的强制重应用标记；为 ``True`` 时即使先前
        已应用过也重新计算并设置线程配置（本函数固定传 ``True``）。

    返回
    ----
    dict
        应用后的有效线程配置（含来源信息），与 :func:`thread_info` 同结构。

    说明
    ----
    ``configure_threads(4, 2)`` 将 OpenMP 固定为 4、BLAS 固定为 2。显式设置的
    ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` 仍会压过自动值；本函数在
    调用时解析并写环境变量，同进程内后续 ``apply`` 立即生效。
    """
    # 只把显式给出的值写入环境变量；None 保持原值，避免覆盖用户现有的环境设置。
    if omp is not None:
        os.environ[_threads_module.OMP_ENV] = str(int(omp))
    if blas is not None:
        os.environ[_threads_module.BLAS_ENV] = str(int(blas))
    return _threads_module.apply(force=True)


def probe() -> dict:
    """诊断本机安装中 CUDA 快路径是否真的可用（含原生库、设备与探测结果）。

    参数
    ----
    无。

    返回
    ----
    dict
        :mod:`._probe` 的探测结果映射，可供 :func:`format_report` 渲染或由
        ``--gpu-probe`` 类入口查看。

    说明
    ----
    惰性导入 ``_probe``，避免普通 CPU 调用承担 GPU 探测 / 初始化成本。
    """
    from . import _probe as probe_module

    return probe_module.probe()


def query_specialization(subscripts: str) -> dict:
    """纯查询方程 ``subscripts`` 命中的专用路径信息（不执行任何收缩）。

    参数
    ----
    subscripts:
        待查询的 einsum 方程字符串（可包含空白；由专用查询层归一化）。

    返回
    ----
    dict
        与 :func:`pyqcd.einsum.verify_specialized.query` 完全相同的映射：含是否
        命中、规范签名、摘要与语料出处等字段；未命中时按该函数口径标注。

    说明
    ----
    纯查询：不构造操作数、不调用 ``contract()``、不修改全局状态（包括缓存以
    专用模块自身口径为准）。适合工具/报告确认"某方程是否会走特化路径"。
    """
    from .verify_specialized import query

    return query(subscripts)


def format_report(report: dict) -> str:
    """把 :func:`probe` 的结果映射渲染为人类可读文本。

    参数
    ----
    report:
        :func:`probe` 返回的（或同结构手工构造的）诊断字典。

    返回
    ----
    str
        多行可读报告文本；只做格式化，不重新探测。

    说明
    ----
    惰性导入 ``_probe``，与 :func:`probe` 保持一致，避免额外导入开销。
    """
    from . import _probe as probe_module

    return probe_module.format_report(report)
