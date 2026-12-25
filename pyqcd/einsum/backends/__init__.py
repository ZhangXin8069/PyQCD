"""``pyqcd.einsum`` 的后端分派公共出口（只做 re-export，实现见 :mod:`.dispatch`）。

定位与职责
----------
本包把"函数名 -> 后端库实现"的解析、可用性探测、后端推断以及跨后端转换
集中到一个命名空间，供 :mod:`pyqcd.einsum._api`、:mod:`._expr` 等上层
按需调用。所有可选后端（cupy/torch/jax/dask 等）都**惰性导入**：导入本包
不会拉起任何可选依赖。

核心导出
--------
* 函数解析：:func:`get_func`、:func:`has_einsum`、:func:`has_tensordot`；
* 后端推断/解析：:func:`infer_backend`、:func:`parse_backend`；
* 表达式与常数求值：:func:`build_expression`、:func:`evaluate_constants`、
  :func:`has_backend`、:func:`to_backend`；
* 具体转换器：:func:`to_torch`、:func:`to_cupy`、:func:`to_jax`、
  :func:`to_dask`；
* 常量表：:data:`CONVERT_BACKENDS`、:data:`EVAL_CONSTS_BACKENDS`（当前均等于
  支持 numpy 转换的后端名字元组）。

数据流
------
``_expr.ContractExpression`` 在调用期先经 :func:`parse_backend` 确定后端，
若后端支持转换且输入为 numpy 则经 :func:`build_expression` /
:func:`evaluate_constants`；执行层（``_api``/``_execute``）则经
:func:`get_func` 取 ``einsum``/``tensordot``/``transpose``。

约定
----
* 本文件不定义任何逻辑，仅 re-export；要改行为请改 ``dispatch.py``；
* ``__all__`` 列出的符号与 ``dispatch.__all__`` 完全一致。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum import backends
>>> backends.infer_backend([1, 2])
'builtins'
>>> backends.parse_backend([], "auto")
'numpy'
>>> callable(backends.get_func("einsum", "numpy"))
True
"""

from __future__ import annotations

from .dispatch import (
    CONVERT_BACKENDS,
    EVAL_CONSTS_BACKENDS,
    build_expression,
    evaluate_constants,
    get_func,
    has_backend,
    has_einsum,
    has_tensordot,
    infer_backend,
    parse_backend,
    to_backend,
    to_cupy,
    to_dask,
    to_jax,
    to_torch,
)

__all__ = [
    "CONVERT_BACKENDS",
    "EVAL_CONSTS_BACKENDS",
    "build_expression",
    "evaluate_constants",
    "get_func",
    "has_backend",
    "has_einsum",
    "has_tensordot",
    "infer_backend",
    "parse_backend",
    "to_backend",
    "to_cupy",
    "to_dask",
    "to_jax",
    "to_torch",
]
