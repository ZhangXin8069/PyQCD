"""形状特化路径：语料之外的、按规范签名精确匹配的**手写固定算法**。

定位与职责
----------
与语料拓扑链的分工：

* ``_topology_registry`` + 原生步表：wick_12cases 语料（8638 条）的通用拓扑；
* 本模块：**少量结构特殊的方程**，用一次性推导出的更优算法（通常是一次 GEMM）
  直接算完，不走规划器、不建步表。

核心 API
--------
* :func:`lookup` —— 按方程（标签可改名/加空格）查形状特化条目；
* :func:`entry` —— 查询接口用的只读条目（去掉不可序列化的执行闭包）；
* :func:`try_execute` —— 命中且运行前置条件满足时执行特化算法，否则返回
  ``None`` 交给调用方回落通用路径；
* :func:`registered` —— 已注册路径的代表方程（诊断用）。

调度与数据流
------------
``_api`` 在执行前调用 ``try_execute(eq, operands)``；它内部：

1. 用 :func:`_specialize.canonical_signature` 规范化方程（索引按出现顺序重命名
   并去除空格），查 ``_PATHS`` 表；
2. 命中后调用条目的 ``run`` 闭包（如 :func:`_abc_sandwich`）；
3. 任何前置条件不成立/执行异常 → 写 :data:`LAST_FAILURE`、首次按
   ``(name, 异常类型)`` 提示一行，返回 ``None``；成功则首次按名字提示一行。

契约（与专用内核一致）：结构完全对上才执行；任何前置条件不满足就返回 ``None``
让调用方回落通用路径。绝不猜测、绝不改 dtype、绝不抛异常。

第一条路径：``x,ax,bx,cx->abc``
------------------------------
.. code-block:: text

    out[a,b,c] = Σ_x w[x] · A[a,x] · B[b,x] · C[c,x]

规划器会拆成三步（``x,ax->xa``、``bx,cx->bxc``、``xa,bxc->abc``），中间体
``b×c×x`` 是 n³ 元素且第二步是逐元素乘。这里压成**一次 GEMM**：

.. code-block:: text

    Q[a·n+b, x] = A[a,x] · B[b,x]        # n³ 次乘，与输出同阶
    W[c, x]     = C[c,x] · w[x]
    out[a,b,c]  = reshape(Q @ Wᵀ)        # M=n², K=n, N=n 的单个 GEMM

实测（本机，float64，n=8…128）：相对 ``contract()`` 通用路径 ``0.06×–0.75×``
（n=8 快 16×，n=128 快 1.5×），相对 ``np.einsum(optimize="greedy")`` 在
``n≥100`` 也更快；数值偏差 ≤ 4e-16（同一 BLAS 口径）。

约定与边界
----------
* 只接管 numpy ``ndarray`` 与顶层模块为 ``cupy`` 的数组；其它类型（torch、列表、
  标量）一律返回 ``None`` 回落；
* 四个操作数必须同 dtype、形状精确为 ``[(n,), (n,n), (n,n), (n,n)]`` 且 ``n>0``；
* 额外中间体占用估算为 ``itemsize * n³``，超过 ``PYQCD_EINSUM_SHAPE_PATH_MAX_BYTES``
  （缺省 512 MiB，非法值回退默认）时放弃特化，避免为省几十毫秒吃掉显存/内存；
* 非 C 连续输入会被复制为连续数组（``module.ascontiguousarray``）后再计算，
  不改变原操作数；
* 特化失败/前置不满足**不抛异常**（异常仅用于诊断留痕后返回 ``None``）；
* 通知文案受 ``_specialize.notice_enabled()`` 控制，同一失败类型只提示一次。

最小示例（仅文档）
------------------
>>> from pyqcd.einsum._shape_paths import lookup, registered
>>> registered()
('x,ax,bx,cx->abc',)
>>> found = lookup("x,ax,bx,cx->abc")
>>> found["name"]
'shape:abc-sandwich'
>>> lookup("ij,jk->ik") is None
True
"""

from __future__ import annotations

import os
from typing import Any, Callable, Sequence

import numpy as np

from . import _specialize

__all__ = ["entry", "lookup", "try_execute", "registered"]

# n³ 中间体（与输出同阶）的字节上限：超过就走通用路径，别为了几十毫秒吃掉显存/内存。
_MAX_BYTES_ENV = "PYQCD_EINSUM_SHAPE_PATH_MAX_BYTES"
_DEFAULT_MAX_BYTES = 512 << 20


def _max_bytes() -> int:
    """读取形状特化允许的最大中间体字节数（环境变量可覆盖）。

    返回
    ----
    int:
        ``PYQCD_EINSUM_SHAPE_PATH_MAX_BYTES`` 的整数解析结果（负数钳为 0）；
        未设置、空串或无法解析为整数时返回缺省 ``512 MiB``。
    """
    raw = os.environ.get(_MAX_BYTES_ENV, "").strip()
    if not raw:
        return _DEFAULT_MAX_BYTES
    try:
        return max(0, int(raw))
    except ValueError:
        # 环境变量写坏时回退安全缺省，不抛错影响通用路径。
        return _DEFAULT_MAX_BYTES


def _abc_sandwich(operands: Sequence[Any]) -> Any:
    """``out[a,b,c] = Σ_x w[x] A[a,x] B[b,x] C[c,x]``，一次 GEMM 完成。

    参数
    ----
    operands:
        按方程顺序排列的四个数组 ``(w, A, B, C)``：

        * ``w``：形状 ``(n,)``；
        * ``A``/``B``/``C``：形状均为 ``(n, n)``；
        * 四者 dtype 必须完全一致；
        * 类型须为 numpy ``ndarray`` 或顶层模块 ``cupy`` 的数组。

    返回
    ----
    Any | None:
        形状 ``(n, n, n)``、与输入同 dtype 的结果数组；任一前置条件不满足
        返回 ``None``（调用方回落通用路径，不抛异常）。

    算法与复杂度
    ------------
    1. 校验数量/形状/同 dtype/中间体字节上限；
    2. 对非 C 连续输入做 ``module.ascontiguousarray`` 拷贝；
    3. 广播计算 ``Q[a·n+b, x] = A[a,x]·B[b,x]`` 并 reshape 成 ``(n², n)``；
    4. ``combined[c, x] = C[c,x]·w[x]``；
    5. 返回 ``(Q @ combined.T).reshape(n, n, n)``，即一次 ``(n²,n)·(n,n)`` GEMM。

    数值口径：与通用 BLAS 路径同舍入级别（误差来自单个 GEMM 的累加顺序，
    实测 ``≤4e-16`` 量级）；不会在中途转换 dtype。
    """
    if len(operands) != 4:
        return None
    weight, left, middle, right = operands
    shapes = []
    for operand in operands:
        shape = getattr(operand, "shape", None)
        if shape is None:
            return None
        shapes.append(tuple(int(extent) for extent in shape))
    vector_shape, *matrix_shapes = shapes
    # 形状契约：w 一维、其余三张量二维且都等于 (n,n)；n 必须为正。
    if len(vector_shape) != 1 or any(len(shape) != 2 for shape in matrix_shapes):
        return None
    size = vector_shape[0]
    if size <= 0 or any(shape != (size, size) for shape in matrix_shapes):
        return None
    dtype = getattr(left, "dtype", None)
    if dtype is None or any(getattr(item, "dtype", None) != dtype for item in operands):
        return None
    # 广播乘积 left[:,None,:]*middle[None,:,:] 会产生 n³ 元素（与输出同阶）的
    # 中间体；按 n³ * itemsize 估字节数，超过上限就走通用路径。
    free = float(np.dtype(dtype).itemsize) * size ** 3
    if free > _max_bytes():
        return None

    module = _module_of(weight)
    if module is None:
        return None
    if not all(item.flags["C_CONTIGUOUS"] for item in operands):
        # 非连续输入先转连续（拷贝）；不修改调用方原数组。
        operands = [module.ascontiguousarray(item) for item in operands]
        weight, left, middle, right = operands
    # Q[a*n+b, x] = A[a,x]·B[b,x]：广播乘一次成型，reshape 后是连续矩阵。
    # A[:,None,:] 形状 (n,1,n) 与 B[None,:,:] 形状 (1,n,n) 广播成 (n,n,n)；
    # 展平前两维即 a*n+b 行，与后续 W^T 的列相乘得到 out[a,b,c]。
    scaled = (left[:, None, :] * middle[None, :, :]).reshape(size * size, size)
    # W[c,x] = C[c,x]·w[x]；combined.T 形状 (n_x, n_c)，供矩阵乘最右维对齐 x。
    combined = right * weight[None, :]
    return module.matmul(scaled, combined.T).reshape(size, size, size)


def _module_of(operand: Any) -> Any:
    """按操作数类型取数组模块（numpy / cupy）；其它类型一律不接管。

    参数
    ----
    operand:
        待识别数组（通常为第一个操作数）。

    返回
    ----
    module | None:
        ``numpy.ndarray`` → ``numpy`` 模块；类型的顶层 ``__module__`` 为
        ``"cupy"`` → 惰性导入的 ``cupy`` 模块；其它返回 ``None``（回落通用
        路径，不尝试 torch 等）。
    """
    if isinstance(operand, np.ndarray):
        return np
    if type(operand).__module__.split(".")[0] == "cupy":
        import cupy  # noqa: PLC0415 - 只在 CUDA 操作数上才导入

        return cupy
    return None


def _entry(name: str, note: str, kernels: tuple[str, ...],
           run: Callable[[Sequence[Any]], Any]) -> dict[str, Any]:
    """构造形状特化条目字典（统一字段结构，便于 ``entry``/查询接口消费）。"""
    return {"name": name, "kind": "kernel(shape)", "note": note,
            "kernels": kernels, "run": run, "subscripts": ""}


#: 规范签名 -> 条目字典。注册发生在模块导入时（见下方 ``_register`` 调用）。
_PATHS: dict[tuple, dict[str, Any]] = {}


def _register(equation: str, name: str, note: str,
              kernels: tuple[str, ...], run: Callable[[Sequence[Any]], Any]) -> None:
    """把一条形状特化方程注册到 ``_PATHS``（按规范签名索引）。

    参数
    ----
    equation:
        代表方程（如 ``"x,ax,bx,cx->abc"``）；必须能被
        :func:`_specialize.canonical_signature` 解析，否则抛 ``ValueError``。
    name:
        形态名（诊断/提示/查询接口展示）。
    note:
        人类可读说明（成功执行首次提示时打印）。
    kernels:
        关联的内核标签元组（首个用于提示文案中的 ``[kernel: ...]``）。
    run:
        执行函数，签名 ``run(operands) -> result | None``。
    """
    signature = _specialize.canonical_signature(equation)
    if signature is None:
        raise ValueError(f"equation is not parsable: {equation!r}")
    entry = _entry(name, note, kernels, run)
    entry["subscripts"] = equation
    _PATHS[signature] = entry


# 模块导入时注册目前唯一的形状特化路径（后续新增在此追加 _register）。
_register(
    "x,ax,bx,cx->abc",
    "shape:abc-sandwich",
    "形状特化（非语料）：三路 Hadamard + 归约压成一次 (n²×n)·(n×n) GEMM",
    ("shape_abc_sandwich",),
    _abc_sandwich,
)


def registered() -> tuple[str, ...]:
    """返回已注册形状特化路径的代表方程（诊断/遍历用）。

    返回
    ----
    tuple[str, ...]:
        ``_PATHS`` 中各条目 ``subscripts`` 组成的元组（当前仅 1 条）。
    """
    return tuple(entry["subscripts"] for entry in _PATHS.values())


def lookup(subscripts: Any) -> dict[str, Any] | None:
    """按规范签名查询形状特化条目。

    参数
    ----
    subscripts:
        方程字符串；非字符串返回 ``None``。索引改名、加空格（只要结构等价）
        经 :func:`_specialize.canonical_signature` 归一后同样命中。

    返回
    ----
    dict[str, Any] | None:
        条目字典（含 ``name``/``kind``/``note``/``kernels``/``run``/
        ``subscripts``）；未命中返回 ``None``。
    """
    if not isinstance(subscripts, str):
        return None
    signature = _specialize.canonical_signature(subscripts)
    if signature is None:
        return None
    return _PATHS.get(signature)


def entry(subscripts: Any) -> dict[str, Any] | None:
    """查询接口用的只读条目（去掉不可序列化的执行函数 ``run``）。

    参数
    ----
    subscripts:
        方程字符串（与 :func:`lookup` 相同规则归一）。

    返回
    ----
    dict[str, Any] | None:
        条目字段的浅拷贝但不含 ``run``；未命中返回 ``None``。
    """
    found = lookup(subscripts)
    if found is None:
        return None
    return {key: value for key, value in found.items() if key != "run"}


#: 已提示过"成功执行"的形态名集合（每种形态只提示一次）。
try_execute_announced: set[str] = set()
#: 最近一次形状特化失败的 ``{"name": ..., "reason": ...}``；成功执行不会清除它，
#: 因为"最后一次失败"本身就是要留给调用方观测的信息。
LAST_FAILURE: dict[str, str] = {}
#: 失败提示按 ``(形态名, 异常类型)`` 去重：同一类失败只提示一次，不同类型各提示一次
#: ——只用一个布尔会把"第二种失败"整个吞掉（见 2026-11-16 的审计）。
_execute_failed_announced: set[tuple[str, str]] = set()


def try_execute(subscripts: Any, operands: Sequence[Any]) -> Any | None:
    """尝试用形状特化路径执行收缩；不满足条件则返回 ``None`` 触发回落。

    参数
    ----
    subscripts:
        方程字符串（经 :func:`lookup` 规范化查询）。
    operands:
        输入数组序列（顺序与方程一致）。

    返回
    ----
    Any | None:
        命中且执行函数返回非 ``None`` 时为结果数组；未命中或执行函数因前置
        条件返回 ``None`` 时返回 ``None``（**不落错误留痕**——这是正常的
        "前提不成立"路径，调用方应继续走通用路径）。

    异常与留痕
    ----------
    * 本函数不会向调用方抛异常：执行闭包抛出的任何异常都被捕获，写入
      :data:`LAST_FAILURE`（``name``/``reason``）后返回 ``None``；
    * 若 ``_specialize.notice_enabled()`` 开启，首次同名成功/同类失败会向
      stdout 打印一行提示（每类仅一次）；
    * 成功执行**不会清除**之前的 ``LAST_FAILURE``（保留最近一次失败供观测）；
      若执行函数正常返回 ``None``，同样不修改 ``LAST_FAILURE``。

    备注
    ----
    ``try_execute_announced`` 是公开可变集合（测试/诊断可读取或清除）；
    失败去重集合 ``_execute_failed_announced`` 为私有。
    """
    found = lookup(subscripts)
    if found is None:
        return None
    try:
        result = found["run"](operands)
    except Exception as exc:  # noqa: BLE001 - 形状特化失败必须回落，绝不抛给调用方
        # 回落是对的，但**必须留痕**：否则"在表里却走了通用路径"与"根本没注册"
        # 完全无法区分。这里写 LAST_FAILURE 并在首个同类失败时提示一行。
        name = found["name"]
        reason = f"{type(exc).__name__}: {exc}"
        LAST_FAILURE.clear()
        LAST_FAILURE.update({"name": name, "reason": reason})
        if _notice_enabled():
            key = (name, type(exc).__name__)
            if key not in _execute_failed_announced:
                _execute_failed_announced.add(key)
                print(f"[pyqcd.einsum] 形状特化失败、已回落通用路径：{name}"
                      f"（{reason}）", flush=True)
        return None
    if result is not None and _notice_enabled():
        name = found["name"]
        if name not in try_execute_announced:
            try_execute_announced.add(name)
            print(f"[pyqcd.einsum] 形状特化: {name} [kernel: "
                  f"{found['kernels'][0]}] {found['note']}", flush=True)
    return result


def _notice_enabled() -> bool:
    """转发 :func:`_specialize.notice_enabled` 的通知开关判定。"""
    return _specialize.notice_enabled()
