"""``kernel_force="low"``：单精度 dedicated 内核策略。

定位与职责
----------
本模块实现 ``contract(..., kernel_force="low")`` 的**降精度专用内核**入口：
它把一次收缩交给单精度 ``dedicated`` 内核路线执行，同时记录本次调用的
精度档位与运行模式，供调用方审计"是否发生了降精度、是否走了原生转换/分块"。

语义（2026-12-15 用户指定）
--------------------------
* 输入单精度（``complex64`` / ``float32``）→ 自动退化为 ``dedicated``，不改变精度；
* 输入双精度（``complex128`` / ``float64``）→ 自动把收缩改为单精度 ``dedicated``
  （``complex64`` / ``float32``）执行，结果再转回输入的双精度 dtype。

与 :mod:`pyqcd.einsum._mixed` 共享底层 ``_low_contract``：优先走原生 pack 期转换
（numpy → KUPL、torch/cupy-CUDA → CUDA），不适用时退回显式 ``astype`` 后调用
``dedicated``；大中间体仍可走分块。强制标签语义：dedicated 跑不成即抛
``KernelUnavailableError``，绝不静默回落通用路径。

核心公开 API
------------
* :func:`contract_low` —— 主入口：执行 ``low`` 策略并返回结果。
* :func:`low_target_dtype` —— 根据输入 dtype 推导目标单精度 dtype。
* :func:`last_low` —— 读取最近一次 ``contract_low`` 的记账快照。
* :data:`LOW_LABEL` / :data:`LAST_LOW` —— 标签常量与可变记账字典。

记账字段（``LAST_LOW`` / :func:`last_low` 返回值）
-------------------------------------------------
=================  ==========================================================
字段                含义
=================  ==========================================================
``kernel``           固定为 ``LOW_LABEL``（"low"）
``high_dtype``       输入 dtype 名（如 ``"complex128"``）
``low_dtype``        计算 dtype 名（如 ``"complex64"``）；失败时为 ``None``
``downgraded``       是否发生降精度（双精度输入 → 单精度计算）
``precision_loss``   是否可预期精度损失（等同 ``downgraded``，单精度为 False）
``mode``             ``"downgrade"`` / ``"passthrough"`` / ``"unsupported"`` / ``"mismatch"``
``native_convert``  仅降精度路径：是否使用原生取数转换且未走分块
``block``            仅降精度路径：分块执行记录快照（未分块为 ``None``）
=================  ==========================================================

约定与边界
----------
* 只接受字符串方程（非字符串抛 ``ValueError``）；至少一个操作数；
* **所有操作数必须同 dtype**（否则抛 ``ValueError``，记账 ``mode="mismatch"``）；
* 支持且仅支持 ``complex128/complex64/float64/float32``；其它 dtype（含整数、
  布尔、混合 dtype）抛 :class:`pyqcd.einsum._kernel_force.KernelUnavailableError`，
  记账 ``mode="unsupported"``；
* 强制标签不静默回落：底层 ``dedicated`` 失败向上抛 ``KernelUnavailableError``；
* 单精度输入走 ``_api.contract(..., kernel_force="dedicated", profile=False,
  cache=cache, as_equivalence=False)``，等价于显式 dedicated 但不做画像/等价
  改写（避免审计标签被改写路径混淆）；
* 双精度输入的结果会被 :func:`_mixed._cast` 转回输入的高精度 dtype；
* ``LAST_LOW`` 是模块级可变字典，进程内只保留**最近一次**记录，多线程并发调用
  会互相覆盖（仅作调试/审计快照，不适合当调用返回值使用）。

最小使用示例（仅文档）
----------------------
>>> import numpy as np
>>> from pyqcd.einsum._low import low_target_dtype, last_low
>>> low_target_dtype(np.dtype("complex128"))
dtype('complex64')
>>> low_target_dtype(np.dtype("float32"))
dtype('float32')
>>> # contract_low("ij,jk->ik", [a, b]) 的记账随后可用 last_low() 读取
>>> isinstance(last_low(), (dict, type(None)))
True
"""

from __future__ import annotations

from typing import Any, Sequence

from . import _kernel_force

__all__ = ["LOW_LABEL", "LAST_LOW", "contract_low", "last_low", "low_target_dtype"]

#: 本策略的统一内核标签（与 ``_kernel_force`` 共用字符串，供错误与记账对齐）。
LOW_LABEL = _kernel_force.LOW_LABEL

#: 支持的输入 dtype → 计算 dtype 名（同数域降一档；单精度保持原档）。
_LOW_TARGET = {
    "complex128": "complex64",
    "float64": "float32",
    "complex64": "complex64",
    "float32": "float32",
}

#: 最近一次 ``low`` 调用的记账（只读快照由 :func:`last_low` 给出）。
LAST_LOW: dict[str, Any] = {}


def last_low() -> dict[str, Any] | None:
    """返回最近一次 ``low`` 调用的记账快照（浅拷贝）。

    返回
    ----
    dict[str, Any] | None:
        ``LAST_LOW`` 的 ``dict`` 浅拷贝；尚未成功/尝试过任何 ``contract_low``
        （或 ``LAST_LOW`` 为空）时返回 ``None``。

    备注
    ----
    每次 ``contract_low`` 调用都会在开始/结束处 ``clear()+update()``，失败的
    早期分支也会写入 ``unsupported``/``mismatch`` 记录，因此非 ``None`` 时至少
    含 ``kernel``/``high_dtype``/``low_dtype``/``downgraded``/``precision_loss``/
    ``mode`` 这些核心键。
    """
    return dict(LAST_LOW) if LAST_LOW else None


def low_target_dtype(dtype: Any) -> Any:
    """把输入 dtype 映射为 ``low`` 内核实际使用的单精度计算 dtype。

    参数
    ----
    dtype:
        numpy dtype 或 torch dtype（也可是可被 ``numpy.dtype`` 识别的对象）。

    返回
    ----
    Any:
        numpy 输入返回 ``numpy.dtype``；torch dtype 返回对应的 ``torch.dtype``
        对象（如 ``torch.complex64``）。映射为同数域低一档：
        ``complex128→complex64``、``float64→float32``，单精度输入原样映射。

    异常
    -------
    ValueError:
        ``dtype`` 不是四个受支持 dtype 之一（由 ``_mixed._dtype_name`` 归一后
        判断）；若对象根本无法被识别为 dtype，底层归一化可能抛 ``TypeError``。

    备注
    ----
    函数内部惰性导入 ``_mixed`` 与 ``numpy``；``_mixed._is_torch_dtype`` 用于
    判断是否需要返回 torch 端的 dtype 对象（避免调用方把 numpy dtype 传给
    torch 操作）。
    """
    from . import _mixed
    import numpy as np

    name = _mixed._dtype_name(dtype)
    if name not in _LOW_TARGET:
        raise ValueError(
            f"low 内核只接受 complex128/float64/complex64/float32，收到 {name!r}")
    target = _LOW_TARGET[name]
    if _mixed._is_torch_dtype(dtype):
        # torch 的 dtype 体系与 numpy 独立；按同名属性映射回 torch dtype。
        import torch
        return getattr(torch, target)
    return np.dtype(target)


def contract_low(subscripts: Any, operands: Sequence[Any], *,
                 optimize: Any = "auto", cache: bool | None = None) -> Any:
    """执行 ``kernel_force="low"``：单精度 dedicated（双精度输入降档后回转）。

    参数
    ----
    subscripts:
        方程字符串（仅支持标准字符串形式；非字符串抛 ``ValueError``）。
    operands:
        操作数序列；至少一个，且**必须全部同 dtype**。支持
        ``complex128/float64/complex64/float32``。
    optimize:
        传给底层收缩的路径优化器（缺省 ``"auto"``）。
    cache:
        传给 ``_api.contract`` 的缓存开关（``None`` 跟随环境判定；仅单精度
        直通分支使用；降精度分支传给 ``_mixed._low_contract``）。

    返回
    ----
    Any:
        收缩结果。单精度输入保持原 dtype；双精度输入返回输入的原 dtype
        （计算按单精度 dedicated 执行后再 cast 回高精度）。

    异常
    ------
    ValueError:
        方程非字符串、操作数为空，或操作数 dtype 彼此不一致（各自都会先写
        对应记账再抛出）。
    qcd.einsum._kernel_force.KernelUnavailableError:
        输入 dtype 不受支持（记账 ``mode="unsupported"``），或底层 dedicated
        内核不可用（强约束：不静默回落通用路径）。

    流程与记账
    ----------
    1. 取首个操作数 dtype 作为 ``high_dtype``，校验全部操作数一致；
    2. ``low_dtype = low_target_dtype(high_dtype)``，判断是否降精度；
    3. 单精度输入（``downgraded=False``）：直接 ``_api.contract(...,
       kernel_force="dedicated", profile=False, cache=cache,
       as_equivalence=False)``；
    4. 双精度输入（``downgraded=True``）：先用
       ``_mixed._native_convert_backend`` 探测是否有原生取数转换路线；调用
       ``_mixed._low_contract(..., low_dtype, high_dtype, engine="dedicated")
       执行，再 ``_mixed._cast`` 回高精度；记录 ``native_convert``（原生转换
       且未走分块）与 ``block``（分块记录快照或 ``None``）；
    5. 每个出口都清空并刷新 :data:`LAST_LOW`（包括抛错前的早期出口）。

    备注
    ----
    所有操作数会被转成 ``list`` 一次；``operands`` 不会被本函数修改。
    """
    from . import _api, _mixed
    import numpy as np

    if not isinstance(subscripts, str):
        raise ValueError("low 只支持字符串方程")
    operands = list(operands)
    if not operands:
        raise ValueError("low 至少需要一个操作数")
    high_dtype = _mixed._dtype_of(operands[0])
    high_name = _mixed._dtype_name(high_dtype)
    # ---- 闸门 1：dtype 必须是契约内四类之一；否则留痕并抛强制标签异常 ----
    if high_name not in _LOW_TARGET:
        record = {
            "kernel": LOW_LABEL,
            "high_dtype": high_name,
            "low_dtype": None,
            "downgraded": False,
            "precision_loss": False,
            "mode": "unsupported",
        }
        LAST_LOW.clear(); LAST_LOW.update(record)
        raise _kernel_force.KernelUnavailableError(
            LOW_LABEL, subscripts,
            {LOW_LABEL: f"low kernel supports complex128/float64/complex64/float32, "
                        f"got {high_name}"},
            attempted=(), resolved={})
    # ---- 闸门 2：全部操作数同 dtype（混合精度在本入口 fail closed）----
    if any(_mixed._dtype_name(_mixed._dtype_of(op)) != high_name
           for op in operands[1:]):
        record = {
            "kernel": LOW_LABEL, "high_dtype": high_name, "low_dtype": None,
            "downgraded": False, "precision_loss": False, "mode": "mismatch",
        }
        LAST_LOW.clear(); LAST_LOW.update(record)
        raise ValueError("low 需要全部操作数同 dtype")

    low_dtype = low_target_dtype(high_dtype)
    low_name = _mixed._dtype_name(low_dtype)
    downgraded = low_name != high_name
    record: dict[str, Any] = {
        "kernel": LOW_LABEL,
        "high_dtype": high_name,
        "low_dtype": low_name,
        "downgraded": bool(downgraded),
        "precision_loss": bool(downgraded),
        "mode": "downgrade" if downgraded else "passthrough",
    }
    if not downgraded:
        # 单精度输入：自动退化为 dedicated（保持 dtype），不做额外 cast。
        result = _api.contract(
            subscripts, *operands, optimize=optimize, kernel_force="dedicated",
            profile=False, cache=cache, as_equivalence=False)
        LAST_LOW.clear(); LAST_LOW.update(record)
        return result

    # 双精度输入：整式按单精度 dedicated 执行，结果转回输入双精度 dtype。
    # 先探测 packed/native 转换是否可能生效，仅用于记账（未走分块且探测为真）。
    native = _mixed._native_convert_backend(operands, low_dtype) is not None
    result = _mixed._low_contract(
        subscripts, operands, low_dtype, high_dtype, engine="dedicated",
        optimize=optimize, cache=cache)
    result = _mixed._cast(result, high_dtype)
    record["native_convert"] = bool(native and _mixed._LAST_BLOCK is None)
    record["block"] = (dict(_mixed._LAST_BLOCK)
                       if _mixed._LAST_BLOCK is not None else None)
    LAST_LOW.clear(); LAST_LOW.update(record)
    return result
