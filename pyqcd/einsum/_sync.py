"""设备同步：让"计时"量到的是**算完**的时间，而不是"下发完"的时间。

定位与职责
----------
CUDA 异步栈（cupy / torch.cuda）上的 kernel 启动后立即返回，``time.perf_counter()``
得到的只是"入队耗时"而不是"计算完成耗时"。本模块提供 :func:`synchronize`
在计时区前后等待当前设备工作完成，供测试计时（``test._timed``）与调优
（``_tune_worker``）使用；**不会**被 ``contract()`` 自身调用（保持调用方异步语义）。

为什么必须有这一层
------------------
``cupy`` / ``torch(cuda)`` 上的收缩是**异步下发**：``contract()`` 返回时，GEMM 可能
还在 GPU 上排队，``time.perf_counter()`` 却已经停表。于是同一段代码会出现两种截然不同
的数字（2026-11-19 用户实测）：

* 脚本里自己计时：**~900 ms**（后面用到结果时隐式同步，含真实计算）；
* ``pyqcd.einsum.test`` 的 ``--tune`` 写进配置表：**0.32 ms**（只量到入队）。

``0.32 ms`` 那一行还被 tune 当成 ``best`` 写进了配置表——数字小得离谱，却没有任何
地方会因此报错，这正是"静默失真"最坏的一类。

口径
----
:func:`synchronize` 只做一件事：**等到当前设备上的工作全部完成**。CPU 上一律空操作
（没有设备队列可等，也不该为一个空操作引入依赖 import）。调用方式固定成

.. code-block:: python

    synchronize(*operands)     # 进入计时区前
    start = perf_counter()
    result = contract(...)
    synchronize(*operands)     # 离开计时区后
    seconds = perf_counter() - start

**只包在测量代码里**（``test._timed`` / ``_tune_worker``），不塞进 ``contract()``
本身：那会改变调用方的异步语义——用户拿到数组后可能还要接着下发别的 kernel，
替他们同步等于让库替调用方决定什么时候等。

核心 API 与约定
---------------
* :func:`tensor_backend` —— 按操作数类型所属顶层模块识别 ``cupy``/``torch``/
  ``numpy``，识别不出来返回 ``None``（不猜）。
* :func:`synchronize` —— 接受任意数量操作数，接受单层 list/tuple 展开；只对
  识别为 ``cupy``/``torch`` 的后端做同步，CPU(numpy) 与未知类型直接跳过。
* 同步判断**只看操作数类型，不看命令行 ``--device``**：``device="cpu"`` 的调用
  也可能收到 cupy 数组（后端由操作数决定）。
* 同步失败（后端未装/驱动异常/流不可用）一律 ``except Exception: pass``：同步
  只是计时辅助，不应改变计算结果或把诊断调用变成错误源。
* 若一次调用同时出现 cupy 与 torch 操作数，会依次尝试同步两种后端的当前流/当前设备。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum._sync import synchronize, tensor_backend
>>> import numpy as np
>>> tensor_backend(np.zeros(2))
'numpy'
>>> synchronize(np.zeros(2))        # CPU 数组：空操作
>>> tensor_backend([1, 2]) is None
True
"""
from __future__ import annotations

from typing import Any, Iterable

__all__ = ["synchronize", "tensor_backend"]


def tensor_backend(value: Any) -> str | None:
    """识别 ``value`` 所属的顶层数组模块名（``cupy``/``torch``/``numpy``）。

    参数
    ----
    value:
        任意对象；只检查其类型的 ``__module__`` 顶层包名（如
        ``cupy._core.core`` → ``"cupy"``）。

    返回
    ----
    str | None:
        顶层模块名属于 ``("cupy", "torch", "numpy")`` 时返回该名字；否则
        ``None``（表示"认不出就不猜"，不会因为名字相似而误判）。
    """
    module = type(value).__module__.split(".", 1)[0]
    if module in ("cupy", "torch", "numpy"):
        return module
    return None


def synchronize(*operands: Any) -> None:
    """等到这些操作数所在设备上的工作全部完成；CPU / 认不出的一律空操作。

    参数
    ----
    *operands:
        参与计时的操作数/数组；允许直接传入单层 ``list``/``tuple``（如
        ``synchronize(left, right)`` 与 ``synchronize([left, right])`` 均可，
        由 :func:`_flatten` 展开一层）。更深层嵌套不展开。

    返回
    ----
    None:
        无返回值；同步失败也静默返回（不抛异常）。

    行为细节
    --------
    * 先取全部操作数中识别出的后端集合；若不含 ``cupy``/``torch``（如纯
      numpy/标量/自定义类型）立即返回，不 import 任何后端；
    * 含 ``cupy`` 时尝试 ``cupy.cuda.get_current_stream().synchronize()``，
      只同步当前流（而不是全局设备同步）；
    * 含 ``torch`` 时若 ``torch.cuda.is_available()`` 则调用
      ``torch.cuda.synchronize()``（默认当前设备）；
    * 两种后端都存在时都尝试（各自独立 try/except）。

    只按**操作数自己的类型**判断，不看 ``--device``：``contract()`` 可以在
    ``device="cpu"`` 的调用里收到 cupy 数组（后端由操作数决定），拿命令行口径去
    同步会漏掉真正在跑的设备。认不出类型时**不做任何假设**——宁可不对齐，也不去
    import 一个可能昂贵的后端。
    """
    # 只挑出真正需要设备同步的后端；numpy/None 不参与，避免无谓 import。
    backends = {backend for backend in map(tensor_backend, _flatten(operands))
                if backend in ("cupy", "torch")}
    if not backends:
        return
    if "cupy" in backends:
        try:
            import cupy

            # 同步当前流：比 deviceSynchronize 范围更小，且正好覆盖 contract 下发所在流。
            cupy.cuda.get_current_stream().synchronize()
        except Exception:                       # noqa: BLE001 - 同步失败不该改结果
            pass
    if "torch" in backends:
        try:
            import torch

            # 无 CUDA 设备时 torch.cuda.synchronize 会报错，因此先探测再同步。
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:                       # noqa: BLE001 - 同上
            pass


def _flatten(operands: Iterable[Any]) -> Iterable[Any]:
    """把操作数序列展开一层（``[a, b]`` 与 ``a, b`` 两种调用形态统一）。

    参数
    ----
    operands:
        外层可迭代对象；元素若为 ``list`` 或 ``tuple`` 则展开其内容，否则原样
        产出。

    生成
    ----
    Any:
        展开后的操作数元素。只展开一层——更深嵌套（如 ``[[a]]``）内部的容器
        会被原样产出，由 :func:`tensor_backend` 视为未知类型跳过，不做递归
        猜测（避免误处理嵌套数据结构）。
    """
    for item in operands:
        if isinstance(item, (list, tuple)):
            yield from item
        else:
            yield item
