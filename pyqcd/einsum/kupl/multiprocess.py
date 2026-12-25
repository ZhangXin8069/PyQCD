"""KUPL 执行层的 Spawn 多进程分片回退（按一个保留输出轴切分）。

定位与职责
----------
当单个 KUPL 计划的某些轴足够大、单进程执行受限于内存带宽/单核时，本模块可
把输出沿**一个在所有步骤中都保留的轴**切成若干段，交给独立 spawn 进程并行
执行，再由父进程按分片顺序拼回。它是可选能力：失败/不安全时由调用方退回
串行本地路径。

The fallback shards one output axis that is retained by every execution step.
Workers read and write host shared memory, while the parent process validates
and assembles results in shard order.

核心公开 API
------------
* :data:`MP_MODE_OFF` / :data:`MP_MODE_AUTO` / :data:`MP_MODE_REQUIRE` ——
  模式常量；:class:`MpConfig` 与 :func:`normalize_mp_config` 把字符串/字典/
  配置对象归一化。
* :class:`MpSession` —— 绑定一份固定计划与进程池的可复用执行会话；
  ``session.execute(arrays, out=None)`` 跑一次分片执行。
* :func:`make_mp_executor` —— 按模式做安全校验并创建会话；不满足条件时按
  ``off/auto/require`` 语义返回 ``None`` 或抛错。
* :func:`mp_cache_key` —— 生成覆盖所有 MP 旋钮的缓存键分量。
* :class:`MpConfigError`（配置/计划不合法）与 :class:`MpUnavailable`
  （``require`` 模式下无法安全启用 MP）。
* ``MpConfig(mode="off", shard_axis=None, output="gather", workers=1,
  threads_per_worker=1)`` —— ``mode`` 可写 ``"off"/"auto"/"require"``，
  ``output`` 可写 ``"gather"/"local"``（别名见 ``_MODE_NAMES``/
  ``_OUTPUT_NAMES``）；``threads_per_worker`` 当前只接受 1。

模式与输出语义
--------------
* ``off``（别名 ``disabled``/``serial``）：禁用；``make_mp_executor`` 返回
  ``None``。
* ``auto``：仅在满足安全条件时启用；计划校验失败、后端不是 numpy、当前进程是
  daemon、非 POSIX 共享内存目录、或进程池创建抛 ``OSError``/``RuntimeError``
  时**静默返回 ``None``**（走串行路径）。
* ``require``（别名 ``required``）：必须启用；上述任一不满足直接抛
  :class:`MpUnavailable` 或 :class:`MpConfigError`。
* ``workers <= 1`` 时 ``MpConfig.enabled`` 为假：即使 mode=require 也直接返回
  ``None``（不做校验/不报错）。
* 输出模式 ``gather``（别名 ``global``）：所有 worker 把各自分片写入共享输出
  缓冲，父进程 ``_finish_gather`` 拷进形状为全局输出的单个数组（或调用方
  ``out``），返回该全局数组。
* 输出模式 ``local``：父进程把各 worker 的本地输出按分片顺序以数组
  ``tuple`` 返回（``out=None``）；若调用方给 ``out``，必须是与 worker 数
  相等的数组序列（不能是单个 ``np.ndarray``），父进程逐个 ``copyto`` 后返回
  该 ``out`` 对象。

分片安全规则（父进程规划期校验）
---------------------------------
1. 分片轴必须是输出轴（``shard_axis`` 为 ``None`` 时从 0 开始尝试所有输出轴，
   取第一个通过校验的轴）；
2. 分片符号必须至少出现在一个输入中（否则无法决定从哪切输入）；
3. 任何包含该符号的输入，其对应轴长必须等于计划全局长度（禁止广播收缩轴，
   否则各 worker 切片语义不一致）；
4. 在每个执行步骤中，该符号要么同时出现在至少一个输入且出现在输出，要么
   两侧都不出现（不能在步骤中被消去或凭空引入——否则无法保持"所有步骤
   都保留该轴"的不变量）。

数据流
------
``make_mp_executor`` 重建初始输入标签（:func:`_initial_labels`）→
:func:`_resolve_axis` 选安全输出轴 → 创建 ``spawn`` 上下文的
``ProcessPoolExecutor``（worker 初始化时把 BLAS 限制为 1 线程）→
:meth:`MpSession.execute`：

1. 校验输入 dtype/shape 与计划精确一致；
2. 把每个输入拷入一个按全局形状分配的 POSIX 共享内存段；每个 worker 拿到
   按分片偏移/stride 构造的本地视图（同一共享输入，不重复拷贝）；
3. 按该 worker 分片长度预编码一份"局部化"的 version-2 计划
   （:func:`_local_plan`）与本地输出共享段；
4. 向进程池提交 ``_worker_execute`` 任务（worker 侧缓存已编译程序，最多 16
   份），等待全部完成并收集错误；任一 worker 抛异常则汇总 raise
   :class:`MpConfigError`；
5. 读回共享输出分片，按 ``output`` 模式交给 ``_finish_gather`` 或
   ``_finish_local``；
6. ``finally`` 中关闭全部共享内存并 unlink（即使中途失败也确定性清理）。

约定与边界
----------
* **仅 numpy 宿主**：``backend_module is not np`` 时 auto 不启用、require 抛
  ``MpUnavailable``；
* **仅 POSIX**：依赖 ``multiprocessing.shared_memory`` 与 ``/dev/shm``（或
  ``shared_memory._SHM_DIR``）；``os.name != "posix"`` 或目录不存在时不启用；
* **daemon 进程不能创建子进程**：当前进程 ``daemon`` 时 auto 不启用、require
  抛 ``MpUnavailable``；
* 分片输入视图若在分片轴之外仍保留全局 strides，当分片轴不是第 0 轴时视图
  可能非 C 连续；worker 内 ``KuplProgram`` 会按需复制成连续数组再执行
  （结果仍正确，但多一次拷贝）；分片轴为第 0 轴时视图连续、无额外拷贝；
* 零长度的 worker 分片（``extent < workers`` 时的尾部分片或输出含 0 轴）
  不分配共享输出、对应 worker 任务直接返回 ``None``，父进程用空数组占位；
* 共享内存通过 POSIX 名称文件（``/dev/shm/<name>``）直接 ``mmap``；
  :func:`_attach_shared` 手工 ``os.open``+``mmap`` 并转成带 ``shape``/
  ``offset``/``strides`` 的 ``np.ndarray`` 视图（比 ``SharedMemory`` API
  更适合子切片视图）；
* ``threads_per_worker`` 当前只允许 1（否则构造 ``MpConfig`` 抛
  ``ValueError``）；worker 初始化会把多组 BLAS 环境变量置 "1" 并尝试调用
   已加载 OpenBLAS 的 set_num_threads 符号；
* worker 侧程序缓存 ``_WORKER_PROGRAMS`` 进程内全局、上限 16，FIFO 淘汰；
  每个任务结束后清空 ``program._local.state`` 避免跨任务持有旧输入指针；
  父进程 ``MpSession.close()`` 用 ``shutdown(wait=True, cancel_futures=True)``；
* **已知实现边界（注释不改行为）**：:func:`_resolve_axis` 在判定出现次数后
  给局部变量 ``semantic_mode`` 赋值为 ``MP_MODE_FREE`` / ``MP_MODE_BATCH``，
  但这两个名字在模块内未定义（``grep`` 仅此两处）。因此当前快照下走到该分支
  会抛 ``NameError``（且不在 ``make_mp_executor`` 捕获的 ``MpConfigError``/
  ``(OSError, RuntimeError)`` 列表中，会直接向调用方传播）。该变量的设计语义
  是区分"分片轴只出现在一个输入（free）"与"出现在多个输入（batch）"；
  使用 MP 功能前请先修复该定义（本注释任务不改代码）；
* ``MpSession`` 不是线程安全对象：同一会话并发 ``execute`` 会共享共享内存与
  进程池提交顺序；如需并发请为每次执行建独立会话或由调用方加锁；
* 当前 ``execute`` 的输入总是先复制进共享内存再由 worker 读取，因此调用方
  数组在调用返回前不会被 worker 修改；输出在 ``local`` 模式返回新拷贝。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum.kupl.multiprocess import MpConfig, normalize_mp_config
>>> cfg = normalize_mp_config({"mode": "auto", "workers": 2})
>>> cfg.enabled, cfg.cache_key
(True, (1, None, 0, 2, 1))
>>> normalize_mp_config(None).enabled
False
>>> normalize_mp_config("serial").mode
0
"""

from __future__ import annotations

import ctypes
import mmap
import multiprocessing
import operator
import os
import sys
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any

import numpy as np

from .._native_plan import dtype_from_id, encode_execution_plan

#: 禁用多进程（别名 off/disabled/serial）。
MP_MODE_OFF = 0
#: 可用时自动启用；校验/环境不允许则静默走串行。
MP_MODE_AUTO = 1
#: 必须启用；不满足条件抛 MpUnavailable/MpConfigError。
MP_MODE_REQUIRE = 2

#: 父进程汇总 worker 分片为全局输出数组。
MP_OUTPUT_GATHER = 0
#: 父进程按 worker 顺序返回各分片本地数组（或写入调用方给的逐 worker 缓冲）。
MP_OUTPUT_LOCAL = 1

#: 模式名归一表（大小写/首尾空白在用时处理）。
_MODE_NAMES = {
    "off": MP_MODE_OFF,
    "disabled": MP_MODE_OFF,
    "serial": MP_MODE_OFF,
    "auto": MP_MODE_AUTO,
    "require": MP_MODE_REQUIRE,
    "required": MP_MODE_REQUIRE,
}
#: 输出模式名归一表。
_OUTPUT_NAMES = {
    "gather": MP_OUTPUT_GATHER,
    "global": MP_OUTPUT_GATHER,
    "local": MP_OUTPUT_LOCAL,
}
#: worker 初始化时置 "1" 的线程环境变量（防止每个 worker 内又开多线程）。
_BLAS_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class MpConfigError(RuntimeError):
    """多进程配置或执行计划不合法（分片轴不安全、输入不符、worker 失败等）。"""


class MpUnavailable(RuntimeError):
    """要求启用多进程（``require``）但当前环境/后端无法安全启用。"""


@dataclass(frozen=True)
class MpConfig:
    """KUPL 单轴多进程分片的不可变配置。

    字段
    ----
    mode:
        ``"off"``（缺省）/``"auto"``/``"require"`` 或对应整型常量。
    shard_axis:
        要分片的输出轴下标（非负整数）或 ``None``（自动选择第一个安全轴）。
    output:
        ``"gather"``（缺省，汇总为全局数组）或 ``"local"``（返回各 worker
        分片数组）。
    workers:
        进程数（≥1；1 等价未启用）。
    threads_per_worker:
        每个 worker 的 BLAS 线程数；当前只支持 1。

    校验（``__post_init__``）
    -------------------------
    字符串模式/输出名去空白、小写后查表；无效值、负数轴、``workers < 1``、
    ``threads_per_worker != 1`` 均抛 ``ValueError``。校验通过后用
    ``object.__setattr__`` 把归一后的整型常量写回（frozen dataclass）。
    """

    mode: str | int = "off"
    shard_axis: int | None = None
    output: str | int = "gather"
    workers: int = 1
    threads_per_worker: int = 1

    def __post_init__(self) -> None:
        """归一字符串/整型字段并校验取值范围（非法值抛 ``ValueError``）。"""
        mode = self.mode
        if isinstance(mode, str):
            try:
                mode = _MODE_NAMES[mode.strip().lower()]
            except KeyError as exc:
                raise ValueError(f"unknown multiprocessing mode: {self.mode!r}") from exc
        else:
            mode = operator.index(mode)
        if mode not in (MP_MODE_OFF, MP_MODE_AUTO, MP_MODE_REQUIRE):
            raise ValueError(f"invalid multiprocessing mode id: {mode}")

        output = self.output
        if isinstance(output, str):
            try:
                output = _OUTPUT_NAMES[output.strip().lower()]
            except KeyError as exc:
                raise ValueError(f"unknown multiprocessing output mode: {self.output!r}") from exc
        else:
            output = operator.index(output)
        if output not in (MP_OUTPUT_GATHER, MP_OUTPUT_LOCAL):
            raise ValueError(f"invalid multiprocessing output mode id: {output}")

        axis = self.shard_axis
        if axis is not None:
            axis = operator.index(axis)
            if axis < 0:
                raise ValueError("shard_axis must be non-negative")

        workers = operator.index(self.workers)
        if workers < 1:
            raise ValueError("workers must be at least 1")
        threads = operator.index(self.threads_per_worker)
        if threads != 1:
            raise ValueError("threads_per_worker must be 1 in the current KUPL MP fallback")

        # frozen dataclass：校验通过后用 object.__setattr__ 写回归一值。
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "shard_axis", axis)
        object.__setattr__(self, "output", output)
        object.__setattr__(self, "workers", workers)
        object.__setattr__(self, "threads_per_worker", threads)

    @property
    def enabled(self) -> bool:
        """是否真正启用（模式非 ``off`` 且 ``workers > 1``）。"""
        return self.mode != MP_MODE_OFF and self.workers > 1

    @property
    def mode_code(self) -> int:
        """整型模式码（0/1/2）。"""
        return int(self.mode)

    @property
    def output_code(self) -> int:
        """整型输出模式码（0 gather / 1 local）。"""
        return int(self.output)

    @property
    def cache_key(self) -> tuple[int, int | None, int, int, int]:
        """缓存键分量：覆盖全部执行相关旋钮的 5 元组。"""
        return (
            int(self.mode),
            self.shard_axis,
            int(self.output),
            self.workers,
            self.threads_per_worker,
        )


def normalize_mp_config(value: Any = None) -> MpConfig:
    """把多种形态的配置参数归一为 :class:`MpConfig`。

    参数
    ----
    value:
        * ``MpConfig`` → 原样返回；
        * ``None`` → 缺省 ``MpConfig()``（off）；
        * ``str`` → ``MpConfig(mode=value)``（如 ``"auto"``）；
        * ``dict`` → ``MpConfig(**value)``；
        * 其它类型 → ``TypeError``。

    返回
    ----
    MpConfig:
        归一后的不可变配置（构造期会校验字段）。
    """
    if isinstance(value, MpConfig):
        return value
    if value is None:
        return MpConfig()
    if isinstance(value, str):
        return MpConfig(mode=value)
    if isinstance(value, dict):
        return MpConfig(**value)
    raise TypeError(f"mp_config must be MpConfig-compatible, got {type(value).__name__}")


def mp_cache_key(value: Any = None) -> tuple[int, int | None, int, int, int]:
    """返回 :class:`MpConfig` 的缓存键分量（覆盖所有 MP 执行旋钮）。

    用于 ``kupl.einsum`` 的程序缓存/计划视图键；不同 MP 配置不会错误复用
    同一个 ``KuplProgram``。
    """
    return normalize_mp_config(value).cache_key


def _initial_labels(info: Any) -> tuple[tuple[int, ...], ...]:
    """由解码后的执行计划反推每个初始输入操作数的标签向量。

    参数
    ----
    info:
        :class:`pyqcd.einsum._native_plan.ExecutionPlanInfo`。

    返回
    ----
    tuple[tuple[int, ...], ...]:
        与 ``info.input_shapes`` 等长、每项为初始输入的操作数标签（符号 id
        元组）。

    异常
    -------
    MpConfigError:
        步骤位置越界、同一存活位置前后标签不一致、或结束时存活数与初始输入
        标签无法完整恢复。

    算法
    ----
    ``ExecutionPlanInfo`` 不直接携带初始操作数项，只带各步的输入/输出标签与
    位置。本函数用 ``active=[(is_initial, None)] * num_inputs`` 模拟规划后的
    存活表：每步按 ``step.positions`` 与 ``step.inputs`` 对齐，把首次出现的
    初始位置标签记入 ``initial[position]``；随后从存活表降序删除被消耗位置并
    追加 ``(False, step.output)``。结束要求存活表恰有 1 项且所有初始标签已
    填充。非初始槽位（中间体）标签变化是允许的（只校验同一存活位置在再次
    被消耗前保持不变）。
    """
    active: list[tuple[bool, tuple[int, ...] | None]] = [
        (True, None) for _ in info.input_shapes
    ]
    initial: list[tuple[int, ...] | None] = [None] * len(info.input_shapes)
    for step in info.steps:
        for position, labels in zip(step.positions, step.inputs):
            if position < 0 or position >= len(active):
                raise MpConfigError("execution plan references an invalid live operand")
            is_initial, known = active[position]
            if known is not None and known != labels:
                raise MpConfigError("execution plan has inconsistent live labels")
            if is_initial and initial[position] is None:
                initial[position] = labels
            active[position] = (is_initial, labels)
        for position in sorted(step.positions, reverse=True):
            active.pop(position)
        active.append((False, step.output))
    if len(active) != 1 or any(labels is None for labels in initial):
        raise MpConfigError("execution plan does not expose every initial input label")
    return tuple(labels for labels in initial if labels is not None)


def _validate_plan(info: Any, labels: Sequence[tuple[int, ...]], axis: int) -> int:
    """校验把输出轴 ``axis`` 作为分片轴是否安全；返回分片符号 id。

    参数
    ----
    info:
        解码后的执行计划。
    labels:
        :func:`_initial_labels` 得到的各初始输入标签向量。
    axis:
        候选输出轴下标（必须 < 输出轴数，由调用方检查）。

    返回
    ----
    int:
        分片符号 id（``info.output_labels[axis]``）。

    异常
    -------
    MpConfigError:
        * 分片符号在所有输入中都未出现；
        * 某包含该符号的输入轴长不等于计划全局长度（广播轴不可分片）；
        * 某执行步骤中该符号被消去或凭空引入（即出现标记与输出标记不一致）。

    说明
    ----
    "所有步骤都保留"的实现判据是：对每个步骤，
    ``any(symbol in term for term in step.inputs) == (symbol in step.output)``。
    该函数不检查输入个数/输出 dtype 等（其它层负责）。
    """
    symbol = info.output_labels[axis]
    occurrences = sum(symbol in term for term in labels)
    if occurrences == 0:
        raise MpConfigError("shard symbol is absent from all inputs")

    extent = info.sizes[symbol]
    # 任何带该符号的输入，其对应轴必须与输出全局长度一致（禁止广播分片轴）。
    for input_index, term in enumerate(labels):
        if symbol not in term:
            continue
        input_axis = term.index(symbol)
        if info.input_shapes[input_index][input_axis] != extent:
            raise MpConfigError("broadcasting is not supported on the shard axis")

    # 每一步都必须保留该符号：出现在任一输入 <=> 出现在输出。
    for step_number, step in enumerate(info.steps):
        appears_in = [symbol in term for term in step.inputs]
        appears_out = symbol in step.output
        if any(appears_in) != appears_out:
            raise MpConfigError(
                f"shard symbol is eliminated or introduced at execution step {step_number}"
            )
    return symbol


def _partition(extent: int, workers: int, worker: int) -> tuple[int, int]:
    """把长度 ``extent`` 尽量均匀分给 ``workers`` 个分片，返回 ``(start, count)``。

    前 ``extent % workers`` 个 worker 各多分 1 个元素；``start`` 是累计前缀
    起点。参数保证 ``workers >= 1``、``worker < workers``；``extent`` 可小于
    ``workers``（此时尾部分片 ``count=0`` 且 ``start`` 等于 ``extent``）。
    """
    base, remainder = divmod(extent, workers)
    count = base + (1 if worker < remainder else 0)
    start = worker * base + min(worker, remainder)
    return start, count


@dataclass(frozen=True)
class _Partition:
    """一个 worker 承担的分片：编号、起始下标、元素个数。"""
    worker: int
    start: int
    count: int


@dataclass(frozen=True)
class _PlanOperand:
    """仅用于重编码局部计划的操作数占位（只暴露 ``shape``/``dtype``）。"""
    shape: tuple[int, ...]
    dtype: np.dtype


def _local_plan(
    info: Any,
    labels: Sequence[tuple[int, ...]],
    shard_symbol: int,
    count: int,
) -> bytes:
    """把原计划的分片轴长度改为本地片段长度 ``count`` 并重新编码。

    参数
    ----
    info:
        原始解码计划。
    labels:
        初始输入标签元组（用于定位每个输入里分片轴的位置）。
    shard_symbol:
        要局部化的符号 id。
    count:
        本 worker 的分片长度（可为 0）。

    返回
    ----
    bytes:
        新的 version-2 执行计划字节串，仅分片轴长度由全局值改为 ``count``；
        步骤位置、运算与轴序完全保持。

    实现细节
    --------
    * 用 ``chr(0x100 + index)`` 为每个符号 id 造一个单字符 Unicode 标签（避免
      与计划内整数标签冲突；re-encode 时由 ``_dense_symbols``→encoder 再次
      映射回整数 id）；若出现多字符（极端符号数）抛 ``MpConfigError``；
    * 每个输入形状：若含分片符号，把该位置轴长改为 ``count``；
    * 每个步骤重建等价方程字符串（输入项/输出项的字符标签），
      ``idx_removed`` 由"本步输入用到但不在输出的符号"计算；
      ``remaining`` 传 ``None``、``do_blas`` 传 ``False``（编码器会自行
      推导/校验，且这里不再依赖原 blas 标记）；
    * 用 :class:`_PlanOperand` 占位代替真实数组，交给
      :func:`encode_execution_plan`。
    """
    symbols = tuple(chr(0x100 + index) for index in range(len(info.sizes)))
    if any(len(symbol) != 1 for symbol in symbols):
        raise MpConfigError("execution plan has too many symbols for MP plan rewriting")

    local_shapes: list[tuple[int, ...]] = []
    for shape, term in zip(info.input_shapes, labels):
        local_shape = list(shape)
        if shard_symbol in term:
            local_shape[term.index(shard_symbol)] = count
        local_shapes.append(tuple(local_shape))
    contraction_list = []
    for step in info.steps:
        used: set[int] = set()
        for term in step.inputs:
            used.update(term)
        # 本步被求和掉的符号 = 本步输入用到但输出没有的标签。
        removed = frozenset(symbols[label] for label in used.difference(step.output))
        equation = (
            ",".join("".join(symbols[label] for label in term) for term in step.inputs)
            + "->"
            + "".join(symbols[label] for label in step.output)
        )
        contraction_list.append((step.positions, removed, equation, None, False))

    # The encoder only reads shape and dtype; the original dtype is required for
    # the rewritten plan header even though no parent-side allocation is made.
    # 复用原 dtype id：一个计划只允许单一 dtype。
    dtype = dtype_from_id(info.dtype_id)
    operands = tuple(_PlanOperand(shape, dtype) for shape in local_shapes)
    return encode_execution_plan(contraction_list, operands)


def _resolve_axis(
    config: MpConfig, info: Any, labels: Sequence[tuple[int, ...]]
) -> tuple[int, int, int]:
    """在候选输出轴里选出第一个能安全分片的轴。

    参数
    ----
    config:
        MP 配置；``shard_axis`` 非 ``None`` 时只尝试该轴，否则按输出轴顺序
        依次尝试 ``range(len(info.output_labels))``。
    info:
        解码后的原始计划。
    labels:
        :func:`_initial_labels` 结果。

    返回
    ----
    tuple[int, int, int]:
        ``(axis, symbol, semantic_mode)``：选中的输出轴下标、分片符号 id 与
        语义模式（按分片符号在初始输入中出现的次数区分：只出现 1 次对应
        "free"、≥2 次对应 "batch"）。

    异常
    -------
    MpConfigError:
        所有候选轴都失败：轴越界、符号未在任何输入出现、:func:`_validate_plan`
        校验失败；消息附最后一个失败原因（无原因时说明轴不属于输出）。
    NameError:
        **当前实现现状**：命中合法轴时会引用未在本模块定义的
        ``MP_MODE_FREE`` / ``MP_MODE_BATCH``，故走到该行会抛 ``NameError``；
        见模块文档"已知实现边界"。
    """
    axes = (
        (config.shard_axis,)
        if config.shard_axis is not None
        else tuple(range(len(info.output_labels)))
    )
    failures = []
    for axis in axes:
        if axis >= len(info.output_labels):
            failures.append("shard_axis does not identify an output axis")
            continue
        symbol = info.output_labels[axis]
        occurrences = sum(symbol in term for term in labels)
        if occurrences == 1:
            # 分片轴只出现在一个输入：free 语义（独立维度）。
            semantic_mode = MP_MODE_FREE
        elif occurrences >= 2:
            # 分片轴出现在多个输入：batch 语义（共享批轴）。
            semantic_mode = MP_MODE_BATCH
        else:
            failures.append("shard symbol is absent from all inputs")
            continue
        try:
            _validate_plan(info, labels, axis)
        except MpConfigError as exc:
            failures.append(str(exc))
            continue
        return axis, symbol, semantic_mode

    detail = failures[-1] if failures else "shard_axis does not identify an output axis"
    raise MpConfigError(f"no safe retained output axis for MP sharding: {detail}")


class _SharedBuffer:
    """父进程侧持有的一个 POSIX 共享内存段与 numpy 视图。

    参数
    ----
    shape:
        逻辑形状（按 ``np.int64`` 求积；``()`` 计 1 个元素）。
    dtype:
        numpy dtype。

    行为
    ----
    ``SharedMemory(create=True, size=max(nbytes, 1))`` 创建命名段；
    ``value`` 是映射其上的 ndarray 视图（可 ``np.copyto(shared.value, arr)``）。
    ``close()`` 先释放视图（``value=None``）再关闭并 ``unlink`` 段（若已被
    unlink 忽略 ``FileNotFoundError``），避免 Python 仍持有 buffer 导致
    ``BufferError``。父进程在 ``MpSession.execute`` 的 ``finally`` 中调用。
    """

    def __init__(self, shape: tuple[int, ...], dtype: np.dtype) -> None:
        """创建共享内存段并在其上构造指定形状的 ndarray 视图。"""
        elements = int(np.prod(shape, dtype=np.int64)) if shape else 1
        nbytes = elements * dtype.itemsize
        self.memory = shared_memory.SharedMemory(create=True, size=max(nbytes, 1))
        self.value = np.frombuffer(self.memory.buf, dtype=dtype, count=elements).reshape(shape)

    @property
    def name(self) -> str:
        """共享内存段名称（传给 worker 用于 attach）。"""
        return self.memory.name

    def close(self) -> None:
        """释放 numpy 视图、关闭并 unlink 共享内存段（幂等/容忍已 unlink）。"""
        value = getattr(self, "value", None)
        if value is not None:
            del value
            self.value = None
        memory = getattr(self, "memory", None)
        if memory is None:
            return
        self.memory = None
        memory.close()
        try:
            memory.unlink()
        except FileNotFoundError:
            pass


def _new_shared(shape: tuple[int, ...], dtype: np.dtype) -> _SharedBuffer:
    """构造一个 :class:`_SharedBuffer`（工厂函数，便于测试替换）。"""
    return _SharedBuffer(shape, dtype)


class _SharedAttachment:
    """worker 侧对共享内存 mmap 的持有者；``close()`` 释放映射。"""

    def __init__(self, mapping: mmap.mmap) -> None:
        """保存 mmap 句柄，供 ``close`` 释放。"""
        self.mapping = mapping

    def close(self) -> None:
        """关闭 mmap（幂等；清空引用防重复关闭）。"""
        mapping = self.mapping
        if mapping is not None:
            self.mapping = None
            mapping.close()


def _attach_shared(
    name: str,
    shape: tuple[int, ...],
    dtype: str,
    offset: int = 0,
    strides: tuple[int, ...] | None = None,
) -> tuple[_SharedAttachment, np.ndarray]:
    """worker 侧把命名共享内存直接映射成指定 shape/offset/strides 的 ndarray。

    参数
    ----
    name:
        ``SharedMemory.name``（POSIX 名称，可能带前导 ``/``）。
    shape:
        要暴露的逻辑形状（分片后的局部形状）。
    dtype:
        dtype 字符串（如 ``"<c16"`` / ``complex128`` 的 ``str``）。
    offset:
        从共享内存段起始的**字节**偏移（分片起点）。
    strides:
        显式字节步长元组；``None`` 表示 C 连续默认步长。

    返回
    ----
    tuple[_SharedAttachment, np.ndarray]:
        映射句柄（需 ``close``）与 numpy 视图。

    实现
    ----
    取 ``shared_memory._SHM_DIR``（缺省 ``"/dev/shm"``），拼路径
    ``dir/name.lstrip("/")``；``os.open(path, os.O_RDWR)`` + ``mmap.mmap(fd, 0)``
    （随即关闭 fd，映射仍有效）；用
    ``np.ndarray(shape, dtype, buffer=mapping, offset=offset, strides=strides)``
    构造视图。绕开 ``SharedMemory`` 资源追踪器是为了能直接对子区域建视图。
    """
    shm_dir = getattr(shared_memory, "_SHM_DIR", "/dev/shm")
    path = os.path.join(shm_dir, name.lstrip("/"))
    file_descriptor = os.open(path, os.O_RDWR)
    try:
        mapping = mmap.mmap(file_descriptor, 0)
    finally:
        os.close(file_descriptor)
    value_dtype = np.dtype(dtype)
    view = np.ndarray(
        shape=shape,
        dtype=value_dtype,
        buffer=mapping,
        offset=offset,
        strides=strides,
    )
    return _SharedAttachment(mapping), view


def _limit_worker_blas() -> None:
    """把 worker 的 BLAS/OpenMP 线程限制为 1（避免子进程再开多线程）。"""
    for name in _BLAS_ENV:
        os.environ[name] = "1"

    # 尝试把 numpy 自带 OpenBLAS 的线程数也压到 1（环境变量可能对已加载库无效）。
    numpy_libs = os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs")
    try:
        candidates = sorted(
            os.path.join(numpy_libs, name)
            for name in os.listdir(numpy_libs)
            if name.startswith("libscipy_openblas64_") and name.endswith(".so")
        )
    except OSError:
        candidates = []
    for path in candidates:
        try:
            library = ctypes.CDLL(path)
        except OSError:
            continue
        for symbol in ("openblas_set_num_threads64_", "openblas_set_num_threads"):
            function = getattr(library, symbol, None)
            if function is None:
                continue
            try:
                function(1)
            except Exception:
                pass


def _worker_initialize(threads_per_worker: int) -> None:
    """进程池 worker 初始化钩子：校验线程数并限制 BLAS 为单线程。

    异常
    -------
    RuntimeError:
        ``threads_per_worker != 1``（与 :class:`MpConfig` 的约束一致的双保险）。
    """
    if threads_per_worker != 1:
        raise RuntimeError("KUPL MP workers currently require one BLAS thread")
    _limit_worker_blas()


#: worker 进程内程序缓存：plan bytes -> KuplProgram（上限 16，FIFO 淘汰）。
_WORKER_PROGRAMS: dict[bytes, Any] = {}
_WORKER_PROGRAM_LIMIT = 16


@dataclass(frozen=True)
class _WorkerInput:
    """worker 需要 attach 的一个输入共享段描述。"""
    name: str
    shape: tuple[int, ...]
    dtype: str
    offset: int = 0
    strides: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _WorkerTask:
    """提交给进程池的一份分片任务描述（不含真实数组，仅共享内存名称）。"""
    plan_data: bytes
    inputs: tuple[_WorkerInput, ...]
    output_name: str | None
    output_shape: tuple[int, ...]
    output_dtype: str


def _worker_execute(task: _WorkerTask) -> str | None:
    """worker 内执行一个分片任务；成功返回 ``None``，失败返回格式化 traceback。

    参数
    ----
    task:
        :class:`_WorkerTask`。

    返回
    ----
    str | None:
        ``None`` 表示成功；否则为 ``traceback.format_exc()`` 文本（父进程聚合
        后抛 :class:`MpConfigError`）。输出形状含 0 元素时直接成功返回
        ``None``（不 attach 输出）。

    流程
    ----
    1. 零长度输出 → 直接返回；
    2. attach 输出共享段（形状为分片后的本地输出）与全部输入共享段；
    3. 取/编译本地计划对应的 :class:`~pyqcd.einsum.kupl.einsum.KuplProgram`
       （缓存上限 16，FIFO；编译时强制 ``mp_config=MpConfig("off")`` 防递归）；
    4. ``program(inputs, out=output)`` 写入输出共享段；
    5. ``finally`` 清空程序线程局部指针缓存并关闭全部 mmap。

    备注
    ----
    worker 内 ``KuplProgram`` 会对非连续输入视图（如分片轴不在第 0 轴时的
    输入切片）按需复制为连续数组后再执行，不影响正确性。
    """
    attached: list[_SharedAttachment] = []
    inputs: tuple[np.ndarray, ...] = ()
    output: np.ndarray | None = None
    input_values: list[np.ndarray] = []
    program = None
    try:
        if any(extent == 0 for extent in task.output_shape):
            return None
        if task.output_name is None:
            return "worker received no shared output buffer"
        output_memory, output = _attach_shared(
            task.output_name, task.output_shape, task.output_dtype
        )
        attached.append(output_memory)
        for item in task.inputs:
            memory, view = _attach_shared(
                item.name, item.shape, item.dtype, item.offset, item.strides
            )
            attached.append(memory)
            input_values.append(view)
        inputs = tuple(input_values)

        from .einsum import compile_program

        program = _WORKER_PROGRAMS.get(task.plan_data)
        if program is None:
            # worker 内编译本地计划；强制 mp off 避免再次启用多进程。
            program = compile_program(task.plan_data, mp_config=MpConfig("off"))
            if len(_WORKER_PROGRAMS) >= _WORKER_PROGRAM_LIMIT:
                _WORKER_PROGRAMS.pop(next(iter(_WORKER_PROGRAMS)))
            _WORKER_PROGRAMS[task.plan_data] = program
        program(inputs, out=output)
        return None
    except Exception:
        return traceback.format_exc()
    finally:
        # 清掉线程局部指针缓存（避免跨任务保留对已关闭共享映射的引用）。
        if program is not None:
            program._local.state = None
        del inputs
        del output
        del input_values
        try:
            del view
        except UnboundLocalError:
            pass
        for attachment in attached:
            attachment.close()


class MpSession:
    """绑定一份固定执行计划的可复用 spawn 进程池会话。

    构造参数
    --------
    config:
        已归一化的 :class:`MpConfig`（要求 ``enabled`` 已为真）。
    info:
        原始版本-2 计划解码结果。
    dtype:
        计划 dtype（numpy dtype 或可转换对象）。
    labels:
        :func:`_initial_labels` 结果（各初始输入标签）。
    shard_axis / shard_symbol:
        选定的输出分片轴与分片符号 id。
    semantic_mode:
        :func:`_resolve_axis` 给出的语义模式值（free/batch，见模块边界说明）。
    context:
        ``multiprocessing`` 上下文（通常为 :func:`make_mp_executor` 取得的
        ``"spawn"`` 上下文）。

    实例结构
    --------
    * ``partitions``：每个 worker 的 :class:`_Partition`（前缀 `_partition`）；
    * ``_executor``：``ProcessPoolExecutor``（worker initializer 限线程）；
    * ``_local_plans``：按不同分片长度预编码的局部计划字节串（同长度分片复用）；
    * ``initial_labels``、``shard_axis``、``shard_symbol``、``semantic_mode``、
      ``dtype``、``info``、``config``。

    备注
    ----
    构造失败由 :func:`make_mp_executor` 按模式决定吞掉（auto）或抛出
    （require）；``close()``/``__del__`` 负责关闭进程池。
    """

    def __init__(
        self,
        config: MpConfig,
        info: Any,
        dtype: np.dtype,
        labels: Sequence[tuple[int, ...]],
        shard_axis: int,
        shard_symbol: int,
        semantic_mode: int,
        context: Any,
    ) -> None:
        """切分输出轴、创建 spawn 进程池并预编码各分片长度的局部计划。"""
        self.config = config
        self.info = info
        self.dtype = np.dtype(dtype)
        self.initial_labels = tuple(tuple(term) for term in labels)
        self.shard_axis = shard_axis
        self.shard_symbol = shard_symbol
        self.semantic_mode = semantic_mode
        extent = info.sizes[shard_symbol]
        # 预先切分该轴：前 remainder 个 worker 多拿 1 个元素。
        self.partitions = tuple(
            _Partition(worker, *_partition(extent, config.workers, worker))
            for worker in range(config.workers)
        )
        self._executor = ProcessPoolExecutor(
            max_workers=config.workers,
            mp_context=context,
            initializer=_worker_initialize,
            initargs=(config.threads_per_worker,),
        )
        # 分片长度可能只有两种（base 或 base+1）；最多/最少各编码一份局部计划。
        counts = {partition.count for partition in self.partitions}
        self._local_plans = {
            count: _local_plan(info, self.initial_labels, shard_symbol, count)
            for count in counts
        }

    @property
    def workers(self) -> int:
        """进程池 worker 数量。"""
        return self.config.workers

    @property
    def output_mode(self) -> int:
        """输出模式码（0 gather / 1 local）。"""
        return int(self.config.output)

    def local_shape(self, count: int) -> tuple[int, ...]:
        """把全局输出形状的分片轴长度替换为 ``count`` 后的本地输出形状。"""
        shape = list(self.info.sizes[label] for label in self.info.output_labels)
        shape[self.shard_axis] = count
        return tuple(shape)

    def _local_input_shapes(self, count: int) -> tuple[tuple[int, ...], ...]:
        """各输入在该分片长度下的局部形状（不含分片符号的输入形状不变）。"""
        result = []
        for shape, labels in zip(self.info.input_shapes, self.initial_labels):
            local_shape = list(shape)
            if self.shard_symbol in labels:
                local_shape[labels.index(self.shard_symbol)] = count
            result.append(tuple(local_shape))
        return tuple(result)

    def _input_layouts(
        self, partition: _Partition
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """计算每个输入共享段给本 worker 的 (字节偏移, 步长元组)。

        步长按共享段全局 C 连续形状计算（行主序）；不含分片符号的输入偏移
        为 0、使用完整全局形状读取；含分片符号的输入偏移为
        ``partition.start * strides[shard_axis]`` 字节，视图形状由
        :meth:`_local_input_shapes` 给出。分片轴非第 0 轴时该视图在内存上
        不连续（stride 仍按全局行宽），worker 侧会按需复制。
        """
        layouts = []
        for shape, labels in zip(self.info.input_shapes, self.initial_labels):
            strides = [self.dtype.itemsize] * len(shape)
            # C 连续步长：从最后一维向前累乘（最后一维步长为一个元素）。
            for axis in range(len(shape) - 2, -1, -1):
                strides[axis] = strides[axis + 1] * shape[axis + 1]
            if self.shard_symbol not in labels:
                layouts.append((0, tuple(strides)))
                continue
            axis = labels.index(self.shard_symbol)
            layouts.append((partition.start * strides[axis], tuple(strides)))
        return tuple(layouts)

    def _finish_gather(self, locals_: Sequence[np.ndarray], out: Any) -> Any:
        """把各 worker 的本地输出按分片起止拷入全局输出数组并返回。

        参数
        ----
        locals_:
            按 ``self.partitions`` 顺序排列的每 worker 输出分片 ndarray。
        out:
            可选调用方全局输出缓冲区；``None`` 时新分配。其结果视图必须
            dtype 等于计划 dtype、shape 等于全局输出形状，否则抛
            :class:`MpConfigError`。

        返回
        ----
        Any:
            全局输出数组（``out is None`` 时为新建数组，否则返回 ``out``
            原对象；拷贝写入 ``np.asarray(out)`` 视图）。
        """
        global_shape = tuple(self.info.sizes[label] for label in self.info.output_labels)
        target = np.empty(global_shape, dtype=self.dtype) if out is None else out
        target_view = np.asarray(target)
        if target_view.dtype != self.dtype:
            raise MpConfigError(
                f"output dtype {target_view.dtype} does not match plan dtype {self.dtype}"
            )
        if tuple(target_view.shape) != global_shape:
            raise MpConfigError(
                f"output shape {target_view.shape} does not match MP shape {global_shape}"
            )
        for partition, local in zip(self.partitions, locals_):
            # 除分片轴外全选，分片轴按 [start, start+count) 切片写入。
            slices = [slice(None)] * len(global_shape)
            slices[self.shard_axis] = slice(
                partition.start, partition.start + partition.count
            )
            np.copyto(target_view[tuple(slices)], local)
        return target

    def _finish_local(self, locals_: Sequence[np.ndarray], out: Any) -> Any:
        """处理 ``output="local"`` 的收尾：返回逐 worker 分片或写入调用方数组序列。

        参数
        ----
        locals_:
            每 worker 的本地输出数组列表。
        out:
            ``None`` → 返回 ``tuple(locals_)``；
            单个 ``np.ndarray`` → 抛 :class:`MpConfigError`（必须传数组序列）；
            可迭代对象 → 必须恰有 ``workers`` 个数组，每个 dtype 与 shape
            等于对应 ``locals_`` 分片；逐个 ``np.copyto`` 后返回 ``out`` 原对象。

        异常
        -------
        MpConfigError:
            ``out`` 形状/类型/数量不匹配或单个数组被当作序列传入。
        """
        if out is None:
            return tuple(locals_)
        if isinstance(out, np.ndarray):
            raise MpConfigError("local MP output requires one output array per worker")
        try:
            targets = tuple(out)
        except TypeError as exc:
            raise MpConfigError("local MP output requires one output array per worker") from exc
        if len(targets) != self.workers:
            raise MpConfigError(
                f"local MP output requires {self.workers} arrays, got {len(targets)}"
            )
        views = []
        for worker, (target, local) in enumerate(zip(targets, locals_)):
            view = np.asarray(target)
            if view.dtype != self.dtype or tuple(view.shape) != local.shape:
                raise MpConfigError(
                    f"local output {worker} must have dtype {self.dtype} and shape {local.shape}"
                )
            views.append(view)
        for view, local in zip(views, locals_):
            np.copyto(view, local)
        return out

    def execute(self, arrays: Sequence[Any], out: Any = None) -> Any:
        """按分片把 ``arrays`` 交给进程池执行并汇总结果。

        参数
        ----
        arrays:
            与计划输入等长、dtype 与 shape 精确匹配的输入数组（将被复制到共享
            内存，调用方数组不被修改）。
        out:
            可选输出缓冲区，语义取决于 ``config.output``：

            * ``gather``：单个全局输出数组（dtype/shape 须匹配）；
            * ``local``：与 worker 数相等的数组序列（或 ``None`` 得到分片元组）。

        返回
        ----
        Any:
            ``gather`` 模式返回全局输出数组；``local`` 模式返回分片元组或
            传入的 ``out`` 序列。

        异常
        ------
        MpUnavailable:
            会话已关闭（``self._executor is None``）。
        MpConfigError:
            输入个数/dtype/shape 不符；任一 worker 任务异常；输出缓冲区
            dtype/shape/数量不符。

        资源管理
        --------
        所有共享段（输入/输出）在 ``finally`` 中关闭并 unlink；任务列表在
        结束后释放。``ProcessPoolExecutor`` 在 raise 前已等完所有 future
        （逐个 ``future.result()``），因此清理共享内存时无 worker 仍访问它们。
        """
        if self._executor is None:
            raise MpUnavailable("KUPL MP session is closed")
        validated: list[np.ndarray] = []
        if len(arrays) != len(self.info.input_shapes):
            raise MpConfigError(
                f"plan expects {len(self.info.input_shapes)} arrays, got {len(arrays)}"
            )
        for index, (array, shape) in enumerate(zip(arrays, self.info.input_shapes)):
            value = np.asarray(array)
            if value.dtype != self.dtype:
                raise MpConfigError(
                    f"input {index} dtype {value.dtype} does not match plan dtype {self.dtype}"
                )
            if tuple(value.shape) != tuple(shape):
                raise MpConfigError(
                    f"input {index} shape {value.shape} does not match plan shape {shape}"
                )
            validated.append(value)

        shared_inputs: list[_SharedBuffer] = []
        shared_outputs: list[_SharedBuffer | None] = []
        tasks: list[_WorkerTask] = []
        try:
            # 每个输入一份全局共享内存，拷入一次，所有 worker 共享读取。
            for value in validated:
                shared = _new_shared(tuple(value.shape), self.dtype)
                np.copyto(shared.value, value)
                shared_inputs.append(shared)

            # 为每个 worker 构造共享输入视图布局、局部输出段与任务描述。
            for partition in self.partitions:
                local_shapes = self._local_input_shapes(partition.count)
                layouts = self._input_layouts(partition)
                worker_inputs = tuple(
                    _WorkerInput(
                        shared.name, shape, self.dtype.str, offset, strides
                    )
                    for shared, shape, (offset, strides) in zip(
                        shared_inputs, local_shapes, layouts
                    )
                )
                output_shape = self.local_shape(partition.count)
                if any(extent == 0 for extent in output_shape):
                    # 空分片：不分配共享输出，worker 会直接返回。
                    shared_outputs.append(None)
                    output_name = None
                else:
                    output_shared = _new_shared(output_shape, self.dtype)
                    shared_outputs.append(output_shared)
                    output_name = output_shared.name
                tasks.append(
                    _WorkerTask(
                        self._local_plans[partition.count],
                        worker_inputs,
                        output_name,
                        output_shape,
                        self.dtype.str,
                    )
                )

            futures = [self._executor.submit(_worker_execute, task) for task in tasks]
            errors = []
            for partition, future in zip(self.partitions, futures):
                error = future.result()
                if error is not None:
                    errors.append(f"worker {partition.worker}:\n{error}")
            if errors:
                raise MpConfigError("KUPL MP worker failed:\n" + "\n".join(errors))

            # 读回每个分片的本地输出（零长度分片用空数组占位）。
            locals_: list[np.ndarray] = []
            for partition, shared in zip(self.partitions, shared_outputs):
                output_shape = self.local_shape(partition.count)
                if shared is None:
                    locals_.append(np.empty(output_shape, dtype=self.dtype))
                else:
                    locals_.append(
                        np.array(shared.value, dtype=self.dtype, copy=True, order="C")
                    )

            if self.output_mode == MP_OUTPUT_LOCAL:
                return self._finish_local(locals_, out)
            return self._finish_gather(locals_, out)
        finally:
            # ProcessPool tasks have completed before this point; releasing the
            # named mappings here makes cleanup deterministic on every failure path.
            del tasks
            for shared in shared_outputs:
                if shared is not None:
                    shared.close()
            for shared in shared_inputs:
                shared.close()

    def close(self) -> None:
        """关闭进程池（等待全部 worker 退出并取消未开始任务）；幂等。"""
        executor = getattr(self, "_executor", None)
        if executor is not None:
            self._executor = None
            executor.shutdown(wait=True, cancel_futures=True)

    def __del__(self) -> None:
        """析构时尽力关闭进程池（吞掉解释器退出期异常）。"""
        try:
            self.close()
        except Exception:
            pass


def make_mp_executor(
    info: Any,
    dtype: Any,
    config: Any,
    backend_module: Any = np,
) -> MpSession | None:
    """按配置与环境创建一个安全校验通过的 :class:`MpSession`，否则返回 ``None``。

    参数
    ----
    info:
        解码后的原始执行计划。
    dtype:
        计划 dtype。
    config:
        任意可被 :func:`normalize_mp_config` 接受的 MP 配置。
    backend_module:
        宿主后端模块（只有 ``numpy`` 支持多进程回退）。

    返回
    ----
    MpSession | None:
        启用且校验/创建成功时返回会话；未启用（off 或 workers<=1）返回
        ``None``；auto 模式下遇到不可用/校验失败也返回 ``None``（交给串行
        本地路径）。

    异常
    -------
    MpUnavailable:
        ``require`` 模式下：后端非 numpy、当前进程为 daemon、非 POSIX/无共享
        内存目录、或创建进程池抛 ``OSError``/``RuntimeError``。
    MpConfigError:
        ``require`` 模式下计划校验失败（或 :class:`MpSession` 构造自身抛出的
        配置错误）。

    判定顺序
    --------
    1. 归一配置；``not normalized.enabled`` → ``None``；
    2. 宿主后端必须 ``is numpy``（require 抛 MpUnavailable，auto 返回 None）；
    3. 当前进程不能是 daemon（同上）；
    4. 必须 POSIX 且共享内存目录存在（同上）；
    5. 重建初始标签并选安全分片轴；:class:`MpConfigError` 时 auto 返回
       ``None``、require 包装后重抛；
    6. 用 ``"spawn"`` 上下文构造 ``MpSession``；``MpConfigError`` 原样重抛，
       ``(OSError, RuntimeError)`` 时 require 抛 MpUnavailable，auto 返回 None。

    备注
    ----
    :func:`_resolve_axis` 当前的 ``NameError`` 不在上述捕获列表中，会直接
    向上传播（见模块文档"已知实现边界"）。
    """
    normalized = normalize_mp_config(config)
    if not normalized.enabled:
        return None
    if backend_module is not np:
        if normalized.mode == MP_MODE_REQUIRE:
            raise MpUnavailable("KUPL MP currently supports only the NumPy host backend")
        return None
    if multiprocessing.current_process().daemon:
        if normalized.mode == MP_MODE_REQUIRE:
            raise MpUnavailable("daemonic processes cannot create KUPL MP workers")
        return None
    shm_dir = getattr(shared_memory, "_SHM_DIR", "/dev/shm")
    if os.name != "posix" or not shm_dir or not os.path.isdir(shm_dir):
        if normalized.mode == MP_MODE_REQUIRE:
            raise MpUnavailable("KUPL MP requires a POSIX shared-memory directory")
        return None

    try:
        labels = _initial_labels(info)
        shard_axis, shard_symbol, semantic_mode = _resolve_axis(normalized, info, labels)
    except MpConfigError as exc:
        if normalized.mode == MP_MODE_AUTO:
            return None
        raise MpConfigError(f"MP execution plan validation failed: {exc}") from exc
    context = multiprocessing.get_context("spawn")
    try:
        return MpSession(
            normalized,
            info,
            np.dtype(dtype),
            labels,
            shard_axis,
            shard_symbol,
            semantic_mode,
            context,
        )
    except MpConfigError:
        raise
    except (OSError, RuntimeError) as exc:
        if normalized.mode == MP_MODE_REQUIRE:
            raise MpUnavailable(f"KUPL MP worker setup failed: {exc}") from exc
        return None


__all__ = [
    "MP_MODE_AUTO",
    "MP_MODE_OFF",
    "MP_MODE_REQUIRE",
    "MP_OUTPUT_GATHER",
    "MP_OUTPUT_LOCAL",
    "MpConfig",
    "MpConfigError",
    "MpSession",
    "MpUnavailable",
    "make_mp_executor",
    "mp_cache_key",
    "normalize_mp_config",
]
