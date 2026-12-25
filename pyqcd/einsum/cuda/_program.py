"""CUDA 拓扑入口：描述符/计划解码与 ctypes 桥（``qcd_cuda_topology_apply``）。

定位与职责
----------
CUDA 原生归档（``libpyqcdeinsum_cuda.so``）除冻结的七入口外还导出扩展入口
``qcd_cuda_topology_apply``，它能在**一次原生调用**中按完整计划/编译步表把
若干已驻留 GPU 的张量收缩完。本模块：

* 用 ctypes 加载归档、校验所需导出符号（不依赖重建 Cython 扩展）；
* 解码两路输入字节流并做结构校验；
* 做 CuPy 数组的 dtype/shape/device/连续性校验与偏移寻址；
* 调用原生入口并把状态码映射成异常/诊断信息。

Two byte streams reach ``qcd_cuda_topology_apply``:

* a **version-2 execution plan** (``pyqcd/einsum/_native_plan.py``): full step list,
  used by the frozen entries and by callers that already have a path;
* a **topology descriptor** (``_kernel_cuda._topology_descriptor``): structure only —
  per-operand labels/shapes, output labels and the 128-bit signature digest. The
  contraction order comes from the native precompiled step table
  (``cpp/cuda/einsum/src/topology_steps.h``), so no path search runs at all.

拓扑描述符字节布局（小端 int32 词序列，``_decode_descriptor`` 消费）
-------------------------------------------------------------------
====================  ====================================================
词偏移                字段
====================  ====================================================
``[0]``               ``magic = 0x51435444``
``[1]``               ``version = 1``
``[2]``               ``total_bytes``（必须等于输入字节数）
``[3]``               ``local_dtype``（原生 dtype id 0..3）
``[4]``               ``num_inputs``（>0）
``[5]``               ``num_labels``（符号总数）
``[6]``               ``num_output``（0 ≤ num_output ≤ num_labels）
``[7]``               ``reserved``（当前解码忽略其值）
``[8..11]``           128-bit 结构签名摘要（4 个 int32 词，本模块不解析）
随后每个输入:         ``rank``（>0）, ``labels[rank]``, ``shapes[rank]``
（重复 num_inputs 次）
随后输出:             ``output_labels[num_output]``
====================  ====================================================

* 标签必须在 ``0..num_labels-1``；形状各轴必须 >0；末尾不能有尾随词；
* 符号尺寸表由各输入轴长的**最大值**重建（同一标签在多个输入出现时取较大
  轴长，兼容广播语义）；任何标签未获得正尺寸即报错；
* :attr:`DescriptorView.steps` 是 ``num_inputs - 1``（预估收缩步数），不是步骤
  列表；version-2 计划解码出的 ``ExecutionPlanInfo.steps`` 才是步骤元组。

核心公开 API
------------
* :class:`TopologyBinding` —— ctypes 桥对象（``.apply`` 为
  ``qcd_cuda_topology_apply`` 的 ctypes 函数）。
* :class:`TopologyBindingError` —— 归档缺少必需导出符号（带缺失名单）。
* :func:`topology_binding_snapshot` / :func:`topology_binding` /
  :func:`topology_binding_report` —— 取绑定与/或诊断报告（带进程级缓存）。
* :func:`topology_apply` —— 一次原生调用执行 version-2 计划或拓扑描述符。
* :class:`DescriptorView`（namedtuple）—— 描述符解码结果。
* 常量：:data:`_DESCRIPTOR_MAGIC`/``_DESCRIPTOR_VERSION``/``_REQUIRED_CUDA_EXPORTS``。

绑定缓存与归档替换语义
----------------------
* 缓存按**绝对路径**键入（``_absolute_path`` 展开 ``~`` 并 abspath）；每次
  查询先用 ``os.stat`` 取 ``(dev, ino, size, mtime_ns)`` 戳；
* 已有绑定且戳未变 → 直接复用；戳变（归档被替换/重写）→ 丢弃绑定并记录
  ``_restart_required``：进程内不再尝试加载新文件（``dlopen`` 会复用已加载
  的同路径库，继续报告成功会产生"看起来新、实际旧"的静默错答），需重启进程；
* 归档缺失：缓存缺失状态（不抛错）；首次加载失败（``OSError``/缺符号）：
  记录失败报告，后续调用重新尝试（未写入重启锁定）；
* 加载前调用 :func:`_bind_host_cublas` 先让宿主（cupy/torch）加载自己的
  ``libcublas``，避免归档 RUNPATH 拉入构建机那份 cuBLAS 造成两份共存（实测
  会让 cupy complex64 GEMM 恒报不支持）；失败静默跳过。
* 报告 ``status`` 取值：``"ready"`` | ``"missing"`` | ``"checking"``（内部
  初始值，不会从公开接口返回）| ``"load-failed"`` | ``"symbol-missing"`` |
  ``"ready"``。

执行约定与边界
--------------
* 输入/输出必须是同一 CUDA 设备上的 **CuPy** 数组；dtype 必须与计划/描述符
  精确一致（不隐式转换）；形状必须匹配；
* 非 C 连续输入会被 ``cupy.ascontiguousarray`` 复制（下标记入 ``info["copied"]``）；
  ``out`` 必须 C 连续，否则显式拒绝（原生写入落在临时缓冲里调用方看不到）；
* ``offsets`` 是加到每个输入设备指针上的**字节**偏移（用于零拷贝寻址大张量
  切片），长度必须等于输入个数；``offsets`` 不进入 ``info["copied"]`` 判定；
* 调用原生前先 ``cupy.cuda.get_current_stream().synchronize()``：CuPy 的
  dtype 转换可能下发在自己的流，而原生入口在默认流启动，必须等转换完成；
* 原生返回非 0 抛 :class:`pyqcd.einsum.kupl.einsum.NativeUnavailable`，异常
  带 ``status`` 属性；``status == 4`` 表示计划结构超出入口支持（version-2
  步模型仍不支持该形状/步骤）；
* 解码视图缓存上限 32、FIFO 淘汰；键为完整 plan 字节串（version-2 或描述符
  分别解码后共用缓存）；
* 本模块在函数内才 ``import cupy`` 与导入 ``NativeUnavailable``，因此仅做
  绑定查询/诊断时不需要 cupy/GPU；``TopologyBinding`` 加载归档只需要 ctypes。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum.cuda import _program
>>> _program._DESCRIPTOR_MAGIC == 0x51435444
True
>>> _program._DESCRIPTOR_VERSION == 1
True
>>> sorted(_program.DescriptorView._fields)
['dtype_id', 'input_labels', 'input_shapes', 'output_labels', 'sizes', 'steps']
"""

from __future__ import annotations

import ctypes
import os
import stat
import threading
from collections import namedtuple
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .._native_plan import decode_execution_plan, dtype_from_id

_CUDA_LIBRARY_ENV = "PYQCD_EINSUM_CUDA_LIB"

# Frozen status codes plus the topology entry's own QCD_TOPOLOGY_UNSUPPORTED,
# kept numerically identical to ``cpp/cuda/einsum/include/einsum_topology.h``.
_STATUS_OK = 0
_TOPOLOGY_UNSUPPORTED = 4

# Descriptor layout; must stay in sync with ``apply_contract.cu``.
_DESCRIPTOR_MAGIC = 0x51435444
_DESCRIPTOR_VERSION = 1
_DESCRIPTOR_HEADER_WORDS = 8
_DESCRIPTOR_DIGEST_WORDS = 4
#: 归档必须导出的符号（冻结七入口 + 拓扑入口 + 专用内核两入口）。
_REQUIRED_CUDA_EXPORTS = (
    "applyPlanQcd",
    "applyContractQcd",
    "applyCompileQcd",
    "applyCompiledQcd",
    "applyDestroyQcd",
    "applyInitQcd",
    "applyEndQcd",
    "qcd_cuda_topology_apply",
    "qcd_cuda_dedicated_apply",
    "qcd_cuda_dedicated_dtypes",
)

#: 拓扑描述符解码视图：dtype_id、各输入形状/标签、输出标签、各符号尺寸与
#: 预估步数（``num_inputs - 1``）。
DescriptorView = namedtuple(
    "DescriptorView",
    "dtype_id input_shapes input_labels output_labels sizes steps")


def _library_path() -> Path:
    """返回 CUDA 归档路径（``PYQCD_EINSUM_CUDA_LIB`` 优先）。

    返回
    ----
    Path:
        环境变量（去空白）给出时用该路径；否则委托
        :func:`pyqcd.einsum._native._cuda_library_path`（包内产物 →
        仓库 ``cpp/cuda/einsum`` → 包内规范路径）。
    """
    override = os.environ.get(_CUDA_LIBRARY_ENV, "").strip()
    if override:
        return Path(override)
    from .._native import _cuda_library_path

    return Path(_cuda_library_path())


def _bind_host_cublas() -> None:
    """让宿主（cupy / torch）先把它自己的 ``libcublas`` 绑进本进程。

    背景：CUDA 归档带绝对 RUNPATH（conda 的编译器 wrapper 注入），其中 ``NEEDED``
    是 ``libcublas.so.12``。如果先 dlopen 归档，动态加载器会按 RUNPATH 找到**构建
    机那份**（例如 12.4），于是进程里同时存在两份 cuBLAS。实测症状：调用过拓扑/
    步表入口之后，cupy 的 **complex64** GEMM 恒报 ``CUBLAS_STATUS_NOT_SUPPORTED``
    （c128/f32/f64 不受影响），看起来像"内核算错"，其实是两份 cuBLAS 抢同一份
    进程级状态。

    先让宿主加载它自己那份，``libcublas.so.12`` 这个 soname 就已有映射，归档的
    ``NEEDED`` 会复用它，不会拉第二份。任何一步失败都静默跳过——这只是"尽量避开
    双份"，不是正确性依赖。

    实现：依次尝试导入 ``cupy_backends.cuda.libs.cublas`` 与 ``torch``，首个成功
    即返回（导入即触发其依赖库映射）；全部失败静默结束。
    """
    for importer in (
        lambda: __import__("cupy_backends.cuda.libs.cublas", fromlist=["cublas"]),
        lambda: __import__("torch", fromlist=["torch"]),
    ):
        try:
            importer()
            return
        except Exception:  # noqa: BLE001 - 宿主不存在就换下一个
            continue


class TopologyBindingError(RuntimeError):
    """加载归档成功但缺少必需导出符号时抛出的绑定错误。

    属性
    ----
    path:
        ``Path``，目标归档路径。
    missing:
        ``tuple[str, ...]``，缺失的导出符号名（按 ``_REQUIRED_CUDA_EXPORTS``
        顺序）。
    """

    def __init__(self, path: Path, missing: Sequence[str]) -> None:
        """保存归档路径与缺失符号名单，并构造带完整名单的错误文本。"""
        self.path = Path(path)
        self.missing = tuple(str(name) for name in missing)
        super().__init__(
            f"CUDA topology archive is missing required exports at {self.path}: "
            f"{', '.join(self.missing)}")


class TopologyBinding:
    """``qcd_cuda_topology_apply`` 的 ctypes 桥（含导出符号校验与签名绑定）。

    构造参数
    --------
    path:
        归档路径；``None`` 时用 :func:`_library_path`。指定路径不会自动展开
        ``~``/abs（公开查询接口会先 :func:`_absolute_path`）。

    属性
    ----
    path:
        归档路径。
    library:
        ``ctypes.CDLL`` 句柄。
    apply:
        已设置 ``argtypes``/``restype=c_int`` 的
        ``qcd_cuda_topology_apply`` 函数对象。

    异常
    -------
    OSError:
        归档不存在/架构不符/缺依赖等 dlopen 失败。
    TopologyBindingError:
        归档可加载但缺少 :data:`_REQUIRED_CUDA_EXPORTS` 中任一符号。

    备注
    ----
    Deliberately outside the Cython extension: the topology entry is an extra
    exported symbol (like ``qcd_cuda_dedicated_apply``), so no rebuild of
    ``pyqcd.einsum.cuda.einsum`` is required for it to become usable.
    """

    def __init__(self, path: Path | None = None) -> None:
        """绑定宿主 cuBLAS、dlopen 归档、校验必需导出并配置 ``apply`` 签名。"""
        self.path = Path(path) if path is not None else _library_path()
        # 先绑宿主 cuBLAS，避免归档 RUNPATH 拉入第二份 cuBLAS。
        _bind_host_cublas()
        self.library = ctypes.CDLL(str(self.path))
        missing = []
        for name in _REQUIRED_CUDA_EXPORTS:
            try:
                getattr(self.library, name)
            except AttributeError:
                missing.append(name)
        if missing:
            raise TopologyBindingError(self.path, missing)
        self.apply = self.library.qcd_cuda_topology_apply
        # 签名：plan_ptr, plan_len, input_ptrs, n_inputs, offsets, out_ptr, dtype_id, extra
        self.apply.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.apply.restype = ctypes.c_int


#: 进程级绑定的保护锁（所有缓存字典读写都在它之内完成）。
_binding_lock = threading.Lock()
#: 绝对路径 -> stat 戳（用于发现归档被替换）；加载失败时也会写入。
_binding_stamps: dict[str, tuple[Any, ...]] = {}
#: 绝对路径 -> 成功加载的 TopologyBinding。
_bindings: dict[str, TopologyBinding] = {}
#: 绝对路径 -> "归档已变、必须重启"的失败报告（一旦写入进程内永久生效）。
_restart_required: dict[str, dict[str, Any]] = {}


def _absolute_path(path: Path | str) -> Path:
    """把路径规范为绝对路径（展开 ``~`` + abspath），作为缓存与诊断键。"""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def _binding_for_target_locked(
        target: Path) -> tuple[TopologyBinding | None, dict[str, Any], bool]:
    """在已持有 ``_binding_lock`` 时解析一个归档路径并返回快照。

    参数
    ----
    target:
        已经 :func:`_absolute_path` 的绝对路径。

    返回
    ----
    tuple[TopologyBinding | None, dict[str, Any], bool]:
        ``(binding 或 None, 诊断报告, 目标是否为常规文件)``。

    各分支行为
    ----------
    * ``stat`` 抛 ``FileNotFoundError``：标记为缺失（``present=False``，
      戳为 ``(key, "missing")``），不加载；
    * ``stat`` 抛其它 ``OSError``：清理缓存，返回 ``load-failed`` 报告（含
      异常类型与消息），``present=False``；
    * 命中 ``_restart_required[key]``：复制该报告（更新当前 ``present``）并
      返回 ``None``（进程重启前永久失败）；
    * 已有绑定且戳一致 → 返回该绑定与 ``ready`` 报告；
    * 已有绑定但戳变化 → 删除绑定/戳，写 ``_restart_required`` 并返回
      ``load-failed``（提示重启进程，因为 dlopen 会复用旧库）；
    * 无绑定：先记录当前戳；若文件不是常规文件 → ``missing`` 报告；
      尝试 :class:`TopologyBinding`：成功则缓存并返回 ``ready``；``OSError``
      返回 ``load-failed``；``TopologyBindingError`` 返回 ``symbol-missing``
      并附重建命令提示（``cpp/cuda/einsum/make-nv.sh``）。

    备注
    ----
    失败时不会写 ``_bindings``；后续调用若戳未变会重新尝试加载。
    """
    key = str(target)
    try:
        file_stat = os.stat(target)
    except FileNotFoundError:
        stamp = (key, "missing")
        present = False
    except OSError as error:
        # 无法 stat（权限/IO 错误）：清缓存并给出 load-failed 报告。
        _bindings.pop(key, None)
        _binding_stamps.pop(key, None)
        failure = {
            "path": key,
            "present": False,
            "status": "load-failed",
            "detail": (
                f"CUDA topology archive could not be inspected at {target}: "
                f"{type(error).__name__}: {error}"
            ),
        }
        return None, failure, False
    else:
        stamp = (
            key,
            int(file_stat.st_dev),
            int(file_stat.st_ino),
            int(file_stat.st_size),
            int(file_stat.st_mtime_ns),
        )
        present = stat.S_ISREG(file_stat.st_mode)

    # 已检测到归档替换：重启前固定返回失败，不再尝试 dlopen 新路径内容。
    restarted = _restart_required.get(key)
    if restarted is not None:
        report = dict(restarted)
        report["present"] = present
        return None, report, present

    binding = _bindings.get(key)
    previous_stamp = _binding_stamps.get(key)
    if binding is not None:
        if previous_stamp == stamp:
            return binding, {
                "path": key,
                "present": True,
                "status": "ready",
                "detail": f"CUDA topology archive loaded from {key}",
            }, present
        # dlopen normally reuses a library already loaded by absolute path.
        # Never keep reporting success if this path no longer names its archive.
        # 戳变化说明磁盘归档已换，但 dlopen 不会重新加载同路径库：拒绝继续使用。
        _bindings.pop(key, None)
        _binding_stamps.pop(key, None)
        failure = {
            "path": key,
            "present": present,
            "status": "load-failed",
            "detail": (
                f"CUDA topology archive changed at {target}; restart the Python "
                "process before using the replacement archive"
            ),
        }
        _restart_required[key] = dict(failure)
        return None, failure, present

    # 尚未成功加载：先记戳；随后按"缺失/加载/符号检查"分支给出报告。
    _binding_stamps[key] = stamp
    failure = {
        "path": key,
        "present": present,
        "status": "checking",
        "detail": f"checking CUDA topology archive at {target}",
    }
    if not present:
        failure = {
            "path": key,
            "present": False,
            "status": "missing",
            "detail": (
                f"CUDA topology archive is missing at {target}; "
                "reinstall pyqcd or set PYQCD_EINSUM_CUDA_LIB"
            ),
        }
        return None, failure, present
    try:
        loaded = TopologyBinding(target)
    except OSError as error:
        failure = {
            "path": key,
            "present": True,
            "status": "load-failed",
            "detail": (
                f"CUDA topology archive could not be loaded at {target}: "
                f"{type(error).__name__}: {error}"
            ),
        }
    except TopologyBindingError as error:
        failure = {
            "path": key,
            "present": True,
            "status": "symbol-missing",
            "detail": (
                f"{error}; rebuild pyqcd with "
                "cpp/cuda/einsum/make-nv.sh"
            ),
        }
    else:
        _bindings[key] = loaded
        failure = {
            "path": key,
            "present": True,
            "status": "ready",
            "detail": f"CUDA topology archive loaded from {target}",
        }
    return _bindings.get(key), failure, present


def topology_binding_snapshot(
        path: Path | None = None) -> tuple[TopologyBinding | None, dict[str, Any]]:
    """在单次加锁检查中返回绑定对象与诊断快照。

    参数
    ----
    path:
        归档路径；``None`` 用 :func:`_library_path`。会先规范为绝对路径。

    返回
    ----
    tuple[TopologyBinding | None, dict[str, Any]]:
        ``(binding, report)``；``report`` 除路径/存在/状态/详情外总带
        ``exported``（等价于 ``binding is not None``），供 ``_probe`` 与
        ``topology_apply`` 使用。
    """
    target = _absolute_path(path if path is not None else _library_path())
    with _binding_lock:
        binding, report, _present = _binding_for_target_locked(target)
    report["exported"] = binding is not None
    return binding, report


def topology_binding(path: Path | None = None) -> TopologyBinding | None:
    """返回缓存的 :class:`TopologyBinding`，不可用时返回 ``None``（不抛错）。"""
    return topology_binding_snapshot(path)[0]


def topology_binding_report(path: Path | None = None) -> dict[str, Any]:
    """返回归档是否存在/可加载/导出拓扑入口的诊断报告（不抛加载错）。"""
    _binding, report = topology_binding_snapshot(path)
    return report


_PLAN_VIEW_LOCK = threading.Lock()
#: plan 字节 -> (decoded, dtype, input_shapes, output_shape)；上限 32，FIFO 淘汰。
_PLAN_VIEW_CACHE: dict[bytes, tuple[Any, Any, tuple, tuple]] = {}
_PLAN_VIEW_CACHE_LIMIT = 32


def _plan_buffer(plan: Any) -> np.ndarray:
    """把计划/描述符输入统一为 C 连续 uint8 一维数组。

    支持 bytes/bytearray/memoryview（``np.frombuffer``）、uint8 numpy 数组、
    任意整数 kind（``"i"``/``"u"``，不限 itemsize）数组（按字节视图展开）；
    其它 dtype 抛 ``TypeError``。返回 ``np.ascontiguousarray`` 结果。
    """
    if isinstance(plan, (bytes, bytearray, memoryview)):
        buffer = np.frombuffer(plan, dtype=np.uint8)
    else:
        array = np.asarray(plan)
        if array.dtype == np.dtype(np.uint8):
            buffer = np.ascontiguousarray(array).reshape(-1)
        elif array.dtype.kind in "iu":
            buffer = np.ascontiguousarray(array).view(np.uint8).reshape(-1)
        else:
            raise TypeError("execution plan must be a bytes-like or integer array")
    return np.ascontiguousarray(buffer)


def _decode_descriptor(plan_data: np.ndarray) -> DescriptorView:
    """解码并校验结构型拓扑描述符（布局见模块文档，小端 int32 词流）。

    参数
    ----
    plan_data:
        C 连续 uint8 数组（长度须为 4 的倍数，否则 ``np.frombuffer`` 抛
        ``ValueError``）。

    返回
    ----
    DescriptorView:
        ``dtype_id``/``input_shapes``/``input_labels``/``output_labels``/
        ``sizes``/``steps``（``steps = num_inputs - 1``）。

    异常
    -------
    ValueError:
        头部过短、magic/version 不符、``total_bytes`` 与实长不符、头部计数
        不一致、输入截断/rank 越界、标签越界、轴长非正、尾随字节、或某个
        标签未从任何输入获得正尺寸。

    备注
    ----
    * 第 8 个头部词（``reserved``）被解包但不校验；
    * 第 8..11 词（``_DESCRIPTOR_DIGEST_WORDS``）是 128-bit 签名摘要，
      本 Python 侧只跳过不解释（原生侧自行复核）；
    * ``sizes`` 由各输入轴长按标签取最大值重建，用于重建输出形状；
    * ``dtype_id`` 在这里只做原样接收，合法性由调用方 :func:`_plan_view`
      经 :func:`dtype_from_id` 校验。
    """
    words = np.frombuffer(plan_data, dtype='<i4')
    if words.size < _DESCRIPTOR_HEADER_WORDS + _DESCRIPTOR_DIGEST_WORDS:
        raise ValueError("topology descriptor is truncated")
    # 头部 8 词：magic, version, total_bytes, local_dtype, num_inputs,
    #          num_labels, num_output, reserved(不解)。
    magic, version, total_bytes, local_dtype, num_inputs, num_labels, num_output, _ = (
        int(value) for value in words[:8])
    if magic != _DESCRIPTOR_MAGIC:
        raise ValueError(f"unexpected topology descriptor magic 0x{magic:08x}")
    if version != _DESCRIPTOR_VERSION:
        raise ValueError(f"unsupported topology descriptor version {version}")
    if total_bytes != plan_data.size:
        raise ValueError(
            f"topology descriptor length {total_bytes} != {plan_data.size} bytes")
    if num_inputs <= 0 or num_labels < 0 or not 0 <= num_output <= num_labels:
        raise ValueError("topology descriptor header is inconsistent")
    # 跳过 4 词摘要，开始逐输入解析：rank, labels[rank], shapes[rank]。
    offset = _DESCRIPTOR_HEADER_WORDS + _DESCRIPTOR_DIGEST_WORDS
    input_labels: list[tuple[int, ...]] = []
    input_shapes: list[tuple[int, ...]] = []
    for _ in range(num_inputs):
        if offset >= words.size:
            raise ValueError("topology descriptor ends before its operands")
        rank = int(words[offset])
        offset += 1
        if rank <= 0 or offset + 2 * rank > words.size:
            raise ValueError(f"topology descriptor rank {rank} is out of range")
        labels = tuple(int(value) for value in words[offset:offset + rank])
        offset += rank
        shape = tuple(int(value) for value in words[offset:offset + rank])
        offset += rank
        if any(label < 0 or label >= num_labels for label in labels):
            raise ValueError("topology descriptor carries an out-of-range label")
        if any(extent <= 0 for extent in shape):
            raise ValueError("topology descriptor carries a non-positive extent")
        input_labels.append(labels)
        input_shapes.append(shape)
    if offset + num_output != words.size:
        raise ValueError("topology descriptor has trailing bytes")
    output_labels = tuple(int(value) for value in words[offset:offset + num_output])

    # 重建符号尺寸：同标签取最大轴长；-1 表示尚未被任何输入覆盖。
    sizes = [-1] * num_labels
    for labels, shape in zip(input_labels, input_shapes):
        for label, extent in zip(labels, shape):
            sizes[label] = max(sizes[label], extent)
    if any(value <= 0 for value in sizes):
        raise ValueError("topology descriptor omits the extent of a label")
    return DescriptorView(
        dtype_id=local_dtype,
        input_shapes=tuple(input_shapes),
        input_labels=tuple(input_labels),
        output_labels=output_labels,
        sizes=tuple(sizes),
        steps=num_inputs - 1,
    )


def _plan_view(plan_data: np.ndarray) -> tuple[Any, Any, tuple, tuple]:
    """解码并校验计划或描述符一次，按字节流缓存视图（上限 32，FIFO）。

    参数
    ----
    plan_data:
        C 连续 uint8 字节数组。

    返回
    ----
    tuple:
        ``(decoded, dtype, input_shapes, output_shape)``：

        * 以 ``_DESCRIPTOR_MAGIC`` 开头的输入 → :func:`_decode_descriptor`；
          否则按 version-2 计划走 :func:`decode_execution_plan`；
        * ``dtype`` 由 ``decoded.dtype_id`` 经 :func:`dtype_from_id` 校验并映射；
        * ``output_shape = tuple(decoded.sizes[label] for label in decoded.output_labels)``。

    备注
    ----
    缓存键为完整 ``plan_data.tobytes()``；descriptor 与 plan 共用同一缓存
    （由首词区分）。`np.frombuffer(..., '<i4')` 在字节数非 4 倍数时会抛错。
    """
    key = plan_data.tobytes()
    with _PLAN_VIEW_LOCK:
        cached = _PLAN_VIEW_CACHE.get(key)
    if cached is not None:
        return cached
    words = np.frombuffer(plan_data, dtype='<i4')
    if words.size and int(words[0]) == _DESCRIPTOR_MAGIC:
        descriptor = _decode_descriptor(plan_data)
        view = (
            descriptor,
            dtype_from_id(descriptor.dtype_id),
            tuple(descriptor.input_shapes),
            tuple(descriptor.sizes[label] for label in descriptor.output_labels),
        )
    else:
        info = decode_execution_plan(plan_data)
        view = (
            info,
            dtype_from_id(info.dtype_id),
            tuple(info.input_shapes),
            tuple(info.sizes[label] for label in info.output_labels),
        )
    with _PLAN_VIEW_LOCK:
        if len(_PLAN_VIEW_CACHE) >= _PLAN_VIEW_CACHE_LIMIT:
            _PLAN_VIEW_CACHE.pop(next(iter(_PLAN_VIEW_CACHE)))
        _PLAN_VIEW_CACHE[key] = view
    return view


def topology_apply(
    plan: Any,
    operands: Sequence[Any],
    out: Any = None,
    offsets: Sequence[int] | None = None,
    library_path: Path | str | None = None,
    info: dict[str, Any] | None = None,
) -> Any:
    """用一次原生调用执行 version-2 计划**或**拓扑描述符（CuPy 设备数组）。

    ``operands`` are CuPy arrays already on the compute device, in plan order;
    ``offsets`` are optional **byte** offsets added to each device pointer so a
    slice of a big tensor can be addressed without copying it. One native call
    runs every step: the entry only reads the device pointers it is given and
    writes the result once, so no host staging happens here either.

    dtype, shape and device must match the plan exactly — nothing is converted
    implicitly. A non-contiguous operand is staged into a contiguous device copy
    (the index is recorded in ``info``) because the entry never interprets
    strides; ``out`` must already be contiguous, otherwise the native write
    would land somewhere the caller cannot see.

    ``info`` (optional dict) is cleared and filled with what was actually sent
    down: plan byte count, step count, dtype id, operand count, output shape,
    whether ``out`` was caller-provided, which operands had to be copied and the
    raw ``offsets``.

    Raises ``NativeUnavailable`` when the entry reports a non-zero status;
    ``status == _TOPOLOGY_UNSUPPORTED`` means the plan itself (not the arguments)
    is outside what the entry can execute.

    参数
    ----
    plan:
        version-2 计划字节/数组或拓扑描述符字节/数组。
    operands:
        按计划顺序排列的 GPU 数组；可为 CuPy 数组或可被 ``cupy.asarray``
        转换的同设备对象（列表等会触发拷贝/转换；类型不匹配报错）。
    out:
        可选 GPU 输出缓冲区（必须 C 连续、dtype/shape/设备匹配）；``None``
        时新分配 ``cupy.empty(output_shape, dtype=native_dtype)``。
    offsets:
        可选**字节**偏移序列（长度等于输入个数），加到每个设备指针上。
    library_path:
        可选覆盖归档路径（传给 :func:`topology_binding_snapshot`）。
    info:
        可选可变字典；填 ``dtype``/``dtype_id``/``n_operands``/``plan_bytes``/
        ``steps``/``output_shape``/``out``/``copied``/``offsets``。

    返回
    ----
    Any:
        CuPy 输出数组（新分配或调用方提供的同对象/同设备数组视图）。

    异常
    ------
    NativeUnavailable:
        归档绑定不可用（报告详情）、或原生入口返回非 0 状态（异常带
        ``status`` 属性；4 表示计划不支持）。
    ValueError:
        输入个数、dtype、shape、设备不一致；输出 dtype/shape/非连续/设备
        不符；``offsets`` 长度不符。

    执行前同步
    ----------
    调用原生前执行 ``cupy.cuda.get_current_stream().synchronize()``：前面的
    ``cupy.asarray``/``ascontiguousarray`` 可能在自己的流上排了转换，而原生
    入口在默认流启动，必须等它们完成，否则读到未写完的输入。

    备注
    ----
    ``steps`` 对描述符为 ``num_inputs - 1``（整数），对 version-2 计划为解码
    步骤个数（元组长度）；两者在此统一成整数写入 ``info``。
    """
    import cupy

    from ..kupl.einsum import NativeUnavailable

    # 1) 解析归档绑定（按路径缓存；缺库/缺符号/归档变更由 report 给出原因）。
    binding, report = topology_binding_snapshot(
        None if library_path is None else Path(library_path))
    if binding is None:
        raise NativeUnavailable(report["detail"])

    # 2) 解码计划/描述符并取 dtype/输入形状/输出形状。
    plan_data = _plan_buffer(plan)
    decoded, native_dtype, input_shapes, output_shape = _plan_view(plan_data)
    arrays = list(operands)
    if len(arrays) != len(input_shapes):
        raise ValueError(f"plan expects {len(input_shapes)} operands, got {len(arrays)}")
    device_id = int(cupy.cuda.Device().id)
    device_arrays = []
    copied = []
    for index, (operand, shape) in enumerate(zip(arrays, input_shapes)):
        array = cupy.asarray(operand)
        if array.dtype != native_dtype:
            raise ValueError(
                f"operand {index} dtype {array.dtype} does not match plan dtype {native_dtype}")
        if tuple(array.shape) != tuple(shape):
            raise ValueError(
                f"operand {index} shape {tuple(array.shape)} does not match plan shape {tuple(shape)}")
        if int(array.device.id) != device_id:
            raise ValueError(
                f"operand {index} is on CUDA device {int(array.device.id)}, expected {device_id}")
        # 非连续输入：记录下标供调用方审计，并复制成连续设备数组（原生不认 stride）。
        if not array.flags['C_CONTIGUOUS']:
            copied.append(index)
        device_arrays.append(cupy.ascontiguousarray(array))

    if out is None:
        output = cupy.empty(output_shape, dtype=native_dtype)
    else:
        output = cupy.asarray(out)
        if output.dtype != native_dtype:
            raise ValueError(f"output dtype {output.dtype} does not match plan dtype {native_dtype}")
        if tuple(output.shape) != output_shape:
            raise ValueError(
                f"output shape {tuple(output.shape)} does not match plan shape {output_shape}")
        if not output.flags['C_CONTIGUOUS']:
            raise ValueError("output buffer must be C-contiguous")
        if int(output.device.id) != device_id:
            raise ValueError(
                f"output is on CUDA device {int(output.device.id)}, expected {device_id}")

    # 3) 组装设备指针数组与可选字节偏移数组（ctypes 类型与原生签名一致）。
    pointers = (ctypes.c_void_p * len(device_arrays))(
        *[int(array.data.ptr) for array in device_arrays])
    offset_array = None
    raw_offsets = None
    if offsets is not None:
        raw_offsets = tuple(int(value) for value in offsets)
        if len(raw_offsets) != len(device_arrays):
            raise ValueError(
                f"offsets must have {len(device_arrays)} entries, got {len(raw_offsets)}")
        offset_array = (ctypes.c_int64 * len(raw_offsets))(*raw_offsets)

    # 4) 回填诊断信息（steps 兼容 descriptor 的 int 与 plan 的 tuple）。
    if info is not None:
        step_count = (int(decoded.steps) if isinstance(decoded.steps, (int, np.integer))
                      else len(decoded.steps))
        info.clear()
        info.update(
            dtype=str(native_dtype),
            dtype_id=int(decoded.dtype_id),
            n_operands=len(device_arrays),
            plan_bytes=int(plan_data.size),
            steps=step_count,
            output_shape=tuple(output_shape),
            out="allocated" if out is None else "provided",
            copied=tuple(copied),
            offsets=raw_offsets,
        )

    # CuPy issues conversions on its own stream while the entry launches on the
    # default stream; wait for that stream so no operand is still being written.
    # 5) 等 CuPy 流上的转换/拷贝完成，再调原生入口。
    cupy.cuda.get_current_stream().synchronize()
    status = int(
        binding.apply(
            int(plan_data.ctypes.data),
            int(plan_data.size),
            pointers,
            len(device_arrays),
            offset_array,
            int(output.data.ptr),
            int(decoded.dtype_id),
            None,
        )
    )
    if status != _STATUS_OK:
        reason = (
            " (plan not executable as version-2 steps)"
            if status == _TOPOLOGY_UNSUPPORTED
            else ""
        )
        # 状态码随身带出（1/3 = 参数或内部错误，4 = 这条计划本入口不认）。
        error = NativeUnavailable(
            f"qcd_cuda_topology_apply failed with status {status}{reason}")
        error.status = status
        raise error
    return output
