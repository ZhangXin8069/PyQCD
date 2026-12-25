"""KUPL（CPU 原生库）的 ctypes 绑定：规划、编译上下文与计划执行。

定位与职责
----------
``cpp/kupl/einsum`` 构建出的原生共享库负责 CPU 上的规划（greedy/optimal/dp/
branch）与按步表执行。本模块是它与 Python 的唯一桥：

* **惰性加载**：import 本模块不碰文件系统、不 dlopen；首次规划/执行调用才
  经 ``ctypes.CDLL(path, mode=RTLD_LOCAL)`` 加载并绑定签名；失败抛
  :class:`NativeUnavailable`（上层可捕获后回落纯 Python 规划/通用执行）。
* **ABI 编组**：把 Python 侧输入下标/形状/符号尺寸/内存上限编成 ``params``
  （``int32[32]``）与 ``set_ptrs``（``int64[16]``），镜像
  ``cpp/einsum/include/einsum_define.h``。
* **计划执行**：解码 version-2 执行计划（:mod:`.._native_plan`）为形状/dtype
  视图，校验输入输出并调用 ``applyContractQcd``（或编译后的
  ``applyCompiledQcd(context, ...)``）；支持可选多进程分片
  （:class:`..multiprocess.MpSession`）。
* **拓扑单调用**：``qcd_kupl_topology_apply`` 用一次原生调用跑完整 plan，
  支持字节偏移（直接寻址大张量切片）与诊断信息回填。

ABI 摘要（与 ``einsum_define.h`` / ``pyqcd/einsum/AGENTS.md`` §5 同步）
---------------------------------------------------------------------
* ``params``：``int32[32]``。本模块用到的槽位：
  ``[0] num_ops``、``[1] max_ndim``、``[2] planner_id``（0 greedy / 1 optimal /
  2 dp / 3 branch）、``[3] mem_hi``、``[4] mem_lo``、``[8] dtype_id``、
  ``[9] layout_id``。``[5] seed``/``[6] verbose``/``[7] use_blas`` 由原生侧
  约定保留（本模块不写）。
* ``set_ptrs``：``int64[16]``。前 8 个是地址：``[0] inputs_flat``、
  ``[1] input_offsets``、``[2] output``、``[3] sizes``、``[4] out_path``、
  ``[5] out_cost``、``[6] scratch``、``[7] scratch_size``；第 9–11 项被本模块
  用作附加标量：``[8] num_symbols``、``[9] output_ndim``、
  ``[10] path_capacity``。
* 入口：``applyPlanQcd(set_ptrs, params) -> status``、
  ``applyContractQcd(plan, tensors, out, params) -> status``、
  ``applyCompileQcd(plan, params, out_context) -> status``、
  ``applyCompiledQcd(context, tensors, out, params) -> status``、
  ``applyDestroyQcd(context)``、``applyInitQcd(set_ptrs, params)``、
  ``applyEndQcd(set_ptrs, params)``，以及扩展入口
  ``qcd_kupl_topology_apply(plan_ptr, plan_len, input_ptrs, n_inputs,
  offsets, out_ptr, dtype_id) -> status``。
* 状态码：``0`` 成功；``1`` 参数非法（fail-closed）；``2`` 内存超限；
  ``3`` 内部错误；``4`` 拓扑入口专用：计划结构超出 version-2 单步 arity≤2
  模型（``_TOPOLOGY_UNSUPPORTED``）。非 0 一律抛 :class:`NativeUnavailable`
  （``topology_apply`` 还会把状态写到异常的 ``status`` 属性）。

核心公开 API
------------
* :func:`library_path` / :func:`library_report` —— 库位置与可诊断状态。
* :func:`load_plan` / :func:`load_contract` / :func:`load_topology` /
  :func:`available` —— 入口解析与可用性。
* :class:`KuplProgram` —— 可复用程序（固定 plan/backend/mp 配置），
  ``program(arrays, out=None)`` 执行。
* :func:`compile_program` / :func:`execute` —— 计划编译（带进程级缓存）与
  一步执行便捷入口。
* :func:`topology_apply` —— 一次原生调用跑完整 plan（支持 offsets 与 info）。
* :func:`_plan_with` —— 用给定原生函数对象规划（CUDA/KUPL 共用编组逻辑，
  CUDA 侧经 ``_native._native_plan`` 调用）。
* 常量表/内部函数：``_SIGNATURES``/``_SET_*``/``_PARAM_*``/``_dense_symbols``/
  ``_encode_memory_limit``/``_plan_buffer``/``_host_buffer``/``_backend_module``/
  ``_plan_view``。

加载与线程安全
--------------
* 模块级 ``_LIBRARY_LOCK`` 串行化首次 ``dlopen``；失败结果记录在
  ``_LOAD_FAILURE``/``_LOAD_FAILURE_KIND``（区分 ``"missing"`` 与 ``"load"``），
  之后同进程直接抛同一错误（不会反复尝试加载损坏库）。
* ``_dlopen = ctypes.CDLL`` 是模块属性，便于测试只替换本模块的加载器而不
  污染 stdlib 全局 ctypes。
* 若环境未设 ``PYQCD_EINSUM_CBLAS_LIB``，加载前会自动探测 NumPy wheel 的
  ``numpy.libs/libscipy_openblas64_*.so`` 并写入该变量（给 KUPL 加载器选
  BLAS 用）。
* ``KuplProgram`` 的编译/销毁上下文在实例生命周期内有效；输入指针缓存放在
  ``threading.local()``（每线程独立），同一 plan 可安全地被多线程共享（各
  线程各自缓存指针，最终原生调用需由库自身保证线程安全/调用方串行）。
* ``compile_program`` 的程序缓存有上限 64，按插入顺序 FIFO 淘汰（不是 LRU）；
  并发创建同一键时用双检锁避免重复插入，但构造过程可能重复一次。
  缓存键是 ``(plan 字节, mp_cache_key(mp_config))``，**不含 backend 参数**。
* 输入/输出缓冲区在调用期间必须 C 连续；需要时本模块自动生成连续副本，
  输出缓冲若由调用方提供且非连续，会先写入临时连续数组再整块拷回。

约定与边界
----------
* 所有 dtype/shape 校验 **fail closed**：不匹配直接 ``ValueError``，不隐式
  转换；混合精度在 version-2 计划解码前已被拒绝。
* ``_backend_module`` 只接受 ``None``、字符串 ``"numpy"``/``"cpu"``，或带
  ``empty(shape, dtype=...)`` 的模块对象；``"cupy"`` 等会抛 ``ValueError``。
* ``KuplProgram.__call__`` 的缓存键包含输入对象 id/形状/dtype/stride/数据
  指针；由于缓存 state 持有输入数组引用，只要缓存命中，对象与其 id 不会被
  回收，键保持有效。非 numpy/非连续输入不走缓存，每次重建。
* ``offsets`` 是**字节**偏移（加到每个输入基址上），不是元素个数；长度必须
  等于输入个数。``info`` 为调用方提供的可变字典，会被清空并填入本次实际
  下发参数（含 ``copied`` 索引与原始 ``offsets``）。
* ``library_report`` 的 ``status`` 取值：``"library missing"``（路径不存在）、
  ``"library failed to load"``（dlopen 失败）、``"compiler context unavailable"``
  （其它情况，包括库可用但编译上下文字段未建立）。
* 解码视图缓存上限 64、FIFO 淘汰；键为 plan 字节串。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum.kupl import einsum as kupl_einsum
>>> isinstance(str(kupl_einsum.library_path()), str)
True
>>> report = kupl_einsum.library_report()
>>> {"path", "present", "status", "load_failure"} <= set(report)
True
>>> callable(kupl_einsum.execute), callable(kupl_einsum.topology_apply)
(True, True)
"""

from __future__ import annotations

import ctypes
import glob
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .._native_plan import decode_execution_plan, dtype_from_id
from .multiprocess import (
    MpConfig,
    MpConfigError,
    MpSession,
    MpUnavailable,
    make_mp_executor,
    mp_cache_key,
    normalize_mp_config,
)

#: 仓库根（deploy 布局 ``<root>/pyqcd/einsum/kupl/einsum.py`` → 上四级）。
_REPO = Path(__file__).resolve().parents[3]
#: 包内安装位置（wheel 打包产物）。
_PACKAGED_LIB = Path(__file__).resolve().with_name("libpyqcdeinsum_kupl.so")
#: 开发树构建位置。
_REPO_LIB = _REPO / "cpp" / "kupl" / "einsum" / "libpyqcdeinsum_kupl.so"

_PARAM_SLOTS = 32
_SET_SLOTS = 16
_STATUS_OK = 0
_MAX_TENSORS = 1 << 16

# set_ptrs / params slot indices, kept in sync with einsum_define.h.
# ---- set_ptrs 槽位（int64[16]）----
_SET_INPUTS_FLAT = 0
_SET_INPUT_OFFSETS = 1
_SET_OUTPUT = 2
_SET_SIZES = 3
_SET_OUT_PATH = 4
_SET_OUT_COST = 5
_SET_SCRATCH = 6
_SET_SCRATCH_SIZE = 7
# 以下三项是本模块对 ``set_ptrs[8:11]`` 的复用（标准 C ABI 中内核无法从输入
# 数组长度推断的标量：符号数、输出轴数、路径容量）。
_SET_NUM_SYMBOLS = 8
_SET_OUTPUT_NDIM = 9
_SET_PATH_CAPACITY = 10
# ---- params 槽位（int32[32]）----
_PARAM_NUM_OPS = 0
_PARAM_MAX_NDIM = 1
_PARAM_PLANNER_ID = 2
_PARAM_MEM_HI = 3
_PARAM_MEM_LO = 4
_PARAM_MEM_UNLIMITED = -1
_PARAM_DTYPE_ID = 8
_PARAM_LAYOUT_ID = 9


class NativeUnavailable(RuntimeError):
    """请求的原生 einsum 操作无法执行（库缺失、加载失败、入口缺失或状态非 0）。

    上层捕获它并回落到纯 Python 路径；显式强制原生后端（如
    ``kernel_force``/``backend="cuda"``）时可直接抛给调用方。
    """


#: 兼容别名（历史拼写；新代码请直接用 :class:`NativeUnavailable`）。
_NativeUnavailable = NativeUnavailable


def library_path() -> Path:
    """返回 KUPL 原生库将加载的路径（不确定是否存在）。

    优先级
    ------
    1. 环境变量 ``PYQCD_EINSUM_KUPL_LIB`` 或 ``PYQCD_EINSUM_LIB``（支持
       ``~`` 展开，前者优先）；
    2. 包内 ``pyqcd/einsum/kupl/libpyqcdeinsum_kupl.so``（存在时）；
    3. 仓库构建 ``cpp/kupl/einsum/libpyqcdeinsum_kupl.so``（存在时）；
    4. 都不存在时仍返回包内规范路径（安装后不存在的 ``site-packages``
       位置），供诊断报告显示期望路径。
    """
    requested = (os.environ.get("PYQCD_EINSUM_KUPL_LIB")
                 or os.environ.get("PYQCD_EINSUM_LIB"))
    if requested:
        return Path(requested).expanduser()
    if _PACKAGED_LIB.is_file():
        return _PACKAGED_LIB
    if _REPO_LIB.is_file():
        return _REPO_LIB
    # 都没编出来时报告包内规范路径，而不是安装后不存在的 site-packages/cpp 布局。
    return _PACKAGED_LIB


def library_report() -> dict[str, Any]:
    """返回原生库位置与故障归类的诊断报告。

    Returns a dict ``{"path", "present", "status", "load_failure"}``；
    ``path`` 是绝对路径；``present`` 表示该路径是否为常规文件；
    ``load_failure`` 是首次加载失败时记录的原始消息（未失败为 ``None``）。

    ``status`` 取值说明
    -------------------
    * ``"library missing"``：文件不存在；
    * ``"library failed to load"``：文件存在但 ``dlopen`` 失败（如架构不符、
      缺依赖、权限）；
    * ``"compiler context unavailable"``：其余情况——库能加载但未建立编译
      上下文（或尚未尝试加载/编译失败）。三者修法不同，调用方不要合并。

    备注
    ----
    本函数不主动加载库，只反映当前已发生的加载状态与路径存在性。
    """
    path = library_path()
    present = path.is_file()
    if not present:
        status = "library missing"
    elif _LOAD_FAILURE_KIND == "load":
        status = "library failed to load"
    else:
        status = "compiler context unavailable"
    return {
        "path": os.path.abspath(str(path)),
        "present": present,
        "status": status,
        "load_failure": _LOAD_FAILURE,
    }


_LL = ctypes.c_longlong
_I = ctypes.c_int

# qcd_kupl_topology_apply 的补充状态码：计划结构超出 version-2 单步 arity ≤ 2 模型。
# 与 _STATUS_OK(=0) 之外的其它代码一样，调用方一律回落现有路径。
_TOPOLOGY_UNSUPPORTED = 4

#: 导出符号 -> ctypes 参数类型表；与原 C ABI（einsum_define.h）同步。
#: 加载时对实际导出的符号设置 ``argtypes``，状态函数 ``restype=c_int``。
_SIGNATURES = {
    "applyPlanQcd": (_LL, _LL),
    "applyContractQcd": (_LL, _LL, _LL, _LL),
    "applyCompileQcd": (_LL, _LL, _LL),
    "applyCompiledQcd": (_LL, _LL, _LL, _LL),
    "applyDestroyQcd": (_LL,),
    "applyInitQcd": (_LL, _LL),
    "applyEndQcd": (_LL, _LL),
    "qcd_kupl_topology_apply": (
        ctypes.c_void_p,
        _LL,
        ctypes.POINTER(ctypes.c_void_p),
        _I,
        ctypes.POINTER(_LL),
        ctypes.c_void_p,
        _I,
    ),
}

#: 返回值为状态码（int）的入口集合；其余入口按 ``restype=None``。
_STATUS_FUNCTIONS = {
    "applyPlanQcd",
    "applyContractQcd",
    "applyCompileQcd",
    "applyCompiledQcd",
    "qcd_kupl_topology_apply",
}

#: 已加载的 CDLL 句柄（成功加载后缓存）。
_LIBRARY: Any = None
#: 加载失败原因文本（缓存后所有入口都会快速复现同一异常）。
_LOAD_FAILURE: str | None = None
# ``"missing"`` / ``"load"``: 缺库与"库在但 dlopen 失败"的修法不同，报告要能区分。
_LOAD_FAILURE_KIND: str | None = None
#: 串行化首次加载（``_load_library``）。
_LIBRARY_LOCK = threading.Lock()

# ``ctypes.CDLL`` 走模块属性，契约测试才能只替换本模块的加载器，而不去补丁 stdlib 里
# 的全局符号（那会波及同一进程里无关的 ctypes 使用者）。
_dlopen = ctypes.CDLL


def _load_library() -> Any:
    """加载并缓存 KUPL 共享库；绑定所有已导出符号的 ctypes 签名。

    返回
    ----
    ctypes.CDLL:
        已加载库句柄（首次成功后缓存在 ``_LIBRARY``）。

    异常
    -------
    NativeUnavailable:
        路径缺失（消息 ``native einsum library not found at ...``）、
        ``dlopen`` 失败（``native einsum library failed to load: ...``），或
        之前已失败（复用缓存消息）。

    行为细节
    --------
    * 持 ``_LIBRARY_LOCK``；若已有 ``_LOAD_FAILURE`` 立即抛同一错误；
    * 若未设置 ``PYQCD_EINSUM_CBLAS_LIB``，先探测 NumPy wheel 的
      ``numpy.libs/libscipy_openblas64_*.so``（排序取首个）并写入该环境变量；
    * ``_dlopen(str(path), mode=ctypes.RTLD_LOCAL)``；仅绑定 ``_SIGNATURES``
      中实际存在的符号（缺符号不致命，调用具体入口时由 :func:`_load_symbol`
      报缺失）；
    * ``_STATUS_FUNCTIONS`` 中符号 ``restype=c_int``，其余 ``restype=None``；
    * 失败时记录 ``_LOAD_FAILURE_KIND``（``"missing"``/``"load"``）与消息，
      后续调用不再重试。
    """
    global _LIBRARY, _LOAD_FAILURE, _LOAD_FAILURE_KIND
    with _LIBRARY_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        if _LOAD_FAILURE is not None:
            raise _NativeUnavailable(_LOAD_FAILURE)
        # 原生加载器优先用这个环境变量选 OpenBLAS；未设时选 NumPy bundle 的
        # 动态架构 OpenBLAS（通常比系统单线程版快）。
        if not os.environ.get("PYQCD_EINSUM_CBLAS_LIB"):
            numpy_libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
            candidates = sorted(glob.glob(str(numpy_libs / "libscipy_openblas64_*.so")))
            if candidates:
                os.environ["PYQCD_EINSUM_CBLAS_LIB"] = candidates[0]
        path = library_path()
        if not path.is_file():
            _LOAD_FAILURE_KIND = "missing"
            _LOAD_FAILURE = f"native einsum library not found at {path}"
            raise _NativeUnavailable(_LOAD_FAILURE)
        try:
            # RTLD_LOCAL 避免把内核内部符号暴露给同进程其它库。
            library = _dlopen(str(path), mode=ctypes.RTLD_LOCAL)
        except OSError as exc:
            _LOAD_FAILURE_KIND = "load"
            _LOAD_FAILURE = f"native einsum library failed to load: {exc}"
            raise _NativeUnavailable(_LOAD_FAILURE) from exc
        for name, argtypes in _SIGNATURES.items():
            try:
                function = getattr(library, name)
            except AttributeError:
                # 允许旧构建缺某些入口；真正调用时再经 _load_symbol 报错。
                continue
            function.argtypes = argtypes
            function.restype = ctypes.c_int if name in _STATUS_FUNCTIONS else None
        _LIBRARY = library
        return library


def _load_symbol(name: str) -> Any:
    """确保库已加载并返回指定入口；符号缺失抛 :class:`NativeUnavailable`。"""
    library = _load_library()
    try:
        return getattr(library, name)
    except AttributeError as exc:
        raise NativeUnavailable(f"native einsum library does not export {name}") from exc


def load_plan() -> Any:
    """返回 ctypes ``applyPlanQcd`` 规划入口（库/符号缺失抛 ``NativeUnavailable``）。"""
    return _load_symbol("applyPlanQcd")


def load_contract() -> Any:
    """返回 ctypes ``applyContractQcd`` 执行入口（库/符号缺失抛 ``NativeUnavailable``）。"""
    return _load_symbol("applyContractQcd")


def load_topology() -> Any:
    """返回 ctypes ``qcd_kupl_topology_apply`` 拓扑单调用入口。"""
    return _load_symbol("qcd_kupl_topology_apply")


def available() -> bool:
    """判断原生规划入口 ``applyPlanQcd`` 是否可用（永不抛异常）。

    返回
    ----
    bool:
        库可加载且导出 ``applyPlanQcd`` 为 ``True``；否则 ``False``（内部捕获
        :class:`NativeUnavailable`）。首次调用会真正尝试加载库，失败状态会缓存。
    """
    try:
        load_plan()
    except NativeUnavailable:
        return False
    return True


def _address(buffer: np.ndarray) -> int:
    """返回已 C 连续缓冲区（经 ``np.ascontiguousarray`` 兜底）的整型地址。

    供 ctypes 调用把 numpy 数组地址填入 ``int64`` 槽位（``_LL`` 接受 Python
    int）。若传入数组非连续，会先生成连续临时数组——注意临时数组在其返回值
    被使用前可能已无引用，调用方应保证传入的本来就是连续数组（本模块内部
    构造的 ``flat``/``offsets`` 等均满足）。
    """
    return int(np.ascontiguousarray(buffer).ctypes.data)


def _encode_indices(values: Sequence[int]) -> np.ndarray:
    """把整数下标序列编码为 C 连续的 1-D int32 数组。"""
    return np.ascontiguousarray(list(values), dtype=np.int32).reshape(-1)


def _dense_symbols(
    inputs: Any, output: Sequence[str], sizes: Mapping[str, int]
) -> tuple[list, list, list]:
    """把任意符号名按首次出现顺序重命名为密集整数 id（供原生 ABI）。

    参数
    ----
    inputs:
        输入项序列（每项是符号序列，如字符串或标签列表）。
    output:
        输出项符号序列。
    sizes:
        符号名 -> 轴长映射；出现未登记符号时抛 ``KeyError``。

    返回
    ----
    tuple[list, list, list]:
        ``(重命名后的输入 id 列表, 重命名后的输出 id 列表, 按 id 排列的尺寸列表)``；
        id 分配顺序为输入项依次扫描，再扫描输出项，保证与 ``sizes`` 一一对应。
    """
    order: dict[str, int] = {}
    for term in list(inputs) + [output]:
        for symbol in term:
            if symbol not in order:
                if symbol not in sizes:
                    raise KeyError(symbol)
                order[symbol] = len(order)
    return (
        [[order[symbol] for symbol in term] for term in inputs],
        [order[symbol] for symbol in output],
        [sizes[symbol] for symbol in order],
    )


def _encode_memory_limit(memory_limit: int | None) -> tuple[int, int]:
    """把 Python 内存上限编码为 ``params`` 的 ``(mem_hi, mem_lo)`` 两个 int32。

    约定：``None`` / ``-1`` / 任意负数 → ``(-1, 0)``（``_PARAM_MEM_UNLIMITED``）。
    非负上限拆成高/低 32 位：``hi = min(limit >> 32, 0x7FFFFFFF)``，
    ``lo = limit & 0xFFFFFFFF``（按无符号位模式存入 int32）；
    ``int(memory_limit)`` 允许传入可截断的数值（如 numpy 整数）。
    """
    if memory_limit is None or memory_limit == -1:
        return _PARAM_MEM_UNLIMITED, 0
    limit = int(memory_limit)
    if limit < 0:
        return _PARAM_MEM_UNLIMITED, 0
    high = min(limit >> 32, 0x7FFFFFFF)
    return high, limit & 0xFFFFFFFF


def _plan_with(
    function,
    inputs: Sequence[Sequence[int]],
    output: Sequence[int],
    sizes: Sequence[int] | Mapping[Any, int],
    planner_id: int = 0,
    memory_limit: int | None = None,
) -> tuple[tuple[tuple[int, ...], ...], int, int] | None:
    """用给定的原生规划入口函数规划路径（ctypes 或 Cython 入口通用）。

    参数
    ----
    function:
        原生规划入口，调用约定 ``function(address(set_ptrs), address(params)) -> status``
        （即 ``applyPlanQcd`` 或 CUDA 扩展上的同名导出）。
    inputs:
        输入操作数下标序列（每项为标签序列，标签可为任意可哈希对象或密集 id）。
    output:
        输出下标序列。
    sizes:
        标签 -> 轴长映射（Mapping 时先经 :func:`_dense_symbols` 归一），或
        已按密集 id 排列的尺寸序列（与 inputs/output 的整数 id 对应）。
    planner_id:
        原生规划器编号（0 greedy / 1 optimal / 2 dp / 3 branch）。
    memory_limit:
        元素数上限；编码见 :func:`_encode_memory_limit`。

    返回
    ----
    tuple | None:
        成功时 ``(path, opt_cost, largest_intermediate)``：

        * ``path``：每步位置元组（二元步骤为 ``(i, j)``；单操作数特例
          ``((0,),)``；无操作数 ``()``）；
        * ``opt_cost``：最优路径 FLOP/代价估计（``out_cost[0]``）；
        * ``largest_intermediate``：最大中间体元素数（``out_cost[1]``）。

        以下情况返回 ``None``（不抛异常，供上层回落/继续下一后端）：参数
        编码/类型/范围错误（``AttributeError``/``KeyError``/``TypeError``/
        ``ValueError``/``OverflowError``）、输入数超过 65536、输出下标数大于
        符号数、原生返回非 0 状态。

    编组细节
    --------
    * 各输入项压平为连续 int32 数组 ``flat``；``offsets`` 长度 ``num_ops+1``
      记录每项的起始偏移（前缀和，int64）；
    * ``out_path`` 预分配 ``2*(num_ops-1)`` 个 int32（至少 1，避免零长缓冲
      地址）；``out_cost`` 为 2 个 int64；
    * ``set_ptrs`` 写入 6 个缓冲区地址 + ``num_symbols``/``output_ndim``/
      ``path_capacity`` 三个整型槽（见模块文档）；
    * ``params`` 写入 ``num_ops``/``max_ndim``/``planner_id``/``mem_hi``/
      ``mem_lo``；
    * 原生写入的路径对按 ``out_path[:path_capacity].reshape(-1, 2)`` 转回
      Python 元组。
    """
    try:
        # Mapping 形态先转密集整数 id（sizes 列表与 id 对齐）。
        if isinstance(sizes, Mapping):
            inputs, output, sizes = _dense_symbols(inputs, output, sizes)
        num_ops = len(inputs)
        if num_ops > _MAX_TENSORS:
            return None
        tensors = [_encode_indices(item) for item in inputs]
        # flat：所有项下标连续拼接；num_ops==0 时用空数组（地址仍需有效）。
        flat = (
            np.ascontiguousarray(np.concatenate(tensors), dtype=np.int32)
            if tensors
            else np.empty(0, dtype=np.int32)
        )
        # offsets[k] 为第 k 项在 flat 中的起始位置（offsets[num_ops] 为总长）。
        offsets = np.zeros(num_ops + 1, dtype=np.int64)
        if num_ops:
            ndims = np.fromiter((item.size for item in tensors), dtype=np.int64, count=num_ops)
            np.cumsum(ndims, out=offsets[1:])
        output_index = _encode_indices(output)
        # 尺寸表：符号 id -> 轴长（int64 数组，长度即符号数）。
        symbol_sizes = np.ascontiguousarray(sizes, dtype=np.int64).reshape(-1)
        num_symbols = int(symbol_sizes.size)
        if output_index.size > num_symbols:
            return None

        # 二元步最多 num_ops-1 步，每步 2 个 int32；单操作数无路径输出缓冲。
        path_capacity = 2 * (num_ops - 1) if num_ops >= 2 else 0
        out_path = np.zeros(max(path_capacity, 1), dtype=np.int32)
        out_cost = np.zeros(2, dtype=np.int64)

        set_ptrs = np.zeros(_SET_SLOTS, dtype=np.int64)
        set_ptrs[_SET_INPUTS_FLAT] = _address(flat)
        set_ptrs[_SET_INPUT_OFFSETS] = _address(offsets)
        set_ptrs[_SET_OUTPUT] = _address(output_index)
        set_ptrs[_SET_SIZES] = _address(symbol_sizes)
        set_ptrs[_SET_OUT_PATH] = _address(out_path)
        set_ptrs[_SET_OUT_COST] = _address(out_cost)
        set_ptrs[_SET_NUM_SYMBOLS] = num_symbols
        set_ptrs[_SET_OUTPUT_NDIM] = int(output_index.size)
        set_ptrs[_SET_PATH_CAPACITY] = path_capacity

        params = np.zeros(_PARAM_SLOTS, dtype=np.int32)
        params[_PARAM_NUM_OPS] = num_ops
        params[_PARAM_MAX_NDIM] = max((int(item.size) for item in tensors), default=0)
        params[_PARAM_PLANNER_ID] = int(planner_id)
        params[_PARAM_MEM_HI], params[_PARAM_MEM_LO] = _encode_memory_limit(memory_limit)

        status = int(function(_address(set_ptrs), _address(params)))
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        # 编组期非法输入按"本后端不可用/不适用"处理，由上层回落。
        return None
    if status != _STATUS_OK:
        return None

    # 解析原生写回的路径：二元步两两一组；单操作数特例为 (0,)；零操作数为空。
    if path_capacity:
        pairs = out_path[:path_capacity].reshape(-1, 2)
        path = tuple((int(first), int(second)) for first, second in pairs)
    elif num_ops == 1:
        path = ((0,),)
    else:
        path = ()
    return path, int(out_cost[0]), int(out_cost[1])


def _plan_buffer(plan: Any) -> np.ndarray:
    """把执行计划输入（bytes/bytearray/memoryview 或整数数组）转成连续 uint8 一维视图。

    支持：bytes 类经 ``np.frombuffer``；``np.asarray`` 结果为 uint8 直接取
    连续副本；结果为有符号/无符号整数（itemsize ∈ {1,2,4,8}）时按字节视图
    展开（``view(np.uint8).reshape(-1)``）；其它 dtype 抛 ``TypeError``。
    返回数组总是 C 连续。
    """
    if isinstance(plan, (bytes, bytearray, memoryview)):
        buffer = np.frombuffer(plan, dtype=np.uint8)
    else:
        array = np.asarray(plan)
        if array.dtype == np.dtype(np.uint8):
            buffer = np.ascontiguousarray(array).reshape(-1)
        elif array.dtype.kind in "iu" and array.dtype.itemsize in (1, 2, 4, 8):
            buffer = np.ascontiguousarray(array).view(np.uint8).reshape(-1)
        else:
            raise TypeError("execution plan must be a bytes-like or integer array")
    return np.ascontiguousarray(buffer)


def _host_buffer(value: Any, dtype: np.dtype, shape: tuple[int, ...], label: str) -> np.ndarray:
    """校验 ``value`` 的 dtype/shape 与计划一致并返回 C 连续 numpy 数组。

    参数
    ----
    value:
        输入/输出数组（可为 numpy 数组或可转数组的序列）。
    dtype:
        计划要求的 numpy dtype。
    shape:
        计划要求的形状元组。
    label:
        用于错误消息的标签（如 ``"input 0"``、``"operand 1"``）。

    异常
    -------
    ValueError:
        实际 dtype 或 shape 与计划不一致（消息带 ``label`` 与实际/期望值）。

    备注
    ----
    dtype 必须**精确相等**（不做隐式转换）；返回 ``np.ascontiguousarray``，
    已连续则通常返回同一对象。
    """
    array = np.asarray(value)
    if array.dtype != dtype:
        raise ValueError(f"{label} dtype {array.dtype} does not match plan dtype {dtype}")
    if tuple(array.shape) != shape:
        raise ValueError(f"{label} shape {array.shape} does not match plan shape {shape}")
    return np.ascontiguousarray(array)


def _backend_module(backend: Any) -> Any:
    """把 ``backend`` 参数归一为执行用的宿主模块（当前仅 numpy）。

    参数
    ----
    backend:
        ``None`` 或字符串 ``"numpy"``/``"cpu"``（大小写不敏感）→ numpy；
        其它模块对象需暴露 ``empty(shape, dtype=...)``（供输出分配）；其它
        字符串抛 ``ValueError``，其它对象缺 ``empty`` 抛 ``TypeError``。

    返回
    ----
    module:
        用作 ``empty`` 与输入数组识别的宿主模块。
    """
    if backend is None:
        return np
    if isinstance(backend, str):
        if backend.lower() in {"numpy", "cpu"}:
            return np
        raise ValueError(f"KUPL execution requires a numpy backend, got {backend!r}")
    if not hasattr(backend, "empty"):
        raise TypeError("backend must expose an empty(shape, dtype=...) function")
    return backend


class KuplProgram:
    """一份已解码执行计划的编译封装：固定形状/dtype，可重复调用。

    构造参数
    --------
    plan_data:
        C 连续 uint8 执行计划（version-2，见 :mod:`.._native_plan`）。
    backend:
        宿主后端（``None``/``"numpy"``/``"cpu"`` 或带 ``empty`` 的模块）。
    mp_config:
        可选多进程配置（``None``/字符串/映射/:class:`MpConfig`）；启用时
        ``__call__`` 委托 :class:`..multiprocess.MpSession` 执行，并跳过本地
        编译上下文建立。

    实例状态
    --------
    ``info``（解码结构）、``dtype``、``input_shapes``、``output_shape``、
    ``params``（int32[32] 固定参数）、``params_address``、``_local``（线程局部
    输入指针缓存）、``compiled_function``/``destroy_function``/``context``
    （可选编译上下文）、``mp_executor``（多进程会话或 ``None``）。

    生命周期与异常
    --------------
    * 构造时若未启用 MP，会尝试加载 ``applyCompileQcd``/``applyCompiledQcd``/
      ``applyDestroyQcd`` 并编译出上下文；编译返回非 0 或上下文地址为 0 抛
      :class:`NativeUnavailable`；
    * 若编译入口缺失（旧构建），回退到未编译的 ``applyContractQcd`` 路径；
    * ``__del__`` 尽力关闭 MP 会话并调用 ``applyDestroyQcd`` 释放上下文，
      异常全部吞掉（解释器退出顺序不确定）；
    * 调用期输入 dtype/shape 必须与计划精确一致；输出 dtype/shape 同样校验。
      非连续输入/输出通过临时连续缓冲 + 回拷处理。
    """

    def __init__(
        self,
        plan_data: np.ndarray,
        backend: Any = np,
        mp_config: Any = None,
    ) -> None:
        """解码计划、校验后端、加载执行入口并（可选）编译原生上下文。"""
        self.plan_data = plan_data
        # 先解码校验计划（shape/dtype 以计划为准）。
        self.info = decode_execution_plan(plan_data)
        self.dtype = dtype_from_id(self.info.dtype_id)
        self.input_shapes = tuple(self.info.input_shapes)
        self.output_shape = tuple(
            self.info.sizes[label] for label in self.info.output_labels
        )
        self.backend_module = _backend_module(backend)
        self.function = load_contract()
        self.params = np.zeros(_PARAM_SLOTS, dtype=np.int32)
        self.params[_PARAM_NUM_OPS] = len(self.input_shapes)
        self.params[_PARAM_MAX_NDIM] = max(map(len, self.input_shapes), default=0)
        self.params[_PARAM_DTYPE_ID] = self.info.dtype_id
        self.params[_PARAM_LAYOUT_ID] = 0
        self.mp_config = normalize_mp_config(mp_config)
        self.params_address = _address(self.params)
        # 线程局部的指针/输入缓存：每线程各自持有，避免并发互相覆盖。
        self._local = threading.local()
        self.compiled_function = None
        self.destroy_function = None
        self.context = None
        # MP 执行器优先：启用时所有调用走共享内存分片，不创建本地编译上下文。
        self.mp_executor = make_mp_executor(
            self.info, self.dtype, self.mp_config, self.backend_module
        )
        if self.mp_executor is None:
            try:
                compile_function = _load_symbol("applyCompileQcd")
                self.compiled_function = _load_symbol("applyCompiledQcd")
                self.destroy_function = _load_symbol("applyDestroyQcd")
            except NativeUnavailable:
                compile_function = None
            if compile_function is not None and self.compiled_function is not None:
                # context 槽是 int64[1]；原生写入不透明上下文句柄（0 表示失败）。
                context = np.empty(1, dtype=np.int64)
                status = int(
                    compile_function(
                        _address(self.plan_data), self.params_address, _address(context)
                    )
                )
                if status != _STATUS_OK or int(context[0]) == 0:
                    raise NativeUnavailable(
                        f"native einsum compile failed with status {status}"
                    )
                self.context = context

    def __del__(self) -> None:
        """析构时释放 MP 会话与原生编译上下文（尽力而为，不抛异常）。"""
        try:
            if self.mp_executor is not None:
                self.mp_executor.close()
            if self.context is not None and self.destroy_function is not None:
                self.destroy_function(int(self.context[0]))
                self.context[0] = 0
        except Exception:
            pass

    def __call__(self, arrays: Sequence[Any], out: Any = None) -> Any:
        """执行本程序：``program(arrays, out=None) -> result``。

        参数
        ----
        arrays:
            与 ``input_shapes`` 等长的输入数组；dtype/shape 须与计划精确一致。
        out:
            可选输出缓冲区；dtype/shape 须与计划一致。为 ``None`` 时新建
            （numpy 后端直接分配连续数组）。

        返回
        ----
        Any:
            收缩结果（给出 ``out`` 时返回 ``out``；若 ``out`` 非连续，写入
            其连续副本后已回拷，仍返回原 ``out`` 对象）。

        异常
        ------
        ValueError:
            输入个数、dtype、shape 或输出 dtype/shape 不匹配。
        NativeUnavailable:
            原生调用抛异常（包装为 ``native einsum execution call failed: ...``）
            或返回非 0 状态（``native einsum execution failed with status N``）。

        指针缓存
        --------
        * 仅当全部输入是 C 连续的 ``np.ndarray`` 时走线程局部缓存；
        * 键包含：各输入 ``id``、shape、dtype、strides，以及 numpy 数组的
          ``__array_interface__["data"][0]`` 数据地址（非 numpy 为 ``None``）；
        * 键命中时复用同一组 ``inputs``/``pointers`` 数组（``inputs`` 列表持有
          数组引用，防止 id/地址复用）；否则逐个校验/转换为连续数组并重建
          指针数组；``output_pointers`` 每次重写为本次输出地址（因此调用方
          换新输出缓冲也安全）；
        * 若存在编译上下文（``context`` 与 ``compiled_function``），调用
          ``compiled_function(context, ptrs, out_ptrs, params)``；否则调用
          ``function(plan, ptrs, out_ptrs, params)``。
        """
        if self.mp_executor is not None:
            return self.mp_executor.execute(arrays, out=out)
        if len(arrays) != len(self.input_shapes):
            raise ValueError(
                f"plan expects {len(self.input_shapes)} arrays, got {len(arrays)}"
            )

        # 只有"全 numpy + 全连续"才缓存指针；其它输入（非连续/自定义后端）每次重建。
        cacheable = all(
            isinstance(array, np.ndarray) and array.flags.c_contiguous
            for array in arrays
        )
        array_key = (
            tuple(id(array) for array in arrays),
            tuple(getattr(array, "shape", None) for array in arrays),
            tuple(getattr(array, "dtype", None) for array in arrays),
            tuple(getattr(array, "strides", None) for array in arrays),
            tuple(
                int(array.__array_interface__["data"][0])
                if isinstance(array, np.ndarray)
                else None
                for array in arrays
            ),
        )
        state = getattr(self._local, "state", None) if cacheable else None
        if state is None or state[0] != array_key:
            inputs = []
            for index, (array, shape) in enumerate(zip(arrays, self.input_shapes)):
                # 快路径：类型/ dtype / shape / 连续性都匹配时直接复用原数组；
                # 否则走 _host_buffer 校验并生成连续副本（dtype/shape 不符会抛错）。
                if (
                    isinstance(array, np.ndarray)
                    and array.dtype == self.dtype
                    and array.shape == shape
                    and array.flags.c_contiguous
                ):
                    inputs.append(array)
                else:
                    inputs.append(_host_buffer(array, self.dtype, shape, f"input {index}"))
            pointers = np.empty(len(inputs), dtype=np.int64)
            for index, array in enumerate(inputs):
                pointers[index] = int(array.ctypes.data)
            output_pointers = np.empty(1, dtype=np.int64)
            state = (array_key, inputs, pointers, output_pointers)
            if cacheable:
                self._local.state = state
        else:
            _, inputs, pointers, output_pointers = state

        # 输出准备：numpy 且未给 out 时直接分配原生 N 维数组；否则统一校验
        # dtype/shape 并取连续缓冲（必要时最后回拷）。
        output = (
            self.backend_module.empty(self.output_shape, dtype=self.dtype)
            if out is None
            else out
        )
        if out is None and self.backend_module is np:
            output_view = output
            output_array = output
        else:
            output_view = np.asarray(output)
            if output_view.dtype != self.dtype:
                raise ValueError(
                    f"output dtype {output_view.dtype} does not match plan dtype {self.dtype}"
                )
            if tuple(output_view.shape) != self.output_shape:
                raise ValueError(
                    f"output shape {output_view.shape} does not match plan shape {self.output_shape}"
                )
            output_array = np.ascontiguousarray(output_view)
        output_pointers[0] = int(output_array.ctypes.data)
        try:
            if self.context is not None and self.compiled_function is not None:
                # 使用编译上下文：plan 已由 applyCompileQcd 预解析/预分配。
                status = int(
                    self.compiled_function(
                        int(self.context[0]),
                        _address(pointers),
                        _address(output_pointers),
                        self.params_address,
                    )
                )
            else:
                # 未编译路径：每次把 plan 字节流 + 输入/输出指针交给 applyContractQcd。
                status = int(
                    self.function(
                        _address(self.plan_data),
                        _address(pointers),
                        _address(output_pointers),
                        self.params_address,
                    )
                )
        except Exception as exc:
            raise NativeUnavailable(f"native einsum execution call failed: {exc}") from exc
        if status != _STATUS_OK:
            raise NativeUnavailable(f"native einsum execution failed with status {status}")
        if output_array is not output_view:
            np.copyto(output_view, output_array)
        return output


#: 程序缓存键：``(plan_bytes, mp_cache_key)`` -> KuplProgram。上限 64，FIFO 淘汰。
#: （类型注解除历史原因写作三段元组，运行时键为 ``(bytes, 5 元组)`` 二元组。）
_PROGRAM_CACHE: dict[
    tuple[
        bytes,
        tuple[int, int | None, int],
        tuple[int, int | None, int, int, int],
    ],
    KuplProgram,
] = {}
_PROGRAM_CACHE_LIMIT = 64
_PROGRAM_CACHE_LOCK = threading.Lock()


def compile_program(
    plan: Any,
    backend: Any = np,
    mp_config: Any = None,
    mp: Any = None,
) -> KuplProgram:
    """编译（或从缓存取回）固定计划的 :class:`KuplProgram`。

    参数
    ----
    plan:
        version-2 执行计划（bytes/内存视图/uint8 或整数数组）。
    backend:
        宿主后端（缺省 numpy；透传 :class:`KuplProgram`）。
    mp_config:
        多进程配置（``None``/字符串/映射/:class:`MpConfig`）。
    mp:
        与 ``mp_config`` 二选一的别名；两者同时给出抛 ``TypeError``。

    返回
    ----
    KuplProgram:
        可调用程序；同一 ``(plan 字节, mp 配置)`` 在进程内共享缓存实例
        （上限 64，满时按插入先后淘汰最早项）。

    异常
    -------
    TypeError:
        ``mp`` 与 ``mp_config`` 同时非 ``None``。
    NativeUnavailable:
        编译/加载失败（由 :class:`KuplProgram` 构造抛出，不缓存失败）。
    ValueError:
        计划解码/结构非法。

    并发说明
    --------
    两次查锁之间构造可能重复，但最终只保留先插入者（后到者在锁内二次检查
    发现命中即复用）；构造出的被丢弃对象由 GC 触发 ``__del__`` 释放上下文。
    """
    if mp is not None:
        if mp_config is not None:
            raise TypeError("pass either mp_config or mp, not both")
        mp_config = mp
    plan_data = _plan_buffer(plan)
    key = (
        plan_data.tobytes(),
        mp_cache_key(mp_config),
    )
    with _PROGRAM_CACHE_LOCK:
        program = _PROGRAM_CACHE.get(key)
    if program is None:
        candidate = KuplProgram(
            plan_data,
            backend=backend,
            mp_config=mp_config,
        )
        with _PROGRAM_CACHE_LOCK:
            program = _PROGRAM_CACHE.get(key)
            if program is None:
                if len(_PROGRAM_CACHE) >= _PROGRAM_CACHE_LIMIT:
                    _PROGRAM_CACHE.pop(next(iter(_PROGRAM_CACHE)))
                _PROGRAM_CACHE[key] = candidate
                program = candidate
    return program


def execute(
    plan: Any,
    arrays: Sequence[Any],
    out: Any = None,
    backend: Any = np,
    mp_config: Any = None,
    mp: Any = None,
) -> Any:
    """执行 version-2 计划：``compile_program(...)(arrays, out=out)`` 的便捷封装。

    参数同 :func:`compile_program` 加 ``arrays``/``out``；返回收缩结果。
    程序命中缓存时零编译开销；``out`` 语义见 :meth:`KuplProgram.__call__`。
    """
    return compile_program(
        plan,
        backend=backend,
        mp_config=mp_config,
        mp=mp,
    )(arrays, out=out)


#: 解码计划视图缓存：``plan 字节 -> (info, dtype, input_shapes, output_shape)``。
_PLAN_VIEW_CACHE: dict[
    bytes, tuple[Any, np.dtype, tuple[tuple[int, ...], ...], tuple[int, ...]]
] = {}
_PLAN_VIEW_CACHE_LIMIT = 64
_PLAN_VIEW_LOCK = threading.Lock()


def _plan_view(
    plan_data: np.ndarray,
) -> tuple[Any, np.dtype, tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """解码并校验计划一次；同一字节流后续调用直接命中缓存。

    A decoded plan is a pure function of its bytes, so the second call of the
    same plan must not pay the decode again: on a 1.7 KB / 15-step plan that is
    ~120 us, i.e. more than the native execution itself.

    参数
    ----
    plan_data:
        C 连续 uint8 计划数组。

    返回
    ----
    tuple:
        ``(ExecutionPlanInfo, dtype, input_shapes, output_shape)``；缓存键为
        ``plan_data.tobytes()``，上限 64，FIFO 淘汰。

    备注
    ----
    缓存命中时不会重新校验底层字节；由于键由完整字节构造，相同字节必得相同
    解码结果。缓存不区分 backend（纯结构）。并发下两个线程可能同时解码一次，
    后写入者覆盖相同值。
    """
    key = plan_data.tobytes()
    with _PLAN_VIEW_LOCK:
        cached = _PLAN_VIEW_CACHE.get(key)
    if cached is not None:
        return cached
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
    info: dict[str, Any] | None = None,
) -> Any:
    """用一次原生调用 ``qcd_kupl_topology_apply`` 跑完整 version-2 计划。

    ``operands`` are the plan inputs in plan order; the destination (``out``, or
    a freshly allocated C-contiguous array when it is ``None``) is returned.
    ``offsets`` are optional **byte** offsets added to each operand pointer, so a
    slice of a big tensor can be addressed without copying it.

    dtype and shape must match the plan exactly — nothing is converted
    implicitly — and ``out`` must be C-contiguous, otherwise the native write
    would land somewhere the caller cannot see. A mis-sized or non-contiguous
    input is copied into a contiguous one first, exactly like
    :meth:`KuplProgram.__call__`.

    ``info`` (optional dict) is cleared and filled with what was actually sent
    down: plan byte count, step count, dtype id, operand count, output shape,
    whether ``out`` was caller-provided, which operands had to be copied into a
    contiguous buffer (``copied``) and the raw ``offsets``. Callers use it to
    report a copy instead of silently paying for one.

    Raises :class:`NativeUnavailable` when the kernel reports a non-zero status;
    ``status == _TOPOLOGY_UNSUPPORTED`` means the plan itself (not the arguments)
    is outside what this entry can execute.

    参数
    ----
    plan:
        version-2 执行计划（bytes/字节视图/uint8 或整数数组）。
    operands:
        按计划顺序排列的输入数组（会被 ``np.asarray`` 读取，dtype/shape 精确
        匹配；非连续或非 ndarray 会被复制为连续 C 数组）。
    out:
        输出缓冲区；``None`` 时分配新的连续数组。提供时必须是 C 连续、
        dtype/shape 与计划一致，否则抛 ``ValueError``。
    offsets:
        可选字节偏移序列（长度等于输入个数）；每项加到对应输入基址上，
        用于直接寻址大张量中的切片而不复制。偏移由原生侧解释为字节。
    info:
        可选可变字典；本函数会 ``clear()`` 后填入：``dtype``（字符串）、
        ``dtype_id``、``n_operands``、``plan_bytes``、``steps``、
        ``output_shape``、``out``（``"allocated"``/``"provided"``）、
        ``copied``（被复制成连续数组的输入下标元组）、``offsets``（原始
        偏移元组或 ``None``）。

    返回
    ----
    Any:
        默认分配或调用方提供的输出 numpy 数组。

    异常
    ------
    ValueError:
        输入个数与计划不符、输入/输出 dtype 或 shape 不符、输出非 C 连续、
        ``offsets`` 长度不符。
    NativeUnavailable:
        原生入口不可用或返回非 0 状态；异常对象带 ``status`` 属性（4 表示
        计划结构超出本入口支持范围）。
    """
    plan_data = _plan_buffer(plan)
    decoded, dtype, input_shapes, output_shape = _plan_view(plan_data)
    if len(operands) != len(input_shapes):
        raise ValueError(f"plan expects {len(input_shapes)} operands, got {len(operands)}")
    inputs = []
    copied = []
    for index, (operand, shape) in enumerate(zip(operands, input_shapes)):
        # _host_buffer 校验 dtype/shape 并 ascontiguousarray；非连续输入会被静默复制。
        inputs.append(_host_buffer(operand, dtype, shape, f"operand {index}"))
        # ``_host_buffer`` 用 np.ascontiguousarray 兜底；非连续输入因此被静默复制。
        # 把下标记进 info，调用方才能发现这块额外拷贝。
        if not (isinstance(operand, np.ndarray) and operand.flags.c_contiguous):
            copied.append(index)
    if out is None:
        output = np.empty(output_shape, dtype=dtype)
    else:
        output = np.asarray(out)
        if output.dtype != dtype:
            raise ValueError(f"output dtype {output.dtype} does not match plan dtype {dtype}")
        if tuple(output.shape) != output_shape:
            raise ValueError(
                f"output shape {output.shape} does not match plan shape {output_shape}"
            )
        if not output.flags.c_contiguous:
            raise ValueError("output buffer must be C-contiguous")

    # 组装 ctypes 参数：输入指针数组（void_p*）、可选字节偏移（int64*）。
    pointers = (ctypes.c_void_p * len(inputs))(
        *[int(array.ctypes.data) for array in inputs]
    )
    offset_array = None
    raw_offsets = None
    if offsets is not None:
        raw_offsets = tuple(int(value) for value in offsets)
        if len(raw_offsets) != len(inputs):
            raise ValueError(
                f"offsets must have {len(inputs)} entries, got {len(raw_offsets)}")
        offset_array = (_LL * len(raw_offsets))(*raw_offsets)

    # 记录实际下发参数（便于诊断是否发生隐式拷贝/输出是否调用方提供）。
    if info is not None:
        info.clear()
        info.update(
            dtype=str(dtype),
            dtype_id=int(decoded.dtype_id),
            n_operands=len(inputs),
            plan_bytes=int(plan_data.size),
            steps=len(decoded.steps),
            output_shape=tuple(output_shape),
            out="allocated" if out is None else "provided",
            copied=tuple(copied),
            offsets=raw_offsets,
        )

    # qcd_kupl_topology_apply(plan_ptr, plan_len, ptrs, n_ops, offsets, out_ptr, dtype_id)
    status = int(
        load_topology()(
            int(plan_data.ctypes.data),
            int(plan_data.size),
            pointers,
            len(inputs),
            offset_array,
            int(output.ctypes.data),
            int(decoded.dtype_id),
        )
    )
    if status != _STATUS_OK:
        reason = (
            " (plan not executable as version-2 steps)"
            if status == _TOPOLOGY_UNSUPPORTED
            else ""
        )
        # 状态码随身带出：1/3 是"调用参数或原生内部有问题"，4 是"这条计划本入口
        # 不认"，上层据此给出不同的诊断并决定是否回落。
        error = NativeUnavailable(
            f"native topology execution failed with status {status}{reason}")
        error.status = status
        raise error
    return output
