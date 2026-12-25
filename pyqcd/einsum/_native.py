"""原生 einsum 内核的后端分派层（选择 CUDA / KUPL / 纯 Python）。

定位与职责
----------
上层（``build_info``、``plan``/``execute``/``compile``、诊断命令）通过本模块
统一决定"当前用哪套原生实现"：

* **CUDA**：优先级最高的原生后端，入口来自 Cython 扩展
  ``pyqcd.einsum.cuda.einsum`` 或 ctypes 拓扑归档
  ``pyqcd.einsum.cuda._program``；
* **KUPL**：CPU 原生后端，ctypes 桥在 :mod:`pyqcd.einsum.kupl.einsum`；
* **python**：前两者都不可用时回落到纯 Python 规划/执行（不抛异常，除非
  调用方显式要求某个原生后端）。

Layout follows PyQCU: the CUDA backend is the Cython extension in
``pyqcd.einsum.cuda`` and the KUPL backend is the ctypes bridge in
``pyqcd.einsum.kupl``. ``auto`` prefers CUDA and falls back to KUPL, then to the
pure Python planner (``None`` return, never an exception).

环境变量
--------
* ``PYQCD_EINSUM_NATIVE``：``auto``（缺省）/``cuda``/``kupl``；其它值按
  ``auto`` 处理（:func:`requested_backend` 只认这两个名字，不报错）。
* ``PYQCD_EINSUM_CUDA_LIB``：覆盖 CUDA 动态库路径（:func:`_cuda_library_path`）。
* ``PYQCD_EINSUM_KUPL_LIB`` / ``PYQCD_EINSUM_LIB``：KUPL 库路径覆写（在
  ``kupl.einsum.library_path`` 内处理）。
* ``PYQCD_EINSUM_NATIVE=kupl`` 时 :func:`_order` 只返回 ``("kupl",)``，不回退
  CUDA；``auto`` 返回 ``("cuda","kupl")``。

核心公开 API
------------
* :func:`requested_backend` —— 读取环境变量并归一为 ``"auto"``/``"cuda"``/``"kupl"``。
* :func:`backend_name` —— 实际可用后端：``"cuda"`` / ``"kupl"`` / ``"python"``。
* :func:`available` —— 是否存在任一原生后端。
* :func:`library_path` —— 指定后端会加载的动态库路径（诊断用）。
* :func:`plan` —— 用首个可用原生后端规划收缩；全不可用返回 ``None``。
* :func:`execute` —— 按 ``backend`` 分派执行已编码的执行计划（version-2 bytes）。
* :func:`compile` —— 用 KUPL 编译固定计划的复用程序（当前不支持 CUDA）。
* :func:`build_info` —— 汇总后端/库路径/数组后端/构建配置的报告字典。

数据流
------
模块顶层只导入 ``_native_plan`` 的编码/解码工具与
``kupl.einsum.NativeUnavailable`` 异常类型；CUDA/KUPL 实现均惰性导入，因此
``import pyqcd.einsum._native`` 不会 dlopen 任何库。各后端入口的解析结果不缓存
（由底层 ``kupl.einsum``/``cuda._program`` 自己缓存绑定与失败状态）。

约定与边界
----------
* **失败不抛给调用方**（除显式指定的 ``backend="cuda"`` 或 ``compile`` 外）：
  ``plan`` 返回 ``None``、``backend_name`` 返回 ``"python"``、``available``
  返回 ``False``，让上层安静回落到通用路径；
* ``execute(..., backend=...)`` 接受 ``numpy``/``cpu`` → ``kupl``、
  ``cupy``/``gpu`` → ``cuda`` 的别名；非法值抛 ``ValueError``；
* ``compile`` 目前只实现 KUPL 路径：``auto``/``kupl`` 时尝试
  ``kupl.compile_program``，``cuda`` 或无可用 KUPL 时抛
  :class:`NativeUnavailable`（不会静默回落，因为调用方要的是显式编译产物）；
* ``_cuda_archive_ready`` 只查 ctypes 拓扑归档是否 ready，不检查 Cython 扩展；
* 本模块不修改全局配置、不写入环境变量（只读）。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum import _native
>>> _native.requested_backend() in ("auto", "cuda", "kupl")
True
>>> _native._order() in (("cuda", "kupl"), ("cuda",), ("kupl",))
True
>>> set(_native._BACKENDS) == {"cuda", "kupl"}
True
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ._native_plan import (
    ExecutionPlanInfo,
    decode_execution_plan,
    dtype_from_id,
    dtype_id,
    encode_execution_plan,
)
from .kupl.einsum import NativeUnavailable

_BACKEND_ENV = "PYQCD_EINSUM_NATIVE"
_BACKENDS = ("kupl", "cuda")


def requested_backend() -> str:
    """读取 ``PYQCD_EINSUM_NATIVE`` 并返回归一后的后端名。

    返回
    ----
    str:
        环境变量缺失/为空/为 ``"auto"`` 时返回 ``"auto"``；值为 ``"cuda"``
        或 ``"kupl"``（去空白、大小写不敏感）时返回对应名字；其它无法识别的
        值也按 ``"auto"`` 处理（不抛错，保证旧脚本/拼写错误可回落）。

    备注
    ----
    每次调用都实时读取环境变量，不做进程级缓存；因此运行期改环境变量会立即
    影响 :func:`_order` 与后续分派。
    """
    value = os.environ.get(_BACKEND_ENV, "auto").strip().lower()
    return value if value in _BACKENDS else "auto"


def _repo_root() -> Path:
    """返回主仓库根目录（``pyqcd/einsum/_native.py`` 向上三级）。

    用于在开发树中定位未安装的 ``cpp/cuda/einsum/libpyqcdeinsum_cuda.so``。
    """
    return Path(__file__).resolve().parents[2]


def _build_config() -> dict[str, Any]:
    """读取安装期写入的 ``_build_config.json`` 构建配置（缺失时返回 ``{}``）。

    返回
    ----
    dict[str, Any]:
        同目录 ``_build_config.json`` 的 JSON 对象；文件不存在、内容非法或
        不是 JSON 对象时返回空字典（诊断信息，绝不抛错）。
    """
    path = Path(__file__).resolve().with_name("_build_config.json")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _cuda_library_path() -> Path:
    """解析 CUDA 动态库候选路径。

    返回
    ----
    Path:
        优先级：环境变量 ``PYQCD_EINSUM_CUDA_LIB``（支持 ``~`` 展开）→
        包内 ``pyqcd/einsum/cuda/libpyqcdeinsum_cuda.so``（若存在）→
        仓库 ``cpp/cuda/einsum/libpyqcdeinsum_cuda.so``（若存在）→ 包内规范
        路径（即使不存在也返回，供诊断报告显示期望位置）。
    """
    requested = os.environ.get("PYQCD_EINSUM_CUDA_LIB")
    if requested:
        return Path(requested).expanduser()
    package_path = Path(__file__).resolve().with_name("cuda") / "libpyqcdeinsum_cuda.so"
    repo_path = _repo_root() / "cpp" / "cuda" / "einsum" / "libpyqcdeinsum_cuda.so"
    if package_path.is_file():
        return package_path
    if repo_path.is_file():
        return repo_path
    return package_path


def _cuda_module() -> Any:
    """尝试导入 Cython 扩展 ``pyqcd.einsum.cuda.einsum``。

    返回
    ----
    module | None:
        扩展模块对象；未构建/加载失败（``ImportError``/``OSError``）时返回
        ``None``。
    """
    try:
        from .cuda import einsum as compiled
    except (ImportError, OSError):
        return None
    return compiled


def _cuda_entry(name: str = "applyPlanQcd") -> Any:
    """取 Cython 扩展上的指定原生入口（缺省 ``applyPlanQcd``）。

    参数
    ----
    name:
        扩展模块导出的函数名；不存在时返回 ``None``。

    返回
    ----
    Any:
        可调用入口或 ``None``（扩展不可用或未导出该符号）。
    """
    compiled = _cuda_module()
    return None if compiled is None else getattr(compiled, name, None)


def _cuda_archive_ready() -> bool:
    """检查 ctypes CUDA 拓扑归档是否就绪（可加载且导出拓扑入口）。

    返回
    ----
    bool:
        ``topology_binding_report(_cuda_library_path()).get("status") == "ready"``
        时为 ``True``；任何异常都吞掉返回 ``False``（诊断用，不抛错）。
    """
    try:
        from .cuda._program import topology_binding_report

        return topology_binding_report(_cuda_library_path()).get("status") == "ready"
    except Exception:  # noqa: BLE001 - build_info is diagnostic and must not raise
        return False


def _kupl_entry(name: str = "applyPlanQcd") -> Any:
    """取 KUPL 原生入口；库不可用/缺符号时返回 ``None``。

    参数
    ----
    name:
        入口名；按约定只区分 ``"applyPlanQcd"``（规划入口
        ``kupl.load_plan()``）与其它名字（下游返回
        ``kupl.load_contract()``）。

    返回
    ----
    Any:
        ctypes 函数对象或 ``None``（捕获 :class:`NativeUnavailable`）。
    """
    from .kupl import einsum as kupl

    try:
        return kupl.load_plan() if name == "applyPlanQcd" else kupl.load_contract()
    except NativeUnavailable:
        return None


def _order() -> tuple[str, ...]:
    """返回本次尝试的原生后端优先级顺序。

    返回
    ----
    tuple[str, ...]:
        环境变量要求 ``auto`` 时返回 ``("cuda", "kupl")``（CUDA 优先，
        不可用再 KUPL）；显式要求 ``cuda`` 或 ``kupl`` 时只返回该名字。
    """
    requested = requested_backend()
    return ("cuda", "kupl") if requested == "auto" else (requested,)


def library_path(backend: str | None = None) -> Path:
    """返回指定后端会加载的动态库路径（用于诊断/打印）。

    参数
    ----
    backend:
        可选后端名（``"cuda"``/``"kupl"``/``"auto"``）；``None`` 时使用
        :func:`requested_backend`。

    返回
    ----
    Path:
        ``auto`` 时会先判断 CUDA：若 Cython 入口存在或 ctypes 归档就绪则
        返回 :func:`_cuda_library_path`，否则返回 KUPL 库路径；显式
        ``"cuda"`` 直接返回 :func:`_cuda_library_path`；其余名字一律查
        ``kupl.einsum.library_path()``。
    """
    name = backend or requested_backend()
    if name == "auto":
        name = "cuda" if (_cuda_entry() is not None or _cuda_archive_ready()) else "kupl"
    if name == "cuda":
        return _cuda_library_path()
    from .kupl import einsum as kupl

    return kupl.library_path()


def backend_name() -> str:
    """探测当前实际可用的原生后端名。

    返回
    ----
    str:
        ``"cuda"``（Cython 扩展导出 ``applyPlanQcd``，或 ctypes 拓扑归档
        ready）、``"kupl"``（KUPL 入口可加载）或 ``"python"``（均不可用）。

    备注
    ----
    按 :func:`_order` 顺序探测；``auto`` 下先查 CUDA 再查 KUPL。探测只做
    导入/加载尝试，不做数值验证。
    """
    for name in _order():
        entry = _cuda_entry() if name == "cuda" else _kupl_entry()
        if entry is not None:
            return name
        if name == "cuda" and _cuda_archive_ready():
            return name
    return "python"


def available() -> bool:
    """是否存在任一可用的原生后端（``backend_name() != "python"``）。"""
    return backend_name() != "python"


def plan(inputs, output, sizes, planner_id=0, memory_limit=None):
    """用首个可用原生后端规划收缩路径。

    参数
    ----
    inputs:
        各输入操作数的下标序列（元素可为标签序列；映射/列表形态由
        ``kupl._plan_with`` 归一）。
    output:
        输出下标序列。
    sizes:
        标签 -> 轴长映射，或按符号密集编号排列的尺寸序列。
    planner_id:
        原生规划器编号（``0`` greedy、``1`` optimal、``2`` dp、``3`` branch，
        对应 ABI 约定）。
    memory_limit:
        中间体元素数上限；``None``/``-1`` 表示无限制（编码进 params）。

    返回
    ----
    tuple | None:
        ``kupl._plan_with`` 的返回值 ``(path, opt_cost, largest_intermediate)``
        （path 为每步位置元组序列）；所有候选后端都不可用或规划失败时返回
        ``None``（不抛异常，调用方回落纯 Python 规划器）。

    备注
    ----
    借道 ``kupl._plan_with`` 作为通用 ctypes/Cython 入口调用器：它对 CUDA
    Cython 入口与 KUPL ctypes 入口使用同一套 ABI 编组逻辑。
    """
    from .kupl import einsum as kupl

    for name in _order():
        entry = _cuda_entry() if name == "cuda" else _kupl_entry()
        if entry is None:
            continue
        result = kupl._plan_with(
            entry, inputs, output, sizes, planner_id, memory_limit)
        if result is not None:
            return result
    return None


def execute(plan_data, arrays, out=None, backend: str = "auto"):
    """执行一个已编码的原生执行计划（version-2 bytes）。

    参数
    ----
    plan_data:
        执行计划字节串或整数数组（见 :mod:`._native_plan`）。
    arrays:
        与计划输入顺序一致的数组序列。
    out:
        可选输出缓冲区；写入语义由具体后端实现。
    backend:
        目标后端：``"auto"``（跟随 :func:`requested_backend`）、``"cuda"``、
        ``"kupl"``，以及别名 ``"numpy"``/``"cpu"`` → ``"kupl"``、
        ``"cupy"``/``"gpu"`` → ``"cuda"``。

    返回
    ----
    Any:
        收缩结果数组。

    异常
    ------
    ValueError:
        ``backend`` 归一后不是 ``"auto"``/``"cuda"``/``"kupl"``。
    NativeUnavailable:
        显式指定 ``cuda``（或环境请求 ``cuda``）但 CUDA ``contract_plan``
        入口不可用，或 KUPL 执行失败时抛出。

    分派行为
    --------
    归一后若为 ``auto``/``cuda``：先尝试 Cython 扩展模块的 ``contract_plan``
    属性，存在则直接调用并返回；若它不存在且 ``selection == "cuda"`` 或环境
    变量请求 ``cuda``，抛 ``NativeUnavailable``；否则（``auto`` 且 CUDA 不可用）
    继续走 KUPL 的 ``kupl.execute``。``kupl`` 分支直接走 KUPL。
    """
    backend = str(backend).lower()
    if backend in {"numpy", "cpu"}:
        backend = "kupl"
    elif backend in {"cupy", "gpu"}:
        backend = "cuda"
    selection = requested_backend() if backend == "auto" else backend
    if selection not in (*_BACKENDS, "auto"):
        raise ValueError(f"unknown einsum backend: {selection!r}")
    if selection in ("auto", "cuda"):
        compiled = _cuda_module()
        contract_plan_entry = (
            None if compiled is None else getattr(compiled, "contract_plan", None)
        )
        if contract_plan_entry is not None:
            return contract_plan_entry(plan_data, arrays, out=out)
        if selection == "cuda" or requested_backend() == "cuda":
            raise NativeUnavailable("CUDA einsum contract_plan is unavailable")

    from .kupl import einsum as kupl

    return kupl.execute(plan_data, arrays, out=out)


def compile(plan_data, backend: str = "auto"):
    """为固定执行计划构造可复用的原生程序（当前仅 KUPL 实现）。

    参数
    ----
    plan_data:
        执行计划字节串/数组；会被 ``kupl.compile_program`` 校验并缓存。
    backend:
        目标后端，别名归一规则同 :func:`execute`。

    返回
    ----
    Any:
        ``kupl.einsum.KuplProgram`` 实例（可调用 ``program(arrays, out=...)``，
        内部缓存编译上下文与线程局部指针表）。

    异常
    ------
    ValueError:
        未知后端名。
    NativeUnavailable:
        ``selection == "cuda"``（当前无 CUDA 编译入口）；或 ``selection`` 为
        ``"kupl"`` 且 KUPL 编译/加载失败（会重新抛出）；或 ``"auto"`` 且
        KUPL 不可用（跳过异常后落入末尾统一抛出）。

    备注
    ----
    仅当 ``selection in ("auto", "kupl")`` 时尝试 KUPL；成功后即返回，不再
    看 CUDA。当前实现**从不**调用 CUDA 的编译入口。
    """
    backend = str(backend).lower()
    if backend in {"numpy", "cpu"}:
        backend = "kupl"
    elif backend in {"cupy", "gpu"}:
        backend = "cuda"
    selection = requested_backend() if backend == "auto" else backend
    if selection in ("auto", "kupl"):
        from .kupl import einsum as kupl

        try:
            return kupl.compile_program(plan_data, backend="numpy")
        except NativeUnavailable:
            # 只有显式要求 kupl 时才把原始加载错误抛给调用方；auto 继续落到末尾。
            if selection == "kupl":
                raise
    raise NativeUnavailable(f"native einsum compiler is unavailable for {selection!r}")


def build_info() -> dict[str, Any]:
    """汇总当前构建与运行环境的可查询标识。

    返回
    ----
    dict[str, Any]:
        * ``backend``：:func:`backend_name` 结果（``cuda``/``kupl``/``python``）；
        * ``native_available``：``backend != "python"``；
        * ``array_backend``：``pyqcd.tools._backend.get_backend_name()`` 的
          当前值，查询失败时 ``"unknown"``；
        * ``native_library``：:func:`library_path` 的字符串路径；
        * ``build_config``：:func:`_build_config` 的 JSON 字典。

    备注
    ----
    诊断/报告入口，任何子查询失败都不向外抛异常（数组后端查询被 try/except
    包住；库路径/后端探测本身按不可用返回默认值处理）。
    """
    backend = backend_name()
    path = str(library_path())
    try:
        from ..tools._backend import get_backend_name

        array_backend = get_backend_name()
    except Exception:  # noqa: BLE001 - 诊断信息，绝不抛错
        array_backend = 'unknown'
    return {
        'backend': backend,
        'native_available': backend != 'python',
        'array_backend': array_backend,
        'native_library': path,
        'build_config': _build_config(),
    }
