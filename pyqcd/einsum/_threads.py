"""原生后端的默认线程配置（OpenMP / BLAS 线程数与动态库偏好）。

定位与职责
----------
KUPL 后端有两层并行：库内部 OpenMP 循环（``libgomp``）与动态加载的 BLAS
（``libopenblas``）。若都不设，两者默认都取"全部逻辑核"，在超线程笔记本上
会变成 8 个 OpenMP 线程 *同时* 配 8 个 BLAS 线程——实测比调好的档位慢 3–6 倍。
本模块挑选一个平衡的默认档，把它推入**已加载**的运行时，并在用户显式设置时
主动让位。

两个内置档位（小机器上 kernel 与 BLAS 路径偏好相反，因此分两档）
--------------------------------------------------------------
====================  =========  =========  =============
profile               OMP        BLAS       tuned for
====================  =========  =========  =============
``kernel``            cores      2          topology / step-table kernels
``generic``           cores//2   4          plain GEMM chains and packing
====================  =========  =========  =============

具体公式见 :func:`profiles`（上限分别 8 / 4）。``contract()`` 每次调用按
是否命中特化形状选择档位，仅在档位变化时真正触碰运行时。

缓存与刷新
----------
"每次调用的决策"是缓存的：机器拓扑（:func:`physical_cores` 读
``/proc/cpuinfo``）与环境判定（disabled / pinned）每进程只算一次并复用。
运行期修改 ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` /
``PYQCD_EINSUM_THREADS`` 很少见，因此**不会**轮询；改完请调用
:func:`invalidate`（:func:`apply` 的 ``force=True`` 与 :func:`reset` 会代劳）
丢弃快照。注意 :func:`resolve` 是**无缓存**的直接读环境接口，与
``apply`` 路径不同。

优先级（高者胜）
----------------
1. ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS``（标准变量）
2. ``PYQCD_EINSUM_OMP_THREADS`` / ``PYQCD_EINSUM_BLAS_THREADS``
3. auto: ``OMP = min(physical_cores, 8)``, ``BLAS = clamp(physical_cores // 2, 1, 4)``
4. ``PYQCD_EINSUM_THREADS=off`` 完全禁用自动配置

实测（4 物理核 / 8 线程笔记本，KUPL 后端，``pyqcd 0.1.14``）：

===========  ===========  ==========  =============
OMP threads  BLAS threads  GEMM 700²   topology
===========  ===========  ==========  =============
unset        unset        27.3 ms     2.1 ms
1            4            4.3 ms      3.7 ms
4            2            **5.8 ms**  **1.1 ms**
4            8            27.5 ms     2.7 ms
===========  ===========  ==========  =============

核心公开 API
------------
* :func:`resolve` —— 纯解析：返回 ``(omp, blas, source)``，每次读当前环境。
* :func:`profiles` —— 返回本机 ``{"kernel": (omp, blas), "generic": (omp, blas)}``。
* :func:`physical_cores` —— 物理核数（带可移植回退）。
* :func:`apply` / :func:`apply_profile` —— 应用档位（重复调用廉价；可 force）。
* :func:`current` / :func:`describe` —— 查看当前状态/一行摘要。
* :func:`invalidate` / :func:`reset` —— 丢弃缓存/恢复未应用状态（测试辅助）。
* :func:`ensure_runtime` —— 原生库延迟加载后重试推送（最多 3 次尝试）。
* 环境变量常量：:data:`DISABLE_ENV` / :data:`OMP_ENV` / :data:`BLAS_ENV` /
  :data:`CBLAS_ENV` / :data:`STANDARD_OMP_ENV` / :data:`STANDARD_BLAS_ENV`。

数据流与副作用
--------------
:func:`apply` 先经 :func:`_env` 取（缓存的）环境快照 :class:`_Env`，用
:func:`_resolve` 算三值；若两值皆 ``None`` 直接记录"untouched"。否则：

1. :func:`_configure_cblas_library` 可能把 ``PYQCD_EINSUM_CBLAS_LIB`` 指向
   NumPy wheel 自带的 OpenBLAS（KUPL 加载器优先读它）；
2. :func:`_set_runtime_threads` 直接 ``ctypes.CDLL`` 已映射的 ``libgomp`` /
   ``libopenblas`` 并调用其 set_num_threads 符号；
3. 若标准变量未被用户显式设置，则把值写入 ``os.environ`` 的
   ``OMP_NUM_THREADS``/``OPENBLAS_NUM_THREADS``（供延迟 dlopen 的库在初始化
   时读取），并记录进 ``_state["exported_env"]`` 以免下次误判为用户设置。

约定与边界
----------
* 只支持 Linux 风格的 ``/proc`` 自省（``/proc/cpuinfo``、``/proc/self/maps``）；
  文件缺失/无权限时静默走回退（``os.cpu_count()`` 等），不抛错；
* 不链接/不 import ``libgomp`` 或 BLAS，只对进程中**已经映射**的库做 ctypes
  调用；推送失败（符号缺失、无权限）静默跳过，绝不影响数值结果；
* ``_state`` 是模块级可变字典；所有 ``apply``/``current``/``ensure_runtime``
  返回 ``dict(_state)`` 浅拷贝，调用方改它不会影响内部状态；
* 探测/应用过程有全局变量写入（``_state``、``_env_snapshot`` 等），未加锁；
  预期使用模式是导入期单线程或测试串行重置；
* 用户设置的标准变量（``OMP_NUM_THREADS``/``OPENBLAS_NUM_THREADS``）即使值
  与自动档相同也会被视为"显式固定"，自动档随后让位（:func:`apply_profile`
  在检测到 pinned 时完全不动状态）；
* ``PYQCD_EINSUM_THREADS`` 的禁用值集合为 ``{"0","off","no","false","none"}``
  （去空白、小写）；空串/未设置视为未禁用；
* ``PYQCD_EINSUM_OMP_THREADS`` / ``PYQCD_EINSUM_BLAS_THREADS`` 只接受正整数，
  非数字或 ≤0 视为未设置；
* ``_state`` 里若导出了环境变量，``_explicit`` 会比对 ``exported_env`` 忽略
  自己写入的值，保证档位切换时仍按"用户是否显式设置"判断。

最小示例（仅文档）
------------------
>>> from pyqcd.einsum import _threads
>>> set(_threads.profiles()) == {"kernel", "generic"}
True
>>> omp, blas, source = _threads.resolve("kernel")
>>> omp is None or omp >= 1
True
>>> _threads.physical_cores() >= 1
True
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import NamedTuple

#: 总开关：取值 ``0/off/no/false/none`` 时禁用自动线程配置（不碰环境与运行时）。
DISABLE_ENV = "PYQCD_EINSUM_THREADS"
#: OpenMP 线程数显式覆盖（低于标准 ``OMP_NUM_THREADS`` 的优先级）。
OMP_ENV = "PYQCD_EINSUM_OMP_THREADS"
#: BLAS 线程数显式覆盖（低于标准 ``OPENBLAS_NUM_THREADS`` 的优先级）。
BLAS_ENV = "PYQCD_EINSUM_BLAS_THREADS"
#: 指定 KUPL 加载器优先 dlopen 的 CBLAS 库路径（自动探测 NumPy wheel 时写入）。
CBLAS_ENV = "PYQCD_EINSUM_CBLAS_LIB"
#: 标准 OpenMP 线程环境变量（用户设置优先级最高，也用于导出给延迟加载的库）。
STANDARD_OMP_ENV = "OMP_NUM_THREADS"
#: 标准 OpenBLAS 线程环境变量。
STANDARD_BLAS_ENV = "OPENBLAS_NUM_THREADS"

_MAX_OMP = 8
_MAX_BLAS = 4

#: 最近一次 apply 的状态快照（含 applied/omp/blas/source/runtime_applied/
#: exported_env 以及可选的 profile/cblas_library/blas_symbol/runtime_attempts）。
_state: dict[str, object] = {"applied": False, "omp": None, "blas": None,
                             "source": "not applied",
                             "runtime_applied": [], "exported_env": {}}
#: ensure_runtime 的收敛标志：True 后不再重试（成功或尝试次数用尽）。
_runtime_complete = False


class _Env(NamedTuple):
    """进程生命周期内的环境判定快照（:func:`_detect_env` 的返回值）。

    字段
    ----
    disabled:
        ``PYQCD_EINSUM_THREADS`` 是否显式关闭自动配置。
    pinned:
        环境变量是否固定了线程数。``None`` 表示完全未固定；否则为
        ``(omp_or_None, blas_or_None)``（可能只有一侧被固定，另一侧仍走档位
        默认）。
    source:
        导致 pinned 的来源说明：``"standard environment"``（标准变量）或
        具体覆盖变量名（``PYQCD_EINSUM_OMP_THREADS`` / ``..._BLAS_THREADS``）。
    standard_omp:
        标准 ``OMP_NUM_THREADS`` 的解析结果（``None`` 表示未设/非法）；用于
        判断是否要导出环境变量（标准变量已设则不覆盖）。
    standard_blas:
        标准 ``OPENBLAS_NUM_THREADS`` 的解析结果。
    """

    disabled: bool
    pinned: tuple[int | None, int | None] | None
    source: str
    standard_omp: int | None
    standard_blas: int | None


#: 以下四个缓存由 :func:`invalidate` 清零；`_generation` 单调递增用于
#: 判断 `_state` 是否与当前快照世代一致。
_env_snapshot: _Env | None = None
_cores: int | None = None
_profiles: dict[str, tuple[int, int]] | None = None
_generation = 0                          # bumped by invalidate()
_applied_generation = -1                 # generation _state was computed from


def invalidate() -> None:
    """丢弃环境/拓扑/档位缓存并推进快照世代。

    调用时机：运行期修改 ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` /
    ``PYQCD_EINSUM_THREADS`` 之后。快照本应每进程只计算一次，不刷新就永远
    读旧值。下一次 :func:`apply_profile` / :func:`apply` 会重新解析并重新
    推送线程数到运行时。

    行为：把 ``_env_snapshot`` / ``_cores`` / ``_profiles`` 置 ``None``，
    ``_generation += 1``（使 ``_settled`` 判定失效）。**不重置** ``_state``、
    ``_runtime_complete``，也不撤销已经写进运行时/环境的值。
    """
    global _env_snapshot, _cores, _profiles, _generation
    _env_snapshot = None
    _cores = None
    _profiles = None
    _generation += 1


def _detect_cores() -> int:
    """从 ``/proc/cpuinfo`` 推断物理核数（带可移植回退）。

    返回
    ----
    int:
        物理核数（≥1）。解析规则：

        1. 读取 ``/proc/cpuinfo``（失败按空文本处理）；
        2. 记录首个 ``cpu cores`` 行的值（每插槽核数）与 ``physical id`` 的
           不同取值集合（插槽数）；
        3. 两者都有 → ``max(cores_per_socket * len(sockets), 1)``；
        4. 只有 ``cpu cores`` → 直接返回该值；
        5. 都读不到 → 取 ``os.cpu_count() or 1``：若 >1 返回其一半（把超线程
           逻辑核折半估算物理核），否则 1。

    备注
    ----
    不识别 hybrid 架构大小核，也不使用 ``lscpu``/sysfs；对容器/cgroup 限额
    无感知（与 ``os.cpu_count`` 一致）。
    """
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        text = ""
    cores_per_socket = 0
    sockets = set()
    for line in text.splitlines():
        if line.startswith("cpu cores") and not cores_per_socket:
            cores_per_socket = int(line.split(":", 1)[1])
        elif line.startswith("physical id"):
            sockets.add(line.split(":", 1)[1].strip())
    if cores_per_socket and sockets:
        return max(cores_per_socket * len(sockets), 1)
    if cores_per_socket:
        return cores_per_socket
    detected = os.cpu_count() or 1
    # 无 /proc 信息时把逻辑核数折半当物理核（超线程常见 2x），至少 1。
    return max(detected // 2, 1) if detected > 1 else 1


def physical_cores() -> int:
    """返回缓存的物理核数（首次调用经 :func:`_detect_cores` 探测）。"""
    global _cores
    if _cores is None:
        _cores = _detect_cores()
    return _cores


def _explicit(name: str) -> int | None:
    """解析一个线程数环境变量；未设置/非法/自己导出的值返回 ``None``。

    参数
    ----
    name:
        环境变量名。

    返回
    ----
    int | None:
        正的整数值；以下情况返回 ``None``：变量不存在/空白；值等于
        ``_state["exported_env"][name]``（那是本模块 :func:`apply` 自己写入的，
        不算用户设置）；无法解析为整数；解析值 ≤0。

    备注
    ----
    非数字值被静默视为未设置（不报错），避免环境里残留的无关字符串让导入期
    配置失败。
    """
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    exported = (_state.get("exported_env") or {}).get(name)
    if exported is not None and value.strip() == exported:
        return None                      # 我们自己写的，不算用户设置
    try:
        threads = int(value.strip())
    except ValueError:
        return None
    return threads if threads > 0 else None


def _detect_env() -> _Env:
    """读取当前环境变量并构造 :class:`_Env` 快照（不写任何状态）。

    解析顺序与优先级（见模块文档）：

    1. 标准 ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS``；
    2. 若对应侧仍未设置，读 ``PYQCD_EINSUM_OMP_THREADS`` /
       ``PYQCD_EINSUM_BLAS_THREADS``；
    3. 任一侧有值即视为 pinned，``source`` 记录来源（标准变量优先显示
       ``"standard environment"``）；
    4. ``PYQCD_EINSUM_THREADS`` 决定 ``disabled``。

    返回
    ----
    _Env:
        完整快照；``standard_omp``/``standard_blas`` 只记录标准变量值，用于
        决定是否可安全导出/覆盖环境。
    """
    omp = _explicit(STANDARD_OMP_ENV)
    blas = _explicit(STANDARD_BLAS_ENV)
    source = "standard environment" if (omp is not None or blas is not None) else ""
    standard_omp, standard_blas = omp, blas
    if omp is None:
        omp = _explicit(OMP_ENV)
        if omp is not None:
            source = source or OMP_ENV
    if blas is None:
        blas = _explicit(BLAS_ENV)
        if blas is not None:
            source = source or BLAS_ENV
    # 只有一侧固定也记为 pinned（元素保留 None 表示该侧继续用档位默认）。
    pinned = None if omp is None and blas is None else (omp, blas)
    return _Env(
        disabled=os.environ.get(DISABLE_ENV, "").strip().lower()
        in {"0", "off", "no", "false", "none"},
        pinned=pinned,
        source=source if pinned is not None else "",
        standard_omp=standard_omp,
        standard_blas=standard_blas,
    )


def _env() -> _Env:
    """返回缓存的 :class:`_Env` 快照；首次调用计算并存入模块状态。

    说明：缓存后运行期改环境变量不会自动生效，需 :func:`invalidate`。
    """
    global _env_snapshot
    cached = _env_snapshot
    if cached is None:
        cached = _env_snapshot = _detect_env()
    return cached


def profiles() -> dict[str, tuple[int, int]]:
    """返回本机两档 ``{name: (omp, blas)}`` 线程配置。

    返回
    ----
    dict[str, tuple[int, int]]:
        ``{"kernel": (min(cores, 8), clamp(cores//2, 1, 4)),
        "generic": (clamp(cores//2, 1, 8), clamp(cores, 2, 4))}``；其中
        ``cores = max(physical_cores(), 1)``。每次返回字典浅拷贝，调用方修改
        不会污染缓存。

    备注
    ----
    计算结果缓存在 ``_profiles``；:func:`invalidate` 后重新按物理核数计算。
    """
    global _profiles
    cached = _profiles
    if cached is None:
        cores = max(physical_cores(), 1)
        kernel_omp = min(cores, _MAX_OMP)
        kernel_blas = min(max(cores // 2, 1), _MAX_BLAS)
        generic_omp = min(max(cores // 2, 1), _MAX_OMP)
        generic_blas = min(max(cores, 2), _MAX_BLAS)
        cached = _profiles = {"kernel": (kernel_omp, kernel_blas),
                              "generic": (generic_omp, generic_blas)}
    return dict(cached)


def _resolve(profile: str, snapshot: _Env) -> tuple[int | None, int | None, str]:
    """纯函数：根据环境快照与档位算出 ``(omp, blas, source)``。

    参数
    ----
    profile:
        档位名（``"kernel"`` 或 ``"generic"``）；未知名字回退到 ``kernel`` 表项。
    snapshot:
        已解析的 :class:`_Env`（不访问环境变量）。

    返回
    ----
    tuple[int | None, int | None, str]:
        ``(omp 线程数, blas 线程数, 来源说明)``。disabled 时前两项均为
        ``None``、来源形如 ``"disabled by PYQCD_EINSUM_THREADS"``；未 pinned
        时使用档位默认并说明 ``"auto <profile> (<cores> physical cores)"``；
        pinned 时逐侧覆盖默认值，来源取 ``snapshot.source``。
    """
    if snapshot.disabled:
        return None, None, f"disabled by {DISABLE_ENV}"
    table = profiles()
    omp, blas = table.get(profile, table["kernel"])
    if snapshot.pinned is None:
        cores = max(physical_cores(), 1)
        return omp, blas, f"auto {profile} ({cores} physical cores)"
    pinned_omp, pinned_blas = snapshot.pinned
    return (pinned_omp if pinned_omp is not None else omp,
            pinned_blas if pinned_blas is not None else blas,
            snapshot.source)


def resolve(profile: str = "kernel") -> tuple[int | None, int | None, str]:
    """解析指定档位的线程配置（**每次实时读取环境**，不经过缓存）。

    参数
    ----
    profile:
        档位名（缺省 ``"kernel"``）。

    返回
    ----
    tuple[int | None, int | None, str]:
        与 :func:`_resolve` 相同；这里传入的是新读的 :func:`_detect_env`
        快照（因此能看到运行期环境改动，无需 invalidate）。

    备注
    ----
    与 :func:`apply`/`apply_profile` 使用缓存 ``_env()`` 的行为不同：本函数
    适合审计/测试"当前环境会解析成什么"，不产生任何副作用。
    """
    return _resolve(profile, _detect_env())


def _loaded_libraries() -> dict[str, str]:
    """扫描 ``/proc/self/maps``，找出已映射的 BLAS 与 GOMP 动态库路径。

    返回
    ----
    dict[str, str]:
        ``{"blas": path, "gomp": path}`` 的子集；只记录首次遇到的路径。
        读取失败返回空字典。

    备注
    ----
    只看含 ``".so"`` 的行并取行末路径；路径同时含 ``blas`` 与 ``gomp`` 时
    优先记作 ``blas``（``elif``）；``blas`` 匹配大小写不敏感，``gomp`` 同样
    对整行小写后判断（注意实际判断用 ``lowered`` 是否含，而两处都检查
    ``lowered``）。
    """
    found: dict[str, str] = {}
    try:
        lines = Path("/proc/self/maps").read_text().splitlines()
    except OSError:
        return found
    for line in lines:
        if ".so" not in line:
            continue
        path = line.split()[-1]
        lowered = path.lower()
        if "blas" in lowered and "blas" not in found:
            found["blas"] = path
        elif "gomp" in lowered and "gomp" not in found:
            found["gomp"] = path
    return found


def _configure_cblas_library() -> str | None:
    """优先选择 NumPy 自带的动态架构 OpenBLAS，供 KUPL 加载器 dlopen。

    许多 HPC 镜像暴露一个通用的单线程系统 OpenBLAS，而 NumPy 自带 wheel-local
    构建快得多。原生 KUPL 加载器在 ``dlopen`` 前读取 ``PYQCD_EINSUM_CBLAS_LIB``；
    用户显式给值永远优先。

    选择顺序与副作用
    ----------------
    1. 环境变量 ``PYQCD_EINSUM_CBLAS_LIB`` 非空 → 记入 ``_state`` 并返回；
    2. 导入 numpy 定位其包目录，在相邻 ``numpy.libs`` 目录 ``glob
       "*openblas*.so"``，取排序后第一个 → 写入环境变量 ``CBLAS_ENV`` 与
       ``_state["cblas_library"]`` 并返回；
    3. 否则查 :func:`_loaded_libraries` 的 ``"blas"``，若路径含 ``"openblas"``
       （大小写不敏感）→ 记入 ``_state`` 并返回；
    4. 都不满足返回 ``None``（不写环境）。

    返回
    ----
    str | None:
        选中（或沿用）的 CBLAS 动态库路径；无候选为 ``None``。

    备注
    ----
    步骤 2 会**修改进程环境变量**（供后续延迟加载的 KUPL 库读取）；步骤 1/3
    只记录状态。numpy 导入失败被静默吞掉（返回 ``None``）。
    """
    explicit = os.environ.get(CBLAS_ENV, "").strip()
    if explicit:
        _state["cblas_library"] = explicit
        return explicit
    try:
        import numpy
    except ImportError:
        return None
    package = Path(numpy.__file__).resolve().parent
    candidates = sorted((package.parent / "numpy.libs").glob("*openblas*.so"))
    if candidates:
        selected = str(candidates[0])
        os.environ[CBLAS_ENV] = selected
        _state["cblas_library"] = selected
        return selected
    loaded = _loaded_libraries().get("blas")
    if loaded and "openblas" in loaded.lower():
        _state["cblas_library"] = loaded
        return loaded
    return None


def _set_runtime_threads(omp: int | None, blas: int | None,
                         respect_standard: bool) -> list[str]:
    """把线程数推入已加载的 libgomp / OpenBLAS 运行时；返回成功项目名。

    参数
    ----
    omp:
        OpenMP 线程数；``None`` 跳过。
    blas:
        BLAS 线程数；``None`` 跳过。
    respect_standard:
        用户是否显式设置了标准 ``OMP_NUM_THREADS``；为真时**不**调用
        ``omp_set_num_threads``（让 GOMP 按标准变量自行初始化），但 BLAS 侧
        仍会按 ``blas`` 尝试设置。

    返回
    ----
    list[str]:
        成功推送的运行时名列表（可含 ``"gomp"``、``"blas"``）；失败/库未加载
        则对应项不出现。

    行为细节
    --------
    * 经 :func:`_loaded_libraries` 找库路径，用 ``ctypes.CDLL(path)`` 取得
      已加载库句柄（不触发新加载）；
    * GOMP 调用 ``omp_set_num_threads(c_int(omp))``；仅捕获
      ``(OSError, AttributeError)``；
    * BLAS 依次尝试符号名 ``openblas_set_num_threads``、
      ``openblas_set_num_threads64_``、``scipy_openblas_set_num_threads``、
      ``scipy_openblas_set_num_threads64_``、
      ``scipy_openblas_set_num_threads_64_``、``scipy_goto_set_num_threads64_``
      （不同发行版/wheel 导出名不同）；找到第一个可调用且调用不抛
      ``(TypeError, ValueError)`` 的符号即成功，并记下
      ``_state["blas_symbol"]``。
    """
    applied: list[str] = []
    libraries = _loaded_libraries()
    if omp is not None and not respect_standard and "gomp" in libraries:
        try:
            gomp = ctypes.CDLL(libraries["gomp"])
            gomp.omp_set_num_threads(ctypes.c_int(int(omp)))
            applied.append("gomp")
        except (OSError, AttributeError):
            pass
    if blas is not None and "blas" in libraries:
        try:
            handle = ctypes.CDLL(libraries["blas"])
        except OSError:
            handle = None
        if handle is not None:
            # 不同发行版的 OpenBLAS 导出名不同：conda/系统库用 openblas_*，
            # numpy/scipy 的 wheel 用 scipy_openblas*（见 numpy.libs/*.so）。
            for symbol in ("openblas_set_num_threads",
                           "openblas_set_num_threads64_",
                           "scipy_openblas_set_num_threads",
                           "scipy_openblas_set_num_threads64_",
                           "scipy_openblas_set_num_threads_64_",
                           "scipy_goto_set_num_threads64_"):
                function = getattr(handle, symbol, None)
                if function is None:
                    continue
                try:
                    function(ctypes.c_int(int(blas)))
                except (TypeError, ValueError):
                    continue
                applied.append("blas")
                _state["blas_symbol"] = symbol
                break
    return applied


def _settled(profile: str) -> bool:
    """判断 ``_state`` 是否已是当前世代下对 ``profile`` 的已应用结果。

    返回
    ----
    bool:
        ``applied`` 为真、记录档位等于 ``profile``、且
        ``_applied_generation == _generation``（期间未 invalidate）时为
        ``True``——此时 :func:`apply_profile` 可以走最快路径直接返回。
    """
    return (_state.get("applied") is True
            and _state.get("profile") == profile
            and _applied_generation == _generation)


def apply(profile: str = "kernel", force: bool = False) -> dict[str, object]:
    """应用一个线程档位并返回应用后的状态快照。

    参数
    ----
    profile:
        档位名（``"kernel"`` 缺省 / ``"generic"``；未知回退 kernel 配置）。
    force:
        为真时先调用 :func:`invalidate` 丢弃环境/拓扑快照并强制重新解析、
        重新推送；为假且 :func:`_settled` 成立时直接返回当前状态（廉价）。

    返回
    ----
    dict[str, object]:
        ``_state`` 的浅拷贝（含 ``applied``/``profile``/``omp``/``blas``/
        ``source``/``runtime_applied``/``exported_env`` 等）。

    副作用
    ------
    * 若解析结果 omp/blas 均为 ``None``（disabled 或极端 pinned? 实际上
      pinned 至少有一侧非 None；disabled 时为 None）：只更新状态为未触碰，
      不写环境、不调运行时；
    * 否则调用 :func:`_configure_cblas_library` 与 :func:`_set_runtime_threads`；
      在用户未显式设置标准变量的情况下，把 omp/blas 分别写入环境变量
      ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS``（并登记到
      ``exported_env``），使延迟 dlopen 的库初始化时读到正确值。

    备注
    ----
    写入导出环境发生在运行时推送之后；被本模块导出的值下次会被
    :func:`_explicit` 识别为"自己写的"从而不当作 pinned。
    """
    global _applied_generation
    if force:
        invalidate()
    elif _settled(profile):
        return dict(_state)
    snapshot = _env()
    omp, blas, source = _resolve(profile, snapshot)
    if omp is None and blas is None:
        _state.update({"applied": True, "profile": profile, "omp": None,
                       "blas": None, "source": source,
                       "runtime_applied": []})
        _applied_generation = _generation
        return dict(_state)

    explicit_omp = snapshot.standard_omp is not None
    explicit_blas = snapshot.standard_blas is not None
    _configure_cblas_library()
    applied = _set_runtime_threads(omp, blas, respect_standard=explicit_omp)

    # 同时导出到标准变量：GOMP 在**加载时**读 OMP_NUM_THREADS，而我们的原生库
    # 是延迟 dlopen 的，导出后它初始化时就能拿到正确值（运行时 API 只对已加载的库有效）。
    # 记录在 _state["exported_env"]，_explicit() 会忽略这些值，档位切换不会失效。
    exported = dict(_state.get("exported_env") or {})
    if not explicit_omp and omp is not None:
        os.environ[STANDARD_OMP_ENV] = str(omp)
        exported[STANDARD_OMP_ENV] = str(omp)
    if not explicit_blas and blas is not None:
        os.environ[STANDARD_BLAS_ENV] = str(blas)
        exported[STANDARD_BLAS_ENV] = str(blas)
    _state["exported_env"] = exported

    _state.update({"applied": True, "profile": profile, "omp": omp, "blas": blas,
                   "source": source,
                   "runtime_applied": applied})
    _applied_generation = _generation
    return dict(_state)


def apply_profile(profile: str) -> None:
    """在未固定/未禁用且档位变化时应用 ``profile``（否则什么都不做）。

    参数
    ----
    profile:
        目标档位名（如 ``"kernel"`` / ``"generic"``）。

    行为
    ----
    * 最快路径：:func:`_settled` 为真直接返回（不读 env、不读 /proc）；
    * 取缓存环境快照 ``_env()``；若 disabled 或用户已 pinned（标准或覆盖
      变量），**直接返回**，不修改已应用状态（用户设置生效，自动档让位）；
    * 否则调用 :func:`apply`。

    备注
    ----
    ``contract()`` 每次调用按执行路径选择档位并调用本函数；即使 profiler 未
    启用，settled 检查也很便宜。
    """
    if _settled(profile):
        return                           # 最快路径：档位不变，不读 env、不读 /proc
    snapshot = _env()
    if snapshot.disabled or snapshot.pinned is not None:
        return
    apply(profile)


def current() -> dict[str, object]:
    """返回当前线程状态（尚未应用时先按缺省档位应用一次）。

    返回
    ----
    dict[str, object]:
        ``_state`` 浅拷贝。注意这不是纯查询：``applied`` 为假时会以
        ``"kernel"`` 档位调用 :func:`apply`，可能写环境变量/推 runtime。
    """
    if not _state.get("applied"):
        return apply()
    return dict(_state)


def describe() -> str:
    """返回一行人类可读的当前线程配置摘要。

    返回
    ----
    str:
        * 未配置（omp 为 ``None``，如 disabled）：``"threads: untouched
          (source)"``；
        * 已配置：``"threads: omp=<n> blas=<n> [<source>; runtime: gomp, blas]"``
          （无运行时推送时省略 ``; runtime: ...``）。
    """
    state = current()
    if state["omp"] is None:
        return f"threads: untouched ({state['source']})"
    runtimes = state.get("runtime_applied") or []
    extra = f"; runtime: {', '.join(runtimes)}" if runtimes else ""
    return (f"threads: omp={state['omp']} blas={state['blas']} "
            f"[{state['source']}{extra}]")


def reset() -> None:  # pragma: no cover - test helper
    """测试辅助：丢弃缓存并把应用状态恢复为"未应用"。

    行为：调用 :func:`invalidate`，然后把 ``_state`` 的 ``applied``/
    ``omp``/``blas``/``source`` 重置为初始值。不实际撤销已写入的环境变量/
    运行时线程数，也不清空其它历史键（如 ``profile``/``runtime_applied``/
    ``exported_env``/``blas_symbol``/``runtime_attempts``）；这些键会在下一次
    ``apply`` 时被覆盖或继续沿用（例如 ``exported_env`` 被保留以免把自己
    导出的值误判为用户设置）。
    """
    invalidate()
    _state.update({"applied": False, "omp": None, "blas": None,
                   "source": "not applied"})


def ensure_runtime() -> None:
    """在原生运行时真正加载后补推一次线程数（最多尝试 3 次）。

    背景：:func:`apply` 可能在导入期运行，此时 ``libgomp``/``libopenblas``
    还没被映射；本地原生后端在首次使用前调用本函数，避免被别的库先加载
    GOMP 时错过 OpenMP 默认值。

    行为
    ----
    1. 已收敛（``_runtime_complete``）或尚未应用/omp 为 ``None`` → 直接返回；
    2. 累计 ``_state["runtime_attempts"]``；超过 3 次则置收敛并放弃；
    3. 按 ``_env().standard_omp`` 决定是否尊重标准 OMP 变量，重新调用
       :func:`_set_runtime_threads`；
    4. 把成功项目并入 ``runtime_applied``；若所需库集合
       ``{"gomp","blas"} - runtime_applied`` 为空，或者所需库在本次
       ``/proc/self/maps`` 里都还不可见，则视为收敛（不再重试）。

    备注
    ----
    成功/未映射两种收敛条件都会置 ``_runtime_complete=True``，因此进程内只
    有前三次调用可能真正尝试推送。
    """
    global _runtime_complete
    if _runtime_complete or not _state.get("applied") or _state.get("omp") is None:
        return
    attempts = int(_state.get("runtime_attempts", 0)) + 1
    _state["runtime_attempts"] = attempts
    if attempts > 3:                     # 三次仍没成（例如库还没加载）就放弃
        _runtime_complete = True
        return
    respect = _env().standard_omp is not None
    applied = _set_runtime_threads(_state["omp"], _state["blas"],
                                   respect_standard=respect)
    if applied:
        _state["runtime_applied"] = sorted(set(list(_state.get("runtime_applied") or []) + applied))
    libraries = _loaded_libraries()
    need = {"gomp", "blas"} - set(_state.get("runtime_applied") or [])
    if not need or not (need & set(libraries)):
        _runtime_complete = True
    _state["runtime_applied"] = sorted(set(_state.get("runtime_applied") or []))
