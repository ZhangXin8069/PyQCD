"""首次调用自动 tune：配置表**没有**这次调用的行时，先测一遍再真跑。

为什么要有这一层
----------------
``_profile_cache`` 的设计是"表只有 tune 能写、普通调用只读"。于是第一次在某台
机器 / 某个形状上调用 ``contract()`` 时表里必然没有对应行，用户看到一行警告
"需要先 tune" 然后按通用路径跑——**这一次**的耗时既不是最优、也没有被记录，
下次再调用还是同一句话。用户裁定（2026-11-19）：**默认第一次调用就是"先 tune
再真实运行"**，不要让人手动补这一步。

边界（按顺序判定，任一不满足就退回"警告 + 按未命中执行"）
----------------------------------------------------------
* ``PYQCD_EINSUM_AUTOTUNE=0/false/off/no`` 关闭（解释器启动时读一次）；
* 配置表总开关关闭（``profile=False`` / ``PYQCD_EINSUM_PROFILE=0``）→ 不 tune：
  用户明确说过"别读也别写表"，替它写一张表正好相反；
* **同一个键在一个进程里只自动 tune 一次**：命中失败（跑不出可用组合）也记账，
  否则一次失败的 tune 会在每次调用上重演；
* tune 自己调用 ``contract()`` 时不会回来（``_profile_begin`` 在
  ``_tune_cache_session()`` 期间读当无命中，且子进程路线根本不读表）——这里再加
  一道保护，防止将来某条路径漏掉那两层。保护分两半：**线程本地**标记挡住
  同一线程的重入（递归），**按键集合**挡住同一键的并发重复；两者都不用全局
  布尔——那会让"另一个线程正在为**别的**键 tune"误伤成"我被跳过"。

代价与提示
----------
自动 tune 的墙钟是"整轮遍历"（CPU 上几十组、每组 ``1+warmup+rounds`` 次调用），
生产形状上可能是分钟量级。这**是用户明确要的默认行为**，所以只在 stderr 打一行
说明（含关闭方法），不弹确认、不偷偷跳过——偷偷跳过会让"默认先 tune"变成空话。

公开 API 与调用关系（速览）
--------------------------
* :func:`enabled`：读 ``PYQCD_EINSUM_AUTOTUNE``（缺省开启），同一词表解析显式值与
  环境变量。**不读任何缓存表、不导入 tune CLI**。
* :func:`run_for`：配置表未命中时由 ``_api._profile_begin`` 调用；入参是
  ``_profile_cache`` 的键映射、方程、操作数及后端/设备/dtype/language 上下文。
  返回 ``True`` 表示 tune 已跑完、调用方应重读表；所有失败都收成 ``False``，
  让本次调用按未命中路径继续。
* :func:`reset`：只给契约/测试清理进程内"已尝试/正在跑"记账，生产路径不调用。

内部保护分两层（两者都不使用全局布尔，避免不同键之间互相误伤）：

1. ``_LOCAL.active``（``threading.local``）：挡住 tune 自己内部再次调用
   ``contract()`` 的**同线程递归**；放在锁外读取，避免递归重入同一把锁。
2. ``_RUNNING`` / ``_ATTEMPTED``（按 ``_key_token`` 记键，受 ``_LOCK`` 保护）：
   挡住同键并发与同键重复失败；失败也计入 ``_ATTEMPTED``，不会每次调用重演。

最小示例::

    from pyqcd.einsum import _autotune
    if _autotune.enabled():          # 缺省 True；设 PYQCD_EINSUM_AUTOTUNE=0 关闭
        ...
    # _api 热路径通常不直接调此模块：_profile_begin 在表未命中时调用 run_for。
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any, Mapping, Sequence

__all__ = ["AUTOTUNE_ENV", "enabled", "run_for", "reset"]

#: 自动 tune 的开关（缺省**开启**；``0/false/off/no`` 关闭）。
AUTOTUNE_ENV = "PYQCD_EINSUM_AUTOTUNE"

_OFF = frozenset({"0", "false", "off", "no"})

#: ``--dtype`` 认识的四个名字（与 ``test.DTYPES`` 同集合）。键里的 dtype 来自后端
#: 原样的 ``str(dtype)``（``torch.float64`` / ``cupy.complex64``），必须先归一；
#: 归一不出来就**不**自动 tune（传下去必然在 ``np.dtype`` 上抛）。
_CLI_DTYPES = frozenset({"complex128", "complex64", "float64", "float32"})

#: 本进程里已经尝试过自动 tune 的键（成功与失败都记：失败不该每次重演）。
_ATTEMPTED: set[tuple[Any, ...]] = set()
#: 正在自动 tune 的键。**按键记而不是一个全局布尔**：两个线程同时首次调用
#: **不同**的键时，全局布尔会让第二个静默跳过（它并没有任何理由被跳过）。
_RUNNING: set[tuple[Any, ...]] = set()
#: 线程本地的递归保护：``run_tune`` 内部会再调 ``contract()``，那条路必须立刻退出。
#: 用 thread-local 而不是全局标志，理由同上——递归是"同一线程重入"，不是"全局锁"。
_LOCAL = threading.local()
_LOCK = threading.Lock()


def enabled(value: Any = None) -> bool:
    """自动 tune 是否生效（显式 ``value`` 压过环境变量；缺省读环境变量）。

    参数
    ----
    value:
        可选显式开关。为 ``None`` 时读取环境变量 ``PYQCD_EINSUM_AUTOTUNE``
        （缺省 ``"1"``）；传入任何非 ``None`` 值时忽略环境变量、按同一词表判定。

    返回
    ----
    bool
        是否启用自动 tune。字符串值去空白、转小写后只要属于
        ``{"0", "false", "off", "no"}`` 就返回 ``False``，其它字符串与非字符串
        值按真值判定。

    说明
    ----
    **字符串按同一个词表解析**，不做布尔转换：``bool("0")`` 是 ``True``，直接把
    ``"0"`` / ``"false"`` 交给布尔判定会把"关掉自动 tune"变成"强制打开"——本仓库在
    ``as_equivalence`` 上已经踩过一次同一个坑（那里的注释写着"反转开关陷阱"）。
    显式 ``value`` 与环境变量因此走**同一条** ``_OFF`` 判定。
    """
    if value is None:
        value = os.environ.get(AUTOTUNE_ENV, "1")
    if isinstance(value, str):
        return value.strip().lower() not in _OFF
    return bool(value)


def reset() -> None:
    """清空进程内"已尝试 / 正在跑"记录并复位线程本地重入标记。

    参数
    ----
    无。

    返回
    ----
    None

    说明
    ----
    只给契约/测试做进程内隔离用；生产路径不需要调用。锁内清空 ``_ATTEMPTED``
    与 ``_RUNNING``，锁外把当前线程的 ``_LOCAL.active`` 复位，二者与
    :func:`run_for` 的记账顺序一致。
    """
    with _LOCK:
        _ATTEMPTED.clear()
        _RUNNING.clear()
    _LOCAL.active = False


def _key_token(key: Mapping[str, Any]) -> tuple[Any, ...]:
    """把配置键映射压成只含五个关键字段的字符串元组，作为自动 tune 记账 token。

    参数
    ----
    key:
        ``_profile_cache`` 的键映射（可含 ``shape`` / ``dtype`` / ``device`` /
        ``equation`` / ``backend`` 等字段）。

    返回
    ----
    tuple[Any, ...]
        固定顺序的 5 元字符串元组；缺失字段按空串处理。

    说明
    ----
    全部转成 ``str`` 是为了让 token 可哈希且能直接放进 ``_ATTEMPTED`` /
    ``_RUNNING`` 集合。这里按键类型宽松处理（不抛异常），因为自动 tune 的
    保护逻辑必须在任何键形态下都能安全记账。
    """
    return tuple(str(key.get(field, "")) for field in
                 ("shape", "dtype", "device", "equation", "backend"))


def run_for(*, key: Mapping[str, Any], subscripts: str,
            operands: Sequence[Any], backend: str | None = None,
            device: str | None = None, dtype: str | None = None,
            language: str | None = None) -> bool:
    """为这个键跑一整轮 ``--tune``；返回"是否可能已经写出可用行"。

    参数
    ----
    key:
        ``_profile_cache`` 的键映射（``shape`` / ``dtype`` / ``device`` /
        ``equation`` / ``backend``）；五个字段会被压成 token 用于去重与防重入。
    subscripts:
        原 einsum 方程字符串，传透给 tune CLI。
    operands:
        本次调用操作数序列；只读取 ``.shape``，不消费数值内容。
    backend / device / dtype:
        可选覆盖文本（缺省时由 ``key`` 回退），必须能归一化成 CLI 参数。
    language:
        可选语言提示（``zh`` / ``en`` 等），传透给 tune CLI。

    返回
    ----
    bool
        返回 ``True`` 表示 tune 跑完了、调用方应**重读一次表**（tune 自己负责写
        胜出行；本函数不写表、不改调用方的任何状态）。自动 tune 被关闭、该键已
        尝试过、正在同键执行中、处于同线程递归，或 tune 内部失败/被
        ``SystemExit`` 中断时返回 ``False``。

    异常
    ----
    不抛出。所有内部异常在 :func:`_run_locked` 中收成 ``False``——自动 tune 失败
    只该退回"按未命中执行"，绝不能让一次 ``contract()`` 因为优化步骤而失败。

    说明
    ----
    "尝试过"记账发生在进入 tune 之前：即便这一轮没有产出可用行，键也会留在
    ``_ATTEMPTED`` 里，避免同一进程反复触发一次注定失败的 tune。同键并发调用
    只有一个线程进入实际 tune，其余线程直接返回 ``False``。
    """
    if not enabled():
        return False
    token = _key_token(key)
    # 递归保护先看 thread-local：``run_tune`` 内部会再调 ``contract()``，那条路必须
    # 立刻退出。放在锁外是必须的——同一线程重入时不能再抢一次同一把锁。
    if getattr(_LOCAL, "active", False):
        return False
    with _LOCK:
        if token in _RUNNING or token in _ATTEMPTED:
            return False
        _RUNNING.add(token)
        _ATTEMPTED.add(token)
    _LOCAL.active = True
    try:
        return _run_locked(key=key, subscripts=subscripts, operands=operands,
                           backend=backend, device=device, dtype=dtype,
                           language=language)
    finally:
        _LOCAL.active = False
        with _LOCK:
            _RUNNING.discard(token)


def _cli_dtype(dtype: str | None) -> str | None:
    """把键里的 dtype 文本转成 ``--dtype`` 接受的四个名字之一；转不了返回 ``None``。

    参数
    ----
    dtype:
        后端原样的 dtype 文本（例如 ``"float64"``、``"torch.float64"``）或 ``None``。

    返回
    ----
    str | None
        归一化后的四个 CLI 名之一（``complex128`` / ``complex64`` / ``float64`` /
        ``float32``）；含复合 dtype（如 ``complex128+``）或不在白名单时返回
        ``None``，调用方据此放弃自动 tune。

    键里的 dtype 来自 ``str(operand.dtype)``（见 ``_api._profile_dtype``），它按后端
    不同而不同：numpy 给 ``"float64"``、**torch 给 ``"torch.float64"``**。直接把后者
    交给 ``run_tune`` 会在 ``np.dtype(...)`` 上炸出
    ``TypeError: data type 'torch.float64' not understood``——实测就是这么暴露的
    （``release_check`` 的 docs examples 里有 torch 例子，自动 tune 因此静默失败）。

    于是这里显式去掉后端前缀，并且**只放行 CLI 认识的四个名字**：转不出来就放弃
    自动 tune（返回 ``None``），而不是把一个必然失败的 dtype 传下去。
    """
    text = str(dtype or "").strip().lower()
    if not text:
        return None
    if "." in text:
        text = text.rsplit(".", 1)[-1]           # ``torch.float64`` → ``float64``
    if "+" in text or text not in _CLI_DTYPES:
        return None
    return text


def _cli_device(device: str | None, backend: str | None) -> str:
    """把键里的 device 文本转成 ``--device`` 接受的三档之一（``cpu`` / ``gpu`` / ``cuda``）。

    键里的 device 是 ``_api._profile_devices`` 给的（``cpu`` / ``cupy:0`` /
    ``cuda:0`` / ``torch:0`` 之类）。``run_tune`` 只认 ``cpu``/``gpu``/``cuda``，
    传 ``cupy:0`` 会在参数校验上失败。判据：含 ``:`` 或后端是 cupy/torch 且不是
    ``cpu`` 的一律算 ``gpu``。
    """
    text = str(device or "").strip().lower()
    if text in ("cpu", "gpu", "cuda"):
        return text
    if ":" in text or text in ("cupy", "torch"):
        return "gpu"
    backend_text = str(backend or "").strip().lower()
    return "gpu" if backend_text in ("cupy", "torch") else "cpu"


def _run_locked(*, key: Mapping[str, Any], subscripts: str,
                operands: Sequence[Any], backend: str | None,
                device: str | None, dtype: str | None,
                language: str | None) -> bool:
    """在已占住本键重入保护的前提下，真正调用 CLI ``run_tune`` 跑一整轮 tune。

    参数
    ----
    key:
        配置表键映射（提供 shape/backend 等回退文本）。
    subscripts:
        einsum 方程字符串。
    operands:
        本次调用的操作数序列；仅读取 ``.shape`` 供 tune 构造形状，不消费数值。
    backend / device / dtype:
        后端、设备、dtype 文本；可能为 ``None``，由键映射回退。
    language:
        可选提示语言（传透给 tune CLI）。

    返回
    ----
    bool
        真正跑完 tune 返回 ``True``（调用方应重读配置表）；找不到 CLI、操作数
        无 ``shape``、dtype/device 不可归一化或 tune 抛异常时返回 ``False``。

    说明
    ----
    1. 惰性导入 ``.test`` 并取 ``run_tune``；缺失/不可调用视为"没有 CLI"，
       直接放弃而**不**写表、不报错。
    2. 所有操作数都必须有 ``shape``，否则无法生成 tune 形状，安全放弃。
    3. dtype 与 device 必须归一化成 ``--dtype`` / ``--device`` 认得的拼写；
       归一不了就打印原因并放弃（不能把一个必然失败的参数传下去）。
    4. 实际调用包住异常与 ``SystemExit``——自动 tune 是优化步骤，任何失败
       都不能让一次 ``contract()`` 崩掉。
    5. 本函数不写表、不改调用方状态；`run_tune` 自己负责把胜出行写进配置表。
    """
    try:
        from . import test as cli
    except Exception:                            # noqa: BLE001 - 没有 CLI 就不自动 tune
        return False
    runner = getattr(cli, "run_tune", None)
    if not callable(runner):
        return False
    shapes = []
    for operand in operands:
        shape = getattr(operand, "shape", None)
        if shape is None:
            return False
        shapes.append(tuple(int(extent) for extent in shape))
    backend_text = str(backend or key.get("backend") or "auto")
    # dtype / device 必须转成 CLI 认得的拼写：键里存的是**后端原样**的文本
    # （``torch.float64`` / ``cupy:0``），直接传会在 ``np.dtype`` 或参数校验上失败。
    dtype_text = _cli_dtype(dtype or str(key.get("dtype") or ""))
    if dtype_text is None:
        print(f"[pyqcd.einsum] 配置表没有这次调用的行，但 dtype="
              f"{dtype or key.get('dtype')!r} 不在 --tune 支持的四个 dtype 里"
              f"（{'/'.join(sorted(_CLI_DTYPES))}），跳过自动 tune，本次按未命中执行。",
              file=sys.stderr, flush=True)
        return False
    device_text = _cli_device(device or str(key.get("device") or ""), backend_text)
    print(f"[pyqcd.einsum] 配置表没有这次调用的行 → 先跑一轮 --tune 再执行"
          f"（equation={str(key.get('equation') or '')} shape={key.get('shape', '')} "
          f"dtype={dtype_text} device={device_text}）；"
          f"设 {AUTOTUNE_ENV}=0 可关闭自动 tune。",
          file=sys.stderr, flush=True)
    try:
        runner(equation=subscripts, shapes=shapes, device=device_text,
               dtype=dtype_text, backend=backend_text,
               language=language)
    except (Exception, SystemExit) as exc:       # noqa: BLE001 - 优化失败不该让调用失败
        print(f"[pyqcd.einsum] 自动 tune 未完成（{type(exc).__name__}: {exc}），"
              f"本次按未命中执行。", file=sys.stderr, flush=True)
        return False
    return True
