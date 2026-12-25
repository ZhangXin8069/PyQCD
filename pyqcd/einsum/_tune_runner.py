"""``--tune`` 的**组级硬超时**：父进程起子进程跑一组，超时由父进程 kill。

为什么必须换掉 ``SIGALRM``
--------------------------
``SIGALRM`` 的处理器只在**回到解释器**时才派发。一组里只要有一次 ``contract()``
落进原生 C/CUDA 代码不返回，闹钟到期也只是一次"迟到的配送"——实测
（``docs/einsum_tune_timeout_20261119.md`` §2）：单次 2.34 s 的原生 BLAS、上限 0.3 s，
实际 2.29 s 才抛（超限 1.99 s）；用户那条 10 算子生产方程在 ``STAT=Rl+``、
``%CPU=100``、``GPU 0%`` 状态下挂了 3 分钟以上。

能真正打断原生代码的只有**父进程 kill 子进程**。这里就是那条路线的编排层：
:mod:`pyqcd.einsum._tune_worker` 在新解释器里跑一组的 ``warmup + rounds`` 次
``contract()``，本模块负责起进程、等结果、到点强杀。

为什么是**新解释器**而不是 ``fork``
-----------------------------------
CUDA 上下文不跨 ``fork`` 复用：父进程只要碰过 CUDA，``fork`` 出来的子进程第一次
``cupy.asarray`` 就是 ``cudaErrorInitializationError``（本机 RTX 4060 + cupy 14.2
实测；用户复测时是 22 组全 error）。``subprocess`` 起全新解释器则完全没有这个问题。

操作数怎么传
------------
父进程按固定 ``seed`` 生成**一次**、``np.save`` 落盘到**一个**暂存目录，所有组共用
（生成 3.81 GiB 实测 8.8 s、tmpfs 落盘 1.7 s、读回 1.2 s——**一次**摊到 21 组上可以
接受，每组各落一份则不可接受）。``np.save``/``np.load`` 逐位无损，所以"子进程看到的
数"与"同进程直接调用看到的数"是同一批。

落点优先级：``PYQCD_EINSUM_TUNE_STAGE_DIR`` > **空间够用的 tmpfs**（``/dev/shm``、
``/run/shm``）> 系统临时目录。tmpfs 不是"更快的可选项"而是**必需项**：本机 ``/tmp``
是 7.8 GiB 的 tmpfs 且长期只剩 1 GiB 左右，而生产形状的操作数接近 2 GiB——直接写
``/tmp`` 必然 ``ENOSPC``，实测表现为 50/49 组全部 ``error=OSError``（真正原因只有
"磁盘满"一条，却被每组重报一次淹没）。

落盘前按 :func:`required_bytes` 预检空间，不够就抛一条**说清要多少、剩多少、怎么办**
的错误；写了一半失败会先删掉自己写的文件再抛（否则残留会毒害下一轮）。

启动开销单列
------------
每组要付一次解释器启动 + ``import numpy``/``import cupy`` + 操作数载入（本机实测
``import pyqcd.einsum`` 中位 **126 ms**、``import cupy`` 约 **244 ms**）。这段耗时
**不计入** ``wall_ms``：``wall_ms`` 量的是"这一组配置下的 ``contract()`` 要多久"，
进程启动不是被测对象。启动耗时单独累计进 ``startup_ms`` 并在报告里单列一行。

落回进程内
----------
``PYQCD_EINSUM_TUNE_INPROCESS=1``（或 ``true``/``yes``/``on``）显式退回旧的进程内
``SIGALRM`` 路线：只为"临时确认某事"或对照实验，代价是原生调用打不断。

API / 数据流速览
----------------
* 操作数暂存：:func:`required_bytes` 估算所需空间（含 5% 余量与 ``.npy`` 头）；
  :func:`stage_dir` 按"显式配置 > 空间够的 tmpfs > 系统临时目录"建唯一子目录；
  :func:`stage_operands` 写 ``operand_NN.npy``（失败自动清理残留）；
  :func:`cleanup` 幂等删除目录。
* 组级执行：:func:`run_group` 写 ``job.json`` → 起全新解释器运行
  ``python -m pyqcd.einsum._tune_worker`` → 自适应轮询 ``ready`` / ``result.json``
  → 到点 :func:`_kill_group` 杀整个进程组 → 读回观测结果并补 ``startup_s`` /
  ``wall_s`` / 超时状态。状态取值 ``ok`` / ``timeout`` / ``budget`` / ``error`` /
  ``pruned``。
* 启动开销单列：:func:`summarize_startup` 汇总 ``startup_s`` 的次数、总计、中位、
  最大（毫秒），不混入被测 ``wall_s``。
* 开关 :func:`isolation_enabled` 决定是否真的走子进程（显式退回时由上层走
  ``_tune_worker.run_job`` 的进程内路线）。

最小示例::

    from pyqcd.einsum import _tune_runner as runner
    stage = runner.stage_dir(runner.required_bytes(operands))
    runner.stage_operands(operands, stage)
    obs = runner.run_group(job, workdir=stage, group_limit_s=60.0)
    runner.cleanup(stage)

边界：本模块不写配置表、不选优；超时只由父进程 kill 保证（原生 C/CUDA 调用不可
从进程内打断）。子进程 `PYTHONPATH` 固定到当前包根，避免父子用到不同版本。
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    "INPROCESS_ENV", "STAGE_ENV", "READY_TIMEOUT_S", "OUTPUT_MAX_BYTES",
    "required_bytes",
    "isolation_enabled", "stage_dir", "stage_operands", "run_group", "cleanup",
    "summarize_startup",
]

#: 显式退回进程内 ``SIGALRM`` 路线的开关（``1``/``true``/``yes``/``on`` = 退回）。
INPROCESS_ENV = "PYQCD_EINSUM_TUNE_INPROCESS"

#: 操作数暂存目录的覆盖点；未设时用系统临时目录。
STAGE_ENV = "PYQCD_EINSUM_TUNE_STAGE_DIR"

#: 等子进程 ``ready``（解释器启动 + 导入 + 操作数载入）的上限秒数。
#:
#: 它与 ``--tune-timeout`` 是**两件事**：那个上限量的是 ``contract()``，而进程启动不是
#: ``contract()``。这里给一个足够宽的上限（GPU 上首次建 CUDA 上下文可能上秒级），
#: 超了按 ``error`` 记账并如实报出来，不冒充 timeout。
READY_TIMEOUT_S = 300.0

#: 轮询文件系统的间隔（秒）。``ready``/结果文件都很小，0.005 s 足够灵敏又不烧 CPU。
_POLL_S = 0.005
#: 轮询间隔上限：一组动辄几十秒，5 ms 固定间隔等于每秒 200 次
#: ``os.path.exists``。50 ms 的判据粒度相对组级窗口（60 s）可忽略。
_POLL_MAX_S = 0.05

#: 结果的输出张量超过这个字节数就不落盘：``rel`` 校验会退化成"未校验"并如实标注。
#: 与参照相比它只是"多一次可选的 I/O"，不该因为一个巨大的输出把磁盘写满。
OUTPUT_MAX_BYTES = 256 * 1024 * 1024


class GroupTimeout(RuntimeError):
    """父进程在组级上限处强杀了子进程（``status=timeout``）。

    继承 ``RuntimeError`` 便于上层在测试/旧进程内路线中捕获；现行
    :func:`run_group` 走子进程路线时直接用状态字典返回 ``timeout``，不依赖
    本异常在父进程抛出。无额外属性。
    """


def isolation_enabled() -> bool:
    """本次是否走**子进程隔离**（缺省是；``PYQCD_EINSUM_TUNE_INPROCESS=1`` 才退回）。

    参数
    ----
    无。

    返回
    ----
    bool
        环境变量 ``PYQCD_EINSUM_TUNE_INPROCESS`` 去空白小写后不属于
        ``1/true/yes/on`` 时为 ``True``（走 ``subprocess``）；显式设为真值返回
        ``False``（走进程内 ``SIGALRM`` 旧路线）。

    说明
    ----
    每次调用时读环境变量，不做 import 期缓存。
    """
    text = str(os.environ.get(INPROCESS_ENV, "")).strip().lower()
    return text not in ("1", "true", "yes", "on")


#: tmpfs 的候选根目录（按顺序取第一个存在且可写的）。
#:
#: 为什么优先 tmpfs 而不是 ``tempfile.gettempdir()``：生产形状上操作数接近 2 GiB，
#: 而本机 ``/tmp`` 是 **7.8 GiB 的 tmpfs**、长期只余 1 GiB 左右——写 1.9 GiB 必然
#: ``OSError: No space left on device``（2026-11-20 用户实测：50/49 组全部记
#: ``error=OSError``/``KeyError``，而真正的原因只有"磁盘满"一条）。``/dev/shm``
#: 同样是 tmpfs 但几乎没人用（本机 7.8 GiB 里只占 8 MiB），是暂存的更好落点。
_TMPFS_ROOTS = ("/dev/shm", "/run/shm")


def _available_bytes(path: str) -> int | None:
    """``path`` 所在文件系统的可用字节数；取不到返回 ``None``（不猜 0）。"""
    try:
        stats = os.statvfs(path)
    except (OSError, AttributeError):          # 非 POSIX 或路径消失
        return None
    return int(stats.f_bavail) * int(stats.f_frsize)


def _pick_stage_root(needed_bytes: int = 0) -> str:
    """选暂存根目录：显式配置 > 空间够用的 tmpfs > 系统临时目录。

    ``needed_bytes`` 用来判"这个落点放得下吗"：tmpfs 与 ``/tmp`` 都可能只剩几百 MB，
    写 1.9 GiB 会在**第 3 个操作数**上炸，而那时已经写了 1 GiB 垃圾。宁可落点选好
    也不要在半路失败。
    """
    configured = str(os.environ.get(STAGE_ENV, "")).strip()
    if configured:
        os.makedirs(configured, exist_ok=True)
        return configured
    candidates = [root for root in _TMPFS_ROOTS
                  if os.path.isdir(root) and os.access(root, os.W_OK)]
    candidates.append(tempfile.gettempdir())
    for root in candidates:
        room = _available_bytes(root)
        if room is None or room >= needed_bytes:
            return root
    return tempfile.gettempdir()


def stage_dir(needed_bytes: int = 0) -> str:
    """操作数暂存目录（新建的唯一子目录）。

    ``PYQCD_EINSUM_TUNE_STAGE_DIR`` 显式指定时**只用它**（用户说了算，空间不够会在
    :func:`stage_operands` 里如实报错）；未设时按 :func:`_pick_stage_root` 的优先级
    挑一个放得下的落点，再在其中建唯一子目录。

    参数
    ----
    needed_bytes:
        预计写入字节数（来自 :func:`required_bytes`）；用于挑选有足够空间的
        tmpfs / 临时目录。

    返回
    ----
    str
        新建的唯一暂存目录绝对/相对路径（前缀 ``pyqcd-einsum-tune-``）；调用方
        负责在结束后 :func:`cleanup`。

    异常
    ----
    OSError
        目录创建失败（权限、落点父目录不存在等）时由 ``tempfile.mkdtemp`` 抛出。
    """
    return tempfile.mkdtemp(prefix="pyqcd-einsum-tune-",
                            dir=_pick_stage_root(needed_bytes))


def required_bytes(operands: Sequence[Any]) -> int:
    """把这批操作数落盘需要多少字节（含 5% 余量与 ``.npy`` 头）。

    余量不是保守主义：``np.save`` 要写头 + 对齐，而文件系统本身也可能留 metadata；
    差几十 KB 同样会让第 N 个操作数写到一半失败。

    参数
    ----
    operands:
        待落盘的操作数序列；读 ``nbytes``，缺失时用 ``size()*8``（复数双精度
        上界近似）。

    返回
    ----
    int
        ``int(total * 1.05) + 4096`` 字节，用作 :func:`stage_dir` /
        :func:`_ensure_room` 的空间预算。
    """
    total = 0
    for operand in operands:
        try:
            total += int(operand.nbytes)
        except AttributeError:                # pragma: no cover - 非数组
            total += int(getattr(operand, "size", 0)) * 8
    return int(total * 1.05) + 4096


def _ensure_room(directory: str, needed: int) -> None:
    """落盘前检查空间；不够就抛一条**说清要多少、剩多少、怎么办**的错误。

    为什么要在写之前判：不判的话失败发生在第 3 个操作数上，报的是
    ``OSError: [Errno 28] No space left on device``——用户看不出"需要 1.9 GiB、
    只剩 1.3 GiB"，也看不出"换个落点就行"。而 50/49 组会各报一次同一句话（实测），
    把真正的原因淹没在噪音里。
    """
    room = _available_bytes(directory)
    if room is None or room >= needed:
        return
    gib = float(needed) / 2 ** 30
    left = float(room) / 2 ** 30
    raise OSError(
        f"暂存目录空间不足：需要 {gib:.2f} GiB（含 5% 余量），{directory} 只剩 "
        f"{left:.2f} GiB。请腾出空间，或把 {STAGE_ENV} 指到更大的盘"
        f"（本机 /dev/shm 通常可用，但它是 tmpfs、占的是内存）。")


def stage_operands(operands: Sequence[Any], directory: str) -> dict[str, Any]:
    """把操作数落盘到 ``directory``（``operand_NN.npy``），返回落盘统计。

    文件名**定长补零**：子进程按文件名排序读回，轴序因此不依赖调用方传参顺序。
    ``np.save`` 对 numpy / cupy / torch 都接受数组协议，cupy 张量由 ``np.save`` 自己
    搬到主机（这里不自己 ``.get()``，避免多一次拷贝）。

    参数
    ----
    operands:
        待落盘的操作数序列；顺序即 ``operand_NN`` 编号顺序。
    directory:
        已存在的暂存目录（通常来自 :func:`stage_dir`）。

    返回
    ----
    dict[str, Any]
        ``{"dir": directory, "count": N, "bytes": 实际写入字节, "seconds": 耗时}``。

    异常
    ----
    OSError
        空间不足（:func:`_ensure_room`）或写盘失败；半途失败会先清理已写文件再
        向上抛，避免残留占满后续轮次。
    """
    import numpy as np

    _ensure_room(directory, required_bytes(operands))
    written = 0
    started = time.perf_counter()
    try:
        for index, operand in enumerate(operands):
            path = os.path.join(directory, f"operand_{index:02d}.npy")
            np.save(path, operand)
            try:
                written += int(os.path.getsize(path))
            except OSError:                   # pragma: no cover - 竞态，不影响正确性
                written += int(getattr(operand, "nbytes", 0) or 0)
    except BaseException:
        # 写了一半就失败（空间不足、权限、信号）：**把自己写的清掉**再往外抛。
        # 不清的后果是实测过的——2.0 GiB 残留在 /tmp 里，下一轮更没空间，
        # 于是每一轮都以"全是 OSError"收场，而每轮都以为自己在排查 tune 逻辑。
        cleanup(directory)
        raise
    return {
        "dir": directory,
        "count": len(operands),
        "bytes": written,
        "seconds": time.perf_counter() - started,
    }


def _wait_for(path: str, deadline: float | None) -> bool:
    """等 ``path`` 出现；``deadline`` 到点仍未出现则返回 ``False``。

    **自适应退避**而不是固定 5 ms 轮询：固定间隔在生产尺寸上是每秒 200 次
    ``os.path.exists``（一次系统调用），而一组动辄几十秒——白白烧 CPU，还会与子进程
    抢 GIL/页缓存。前 50 ms 用 5 ms（快速路径：小算子组毫秒级就绪），之后按
    ``min(50 ms, 上个间隔 × 1.5)`` 退避；判据粒度最差 50 ms，相对组级窗口可忽略。
    """
    interval = _POLL_S
    started = time.monotonic()
    while True:
        if os.path.exists(path):
            return True
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            return False
        if now - started > 0.05:
            interval = min(_POLL_MAX_S, interval * 1.5)
        time.sleep(interval)


def _read_json(path: str) -> dict[str, Any] | None:
    """读结果文件；缺失或半截（父进程强杀时会这样）都返回 ``None``。"""
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _kill_group(process: subprocess.Popen) -> None:
    """强杀**整个进程组**（子进程可能再起线程/孙进程，只杀 pid 会留孤儿）。

    ``start_new_session=True`` 让子进程成为新会话的首进程，于是 ``getpgid(pid)`` 就是
    它自己的组，``killpg`` 打不到本进程。
    """
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):   # pragma: no cover - 已自行退出
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=10.0)
    except subprocess.TimeoutExpired:                # pragma: no cover - 不该发生
        pass


def run_group(job: dict[str, Any], *, workdir: str,
              group_limit_s: float | None,
              deadline: float | None = None) -> dict[str, Any]:
    """在新解释器里跑一组，返回观察结果；超时强杀并按 ``timeout`` 记账。

    ``group_limit_s`` 从子进程写下 ``ready`` 那一刻开始计时——``--tune-timeout`` 说的是
    ``contract()`` 的上限，进程启动与操作数载入不是 ``contract()``，各自另有上界
    （:data:`READY_TIMEOUT_S`）。``group_limit_s is None`` = 不设上限（只受 ``deadline``
    约束）。

    ``deadline`` 是**整轮**的 ``time.monotonic()`` 上限（``--tune-budget``），比组级上限
    更紧时按它截断，并记 ``budget``——那是"整轮没时间了"，不是"这一组太慢"。

    返回的 ``status`` 取 ``ok`` / ``timeout`` / ``budget`` / ``error`` / ``pruned``；
    ``startup_s`` 与 ``wall_s`` 分开给（前者是进程启动 + 载入，后者是受测的时间区）。

    参数
    ----
    job:
        任务单字典（方程、操作数目录、三轴取值、warmup/rounds、cutoff 等），
        会补上 ``ready_path`` / ``result_path`` 后写成 ``job.json``。
    workdir:
        本组专属工作目录（不存在会自动创建）；``job.json`` / ``ready`` /
        ``result.json`` 都写在这里。
    group_limit_s:
        受测时间区上限（秒，从 ``ready`` 起算）；``None`` 表示不设组级上限。
    deadline:
        整轮 ``time.monotonic()`` 截止时间；更紧时截断组级上限并输出
        ``status="budget"``。

    返回
    ----
    dict[str, Any]
        子进程观测结果（含 ``status`` / ``startup_s`` / ``wall_s`` / ``stdout`` /
        ``stderr`` 等）；超时/未就绪/缺结果时由本函数构造错误字典，不抛异常。

    说明
    ----
    子进程用 ``start_new_session=True`` 成为新会话首进程，父进程在截止点
    ``killpg(SIGKILL)`` 整个进程组；``PYTHONPATH`` 固定到当前包根，避免临时工作
    目录下父子解释器 import 到不同 PyQCD 版本；子进程不继承调优开关，因为它只跑
    一组而非一整轮。
    """
    os.makedirs(workdir, exist_ok=True)
    ready_path = os.path.join(workdir, "ready")
    result_path = os.path.join(workdir, "result.json")
    job_path = os.path.join(workdir, "job.json")
    for stale in (ready_path, result_path):
        try:
            os.remove(stale)
        except OSError:
            pass
    payload = dict(job)
    payload["ready_path"] = ready_path
    payload["result_path"] = result_path
    with open(job_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, default=str)

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    # The caller may run from a temporary working directory. Pin the child to the
    # same package root as this process so parent and worker cannot silently use
    # different PyQCD versions.
    package_root = str(Path(__file__).resolve().parents[2])
    inherited_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        package_root + (os.pathsep + inherited_path if inherited_path else ""))
    # 子进程不继承父进程的调优开关：它跑的是**一组**，不是一整轮。
    environment.pop(INPROCESS_ENV, None)
    started = time.monotonic()
    process = subprocess.Popen(
        [sys.executable, "-m", "pyqcd.einsum._tune_worker", job_path],
        cwd=None, env=environment,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True, text=True)

    ready_deadline = started + READY_TIMEOUT_S
    if deadline is not None:
        ready_deadline = min(ready_deadline, deadline)
    became_ready = _wait_for(ready_path, ready_deadline)
    if not became_ready:
        _kill_group(process)
        stdout, stderr = _drain(process)
        exhausted = deadline is not None and time.monotonic() >= deadline
        return {
            "status": "budget" if exhausted else "error",
            "reason": (("整轮 --tune-budget 在子进程启动阶段用尽" if exhausted else
                        f"子进程 {READY_TIMEOUT_S:g}s 内没有写下 ready（启动或操作数载入"
                        f"失败）；stderr={stderr.strip()[:800] or '-'}")),
            "startup_s": time.monotonic() - started,
            "wall_s": None, "stdout": stdout, "stderr": stderr,
        }
    ready_at = time.monotonic()
    startup_s = ready_at - started

    limit = group_limit_s
    status_override: str | None = None
    if deadline is not None:
        left = deadline - ready_at
        if left <= 0.0:
            _kill_group(process)
            return {
                "status": "budget",
                "reason": "整轮 --tune-budget 在首组调用之前用尽",
                "startup_s": startup_s, "wall_s": None,
            }
        if limit is None or left < limit:
            limit, status_override = left, "budget"
    hard_deadline = None if limit is None else ready_at + float(limit)

    while True:
        if os.path.exists(result_path):
            break
        if process.poll() is not None:
            break
        if hard_deadline is not None and time.monotonic() >= hard_deadline:
            _kill_group(process)
            stdout, stderr = _drain(process)
            return {
                "status": status_override or "timeout",
                "reason": (f"组级上限 {float(limit):g}s 已到，父进程强杀子进程"
                           f"（原生 C/CUDA 代码打不断，只能这样）"),
                "startup_s": startup_s,
                "wall_s": time.monotonic() - ready_at,
                "stdout": stdout, "stderr": stderr,
            }
        # 同一套自适应退避：一组几十秒时不该每秒做 200 次系统调用。
        interval = (min(_POLL_MAX_S, max(_POLL_S,
                                         (time.monotonic() - ready_at) * 0.02)))
        time.sleep(interval)

    wall_s = time.monotonic() - ready_at
    stdout, stderr = _drain(process)
    observation = _read_json(result_path)
    if observation is None:
        code = process.returncode
        return {
            "status": "error",
            "reason": (f"子进程没有写出结果文件（exit={code}）；"
                       f"stderr={stderr.strip()[:800] or '-'}"),
            "startup_s": startup_s, "wall_s": wall_s,
            "stdout": stdout, "stderr": stderr,
        }
    observation.setdefault("status", "ok")
    observation["startup_s"] = startup_s
    # ``wall_s``：子进程自己测的那个才是受测时间区的真实墙钟（父进程只能看见
    # ``ready`` 出现的时刻，轮询粒度 5 ms——一组比这更快时父进程量出来的会是假数）。
    # 子进程没给（旧版 worker / 异常路径）才退回父进程口径。
    if observation.get("wall_s") is None:
        observation["wall_s"] = wall_s
    if stderr:
        observation.setdefault("stderr", stderr.strip()[:800])
    return observation


def _drain(process: subprocess.Popen) -> tuple[str, str]:
    """收完子进程的 stdout/stderr（进程已退出或已强杀；带上限避免阻塞）。"""
    try:
        stdout, stderr = process.communicate(timeout=10.0)
    except subprocess.TimeoutExpired:                # pragma: no cover - 已被强杀
        _kill_group(process)
        try:
            stdout, stderr = process.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            return "", ""
    except ValueError:                               # pragma: no cover - 流已关闭
        return "", ""
    return stdout or "", stderr or ""


def cleanup(directory: str) -> None:
    """删掉暂存目录；失败不抛（临时目录残留不该让一次成功的遍历变失败）。

    参数
    ----
    directory:
        要递归删除的暂存目录路径。

    返回
    ----
    None

    说明
    ----
    底层 ``shutil.rmtree(..., ignore_errors=True)``：并发删除、权限不足或路径
    已消失都静默忽略，保证清理不会打断 tune 主流程。
    """
    shutil.rmtree(directory, ignore_errors=True)


def summarize_startup(values: Iterable[float]) -> dict[str, Any]:
    """启动耗时的报告摘要（毫秒）：次数、总计、中位、最大。

    单列的理由：启动开销是**测量开销**，不是被测对象的耗时。把它混进 ``wall_ms``
    会让"这一组配置要多久"凭空多出 0.13–0.5 s，而缓存/内核选路的结论正是基于这个数。

    参数
    ----
    values:
        各组 ``startup_s``（秒）的可迭代对象；空序列允许。

    返回
    ----
    dict[str, Any]
        ``{"count": N, "total_ms": float, "median_ms": float | None,
        "max_ms": float | None}``；空输入时后两项为 ``None``，非空时保留 3 位
        小数（毫秒）。
    """
    items = [float(value) for value in values]
    if not items:
        return {"count": 0, "total_ms": 0.0, "median_ms": None, "max_ms": None}
    ordered = sorted(items)
    middle = len(ordered) // 2
    median = (ordered[middle] if len(ordered) % 2 else
              0.5 * (ordered[middle - 1] + ordered[middle]))
    return {
        "count": len(items),
        "total_ms": round(sum(items) * 1000.0, 3),
        "median_ms": round(median * 1000.0, 3),
        "max_ms": round(ordered[-1] * 1000.0, 3),
    }
