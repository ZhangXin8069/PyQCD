"""
System Resource Detection
=========================

Detect the resources the user allows pyqcd to use:
- CPU threads (``os.cpu_count`` / affinity)
- RAM (``/proc/meminfo``)
- GPU count & per-GPU VRAM (torch.cuda / nvidia-smi)
- Free disk space (``shutil.disk_usage``)

Callers use the snapshot to size batch jobs or to decide how many worker
processes fit this machine; nothing here starts a process or a runtime.

中文说明（模块级）
------------------
1. 模块定位
   本模块是 ``pyqcd.parallel`` 的实现主体：提供一组只读、best-effort 的本机
   资源探测函数（CPU 线程、物理/可用内存、GPU 数量与显存、磁盘空闲空间），
   并汇总成统一快照字典。它不做任务调度、不启动子进程（除 GPU 回退时调用
   一次 ``nvidia-smi`` CLI 查询）、不初始化 CUDA、不改变 PyQCD 数组后端。

2. 背景与算法/约定
   - ``cpu_threads``：优先读 ``os.sched_getaffinity(0)``（taskset/cgroup 亲和
     掩码长度），不可用则 ``os.cpu_count()``，再失败回退 1。
   - ``total_memory_mb`` / ``available_memory_mb``：解析 ``/proc/meminfo`` 中
     ``MemTotal:`` 与 ``MemAvailable:``（单位 kB → 整除 1024 得 MB）；
     读取/解析失败返回 ``None``。
   - ``gpu_info``：
     1) 先尝试 import torch；若 ``device_count() > 0`` 且
        ``torch.cuda.is_available()``，取 0 号卡 ``total_memory``（bytes →
        MB）作为每卡显存，返回 ``(n, vram, int(0.8*vram))``；
        torch 明确报 ``n == 0`` 会记标记，稍后若 nvidia-smi 也失败则返回
        ``(0, 0, 0)``；
     2) torch 不可用/失败时调用 ``nvidia-smi --query-gpu=memory.total
        --format=csv,noheader,nounits``，成功且非空则行数=GPU 数、取第一行
        显存作为每卡容量（MiB），usable 取 80%；
     3) 全部失败时，若 torch 曾明确报告 0 卡返回 ``(0,0,0)``，否则返回
        ``(None,None,None)``（未知，区别于“确定无 GPU”）。
     显存单位均为 MB（MiB）；80% 可用上限是库内约定（``b=0.8*card``）。
   - ``free_disk_mb``：``shutil.disk_usage(path).free // 2**20``，异常返回
     ``None``。
   - ``detect_resources`` 汇总所有字段，键固定为：
     ``cpu_threads``、``mem_total_mb``、``mem_avail_mb``、``n_gpu``、
     ``gpu_vram_mb``、``gpu_usable_mb``、``disk_free_mb``。

3. 主要公开 API 一览
   - ``cpu_threads() -> int``：可用 CPU 线程数（至少 1）。
   - ``total_memory_mb() -> int or None``：总物理内存 MB。
   - ``available_memory_mb() -> int or None``：当前可用内存 MB。
   - ``gpu_info() -> tuple``：``(n_gpu, vram_per_gpu_mb, usable_vram_mb)``。
   - ``free_disk_mb(path='.') -> int or None``：路径所在磁盘空闲 MB。
   - ``detect_resources() -> dict``：完整资源快照。

4. 数据流 / 上下游
   上游：Linux procfs、torch/CUDA runtime、nvidia-smi、os/shutil；
   下游：``pyqcd.parallel`` 的惰性属性导出、运维/agent 脚本与上层任务规模
   决策。不落盘、不写日志、无缓存，每次调用实时查询（torch import 有一次性
   开销）。

5. 最小使用示例
   ::

       from pyqcd.parallel import detect_resources
       res = detect_resources()
       print(res['cpu_threads'], res['mem_avail_mb'], res['n_gpu'])
       if res['n_gpu']:
           print('usable GPU MB:', res['gpu_usable_mb'])

6. 注意事项与边界
   - 全部为只读 best-effort 探测，异常捕获范围宽（``Exception``）；调用方必须
     容忍 ``None`` 字段。
   - ``gpu_info`` 的 ``usable = 0.8 * VRAM`` 是约定阈值，不是
     运行时真实可分配显存（未扣除已用/上下文开销）；需要精确剩余显存请另行
     查询（如 torch.cuda.mem_get_info / nvidia-smi 当前 used）。
   - 多卡异构场景下 nvidia-smi 回退取首卡容量代表全部卡，可能高估/低估其他卡。
   - ``nvidia-smi`` 回退会启动子进程（超时 10s），因此并非严格“无子进程”；
     仅在 torch 路径失败时触发，且结果不缓存。
   - 非 Linux 系统上 ``/proc/meminfo`` 读取失败→内存字段 ``None``；依赖
     ``sched_getaffinity`` 的部分回退到 ``cpu_count``。
   - 本模块不提供任何并行调度 API；导入本模块不执行探测。
"""

import os
import shutil


def cpu_threads():
    """Number of usable CPU threads (respecting taskset affinity).

    目的
    ----
    给出当前进程实际可用的逻辑 CPU 数，用于估算本机并行度/线程数；优先尊重
    ``taskset``/cpuset 亲和性而非只看物理 CPU 总数。

    参数
    ----
    无。

    返回
    ----
    int
        可用线程数。算法：
        1. 尝试 ``len(os.sched_getaffinity(0))``，若 >0 直接返回；
        2. 否则回退 ``os.cpu_count()``；
        3. 仍失败（抛异常或返回 None）时回退 1，保证返回值至少为 1。

    异常
    ----
    不向外抛出异常；所有探测失败均被捕获并回退。

    Notes
    -----
    - 返回的是逻辑线程（含 SMT 超线程），不是物理核数；
    - 在无 ``sched_getaffinity``（如部分非 Linux 平台）时行为等同 ``cpu_count``；
    - 本函数不修改任何线程池/环境变量（torch 线程调优在 ``tools._backend``）。
    """
    try:
        n = len(os.sched_getaffinity(0))
        if n > 0:
            return n
    except Exception:
        pass
    # 无 affinity API/失败时回退物理逻辑核数，最后保底 1
    try:
        return os.cpu_count() or 1
    except Exception:
        return 1


def total_memory_mb():
    """Total physical RAM in MB (None if unknown).

    目的
    ----
    读取系统物理内存总量，供资源快照与批量任务内存预算参考。

    参数
    ----
    无。

    返回
    ----
    int or None
        从 ``/proc/meminfo`` 第一类 ``MemTotal:`` 行解析 kB 数值并整除
        1024 得到的 MB 整数；文件缺失、权限不足或格式异常时返回 ``None``。

    异常
    ----
    不向外抛出；所有异常被捕获降级为 ``None``。

    Notes
    -----
    - 仅支持 Linux ``/proc/meminfo`` 格式；其他平台直接返回 ``None``；
    - 整除 1024 为向下取整的近似 MiB（与 ``free``/nvidia-smi 习惯一致）；
    - 不区分 cgroup 内存限制（容器环境可能高估可用性）。
    """
    try:
        # /proc/meminfo 单位 kB；读取 MemTotal 后整除以 1024 转 MB
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


def available_memory_mb():
    """Currently available RAM in MB (MemAvailable, None if unknown).

    目的
    ----
    读取当前估算可用物理内存（含可回收缓存），用于判断本机还能容纳多少
    批处理/子进程。

    参数
    ----
    无。

    返回
    ----
    int or None
        ``/proc/meminfo`` 中 ``MemAvailable:`` 字段 kB 整除 1024 的 MB 整数；
        文件不可用或缺失该字段时返回 ``None``。

    异常
    ----
    不向外抛出；探测失败返回 ``None``。

    Notes
    -----
    - ``MemAvailable`` 是内核估算值，**瞬时**变化且不含 cgroup 配额；
    - 不解析旧内核的 ``MemFree`` 回退；若系统无 ``MemAvailable:`` 则返回 None；
    - 与 ``total_memory_mb`` 各自独立打开 procfs，两次调用间数值可能变化。
    """
    try:
        # MemAvailable 为内核估算的当前可用内存（kB → MB）
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


def gpu_info():
    """GPU count and per-GPU total VRAM in MB via torch / nvidia-smi.

    Returns
    -------
    ``(n_gpu, vram_per_gpu_mb, usable_vram_mb)``; known absence is
    ``(0, 0, 0)``, while failure of every detector is ``(None, None, None)``.
    usable_vram = 0.8 * per-GPU VRAM (user convention: b = 80% of card).

    目的
    ----
    探测可见 NVIDIA GPU 数量、每卡总显存（MB）以及按 80% 约定折算的可用显存
    预算，用于 batch/显存规划。

    参数
    ----
    无。

    返回
    -------
    tuple[int|None, int|None, int|None]
        ``(n_gpu, vram_per_gpu_mb, usable_vram_mb)``，单位 MB（MiB）：
        - ``(n>0, vram, int(0.8*vram))``：torch 或 nvidia-smi 探测成功；
        - ``(0, 0, 0)``：确定无 GPU（torch 明确 device_count=0 或 nvidia-smi
          输出为空）；
        - ``(None, None, None)``：所有探测器均不可用/失败，无法判断。

    异常
    ----
    不向外抛出；每一分支的 ImportError/异常都被捕获并进入下一探测阶段。

    算法步骤
    --------
    1. 尝试 ``import torch``：取 ``n = device_count()``；若 ``n>0`` 且
       ``torch.cuda.is_available()``，读取 0 号卡 ``total_memory // 2**20``
       为 vram 并返回 ``(n, vram, int(0.8*vram))``；若 torch 明确报 n==0，
       记录 ``torch_reported_zero`` 以便最终区分为 ``(0,0,0)``；
    2. 回退 ``subprocess.run(['nvidia-smi','--query-gpu=memory.total',
       '--format=csv,noheader,nounits'], timeout=10)``：
       returncode 非 0 视为失败；解析 stdout 空白分隔整数列表，若空返回
       ``(0,0,0)``，否则 ``n=len(vals)``、``vram=vals[0]`` 并返回 80% 计算值；
    3. 若两路均失败：``torch_reported_zero`` 为真则 ``(0,0,0)``，否则
       ``(None,None,None)``。

    Notes
    -----
    - 容量的 80% 是库内用户约定（``b = 80% of card``），并非当前实际空闲显存；
    - 多卡异构时 nvidia-smi 回退只取第一卡容量代表所有卡；
    - nvidia-smi 回退会创建临时子进程；输出解析失败（非整数）会进入异常
      分支并按上述规则降级；
    - 本函数不初始化 torch CUDA 上下文（``torch.cuda.device_count()`` 可能触发
      轻量加载，但不会分配显存张量）；不会改变 PyQCD 的后端设置。
    """
    torch_reported_zero = False
    # 优先 PyTorch CUDA 查询：n 卡数 + 0 号卡总显存（bytes → MB）
    try:
        import torch
        n = int(torch.cuda.device_count())
        if n > 0 and torch.cuda.is_available():
            vram = torch.cuda.get_device_properties(0).total_memory // 2**20
            return n, vram, int(0.8 * vram)
        torch_reported_zero = n == 0
    except Exception:
        pass
    try:  # nvidia-smi fallback
        import subprocess
        completed = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10)
        if completed.returncode != 0:
            raise RuntimeError('nvidia-smi resource probe failed')
        vals = [int(x) for x in completed.stdout.split()]
        if vals:
            n = len(vals)
            vram = vals[0]
            return n, vram, int(0.8 * vram)
        return 0, 0, 0
    except Exception:
        pass
    # torch 明确报告 0 卡视为“确定无 GPU”；否则两路都失败返回未知
    if torch_reported_zero:
        return 0, 0, 0
    return None, None, None


def free_disk_mb(path='.'):
    """Free disk space in MB at ``path``.

    目的
    ----
    查询 ``path`` 所在挂载点的剩余磁盘空间（MB），用于提醒输出目录/缓存是否
    有足够容量。

    参数
    ----
    path : str or os.PathLike, optional
        查询路径，默认当前工作目录 ``'.'``；不要求路径存在，由
        ``shutil.disk_usage`` 解析最近挂载点。

    返回
    ----
    int or None
        空闲字节数整除 ``2**20`` 的 MB 整数；路径不存在/无权限/platform 不
        支持时返回 ``None``。

    异常
    ----
    不向外抛出；所有异常被捕获降级为 ``None``。

    Notes
    -----
    - 返回的是 OS 报告的空闲空间，不扣除文件系统预留块；配额/快照占用可能
      使可用空间更少；
    - 不缓存结果。
    """
    try:
        return shutil.disk_usage(path).free // 2**20
    except Exception:
        return None


def detect_resources():
    """Full resource snapshot as a dict.

    Fields: cpu_threads, mem_total_mb, mem_avail_mb, n_gpu,
    gpu_vram_mb, gpu_usable_mb, disk_free_mb.

    目的
    ----
    一次调用汇总 CPU/内存/GPU/磁盘资源，作为对外统一只读快照接口。

    参数
    ----
    无。

    返回
    -------
    dict
        固定 7 个键（值可能为 ``None``，取决于探测结果）：
        - ``cpu_threads``：:func:`cpu_threads` 结果（int）；
        - ``mem_total_mb``：:func:`total_memory_mb` 结果；
        - ``mem_avail_mb``：:func:`available_memory_mb` 结果；
        - ``n_gpu`` / ``gpu_vram_mb`` / ``gpu_usable_mb``：
          :func:`gpu_info` 三元组拆分；
        - ``disk_free_mb``：:func:`free_disk_mb` 对当前目录的结果。

    异常
    ----
    理论上不抛出（各子探测内部捕获异常）；若被 monkeypatch 的子函数抛出未
    捕获异常则会向外传播。

    Notes
    -----
    - 各字段非原子采样，磁盘/内存/GPU 数值可能来自不同瞬间；
    - 不包含 GPU 当前已用显存或 CPU 负载百分比，如需请调用方自行查询；
    - 不缓存，不改变任何后端或进程状态。
    """
    # 汇总各单项探测；字段缺失/失败时为 None
    n_gpu, vram, usable = gpu_info()
    return {
        'cpu_threads': cpu_threads(),
        'mem_total_mb': total_memory_mb(),
        'mem_avail_mb': available_memory_mb(),
        'n_gpu': n_gpu,
        'gpu_vram_mb': vram,
        'gpu_usable_mb': usable,
        'disk_free_mb': free_disk_mb(),
    }
