"""pyqcd 并行子包：本机资源探测（CPU 线程 / 内存 / GPU / 磁盘）。

只提供只读的资源快照，不做任务调度、不启动子进程、不依赖任何分布式运行时。
``detect_resources`` 汇总全部字段，``cpu_threads`` / ``gpu_info`` 等可按需单独调用。

中文说明（模块级）
------------------
1. 模块定位
   ``pyqcd.parallel`` 是纯只读的本机资源探测层，供调用方（脚本、agent 或
   上层调度器）决定 batch 大小、worker 进程数或显存预算。它明确不承担任务
   调度/子进程管理；历史上与 MPI 相关的任务级并行接口已整体删除，当前包
   只保留资源快照与按需惰性导出。

2. 背景与算法/约定
   - CPU 线程数：优先 ``os.sched_getaffinity(0)`` 的长度（尊重 taskset 绑定），
     失败回退 ``os.cpu_count()``，再失败回退 1。
   - 内存：读取 Linux ``/proc/meminfo`` 的 ``MemTotal`` 与 ``MemAvailable``
     （KB → MB 整除 1024），不可用时返回 ``None``。
   - GPU：优先 PyTorch ``torch.cuda.device_count()/get_device_properties(0)``
     （需 ``torch.cuda.is_available()``）；失败回退 ``nvidia-smi`` 查询每卡
     总显存（100ms 级超时 10s）并用第一块容量代表；``usable_vram = 0.8 *
     per-GPU VRAM``（库内约定用户使用 80% 显存）。无 GPU 且探测明确判无返回
     ``(0, 0, 0)``；所有探测器都失败返回 ``(None, None, None)``。
   - 磁盘：``shutil.disk_usage(path).free // 2**20``，失败返回 ``None``。
   - 本包通过模块级 ``__getattr__`` 惰性解析导出函数：``__all__`` 中所有名称
     都可直接 ``from pyqcd.parallel import ...``，但导入本包本身只导入
     ``detect_resources/cpu_threads/gpu_info``（_resources 顶层不导入 torch）。

3. 主要公开 API 一览
   - ``detect_resources() -> dict``：返回
     ``cpu_threads/mem_total_mb/mem_avail_mb/n_gpu/gpu_vram_mb/gpu_usable_mb/
     disk_free_mb`` 完整快照；
   - ``cpu_threads() -> int``：可用 CPU 线程数；
   - ``total_memory_mb() -> int or None``：物理内存总量（MB）；
   - ``available_memory_mb() -> int or None``：当前可用内存（MB）；
   - ``gpu_info() -> (n_gpu, vram_per_gpu_mb, usable_vram_mb)``；
   - ``free_disk_mb(path='.') -> int or None``：指定路径所在磁盘空闲 MB；
   - 模块级辅助：``__getattr__(name)``（从 ``_resources`` 惰性取属性并缓存）、
     ``__dir__()``（补全名称列表）。

4. 数据流 / 上下游
   上游：Linux 内核 procfs、nvidia-smi、PyTorch CUDA 查询；下游：被
   ``pyqcd.pipeline`` 的环境诊断、外部运维脚本或测试调用；不写文件、不改变
   后端或全局状态。与 ``pyqcd.tools`` 的后端切换无关（本包不调用
   ``set_backend``）。

5. 最小使用示例
   ::

       from pyqcd.parallel import detect_resources, gpu_info
       print(detect_resources())
       n_gpu, vram_mb, usable_mb = gpu_info()

6. 注意事项与边界
   - 所有探测均为 best-effort，使用宽泛 ``except Exception`` 降级为 ``None``/
     ``0``/``'n/a'``，调用方必须处理 ``None``。
   - ``gpu_info`` 的语义：``(0,0,0)`` 表示已知无 GPU（如 torch 明确报告
     device_count=0 且 nvidia-smi 无卡）；``(None,None,None)`` 表示探测失败、
     无法判断；不要混淆。
   - ``gpu_info`` 在 torch 可用时只读取 ``device_properties(0)`` 的显存来代表
     每卡容量，多型号异构 GPU 的容量差异不会被区分。
   - ``free_disk_mb`` 的默认路径为当前工作目录 ``'.'``；磁盘探测不保证并发
     时刻一致性。
   - 本模块不做任何并行计算/资源预留，返回值仅供启发式决策。
"""
# 常用入口直接导入；其余 __all__ 名称可由模块级 __getattr__ 惰性解析
from ._resources import detect_resources, cpu_threads, gpu_info

__all__ = [
    "detect_resources", "cpu_threads", "gpu_info", "total_memory_mb",
    "available_memory_mb", "free_disk_mb",
]


def __getattr__(name):
    """惰性解析：探测函数都在 ``_resources`` 里，导入本包不触发任何探测。

    目的
    ----
    PEP 562 风格模块属性回退：当访问 ``pyqcd.parallel`` 上尚未绑定的名称
    （例如 ``total_memory_mb``、``detect_resources`` 被 ``from ... import``
    按需取用，或直接属性访问）时，从 ``_resources`` 查找、缓存到本模块全局
    命名空间并返回，避免重复 getattr。

    参数
    ----
    name : str
        请求的属性名；应当存在于 ``_resources`` 中（通常为 ``__all__`` 内名称）。

    返回
    ----
    object
        ``_resources`` 模块中同名属性（函数/对象）。

    异常
    ----
    AttributeError
        当 ``_resources`` 中也不存在该名称时抛出，消息包含模块名与属性名；
        不会触发导入期探测或文件访问。

    Notes
    -----
    - 这里用 ``from . import _resources`` 而非顶层 import，保持导入轻量；
      ``_resources`` 顶层本身只依赖标准库 ``os``/``shutil``，不会读取内存/GPU。
    - 首次取用后会写入本模块 ``globals()``，后续属性访问不再走 ``__getattr__``。
    - 未知名称（包括私有名）统一抛 ``AttributeError``，不返回 ``None``。
    """
    # 延迟导入实现模块，查找并缓存属性（不触发实际资源探测）
    from . import _resources

    try:
        value = getattr(_resources, name)
    except AttributeError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}") from None
    # 首次取用后写入模块全局命名空间，后续访问不再走 __getattr__
    globals()[name] = value
    return value


def __dir__():
    """返回模块当前名称与 ``__all__`` 的排序并集供自动补全。

    目的
    ----
    保证 ``dir(pyqcd.parallel)`` 能看到全部公开探测函数名（即使尚未被
    ``__getattr__`` 缓存），便于交互式环境/agent 发现 API。

    返回
    ----
    list[str]
        去重升序列表：``globals()`` 的键与 ``__all__`` 的并集。

    Notes
    -----
    纯元数据操作，不触发任何资源探测。
    """
    return sorted(set(globals()) | set(__all__))
