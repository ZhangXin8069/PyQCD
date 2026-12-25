"""qcd-einsum 的缓存原语：有界 LRU + 命中统计 + 总开关。

定位与职责
----------
匹配器（:func:`._specialize.match`、:func:`._equivalence.normalize_equation`）
与规划器（``_find_path`` / ``_measure_steps``）反复询问的是"同一结构对应的
答案"，答案只随结构变化。本模块提供统一的缓存基础设施，让这些层不用各自
选择 ``functools.lru_cache`` / 裸 dict，并且能统一关闭、清空与观测命中情况。

为什么单独抽一层
----------------
匹配器（:func:`._specialize.match`、:func:`._equivalence.normalize_equation`）与
规划器（``_find_path`` / ``_measure_steps``）问的都是"同一结构反复问同一个问题"，
答案只随结构变化。此前这些位置有的用 ``functools.lru_cache``、有的用裸 dict、有的
什么都不缓存，**既没有统一开关，也没有命中统计**——于是"缓存到底有没有生效"只能靠
读代码猜。

本模块只提供原语，不替调用方决定缓存键：

* :class:`LRUCache` —— 线程安全、有界、带 ``hits/misses/stores/evictions`` 的 LRU；
* :func:`enabled` —— 三态解析：显式参数 > ``PYQCD_EINSUM_CACHE`` > 缺省开启；
* :func:`stats` / :func:`clear` —— 汇总/清空全部已注册缓存。

公开 API 与数据流
-----------------
* ``LRUCache(name, maxsize=4096)`` 实例化即自动登记进模块级 ``_REGISTRY``，
  不需要调用方再手动挂接；之后 :func:`stats` / :func:`clear` / :func:`registered`
  覆盖全部缓存。调用方通常以 ``"specialize.match"``、``"equivalence.normalize"``
  这类带模块前缀的名字避免重名覆盖。
* :func:`stats` 返回 ``{"enabled": bool, "caches": {name: info_dict}}``，
  供诊断/测试断言当前缓存是否真的被用到。
* 所有读写方法都接受可选关键字 ``use: bool | None``，直接透传给
  :func:`enabled`；显式传入时压过环境变量。

关闭时的语义
------------
``enabled()`` 为假时调用方**既不读也不写**缓存（``get`` 返回缺省、``put`` 直接丢弃），
因此关闭不会留下"半热"状态，也不会让统计里出现假命中。

统计口径
--------
``hits`` = 命中次数；``misses`` = 未命中次数；``stores`` = 写入次数；
``evictions`` = 因超界被淘汰的次数；``size`` / ``maxsize`` = 当前/上限条数。
``hit_rate`` 只在有查询时给出（``hits / (hits + misses)``），否则为 ``None``。

约定与边界
----------
* 环境变量 **在每次调用时** 读取（与 ``PYQCD_EINSUM_EQUIVALENCE`` 一致），
  同进程内改环境变量即时生效；非 ``0/false/off/no`` 的任意值都视为开启。
* ``maxsize`` 按**条数**计（不是字节数），必须 ≥1；超界按最近最少使用
  （LRU）从队首淘汰。
* ``put`` 对已存在的键会覆盖值并刷新为最新（``move_to_end``），同时仍计入
  ``stores``；若覆盖后未超界则不计淘汰。
* 关闭期间不更新 ``hits/misses/stores/evictions``（避免出现"关了却仍有统计"
  的自相矛盾报告）；``LRUCache.clear`` 不受开关影响，总是清空并归零。
* 锁是每实例独立的 ``threading.Lock``；统计读取与清空都在锁内完成。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum._cache import LRUCache, enabled, stats
>>> enabled(True)
True
>>> cache = LRUCache("demo.example", maxsize=2)
>>> cache.put("k1", 10)
>>> cache.get("k1")
10
>>> cache.get("nope", default=-1)
-1
>>> info = cache.info()
>>> info["hits"], info["misses"], info["stores"]
(1, 1, 1)
>>> cache.put("k2", 20); cache.put("k3", 30)   # k1 被 LRU 淘汰
>>> cache.get("k1") is None
True
>>> "demo.example" in stats()["caches"]
True
>>> cache.get("k2", use=False) is None
True
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any, Iterable

__all__ = [
    "CACHE_ENV",
    "LRUCache",
    "clear",
    "enabled",
    "registered",
    "stats",
]

#: 缓存总开关：``0/false/off/no`` 关闭；缺省 ``"1"``（开启）。
CACHE_ENV = "PYQCD_EINSUM_CACHE"

#: 内部哨兵：区分"键不存在"与"缓存值恰好就是该对象"（当前实现返回 default 时
#: 未用哨兵，仅保留约定/未来扩展占位）。
_MISS = object()


def enabled(value: bool | None = None) -> bool:
    """解析缓存是否启用：显式参数 > 环境变量 > 缺省开启。

    参数
    ----
    value:
        三态开关。``True``/``False`` 直接返回布尔化结果，不再看环境变量；
        ``None`` 时读取 :data:`CACHE_ENV`（``PYQCD_EINSUM_CACHE``）。

    返回
    ----
    bool:
        环境变量缺失时缺省开启；值（去空白、小写）为 ``"0"``/``"false"``/
        ``"off"``/``"no"`` 时关闭，其它值开启。

    备注
    ----
    在**调用时**求值，与 ``PYQCD_EINSUM_EQUIVALENCE`` / ``_AS_EQUIVALENCE`` 一致，
    因此同进程内改环境变量即时生效。
    """
    if value is not None:
        return bool(value)
    return os.environ.get(CACHE_ENV, "1").strip().lower() not in (
        "0", "false", "off", "no")


class LRUCache:
    """线程安全的有界 LRU 缓存，带命中统计与自动注册。

    参数
    ----
    name:
        缓存名（用于统计与注册表键）；建议带模块前缀避免同名覆盖。
    maxsize:
        最多保存的条目数，必须 ≥1；超出后按最久未使用淘汰。

    异常
    ----
    ValueError:
        ``maxsize < 1``。

    实例属性（只读语义由方法保证）
    ------------------------------
    ``name`` / ``maxsize`` / ``_data`` (``OrderedDict``) / ``_lock``
    （``threading.Lock``）及 ``_hits/_misses/_stores/_evictions`` 计数。

    线程模型
    --------
    所有读写与统计都在 ``self._lock`` 内完成；因此多线程并发 ``get``/``put``
    不会破坏 OrderedDict 顺序或计数一致性。锁粒度是整实例，若单实例热路径竞争
    严重，调用方可按线程/功能拆分实例。

    备注
    ----
    实例化即注册（而不是让调用方再显式挂一次）：:func:`stats` / :func:`clear`
    才能对全部缓存一视同仁，"新加一个缓存却忘了挂统计"这类漏无从发生。代价是
    名字即键——后建的同名实例会顶掉前者，所以名字一律带模块前缀
    （``specialize.match`` / ``equivalence.normalize``）。
    """

    __slots__ = ("name", "maxsize", "_data", "_lock", "_hits", "_misses",
                 "_stores", "_evictions")

    def __init__(self, name: str, maxsize: int = 4096) -> None:
        """校验 ``maxsize``、初始化空 LRU/锁/计数，并把实例登记进全局注册表。"""
        if maxsize < 1:
            raise ValueError(f"maxsize 必须为正：{maxsize!r}")
        self.name = str(name)
        self.maxsize = int(maxsize)
        self._data: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = self._misses = self._stores = self._evictions = 0
        # 实例化即注册（而不是让调用方再显式挂一次）：:func:`stats` / :func:`clear`
        # 才能对全部缓存一视同仁，"新加一个缓存却忘了挂统计"这类漏无从发生。代价是
        # 名字即键——后建的同名实例会顶掉前者，所以名字一律带模块前缀
        # （``specialize.match`` / ``equivalence.normalize``）。
        _REGISTRY[self.name] = self

    # -- 读写 ---------------------------------------------------------------
    def get(self, key: Any, default: Any = None,
            *, use: bool | None = None) -> Any:
        """读取 ``key``；命中返回缓存值，未命中或缓存关闭返回 ``default``。

        参数
        ----
        key:
            可哈希缓存键。
        default:
            未命中/关闭时的返回值（任意对象，可为 ``None``）。
        use:
            可选的本实例开关覆盖（``None`` 走 :func:`enabled` 环境判定）。

        返回
        ----
        Any:
            命中值（会被刷新为最近使用）或 ``default``。

        备注
        ----
        缓存关闭时**不碰** ``_data`` 也不更新计数；命中时用 ``move_to_end``
        把键移到 OrderDict 末尾（最新端），淘汰从队首（最旧端）发生。
        """
        # 开关判定必须排在碰 ``_data`` 与计数器之前：关闭就意味着**既不读也不计**。
        # 曾经把计数放在判定之后，报告里于是出现 ``enabled=false`` 却带非零 misses 的
        # 自相矛盾行，排查时会被引向"缓存没关干净"的错误结论。
        if not enabled(use):
            return default
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)          # 真 LRU：命中即刷新
                self._hits += 1
                return self._data[key]
            self._misses += 1
            return default

    def put(self, key: Any, value: Any, *, use: bool | None = None) -> None:
        """写入 ``key -> value``；缓存关闭时直接丢弃（不写、不计数）。

        参数
        ----
        key:
            可哈希缓存键。
        value:
            要保存的值（任意对象）。
        use:
            可选的开关覆盖。

        行为
        ----
        * 已存在的键会被覆盖并刷新为最新；
        * 每次实际写入 ``stores += 1``；
        * 写入后若条数超过 ``maxsize``，循环从最旧端淘汰并累加 ``evictions``
          （单次写入最多淘汰一条，除非极端并发下已有超界状态，因此用 while 兜底）。
        """
        # 与 ``get`` 对称：不写，也不累计 stores/evictions。否则关闭期间 stores 一直
        # 在涨而 size 恒为 0，两个字段各自看都"合理"，比 get 的假未命中更难发现。
        if not enabled(use):
            return
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            self._stores += 1
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)
                self._evictions += 1

    def pop(self, key: Any, default: Any = None, *,
            use: bool | None = None) -> Any:
        """移除并返回 ``key`` 对应的值；不存在或缓存关闭时返回 ``default``。

        参数
        ----
        key:
            要移除的键。
        default:
            不存在时的返回值。
        use:
            可选开关覆盖（关闭时不做任何删除，直接返回 ``default``）。

        备注
        ----
        与 ``get`` 不同，``pop`` 不更新 ``hits/misses`` 计数（它更像管理操作，
        避免诊断时把主动清除算成未命中）。
        """
        if not enabled(use):
            return default
        with self._lock:
            return self._data.pop(key, default)

    # -- 观测 ---------------------------------------------------------------
    def clear(self) -> None:
        """清空全部条目并把四项统计计数归零（不受总开关影响）。"""
        with self._lock:
            self._data.clear()
            self._hits = self._misses = self._stores = self._evictions = 0

    def info(self) -> dict[str, Any]:
        """返回当前缓存状态的统计快照（锁内一次性读取）。

        返回
        ----
        dict[str, Any]:
            ``size``（当前条数）、``maxsize``、``hits``、``misses``、``stores``、
            ``evictions`` 与 ``hit_rate``。``hit_rate`` 为
            ``hits / (hits + misses)``；尚无任何查询时为 ``None``（不拿 0
            冒充"全部未命中"）。

        备注
        ----
        分母只含查询（get）次数，不含 stores/evictions，因此命中率回答的是
        "这次查询省下计算了吗"。负结果（值为 ``None``）照样算命中，例如
        ``_equivalence._NORMALIZE_CACHE`` 存这类值：语料里没有等价写法也一样
        要跑结构分桶与构造式同构，未命中并不便宜。
        """
        with self._lock:
            queries = self._hits + self._misses
            return {
                "size": len(self._data),
                "maxsize": self.maxsize,
                "hits": self._hits,
                "misses": self._misses,
                "stores": self._stores,
                "evictions": self._evictions,
                # 口径是 ``hits / (hits + misses)``：分母只含**查询**，``stores`` 不参与
                # ——命中率回答的是"这次查询省下计算了吗"。负结果（值为 ``None``）照样
                # 算命中，``_equivalence._NORMALIZE_CACHE`` 就存这类值：语料里没有等价
                # 写法一样要跑结构分桶与构造式同构，未命中并不便宜。没有查询时给
                # ``None``，不拿 0 冒充"全都没命中"。
                "hit_rate": (self._hits / queries) if queries else None,
            }

    def __repr__(self) -> str:                       # pragma: no cover - 调试用
        """调试用简写，含缓存名与上限（不读取锁/统计）。"""
        return f"LRUCache({self.name!r}, maxsize={self.maxsize})"


#: 已注册缓存：``name -> LRUCache``。用于 :func:`stats` / :func:`clear`。
_REGISTRY: dict[str, LRUCache] = {}


def registered() -> Iterable[str]:
    """返回全部已注册缓存的名字（排序后的元组）。

    返回
    ----
    tuple[str, ...]:
        名字的字典序快照；在调用瞬间构造，后续新注册不会改变已返回元组。
    """
    return tuple(sorted(_REGISTRY))


def stats() -> dict[str, dict[str, Any]]:
    """汇总全部已注册缓存的统计快照。

    返回
    ----
    dict:
        ``{"enabled": <当前总开关>, "caches": {name: cache.info()}}``；
        ``caches`` 按名字排序，便于测试做稳定断言/输出对比。

    备注
    ----
    每个 ``info()`` 各自加锁，因此与并发写不是全局原子快照；诊断用途足够。
    """
    return {
        "enabled": enabled(),
        "caches": {name: cache.info()
                   for name, cache in sorted(_REGISTRY.items())},
    }


def clear() -> None:
    """清空所有已注册缓存并归零统计（逐个调用 ``LRUCache.clear``）。"""
    # 先复制值列表，避免 clear 过程中注册表被并发修改（复制后逐个加锁清空）。
    for cache in list(_REGISTRY.values()):
        cache.clear()
