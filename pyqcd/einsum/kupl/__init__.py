"""KUPL（CPU 原生）einsum 后端的包入口。

定位与职责
----------
KUPL 是 ``cpp/kupl/einsum`` 构建出的 CPU 原生库（ctypes 桥），负责把编译期
拓扑步表/执行计划在 CPU 上跑完。本包只导出 ``einsum`` 子模块；真正的加载、
ABI 绑定、plan 编码与执行在 :mod:`pyqcd.einsum.kupl.einsum`，多进程分片
执行在 :mod:`pyqcd.einsum.kupl.multiprocess`。

设计：镜像 ``pyqcu/kupl`` 的目录布局——ctypes 桥不需要编译期依赖，导入本包
不会加载动态库，也不会因缺少 ``libpyqcdeinsum_kupl.so`` 而报错；只有真正调用
``pyqcd.einsum.kupl.einsum.load_plan()`` 等入口时才尝试 ``dlopen``，失败抛
``NativeUnavailable``，由上层回落到纯 Python 规划器/通用执行路径。

核心导出
--------
* ``einsum``：子模块，包含 ``library_path``/``library_report``/``load_plan``/
  ``load_contract``/``load_topology``/``available``/``compile_program``/
  ``execute``/``topology_apply`` 等公开入口；
* （子模块）``einsum.multiprocess``：Spawn 进程池分片执行（可选能力）。

约定
----
* ``__all__`` 仅有 ``"einsum"``；调用方通过 ``from pyqcd.einsum.kupl import
  einsum`` 或 ``pyqcd.einsum.kupl.einsum.<功能>`` 访问；
* 本包不做任何环境/文件系统探测；库路径解析与加载全部延迟到 ``einsum`` 模块
  函数内执行。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum.kupl import einsum as kupl_einsum
>>> hasattr(kupl_einsum, "library_path")
True
>>> kupl_einsum.available() in (True, False)
True
"""

from __future__ import annotations

from . import einsum

__all__ = ["einsum"]
