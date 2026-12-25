"""CUDA 原生 einsum 绑定的包入口（Cython 扩展惰性加载）。

定位与职责
----------
CUDA 后端有两类可用入口：

1. **Cython 扩展** ``pyqcd.einsum.cuda.einsum``（本包负责探测/加载）：把指针
   编组放在 C 层并在原生调用期间释放 GIL；构建产物由 ``build-nv.sh`` /
   ``install.sh cuda`` 生成；
2. **ctypes 拓扑桥** :mod:`pyqcd.einsum.cuda._program`：不依赖重新编译 Cython
   扩展即可使用额外的 ``qcd_cuda_topology_apply`` 导出符号（也是 ``_probe``
   使用的对象）。

核心 API
--------
* :func:`compiled_available` —— 编译扩展是否存在且可导入（吞掉
  ``ImportError``/``OSError``，永不抛错）。
* :func:`load` —— 返回已编译扩展模块；缺失时抛带构建提示的 ``ImportError``。
* :func:`backend_info` —— 读取扩展自述的 ``backend_info()``；未构建返回
  ``None``。

约定与边界
----------
* 导入本包**永远不会触发编译**，也不加载动态库（``_compiled_module`` 只在
  函数内调用 ``importlib.import_module(f"{__name__}.einsum")``）；
* 缺少扩展时由上层（``_native`` 等）回落到 KUPL 或纯 Python 路径，本包不
  决定回退策略；
* ``load()`` 的 ``ImportError`` 消息指向构建脚本；原始导入错误作为 ``__cause__``
  保留以便排障；
* ``backend_info`` 名字与返回结构由扩展侧决定（通常为 ``dict``），本包原样
  透传。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum.cuda import compiled_available, backend_info
>>> isinstance(compiled_available(), bool)
True
>>> backend_info() is None or isinstance(backend_info(), dict)
True
"""

from __future__ import annotations

import importlib
from typing import Any

#: 缺少编译扩展时的统一构建提示（指向仓库根目录的构建脚本）。
_BUILD_HINT = (
    "pyqcd.einsum.cuda.einsum is not built; run `bash install.sh cuda` "
    "(or `bash build-nv.sh`) from the repository root"
)


def _compiled_module():
    """导入并返回 Cython 扩展模块 ``pyqcd.einsum.cuda.einsum``。

    返回
    ----
    module:
        编译好的扩展模块；未构建时抛 ``ImportError``/``OSError``（由调用方
        决定吞掉还是转成构建提示）。
    """
    return importlib.import_module(f"{__name__}.einsum")


def compiled_available() -> bool:
    """判断 Cython 编译扩展是否可用（可导入且加载成功）。

    返回
    ----
    bool:
        可导入时为 ``True``；``ImportError`` 或动态库加载失败
        （``OSError``，如架构不匹配/缺 CUDA 运行库）时为 ``False``，不抛错。

    备注
    ----
    每次调用都会走 ``importlib``（其内部有导入缓存，命中后很快），但若扩展
    加载失败不会缓存失败结果；调用方若在热路径上应自行缓存结论。
    """
    try:
        _compiled_module()
    except (ImportError, OSError):
        return False
    return True


def load():
    """加载并返回编译扩展；失败时抛带构建提示的 ``ImportError``。

    返回
    ----
    module:
        ``pyqcd.einsum.cuda.einsum`` 扩展模块。

    异常
    -------
    ImportError:
        扩展未构建或加载失败；消息固定为 :data:`_BUILD_HINT`，原始异常挂在
        ``__cause__`` 上（``raise ... from error``）。
    """
    try:
        return _compiled_module()
    except (ImportError, OSError) as error:
        raise ImportError(_BUILD_HINT) from error


def backend_info() -> dict[str, Any] | None:
    """读取编译扩展自述的后端信息。

    返回
    ----
    dict[str, Any] | None:
        扩展模块 ``backend_info()`` 的返回值；扩展未构建/无法加载时返回
        ``None``（不抛错，供诊断入口使用）。
    """
    try:
        return _compiled_module().backend_info()
    except (ImportError, OSError):
        return None


__all__ = [
    "backend_info",
    "compiled_available",
    "load",
]
