"""``python -m pyqcd`` — report version, native backend and subpackages.

Usage::

    python -m pyqcd            # version + backend + subpackage list
    python -m pyqcd --version  # version only
    python -m pyqcd --json     # machine-readable
    python -m pyqcd --gpu-probe  # CUDA 快路径探测（可叠加 --json）

中文说明（模块级）
------------------
1. 模块定位
   本模块是 ``python -m pyqcd`` 的 CLI 入口，只做只读诊断与信息打印，
   不执行任何格点 QCD 计算、不写数据文件、不创建目录。它服务于环境排查
   （版本、子包、可选依赖、native einsum 后端、GPU 探测、线程数）。

2. 背景与约定
   - 必需依赖（numpy/h5py/scipy）与可选依赖（torch/matplotlib/cupy）通过
     ``importlib.util.find_spec`` 探测，不真正 import，避免触发重型初始化。
   - ``--gpu-probe`` 才真正调用 ``pyqcd.einsum._probe.probe()`` 检查 CUDA
     快速路径是否实际可用；异常会被捕获并以 JSON/文本报告形式呈现。
   - 普通报告调用 ``pyqcd.einsum.build_info()`` 获取 native 后端信息；若缺少
     原生扩展或导入失败，报告里以 ``{"error": "..."}`` 形式降级展示。
   - 输出默认中文/英文混合标签，保留既有英文键名 ``native backend``、
     ``library``、``build backends``、``subpackages``、``threads``，便于既有
     解析脚本兼容；``--json`` 输出保持 UTF-8、缩进 2 的机器可读 JSON。

3. 主要公开 API 一览
   - ``main(argv=None) -> int``：CLI 参数解析与分派；返回进程退出码 0。
   - ``_present(module)``：探测模块是否可安装导入（不实际导入）。
   - ``_native()``：读取 native 收缩引擎的构建/后端信息。
   - ``_report()``：组装版本/Python/平台/可选依赖/native 的字典报告。

4. 数据流 / 上下游
   被命令行 ``python -m pyqcd`` 直接调用；读取 ``pyqcd.__version__``、
   ``pyqcd.__all__``、``pyqcd.einsum`` 的 ``build_info`` 与
   ``pyqcd.einsum._probe`` / ``_threads``；不写入磁盘，不影响生产管线状态。

5. 最小使用示例
   ::

       python -m pyqcd
       python -m pyqcd --version
       python -m pyqcd --json
       python -m pyqcd --gpu-probe --json

6. 注意事项与边界
   - 所有探测失败都应降级为可读诊断信息而非崩溃（除参数解析错误由 argparse
     处理外）；仅诊断性 try/except 捕获宽泛异常，不要在此加入业务逻辑。
   - ``--version`` 优先级高于其它报告模式（解析后立即返回）。
   - ``--gpu-probe`` 在 ``main`` 内部延迟导入 ``.einsum._probe``，不污染
     普通信息模式的导入开销。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys

from . import __all__ as SUBPACKAGES
from . import __version__

# 可选/必需依赖表：值为空/required 表示必需，其余为安装 extra 提示
_OPTIONAL = {
    "numpy": "required",
    "h5py": "required",
    "scipy": "required",
    "torch": 'pyqcd[torch]',
    "matplotlib": 'pyqcd[plot]',
    "cupy": 'pyqcd[cuda]',
}


def _present(module: str) -> bool:
    """判断模块在当前 Python 环境中是否可被找到（不实际导入）。

    目的
    ----
    供 :func:`_report` 列出可选依赖的安装状态；使用 ``find_spec`` 只查询
    导入系统元数据，不执行模块代码，避免导入 torch/cupy 等重型依赖或触发
    CUDA 初始化。

    参数
    ----
    module : str
        顶层模块名（如 ``"numpy"``、``"torch"``）。

    返回
    ----
    bool
        找到 spec 返回 ``True``；模块不存在返回 ``False``。

    异常
    ----
    不向外抛出异常：``ImportError``（父包缺失/损坏）与 ``ValueError``
    （相对名或非法名称）均被捕获并视为未安装。

    Notes
    -----
    ``find_spec`` 对子模块可能返回 ``None`` 而不报错；本函数只用于顶层依赖探测。
    """
    try:
        # 只查 spec 元数据，不执行目标模块（避免触发 GPU/重依赖初始化）
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _native() -> dict[str, object]:
    """读取 PyQCD 原生收缩引擎的后端/构建信息。

    目的
    ----
    在报告中展示 native backend、原生库路径与构建配置（configured/installed
    backends、notes），便于确认 ``pyqcd.einsum`` 的加速路径。

    返回
    ----
    dict[str, object]
        成功时返回 ``pyqcd.einsum.build_info()`` 的字典；失败时返回
        ``{"error": "<异常类型>: <消息>"}`` 形式的降级字典。

    异常
    ----
    不向外抛出：导入 ``.einsum`` 或调用 ``build_info`` 的任何异常都被捕获，
    以保证 ``python -m pyqcd`` 的诊断入口始终可打印。

    Notes
    -----
    - 这是诊断专用路径，不应用来驱动计算逻辑。
    - 返回 ``dict`` 可能不含 ``"backend"`` 键，调用方需用 ``isinstance`` 检查。
    """
    try:
        # 延迟导入 einsum；build_info 缺失/异常时降级为 error 字段
        from . import einsum as pe

        return pe.build_info()
    except Exception as error:  # pragma: no cover - diagnostics only
        return {"error": f"{type(error).__name__}: {error}"}


def _report() -> dict[str, object]:
    """组装供文本或 JSON 输出的环境信息报告。

    目的
    ----
    收集版本、Python/平台、公开子包清单、可选依赖探测结果以及 native 后端
    信息，供 :func:`main` 在默认与 ``--json`` 模式下统一输出。

    返回
    ----
    dict[str, object]
        键与含义：
        - ``version``：``pyqcd.__version__`` 字符串；
        - ``python`` / ``platform``：Python 与操作系统描述；
        - ``subpackages``：``pyqcd.__all__`` 的列表副本；
        - ``optional_dependencies``：每个依赖的
          ``{"installed": bool, "extra": 安装 extra 提示}``；
        - ``native``：:func:`_native` 的返回值（可能含 ``error``）。

    异常
    ----
    除非 ``__version__``/``__all__`` 等模块属性本身异常，否则不抛出；依赖探测
    与 native 探测均内部降级。

    Notes
    -----
    不检查运行中计算所需的 GPU 实际可用性；那是 ``--gpu-probe`` 的职责。
    """
    # 组装 JSON 可序列化的环境报告（optional_dependencies 逐项探测）
    return {
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "subpackages": list(SUBPACKAGES),
        "optional_dependencies": {
            name: {"installed": _present(name), "extra": extra}
            for name, extra in _OPTIONAL.items()
        },
        "native": _native(),
    }


def main(argv: list[str] | None = None) -> int:
    """``python -m pyqcd`` 的命令行主函数。

    目的
    ----
    解析 CLI 参数并按优先级分派：``--version`` 只打印版本；``--gpu-probe``
    运行 CUDA 快路径探测（可用 ``--json`` 输出机器可读格式）；否则生成完整
    环境报告并打印文本或 JSON。

    参数
    ----
    argv : list[str] or None
        命令行参数列表；``None`` 时 argparse 从 ``sys.argv[1:]`` 读取。

    返回
    ----
    int
        进程退出码，正常路径恒为 ``0``；参数错误由 argparse 抛 SystemExit。

    异常
    ----
    - argparse 对未知选项/多余位置参数抛出 ``SystemExit(2)``；
    - ``--gpu-probe`` 内部探测实现自行处理异常并返回报告；若 ``.einsum``
      导入失败且未被内部捕获，则异常向上传播（属于环境损坏）。

    关键步骤
    --------
    1. 构造 ``ArgumentParser`` 并注册 ``--version``、``--json``、``--gpu-probe``；
    2. 若 ``version``：打印 ``__version__`` 并立即返回；
    3. 若 ``gpu_probe``：延迟导入 ``einsum._probe``，调用 ``probe()``，
       按 ``json`` 标志选择 JSON 或 ``format_report`` 文本输出；
    4. 否则调用 :func:`_report`：``json`` 模式直接打印 JSON 并返回；
    5. 文本模式打印版本/平台行，再按 ``native`` 字典是否含 ``"backend"``
       输出 backend/library/build backends/build notes，或降级打印 unknown；
    6. 打印子包清单、尝试打印线程描述（失败静默跳过）、列出未安装的可选依赖
       （排除 ``required`` 项）后返回 0。

    Notes
    -----
    - 文本输出行首缩进与既有格式保持兼容，便于既有脚本解析；
    - ``threads`` 段使用诊断性 try/except：线程模块缺失不应影响主入口；
    - ``--version`` 优先级高于 ``--gpu-probe`` 与 ``--json``；两者可组合时
      ``--gpu-probe --json`` 生效。
    """
    parser = argparse.ArgumentParser(
        prog="python -m pyqcd",
        description="Report the installed PyQCD version, native backend and "
                    "available subpackages.")
    parser.add_argument("--version", action="store_true",
                        help="print the version only")
    parser.add_argument("--json", action="store_true",
                        help="machine-readable output")
    parser.add_argument("--gpu-probe", action="store_true",
                        help="check whether the CUDA fast path is actually active")
    args = parser.parse_args(argv)

    # --version 优先级最高：只打印版本立即退出
    if args.version:
        print(__version__)
        return 0

    # --gpu-probe：实际探测 CUDA 快路径；支持 --json 输出
    if args.gpu_probe:
        from .einsum import _probe

        report = _probe.probe()
        if args.json:
            import json as _json
            print(_json.dumps(report, indent=2, ensure_ascii=False, default=str))
        else:
            print(_probe.format_report(report))
        return 0

    report = _report()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    # 文本模式逐段输出：版本/平台、native 后端、子包、线程、缺失可选依赖
    native = report["native"]
    print(f"pyqcd {report['version']}  (Python {report['python']})")
    if isinstance(native, dict) and "backend" in native:
        print(f"  native backend : {native['backend']}")
        print(f"  library        : {native['native_library']}")
        build_config = native.get("build_config") or {}
        if build_config:
            configured = ", ".join(build_config.get("configured_backends", [])) or "none"
            installed = ", ".join(build_config.get("installed_backends", [])) or "none"
            print(f"  build backends : configured={configured} installed={installed}")
            for note in build_config.get("notes", []):
                print(f"  build note     : {note}")
    else:
        print(f"  native backend : unknown ({native})")
    print("  subpackages    : " + ", ".join(report["subpackages"]))
    try:
        from .einsum import _threads

        print("  threads        : " + _threads.describe().replace("threads: ", ""))
    except Exception:  # noqa: BLE001 - 诊断信息不应影响入口
        pass
    # 列出未安装的可选依赖（排除 required 必需项）
    missing = [
        f"{name} ({info['extra']})"
        for name, info in report["optional_dependencies"].items()
        if not info["installed"] and info["extra"] != "required"
    ]
    if missing:
        print("  optional not installed: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
