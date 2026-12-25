"""诊断 CUDA 快速路径是否真的生效（``python -m pyqcd --gpu-probe``）。

定位与职责
----------
``pyqcd.einsum`` 的契约允许原生路径失败时静默回落（只警告一次，数值保持
正确），这使得"GPU 很慢"很难解释：计时看起来像"PyQCD 慢"，实际可能是
kernels 根本没跑。本模块直接回答三个问题：构建能否看见设备？CUDA 归档是否
导出拓扑入口？做一次极小收缩经过该入口是否与参考结果一致？

核心公开 API
------------
* :func:`probe` —— 收集完整诊断报告（构建信息、cupy 版本、设备、归档状态、
  kernel 开关、逐 dtype 探测结果、verdict 与 hints）。
* :func:`format_report` —— 把 :func:`probe` 的字典渲染为多行中文/英文混合
  报告（``python -m pyqcd --gpu-probe`` 的文本输出）。
* 内部按步骤用 :func:`_dtype_line` / :func:`_kernel_status` /
  :func:`_format_kernel_status` / :func:`_format_cuda_archive` 拼装。

为什么按 dtype 分节
-------------------
拓扑 dtype 契约有 **四类平权** dtype（``complex128`` / ``complex64`` /
``float64`` / ``float32``），每类仅由自己的原生 2x2 实测启用。因此报告带
逐 dtype 分节（``report["dtypes"]``），直接取自
``_kernel_cuda.probe_dtypes()``：整站一句"fallback"说不清到底哪类 dtype
需要重编译，也不能因为一类失败就否定其余三类。

数据流
------
:func:`_kernel_status` 先查 ``_kernel_cuda.enabled()``，再查
``cuda._program.topology_binding_report()`` 是否导出符号，然后对
``_kernel_cuda.probe_dtypes()`` 中第一个可用的契约 dtype，用 cupy 构造 2×2
矩阵跑 ``try_topology_apply("ij,jk->ik", ...)``，与 CPU ``np.einsum`` 结果
按 ``_kernel_cuda._PROBE_TOLERANCE[dtype_name]`` 的相对/绝对口径比对。
:func:`probe` 再依据状态与可用 dtype 计算 ``verdict`` 与 `hints`。

约定与边界
----------
* 诊断函数**绝不抛异常给用户**：除 ``format_report`` 依赖完整报告结构外，
  probe 内的设备查询、内核探测均被 try/except 包裹并转成报告字段；
* 无 cupy 或 ``PYQCD_EINSUM_KERNEL_CUDA=0`` 属于预期安装形态，报告为
  ``cupy-missing`` / ``disabled`` 而非错误；
* 判定"部分可用"必须同时满足：至少一个 dtype 的 ``ok`` 为真，且
  :func:`_kernel_status` 的 ``verified`` 非空（端到端真的对上过），否则按
  "NOT active — results fall back" 处理；
* 容差映射来自内核模块（单精度 1e-4、双精度 1e-9 量级），本模块不写死绝对
  阈值，避免与原生自证探测用两把尺子；
* 只读：不修改任何配置、不触发编译、不吞并真实计算结果。

最小使用示例（仅文档）
----------------------
>>> from pyqcd.einsum._probe import _dtype_line, _format_kernel_status
>>> _dtype_line({"complex128": {"ok": True}})
'complex128=ok'
>>> _dtype_line({})
'n/a — no dtype probe ran'
>>> _format_kernel_status(None)
'n/a — no CUDA kernel in this installation'
>>> from pyqcd.einsum._probe import _format_cuda_archive
>>> _format_cuda_archive(None)
'n/a — not checked'
>>> _format_cuda_archive({"status": "ready", "path": "/tmp/x.so", "present": True, "exported": True})
'ready path=/tmp/x.so present=True exported=True'
"""

from __future__ import annotations

from typing import Any

#: 最小验证方程：2×2 矩阵乘，足以触发 GEMM 路径且结果可手工核对。
_PROBE_EQUATION = "ij,jk->ik"


def _cupy():
    """尝试导入 ``cupy`` 并返回模块对象；未安装时返回 ``None``。

    返回
    ----
    module | None:
        可导入的 ``cupy`` 模块；``ImportError`` 时返回 ``None``（不抛错，
        供调用方给出 ``cupy-missing`` 诊断）。
    """
    try:
        import cupy  # noqa: F401
    except ImportError:
        return None
    return cupy


def _dtype_line(dtypes: Any) -> str:
    """渲染 ``complex128=ok complex64=fail(stage=native: ...) ...``。

    The per-dtype facts come from the kernel probe; this only renders them, in
    contract order, with the real stage and detail text for the failing ones.

    参数
    ----
    dtypes:
        ``{dtype_name: {"ok": bool, "stage": str, "detail": str}}``（也接受
        非字典/空值）；非字典或空时返回固定提示。

    返回
    ----
    str:
        单行摘要；每个 dtype 按传入顺序展示（字典保序即契约顺序），通过写
        ``name=ok``，失败写 ``name=fail(stage=<stage>: <detail>)``，缺字段用
        ``unknown``/``no detail recorded`` 占位。
    """
    if not isinstance(dtypes, dict) or not dtypes:
        return "n/a — no dtype probe ran"
    parts = []
    for name, record in dtypes.items():
        record = record if isinstance(record, dict) else {}
        if record.get("ok"):
            parts.append(f"{name}=ok")
        else:
            stage = record.get("stage") or "unknown"
            detail = record.get("detail") or "no detail recorded"
            parts.append(f"{name}=fail(stage={stage}: {detail})")
    return " ".join(parts)


def _kernel_status() -> dict[str, Any]:
    """探测四类契约 dtype，并跑一次端到端收缩验证。

    Returns ``{"state", "detail", "dtypes", "verified"}``:

    * ``state`` stays inside the set the existing diagnostics contract allows
      (``ok`` / ``fallback`` / ``mismatch`` / ``call-failed`` / ``disabled`` /
      ``cupy-missing``);
    * ``detail`` always carries the per-dtype verdict (``complex128=ok
      complex64=fail(stage=native: ...) ...``);
    * ``dtypes`` is the per-dtype fact table from ``_kernel_cuda.probe_dtypes()``;
    * ``verified`` is the dtype the 2x2 end-to-end comparison actually agreed on
      (``None`` if none did) — ``state`` alone cannot tell "one dtype verified,
      the rest fall back" from "nothing ran".

    The end-to-end dtype is the **first available contract dtype**, not a
    hard-wired ``complex64``: one failing dtype must not condemn the other three.

    返回
    ----
    dict[str, Any]:
        四键字典（见上）。各 ``state`` 含义：

        * ``cupy-missing``：未安装 cupy；
        * ``disabled``：``_kernel_cuda.enabled()`` 为假（环境变量关闭或无库）；
        * ``fallback``：归档未导出拓扑入口、无可用 dtype、入口返回 ``None``，
          或仅部分 dtype 可用；
        * ``call-failed``：入口调用本身抛异常；
        * ``mismatch``：入口返回了结果但与 numpy 不一致（形状/dtype/误差）；
        * ``ok``：全部注册 dtype 均 ``ok`` 且首个可用 dtype 端到端一致。

    备注
    ----
    本函数不捕获 ``probe_dtypes``/``topology_binding_report`` 自身意外抛出的
    非预期错误（由 :func:`probe` 外层兜底成 ``probe-failed``）；所有分支都
    尽量把 ``dtypes`` 摘要塞进 ``detail``，便于一行读懂失败范围。
    """
    from . import _kernel_cuda as kernel

    def result(state: str, detail: str, dtypes: Any = None,
               verified: str | None = None) -> dict[str, Any]:
        """组装统一四键结果字典（``dtypes`` 为空时归一为 ``{}``）。"""
        # 统一报告形状：任何分支都返回相同四个键，避免调用方缺键。
        return {"state": state, "detail": detail, "dtypes": dtypes or {},
                "verified": verified}

    cupy = _cupy()
    if cupy is None:
        return result("cupy-missing", "install cupy: pip install \"pyqcd[cuda]\"")
    if not kernel.enabled():
        return result("disabled",
                      "PYQCD_EINSUM_KERNEL_CUDA=0 is set, or the library is absent")

    from .cuda import _program

    archive = _program.topology_binding_report()
    if not archive["exported"]:
        # 归档都没导出入口就不必再跑 dtype 探测（dtypes 保持空）。
        return result("fallback", archive["detail"], {})

    import numpy as np

    # 逐 dtype 原生探测：每个 dtype 独立 2x2 自证，不交叉影响。
    dtypes = kernel.probe_dtypes()
    summary = _dtype_line(dtypes)
    available = [name for name, record in dtypes.items()
                 if isinstance(record, dict) and record.get("ok")]
    if not available:
        # 四类全失败：逐类原因必须都在 detail 里，不许只说一句"回落"。
        return result("fallback",
                      f"the topology entry did not run for any contract dtype: "
                      f"{summary}", dtypes)

    dtype_name = available[0]                      # 契约内第一个可用（顺序即契约序）
    dtype = np.dtype(dtype_name)
    left = cupy.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
    right = cupy.asarray([[5.0, 6.0], [7.0, 8.0]], dtype=dtype)
    try:
        actual = kernel.try_topology_apply(_PROBE_EQUATION, (left, right))
    except Exception as error:  # noqa: BLE001 - diagnostics only
        return result("call-failed",
                      f"{type(error).__name__}: {error}; dtypes: {summary}", dtypes)
    if actual is None:
        # 入口返回 None 表示它内部判定不可用；取最近一次失败原因补充 detail。
        reason = kernel.LAST_FAILURE.get("reason") or "unknown reason"
        return result("fallback",
                      f"topology entry did not run: {reason}; dtypes: {summary}",
                      dtypes)

    # 在 CPU 上重算同一 2x2 GEMM 作为参考（把 cupy 数组先搬到主机）。
    expected = np.einsum(
        _PROBE_EQUATION, cupy.asnumpy(left), cupy.asnumpy(right))
    got = cupy.asnumpy(actual)
    # 容差与 ``_kernel_cuda._probe_dtype`` **同一份映射**（相对口径：单精度 1e-4、
    # 双精度 1e-9）。写死一个绝对值会让 complex128/float64 的对照失去意义，也会和
    # 原生探测用两把尺子。
    tolerance = float(kernel._PROBE_TOLERANCE[dtype_name])
    # 绝对容差按参考结果量级缩放；全零结果时退化为 tolerance 本身。
    scale = float(np.max(np.abs(expected))) or 1.0
    agrees = (got.shape == expected.shape and got.dtype == dtype
              and bool(np.allclose(got, expected, rtol=tolerance,
                                   atol=tolerance * scale)))
    if not agrees:
        observed = (f"shape {tuple(got.shape)} dtype {got.dtype} "
                    f"max|diff|={float(np.max(np.abs(got - expected))):.3e}"
                    if got.shape == expected.shape else
                    f"shape {tuple(got.shape)} != {tuple(expected.shape)}")
        return result("mismatch",
                      f"topology entry disagreed with numpy on {dtype_name} "
                      f"({observed}, rtol={tolerance:g}); dtypes: {summary}",
                      dtypes)
    if len(available) == len(dtypes):
        return result("ok",
                      f"topology entry returned the reference result for "
                      f"{dtype_name}; dtypes: {summary}", dtypes, dtype_name)
    return result("fallback",
                  f"only some contract dtypes can run the topology entry "
                  f"(verified {dtype_name} end to end); dtypes: {summary}",
                  dtypes, dtype_name)


def probe() -> dict[str, Any]:
    """返回描述当前安装中 GPU 快速路径状态的诊断字典。

    返回
    ----
    dict[str, Any]:
        固定结构（所有分支都含以下键）：

        * ``build_info``：``build_info()`` 的快照；
        * ``cupy``：cupy 版本字符串或 ``None``；
        * ``device``：设备名/不可用原因/``None``；
        * ``cuda_archive``：``topology_binding_report()`` 结果（路径/是否
          存在/是否导出等）；
        * ``kernel_enabled``：``_kernel_cuda.enabled()`` 结果或 ``None``；
        * ``kernel_status``：``{"state", "detail"}`` 或精简原因；
        * ``dtypes``：逐 dtype 探测表（无设备/缺 cupy 时为空字典）；
        * ``verdict``：一句话结论；
        * ``hints``：修复建议/错误细节字符串列表；
        * 可见设备时额外带 ``compute_capability``（如 ``"8.6"``）。

    备注
    ----
    按"缺 cupy → 无可见设备 → 正常探测"逐层短路；任何未预期异常被兜底为
    ``probe-failed``，保证诊断入口永远返回可打印报告而不是抛异常。
    """
    from . import build_info

    info = build_info()
    cupy = _cupy()
    report: dict[str, Any] = {
        "build_info": info,
        "cupy": None if cupy is None else cupy.__version__,
        "device": None,
        "cuda_archive": None,
        "kernel_enabled": None,
        "kernel_status": None,
        "dtypes": {},
        "verdict": "",
        "hints": [],
    }
    from .cuda import _program

    # 归档检查不依赖 cupy/GPU，先查（即使无 cupy 也能提示安装/构建问题）。
    report["cuda_archive"] = _program.topology_binding_report()
    if cupy is None:
        report["verdict"] = "cupy missing — GPU kernels cannot receive numpy data"
        report["kernel_status"] = {"state": "cupy-missing",
                                   "detail": "cupy is not importable"}
        report["hints"].append('pip install "pyqcd[cuda]"')
        return report

    try:
        device_count = int(cupy.cuda.runtime.getDeviceCount())
    except Exception as error:  # noqa: BLE001
        device_count = 0
        report["device"] = f"unavailable ({type(error).__name__}: {error})"
    if device_count == 0:
        # 若上面已写入具体异常，保留它（setdefault）；否则提示无可见设备。
        report.setdefault("device", "no CUDA device visible")
        report["kernel_enabled"] = None
        report["kernel_status"] = {"state": "no-device",
                                   "detail": "cupy is installed but no GPU is visible "
                                             "to this process (check CUDA_VISIBLE_DEVICES)"}
        report["verdict"] = ("no GPU available — pyqcd.einsum runs the CPU/native "
                             "path; GPU kernels cannot be checked")
        report["hints"].append("unset CUDA_VISIBLE_DEVICES or run on a GPU node")
        return report
    try:
        properties = cupy.cuda.runtime.getDeviceProperties(0)
        report["device"] = properties["name"].decode()
        report["compute_capability"] = (
            f"{properties['major']}.{properties['minor']}")
    except Exception as error:  # noqa: BLE001
        report["device"] = f"unavailable ({type(error).__name__}: {error})"

    from . import _kernel_cuda as kernel

    try:
        report["kernel_enabled"] = bool(kernel.enabled())
        outcome = _kernel_status()
        report["kernel_status"] = {"state": outcome["state"],
                                   "detail": outcome["detail"]}
        report["dtypes"] = outcome["dtypes"]
        status = outcome["state"]
        detail = outcome["detail"]
        verified = outcome["verified"]
    except Exception as error:  # noqa: BLE001 - 诊断必须给出结论而不是抛异常
        report["kernel_status"] = {"state": "probe-failed",
                                   "detail": f"{type(error).__name__}: {error}"}
        report["verdict"] = "GPU probe failed — see kernel_status"
        report["hints"].append(str(error))
        return report

    # 把四类 dtype 的探测结果分成可用/缺失两组，用于生成更精确的 verdict。
    available = [name for name, record in report["dtypes"].items()
                 if isinstance(record, dict) and record.get("ok")]
    missing = [name for name, record in report["dtypes"].items()
               if not (isinstance(record, dict) and record.get("ok"))]
    if status == "ok":
        report["verdict"] = "CUDA fast path is active"
    elif status == "mismatch":
        # 原生真的跑了但数字不对：这既不是"回落"也不是"没问题"，必须如实说。
        report["verdict"] = ("CUDA fast path ran but disagreed with numpy — "
                             "results through the topology entry are not trustworthy")
        report["hints"].append(detail)
    elif available and missing:
        # 部分可用：既不能说 active（有 dtype 在回落），也不能说 NOT active
        # （其余 dtype 真的在跑原生）。逐类点名，方便对照 dtypes 那一行。
        # "部分可用"的判据是**真的有一类端到端对上**（verified 非空）：四类探测都
        # 声称通过却仍未下发，那就不是"部分可用"，而是回落。
        if verified is None:
            report["verdict"] = "CUDA fast path is NOT active — results fall back"
            report["hints"].append(detail)
            if info.get("backend") != "cuda":
                report["hints"].append(
                    f"build_info() backend is {info.get('backend')!r}, not 'cuda'")
            return report
        report["verdict"] = (
            "CUDA fast path is partially active — dtype(s) "
            f"{', '.join(missing)} fall back")
        report["hints"].append(detail)
        # 为每个缺失 dtype 补一条 stage/detail 级修复提示。
        for name in missing:
            record = report["dtypes"].get(name) or {}
            report["hints"].append(
                f"{name}: {record.get('stage') or 'unknown'} — "
                f"{record.get('detail') or 'no detail recorded'}")
    else:
        report["verdict"] = "CUDA fast path is NOT active — results fall back"
        report["hints"].append(detail)
        if info.get("backend") != "cuda":
            report["hints"].append(
                f"build_info() backend is {info.get('backend')!r}, not 'cuda'")
    return report


def _format_kernel_status(status: Any) -> str:
    """渲染 ``kernel_status``；``None`` 时给出可读缺省说明。

    Without ``cupy`` (CPU-only install) the probe has nothing to report here; a
    ``None`` status used to raise ``TypeError`` instead of printing a line.

    参数
    ----
    status:
        ``{"state": str, "detail": str}`` 形态的字典，或假值/``None``。

    返回
    ----
    str:
        假值时为 ``"n/a — no CUDA kernel in this installation"``；否则组合
        ``"state — detail"``（无 detail 时只输出 state）。
    """
    if not status:
        return "n/a — no CUDA kernel in this installation"
    state = status.get("state", "unknown")
    detail = status.get("detail", "")
    return f"{state} — {detail}" if detail else str(state)


def _format_cuda_archive(archive: Any) -> str:
    """渲染 ``cuda_archive`` 报告（路径、存在性、是否导出入口）。

    参数
    ----
    archive:
        ``topology_binding_report()`` 的字典（含 ``status``/``path``/
        ``present``/``exported``）；非字典时返回 ``"n/a — not checked"``。

    返回
    ----
    str:
        单行摘要；缺失键用 ``unknown`` 占位。
    """
    if not isinstance(archive, dict):
        return "n/a — not checked"
    return (
        f"{archive.get('status', 'unknown')} "
        f"path={archive.get('path', 'unknown')} "
        f"present={archive.get('present')} "
        f"exported={archive.get('exported')}"
    )


def format_report(report: dict[str, Any]) -> str:
    """把 :func:`probe` 返回的报告渲染成多行文本。

    参数
    ----
    report:
        :func:`probe` 的结构化报告；必须包含 ``build_info``/``cupy``/
        ``device``/``cuda_archive``/``kernel_enabled``/``kernel_status``/
        ``dtypes``/``verdict``/``hints`` 等键（缺失会抛 ``KeyError``）。

    返回
    ----
    str:
        以换行连接的文本报告：``build_info`` 摘要、cupy 版本、设备与算力、
        归档状态、内核开关/状态、逐 dtype 摘要、verdict，之后每行一个 hint。
    """
    info = report["build_info"]
    lines = [
        "GPU probe",
        f"  build_info     : backend={info.get('backend')} "
        f"native_available={info.get('native_available')} "
        f"array_backend={info.get('array_backend')}",
        f"  cupy           : {report['cupy']}",
        f"  device         : {report['device']} "
        f"(compute {report.get('compute_capability', '?')})",
        f"  cuda archive   : {_format_cuda_archive(report.get('cuda_archive'))}",
        f"  kernel enabled : {report['kernel_enabled']}",
        "  kernel status  : " + _format_kernel_status(report.get("kernel_status")),
        f"  dtypes         : {_dtype_line(report.get('dtypes'))}",
        f"  verdict        : {report['verdict']}",
    ]
    for hint in report["hints"]:
        lines.append(f"  hint           : {hint}")
    return "\n".join(lines)
