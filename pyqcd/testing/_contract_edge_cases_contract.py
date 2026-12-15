"""Edge cases of the public contraction API.

These are the cases that a "drop-in `opt_einsum` replacement" claim lives or dies
on: every NumPy dtype, ellipsis and repeated labels, scalars, zero-extent
dimensions, non-contiguous operands, every ``optimize`` spelling, ``out=``,
``contract_expression``, ``shared_intermediates`` and the error types for invalid
input. Everything is compared against ``numpy.einsum`` (or ``opt_einsum`` where
the reference is about planning rather than numbers).

``dtype=``/``order=`` are deliberately *not* required to work: ``opt_einsum``
3.4.0 rejects them as well, so matching that behaviour is the compatible one.
"""

from __future__ import annotations

import unittest

import numpy as np

import pyqcd.einsum as pe

RNG = np.random.default_rng(20261108)


def _require_cupy():
    try:
        import cupy
    except ImportError as error:
        raise unittest.SkipTest("cupy is not installed") from error
    try:
        if int(cupy.cuda.runtime.getDeviceCount()) < 1:
            raise unittest.SkipTest("no CUDA device is visible")
    except unittest.SkipTest:
        raise
    except Exception as error:  # noqa: BLE001 - only CUDA runtime failures skip
        if type(error).__name__ == "CUDARuntimeError":
            raise unittest.SkipTest(f"CUDA runtime unavailable: {error}") from error
        raise
    return cupy


def _rel_error(got, ref) -> float:
    got = np.asarray(got)
    ref = np.asarray(ref)
    assert got.shape == ref.shape, f"shape {got.shape} != {ref.shape}"
    if got.dtype == bool or ref.dtype == bool:
        assert np.array_equal(got.astype(bool), ref.astype(bool))
        return 0.0
    scale = max(float(np.max(np.abs(ref))) if ref.size else 1.0, 1e-30)
    return float(np.max(np.abs(got - ref)) / scale) if ref.size else 0.0


def _check(subscripts: str, operands, **kwargs) -> None:
    kwargs.setdefault("kernel_force", "generic")
    got = pe.contract(subscripts, *operands, **kwargs)
    ref = np.einsum(subscripts, *operands, optimize="optimal")
    assert _rel_error(got, ref) <= 1e-10, f"{subscripts}: value mismatch"


def test_all_dtypes() -> None:
    for dtype in (np.float32, np.float64, np.complex64, np.complex128):
        a = RNG.standard_normal((3, 4)).astype(dtype)
        b = RNG.standard_normal((4, 5)).astype(dtype)
        _check("ij,jk->ik", [a, b])
        _check("ij,jk", [a, b])            # implicit output
    _check("ij,jk->ik", [np.arange(6).reshape(2, 3), np.arange(12).reshape(3, 4)])
    _check("ij,jk->ik", [np.eye(3, dtype=bool), np.eye(3, dtype=bool)])


def test_syntax_edges() -> None:
    _check("...ij,...jk->...ik",
           [RNG.standard_normal((2, 3, 4)), RNG.standard_normal((2, 4, 5))])
    _check("ii->i", [RNG.standard_normal((4, 4))])       # diagonal
    _check("ii->", [RNG.standard_normal((4, 4))])        # trace
    _check("i,i->", [RNG.standard_normal(4), RNG.standard_normal(4)])
    _check(",ij->ij", [np.array(2.0), RNG.standard_normal((2, 3))])
    _check("ij->ij", [RNG.standard_normal((3, 4))])      # identity
    _check("ij->ji", [RNG.standard_normal((3, 4))])
    _check("ij,ij->ij", [RNG.standard_normal((3, 4)), RNG.standard_normal((3, 4))])
    _check("ij,jk,kl->il",
           [RNG.standard_normal((2, 3)), RNG.standard_normal((3, 4)),
            RNG.standard_normal((4, 5))])


def test_noncontiguous_and_empty() -> None:
    base = RNG.standard_normal((4, 6))
    _check("ij,jk->ik", [base[::2, ::2], RNG.standard_normal((3, 5))])
    _check("ij,jk->ik", [np.zeros((0, 4)), np.zeros((4, 5))])


def test_optimize_spellings() -> None:
    a = RNG.standard_normal((2, 3))
    b = RNG.standard_normal((3, 4))
    c = RNG.standard_normal((4, 5))
    for optimize in (False, True, "greedy", "optimal", "dp", "auto"):
        _check("ij,jk,kl->il", [a, b, c], optimize=optimize)


def test_out_argument() -> None:
    a = RNG.standard_normal((2, 3))
    b = RNG.standard_normal((3, 4))
    out = np.zeros((2, 4))
    result = pe.contract("ij,jk->ik", a, b, out=out)
    assert np.allclose(np.asarray(result), a @ b)


def test_out_dtype_mismatch_fails_closed() -> None:
    """``out=`` 只有"会丢虚部"必须失败；实数间收窄是有损舍入，保持与 numpy 一致。

    回归点：``_execute.py`` 曾直接 ``out[...] = new_view``，complex→float 会静默
    丢虚部（只发一条 ComplexWarning）。现在那条方向显式 ValueError；而
    float64→float32 这类实数收窄仍然放行（torch 后端用 float32 缓冲承接 float64
    结果且数值正确，numpy 自己也允许）。
    """
    a = RNG.standard_normal((2, 3))
    b = RNG.standard_normal((3, 4))
    narrower = np.zeros((2, 4), dtype=np.float32)
    assert pe.contract("ij,jk->ik", a, b, out=narrower) is narrower
    assert np.allclose(narrower, a @ b, atol=1e-6)

    complex_a = a + 1j * a
    real_out = np.zeros((2, 4))
    try:
        pe.contract("ij,jk->ik", complex_a, b, out=real_out)
    except ValueError as error:
        assert "imaginary part" in str(error), error
    else:
        raise AssertionError("complex 结果写进实缓冲会把虚部丢掉，必须失败")
    assert not np.any(real_out), "失败路径不得写坏调用方的缓冲区"

    matching = np.zeros((2, 4))
    assert pe.contract("ij,jk->ik", a, b, out=matching) is matching
    assert np.allclose(matching, a @ b)


def test_expression_and_cache() -> None:
    a = RNG.standard_normal((2, 3))
    b = RNG.standard_normal((3, 4))
    expression = pe.contract_expression("ij,jk->ik", (2, 3), (3, 4))
    assert np.allclose(expression(a, b), a @ b)
    with pe.shared_intermediates() as cache:
        pe.contract("ij,jk->ik", a, b)
        pe.contract("ij,jk->ik", a, b)
    assert isinstance(cache, dict)


def test_opt_cost_matches_reference() -> None:
    import opt_einsum

    a = RNG.standard_normal((2, 3))
    b = RNG.standard_normal((3, 4))
    c = RNG.standard_normal((4, 5))
    _, ours = pe.contract_path("ij,jk,kl->il", a, b, c, optimize="optimal")
    _, theirs = opt_einsum.contract_path("ij,jk,kl->il", a, b, c, optimize="optimal")
    assert int(ours.opt_cost) == int(theirs.opt_cost)


def test_invalid_input_errors() -> None:
    a = RNG.standard_normal((2, 3))
    for subscripts, operands in (
        ("ij,jk->ik", [a]),                                   # operand count
        ("ij,jk->ik", [a, RNG.standard_normal((5, 4))]),      # label size
        ("ij->ik", [a]),                                      # unknown label
    ):
        try:
            pe.contract(subscripts, *operands)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"{subscripts}: expected ValueError/TypeError")


def test_native_failure_falls_back_without_raising() -> None:
    """回落是硬不变量：原生路径里任何异常都必须降级，而不是抛给调用方。

    这里连"规划阶段"抛异常也一并模拟——历史上只有"执行阶段"被包住，
    `_try_native_contract` 自身抛错会直接冒到用户代码里。
    """
    import warnings

    import pyqcd.einsum._api as api

    a = np.ones((16, 16))
    b = np.ones((16, 16))
    original = api._try_native_contract

    def explode(*args, **kwargs):
        raise RuntimeError("simulated native planning failure")

    api._try_native_contract = explode
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = [pe.contract("ij,jk->ik", a, b) for _ in range(4)]
    finally:
        api._try_native_contract = original

    for result in results:
        assert np.allclose(np.asarray(result), a @ b)
    assert len(caught) <= 1, f"expected at most one warning, got {len(caught)}"
    # 恢复后必须重新用回原生路径（没有留下永久的禁用状态）
    assert np.allclose(np.asarray(pe.contract("ij,jk->ik", a, b)), a @ b)


def test_kernel_skip_warns_immediately() -> None:
    """注册了专用 kernel 却没跑成时，必须立刻告警并给出原因。

    静默回落会让"PyQCD 很慢"变成一个无法诊断的现象；这条契约保证用户第一次
    遇到降级就能看到提示（同一形态+原因只报一次）。核子 2pt/3pt 专用 kernel
    已整体删除，因此这里直接驱动告警入口，不再依赖某个具体注册形态。
    """
    import warnings

    import pyqcd.einsum._api as api

    api._KERNEL_SKIP_WARNED.clear()
    entry = {"name": "synthetic-kernel", "kind": "kernel(topology)",
             "subscripts": "ij,jk->ik",
             "kernels": ("kupl_dedicated", "cuda_dedicated")}
    reasons = ["kernel disabled (PYQCD_EINSUM_KERNEL_* = 0, or library missing)"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        api._warn_kernel_skipped_once(entry, reasons)
        api._warn_kernel_skipped_once(entry, reasons)

    messages = [str(item.message) for item in caught]
    assert len(messages) == 1, messages
    assert "did not run" in messages[0]
    assert "kernel disabled" in messages[0]
    assert "synthetic-kernel" in messages[0]
    api._KERNEL_SKIP_WARNED.clear()


def test_gpu_probe_survives_missing_device() -> None:
    """`--gpu-probe` 在任何环境下都必须给结论而不是 traceback。

    这里**不假设**进程看不到 GPU：``CUDA_VISIBLE_DEVICES`` 只在 CUDA 运行时首次
    初始化前生效，套件里只要有更早的用例碰过 cupy，把它设成空串就没有任何效果，
    探测仍会看到真实设备。因此断言的是"给出可读结论"这一契约，而不是某一个
    具体状态——``fallback``/``call-failed``/``mismatch`` 同样是通过诊断得到的
    合法结论（例如本机没构建 CUDA 原生库时就是 ``fallback``）。
    """
    import os

    from pyqcd.einsum import _probe

    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        report = _probe.probe()
    finally:
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved
    assert isinstance(report, dict) and report.get("verdict"), report
    status = report["kernel_status"]
    assert status["state"] in {"no-device", "ok", "probe-failed", "cupy-missing",
                               "disabled", "fallback", "call-failed", "mismatch"}, status
    assert isinstance(status.get("detail"), str) and status["detail"], status
    text = _probe.format_report(report)
    assert "kernel status" in text


def test_probe_reports_without_raising() -> None:
    from pyqcd.einsum import _probe

    report = _probe.probe()
    assert "verdict" in report and "kernel_status" in report
    text = _probe.format_report(report)
    assert "verdict" in text and "kernel status" in text


def test_elementwise_equations_bypass_the_planner() -> None:
    """无求和标签的方程必须走 backend 原生 einsum（分步执行慢 2–3 倍）。

    Hadamard 4000² 实测：分步 89 ms vs 原生 37 ms；trace 0.53 ms vs 0.05 ms。
    """
    import pyqcd.einsum._api as api

    delegable = ["ij,ij->ij", "ij->ji", "ii->i", "ii->", "i,j->ij", "ij,ij->ji"]
    planned = ["ij,jk->ik", "ij,jk,kl->il", "...ij,...jk->...ik", "ij,jk->ik"]
    for equation in delegable:
        assert api._is_elementwise_equation(equation), equation
    for equation in planned:
        assert not api._is_elementwise_equation(equation), equation

    rng = np.random.default_rng(11)
    a = rng.standard_normal((16, 16))
    b = rng.standard_normal((16, 16))
    for equation in ("ij,ij->ij", "ij,ij->ji", "ij->ji", "ii->i", "ii->"):
        operands = [a] if equation.count(",") == 0 else [a, b]
        assert np.allclose(np.asarray(pe.contract(equation, *operands)),
                           np.einsum(equation, *operands, optimize="optimal")), equation
    assert np.allclose(np.asarray(pe.contract("i,j->ij", a[0], b[0])),
                       np.outer(a[0], b[0]))


def test_kupl_plan_gate_by_batch_structure() -> None:
    """KUPL 计划执行器只在带 batch 维时启用（2D 链上它反而慢 6–10%）。"""
    import pyqcd.einsum._api as api

    # 正确判据是"共享且出现在输出里的标签"（batch 轴），不是 ndim>=3：
    # abc,bcd->ad 三个维度都在，却没有 batch 轴，原生执行器在这里反而慢 1.5 倍
    assert api._has_batch_index("bij,bjk->bik") is True
    assert api._has_batch_index("...ij,...jk->...ik") is True
    assert api._has_batch_index("ijk,ikl->ijl") is True
    assert api._has_batch_index("abc,bcd->ad") is False
    assert api._has_batch_index("abc,cd->abd") is False
    assert api._has_batch_index("ij,jk->ik") is False

    rng = np.random.default_rng(12)
    batched = [rng.standard_normal((4, 16, 16)), rng.standard_normal((4, 16, 16))]
    assert np.allclose(np.asarray(pe.contract(
                           "bij,bjk->bik", *batched, kernel_force="generic")),
                       np.einsum("bij,bjk->bik", *batched, optimize="optimal"))
    chain = [rng.standard_normal((32, 32)) for _ in range(3)]
    assert np.allclose(np.asarray(pe.contract(
                           "ij,jk,kl->il", *chain, kernel_force="generic")),
                       np.einsum("ij,jk,kl->il", *chain, optimize="optimal"))


def test_cupy_generic_path_delegates_to_cupy() -> None:
    """cupy 的通用方程必须在规划之前交回 cupy.einsum（原生 batched GEMM 慢 5 倍）。"""
    cupy = _require_cupy()

    assert api_module()._cupy_operands([cupy.zeros((2, 2))]) is True
    assert api_module()._cupy_operands([cupy.zeros((2, 2)), np.zeros((2, 2))]) is False
    assert api_module()._cuda_fused_shape("bij,bjk->bik") is False
    assert api_module()._cuda_fused_shape("ab,...bce,cd->...dae") is True

    a = cupy.asarray(np.arange(16.0).reshape(4, 4).astype(np.complex128))
    b = cupy.asarray(np.arange(16.0).reshape(4, 4).astype(np.complex128))
    got = cupy.asnumpy(pe.contract("bij,bjk->bik", a[None], b[None]))
    ref = np.einsum("bij,bjk->bik", cupy.asnumpy(a)[None], cupy.asnumpy(b)[None],
                    optimize="optimal")
    assert np.allclose(got, ref)


def api_module():
    import pyqcd.einsum._api as api

    return api


def test_out_keyword_on_backends_without_out_support() -> None:
    """torch/numpy 的 out= 兼容语义必须与 opt_einsum 一致。"""
    try:
        import torch
    except ImportError:
        torch = None

    data = np.arange(9.0).reshape(3, 3) + 1
    expected = np.einsum("ij,jk->ik", data, data)

    if torch is not None:
        target = torch.zeros((3, 3))
        pe.contract("ij,jk->ik", torch.as_tensor(data), torch.as_tensor(data), out=target)
        assert np.allclose(target.numpy(), expected)

    target = np.zeros((3, 3))
    pe.contract("ij,jk->ik", data, data, out=target)
    assert np.allclose(target, expected)


def test_out_keyword_on_cupy() -> None:
    """CuPy's einsum has no out=; PyQCD must fill the caller's buffer."""
    cupy = _require_cupy()
    data = np.arange(9.0).reshape(3, 3) + 1
    expected = np.einsum("ij,jk->ik", data, data)
    source = cupy.asarray(data)
    target = cupy.zeros((3, 3))
    result = pe.contract("ij,jk->ik", source, source, out=target)
    assert result is target
    assert np.allclose(cupy.asnumpy(target), expected)
