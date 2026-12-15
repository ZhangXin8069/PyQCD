"""契约：``kernel_force="low"`` 与 ``kernel_force="high"`` 两个强制内核。

* ``high``：直接指向当前操作数后端的 ``dedicated``（保持输入精度、dtype 不变）。
* ``low``：输入 ``complex64``/``float32`` 时退化为 ``dedicated``；输入
  ``complex128``/``float64`` 时以单精度 ``dedicated`` 计算并回转输入双精度 dtype，
  记账标 ``precision_loss=True``。
* CUDA 额外覆盖融合 c128→c64 首步 GEMM（`qcd_cuda_fused_c128_gemm`；无卡跳过）。
"""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np

from ..einsum import _api, _kernel_force, _low, contract

EQUATION = "ij,jk,kl->il"
SHAPES = [(4, 4), (4, 4), (4, 4)]


def _operands(dtype, seed=20261215):
    rng = np.random.default_rng(seed)
    out = []
    for shape in SHAPES:
        base = rng.standard_normal(shape)
        if np.dtype(dtype).kind == "c":
            base = base + 1j * rng.standard_normal(shape)
        out.append(np.ascontiguousarray(base.astype(dtype)))
    return out


def _rel(got, ref):
    return float(np.linalg.norm(np.asarray(got) - np.asarray(ref))
                 / np.linalg.norm(np.asarray(ref)))


def _quiet():
    os.environ.setdefault("PYQCD_EINSUM_NOTICE", "0")


def test_high_points_to_dedicated():
    """``high`` 与 ``dedicated`` 逐位一致，保持 dtype，记账 ran=high。"""
    _quiet()
    for dtype in (np.complex128, np.complex64, np.float64, np.float32):
        ops = _operands(dtype)
        dedicated = contract(EQUATION, *ops, kernel_force="dedicated",
                             profile=False, cache=False)
        got = contract(EQUATION, *ops, kernel_force="high",
                       profile=False, cache=False)
        assert got.dtype == dedicated.dtype, (dtype, got.dtype, dedicated.dtype)
        assert np.array_equal(got, dedicated), (
            f"high 必须直接指向 dedicated（{dtype}）",
            _rel(got, dedicated))
        record = _api.last_kernel()
        assert record and record["requested"] == ("high",), record
        assert record["ran"] == "high", record
        assert record["attempted"] and record["attempted"][0].endswith(
            "_dedicated"), record


def test_low_on_single_precision_falls_back_to_dedicated():
    """单精度输入：low 不退精度，结果与 dedicated 逐位一致。"""
    _quiet()
    for dtype in (np.complex64, np.float32):
        ops = _operands(dtype)
        dedicated = contract(EQUATION, *ops, kernel_force="dedicated",
                             profile=False, cache=False)
        got = contract(EQUATION, *ops, kernel_force="low",
                       profile=False, cache=False)
        assert got.dtype == dedicated.dtype == np.dtype(dtype), (dtype, got.dtype)
        assert np.array_equal(got, dedicated), (dtype, _rel(got, dedicated))
        rec = _low.last_low()
        assert rec and rec["downgraded"] is False, rec
        assert rec["mode"] == "passthrough" and rec["precision_loss"] is False, rec
        assert _api.last_kernel()["ran"] == "low", _api.last_kernel()


def test_low_on_double_precision_downgrades_and_casts_back():
    """双精度输入：单精度 dedicated 计算、输出回转输入 dtype，误差在单精度量级。"""
    _quiet()
    for dtype, ref_dtype in ((np.complex128, np.complex64),
                             (np.float64, np.float32)):
        ops = _operands(dtype)
        ref = contract(EQUATION, *ops, kernel_force="generic",
                       profile=False, cache=False)
        got = contract(EQUATION, *ops, kernel_force="low",
                       profile=False, cache=False)
        assert got.dtype == np.dtype(dtype), (dtype, got.dtype)
        rel = _rel(got, ref)
        assert 1e-9 < rel < 1e-4, (dtype, rel)
        # 与"显式 cast→单精度参考→cast back"同量级/同值。
        low_ops = [op.astype(ref_dtype) for op in ops]
        single_ref = np.einsum(EQUATION, *low_ops).astype(dtype)
        assert _rel(got, single_ref) < 1e-5, (dtype, _rel(got, single_ref))
        rec = _low.last_low()
        assert rec and rec["downgraded"] is True, rec
        assert rec["precision_loss"] is True, rec
        assert rec["low_dtype"] == np.dtype(ref_dtype).name, rec
        assert _api.last_kernel()["ran"] == "low", _api.last_kernel()


def test_low_cast_fallback_matches_native_convert():
    """没有原生 pack 期转换时，显式 cast 路径给出同一结果。"""
    _quiet()
    ops = _operands(np.complex128)
    native = contract(EQUATION, *ops, kernel_force="low",
                      profile=False, cache=False)
    with patch("pyqcd.einsum._mixed._native_convert_backend",
               lambda *args, **kwargs: None):
        fallback = contract(EQUATION, *ops, kernel_force="low",
                            profile=False, cache=False)
        rec = _low.last_low()
    assert fallback.dtype == native.dtype, (fallback.dtype, native.dtype)
    assert _rel(fallback, native) < 1e-6, _rel(fallback, native)
    assert rec and rec["native_convert"] is False, rec


def test_low_rejects_unsupported_dtype():
    """不支持的输入 dtype：强制内核报 KernelUnavailableError（requested=low）。"""
    _quiet()
    ops = [np.ones(shape, dtype=np.int64) for shape in SHAPES]
    try:
        contract(EQUATION, *ops, kernel_force="low", profile=False, cache=False)
    except _kernel_force.KernelUnavailableError as exc:
        assert exc.requested == ("low",), exc.requested
    else:
        raise AssertionError("low 对 int64 必须报 KernelUnavailableError")
    assert "low" in _kernel_force.ALLOWED_LABELS
    assert "high" in _kernel_force.ALLOWED_LABELS




def test_fused_convert_gemm_on_cuda():
    """CUDA 融合 c128→c64 首步：直接核函数 + ``_low_contract`` 集成（无卡跳过）。"""
    try:
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA device unavailable")
    except ImportError:
        raise unittest.SkipTest("torch unavailable")
    from ..einsum import _kernel_cuda, _mixed
    dev = torch.device("cuda")
    a = torch.randn((3, 37), dtype=torch.complex128, device=dev)
    b = torch.randn((257, 37), dtype=torch.complex128, device=dev)
    c = torch.empty((3, 257), dtype=torch.complex64, device=dev)
    assert _kernel_cuda.fused_c128_to_c64_gemm(a, b, c, 3, 257, 37)
    torch.cuda.synchronize()
    ref = a.to(torch.complex64) @ b.to(torch.complex64).t()
    rel = float((c - ref).abs().norm() / ref.abs().norm())
    assert rel < 1e-5, rel
    left = torch.randn((1, 3, 37), dtype=torch.complex128, device=dev)
    right = torch.randn((4, 5, 7, 37), dtype=torch.complex128, device=dev)
    old = _mixed.FUSED_GPU_MIN_ELEMENTS
    _mixed.FUSED_GPU_MIN_ELEMENTS = 1000
    try:
        got = _mixed._low_contract(
            "hjl,ekfl->hjekf", [left, right], torch.complex64,
            torch.complex128, engine="generic", optimize="greedy", cache=False)
        torch.cuda.synchronize()
        fusion = _mixed._LAST_FUSION
        assert (fusion is not None and fusion["step"].endswith("->hjekf")
                and fusion["m"] == 3 and fusion["n"] == 140
                and fusion["k"] == 37), fusion
    finally:
        _mixed.FUSED_GPU_MIN_ELEMENTS = old
    ref2 = torch.einsum("hjl,ekfl->hjekf",
                        left.to(torch.complex64), right.to(torch.complex64))
    rel2 = float((got - ref2).abs().norm() / ref2.abs().norm())
    assert rel2 < 1e-5, rel2



TESTS = (
    test_high_points_to_dedicated,
    test_low_on_single_precision_falls_back_to_dedicated,
    test_low_on_double_precision_downgrades_and_casts_back,
    test_low_cast_fallback_matches_native_convert,
    test_low_rejects_unsupported_dtype,
    test_fused_convert_gemm_on_cuda,
)


def test_einsum_low_high_contracts() -> None:
    passed = skipped = 0
    failures = []
    for test in TESTS:
        try:
            test()
        except unittest.SkipTest as exc:
            skipped += 1
            print(f"SKIP {test.__name__}: {exc}", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{test.__name__}: {type(exc).__name__}: {exc}")
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}", flush=True)
        else:
            passed += 1
            print(f"PASS {test.__name__}", flush=True)
    if failures:
        raise AssertionError(
            f"{len(failures)} 条 low/high 契约失败：" + "; ".join(failures))
    if passed == 0:
        raise unittest.SkipTest("low/high contracts did not run")


if __name__ == "__main__":
    raise SystemExit(0 if test_einsum_low_high_contracts() is None else 1)
