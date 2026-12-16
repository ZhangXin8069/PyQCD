"""契约：``--tune`` 的 k4o4 / k2o4 / k4o4_k1o1 / k2o2_k1o1 / k7o7 模式（2026-12-16）。

验证新的调参模式网格、默认模式、别名指向、单精度跳过有损内核、双精度有损内核
“仅参考”规则（写 record.csv、不写 profile.csv、不参与 min_wall_ms，状态/原因明确
标注），以及继承自 pass/all 的行为差异。

可直接运行::

    python -B -m pyqcd.testing._einsum_tune_modes_contract
"""
from __future__ import annotations

import contextlib
import csv
import io
import os
import tempfile
import unittest
from typing import Any, Iterator, Sequence

from ..einsum import _profile_cache, test as cli

EQUATION = "ij,jk->ik"
SHAPES = [(4, 4), (4, 4)]
MODE4 = ("low", "mixed", "high", "original")
OPT4 = ("greedy", "branch_1", "branch_2", "dp")


@contextlib.contextmanager
def _isolated() -> Iterator[str]:
    saved_cwd = os.getcwd()
    saved_profile = os.environ.get(_profile_cache.PROFILE_ENV)
    saved_dir = os.environ.get(_profile_cache.DIR_ENV)
    saved_table = _profile_cache._TABLE
    saved_configured = _profile_cache._CONFIGURED_DIR
    saved_error = _profile_cache._LAST_ERROR
    try:
        with tempfile.TemporaryDirectory(prefix="pyqcd-tune-modes-") as root:
            os.chdir(root)
            os.environ[_profile_cache.PROFILE_ENV] = "1"
            os.environ.pop(_profile_cache.DIR_ENV, None)
            _profile_cache._TABLE = None
            _profile_cache._CONFIGURED_DIR = ""
            _profile_cache._LAST_ERROR = None
            try:
                yield root
            finally:
                os.chdir(saved_cwd)
    finally:
        if saved_profile is None:
            os.environ.pop(_profile_cache.PROFILE_ENV, None)
        else:
            os.environ[_profile_cache.PROFILE_ENV] = saved_profile
        if saved_dir is None:
            os.environ.pop(_profile_cache.DIR_ENV, None)
        else:
            os.environ[_profile_cache.DIR_ENV] = saved_dir
        _profile_cache._TABLE = saved_table
        _profile_cache._CONFIGURED_DIR = saved_configured
        _profile_cache._LAST_ERROR = saved_error


def _run(work: str, tag: str, *, mode: str, dtype: str) -> tuple[dict[str, Any], str, str]:
    directory = os.path.join(work, tag)
    os.makedirs(directory, exist_ok=True)
    cache_dir = os.path.join(directory, "cache")
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(err):
        tune = cli.run_tune(
            equation=EQUATION, shapes=SHAPES, dtype=dtype, warmup=0, rounds=1,
            isolate=False, profile=True,
            profile_kwargs={"profile": True, "profile_dir": cache_dir},
            timeout=30.0, budget=0.0, mode=mode, language="zh-cn")
        cli.print_tune(tune, "zh-cn", verbose=False)
    paths = {
        "profile": os.path.join(cache_dir, "pyqcd.einsum.profile.csv"),
        "record": os.path.join(cache_dir, "pyqcd.einsum.record.csv"),
    }
    return tune, err.getvalue(), paths


def _csv_rows(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def test_parse_defaults_and_aliases():
    assert cli.parse_tune_mode(None) == "k4o4"
    assert cli.parse_tune_mode(True) == "k4o4"
    assert cli.parse_tune_mode("true") == "k4o4"
    assert cli.parse_tune_mode("k4o4") == "k4o4"
    assert cli.parse_tune_mode("k2o4") == "k2o4"
    assert cli.parse_tune_mode("k4o4_k1o1") == "k4o4_k1o1"
    assert cli.parse_tune_mode("k2o2_k1o1") == "k2o2_k1o1"
    assert cli.parse_tune_mode("k7o7") == "pass"
    assert cli.parse_tune_mode("k7o7_k1o1") == "all"
    assert cli.parse_tune_mode("all") == "all"
    assert cli.parse_tune_mode("pass") == "pass"
    assert cli.parse_tune_mode("false") == "false"
    assert cli.parse_tune_mode("off") == "false"
    assert set(("k4o4", "k2o4", "k4o4_k1o1", "k2o2_k1o1",
                "k7o7", "k7o7_k1o1", "all", "pass")) <= set(cli.TUNE_MODES)


def test_mode_plans_and_aliases():
    k4o4 = cli.tune_combos(mode="k4o4")
    assert k4o4 == [(k, "false", o) for k in MODE4 for o in OPT4]
    k2o4 = cli.tune_combos(mode="k2o4")
    assert k2o4 == [(k, "false", o) for k in ("high", "original") for o in OPT4]
    for branch, equiv in (("B1", "false"), ("B2", "true"), ("B3", "false")):
        got = cli.tune_plan_for_mode("k4o4_k1o1", branch)
        assert got == ([ (k, "false", o) for k in MODE4 for o in OPT4 ]
                       + [("topology", equiv, "none")]), (branch, got)
        got2 = cli.tune_plan_for_mode("k2o2_k1o1", branch)
        assert got2 == ([ (k, "false", o) for k in ("high", "original") for o in OPT4 ]
                        + [("topology", equiv, "none")]), (branch, got2)
    assert cli.tune_combos(mode="k7o7") == cli.tune_plan(cli.TUNE_BRANCH_NONE)
    assert cli.tune_combos(mode="k7o7_k1o1", equation="ij,jk->ik") == \
        cli.tune_plan(cli.TUNE_BRANCH_NONE)
    assert cli.tune_plan_for_mode("k7o7", "B1") == cli.tune_plan("B3")
    assert cli.tune_plan_for_mode("k7o7_k1o1", "B1") == cli.tune_plan("B1")


def test_k4o4_double_keeps_lossy_rows_reference_only():
    with _isolated() as work:
        tune, printed, paths = _run(work, "k4o4_f64", mode="k4o4", dtype="complex128")
        rec = _csv_rows(paths["record"])
        prof = _csv_rows(paths["profile"])
    rows = tune["rows"]
    assert tune["mode"] == "k4o4" and tune["pass_mode"] is True
    assert [(r["kernel_force"], r["optimize"]) for r in rows] == [
        (k, o) for k in MODE4 for o in OPT4]
    by_kernel = {k: [r for r in rows if r["kernel_force"] == k] for k in MODE4}
    for kernel in ("low", "mixed"):
        for row in by_kernel[kernel]:
            assert row["precision_loss"] is True, row
            assert row["reference_only"] is True, row
            assert row["status"] == cli.TUNE_STATUS_REFERENCE, row
            assert row["wall_ms"] is not None, row
            reason = str(row["reason"])
            for token in ("精度损失", "参考", "record.csv", "profile.csv",
                          "min_wall_ms"):
                assert token in reason, (token, reason)
    for kernel in ("high", "original"):
        for row in by_kernel[kernel]:
            assert not row.get("reference_only"), row
            assert row["status"] in ("ok", "pruned"), row
    assert tune["best"] is not None
    assert tune["best"]["kernel_force"] not in ("low", "mixed")
    assert tune["min_wall_config"] is None or \
        tune["min_wall_config"][0] not in ("low", "mixed")
    assert len(prof) == 1 and prof[0]["kernel"] not in ("low", "mixed"), prof
    assert rec, "record.csv must contain the measured rows"
    assert len(rec) == 16, len(rec)
    assert {r["kernel"] for r in rec} == set(MODE4), {r["kernel"] for r in rec}
    assert "状态=reference_only(精度损失,仅供参考)" in printed, printed[-1200:]
    assert "record.csv" in printed and "profile.csv" in printed, printed[-1200:]


def test_k4o4_single_precision_skips_low_and_mixed():
    for dtype in ("complex64", "float32"):
        with _isolated() as work:
            tune, printed, paths = _run(work, f"k4o4_{dtype}", mode="k4o4",
                                        dtype=dtype)
            prof = _csv_rows(paths["profile"])
        rows = tune["rows"]
        assert [(r["kernel_force"], r["optimize"]) for r in rows] == [
            (k, o) for k in ("high", "original") for o in OPT4], rows
        skipped = {item["kernel_force"]: item for item in tune["skipped_kernels"]}
        assert set(skipped) == {"low", "mixed"}, skipped
        for kernel in ("low", "mixed"):
            assert skipped[kernel]["status"] == "skip", skipped[kernel]
            assert int(skipped[kernel]["combos"]) == 4, skipped[kernel]
            assert "单精度" in skipped[kernel]["reason"], skipped[kernel]
        assert tune["planned"] == 16 and tune["combos"] == 8
        assert tune["trimmed"] == 8
        assert len(prof) == 1 and prof[0]["kernel"] in ("high", "original"), prof
        assert "状态=skip" in printed and "kernel_force=low" in printed, printed[-1200:]


def test_k2o4_is_pass_like_high_original_grid():
    with _isolated() as work:
        tune, printed, paths = _run(work, "k2o4", mode="k2o4", dtype="complex128")
        prof = _csv_rows(paths["profile"])
    assert tune["mode"] == "k2o4" and tune["pass_mode"] is True
    assert len(tune["rows"]) == 8
    assert [(r["kernel_force"], r["optimize"]) for r in tune["rows"]] == [
        (k, o) for k in ("high", "original") for o in OPT4]
    assert all(r.get("reference_only") is False for r in tune["rows"])
    assert all(r["rel"] is None for r in tune["rows"])
    assert tune["skip_note"] == cli.TUNE_PASS_SKIP_NOTE
    assert len(prof) == 1 and prof[0]["kernel"] in ("high", "original"), prof


def test_k4o4_k1o1_skips_unmatched_topology_and_applies_lossy_policy():
    with _isolated() as work:
        tune, printed, paths = _run(work, "k4o4_k1o1_f64",
                                    mode="k4o4_k1o1", dtype="complex128")
        rec = _csv_rows(paths["record"])
        prof = _csv_rows(paths["profile"])
    assert tune["mode"] == "k4o4_k1o1" and tune["pass_mode"] is False
    assert len(tune["rows"]) == 16, len(tune["rows"])
    assert tune["planned"] == 17 and tune["combos"] == 16 and tune["trimmed"] == 1
    skipped = {item["kernel_force"]: item for item in tune["skipped_kernels"]}
    assert skipped.get("topology", {}).get("status") == "skip", skipped
    assert int(skipped["topology"]["combos"]) == 1
    assert all(r["kernel_force"] != "topology" for r in tune["rows"])
    for row in tune["rows"]:
        if row["kernel_force"] in ("low", "mixed"):
            assert row["reference_only"] is True, row
            assert row["status"] == cli.TUNE_STATUS_REFERENCE, row
            assert "record.csv" in str(row["reason"])
    assert tune["best"]["kernel_force"] not in ("low", "mixed")
    assert len(prof) == 1 and prof[0]["kernel"] not in ("low", "mixed"), prof
    assert len(rec) == 16, len(rec)


def test_k2o2_k1o1_grid_and_single_precision_skip():
    with _isolated() as work:
        tune, printed, paths = _run(work, "k2o2_k1o1_f64",
                                    mode="k2o2_k1o1", dtype="complex128")
        prof = _csv_rows(paths["profile"])
    assert tune["mode"] == "k2o2_k1o1" and tune["pass_mode"] is False
    assert len(tune["rows"]) == 8
    assert [(r["kernel_force"], r["optimize"]) for r in tune["rows"]] == [
        (k, o) for k in ("high", "original") for o in OPT4]
    assert tune["planned"] == 9 and tune["combos"] == 8 and tune["trimmed"] == 1
    skipped = {item["kernel_force"]: item for item in tune["skipped_kernels"]}
    assert skipped.get("topology", {}).get("status") == "skip"
    assert len(prof) == 1 and prof[0]["kernel"] in ("high", "original"), prof


def test_k4o4_k1o1_self_reference_does_not_misjudge_non_lossy():
    """大形状 self-reference 先取到有损首组时，非有损组不得被误判 MISMATCH。"""
    old = cli.TUNE_REFERENCE_MAX_ELEMENTS
    cli.TUNE_REFERENCE_MAX_ELEMENTS = 0
    try:
        with _isolated() as work:
            tune, _printed, _paths = _run(work, "k4o4_k1o1_selfref",
                                          mode="k4o4_k1o1", dtype="complex128")
    finally:
        cli.TUNE_REFERENCE_MAX_ELEMENTS = old
    rows = tune["rows"]
    assert rows and all(r.get("mismatch") is not True for r in rows), (
        "有损首组作自洽参照时，高精度组不得因 ~1e-7 误差被误判 mismatch",
        [(r["kernel_force"], r["optimize"], r.get("mismatch"), r.get("rel"))
         for r in rows if r.get("mismatch")])
    assert tune["best"] is not None and tune["best"]["kernel_force"] in (
        "high", "original")


TESTS = (
    test_parse_defaults_and_aliases,
    test_mode_plans_and_aliases,
    test_k4o4_double_keeps_lossy_rows_reference_only,
    test_k4o4_single_precision_skips_low_and_mixed,
    test_k2o4_is_pass_like_high_original_grid,
    test_k4o4_k1o1_skips_unmatched_topology_and_applies_lossy_policy,
    test_k2o2_k1o1_grid_and_single_precision_skip,
    test_k4o4_k1o1_self_reference_does_not_misjudge_non_lossy,
)


def test_einsum_tune_modes_contracts() -> None:
    failures: list[str] = []
    passed = 0
    for test in TESTS:
        try:
            test()
        except unittest.SkipTest as exc:
            print(f"SKIP {test.__name__}: {exc}", flush=True)
        except Exception as exc:                          # noqa: BLE001
            failures.append(f"{test.__name__}: {type(exc).__name__}: {exc}")
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}", flush=True)
        else:
            passed += 1
            print(f"PASS {test.__name__}", flush=True)
    if failures:
        raise AssertionError(
            f"{len(failures)} 条 tune 模式契约失败：" + "; ".join(failures))


def main() -> int:
    try:
        test_einsum_tune_modes_contracts()
    except AssertionError as exc:
        print(exc, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
