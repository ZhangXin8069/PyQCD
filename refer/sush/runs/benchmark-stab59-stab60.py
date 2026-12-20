#!/usr/bin/env python3
"""Reproduce the [stab59-stab60] (PyQCD 0.5.20 / 0.5.21) performance matrices.

The numbers reported in the stab59/stab60 taskbook were measured with the
tune/profile path explicitly OFF and with *direct* forced kernels (or
precompiled ``opt_einsum.contract_expression``) -- see
``pyqcd/einsum/bench_mixed.py`` (``PYQCD_EINSUM_PROFILE=0`` /
``PYQCD_EINSUM_AUTOTUNE=0``) and ``data/tmp/bench_qcd_suite.py``.
This script reproduces those exact cases and candidate grids with the same
methodology:

* run-to-run interleaved timing after one warmup of each candidate;
* sync before and after each device call;
* peak memory measured in a fresh child process per candidate;
* accuracy reported as Frobenius relative diff against the same-dtype
  ``opt_einsum`` precompiled expression/greedy result.

It is a reproduction harness only; it does not tune and never touches a
profile table.  Outputs are JSON (+ optional human log) under this directory.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Reproduce the stab59/stab60 benchmark discipline: no profile/tune.
os.environ.setdefault("PYQCD_EINSUM_PROFILE", "0")
os.environ.setdefault("PYQCD_EINSUM_AUTOTUNE", "0")
os.environ.setdefault("PYQCD_EINSUM_NOTICE", "0")

CASES: dict[str, dict[str, Any]] = {
    "production": {
        "equation": "ambn,cgdh,ekfl,oipj,ce,mo,gi,bdf,np,hjl->ak",
        "shapes": [(400, 4, 1, 1), (4, 4, 9, 1), (4, 400, 400, 400),
                   (4, 4, 9, 9), (4, 4), (4, 4), (4, 4), (1, 9, 400),
                   (1, 9), (1, 9, 400)],
        "rounds": 3,
        "provenance": "stab59/stab60 bench_mixed CASES['production']; 10-operand 4.1 GiB input-dominated production equation (docs/einsum_production_optimization_20261112.md)",
        "memory_labels": ["default(profile=False)", "mixed:optimize=greedy",
                          "opt_einsum:greedy"],
    },
    "distill6": {
        "equation": "stab,stcd,stef,stgh,stij,stkl,st,st,st,st,maci,mbdj,megk,mfhl,mij,mkl->st",
        "shapes": [(4, 4, 100, 100)] * 6 + [(4, 4)] * 4
                  + [(3, 100, 100, 100)] * 4 + [(3, 100, 100)] * 2,
        "rounds": 2,
        "provenance": "stab59/stab60 bench_mixed CASES['distill6']; 16-operand intermediate-dominated production tensor shapes (distill_tensor_shapes('6peram'))",
        "memory_labels": ["default(profile=False)", "mixed:optimize=greedy",
                          "opt_einsum:greedy"],
    },
    "user13": {
        "equation": "agbh,cmdn,eqfr,ospt,ikjl,ce,mo,gi,kq,bdf,np,hj,lrt->as",
        "shapes": [(50, 4, 40, 40), (4, 4, 5, 40), (4, 4, 50, 5),
                   (4, 50, 5, 50), (4, 4, 5, 40), (4, 4), (4, 4), (4, 4),
                   (4, 4), (40, 5, 50), (40, 5), (40, 5), (40, 5, 50)],
        "rounds": 3,
        "provenance": "stab59/stab60 bench_mixed CASES['user13']; small 13-operand trend probe",
        "memory_labels": [],
    },
    "spin2_c2": {
        "equation": "eofp,ambn,cgdh,ce,mo,Mbdf,Mnph,Pga->PM",
        "shapes": [(4, 4, 32, 32), (4, 4, 32, 32), (4, 4, 32, 32), (4, 4),
                   (4, 4), (9, 32, 32, 32), (9, 32, 32, 32), (2, 4, 4)],
        "rounds": 3,
        "provenance": "stab59/stab60 QCD suite (data/tmp/bench_qcd_suite.py): spin2 C2, scaled Ns=32",
        "memory_labels": [],
    },
    "spin2_c3": {
        "equation": "eifj,rgbh,uospl,ce,gi,Mbdf,Mhjl,Psr->McdPuop",
        "shapes": [(4, 4, 32, 32), (2, 4, 32, 32), (1, 4, 2, 2, 32),
                   (4, 4), (4, 4), (9, 32, 32, 32), (9, 32, 32, 32),
                   (2, 2, 2)],
        "rounds": 3,
        "provenance": "stab59/stab60 QCD suite: spin2 C3 u3, scaled Ns=32",
        "memory_labels": [],
    },
    "flowed_seq": {
        "equation": "tSLnp,tambn->SLpamb",
        "shapes": [(6, 2, 21, 64, 64), (6, 4, 4, 32, 64)],
        "rounds": 3,
        "provenance": "stab59/stab60 QCD suite: flowed sequential perambulator, NV=64 NE=32",
        "memory_labels": [],
    },
    "basis_vertex": {
        "equation": "zyxcd,nzyxd->nzyxc",
        "shapes": [(16, 16, 16, 3, 3), (400, 16, 16, 16, 3)],
        "rounds": 3,
        "provenance": "stab59/stab60 QCD suite: Wilson-line basis transform, L=16 modes=400 Nc=3",
        "memory_labels": [],
    },
    "corr_overlap": {
        "equation": "nzyxc,mzyxc->nm",
        "shapes": [(64, 16, 8, 8, 3), (64, 16, 8, 8, 3)],
        "rounds": 3,
        "provenance": "stab59/stab60 QCD suite: two-point correlator inner product, N=64 L=16x8x8 Nc=3",
        "memory_labels": [],
    },
    "spin2_c2_mid": {
        "equation": "eofp,ambn,cgdh,ce,mo,Mbdf,Mnph,Pga->PM",
        "shapes": [(4, 4, 48, 48), (4, 4, 48, 48), (4, 4, 48, 48), (4, 4),
                   (4, 4), (9, 48, 48, 48), (9, 48, 48, 48), (2, 4, 4)],
        "rounds": 3,
        "provenance": "stab59/stab60 QCD suite: spin2 C2 mid, Ns=48",
        "memory_labels": [],
    },
    "spin2_c3_large": {
        "equation": "eifj,rgbh,uospl,ce,gi,Mbdf,Mhjl,Psr->McdPuop",
        "shapes": [(4, 4, 100, 100), (2, 4, 100, 100), (1, 4, 2, 2, 100),
                   (4, 4), (4, 4), (9, 100, 100, 100), (9, 100, 100, 100),
                   (2, 2, 2)],
        "rounds": 3,
        "provenance": "stab59/stab60 QCD suite: spin2 C3 large, Ns=100",
        "memory_labels": [],
    },
    "flowed_seq_large": {
        "equation": "tSLnp,tambn->SLpamb",
        "shapes": [(6, 2, 21, 128, 128), (6, 4, 4, 64, 128)],
        "rounds": 3,
        "provenance": "stab59/stab60 QCD suite: flowed sequential perambulator, NV=128 NE=64",
        "memory_labels": [],
    },
}

LARGE_CASES = ("production", "distill6", "user13")


def candidates_for(case: str) -> list[str]:
    if case == "distill6":
        return ["default(profile=False)", "mixed:optimize=greedy",
                "mixed:optimize=dp", "opt_einsum:greedy",
                "opt_einsum:expression:greedy"]
    if case in LARGE_CASES:
        return ["default(profile=False)", "mixed:optimize=greedy",
                "mixed:optimize=dp", "opt_einsum:greedy",
                "opt_einsum:dp", "opt_einsum:expression:greedy",
                "opt_einsum:expression:dp"]
    return ["mixed:optimize=auto", "mixed:optimize=greedy",
            "low:optimize=greedy", "high:optimize=greedy",
            "opt_einsum:greedy", "opt_einsum:dp",
            "opt_einsum:optimal", "opt_einsum:expression:greedy"]


def _sync(backend: str) -> None:
    if backend == "torch":
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elif backend == "cupy":
        import cupy as cp
        cp.cuda.Device().synchronize()


def _build(case: str, dtype: str, backend: str) -> tuple[str, list[Any]]:
    import numpy as np
    spec = CASES[case]
    equation = spec["equation"]
    shapes = [tuple(int(x) for x in s) for s in spec["shapes"]]
    rng = np.random.default_rng(20261215)
    np_dtype = np.dtype(dtype)
    complex_dtype = "complex" in dtype
    real_dtype = np.float32 if np_dtype == np.complex64 else np.float64
    ops = []
    for shape in shapes:
        real = rng.standard_normal(shape, dtype=real_dtype)
        if complex_dtype:
            imag = rng.standard_normal(shape, dtype=real_dtype)
            host = (real + 1j * imag).astype(np_dtype)
            del imag
        else:
            host = real.astype(np_dtype)
        del real
        if backend == "torch":
            import torch
            t_dtype = getattr(torch, "complex64" if dtype == "complex64" else
                              ("complex128" if dtype == "complex128" else dtype))
            ops.append(torch.as_tensor(host, device="cuda"))
            del host
        elif backend == "cupy":
            import cupy as cp
            ops.append(cp.asarray(host))
            del host
        else:
            ops.append(host)
    return equation, ops


def _make_call(case: str, label: str, equation: str, ops: Sequence[Any],
               shapes: Sequence[tuple[int, ...]]):
    import pyqcd.einsum as pe
    if label == "default(profile=False)":
        return lambda: pe.contract(equation, *ops, profile=False)
    if label.startswith("mixed:optimize="):
        opt = label.split("=", 1)[1]
        return lambda: pe.contract(equation, *ops, kernel_force="mixed",
                                   optimize=opt, profile=False)
    if label.startswith("low:optimize="):
        opt = label.split("=", 1)[1]
        return lambda: pe.contract(equation, *ops, kernel_force="low",
                                   optimize=opt, profile=False)
    if label.startswith("high:optimize="):
        opt = label.split("=", 1)[1]
        return lambda: pe.contract(equation, *ops, kernel_force="high",
                                   optimize=opt, profile=False)
    if label.startswith("opt_einsum:expression:"):
        import opt_einsum as oe
        order = label.split("expression:", 1)[1]
        expr = oe.contract_expression(equation, *shapes, optimize=order)
        return lambda: expr(*ops)
    if label.startswith("opt_einsum:"):
        import opt_einsum as oe
        order = label.split(":", 1)[1]
        return lambda: oe.contract(equation, *ops, optimize=order)
    raise ValueError(f"unknown candidate label: {label}")


def _rel_fro(a: Any, b: Any, backend: str) -> float:
    if backend == "torch":
        import torch
        with torch.no_grad():
            num = torch.linalg.norm((a - b).reshape(-1)).item()
            den = torch.linalg.norm(b.reshape(-1)).item()
        return float(num / max(den, 1e-300))
    import numpy as np
    aa = np.asarray(a)
    bb = np.asarray(b)
    return float(np.linalg.norm((aa - bb).reshape(-1)) /
                 max(np.linalg.norm(bb.reshape(-1)), 1e-300))


def _peak_memory(label: str, case: str, dtype: str, backend: str) -> dict[str, Any]:
    """Child-process peak memory for one candidate (matches bench_mixed)."""
    import pyqcd.einsum as pe
    from pyqcd.einsum import _memory
    equation, ops = _build(case, dtype, backend)
    fn = _make_call(case, label, equation, ops, CASES[case]["shapes"])
    _memory.memory_probe_available()
    _memory.reset_peak_memory()
    out = fn()
    _sync(backend)
    peak = _memory.peak_memory_mb()
    _memory.release_memory()
    del out
    return {"label": label, "peak_mb": float(peak)}


def run_memory(case: str, dtype: str, backend: str,
               labels: Sequence[str]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for label in labels:
        completed = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--memory-child",
             case, label, dtype, backend],
            capture_output=True, text=True, timeout=7200)
        if completed.returncode != 0:
            results[label] = {"error": (completed.stderr or completed.stdout or "").strip()[-500:]}
            continue
        try:
            results[label] = json.loads(completed.stdout.strip().splitlines()[-1])
        except Exception as exc:  # noqa: BLE001
            results[label] = {"error": f"{type(exc).__name__}: {exc}; stdout={completed.stdout[-300:]}"}
    ref = None
    for key in ("opt_einsum:greedy", "opt_einsum:expression:greedy"):
        entry = results.get(key)
        if isinstance(entry, dict) and "peak_mb" in entry:
            ref = float(entry["peak_mb"])
            break
    for entry in results.values():
        if isinstance(entry, dict) and "peak_mb" in entry and ref:
            entry["ratio_vs_opt_einsum"] = float(entry["peak_mb"]) / ref
    return {"labels": list(labels), "results": results,
            "opt_einsum_reference_mb": ref}


def run_case(case: str, dtype: str, backend: str, rounds: int | None = None) -> dict[str, Any]:
    spec = CASES[case]
    rounds = int(rounds if rounds is not None else spec["rounds"])
    equation, ops = _build(case, dtype, backend)
    shapes = [tuple(int(x) for x in s) for s in spec["shapes"]]
    labels = candidates_for(case)
    calls = {}
    unavailable = {}
    warmup_outputs = {}
    warmup_times = {}
    print(f"\n=== CASE {case} backend={backend} dtype={dtype} "
          f"rounds={rounds} ops={len(ops)}", flush=True)
    print(f"    equation: {equation}", flush=True)
    for label in labels:
        try:
            fn = _make_call(case, label, equation, ops, shapes)
            _sync(backend)
            t0 = time.perf_counter()
            out = fn()
            _sync(backend)
            warmup_times[label] = time.perf_counter() - t0
            warmup_outputs[label] = out
            calls[label] = fn
        except Exception as exc:  # noqa: BLE001
            unavailable[label] = f"{type(exc).__name__}: {exc}"
    usable = [label for label in labels if label in calls]
    # Reference for accuracy: same-dtype precompiled expression (greedy) or greedy.
    ref_label = next((l for l in ("opt_einsum:expression:greedy",
                                  "opt_einsum:greedy") if l in warmup_outputs),
                     None)
    rel = {}
    if ref_label is not None:
        ref = warmup_outputs[ref_label]
        for label in usable:
            try:
                rel[label] = _rel_fro(warmup_outputs[label], ref, backend)
            except Exception as exc:  # noqa: BLE001
                rel[label] = f"error: {type(exc).__name__}: {exc}"
    del warmup_outputs
    samples = {label: [] for label in usable}
    for round_index in range(rounds):
        order = usable if round_index % 2 == 0 else list(reversed(usable))
        for label in order:
            fn = calls[label]
            try:
                _sync(backend)
                t0 = time.perf_counter()
                out = fn()
                _sync(backend)
                dt = time.perf_counter() - t0
                del out
                samples[label].append(dt)
            except Exception as exc:  # noqa: BLE001
                unavailable[label] = f"{type(exc).__name__}: {exc}"
    results: dict[str, Any] = {}
    for label in labels:
        if label in samples and samples[label]:
            vals = samples[label]
            results[label] = {
                "status": "ok",
                "samples_s": vals,
                "best_s": min(vals),
                "median_s": statistics.median(vals),
                "warmup_s": warmup_times.get(label),
                "rel_fro_vs_opt_ref": rel.get(label),
            }
            print(f"    {label:38s} best={min(vals)*1e3:10.3f} ms "
                  f"median={statistics.median(vals)*1e3:10.3f} ms "
                  f"rel={rel.get(label)!r}", flush=True)
        else:
            results[label] = {"status": "error", "error": unavailable.get(label)}
            print(f"    {label:38s} status=error error={unavailable.get(label)}",
                  flush=True)
    mixed_keys = [l for l in results if l.startswith("mixed:") and
                  results[l].get("status") == "ok"]
    opt_keys = [l for l in results if l.startswith("opt_einsum:") and
                results[l].get("status") == "ok"]
    mixed_best_label = min(mixed_keys, key=lambda l: results[l]["best_s"], default=None)
    opt_best_label = min(opt_keys, key=lambda l: results[l]["best_s"], default=None)
    mixed_best = results[mixed_best_label]["best_s"] if mixed_best_label else None
    opt_best = results[opt_best_label]["best_s"] if opt_best_label else None
    default_label = "default(profile=False)"
    default_best = results.get(default_label, {}).get("best_s")
    summary = {
        "case": case,
        "equation": equation,
        "shapes": [list(s) for s in shapes],
        "provenance": spec["provenance"],
        "rounds": rounds,
        "reference_label": ref_label,
        "unavailable": unavailable,
        "results": results,
        "mixed_best_label": mixed_best_label,
        "mixed_best_s": mixed_best,
        "opt_best_label": opt_best_label,
        "opt_best_s": opt_best,
        "speedup_mixed_vs_opt": (opt_best / mixed_best) if mixed_best and opt_best else None,
        "default_best_s": default_best,
        "speedup_default_vs_opt": (opt_best / default_best) if default_best and opt_best else None,
    }
    del ops
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    if backend == "torch":
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="numpy", choices=("numpy", "torch", "cupy"))
    parser.add_argument("--dtype", default="complex128", choices=("complex128", "complex64"))
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    parser.add_argument("--rounds", type=int, default=None,
                        help="override per-case default rounds")
    parser.add_argument("--memory", action="store_true",
                        help="also run child-process peak memory for the memory_labels of each case")
    parser.add_argument("--output")
    parser.add_argument("--memory-only", action="store_true",
                        help="skip timing; run only child-process peak memory for the requested cases")
    parser.add_argument("--memory-child", nargs=4,
                        metavar=("CASE", "LABEL", "DTYPE", "BACKEND"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.memory_child:
        case, label, dtype, backend = args.memory_child
        print(json.dumps(_peak_memory(label, case, dtype, backend)), flush=True)
        return 0
    if not args.output:
        parser.error("--output is required (except with --memory-child)")
    for case in args.cases:
        if case not in CASES:
            parser.error(f"unknown case {case!r}; choose from {', '.join(CASES)}")
    import pyqcd
    import pyqcd.einsum as pe
    metadata = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "cpu_count": os.cpu_count(),
        "python": sys.version,
        "pyqcd_version": pyqcd.__version__,
        "pyqcd_file": pyqcd.__file__,
        "pyqcd_einsum_file": pe.__file__,
        "backend": args.backend,
        "dtype": args.dtype,
        "rounds_override": args.rounds,
        "include_memory": bool(args.memory),
        "profile_enabled": False,
        "autotune_enabled": False,
        "profile_note": "stab59/stab60 benchmark reproduction: tune/profile OFF; direct forced kernels and precompiled opt_einsum expressions, explicitly profile=False",
        "env": {k: os.environ.get(k) for k in
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "PYQCD_EINSUM_PROFILE", "PYQCD_EINSUM_AUTOTUNE",
                 "PYQCD_EINSUM_MIXED_PRECISION", "PYQCD_EINSUM_MIXED_LOW")},
        "torch": None,
    }
    if args.backend == "torch":
        try:
            import torch
            metadata["torch"] = {
                "version": torch.__version__,
                "hip": getattr(torch.version, "hip", None),
                "cuda_available": bool(torch.cuda.is_available()),
                "device_count": int(torch.cuda.device_count()),
                "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        except Exception as exc:  # noqa: BLE001
            metadata["torch"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        import opt_einsum as oe
        metadata["opt_einsum_version"] = oe.__version__
    except Exception as exc:  # noqa: BLE001
        metadata["opt_einsum_version"] = f"error: {type(exc).__name__}: {exc}"
    metadata["memory_only"] = bool(args.memory_only)
    out = {"metadata": metadata, "cases": {}}
    for case in args.cases:
        entry: dict[str, Any] = {}
        if not args.memory_only:
            entry = run_case(case, args.dtype, args.backend, args.rounds)
        if (args.memory or args.memory_only) and CASES[case]["memory_labels"]:
            print(f"--- memory {case}", flush=True)
            mem = run_memory(case, args.dtype, args.backend,
                             CASES[case]["memory_labels"])
            entry["memory"] = mem
            for label, mentry in mem["results"].items():
                if "peak_mb" in mentry:
                    print(f"    {label:38s} peak={mentry['peak_mb']:.1f} MB "
                          f"ratio_vs_opt={mentry.get('ratio_vs_opt_einsum', float('nan')):.4f}",
                          flush=True)
                else:
                    print(f"    {label:38s} memory_error={mentry}", flush=True)
        out["cases"][case] = entry
        # Incremental save: a long run still keeps completed cases.
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=2, ensure_ascii=False)
    print(f"\nWROTE {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
