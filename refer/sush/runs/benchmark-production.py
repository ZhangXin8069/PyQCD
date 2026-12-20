#!/usr/bin/env python3
"""Production-scale lattice-QCD einsum benchmarks for pyqcd.einsum.

The scenes below use contractions and production tensor dimensions taken from the
actual QCD workflows in this repository (sush distillation 2pt/3pt contractions and
donghx gradient-flow sequential perambulator contraction).  Every timing is measured
for real on the current machine; nothing is estimated or copied.

Usage (run from the PyQCD repository root or with its PYTHONPATH):

    python refer/sush/runs/benchmark-production.py --backend cpu \
        --dtype complex128 --output refer/sush/runs/results.json

    python refer/sush/runs/benchmark-production.py --backend torch \
        --dtype complex128 --output refer/sush/runs/results-dcu.json

Timing methodology (production defaults, tune/profile ON):
  * operands are generated once with a fixed seed and reused for every candidate;
  * `PYQCD_EINSUM_PROFILE` and `PYQCD_EINSUM_AUTOTUNE` are left at their default
    (ON); a fresh `PYQCD_EINSUM_PROFILE_DIR` is created per run so no stale row
    hides the tune.  The first `pyqcd:default` call per scene performs the real
    automatic tune (default mode k4o4, subprocess isolation, default rounds/timeout),
    writes the winning profile row and then executes through it; later calls hit it.
  * the first call per candidate is a warmup outside timed samples; for pyqcd it
    includes the auto-tune wall clock, reported separately (`first_call_seconds`);
  * after warmup/tune all candidates are timed round-robin (interleaved) for
    `--rounds` rounds with device synchronisation before/after each call;
  * the full per-sample wall-clock list is saved in JSON with min/median and the
    Frobenius relative difference against an exact same-dtype opt_einsum result;
  * opt_einsum expression candidates are precompiled before timing (planning time
    reported separately); `--include-opt-contract` optionally also times direct
    `opt_einsum.contract` calls (planning inside each call, matching the legacy
    scripts supplied in this directory).
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import shutil
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Prefer the checkout containing this file (refer/sush/runs -> PyQCD root).
_REPO_ROOT = Path(__file__).resolve().parents[3]
if (_REPO_ROOT / "pyqcd").is_dir():
    sys.path.insert(0, str(_REPO_ROOT))

import opt_einsum as oe  # noqa: E402
import pyqcd  # noqa: E402
import pyqcd.einsum as pe  # noqa: E402


PRODUCTION_SCENES = {
    "sush_pjn3pt_u3_a": {
        "equation": "eifj,okpl,ambn,cgdh,ce,Gmo,gi,bdf,MLnp,Mhjl,ka->MGL",
        "shapes": [(4, 4, 100, 100), (4, 4, 400, 100), (4, 4, 100, 400),
                   (4, 4, 100, 100), (4, 4), (4, 4, 4), (4, 4),
                   (100, 100, 100), (3, 1, 400, 400),
                   (3, 100, 100, 100), (4, 4)],
        "provenance": (
            "refer/sush/_distillation/contraction.PJN.3pt.numpy.py:151 "
            "(beta6.308_mu-0.2510_ms-0.2170_L32x64; Nev_src=100, Nev_link=400, "
            "Mom block of 3 momenta, link_max=0, 4x4 gamma matrices)"),
    },
    "sush_pjn3pt_u3_b": {
        "equation": "eifj,okpl,agbh,cmdn,ce,Gmo,gi,bdf,MLnp,Mhjl,ka->MGL",
        "shapes": [(4, 4, 100, 100), (4, 4, 400, 100),
                   (4, 4, 100, 100), (4, 4, 100, 400),
                   (4, 4), (4, 4, 4), (4, 4),
                   (100, 100, 100), (3, 1, 400, 400),
                   (3, 100, 100, 100), (4, 4)],
        "provenance": (
            "refer/sush/_distillation/contraction.PJN.3pt.numpy.py:159 "
            "(same L32x64 production shapes; second Wick contraction variant)"),
    },
    "sush_pjn3pt_u3_c": {
        "equation": "ekfl,oipj,ambn,cgdh,ce,Gmo,gi,bdf,MLnp,Mhjl,ka->MGL",
        "shapes": [(4, 4, 100, 100), (4, 4, 400, 100), (4, 4, 100, 400),
                   (4, 4, 100, 100), (4, 4), (4, 4, 4), (4, 4),
                   (100, 100, 100), (3, 1, 400, 400),
                   (3, 100, 100, 100), (4, 4)],
        "provenance": (
            "refer/sush/_distillation/contraction.PJN.3pt.numpy.py:167 "
            "(same L32x64 production shapes; third Wick contraction variant)"),
    },
    "sush_pjn3pt_u3_d": {
        "equation": "ekfl,oipj,agbh,cmdn,ce,Gmo,gi,bdf,MLnp,Mhjl,ka->MGL",
        "shapes": [(4, 4, 100, 100), (4, 4, 400, 100),
                   (4, 4, 100, 100), (4, 4, 100, 400),
                   (4, 4), (4, 4, 4), (4, 4),
                   (100, 100, 100), (3, 1, 400, 400),
                   (3, 100, 100, 100), (4, 4)],
        "provenance": (
            "refer/sush/_distillation/contraction.PJN.3pt.numpy.py:175 "
            "(same L32x64 production shapes; fourth Wick contraction variant)"),
    },
    "sush_block3pt_comp": {
        "equation": "manb,gehf,codp,bd,Mfn,Mph,ac,MGem,MGog->MG",
        "shapes": [(4, 4, 400, 100), (4, 4, 400, 50), (4, 4, 100, 400),
                   (100, 100), (1, 50, 400), (1, 400, 400),
                   (4, 4), (1, 4, 4, 4), (1, 4, 4, 4)],
        "provenance": (
            "refer/sush/_distillation/contraction.block.numpy.32x64.compensation.copy.py:231 "
            "(Nev_src=100, Nev_curr=400, Nev block M=50, L32x64 production)"),
    },
    "sush_charm2pt_scalar": {
        "equation": "manb,cedf,bd,fn,ac,em->",
        "shapes": [(4, 4, 100, 100), (4, 4, 100, 100), (100, 100),
                   (100, 100), (4, 4), (4, 4)],
        "provenance": (
            "refer/sush/_distillation/contraction.block.numpy.32x64.compensation.copy.py:169 "
            "(Nev_src=100, 4x4 gamma matrices, scalar 2pt contraction)"),
    },
    "sush_charm2pt_mu": {
        "equation": "manb,cedf,bd,Mfn,ac,MFem->MF",
        "shapes": [(4, 4, 400, 100), (4, 4, 100, 400), (100, 100),
                   (1, 400, 400), (4, 4), (1, 4, 4, 4)],
        "provenance": (
            "refer/sush/_distillation/contraction.block.numpy.32x64.compensation.copy.py:183 "
            "(Nev_curr=400, Nev_src=100, 1 momentum in Mom_link, 4 currents)"),
    },
    "sush_bubble_mu": {
        "equation": "menf,Mfn,MKem->MK",
        "shapes": [(4, 4, 400, 400), (1, 400, 400), (1, 4, 4, 4)],
        "provenance": (
            "refer/sush/_distillation/contraction.block.numpy.32x64.compensation.copy.py:191 "
            "(Nev_curr=400, 1 momentum in Mom_link, 4 currents)"),
    },
    "sush_runs_u16": {
        "equation": ("ekfl,oupv,iwjx,ambn,cgdh,qsrt,ce,Gmo,Ggi,kq,su,Kbdf,"
                     "Nnp,Nhj,Mlr,Mtvx->awGKNM"),
        "shapes": [(4, 4, 100, 100)] * 6 + [(4, 4), (4, 4, 4), (4, 4, 4),
                                            (4, 4), (4, 4),
                                            (1, 100, 100, 100),
                                            (1, 100, 100), (1, 100, 100),
                                            (1, 100, 100),
                                            (1, 100, 100, 100)],
        "provenance": (
            "refer/sush/runs/benchmark-cpu*.py and benchmark-gpu*.py "
            "(16-operand user-supplied production contraction; exact shapes)"),
    },
    "donghx_flowed_seq": {
        "equation": "tSLnp,tambn->SLpamb",
        "shapes": [(6, 2, 21, 400, 400), (6, 4, 4, 200, 400)],
        "provenance": (
            "refer/donghx/_Gradient_Flow_GluonPDF/compare_windows.py:86 and "
            "benchmark_gpu.py:97-105 (NE=200, NV=400, L=21, 6 time slices, "
            "vertices (t,2,21,400,400), sequential (t,4,4,200,400))"),
    },
}


def _sync(backend: str) -> None:
    if backend == "torch":
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elif backend == "cupy":
        import cupy as cp
        cp.cuda.Device().synchronize()


def _dtype_info(dtype: str) -> tuple[np.dtype, object, str, str]:
    name = str(dtype).strip().lower()
    if name not in ("complex128", "complex64", "float128"):
        raise ValueError(f"unsupported dtype {dtype!r}")
    if name == "complex128":
        return np.dtype(np.complex128), np.complex128, "torch.complex128", "complex128"
    if name == "complex64":
        return np.dtype(np.complex64), np.complex64, "torch.complex64", "complex64"
    raise ValueError("only complex64/complex128 benchmarks are defined")


def _build_operands(shapes, dtype: str, backend: str, seed: int):
    np_dtype, _, torch_dtype_name, _ = _dtype_info(dtype)
    real_dtype = np.float32 if np_dtype == np.complex64 else np.float64
    rng = np.random.default_rng(seed)
    ops = []
    if backend == "torch":
        import torch
        t_dtype = getattr(torch, torch_dtype_name.split(".")[-1])
        device = torch.device("cuda")
        for shape in shapes:
            # Generate on host exactly as the numpy path, then transfer once.
            real = rng.standard_normal(shape, dtype=real_dtype)
            imag = rng.standard_normal(shape, dtype=real_dtype)
            host = (real + 1j * imag).astype(np_dtype) / 10.0
            del real, imag
            ops.append(torch.as_tensor(host, dtype=t_dtype, device=device))
            del host
        return ops
    for shape in shapes:
        real = rng.standard_normal(shape, dtype=real_dtype)
        imag = rng.standard_normal(shape, dtype=real_dtype)
        ops.append((real + 1j * imag).astype(np_dtype) / 10.0)
        del real, imag
    return ops


def _rel_diff(a, b, backend: str) -> float:
    if backend == "torch":
        import torch
        with torch.no_grad():
            num = torch.linalg.norm((a - b).reshape(-1)).item()
            den = torch.linalg.norm(b.reshape(-1)).item()
        return float(num / max(den, 1e-300))
    num = float(np.linalg.norm(np.asarray(a - b).reshape(-1)))
    den = float(np.linalg.norm(np.asarray(b).reshape(-1)))
    return num / max(den, 1e-300)


def _shape_of(x):
    return tuple(int(v) for v in getattr(x, "shape", ()))


def _nbytes(x, backend: str) -> int:
    if backend == "torch":
        return int(x.numel() * x.element_size())
    return int(getattr(x, "nbytes", 0))


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=10)
        return out.strip()
    except Exception:
        return None


def _gpu_name(backend: str) -> str | None:
    if backend == "torch":
        try:
            import torch
            if torch.cuda.is_available():
                return torch.cuda.get_device_name(0)
        except Exception:
            return None
    return None


def _candidate_specs(scene: dict, backend: str,
                     include_opt_contract: bool = False
                     ) -> tuple[dict[str, dict], dict[str, Any]]:
    """Build candidate specs plus full planner-cost metadata for all optimizers.

    opt_einsum baselines are precompiled expressions for every distinct planner
    path among greedy/dp/branch-2 whose planner FLOP cost is within 3x of the
    cheapest path (a path 5-8x more expensive is genuinely dominated; its cost
    is still recorded).  Identical paths from different optimizer names are
    deduplicated.  Planning is done once before timing the way pyqcd warms up its
    planner, and every planner cost/planning time is saved in the result JSON so
    the baseline selection is auditable.  Optionally a direct
    opt_einsum.contract call (planning inside each call) can be added.
    """
    specs = {}
    planner = {}
    # pyqcd default route (profile disabled, tune=false default route = mixed + dp)
    # pyqcd default route with production defaults: profile enabled + auto tune on.
    # The first call for a key runs the tune pass and writes the winning row; later
    # calls hit that row. profile=False is deliberately NOT passed here.
    specs["pyqcd:default"] = {
        "kind": "pyqcd",
        "kwargs": {},
    }
    paths = []
    for order in ("greedy", "dp", "branch-2"):
        t0 = time.perf_counter()
        try:
            path, info = oe.contract_path(scene["equation"], *scene["shapes"],
                                          shapes=True, optimize=order)
        except Exception as exc:
            planner[order] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        elapsed = time.perf_counter() - t0
        key = tuple(tuple(int(v) for v in step) for step in path)
        planner[order] = {
            "planning_seconds": elapsed,
            "opt_cost": float(info.opt_cost),
            "largest_intermediate_elements": int(info.largest_intermediate),
            "path": [list(step) for step in path],
        }
        paths.append((order, float(info.opt_cost), key))
    if paths:
        min_cost = min(cost for _, cost, _ in paths)
        seen = {}
        for order, cost, key in paths:
            ratio = cost / max(min_cost, 1.0)
            label = f"opt_einsum:expression:{order}"
            if ratio > 3.0:
                specs.setdefault("_excluded", {})[order] = {
                    "reason": f"planner cost ratio {ratio:.2f}x > 3x minimum",
                    "opt_cost": cost,
                }
                continue
            if key in seen:
                specs.setdefault("_aliases", {})[order] = seen[key]
                continue
            seen[key] = label
            specs[label] = {
                "kind": "oe_expression",
                "optimize": order,
                "planner_cost": cost,
                "cost_ratio_to_min": ratio,
            }
            if include_opt_contract:
                specs[f"opt_einsum:contract:{order}"] = {
                    "kind": "oe_contract",
                    "optimize": order,
                }
    # Move bookkeeping out of executable candidates.
    excluded = specs.pop("_excluded", {})
    aliases = specs.pop("_aliases", {})
    planner["_selection"] = {
        "cost_threshold_ratio": 3.0,
        "excluded": excluded,
        "aliases": aliases,
    }
    return specs, planner

def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _attach_profile_rows(result: dict, profile_dir: Path) -> None:
    """Attach the tuned profile row(s) for this scene from the real table."""
    rows = _csv_rows(profile_dir / "pyqcd.einsum.profile.csv")
    eq = "".join(str(result.get("equation", "")).split())
    matched = [row for row in rows
               if "".join(str(row.get("equation", "")).split()) == eq]
    result["tuned_profile_rows"] = matched
    if matched:
        result["tuned_profile"] = matched[-1]


def run_scene(name: str, scene: dict, *, backend: str, dtype: str,
              warmup: int, rounds: int, seed: int,
              include_opt_contract: bool = False,
              write_peak: bool = False) -> dict:
    shapes = [tuple(s) for s in scene["shapes"]]
    equation = scene["equation"]
    input_elements = int(sum(int(np.prod(s)) for s in shapes))
    input_bytes = int(input_elements * (16 if dtype == "complex128" else 8))
    print(f"\n=== SCENE {name}  dtype={dtype} backend={backend} "
          f"ops={len(shapes)} inputs={input_elements} ({input_bytes/1024**2:.1f} MiB)")
    print(f"    equation: {equation}", flush=True)
    ops = _build_operands(shapes, dtype, backend, seed)
    specs, planner_costs = _candidate_specs(scene, backend, include_opt_contract=include_opt_contract)
    calls = {}
    built = {}
    planning = {}
    # Precompile opt_einsum expressions outside timing.
    for label, spec in specs.items():
        try:
            if spec["kind"] == "pyqcd":
                kwargs = dict(spec["kwargs"])
                def fn(eq=equation, _ops=ops, _kw=kwargs):
                    return pe.contract(eq, *_ops, **_kw)
            elif spec["kind"] == "oe_contract":
                order = spec["optimize"]
                def fn(eq=equation, _ops=ops, _order=order):
                    return oe.contract(eq, *_ops, optimize=_order)
            elif spec["kind"] == "oe_expression":
                t0 = time.perf_counter()
                expr = oe.contract_expression(equation, *shapes,
                                              optimize=spec["optimize"])
                planning[label] = time.perf_counter() - t0
                def fn(_expr=expr, _ops=ops):
                    return _expr(*_ops)
            else:
                continue
        except Exception as exc:  # construct-time error: record honestly
            built[label] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            continue
        calls[label] = fn

    # Warmup once per candidate (also captures first-call compilation/planning
    # behaviour of pyqcd; excluded from timed steady-state samples).
    warmup_seconds = {}
    for label, fn in calls.items():
        try:
            t0 = time.perf_counter()
            _sync(backend)
            out = fn()
            _sync(backend)
            warmup_seconds[label] = time.perf_counter() - t0
            built[label] = {"status": "ok", "warmup_seconds": warmup_seconds[label]}
            del out
        except Exception as exc:
            built[label] = {"status": "error",
                            "error": f"{type(exc).__name__}: {exc}"}

    usable = [label for label in calls if built[label].get("status") == "ok"]
    # Reference: exact opt_einsum expression result (same dtype) if available;
    # otherwise opt_einsum dp contract; otherwise first successful candidate.
    ref_order = ([l for l in usable if l.startswith("opt_einsum:expression:")]
                 + [l for l in usable if l.startswith("opt_einsum:contract")]
                 + [l for l in usable if l == "pyqcd:default"]
                 + list(usable))
    ref_label = next((l for l in ref_order if l in usable), None)
    ref_out = None
    if ref_label:
        try:
            _sync(backend)
            ref_out = calls[ref_label]()
            _sync(backend)
        except Exception as exc:
            built[ref_label] = {"status": "error",
                                "error": f"reference failed: {type(exc).__name__}: {exc}"}
            ref_label = None
            usable = [l for l in usable if built[l].get("status") == "ok"]

    # Correctness pass: one real call per candidate against the reference; the
    # result is discarded immediately so large production outputs are not kept
    # several times in memory.
    correctness = {}
    pyqcd_diag = {}
    for label in usable:
        try:
            _sync(backend)
            out = calls[label]()
            _sync(backend)
            if ref_label and ref_out is not None:
                correctness[label] = {
                    "rel_fro_vs_reference": _rel_diff(out, ref_out, backend),
                    "reference_label": ref_label,
                }
            if label == "pyqcd:default":
                try:
                    rec = pe.last_mixed() if hasattr(pe, "last_mixed") else None
                    if rec is not None:
                        pyqcd_diag["last_mixed"] = dict(rec)
                except Exception:
                    pass
                try:
                    lk = pe.last_kernel() if hasattr(pe, "last_kernel") else None
                    if lk is not None:
                        pyqcd_diag["last_kernel"] = dict(lk)
                except Exception:
                    pass
            del out
        except Exception as exc:
            built[label] = {"status": "error",
                            "error": f"{type(exc).__name__}: {exc}"}
    usable = [l for l in usable if built[l].get("status") == "ok"]
    if ref_out is not None:
        del ref_out

    # Round-robin interleaved timing (like bench_mixed).
    samples = {label: [] for label in usable}
    for round_index in range(rounds):
        order = usable if round_index % 2 == 0 else list(reversed(usable))
        for label in order:
            try:
                _sync(backend)
                t0 = time.perf_counter()
                out = calls[label]()
                _sync(backend)
                elapsed = time.perf_counter() - t0
                samples[label].append(elapsed)
                del out
            except Exception as exc:
                built[label] = {"status": "error",
                                "error": f"{type(exc).__name__}: {exc}"}
                samples.pop(label, None)

    # Per-candidate result summary.
    results = {}
    for label, info in built.items():
        entry = dict(info)
        if "warmup_seconds" in entry:
            entry["first_call_seconds"] = entry["warmup_seconds"]
            if label == "pyqcd:default":
                entry["first_call_seconds_including_tune_or_compile"] = entry["warmup_seconds"]
        if label in usable and label in samples and samples[label]:
            vals = samples[label]
            entry["samples_s"] = vals
            entry["min_s"] = min(vals)
            entry["median_s"] = statistics.median(vals)
            if label in correctness:
                entry.update(correctness[label])
            if label == "pyqcd:default" and pyqcd_diag:
                entry.update(pyqcd_diag)
        results[label] = entry

    # Free operands/reference state to keep memory low across scenes.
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
    for label, entry in results.items():
        status = entry.get("status", "?")
        if status == "ok" and "min_s" in entry:
            print(f"    {label:34s} min={entry['min_s']*1e3:10.3f} ms  "
                  f"median={entry['median_s']*1e3:10.3f} ms  "
                  f"rel={entry.get('rel_fro_vs_reference', float('nan')):.3e}  "
                  f"warmup={entry.get('warmup_seconds', 0.0)*1e3:.3f} ms", flush=True)
        else:
            print(f"    {label:34s} status={status} error={entry.get('error','')[:120]}",
                  flush=True)
    return {
        "equation": equation,
        "shapes": [list(s) for s in shapes],
        "provenance": scene.get("provenance", ""),
        "dtype": dtype,
        "backend": backend,
        "input_elements": input_elements,
        "input_bytes": input_bytes,
        "seed": seed,
        "warmup": warmup,
        "rounds": rounds,
        "planning_seconds": planning,
        "opt_einsum_planner_costs": planner_costs,
        "results": results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cpu", choices=("cpu", "torch"))
    parser.add_argument("--dtype", default="complex128",
                        choices=("complex128", "complex64"))
    parser.add_argument("--cases", nargs="*", default=list(PRODUCTION_SCENES))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--include-opt-contract", action="store_true",
                        help="also time direct opt_einsum.contract(best planner) calls")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    for name in args.cases:
        if name not in PRODUCTION_SCENES:
            parser.error(f"unknown scene {name!r}; available: {', '.join(PRODUCTION_SCENES)}")
    if args.warmup < 0 or args.rounds < 1:
        parser.error("warmup must be >=0 and rounds >=1")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile_dir = out_path.parent / (out_path.stem + "-profiles")
    profile_dir.mkdir(parents=True, exist_ok=True)
    # Fresh key table for this measurement run: profile/tune stay at production
    # defaults (ON), only the storage directory is isolated so previous runs do
    # not pre-populate rows.
    for stale_name in ("pyqcd.einsum.profile.csv", "pyqcd.einsum.record.csv"):
        stale = profile_dir / stale_name
        if stale.exists():
            stale.unlink()
    os.environ.pop("PYQCD_EINSUM_PROFILE", None)
    os.environ.pop("PYQCD_EINSUM_AUTOTUNE", None)
    os.environ["PYQCD_EINSUM_PROFILE_DIR"] = str(profile_dir)

    metadata = {
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "cpu_count": os.cpu_count(),
        "python": sys.version,
        "pyqcd_version": pyqcd.__version__,
        "pyqcd_file": pyqcd.__file__,
        "pyqcd_einsum_file": pe.__file__,
        "git_head": _git_head(),
        "numpy_version": np.__version__,
        "opt_einsum_version": oe.__version__,
        "profile_dir": str(profile_dir),
        "profile_enabled": True,
        "autotune_enabled": True,
        "profile_note": "production defaults: PYQCD_EINSUM_PROFILE / PYQCD_EINSUM_AUTOTUNE unset (=on); fresh profile dir per run",
        "threads_env": {k: os.environ.get(k) for k in
                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "MKL_NUM_THREADS", "PYQCD_EINSUM_PROFILE",
                         "PYQCD_EINSUM_AUTOTUNE", "PYQCD_EINSUM_NOTICE",
                         "PYQCD_EINSUM_PROFILE_DIR")},
        "torch": None,
        "gpu_name": _gpu_name(args.backend),
        "backend": args.backend,
        "dtype": args.dtype,
        "warmup": args.warmup,
        "rounds": args.rounds,
        "seed": args.seed,
        "include_opt_contract": bool(args.include_opt_contract),
        "scenes_order": list(args.cases),
    }
    if args.backend == "torch":
        try:
            import torch
            metadata["torch"] = {
                "version": torch.__version__,
                "hiptest": getattr(torch.version, "hip", None),
                "cuda_available": bool(torch.cuda.is_available()),
                "device_count": int(torch.cuda.device_count()),
            }
        except Exception as exc:
            metadata["torch"] = {"error": f"{type(exc).__name__}: {exc}"}
    results = {}
    for name in args.cases:
        results[name] = run_scene(
            name, PRODUCTION_SCENES[name], backend=args.backend,
            dtype=args.dtype, warmup=args.warmup, rounds=args.rounds,
            seed=args.seed, include_opt_contract=args.include_opt_contract)
        _attach_profile_rows(results[name], profile_dir)
        rec_src = profile_dir / "pyqcd.einsum.record.csv"
        if rec_src.exists():
            try:
                shutil.copy2(rec_src, profile_dir / f"record-{name}.csv")
            except OSError:
                pass
        # Save incrementally so an interrupted long run still leaves real data.
        payload = {"metadata": metadata, "scenes": results}
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                  default=str) + "\n", encoding="utf-8")
        tmp.replace(out_path)
    print("\nWROTE", args.output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
