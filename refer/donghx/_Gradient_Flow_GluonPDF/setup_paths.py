from dataclasses import replace
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PRODUCTION = ROOT.parent / "quark_l32x96_B_rf025_front50_20261127"
ACTIVE_CODE = ROOT.parent / "quark_gf_rf025_front50_missing_na100_20261203" / "f32"
CUDA = ROOT.parent / "quark_gf_cuda_contraction_20261208"
REUSE = ROOT.parent / "quark_gf_cuda_F32P30_reuse_20261208"
sys.path[:0] = list(map(str, (ACTIVE_CODE, PRODUCTION, CUDA, REUSE)))

from common import CURRENTS, TSEPS, case_times, config_for, support_times

NE, NV, NZ, TASK = 200, 400, 21, 1


def run_dir():
    return ROOT / "runs" / os.environ["SLURM_JOB_ID"]


def local_dir():
    return Path(os.environ["BENCH_SCRATCH"])


def test_cfg(row, mode):
    work = local_dir() if mode == "optimized" else run_dir()
    return replace(config_for(row), work_root=work / "basis_cache")


def cases(tj):
    result = []
    for sep in TSEPS:
        for dt in range(sep+1):
            source, sink, _, boundary = case_times(tj, sep, dt)
            result.append((sep, dt, source, sink, boundary))
    return result


def input_plan(row):
    plan = {}
    for tj in CURRENTS:
        times = support_times(tj, row["window"])
        for _, _, source, sink, _ in cases(tj):
            plan.setdefault(source, set()).update((*times, sink))
            plan.setdefault(sink, set()).update(times)
    return {t: sorted(indices) for t, indices in sorted(plan.items())}
