"""Time full host conversion and GPU reduction on the same QUDA output."""
import json
import os
from statistics import median

import numpy as np

from settings import ROOT, TASK, PRODUCTION
from common import NT, atomic_json, check_inputs, config_for, load_manifest, sha256, selected_currents
from generate_flowed_vertex_l32x96 import initialize_pyquda
from metrics import error, measured

import sys
sys.path.insert(0, str(PRODUCTION))
from flow_safety import validate_initial_only


def complex_cpu(li, cp, eo, targets):
    lex = li.lexico(cp.asnumpy(eo), multi=True)
    # Match the production loop's norm calculation on strided lexicographic modes.
    norm = np.stack([np.sum(abs(lex[i, :, :, :, :, k, :])**2, axis=(1, 2, 3, 4))
                     for i in range(len(eo)) for k in range(4)])
    return norm, [lex[:, t].transpose(0, 4, 1, 2, 3, 5).astype(np.complex64)
                  .reshape(-1, 32, 32, 32, 3) for t in targets]


def complex_gpu(cp, eo, targets, order):
    count, parity, nt, nz, ny, xh, spin, nc = eo.shape
    norm = cp.sum(eo.real**2 + eo.imag**2, axis=(1, 3, 4, 5, 7))
    norm = cp.asnumpy(norm.transpose(0, 2, 1).reshape(count*spin, nt))
    slices = []
    for t in targets:
        slab = cp.ascontiguousarray(eo[:, :, t]).reshape(count, parity*nz*ny*xh, spin, nc)
        slab = slab[:, order[t]].reshape(count, nz, ny, xh*2, spin, nc)
        slab = slab.transpose(0, 4, 1, 2, 3, 5).astype(cp.complex64)
        slices.append(cp.asnumpy(slab).reshape(count*spin, nz, ny, xh*2, nc))
    return norm, slices


def main():
    import cupy as cp

    assert os.environ["SLURM_JOB_PARTITION"] == "na100-ins"
    m = load_manifest()
    row = m["tasks"][TASK]
    check_inputs(row)
    cfg = config_for(row)
    sigma = 0
    targets = selected_currents(row, sigma)
    eig = np.load(cfg.eigen_path(sigma), mmap_mode="r")
    state = initialize_pyquda(cfg)
    assert state["size"] == 1
    li = state["latt_info"]
    dr = state["dirac"]
    validate_initial_only(dr.smear_param)
    cache = json.loads(cfg.basis_done_path(sigma).read_text())
    stored = []
    for t in targets:
        path = cfg.basis_path(sigma, t)
        assert sha256(path) == cache["slice_sha256"][str(t)]
        stored.append(np.load(path, mmap_mode="r"))
    t, z, y, half_x = np.ogrid[:NT, :32, :32, :16]
    first_parity = (t+z+y) % 2
    even_x = first_parity*(32**3//2) + z*32*16 + y*16 + half_x
    odd_x = (1-first_parity)*(32**3//2) + z*32*16 + y*16 + half_x
    order = np.stack(np.broadcast_arrays(even_x, odd_x), axis=-1).reshape(NT, -1)
    order = {j: cp.asarray(order[j]) for j in targets}
    with np.load(cfg.basis_done_path(sigma).with_name("norm_diagnostics.npz")) as diagnostics:
        saved_norm = diagnostics["norm_by_mode_time"]
    job = os.environ["SLURM_JOB_ID"]
    result = dict(job=job, host=os.uname().nodename, status="RUNNING", sigma=sigma,
                  conf=row["conf"], flow_time_a2=row["flow_time_a2"], rf_fm=row["radius_fm"],
                  retained_times=targets, epsilon=row["epsilon"], n_steps=row["nstep"], batches=[])
    path = ROOT / "runs" / job / "basis.json"
    for count in (16, 32):
        lex = np.zeros((count//4, NT, 32, 32, 32, 4, 3), dtype=np.complex128)
        for k in range(count):
            lex[k//4, sigma, :, :, :, k%4, :] = eig[k]
        src = state["Multi"](li, count//4, cp.asarray(li.evenodd(lex, multi=True)))
        out = state["Multi"](li, count//4)
        del lex

        def flow():
            state["perform"](out.data_ptrs, src.data_ptrs, dr.invert_param, dr.smear_param,
                             dr.obs_param, count//4)

        _, flow_first = measured(cp, flow)
        _, flow_warm = measured(cp, flow)
        eo = out.data
        assert eo.shape == (count//4, 2, NT, 32, 32, 16, 4, 3), eo.shape
        old, _ = measured(cp, lambda: complex_cpu(li, cp, eo, targets))
        new, _ = measured(cp, lambda: complex_gpu(cp, eo, targets, order))
        checks = dict(norm=error(old[0], new[0], "norm", 2e-12),
                      saved_norm=error(saved_norm[:count], new[0], "saved norm", 2e-10),
                      slices=[error(x, y, "parity reorder", 2e-12) for x, y in zip(old[1], new[1])],
                      saved_slices=[error(x[:count], y, "saved slice", 2e-7)
                                    for x, y in zip(stored, new[1])])
        old_tail = tail_fraction(old[0], sigma, row["window"])
        new_tail = tail_fraction(new[0], sigma, row["window"])
        checks["tail_fraction"] = error(old_tail, new_tail, "tail fraction", 2e-12)
        assert new_tail.max() <= m["per_column_squared_norm_gate"]
        samples = {"cpu": [], "gpu": []}
        for ir in range(3):
            funcs = (("cpu", lambda: complex_cpu(li, cp, eo, targets)),
                     ("gpu", lambda: complex_gpu(cp, eo, targets, order)))
            for label, fun in funcs[::1 if ir % 2 == 0 else -1]:
                cp.get_default_memory_pool().free_all_blocks()
                _, stats = measured(cp, fun)
                samples[label].append(stats)
        summary = dict(
            modes=count, warm_flow=flow_warm, first_flow=flow_first, correctness=checks,
            production_transfer_bytes=eo.nbytes,
            optimized_transfer_bytes=new[0].nbytes + sum(x.nbytes for x in new[1]),
            samples=samples, median_seconds={k: median(x["seconds"] for x in v) for k, v in samples.items()})
        result["batches"].append(summary)
        atomic_json(path, result)
        print("BASIS_BATCH_PASS", count, summary["median_seconds"], flush=True)
        del eo, src, out, old, new
        cp.get_default_memory_pool().free_all_blocks()
    result["status"] = "PASS"
    atomic_json(path, result)
    atomic_json(ROOT / "done" / f"basis_{job}.json", result)


def tail_fraction(norm, sigma, window):
    times = np.arange(norm.shape[1])
    dx = abs(times-sigma)
    mask = np.minimum(dx, norm.shape[1]-dx) > window
    return norm[:, mask].sum(axis=1) / norm.sum(axis=1)


if __name__ == "__main__":
    main()
