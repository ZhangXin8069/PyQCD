"""Time the production and optimized C2/C3 drivers on four independent GPUs."""
import argparse
from collections import defaultdict
import json
import os
from time import perf_counter

import numpy as np
import cupy as cp

from setup_paths import CURRENTS, NE, NV, NZ, TASK, cases, run_dir, support_times, test_cfg
import gpu_worker as production
from common import (MOMENTA, atomic_json, atomic_npz, check_inputs, load_manifest,
                    manifest_hash, output_dir, project_spin, read_case, sha256)
from cuda_contractions import GemmContractor, c2_reusing_spin, vvv_z_batch
from flow_common_l32x96 import create_omega, first_order_weights, phase_3pt, seq_peram, spin_objects
from generate_flowed_vertex_l32x96 import flowed_gauge_time
from io_stage import LocalInputs, counters, delta
from metrics import error, measured
from reuse import c3_from_h, sink_h, vertices
from spin2_contractions import SPECS, c2_reference


def timed(times, name, operation):
    before, start = counters(), perf_counter()
    answer = operation()
    cp.cuda.get_current_stream().synchronize()
    entry = times.setdefault(name, dict(seconds=0., io={k: 0 for k in before}))
    entry["seconds"] += perf_counter()-start
    for key, value in delta(before, counters()).items():
        entry["io"][key] += value
    return answer


def check_case(row, tj, sep, dt, arrays, manifest):
    c2, c3, wick, projected = arrays
    ref_c3, ref_wick, ref_c2, ref_projected, receipt = read_case(row, tj, sep, dt)
    tol = manifest["algebra_relative_l2_gate"]
    checks = {
        k: error(a, b, (tj, sep, dt, k), tol)["relative_L2"]
        for k, a, b in [("C2", ref_c2, c2), ("C3", ref_c3, c3), ("projection", ref_projected, projected)]
    }
    checks.update({spec[0]: error(ref_wick[i], wick[i], (tj, sep, dt, spec[0]), tol)["relative_L2"]
                   for i, spec in enumerate(SPECS)})
    return dict(relative_l2=checks, reference_sha256=receipt["npz_sha256"])


def write_case(row, tj, sep, dt, arrays, target, checks, c2_oracle):
    c2, c3, wick, projected = arrays
    # Retain the validated input labels and replace all science payloads.
    with np.load(output_dir(row, tj, sep, dt) / "correlators.npz", allow_pickle=False) as archive:
        metadata = {k: archive[k] for k in archive.files
                    if k not in {"c2_common", "c3_flavor", "signed_wick", "c3_projected", "c3_projected_u_minus_d"}}
    path = target / "correlators.npz"
    atomic_npz(path, **metadata, c2_common=c2, c3_flavor=c3, signed_wick=wick, c3_projected=projected,
               c3_projected_u_minus_d=projected[:, 0]-projected[:, 1])
    with np.load(path, allow_pickle=False) as archive:
        for k, v in zip(("c2_common", "c3_flavor", "signed_wick", "c3_projected"), arrays):
            np.testing.assert_array_equal(archive[k], v)
    atomic_json(target / "receipt.json", dict(status="PASS", job=os.environ["SLURM_JOB_ID"],
                task=row["task"], conf=row["conf"], current=tj, tsep=sep, dt=dt, checks=checks,
                c2_full_spin_max_relative_l2=c2_oracle, npz_sha256=sha256(path), manifest_sha256=manifest_hash()))


def compact_vertex(cfg, manifest, tj, times):
    bases = []
    for sigma in times:
        meta = json.loads(cfg.basis_done_path(sigma).read_text())
        assert meta["schema"] == manifest["basis_schema"] and meta["manifest_sha256"] == manifest_hash()
        assert meta["n_steps"] == cfg.n_steps and meta["flow_time"] == cfg.flow_time
        path = cfg.basis_path(sigma, tj)
        assert sha256(path) == meta["slice_sha256"][str(tj)]
        a = cp.asarray(np.load(path, mmap_mode="r"))
        assert a.shape == (NV, 32, 32, 32, 3) and a.dtype == cp.complex64 and bool(cp.isfinite(a).all())
        bases.append(a)
    second, first = cp.asarray(create_omega(NV)), cp.asarray(first_order_weights(NV))
    product = first[:, None] * first[None, :]
    assert bool(cp.all(second == second.T)) and bool(cp.all(product == product.T))
    return vertices(cp, bases, cp.asarray(flowed_gauge_time(cfg, tj)), second, product, NZ)


def run_optimized(row, tj, samples, manifest, cfg, stages, target, record, persist):
    inputs = LocalInputs()
    times = support_times(tj, row["window"])
    j = timed(stages, "vertex", lambda: compact_vertex(cfg, manifest, tj, times))
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    groups = defaultdict(list)
    for sep, dt, source, sink, sign in samples:
        groups[sink].append((sep, dt, source, sign))
    g, _, q = spin_objects(cp)
    phases = cp.stack([phase_3pt([p, 0, 0], xp=cp)[:, 0, 0] for p in MOMENTA])
    con = GemmContractor(cp)
    host_vvv = {}
    coefficients = np.array([s[2] for s in SPECS]).reshape(6, 1, 1, 1, 1, 1, 1)
    tol = manifest["algebra_relative_l2_gate"]

    def vvv(t):
        if t not in host_vvv:
            host_vvv[t] = cp.asnumpy(vvv_z_batch(cp, phases, cp.asarray(inputs.eigen(t))))
        return cp.asarray(host_vvv[t])

    def peram(t):
        arr, lookup = inputs.peram(t)
        return cp.asarray(arr[[lookup[sigma] for sigma in times]])

    for sink, entries in groups.items():
        vs = list(timed(stages, "input_vvv", lambda: vvv(sink))[:, None])
        h, mem = measured(cp, lambda: timed(stages, "H", lambda: sink_h(cp, seq_peram(peram(sink), cp), j, True)))
        record["max_sampled_gpu_bytes"] = max(record.get("max_sampled_gpu_bytes", 0), mem["peak_device_bytes_sampled"])
        pool.free_all_blocks()
        for sep, dt, source, boundary in entries:
            b = timed(stages, "input_peram", lambda: peram(source))
            arr, lookup = inputs.peram(source)
            p = cp.asarray(arr[lookup[sink], :, :, :NE, :NE])
            vr = list(timed(stages, "input_vvv", lambda: vvv(source).conj())[:, None])

            def c2():
                value = boundary * cp.asnumpy(c2_reusing_spin(p, vs, vr, g, q, con))
                full = boundary * np.concatenate([cp.asnumpy(c2_reference(p, v, w, g, q, con))
                                                   for v, w in zip(vs, vr)], axis=1)
                return value, error(full, value, "full-spin C2", tol)["relative_L2"]

            c2_value, c2_oracle = timed(stages, "C2", c2)
            wick, mem = measured(cp, lambda: timed(stages, "C3", lambda: boundary * coefficients *
                                     cp.asnumpy(c3_from_h(h, b, p, vs, vr, g, q, con, NZ))))
            record["max_sampled_gpu_bytes"] = max(record["max_sampled_gpu_bytes"], mem["peak_device_bytes_sampled"])
            c3 = np.stack((wick[:4].sum(axis=0), wick[4:].sum(axis=0)))
            arrays = c2_value, c3, wick, project_spin(c3)
            checks = timed(stages, "validation", lambda: check_case(row, tj, sep, dt, arrays, manifest))
            case_dir = target(row, tj, sep, dt)
            timed(stages, "output", lambda: write_case(row, tj, sep, dt, arrays, case_dir, checks, c2_oracle))
            record["cases"][f"{sep}-{dt}"] = dict(checks, output_bytes=(case_dir / "correlators.npz").stat().st_size)
            del b, p, vr
            pool.free_all_blocks()
            persist()
        del h, vs
        pool.free_all_blocks()
        print("SINK_GROUP_PASS", tj, sink, len(record["cases"]), flush=True)


def run_baseline(row, tj, samples, manifest, cfg, stages, target, record, persist):
    production.config_for = lambda row: cfg
    production.gauge_config = lambda row: cfg
    production.output_dir = target
    pool = cp.get_default_memory_pool()
    c2 = {}
    for sep, dt, *_ in samples:
        c2[sep, dt] = timed(stages, "C2_with_raw_input", lambda: production.c2_oracle(row, tj, sep, dt, manifest))
        pool.free_all_blocks()
    times = support_times(tj, row["window"])
    j = timed(stages, "vertex", lambda: production.load_vertices(row, tj, times))
    for sep, dt, *_ in samples:
        timed(stages, "C3_with_raw_input_and_output", lambda: production.contract_case(
            row, tj, sep, dt, times, j, c2[sep, dt], manifest, oracle=(sep, dt) == (7, 3)))
        pool.free_all_blocks()
        path = target(row, tj, sep, dt) / "correlators.npz"
        def validate():
            with np.load(path, allow_pickle=False) as saved:
                arrays = tuple(saved[k] for k in ("c2_common", "c3_flavor", "signed_wick", "c3_projected"))
            return check_case(row, tj, sep, dt, arrays, manifest)
        checks = timed(stages, "validation", validate)
        record["cases"][f"{sep}-{dt}"] = dict(checks, output_bytes=path.stat().st_size)
        persist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("baseline", "optimized"))
    parser.add_argument("worker", type=int, choices=range(4))
    args = parser.parse_args()
    assert os.environ["SLURM_JOB_PARTITION"] == "na100-ins"
    cp.cuda.Device(0).use()
    cp.get_default_memory_pool().set_limit(size=70*1024**3)
    device = cp.cuda.runtime.getDeviceProperties(0)
    pci_bus = cp.cuda.Device(0).pci_bus_id
    assert cp.cuda.runtime.memGetInfo()[1] >= 75*1024**3
    started, initial = perf_counter(), counters()
    manifest = load_manifest()
    row = manifest["tasks"][TASK]
    check_inputs(row)
    tj = CURRENTS[args.worker]
    smoke = os.environ.get("BENCH_SMOKE") == "1"
    cfg = test_cfg(row, args.mode) if not smoke else production.config_for(row)
    samples = cases(tj)
    if smoke:
        samples = [c for c in samples if c[:2] == (7, 3)]

    def target(row, tj, sep, dt):
        return run_dir() / "C3_C2" / f"tJ{tj:03d}" / f"tsep{sep:02d}" / f"dt{dt:02d}"

    device_name = device["name"]
    if isinstance(device_name, bytes):
        device_name = device_name.decode()
    record = dict(status="RUNNING", host=os.uname().nodename, current=tj, mode=args.mode,
                  pci_bus=pci_bus, gpu=device_name, used_smoke=smoke, stages={}, cases={})

    def persist():
        record.update(seconds=perf_counter()-started, io=delta(initial, counters()))
        atomic_json(run_dir() / f"corr_worker{args.worker}.json", record)

    persist()
    function = run_optimized if args.mode == "optimized" else run_baseline
    function(row, tj, samples, manifest, cfg, record["stages"], target, record, persist)
    assert len(record["cases"]) == len(samples)
    record["status"] = "PASS"
    persist()


if __name__ == "__main__":
    main()
