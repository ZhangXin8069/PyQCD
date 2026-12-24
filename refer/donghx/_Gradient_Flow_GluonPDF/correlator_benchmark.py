"""Full 63-case F32P30 benchmark with the same cropped inputs for each variant."""
from collections import defaultdict
import json
import os
from time import perf_counter

import numpy as np

from settings import ROOT, TASK, CURRENT, NE, NV, NZ
from common import (MOMENTA, TSEPS, atomic_json, case_times, check_inputs, config_for,
                    load_manifest, manifest_hash, project_spin, read_case, sha256, support_times)
from cuda_contractions import GemmContractor, Insertion, c2_reusing_spin, c3_reusing_insertion, vvv_z_batch
from flow_common_l32x96 import create_omega, first_order_weights, phase_3pt, seq_peram, spin_objects
from generate_flowed_vertex_l32x96 import flowed_gauge_time
from metrics import error, measured
from reuse import c3_from_h, expand_j, pack_compact, sink_h, vertices
from spin2_contractions import SPECS, Contractor, c2_reference


def bases_and_gauge(cp, cfg, row, times, manifest):
    bases = []
    for t in times:
        done = json.loads(cfg.basis_done_path(t).read_text())
        path = cfg.basis_path(t, CURRENT)
        assert (done["schema"] == manifest["basis_schema"] and done["manifest_sha256"] == manifest_hash()
                and done["flow_time"] == row["flow_time_a2"] and done["epsilon"] == row["epsilon"]
                and done["n_steps"] == row["nstep"])
        assert sha256(path) == done["slice_sha256"][str(CURRENT)]
        basis = cp.asarray(np.load(path, mmap_mode="r"))
        assert basis.dtype == cp.complex64 and basis.shape == (NV, 32, 32, 32, 3)
        assert bool(cp.isfinite(basis).all())
        bases.append(basis)
    return bases, cp.asarray(flowed_gauge_time(cfg, CURRENT))


def stage_inputs(cp, cfg, groups, times, row):
    phase = cp.stack([phase_3pt([p, 0, 0], xp=cp)[:, 0, 0] for p in MOMENTA])
    crops, baryons, references = {}, {}, {}
    p_needed = defaultdict(set)
    for sink, entries in groups.items():
        for sep, dt, source, _ in entries:
            p_needed[source].add(sink)
            references[sep, dt] = read_case(row, CURRENT, sep, dt)
    involved = sorted(set(groups) | set(p_needed))
    for t in involved:
        eigen = cp.asarray(np.load(cfg.eigen_path(t), mmap_mode="r")[:NE])
        baryons[t] = cp.asnumpy(vvv_z_batch(cp, phase, eigen))
        raw = np.load(cfg.peram_path(t), mmap_mode="r")
        # Restrict NE/NV on each slice before gathering times.
        crops[t] = (np.ascontiguousarray(raw[:, :, :, :NV, :NE][times]),
                    {sink: np.ascontiguousarray(raw[sink, :, :, :NE, :NE]) for sink in p_needed[t]})
        print("STAGED_TIME", t, flush=True)
    return crops, baryons, references


def validate_case(c2, wick, saved, tolerance):
    c3 = np.stack((wick[:4].sum(axis=0), wick[4:].sum(axis=0)))
    expected_c3, expected_wick, expected_c2, expected_projected, receipt = saved
    output = dict(C2=error(expected_c2, c2, "C2", tolerance),
                  C3=error(expected_c3, c3, "C3", tolerance),
                  projected=error(expected_projected, project_spin(c3), "channels", tolerance),
                  source_npz_sha256=receipt["npz_sha256"])
    output["Wick"] = {s[0]: error(expected_wick[i], wick[i], s[0], tolerance) for i, s in enumerate(SPECS)}
    return output


def grouped_cases():
    groups = defaultdict(list)
    for sep in TSEPS:
        for dt in range(sep+1):
            source, sink, _, boundary = case_times(CURRENT, sep, dt)
            groups[sink].append((sep, dt, source, boundary))
    assert len(groups) == 13 and sum(map(len, groups.values())) == 63
    return groups


def run_mode(cp, mode, groups, j, inputs, tolerance, result_path, record):
    crops, vvv, references = inputs
    g, _, q = spin_objects(cp)
    con = GemmContractor(cp)
    reuse_h = mode != "cuda_per_case"
    compact = mode == "compact_j_and_sink_reuse"
    coefficients = np.array([s[2] for s in SPECS]).reshape(6, 1, 1, 1, 1, 1, 1)
    peak, work, total_h = 0, 0., 0.
    records = {}
    for sink, entries in groups.items():
        cp.get_default_memory_pool().free_all_blocks()

        def group():
            a = seq_peram(cp.asarray(crops[sink][0]), cp)
            vs = list(cp.asarray(vvv[sink])[:, None])
            h, stats = measured(cp, lambda: sink_h(cp, a, j, compact), False) if reuse_h else (None, {"seconds": 0.})
            outputs = []
            for sep, dt, source, boundary in entries:
                b = cp.asarray(crops[source][0])
                p = cp.asarray(crops[source][1][sink])
                vr = list(cp.asarray(vvv[source]).conj()[:, None])
                c2, t2 = measured(cp, lambda: boundary * cp.asnumpy(c2_reusing_spin(p, vs, vr, g, q, con)), False)

                def three_point():
                    if reuse_h:
                        value = c3_from_h(h, b, p, vs, vr, g, q, con, NZ)
                    else:
                        value = c3_reusing_insertion(Insertion(cp, a, j), b, p, vs, vr, g, q, con)
                    return boundary * coefficients * cp.asnumpy(value)

                wick, t3 = measured(cp, three_point, False)
                outputs.append((sep, dt, c2, wick, t2, t3))
                del b, p, vr
                if reuse_h:
                    cp.get_default_memory_pool().free_all_blocks()
            return outputs, stats

        (outputs, h_stats), stats = measured(cp, group)
        work += stats["seconds"]
        total_h += h_stats["seconds"]
        peak = max(peak, stats["peak_device_bytes_sampled"])
        for sep, dt, c2, wick, t2, t3 in outputs:
            accurate = validate_case(c2, wick, references[sep, dt], tolerance)
            records[f"T{sep}_dt{dt}"] = dict(sink=sink, C2=t2["seconds"], C3=t3["seconds"], checks=accurate)
        record["modes"][mode] = dict(cases=records, elapsed_seconds=work, explicit_h_seconds=total_h,
                                     peak_device_bytes_sampled=peak)
        atomic_json(result_path, record)
        print("SINK_PASS", mode, sink, len(records), round(work, 3), flush=True)
    assert len(records) == 63
    record["modes"][mode]["h_construction_count"] = len(groups) if reuse_h else len(records)
    record["modes"][mode]["C2_seconds"] = sum(x["C2"] for x in records.values())
    record["modes"][mode]["C3_seconds"] = total_h + sum(x["C3"] for x in records.values())


def main():
    import cupy as cp

    assert os.environ["SLURM_JOB_PARTITION"] == "na100-ins"
    cp.cuda.Device(0).use()
    pool = cp.get_default_memory_pool()
    pool.set_limit(size=70*1024**3)
    assert cp.cuda.runtime.memGetInfo()[1] >= 75*1024**3
    manifest = load_manifest()
    row = manifest["tasks"][TASK]
    check_inputs(row)
    tolerance = manifest["algebra_relative_l2_gate"]
    cfg = config_for(row)
    groups = grouped_cases()
    times = support_times(CURRENT, row["window"])
    previous_path = ROOT / "runs" / "4145706" / "correlators.json"
    previous = json.loads(previous_path.read_text())
    assert previous["production_manifest_sha256"] == manifest_hash()
    baseline = previous["modes"]["cuda_per_case"]
    assert len(baseline["cases"]) == 63 and previous["host"] == os.uname().nodename
    job = os.environ["SLURM_JOB_ID"]
    path = ROOT / "runs" / job / "correlators.json"
    record = dict(job=job, host=os.uname().nodename, status="RUNNING", conf=row["conf"],
                  rf_fm=row["radius_fm"], tau_a2=row["flow_time_a2"], current=CURRENT,
                  times=times, tolerance=tolerance, momenta=MOMENTA, modes={"cuda_per_case": baseline},
                  previous_baseline_job="4145706", ne=NE, nv=NV, nz=NZ,
                  production_manifest_sha256=manifest_hash())
    atomic_json(path, record)
    inputs, record["stage_inputs"] = measured(cp, lambda: stage_inputs(cp, cfg, groups, times, row))
    pool.free_all_blocks()
    print("COMMON_INPUTS_READY", record["stage_inputs"], flush=True)
    record["production_vertex_build"] = previous["production_vertex_build"]
    record["compact_vs_production_j_from_previous_job"] = previous["compact_vertex_build"]["max_pair_relative_l2"]
    # Build compact J first. The full layout benchmark expands these same values
    # on-device, isolating the effect of storage layout on the grouped scan.
    bases_gauge, record["compact_basis_loading"] = measured(cp, lambda: bases_and_gauge(cp, cfg, row, times, manifest))
    second = cp.asarray(create_omega(NV))
    first = cp.asarray(first_order_weights(NV))
    product = first[:, None] * first[None, :]
    assert bool(cp.all(second == second.T)) and bool(cp.all(product == product.T))
    compact, record["compact_vertex_build"] = measured(cp, lambda: vertices(cp, *bases_gauge, second, product, NZ))
    record["compact_vertex_build"]["retained_bytes"] = compact.nbytes
    del bases_gauge, first, second, product
    pool.free_all_blocks()
    print("COMPACT_J_READY", record["compact_vertex_build"], flush=True)
    atomic_json(path, record)
    crops, vvv, refs = inputs
    source, sink, _, boundary = case_times(CURRENT, 7, 3)
    a = seq_peram(cp.asarray(crops[sink][0]), cp)
    b = cp.asarray(crops[source][0])
    p = cp.asarray(crops[source][1][sink])
    vs, vr = list(cp.asarray(vvv[sink])[:, None]), list(cp.asarray(vvv[source]).conj()[:, None])
    g, _, q = spin_objects(cp)
    full_spin = boundary * np.concatenate([cp.asnumpy(c2_reference(p, v, w, g, q, Contractor("dp")))
                                             for v, w in zip(vs, vr)], axis=1)
    record["full_spin_c2"] = error(refs[7, 3][2], full_spin, "full C2", tolerance)
    j, record["expand_for_full_layout"] = measured(cp, lambda: expand_j(cp, compact))
    right = cp.empty((len(times)*NV, 2*NZ*NV), cp.complex128)
    pack_compact(cp, compact, 0, right)
    original = cp.ascontiguousarray(j[:, 0].transpose(0, 3, 1, 2, 4), dtype=cp.complex128).reshape(right.shape)
    record["compact_pack_relative_l2"] = float(cp.linalg.norm((right-original).ravel())
                                                 / cp.linalg.norm(original.ravel()))
    assert record["compact_pack_relative_l2"] == 0.
    del right, original
    # Stage the compact J in host RAM so it doesn't affect full-J peak memory.
    host_compact = cp.asnumpy(compact)
    del compact
    pool.free_all_blocks()

    def warm(value, packed):
        h = sink_h(cp, a, value, packed)
        c3_from_h(h, b, p, vs, vr, g, q, GemmContractor(cp), NZ)
        cp.cuda.get_current_stream().synchronize()

    warm(j, False)
    print("LAYOUT_WARM full", flush=True)
    run_mode(cp, "sink_reuse", groups, j, inputs, tolerance, path, record)
    del j
    pool.free_all_blocks()
    compact = cp.asarray(host_compact)
    del host_compact
    warm(compact, True)
    del a, b, p, vs, vr, g, q
    print("LAYOUT_WARM compact", flush=True)
    run_mode(cp, "compact_j_and_sink_reuse", groups, compact, inputs, tolerance, path, record)
    ref = record["modes"]["cuda_per_case"]["elapsed_seconds"]
    for mode in record["modes"].values():
        mode["wall_speedup"] = ref / mode["elapsed_seconds"]
    record["status"] = "PASS"
    atomic_json(path, record)
    atomic_json(ROOT / "done" / f"correlators_{job}.json", record)
    print("CORRELATORS_PASS", job, flush=True)


if __name__ == "__main__":
    main()
