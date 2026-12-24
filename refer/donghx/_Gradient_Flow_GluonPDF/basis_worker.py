"""Run the frozen basis producer with isolated output and optional GPU extraction."""
import argparse
import os
from time import perf_counter

import numpy as np

from setup_paths import TASK, run_dir, test_cfg
import generate_basis as production
from basis_benchmark import complex_gpu
from common import NT, atomic_json, check_inputs, load_manifest, selected_currents, source_times
from flow_safety import validate_initial_only
from generate_flowed_vertex_l32x96 import initialize_pyquda, read_flowed_gauge_index, save_flowed_gauge_once
from io_stage import counters, delta


def parity_order(cp):
    t, z, y, half_x = np.ogrid[:NT, :32, :32, :16]
    base = z*32*16 + y*16 + half_x
    parity = (t+z+y) % 2
    return cp.asarray(np.stack((parity*(32**3//2)+base, (1-parity)*(32**3//2)+base), axis=-1)
                      .reshape(NT, -1))


def instrument_evolve(state, mode):
    cp, li = state["cp"], state["latt_info"]
    original = production.evolve
    order = parity_order(cp) if mode == "optimized" else None
    inverse_orders = {}
    timings = dict(calls=0, flow_seconds=0., extract_seconds=0., input_seconds=0., d2h_bytes=0, basis_bytes=0,
                   min_free_device_bytes=cp.cuda.runtime.memGetInfo()[0])
    def evolve(st, field, sigma=None, targets=None):
        if mode == "baseline":
            tick = perf_counter()
            result = original(st, field)
            timings["flow_seconds"] += perf_counter()-tick
            timings["d2h_bytes"] += result.nbytes
        else:
            tick = perf_counter()
            n = len(field)//4
            src = st["Multi"](li, n)
            # The unflowed input lives on a single time plane. Upload that
            # plane and gather into the even/odd spatial layout on the GPU.
            plane = cp.asarray(field).reshape(n, 4, -1, 3).transpose(0, 2, 1, 3)
            if sigma not in inverse_orders:
                inverse_orders.clear()
                inverse_orders[sigma] = cp.argsort(order[sigma])
            eo_plane = plane[:, inverse_orders[sigma]].reshape(n, 2, 32, 32, 16, 4, 3)
            src.data[:, :, sigma] = eo_plane
            out = st["Multi"](li, n)
            dr = st["dirac"]
            validate_initial_only(dr.smear_param)
            cp.cuda.get_current_stream().synchronize()
            timings["input_seconds"] += perf_counter()-tick
            tick = perf_counter()
            st["perform"](out.data_ptrs, src.data_ptrs, dr.invert_param, dr.smear_param, dr.obs_param, n)
            cp.cuda.get_current_stream().synchronize()
            timings["flow_seconds"] += perf_counter()-tick
            tick = perf_counter()
            norm, slices = complex_gpu(cp, out.data, targets, order)
            timings["extract_seconds"] += perf_counter()-tick
            timings["d2h_bytes"] += norm.nbytes + sum(x.nbytes for x in slices)
            result = norm, slices
        timings["calls"] += 1
        timings["min_free_device_bytes"] = min(timings["min_free_device_bytes"],
                                                cp.cuda.runtime.memGetInfo()[0])
        return result

    production.evolve = evolve
    return timings


def optimized_generate(row, sigma, state, manifest, targets, audit):
    # Same provenance and output axes as the frozen generator.
    from flow_common_l32x96 import first_order_weights
    from common import atomic_npz, manifest_hash, sha256

    cfg = production.config_for(row)
    start = perf_counter()
    maps = []
    temps = []
    for tj in targets:
        path = cfg.basis_path(sigma, tj)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.{os.getpid()}.partial.npy")
        temps.append(temp)
        maps.append(np.lib.format.open_memmap(temp, mode="w+", dtype="complex64", shape=(400, 32, 32, 32, 3)))
    eig = np.load(cfg.eigen_path(sigma), mmap_mode="r")
    norm = np.empty((400, NT))
    for lo in range(0, 400, 32):
        count = min(32, 400-lo)
        norm_batch, slices = production.evolve(state, eig[lo:lo+count], sigma, targets)
        norm[lo:lo+count] = norm_batch
        for mmap, slab in zip(maps, slices):
            mmap[lo:lo+count] = slab
        del slices, norm_batch
        state["cp"].get_default_memory_pool().free_all_blocks()
    total = norm.sum(axis=1)
    distance = abs(np.arange(NT)-sigma)
    tail = norm[:, np.minimum(distance, NT-distance) > row["window"]].sum(axis=1)
    frac = tail / total
    first = first_order_weights(400)
    assert np.isfinite(norm).all() and (total > 0).all() and frac.max() <= manifest["per_column_squared_norm_gate"]
    for tj, mmap, temp in zip(targets, maps, temps):
        assert np.isfinite(mmap).all()
        mmap.flush()
        os.replace(temp, cfg.basis_path(sigma, tj))
    hashes = {str(tj): sha256(cfg.basis_path(sigma, tj)) for tj in targets}
    done = cfg.basis_done_path(sigma)
    atomic_npz(done.with_name("norm_diagnostics.npz"), norm_by_mode_time=norm, first_order_weights=first,
               original_time=sigma, window=row["window"])
    diagnostics = dict(max_per_mode_squared_norm_fraction=float(frac.max()),
                       discarded_squared_norm_fraction=float(tail.sum()/total.sum()),
                       weighted_one_body_squared_norm_fraction=float((first@tail)/(first@total)))
    audit["basis_bytes"] += sum(mmap.nbytes for mmap in maps)
    atomic_json(done, dict(schema=manifest["basis_schema"], conf=row["conf"], original_time=sigma,
                           flow_time=row["flow_time_a2"], epsilon=row["epsilon"], n_steps=row["nstep"],
                           fermion_flow_dimension=4, temporal_window=row["window"], stored_t_current=targets,
                           exact_temporal_support=False, nev=400, dtype="complex64", slice_sha256=hashes,
                           manifest_sha256=manifest_hash(), input_eigen_path=str(cfg.eigen_path(sigma)),
                           window_diagnostics=diagnostics, seconds=perf_counter()-start, job=os.environ["SLURM_JOB_ID"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("baseline", "optimized"))
    parser.add_argument("worker", type=int, choices=range(4))
    args = parser.parse_args()
    assert os.environ["SLURM_JOB_PARTITION"] == "na100-ins"
    start, io = perf_counter(), counters()
    manifest = load_manifest()
    row = manifest["tasks"][TASK]
    check_inputs(row)
    cfg = test_cfg(row, args.mode)
    production.config_for = lambda row: cfg
    state = initialize_pyquda(cfg)
    init = perf_counter()-start
    record = instrument_evolve(state, args.mode)
    path = run_dir() / f"basis_worker{args.worker}.json"
    completed = []
    smoke = os.environ.get("BENCH_SMOKE") == "1"
    owned_times = source_times(row)[args.worker::4]
    for sigma in owned_times[:1] if smoke else owned_times:
        tick = perf_counter()
        targets = selected_currents(row, sigma)
        if args.mode == "baseline":
            production.generate(row, sigma, state, manifest)
            record["basis_bytes"] += sum(cfg.basis_path(sigma, t).stat().st_size for t in targets)
        else:
            optimized_generate(row, sigma, state, manifest, targets, record)
        if smoke:
            from common import config_for, sha256
            from metrics import error
            reference = config_for(row)
            with np.load(reference.basis_done_path(sigma).with_name("norm_diagnostics.npz")) as expected:
                with np.load(cfg.basis_done_path(sigma).with_name("norm_diagnostics.npz")) as current:
                    error(expected["norm_by_mode_time"], current["norm_by_mode_time"], "stored norm", 2e-10)
            for tj in targets:
                actual = cfg.basis_path(sigma, tj)
                saved = reference.basis_path(sigma, tj)
                if sha256(actual) != sha256(saved):
                    error(np.load(saved, mmap_mode="r"), np.load(actual, mmap_mode="r"), "stored slice", 2e-10)
        completed.append(dict(sigma=sigma, seconds=perf_counter()-tick, retained_times=targets.copy()))
        atomic_json(path, dict(status="RUNNING", init_seconds=init, timings=record, completed=completed,
                               seconds=perf_counter()-start, io=delta(io, counters())))
        print("BASIS_TIME_PASS", args.worker, sigma, completed[-1]["seconds"], flush=True)
    if args.worker == 0:
        save_flowed_gauge_once(cfg, state)
        read_flowed_gauge_index(cfg)
    check_inputs(row)
    atomic_json(path, dict(status="PASS", init_seconds=init, timings=record, completed=completed,
                           seconds=perf_counter()-start, io=delta(io, counters())))


if __name__ == "__main__":
    main()
