"""Full-4D flow with single-plane source uploads and GPU norm/slice extraction."""
from time import perf_counter
import os

import numpy as np

import settings as s


def order_on(xp, nt, nx):
    t, z, y, x = np.ogrid[:nt, :nx, :nx, :nx//2]
    parity = (t+z+y) % 2
    site = z*nx*nx//2+y*nx//2+x
    return xp.asarray(np.stack((parity*(nx**3//2)+site, (1-parity)*(nx**3//2)+site), axis=-1)
                      .reshape(nt, nx**3))


def extract(cp, field, targets, order):
    n, _, nt, nz, ny, xh, spin, nc = field.shape
    norms = cp.sum(field.real**2 + field.imag**2, axis=(1, 3, 4, 5, 7))
    norms = cp.asnumpy(norms.transpose(0, 2, 1).reshape(n*spin, nt))
    slices = []
    for tj in targets:
        slab = cp.ascontiguousarray(field[:, :, tj]).reshape(n, -1, spin, nc)
        slab = slab[:, order[tj]].reshape(n, nz, ny, xh*2, spin, nc)
        slab = slab.transpose(0, 4, 1, 2, 3, 5).astype(cp.complex64)
        slices.append(cp.asnumpy(slab).reshape(n*spin, nz, ny, xh*2, nc))
    return norms, slices


def evolve(state, sigma, eigen, targets, order, inverse):
    from flow_safety import validate_initial_only
    cp, li = state["cp"], state["latt_info"]
    n = (len(eigen)+3)//4
    src = state["Multi"](li, n)
    out = state["Multi"](li, n)
    plane = cp.zeros((n*4, s.NX**3, 3), dtype=src.data.dtype)
    plane[:len(eigen)] = cp.asarray(eigen).reshape(len(eigen), -1, 3)
    plane = plane.reshape(n, 4, -1, 3).transpose(0, 2, 1, 3)
    src.data[:, :, sigma] = plane[:, inverse].reshape(src.data[:, :, sigma].shape)
    cp.cuda.get_current_stream().synchronize()
    dr = state["dirac"]
    validate_initial_only(dr.smear_param)
    state["perform"](out.data_ptrs, src.data_ptrs, dr.invert_param, dr.smear_param, dr.obs_param, n)
    cp.cuda.get_current_stream().synchronize()
    norms, slices = extract(cp, out.data, targets, order)
    return norms[:len(eigen)], [slab[:len(eigen)] for slab in slices]


def check_basis(common, cfg, row, sigma, targets, manifest, *, check_hash=True):
    import json
    path = cfg.basis_done_path(sigma)
    if not path.exists():
        return False
    meta = json.loads(path.read_bytes())
    digest = common.manifest_hash()
    assert (meta["schema"], meta["manifest_sha256"], meta["conf"], meta["original_time"],
            meta["flow_time"], meta["epsilon"], meta["n_steps"], meta["stored_t_current"]) == (
            manifest["basis_schema"], digest, row["conf"], sigma, row["flow_time_a2"],
            cfg.epsilon, row["nstep"], targets), path
    if s.LABEL == "C24P29":
        assert meta["quda_backend"]["library_sha256"] == manifest["quda_library_sha256"]
    if check_hash:
        for t in targets:
            assert common.sha256(cfg.basis_path(sigma, t)) == meta["slice_sha256"][str(t)]
    return True


def run(common, row, manifest, worker, smoke=False):
    import generate_basis as frozen

    cfg = common.config_for(row)
    if smoke:
        owned = [0]
    else:
        owned = common.source_times(row)[worker::4]
    gauge_ready = (cfg.gauge_flow_root / "index.json").is_file()
    missing = [sigma for sigma in owned if not check_basis(
        common, cfg, row, sigma, common.selected_currents(row, sigma), manifest, check_hash=False)]
    if not smoke and not missing and (worker != 0 or gauge_ready):
        return
    state = frozen.initialize_pyquda(cfg)
    cp = state["cp"]
    order = order_on(cp, common.NT, s.NX)
    assert state["size"] == 1 and state["t_start"] == 0 and state["t_stop"] == common.NT
    if smoke:
        from metrics import error
        sigma = 0
        targets = common.selected_currents(row, sigma)
        eigen = np.load(cfg.eigen_path(sigma), mmap_mode="r")
        norms, slices = evolve(state, sigma, eigen[:32], targets, order, cp.argsort(order[sigma]))
        with np.load(cfg.basis_done_path(sigma).with_name("norm_diagnostics.npz")) as saved:
            error(saved["norm_by_mode_time"][:32], norms, "basis norm", 2e-10)
        for t, slab in zip(targets, slices):
            saved = np.load(cfg.basis_path(sigma, t), mmap_mode="r")[:32]
            error(saved, slab, "basis slice", 2e-10)
        if s.NV % 4:
            norms, slices = evolve(state, sigma, eigen[s.NV-2:s.NV], targets, order, cp.argsort(order[sigma]))
            for t, slab in zip(targets, slices):
                saved = np.load(cfg.basis_path(sigma, t), mmap_mode="r")[s.NV-2:s.NV]
                error(saved, slab, "basis padded tail", 2e-10)
        print("BASIS_GPU_REGRESSION_PASS", s.LABEL, flush=True)
        return
    for sigma in missing:
        start = perf_counter()
        targets = common.selected_currents(row, sigma)
        paths = {t: cfg.basis_path(sigma, t) for t in targets}
        temps = {t: path.with_name(f".{path.name}.{os.getpid()}.partial") for t, path in paths.items()}
        done = cfg.basis_done_path(sigma)
        done.parent.mkdir(parents=True, exist_ok=True)
        maps = {t: np.lib.format.open_memmap(tmp, mode="w+", dtype="complex64",
                                            shape=(s.NV,s.NX,s.NX,s.NX,3)) for t,tmp in temps.items()}
        norms = np.empty((s.NV, common.NT))
        eig = np.load(cfg.eigen_path(sigma), mmap_mode="r")
        inverse = cp.argsort(order[sigma])
        for lo in range(0, s.NV, 32):
            hi = min(lo+32, s.NV)
            norms[lo:hi], slices = evolve(state, sigma, eig[lo:hi], targets, order, inverse)
            for t, slab in zip(targets, slices):
                if not np.isfinite(slab).all():
                    raise FloatingPointError((sigma,t,"nonfinite basis"))
                maps[t][lo:hi] = slab
            cp.get_default_memory_pool().free_all_blocks()
        first = frozen.first_order_weights(s.NV)
        total = norms.sum(axis=1)
        distance = abs(np.arange(common.NT)-sigma)
        tail = norms[:, np.minimum(distance,common.NT-distance)>row["window"]].sum(axis=1)
        assert np.isfinite(norms).all() and (total>0).all()
        fraction = (tail/total).max()
        assert fraction <= manifest["per_column_squared_norm_gate"], (sigma, fraction)
        for t, mmap in maps.items():
            mmap.flush()
            os.replace(temps[t], paths[t])
        common.atomic_npz(done.with_name("norm_diagnostics.npz"), norm_by_mode_time=norms,
                          first_order_weights=first, original_time=sigma, window=row["window"])
        info = dict(schema=manifest["basis_schema"], conf=row["conf"], original_time=sigma,
                    flow_time=row["flow_time_a2"], epsilon=cfg.epsilon, n_steps=row["nstep"],
                    fermion_flow_dimension=4, temporal_window=row["window"], stored_t_current=targets,
                    exact_temporal_support=False, nev=s.NV, dtype="complex64",
                    manifest_sha256=common.manifest_hash(), input_eigen_path=str(cfg.eigen_path(sigma)),
                    slice_sha256={str(t): common.sha256(path) for t,path in paths.items()},
                    window_diagnostics=dict(max_per_mode_squared_norm_fraction=float(fraction),
                                            discarded_squared_norm_fraction=float(tail.sum()/total.sum()),
                                            weighted_one_body_squared_norm_fraction=float((first@tail)/(first@total))),
                    seconds=perf_counter()-start, job=os.environ["SLURM_JOB_ID"])
        if "quda_backend" in state:
            info["quda_backend"] = state["quda_backend"]
        common.atomic_json(done, info)
        print("BASIS_PASS", s.LABEL, row["task"], sigma, info["seconds"], flush=True)
    if worker == 0 and not gauge_ready:
        if not missing:
            eig = np.load(cfg.eigen_path(0), mmap_mode="r")
            evolve(state, 0, eig[:4], [], order, cp.argsort(order[0]))
        frozen.save_flowed_gauge_once(cfg, state)
        frozen.read_flowed_gauge_index(cfg)
