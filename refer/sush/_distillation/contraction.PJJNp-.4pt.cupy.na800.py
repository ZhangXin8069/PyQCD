"""Euclidean n pi- -> p correlator with a stochastic light-neutrino kernel.

Use bare J_L,mu = ubar gamma_mu (1 - gamma_5) d / 2, zero hadron momenta,
and the periodic massless scalar kernel with its spatial zero mode removed.
Keep both Lorentz indices and both baryon spin indices at each unequal,
interior current-time pair. The output is in lattice units, before external
electron factors, current renormalization and current-time integration.
"""

import argparse
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np

sys.dont_write_bytecode = True
source_root = Path(os.environ.get("LQCDDB_SOURCE_ROOT", "/public/home/sush/distillation/lqcddb_update"))
sys.path.insert(0, str(source_root / "src"))

from lqcddb.base.backend import get_backend, set_backend
from lqcddb.base.base_functions import cached_contract
from lqcddb.base.mpi_init import getMPIComm, getMPIRank, getMPISize, get_mpi_data, mpinit
from lqcddb.constant.gamma_matrix import gamma
from lqcddb.contraction.baroperator import conjugate_operator
from lqcddb.contraction.dynamic import GammaRegistry, PeramRegistry, VRegistry, dynamic_contraction
from lqcddb.eigvectors.vertex import vertex_creator


NOISE_BLOCK = 8
VINDEX = ["", "R", "R", "", ""]
GINDEX = ["", "G", "H", "", "", ""]


def neutrino_sqrt_kernel(shape, backend):
    """Square root of Eq. (12) in FFT order (t,z,y,x), with k=0 and q_space=0 removed."""
    eigvalues = []
    for axis, extent in enumerate(shape):
        frequencies = backend.fft.rfftfreq(extent) if axis == len(shape) - 1 else backend.fft.fftfreq(extent)
        values = (2 * backend.sin(backend.pi * frequencies)) ** 2
        axis_shape = [1] * len(shape)
        axis_shape[axis] = values.size
        eigvalues.append(values.reshape(axis_shape))
    laplacian = sum(eigvalues)
    laplacian[:, 0, 0, 0] = backend.inf
    return 1 / backend.sqrt(laplacian)


def filter_neutrino_noise(noise, sqrt_kernel, backend):
    """Apply the square root of the propagator to real, unit-variance site noise."""
    axes = (-4, -3, -2, -1)
    modes = backend.fft.rfftn(noise, axes=axes)
    modes *= sqrt_kernel
    return backend.fft.irfftn(modes, s=noise.shape[-4:], axes=axes)


def stochastic_neutrino_fields(shape, sqrt_kernel, seed, conf_id, samples, backend):
    # Sample r is independent of rank, batch size and the requested final Nr.
    noise = np.empty((len(samples), *shape), dtype=np.int8)
    for index, sample in enumerate(samples):
        rng = np.random.default_rng(np.random.SeedSequence([seed, conf_id, sample]))
        noise[index] = 2 * rng.integers(0, 2, size=shape, dtype=np.int8) - 1
    return filter_neutrino_noise(backend.asarray(noise, dtype=backend.float64), sqrt_kernel, backend)


def create_neutrino_vdv(eigvecs, fields, omega):
    """Return (r, antiquark mode, quark mode) for J_L weighted by the real field phi_r."""
    backend = get_backend()
    nev, nz, ny, nx, nc = eigvecs.shape
    vectors = eigvecs.reshape(nev, nz * ny * nx, nc)
    vectors_conj = vectors.reshape(nev, -1).conj()
    vertices = backend.empty((len(fields), nev, nev), dtype=eigvecs.dtype)
    for noise_index, field in enumerate(fields):
        # Reuse the conjugated eigenvectors and keep only one weighted copy on the GPU.
        weighted = (vectors * field.reshape(1, -1, 1)).reshape(nev, -1)
        vertices[noise_index] = (vectors_conj @ weighted.T) * omega
    return vertices


def weak_operators():
    neutron_pion = ["|", "d", "u", "gamma_7", "d", "|", "|", "u^d", "gamma_5", "d", "|"]
    source = conjugate_operator(neutron_pion)
    sink = ["|", "u", "u", "gamma_7", "d", "|"]
    currents = ["|", "u^d", "gamma_mu", "d", "|", "|", "u^d", "gamma_nu", "d", "|"]
    return [[sink, source, currents]]


def read_peram_times(path, times, nev_max, nev_src):
    # The file name labels the antiquark time. Axis 0 is the quark time.
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    return np.stack([data[t, ..., :nev_max, :nev_src] for t in times])


def parse_args(nt, tsep):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conf_id", type=int)
    parser.add_argument("--quick-test", action="store_true", default=os.environ.get("PJJNP_QUICK_TEST") == "1")
    parser.add_argument("--source-times", type=int, nargs="+")
    parser.add_argument("--current-offsets", type=int, nargs="+")
    parser.add_argument("--noise-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=702291)
    parser.add_argument("--output", type=Path, help="Output NPZ path")
    args = parser.parse_args()
    if args.noise_count < NOISE_BLOCK or args.noise_count % NOISE_BLOCK:
        parser.error(f"--noise-count must be a positive multiple of {NOISE_BLOCK}")
    if args.conf_id < 0 or args.seed < 0:
        parser.error("conf_id and --seed must be nonnegative")
    args.source_times = args.source_times or ([0] if args.quick_test else list(range(nt)))
    args.current_offsets = args.current_offsets or ([6, 11] if args.quick_test else list(range(1, tsep)))
    if len(set(args.source_times)) != len(args.source_times) or any(t < 0 or t >= nt for t in args.source_times):
        parser.error(f"--source-times must be distinct and lie in [0, {nt})")
    if len(set(args.current_offsets)) != len(args.current_offsets) or len(args.current_offsets) < 2:
        parser.error("--current-offsets requires at least two distinct interior times")
    if any(dt <= 0 or dt >= tsep for dt in args.current_offsets):
        parser.error(f"--current-offsets must lie strictly between 0 and {tsep}")
    return args


def main():
    program_start = time.perf_counter()
    nx, ny, nz, nt = lattice_size = [32, 32, 32, 64]
    nev_src, nev_max = 100, 400
    tsep = 21
    args = parse_args(nt, tsep)
    conf_id = args.conf_id
    offsets = args.current_offsets
    source_times = args.source_times
    noise_count = args.noise_count
    block_count = noise_count // NOISE_BLOCK
    size = getMPISize()
    if nt % size:
        raise ValueError(f"Nt={nt} must be divisible by MPI size={size}")

    set_backend("cupy")
    backend = get_backend()
    mpinit(grid_size=[1, 1, 1, size], latt_size=lattice_size, backend=backend.__name__)
    comm = getMPIComm()
    rank = getMPIRank()
    sync = backend.cuda.get_current_stream().synchronize

    ensemble_tag = "beta6.308_mu-0.2510_ms-0.2170_u00.859727_u0s0.954467_L32x64"
    blending_exact, blending_noise = 100, 200
    blending_groups = [100, 200, 400, 700, 1100]
    blending_used = [20] * len(blending_groups)
    blending_extract = [10] * len(blending_groups)
    blending_tag = (
        f"e{blending_exact}_s{blending_groups}_{blending_used}_{blending_extract}_BI_n{blending_noise}_V1_hpy"
    )
    data_root = Path(os.environ.get("PJJNP_DATA_ROOT", "/nexdata/project/lqcd/sush"))
    eigen_dir = data_root / "eigensystem" / ensemble_tag / str(conf_id)
    peram_dir = data_root / "perambulators" / ensemble_tag / "light" / str(conf_id)
    print(f"rank={rank} device={backend.cuda.Device().id} conf={conf_id} Nt={nt} "
          f"tsrc={source_times} offsets={offsets} Nr={noise_count} seed={args.seed}", flush=True)

    # Construct only the time slices used in this invocation. Time t belongs to rank t % size.
    vertex_start = time.perf_counter()
    external_times = set(source_times) | {(t + tsep) % nt for t in source_times}
    all_current_times = {(t + dt) % nt for t in source_times for dt in offsets}
    local_current_times = sorted(t for t in all_current_times if t % size == rank)
    spatial_shape = (nz, ny, nx)
    lattice_shape = (nt, *spatial_shape)
    noise_start = time.perf_counter()
    current_fields = backend.empty((len(local_current_times), noise_count, *spatial_shape), dtype=backend.float64)
    if local_current_times:
        sqrt_kernel = neutrino_sqrt_kernel(lattice_shape, backend)
        for start in range(0, noise_count, NOISE_BLOCK):
            stop = start + NOISE_BLOCK
            fields = stochastic_neutrino_fields(lattice_shape, sqrt_kernel, args.seed, conf_id, range(start, stop), backend)
            current_fields[:, start:stop] = fields[:, local_current_times].swapaxes(0, 1)
        del sqrt_kernel, fields
    sync()
    noise_time = time.perf_counter() - noise_start

    fun_eigen = vertex_creator(Nx=nx)
    phase_vdv = fun_eigen.phase_exp_VdV()
    phase_vvv = fun_eigen.phase_exp_VVV()
    step_start = time.perf_counter()
    omega = fun_eigen.create_omega_accelerate(
        exact=blending_exact, N_eigen=blending_groups, N_sum=blending_used,
        N_extract=blending_extract, noise=blending_noise,
    )[:nev_max, :nev_max]
    sync()
    omega_time = time.perf_counter() - step_start
    fields_by_time = dict(zip(local_current_times, current_fields))
    vvv, pion_vdv, current_vdv = {}, {}, {}
    eigen_load_time = external_vertex_time = current_vertex_time = 0.0
    needed_times = sorted(t for t in external_times | all_current_times if t % size == rank)
    for t in needed_times:
        step_start = time.perf_counter()
        eigvecs = backend.load(str(eigen_dir / f"{conf_id}_t{t:03d}_{blending_tag}.npy"))
        sync()
        eigen_load_time += time.perf_counter() - step_start

        if t in external_times:
            step_start = time.perf_counter()
            vvv[t] = fun_eigen.Mom_VVV_sink_t(phase_exp=phase_vvv, eigvecs=eigvecs[:nev_src])[0]
            if t in source_times:
                # The source pion uses exact modes, whose blending weights are one.
                pion_vdv[t] = fun_eigen.Mom_VdV_sink_t(phase_exp=phase_vdv, eigvecs=eigvecs[:nev_src])[0]
            sync()
            external_vertex_time += time.perf_counter() - step_start

        if t in fields_by_time:
            step_start = time.perf_counter()
            current_vdv[t] = create_neutrino_vdv(eigvecs[:nev_max], fields_by_time[t], omega)
            sync()
            current_vertex_time += time.perf_counter() - step_start
        del eigvecs
    del current_fields, fields_by_time, omega
    backend.get_default_memory_pool().free_all_blocks()
    comm.Barrier()
    vertex_time = time.perf_counter() - vertex_start
    vertex_times = comm.gather((noise_time, eigen_load_time, external_vertex_time, current_vertex_time, omega_time), root=0)
    if rank == 0:
        noise_s, eigen_s, external_s, current_s, omega_s = np.max(vertex_times, axis=0)
        print(f"TIME vertices noise_fft={noise_s:.3f}s eigen_load={eigen_s:.3f}s external={external_s:.3f}s "
              f"neutrino_VDV={current_s:.3f}s omega={omega_s:.3f}s total={vertex_time:.3f}s", flush=True)

    gr = GammaRegistry()
    gamma5 = backend.asarray(gamma(5))
    gamma_current = backend.stack([gamma(mu) @ (gamma(0) - gamma5) / 2 for mu in (1, 2, 3, 4)])
    p_plus = backend.asarray((gamma(0) + gamma(4)) / 2)
    gr.register("gamma_7", backend.asarray(gamma(7)))
    gr.register("gamma_5", gamma5)
    gr.register("gamma_mu", gamma_current)
    gr.register("gamma_nu", gamma_current)
    gr.register("Projector", {"sink": [p_plus.conj()], "source": [p_plus], "contraction": []})
    operator_groups = weak_operators()
    n_times = len(offsets)
    valid_pairs = ~np.eye(n_times, dtype=bool)
    source_shape = (n_times, n_times, block_count, 4, 4, 4, 4)
    if rank == 0:
        blocks = np.full((len(source_times), *source_shape), np.nan + 1j * np.nan, dtype=np.complex128)
        block_times = np.full((len(source_times), n_times, n_times, block_count), np.nan)

    sink_reader = 1 if size > 1 else 0
    peram_read_total = peram_distribute_total = vertex_distribute_total = contraction_total = gather_total = 0.0
    for source_index, tsrc in enumerate(source_times):
        source_start = time.perf_counter()
        tsink = (tsrc + tsep) % nt
        current_times = [(tsrc + dt) % nt for dt in offsets]
        local_rows = [index for index, t in enumerate(current_times) if t % size == rank]

        step_start = time.perf_counter()
        source_path = peram_dir / f"t{tsrc:03d}_{blending_tag}.npy"
        sink_path = peram_dir / f"t{tsink:03d}_{blending_tag}.npy"
        source_file_data = read_peram_times(source_path, [tsrc, tsink, *current_times], nev_max, nev_src) if rank == 0 else None
        sink_file_data = read_peram_times(sink_path, current_times, nev_max, nev_src) if rank == sink_reader else None
        comm.Barrier()
        peram_read = time.perf_counter() - step_start

        step_start = time.perf_counter()
        from_src = backend.asarray(get_mpi_data(source_file_data, mdtype="Bcast", root=0))
        from_sink = backend.asarray(get_mpi_data(sink_file_data, mdtype="Bcast", root=sink_reader))
        to_src = cached_contract("ab,...bcef,cd->...dafe", gamma5, from_src[2:].conj(), gamma5)
        to_sink = cached_contract("ab,...bcef,cd->...dafe", gamma5, from_sink.conj(), gamma5)
        del source_file_data, sink_file_data, from_sink
        sync()
        peram_distribute = time.perf_counter() - step_start

        step_start = time.perf_counter()
        pr, vr = PeramRegistry(), VRegistry()
        # The single light flavor is the isospin-symmetric, no-QED propagator.
        pr.register("light", ("tsrc", "tsrc"), from_src[0, ..., :nev_src, :nev_src])
        pr.register("light", ("tsink", "tsrc"), from_src[1, ..., :nev_src, :nev_src])
        src_owner, sink_owner = tsrc % size, tsink % size
        pion_source = get_mpi_data(pion_vdv.get(tsrc), mdtype="Bcast", root=src_owner)
        baryon_source = get_mpi_data(vvv.get(tsrc), mdtype="Bcast", root=src_owner)
        baryon_sink = get_mpi_data(vvv.get(tsink), mdtype="Bcast", root=sink_owner)
        vr.register("VDV_0", "tsrc", backend.asarray(pion_source).T.conj())
        vr.register("VVV_0", "tsrc", backend.asarray(baryon_source).conj())
        vr.register("VVV_0", "tsink", backend.asarray(baryon_sink))
        current_cache = [
            current_vdv[t] if size == 1 else
            backend.asarray(get_mpi_data(current_vdv.get(t), mdtype="Bcast", root=t % size))
            for t in current_times
        ]
        sync()
        vertex_distribute = time.perf_counter() - step_start

        step_start = time.perf_counter()
        local_blocks = backend.empty((len(local_rows), *source_shape[1:]), dtype=backend.complex128)
        local_blocks.fill(np.nan + 1j * np.nan)
        local_times = np.full((len(local_rows), n_times, block_count), np.nan)
        contraction = None
        for row, ix in enumerate(local_rows):
            pr.register("light", ("tcur0", "tsrc"), from_src[2 + ix])
            pr.register("light", ("tsrc", "tcur0"), to_src[ix])
            pr.register("light", ("tsink", "tcur0"), to_sink[ix])
            for iy in range(n_times):
                if not valid_pairs[ix, iy]:
                    continue
                pr.register("light", ("tcur1", "tsrc"), from_src[2 + iy])
                pr.register("light", ("tsrc", "tcur1"), to_src[iy])
                pr.register("light", ("tsink", "tcur1"), to_sink[iy])
                for block in range(block_count):
                    batch_start = time.perf_counter()
                    samples = slice(block * NOISE_BLOCK, (block + 1) * NOISE_BLOCK)
                    # Both vertices use sample r. The real phi_r already equals its conjugate.
                    vr.register("VDV_0", "tcur0", current_cache[ix][samples])
                    vr.register("VDV_0", "tcur1", current_cache[iy][samples])
                    if contraction is None:
                        contraction = dynamic_contraction(
                            operator_groups, peram_registry=pr, v_registry=vr, gamma_registry=gr,
                            Cpt="4pt", Vindex=VINDEX, Gindex=GINDEX, Projection=True,
                            use_equivalence=False, ignore_dis=False, optimize=["greedy", "dp", "auto"],
                            verbose=False,
                        )
                        if len(contraction) != 36:
                            raise RuntimeError(f"Expected 36 Wick diagrams, got {len(contraction)}")
                    value = contraction.calculate_all()
                    if value.shape != (4, 4, 4, 4, NOISE_BLOCK):
                        raise RuntimeError(f"Unexpected contraction shape {value.shape}")
                    local_blocks[row, iy, block] = value.mean(axis=-1)
                    sync()
                    batch_time = time.perf_counter() - batch_start
                    local_times[row, iy, block] = batch_time
                    if args.quick_test:
                        print(f"TIME block rank={rank} source={tsrc:03d} offsets={offsets[ix]},{offsets[iy]} "
                              f"Nr={(block + 1) * NOISE_BLOCK} contraction={batch_time:.3f}s", flush=True)
        sync()
        contraction_time = time.perf_counter() - step_start

        step_start = time.perf_counter()
        gathered = comm.gather((local_rows, backend.asnumpy(local_blocks), local_times), root=0)
        if rank == 0:
            rows = sorted(row for rank_rows, _, _ in gathered for row in rank_rows)
            if rows != list(range(n_times)):
                raise RuntimeError("Gathered rows must cover every relative current time once")
            # Translation across the antiperiodic temporal boundary flips the baryon fields.
            boundary_sign = -1 if tsrc + tsep >= nt else 1
            for rank_rows, rank_blocks, rank_times in gathered:
                blocks[source_index, rank_rows] = boundary_sign * rank_blocks
                block_times[source_index, rank_rows] = rank_times
        comm.Barrier()
        gather_time = time.perf_counter() - step_start
        peram_read_total += peram_read
        peram_distribute_total += peram_distribute
        vertex_distribute_total += vertex_distribute
        contraction_total += contraction_time
        gather_total += gather_time
        stages = comm.gather((peram_read, peram_distribute, vertex_distribute, contraction_time, gather_time), root=0)
        if rank == 0:
            read_s, distribute_s, vertex_s, contract_s, gather_s = np.max(stages, axis=0)
            print(f"TIME source={tsrc:03d} peram_read={read_s:.3f}s peram_distribute={distribute_s:.3f}s "
                  f"vertex_distribute={vertex_s:.3f}s contraction={contract_s:.3f}s gather={gather_s:.3f}s "
                  f"total={time.perf_counter() - source_start:.3f}s", flush=True)
        del pr, vr, contraction, from_src, to_src, to_sink, current_cache, local_blocks
        backend.get_default_memory_pool().free_all_blocks()

    if rank == 0:
        save_start = time.perf_counter()
        if not np.isfinite(blocks[:, valid_pairs]).all():
            raise RuntimeError("An unequal-time correlator is missing or non-finite")
        counts = np.arange(1, block_count + 1, dtype=np.int64) * NOISE_BLOCK
        block_means = np.moveaxis(blocks, 3, 0)
        correlator = np.cumsum(block_means, axis=0) / (counts / NOISE_BLOCK).reshape(-1, 1, 1, 1, 1, 1, 1, 1)
        output_path = args.output
        if output_path is None:
            workspace = Path(__file__).resolve().parent
            test_tag = "_quicktest" if args.quick_test else ""
            output_path = workspace / "file" / "PJJNpi-neutrino" / (
                f"conf{conf_id}_tsep{tsep}_nr{noise_count}_seed{args.seed}{test_tag}.npz"
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output_path.parent, prefix=f".{output_path.stem}.", delete=False) as stream:
            temporary_path = Path(stream.name)
            try:
                np.savez(
                    stream, correlator=correlator, block_means=block_means, noise_counts=counts,
                    source_times=source_times, current_offsets=offsets, unequal_time_mask=valid_pairs,
                    contraction_seconds=np.moveaxis(block_times, 3, 0), conf_id=conf_id, seed=args.seed,
                    tsep=tsep, lattice_size=lattice_size, nev_src=nev_src, nev_max=nev_max,
                    neutrino_kernel="periodic_4d_massless_no_spatial_zero", hadron_momenta_zyx=np.zeros((3, 3), dtype=int),
                    axes=["noise_prefix", "source_time", "current0_offset", "current1_offset",
                          "sink_spin", "source_spin", "mu", "nu"],
                )
                stream.close()
                temporary_path.replace(output_path)
            finally:
                temporary_path.unlink(missing_ok=True)
        save_time = time.perf_counter() - save_start
        print(f"Saved: {output_path} shape={correlator.shape} dtype={correlator.dtype}", flush=True)
    else:
        save_time = 0.0

    totals = comm.gather((peram_read_total, peram_distribute_total, vertex_distribute_total,
                          contraction_total, gather_total, save_time, time.perf_counter() - program_start), root=0)
    if rank == 0:
        read_s, distribute_s, vertex_s, contract_s, gather_s, save_s, wall_s = np.max(totals, axis=0)
        print(f"TIME totals vertices={vertex_time:.3f}s peram_read={read_s:.3f}s peram_distribute={distribute_s:.3f}s "
              f"vertex_distribute={vertex_s:.3f}s contraction={contract_s:.3f}s gather={gather_s:.3f}s "
              f"save={save_s:.3f}s wall={wall_s:.3f}s", flush=True)


if __name__ == "__main__":
    main()
