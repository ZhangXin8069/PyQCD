"""Reuse compact vertices, sink H and source/sink VVV in production."""
from collections import defaultdict
import importlib
import json
import os
from time import perf_counter

import numpy as np

import settings as s
from basis import check_basis


def stage(common, row):
    from concurrent.futures import ThreadPoolExecutor
    cfg = common.config_for(row)
    local = s.scratch()
    local.mkdir(exist_ok=True)
    if (local / "inputs.json").exists():
        return
    atomic_npy = importlib.import_module(s.FLOW_MODULE).atomic_npy
    needed = defaultdict(set)
    for tj in common.CURRENTS:
        times = common.support_times(tj, row["window"])
        for sep, dt, src, sink, _ in s.cases(common, tj):
            if (common.output_dir(row, tj, sep, dt) / "receipt.json").exists():
                continue
            needed[src].update((*times, sink))
            needed[sink].update(times)
    started = perf_counter()

    def one(item):
        src, times = item
        times = sorted(times)
        p = np.load(cfg.peram_path(src), mmap_mode="r", allow_pickle=False)
        atomic_npy(local / f"p{src}.npy", p[:, :, :, :s.NV, :s.NE][times])
        e = np.load(cfg.eigen_path(src), mmap_mode="r", allow_pickle=False)
        atomic_npy(local / f"v{src}.npy", e[:s.NE])
        return str(src), times

    with ThreadPoolExecutor(max_workers=4) as workers:
        result = dict(workers.map(one, needed.items()))
    common.atomic_json(local / "inputs.json", result)
    print("STAGING_PASS", len(result), perf_counter()-started, flush=True)


def write(common, row, tj, sep, dt, c2, wick, c2checks, real_checks, started, manifest):
    from spin2_contractions import SPECS
    from common import atomic_npz, atomic_json

    cfg = common.config_for(row)
    source, sink, _, boundary = common.case_times(tj, sep, dt)
    target = common.output_dir(row, tj, sep, dt)
    receipt_path = target / "receipt.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    c3 = np.stack((wick[:4].sum(axis=0), wick[4:].sum(axis=0)))
    pols = ("nopol", "pol15", "pol25", "pol35")
    payload = dict(
        schema=common.SCHEMA, c3_flavor=c3, signed_wick=wick, c2_common=c2,
        c3_axes=["flavor","sign","pol","mom","dz","m","o"],
        wick_axes=["wick","sign","pol","mom","dz","m","o"],
        c2_axes=["pol","mom"], flavor_labels=["u","d"], pol_labels=pols,
        sign_labels=["minus_dz","plus_dz"], momenta_z=common.MOMENTA, delta_z=np.arange(s.NZ),
        wick_names=[spec[0] for spec in SPECS], wick_coefficients=[spec[2] for spec in SPECS],
        sigma_times=common.support_times(tj,row["window"]), window=row["window"],
        t_source=source, t_current=tj, t_sink=sink, tsep=sep, dt=dt,
        baryon_wrap_sign=boundary, is_contact=dt in (0,sep), weight_scheme=common.SCHEME,
        weight_applied_count=1, flow_time_a2=row["flow_time_a2"], epsilon=cfg.epsilon,
        nstep=row["nstep"], nev_current=s.NV, nev_src=s.NE,
        a_fm=getattr(common, "A_FM", .0897), exact_full_time_reference=False,
        fermion_normalization_scheme="ordinary_flowed_fields_no_Zchi",
        manifest_sha256=common.manifest_hash(), contraction_backend="cuda_reuse")
    if hasattr(common, "project_spin"):
        projected = common.project_spin(c3)
        specs = common.projection_specs()
        payload.update(profile=common.PROFILE, c3_projected=projected,
                       c3_projected_u_minus_d=projected[:,0]-projected[:,1],
                       projected_axes=["channel","flavor","sign","mom","dz"],
                       channel_labels=common.CHANNELS, gamma_matrices=specs.gamma,
                       gamma_labels=specs.gamma_labels, selected_pol_indices=specs.pol_indices,
                       channel_phases=np.asarray([1+0j,-1j,1j]),
                       matched_tau_L32x64=row["tau64"], tf_fm2=row["tf_fm2"],
                       flow_radius_fm=row["radius_fm"], momentum_direction="z; signed momenta",
                       transversity_status="pending_external_physics_confirmation")
    if s.LABEL == "C24P29":
        payload.update(ensemble=importlib.import_module(s.FLOW_MODULE).ENSEMBLE,
                       lattice_size_xyzt=[s.NX]*3+[common.NT],
                       quda_library_path=manifest["quda_library_path"],
                       quda_library_sha256=manifest["quda_library_sha256"])
    for key in ("c2_common","c3_flavor","signed_wick","c3_projected"):
        if key in payload and not np.isfinite(payload[key]).all():
            raise FloatingPointError((tj,sep,dt,key))
    path = target / "correlators.npz"
    atomic_npz(path, **payload)
    with np.load(path, allow_pickle=False) as saved:
        for key in ("c2_common","c3_flavor","signed_wick","c3_projected"):
            if key in payload:
                np.testing.assert_array_equal(saved[key], payload[key])
    receipt = {key: payload[key] for key in (
        "schema","weight_scheme","weight_applied_count","manifest_sha256","flow_time_a2",
        "t_current","t_source","t_sink","tsep","dt","window","baryon_wrap_sign","contraction_backend")}
    if "profile" in payload:
        receipt.update(profile=payload["profile"], real_H_and_Wick_regressions=real_checks)
    receipt.update(status="PASS", task=row["task"], conf=row["conf"], job=os.environ["SLURM_JOB_ID"],
                   seconds=perf_counter()-started, c2_regression=c2checks, npz_sha256=common.sha256(path),
                   physical_status="finite_flow_connected_B_correlator_no_Zchi_or_matching")
    atomic_json(receipt_path, receipt)
    common.read_case(row, tj, sep, dt)


def load_j(cp, common, cfg, row, tj, times, manifest, flow):
    from reuse import vertices
    from generate_basis import initialize_pyquda  # ensemble-specific basis module has the matching gauge backend
    backend = importlib.import_module(initialize_pyquda.__module__)
    bases = []
    for t in times:
        check_basis(common, cfg, row, t, common.selected_currents(row,t), manifest, check_hash=False)
        meta = json.loads(cfg.basis_done_path(t).read_bytes())
        path = cfg.basis_path(t, tj)
        assert common.sha256(path) == meta["slice_sha256"][str(tj)]
        v = cp.asarray(np.load(path, mmap_mode="r", allow_pickle=False))
        assert v.shape == (s.NV,s.NX,s.NX,s.NX,3) and v.dtype == cp.complex64 and bool(cp.isfinite(v).all())
        bases.append(v)
    gauge = cp.asarray(backend.flowed_gauge_time(cfg,tj))
    second = cp.asarray(flow.create_omega(s.NV))
    first = cp.asarray(flow.first_order_weights(s.NV))
    product = first[:,None]*first[None,:]
    assert bool(cp.all(second == second.T))
    j = vertices(cp,bases,gauge,second,product,s.NZ)
    return j,bases,gauge,second,product


def anchor_checks(cp, flow, h, b, p, a, g, q, vs, vr, inputs, tolerance, momenta):
    from spin2_contractions import Contractor, c3_reduced, SPECS
    from gpu_worker import metric

    bases,gauge,second,product = inputs
    h_ref = cp.zeros((2,s.NZ,s.NV,4,4,s.NE), cp.complex128)
    for i,v in enumerate(bases):
        j = (flow.generalized_vertex(v,bases[0],gauge,"z",s.NZ,xp=cp) *
             (second if i==0 else product)).astype(cp.complex64)
        h_ref += cp.einsum("SLnp,ambn->SLpamb",j,a[i],optimize=True)
    candidate = h[0].reshape(2,s.NZ,4,4,s.NE,s.NV).transpose(0,1,5,3,2,4)[None]
    h_ref = h_ref[None]
    checks = [dict(kind="explicit_sigma_a_sum", **metric(cp.asnumpy(h_ref), cp.asnumpy(candidate)))]
    for m,v,w in zip(momenta,vs,vr):
        con = Contractor("dp")
        ref = c3_reduced(h_ref,p,b[:1],g,q,v,w,con,return_terms=True)[2]
        val = c3_reduced(candidate,p,b[:1],g,q,v,w,con,return_terms=True)[2]
        for name,*_ in SPECS:
            checks.append(dict(kind=name, Pz=m, **metric(cp.asnumpy(ref[name]), cp.asnumpy(val[name]))))
        del ref,val
        cp.get_default_memory_pool().free_all_blocks()
    for check in checks:
        assert check["relative_L2"] <= tolerance, check
    return checks


def run(common,row,manifest,worker,smoke=False):
    import cupy as cp
    from cuda_contractions import GemmContractor, c2_reusing_spin, vvv_z_batch
    from spin2_contractions import SPECS, c2_reference
    from metrics import error
    from reuse import c3_from_h, sink_h

    cp.cuda.Device(0).use()
    pool = cp.get_default_memory_pool()
    pool.set_limit(size=70*1024**3)
    assert cp.cuda.runtime.memGetInfo()[1] >= 75*1024**3
    cfg = common.config_for(row)
    tj = common.CURRENTS[worker]
    all_cases = list(s.cases(common,tj))
    pending = []
    for sep,dt,src,sink,boundary in all_cases:
        if smoke and (sep,dt)!=(7,3):
            continue
        if not smoke and (common.output_dir(row,tj,sep,dt)/"receipt.json").exists():
            common.read_case(row,tj,sep,dt)
        else:
            pending.append((sep,dt,src,sink,boundary))
    if not pending:
        return

    flow = importlib.import_module(s.FLOW_MODULE)
    times = common.support_times(tj,row["window"])
    j,*anchor_inputs = load_j(cp,common,cfg,row,tj,times,manifest,flow)
    need_anchor = s.LABEL != "E32P29" and any(x[:2]==(7,3) for x in pending)
    if not need_anchor:
        anchor_inputs.clear()
    pool.free_all_blocks()
    phase = cp.stack([flow.phase_3pt([m,0,0],xp=cp)[:,0,0] for m in common.MOMENTA])
    g,_,q = flow.spin_objects(cp)
    con = GemmContractor(cp)
    tolerance = manifest["algebra_relative_l2_gate"]
    coefficients = np.array([entry[2] for entry in SPECS]).reshape(6,1,1,1,1,1,1)
    local = s.scratch()
    index = {int(t): {sigma:i for i,sigma in enumerate(indices)}
             for t,indices in json.loads((local/"inputs.json").read_bytes()).items()} if not smoke else {}
    host_cache = {}
    peram_cache = {}

    def vvv(t):
        if t not in host_cache:
            f = local/f"v{t}.npy" if t in index else cfg.eigen_path(t)
            v = cp.asarray(np.load(f,mmap_mode="r")[:s.NE])
            host_cache[t] = cp.asnumpy(vvv_z_batch(cp,phase,v))
        return cp.asarray(host_cache[t])

    def peram(t):
        if t not in peram_cache:
            peram_cache[t] = np.load(local/f"p{t}.npy" if t in index else cfg.peram_path(t),mmap_mode="r")
        return peram_cache[t]

    def crop(t):
        ids = [index[t][sigma] for sigma in times] if t in index else times
        return cp.asarray(peram(t)[:,:,:,:s.NV,:s.NE][ids])

    groups = defaultdict(list)
    for sep,dt,src,sink,boundary in pending:
        groups[sink].append((sep,dt,src,boundary))
    if need_anchor:
        anchor_sink = common.case_times(tj,7,3)[1]
        groups[anchor_sink].sort(key=lambda x: x[:2] != (7,3))
    else:
        anchor_sink = next(iter(groups))
    for sink in (anchor_sink,*(t for t in groups if t!=anchor_sink)):
        entries = groups[sink]
        a = flow.seq_peram(crop(sink),cp)
        h = sink_h(cp,a,j,True)
        vs = list(vvv(sink)[:,None])
        pool.free_all_blocks()
        for sep,dt,source,boundary in entries:
            started = perf_counter()
            b = crop(source)
            p = cp.asarray(peram(source)[index[source][sink] if source in index else sink,:,:,:s.NE,:s.NE])
            vr = list(vvv(source).conj()[:,None])
            c2 = boundary*cp.asnumpy(c2_reusing_spin(p,vs,vr,g,q,con))
            full = boundary*np.concatenate([cp.asnumpy(c2_reference(p,v,w,g,q,con)) for v,w in zip(vs,vr)],axis=1)
            checks = [dict(Pz=m,**error(full[:,i],c2[:,i],"C2 full-spin",tolerance))
                      for i,m in enumerate(common.MOMENTA)]
            c2checks = dict(momentum_checks=checks,max_relative_L2=max(x["relative_L2"] for x in checks))
            real_checks = []
            if need_anchor and (sep,dt)==(7,3):
                real_checks = anchor_checks(cp,flow,h,b,p,a,g,q,vs,vr,anchor_inputs,tolerance,common.MOMENTA)
                anchor_inputs.clear()
                pool.free_all_blocks()
            wick = boundary*coefficients*cp.asnumpy(c3_from_h(h,b,p,vs,vr,g,q,con,s.NZ))
            if smoke:
                saved, expected, old_c2, projection, _ = common.read_case(row,tj,sep,dt)
                c3 = np.stack((wick[:4].sum(axis=0),wick[4:].sum(axis=0)))
                comparisons = [error(old_c2,c2,"stored C2",tolerance),error(saved,c3,"stored C3",tolerance)]
                comparisons.extend(error(expected[i],wick[i],spec[0],tolerance) for i,spec in enumerate(SPECS))
                if hasattr(common,"project_spin"):
                    comparisons.append(error(projection,common.project_spin(c3),"stored projection",tolerance))
                print("CORRELATOR_GPU_REGRESSION_PASS",s.LABEL,max(x["relative_L2"] for x in comparisons),flush=True)
            else:
                write(common,row,tj,sep,dt,c2,wick,c2checks,real_checks,started,manifest)
            del b,p,vr
            pool.free_all_blocks()
        del a,h,vs
        pool.free_all_blocks()
        print("SINK_GROUP_PASS",s.LABEL,row["task"],tj,sink,len(entries),flush=True)
