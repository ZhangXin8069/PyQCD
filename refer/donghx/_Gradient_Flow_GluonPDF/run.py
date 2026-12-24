"""Bootstrap vacuum-subtracted T-only gluon ratios and fit adjacent plateaux."""
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
from io import BytesIO
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
OPE = WORK / 'gluon_flow_matched_rf_xyz_20261125'
OLD = WORK / 'gluon_two_ensemble_workflow_20261102'
ENGINE = WORK / 'quark_gf_adjacent_ref75_boot500_T0p8_1p1_20261122/code/engine.py'
ENSEMBLES = dict(L24x72=('C24P29', 24, 879), L32x64=('E32P29', 32, 1700),
                 L32x96=('F32P30', 32, 777))
MOMENTA = (3, 4, 5)
CHANNELS = ('unpolarized_T_even_Re', 'helicity_T_odd_Im')
DIRECTIONS = ('x', 'y', 'z')
POLS = ('pol15', 'pol25', 'pol35')
LOW, HIGH, ANCHOR = .65, .90, .60
CUTS = (2, 3, 4)
NBOOT, SEED = 500, 20261203
FIT_SETTINGS = dict(svdcut=1e-8, q_min=1e-6, chi2_dof_max=1000.,
                    min_finite_boot_fraction=.90)
ESTIMATOR = 'paired_bootstrap_disconnected_covariance_T_only_ratio_xyz_v1'


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def json_read(path):
    return json.loads(path.read_bytes())


def store_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def times_for(spacing):
    return np.array([t for t in range(5, 16) if LOW < t*spacing < HIGH])


def make_inventory(key):
    label, ls, expected = ENSEMBLES[key]
    settings = json_read(OPE/'request.json')['ensembles'][key]
    spacing = settings['a_fm']
    nt = settings['lattice_xyzt'][-1]
    c2_ens = json_read(OLD/'config.json')['ensemble_names']
    c2_ens['L24x72'] = 'beta6.20_mu-0.2770_ms-0.2400_L24x72'
    c2_root = Path('/public/group/lqcd/donghx/2pt_Result')/c2_ens[key]
    lock = sha((OPE/'source_lock.json').read_bytes())

    def choose(item):
        conf = item['conf_id']
        paths = []
        for axis, (direction, polarization) in enumerate(zip(DIRECTIONS, POLS)):
            folder = c2_root/f'momsmear2{direction}'/conf
            if not folder.is_dir():
                return None
            entries = {p.name for p in folder.iterdir()}
            for momentum in MOMENTA:
                px, py, pz = (momentum*int(i==axis) for i in range(3))
                stem = f'twopt_slice_pp_Px{px}Py{py}Pz{pz}_eginphase2_Cg5g4'
                for pol in ('nopol', polarization):
                    name = f'{stem}_{pol}_ss_conf{conf}.npy'
                    if name not in entries:
                        return None
                    paths.append(str(folder/name))
        out = OPE/'results'/key/f'conf{conf}'
        marker_path, meta_path = out/'complete.json', out/'metadata.json'
        marker_blob, meta_blob = marker_path.read_bytes(), meta_path.read_bytes()
        marker, meta = json.loads(marker_blob), json.loads(meta_blob)
        assert marker['status']=='PASS_COMPLETE' and marker['metadata_sha256']==sha(meta_blob)
        assert marker['source_lock_sha256']==meta['source_lock_sha256']==lock
        assert meta['schema']=='gluon_matched_rf_xyz_v1'
        assert meta['ensemble']==key and meta['conf_id']==conf
        assert meta['a_fm']==spacing and meta['lattice_xyzt']==settings['lattice_xyzt']
        assert meta['axes']==['field_projection','channel','z_orientation','component','z','t']
        assert meta['axis_labels']['z_orientation']==['plus_z_raw','minus_z_raw','even_sum','odd_difference']
        assert meta['axis_labels']['field_projection']==['legacy_untraced','traceless']
        assert meta['axis_labels']['channel']==['unpolarized','helicity']
        assert meta['axis_labels']['component'][1]=='Mtiti'
        assert [p['flow'] for p in meta['points']]==settings['points']
        return dict(conf=conf, c2=paths, ope=str(out), receipt_sha256=sha(marker_blob),
                    metadata_sha256=sha(meta_blob), artifacts_sha256=marker['artifacts_sha256'])

    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = [row for row in pool.map(choose, settings['items']) if row is not None]
    assert len(rows)==expected, (key,len(rows),expected)
    assert len({r['conf'] for r in rows})==len(rows)
    return dict(ensemble=label, lattice=key, a_fm=spacing, ls=ls, nt=nt, rows=rows,
                nconf=len(rows), points=settings['points'], z_a=list(range(ls//2)),
                tseps=times_for(spacing).tolist(), ope_lock_sha256=lock)


def read_c2(plan):
    times = np.asarray(plan['tseps'])
    nt = plan['nt']
    source = np.arange(nt)
    sink = (times[:, None]+source) % nt
    shape = (len(DIRECTIONS), len(MOMENTA), len(CHANNELS), len(times), nt)

    def load(row):
        files = row['c2']
        data, hashes = [], []
        for path in files:
            blob = Path(path).read_bytes()
            hashes.append(sha(blob))
            array = np.load(BytesIO(blob), allow_pickle=False).squeeze()
            assert array.shape==(nt,nt) and array.dtype.kind=='c' and np.isfinite(array).all(), path
            data.append(array[sink,source])
        return np.stack(data).reshape(shape), hashes

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(load,plan['rows']))
    for row,(_, hashes) in zip(plan['rows'],records):
        row['c2_sha256'] = hashes
    return np.stack([data for data,_ in records])


def read_ope(plan, point):
    tag = ('tau%.12f' % point['tau']).replace('.','p')
    nz, nt = len(plan['z_a']), plan['nt']

    def load(row):
        output = []
        for axis in range(3):
            relative = f'{tag}/zdir{axis}/ope.npy'
            path = Path(row['ope'])/relative
            blob = path.read_bytes()
            assert sha(blob)==row['artifacts_sha256'][relative], path
            raw = np.load(BytesIO(blob),allow_pickle=False)
            assert raw.shape==(2,2,4,6,25,nt) and raw.dtype==np.complex128 and np.isfinite(raw).all()
            np.testing.assert_allclose(raw[1,0,2,1],raw[1,0,0,1]+raw[1,0,1,1],rtol=2e-13,atol=1e-10)
            np.testing.assert_allclose(raw[1,1,3,1],raw[1,1,0,1]-raw[1,1,1,1],rtol=2e-13,atol=1e-10)
            np.testing.assert_allclose(raw[1,1,3,1,0],0,rtol=0,atol=1e-10)
            output.append(np.stack((raw[1,0,2,1,:nz],raw[1,1,3,1,:nz])))
        return np.stack(output)

    with ThreadPoolExecutor(max_workers=12) as pool:
        return np.stack(list(pool.map(load,plan['rows'])))


def time_corr(operator, reversed_fft):
    return np.fft.ifft(operator*reversed_fft[...,None,:],axis=-1) / operator.shape[-1]


def ratios(ope, c2, weights, times):
    n, _, _, nz, nt = ope.shape
    shape = (len(weights), len(CHANNELS), len(MOMENTA), nz, len(times), max(times)+1)
    answer = np.full(shape,np.nan)
    valid = np.arange(shape[-1])[None,:]<=times[:,None]
    answer[...,valid] = 0.
    reverse = (-np.arange(nt)) % nt
    for axis in range(3):
        fo = np.fft.fft(ope[:,axis],axis=-1)
        mean_fo = (weights@fo.reshape(n,-1)).reshape(len(weights),2,nz,nt)
        for ip in range(len(MOMENTA)):
            for it, time in enumerate(times):
                data = c2[:,axis,ip,:,it]
                rev = np.fft.fft(data,axis=-1)[...,reverse]
                mean_rev = (weights@rev.reshape(n,-1)).reshape(len(weights),2,nt)
                own = time_corr(fo,rev)[...,:time+1]
                pair = (weights@own.reshape(n,-1)).reshape(len(weights),2,nz,time+1)
                c3 = pair-time_corr(mean_fo,mean_rev)[...,:time+1]
                den = weights.real@data[:,0].real.mean(axis=-1)
                floor = 1e-14*abs(den[0])
                den = np.where(np.abs(den)>floor,den,np.nan)
                answer[:,0,ip,:,it,:time+1] += c3[:,0].real/den[:,None,None]/3.
                answer[:,1,ip,:,it,:time+1] += c3[:,1].imag/den[:,None,None]/3.
    np.testing.assert_allclose(answer[:,1,:,0][...,valid],0,rtol=0,atol=1e-10)
    return answer, valid


def engine():
    # Reuse the existing ratio-independent GLS and AIC implementation.
    previous = sys.modules.get('common')
    sys.modules['common'] = SimpleNamespace(CFG=FIT_SETTINGS)
    try:
        spec = importlib.util.spec_from_file_location('constant_gls',ENGINE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            del sys.modules['common']
        else:
            sys.modules['common']=previous
    return module


def windows(times, valid):
    ins = np.arange(valid.shape[1])
    registry, masks = [],[]
    for cut in CUTS:
        for start in range(len(times)):
            for stop in range(start+1,len(times)+1):
                domain = valid & np.isin(times,times[start:stop])[:,None]
                domain &= (ins[None,:]>=cut) & (ins[None,:]<=times[:,None]-cut)
                size = int(domain.sum())
                registry.append(dict(cut=cut,T_a=';'.join(map(str,times[start:stop])),
                                     full_T=start==0 and stop==len(times), nobs=size,
                                     status='registered' if size>1 else ('zero_dof' if size==1 else 'no_data')))
                masks.append(domain)
    common = next(m for r,m in zip(registry,masks) if r['full_T'] and r['cut']==CUTS[0])
    assert all(np.all(~m | common) for m in masks)
    return registry,np.stack(masks),common


def fit_ratios(ratio, times, valid, plan, flow_index, out):
    label = plan['ensemble']
    coords = np.asarray(plan['z_a'])
    z = coords*plan['a_fm']
    anchor = int(coords[z<ANCHOR][-1])
    gls = engine()
    registry, masks, common = windows(times,valid)
    table(out/'candidate_registry.csv',registry)
    leading = ratio.shape[:4]
    matrices = np.full(leading,np.nan)
    factors = matrices.copy()
    quality = np.zeros(leading,bool)
    weak_path = quality.copy()
    fallback = np.full(leading,-1,int)
    all_weights = np.zeros((*leading,len(masks)),np.float32)
    diagnostics = []
    for c in range(len(CHANNELS)):
        first = c  # helicity's odd z=0 is a symmetry identity
        if first:
            matrices[:,c,:,0]=0.
        for p, momentum in enumerate(MOMENTA):
            signal = ratio[:,c,p]
            telescope = np.ones((len(signal),int(common.sum())))
            for n in range(first,len(coords)):
                parent = -1 if n==first else (n-1 if n<=anchor else anchor)
                denominator = signal[:,parent] if parent>=0 else None
                factor = signal[:,n].copy()
                weak = np.zeros(len(masks),bool)
                if parent>=0:
                    factor[:] = np.nan
                    take = (denominator!=0) & np.isfinite(denominator)
                    np.divide(signal[:,n],denominator,out=factor,where=take)
                    raw = telescope*factor[:,common]
                    with np.errstate(divide='ignore',invalid='ignore'):
                        expected = signal[:,n][:,common]/signal[:,first][:,common]
                    safe = np.isfinite(raw) & np.isfinite(expected)
                    np.testing.assert_allclose(raw[safe],expected[safe],rtol=2e-11,atol=2e-12)
                    if n<=anchor:
                        telescope = raw
                fits = []
                for i, mask in enumerate(masks):
                    size = int(mask.sum())
                    if size<2:
                        fit = gls.unavailable(NBOOT,1,size,registry[i]['status'])
                    else:
                        fit = gls.fit_constant(factor[0,mask],factor[1:,mask],1,plan['nconf'])
                    if denominator is not None and size:
                        sample = denominator[1:,mask]
                        med = np.median(np.abs(sample),axis=0)
                        spread = sample.std(axis=0,ddof=1)
                        weak[i] = bool(np.any(~np.isfinite(sample)) or
                                       np.any(abs(sample.mean(axis=0))<3*spread) or
                                       np.any(np.quantile(abs(sample),.01,axis=0)<.05*med))
                    penalty = 2*(1+int(common.sum())-size)
                    fit.update(AIC=fit['chi2']+penalty,AIC_boot=fit['chi2_boot']+penalty)
                    fits.append(fit)
                result = gls.select(fits)
                val = np.r_[result['M_selected'],result['M_boot_selected'][:,0]]
                ok = np.r_[result['quality_accepted'],result['replica_quality']]
                ids = np.r_[result['fallback_candidate_index'],result['replica_fallback_candidate_index']]
                weights = np.vstack((result['candidate_weight'],result['candidate_weight_boot']))
                np.testing.assert_allclose(weights.sum(axis=1),np.isfinite(val),atol=1e-12)
                active = np.isfinite(val)
                risk = weak[weights.argmax(axis=1)] & active
                factors[:,c,p,n] = val
                matrices[:,c,p,n] = val*(matrices[:,c,p,parent] if parent>=0 else 1.)
                quality[:,c,p,n] = ok & (quality[:,c,p,parent] if parent>=0 else True)
                weak_path[:,c,p,n] = risk | (weak_path[:,c,p,parent] if parent>=0 else False)
                fallback[:,c,p,n] = ids
                all_weights[:,c,p,n] = weights
                for i, fit in enumerate(fits):
                    diagnostics.append(dict(channel=CHANNELS[c],momentum=momentum,z_a=n,parent=parent,
                         candidate=i,Q=fit['Q'],chi2=fit['chi2'],dof=fit['dof'],
                         rank=fit['effective_rank'],sample_rank=fit['sample_rank'],model_rank=fit['model_rank'],
                         shrinkage=fit.get('shrinkage',np.nan),accepted=fit['quality_accepted'],
                         mean_bootstrap_weight=float(weights[1:,i].mean()),central_weight=float(weights[0,i]),
                         stat_error=float(result['candidate_statistical_error'][i,0]),weak_denominator=weak[i],
                         unavailable_reason=fit.get('unavailable_reason','')))
                np.savez_compressed(out/f'fit_{c}_{momentum}_{n:02d}.npz',
                    values=result['candidate_M_boot'][:,:,0],chi2=np.stack([fit['chi2_boot'] for fit in fits]),
                    Q=np.stack([fit['Q_boot'] for fit in fits]),quality=result['candidate_replica_quality'],
                    eligible_central=result['candidate_quality'],score=result['candidate_AIC_boot'],
                    masks=masks,weights=weights,
                    raw_eigenvalues=padded_modes(fits, 'raw_eigenvalues', int(common.sum())),
                    regularized_eigenvalues=padded_modes(fits, 'regularized_eigenvalues', int(common.sum())),
                    retained_eigenmode_mask=padded_modes(fits, 'retained_eigenmode_mask', int(common.sum())),
                    N_omit=int(common.sum())-masks.sum(axis=(1,2)))
    table(out/'candidate_fits.csv',diagnostics)
    available = np.isfinite(matrices)
    boot_mean = matrices[1:].mean(axis=0)
    error = matrices[1:].std(axis=0,ddof=1)
    fallback_fraction = ((~quality[1:]) & available[1:]).mean(axis=0)
    fallback_fraction[1,:,0] = 0.
    np.savez_compressed(out/'matrix.npz', M_selected=matrices[0], M_boot_selected=matrices[1:],
         M_quality=np.where(quality[0],matrices[0],np.nan),
         M_boot_quality=np.where(quality[1:],matrices[1:],np.nan),
         quality_accepted=quality[0],quality_boot=quality[1:],
         selected_available=available[0]&available[1:].all(axis=0),fallback_used=(~quality[0])&available[0]&
             ~((np.arange(len(CHANNELS))[:,None,None]==1)&(coords==0)),
         fallback_fraction=fallback_fraction,fallback_candidate_index=fallback,
         fallback_status=np.where((np.arange(len(CHANNELS))[:,None,None]==1)&(coords==0),
             'exact_odd_symmetry_zero',np.where(quality[0],'quality_accepted',np.where(available[0],
              'finite_factor_or_upstream_fallback','no_finite_candidate'))),
         weak_denominator=weak_path, factors=factors,weights=all_weights,M_bootstrap_mean=boot_mean,
         M_bootstrap_sd=error,anchor_a=anchor,tseps=times,z_fm=z,z_a=coords,momenta=MOMENTA,
         channels=CHANNELS,axes=('boot','channel','momentum','z'),
         rf_fm=plan['points'][flow_index]['rf_fm'],estimator=ESTIMATOR)
    print('FIT',label,flow_index,'central accepted',int(quality[0].sum()),flush=True)


def padded_modes(fits, key, size):
    result = np.full((len(fits),size),np.nan)
    for i, fit in enumerate(fits):
        if key in fit:
            result[i,:len(fit[key])] = fit[key]
    return result


def run_ensemble(key):
    plan = make_inventory(key)
    label = plan['ensemble']
    root = ROOT/label
    root.mkdir(exist_ok=True)
    plan.update(nboot=NBOOT, seed=SEED, physical_T_open_fm=[LOW,HIGH], symmetric_cuts=CUTS,
                anchor_threshold_fm=ANCHOR, estimator=ESTIMATOR, direction_average='mean_of_xyz_ratios',
                c2_projection=POLS, momenta=MOMENTA, field_projection='traceless',
                fit_settings=FIT_SETTINGS, code_sha256=sha(Path(__file__).read_bytes()),
                engine_sha256=sha(ENGINE.read_bytes()))
    n = plan['nconf']
    rng = np.random.default_rng(np.random.SeedSequence([SEED,list(ENSEMBLES).index(key)]))
    indices = rng.integers(n,size=(NBOOT,n),dtype=np.int32)
    w = np.vstack((np.full(n,1./n),[np.bincount(index,minlength=n)/n for index in indices]))
    np.testing.assert_allclose(w.sum(axis=1),1)
    bootstrap = root/'bootstrap.npz'
    np.savez_compressed(bootstrap,boot_indices=indices,confs=[r['conf'] for r in plan['rows']],
                        nboot=NBOOT,seed=SEED,seed_spawn_input=list(ENSEMBLES).index(key),
                        resample_size=n,method='iid_configuration_bootstrap')
    print('INVENTORY',label,n,plan['tseps'],flush=True)
    c2 = read_c2(plan)
    previous_inputs = root/'input_manifest.json'
    if previous_inputs.exists():
        assert json_read(previous_inputs)==json.loads(json.dumps(plan)), 'Resume inputs changed'
    store_json(root/'input_manifest.json',plan)
    times = np.asarray(plan['tseps'])
    weights = w.astype(np.complex128)
    for flow,point in enumerate(plan['points']):
        out = root/f'flow{flow:02d}'
        out.mkdir(exist_ok=True)
        ratio_path = out/'ratio.npz'
        matrix_path = out/'matrix.npz'
        done = out/'complete.json'
        if done.exists():
            receipt = json_read(done)
            assert receipt['ratio_sha256']==sha(ratio_path.read_bytes())
            assert receipt['matrix_sha256']==sha(matrix_path.read_bytes())
            continue
        ope = read_ope(plan,point)
        value,valid = ratios(ope,c2,weights,times)
        del ope
        assert np.isnan(value[...,~valid]).all()
        assert np.isfinite(value[...,valid]).all()
        np.savez_compressed(ratio_path,ratio=value,valid_nd_mask=valid,tseps=times,
                            z_a=plan['z_a'],rf_fm=point['rf_fm'],tau=point['tau'],
                            estimator=ESTIMATOR,bootstrap_path=str(bootstrap),
                            bootstrap_sha256=sha(bootstrap.read_bytes()),
                            input_manifest_sha256=sha((root/'input_manifest.json').read_bytes()),
                            axes=('central_plus_boot','channel','momentum','z','T','insertion'))
        fit_ratios(value,times,valid,plan,flow,out)
        store_json(done,dict(status='PASS_BARE_FIT_PRODUCTS',
                   matrix_sha256=sha(matrix_path.read_bytes()),ratio_sha256=sha(ratio_path.read_bytes())))


def plot_completed(label):
    import subprocess

    with (ROOT/'plots'/'collect.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        labels = [settings[0] for settings in ENSEMBLES.values()]
        complete = all((ROOT/name/f'flow{i:02d}'/'complete.json').exists()
                       for name in labels for i in range(9))
        command = [sys.executable, '-B', str(ROOT/'plot.py')]
        subprocess.run(command + (labels if complete else [label]), check=True)


def verify_estimator():
    rng = np.random.default_rng(444)
    o = rng.normal(size=(6,2,3,12))+1j*rng.normal(size=(6,2,3,12))
    c = rng.normal(size=(6,2,12))+1j*rng.normal(size=(6,2,12))
    w = np.bincount(np.array([1,1,3,5,0,3]),minlength=6)/6
    fo = np.fft.fft(o,axis=-1)
    fc = np.fft.fft(c,axis=-1)[...,(-np.arange(12))%12]
    fft = np.einsum('n,nczd->czd',w,time_corr(fo,fc))
    fft -= time_corr(np.einsum('n,nczt->czt',w,fo),np.einsum('n,nct->ct',w,fc))
    explicit = []
    for d in range(12):
        shifted = np.roll(o,-d,axis=-1)
        direct = np.einsum('n,nczt,nct->czt',w,shifted,c)
        vacuum = np.einsum('n,nczt->czt',w,shifted)*np.einsum('n,nct->ct',w,c)[:,None]
        explicit.append((direct-vacuum).mean(axis=-1))
    np.testing.assert_allclose(fft,np.stack(explicit,axis=-1),atol=1e-13)


if __name__=='__main__':
    verify_estimator()
    if sys.argv[1]!='test':
        assert os.environ.get('SLURM_JOB_ID'), 'Use a CPU Slurm allocation for full ensemble bootstrap'
        run_ensemble(sys.argv[1])
        plot_completed(ENSEMBLES[sys.argv[1]][0])
