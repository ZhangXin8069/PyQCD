"""Replace the direct-fit amplitudes of the paired TU and TH ratio chains."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent
TU = ROOT.parent/'gluon_gf_TU_z0_twostate_cut3_20261207'
sys.path.insert(0,str(TU))
from fit import (SOURCE, BOUNDS, WIDE, CUT, SIGN, AXES, ESTIMATOR, HBARC,
                 LABELS, MOMENTA, fit_block, read_engine, read_json, sha, table, verify)

CHANNELS = ('unpolarized_TU_plus_Re','helicity_TH_odd_Im')


def write_table(path,rows):
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_helicity(path,engine,plan,inputs,a,rf,root,expected_times,cache=None):
    if cache is not None and cache.exists():
        with np.load(cache,allow_pickle=False) as product:
            saved = dict(product)
        assert saved['rf_fm']==rf and saved['z_fm']==root*a and tuple(saved['momenta'])==MOMENTA
        np.testing.assert_array_equal(saved['times'],expected_times)
        assert saved['parameters_boot'].shape==(len(MOMENTA),plan['nboot'],4)
        mask = saved['fit_mask']
        j,t = np.where(mask)
        T,t = saved['times'][j]*a/HBARC,t*a/HBARC
        summary = []
        for p,y in enumerate(saved['ratio_center']):
            c = engine.fit_one(y[mask],saved['W'][p],T,t,np.ones(len(T)),
                               np.linspace(*np.log(BOUNDS),121),True)
            np.testing.assert_allclose(c['parameters'],saved['parameters'][p],rtol=2e-8,atol=1e-10)
            q,dof,ch = (float(saved[k][p]) for k in ('Q','dof','chi2'))
            np.testing.assert_allclose(c['chi2'],ch,rtol=1e-10)
            finite = np.isfinite(saved['parameters_boot'][p]).all(axis=1).mean()
            summary.append(dict(gap_GeV=c['parameters'][-1],gap_sd=saved['parameters_sd'][p,-1],
                profile_low_GeV=c['profile_1sigma_lower'],profile_high_GeV=c['profile_1sigma_upper'],
                profile_closed=c['profile_closed'],central_boundary=c['boundary'],
                boundary_fraction=float(saved['boundary_boot'][p].mean()),chi2_dof=ch/dof,Q=q,
                residual_pass=bool(q>1e-6 and ch/dof<1000 and finite>=.90),
                quality_pass=bool(saved['quality_accepted'][p]),wide_M=saved['wide_parameters'][p,0],
                wide_gap_GeV=saved['wide_parameters'][p,-1]))
        return saved,summary
    with np.load(path,allow_pickle=False) as f:
        assert tuple(f['axes'])==AXES and str(f['estimator'])==plan['estimator']==ESTIMATOR
        assert tuple(f['channels'])==CHANNELS and tuple(f['momenta'])==MOMENTA
        assert f['rf_fm']==rf and f['z_fm'][root]==root*a
        assert f['bootstrap_sha256']==inputs['bootstrap.npz']
        assert f['input_manifest_sha256']==inputs['input_manifest.json']
        times,valid = f['tseps'],f['valid_nd_mask']
        np.testing.assert_array_equal(times,expected_times)
        ratio = f['ratio'][:,1,:,root].copy()
    assert ratio.shape==(plan['nboot']+1,len(MOMENTA),*valid.shape)
    assert np.isfinite(ratio[...,valid]).all() and np.isnan(ratio[...,~valid]).all()
    assert np.all((.7<times*a)&(times*a<1.1))
    t = np.arange(valid.shape[-1])[None,:]
    mask = valid&(t>=CUT)&(t<=times[:,None]-CUT)
    np.testing.assert_array_equal(mask.sum(axis=1),times-2*CUT+1)
    j,t = np.where(mask)
    T = times[j]*a/HBARC
    fits = [fit_block(engine,ratio[:,p,mask],T,t*a/HBARC,plan['nconf']) for p in range(len(MOMENTA))]
    cov_fields = ('parameters','parameters_boot','parameters_sd','chi2','dof','Q','chi2_boot','rank_boot',
                  'condition_boot','identified_boot_mask','boundary_boot','raw_covariance','raw_eigenvalues',
                  'regularized_eigenvalues','retained_eigenmode_mask','W','wide_parameters')
    saved = {key:np.stack([f[key] for f in fits]) for key in cov_fields}
    profile = np.linspace(*np.log(WIDE),151)
    saved.update(times=times,valid=valid,fit_mask=mask,ratio_center=ratio[0],
                 ratio_sd=ratio[1:].std(axis=0,ddof=1),gap_profile_GeV=np.exp(profile),
                 gap_profile_chi2=np.array([[engine.solve_at(x,ratio[0,p,mask],f['W'],T,t*a/HBARC,
                                         np.ones(len(T))) for x in profile] for p,f in enumerate(fits)]))
    central_quality = np.array([bool(f['conditional_fit_quality_accepted']) for f in fits])
    saved['quality_accepted'] = central_quality
    saved['replica_quality'] = saved['identified_boot_mask'] & (
        chi2.sf(saved['chi2_boot'],saved['dof'][:,None])>1e-6) & (
        saved['chi2_boot']/saved['dof'][:,None]<1000)
    summary = [dict(gap_GeV=f['parameters'][-1],gap_sd=f['parameters_sd'][-1],
                   profile_low_GeV=float(f['profile_1sigma_lower']),
                   profile_high_GeV=float(f['profile_1sigma_upper']),
                   profile_closed=bool(f['profile_closed']),central_boundary=bool(f['boundary']),
                   boundary_fraction=float(f['boundary_boot'].mean()),chi2_dof=float(f['chi2'])/int(f['dof']),
                   Q=float(f['Q']),residual_pass=bool(f['conditional_residual_quality']),
                   quality_pass=bool(f['conditional_fit_quality_accepted']),
                   wide_M=f['wide_parameters'][0],wide_gap_GeV=f['wide_parameters'][-1]) for f in fits]
    return saved,summary


def assemble(old,starts):
    factors = old['factors'].copy()
    parents = old['factor_parent_a']
    roots = old['root_a']
    quality = old['fallback_candidate_index']==-1
    expected = np.concatenate((old['quality_accepted'][None],old['quality_boot']))
    old_values = np.concatenate((old['M_selected'][None],old['M_boot_selected']))
    assert factors.shape==quality.shape==old_values.shape
    assert np.isfinite(factors[:,0]).all() and np.isfinite(factors[:,1,:,1:]).all()
    quality &= np.isfinite(factors)
    for c,root in enumerate(roots):
        root_fit = starts[c]
        coords = np.r_[root,np.arange(root-1,0,-1),np.arange(root+1,parents.shape[1])] if c else np.arange(parents.shape[1])
        for j in coords:
            p = parents[c,j]
            if j==root:
                assert p==-1
                np.testing.assert_array_equal(quality[:,c,:,j],expected[:,c,:,j])
                factors[0,c,:,j] = root_fit['parameters'][:,0]
                factors[1:,c,:,j] = root_fit['parameters_boot'][:,:,0].T
                quality[0,c,:,j] = root_fit['quality_accepted']
                quality[1:,c,:,j] = root_fit['replica_quality'].T
            else:
                assert p>=0
                np.testing.assert_array_equal((old['fallback_candidate_index'][:,c,:,j]==-1) &
                                              expected[:,c,:,p],expected[:,c,:,j])
    values = np.full_like(factors,np.nan)
    path_ok = np.zeros_like(quality)
    upstream_edge_bad = np.zeros_like(quality)
    values[:,1,:,0] = 0.
    for c,root in enumerate(roots):
        order = np.r_[root,np.arange(root-1,0,-1),np.arange(root+1,parents.shape[1])] if c else np.arange(parents.shape[1])
        for j in order:
            p = parents[c,j]
            if j==root:
                values[:,c,:,j] = factors[:,c,:,j]
                path_ok[:,c,:,j] = quality[:,c,:,j]
            else:
                np.testing.assert_array_equal(factors[:,c,:,j],old['factors'][:,c,:,j])
                values[:,c,:,j] = values[:,c,:,p]*factors[:,c,:,j]
                path_ok[:,c,:,j] = path_ok[:,c,:,p]&quality[:,c,:,j]
                upstream_edge_bad[:,c,:,j] = upstream_edge_bad[:,c,:,p]|~quality[:,c,:,j]
    for c,root in enumerate(roots):
        # Cross-check the propagation independently by multiplying non-root factors.
        for j in range(int(c),parents.shape[1]):
            product = np.ones_like(values[:,c,:,j])
            k = j
            while k!=root:
                product *= old['factors'][:,c,:,k]
                k = parents[c,k]
                assert k>=0
            np.testing.assert_allclose(values[:,c,:,j],product*factors[:,c,:,root],rtol=3e-13,atol=1e-12)
    exact = np.zeros_like(path_ok)
    exact[:,1,:,0] = True
    assert np.isfinite(values).all()
    status = np.where(exact[0],'exact_odd_symmetry_zero',
                      np.where(path_ok[0],'quality_accepted','finite_diagnostic'))
    return dict(M_selected=values[0],M_boot_selected=values[1:],
                M_quality=np.where(path_ok[0]|exact[0],values[0],np.nan),
                M_boot_quality=np.where(path_ok[1:]|exact[1:],values[1:],np.nan),
                quality_accepted=path_ok[0],quality_boot=path_ok[1:],
                fallback_used=(~path_ok[0])&(~exact[0]),fallback_status=status,
                fallback_fraction=((~path_ok[1:])&(~exact[1:])).mean(axis=0),
                upstream_edge_bad=upstream_edge_bad[0],factors=factors,
                selected_available=np.isfinite(values).all(axis=0),M_bootstrap_mean=values[1:].mean(axis=0),
                M_bootstrap_sd=values[1:].std(axis=0,ddof=1))


def main():
    engine = read_engine()
    previous = read_json(TU/'fit_manifest.json')
    assert previous['overall_sign']==SIGN and previous['cut']==CUT and previous['T_open_fm']==[.7,1.1]
    provenance = {str(TU/'fit_manifest.json'):sha(TU/'fit_manifest.json')}
    verify(TU,{'TU_z0_two_state.csv':previous['artifacts_sha256']['TU_z0_two_state.csv']},provenance)
    tu_table = {(r['ensemble'],float(r['rf_fm']),int(r['n'])):r for r in table(TU/'TU_z0_two_state.csv')}
    start_rows,matrix_rows = [],[]
    for label in LABELS:
        folder = SOURCE/label
        inputs = read_json(folder/'inputs_complete.json')
        verify(folder,{key:inputs[key] for key in ('input_manifest.json','bootstrap.npz')},provenance)
        plan = read_json(folder/'input_manifest.json')
        assert plan['physical_T_open_fm']==[.7,1.1] and plan['estimator']==ESTIMATOR
        a,nb = plan['a_fm'],plan['nboot']
        with np.load(folder/'bootstrap.npz',allow_pickle=False) as d:
            np.testing.assert_array_equal(d['confs'],[r['conf'] for r in plan['rows']])
            assert d['boot_indices'].shape==(nb,plan['nconf'])
            assert np.all((0<=d['boot_indices'])&(d['boot_indices']<plan['nconf']))
        for i,point in enumerate(plan['points']):
            rf = point['rf_fm']
            path = Path(label)/f'flow{i:02d}'
            flow = folder/path.name
            receipt = read_json(flow/'complete.json')
            assert receipt['inputs']==inputs
            verify(flow,{name:receipt['artifacts'][name] for name in ('ratio.npz','matrix.npz')},provenance)
            tu_path = path.with_suffix('.npz')
            verify(TU,{str(tu_path):previous['artifacts_sha256'][str(tu_path)]},provenance)
            for name in ('ratio.npz','input_manifest.json','bootstrap.npz'):
                origin = flow if name=='ratio.npz' else folder
                assert provenance[str(origin/name)]==previous['inputs_sha256'][str(origin/name)]
            with np.load(flow/'matrix.npz',allow_pickle=False) as d:
                keys = ('rf_fm','z_fm','z_a','channels','momenta','root_a','anchor_a','factor_parent_a',
                        'tseps','weak_denominator','estimator','axes','factors','M_selected',
                        'M_boot_selected','fallback_candidate_index','quality_accepted','quality_boot')
                old = {k:d[k] for k in keys}
            z,roots,times = (old[k] for k in ('z_fm','root_a','tseps'))
            assert old['rf_fm']==rf and tuple(old['channels'])==CHANNELS and tuple(old['momenta'])==MOMENTA
            assert tuple(roots)==(0,np.argmin(abs(z-.2))) and old['anchor_a']==np.flatnonzero(z<.60)[-1]
            assert old['factors'].shape==(nb+1,2,len(MOMENTA),len(z)) and old['estimator']==ESTIMATOR
            with np.load(TU/tu_path,allow_pickle=False) as d:
                assert d['rf_fm']==rf and tuple(d['momenta'])==MOMENTA
                np.testing.assert_array_equal(d['times'],times)
                tu = {k:d[k] for k in ('parameters','parameters_boot','quality_accepted','replica_quality',
                                        'fit_mask','ratio_center','ratio_sd')}
            output = ROOT/path
            cache = output/'TH_start_fit.npz'
            th,th_rows = fit_helicity(flow/'ratio.npz',engine,plan,inputs,a,rf,roots[1],times,cache)
            np.testing.assert_array_equal(tu['fit_mask'],th['fit_mask'])
            tu_rows = [tu_table[label,rf,n] for n in MOMENTA]
            starts = (tu,th)
            result = assemble(old,starts)
            result['start_quality'] = np.stack([x['quality_accepted'] for x in starts])
            result['start_replica_quality'] = np.stack([x['replica_quality'] for x in starts])
            for c,(channel,root,diagnostics) in enumerate(zip(CHANNELS,roots,(tu_rows,th_rows))):
                sign = SIGN if c==0 else 1
                for p,n in enumerate(MOMENTA):
                    diag = diagnostics[p]
                    base = sign*old['M_selected'][c,p]
                    base_boot = sign*old['M_boot_selected'][:,c,p]
                    v = result['M_selected'][c,p]
                    boot = result['M_boot_selected'][:,c,p]
                    change = v-base
                    change_sd = (boot-base_boot).std(axis=0,ddof=1)
                    start_rows.append(dict(ensemble=label,channel=channel,n=n,rf_fm=rf,a_fm=a,z_fm=z[root],
                        M=v[root],sd=result['M_bootstrap_sd'][c,p,root],old_M=base[root],
                        old_sd=base_boot[:,root].std(ddof=1),paired_delta=change[root],paired_sd=change_sd[root],
                        **{k:diag[k] for k in ('gap_GeV','gap_sd','profile_low_GeV','profile_high_GeV',
                            'profile_closed','central_boundary','boundary_fraction','chi2_dof','Q',
                            'residual_pass','quality_pass','wide_M','wide_gap_GeV')}))
                    for j,x in enumerate(z):
                        matrix_rows.append(dict(ensemble=label,channel=channel,n=n,rf_fm=rf,a_fm=a,z_a=j,z_fm=x,
                            M=v[j],bootstrap_mean=result['M_bootstrap_mean'][c,p,j],
                            sd=result['M_bootstrap_sd'][c,p,j],old_M=base[j],old_sd=base_boot[:,j].std(ddof=1),
                            delta=change[j],paired_sd=change_sd[j],status=result['fallback_status'][c,p,j],
                            root_pass=starts[c]['quality_accepted'][p],
                            edge_failure=result['upstream_edge_bad'][c,p,j],weak=old['weak_denominator'][0,c,p,j],
                            replica_diagnostic=result['fallback_fraction'][c,p,j]))
            output.mkdir(parents=True,exist_ok=True)
            metadata = {k:old[k] for k in ('rf_fm','z_fm','z_a','channels','momenta','root_a','anchor_a',
                                           'factor_parent_a','tseps','weak_denominator','estimator','axes')}
            np.savez_compressed(output/'matrix.npz',**metadata,**result,overall_sign=(SIGN,1),
                                bootstrap_sha256=inputs['bootstrap.npz'])
            if not cache.exists():
                pending = cache.with_name('TH_start_fit.partial.npz')
                np.savez_compressed(pending,**th,momenta=MOMENTA,rf_fm=rf,z_fm=z[roots[1]])
                pending.replace(cache)
            print(label,f'{rf:.5f} fm','accepted starts TU/TH',result['start_quality'].sum(axis=1),flush=True)
    assert len(start_rows)==360 and len(matrix_rows)==6120
    write_table(ROOT/'start_fits.csv',start_rows)
    write_table(ROOT/'matrix_elements.csv',matrix_rows)
    files = [*ROOT.glob('*/flow*/*.npz'),ROOT/'matrix_elements.csv',ROOT/'start_fits.csv']
    (ROOT/'fit_manifest.json').write_text(json.dumps(dict(
        inputs_sha256=provenance,outputs_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)},
        model='symmetric_expanded_two_state_c3c2',joint_c2=False,independent_channel_gaps=True,
        cut=CUT,T_open_fm=[.7,1.1],gap_bounds_GeV=BOUNDS,wide_bounds_GeV=WIDE,
        overall_sign=[SIGN,1],anchor_threshold_fm=.60,helicity_root_target_fm=.20,
        edge_factors='unchanged replica-wise AIC',code_sha256=sha(Path(__file__))),indent=2)+'\n')


if __name__=='__main__':
    main()
