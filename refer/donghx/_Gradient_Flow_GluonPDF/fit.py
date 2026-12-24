"""Refit archived F32P30 ratios with a bidirectional helicity start."""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'gluon_gf_adjacent_anchor060_Tonly_20261203'
spec = importlib.util.spec_from_file_location('source_fit', SOURCE/'run.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
ANCHOR, CHANNELS, MOMENTA, ESTIMATOR = (original.ANCHOR, original.CHANNELS,
                                      original.MOMENTA, original.ESTIMATOR)
engine, windows, table = original.engine, original.windows, original.table
padded_modes = original.padded_modes


def reconstruction_order(channel, n_z, root, anchor):
    if not channel:
        return [(0, -1)] + [(j, min(j-1, anchor)) for j in range(1, n_z)]
    assert 1 <= root <= anchor < n_z
    return ([(root, -1)]
            + [(j, j+1) for j in range(root-1, 0, -1)]
            + [(j, min(j-1, anchor)) for j in range(root+1, n_z)])


def fit_ratios(ratio, times, valid, plan, flow_index, out, helicity_root):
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
    factors_parent = np.full((len(CHANNELS), len(coords)), -2, int)
    for c in range(len(CHANNELS)):
        first = helicity_root if c else 0
        order = reconstruction_order(c, len(coords), first, anchor)
        for n,parent in order:
            factors_parent[c,n] = parent
        if c:
            matrices[:,c,:,0]=0.
        for p, momentum in enumerate(MOMENTA):
            signal = ratio[:,c,p]
            raw_products = {first: np.ones((len(signal),int(common.sum())))}
            for n,parent in order:
                denominator = signal[:,parent] if parent>=0 else None
                factor = signal[:,n].copy()
                weak = np.zeros(len(masks),bool)
                if parent>=0:
                    factor[:] = np.nan
                    take = (denominator!=0) & np.isfinite(denominator)
                    np.divide(signal[:,n],denominator,out=factor,where=take)
                    raw = raw_products[parent]*factor[:,common]
                    with np.errstate(divide='ignore',invalid='ignore'):
                        expected = signal[:,n][:,common]/signal[:,first][:,common]
                    safe = np.isfinite(raw) & np.isfinite(expected)
                    np.testing.assert_allclose(raw[safe],expected[safe],rtol=2e-11,atol=2e-12)
                    raw_products[n] = raw
                fits = []
                for i, mask in enumerate(masks):
                    size = int(mask.sum())
                    if size<2:
                        fit = gls.unavailable(plan['nboot'],1,size,registry[i]['status'])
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
         M_bootstrap_sd=error,anchor_a=anchor,root_a=(0,helicity_root),factor_parent_a=factors_parent,
         tseps=times,z_fm=z,z_a=coords,momenta=MOMENTA,
         channels=CHANNELS,axes=('boot','channel','momentum','z'),
         rf_fm=plan['points'][flow_index]['rf_fm'],estimator=ESTIMATOR)
    print('FIT',label,flow_index,'central accepted',int(quality[0].sum()),flush=True)


