"""Rebuild and fit TU/TH ratios on the wider window, with source overlap checks."""
import fcntl
from pathlib import Path
import sys

import numpy as np

from prepare import ROOT, SOURCE, LABELS, T_MIN, T_MAX, parent, raw, verify_files

engine = parent.fit.engine


def shrinkage_covariance(bootstrap, nconf):
    """Evaluate the same shrinkage through second and fourth moments."""
    count, size = bootstrap.shape
    if not np.isfinite(bootstrap).all() or count < 2:
        raise ValueError('nonfinite_or_insufficient_covariance_input')
    covariance = np.atleast_2d(np.cov(bootstrap, rowvar=False, ddof=1))
    deviation = np.sqrt(np.diag(covariance))
    if np.any(deviation <= 0):
        raise ValueError('zero_variance_observation')
    standardized = (bootstrap-bootstrap.mean(axis=0))/deviation
    second = standardized.T @ standardized
    correlation = .5*(second+second.T)/(count-1)
    np.fill_diagonal(correlation, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    retained = eigenvalues > size*np.finfo(float).eps*max(1,eigenvalues[-1])
    pairs = np.triu_indices(size, 1)
    square = standardized**2
    fourth = square.T @ square
    r = correlation[pairs]
    numerator = np.sum(fourth[pairs] - 2*r*second[pairs] + count*r**2)/(count*(count-1))
    denominator = np.sum(r**2)
    shrinkage = float(np.clip(numerator/denominator,0,1)) if denominator > 0 else 1.
    regularized = (1-shrinkage)*eigenvalues[retained]+shrinkage
    cut = raw.FIT_SETTINGS['svdcut']
    regularized = np.maximum(regularized,cut*regularized.max())
    whitening = (eigenvectors[:,retained].T/deviation)/np.sqrt(regularized[:,None])
    return dict(whitening=whitening, raw_covariance=covariance, raw_correlation=correlation,
                raw_eigenvalues=eigenvalues, regularized_eigenvalues=regularized,
                retained_eigenmode_mask=retained, shrinkage=shrinkage,
                sample_rank=min(int(retained.sum()),nconf-1), effective_rank=int(retained.sum()),
                raw_numerical_rank=int(retained.sum()), retained_condition=float(regularized.max()/regularized.min()),
                svdcut=cut)


def fit_engine():
    gls = engine()
    # Check the moment evaluation before using it for the enlarged covariance.
    rng = np.random.default_rng(6107)
    for size in (3, 27, 120):
        sample = rng.normal(size=(parent.NBOOT,size))
        sample[:,1:] += 3*sample[:,[0]]
        old = gls.covariance(sample,1700)
        new = shrinkage_covariance(sample,1700)
        for field in ('raw_correlation','regularized_eigenvalues','shrinkage','whitening'):
            np.testing.assert_allclose(new[field],old[field],rtol=2e-9,atol=2e-12)
    gls.covariance = shrinkage_covariance
    return gls


def audit_overlap(label, index, ratio, times, plan):
    source = SOURCE/label/f'flow{index:02d}'
    old_hash = raw.json_read(source/'complete.json')['artifacts']['ratio.npz']
    verify_files(source, {'ratio.npz':old_hash})
    with np.load(source/'ratio.npz',allow_pickle=False) as data:
        assert data['bootstrap_sha256'] == plan['parent_inputs_sha256']['bootstrap.npz']
        assert data['estimator'] == parent.ESTIMATOR
        old = data['ratio']
        deltas = {}
        for t in plan['overlapping_tseps']:
            new_t, = np.flatnonzero(times==t)
            old_t, = np.flatnonzero(data['tseps']==t)
            current, baseline = ratio[...,new_t,:t+1], old[...,old_t,:t+1]
            deltas[str(t)] = float(np.max(np.abs(current-baseline)))
            np.testing.assert_allclose(current,baseline,rtol=2e-9,atol=2e-13)
    return dict(parent_ratio_sha256=old_hash, constants_max_abs_difference=deltas)


def run_flow(label, index, out):
    root = ROOT/label
    receipt = out/'complete.json'
    if receipt.exists():
        verify_files(out,raw.json_read(receipt)['artifacts'])
        return
    hashes = raw.json_read(root/'inputs_complete.json')
    verify_files(root, hashes)
    plan = raw.json_read(root/'input_manifest.json')
    assert hashes['bootstrap.npz'] == plan['parent_inputs_sha256']['bootstrap.npz']
    assert plan['estimator'] == parent.ESTIMATOR
    assert plan['preparation_sha256'] == raw.sha((ROOT/'prepare.py').read_bytes())
    assert plan['fit_source_sha256'] == raw.sha(parent.FIT.read_bytes())
    assert plan['engine_sha256'] == raw.sha(raw.ENGINE.read_bytes())
    with np.load(root/'c2_selected.npz',allow_pickle=False) as data:
        c2,branches,times,weights = (data[k] for k in ('c2','branches','tseps','weights'))
    assert np.all((T_MIN < times*plan['a_fm']) & (times*plan['a_fm'] < T_MAX))
    np.testing.assert_array_equal(times,plan['tseps'])
    point = plan['points'][index]
    source = out/'ratio.npz'
    pending = out/'ratio.partial.npz'
    # A failed or interrupted fit may safely resume its already audited ratios.
    ratio_receipt = out/'ratio_complete.json'
    if ratio_receipt.exists():
        audit = raw.json_read(ratio_receipt)
        assert audit['inputs'] == hashes
        verify_files(out,{'ratio.npz':audit['ratio_sha256']})
        with np.load(source,allow_pickle=False) as data:
            ratio,valid = (data[k] for k in ('ratio','valid_nd_mask'))
    else:
        ope = parent.read_operators(plan,point)
        ratio,valid = parent.make_ratios(ope,c2,branches,weights.astype(np.complex128),times)
        del ope
        audit = audit_overlap(label,index,ratio,times,plan)
        z = np.asarray(plan['z_a'])*plan['a_fm']
        np.savez_compressed(pending,ratio=ratio,valid_nd_mask=valid,tseps=times,z_fm=z,
                            rf_fm=point['rf_fm'],tau=point['tau'],momenta=parent.MOMENTA,channels=parent.CHANNELS,
                            estimator=parent.ESTIMATOR,bootstrap_sha256=hashes['bootstrap.npz'],
                            input_manifest_sha256=hashes['input_manifest.json'],
                            axes=('central_plus_boot','channel','momentum','z','T','insertion'))
        pending.replace(source)
        audit.update(inputs=hashes,ratio_sha256=raw.sha(source.read_bytes()))
        raw.store_json(ratio_receipt,audit)
    del c2,weights
    n = len(plan['z_a'])
    assert ratio.shape == (parent.NBOOT+1,2,len(parent.MOMENTA),n,len(times),int(times.max())+1)
    assert np.isfinite(ratio[...,valid]).all() and np.isnan(ratio[...,~valid]).all()
    z = np.asarray(plan['z_a'])*plan['a_fm']
    helicity_root = int(np.argmin(abs(z-.20)))
    parent.fit.fit_ratios(ratio,times,valid,plan,index,out,helicity_root)
    with np.load(out/'matrix.npz',allow_pickle=False) as data:
        sample = np.concatenate((data['M_selected'][None],data['M_boot_selected']))
        np.testing.assert_allclose(data['weights'].sum(-1),np.isfinite(data['factors']),atol=2e-7)
        for c,parents in enumerate(data['factor_parent_a']):
            for j,p in enumerate(parents):
                if p == -2:
                    continue
                want = data['factors'][:,c,:,j]*(sample[:,c,:,p] if p >= 0 else 1.)
                np.testing.assert_allclose(sample[:,c,:,j],want,rtol=2e-12,atol=2e-12,equal_nan=True)
        np.testing.assert_array_equal(sample[:,1,:,0],0.)
        assert data['root_a'][1] == helicity_root
        assert data['anchor_a'] == np.flatnonzero(z<.60)[-1]
        np.testing.assert_array_equal(data['factor_parent_a'][1,1:helicity_root],np.arange(2,helicity_root+1))
    names = ('ratio.npz','ratio_complete.json','matrix.npz','candidate_registry.csv','candidate_fits.csv')
    raw.store_json(receipt,dict(inputs=hashes,artifacts={name:raw.sha((out/name).read_bytes()) for name in names},
                               candidate_npz={p.name:raw.sha(p.read_bytes()) for p in sorted(out.glob('fit_*.npz'))},
                               code_sha256=raw.sha(Path(__file__).read_bytes())))
    print('COMPLETE',label,index,flush=True)


if __name__ == '__main__':
    parent.fit.engine = fit_engine
    task = int(sys.argv[1])
    label, index = LABELS[task//9], task%9
    directory = ROOT/label/f'flow{index:02d}'
    directory.mkdir(exist_ok=True)
    with (directory/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run_flow(label,index,directory)
