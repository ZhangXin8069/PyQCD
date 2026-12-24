"""Build boosted TU and TH start signals using the archived gluon estimator."""
import argparse
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'gluon_gf_Pz0_sumdiff_starts_four_ensembles_20261216'
sys.path.insert(0, str(PRIOR))
from build_signals import CUT, ENSEMBLES, SIGNS, SOURCE, WINDOW, producer, select
from build_signals import checked, digest, read_json, write_json

MOMENTA = tuple(n for n in producer.MOMENTA if n > 0)
make_ratios = FunctionType(producer.make_ratios.__code__,
                           dict(producer.make_ratios.__globals__, MOMENTA=MOMENTA))
HBARC = .1973269804


def build(label):
    folder = SOURCE / label
    out = ROOT / label
    out.mkdir(exist_ok=True)
    provenance = {}
    inputs = read_json(folder / 'inputs_complete.json')
    for name in ('input_manifest.json', 'bootstrap.npz'):
        checked(folder / name, inputs[name], provenance)
    plan = read_json(folder / 'input_manifest.json')
    checked(Path(producer.__file__), plan['code_sha256']['run.py'], provenance)
    assert label == plan['ensemble'] and plan['estimator'] == producer.ESTIMATOR
    a = plan['a_fm']
    z = np.array(plan['z_a']) * a
    roots = np.array([0, np.argmin(abs(z - .2))])
    times = np.arange(2*CUT, plan['nt'])
    times = times[(times*a > WINDOW[0]) & (times*a < WINDOW[1])]
    branches = [branch for n in MOMENTA for branch in plan['slots'][str(n)]['keys']]
    with np.load(folder / 'bootstrap.npz', allow_pickle=False) as boot:
        np.testing.assert_array_equal(boot['confs'], [row['conf'] for row in plan['rows']])
        indices = boot['boot_indices']
        assert indices.shape == (plan['nboot'], plan['nconf'])
        assert np.all((0 <= indices) & (indices < plan['nconf']))
    # The existing reader takes branch names from slots['0']; preserve their actual labels.
    c2, names, weights = select(dict(plan, slots={'0': {'keys': branches}}), times, indices)
    direction_c2 = c2[:, :, 0].real.mean(axis=-1)
    c2_boot = np.einsum('bc,cnt->bnt', weights.real, direction_c2, optimize=True)
    c2_stats = dict(branches=branches, mean=c2_boot[1:].mean(axis=0),
                    sd=c2_boot[1:].std(axis=0, ddof=1),
                    sign_crossing=(np.sign(c2_boot[1:]) != np.sign(c2_boot[0])).mean(axis=0))

    products = {}
    root_plan = dict(plan, z_a=plan['z_a'][:roots.max()+1])
    for i, point in enumerate(plan['points']):
        path = out / f'flow{i:02d}.npz'
        if path.exists() and i != 1:
            with np.load(path, allow_pickle=False) as data:
                assert data['rf_fm'] == point['rf_fm'] and data['cut'] == CUT
                assert data['bootstrap_sha256'] == inputs['bootstrap.npz']
                np.testing.assert_array_equal(data['tseps'], times)
                np.testing.assert_array_equal(data['root_a'], roots)
                np.testing.assert_array_equal(data['momenta'], MOMENTA)
                np.testing.assert_array_equal(data['differences'], np.diff(data['sums'], axis=-1))
                assert np.isfinite(data['sums']).all()
            products[path.name] = digest(path)
            continue
        ope = producer.read_operators(root_plan, point)[:, :, :, roots, :]
        ratio, valid = make_ratios(ope, c2, names, weights, times)
        signal = np.stack([sign*ratio[:, c, :, c] for c, sign in enumerate(SIGNS)], axis=1)
        ins = np.arange(valid.shape[1])
        mask = (ins >= CUT) & (ins <= times[:, None] - CUT)
        assert valid[mask].all()
        np.testing.assert_array_equal(mask.sum(1), times-2*CUT+1)
        sums = np.where(mask, signal, 0.).sum(axis=-1)
        if i == 1:
            orig = folder / f'flow{i:02d}' / 'ratio.npz'
            receipt = read_json(orig.parent / 'complete.json')
            assert receipt['inputs'] == inputs
            checked(orig, receipt['artifacts']['ratio.npz'], provenance)
            with np.load(orig, allow_pickle=False) as data:
                assert data['rf_fm'] == point['rf_fm'] and data['bootstrap_sha256'] == inputs['bootstrap.npz']
                assert data['input_manifest_sha256'] == inputs['input_manifest.json']
                assert tuple(data['axes']) == ('central_plus_boot','channel','momentum','z','T','insertion')
                assert tuple(data['channels']) == producer.CHANNELS and data['estimator'] == producer.ESTIMATOR
                p = np.searchsorted(data['momenta'], MOMENTA)
                saved = np.take(data['ratio'], p, axis=2)
                ref = np.stack([sign*saved[:, c, :, roots[c]] for c, sign in enumerate(SIGNS)], axis=1)
                t = np.searchsorted(times, data['tseps'])
                np.testing.assert_array_equal(times[t], data['tseps'])
                m = data['valid_nd_mask']
                np.testing.assert_allclose(signal[..., t, :m.shape[1]][..., m], ref[..., m],
                                           rtol=3e-9, atol=3e-10)
        assert sums.shape == (len(indices)+1, 2, len(MOMENTA), len(times))
        assert np.isfinite(sums).all()
        pending = path.with_suffix('.partial.npz')
        np.savez_compressed(pending, sums=sums, differences=np.diff(sums, axis=-1), tseps=times,
                            root_a=roots, root_fm=z[roots], rf_fm=point['rf_fm'], momenta=MOMENTA,
                            cut=CUT, bootstrap_sha256=inputs['bootstrap.npz'])
        pending.replace(path)
        products[path.name] = digest(path)
        print(label, f'r_f={point["rf_fm"]:.5f} fm', flush=True)
    diag = out / 'c2_diagnostics.npz'
    np.savez_compressed(diag, **c2_stats, tseps=times)
    products[diag.name] = digest(diag)
    write_json(out / 'manifest.json', dict(ensemble=label, a_fm=a, nconf=plan['nconf'], nboot=plan['nboot'],
        estimator=producer.ESTIMATOR, overall_sign=list(SIGNS), cut=CUT, window_fm=WINDOW,
        tseps=times.tolist(), roots_fm=z[roots].tolist(), momenta=MOMENTA,
        pz_gev=(2*np.pi*HBARC*np.array(MOMENTA)/(a*plan['ls'])).tolist(),
        bootstrap_sha256=inputs['bootstrap.npz'], inputs_sha256=provenance,
        code_sha256=digest(Path(__file__)), outputs_sha256=products))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ensemble', choices=ENSEMBLES)
    build(parser.parse_args().ensemble)
