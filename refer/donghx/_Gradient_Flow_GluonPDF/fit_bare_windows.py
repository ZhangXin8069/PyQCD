"""Fit absolute gluon amplitudes with channel- and momentum-specific time windows."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PZ0 = WORK / 'gluon_gf_Pz0_sumdiff_starts_four_ensembles_20261216'
BOOSTED = WORK / 'gluon_gf_Pz_gt0_sumdiff_starts_four_ensembles_20261216'
sys.path.insert(0, str(PZ0))
from build_signals import CUT, ENSEMBLES, SIGNS, SOURCE, make_pz0_ratios, producer, select
from build_signals import checked, digest, read_json, write_json
from fit_sumdiff import ENGINE, SETTINGS, read_engine, write_table
from fit_window import shrinkage_covariance

WINDOWS = {('TU', False): (1.1, 1.5), ('TU', True): (.8, 1.1),
           ('TH', False): (1., 1.4), ('TH', True): (.7, 1.)}
NAMES = ('TU', 'TH')
MOMENTA = producer.MOMENTA
ANCHOR = .6
HBARC = .1973269804
ROOT_FIELDS = ('parameters', 'parameters_boot', 'parameters_sd', 'chi2', 'dof', 'Q',
               'quality_accepted', 'replica_quality', 'whitening', 'raw_covariance',
               'linear_operator', 'shrinkage', 'chi2_boot', 'Q_boot')


def eligible(times, a, window):
    t = times * a
    return (t > window[0]) & (t < window[1])


def load_starts(label, i, manifests, inputs, z, point, provenance):
    result = []
    for base, manifest, name in zip((PZ0, BOOSTED), manifests,
            (f'flow{i:02d}_starts.npz', f'flow{i:02d}.npz'), strict=True):
        path = base / label / name
        checked(path, manifest['outputs_sha256'][name], provenance)
        with np.load(path, allow_pickle=False) as data:
            assert data['bootstrap_sha256'] == inputs['bootstrap.npz']
            assert data['cut'] == CUT and data['rf_fm'] == point['rf_fm']
            np.testing.assert_array_equal(data['tseps'], manifest['tseps'])
            np.testing.assert_array_equal(data['root_fm'], z)
            np.testing.assert_array_equal(data['differences'], np.diff(data['sums'], axis=-1))
            if base == BOOSTED:
                np.testing.assert_array_equal(data['momenta'], MOMENTA[1:])
            result.append(dict(differences=data['differences'], tseps=data['tseps']))
    return result


def load_short(folder, i, plan, inputs, provenance):
    folder = folder / f'flow{i:02d}'
    path = folder / 'ratio.npz'
    receipt = read_json(folder / 'complete.json')
    assert receipt['inputs'] == inputs
    checked(path, receipt['artifacts']['ratio.npz'], provenance)
    with np.load(path, allow_pickle=False) as data:
        assert data['estimator'] == producer.ESTIMATOR
        assert tuple(data['axes']) == ('central_plus_boot', 'channel', 'momentum', 'z', 'T', 'insertion')
        assert tuple(data['channels']) == producer.CHANNELS
        assert data['bootstrap_sha256'] == inputs['bootstrap.npz']
        assert data['input_manifest_sha256'] == inputs['input_manifest.json']
        assert data['rf_fm'] == plan['points'][i]['rf_fm']
        np.testing.assert_array_equal(data['tseps'], plan['tseps'])
        np.testing.assert_array_equal(data['momenta'], MOMENTA)
        np.testing.assert_array_equal(data['z_fm'], np.asarray(plan['z_a']) * plan['a_fm'])
        ratio, valid = data['ratio'], data['valid_nd_mask']
    assert ratio.shape == (plan['nboot'] + 1, 2, len(MOMENTA), len(plan['z_a']), *valid.shape)
    return ratio, valid


def root_values(engine, starts, zero, short, zero_times, short_times, roots, c, p, times, a, nconf):
    source = starts[int(p > 0)]
    locations = np.searchsorted(source['tseps'], times[:-1])
    np.testing.assert_array_equal(source['tseps'][locations], times[:-1])
    np.testing.assert_array_equal(source['tseps'][locations+1], times[1:])
    diff = source['differences']
    observed = (diff[:, c] if not p else diff[:, c, p-1])[:, locations]
    signal = zero if not p else short
    available = zero_times if not p else short_times
    pos = np.searchsorted(available, times)
    root = signal[:, c, 0 if not p else p, roots[c], pos, :]
    ins = np.arange(root.shape[-1])
    keep = (ins >= CUT) & (ins <= times[:, None] - CUT)
    summed = np.where(keep, root * SIGNS[c], 0.).sum(axis=-1)
    np.testing.assert_allclose(np.diff(summed, axis=-1), observed, rtol=3e-9, atol=3e-10)
    assert len(times) >= 3
    root_fit = engine.fit_constant(observed[0], observed[1:], 1, nconf)
    assert root_fit['numerically_identifiable'] and root_fit['dof'] == len(times) - 2
    return root_fit, observed


def fit_edge(engine, numerator, denominator, registry, masks, common, nconf, stable_c2):
    nboot = len(numerator) - 1
    quotient = np.full_like(numerator, np.nan)
    np.divide(numerator, denominator, out=quotient, where=(denominator != 0) & common)
    dat = denominator[1:, common]
    spread = dat.std(axis=0, ddof=1)
    med = np.median(abs(dat), axis=0)
    weak_z = (abs(dat.mean(axis=0)) < 3*spread) | (np.quantile(abs(dat), .01, axis=0) < .05*med)
    fits, weak, weak_c2 = [], [], []
    for row, mask in zip(registry, masks):
        size = row['nobs']
        y = quotient[:, mask]
        if size < 2:
            fit = engine.unavailable(nboot, 1, size, row['status'])
        elif not np.isfinite(y).all():
            fit = engine.unavailable(nboot, 1, size, 'nonfinite_quotient')
        else:
            fit = engine.fit_constant(y[0], y[1:], 1, nconf)
        penalty = 2*(1 + int(common.sum()) - size)
        fit.update(AIC=fit['chi2']+penalty, AIC_boot=fit['chi2_boot']+penalty)
        fits.append(fit)
        weak.append(bool(weak_z[mask[common]].any()))
        weak_c2.append(bool((mask.any(axis=1) & ~stable_c2).any()))
    result = engine.select(fits)
    weights = np.vstack((result['candidate_weight'], result['candidate_weight_boot']))
    vals = np.r_[result['M_selected'], result['M_boot_selected'][:, 0]]
    np.testing.assert_allclose(weights.sum(axis=1), np.isfinite(vals), atol=2e-12)
    selected = weights.argmax(axis=1)
    return result, vals, weights, np.asarray(weak)[selected], np.asarray(weak_c2)[selected], fits, weak, weak_c2


def data_quality(folder, inputs, short_times, plan, zero_inputs, zero_times, provenance):
    path = folder / 'c2_selected.npz'
    checked(path, inputs[path.name], provenance)
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['tseps'], short_times)
        branches = data['branches'].tolist()
        c2_short = data['c2'][:, :, 0].real.mean(axis=-1)
        short_weights = data['weights']
    c2, zero_branches, zero_weights = zero_inputs
    np.testing.assert_array_equal(short_weights, zero_weights.real)
    result = {}
    for n in MOMENTA:
        ensemble_times = zero_times if not n else short_times
        names = plan['slots'][str(n)]['keys']
        if n:
            den = short_weights @ c2_short[:, [branches.index(b) for b in names]].reshape(plan['nconf'], -1)
        else:
            assert names == zero_branches
            den = short_weights @ c2[:, :, 0].real.mean(axis=-1).reshape(plan['nconf'], -1)
        den = den.reshape(len(short_weights), len(names), len(ensemble_times))
        sd = den[1:].std(axis=0, ddof=1)
        snr = np.divide(abs(den[1:].mean(axis=0)), sd, out=np.full_like(sd, np.inf), where=sd > 0)
        result[n] = (snr.min(axis=0), (np.sign(den[1:]) != np.sign(den[0])).mean(axis=0).max(axis=0))
    return result


def fit_flow(label, index, plan, fs, engine, zero_inputs, zero_times, c2_quality, inputs, manifests, out):
    provenance = {}
    point = plan['points'][index]
    a = plan['a_fm']
    z_a = np.asarray(plan['z_a'])
    z = z_a * a
    roots = np.array([0, np.argmin(abs(z-.2))])
    anchor = int(np.flatnonzero(z < ANCHOR)[-1])
    short, short_valid = load_short(fs, index, plan, inputs, provenance)
    short_times = np.asarray(plan['tseps'])
    zero, zero_valid = make_pz0_ratios(producer.read_operators(plan, point), *zero_inputs, zero_times)
    zeros_overlap, short_i, zero_i = np.intersect1d(short_times, zero_times, return_indices=True)
    assert len(zeros_overlap)
    for si, zi in zip(short_i, zero_i):
        use = short_valid[si]
        np.testing.assert_allclose(zero[:, :, 0, :, zi, :len(use)][..., use],
                                   short[:, :, 0, :, si, :][..., use], rtol=3e-9, atol=3e-10)
    starts = load_starts(label, index, manifests, inputs, z[roots], point, provenance)
    shape = short.shape[:4]
    assert zero.shape[:3] == (shape[0], 2, 1)
    matrix = np.full(shape, np.nan)
    factors = np.full_like(matrix, np.nan)
    quality = np.zeros(shape, bool)
    weak_path = np.zeros(shape, bool)
    weak_c2_path = np.zeros(shape, bool)
    edge_bad = np.zeros(shape, bool)
    fallback = np.full(shape, -2, int)
    matrix[:, 1, :, 0] = 0.
    parents = np.full(shape[1:], -2, int)
    rows, root_rows, registries, candidates = [], [], [], []
    saved = {}
    for c, channel in enumerate(NAMES):
        for p, n in enumerate(MOMENTA):
            times_all = zero_times if not p else short_times
            valid_all = zero_valid if not p else short_valid
            domain = eligible(times_all, a, WINDOWS[channel, bool(p)])
            times = times_all[domain]
            assert len(times) >= 3 and np.all(np.diff(times) == 1)
            valid = valid_all[domain]
            data = (zero[:, c, 0] if not p else short[:, c, p])[:, :, domain]
            assert np.isfinite(data[..., valid]).all() and np.isnan(data[..., ~valid]).all()
            registry, masks, common = producer.fit.windows(times, valid)
            assert len(registry) == 3*len(times)*(len(times)+1)//2
            ncommon = int(common.sum())
            prefix = dict(ensemble=label, rf_fm=point['rf_fm'], channel=channel, n_z=n,
                          Pz_GeV=2*np.pi*HBARC*n/(plan['ls']*a))
            for k, row in enumerate(registry):
                registries.append(dict(**prefix, candidate=k, omit=ncommon-row['nobs'], **row))
            snr, flip = (value[domain] for value in c2_quality[n])
            stable_c2 = snr >= 3.
            root_fit, root_signal = root_values(engine, starts, zero, short, zero_times, short_times,
                                                roots, c, p, times, a, plan['nconf'])
            root = roots[c]
            key = f'{channel}_n{n}'
            saved[f'{key}_times'] = times
            saved[f'{key}_difference'] = root_signal
            saved[f'{key}_aic_weights'] = all_weights = np.zeros((shape[0], len(z), len(registry)), np.float32)
            for field in ROOT_FIELDS:
                saved[f'{key}_root_{field}'] = root_fit[field]
            matrix[:, c, p, root] = np.r_[root_fit['parameters'], root_fit['parameters_boot'][:, 0]]
            factors[:, c, p, root] = matrix[:, c, p, root]
            quality[:, c, p, root] = np.r_[root_fit['quality_accepted'], root_fit['replica_quality']]
            weak_c2_path[:, c, p, root] = (~stable_c2).any()
            root_rows.append(dict(**prefix, z_a=root, z_fm=z[root], first_T_fm=times[0]*a,
                last_T_fm=times[-1]*a, first_T_a=times[0], last_T_a=times[-1], ndiff=len(times)-1, cut=CUT,
                M=root_fit['parameters'][0], sd=root_fit['parameters_sd'][0], chi2=root_fit['chi2'],
                dof=root_fit['dof'], Q=root_fit['Q'], fit_pass=root_fit['quality_accepted'],
                replica_pass_fraction=root_fit['replica_quality'].mean(), min_C2_snr=snr.min(),
                max_C2_sign_crossing=flip.max(), weak_C2=(~stable_c2).any()))
            for j, parent in producer.fit.reconstruction_order(c, len(z), root, anchor):
                parents[c, p, j] = parent
                if parent < 0:
                    continue
                fit, vals, weights, weak, weak_c2, fits, weak_candidates, weak_c2_candidates = fit_edge(
                    engine, data[:, j], data[:, parent], registry, masks, common, plan['nconf'], stable_c2)
                all_weights[:, j] = weights
                factors[:, c, p, j] = vals
                passed = np.r_[fit['quality_accepted'], fit['replica_quality']]
                fallback[:, c, p, j] = np.r_[fit['fallback_candidate_index'], fit['replica_fallback_candidate_index']]
                matrix[:, c, p, j] = matrix[:, c, p, parent]*vals
                quality[:, c, p, j] = quality[:, c, p, parent] & passed
                weak_path[:, c, p, j] = weak_path[:, c, p, parent] | weak
                weak_c2_path[:, c, p, j] = weak_c2_path[:, c, p, parent] | weak_c2
                edge_bad[:, c, p, j] = edge_bad[:, c, p, parent] | ~passed
                for k, part in enumerate(fits):
                    candidates.append(dict(**prefix, z_a=j, parent=parent, candidate=k, chi2=part['chi2'],
                        dof=part['dof'], Q=part['Q'], pass_fit=part['quality_accepted'], AIC=part['AIC'],
                        sample_rank=part['sample_rank'], effective_rank=part['effective_rank'],
                        shrinkage=part.get('shrinkage', np.nan), retained_condition=part.get('retained_condition', np.nan),
                        candidate_sd=fit['candidate_statistical_error'][k,0],
                        central_weight=weights[0,k], mean_bootstrap_weight=weights[1:,k].mean(),
                        weak_denominator=weak_candidates[k], weak_C2=weak_c2_candidates[k],
                        unavailable_reason=part['unavailable_reason']))
    exact = np.zeros(shape[1:], bool)
    exact[1, :, 0] = True
    std = matrix[1:].std(axis=0, ddof=1)
    for c, p, j in np.ndindex(shape[1:]):
        flag = 'exact_odd_zero' if exact[c,p,j] else ('unavailable' if not np.isfinite(matrix[:,c,p,j]).all()
                else 'accepted' if quality[0,c,p,j] else 'finite_diagnostic')
        rows.append(dict(ensemble=label, rf_fm=point['rf_fm'], channel=NAMES[c], n_z=MOMENTA[p],
            z_a=j, z_fm=z[j], parent_z_a=parents[c,p,j], M=matrix[0,c,p,j], sd=std[c,p,j],
            status=flag, weak_denominator=weak_path[0,c,p,j], weak_C2=weak_c2_path[0,c,p,j],
            edge_fallback=edge_bad[0,c,p,j], replica_diagnostic_fraction=0. if exact[c,p,j]
            else (~quality[1:,c,p,j]).mean()))
    fields = dict(M_selected=matrix[0], M_boot_selected=matrix[1:], M_bootstrap_sd=std,
        M_quality=np.where(quality[0] | exact, matrix[0], np.nan),
        M_boot_quality=np.where(quality[1:] | exact, matrix[1:], np.nan),
        quality_accepted=quality[0], quality_boot=quality[1:], factors=factors,
        weak_denominator=weak_path, weak_C2=weak_c2_path, edge_fallback=edge_bad,
        edge_fallback_candidate_index=fallback, exact_odd_zero=exact, factor_parent_a=parents,
        z_a=z_a, z_fm=z, rf_fm=point['rf_fm'], root_a=roots, anchor_a=anchor, anchor_fm=z[anchor],
        momenta=MOMENTA, Pz_GeV=2*np.pi*HBARC*np.asarray(MOMENTA)/(plan['ls']*a),
        channels=producer.CHANNELS, overall_sign=SIGNS, local_normalization=False,
        bootstrap_sha256=inputs['bootstrap.npz'])
    files = []
    for name, payload in (('matrix.npz', fields), ('fits.npz', saved)):
        path = out / name
        tmp = path.with_suffix('.partial.npz')
        np.savez_compressed(tmp, **payload)
        tmp.replace(path)
        files.append(path)
    for name, data in (('matrix_elements.csv', rows), ('starts.csv', root_rows),
                       ('candidate_windows.csv', registries), ('candidate_fits.csv', candidates)):
        path = out / name
        write_table(path, data)
        files.append(path)
    write_json(out / 'complete.json', dict(code_sha256=digest(Path(__file__)), bootstrap_sha256=inputs['bootstrap.npz'],
        inputs_sha256=provenance, outputs_sha256={p.name: digest(p) for p in files}))
    print(label, index, f'rf={point["rf_fm"]:.5f}', 'roots passing',
          sum(r['fit_pass'] for r in root_rows), 'of', len(root_rows),
          'matrix points passing', int(quality[0].sum()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ensemble', choices=ENSEMBLES)
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--last', type=int, default=9)
    args = parser.parse_args()
    label = args.ensemble
    fs = SOURCE / label
    out = ROOT / label
    out.mkdir(exist_ok=True)
    provenance = {}
    inputs = read_json(fs / 'inputs_complete.json')
    for name in ('bootstrap.npz', 'input_manifest.json'):
        checked(fs / name, inputs[name], provenance)
    plan = read_json(fs / 'input_manifest.json')
    checked(Path(producer.__file__), plan['code_sha256']['run.py'], provenance)
    checked(ENGINE, plan['engine_sha256'], provenance)
    assert plan['fit_settings'] == SETTINGS and label == plan['ensemble']
    manifests = []
    for folder in (PZ0, BOOSTED):
        path = folder / label / 'manifest.json'
        provenance[str(path)] = digest(path)
        manifest = read_json(path)
        assert manifest['bootstrap_sha256'] == inputs['bootstrap.npz'] and manifest['cut'] == CUT
        assert tuple(manifest['overall_sign']) == SIGNS
        manifests.append(manifest)
    with np.load(fs / 'bootstrap.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['confs'], [row['conf'] for row in plan['rows']])
        indices = data['boot_indices']
        assert indices.shape == (plan['nboot'], plan['nconf'])
        assert np.all((indices >= 0) & (indices < plan['nconf']))
    available = np.asarray(manifests[0]['tseps'])
    # Keep every separation required by the rest windows and at least one archived overlap.
    first_rest = min(available[eligible(available, plan['a_fm'], WINDOWS[ch,False])][0]
                     for ch in NAMES)
    zero_times = available[available >= min(first_rest, plan['tseps'][-1])]
    for ch in NAMES:
        np.testing.assert_array_equal(available[eligible(available, plan['a_fm'], WINDOWS[ch,False])],
                                     zero_times[eligible(zero_times, plan['a_fm'], WINDOWS[ch,False])])
    zero_inputs = select(plan, zero_times, indices)
    c2 = data_quality(fs, inputs, plan['tseps'], plan, zero_inputs, zero_times, provenance)
    engine = read_engine()
    engine.covariance = shrinkage_covariance
    for i in range(args.first, args.last):
        directory = out / f'flow{i:02d}'
        directory.mkdir(exist_ok=True)
        receipt = directory / 'complete.json'
        if receipt.exists():
            saved = read_json(receipt)
            assert saved['bootstrap_sha256'] == inputs['bootstrap.npz']
            assert saved['code_sha256'] == digest(Path(__file__))
            for name, h in saved['outputs_sha256'].items():
                checked(directory / name, h, provenance)
            continue
        fit_flow(label, i, plan, fs, engine, zero_inputs, zero_times, c2, inputs, manifests, directory)
    if all((out / f'flow{i:02d}/complete.json').exists() for i in range(len(plan['points']))):
        flow_receipts = [out / f'flow{i:02d}/complete.json' for i in range(len(plan['points']))]
        write_json(out / 'manifest.json', dict(ensemble=label, nboot=plan['nboot'], nconf=plan['nconf'],
            windows_fm={f'{ch}_{"boosted" if p else "rest"}': window for (ch,p), window in WINDOWS.items()},
            a_fm=plan['a_fm'], cut=CUT, edge_cuts=[2,3,4], anchor_threshold_fm=ANCHOR,
            bootstrap_sha256=inputs['bootstrap.npz'], overall_sign=SIGNS, fit_settings=SETTINGS,
            local_normalization=False, weak_denominator_policy='diagnostics retained independently of fit gates',
            inputs_sha256=provenance, receipts_sha256={str(p.relative_to(out)):digest(p) for p in flow_receipts}))


if __name__ == '__main__':
    main()
