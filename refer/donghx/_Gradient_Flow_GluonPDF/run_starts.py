"""Extend the paired, fixed-cut C24P29 start fit by one source–sink separation."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'gluon_gf_C24P29_sumdiff_start_anchor070_20261215'
RATIO = ROOT.parent / 'gluon_gf_TU_TH_anchor060_T0p7_1p1_20261206/C24P29'
sys.path.insert(0, str(OLD))
from fit_sumdiff import CUT, MOMENTA, NAMES, SETTINGS, SIGNS, checked, digest, read_engine
from fit_sumdiff import read_json, write_json, write_table

PRODUCER = ROOT.parent / 'gluon_gf_TU_TH_four_ensembles_boot2000_20261204'
sys.path.insert(0, str(PRODUCER))
import run as producer

T_RANGE = (.7, 1.2)


def read_c2(plan, extension):
    branches = [key for p in MOMENTA for key in plan['slots'][str(p)]['keys']]
    keys = [[row['c2'][branch] for branch in branches] for row in plan['rows']]
    files = {}
    for row in plan['rows']:
        for branch in branches:
            for path, expected in zip(row['c2'][branch], row['c2_sha256'][branch], strict=True):
                assert files.setdefault(path, expected) == expected
    t_source = np.arange(plan['nt'])
    t_sink = (extension[:, None] + t_source) % plan['nt']

    def read(item):
        path, expected = item
        blob = Path(path).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == expected, path
        data = np.load(BytesIO(blob), allow_pickle=False).squeeze()
        assert data.shape == (plan['nt'],) * 2 and data.dtype.kind == 'c', path
        return data[t_sink, t_source]

    with ThreadPoolExecutor(max_workers=12) as pool:
        selected = dict(zip(files, pool.map(read, files.items()), strict=True))
    c2 = np.array([[[selected[path] for path in pair] for pair in row] for row in keys])
    assert np.isfinite(c2).all()
    with np.load(RATIO / 'c2_selected.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['tseps'], plan['tseps'])
        np.testing.assert_array_equal(data['branches'], branches)
        np.testing.assert_array_equal(c2[..., 0, :], data['c2'][..., -1, :])
        weights = data['weights']
    with np.load(RATIO / 'bootstrap.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['confs'], [row['conf'] for row in plan['rows']])
        indices = data['boot_indices']
        assert indices.shape == (plan['nboot'], plan['nconf'])
        assert np.all((indices >= 0) & (indices < plan['nconf']))
    n = plan['nconf']
    np.testing.assert_array_equal(weights, np.vstack((np.full(n, 1. / n),
        [np.bincount(indices_b, minlength=n) / n for indices_b in indices])))
    print(f'Verified {len(files)} C2 files. T/a={extension[0]} agrees exactly with the saved C2.', flush=True)
    return c2, branches, weights.astype(np.complex128)


def fit_flow(index, plan, times, extension, c2, branches, weights, engine, source, provenance):
    folder = f'flow{index:02d}'
    old_path = OLD / folder / 'starts.npz'
    checked(old_path, source['outputs_sha256'][f'{folder}/starts.npz'], provenance)
    roots = np.array(source['root_a'])
    point = plan['points'][index]
    # The existing ratio code also checks TH at z/a=0, so keep z/a=0,1,2.
    root_plan = dict(plan, z_a=plan['z_a'][:roots.max() + 1])
    ope = producer.read_operators(root_plan, point)
    ratio, valid = producer.make_ratios(ope, c2, branches, weights, extension)
    insertions = np.arange(valid.shape[-1])
    mask = (insertions >= CUT) & (insertions <= extension[:, None] - CUT)
    assert np.all(valid[mask])
    np.testing.assert_array_equal(mask.sum(1), extension - 2 * CUT + 1)
    signal = np.stack([sign * ratio[:, c, :, z] for c, (sign, z) in enumerate(zip(SIGNS, roots))], axis=1)
    last_sums = np.where(mask, signal, 0.).sum(axis=-1)
    with np.load(old_path, allow_pickle=False) as old:
        np.testing.assert_array_equal(old['tseps'], times[:-1])
        np.testing.assert_array_equal(old['momenta'], MOMENTA)
        np.testing.assert_array_equal(old['root_a'], roots)
        assert old['bootstrap_sha256'] == source['outputs_sha256']['bootstrap.npz']
        assert old['cut'] == CUT and old['rf_fm'] == point['rf_fm']
        np.testing.assert_allclose(last_sums[..., 0], old['sumratio'][..., -1], rtol=2e-9, atol=2e-10)
        sums = np.concatenate((old['sumratio'], last_sums[..., -1:]), axis=-1)
        old_fit = {key: old[key] for key in ('parameters', 'parameters_boot', 'parameters_sd', 'chi2_dof', 'Q')}
        differences = np.diff(sums, axis=-1)
        np.testing.assert_array_equal(differences[..., :-1], old['difference'])

    a = plan['a_fm']
    difference_times = times[:-1] * a
    reference = int(np.argmin(abs(difference_times - .8)))
    rows, fits = [], []
    for c, channel in enumerate(NAMES):
        channel_fits = []
        for p, n in enumerate(MOMENTA):
            data = differences[:, c, p]
            fit = engine.fit_constant(data[0], data[1:], 1, plan['nconf'])
            assert fit['numerically_identifiable'] and fit['dof'] == data.shape[-1] - 1
            np.testing.assert_allclose(fit['parameters_boot'], data[1:] @ fit['linear_operator'].T)
            errors = data[1:].std(axis=0, ddof=1)
            y_ref, sigma = data[0, reference], errors[reference]
            assert sigma > 0
            delta = fit['parameters'][0] - old_fit['parameters'][c, p, 0]
            delta_boot = fit['parameters_boot'][:, 0] - old_fit['parameters_boot'][c, p, :, 0]
            rows.append(dict(rf_fm=point['rf_fm'], channel=channel, n_z=n, root_fm=roots[c] * a,
                M=fit['parameters'][0], sd=fit['parameters_sd'][0], chi2=fit['chi2'], dof=fit['dof'],
                chi2_dof=fit['chi2_dof'], Q=fit['Q'], pass_fit=fit['quality_accepted'],
                old_M=old_fit['parameters'][c, p, 0], old_sd=old_fit['parameters_sd'][c, p, 0],
                old_chi2_dof=old_fit['chi2_dof'][c, p], delta=delta, paired_delta_sd=delta_boot.std(ddof=1),
                axis_reference_T_fm=difference_times[reference], y_min=y_ref-5*sigma, y_max=y_ref+5*sigma,
                last_D=data[0, -1], last_D_sd=errors[-1]))
            channel_fits.append(fit)
        fits.append(channel_fits)
    fields = ('parameters', 'parameters_boot', 'parameters_sd', 'chi2', 'dof', 'Q', 'chi2_dof',
              'quality_accepted', 'replica_quality', 'linear_operator', 'whitening',
              'raw_covariance', 'shrinkage', 'effective_rank', 'chi2_boot', 'Q_boot')
    arrays = {key: np.array([[fit[key] for fit in channel] for channel in fits]) for key in fields}
    path = ROOT / f'{folder}_starts.npz'
    np.savez_compressed(path, **arrays, sumratio=sums, difference=differences, tseps=times,
                        a_fm=a, rf_fm=point['rf_fm'], root_fm=roots*a, cut=CUT,
                        momenta=MOMENTA, channels=NAMES, overall_sign=SIGNS,
                        axis_reference_index=reference, bootstrap_sha256=source['outputs_sha256']['bootstrap.npz'])
    print(f'r_f={point["rf_fm"]:.5f} fm, accepted TU/TH {arrays["quality_accepted"].sum(axis=1).tolist()}', flush=True)
    return path, rows


def main():
    provenance = {}
    inputs = read_json(RATIO / 'inputs_complete.json')
    for name, expected in inputs.items():
        checked(RATIO / name, expected, provenance)
    checked(OLD / 'fit_manifest.json', read_json(OLD / 'complete.json')['fit_manifest_sha256'], provenance)
    source = read_json(OLD / 'fit_manifest.json')
    assert source['outputs_sha256']['bootstrap.npz'] == inputs['bootstrap.npz']
    plan = read_json(RATIO / 'input_manifest.json')
    checked(PRODUCER / 'run.py', plan['code_sha256']['run.py'], provenance)
    checked(Path(plan['operator_note']), plan['operator_note_sha256'], provenance)
    assert source['overall_sign'] == list(SIGNS) and source['start_cut'] == CUT
    assert plan['fit_settings'] == SETTINGS and plan['estimator'] == producer.ESTIMATOR == source['estimator']
    times = np.arange(1, plan['nt'])
    times = times[(T_RANGE[0] < times * plan['a_fm']) & (times * plan['a_fm'] < T_RANGE[1])]
    np.testing.assert_array_equal(times[:-1], plan['tseps'])
    extension = times[-2:]
    c2, branches, weights = read_c2(plan, extension)
    paths, rows = [], []
    engine = read_engine()
    for index in range(len(plan['points'])):
        path, flow_rows = fit_flow(index, plan, times, extension, c2, branches, weights, engine, source, provenance)
        paths.append(path)
        rows.extend(flow_rows)
    assert len(rows) == len(plan['points']) * len(NAMES) * len(MOMENTA)
    table = ROOT / 'start_fits.csv'
    write_table(table, rows)
    write_json(ROOT / 'fit_manifest.json', dict(ensemble='C24P29', a_fm=plan['a_fm'],
        nconf=plan['nconf'], nboot=plan['nboot'], momenta=MOMENTA, channels=NAMES,
        physical_T_open_fm=T_RANGE, tseps=times.tolist(), start_cut=CUT, overall_sign=SIGNS,
        roots_a=source['root_a'], difference_lower_T_a=times[:-1].tolist(), fit_settings=SETTINGS,
        plot_axis='D(T_near) +/- 5 bootstrap SD[D(T_near)], T_near closest to 0.8 fm',
        model='correlated constant fit of forward sumratio differences, full T window',
        inputs_sha256=provenance, bootstrap_sha256=inputs['bootstrap.npz'],
        outputs_sha256={path.name: digest(path) for path in [*paths, table]}))


if __name__ == '__main__':
    main()
