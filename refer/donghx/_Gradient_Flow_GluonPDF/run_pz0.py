"""Fit the extended C24P29 zero-momentum sumratio differences."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'gluon_gf_C24P29_sumdiff_start_T0p7_1p2_20261216'
sys.path.insert(0, str(PREVIOUS))
from run_starts import CUT, NAMES, RATIO, SIGNS, checked, digest, producer, read_engine
from run_starts import read_json, write_json, write_table

T_RANGE = (.7, 1.5)
# Use the production estimator with the momentum axis restricted to this study.
make_pz0_ratios = FunctionType(producer.make_ratios.__code__,
    dict(producer.make_ratios.__globals__, MOMENTA=(0,)))


def select_c2(plan, times, bootstrap_hash):
    branches = plan['slots']['0']['keys']
    old_branches = [key for p in producer.MOMENTA for key in plan['slots'][str(p)]['keys']]
    positions = [old_branches.index(branch) for branch in branches]
    sources = np.arange(plan['nt'])
    sinks = (times[:, None] + sources) % plan['nt']

    def read_row(row):
        blocks = []
        for branch in branches:
            pair = []
            for name, expected in zip(row['c2'][branch], row['c2_sha256'][branch], strict=True):
                blob = Path(name).read_bytes()
                assert hashlib.sha256(blob).hexdigest() == expected, name
                c2 = np.load(BytesIO(blob), allow_pickle=False).squeeze()
                assert c2.shape == (plan['nt'],) * 2 and c2.dtype.kind == 'c', name
                pair.append(c2[sinks, sources])
            blocks.append(pair)
        return blocks

    with ThreadPoolExecutor(max_workers=12) as pool:
        c2 = np.array(list(pool.map(read_row, plan['rows'])))
    assert np.isfinite(c2).all()
    with np.load(RATIO / 'c2_selected.npz', allow_pickle=False) as old:
        np.testing.assert_array_equal(old['branches'], old_branches)
        previous_times = old['tseps']
        last = int(np.flatnonzero(previous_times == times[0]).item())
        saved = old['c2'][..., last, :]
        np.testing.assert_array_equal(c2[..., 0, :], np.take(saved, positions, axis=1))
        weights = old['weights']
    assert bootstrap_hash == digest(RATIO / 'bootstrap.npz')
    with np.load(RATIO / 'bootstrap.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['confs'], [row['conf'] for row in plan['rows']])
        indices = archive['boot_indices']
    n = plan['nconf']
    assert indices.shape == (plan['nboot'], n) and np.all((0 <= indices) & (indices < n))
    np.testing.assert_array_equal(weights, np.vstack((np.full(n, 1/n),
        [np.bincount(sample, minlength=n) / n for sample in indices])))
    print(f'Pz=0 C2 verified for {n} configurations and directions {branches}', flush=True)
    return c2, branches, weights.astype(np.complex128)


def fit_flow(index, plan, old_manifest, times, computed_times, c2_inputs, engine, provenance):
    name = f'flow{index:02d}_starts.npz'
    old_path = PREVIOUS / name
    checked(old_path, old_manifest['outputs_sha256'][name], provenance)
    point = plan['points'][index]
    roots = np.array(old_manifest['roots_a'])
    a = plan['a_fm']
    ope = producer.read_operators(dict(plan, z_a=plan['z_a'][:roots.max() + 1]), point)
    c2, branches, weights = c2_inputs
    ratio, valid = make_pz0_ratios(ope, c2, branches, weights, computed_times)
    del ope
    insertion = np.arange(valid.shape[-1])
    mask = (insertion >= CUT) & (insertion <= computed_times[:, None] - CUT)
    assert valid[mask].all()
    np.testing.assert_array_equal(mask.sum(1), computed_times - 2 * CUT + 1)
    signal = np.stack([SIGNS[c] * ratio[:, c, 0, z] for c, z in enumerate(roots)], axis=1)
    extension = np.where(mask, signal, 0.).sum(axis=-1)
    with np.load(old_path, allow_pickle=False) as old:
        overlap = len(old['tseps'])
        np.testing.assert_array_equal(old['tseps'], times[:overlap])
        np.testing.assert_array_equal(old['root_fm'], roots * a)
        assert old['rf_fm'] == point['rf_fm'] and old['cut'] == CUT
        assert old['bootstrap_sha256'] == old_manifest['bootstrap_sha256']
        assert old['momenta'][0] == 0
        np.testing.assert_allclose(extension[:, :, :2], old['sumratio'][:, :, 0, -2:],
                                   rtol=2e-9, atol=2e-10)
        summed = np.concatenate((old['sumratio'][:, :, :1], extension[:, :, None, 2:]), axis=-1)
        differences = np.diff(summed, axis=-1)
        np.testing.assert_array_equal(differences[..., :overlap - 1], old['difference'][:, :, :1])
        old_fit = {key: old[key][:, 0] for key in ('parameters', 'parameters_boot', 'parameters_sd', 'chi2_dof')}
    assert differences.shape == (plan['nboot'] + 1, 2, 1, len(times) - 1)
    assert np.isfinite(differences).all()

    x = times[:-1] * a
    reference = int(np.argmin(abs(x - 1.)))
    rows, points, fits = [], [], []
    for c, channel in enumerate(NAMES):
        d = differences[:, c, 0]
        fit = engine.fit_constant(d[0], d[1:], 1, plan['nconf'])
        assert fit['numerically_identifiable'] and fit['dof'] == len(x) - 1
        weight = fit['linear_operator'][0]
        np.testing.assert_allclose(weight.sum(), 1.)
        np.testing.assert_allclose(fit['parameters_boot'][:, 0], d[1:] @ weight)
        errors = d[1:].std(axis=0, ddof=1)
        assert errors[reference] > 0.
        shift = fit['parameters_boot'][:, 0] - old_fit['parameters_boot'][c, :, 0]
        prefix = dict(rf_fm=point['rf_fm'], channel=channel, n_z=0, root_fm=roots[c] * a)
        rows.append(dict(**prefix, M=fit['parameters'][0], sd=fit['parameters_sd'][0],
            chi2=fit['chi2'], dof=fit['dof'], chi2_dof=fit['chi2_dof'], Q=fit['Q'],
            pass_fit=fit['quality_accepted'], old_M=old_fit['parameters'][c, 0],
            old_sd=old_fit['parameters_sd'][c, 0], old_chi2_dof=old_fit['chi2_dof'][c],
            paired_delta=fit['parameters'][0]-old_fit['parameters'][c, 0], paired_delta_sd=shift.std(ddof=1),
            axis_reference_T_fm=x[reference], y_min=d[0, reference]-5*errors[reference],
            y_max=d[0, reference]+5*errors[reference]))
        points.extend(dict(**prefix, lower_T_fm=t, upper_T_fm=(times[i + 1] * a),
            D=d[0, i], sd=errors[i], GLS_weight=weight[i]) for i, t in enumerate(x))
        fits.append(fit)
    fields = ('parameters', 'parameters_sd', 'parameters_boot', 'chi2', 'Q', 'dof',
              'chi2_dof', 'quality_accepted', 'replica_quality', 'linear_operator', 'raw_covariance',
              'shrinkage', 'whitening')
    arrays = {key: np.array([fit[key] for fit in fits])[:, None] for key in fields}
    path = ROOT / name
    np.savez_compressed(path, **arrays, sumratio=summed, difference=differences,
        tseps=times, a_fm=a, rf_fm=point['rf_fm'], root_fm=roots*a, cut=CUT, momenta=[0],
        axis_reference_index=reference, bootstrap_sha256=old_manifest['bootstrap_sha256'])
    print(f'r_f={point["rf_fm"]:.5f} fm, chi2/dof TU/TH '
          f'{arrays["chi2_dof"].ravel().round(3).tolist()}', flush=True)
    return path, rows, points


def main():
    provenance = {}
    inputs = read_json(RATIO / 'inputs_complete.json')
    for name, expected in inputs.items():
        checked(RATIO / name, expected, provenance)
    plan = read_json(RATIO / 'input_manifest.json')
    checked(Path(producer.__file__), plan['code_sha256']['run.py'], provenance)
    path = PREVIOUS / 'fit_manifest.json'
    provenance[str(path)] = digest(path)
    old = read_json(path)
    assert old['bootstrap_sha256'] == inputs['bootstrap.npz']
    assert old['start_cut'] == CUT and old['overall_sign'] == list(SIGNS)
    assert old['fit_settings'] == plan['fit_settings']
    times = np.arange(1, plan['nt'])
    tfm = times * plan['a_fm']
    times = times[(tfm > T_RANGE[0]) & (tfm < T_RANGE[1])]
    overlap = len(old['tseps'])
    np.testing.assert_array_equal(times[:overlap], old['tseps'])
    # Recompute the last two saved sums as an overlap and add the three longer times.
    computed_times = times[overlap - 2:]
    c2_inputs = select_c2(plan, computed_times, inputs['bootstrap.npz'])
    paths, all_rows, all_points = [], [], []
    engine = read_engine()
    for i in range(len(plan['points'])):
        path, rows, points = fit_flow(i, plan, old, times, computed_times, c2_inputs, engine, provenance)
        paths.append(path)
        all_rows.extend(rows)
        all_points.extend(points)
    for name, rows in (('start_fits.csv', all_rows), ('sumratio_differences.csv', all_points)):
        path = ROOT / name
        write_table(path, rows)
        paths.append(path)
    assert len(all_rows) == 18 and len(all_points) == 126
    write_json(ROOT / 'fit_manifest.json', dict(ensemble='C24P29', momenta=[0], channels=NAMES,
        a_fm=plan['a_fm'], nconf=plan['nconf'], nboot=plan['nboot'], roots_a=old['roots_a'],
        physical_T_open_fm=T_RANGE, tseps=times.tolist(), start_cut=CUT, overall_sign=SIGNS,
        difference_lower_T_a=times[:-1].tolist(), bootstrap_sha256=inputs['bootstrap.npz'],
        fit_settings=old['fit_settings'], axis_reference_fm=all_rows[0]['axis_reference_T_fm'],
        axis_error_multiple=5, model=old['model'], inputs_sha256=provenance,
        code_sha256=digest(Path(__file__)), outputs_sha256={p.name: digest(p) for p in paths}))


if __name__ == '__main__':
    main()
