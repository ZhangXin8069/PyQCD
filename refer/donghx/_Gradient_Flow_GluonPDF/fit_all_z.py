"""Fit forward summed-ratio differences at every C24P29 Pz=0 separation."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PREVIOUS = WORK / 'gluon_gf_C24P29_Pz0_sumdiff_T0p7_1p5_20261216'
CROSS = WORK / 'gluon_gf_C24P29_Pz0_crossflow_20261216'
sys.path[:0] = [str(PREVIOUS), str(CROSS)]
from run_pz0 import CUT, NAMES, SIGNS, make_pz0_ratios, producer, select_c2
from fit_crossflow import BASE, SOURCE, checked, digest, load_flow, read_engine, read_json, write_json, write_table

METHODS = ('sumdiff', 'adjacent', 'crossflow')


def windows(times, a, intervals):
    physical = times * a
    domain = (physical[None] > intervals[:, :1]) & (physical[None] < intervals[:, 1:])
    return domain[:, :-1] & domain[:, 1:] & (np.diff(times)[None] == 1)


def fit_flow(flow, index, plan, times, masks, c2, engine, inputs, base, comparison, preceding, provenance):
    raw = load_flow(flow, base, plan, inputs, provenance)
    point = plan['points'][index]
    assert raw['rf_fm'] == point['rf_fm']
    ope = producer.read_operators(plan, point)
    ratio, valid = make_pz0_ratios(ope, *c2, times)
    ratio = ratio[:, :, 0]
    old_t = np.searchsorted(times, raw['tseps'])
    old = raw['ratio']
    keep = raw['valid']
    np.testing.assert_allclose(ratio[..., old_t, :old.shape[-1]][..., keep], old[..., keep],
                               rtol=2e-9, atol=2e-10)
    t = np.arange(valid.shape[-1])
    cut_mask = (t >= CUT) & (t <= times[:, None] - CUT)
    assert valid[cut_mask].all()
    np.testing.assert_array_equal(cut_mask.sum(axis=1), times - 2*CUT+1)
    sums = np.where(cut_mask, ratio * np.array(SIGNS)[None, :, None, None, None], 0.).sum(-1)
    differences = np.diff(sums, axis=-1)
    assert np.isfinite(differences).all()
    start_path = PREVIOUS / f'{flow}_starts.npz'
    checked(start_path, preceding['outputs_sha256'][start_path.name], provenance)
    with np.load(start_path, allow_pickle=False) as previous:
        assert previous['bootstrap_sha256'] == inputs['bootstrap.npz']
        np.testing.assert_array_equal(previous['tseps'], times)
        for c, z in enumerate(raw['root_a']):
            np.testing.assert_allclose(differences[:, c, z], previous['difference'][:, c, 0],
                                       rtol=2e-9, atol=2e-10)

    cross_path = CROSS / f'{flow}.npz'
    checked(cross_path, comparison['outputs_sha256'][cross_path.name], provenance)
    with np.load(cross_path, allow_pickle=False) as cross:
        assert cross['bootstrap_sha256'] == inputs['bootstrap.npz'] and cross['rf_fm'] == raw['rf_fm']
        np.testing.assert_array_equal(cross['z_fm'], raw['z_fm'])
        np.testing.assert_array_equal(cross['M_independent_boot'], raw['matrix'][1:])
        cross_values = np.concatenate((cross['M'][None], cross['M_boot']))
        cross_quality = cross['quality_accepted']
        cross_weak = cross['weak_denominator'][0]

    result = np.zeros_like(raw['matrix'])
    quality = np.zeros_like(result, dtype=bool)
    shape = result.shape[1:]
    statistics = np.full((*shape, 3), np.nan)
    gls = np.zeros((*shape, differences.shape[-1]))
    cov = np.full((*shape, differences.shape[-1], differences.shape[-1]), np.nan)
    q_boot = np.full_like(result[1:], np.nan)
    # Odd displacement makes the TH local matrix element an exact zero.
    exact = np.zeros(shape, bool)
    exact[1, 0] = True
    np.testing.assert_array_equal(differences[:, 1, 0], 0.)
    for c, j in np.argwhere(~exact):
        sample = differences[:, c, j][:, masks[c]]
        fit = engine.fit_constant(sample[0], sample[1:], 1, plan['nconf'])
        assert fit['numerically_identifiable'] and fit['dof'] == masks[c].sum() - 1
        gls[c, j, masks[c]] = fit['linear_operator'][0]
        cov[c, j][np.ix_(masks[c], masks[c])] = fit['raw_covariance']
        result[:, c, j] = np.r_[fit['parameters'], fit['parameters_boot'][:, 0]]
        np.testing.assert_allclose(result[:, c, j], differences[:, c, j] @ gls[c, j], atol=1e-11)
        quality[:, c, j] = np.r_[fit['quality_accepted'], fit['replica_quality']]
        statistics[c, j] = (fit['chi2_dof'], fit['Q'], fit['dof'])
        q_boot[:, c, j] = fit['Q_boot']
    for c, z in enumerate(raw['root_a']):
        np.testing.assert_allclose(result[:, c, z], raw['matrix'][:, c, z], rtol=2e-9, atol=2e-10)

    values = np.stack((result, raw['matrix'], cross_values))
    sd = values[:, 1:].std(axis=1, ddof=1)
    paired_diff = values[0] - values[1:]
    paired_sd = paired_diff[:, 1:].std(axis=1, ddof=1)
    rows = []
    for c, j in np.ndindex(shape):
        chi, q, dof = statistics[c, j]
        status = 'exact_odd_zero' if exact[c,j] else 'accepted' if quality[0,c,j] else 'failed_fit'
        row = dict(rf_fm=raw['rf_fm'].item(), channel=NAMES[c], z_a=j, z_fm=raw['z_fm'][j],
                   direct_status=status, direct_chi2_dof=chi, direct_Q=q, direct_dof=dof,
                   direct_replica_pass_fraction=quality[1:,c,j].mean(),
                   adjacent_fit_pass=raw['quality'][0,c,j], adjacent_weak=raw['weak'][0,c,j],
                   crossflow_fit_pass=cross_quality[c,j], crossflow_weak=cross_weak[c,j])
        for k, method in enumerate(METHODS):
            row[f'{method}_M'] = values[k,0,c,j]
            row[f'{method}_sd'] = sd[k,c,j]
        for k, method in enumerate(METHODS[1:]):
            delta, spread = paired_diff[k,0,c,j], paired_sd[k,c,j]
            row[f'delta_vs_{method}'] = delta
            row[f'delta_sd_vs_{method}'] = spread
            row[f'pull_vs_{method}'] = delta/spread if spread > 1e-10 else np.nan
            row[f'error_ratio_vs_{method}'] = sd[0,c,j]/sd[k+1,c,j] if sd[k+1,c,j] else np.nan
        rows.append(row)
    path = ROOT / f'{flow}.npz'
    np.savez_compressed(path, rf_fm=raw['rf_fm'], z_a=raw['z_a'], z_fm=raw['z_fm'], tseps=times,
        sumratio=sums, difference=differences, fit_mask=masks, gls=gls, covariance=cov,
        fit_quality=quality, statistics=statistics, q_boot=q_boot, exact_zero=exact,
        values=values, sd=sd, paired_sd=paired_sd, adjacent_weak=raw['weak'][0],
        crossflow_weak=cross_weak, method_names=METHODS, channels=NAMES,
        adjacent_fit_quality=raw['quality'][0], crossflow_fit_quality=cross_quality,
        bootstrap_sha256=inputs['bootstrap.npz'])
    print(flow, f'r_f={float(raw["rf_fm"]):.5f} fm', 'direct fit passes TU/TH',
          quality[0].sum(axis=1).tolist(), flush=True)
    return path, rows


def main():
    provenance = {}
    inputs = read_json(SOURCE / 'inputs_complete.json')
    for name, expected in inputs.items():
        checked(SOURCE / name, expected, provenance)
    plan = read_json(SOURCE / 'input_manifest.json')
    checked(Path(producer.__file__), plan['code_sha256']['run.py'], provenance)
    for folder in (BASE, CROSS):
        checked(folder / 'fit_manifest.json', read_json(folder / 'complete.json')['fit_manifest_sha256'], provenance)
    base, comp, prev = [read_json(folder / 'fit_manifest.json') for folder in (BASE, CROSS, PREVIOUS)]
    provenance[str(PREVIOUS / 'fit_manifest.json')] = digest(PREVIOUS / 'fit_manifest.json')
    assert all(m['bootstrap_sha256'] == inputs['bootstrap.npz'] for m in (base, comp, prev))
    assert tuple(base['overall_sign']) == SIGNS and base['start_cut'] == CUT
    assert base['flows'] == comp['flows']
    times = np.array(prev['tseps'])
    intervals = np.array([base[f'{c}_start_T_open_fm'] for c in NAMES])
    masks = windows(times, plan['a_fm'], intervals)
    np.testing.assert_array_equal(masks.sum(axis=1), [3, 7])
    c2 = select_c2(plan, times, inputs['bootstrap.npz'])
    paths, rows = [], []
    engine = read_engine()
    for i, flow in enumerate(base['flows']):
        path, new_rows = fit_flow(flow, i, plan, times, masks, c2, engine, inputs, base, comp, prev, provenance)
        paths.append(path)
        rows.extend(new_rows)
    assert len(rows) == 216
    table = ROOT / 'matrix_comparison.csv'
    write_table(table, rows)
    paths.append(table)
    write_json(ROOT / 'fit_manifest.json', dict(ensemble='C24P29', n_z=0, nconf=plan['nconf'],
        nboot=plan['nboot'], bootstrap_sha256=inputs['bootstrap.npz'], channels=NAMES, methods=METHODS,
        flows=base['flows'], rf_ref_fm=comp['rf_ref_fm'], a_fm=plan['a_fm'], tseps=times.tolist(),
        cut=CUT, overall_sign=SIGNS, fit_settings=base['fit_settings'],
        windows_fm={c: window.tolist() for c, window in zip(NAMES, intervals)},
        difference_lower_T_a={c: times[:-1][use].tolist() for c, use in zip(NAMES, masks)},
        model='one correlated constant per z and flow radius, fixed window per operator',
        local_normalization=False, inputs_sha256=provenance, code_sha256=digest(Path(__file__)),
        outputs_sha256={p.name: digest(p) for p in paths}))


if __name__ == '__main__':
    main()
