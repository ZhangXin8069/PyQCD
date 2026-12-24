"""Compare the GFRR coefficient at matched physical windows, not at matched z/a."""
from itertools import combinations, product
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
BASE = WORK / 'wilson_line_gfrr_2stage_20261127'
PAPER = Path('/public/home/donghx/.codex/Markdown/gradient_flow_of_wilsonline_operators.pdf')
sys.path.insert(0, str(BASE))
import run_analysis as baseline

STATS = baseline.stat
NATIVE_WINDOWS = ((.40, .93), (.45, .93), (.50, .93))
INTERP_WINDOWS = ((.50, .90), (.55, .90), (.60, .90))
FLOW_DOMAINS = {'paper_like': (0, 3), 'bridge': (2, 5), 'upper': (4, 7)}
PAPER_POINTS = {'C24P29': (.329408, .000050), 'F32P30': (.330848, .000058)}
OBSERVABLES = (('A', 'A_sd', 'two_stage'), ('H3_A', 'H3_A_sd', 'H3'))


def load_inputs():
    receipt = json.loads((BASE / 'complete.json').read_text())
    assert STATS.checksum(BASE / 'run_analysis.py') == receipt['outputs_sha256']['run_analysis.py']
    audit_path = baseline.SOURCE / 'input_audit.json'
    audit = json.loads(audit_path.read_text())
    assert audit['status'] == 'PASS_ALL_PAIRED'
    hashes = {str(path): STATS.checksum(path) for path in (audit_path, PAPER, BASE / 'run_analysis.py')}
    inputs = {}
    for label, (_, limit) in baseline.ENSEMBLES.items():
        path = baseline.SOURCE / 'data' / f'{label}.npz'
        hashes[str(path)] = STATS.checksum(path)
        entry = audit['ensembles'][label]
        assert hashes[str(path)] == entry['combined_sha256']
        with np.load(path, allow_pickle=False) as dataset:
            raw, confs, radii, grid, times = (dataset[key] for key in ('raw', 'confs', 'radii', 'z', 'times'))
            np.testing.assert_array_equal(dataset['reps'], ['fundamental', 'adjoint'])
            assert limit < int(dataset['nspace']) / 2
        np.testing.assert_allclose(radii**2, 8 * times, atol=1e-14, rtol=0)
        np.testing.assert_allclose(grid, np.arange(len(grid)) * entry['a_fm'], atol=1e-14, rtol=0)
        assert len(set(confs)) == len(raw) == entry['nconf']
        assert np.allclose(raw[..., 0], 1, atol=1e-14, rtol=0)
        logs = {block: STATS.log_statistics(raw, confs, block) for block in (1, 2, 5)}
        inputs[label] = dict(grid=grid[:limit+1], radii=radii, confs=confs, logs=logs, spacing=entry['a_fm'],
                             nconf=len(confs), theta_max=entry['theta_max'])
    return inputs, hashes


def coords(native, low, high):
    return native[(native > low+1e-12) & (native <= high+1e-12)]


def differences(data, block, start, ref):
    logs = data['logs'][block]
    size = len(data['grid'])
    mean, draws = logs['mean'][:, 0, :size], logs['replicas'][:, :, 0, :size]
    return mean[start:ref] - mean[ref], draws[:, start:ref] - draws[:, [ref]]


def resample_grid(native, target, values, draws, method, minimum_support):
    if method == 'native':
        indices = np.searchsorted(native, target)
        np.testing.assert_array_equal(native[indices], target)
        return values[:, indices], draws[:, :, indices]
    supported = native > minimum_support + 1e-12
    native = native[supported]
    assert len(native) >= 4 and min(target) >= min(native) - 1e-12 and max(target) <= max(native) + 1e-12
    matrix = np.eye(len(native))
    spline = (CubicSpline(native, matrix, axis=0, extrapolate=False) if method == 'cubic'
              else interp1d(native, matrix, axis=0, bounds_error=True))
    target = np.clip(target, native[0], native[-1])
    weights = spline(target)
    np.testing.assert_allclose(weights @ native, target, atol=1e-12, rtol=0)
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-12, rtol=0)
    return values[:, supported] @ weights.T, draws[:, :, supported] @ weights.T


def fit_each(label, data, domain, start, ref, low, high, method, block=1, cut=1e-8):
    grid, radii = data['grid'], data['radii']
    lower = max(low, 2*radii[ref])
    physical = coords(grid, lower, high) if method == 'native' else np.linspace(low, high, 7)
    assert len(physical) >= 4 and min(physical) > 2*radii[ref]
    means, draws = differences(data, block, start, ref)
    means, draws = resample_grid(grid, physical, means, draws, method, 2*radii[ref])
    targets = tuple(range(start, ref))
    row, detail = baseline.two_stage(means, draws, physical, radii, targets, ref, STATS.jackknife_covariance, cut)
    row.update(ensemble=label, a_fm=data['spacing'], nconf=data['logs'][block]['Ncfg_used'], domain=domain,
               first_flow=start, ref_flow=ref, rf_ref_fm=radii[ref], rf_targets_fm=radii[list(targets)],
               nominal_min=low, nominal_max=high, actual_z_fm=physical, method=method, block=block,
               cut='full' if cut is None else cut, stage1_pass=row.get('stage1_Q_min', 0) >= .01,
               two_stage_pass=row.get('stage1_Q_min', 0) >= .01 and (row.get('flow_Q') or 0) >= .01,
               H3_pass=(row.get('H3_Q') or 0) >= .01)
    detail.update(z=physical, values=means, draws=draws, errors=np.sqrt(np.diag(
        STATS.jackknife_covariance(draws.reshape(len(draws), -1)))).reshape(means.shape))
    return row, detail


def compare(rows):
    results = []
    for coeff, error, model in OBSERVABLES:
        if not all(row.get(coeff) is not None for row in rows):
            continue
        estimates = np.array([row[coeff] for row in rows])
        errors = np.array([row[error] for row in rows])
        if np.any(errors <= 0):
            continue
        constant = np.average(estimates, weights=errors**-2)
        statistic = np.sum(((estimates-constant)/errors)**2)
        row = dict(model=model, method=rows[0]['method'], domain=rows[0]['domain'], block=rows[0]['block'],
                   cut=rows[0]['cut'], nominal_min=rows[0]['nominal_min'], nominal_max=rows[0]['nominal_max'],
                   C24_A=estimates[0], E32_A=estimates[1], F32_A=estimates[2],
                   C24_sd=errors[0], E32_sd=errors[1], F32_sd=errors[2],
                   fractional_spread_percent=100*np.ptp(estimates)/np.mean(estimates), constant_Q=chi2.sf(statistic, 2),
                   constant_chi2_dof=statistic/2, all_ensemble_fits_pass=all(r[model+'_pass'] for r in rows),
                   endpoint_delta_F32_minus_C24=estimates[-1]-estimates[0])
        for (left, first), (right, second) in combinations(enumerate(rows), 2):
            pair = f'{second["ensemble"][:3]}_minus_{first["ensemble"][:3]}'
            delta = estimates[right]-estimates[left]
            sd = np.hypot(errors[right], errors[left])
            row.update({pair+'_delta': delta, pair+'_sd': sd, pair+'_pull': delta/sd})
        results.append(row)
    return results


def secants(inputs):
    rows = []
    for label, data in inputs.items():
        radii = data['radii']
        for domain, (start, ref) in FLOW_DOMAINS.items():
            values, draws = differences(data, 1, start, ref)
            inverse = 1/radii[start:ref]-1/radii[ref]
            for low, high in ((.60, .85), (.65, .90)):
                for method in ('linear', 'cubic'):
                    matched, replicas = resample_grid(data['grid'], np.array([low, high]), values, draws,
                                                       method, 2*radii[ref])
                    factor = (high-low)*inverse
                    effective = (matched[:, 0]-matched[:, 1])/factor
                    samples = (replicas[:, :, 0]-replicas[:, :, 1])/factor
                    errors = np.sqrt(np.diag(STATS.jackknife_covariance(samples)))
                    for index, value, sd in zip(range(start, ref), effective, errors):
                        rows.append(dict(ensemble=label, domain=domain, method=method, z_lo=low, z_hi=high,
                                         rf_fm=radii[index], rf_ref_fm=radii[ref], pair_A=value, pair_A_sd=sd))
    return rows


def figures(named, secant_rows):
    selected = named[('paper_like', .40, .93, 'native')]
    baseline.plot_examples(selected, '01_common_window_length', 'length')
    baseline.plot_examples(selected, '02_common_window_flow', 'flow')
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout='constrained')
    configurations = [(.40, .93, 'native', 'Native 0.40–0.93 fm'), (.50, .93, 'native', 'Native 0.50–0.93 fm'),
                      (.50, .90, 'cubic', 'Matched 0.50–0.90 fm'), (.55, .90, 'cubic', 'Matched 0.55–0.90 fm')]
    for axis, (coeff, error, label) in zip(axes, OBSERVABLES):
        for position, (low, high, method, text) in enumerate(configurations):
            rows = [item[0] for item in named[('paper_like', low, high, method)]]
            axis.errorbar([row['a_fm']**2*1e3 for row in rows], [row[coeff] for row in rows],
                          yerr=[row[error] for row in rows], fmt='o--', mfc='white', color=f'C{position}', label=text, capsize=2)
        if label == 'two_stage':
            xx = [selected[index][0]['a_fm']**2*1e3 for index in (0, 2)]
            axis.errorbar(xx, [value[0] for value in PAPER_POINTS.values()],
                          yerr=[value[1] for value in PAPER_POINTS.values()], fmt='k*', label='Paper, Eq. (3.17)', capsize=2)
        axis.set(title=label.replace('_', ' '), xlabel=r'$a^2$ [$10^{-3}\,\mathrm{fm}^2$]', ylabel=r'$A_F$ (diagnostic)')
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    figure.suptitle('Matched physical flow radii; points are not continuum fits')
    baseline.save_figure(figure, '03_coefficient_vs_spacing')
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout='constrained', sharey=True)
    for axis, domain in zip(axes, FLOW_DOMAINS):
        for index, label in enumerate(baseline.ENSEMBLES):
            rows = [row for row in secant_rows if row['domain'] == domain and row['ensemble'] == label
                    and row['method'] == 'cubic' and row['z_lo'] == .65]
            axis.errorbar([row['rf_fm'] for row in rows], [row['pair_A'] for row in rows], yerr=[row['pair_A_sd'] for row in rows],
                          fmt='o-', capsize=2, color=f'C{index}', label=label)
        axis.set(title=f'{domain}: ref {rows[0]["rf_ref_fm"]:.3f} fm', xlabel=r'$r_f$ [fm]', ylabel=r'$A_{F,\mathrm{pair}}^{\rm secant}$')
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    figure.suptitle('Fixed endpoints |z|=0.65 and 0.90 fm; no length-line fit')
    baseline.save_figure(figure, '04_matched_secant')


def main():
    inputs, hashes = load_inputs()
    baseline.ROOT = ROOT
    (ROOT / 'figures').mkdir(exist_ok=True)
    baseline.check_implementation()
    named, scans, cross, samples = {}, [], [], {}
    def run(domain, start, ref, low, high, method, block=1, cut=1e-8):
        fits = [fit_each(label, data, domain, start, ref, low, high, method, block, cut) for label, data in inputs.items()]
        return fits, compare([item[0] for item in fits])

    for domain, (start, ref) in FLOW_DOMAINS.items():
        windows = [(low, high, 'native') for low, high in NATIVE_WINDOWS]
        for low, high in INTERP_WINDOWS:
            minimum_support = max(coords(data['grid'], 2*data['radii'][ref], .95)[0] for data in inputs.values())
            if low >= minimum_support-1e-12:
                windows.extend((low, high, method) for method in ('linear', 'cubic'))
        for low, high, method in windows:
            fits, independent = run(domain, start, ref, low, high, method)
            named[(domain, low, high, method)] = fits
            cross.extend(independent)
            for row, detail in fits:
                key = '_'.join(map(str, (domain, low, high, method, row['ensemble'])))
                for field in ('coeff_draws', 'H3_draws', 'slope_draws', 'z', 'values'):
                    if field in detail:
                        samples[key+'_'+field] = detail[field]
    variations = []
    for (low, high), (block, cut) in product(((.40, .93), (.50, .93)), baseline.SETTINGS):
        fits, independent = run('paper_like', 0, 3, low, high, 'native', block, cut)
        variations.extend(row for row, _ in fits)
        cross.extend(independent)

    for ref in range(3, 8):
        for start in range(ref-2):
            for low, high in product((.40, .45, .50, .55, .60, .65), (.85, .90, .93)):
                if any(len(coords(data['grid'], max(low, 2*data['radii'][ref]), high)) < 4 for data in inputs.values()):
                    continue
                fits, independent = run(f'flows_{start}_{ref}', start, ref, low, high, 'native')
                for record in independent:
                    record.update(min_ensemble_Q=min((row.get('H3_Q') or 0) if record['model'] == 'H3' else
                                                     min(row.get('stage1_Q_min', 0), row.get('flow_Q') or 0) for row, _ in fits))
                scans.extend(independent)
    secant_rows = secants(inputs)
    figures(named, secant_rows)
    STATS.write_csv(ROOT / 'fits.csv', [row for fits in named.values() for row, _ in fits])
    STATS.write_csv(ROOT / 'cross_ensemble.csv', cross)
    STATS.write_csv(ROOT / 'common_window_scan.csv', scans)
    STATS.write_csv(ROOT / 'covariance_checks.csv', variations)
    STATS.write_csv(ROOT / 'secants.csv', secant_rows)
    np.savez_compressed(ROOT / 'paired_samples.npz', **samples)
    counts = {model: dict(windows=sum(row['model'] == model for row in scans),
                          all_pass=sum(row['all_ensemble_fits_pass'] and row['model'] == model for row in scans),
                          all_pass_and_common_A=sum(row['all_ensemble_fits_pass'] and row['model'] == model
                                                    and row['constant_Q'] >= .01 for row in scans)) for _, _, model in OBSERVABLES}
    summary = dict(scans=counts, final_coefficient_approved=False, input_sha256=hashes,
                   ensembles={name: {key: data[key] for key in ('spacing', 'nconf', 'theta_max')} for name, data in inputs.items()},
                   paper_reference_points=PAPER_POINTS, analysis_sha256=STATS.checksum(Path(__file__)))
    STATS.write_json(ROOT / 'summary.json', summary)
    print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    main()
