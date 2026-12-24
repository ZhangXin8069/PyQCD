"""Paper-style two-stage Wilson-line fits on C24 and F32 in common physical windows."""

import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from scipy.stats import chi2


ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
BASE = WORK / 'wilson_line_gfrr_spacing_20261130'
sys.path.insert(0, str(BASE))
import compare_spacing as previous


FIT = previous.baseline
STAT = previous.STATS
LABELS = ('C24P29', 'F32P30')
Q_MIN = .01
SVDCUT = 1.e-8
MAIN = (0, 3, .40, .93, 'native')
MATCHED = (0, 3, .40, .93, 'matched_linear')
CUBIC = (0, 3, .40, .93, 'matched_cubic')
LONGER = (0, 3, .50, .93, 'native')


def setup(inputs, start, ref, low, high, mode, block, cut):
    radii = inputs[LABELS[0]]['radii']
    low_used = max(low, 2*radii[ref])
    # Restrict interpolation support to the original window, not just its targets.
    supports = {label: previous.coords(inputs[label]['grid'], low_used, high) for label in LABELS}
    if min(map(len, supports.values())) < 4:
        return None
    if mode != 'native':
        common_low = max(grid[0] for grid in supports.values())
        common_high = min(grid[-1] for grid in supports.values())
        assert common_high > common_low
        target = np.linspace(common_low, common_high, min(map(len, supports.values())))
    fits = []
    for label, supports_z in supports.items():
        data = inputs[label]
        assert np.allclose(data['radii'], radii, atol=1.e-14, rtol=0.)
        values, draws = previous.differences(data, block, start, ref)
        index = np.searchsorted(data['grid'], supports_z)
        values, draws = values[:, index], draws[..., index]
        assert np.isfinite(values).all() and np.isfinite(draws).all()
        if mode == 'native':
            target = supports_z
            weights = np.eye(len(target))
        else:
            basis = np.eye(len(supports_z))
            interp = (interp1d(supports_z, basis, axis=0, bounds_error=True) if mode == 'matched_linear'
                      else CubicSpline(supports_z, basis, axis=0, extrapolate=False))
            weights = interp(target)
        np.testing.assert_allclose(weights @ supports_z, target, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1.e-12, rtol=0.)
        assert np.linalg.matrix_rank(weights) == len(target)
        values, draws = values @ weights.T, draws @ weights.T
        flow_indices = tuple(range(start, ref))
        row, detail = FIT.two_stage(values, draws, target, radii, flow_indices, ref,
                                    STAT.jackknife_covariance, cut, compare_h3=False)
        block_log = data['logs'][block]
        row.update(ensemble=label, start=start, ref=ref, nominal_z_min=low, nominal_z_max=high,
                   mode=mode, block=block, cut=cut if cut is not None else 'full',
                   nconf=block_log['Ncfg_used'], nblocks=block_log['Nblocks'],
                   rf_ref_fm=radii[ref], rf_targets_fm=radii[list(flow_indices)],
                   support_z_fm=supports_z, actual_z_fm=target)
        row['both_stages_pass'] = bool(row['status'] == 'identifiable' and row['A'] > 0
                                     and min(row['stage1_Q_min'], row['flow_Q']) >= Q_MIN)
        detail.update(z=target, values=values, weights=weights,
                      errors=np.sqrt(np.diag(STAT.jackknife_covariance(draws.reshape(len(draws), -1)))).reshape(values.shape))
        fits.append((row, detail))
    return fits


def compare(fits):
    coarse, fine = (item[0] for item in fits)
    row = {key: coarse[key] for key in ('start', 'ref', 'nominal_z_min', 'nominal_z_max', 'mode', 'block', 'cut')}
    row['both_ensembles_pass'] = coarse['both_stages_pass'] and fine['both_stages_pass']
    if coarse['A'] is None or fine['A'] is None:
        return dict(row, identifiable=False, common_A_diagnostic_Q=None)
    difference = fine['A']-coarse['A']
    error = np.hypot(fine['A_sd'], coarse['A_sd'])
    common_chi2 = (difference/error)**2
    return dict(row, identifiable=True, C24_A=coarse['A'], F32_A=fine['A'],
                C24_sd=coarse['A_sd'], F32_sd=fine['A_sd'], delta_F32_minus_C24=difference,
                delta_sd=error, F32_relative_to_C24_percent=100*difference/coarse['A'],
                min_stage_Q=min(coarse['stage1_Q_min'], coarse['flow_Q'], fine['stage1_Q_min'], fine['flow_Q']),
                worst_stage_chi2_dof=max(coarse['stage1_chi2_dof_max'], coarse['flow_chi2_dof'],
                                         fine['stage1_chi2_dof_max'], fine['flow_chi2_dof']),
                common_A_diagnostic_chi2=common_chi2, common_A_diagnostic_Q=chi2.sf(common_chi2, 1),
                common_A_supported=bool(row['both_ensembles_pass'] and chi2.sf(common_chi2, 1) >= Q_MIN))


def check_native(fits):
    with (BASE / 'fits.csv').open(newline='') as stream:
        records = list(csv.DictReader(stream))
    for row, _ in fits:
        old, = [entry for entry in records if entry['domain'] == 'paper_like' and entry['method'] == 'native'
                and float(entry['nominal_min']) == .4 and float(entry['nominal_max']) == .93
                and entry['ensemble'] == row['ensemble']]
        for name in ('A', 'A_sd', 'stage1_chi2_dof_max', 'flow_chi2_dof'):
            np.testing.assert_allclose(row[name], float(old[name]), rtol=1.e-8, atol=1.e-12)


def plot_coefficients(named):
    fig, axis = FIT.plt.subplots(figsize=(8.6, 4.5), layout='constrained')
    entries = (MAIN, MATCHED, CUBIC, LONGER)
    for row_index, key in enumerate(entries):
        for index, (row, _) in enumerate(named[key]):
            axis.errorbar(row['A'], row_index + (-.13, .13)[index], xerr=row['A_sd'], fmt=('o','s')[index],
                          mfc=f'C{index}' if row['both_stages_pass'] else 'none', color=f'C{index}', capsize=2,
                          label=row['ensemble'] if row_index == 0 else None)
    for index, label in enumerate(LABELS):
        value, error = previous.PAPER_POINTS[label]
        axis.errorbar(value, len(entries)+(-.13, .13)[index], xerr=error, fmt='*', color=f'C{index}', capsize=2)
    axis.set(yticks=range(5), yticklabels=['Native: (0.40, 0.93]', 'Same z: 0.465–0.840 (linear)',
             'Same z: 0.465–0.840 (cubic)', 'Native: (0.50, 0.93]', 'Paper Eq. (3.17)'],
             xlabel=r'$A_F$ (dimensionless)', title='Paper-style GFRR | Open markers: fit did not pass')
    axis.invert_yaxis()
    axis.grid(axis='x', alpha=.25)
    axis.legend()
    FIT.save_figure(fig, '05_coefficient_comparison')


def main():
    receipt = json.loads((BASE / 'complete.json').read_text())
    for name in ('compare_spacing.py', 'fits.csv'):
        assert STAT.checksum(BASE / name) == receipt['outputs_sha256'][name]
    source, hashes = previous.load_inputs()
    inputs = {label: source[label] for label in LABELS}
    FIT.check_implementation()
    FIT.ROOT = ROOT
    (ROOT / 'figures').mkdir(exist_ok=True)
    named = {key: setup(inputs, *key, 1, SVDCUT) for key in (MAIN, MATCHED, CUBIC, LONGER)}
    check_native(named[MAIN])
    np.testing.assert_array_equal(named[MATCHED][0][1]['z'], named[MATCHED][1][1]['z'])
    np.testing.assert_array_equal(named[MATCHED][0][1]['z'], named[CUBIC][0][1]['z'])
    for name, key, phase in (('01_native_length', MAIN, 'length'), ('02_native_flow', MAIN, 'flow'),
                             ('03_matched_length', MATCHED, 'length'), ('04_matched_flow', MATCHED, 'flow')):
        FIT.plot_examples(named[key], name, phase)
    plot_coefficients(named)
    checks = [setup(inputs, *key, block, cut) for key in (MAIN, MATCHED) for block, cut in FIT.SETTINGS]
    scan = []
    keys = set()
    for ref, (low, high) in product(range(3, 8), product((.40, .45, .50, .55, .60, .65), (.85, .90, .93))):
        for start in range(ref-2):
            expected = tuple(tuple(previous.coords(data['grid'], max(low, 2*data['radii'][ref]), high))
                             for data in inputs.values())
            key = (start, ref, expected)
            if min(map(len, expected)) < 4 or key in keys:
                continue
            keys.add(key)
            scan.append(compare(setup(inputs, start, ref, low, high, 'native', 1, SVDCUT)))

    slopes, arrays = [], {}
    for key, fits in named.items():
        tag = f'{key[4]}_{key[2]:.2f}'
        for row, detail in fits:
            for index, first_stage in enumerate(detail['stage1']):
                slopes.append(dict(tag=tag, ensemble=row['ensemble'], rf_fm=row['rf_targets_fm'][index],
                                   delta_inverse_rf=detail['x'][index], slope_fm_inv=detail['slope'][index],
                                   slope_sd=np.sqrt(detail['slope_cov'][index,index]), Q=first_stage['Q'],
                                   chi2_dof=first_stage['chi2_dof'], dof=first_stage['dof']))
            for name in ('z', 'weights', 'values', 'errors', 'slope_cov', 'slope_draws', 'coeff_draws'):
                arrays[f'{tag}_{row["ensemble"]}_{name}'] = detail[name]
    for label, data in inputs.items():
        arrays[f'{label}_confs'] = data['confs']
        arrays[f'{label}_radii'] = data['radii']
    np.savez_compressed(ROOT / 'fit_samples.npz', **arrays)
    STAT.write_csv(ROOT / 'named_fits.csv', [row for fits in named.values() for row, _ in fits])
    STAT.write_csv(ROOT / 'comparison.csv', [compare(fits) for fits in named.values()])
    STAT.write_csv(ROOT / 'length_slopes.csv', slopes)
    STAT.write_csv(ROOT / 'covariance_checks.csv', [compare(fits) for fits in checks])
    STAT.write_csv(ROOT / 'common_native_scan.csv', scan)
    hashes.update({str(path): STAT.checksum(path) for path in (BASE/'compare_spacing.py', BASE/'fits.csv', *FIT.HASH_PATHS)})
    best = min((entry for entry in scan if entry['identifiable']), key=lambda entry: entry['worst_stage_chi2_dof'])
    summary = dict(status='COMPLETE_DIAGNOSTIC', final_coefficient_approved=False, native_readback_pass=True,
                   comparison=[compare(fits) for fits in named.values()], distinct_native_windows=len(scan),
                   both_ensembles_pass=sum(row['both_ensembles_pass'] for row in scan),
                   common_A_supported=sum(row.get('common_A_supported', False) for row in scan),
                   minimum_worst_stage_chi2_dof_window=best, input_sha256=hashes,
                   outputs_sha256={str(path.relative_to(ROOT)): STAT.checksum(path)
                                   for path in sorted(ROOT.rglob('*')) if path.suffix in ('.csv','.npz','.pdf','.png','.py')})
    STAT.write_json(ROOT / 'complete.json', summary)
    print('Pair-only native windows:', len(scan), 'both pass:', summary['both_ensembles_pass'], flush=True)
    for row in summary['comparison']:
        print(row['mode'], row['nominal_z_min'], row['C24_A'], row['F32_A'], row['F32_relative_to_C24_percent'],
              row['min_stage_Q'], flush=True)


if __name__ == '__main__':
    main()
