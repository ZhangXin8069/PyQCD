"""Compare three flow slopes before and after one shared H3 curvature correction."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'wilson_line_gfrr_spacing_20261130'
sys.path.insert(0, str(PREVIOUS))
import compare_spacing as previous

from matplotlib import pyplot as plt

BASE = previous.baseline
STATS = previous.STATS
FLOW_IDS, REF = (0, 1, 2), 3
WINDOWS = ((.40, .93), (.50, .93))
CUTS = (None, 1e-8, 1e-6)
QMIN = .01


def decompose(values, draws, design, distances, inverse_radius, cut):
    """Estimate individual slopes by joint GLS, then test their common flow law."""
    flat_values = values.ravel()
    flat_draws = draws.reshape(len(draws), -1)
    cov = STATS.jackknife_covariance(flat_draws)
    count = len(inverse_radius)
    free_slopes = (np.eye(count)[:, None, :] * -distances[None, :, None]).reshape(-1, count)
    free_design = np.column_stack((free_slopes, design[:, 1:]))
    np.testing.assert_allclose(free_slopes @ inverse_radius, design[:, 0])
    free, free_map, white, metadata = STATS.fit(flat_values, cov, free_design, cut)
    common, common_map = STATS.fit_with_white(flat_values, cov, design, white, metadata)
    info = dict(length_status=free['status'], joint_status=common['status'])
    if free_map is None or common_map is None:
        return info, {}
    slopes = free['parameters'][:count]
    slope_draws = flat_draws @ free_map[:count].T
    slope_cov = STATS.jackknife_covariance(slope_draws)
    flow, flow_map = BASE.gls(slopes, slope_cov, inverse_radius[:, None], None)
    assert flow_map is not None, flow
    coeff_draws = (slope_draws @ flow_map.T)[:, 0]
    np.testing.assert_allclose(flow['d'], common['d'], rtol=5e-8, atol=1e-10)
    np.testing.assert_allclose(coeff_draws, (flat_draws @ common_map.T)[:, 0], rtol=5e-8, atol=1e-10)
    np.testing.assert_allclose(flow['d_error'], common['d_error'], rtol=5e-8, atol=1e-12)
    np.testing.assert_allclose(free['chi2'] + flow['chi2'], common['chi2'], rtol=5e-8, atol=1e-8)
    assert free['dof'] + flow['dof'] == common['dof'] and flow['dof'] == 2
    info.update(A=flow['d'], A_sd=flow['d_error'], length_nparam=free_design.shape[1], joint_nparam=design.shape[1],
                passed=min(free['Q'], flow['Q'], common['Q']) >= QMIN and flow['d'] > 0)
    for name, fit in [('length', free), ('flow', flow), ('joint', common)]:
        info.update(BASE.brief(fit, name))
    if design.shape[1] == count + 2:
        info.update(k3_length=free['parameters'][-1], k3_length_sd=free['parameter_errors'][-1],
                    k3_joint=common['parameters'][-1], k3_joint_sd=common['parameter_errors'][-1])
    detail = dict(slopes=slopes, slope_cov=slope_cov, slope_draws=slope_draws, coeff_draws=coeff_draws,
                  params=common['parameters'], residual=(flat_values - design @ common['parameters']).reshape(values.shape))
    return info, detail


def run_window(data, ens, window, block, cut):
    low, high = window
    old, source = previous.fit_each(ens, data, 'paper_like', 0, REF, low, high, 'native', block, cut)
    distances, radii = source['z'], data['radii']
    inverse_radius = 1 / radii[list(FLOW_IDS)] - 1 / radii[REF]
    h3 = BASE.design_matrix(distances, radii**2 / 8, [*FLOW_IDS, REF], REF)
    expected = ((radii[list(FLOW_IDS), None]**2 - radii[REF]**2) / (2 * distances[None, :]**2)).ravel()
    np.testing.assert_allclose(expected, h3[:, -1], rtol=1e-12, atol=1e-16)
    row = dict(ensemble=ens, nconf=old['nconf'], block=block, cut=old['cut'], z_lower=low, z_upper=high,
               n_z=len(distances), actual_z_fm=distances, rf_ref_fm=radii[REF], rf_targets_fm=radii[list(FLOW_IDS)],
               paper_length_max_chi2_dof=old['stage1_chi2_dof_max'], paper_length_min_Q=old['stage1_Q_min'],
               paper_flow_chi2_dof=old['flow_chi2_dof'], paper_flow_Q=old['flow_Q'],
               paper_A=old['A'], paper_A_sd=old['A_sd'])
    detail = dict(z=distances, radii=radii, x=inverse_radius, errors=source['errors'],
                  paper=dict(slopes=source['slope'], slope_cov=source['slope_cov'],
                             slope_draws=source['slope_draws'], coeff_draws=source['coeff_draws']))
    for name, design in [('linear', h3[:, :-1]), ('H3', h3)]:
        info, model = decompose(source['values'], source['draws'], design, distances, inverse_radius, cut)
        row.update({f'{name}_{key}': val for key, val in info.items()})
        detail[name] = model
        if model:
            prior = 'joint_linear' if name == 'linear' else 'H3'
            np.testing.assert_allclose([info['A'], info['A_sd'], info['joint_chi2']],
                                       [old[f'{prior}_{key}'] for key in ('A', 'A_sd', 'chi2')], rtol=5e-8)
    if detail['linear'] and detail['H3']:
        for kind in ('length', 'joint'):
            drop = row[f'linear_{kind}_chi2'] - row[f'H3_{kind}_chi2']
            assert drop >= -1e-8 and row[f'linear_{kind}_dof'] - row[f'H3_{kind}_dof'] == 1
            row[f'{kind}_delta_chi2_linear_minus_H3'] = drop
            row[f'{kind}_delta_Q_nominal'] = chi2.sf(max(drop, 0), 1)
        for name in ('paper', 'linear'):
            diff = BASE.paired_delta(row['H3_A'] - row[f'{name}_A'],
                                     detail['H3']['coeff_draws'] - detail[name]['coeff_draws'], STATS.jackknife_covariance)
            row.update({f'H3_minus_{name}_{key}': val for key, val in diff.items()})
    return row, detail


def make_figures(primary):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.5), layout='constrained')
    flow_fig, flow_axes = plt.subplots(1, 3, figsize=(11, 3.9), layout='constrained')
    for row_index, (ens, row, detail) in enumerate(primary):
        for flow_index, radius in enumerate(detail['radii'][list(FLOW_IDS)]):
            axis = axes[row_index, flow_index]
            for name, marker, label in [('linear', 's', 'Joint linear'), ('H3', 'o', 'Joint H3')]:
                pulls = detail[name]['residual'][flow_index] / detail['errors'][flow_index]
                axis.plot(detail['z'], pulls, marker=marker, label=label, alpha=.85)
            axis.axhline(0, color='0.4', lw=.8)
            axis.set_title(f'{ens}, $r_f={radius:.3f}$ fm')
            axis.set_xlabel('$|z|$ [fm]')
            axis.set_ylabel('Residual / marginal JK error')
            if row_index == flow_index == 0:
                axis.legend(fontsize=8)
        axis = flow_axes[row_index]
        for name, marker, label in [('paper', 's', 'Separate straight lines'), ('H3', 'o', 'Shared H3 curvature')]:
            xp = detail['x']
            coefficients = detail[name]['slopes'] / xp
            errors = np.sqrt(np.diag(detail[name]['slope_cov'])) / xp
            artist = axis.errorbar(xp, coefficients, yerr=errors, fmt=marker, capsize=3, label=label)
            axis.axhline(row[f'{name}_A'], color=artist.lines[0].get_color(), lw=1, ls='--')
        axis.set(xlabel='$1/r_f-1/r_{f,\\mathrm{ref}}$ [1/fm]', ylabel=r'$\Delta m/(1/r_f-1/r_{f,\mathrm{ref}})$', title=ens)
        axis.legend(fontsize=8)
    fig.suptitle('Fixed four flows: residuals in the original length window')
    flow_fig.suptitle('Fixed three slopes: flow-law test (dashes: fitted common coefficient)')
    for figure, filename in [(fig, 'length_residuals.pdf'), (flow_fig, 'three_slopes.pdf')]:
        figure.savefig(ROOT / filename)
        plt.close(figure)


def main():
    inputs, hashes = previous.load_inputs()
    previous_receipt = json.loads((PREVIOUS / 'complete.json').read_text())
    for filename in ('fits.csv', 'compare_spacing.py'):
        path = PREVIOUS / filename
        hashes[str(path)] = STATS.checksum(path)
        assert hashes[str(path)] == previous_receipt['outputs_sha256'][filename]
    with (PREVIOUS / 'fits.csv').open(newline='') as stream:
        frozen = {row['ensemble']: row for row in csv.DictReader(stream) if row['domain'] == 'paper_like'
                  and row['method'] == 'native' and row['nominal_min'] == '0.4' and row['nominal_max'] == '0.93'}
    rows, slopes, spreads, primary = [], [], [], []
    samples = {}
    for window in WINDOWS:
        window_rows = []
        for ens, data in inputs.items():
            for block in (1, 2, 5):
                for cut in CUTS:
                    row, detail = run_window(data, ens, window, block, cut)
                    rows.append(row)
                    if (block, cut) != (1, 1e-8):
                        continue
                    window_rows.append(row)
                    if window == WINDOWS[0]:
                        for field, old_field in [('paper_A', 'A'), ('linear_A', 'joint_linear_A'), ('H3_A', 'H3_A'),
                                                 ('H3_joint_chi2', 'H3_chi2')]:
                            np.testing.assert_allclose(row[field], float(frozen[ens][old_field]), rtol=5e-8)
                        np.testing.assert_allclose(row['actual_z_fm'], json.loads(frozen[ens]['actual_z_fm']), atol=1e-15)
                        primary.append((ens, row, detail))
                    for name in ('paper', 'linear', 'H3'):
                        series = detail[name]
                        key = f"{ens}_zmin{window[0]:.2f}_{name}"
                        samples[f'{key}_slope_cov'] = series['slope_cov']
                        samples[f'{key}_slope_draws'] = series['slope_draws']
                        samples[f'{key}_A_draws'] = series['coeff_draws']
                        for index, radius in enumerate(row['rf_targets_fm']):
                            slope = series['slopes'][index]
                            error = np.sqrt(series['slope_cov'][index, index])
                            xp = detail['x'][index]
                            slopes.append(dict(ensemble=ens, z_lower=window[0], model=name, rf_fm=radius,
                                               delta_inverse_rf=xp, delta_m_per_fm=slope, jk_sd_per_fm=error,
                                               pair_A=slope/xp, pair_A_jk_sd=error/xp))
        for name in ('paper', 'linear', 'H3'):
            coarse, middle, fine = window_rows
            for compared in (middle, fine):
                delta = compared[f'{name}_A'] - coarse[f'{name}_A']
                spreads.append(dict(model=name, z_lower=window[0], ensemble=compared['ensemble'],
                                    baseline_ensemble=coarse['ensemble'], delta_A=delta,
                                    JK_sd_independent=np.hypot(compared[f'{name}_A_sd'], coarse[f'{name}_A_sd']),
                                    percent_vs_coarse=100*delta/coarse[f'{name}_A']))
    STATS.write_csv(ROOT / 'fit_quality.csv', rows)
    STATS.write_csv(ROOT / 'slopes.csv', slopes)
    STATS.write_csv(ROOT / 'ensemble_differences.csv', spreads)
    np.savez_compressed(ROOT / 'paired_samples.npz', **samples)
    make_figures(primary)
    STATS.write_json(ROOT / 'complete.json', dict(inputs_sha256=hashes, flow_ids=FLOW_IDS, ref_id=REF, windows=WINDOWS,
                   Q_min=QMIN, n_settings=len(rows), n_H3_pass=sum(row.get('H3_passed', False) for row in rows),
                   validation='PASS: frozen baseline and joint-versus-two-stage GLS identities',
                   outputs_sha256={name: STATS.checksum(ROOT / name) for name in (
                       'fit_three_slopes.py', 'fit_quality.csv', 'slopes.csv', 'ensemble_differences.csv',
                       'paired_samples.npz', 'length_residuals.pdf', 'three_slopes.pdf')}))


if __name__ == '__main__':
    main()
