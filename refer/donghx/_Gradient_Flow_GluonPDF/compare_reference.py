"""Vary the reference radius with paired logs at fixed physical lengths."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'wilson_line_gfrr_C24_F32_common_window_20261201'
sys.path.insert(0, str(PRIOR))
import compare_pair as pair


FIT = pair.FIT
STAT = pair.STAT
FLOWS = (0, 1, 2, 3)
ANCHOR = FLOWS[-1]
MODES = ('native', 'matched_linear')


def read_logs(data, support, weights):
    block = data['logs'][1]
    index = np.searchsorted(data['grid'], support)
    np.testing.assert_array_equal(data['grid'][index], support)
    mean = block['mean'][list(FLOWS), 0][:, index]
    draws = block['replicas'][:, list(FLOWS), 0][:, :, index]
    assert np.isfinite(mean).all() and np.isfinite(draws).all()
    return mean @ weights.T, draws @ weights.T


def joint_reference_control(mean, draws, distance, radii, reference, anchor_cov, anchor_white, metadata):
    targets = [index for index in FLOWS if index != reference]
    difference = mean[targets] - mean[reference]
    replicas = draws[:, targets] - draws[:, [reference]]
    transform = STAT.reference_transform(FLOWS, ANCHOR, reference, len(distance))
    covariance = STAT.jackknife_covariance(replicas.reshape(len(draws), -1))
    np.testing.assert_allclose(covariance, transform @ anchor_cov @ transform.T, rtol=1.e-8, atol=1.e-15)
    white = np.linalg.solve(transform.T, anchor_white.T).T
    design = STAT.design_matrix(distance, radii**2/8, FLOWS, reference, 'leading')
    result, mapping = STAT.fit_with_white(difference.ravel(), covariance, design, white, metadata)
    assert result['status'] == 'identifiable'
    coeff_draws = replicas.reshape(len(draws), -1) @ mapping[0]
    return result, coeff_draws


def run_fit(mean, draws, distance, radii, targets, reference):
    difference = mean[list(targets)] - mean[reference]
    replicas = draws[:, list(targets)] - draws[:, [reference]]
    row, detail = FIT.two_stage(difference, replicas, distance, radii, targets, reference,
                                STAT.jackknife_covariance, pair.SVDCUT, compare_h3=False)
    assert all(record['status'] == 'identifiable' for record in detail['stage1'])
    if len(targets) == 1:
        delta_inverse = detail['x'][0]
        row.update(A=detail['slope'][0]/delta_inverse,
                   A_sd=np.sqrt(detail['slope_cov'][0, 0])/abs(delta_inverse),
                   flow_dof=0, flow_Q=None, status='single_pair', flow_status='zero_dof')
        detail['coeff_draws'] = detail['slope_draws'][:, 0]/delta_inverse
    else:
        assert row['status'] == 'identifiable'
    return row, detail


def summarize(fits):
    coarse, fine = (item[0] for item in fits)
    delta = fine['A'] - coarse['A']
    sigma = np.hypot(coarse['A_sd'], fine['A_sd'])
    stage_values = [coarse['stage1_Q_min'], fine['stage1_Q_min']]
    flow_checked = coarse['flow_dof'] > 0 and fine['flow_dof'] > 0
    if flow_checked:
        stage_values.extend((coarse['flow_Q'], fine['flow_Q']))
    comparison_q = chi2.sf((delta/sigma)**2, 1)
    return dict(mode=coarse['mode'], selection=coarse['selection'], rf_ref_fm=coarse['rf_ref_fm'],
                C24_A=coarse['A'], C24_sd=coarse['A_sd'], F32_A=fine['A'], F32_sd=fine['A_sd'],
                delta_F32_minus_C24=delta, delta_sd=sigma, relative_percent=100*delta/coarse['A'],
                min_Q=min(stage_values), flow_law_testable=flow_checked,
                both_stages_pass=flow_checked and min(stage_values) >= pair.Q_MIN,
                common_A_diagnostic_Q=comparison_q)


def plot(results):
    figure, axes = FIT.plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    styles = {'same_four': ('C0', 'o', 'Same four radii'),
              'below_reference': ('C1', 's', 'Only radii below reference')}
    for mode, axis in zip(MODES, axes):
        axis.axhline(0, color='.55', lw=.8)
        for selection, (color, marker, label) in styles.items():
            rows = [row for row in results if row['mode'] == mode and row['selection'] == selection]
            axis.errorbar([row['rf_ref_fm'] for row in rows], [row['relative_percent'] for row in rows],
                          yerr=[100*row['delta_sd']/row['C24_A'] for row in rows],
                          fmt=marker, mfc='white', color=color, capsize=2, label=label)
        axis.set(xlabel=r'$r_{f,\mathrm{ref}}$ [fm]', ylabel=r'$100(A_F^{\rm F32}-A_F^{\rm C24})/A_F^{\rm C24}$ [%]',
                 title='Native points | Same physical window' if mode == 'native' else 'Same five physical lengths')
        axis.grid(alpha=.22)
    axes[0].legend(frameon=False)
    figure.suptitle('Reference-radius sensitivity | Open markers: diagnostic fits')
    FIT.save_figure(figure, 'reference_comparison')


def main():
    prior_receipt = json.loads((PRIOR/'complete.json').read_text())
    for name in ('compare_pair.py', 'named_fits.csv', 'fit_samples.npz'):
        assert STAT.checksum(PRIOR/name) == prior_receipt['outputs_sha256'][name]
    inputs, hashes = pair.previous.load_inputs()
    with (PRIOR/'named_fits.csv').open(newline='') as stream:
        baseline = list(csv.DictReader(stream))
    rows, checks, slope_rows, arrays, groups = [], [], [], {}, {}
    FIT.ROOT = ROOT
    (ROOT/'figures').mkdir(exist_ok=True)
    cases = [('same_four', ref, tuple(index for index in FLOWS if index != ref)) for ref in reversed(FLOWS)]
    cases.extend(('below_reference', ref, tuple(range(ref))) for ref in (2, 1))
    with np.load(PRIOR/'fit_samples.npz', allow_pickle=False) as previous:
        for mode in MODES:
            for label in pair.LABELS:
                data = inputs[label]
                prefix = f'{mode}_0.40_{label}'
                old, = [row for row in baseline if row['ensemble'] == label and row['mode'] == mode
                        and float(row['nominal_z_min']) == .40]
                radii = data['radii']
                distance, weights = (previous[f'{prefix}_{key}'] for key in ('z', 'weights'))
                np.testing.assert_array_equal(previous[f'{label}_confs'], data['confs'])
                mean, draws = read_logs(data, np.asarray(json.loads(old['support_z_fm'])), weights)
                anchor_draws = (draws[:, :ANCHOR] - draws[:, [ANCHOR]]).reshape(len(draws), -1)
                anchor_cov = STAT.jackknife_covariance(anchor_draws)
                white, metadata = STAT.whitening(anchor_cov, pair.SVDCUT)
                assert white is not None
                anchor_result, joint_draws = joint_reference_control(mean, draws, distance, radii, ANCHOR,
                                                                      anchor_cov, white, metadata)
                for reference in reversed(FLOWS):
                    control, control_draws = joint_reference_control(mean, draws, distance, radii, reference,
                                                                      anchor_cov, white, metadata)
                    for key in ('d', 'd_error', 'chi2', 'dof'):
                        np.testing.assert_allclose(control[key], anchor_result[key], rtol=1.e-8, atol=1.e-11)
                    np.testing.assert_allclose(control_draws, joint_draws, atol=1.e-10, rtol=0.)
                    checks.append(dict(ensemble=label, mode=mode, rf_ref_fm=radii[reference],
                                       A=control['d'], A_sd=control['d_error'], chi2_dof=control['chi2_dof'],
                                       dof=control['dof'], Q=control['Q']))
                for selection, reference, targets in cases:
                    row, detail = run_fit(mean, draws, distance, radii, targets, reference)
                    row.update(mode=mode, ensemble=label, selection=selection, rf_ref_fm=radii[reference],
                               rf_targets_fm=radii[list(targets)], actual_z_fm=distance, nconf=len(draws))
                    if reference == ANCHOR:
                        for name in ('A', 'A_sd', 'stage1_chi2_dof_max', 'flow_chi2_dof'):
                            np.testing.assert_allclose(row[name], float(old[name]), rtol=1.e-7, atol=1.e-11)
                    row.update(FIT.paired_delta(row['A'] - float(old['A']),
                                               detail['coeff_draws'] - previous[f'{prefix}_coeff_draws'],
                                               STAT.jackknife_covariance))
                    rows.append(row)
                    groups.setdefault((mode, selection, reference), []).append((row, detail))
                    for index, record in enumerate(detail['stage1']):
                        slope_rows.append(dict(mode=mode, ensemble=label, selection=selection, rf_ref_fm=radii[reference],
                                               rf_fm=radii[targets[index]], delta_m=detail['slope'][index],
                                               delta_m_sd=np.sqrt(detail['slope_cov'][index,index]),
                                               fit_chi2_dof=record['chi2_dof'], Q=record['Q'], dof=record['dof']))
                    for key in ('coeff_draws', 'slope_draws', 'slope_cov'):
                        arrays[f'{prefix}_{selection}_ref{reference}_{key}'] = detail[key]
                arrays[f'{prefix}_z'] = distance
    for label in pair.LABELS:
        arrays[f'{label}_confs'] = inputs[label]['confs']
    results = [summarize(fits) for fits in groups.values()]
    plot(results)
    STAT.write_csv(ROOT/'reference_fits.csv', rows)
    STAT.write_csv(ROOT/'ensemble_comparison.csv', results)
    STAT.write_csv(ROOT/'length_slopes.csv', slope_rows)
    STAT.write_csv(ROOT/'joint_reference_check.csv', checks)
    np.savez_compressed(ROOT/'paired_results.npz', **arrays)
    hashes.update({str(PRIOR/name): prior_receipt['outputs_sha256'][name]
                   for name in ('compare_pair.py', 'named_fits.csv', 'fit_samples.npz')})
    hashes.update({str(path): STAT.checksum(path) for path in (*FIT.HASH_PATHS, pair.BASE/'compare_spacing.py')})
    STAT.write_json(ROOT/'complete.json',
                    dict(status='COMPLETE_DIAGNOSTIC', final_coefficient_approved=False,
                         joint_covariance_transport_verified=True, baseline_readback_verified=True,
                         representation='fundamental', block_size=1, relative_eigenvalue_cut=pair.SVDCUT,
                         input_sha256=hashes,
                         outputs_sha256={str(path.relative_to(ROOT)): STAT.checksum(path)
                                         for path in sorted(ROOT.rglob('*')) if path.suffix in ('.csv','.npz','.pdf','.png','.py')}))
    for row in results:
        print(row['mode'], row['selection'], f"{row['rf_ref_fm']:.5f}", f"{row['relative_percent']:+.3f}%",
              row['both_stages_pass'])


if __name__ == '__main__':
    main()
