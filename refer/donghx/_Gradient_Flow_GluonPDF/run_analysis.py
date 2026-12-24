"""Correlated GFRR length then flow fits on audited finite-a datasets."""
from itertools import product
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
SOURCE = WORK / 'wilson_line_H3_larger_rf_20261124'
BARE = WORK / 'quark_gf_adjacent_ref75_boot500_T0p8_1p1_20261122'
sys.path.insert(0, str(WORK / 'wilson_line_H3_three_ensemble_20261120/code'))
from analyze import design_matrix, statistics as stat

ENSEMBLES = {'C24P29': ('L24x72', 11), 'E32P29': ('L32x64', 12), 'F32P30': ('L32x96', 12)}
THRESHOLDS = (2, 2.5, 3)
CUT = 1e-8
QMIN = 0.01
SETTINGS = list(product((1, 2, 5), (None, CUT, 1e-6)))
INPUT_HASHES = {}
HASH_PATHS = (SOURCE / 'input_audit.json', SOURCE / 'complete.json',
              WORK / 'wilson_line_H3_three_ensemble_20261120/code/analyze.py',
              WORK / 'wilson_line_zmin_scan_20261119/code/scan_zmin.py',
              WORK / 'wilson_line_z_reference_audit_20261118/code/audit.py')


def track(path):
    expected = stat.checksum(path)
    INPUT_HASHES[str(path.relative_to(WORK))] = expected
    return expected


def gls(values, cov, design, cut):
    record, mapping, *_ = stat.fit(values, cov, design, cut)
    return record, mapping


def brief(record, prefix):
    return {f'{prefix}_{key}': record.get(key) for key in (
        'status', 'Q', 'chi2', 'chi2_dof', 'dof', 'sample_rank', 'effective_rank', 'model_condition')}


def error(draws, covariance):
    return float(np.sqrt(covariance(np.asarray(draws)[:, None])[0, 0]))


def paired_delta(center, draws, covariance):
    sd = error(draws, covariance)
    return dict(delta=float(center), paired_sd=sd, paired_pull=float(center / sd) if sd else None)


def two_stage(values, draws, distances, radii, targets, ref, covariance, cut, compare_h3=True):
    """Keep one free intercept per flow and propagate the correlated slope vector."""
    count, size = values.shape
    inverse_difference = 1 / radii[list(targets)] - 1 / radii[ref]
    assert count == len(inverse_difference) and size == len(distances)
    assert np.all(inverse_difference != 0) and np.all(np.diff(distances) > 0)
    design = np.column_stack([-distances, np.ones(size)])
    all_cov = covariance(draws.reshape(len(draws), -1))
    mapping = np.zeros((count, count * size))
    stage1 = []
    for index in range(count):
        pick = slice(index * size, (index + 1) * size)
        fit, linear_map = gls(values[index], all_cov[pick, pick], design, cut)
        stage1.append(dict(fit, flow=targets[index]))
        if linear_map is not None:
            mapping[index, pick] = linear_map[0]
    row = dict(status='stage1_unidentifiable', A=None, A_sd=None)
    if not all(item['status'] == 'identifiable' for item in stage1):
        return row, dict(stage1=stage1)
    slope = mapping @ values.ravel()
    slope_draws = draws.reshape(len(draws), -1) @ mapping.T
    slope_cov = covariance(slope_draws)
    np.testing.assert_allclose(slope_cov, mapping @ all_cov @ mapping.T, rtol=2e-7, atol=1e-13)
    np.testing.assert_allclose(slope, [item['d'] for item in stage1], rtol=1e-9, atol=1e-12)
    stage2, stage2_map = gls(slope, slope_cov, inverse_difference[:, None], cut)
    with np.errstate(divide='raise', invalid='raise'):
        pair_coeff = slope / inverse_difference
    row.update(stage1_Q_min=min(item['Q'] for item in stage1),
               stage1_chi2_dof_max=max(item['chi2_dof'] for item in stage1),
               pair_A_min=float(min(pair_coeff)), pair_A_max=float(max(pair_coeff)), **brief(stage2, 'flow'))
    details = dict(stage1=stage1, slope=slope, slope_cov=slope_cov, slope_draws=slope_draws,
                   x=inverse_difference, stage2=stage2)
    if stage2_map is None:
        row['status'] = 'stage2_unidentifiable'
        return row, details
    coeff_draws = (slope_draws @ stage2_map.T)[:, 0]
    np.testing.assert_allclose(error(coeff_draws, covariance), stage2['d_error'], rtol=1e-7, atol=1e-12)
    holdout = []
    if count >= 3:
        for idx in range(count):
            keep = np.arange(count) != idx
            trained, weight = gls(slope[keep], slope_cov[np.ix_(keep, keep)], inverse_difference[keep, None], cut)
            if weight is None:
                continue
            prediction = inverse_difference[idx] * trained['d']
            predicted_draws = (slope_draws[:, keep] @ weight.T)[:, 0] * inverse_difference[idx]
            holdout.append(dict(flow=targets[idx], train_Q=trained['Q'],
                                **paired_delta(slope[idx] - prediction, slope_draws[:, idx] - predicted_draws, covariance)))
    row.update(status='identifiable', A=stage2['d'], A_sd=stage2['d_error'],
               min_training_Q=min((item['train_Q'] for item in holdout), default=None),
               max_holdout_pull=max((abs(item['paired_pull']) for item in holdout if item['paired_pull'] is not None),
                                    default=None))
    details.update(coeff_draws=coeff_draws, holdout=holdout)
    if compare_h3:
        expected_design = design_matrix(distances, radii**2 / 8, list(targets) + [ref], ref)
        flat_draws = draws.reshape(len(draws), -1)
        for label, model in [('joint_linear', expected_design[:, :-1]), ('H3', expected_design)]:
            comparison, linear_map = gls(values.ravel(), all_cov, model, cut)
            row.update(brief(comparison, label))
            if linear_map is not None:
                row.update({f'{label}_A': comparison['d'], f'{label}_A_sd': comparison['d_error']})
                details[f'{label}_draws'] = (flat_draws @ linear_map.T)[:, 0]
        if 'H3_draws' in details:
            row.update({f'two_minus_H3_{key}': value for key, value in paired_delta(
                row['A'] - row['H3_A'], coeff_draws - details['H3_draws'], covariance).items()})
    return row, details


def check_implementation():
    random = np.random.default_rng(801)
    radii = np.asarray([.14, .16, .18, .20])
    distances = np.arange(4, 12) * .105
    means = np.array([.022, -.015, .005])[:, None] - .35 * (1 / radii[:3] - 1 / radii[3])[:, None] * distances
    draws = means + random.normal(0, 2e-4, (1000, *means.shape))
    measured, details = two_stage(means, draws, distances, radii, (0, 1, 2), 3, stat.jackknife_covariance, CUT)
    np.testing.assert_allclose([measured['A'], measured['H3_A'], measured['joint_linear_A']], .35, atol=1e-12)
    np.testing.assert_allclose([part['parameters'][1] for part in details['stage1']], means[:, 0] + details['slope'] * distances[0])
    transform = np.vstack([np.eye(3)[0] - np.eye(3)[1], np.eye(3)[2] - np.eye(3)[1], -np.eye(3)[1]])
    rebased, _ = two_stage(transform @ means, transform @ draws, distances, radii, (0, 2, 3), 1,
                           stat.jackknife_covariance, None)
    np.testing.assert_allclose([rebased['A'], rebased['H3_A']], .35, atol=1e-12)


def fit_window(logs, radii, zgrid, ens, targets, ref, lo, hi, cut, tag, block=1):
    flows = list(targets) + [ref]
    zrange = slice(lo, hi + 1)
    values = logs['mean'][list(targets), 0, zrange] - logs['mean'][ref, 0, zrange]
    draws = logs['replicas'][:, list(targets), 0, zrange] - logs['replicas'][:, ref, 0, zrange][:, None, :]
    z = zgrid[zrange]
    row, details = two_stage(values, draws, z, radii, targets, ref, stat.jackknife_covariance, cut)
    row.update(ensemble=ens, tag=tag, block=block, cut='full' if cut is None else cut,
               Ncfg=logs['Ncfg_used'], Nblocks=logs['Nblocks'], targets=list(targets), flow_indices=sorted(flows),
               rf_targets_fm=radii[list(targets)], ref=ref, rf_ref_fm=radii[ref],
               n_min=lo, n_max=hi, z_min_fm=z[0], z_max_fm=z[-1], n_lengths=len(z), zmin_over_rmax=z[0]/max(radii[flows]))
    details.update(z=z, values=values, draws=draws, errors=np.sqrt(np.diag(
        stat.jackknife_covariance(draws.reshape(len(draws), -1)))).reshape(values.shape))
    return row, details


def stage_pass(row):
    return (row['status'] == 'identifiable' and row['A'] > 0 and row['A_sd'] / row['A'] <= .1
            and min(row['stage1_Q_min'], row['flow_Q']) >= QMIN)


def robust_pass(row):
    return (stage_pass(row) and row['joint_linear_status'] == 'identifiable'
            and row['joint_linear_Q'] >= QMIN and row['min_training_Q'] is not None and row['min_training_Q'] >= QMIN
            and row['max_holdout_pull'] is not None and row['max_holdout_pull'] <= 3)


def first_length(zgrid, threshold):
    return int(np.searchsorted(zgrid, threshold + 1e-12, side='right'))


def plot_examples(examples, filename, kind):
    figure, axes = plt.subplots(1, len(examples), figsize=(5.1 * len(examples), 4.4), squeeze=False, layout='constrained')
    for axis, (row, details) in zip(axes[0], examples):
        rad = row['rf_ref_fm']
        if kind == 'flow':
            xx, yy = details['x'], details['slope']
            axis.errorbar(xx, yy, yerr=np.sqrt(np.diag(details['slope_cov'])), fmt='o', capsize=3, label='Length slopes')
            grid = np.linspace(min(0, min(xx)), max(0, max(xx)) * 1.08, 120)
            axis.plot(grid, row['A'] * grid, label=f"$A_F={row['A']:.5f}$; $Q={row['flow_Q']:.2g}$")
            axis.fill_between(grid, row['A'] * grid - row['A_sd'] * np.abs(grid), row['A'] * grid + row['A_sd'] * np.abs(grid), alpha=.2)
            for xpos, ypos, rf in zip(xx, yy, row['rf_targets_fm']):
                axis.annotate(f'{rf:.3f} fm', (xpos, ypos), xytext=(2, -12), textcoords='offset points', fontsize=8)
            axis.set(xlabel=r'$1/r_f - 1/r_{f,\mathrm{ref}}$ [fm$^{-1}$]', ylabel=r'$\Delta m$ [fm$^{-1}$]')
        else:
            for index, (fit, rf) in enumerate(zip(details['stage1'], row['rf_targets_fm'])):
                xx = details['z']
                color = f'C{index}'
                axis.errorbar(xx, details['values'][index], yerr=details['errors'][index], fmt='o', ms=4,
                              capsize=2, color=color, label=f'{rf:.3f} fm; $Q={fit["Q"]:.2g}$')
                axis.plot(xx, fit['parameters'][1] - fit['d'] * xx, color=color, ls='--')
            axis.set(xlabel=r'$|z|$ [fm]', ylabel=r'$\ln|R(z)|$')
        title = row['ensemble'] if kind != 'hadron' else row['ensemble'] + r' nucleon $P_z=0$ (diagnostic)'
        axis.set_title(title + f'  ($r_{{f,\mathrm{{ref}}}}={rad:.3f}$ fm)')
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    save_figure(figure, filename)


def save_figure(figure, filename):
    for extension in ('pdf', 'png'):
        figure.savefig(ROOT / 'figures' / f'{filename}.{extension}', dpi=165)
    plt.close(figure)


def plot_residuals(examples):
    figure, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=False, layout='constrained')
    for col, (row, details) in enumerate(examples):
        zgrid = details['z']
        for index, (fit, radius) in enumerate(zip(details['stage1'], row['rf_targets_fm'])):
            fitted = fit['parameters'][1] - fit['d'] * zgrid
            axes[0, col].plot(zgrid, (details['values'][index] - fitted) / details['errors'][index], 'o-',
                              ms=4, label=f'{radius:.3f} fm')
        axes[0, col].axhline(0, color='0.4', lw=.7)
        axes[0, col].set(title=row['ensemble'], xlabel=r'$|z|$ [fm]', ylabel=r'Length-fit residual / $\sigma_{\rm point}$')
        axes[0, col].legend(fontsize=8)
        pair_error = np.sqrt(np.diag(details['slope_cov'])) / abs(details['x'])
        axes[1, col].errorbar(row['rf_targets_fm'], details['slope'] / details['x'], yerr=pair_error,
                             fmt='o', capsize=3, label='Individual flow pairs')
        axes[1, col].axhline(row['A'], ls='--', label='Common flow fit')
        axes[1, col].set(xlabel=r'$r_f$ [fm]', ylabel=r'$\Delta m/(1/r_f-1/r_{f,\mathrm{ref}})$')
        axes[1, col].legend(fontsize=8)
        for axis in axes[:, col]:
            axis.grid(alpha=.2)
    figure.suptitle('Main-window residuals; plotted errors are marginal, fits are correlated')
    save_figure(figure, '04_fit_residuals')


def plot_stability(named, keys):
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), layout='constrained', sharex=True)
    for axis, ens in zip(axes, ENSEMBLES):
        for index, key in enumerate(keys):
            row = named[(ens, key)][0]
            for tag, offset, marker in [('A', -.12, 'o'), ('H3_A', .12, 's')]:
                quality = stage_pass(row) if tag == 'A' else row['H3_Q'] >= QMIN
                color = 'C0' if tag == 'A' else 'C1'
                axis.errorbar(index + offset, row[tag], yerr=row[tag + '_sd'], color=color, fmt=marker,
                              capsize=3, mfc=color if quality else 'none', label=tag if index == 0 else None)
        axis.set_title(ens)
        axis.set_xticks(range(len(keys)), [f'>{key.removeprefix("base_")} $r_{{ref}}$' for key in keys])
        axis.set_ylabel(r'$A_F$ (two-stage / H3)')
        axis.grid(alpha=.2)
    axes[0].legend(loc='best')
    figure.suptitle('Identical inputs and reference; open markers fail model-quality checks')
    save_figure(figure, 'length_stability')


def audit_hadron(radii):
    audits, slope_rows = [], []
    for ens, (key, hi) in ENSEMBLES.items():
        sources = {}
        for path in sorted((BARE / key).glob('*/02_matrix_elements/piecewise_bare.npz')):
            with np.load(path, allow_pickle=False) as data:
                rf = float(data['rf_fm'])
                idx = int(np.argmin(abs(radii - rf)))
                if idx >= 4 or abs(radii[idx] - rf) > 3e-7:
                    continue
                assert idx not in sources
                track(path)
                p0 = list(data['pz_values']).index(0)
                axes = (data['confs'], data['boot_indices'], data['delta_z_values'], float(data['a_fm']))
                sources[idx] = (axes, data['M_selected'][p0], data['M_boot_selected'][:, p0],
                                data['quality_accepted'][p0] & data['selected_complete'][p0], data['fallback_fraction'][p0])
        assert set(sources) == {0, 1, 2, 3}
        target = (0, 1, 2)
        ref = 3
        axes = sources[ref][0]
        for values in sources.values():
            for axis, other in zip(axes, values[0]):
                np.testing.assert_array_equal(axis, other)
        confs, indices, lengths, spacing = axes
        np.testing.assert_array_equal(lengths, np.arange(len(lengths)))
        lo = first_length(lengths * spacing, 2 * radii[ref])
        logs, bootlogs, goods, fallbacks = [], [], [], []
        for idx in (0, 1, 2, 3):
            _, mean, samples, good, fallback = sources[idx]
            center_mod = np.abs(mean)
            boot_mod = np.abs(samples)
            safe = (np.isfinite(center_mod) & (center_mod > 0) & np.all(np.isfinite(boot_mod) & (boot_mod > 0), axis=0))
            safe &= center_mod > 3 * boot_mod.std(axis=0, ddof=1)
            good = good & safe & good[0] & safe[0]
            goods.append(good)
            fallbacks.append(np.maximum(fallback, fallback[0]))
            with np.errstate(divide='ignore', invalid='ignore'):
                logs.append(np.log(center_mod) - np.log(center_mod[0]))
                bootlogs.append(np.log(boot_mod) - np.log(boot_mod[:, [0]]))
        good = np.all(goods, axis=0)
        keep = np.flatnonzero(good & (lengths >= lo) & (lengths <= hi))
        audit = dict(ensemble=ens, momentum=0, Ncfg=len(confs), Nboot=len(indices), rf_ref_fm=radii[ref],
                     eligible_n=keep, eligible_n_by_pair=[np.flatnonzero(goods[i] & goods[ref] & (lengths >= lo) & (lengths <= hi)) for i in target],
                     status='insufficient_lengths', highest_fallback_fraction_all_flows=None)
        if len(keep):
            audit['highest_fallback_fraction_all_flows'] = np.max(np.array(fallbacks)[:, keep])
        if len(keep) >= 4 and np.all(np.diff(keep) == 1):
            means, draws = np.asarray(logs), np.stack(bootlogs, axis=1)
            diff = means[:3, keep] - means[ref, keep]
            paired = draws[:, :3, keep] - draws[:, ref, keep][:, None, :]
            def covariance(samples):
                return np.cov(samples, rowvar=False, ddof=1).reshape(samples.shape[1], samples.shape[1])
            row, details = two_stage(diff, paired, keep * spacing, radii, target, ref, covariance, CUT, compare_h3=False)
            if row['status'] == 'identifiable':
                audit.update(row, status='diagnostic_only_existing_bare_fallback')
                row.update(ensemble=ens, rf_targets_fm=radii[list(target)], rf_ref_fm=radii[ref])
                details.update(z=keep * spacing, values=diff,
                               errors=paired.std(axis=0, ddof=1))
                slope_rows.extend(make_slope_rows(row, details))
                plot_examples([(row, details)], 'P0_C24_length_diagnostic', 'hadron')
        audits.append(audit)
    return audits, slope_rows


def make_slope_rows(row, details):
    return [dict(ensemble=row['ensemble'], tag=row.get('tag', 'P0_bare_diagnostic'),
                 n_min=row.get('n_min'), n_max=row.get('n_max'), rf_ref_fm=row['rf_ref_fm'], target=fit['flow'],
                 rf_fm=rf, intercept=fit['parameters'][1], delta_m_per_fm=fit['d'], delta_m_sd=fit['d_error'],
                 inv_rf_delta_per_fm=xx, pair_A=fit['d']/xx, pair_A_sd=fit['d_error']/abs(xx),
                 **brief(fit, 'length'))
            for fit, rf, xx in zip(details['stage1'], row['rf_targets_fm'], details['x'])]


def main():
    check_implementation()
    for path in HASH_PATHS:
        track(path)
    audit = json.loads((SOURCE / 'input_audit.json').read_text())
    source_receipt = json.loads((SOURCE / 'complete.json').read_text())
    assert audit['status'] == 'PASS_ALL_PAIRED'
    assert INPUT_HASHES[str((SOURCE / 'input_audit.json').relative_to(WORK))] == source_receipt['inputs_sha256'][str(SOURCE / 'input_audit.json')]
    assert INPUT_HASHES[str(HASH_PATHS[2].relative_to(WORK))] == source_receipt['inputs_sha256'][str(HASH_PATHS[2])]
    assert INPUT_HASHES[str(HASH_PATHS[4].relative_to(WORK))] == source_receipt['inputs_sha256'][str(HASH_PATHS[4])]
    (ROOT / 'figures').mkdir(exist_ok=True)
    scan, named, named_variations, variations, robustness, shifts, samples = [], {}, [], [], [], [], {}
    names = [f'base_{ratio:g}' for ratio in THRESHOLDS]
    for ens, (_, hi) in ENSEMBLES.items():
        path = SOURCE / 'data' / f'{ens}.npz'
        assert track(path) == audit['ensembles'][ens]['combined_sha256']
        with np.load(path, allow_pickle=False) as file:
            raw, confs, radii, z = (file[key] for key in ('raw', 'confs', 'radii', 'z'))
            np.testing.assert_array_equal(file['reps'], ['fundamental', 'adjoint'])
            assert hi < int(file['nspace']) / 2 and len(z) > hi
        assert len(set(confs)) == len(confs) == len(raw) == audit['ensembles'][ens]['nconf']
        assert np.all(np.isfinite(raw)) and np.allclose(raw[..., 0], 1, rtol=0, atol=1e-14)
        np.testing.assert_allclose(radii, audit['ensembles'][ens]['radii'], atol=1e-14, rtol=0)
        logs_by_block = {block: stat.log_statistics(raw, confs, block) for block in (1, 2, 5)}
        for ratio, tag in zip(THRESHOLDS, names):
            lo = first_length(z, ratio * radii[3])
            named[(ens, tag)] = fit_window(logs_by_block[1], radii, z, ens, (0, 1, 2), 3, lo, hi, CUT, tag)
        comparison_lo = first_length(z, 2 * radii[5])
        for ref in (3, 4, 5):
            tag = f'fixed_targets_ref{ref}'
            named[(ens, tag)] = fit_window(logs_by_block[1], radii, z, ens, (0, 1, 2), ref, comparison_lo, hi, CUT, tag)
        for start, ref in [(0, 5), (0, 7)]:
            for ratio in (2, 3):
                tag = f'wide_{start}_{ref}_z{ratio}'
                lo = first_length(z, ratio * radii[ref])
                named[(ens, tag)] = fit_window(logs_by_block[1], radii, z, ens, tuple(range(start, ref)), ref, lo, hi, CUT, tag)

        for (ensemble, tag), (reference, _) in named.items():
            if ensemble == ens:
                for block, cut in SETTINGS:
                    checked, _ = fit_window(logs_by_block[block], radii, z, ens, reference['targets'], reference['ref'],
                                            reference['n_min'], reference['n_max'], cut, tag, block)
                    named_variations.append(checked)

        for ref in range(3, len(radii)):
            lower = first_length(z, 2 * radii[ref])
            for start in range(ref - 2):
                targets = tuple(range(start, ref))
                for lo in range(lower, hi - 2):
                    for upper in range(lo + 3, hi + 1):
                        row, detail = fit_window(logs_by_block[1], radii, z, ens, targets, ref, lo, upper, CUT, 'scan')
                        row.update(passes_both_stages=stage_pass(row), passes_joint_and_holdout=robust_pass(row))
                        scan.append(row)
                        if not row['passes_joint_and_holdout']:
                            continue
                        key = (start, ref, lo, upper)
                        checks = []
                        for block, cut in SETTINGS:
                            result, _ = fit_window(logs_by_block[block], radii, z, ens, targets, ref, lo, upper, cut,
                                                   'scan_robustness', block)
                            checks.append(robust_pass(result))
                            variations.append(result)
                        row['all_9_joint_and_holdout'] = all(checks)
                        if all(checks):
                            robustness.append((ens, key, row, detail['coeff_draws']))
        for lhs, rhs in [('base_2', 'base_2.5'), ('base_2.5', 'base_3'), ('base_2', 'base_3'),
                         ('fixed_targets_ref3', 'fixed_targets_ref4'), ('fixed_targets_ref3', 'fixed_targets_ref5')]:
            before, before_details = named[(ens, lhs)]
            after, after_details = named[(ens, rhs)]
            for field, drawname in [('A', 'coeff_draws'), ('H3_A', 'H3_draws')]:
                if field in before and field in after and drawname in before_details and drawname in after_details:
                    shifts.append(dict(ensemble=ens, before=lhs, after=rhs, estimator=field, before_A=before[field],
                                       after_A=after[field], **paired_delta(after[field] - before[field],
                                       after_details[drawname] - before_details[drawname], stat.jackknife_covariance)))
        samples[f'{ens}_conf_ids'] = confs
        print(f'{ens}: {len(confs)} configurations, scan complete', flush=True)

    for ens, key, row, draw in robustness:
        stable_z, stable_flow = [], []
        for other_ens, other_key, other, other_draw in robustness:
            if other_ens != ens or key == other_key:
                continue
            same_flow = key[:2] == other_key[:2]
            same_z = key[2:] == other_key[2:]
            neighbor_z = same_flow and sum(abs(x - y) for x, y in zip(key[2:], other_key[2:])) == 1
            neighbor_flow = same_z and (sum(abs(x - y) for x, y in zip(key[:2], other_key[:2])) == 1
                                        or abs(key[0] - other_key[0]) == 1 and key[1] - key[0] == other_key[1] - other_key[0])
            if neighbor_z or neighbor_flow:
                change = paired_delta(other['A'] - row['A'], other_draw - draw, stat.jackknife_covariance)
                if change['paired_pull'] is not None and abs(change['paired_pull']) <= 3 and abs(change['delta']) <= .03 * row['A']:
                    (stable_z if neighbor_z else stable_flow).append(list(other_key))
        row.update(stable_z_neighbors=stable_z, stable_flow_neighbors=stable_flow,
                   stable_both=bool(stable_z and stable_flow))
    candidates = [row for _, _, row, _ in robustness]
    basics = [named[(ens, 'base_2')] for ens in ENSEMBLES]
    plot_examples(basics, '01_length_fits', 'length')
    plot_examples(basics, '02_flow_fits', 'flow')
    plot_examples([named[(ens, 'base_3')] for ens in ENSEMBLES], '03_long_z_flow_fits', 'flow')
    plot_residuals(basics)
    plot_stability(named, names)
    hadron, hadron_slopes = audit_hadron(radii)
    stat.write_csv(ROOT / 'P0_audit.csv', hadron)
    if hadron_slopes:
        stat.write_csv(ROOT / 'P0_slopes_diagnostic.csv', hadron_slopes)
    stat.write_csv(ROOT / 'window_scan.csv', scan)
    if variations:
        stat.write_csv(ROOT / 'covariance_checks.csv', variations)
    stat.write_csv(ROOT / 'fits.csv', [entry[0] for entry in named.values()])
    stat.write_csv(ROOT / 'named_covariance_checks.csv', named_variations)
    stat.write_csv(ROOT / 'paired_shifts.csv', shifts)
    stat.write_csv(ROOT / 'length_slopes.csv', [row for item in named.values() for row in make_slope_rows(*item)])
    holdouts = [dict(ensemble=ens, tag=tag, **item)
                for (ens, tag), (_, details) in named.items() for item in details.get('holdout', [])]
    stat.write_csv(ROOT / 'heldout_flow.csv', holdouts)
    for (ens, tag), (_, detail) in named.items():
        for quantity in ('values', 'draws', 'slope_draws', 'slope_cov', 'coeff_draws', 'H3_draws', 'z', 'x'):
            if quantity in detail:
                samples[f'{ens}_{tag}_{quantity}'] = detail[quantity]
    np.savez_compressed(ROOT / 'paired_samples.npz', **samples)
    counts = {ens: {field: sum(bool(row.get(field, False)) for row in scan if row['ensemble'] == ens)
                    for field in ('passes_both_stages', 'passes_joint_and_holdout', 'all_9_joint_and_holdout', 'stable_both')}
              for ens in ENSEMBLES}
    for ens in ENSEMBLES:
        counts[ens]['scanned'] = sum(row['ensemble'] == ens for row in scan)
    stat.write_json(ROOT / 'summary.json', dict(named=[item[0] for item in named.values()], scan_counts=counts,
                    covariance_robust_candidates=candidates, P0=hadron, final_coefficient_approved=False,
                    input_sha256=INPUT_HASHES, analysis_sha256=stat.checksum(Path(__file__))))
    print(json.dumps(counts, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
