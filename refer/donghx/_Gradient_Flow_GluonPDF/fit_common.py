"""H3 fits on identical physical flow-time and length intervals."""

from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'wilson_line_Fig4_ref022_four_ensembles_20261217'
spec = spec_from_file_location('common_flow_input', SOURCE / 'plot.py')
source = module_from_spec(spec)
spec.loader.exec_module(source)
stat, plt = source.stat, source.plt
design_matrix = source.fit.design_matrix
spec = spec_from_file_location(
    'h3_three_flow_holdout',
    ROOT.parent / 'wilson_line_H3_upper3_20261120/code/analyze_upper3.py')
upper3 = module_from_spec(spec)
spec.loader.exec_module(upper3)
RADII = np.array(source.COMMON)
TIMES = RADII**2 / 8
UPPER = 1.17
LOWERS = (.66, .70, .74, .78, .82)
MAIN = (2, 5)
UPPER_THREE = (3, 5)
MAIN_LOWER = .78
PRIMARY = (1, 1e-8)
CUTS = (None, 1e-8, 1e-6)


def evaluate(logs, z, rep, indices, lower, cut, model):
    ref = indices[-1]
    targets = list(indices[:-1])
    keep = (z > lower + 1e-12) & (z <= UPPER + 1e-12)
    distances = z[keep]
    assert len(distances) >= 4 and distances[0] >= 3 * RADII[ref]
    mean = logs['mean'][:, rep, :][:, keep]
    replicas = logs['replicas'][:, :, rep, :][:, :, keep]
    values = (mean[targets] - mean[ref]).ravel()
    draws = (replicas[:, targets] - replicas[:, ref:ref+1]).reshape(len(replicas), -1)
    cov = stat.jackknife_covariance(draws)
    design = design_matrix(distances, TIMES, indices, ref)
    if model == 'leading':
        design = design[:, :-1]
    result, mapping, white, _ = stat.fit(values, cov, design, cut)
    if mapping is None:
        return result, None, None
    parameters = draws @ mapping.T
    np.testing.assert_allclose(np.std(parameters, axis=0)*np.sqrt(len(draws)-1),
                               result['parameter_errors'], rtol=2e-6, atol=1e-10)
    scaled = white @ design
    scale = np.linalg.norm(scaled, axis=0)
    q, r = np.linalg.qr(scaled / scale)
    check = np.linalg.solve(r, q.T @ (white @ values)) / scale
    np.testing.assert_allclose(check, result['parameters'], rtol=2e-6, atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(white @ (values - design @ check))**2,
                               result['chi2'], rtol=2e-6, atol=1e-8)
    result.update(z_min_fm=distances[0], z_max_fm=distances[-1], nlengths=len(distances),
                  delta_m=result['d']/np.sqrt(8), delta_m_error=result['d_error']/np.sqrt(8))
    if model == 'H3':
        result.update(k3=result['parameters'][-1], k3_error=result['parameter_errors'][-1])
    detail = (distances, values.reshape(len(targets), -1),
              np.sqrt(np.diag(cov)).reshape(len(targets), -1),
              (design @ result['parameters']).reshape(len(targets), -1))
    return result, parameters, detail


def holdouts(logs, z, rep, indices):
    keep = (z > MAIN_LOWER + 1e-12) & (z <= UPPER + 1e-12)
    mean = logs['mean'][list(indices), rep, :][:, keep]
    replicas = logs['replicas'][:, list(indices), rep, :][:, :, keep]
    values = (mean[:-1] - mean[-1]).ravel()
    draws = (replicas[:, :-1] - replicas[:, -1:]).reshape(len(replicas), -1)
    times = TIMES[list(indices)]
    for omitted, idx in enumerate(indices):
        if len(indices) == 3:
            # The historical three-flow helper uses indices 1–3 and anchor 3.
            indexed_times = np.r_[TIMES[0], times]
            result, _ = upper3.internal_holdout(values, draws, z[keep], indexed_times, omitted+1)
        else:
            result = upper3.previous.holdout(values, draws, z[keep], times, omitted)
        yield dict(omitted_rf_fm=RADII[idx], **result)


def make_figures(rows, fit_curves):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), sharex=True, layout='constrained')
    for panels, rep, symbol in zip(axes.T, source.base.REPS, ('F', 'A')):
        for ensemble in source.ENSEMBLES:
            data = [row for row in rows if row['ensemble'] == ensemble
                    and row['representation'] == rep and row['model'] == 'H3'
                    and row['block_size'] == PRIMARY[0] and row['relative_cut'] == PRIMARY[1]
                    and (row['flow_start'], row['flow_end']) == MAIN]
            panels[0].errorbar(LOWERS, [r['d'] for r in data], [r['d_error'] for r in data],
                               fmt='o-', capsize=2, label=ensemble)
            panels[1].plot(LOWERS, [r['chi2_dof'] for r in data], 'o-')
        panels[0].set(title=rep.capitalize(), ylabel=fr'$d_{symbol}$')
        panels[0].legend(ncol=2, fontsize=9)
        panels[1].set(yscale='log', ylabel=r'$\chi^2/\mathrm{dof}$', xlabel=r'$z_{\min}$ [fm]')
        for panel in panels:
            panel.grid(alpha=.2)
    fig.suptitle(r'H3, $r_f=0.16,0.18,0.20,0.22$ fm, $z_{\max}=1.17$ fm')
    fig.savefig(ROOT / 'H3_z_window_scan.pdf')
    plt.close(fig)

    for name, (first, last) in (('H3_joint_fits', MAIN), ('H3_upper_three_fits', UPPER_THREE)):
        fig, axes = plt.subplots(4, 2, figsize=(11.5, 12), layout='constrained')
        for index, ensemble in enumerate(source.ENSEMBLES):
            for j, (rep, symbol) in enumerate(zip(source.base.REPS, ('F', 'A'))):
                row, (z, observed, errors, fitted) = fit_curves[ensemble, rep, first, last]
                ax = axes[index, j]
                for flow, rf in enumerate(RADII[first:last]):
                    color = f'C{flow}'
                    ax.errorbar(z, observed[flow], errors[flow], fmt='o', ms=3, capsize=2,
                                color=color, label=f'{rf:.2f} fm')
                    ax.plot(z, fitted[flow], color=color)
                ax.set(title=fr"{ensemble} {symbol}, $\chi^2/\mathrm{{dof}}={row['chi2_dof']:.2f}$",
                       xlabel=r'$z$ [fm]', ylabel=fr'$D_{symbol}(z,r_f)$')
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
        fig.suptitle(r'H3, $0.78<z\leq 1.17$ fm, $r_{f,\rm ref}=0.22$ fm')
        fig.savefig(ROOT / f'{name}.pdf')
        plt.close(fig)


def main():
    source_manifest = json.loads((SOURCE / 'manifest.json').read_bytes())
    for name, digest in source_manifest['source_sha256'].items():
        assert stat.checksum(Path(name)) == digest, name
    assert stat.checksum(SOURCE/'fit_samples.npz') == source_manifest['output_sha256']['fit_samples.npz']
    datasets, _, _ = source.collect()
    rows, arrays, curves, shifts, predictions = [], {}, {}, [], []
    windows = [(i, j) for i, j in combinations(range(len(RADII)), 2) if j-i >= 2]
    with np.load(SOURCE/'fit_samples.npz', allow_pickle=False) as prior:
        for ensemble, data in datasets.items():
            confs = data['confs']
            np.testing.assert_array_equal(confs, prior[ensemble+'_conf_ids'])
            arrays[ensemble+'_conf_ids'] = confs
            flows = [f for f in data['flows'] if f['rf_fm'] in RADII]
            np.testing.assert_array_equal([f['rf_fm'] for f in flows], RADII)
            size = min(len(f['z']) for f in flows)
            z = flows[0]['z'][:size]
            for f in flows:
                np.testing.assert_allclose(f['z'][:size], z, atol=1e-14, rtol=0)
            raw = np.stack([f['raw'][..., :size] for f in flows], axis=1)
            for block in (1, 2, 5):
                logs = stat.log_statistics(raw, confs, block)
                for rep_index, rep in enumerate(source.base.REPS):
                    for lower in LOWERS:
                        for first, last in windows:
                            indices = tuple(range(first, last+1))
                            reference_window = (first, last) in (MAIN, UPPER_THREE) and lower == MAIN_LOWER
                            if block != 1 and not reference_window:
                                continue
                            settings = [('H3', cut) for cut in CUTS] if reference_window else [('H3', PRIMARY[1])]
                            if reference_window and block == 1:
                                settings.append(('leading', PRIMARY[1]))
                                predictions.extend(dict(
                                    ensemble=ensemble, representation=rep,
                                    rf_min_fm=RADII[first], rf_max_fm=RADII[last],
                                    z_lower_exclusive_fm=lower, z_upper_inclusive_fm=UPPER, **value)
                                    for value in holdouts(logs, z, rep_index, indices))
                            for model, cut in settings:
                                result, draws, detail = evaluate(logs, z, rep_index, indices,
                                                                 lower, cut, model)
                                key = f'{ensemble}_{rep}_{model}_{first}{last}_{lower:.2f}_b{block}_c{cut}'
                                row = dict(
                                    ensemble=ensemble, representation=rep, model=model,
                                    flow_start=first, flow_end=last, nflows=len(indices),
                                    radii_fm=RADII[list(indices)], times_fm2=TIMES[list(indices)],
                                    reference_fm=RADII[last], z_lower_exclusive_fm=lower,
                                    z_upper_inclusive_fm=UPPER, block_size=block, relative_cut=cut,
                                    nconf=logs['Ncfg_used'], nblocks=logs['Nblocks'],
                                    **result)
                                rows.append(row)
                                if draws is not None:
                                    arrays[key] = draws
                                if reference_window and model == 'H3' and (block, cut) == PRIMARY:
                                    curves[ensemble, rep, first, last] = (row, detail)
            print('COMPLETE', ensemble, len(confs), flush=True)
    for (ensemble, rep, lo, hi), (baseline, _) in curves.items():
        if (lo, hi) != MAIN:
            continue
        base_key = f'{ensemble}_{rep}_H3_{MAIN[0]}{MAIN[1]}_{MAIN_LOWER:.2f}_b1_c1e-08'
        for first, last in windows:
            row = next(r for r in rows if r['ensemble'] == ensemble and r['representation'] == rep
                       and r['model'] == 'H3' and r['block_size'] == PRIMARY[0]
                       and r['relative_cut'] == PRIMARY[1] and r['z_lower_exclusive_fm'] == MAIN_LOWER
                       and (r['flow_start'], r['flow_end']) == (first, last))
            key = f'{ensemble}_{rep}_H3_{first}{last}_{MAIN_LOWER:.2f}_b1_c1e-08'
            difference = arrays[key][:, 0] - arrays[base_key][:, 0]
            shifts.append(dict(ensemble=ensemble, representation=rep,
                               rf_min_fm=RADII[first], rf_max_fm=RADII[last],
                               d_shift=row['d']-baseline['d'],
                               paired_sd=source.fit.error(difference, stat.jackknife_covariance)))
    stat.write_csv(ROOT/'coefficients.csv', rows)
    stat.write_csv(ROOT/'paired_flow_window_shifts.csv', shifts)
    stat.write_csv(ROOT/'leave_one_flow.csv', predictions)
    np.savez_compressed(ROOT/'fit_samples.npz', **arrays)
    make_figures(rows, curves)
    stat.write_json(ROOT/'manifest.json', dict(
        created_at=datetime.now().astimezone().isoformat(), radii_fm=RADII, times_fm2=TIMES,
        source_manifest_sha256=stat.checksum(SOURCE/'manifest.json'),
        script_sha256=stat.checksum(Path(__file__)), primary_block=PRIMARY[0],
        primary_relative_cut=PRIMARY[1], tested_lower_bounds_fm=LOWERS,
        upper_inclusive_fm=UPPER, main_lower_exclusive_fm=MAIN_LOWER,
        main_radii_fm=RADII[MAIN[0]:MAIN[1]+1],
        upper_three_radii_fm=RADII[UPPER_THREE[0]:UPPER_THREE[1]+1],
        holdout_code_sha256={str(path): stat.checksum(path) for path in
                             (Path(upper3.__file__), Path(upper3.previous.__file__))},
        fit_count=len(rows), holdout_count=len(predictions),
        outputs_sha256={p.name: stat.checksum(p) for p in ROOT.iterdir()
                        if p.suffix in ('.csv', '.npz', '.pdf')}))


if __name__ == '__main__':
    main()
