"""Compare the Landau straight-line results in arXiv:2611.41421v1, Sec. 3.4."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PILOT = WORK / 'landau_wilson_C24_F32_theta_pilot_20261202'
FULL = WORK / 'wilson_line_H3_larger_rf_20261124'
PAPER = Path('/tmp/gfrr_2611.41421v1.pdf')
sys.path.insert(0, str(PILOT))
import analyze_thresholds as threshold

FIT = threshold.fit
STAT = FIT.stat
REPS = ('fundamental', 'adjoint')
PUBLISHED = {'C24P29': (0.329408, 0.000050, 0.746420, 0.000153, 2.26594, 0.00034),
             'F32P30': (0.330848, 0.000058, 0.745289, 0.000181, 2.25267, 0.00039)}
CUT = 1.e-8
QM = 0.01


def pilot_lines():
    threshold.verify_sources()
    request = json.loads((PILOT / 'request.json').read_bytes())
    source = STAT.checksum(PILOT / 'source_lock.json')
    datasets = []
    with np.load(PILOT / 'paired_ensemble_data.npz', allow_pickle=False) as previous:
        for label in PUBLISHED:
            tasks = [task for task in request['tasks'] if task['ensemble'] == label]
            records = []
            confs = np.array([task['item']['conf_id'] for task in tasks])
            np.testing.assert_array_equal(confs, previous[f'{label}_confs'])
            for task in tasks:
                expected_f, expected_theta = threshold.read_complete(task, source)
                marker, = (PILOT / 'runs' / f"task{task['index']:02d}").glob('job*/complete.json')
                record = json.loads(marker.read_bytes())
                flows = []
                for step in record['results']:
                    measured = []
                    for entry in step['measurements']:
                        with np.load(PILOT / entry['path'], allow_pickle=False) as w:
                            np.testing.assert_array_equal(w['directions'], ['x', 'y', 'z'])
                            np.testing.assert_array_equal(w['signs'], [1, -1])
                            lines = np.stack([w[rep].real for rep in REPS])
                            assert lines.shape == (2, 3, 2, task['line_nmax']+1)
                            assert np.isfinite(lines).all() and np.all(lines[..., 0] == 1.)
                            measured.append(lines.mean(axis=(1, 2)))
                    flows.append(measured)
                record = np.asarray(flows).transpose(1, 0, 2, 3)
                np.testing.assert_array_equal(record[:, :, 0], expected_f)
                records.append(record)
                np.testing.assert_array_equal(expected_theta, previous[f'{label}_theta'][len(records)-1])
            raw = np.asarray(records)
            np.testing.assert_array_equal(raw[:, :, :, 0], previous[f'{label}_W'])
            z = np.arange(raw.shape[-1]) * tasks[0]['spacing']
            for index, name in enumerate(('paper_radii_theta12', 'paper_radii_theta14')):
                datasets.append(dict(case=name, ensemble=label, confs=confs, z=z,
                                     radii=np.asarray(request['rf_fm']), raw=raw[:, index]))
    return datasets


def full_lines():
    audit = json.loads((FULL / 'input_audit.json').read_bytes())
    assert audit['status'] == 'PASS_ALL_PAIRED'
    datasets = []
    for label, (_, length) in FIT.ENSEMBLES.items():
        path = FULL / 'data' / f'{label}.npz'
        entry = audit['ensembles'][label]
        assert STAT.checksum(path) == entry['combined_sha256']
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['reps'], REPS)
            assert len(data['confs']) == entry['nconf']
            datasets.append(dict(case='nearby_radii_full_statistics', ensemble=label,
                                 confs=data['confs'], z=data['z'][:length+1], radii=data['radii'][:4],
                                 raw=data['raw'][:, :4, :, :length+1]))
    return datasets


def stage_fits(data, stats, indices):
    radii, z = data['radii'], data['z'][indices]
    mean = stats['mean'][..., indices]
    replicas = stats['replicas'][..., indices]
    difference = mean[:-1] - mean[-1]
    draws = replicas[:, :-1] - replicas[:, [-1]]
    assert np.isfinite(difference).all() and np.isfinite(draws).all()
    fits, details = [], []
    for rep in range(len(REPS)):
        values, samples = difference[:, rep], draws[:, :, rep]
        row, detail = FIT.two_stage(values, samples, z, radii, tuple(range(len(radii)-1)),
                                    len(radii)-1, STAT.jackknife_covariance, CUT, compare_h3=False)
        assert row['status'] == 'identifiable', row
        detail.update(z=z, difference=values,
                      difference_err=np.sqrt(np.diag(STAT.jackknife_covariance(
                          samples.reshape(len(samples), -1)))).reshape(values.shape))
        fits.append(row)
        details.append(detail)
    return fits, details


def summary(data, indices, tag, fits, details):
    f, a = fits
    jf, ja = (detail['coeff_draws'] for detail in details)
    ratio = a['A'] / f['A']
    ratio_error = FIT.error(ja / jf, STAT.jackknife_covariance)
    z = data['z'][indices]
    row = dict(case=data['case'], ensemble=data['ensemble'], window=tag, nconf=len(data['confs']),
               z_min=z[0], z_max=z[-1], z_count=len(z), z_fm=z, rf_fm=data['radii'],
               A_A_over_A_F=ratio, ratio_jk_sd=ratio_error,
               casimir_offset_percent=100*(ratio/2.25-1))
    for name, fit in zip(REPS, fits):
        row.update({f'{name}_{key}': fit[key] for key in (
            'A', 'A_sd', 'stage1_chi2_dof_max', 'stage1_Q_min', 'flow_chi2_dof', 'flow_dof', 'flow_Q')})
        row[f'{name}_fit_pass'] = min(fit['stage1_Q_min'], fit['flow_Q']) >= QM
    return row


def compare_ensembles(rows):
    groups = {(row['case'], row['window']) for row in rows}
    comparison = []
    for case, window in sorted(groups):
        selected = {row['ensemble']: row for row in rows if (row['case'], row['window']) == (case, window)}
        coarse, fine = selected['C24P29'], selected['F32P30']
        for rep in REPS:
            a, b = coarse[f'{rep}_A'], fine[f'{rep}_A']
            da, db = coarse[f'{rep}_A_sd'], fine[f'{rep}_A_sd']
            ratio_sd = np.hypot(db/a, b*da/a**2)
            comparison.append(dict(case=case, window=window, representation=rep, C24=a, F32=b,
                                   delta_F32_minus_C24=b-a, delta_sd=np.hypot(da, db),
                                   relative_percent=100*(b/a-1), relative_percent_sd=100*ratio_sd,
                                   both_fit_pass=coarse[f'{rep}_fit_pass'] and fine[f'{rep}_fit_pass']))
    return comparison


def draw_fig4(fits_by_case):
    figure, axes = FIT.plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    colors = ['#633b90', '#2465a7', '#168e7d', '#a76d17']
    for index, (rep, panels) in enumerate(zip(REPS, axes)):
        length_axis, flow_axis = panels
        fit, detail, radii = fits_by_case[index]
        z = detail['z']
        for i, (radius, first, color) in enumerate(zip(radii[:-1], detail['stage1'], colors)):
            length_axis.errorbar(z, detail['difference'][i], yerr=detail['difference_err'][i],
                                 fmt='o', ms=3, capsize=2, color=color, label=f'{radius:.2f} fm')
            slope, intercept = first['parameters']
            length_axis.plot(z, intercept-slope*z, color=color, lw=1)
        x = np.linspace(0, detail['x'].max()*1.05, 100)
        paper = PUBLISHED['F32P30'][2*index]
        flow_axis.plot(x, fit['A']*x, color='#2465a7', label=fr'Our $A_R$ = {fit["A"]:.6f}')
        flow_axis.plot(x, paper*x, '--', color='#646464', label=fr'Paper $A_R$ = {paper:.6f}')
        for i, color in enumerate(colors):
            flow_axis.errorbar(detail['x'][i], detail['slope'][i], yerr=np.sqrt(detail['slope_cov'][i, i]),
                               fmt='o', ms=4, mfc='white', capsize=2, color=color)
        length_axis.set(title=f'{rep.capitalize()} | length fits', xlabel=r'$|z|$ [fm]',
                        ylabel=r'$\ln|W(r_f)/W(r_{f,\mathrm{ref}})|$')
        flow_axis.set(title=fr'{rep.capitalize()} | $\chi^2/\mathrm{{dof}}={fit["flow_chi2_dof"]:.1f}$',
                      xlabel=r'$1/r_f-1/r_{f,\mathrm{ref}}$ [fm$^{-1}$]', ylabel=r'$\Delta m$ [fm$^{-1}$]')
        for axis in panels:
            axis.grid(alpha=.22)
            axis.legend(fontsize=8)
    figure.suptitle(r'F32P30 | 12 configurations | $\theta \leq 10^{-14}$ | $r_{f,\mathrm{ref}}=0.20$ fm')
    figure.savefig(ROOT / 'F32P30_two_stage_comparison.pdf')
    FIT.plt.close(figure)


def main():
    rows, scan, slopes, samples = [], [], [], {}
    for data in [*pilot_lines(), *full_lines()]:
        stats = STAT.log_statistics(data['raw'], data['confs'], 1)
        z, radii = data['z'], data['radii']
        names = {'native_extent': (0.40, z[-1]), 'common_upper_0p93fm': (0.40, .93)}
        for tag, (low, high) in names.items():
            indices = np.flatnonzero((z > low+1.e-12) & (z <= high+1.e-12))
            assert np.all(z[indices] > 2*radii[-1])
            fits, details = stage_fits(data, stats, indices)
            row = summary(data, indices, tag, fits, details)
            rows.append(row)
            for rep, fit, detail in zip(REPS, fits, details):
                samples[f"{data['case']}_{data['ensemble']}_{tag}_{rep}"] = detail['coeff_draws']
                for radius, first, value, var, inverse in zip(
                        radii[:-1], detail['stage1'], detail['slope'], np.diag(detail['slope_cov']), detail['x']):
                    slopes.append(dict(case=data['case'], ensemble=data['ensemble'], window=tag,
                                       representation=rep, rf_fm=radius, slope=value, slope_sd=np.sqrt(var),
                                       effective_A=value/inverse, stage1_Q=first['Q'],
                                       stage1_chi2_dof=first['chi2_dof']))
            if (data['case'], data['ensemble'], tag) == ('paper_radii_theta14', 'F32P30', 'native_extent'):
                draw_fig4(list(zip(fits, details, [radii]*2)))
        native = np.flatnonzero(z > .40+1.e-12)
        for lo in range(len(native)-3):
            for hi in range(lo+4, len(native)+1):
                indices = native[lo:hi]
                fits, details = stage_fits(data, stats, indices)
                scan.append(summary(data, indices, 'native_contiguous', fits, details))
    published = []
    for label, (f, fs, a, ass, ratio, ratio_sd) in PUBLISHED.items():
        published.append(dict(ensemble=label, fundamental_A=f, fundamental_A_sd=fs,
                              adjoint_A=a, adjoint_A_sd=ass, A_A_over_A_F=ratio,
                              ratio_jk_sd=ratio_sd))
    STAT.write_csv(ROOT / 'paper_values.csv', published)
    STAT.write_csv(ROOT / 'coefficient_comparison.csv', rows)
    STAT.write_csv(ROOT / 'lattice_spacing_comparison.csv', compare_ensembles(rows))
    STAT.write_csv(ROOT / 'length_slopes.csv', slopes)
    STAT.write_csv(ROOT / 'window_scan.csv', scan)
    np.savez_compressed(ROOT / 'coefficient_jackknife.npz', **samples)
    files = (Path(__file__), FULL / 'input_audit.json', PILOT / 'source_lock.json',
             PILOT / 'paired_ensemble_data.npz', Path(FIT.__file__), Path(STAT.__file__))
    paper_sha256 = STAT.checksum(PAPER) if PAPER.is_file() else None
    manifest = dict(arxiv='2611.41421v1', paper_url='https://arxiv.org/abs/2611.41421v1',
                    paper_pdf_sha256=paper_sha256, sections=['3.3', '3.4'], svd_relative_cut=CUT,
                    q_min=QM, z_min_exclusive_fm=0.40, common_z_max_inclusive_fm=0.93,
                    native_z_max='last available safe point for each ensemble',
                    sha256={str(path): STAT.checksum(path) for path in files})
    STAT.write_json(ROOT / 'analysis_manifest.json', manifest)


if __name__ == '__main__':
    main()
