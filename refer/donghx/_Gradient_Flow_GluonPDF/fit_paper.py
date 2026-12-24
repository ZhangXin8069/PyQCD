"""Apply the paper's two-stage fits to verified five-radius configuration sets."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
BASELINE = WORK / 'wilson_line_paper_four_ensembles_20261206'
SUPPLEMENT = WORK / 'landau_wilson_H48P32_theta12_20261206'
RADII = np.array([.12, .14, .16, .18, .20])
COMMON_UPPER = .93
STRICT = 'theta14'
POOLED = 'theta14_plus_theta12'
LOOSE = 'theta12'


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = load_module('previous_four_ensemble_fit', BASELINE / 'run.py')
paper, stats_helper = baseline.paper, baseline.STAT


def collect_supplement(strict, strict_audit):
    worker = load_module('h48_theta12_worker', SUPPLEMENT / 'worker.py')
    request, digest = worker.load_request()
    config = request['config']
    assert request['theta_target'] == 1e-12
    assert request['precision'] == 'double' and request['method'] == 'OVR'
    np.testing.assert_array_equal(request['radii_fm'], strict['radii'])
    np.testing.assert_array_equal(np.arange(config['line_nmax'] + 1)*config['spacing_fm'], strict['z'])
    original = json.loads((SUPPLEMENT/'jobs/strict_coverage.json').read_bytes())
    assert original['strict_source_lock'] == strict_audit['source_lock_sha256']
    expected = {item['conf_id']: item for item in config['items']}
    assert len(expected) == strict_audit['n_expected']
    strict_markers = {r['conf']: r['sha256'] for r in strict_audit['receipts']}
    assert {r['conf_id']: r['sha256'] for r in original['accepted']} == strict_markers
    markers = sorted((SUPPLEMENT/'done'/'H48P32').glob('conf*.json'),
                     key=lambda path: int(path.stem.removeprefix('conf')))
    confs = np.array([path.stem.removeprefix('conf') for path in markers])
    assert len(confs) >= 4 and set(confs).isdisjoint(strict['confs'])

    def read(marker):
        record = json.loads(marker.read_bytes())
        conf = marker.stem.removeprefix('conf')
        worker.validate(marker, request, digest, expected[conf])
        lines = []
        for measurement in record['measurements']:
            with np.load(SUPPLEMENT/measurement['path'], allow_pickle=False) as values:
                lines.append([values[rep].real.mean(axis=(0, 1)) for rep in paper.REPS])
        receipt = dict(conf=conf, marker=str(marker), sha256=stats_helper.checksum(marker),
                       partition=record['partition'])
        return lines, max(m['theta'] for m in record['measurements']), receipt

    with ThreadPoolExecutor(max_workers=8) as pool:
        lines, residuals, receipts = zip(*pool.map(read, markers))
    supplementary = dict(strict, case=LOOSE, confs=confs, raw=np.array(lines))
    all_confs = np.concatenate([strict['confs'], confs])
    order = np.argsort(all_confs.astype(int))
    pooled = dict(strict, case=POOLED, confs=all_confs[order],
                  raw=np.concatenate((strict['raw'], supplementary['raw']))[order])
    audit = dict(ensemble='H48P32', case=LOOSE, n_expected=original['missing_count'],
                 n_accepted=len(confs), source_lock_sha256=digest, max_theta=max(residuals),
                 partitions=dict(Counter(row['partition'] for row in receipts)), receipts=receipts)
    return [(pooled, {'n_expected': len(expected)}), (supplementary, audit)], audit


def plot_spacing(rows):
    plt = paper.FIT.plt
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), layout='constrained')
    for i, (ax, (key, err, formula)) in enumerate(zip(axes, baseline.OBS)):
        for window, color, marker in (('common_0p93fm', 'C0', 'o'), ('long_native', 'C1', 's')):
            chosen = [r for r in rows if r['case'] == STRICT and r['window'] == window]
            ax.errorbar([r['a_fm']**2 for r in chosen], [r[key] for r in chosen],
                        yerr=[r[err] for r in chosen], fmt=marker, color=color, mfc='none',
                        capsize=3, label='Common upper cut' if window == 'common_0p93fm' else 'Native long window')
            for row in chosen:
                if window == 'common_0p93fm':
                    ax.annotate(row['ensemble'], (row['a_fm']**2, row[key]),
                                xytext=(2, -14), textcoords='offset points', fontsize=8)
        pooled, = [r for r in rows if r['case'] == POOLED and r['window'] == 'common_0p93fm']
        ax.errorbar(pooled['a_fm']**2, pooled[key], yerr=pooled[err], fmt='d',
                    color='C2', capsize=3, label='H48P32 including supplement')
        for label, published in paper.PUBLISHED.items():
            row = next(r for r in rows if r['ensemble'] == label)
            ax.errorbar(row['a_fm']**2, published[2*i], yerr=published[2*i+1], fmt='x', c='.25',
                        capsize=3, label='Paper' if label == 'C24P29' else None)
        if i == 2:
            ax.axhline(2.25, ls=':', c='.5', label='$9/4$')
        ax.set(xlabel='$a^2$ [fm$^2$]', ylabel='$'+formula+'$')
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(ROOT/'spacing_comparison.pdf')
    plt.close(fig)


def main():
    paper.FIT.check_implementation()
    pairs = [pair for source in baseline.SOURCES for pair in baseline.collect(WORK/source)]
    for data, audit in pairs:
        data['case'] = audit['case'] = STRICT
    strict_h48, h48_audit = next(pair for pair in pairs if pair[0]['ensemble'] == 'H48P32')
    h48_pairs, supplemental_audit = collect_supplement(strict_h48, h48_audit)
    print('H48P32 five-radius configurations',
          len(strict_h48['confs']), '+', supplemental_audit['n_accepted'], flush=True)
    rows, slope_rows, window_shifts, paper_rows, arrays = [], [], [], [], {}
    with baseline.PdfPages(ROOT/'two_stage_fits.pdf') as pdf:
        for data, audit in (*pairs, *h48_pairs):
            label, case, z, radii = (data[k] for k in ('ensemble', 'case', 'z', 'radii'))
            np.testing.assert_array_equal(radii, RADII)
            statistics = stats_helper.log_statistics(data['raw'], data['confs'], 1)
            native = np.flatnonzero((z > 2*radii[-1]) & (z <= data['upper']+1e-12))
            common = native[z[native] <= COMMON_UPPER+1e-12]
            prefix = f'{label}_{case}'
            arrays[f'{prefix}_conf_ids'] = data['confs']
            arrays[f'{prefix}_z_fm'] = z
            arrays[f'{prefix}_W'] = data['raw']
            fits_by_window = []
            for window, idx in (('common_0p93fm', common), ('long_native', native)):
                fits, details = paper.stage_fits(data, statistics, idx)
                row = paper.summary(data, idx, window, fits, details)
                row.update(a_fm=data['a_fm'], n_expected=audit['n_expected'],
                           z_a_min=int(idx[0]), z_a_max=int(idx[-1]))
                for rep, detail in zip(paper.REPS, details):
                    row[f'{rep}_delta_m'] = row[f'{rep}_A']/np.sqrt(8)
                    row[f'{rep}_delta_m_sd'] = row[f'{rep}_A_sd']/np.sqrt(8)
                    arrays[f'{prefix}_{window}_{rep}_slopes_jk'] = detail['slope_draws']
                    for f, (rf, first) in enumerate(zip(radii[:-1], detail['stage1'])):
                        slope_rows.append(dict(
                            ensemble=label, case=case, window=window, representation=rep, rf_fm=rf,
                            Delta_m_per_fm=first['d'], stat_sd=first['d_error'], Q=first['Q'],
                            chi2_dof=first['chi2_dof'], effective_rank=first['effective_rank'],
                            A_pair=first['d']/detail['x'][f]))
                f_draws, a_draws = (detail['coeff_draws'] for detail in details)
                draws = (f_draws, a_draws, a_draws/f_draws)
                fits_by_window.append((row, draws))
                for i, ((key, sd, _), replicas) in enumerate(zip(baseline.OBS, draws)):
                    arrays[f'{prefix}_{window}_{key}_jk'] = replicas
                    if label in paper.PUBLISHED:
                        published, published_sd = paper.PUBLISHED[label][2*i:2*i+2]
                        paper_rows.append(dict(ensemble=label, window=window, observable=key,
                                               value=row[key], stat_sd=row[sd], paper=published,
                                               paper_sd=published_sd,
                                               difference_percent=100*(row[key]/published-1)))
                rows.append(row)
                baseline.plot_stages(data, dict(row, window=f'{window} · {case}'), details, pdf)
            (short, short_draws), (long, long_draws) = fits_by_window
            for i, (key, _, _) in enumerate(baseline.OBS):
                delta = paper.FIT.paired_delta(short[key]-long[key], short_draws[i]-long_draws[i],
                                               stats_helper.jackknife_covariance)
                window_shifts.append(dict(ensemble=label, case=case, observable=key,
                                          common=short[key], long=long[key], **delta))
    for name, table in (('coefficients', rows), ('length_slopes', slope_rows),
                        ('paired_window_shifts', window_shifts), ('paper_comparison', paper_rows)):
        stats_helper.write_csv(ROOT/f'{name}.csv', table)
    plot_spacing(rows)
    np.savez_compressed(ROOT/'paired_data.npz', rf_fm=RADII, **arrays)
    inputs = [Path(__file__), BASELINE/'run.py', Path(paper.__file__),
              Path(paper.FIT.__file__), Path(stats_helper.__file__),
              SUPPLEMENT/'jobs/source_lock.json',
              *(WORK/name/'jobs/source_lock.json' for name in baseline.SOURCES)]
    if paper.PAPER.is_file():
        inputs.append(paper.PAPER)
    stats_helper.write_json(ROOT/'input_audit.json', dict(
        audited_at=datetime.now().astimezone().isoformat(), svd_cut=paper.CUT, q_min=paper.QM,
        estimator='cubic real normalized trace; ratio of delete-one ensemble means',
        ensembles=[audit for _, audit in pairs] + [supplemental_audit],
        inputs_and_code_sha256={str(path): stats_helper.checksum(path) for path in inputs},
        output_sha256={path.name: stats_helper.checksum(path) for path in sorted(ROOT.iterdir())
                       if path.suffix in ('.csv', '.pdf', '.npz')}))
    print('Completed', len(rows), 'window and sample fits.', flush=True)


if __name__ == '__main__':
    main()
