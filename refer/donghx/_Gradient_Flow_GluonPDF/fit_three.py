"""Fit the paper's leading two-stage GFRR model on all available ensembles."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'wilson_line_arxiv2611_41421_check_20261203'
sys.path.insert(0, str(PREVIOUS))
import compare_paper as analysis

STAT = analysis.STAT
WINDOWS = ((.40, .93), (.50, .93), (.60, .93), (.65, .93), (.70, .93),
           (.40, 1.05), (.50, 1.05), (.60, 1.05), (.65, 1.05))


def load_e32():
    locked = json.loads((ROOT / 'source_lock.json').read_bytes())['sha256']
    for path, digest in locked.items():
        assert STAT.checksum(Path(path)) == digest, path
    tasks = json.loads((ROOT / 'request.json').read_bytes())['tasks']
    source = STAT.checksum(ROOT / 'source_lock.json')
    lines = []
    original_root = analysis.threshold.ROOT
    analysis.threshold.ROOT = ROOT
    try:
        for task in tasks:
            fund, _ = analysis.threshold.read_complete(task, source)
            markers = (ROOT / 'runs' / f"task{task['index']:02d}").glob('job*/complete.json')
            marker = max(markers, key=lambda path: int(path.parent.name.removeprefix('job')))
            record = json.loads(marker.read_bytes())
            adjoint = []
            for step in record['results']:
                measured = []
                for entry in step['measurements']:
                    with np.load(ROOT / entry['path'], allow_pickle=False) as payload:
                        line = payload['adjoint']
                        assert line.shape == (3, 2, task['line_nmax']+1)
                        assert np.isfinite(line).all() and np.all(line[..., 0] == 1.)
                        measured.append(line.mean(axis=(0, 1)))
                adjoint.append(measured)
            lines.append(np.stack((fund, np.asarray(adjoint).transpose(1, 0, 2)), axis=2))
    finally:
        analysis.threshold.ROOT = original_root
    raw = np.asarray(lines)
    z = np.arange(raw.shape[-1]) * tasks[0]['spacing']
    radii = np.asarray([step['rf_fm'] for step in tasks[0]['schedule']])
    confs = np.array([task['item']['conf_id'] for task in tasks])
    return [dict(case=f'paper_radii_theta{exponent}', ensemble='E32P29', confs=confs,
                 z=z, radii=radii, raw=raw[:, index]) for index, exponent in enumerate((12, 14))]


def main(current_only):
    datasets = [*analysis.pilot_lines(), *analysis.full_lines()]
    if not current_only:
        datasets.extend(load_e32())
    rows, scan, slopes, samples = [], [], [], {}
    for data in datasets:
        stats = STAT.log_statistics(data['raw'], data['confs'], 1)
        z = data['z']
        windows = [(low, high, 'common_window') for low, high in WINDOWS]
        windows.append((.40, float(z[-1]), 'native_extent'))
        for low, high, tag in windows:
            indices = np.flatnonzero((z > low+1.e-12) & (z <= high+1.e-12))
            if len(indices) < 4:
                continue
            assert np.all(z[indices] > 2*data['radii'][-1])
            fits, details = analysis.stage_fits(data, stats, indices)
            row = analysis.summary(data, indices, tag, fits, details)
            row.update(nominal_z_min=low, nominal_z_max=high)
            for name in analysis.REPS:
                row[f'{name}_delta_m'] = row[f'{name}_A']/np.sqrt(8)
                row[f'{name}_delta_m_sd'] = row[f'{name}_A_sd']/np.sqrt(8)
            if tag == 'native_extent' or (low, high) == (.40, .93):
                row['window'] = 'common_upper_0p93fm' if (low, high) == (.40, .93) and tag != 'native_extent' else tag
                rows.append(row)
                for name, detail in zip(analysis.REPS, details):
                    label = f"{data['case']}_{data['ensemble']}_{row['window']}_{name}"
                    samples[label] = detail['coeff_draws']
                    for i, stage in enumerate(detail['stage1']):
                        slopes.append(dict(case=row['case'], ensemble=row['ensemble'], window=row['window'],
                                           representation=name, rf_fm=data['radii'][i],
                                           delta_m_per_fm=stage['d'], delta_m_sd=stage['d_error'],
                                           chi2_dof=stage['chi2_dof'], Q=stage['Q']))
            scan.append(row)
    prefix = 'available_' if current_only else ''
    STAT.write_csv(ROOT / f'{prefix}coefficients.csv', rows)
    STAT.write_csv(ROOT / f'{prefix}fixed_window_checks.csv', scan)
    STAT.write_csv(ROOT / f'{prefix}flow_slopes.csv', slopes)
    np.savez_compressed(ROOT / f'{prefix}coefficient_jackknife.npz', **samples)
    print('Wrote', len(rows), 'coefficient rows and', len(scan), 'window checks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current-only', action='store_true')
    main(parser.parse_args().current_only)
