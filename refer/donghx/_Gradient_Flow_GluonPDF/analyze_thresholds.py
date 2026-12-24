"""Extract the two-stage Wilson-line coefficient and its paired threshold shift."""

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'wilson_line_gfrr_2stage_20261127'))
import run_analysis as fit
from worker import verify_sources


def read_complete(task, source_digest):
    index = task['index']
    markers = sorted((ROOT / 'runs' / f'task{index:02d}').glob('job*/complete.json'))
    if not markers:
        raise SystemExit(f"Awaiting complete paired measurements for task {index}, conf {task['item']['conf_id']}")
    marker = max(markers, key=lambda path: int(path.parent.name.removeprefix('job')))
    pack = json.loads(marker.read_text())
    assert pack['status'] == 'PASS_PAIRED_THETA' and pack['source_lock_sha256'] == source_digest
    assert pack['index'] == index and pack['conf_id'] == task['item']['conf_id']
    assert pack['ensemble'] == task['ensemble'] and len(pack['results']) == len(task['schedule'])
    lines, residuals = [], []
    for step, result in zip(task['schedule'], pack['results']):
        assert all(result[key] == value for key, value in step.items())
        assert len(result['measurements']) == 2
        flow_lines, flow_theta = [], []
        for threshold, measurement in zip((1.e-12, 1.e-14), result['measurements']):
            assert measurement['target'] == threshold and 0 <= measurement['theta'] <= threshold
            path = ROOT / measurement['path']
            assert fit.stat.checksum(path) == measurement['npz_sha256']
            with np.load(path, allow_pickle=False) as stored:
                np.testing.assert_array_equal(stored['lengths_a'], np.arange(task['line_nmax'] + 1))
                line = stored['fundamental']
                assert line.shape == (3, 2, task['line_nmax'] + 1)
                assert np.isfinite(line).all()
                np.testing.assert_array_equal(line[..., 0], 1.)
                flow_lines.append(line.real.mean(axis=(0, 1)))
            flow_theta.append(measurement['theta'])
        lines.append(flow_lines)
        residuals.append(flow_theta)
    return np.asarray(lines).transpose(1, 0, 2), np.asarray(residuals).T


def compare(raw, confs, radii, distance, mask):
    logs = fit.stat.log_statistics(raw, confs, 1)
    covariance = fit.stat.jackknife_covariance
    targets, reference = tuple(range(len(radii) - 1)), len(radii) - 1
    coefficients, copies, diagnostic = [], [], []
    for index in range(raw.shape[1]):
        mean = logs['mean'][index][:, mask]
        draws = logs['replicas'][:, index][..., mask]
        values = mean[:-1] - mean[-1]
        replicas = draws[:, :-1] - draws[:, [-1]]
        result, detail = fit.two_stage(values, replicas, distance[mask], radii, targets, reference,
                                       covariance, 1.e-8, compare_h3=False)
        assert result['status'] == 'identifiable', result
        coefficients.append(result['A'])
        copies.append(detail['coeff_draws'])
        diagnostic.append(result)
    shift = fit.paired_delta(coefficients[1] - coefficients[0], copies[1] - copies[0], covariance)
    return diagnostic, shift, np.stack(copies)


def main():
    verify_sources()
    request = json.loads((ROOT / 'request.json').read_text())
    source_digest = fit.stat.checksum(ROOT / 'source_lock.json')
    all_records = {task['index']: read_complete(task, source_digest) for task in request['tasks']}
    rows, arrays = [], {}
    for label in ('C24P29', 'F32P30'):
        tasks = [task for task in request['tasks'] if task['ensemble'] == label]
        confs = np.array([task['item']['conf_id'] for task in tasks])
        lines, theta = (np.stack([all_records[task['index']][entry] for task in tasks]) for entry in (0, 1))
        radii = np.array(request['rf_fm'])
        distance = np.arange(lines.shape[-1]) * tasks[0]['spacing']
        prefix = dict(ensemble=label, nconf=len(confs), r_ref_fm=radii[-1])
        arrays.update({f'{label}_{key}': value for key, value in
                       dict(confs=confs, W=lines, theta=theta, r_fm=radii, z_fm=distance).items()})
        for tag, upper in (('shared_window', .93), ('full_measured', distance[-1])):
            mask = (distance > 2 * radii[-1]) & (distance <= upper + 1.e-12)
            estimates, shift, copies = compare(lines, confs, radii, distance, mask)
            arrays[f'{label}_{tag}_A_replicas'] = copies
            rows.append(dict(prefix, window=tag, z_fm=distance[mask], **shift,
                             relative_shift_percent=100*shift['delta']/estimates[0]['A'],
                             **{f'theta{power}_{key}': row[key]
                                for power, row in zip((12, 14), estimates)
                                for key in ('A', 'A_sd', 'stage1_Q_min', 'stage1_chi2_dof_max',
                                            'flow_Q', 'flow_chi2_dof', 'flow_dof')}))
    fit.stat.write_csv(ROOT / 'threshold_comparison.csv', rows)
    np.savez_compressed(ROOT / 'paired_ensemble_data.npz', **arrays)
    for row in rows:
        print(row['ensemble'], row['window'], row['delta'], row['paired_sd'])


if __name__ == '__main__':
    main()
