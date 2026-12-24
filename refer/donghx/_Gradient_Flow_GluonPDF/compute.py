"""Recompute the paired TU and TU-SU start signals on a wider Tsep range."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'gluon_gf_TS_five_ensembles_boot2000_starts_20261218'
sys.path.insert(0, str(PARENT))
from prepare import AXES, ENSEMBLES, ESTIMATOR, HBARC, digest, read, save, tag, write
from run import weight_matrix
sys.path.pop(0)

OPERATORS = ('TU_minus_SU', 'TU')
PLOT_RANGE = (0.6, 1.8)
MAX_WORKERS = 8


def read_c2(spec, nt, sink, source):
    path = Path(spec['path'])
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == spec['sha256'], path
    array = np.load(BytesIO(payload), allow_pickle=False).squeeze()
    assert array.shape == (nt, nt) and array.dtype.kind == 'c' and np.isfinite(array).all(), path
    diagonal = array[sink, source]
    measured = np.any(diagonal != 0, axis=-1)
    return diagonal.real.astype(np.float64, copy=False), measured


def read_samples(plan, folder, hashes, times, pool):
    nt = plan['lattice_xyzt'][-1]
    source = np.arange(nt)
    sink = (times[:, None] + source) % nt
    old_times = np.asarray(plan['tseps'])
    old_positions = np.searchsorted(times, old_times)
    np.testing.assert_array_equal(times[old_positions], old_times)
    for sample in plan['samples']:
        records = sample['confs']
        archive = folder / sample['bootstrap']
        assert digest(archive) == hashes[archive.name]
        with np.load(archive, allow_pickle=False) as boot:
            indices = boot['boot_indices']
            np.testing.assert_array_equal(boot['confs'], [r['conf'] for r in records])
            assert indices.shape == (plan['nboot'], sample['nconf'])
        weights = weight_matrix(indices, sample['nconf'])
        baseline_path = folder / sample['c2_bootstrap']
        assert digest(baseline_path) == hashes[baseline_path.name]
        with np.load(baseline_path, allow_pickle=False) as baseline:
            np.testing.assert_array_equal(baseline['ids'], sample['branches'])
            np.testing.assert_array_equal(baseline['tseps'], old_times)
            assert str(baseline['bootstrap_sha256']) == hashes[archive.name]
            reference = baseline['C2']
        branches = []
        for index, key in enumerate(sample['branches']):
            inputs = [record['c2'][key] for record in records]
            rows = list(pool.map(lambda spec: read_c2(spec, nt, sink, source), inputs))
            values, measured = zip(*rows, strict=True)
            c2 = np.stack(values)
            measured_confs = np.sum(measured, axis=0)
            denom = weights @ c2.mean(axis=-1)
            np.testing.assert_allclose(denom[:, old_positions], reference[:, index], rtol=2e-11, atol=1e-22)
            centered = c2 - c2.mean(axis=0)
            averaged = (weights @ centered.reshape(len(records), -1)).reshape(len(weights), len(times), nt)
            spec = plan['branch_coverage'][key]
            axes = (0, 1, 2) if spec['mode'] == 0 else (AXES.index(spec['direction'][-1]),)
            branches.append(dict(key=key, mode=spec['mode'], axes=axes, measured_confs=measured_confs,
                                 c2=centered, mean_c2=averaged, denominator=denom))
        print(plan['ensemble'], sample['name'], 'verified C2 and bootstrap for', len(records),
              'configurations', flush=True)
        yield dict(**sample, weights=weights, data=branches)


def read_operators(plan, point, rows, pool):
    source_index = point['source']
    campaign = Path(plan['sources'][source_index]['folder'])
    nt = plan['lattice_xyzt'][-1]
    sign = plan['registration']['overall_sign']

    def load(row):
        folder = campaign / ('conf' + row['conf'])
        marker = (folder / 'complete.json').read_bytes()
        assert hashlib.sha256(marker).hexdigest() == row['ope_receipt_sha256'][source_index], folder
        manifest = json.loads(marker)
        assert manifest['status'] == 'PASS_COMPLETE'
        outputs = []
        for axis in range(3):
            relative = f"{tag(point['tau'])}/zdir{axis}/ope.npy"
            assert relative in manifest['artifacts_sha256']
            path = folder / relative
            packed = np.load(path, mmap_mode='r', allow_pickle=False)
            assert packed.shape == (2, 2, 4, 6, 25, nt) and packed.dtype == np.complex128, path
            ts, tu, su = packed[1, 0, 0, :3, 0, :]
            assert np.isfinite(ts).all() and np.isfinite(tu).all(), path
            if not np.allclose(ts, tu-su, rtol=2e-13, atol=1e-10):
                raise ValueError(f'TU-SU check failed at z=0: {path}')
            outputs.append(sign * np.stack((ts.real, tu.real)))
        return np.stack(outputs)

    return np.stack(list(pool.map(load, rows)))


def insertion_sums(ope, times, cut):
    """Sum OPE(t_src + u) over the allowed insertions with periodic source time."""
    nt = ope.shape[-1]
    prefix = np.concatenate((np.zeros((*ope.shape[:-1], 1)),
                             np.cumsum(np.concatenate((ope, ope), axis=-1), axis=-1)), axis=-1)
    source = np.arange(nt)
    end = prefix[..., times[:, None] - cut + 1 + source]
    start = prefix[..., cut + source]
    return end - start[..., None, :]


def summed_ratios(ope, sample, times, cut):
    """Use linearity of the insertion sum, with C2 independent of insertion time."""
    nconf, _, nops, nt = ope.shape
    weights = sample['weights']
    modes = sample['modes']
    result = np.zeros((len(weights), nops, len(modes), len(times)))
    counts = np.zeros(len(modes), dtype=int)
    for axis in range(3):
        centered = ope[:, axis] - ope[:, axis].mean(axis=0)
        ave = (weights @ centered.reshape(nconf, -1)).reshape(len(weights), nops, nt)
        own_op = insertion_sums(centered, times, cut)
        mean_op = insertion_sums(ave, times, cut)
        for branch in sample['data']:
            if axis not in branch['axes']:
                continue
            pi = modes.index(branch['mode'])
            denom = branch['denominator']
            own = np.einsum('cots,cts->cot', own_op, branch['c2'])
            pair = (weights @ own.reshape(nconf, -1)).reshape(len(weights), nops, len(times))
            vacuum = np.einsum('bots,bts->bot', mean_op, branch['mean_c2'])
            c3 = (pair - vacuum) / nt
            assert np.isfinite(c3).all()
            usable = ((np.abs(denom) > 1e-14 * np.abs(denom[0]))
                      & (branch['measured_confs'] == nconf))
            result[:, :, pi] += np.divide(c3, denom[:, None], out=np.full_like(c3, np.nan),
                                          where=usable[:, None])
            counts[pi] += 1
            if axis == branch['axes'][0]:
                # Explicit source-time and insertion-time sum for both operators.
                ti = len(times) // 2
                manual = sum(np.mean(np.roll(centered, -u, axis=-1) * branch['c2'][:, None, ti],
                                     axis=(0, -1)) for u in range(cut, times[ti] - cut + 1))
                np.testing.assert_allclose(c3[0, :, ti], manual, rtol=5e-9, atol=5e-17)
    assert np.all(counts > 0)
    result /= counts[None, None, :, None]
    return result


def run(label):
    folder = PARENT / 'results' / label
    out = ROOT / 'results' / label
    out.mkdir(parents=True, exist_ok=True)
    hashes = read(folder / 'inputs_complete.json')
    old_plan = folder / 'input_manifest.json'
    assert digest(old_plan) == hashes[old_plan.name]
    plan = read(old_plan)
    assert plan['ensemble'] == label and plan['estimator'] == ESTIMATOR
    assert plan['nboot'] == 2000 and plan['registration']['root_z_a'] == 0
    assert plan['registration']['overall_sign'] == -1 and not plan['registration']['local_normalization']
    assert [p['source'] for p in plan['points']] == [0]*9 + [1]*11
    assert len(plan['points']) == 20 and plan['points'][-1]['rf_fm'] == 0.4
    a = plan['a_fm']
    cut = plan['registration']['symmetric_cut']
    assert cut == 3
    ts = np.arange(2*cut, plan['lattice_xyzt'][-1])
    lower = ts[(PLOT_RANGE[0] <= ts*a) & (ts*a <= PLOT_RANGE[1])]
    assert len(lower) >= 2 and np.all(np.diff(lower) == 1)
    times = np.r_[lower, lower[-1] + 1]
    old_positions = np.searchsorted(times, plan['tseps'])
    rows = {row['conf']: row for sample in plan['samples'] for row in sample['confs']}
    positions = {conf: i for i, conf in enumerate(rows)}
    code_sha = digest(Path(__file__))
    registration = dict(operators=OPERATORS, axes=['central_plus_boot', 'operator', 'momentum', 'T'],
                        operator_formulas=['-(U_ti+U_tj-2*U_ij)', '-(U_ti+U_tj)'],
                        z_a=0, cut=cut, nboot=plan['nboot'], a_fm=a, tseps=times.tolist(),
                        diff_tseps=lower.tolist(), modes=plan['modes'], plot_range_fm=PLOT_RANGE,
                        momentum_GeV=[2*np.pi*HBARC*n/(a*plan['lattice_xyzt'][0]) for n in plan['modes']],
                        c2_coverage='Every configuration has a nonzero complex C2 diagonal in each included direction.',
                        prior_input_manifest=str(old_plan), prior_inputs_sha256=hashes,
                        code_sha256=code_sha)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        samples = list(read_samples(plan, folder, hashes, times, pool))
        for sample in samples:
            indices = [positions[row['conf']] for row in sample['confs']]
            sample['positions'] = np.asarray(indices)
            sample['mode_positions'] = [plan['modes'].index(n) for n in sample['modes']]
        den_path = out / 'c2_bootstrap.npz'
        by_branch = [b for s in samples for b in s['data']]
        sum_available = np.ones((len(plan['modes']), len(times)), dtype=bool)
        for sample in samples:
            for b in sample['data']:
                position = plan['modes'].index(b['mode'])
                sum_available[position] &= b['measured_confs'] == sample['nconf']
        diff_available = sum_available[:, :-1] & sum_available[:, 1:]
        assert diff_available.any(axis=1).all()
        save(den_path, C2=np.stack([b['denominator'] for b in by_branch], axis=1),
             branches=[b['key'] for b in by_branch], branch_modes=[b['mode'] for b in by_branch],
             branch_measured_confs=np.stack([b['measured_confs'] for b in by_branch]),
             sum_available=sum_available, difference_available=diff_available, tseps=times, a_fm=a)
        registration['c2_bootstrap_sha256'] = digest(den_path)
        write(out / 'manifest.json', registration)
        manifest_sha = digest(out / 'manifest.json')
        products = {}
        for j, point in enumerate(plan['points']):
            name = f'flow{j:02d}.npz'
            path = out / name
            receipt = path.with_suffix('.json')
            if receipt.exists():
                marker = read(receipt)
                assert marker['status'] == 'PASS_START_SUMDIFF' and marker['point'] == point
                assert marker['sha256'] == digest(path) and marker['manifest_sha256'] == manifest_sha
                products[name] = marker['sha256']
                continue
            ope = read_operators(plan, point, list(rows.values()), pool)
            sums = np.full((plan['nboot'] + 1, len(OPERATORS), len(plan['modes']), len(times)), np.nan)
            for sample in samples:
                sums[:, :, sample['mode_positions']] = summed_ratios(ope[sample['positions']], sample, times, cut)
            prior_flow = folder / f'flow{j:02d}_start.npz'
            marker = read(prior_flow.with_suffix('.json'))
            assert marker['status'] == 'PASS_Z0_START' and marker['inputs'] == hashes and marker['point'] == point
            with np.load(prior_flow, allow_pickle=False) as previous:
                np.testing.assert_array_equal(previous['tseps'], plan['tseps'])
                np.testing.assert_array_equal(previous['modes'], plan['modes'])
                assert int(previous['cut']) == cut and str(previous['input_manifest_sha256']) == hashes[old_plan.name]
                np.testing.assert_allclose(np.take(sums[:, 0], old_positions, axis=-1),
                                           previous['sums'], rtol=3e-8, atol=8e-11)
            differences = np.diff(sums, axis=-1)
            np.testing.assert_array_equal(np.isfinite(differences[0]),
                                          np.broadcast_to(diff_available, differences.shape[1:3] + (len(lower),)))
            finite = np.isfinite(differences[1:]).sum(axis=0)
            save(path, compressed=True, operators=OPERATORS, sums=sums, differences=differences,
                 modes=plan['modes'], tseps=times, lower_tseps=lower, z_a=0, cut=cut, a_fm=a,
                 rf_fm=point['rf_fm'], tau=point['tau'], difference_available=diff_available,
                 finite_replica_count=finite)
            products[name] = digest(path)
            write(receipt, dict(status='PASS_START_SUMDIFF', manifest_sha256=manifest_sha,
                                sha256=products[name], point=point,
                                min_finite_replicas=int(finite[:, diff_available].min())))
            print(label, f"{j + 1}/20 r_f={point['rf_fm']:.5f} fm",
                  'prior overlap verified, min finite replicas', finite[:, diff_available].min(), flush=True)
    write(out / 'complete.json', dict(status='PASS_ENSEMBLE_START_SUMDIFF', ensemble=label,
                                     manifest_sha256=manifest_sha, products=products))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ensemble', choices=ENSEMBLES)
    run(parser.parse_args().ensemble)
