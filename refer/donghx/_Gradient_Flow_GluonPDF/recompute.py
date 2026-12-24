"""Rebuild the local gluon sumratio differences from the repaired C2 inputs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'gluon_gf_TU_TS_start_sumdiff_T0p6_1p8_20261218'
sys.path.insert(0, str(PREVIOUS))
from compute import OPERATORS, PARENT, PLOT_RANGE, digest, read, read_operators, save, summed_ratios, weight_matrix, write
from prepare import ENSEMBLES, ESTIMATOR, EXTENDED, c2_branches, ope_witnesses, read_c2, source
sys.path.pop(0)

LABELS = ('C24P29', 'C48P14')
SEED = 2026121802


def inventory(label, plan, times, pool):
    old_source, original = source(*ENSEMBLES[label])
    new_source, extension = source(EXTENDED, label)
    sources = [old_source, new_source]
    assert sources == plan['sources']
    maps = [{row['conf_id']: row for row in e['items']} for e in (original, extension)]
    ids = sorted(maps[0].keys() & maps[1].keys(), key=int)
    nt = plan['lattice_xyzt'][-1]
    locations = c2_branches(Path(plan['c2_root']), 4 if label == 'C48P14' else 2)
    by_mode = {int(n): list(keys) for n, keys in plan['mode_branches'].items()}
    if label == 'C24P29':
        by_mode[6].insert(0, '6:+x')
    keys = [key for n in plan['modes'] for key in by_mode[n]]
    src = np.arange(nt)
    sink = (times[:, None] + src) % nt

    def load(conf):
        values, files, issues = {}, {}, []
        for key in keys:
            data, witness, error = read_c2(conf, locations[key], (nt, nt), sink, src)
            if error is not None:
                issues.append(dict(conf=conf, branch=key, path=witness, reason=error))
            if data is not None:
                values[key], files[key] = data, witness
        if not files:
            return None, issues
        a, b = (m[conf] for m in maps)
        assert a['identity'] == b['identity']
        receipts = ope_witnesses(conf, sources, (a, b), plan['lattice_xyzt'])
        if receipts is None:
            issues.append(dict(conf=conf, reason='missing OPE completion receipt'))
            return None, issues
        return dict(conf=conf, c2=files, values=values, ope_receipt_sha256=receipts), issues

    rows, issues = {}, []
    for row, bad in pool.map(load, ids):
        issues.extend(bad)
        if row is not None:
            rows[row['conf']] = row
    eligible = {}
    for key in keys:
        scales = {conf: row['c2'][key]['max_abs'] for conf, row in rows.items() if key in row['c2']}
        assert scales, (label, key)
        typical = float(np.median(list(scales.values())))
        eligible[key] = {conf for conf, amp in scales.items() if amp <= 1e6 * typical}
        for conf in sorted(scales.keys() - eligible[key], key=int):
            issues.append(dict(conf=conf, branch=key, path=rows[conf]['c2'][key]['path'],
                               reason='amplitude exceeds 1e6 times the branch median',
                               amplitude=scales[conf], branch_median=typical))
    ratios = {}
    if label == 'C24P29':
        common = eligible['6:+x'] & eligible['6:+y']
        ratios = {conf: rows[conf]['c2']['6:+x']['max_abs'] / rows[conf]['c2']['6:+y']['max_abs']
                  for conf in sorted(common, key=int)}
        for conf, ratio in ratios.items():
            if ratio < 1e-3:
                eligible['6:+x'].remove(conf)
                issues.append(dict(conf=conf, branch='6:+x', reason='suppressed relative to +y', ratio=ratio))
    return rows, by_mode, eligible, issues, ratios


def extend_draws(previous, old_ids, new_ids, rng):
    """Couple the previous and enlarged iid bootstraps through their shared IDs."""
    positions = {conf: i for i, conf in enumerate(new_ids)}
    old_positions = np.asarray([positions[conf] for conf in old_ids], dtype=np.int32)
    extra = np.setdiff1d(np.arange(len(new_ids), dtype=np.int32), old_positions)
    mapped = old_positions[previous]
    if extra.size == 0:
        return mapped
    appended = rng.choice(old_positions, size=(len(previous), len(extra)))
    draws = np.concatenate((mapped, appended), axis=1)
    use_new = rng.random(draws.shape) < len(extra) / len(new_ids)
    draws[use_new] = rng.choice(extra, size=use_new.sum())
    return draws


def prepare_samples(label, plan, rows, by_mode, eligible, folder, hashes, out, times):
    prior = {s['name']: s for s in plan['samples']}
    rest = eligible['P0']
    boosted = set.intersection(*(eligible[key] for n in plan['modes'] if n for key in by_mode[n]))
    if label == 'C24P29':
        policies = [('rest', [0], rest, prior['paired']),
                    ('boosted', [3, 4, 5, 6], boosted, prior['paired'])]
    else:
        policies = [('paired', plan['modes'], rest & boosted, prior['rest'])]
    result = []
    for index, (name, modes, cohort, parent) in enumerate(policies):
        confs = sorted(cohort, key=int)
        archive = folder / parent['bootstrap']
        assert digest(archive) == hashes[archive.name]
        with np.load(archive, allow_pickle=False) as previous:
            old_ids = previous['confs'].tolist()
            np.testing.assert_array_equal(old_ids, [r['conf'] for r in parent['confs']])
            old_draws = previous['boot_indices']
            assert old_draws.shape == (plan['nboot'], len(old_ids))
        assert set(old_ids) <= cohort, (label, name, sorted(set(old_ids) - cohort, key=int))
        rng = np.random.default_rng(np.random.SeedSequence([SEED, LABELS.index(label), index]))
        draws = extend_draws(old_draws, old_ids, confs, rng)
        assert draws.shape == (plan['nboot'], len(confs)) and np.unique(draws).size == len(confs)
        weights = weight_matrix(draws, len(confs))
        np.testing.assert_allclose(weights.sum(axis=1), 1., atol=5e-15)
        target = out / f'{name}_bootstrap.npz'
        save(target, compressed=True, boot_indices=draws, confs=confs,
             seed=[SEED, LABELS.index(label), index], nboot=plan['nboot'], resample_size=len(confs),
             method='iid_configuration_bootstrap', coupled_to=str(archive), parent_sha256=hashes[archive.name])
        branches = []
        for n in modes:
            for key in by_mode[n]:
                c2 = np.stack([rows[conf]['values'][key] for conf in confs])
                measured = np.any(c2 != 0, axis=-1).sum(axis=0)
                denominator = weights @ c2.mean(axis=-1)
                centered = c2 - c2.mean(axis=0)
                averaged = (weights @ centered.reshape(len(confs), -1)).reshape(len(weights), len(times), -1)
                axes = (0, 1, 2) if key == 'P0' else ('xyz'.index(key[-1]),)
                branches.append(dict(key=key, mode=n, axes=axes, c2=centered, mean_c2=averaged,
                                     denominator=denominator, measured_confs=measured))
        print(label, name, len(confs), 'configurations', [b['key'] for b in branches], flush=True)
        result.append(dict(name=name, modes=modes, confs=confs, weights=weights, data=branches,
                           bootstrap=target.name, bootstrap_sha256=digest(target),
                           coupled_to=parent['name']))
    return result


def compare_inputs(old, samples, rows):
    prior = {row['conf']: {} for s in old['samples'] for row in s['confs']}
    for sample in old['samples']:
        for row in sample['confs']:
            prior[row['conf']].update(row['c2'])
    changes = []
    for s in samples:
        for conf in s['confs']:
            for b in s['data']:
                key = b['key']
                old_file = prior.get(conf, {}).get(key)
                new_file = rows[conf]['c2'][key]
                if old_file is not None and old_file['sha256'] != new_file['sha256']:
                    changes.append(dict(conf=conf, branch=key, file=new_file['path'],
                                        old_sha256=old_file['sha256'], new_sha256=new_file['sha256']))
    return changes


def run(label):
    source_folder = PARENT / 'results' / label
    out = ROOT / 'results' / label
    out.mkdir(parents=True, exist_ok=True)
    hashes = read(source_folder / 'inputs_complete.json')
    old_manifest = source_folder / 'input_manifest.json'
    assert digest(old_manifest) == hashes[old_manifest.name]
    old = read(old_manifest)
    before = PREVIOUS / 'results' / label
    previous = read(before / 'manifest.json')
    baseline = read(before / 'complete.json')
    assert digest(before / 'manifest.json') == baseline['manifest_sha256']
    assert old['ensemble'] == label and old['estimator'] == ESTIMATOR
    assert previous['operators'] == list(OPERATORS) and previous['plot_range_fm'] == list(PLOT_RANGE)
    assert previous['z_a'] == old['registration']['root_z_a'] == 0
    assert old['registration']['overall_sign'] == -1 and not old['registration']['local_normalization']
    assert previous['nboot'] == old['nboot'] == 2000 and previous['cut'] == 3
    assert previous['modes'] == old['modes'] and len(old['points']) == 20 and old['points'][-1]['rf_fm'] == .4
    times = np.asarray(previous['tseps'])
    np.testing.assert_array_equal(previous['diff_tseps'], times[:-1])
    modes = old['modes']
    cut = previous['cut']
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows, by_mode, eligible, issues, ratios = inventory(label, old, times, pool)
        samples = prepare_samples(label, old, rows, by_mode, eligible, source_folder, hashes, out, times)
        changes = compare_inputs(old, samples, rows)
        used = {conf for s in samples for conf in s['confs']}
        ordered = sorted(used, key=int)
        position = {conf: i for i, conf in enumerate(ordered)}
        den_branches = [b for s in samples for b in s['data']]
        availability = np.ones((len(modes), len(times)), dtype=bool)
        for s in samples:
            s['positions'] = [position[conf] for conf in s['confs']]
            s['mode_indices'] = [modes.index(n) for n in s['modes']]
            for b in s['data']:
                availability[modes.index(b['mode'])] &= b['measured_confs'] == len(s['confs'])
        usable = availability[:, :-1] & availability[:, 1:]
        assert usable.any(axis=1).all()
        den_path = out / 'c2_bootstrap.npz'
        save(den_path, C2=np.stack([b['denominator'] for b in den_branches], axis=1),
             branches=[b['key'] for b in den_branches], branch_modes=[b['mode'] for b in den_branches],
             branch_measured_confs=np.stack([b['measured_confs'] for b in den_branches]),
             difference_available=usable, tseps=times, a_fm=old['a_fm'])
        nconf_by_mode = {n: len(s['confs']) for s in samples for n in s['modes']}
        audit = dict(issues=issues, retained_files_changed=changes,
                     changed_by_branch=dict(Counter(c['branch'] for c in changes)),
                     files_available={k: len(v) for k, v in eligible.items()},
                     boosted_missing_rest=sorted(used - eligible['P0'], key=int),
                     n6_x_to_y_max_abs_ratio=ratios)
        write(out / 'input_audit.json', audit)
        manifest = {k: previous[k] for k in ('operators', 'axes', 'operator_formulas', 'z_a', 'cut', 'nboot',
                    'a_fm', 'tseps', 'diff_tseps', 'modes', 'plot_range_fm', 'momentum_GeV')}
        manifest.update(ensemble=label, sources=old['sources'], points=old['points'],
                        c2_root=old['c2_root'], nconf_by_mode=nconf_by_mode, directions=by_mode,
                        comparison_manifest_sha256=baseline['manifest_sha256'],
                        bootstrap_comparison='paired per replica for C24 all modes and C48 rest, C48 boosted center only',
                        sample_manifests=[
                            dict(name=s['name'], modes=s['modes'], nconf=len(s['confs']),
                                 bootstrap=s['bootstrap'], bootstrap_sha256=s['bootstrap_sha256'],
                                 coupled_to=s['coupled_to'],
                                 confs=[dict(conf=c, ope_receipt_sha256=rows[c]['ope_receipt_sha256'],
                                             c2={b['key']: rows[c]['c2'][b['key']] for b in s['data']})
                                        for c in s['confs']]) for s in samples],
                        input_manifest_sha256=hashes[old_manifest.name], c2_bootstrap_sha256=digest(den_path),
                        input_audit_sha256=digest(out / 'input_audit.json'),
                        code_sha256={Path(__file__).name: digest(Path(__file__)),
                                     str(PREVIOUS / 'compute.py'): digest(PREVIOUS / 'compute.py'),
                                     str(PARENT / 'prepare.py'): digest(PARENT / 'prepare.py')})
        write(out / 'manifest.json', manifest)
        manifest_sha = digest(out / 'manifest.json')
        if ratios:
            print(label, 'n=6 +x/+y', len(ratios), min(ratios.values()), max(ratios.values()), flush=True)
        print(label, 'updated', len(changes), 'matched C2 files, mode counts', nconf_by_mode, flush=True)
        for row in rows.values():
            row.pop('values')

        products = {}
        for j, point in enumerate(old['points']):
            path = out / f'flow{j:02d}.npz'
            receipt = path.with_suffix('.json')
            if receipt.exists():
                verified = read(receipt)
                assert verified['manifest_sha256'] == manifest_sha and verified['point'] == point
                assert verified['sha256'] == digest(path)
                products[path.name] = verified['sha256']
                continue
            ope = read_operators(old, point, [rows[conf] for conf in ordered], pool)
            sums = np.full((old['nboot'] + 1, len(OPERATORS), len(modes), len(times)), np.nan)
            for s in samples:
                sums[:, :, s['mode_indices']] = summed_ratios(ope[s['positions']], s, times, cut)
            extra = {}
            if label == 'C24P29':
                s = samples[1]
                plus_x = next(b for b in s['data'] if b['key'] == '6:+x')
                x_only = summed_ratios(ope[s['positions']], dict(weights=s['weights'], modes=[6],
                                          data=[plus_x]), times, cut)[:, :, 0]
                six = sums[:, :, modes.index(6)]
                extra['n6_5dir_difference'] = np.diff((6 * six - x_only) / 5, axis=-1)
            difference = np.diff(sums, axis=-1)
            assert np.isfinite(difference[0][:, usable]).all()
            assert np.isnan(difference[..., ~usable]).all()
            finite = np.isfinite(difference[1:]).sum(axis=0)
            original_path = before / path.name
            assert digest(original_path) == baseline['products'][path.name]
            with np.load(original_path, allow_pickle=False) as prior_flow:
                np.testing.assert_array_equal(prior_flow['tseps'], times)
                np.testing.assert_array_equal(prior_flow['modes'], modes)
                assert float(prior_flow['rf_fm']) == point['rf_fm']
                old_d = prior_flow['differences']
            if label == 'C48P14' and not any(c['branch'] != 'P0' for c in changes):
                np.testing.assert_allclose(difference[0, :, 1:], old_d[0, :, 1:], rtol=1e-10, atol=1e-11)
            if label == 'C24P29' and not any(c['branch'] == 'P0' for c in changes):
                np.testing.assert_allclose(difference[:, :, 0], old_d[:, :, 0], rtol=1e-10, atol=1e-11)
            save(path, sums=sums, differences=difference, operators=OPERATORS, tseps=times,
                 lower_tseps=times[:-1], modes=modes, z_a=0, cut=cut, a_fm=old['a_fm'],
                 rf_fm=point['rf_fm'], tau=point['tau'], difference_available=usable,
                 finite_replica_count=finite, **extra)
            products[path.name] = digest(path)
            write(receipt, dict(status='PASS_START_SUMDIFF', point=point, manifest_sha256=manifest_sha,
                                sha256=products[path.name], min_finite_replicas=int(finite[:, usable].min())))
            print(label, f'{j+1}/20 r_f={point["rf_fm"]:.5f}', 'min finite replicas', finite[:, usable].min(), flush=True)
    write(out / 'complete.json', dict(status='PASS_ENSEMBLE_START_SUMDIFF', ensemble=label,
                                     manifest_sha256=manifest_sha, products=products))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ensemble', choices=LABELS)
    run(parser.parse_args().ensemble)
