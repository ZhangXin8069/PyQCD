"""Build paired zero-momentum start signals for the four ensembles."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
SOURCE = WORK / 'gluon_gf_TU_TH_anchor060_T0p7_1p1_20261206'
C24 = WORK / 'gluon_gf_C24P29_Pz0_sumdiff_T0p7_1p5_20261216'
sys.path.insert(0, str(C24))
from run_pz0 import CUT, SIGNS, make_pz0_ratios, producer
from run_pz0 import checked, digest, read_json, write_json

ENSEMBLES = ('C24P29', 'E32P29', 'F32P30', 'H48P32')
WINDOW = (.7, 1.5)


def select(plan, times, indices):
    branches = plan['slots']['0']['keys']
    source = np.arange(plan['nt'])
    sink = (times[:, None] + source) % plan['nt']
    files = {}
    for row in plan['rows']:
        for branch in branches:
            for name, sha in zip(row['c2'][branch], row['c2_sha256'][branch], strict=True):
                assert files.setdefault(name, sha) == sha

    def read(item):
        name, sha = item
        blob = Path(name).read_bytes()
        assert producer.raw.sha(blob) == sha, name
        raw = np.load(BytesIO(blob), allow_pickle=False).squeeze()
        assert raw.shape == (plan['nt'],)*2 and raw.dtype.kind == 'c', name
        data = raw[sink, source]
        assert np.isfinite(data).all(), name
        return data

    with ThreadPoolExecutor(max_workers=10) as pool:
        data = dict(zip(files, pool.map(read, files.items()), strict=True))
    c2 = np.array([[[data[name] for name in row['c2'][branch]] for branch in branches]
                   for row in plan['rows']])
    n = len(plan['rows'])
    weights = np.vstack((np.full(n, 1/n), [np.bincount(i, minlength=n)/n for i in indices]))
    print(plan['ensemble'], 'verified C2 files', len(files), flush=True)
    return c2, branches, weights.astype(np.complex128)


def build(label):
    folder = SOURCE / label
    out = ROOT / label
    out.mkdir(exist_ok=True)
    provenance = {}
    inputs = read_json(folder / 'inputs_complete.json')
    for name in ('input_manifest.json', 'bootstrap.npz'):
        checked(folder / name, inputs[name], provenance)
    plan = read_json(folder / 'input_manifest.json')
    checked(Path(producer.__file__), plan['code_sha256']['run.py'], provenance)
    assert plan['estimator'] == producer.ESTIMATOR and plan['ensemble'] == label
    a = plan['a_fm']
    z = np.asarray(plan['z_a']) * a
    roots = np.array([0, np.argmin(abs(z - .2))])
    times = np.arange(2*CUT, plan['nt'])
    times = times[(times*a > WINDOW[0]) & (times*a < WINDOW[1])]
    with np.load(folder / 'bootstrap.npz', allow_pickle=False) as boot:
        np.testing.assert_array_equal(boot['confs'], [row['conf'] for row in plan['rows']])
        indices = boot['boot_indices']
        assert indices.shape == (plan['nboot'], plan['nconf'])
        assert np.all((indices >= 0) & (indices < plan['nconf']))
    expected_shape = (len(indices) + 1, 2, len(times))
    root_plan = dict(plan, z_a=plan['z_a'][:roots.max() + 1])
    if label == 'C24P29':
        old_path = C24 / 'fit_manifest.json'
        old = read_json(old_path)
        provenance[str(old_path)] = digest(old_path)
        assert old['bootstrap_sha256'] == inputs['bootstrap.npz'] and old['start_cut'] == CUT
        assert tuple(old['overall_sign']) == SIGNS
    else:
        c2 = select(plan, times, indices)

    products = {}
    for i, point in enumerate(plan['points']):
        name = f'flow{i:02d}_starts.npz'
        output = out / name
        if label != 'C24P29' and output.is_file() and i != 1:
            with np.load(output, allow_pickle=False) as data:
                assert data['bootstrap_sha256'] == inputs['bootstrap.npz']
                assert data['rf_fm'] == point['rf_fm'] and data['cut'] == CUT
                np.testing.assert_array_equal(data['tseps'], times)
                np.testing.assert_array_equal(data['root_fm'], z[roots])
                np.testing.assert_array_equal(data['overall_sign'], SIGNS)
                sums = data['sums']
                assert sums.shape == expected_shape and np.isfinite(sums).all()
                np.testing.assert_array_equal(data['differences'], np.diff(sums, axis=-1))
            products[name] = digest(output)
            continue
        if label == 'C24P29':
            path = C24 / name
            checked(path, old['outputs_sha256'][name], provenance)
            with np.load(path, allow_pickle=False) as data:
                assert data['bootstrap_sha256'] == inputs['bootstrap.npz']
                assert data['rf_fm'] == point['rf_fm']
                np.testing.assert_array_equal(data['tseps'], times)
                np.testing.assert_array_equal(data['root_fm'], z[roots])
                sums = data['sumratio'][:, :, 0]
        else:
            ope = producer.read_operators(root_plan, point)
            ratios, valid = make_pz0_ratios(ope, *c2, times)
            del ope
            t = np.arange(valid.shape[1])
            mask = (t >= CUT) & (t <= times[:, None] - CUT)
            np.testing.assert_array_equal(mask.sum(axis=1), times - 2*CUT + 1)
            assert valid[mask].all()
            signal = np.stack([sign*ratios[:, c, 0, j] for c, (sign, j) in enumerate(zip(SIGNS, roots))], axis=1)
            sums = np.where(mask, signal, 0.).sum(axis=-1)
            if i == 1:
                old_flow = folder / f'flow{i:02d}'
                path = old_flow / 'ratio.npz'
                receipt = read_json(old_flow / 'complete.json')
                assert receipt['inputs'] == inputs
                checked(path, receipt['artifacts']['ratio.npz'], provenance)
                with np.load(path, allow_pickle=False) as archive:
                    assert archive['bootstrap_sha256'] == inputs['bootstrap.npz']
                    assert archive['rf_fm'] == point['rf_fm']
                    saved = archive['ratio'][:, :, int(np.flatnonzero(archive['momenta'] == 0).item())]
                    old_signal = np.stack([sign*saved[:, c, j] for c, (sign, j) in enumerate(zip(SIGNS, roots))], axis=1)
                    old_times = archive['tseps']
                    current = np.searchsorted(times, old_times)
                    np.testing.assert_array_equal(times[current], old_times)
                    old_mask = archive['valid_nd_mask']
                    np.testing.assert_allclose(signal[..., current, :old_mask.shape[1]][..., old_mask],
                                               old_signal[..., old_mask], rtol=2e-9, atol=2e-10)
        assert sums.shape == expected_shape and np.isfinite(sums).all()
        pending = output.with_suffix('.partial.npz')
        np.savez_compressed(pending, sums=sums, differences=np.diff(sums, axis=-1), tseps=times, root_a=roots,
                            root_fm=z[roots], a_fm=a, rf_fm=point['rf_fm'],
                            bootstrap_sha256=inputs['bootstrap.npz'], cut=CUT, overall_sign=SIGNS)
        pending.replace(output)
        products[name] = digest(output)
        print(label, f'r_f={point["rf_fm"]:.5f}, T/a={times[0]}–{times[-1]}', flush=True)
    write_json(out / 'manifest.json', dict(ensemble=label, nconf=plan['nconf'], nboot=plan['nboot'],
        bootstrap_sha256=inputs['bootstrap.npz'], a_fm=a, roots_fm=z[roots].tolist(), tseps=times.tolist(),
        window_fm=WINDOW, cut=CUT, overall_sign=SIGNS, estimator=plan['estimator'],
        code_sha256=digest(Path(__file__)), inputs_sha256=provenance, outputs_sha256=products))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ensemble', choices=ENSEMBLES)
    build(parser.parse_args().ensemble)
