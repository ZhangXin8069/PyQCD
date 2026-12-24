"""Fit paired summed-ratio differences and reconstruct absolute bare amplitudes."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
BASELINE = WORK / 'gluon_gf_C24P29_bare_anchor070_20261215'
SOURCE = WORK / 'gluon_gf_TU_TH_anchor060_T0p7_1p1_20261206/C24P29'
RECONSTRUCT = WORK / 'gluon_gf_TU_TH_twostate_starts_anchor060_20261207'
ENGINE = WORK / 'quark_gf_adjacent_ref75_boot500_T0p8_1p1_20261122/code/engine.py'
sys.path.insert(0, str(RECONSTRUCT))
from reconstruct import assemble

CHANNELS = ('unpolarized_TU_plus_Re', 'helicity_TH_odd_Im')
NAMES = ('TU', 'TH')
MOMENTA = (0, 3, 4, 5, 6)
RATIO_AXES = ('central_plus_boot', 'channel', 'momentum', 'z', 'T', 'insertion')
ESTIMATOR = 'paired_disconnected_tu_plus_th_odd_signed_axes'
SIGNS = (-1, 1)
CUT = 3
T_RANGE = (.7, 1.1)
ANCHOR = .7
HBARC = .1973269804
SETTINGS = dict(svdcut=1e-8, q_min=1e-6, chi2_dof_max=1000., min_finite_boot_fraction=.90)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def checked(path, expected, provenance):
    actual = digest(path)
    assert actual == expected, path
    provenance[str(path)] = actual


def write_json(path, value):
    pending = path.with_suffix('.partial.json')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def write_table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_engine():
    previous = sys.modules.get('common')
    sys.modules['common'] = SimpleNamespace(CFG=SETTINGS)
    try:
        spec = importlib.util.spec_from_file_location('sumdiff_constant_gls', ENGINE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            del sys.modules['common']
        else:
            sys.modules['common'] = previous
    return module


def fit_roots(engine, difference, nconf):
    fits = [[engine.fit_constant(difference[0, c, p], difference[1:, c, p], 1, nconf)
             for p in range(len(MOMENTA))] for c in range(len(CHANNELS))]
    for c, p in np.ndindex(len(CHANNELS), len(MOMENTA)):
        fit = fits[c][p]
        assert fit['numerically_identifiable'] and fit['dof'] == 2
        assert np.isfinite(fit['parameters_boot']).all()
        # Check the correlated estimator independently through the normal equations.
        W = fit['whitening']
        precision = W.T @ W
        ones = np.ones(difference.shape[-1])
        weights = (ones @ precision) / (ones @ precision @ ones)
        np.testing.assert_allclose(fit['linear_operator'][0], weights, rtol=2e-12, atol=1e-12)
        np.testing.assert_allclose(fit['parameters'][0], weights @ difference[0, c, p])
        np.testing.assert_allclose(fit['parameters_boot'][:, 0], difference[1:, c, p] @ weights)
        np.testing.assert_allclose(fit['parameters_sd'][0],
                                   (difference[1:, c, p] @ weights).std(ddof=1))
    fields = ('parameters', 'parameters_boot', 'parameters_sd', 'chi2', 'chi2_boot',
              'Q', 'Q_boot', 'chi2_dof', 'dof', 'quality_accepted', 'replica_quality',
              'conditional_residual_quality', 'finite_boot_fraction', 'linear_operator',
              'design', 'whitening', 'raw_covariance', 'raw_correlation', 'raw_eigenvalues',
              'regularized_eigenvalues', 'retained_eigenmode_mask', 'shrinkage',
              'sample_rank', 'effective_rank', 'model_rank', 'retained_condition',
              'svdcut', 'numerically_identifiable')
    return {key: np.array([[fit[key] for fit in channel] for channel in fits]) for key in fields}


def fit_flow(index, plan, inputs, engine, provenance):
    folder = SOURCE / f'flow{index:02d}'
    baseline = BASELINE / folder.name
    out = ROOT / folder.name
    out.mkdir(exist_ok=True)
    receipt = read_json(folder / 'complete.json')
    assert receipt['inputs'] == inputs
    checked(folder / 'ratio.npz', receipt['artifacts']['ratio.npz'], provenance)
    baseline_receipt = read_json(baseline / 'complete.json')
    for name in ('aic/matrix.npz', 'matrix.npz', 'starts.npz'):
        checked(baseline / name, baseline_receipt['outputs_sha256'][name], provenance)
    checked(baseline / 'complete.json',
            read_json(BASELINE / 'fit_manifest.json')['outputs_sha256'][f'{folder.name}/complete.json'],
            provenance)
    a, nb = plan['a_fm'], plan['nboot']
    with np.load(folder / 'ratio.npz', allow_pickle=False) as data:
        assert tuple(data['axes']) == RATIO_AXES and tuple(data['channels']) == CHANNELS
        assert tuple(data['momenta']) == MOMENTA and data['estimator'] == ESTIMATOR
        assert data['bootstrap_sha256'] == inputs['bootstrap.npz']
        assert data['input_manifest_sha256'] == inputs['input_manifest.json']
        ratio, valid, times, z = (data[key] for key in ('ratio', 'valid_nd_mask', 'tseps', 'z_fm'))
        rf, flow_tau = float(data['rf_fm']), float(data['tau'])
    np.testing.assert_array_equal(times, plan['tseps'])
    np.testing.assert_array_equal(z, np.asarray(plan['z_a']) * a)
    assert rf == plan['points'][index]['rf_fm'] and flow_tau == plan['points'][index]['tau']
    assert ratio.shape == (nb + 1, 2, len(MOMENTA), len(z), *valid.shape)
    assert np.isfinite(ratio[..., valid]).all() and np.isnan(ratio[..., ~valid]).all()
    assert np.all((T_RANGE[0] < times * a) & (times * a < T_RANGE[1]))
    np.testing.assert_array_equal(np.diff(times), 1)
    np.testing.assert_array_equal(ratio[:, 1, :, 0][..., valid], 0.)
    roots = np.array([0, np.argmin(abs(z - .2))])
    insertions = np.arange(valid.shape[1])[None, :]
    wanted = (insertions >= CUT) & (insertions <= times[:, None] - CUT)
    assert np.all(valid[wanted])
    mask = valid & wanted
    np.testing.assert_array_equal(mask.sum(axis=1), times - 2 * CUT + 1)
    # S is an unweighted sum in lattice units, so D has the original ratio units.
    signal = np.stack([SIGNS[c] * ratio[:, c, :, root] for c, root in enumerate(roots)], axis=1)
    summed = np.where(mask, signal, 0.).sum(axis=-1)
    difference = np.diff(summed, axis=-1)
    assert difference.shape == (nb + 1, 2, len(MOMENTA), 3)
    np.testing.assert_allclose(difference.sum(axis=-1), summed[..., -1] - summed[..., 0],
                               rtol=1e-12, atol=1e-12)
    del ratio, signal
    starts = fit_roots(engine, difference, plan['nconf'])

    with np.load(baseline / 'aic/matrix.npz', allow_pickle=False) as data:
        old = {key: data[key] for key in data.files if key != 'weights'}
    assert tuple(old['root_a']) == tuple(roots) and old['anchor_a'] == np.flatnonzero(z < ANCHOR)[-1]
    result = assemble(old, [{key: starts[key][c] for key in starts} for c in range(2)])
    result.update(start_quality=starts['quality_accepted'],
                  start_replica_quality=starts['replica_quality'],
                  weak_denominator=old['weak_denominator'])
    edge_fallback = old['fallback_candidate_index'].copy()
    for c, root in enumerate(roots):
        edge_fallback[:, c, :, root] = -2
        np.testing.assert_array_equal(result['M_selected'][c, :, root], starts['parameters'][c, :, 0])
        np.testing.assert_array_equal(result['M_boot_selected'][:, c, :, root],
                                      starts['parameters_boot'][c, :, :, 0].T)
        use = np.ones(len(z), bool)
        use[root] = False
        np.testing.assert_array_equal(result['factors'][:, c, :, use], old['factors'][:, c, :, use])
    result['edge_fallback_candidate_index'] = edge_fallback
    assert result['M_boot_selected'].shape == (nb, 2, len(MOMENTA), len(z))
    np.testing.assert_array_equal(result['M_boot_selected'][:, 1, :, 0], 0.)
    with np.load(baseline / 'matrix.npz', allow_pickle=False) as data:
        assert data['bootstrap_sha256'] == inputs['bootstrap.npz']
        reference, reference_boot = data['M_selected'], data['M_boot_selected']
        np.testing.assert_array_equal(data['z_fm'], z)
        np.testing.assert_array_equal(data['root_a'], roots)
    with np.load(baseline / 'starts.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['fit_mask'], mask)
        starts['reference_parameters'] = data['parameters']
        starts['reference_parameters_boot'] = data['parameters_boot']
        starts['reference_quality_accepted'] = data['quality_accepted']
    paired_sd = (result['M_boot_selected'] - reference_boot).std(axis=0, ddof=1)
    momenta_GeV = 2 * np.pi * HBARC * np.array(MOMENTA) / (plan['ls'] * a)
    metadata = {key: old[key] for key in ('z_a', 'z_fm', 'momenta', 'channels', 'axes',
                'anchor_a', 'root_a', 'factor_parent_a', 'tseps', 'rf_fm', 'estimator')}
    np.savez_compressed(out / 'matrix.npz', **metadata, **result, P_GeV=momenta_GeV,
                        bootstrap_sha256=inputs['bootstrap.npz'], overall_sign=SIGNS,
                        local_normalization=False, start_model='forward_sumratio_difference_constant',
                        reference_M=reference, reference_M_boot=reference_boot,
                        paired_delta_sd=paired_sd,
                        edge_product_path=str(baseline / 'aic/matrix.npz'),
                        edge_product_sha256=provenance[str(baseline / 'aic/matrix.npz')])
    np.savez_compressed(out / 'starts.npz', **starts, sumratio=summed, difference=difference,
                        rf_fm=rf, root_fm=z[roots], root_a=roots, tseps=times,
                        difference_lower_T_a=times[:-1], difference_upper_T_a=times[1:],
                        fit_mask=mask, valid=valid, a_fm=a, momenta=MOMENTA, cut=CUT,
                        overall_sign=SIGNS, bootstrap_sha256=inputs['bootstrap.npz'],
                        observable_axes=('central_plus_boot', 'channel', 'momentum', 'T'))
    start_rows, matrix_rows = [], []
    for c, p in np.ndindex(2, len(MOMENTA)):
        root = roots[c]
        prefix = dict(ensemble='C24P29', channel=NAMES[c], n=MOMENTA[p],
                      p_GeV=momenta_GeV[p], rf_fm=rf)
        old_root_boot = reference_boot[:, c, p, root]
        new_root_boot = result['M_boot_selected'][:, c, p, root]
        paired_error = paired_sd[c, p, root]
        change = result['M_selected'][c, p, root] - reference[c, p, root]
        start_rows.append(dict(**prefix, z_fm=z[root], M=starts['parameters'][c, p, 0],
            sd=starts['parameters_sd'][c, p, 0], chi2=starts['chi2'][c, p],
            dof=starts['dof'][c, p], chi2_dof=starts['chi2_dof'][c, p], Q=starts['Q'][c, p],
            quality_accepted=starts['quality_accepted'][c, p],
            replica_pass_fraction=starts['replica_quality'][c, p].mean(),
            finite_boot_fraction=starts['finite_boot_fraction'][c, p],
            shrinkage=starts['shrinkage'][c, p], condition=starts['retained_condition'][c, p],
            reference_M=reference[c, p, root], reference_sd=old_root_boot.std(ddof=1),
            paired_delta=change, paired_sd=paired_error, paired_pull=change / paired_error,
            paired_correlation=np.corrcoef(new_root_boot, old_root_boot)[0, 1]))
        for j, x in enumerate(z):
            matrix_rows.append(dict(**prefix, z_a=j, z_fm=x,
                M=result['M_selected'][c, p, j], sd=result['M_bootstrap_sd'][c, p, j],
                bootstrap_mean=result['M_bootstrap_mean'][c, p, j],
                reference_M=reference[c, p, j], reference_sd=reference_boot[:, c, p, j].std(ddof=1),
                paired_delta=result['M_selected'][c, p, j] - reference[c, p, j],
                paired_sd=paired_sd[c, p, j], status=result['fallback_status'][c, p, j],
                start_pass=starts['quality_accepted'][c, p],
                weak_denominator=old['weak_denominator'][0, c, p, j],
                edge_fallback=result['upstream_edge_bad'][c, p, j],
                replica_diagnostic_fraction=result['fallback_fraction'][c, p, j]))
    write_table(out / 'start_fits.csv', start_rows)
    write_table(out / 'matrix_elements.csv', matrix_rows)
    products = ('starts.npz', 'matrix.npz', 'start_fits.csv', 'matrix_elements.csv')
    write_json(out / 'complete.json', dict(rf_fm=rf,
        outputs_sha256={name: digest(out / name) for name in products}))
    print(f'r_f={rf:.5f} fm  accepted starts TU/TH '
          f'{starts["quality_accepted"].sum(axis=1).tolist()}  '
          f'max chi2/dof={starts["chi2_dof"].max():.4f}', flush=True)
    return start_rows, matrix_rows


def main():
    provenance = {}
    inputs = read_json(SOURCE / 'inputs_complete.json')
    for name in ('input_manifest.json', 'bootstrap.npz'):
        checked(SOURCE / name, inputs[name], provenance)
        shutil.copyfile(SOURCE / name, ROOT / name)
        assert digest(ROOT / name) == inputs[name]
    plan = read_json(ROOT / 'input_manifest.json')
    assert plan['physical_T_open_fm'] == list(T_RANGE) and plan['estimator'] == ESTIMATOR
    assert plan['fit_settings'] == SETTINGS and plan['symmetric_cuts'] == [2, 3, 4]
    assert plan['nboot'] == 2000 and plan['nconf'] == 875
    with np.load(ROOT / 'bootstrap.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['confs'], [row['conf'] for row in plan['rows']])
        indices = data['boot_indices']
        assert indices.shape == (plan['nboot'], plan['nconf'])
        assert ((indices >= 0) & (indices < plan['nconf'])).all()
        assert data['nboot'] == plan['nboot'] and data['resample_size'] == plan['nconf']
    baseline_manifest = read_json(BASELINE / 'fit_manifest.json')
    checked(BASELINE / 'fit_manifest.json',
            read_json(BASELINE / 'complete.json')['fit_manifest_sha256'], provenance)
    assert baseline_manifest['bootstrap'] == inputs['bootstrap.npz']
    engine = read_engine()
    starts, matrices = [], []
    for index in range(len(plan['points'])):
        flow_starts, flow_matrices = fit_flow(index, plan, inputs, engine, provenance)
        starts.extend(flow_starts)
        matrices.extend(flow_matrices)
    assert len(starts) == 90 and len(matrices) == 1080
    assert all(np.isfinite(float(row['M'])) and np.isfinite(float(row['sd'])) for row in matrices)
    write_table(ROOT / 'start_fits.csv', starts)
    write_table(ROOT / 'matrix_elements.csv', matrices)
    products = [*ROOT.glob('flow*/*.npz'), *ROOT.glob('flow*/*.csv'), *ROOT.glob('flow*/complete.json'),
                ROOT / 'start_fits.csv', ROOT / 'matrix_elements.csv',
                ROOT / 'input_manifest.json', ROOT / 'bootstrap.npz']
    counts = dict(accepted_starts=sum(bool(row['quality_accepted']) for row in starts),
                  accepted_matrix_points=sum(row['status'] == 'quality_accepted' for row in matrices),
                  exact_odd_zeros=sum(row['status'] == 'exact_odd_symmetry_zero' for row in matrices),
                  diagnostic_matrix_points=sum(row['status'] == 'finite_diagnostic' for row in matrices),
                  weak_denominator_points=sum(bool(row['weak_denominator']) for row in matrices),
                  edge_fallback_points=sum(bool(row['edge_fallback']) for row in matrices))
    write_json(ROOT / 'fit_manifest.json', dict(ensemble='C24P29',
        estimator=ESTIMATOR, ratio_axes=RATIO_AXES, channels=CHANNELS, momenta=MOMENTA,
        a_fm=plan['a_fm'], nconf=plan['nconf'], nboot=plan['nboot'], seed=plan['seed'],
        center='original_data_estimate', error='bootstrap_std_ddof_1', local_normalization=False,
        physical_T_open_fm=T_RANGE, tseps=plan['tseps'], overall_sign=SIGNS,
        root_a=[0, 2], anchor_threshold_fm=ANCHOR, actual_anchor_a=6, actual_anchor_fm=.630,
        start_model='forward_sumratio_difference_constant', start_cut=CUT,
        sumratio='S_c(T)=sum_{t=c}^{T-c} signed_R(T,t)',
        difference='D_c(T)=S_c(T+1)-S_c(T)', difference_units='original ratio lattice units',
        difference_lower_T_a=plan['tseps'][:-1], difference_upper_T_a=plan['tseps'][1:],
        start_candidate_policy='one fixed full-window constant fit per root',
        fit_settings=SETTINGS, edge_aic=baseline_manifest['aic'],
        comparison=str(BASELINE), counts=counts, inputs_sha256=provenance,
        outputs_sha256={str(path.relative_to(ROOT)): digest(path) for path in sorted(products)},
        code_sha256={str(path): digest(path) for path in
                     (Path(__file__), RECONSTRUCT / 'reconstruct.py', ENGINE)},
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python fit_sumdiff.py'))
    print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    main()
