"""Fit same-z ratios to the largest C24P29 flow radius on paired samples."""

import importlib.util
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
BASE = WORK / 'gluon_gf_C24P29_Pz0_bare_sumdiff_TU1p1_1p5_20261216'
SOURCE = WORK / 'gluon_gf_TU_TH_anchor060_T0p7_1p1_20261206/C24P29'
WINDOW_CODE = WORK / 'gluon_gf_adjacent_anchor060_Tonly_20261203/run.py'
sys.path.insert(0, str(WORK / 'gluon_gf_C24P29_sumdiff_start_anchor070_20261215'))
from fit_sumdiff import RATIO_AXES, CHANNELS, ENGINE, ESTIMATOR, NAMES, SETTINGS
from fit_sumdiff import checked, digest, read_engine, read_json, write_json, write_table


def load_flow(flow, manifest, plan, inputs, provenance):
    matrix_path = BASE / f'{flow}_matrix.npz'
    checked(matrix_path, manifest['outputs_sha256'][matrix_path.name], provenance)
    with np.load(matrix_path, allow_pickle=False) as matrix:
        assert tuple(matrix['momenta']) == (0,) and tuple(matrix['channels']) == CHANNELS
        assert matrix['bootstrap_sha256'] == inputs['bootstrap.npz'] and not matrix['local_normalization']
        assert matrix['overall_sign'].tolist() == manifest['overall_sign']
        fields = ('rf_fm', 'z_a', 'z_fm', 'tseps', 'root_a', 'anchor_a')
        info = {key: matrix[key] for key in fields}
        info['matrix'] = np.concatenate((matrix['M_selected'][None], matrix['M_boot_selected']), axis=0)[:, :, 0]
        info['quality'] = np.concatenate((matrix['quality_accepted'][None], matrix['quality_boot']), axis=0)[:, :, 0]
        info['weak'] = matrix['weak_denominator'][:, :, 0]
        np.testing.assert_allclose(info['matrix'][1:].std(axis=0, ddof=1), matrix['M_bootstrap_sd'][:, 0])
    ratio_path = SOURCE / flow / 'ratio.npz'
    receipt = read_json(ratio_path.parent / 'complete.json')
    assert receipt['inputs'] == inputs
    checked(ratio_path, receipt['artifacts']['ratio.npz'], provenance)
    with np.load(ratio_path, allow_pickle=False) as data:
        assert tuple(data['axes']) == RATIO_AXES and tuple(data['channels']) == CHANNELS
        assert data['estimator'] == ESTIMATOR and data['bootstrap_sha256'] == inputs['bootstrap.npz']
        assert data['input_manifest_sha256'] == inputs['input_manifest.json']
        for key in ('rf_fm', 'tseps', 'z_fm'):
            np.testing.assert_array_equal(data[key], info[key])
        raw = data['ratio'][:, :, int(np.flatnonzero(data['momenta'] == 0).item())].copy()
        valid = data['valid_nd_mask']
    np.testing.assert_array_equal(info['tseps'], plan['tseps'])
    assert raw.shape == (plan['nboot'] + 1, 2, len(info['z_fm']), *valid.shape)
    assert np.isfinite(raw[..., valid]).all() and np.isnan(raw[..., ~valid]).all()
    np.testing.assert_array_equal(raw[:, 1, 0][..., valid], 0.)
    assert np.isfinite(info['matrix']).all()
    info.update(valid=valid, ratio=raw)
    return info


def fit_point(engine, ratio, reference, registered, nconf):
    registry, masks, common = registered
    ref_boot = reference[1:, common]
    ref_sd = ref_boot.std(axis=0, ddof=1)
    ref_snr = np.divide(abs(ref_boot.mean(axis=0)), ref_sd, out=np.full_like(ref_sd, np.inf), where=ref_sd > 0)
    ref_abs = abs(ref_boot)
    median = np.median(ref_abs, axis=0)
    q01 = np.quantile(ref_abs, .01, axis=0)
    sign_flip = (np.sign(ref_boot) != np.sign(reference[0, common])).mean(axis=0)
    fits, report = [], []
    for row, mask in zip(registry, masks):
        sample = ratio[:, mask]
        size = sample.shape[1]
        use = mask[common]
        weak = bool(np.any(ref_snr[use] < 3) or np.any(q01[use] < .05 * median[use]))
        if size < 2 or not np.isfinite(sample).all():
            reason = row['status'] if size < 2 else 'nonfinite_ratio'
            fit = engine.unavailable(len(sample) - 1, 1, size, reason)
        else:
            fit = engine.fit_constant(sample[0], sample[1:], 1, nconf)
        penalty = 2 * (1 + int(common.sum()) - size)
        fit.update(AIC=fit['chi2'] + penalty, AIC_boot=fit['chi2_boot'] + penalty)
        fits.append(fit)
        report.append(dict(M=fit['parameters'][0], sd=fit['parameters_boot'][:, 0].std(ddof=1),
            chi2=fit['chi2'], chi2_dof=fit['chi2_dof'], dof=fit['dof'], Q=fit['Q'], AIC=fit['AIC'],
            pass_fit=fit['quality_accepted'], replica_pass_fraction=fit['replica_quality'].mean(),
            sample_rank=fit['sample_rank'], effective_rank=fit['effective_rank'],
            shrinkage=fit.get('shrinkage', np.nan), retained_condition=fit.get('retained_condition', np.nan),
            min_denominator_snr=ref_snr[use].min(initial=np.inf),
            max_denominator_sign_flip=sign_flip[use].max(initial=0.),
            weak_denominator=weak, unavailable_reason=fit['unavailable_reason']))
    selected = engine.select(fits)
    weights = np.vstack((selected['candidate_weight'], selected['candidate_weight_boot']))
    values = np.r_[selected['M_selected'], selected['M_boot_selected'][:, 0]]
    np.testing.assert_allclose(weights.sum(axis=1), np.isfinite(values), atol=2e-12)
    np.testing.assert_allclose(values, np.sum(weights * np.nan_to_num(np.column_stack(
        (selected['candidate_M'], selected['candidate_M_boot'][:, :, 0])).T), axis=1))
    for i, row in enumerate(report):
        row.update(central_weight=weights[0, i], mean_bootstrap_weight=weights[1:, i].mean())
    return dict(values=values, weights=weights,
        quality=np.r_[selected['quality_accepted'], selected['replica_quality']],
        fallback=np.r_[selected['fallback_candidate_index'], selected['replica_fallback_candidate_index']],
        candidate_weak=np.array([row['weak_denominator'] for row in report]),
        candidate_values=np.column_stack((selected['candidate_M'], selected['candidate_M_boot'][:, :, 0])).T,
        candidate_quality=np.column_stack((selected['candidate_quality'], selected['candidate_replica_quality'])).T,
        candidate_aic=np.column_stack((selected['candidate_AIC'], selected['candidate_AIC_boot'])).T,
        report=report)


def process_flow(record, reference, registered, is_reference, engine, nconf):
    for key in ('valid', 'z_a', 'z_fm', 'tseps', 'root_a', 'anchor_a'):
        np.testing.assert_array_equal(record[key], reference[key])
    raw, denominator = record['ratio'], reference['ratio']
    valid = record['valid']
    low = raw.shape[:3]
    n_candidates = len(registered[0])
    observed = np.full_like(raw, np.nan)
    factor = np.full(low, np.nan)
    factor_quality = np.zeros(low, bool)
    weak = np.zeros(low, bool)
    fallback = np.full(low, -2, int)
    weights = np.zeros((*low, n_candidates))
    candidate_values = np.full_like(weights, np.nan)
    candidate_quality = np.zeros_like(weights, bool)
    candidate_aic = np.full_like(weights, np.nan)
    candidate_rows, rows = [], []
    available = np.ones(low[1:], bool)
    available[1, 0] = False  # This channel is an exact odd zero at both flows.
    if is_reference:
        factor[:, available] = 1.
        factor_quality[:, available] = True
    else:
        domain = available[None, :, :, None, None] & valid
        np.divide(raw, denominator, out=observed, where=domain & (denominator != 0.))
    for c, j in np.argwhere(available & (not is_reference)):
        fit = fit_point(engine, observed[:, c, j], denominator[:, c, j], registered, nconf)
        factor[:, c, j], factor_quality[:, c, j], fallback[:, c, j] = (
            fit['values'], fit['quality'], fit['fallback'])
        weights[:, c, j] = fit['weights']
        candidate_values[:, c, j] = fit['candidate_values']
        candidate_quality[:, c, j] = fit['candidate_quality']
        candidate_aic[:, c, j] = fit['candidate_aic']
        weak[:, c, j] = fit['candidate_weak'][weights[:, c, j].argmax(axis=-1)]
        for k, report in enumerate(fit['report']):
            candidate_rows.append(dict(rf_fm=float(record['rf_fm']), channel=NAMES[c], z_a=j,
                                       candidate=k, **report))

    matrix = reference['matrix'] * factor
    matrix[:, 1, 0] = 0.
    quality = reference['quality'] & factor_quality
    weak_path = weak | reference['weak']
    std = matrix[1:].std(axis=0, ddof=1)
    std_old = record['matrix'][1:].std(axis=0, ddof=1)
    difference = matrix - record['matrix']
    paired_sd = difference[1:].std(axis=0, ddof=1)
    factor_sd = factor[1:].std(axis=0, ddof=1)
    assert np.isfinite(matrix).all() and np.isfinite(factor[:, available]).all()
    if is_reference:
        np.testing.assert_array_equal(matrix, record['matrix'])
    statuses = np.where(available, np.where(quality[0], 'quality_accepted', 'finite_diagnostic'),
                        'exact_odd_symmetry_zero')
    quality_for_output = quality.copy()
    quality_for_output[:, 1, 0] = True

    for c, j in np.ndindex(available.shape):
        corr = np.nan
        if available[c, j] and not is_reference:
            num = raw[1:, c, j][:, registered[2]]
            den = denominator[1:, c, j][:, registered[2]]
            num = num - num.mean(axis=0)
            den = den - den.mean(axis=0)
            corr = (np.sum(num * den, axis=0) /
                    np.sqrt(np.sum(num**2, axis=0) * np.sum(den**2, axis=0))).mean()
        rows.append(dict(channel=NAMES[c], z_a=j, z_fm=record['z_fm'][j], rf_fm=float(record['rf_fm']),
            rf_ref_fm=float(reference['rf_fm']), reference=is_reference, M=matrix[0, c, j], sd=std[c, j],
            M_independent=record['matrix'][0, c, j], sd_independent=std_old[c, j],
            error_ratio=std[c, j] / std_old[c, j] if std_old[c, j] > 0 else np.nan,
            paired_delta=difference[0, c, j], paired_sd=paired_sd[c, j],
            paired_pull=difference[0, c, j] / paired_sd[c, j] if paired_sd[c, j] > 0 else np.nan,
            factor=factor[0, c, j], factor_sd=factor_sd[c, j], mean_input_correlation=corr,
            dominant_candidate=int(weights[0, c, j].argmax()) if weights[0, c, j].any() else -1,
            central_fit_pass=factor_quality[0, c, j], factor_fallback_candidate=fallback[0, c, j],
            factor_fallback_fraction=(fallback[1:, c, j] >= 0).mean(), status=statuses[c, j],
            weak_crossflow_denominator=weak[0, c, j], weak_reference_path=reference['weak'][0, c, j],
            weak_independent_path=record['weak'][0, c, j], weak_denominator=weak_path[0, c, j]))
    return dict(M=matrix[0], M_boot=matrix[1:], sd=std, M_independent=record['matrix'][0],
        M_independent_boot=record['matrix'][1:], sd_independent=std_old,
        M_quality=np.where(quality_for_output[0], matrix[0], np.nan),
        M_boot_quality=np.where(quality_for_output[1:], matrix[1:], np.nan),
        status=statuses, quality_accepted=quality[0], quality_boot=quality[1:],
        factor=factor, factor_sd=factor_sd, factor_quality=factor_quality, factor_fallback_candidate=fallback,
        ratio_observed=observed, factor_aic_weights=weights, candidate_values=candidate_values,
        candidate_quality=candidate_quality, candidate_aic=candidate_aic,
        weak_crossflow_denominator=weak, weak_reference_path=reference['weak'], weak_denominator=weak_path,
        paired_delta=difference[0], paired_sd=paired_sd, z_fm=record['z_fm'], z_a=record['z_a'],
        rf_fm=record['rf_fm'], rf_ref_fm=reference['rf_fm'], tseps=record['tseps'], valid=valid,
        root_a=record['root_a'], anchor_a=record['anchor_a']), rows, candidate_rows


def main():
    provenance = {}
    base_manifest = BASE / 'fit_manifest.json'
    checked(base_manifest, read_json(BASE / 'complete.json')['fit_manifest_sha256'], provenance)
    manifest = read_json(base_manifest)
    inputs = read_json(SOURCE / 'inputs_complete.json')
    for name in ('input_manifest.json', 'bootstrap.npz'):
        checked(SOURCE / name, inputs[name], provenance)
    plan = read_json(SOURCE / 'input_manifest.json')
    assert plan['nconf'] == manifest['nconf'] and plan['nboot'] == manifest['nboot']
    assert inputs['bootstrap.npz'] == manifest['bootstrap_sha256']
    assert plan['estimator'] == ESTIMATOR and plan['fit_settings'] == SETTINGS
    assert all(len({row['c2'][branch][0] for branch in plan['slots']['0']['keys']}) == 1 for row in plan['rows'])
    with np.load(SOURCE / 'bootstrap.npz', allow_pickle=False) as boot:
        np.testing.assert_array_equal(boot['confs'], [row['conf'] for row in plan['rows']])
        assert boot['boot_indices'].shape == (plan['nboot'], plan['nconf'])

    spec = importlib.util.spec_from_file_location('adjacent_windows', WINDOW_CODE)
    window_source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(window_source)
    assert window_source.CUTS == tuple(manifest['edge_cuts'])
    t_low, t_high = manifest['edge_T_open_fm']
    assert np.all((t_low < np.array(plan['tseps'])*plan['a_fm']) & (np.array(plan['tseps'])*plan['a_fm'] < t_high))
    flows = dict(zip(manifest['flows'], plan['points'], strict=True))
    ref_flow = max(flows, key=lambda key: flows[key]['rf_fm'])
    reference = load_flow(ref_flow, manifest, plan, inputs, provenance)
    registered = window_source.windows(reference['tseps'], reference['valid'])
    registry, masks, common = registered
    assert len(registry) == 30 and sum(row['full_T'] for row in registry) == 3
    registry_path = ROOT / 'candidate_windows.csv'
    write_table(registry_path, [dict(candidate=i, **row, omit=int(common.sum())-row['nobs'])
                               for i, row in enumerate(registry)])
    all_rows, all_candidates, products = [], [], [registry_path]
    engine = read_engine()
    for flow, point in flows.items():
        current = reference if flow == ref_flow else load_flow(flow, manifest, plan, inputs, provenance)
        assert current['rf_fm'] == point['rf_fm']
        data, rows, report = process_flow(current, reference, registered, flow == ref_flow, engine, plan['nconf'])
        path = ROOT / f'{flow}.npz'
        np.savez_compressed(path, **data, channels=NAMES, n_z=0, reference=flow == ref_flow,
                            masks=masks, common_mask=common, bootstrap_sha256=inputs['bootstrap.npz'])
        products.append(path)
        all_rows.extend(rows)
        all_candidates.extend(report)
        print(f'{flow} rf={float(current["rf_fm"]):.5f} '
              f'weak in direct ratio={data["weak_crossflow_denominator"][0].sum()} '
              f'central factors passed={data["factor_quality"][0].sum()}', flush=True)
    assert len(all_rows) == 216 and len(all_candidates) == 8*23*30
    for name, rows in (('matrix_comparison.csv', all_rows), ('candidate_fits.csv', all_candidates)):
        path = ROOT / name
        write_table(path, rows)
        products.append(path)
    write_json(ROOT / 'fit_manifest.json', dict(ensemble='C24P29', n_z=0, nconf=plan['nconf'],
        nboot=plan['nboot'], bootstrap_sha256=inputs['bootstrap.npz'], flow_reference=ref_flow,
        rf_ref_fm=float(reference['rf_fm']), a_fm=plan['a_fm'], channels=NAMES, flows=list(flows),
        reference_anchor_fm=manifest['anchor_fm'], reference_source=str(base_manifest),
        reference_start_cut=manifest['start_cut'], reference_TU_start_T_open_fm=manifest['TU_start_T_open_fm'],
        reference_TH_start_T_open_fm=manifest['TH_start_T_open_fm'], overall_sign=manifest['overall_sign'],
        physical_T_open_fm=manifest['edge_T_open_fm'], tseps=plan['tseps'], cuts=manifest['edge_cuts'],
        estimator='same-z ratio of vacuum-subtracted C3 via paired C3/C2 with shared C2',
        model='correlated constant, replica-wise omission-penalized AIC', aic_score='chi2 + 2 + 2*N_omit',
        n_common=int(common.sum()), weak_snr_threshold=3, weak_relative_q01_threshold=.05,
        weak_path_policy='dominant candidate warning OR reference reconstruction warning',
        fit_settings=SETTINGS, local_normalization=False, inputs_sha256=provenance,
        code_sha256={str(p): digest(p) for p in (Path(__file__), ENGINE, WINDOW_CODE)},
        outputs_sha256={p.name: digest(p) for p in products}))


if __name__ == '__main__':
    main()
