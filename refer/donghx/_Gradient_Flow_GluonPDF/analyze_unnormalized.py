"""Repeat the four-ensemble Pz=0 TU analysis in absolute matrix-element units."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent / 'gluon_gf_TU_Pz0_four_ensembles_NNLO_m0_20261217'
sys.path.insert(0, str(PRIOR))
from run import (COVCUT, HBARC, LABELS, QMIN, RF_CUT, WINDOWS, Z, align,
                 endpoints, extrapolate, sha, write_table, zms)


def verified_inputs():
    receipt = json.loads((PRIOR / 'complete.json').read_text())['artifacts_sha256']
    loaded = {}
    for name in ('native', 'continuum', 'zero_flow'):
        path = PRIOR / f'{name}.npz'
        assert sha(path) == receipt[path.name], path
        with np.load(path, allow_pickle=False) as archive:
            loaded[name] = dict(archive)
    return loaded, receipt


def continuum(native, prior):
    rf = native['rf_fm']
    a = prior['spacings_fm']
    data, inputs = {}, []
    for ensemble, spacing in zip(LABELS, a):
        z = native[f'{ensemble}_z_fm']
        bare = native[f'{ensemble}_bare']
        line = bare * np.exp(native['A_A'] * z / rf[:, None]) / spacing
        flags = native[f'{ensemble}_flags']
        sample, _, _, bracket = align(z, Z, line, flags[0], flags[0])
        np.testing.assert_array_equal(bracket, native[f'{ensemble}_interpolation_brackets'])
        np.testing.assert_array_equal(sample[..., 0], bare[..., 0] / spacing)
        data[f'{ensemble}_line_subtracted_per_fm'] = line
        data[f'{ensemble}_z_fm'] = z
        inputs.append(sample)
    np.savez_compressed(OUT / 'line_subtracted.npz', rf_fm=rf, ensembles=LABELS, **data)

    sample = np.stack(inputs)
    center, boot = sample[:, 0], sample[:, 1:]
    var = boot.var(axis=1, ddof=1)
    beta = np.empty((2, len(rf), len(Z)))
    sd = np.empty_like(beta)
    weights = np.empty((len(a), len(rf), len(Z)))
    quality = np.empty((len(rf), len(Z)))
    rows = []
    for f, j in np.ndindex(quality.shape):
        result = extrapolate(a**2, center[:, f, j], np.diag(var[:, f, j]), 1)
        b, e, w, ch, dof, q = result
        beta[:, f, j], sd[:, f, j], weights[:, f, j] = b, e, w[0]
        quality[f, j] = q
        rows.append(dict(rf_fm=rf[f], z_fm=Z[j], H_cont_per_fm=b[0], stat_sd_per_fm=e[0],
                         a2_slope_per_fm3=b[1], a2_slope_sd_per_fm3=e[1],
                         chi2=ch, dof=dof, chi2_dof=ch/dof, Q=q))
    blocks = weights[:, None] * (boot - boot.mean(axis=1, keepdims=True))
    np.testing.assert_allclose(blocks.var(axis=1, ddof=1).sum(axis=0), sd[0]**2, rtol=1e-11)
    np.testing.assert_allclose(weights.sum(axis=0), 1., atol=1e-13)
    write_table(OUT / 'continuum_fits.csv', rows)
    return dict(rf_fm=rf, z_fm=Z, spacings_fm=a, ensembles=LABELS, aligned_center=center,
                aligned_sd=np.sqrt(var), parameters=beta, errors=sd, Q=quality, blocks=blocks,
                upstream_flags=prior['upstream_flags'])


def zero_flow(cont, prior):
    rf = cont['rf_fm']
    tf = rf**2 / 8
    selected = rf > RF_CUT
    np.testing.assert_array_equal(selected, prior['selected'])
    factors = endpoints(rf)[0][1, :, 0]
    np.testing.assert_allclose(factors, prior['endpoint_NNLO'], rtol=1e-13)
    matched = factors[:, None] * cont['parameters'][0]
    matched_sd = factors[:, None] * cont['errors'][0]
    matched[:, 0] = matched_sd[:, 0] = np.nan
    matched_blocks = factors[:, None] * cont['blocks']
    beta = np.full((len(Z), 2), np.nan)
    sd = np.full_like(beta, np.nan)
    quality = np.full(len(Z), np.nan)
    block = np.zeros((len(LABELS), cont['blocks'].shape[1], len(Z)))
    rows = []
    for j in range(1, len(Z)):
        inputs = matched_blocks[:, :, selected, j]
        cov = sum(np.cov(samples, rowvar=False, ddof=1) for samples in inputs)
        np.testing.assert_allclose(np.diag(cov), matched_sd[selected, j]**2, rtol=1e-11)
        result = extrapolate(tf[selected], matched[selected, j], cov, 1)
        b, e, w, ch, dof, q = result
        beta[j], sd[j], quality[j] = b, e, q
        block[:, :, j] = inputs @ w[0]
        rows.append(dict(z_fm=Z[j], H_zero_per_fm=b[0], stat_sd_per_fm=e[0],
                         slope_per_fm3=b[1], slope_sd_per_fm3=e[1], chi2=ch, dof=dof,
                         chi2_dof=ch/dof, Q=q, previous_normalized_H_zero=prior['parameters'][j, 0],
                         previous_normalized_stat_sd=prior['errors'][j, 0],
                         previous_normalized_zero_flow_Q=prior['Q'][j],
                         continuum_Q_below_0p01=int(np.count_nonzero(cont['Q'][selected, j] < QMIN)),
                         previous_continuum_Q_below_0p01=prior['continuum_failed'][j],
                         weak_ensemble_flow_points=prior['upstream_flag_counts'][0, j]))
    covariance = sum(np.cov(samples, rowvar=False, ddof=1) for samples in block)
    np.testing.assert_allclose(np.diag(covariance)[1:], sd[1:, 0]**2, rtol=1e-9)
    permutation = prior['boot_permutation']
    boot = beta[:, 0] + block[np.arange(len(LABELS))[:, None], permutation].sum(axis=0)
    write_table(OUT / 'zero_flow_fits.csv', rows)
    return dict(z_fm=Z, rf_fm=rf, tf_fm2=tf, selected=selected, endpoint_NNLO=factors,
                matched=matched, matched_sd=matched_sd, parameters=beta, errors=sd, Q=quality,
                covariance=covariance, blocks=block, boot=boot, boot_permutation=permutation)


def mass_fit(z, samples, cov):
    """Profile the overall amplitude for a correlated fit in matrix-element space."""
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    eigen, vec = np.linalg.eigh(corr)
    keep = eigen > eigen[-1] * COVCUT
    dof = int(keep.sum()) - 2
    assert dof > 0
    white = (vec[:, keep].T / sd) / np.sqrt(eigen[keep, None])
    target = samples @ white.T
    reference, length = zms(z), z/HBARC

    def basis(mass):
        return white @ (reference * np.exp(mass * length))

    # Find the best bracket in the profile before refining it for each replica.
    grid = np.linspace(-8., 8., 321)
    templates = white @ (reference[:, None] * np.exp(length[:, None] * grid))
    directions = templates / np.linalg.norm(templates, axis=0)
    start = np.argmax((target @ directions)**2, axis=1)
    fits = np.empty((len(samples), 2))
    for i, (y, j) in enumerate(zip(target, start)):
        def chisq(mass):
            t = basis(mass)
            residual = y - (y @ t)/(t @ t)*t
            return residual @ residual

        lower, upper = grid[max(0, j-1)], grid[min(len(grid)-1, j+1)]
        fit = minimize_scalar(chisq, bounds=(lower, upper), method='bounded',
                              options=dict(xatol=1e-9))
        assert fit.success
        mass = fit.x
        t = basis(mass)
        fits[i] = (y @ t)/(t @ t), mass
        if i == 0:
            chisq_center = float(fit.fun)
    edge = (abs(fits[1:, 1]) > grid[-1] - 1e-5).sum()
    assert abs(fits[0, 1]) < grid[-1] - 1e-5
    return fits, chisq_center, dof, float(chi2.sf(chisq_center, dof)), int(edge)


def short_distance(zero, prior):
    fits, rows = [], []
    for lo, hi in WINDOWS:
        use = (Z >= lo-1e-12) & (Z <= hi+1e-12)
        per_window = []
        for label, data in [('no_local_norm', zero), ('local_norm', prior)]:
            y = np.vstack((data['parameters'][use, 0], data['boot'][:, use]))
            cov = data['covariance'][np.ix_(use, use)]
            p, ch, dof, q, edge = mass_fit(Z[use], y, cov)
            per_window.append(p)
            p16, p84 = np.quantile(p[1:], [.16, .84], axis=0)
            rows.append(dict(branch=label, z_min_fm=lo, z_max_fm=hi,
                             amplitude=p[0, 0], amplitude_stat_sd=p[1:, 0].std(ddof=1),
                             amplitude_units='fm^-1' if label == 'no_local_norm' else '1',
                             m0_GeV=p[0, 1], m0_stat_sd_GeV=p[1:, 1].std(ddof=1),
                             m0_boot_p16_GeV=p16[1], m0_boot_p84_GeV=p84[1],
                             chi2=ch, dof=dof, chi2_dof=ch/dof, Q=q,
                             zero_flow_Q_below_0p01=int(np.count_nonzero(data['Q'][use] < QMIN)),
                             search_limit_boot_count=edge))
        fits.append(per_window)
    write_table(OUT / 'm0_fits.csv', rows)
    return np.asarray(fits)


def main():
    sources, receipt = verified_inputs()
    cont = continuum(sources['native'], sources['continuum'])
    prior = sources['zero_flow']
    zero = zero_flow(cont, prior)
    fits = short_distance(zero, prior)
    np.savez_compressed(OUT / 'continuum.npz', **cont)
    np.savez_compressed(OUT / 'zero_flow.npz', **zero)
    np.savez_compressed(OUT / 'm0.npz', windows_fm=WINDOWS,
                        branches=['no_local_norm', 'local_norm'], parameters=['amplitude', 'm0_GeV'],
                        fits=fits)
    settings = dict(previous_directory=str(PRIOR), input_sha256={
        str(PRIOR / f'{name}.npz'): receipt[f'{name}.npz'] for name in sources
    }, code_sha256=sha(Path(__file__)), A_A=float(sources['native']['A_A']),
                    continuum='absolute M/a (fm^-1), a^2 GLS', rf_min_exclusive_fm=RF_CUT,
                    matching='NNLO bilocal endpoint for z>0', local_normalization=False,
                    correlated_m0_model='H_zero = amplitude * notebook Z_MS * exp(m0 * abs(z)/hbarc)',
                    covariance_cut=COVCUT, mass_search_GeV=[-8, 8])
    (OUT / 'provenance.json').write_text(json.dumps(settings, indent=2) + '\n')
    print(f"Stored nine continuum fits at each distance, {len(Z)-1} zero-flow points and {2*len(WINDOWS)} mass fits.")


if __name__ == '__main__':
    main()
