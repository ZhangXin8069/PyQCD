"""Refit the NNLO zero-flow residual masses using the notebook spin-two OPE."""

import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

OUT = Path(__file__).resolve().parent
WORK = OUT.parent
sys.path.insert(0, str(WORK / 'gluon_gf_T_TS_NNLO_stage_comparison_20261213/m0_fit_comparison'))
from plot_before_after import MASS_CORRECTION, REST_CORRECTION, moving_page, rest_page
from plot_m0_fits import (
    BASE, CUTOFF, HBARC, LABELS, MODEL_LABELS, NNLO, QMIN, WINDOWS, PdfPages, plt,
    scan, verified_archive,
)
from plot_rgr_lrr_before_after import SOURCE

NOTEBOOK = Path('/public/home/donghx/.codex/Markdown/RGR_LRR_unpolarized_titi_minus_ijij.nb')
SCHEMES = ('T · notebook NLO', 'T−S · notebook NLO', 'T−S · notebook RGR+LRR')
FILENAMES = ('T_notebook_NLO_before_after.pdf', 'T_S_notebook_NLO_before_after.pdf',
             'T_S_notebook_RGR_LRR_before_after.pdf')


def read_data():
    with verified_archive(BASE / 'zero_flow_T_TS.npz') as data:
        gf, = np.flatnonzero(data['schemes'] == NNLO)
        np.testing.assert_array_equal(data['operators'], ('T', 'T-S'))
        z, pz = data['z_fm'], data['Pz_GeV']
        before = np.concatenate((data['parameters'][:, gf, None, ..., 0],
                                 data['paired_replicas'][:, gf]), axis=1)
        quality = data['Q'][:, gf, 0]
    with verified_archive(SOURCE / 'rgr_lrr_ts.npz') as data:
        gf, = np.flatnonzero(data['GF_orders'] == NNLO)
        c, = np.flatnonzero(data['scale_c'] == 1.)
        np.testing.assert_allclose(z, data['z_fm'], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(pz, data['Pz_GeV'])
        np.testing.assert_allclose(before[1], data['zero_flow_samples'][gf], rtol=2e-12,
                                   atol=2e-12)
        indices = [np.flatnonzero(data['targets'] == target).item()
                   for target in ('NLO', 'RGR+LRR')]
        references = data['coefficient_grid'][c, indices]

    # Compare the archived implementation with the notebook's saved central curves.
    i15, = np.flatnonzero(np.isclose(z, .15, rtol=0, atol=1e-14))
    expected = [1.491545607690905, 1.6583336150896417]
    notebook_source = NOTEBOOK.read_text()
    assert all(f'{{0.15, {value}}}' in notebook_source for value in expected)
    np.testing.assert_allclose(references[:, i15], expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(pz, [0., 1.5, 2., 2.5])
    assert before.shape == (2, 2001, 4, len(z))
    return z, pz, before[[0, 1, 1]], quality[[0, 1, 1]], references[[0, 0, 1]]


def fit_and_correct(z, pz, before, quality, references):
    scan.analyze.COVCUT = CUTOFF
    fit_samples = np.zeros((len(SCHEMES), len(MODEL_LABELS), len(WINDOWS), before.shape[1], 2))
    rows = []
    for channel, model, window in np.ndindex(fit_samples.shape[:3]):
        lo, hi = WINDOWS[window]
        use = (z >= lo - 1e-12) & (z <= hi + 1e-12)
        ell = z[use] / HBARC
        y = np.log(before[channel, :, 0][:, use] / references[channel, use])
        x, data = (ell, y) if model else (np.ones_like(ell), y / ell)
        cov = np.cov(data[1:], rowvar=False, ddof=1)
        beta, sd, transform, chi2, dof, q = scan.analyze.extrapolate(x, data[0], cov, model)
        boot = data[1:] @ transform.T
        np.testing.assert_allclose(sd, boot.std(axis=0, ddof=1), rtol=2e-10)
        fit = fit_samples[channel, model, window]
        fit[0, -len(beta):] = beta
        fit[1:, -len(beta):] = boot
        rows.append(dict(scheme=SCHEMES[channel], model_parameters=model + 1, zmin_fm=lo,
                         zmax_fm=hi, b=fit[0, 0], b_sd=fit[1:, 0].std(ddof=1),
                         m0_GeV=fit[0, 1], m0_sd_GeV=sd[-1], chi2=chi2, dof=dof,
                         chi2_per_dof=chi2/dof, Q=q,
                         zero_flow_Q_below_0p01=int((quality[channel, use] < QMIN).sum())))

    distance = np.abs(z)/HBARC
    exponent = -fit_samples[..., 1, None, None]*distance
    exponent = exponent - fit_samples[..., 0, None, None]*(pz[:, None] == 0.)
    after = before[:, None, None] * np.exp(exponent)
    assert np.isfinite(after).all()
    return fit_samples, after, rows


def draw(z, pz, before, quality, references, fit_samples, after, rows):
    values = np.concatenate((np.repeat(before[:, None, None, 0], len(MODEL_LABELS), axis=1),
                             after[..., 0, :, :]), axis=2)
    before_sd = before[:, None, None, 1:].std(axis=3, ddof=1)
    errors = np.concatenate((np.repeat(before_sd, len(MODEL_LABELS), axis=1),
                             after[..., 1:, :, :].std(axis=3, ddof=1)), axis=2)
    fit_q = np.array([r['Q'] for r in rows]).reshape(fit_samples.shape[:3])
    short = (z <= .30 + 1e-12)
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': .22,
                         'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42})
    for channel, (scheme, filename) in enumerate(zip(SCHEMES, FILENAMES)):
        reference = PchipInterpolator(z[short], references[channel, short], extrapolate=False)
        with PdfPages(OUT / filename) as pdf:
            for model, label in enumerate(MODEL_LABELS):
                intercept = r'$b$ free' if model else r'$b=0$'
                title = fr'{scheme}  ·  NNLO GF endpoint  ·  {label} ({intercept})'
                correction = REST_CORRECTION if model else MASS_CORRECTION
                rest_page(pdf, z, values[:, model, :, 0], errors[:, model, :, 0], channel,
                          quality[channel], fit_q[channel, model], title, correction,
                          reference=reference, reference_range=(z[short][0], z[short][-1]),
                          reference_label=r'Notebook $Z_{\overline{\mathrm{MS}}}$ reference',
                          reference_note='Reference and ratios shown through 0.30 fm.')
                mass = fit_samples[channel, model, ..., 1]
                labels = ('Before correction', *(
                    f'{window} fm\n' + fr'$m_0={row[0]:+.3f}\pm{row[1:].std(ddof=1):.3f}$ GeV'
                    for window, row in zip(LABELS, mass)))
                moving_page(pdf, z, pz, values[:, model], errors[:, model], channel, title,
                            labels=labels, legend_columns=3, zoom=(-.5, 3.))
    subprocess.run(['pdfunite', *FILENAMES, 'all_before_after.pdf'], cwd=OUT, check=True)


def main():
    z, pz, before, quality, references = read_data()
    fit_samples, after, rows = fit_and_correct(z, pz, before, quality, references)
    with (OUT / 'm0_fits.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUT / 'm0_corrected.npz', schemes=SCHEMES, z_fm=z, Pz_GeV=pz,
                        windows_fm=WINDOWS, models=MODEL_LABELS, parameter_names=['b', 'm0_GeV'],
                        before=before, after=after, fit_samples=fit_samples, GF_order=NNLO,
                        Q_Pz0_zero_flow=quality, references=references, notebook=str(NOTEBOOK),
                        notebook_sha256=scan.analyze.sha(NOTEBOOK))
    draw(z, pz, before, quality, references, fit_samples, after, rows)
    print(f'Wrote {len(rows)} fits and before/after plots to {OUT}')


if __name__ == '__main__':
    main()
