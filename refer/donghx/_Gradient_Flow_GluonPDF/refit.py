"""Fit absolute zero-flow TU data against the gluon coefficient in matching_formulas.pdf."""

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'gluon_gf_TU_Pz0_four_ensembles_without_local_norm_20261217'
PDF_REFERENCE = Path('/public/home/donghx/.codex/Markdown/matching_formulas.pdf')
sys.path.insert(0, str(SOURCE))
from analyze_unnormalized import COVCUT, HBARC, QMIN, WINDOWS, sha, write_table

MU = 2.
ALPHA = .296
MASS_GRID = np.r_[np.arange(-120., -8., .5), np.linspace(-8., 8., 321), np.arange(8.5, 120.5, .5)]


def coefficient(z):
    log = 2 * np.log(MU * np.abs(z) * np.exp(np.euler_gamma) / (2 * HBARC))
    return 1 + ALPHA / (4 * np.pi) * (5 * log + 16)


def profile_fit(x, h, cov):
    """Fit the profiled GLS model and compare with its exact one-point limits."""
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    eigen = np.linalg.eigvalsh(corr)
    assert eigen[0] > COVCUT * eigen[-1]
    chol = np.linalg.cholesky(cov)
    whiten = np.linalg.solve(chol, np.diag(coefficient(x)))
    targets = np.linalg.solve(chol, h.T).T
    ell = x/HBARC

    def directions(masses):
        exponent = ell[:, None] * masses
        shape = whiten @ np.exp(exponent-exponent.max(axis=0))
        return shape / np.linalg.norm(shape, axis=0)

    # With a free amplitude the normalized template tends to a single
    # endpoint as the mass goes to positive or negative infinity.
    limits = whiten[:, [0, -1]]
    limits /= np.linalg.norm(limits, axis=0)
    grid = directions(MASS_GRID)
    starts = np.argmax((targets @ grid)**2, axis=1)
    fits = np.empty((len(h), 2))
    chisq = np.empty(len(h))
    for i, (y, start) in enumerate(zip(targets, starts)):
        def objective(mass):
            unit = directions(np.array([mass]))[:, 0]
            residual = y - (y @ unit)*unit
            return residual @ residual

        lower, upper = MASS_GRID[max(0, start-1)], MASS_GRID[min(len(MASS_GRID)-1, start+1)]
        result = minimize_scalar(objective, bounds=(lower, upper), method='bounded',
                                 options={'xatol': 1e-9})
        assert result.success
        residual = y[:, None] - limits * (y @ limits)
        limiting_chi = (residual**2).sum(axis=0)
        bound = np.argmin(limiting_chi)
        if limiting_chi[bound] <= result.fun + 1e-10 * (y @ y):
            fits[i] = np.nan, (-np.inf, np.inf)[bound]
            chisq[i] = limiting_chi[bound]
        else:
            mass = result.x
            pivot = max(mass * ell)
            template = whiten @ np.exp(mass * ell-pivot)
            amplitude = (y @ template)/(template @ template) * np.exp(-pivot)
            fits[i] = amplitude, mass
            chisq[i] = result.fun

    n, m = fits[0]
    if np.isfinite(m):
        central = whiten @ (n * np.exp(m*ell))
        np.testing.assert_allclose(chisq[0], np.linalg.norm(targets[0]-central)**2, rtol=1e-8, atol=1e-16)
        np.testing.assert_allclose(central @ (targets[0]-central), 0., atol=1e-8)
    display_masses = np.unique(np.r_[np.linspace(-2., 2., 801), np.linspace(2., 120., 237)])
    basis = directions(display_masses)
    y = targets[0]
    curve = ((y[:, None] - basis*(y @ basis))**2).sum(axis=0)
    return fits, chisq[0], len(x)-2, np.stack((display_masses, curve))


def refit(data, flow_rows, previous_rows):
    z = data['z_fm']
    slices = [(z >= lo-1e-12) & (z <= hi+1e-12) for lo, hi in WINDOWS]
    fits, rows, profiles = [], [], []
    for (lo, hi), use, old in zip(WINDOWS, slices, previous_rows):
        x = z[use]
        h = np.vstack((data['parameters'][use, 0], data['boot'][:, use]))
        cov = data['covariance'][np.ix_(use, use)]
        fit, ch, dof, profile = profile_fit(x, h, cov)
        lo_m, hi_m = np.quantile(fit[1:, 1], [.16, .84], method='inverted_cdf')
        finite_n = fit[1:, 0][np.isfinite(fit[1:, 0])]
        lo_n, hi_n = np.quantile(finite_n, [.16, .84]) if np.isfinite(fit[0, 0]) else (np.nan, np.nan)
        n, m = fit[0]
        selected_rows = [row for row, selected in zip(flow_rows, use[1:]) if selected]
        finite = np.isfinite(m)
        profiles.append(profile)
        fits.append(fit)
        rows.append(dict(
            z_min_fm=lo, z_max_fm=hi, n_points=len(x),
            N_per_fm=n, N_finite_boot_p16_per_fm=lo_n, N_finite_boot_p84_per_fm=hi_n,
            m0_GeV=m, m0_boot_p16_GeV=lo_m, m0_boot_p84_GeV=hi_m,
            chi2=ch, dof=dof, chi2_dof=ch/dof, Q=chi2.sf(ch, dof) if finite else np.nan,
            status='finite_minimum' if finite else 'asymptotic_minimum',
            zero_flow_Q_below_0p01=sum(float(row['Q']) < QMIN for row in selected_rows),
            continuum_Q_below_0p01=sum(int(row['continuum_Q_below_0p01']) for row in selected_rows),
            weak_ensemble_flow_z_points=sum(int(row['weak_ensemble_flow_points']) for row in selected_rows),
            negative_infinite_boot_count=int(np.isneginf(fit[1:, 1]).sum()),
            positive_infinite_boot_count=int(np.isposinf(fit[1:, 1]).sum()),
            old_notebook_m0_GeV=float(old['m0_GeV'])))
    return np.stack(fits), np.stack(profiles), rows


def plot(data, rows, profiles):
    z = data['z_fm']
    y, sd = data['parameters'][:, 0], data['errors'][:, 0]
    good = data['Q'] >= QMIN
    short = (z > 0) & (z <= .30+1e-12)
    plt.rcParams.update({'axes.grid': True, 'grid.alpha': .18, 'axes.axisbelow': True,
                         'legend.frameon': False, 'pdf.fonttype': 42})
    with PdfPages(OUT / 'absolute_m0_fits.pdf') as pdf:
        fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.2), sharey=True, layout='constrained')
        for ax, row in zip(axes.flat, rows):
            lo, hi = row['z_min_fm'], row['z_max_fm']
            inside = (z >= lo-1e-12) & (z <= hi+1e-12)
            ax.axvspan(lo, hi, color='#eaf0f4', zorder=0)
            for mask, color, fill in [(good, '#22688f', '#22688f'), (~good, '#a83342', 'white')]:
                for selected, alpha in [(inside, 1.), (~inside, .35)]:
                    use = short & selected & mask
                    ax.errorbar(z[use], y[use], sd[use], fmt='o', color=color, mfc=fill,
                                ms=4.4, capsize=2, alpha=alpha)
            x = np.linspace(lo, hi, 150)
            m = row['m0_GeV']
            ch = row['chi2_dof']
            if np.isfinite(m):
                ax.plot(x, row['N_per_fm']*coefficient(x)*np.exp(m*x/HBARC), color='#26795e', lw=1.55)
                label = fr'$m_0={m:+.3f}$ GeV, $\chi^2/\mathrm{{dof}}={ch:.2f}$'
            else:
                label = r'Minimum as $m_0\to+\infty$' + '\n' + fr'$\chi^2_{{\rm lim}}={row["chi2"]:.2f}$'
            ax.text(.04, .05, label, transform=ax.transAxes, fontsize=8.8,
                    bbox=dict(fc='white', ec='#dddddd'))
            ax.set(title=f'{lo:.2f}–{hi:.2f} fm', xlabel=r'$|z|\;[\mathrm{fm}]$',
                   xlim=(.038, .316))
            if ax.get_subplotspec().is_first_col():
                ax.set_ylabel(r'$H_0(z)\;[\mathrm{fm}^{-1}]$')
        axes.flat[-1].set_visible(False)
        fig.suptitle(r'Absolute $T_U$ at $P_z=0$ with the PDF one-loop $T_U-S_U$ reference', fontsize=14)
        fig.supxlabel(r'Red open points have zero-flow $Q<0.01$. Shading marks the fit window.', fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)

        fig, (ax, tail) = plt.subplots(1, 2, figsize=(11.6, 4.8), layout='constrained',
                                       gridspec_kw=dict(width_ratios=[1.45, 1.]))
        for row, (masses, profile) in zip(rows, profiles):
            lo, hi = row['z_min_fm'], row['z_max_fm']
            line, = ax.plot(masses, profile-row['chi2'], lw=1.4, label=f'{lo:.2f}–{hi:.2f} fm')
            if np.isfinite(row['m0_GeV']):
                ax.plot(row['m0_GeV'], 0, 'o', color=line.get_color(), ms=4)
            else:
                tail.plot(masses, profile-row['chi2'], color=line.get_color())
                tail.set(xlim=(0, 42), xlabel=r'$m_0$ [GeV]', ylabel=r'$\chi^2(m_0)-\chi^2_{\rm lim}$',
                         title=f'{lo:.2f}–{hi:.2f} fm at larger masses')
        ax.axhline(1., color='#777777', ls='--', lw=.8)
        ax.set(xlabel=r'$m_0$ [GeV]', ylabel=r'$\chi^2(m_0)-\chi^2_{\rm min}$',
               xlim=(-.4, 1.3), ylim=(-.15, 8.2), title='Short-distance fit profiles')
        ax.legend(title=r'$|z|$ window', ncols=2)
        pdf.savefig(fig)
        plt.close(fig)


def main():
    inputs = ['zero_flow.npz', 'zero_flow_fits.csv', 'm0_fits.csv']
    manifest = json.loads((SOURCE / 'complete.json').read_text())
    checksums = {str(SOURCE / name): sha(SOURCE / name) for name in inputs}
    assert all(checksums[str(SOURCE / name)] == manifest[name] for name in inputs)
    with np.load(SOURCE / 'zero_flow.npz', allow_pickle=False) as archive:
        data = dict(archive)
    with (SOURCE / 'zero_flow_fits.csv').open() as stream:
        flow_rows = list(csv.DictReader(stream))
    np.testing.assert_allclose([float(row['z_fm']) for row in flow_rows], data['z_fm'][1:])
    with (SOURCE / 'm0_fits.csv').open() as stream:
        previous = [row for row in csv.DictReader(stream) if row['branch'] == 'no_local_norm']
    np.testing.assert_array_equal(
        [(float(row['z_min_fm']), float(row['z_max_fm'])) for row in previous], WINDOWS)
    np.testing.assert_allclose(coefficient(.15), 1.4482477114698424, atol=1e-12, rtol=0.)

    fits, profiles, rows = refit(data, flow_rows, previous)
    write_table(OUT / 'm0_fits.csv', rows)
    np.savez_compressed(OUT / 'm0_fits.npz', fits=fits, windows_fm=WINDOWS,
                        profiles=profiles, parameters=['N_per_fm', 'm0_GeV'])
    plot(data, rows, profiles)
    checksums[str(PDF_REFERENCE)] = sha(PDF_REFERENCE)
    checksums[str(SOURCE / 'analyze_unnormalized.py')] = sha(SOURCE / 'analyze_unnormalized.py')
    settings = dict(inputs_sha256=checksums, mu_GeV=MU, alpha_s=ALPHA, C_A=3,
                    reference='PDF one-loop gluon coefficient for unpolar_c (T-S)',
                    data='absolute TU, Pz=0, NNLO GF endpoint, linear zero-flow rf>0.25 fm',
                    fit='correlated matrix-space fit with free overall amplitude',
                    numerical_scan_GeV=[float(MASS_GRID[0]), float(MASS_GRID[-1])],
                    analytic_positive_and_negative_infinite_mass_limits=True,
                    bootstrap_replicas=data['boot'].shape[0])
    (OUT / 'provenance.json').write_text(json.dumps(settings, indent=2) + '\n')


if __name__ == '__main__':
    main()
