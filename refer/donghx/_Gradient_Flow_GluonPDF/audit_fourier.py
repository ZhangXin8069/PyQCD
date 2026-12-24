"""Trace extrema to the Fourier and matching stages and vary the tail junction."""

import importlib.util
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.signal import find_peaks
from scipy.special import sici

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('three_schemes', OUT / 'run.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
pipeline, previous = analysis.pipeline, analysis.previous
JOIN = analysis.TAIL[1]
VARIANTS = ('Hard join 8', 'Hard join 7', 'Hard join 8.5', 'Smooth 7–8.5')
STAGES = ('quasi', 'hybrid_proxy', 'lightcone_NLO_gg')


def junction_corrections(lam, pz, x, y, kernel):
    """Fourier operators for the differences from the baseline on 7 ≤ λ ≤ 8.5."""
    breaks = np.unique(np.r_[7., JOIN, 8.5, lam[(lam > 7.) & (lam < 8.5)]])
    roots, weights = leggauss(32)
    half = np.diff(breaks)[:, None] / 2
    middle = (breaks[:-1] + breaks[1:])[:, None] / 2
    nodes = (middle + half * roots).ravel()
    weights = (half * weights).ravel()
    data_basis = pipeline.bases(lam, nodes, np.inf)
    tail_basis = pipeline.bases(lam, nodes, 0.)
    step = (nodes >= JOIN).astype(float)
    u = (nodes - 7.) / 1.5
    new_weights = (np.ones_like(nodes), np.zeros_like(nodes), u*u*(3-2*u))
    transform = previous.cosine_integral
    bridge_coef = previous.c0(np.minimum(nodes * analysis.fixed.HBARC/pz, previous.ZS))
    for new_weight in new_weights:
        basis = (new_weight - step)[:, None] * (tail_basis - data_basis)
        quasi = transform(nodes, weights, x, basis)
        bridge = quasi - previous.G * transform(nodes, weights, x, bridge_coef[:, None]*basis)
        matched = bridge - previous.G * (kernel @ transform(nodes, weights, y, basis))
        matched[~previous.MASK] = np.nan
        yield np.stack((quasi, bridge, matched))


def independent_quasi(lam, x, samples):
    """Integrate segments and the short logarithm analytically, and the tail to infinity."""
    edges = np.r_[0., lam[lam < JOIN], JOIN]
    first, last = edges[:-1], edges[1:]
    knot_values = np.interp(edges, lam, samples[:len(lam)])
    slopes = np.diff(knot_values) / np.diff(edges)
    local = ((knot_values[1:] * np.sin(x*last) - knot_values[:-1] * np.sin(x*first))/x
             + slopes * (np.cos(x*last)-np.cos(x*first))/x**2).sum()
    short = -previous.G * (5/3) * samples[0] * sici(x*lam[0])[0]/x
    return (local + short) / np.pi


def check_fourier(lam, x, coefficients, spectrum):
    use = np.flatnonzero((x > .049) & (x < .901))[::5]
    tail_integrals = np.array([
        [quad(lambda z: previous.shape(z, power, length), JOIN, np.inf,
              weight='cos', wvar=x[i], epsabs=1e-10)[0]/np.pi
         for power, length in previous.SHAPES] for i in use])
    direct = np.array([independent_quasi(lam, x[i], coefficients) for i in use])
    direct += tail_integrals @ coefficients[len(lam):]
    return np.max(np.abs(2*(direct - spectrum[use])))


def record_extrema(rows, x, replicas, tags):
    use = (x > .029) & (x < .971)
    x = x[use]
    curve = replicas[0, use]
    for kind, sign in (('minimum', -1), ('maximum', 1)):
        indices, props = find_peaks(sign*curve, prominence=.05)
        for k, i in enumerate(indices):
            if .06 <= x[i] <= .90:
                rows.append(dict(**tags, kind=kind, x=x[i], value=curve[i],
                                 point_sd=replicas[1:, use][:, i].std(ddof=1),
                                 prominence=props['prominences'][k]))


def plot_variant_comparison(pdf, window, pz, x, spectra):
    plt = analysis.plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True, sharey='row',
                             layout='constrained')
    fig.suptitle(fr'Junction sensitivity   $P_z={pz:g}$ GeV   $m_0$ window '
                 f'{window[0]:.2f}–{window[1]:.2f} fm')
    show = (x >= .02-1e-12) & (x <= .98+1e-12)
    for row, stage in enumerate((0, 2)):
        for channel, ax in enumerate(axes[row]):
            for variant, (label, color, line) in enumerate(zip(
                    VARIANTS, ('.2', '#a65a18', '#6b58a8', '#147b70'), ('-', '--', ':', '-.'))):
                ax.plot(x[show], spectra[variant, channel, stage, 0, show],
                        label=label, color=color, linestyle=line, lw=1.3)
            samples = spectra[0, channel, stage][:, show]
            sd = samples[1:].std(axis=0, ddof=1)
            ax.fill_between(x[show], samples[0]-sd, samples[0]+sd, color='.3', alpha=.12)
            ax.axhline(0, lw=.7, color='.5')
            ax.set(xlim=(.02, .98), ylim=(-3., 8.) if row == 0 else (-.5, 3.))
            ax.grid(alpha=.18)
            if row == 0:
                ax.set_title(analysis.LABELS[channel])
            else:
                ax.set_xlabel('$x$')
        axes[row, 0].set_ylabel('Quasi' if row == 0 else 'Lightcone (NLO gg)')
    axes[0, 0].legend(fontsize=7, frameon=False)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    with np.load(OUT / 'results.npz') as data:
        x, lam, p = data['x'], data['lambda_points'], data['Pz_GeV']
        windows = data['windows_fm']
        coefficients, baseline = data['tail_parameters'], data['spectra']
    y = np.linspace(-12, 12, 2401)
    refined_y = np.linspace(-16, 16, 6401)
    interior = (x >= .08-1e-12) & (x <= .90+1e-12)
    extrema, checks = [], []
    with analysis.PdfPages(OUT / '06_junction_sensitivity.pdf') as pdf:
        for ip, pz in enumerate(p):
            kernel, mask = previous.build_kernel(y, x, pz, previous.MU, previous.ZS, 200, 48, .02)
            np.testing.assert_array_equal(mask, previous.MASK)
            corrections = tuple(junction_corrections(lam[ip], pz, x, y, kernel))
            refined_kernel, mask = previous.build_kernel(
                refined_y, x, pz, previous.MU, previous.ZS, 400, 80, .02)
            np.testing.assert_array_equal(mask, previous.MASK)
            refined_ops = pipeline.fourier_ops(lam[ip], pz, JOIN, refined_kernel, refined_y)
            for iw, window in enumerate(windows):
                coeff = coefficients[:, iw, ip]
                nominal = 2 * baseline[:, iw, ip]
                spectra = np.stack([nominal] + [nominal + 2*np.einsum(
                    'cbd,kxd->ckbx', coeff, op, optimize=True) for op in corrections])
                plot_variant_comparison(pdf, window, pz, x, spectra)
                jump = coeff @ (pipeline.bases(lam[ip], np.array([JOIN]), JOIN)
                                - pipeline.bases(lam[ip], np.array([JOIN]), np.inf)).T
                refined = 2 * (coeff[:, 0] @ refined_ops[2].T)
                for ic, channel in enumerate(analysis.LABELS):
                    err = check_fourier(lam[ip], x, coeff[ic, 0], baseline[ic, iw, ip, 0, 0])
                    tags = dict(scheme=channel, zmin_fm=window[0], zmax_fm=window[1], Pz_GeV=pz)
                    assert err < 1e-6, (tags, err)
                    for iv, variant in enumerate(VARIANTS):
                        for istage, stage in enumerate(STAGES):
                            record_extrema(extrema, x, spectra[iv, ic, istage],
                                           dict(**tags, variant=variant, stage=stage))
                        change = spectra[iv, ic, :, 0] - nominal[ic, :, 0]
                        checks.append(dict(**tags, variant=variant, splice_jump_at_8=jump[ic, 0, 0],
                                           jump_sd=jump[ic, 1:, 0].std(ddof=1),
                                           quasi_max_change=np.max(np.abs(change[0, interior])),
                                           lightcone_max_change=np.max(np.abs(change[2, interior])),
                                           refined_matching_max_change=np.max(np.abs(
                                               refined[ic, interior] - nominal[ic, 2, 0, interior])),
                                           independent_fourier_max_error=err))
                    record_extrema(extrema, x, np.vstack((refined[ic], nominal[ic, 2, 1:])),
                                   dict(**tags, variant='Refined convolution (baseline stat. SD)',
                                        stage=STAGES[2]))
            print(f'Checked Fourier and tail junction for Pz = {pz:g} GeV', flush=True)
    analysis.write_table(OUT / '06_extrema.csv', extrema)
    analysis.write_table(OUT / '06_fourier_checks.csv', checks)


if __name__ == '__main__':
    main()
