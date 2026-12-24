"""Plot aligned inputs, continuum fits and the paired momentum comparison."""

from itertools import product

from run import IN_CONTINUUM, QMIN, ROOT, TARGET
from plot import PdfPages, finish, panels, points, plt
from matplotlib.lines import Line2D
import numpy as np

PLOTS = ROOT / 'plots'
ENSEMBLE_COLORS = ('#2775aa', '#bc692e', '#267a68')


def key(label, color='.25', marker='o', filled=True, line='none'):
    return Line2D([], [], label=label, color=color, marker=marker,
                  markerfacecolor=color if filled else 'none', linestyle=line)


def marked(ax, x, y, sd, color, weak, fallback, failed):
    for mask, marker, filled in (
        (~(weak | fallback | failed), 'o', True),
        (weak & ~(fallback | failed), 's', False),
        (fallback & ~failed, '^', False),
        (failed, 'x', False),
    ):
        if mask.any():
            points(ax, x[mask], y[mask], sd[mask], color, marker, filled)


def aligned_inputs(d):
    rf, lam = d['rf_fm'], d['ioffe_time']
    y, sd = d['aligned_center'], d['aligned_sd']
    weak, fallback = d['upstream_weak'], d['upstream_fallback']
    legend = [key(label, c) for label, c in zip(IN_CONTINUUM, ENSEMBLE_COLORS)]
    legend += [key('Weak denominator', marker='s', filled=False),
               key('Factor fallback', marker='^', filled=False)]
    with PdfPages(PLOTS / '01_aligned_ensembles.pdf') as pdf:
        for p, momentum in enumerate(TARGET):
            fig, axes = panels(3, 3, (12.5, 9))
            for f, ax in enumerate(axes.flat):
                for ens, color in enumerate(ENSEMBLE_COLORS):
                    idx = (ens, f, p)
                    marked(ax, lam[p] + .018 * (ens - 1), y[idx], sd[idx], color,
                           weak[idx], fallback[idx], np.zeros_like(weak[idx]))
                ax.plot(0, 1, '+', color='.25', ms=5)
                ax.set_title(fr'$r_f={rf[f]:.5f}$ fm', fontsize=10)
            axes[-1, 1].set_xlabel(r'Ioffe time $\lambda$')
            fig.supylabel(r'$H_U$ after adjoint line subtraction')
            finish(pdf, fig, fr'Common grid at $P_z={momentum:g}$ GeV', legend)


def continuum_fits(d, path, momenta=range(len(TARGET))):
    rf, z, lam, a = (d[k] for k in ('rf_fm', 'z_fm', 'ioffe_time', 'spacings_fm'))
    center, sd = d['aligned_center'], d['aligned_sd']
    b, error, Q = (d[k] for k in ('line_parameters', 'line_sd', 'line_Q'))
    weak, fallback = d['upstream_weak'], d['upstream_fallback']
    x = np.linspace(0, 1.04 * np.max(a**2), 30)
    legends = [key(label, c) for label, c in zip(IN_CONTINUUM, ENSEMBLE_COLORS)]
    with PdfPages(path) as pdf:
        for p, f in product(momenta, range(len(rf))):
            fig, axes = panels(4, 6, (15.8, 9.4))
            for j, ax in enumerate(axes.flat[:len(z)]):
                at = (f, p, j)
                for ens, color in enumerate(ENSEMBLE_COLORS):
                    idx = (ens, *at)
                    marker = '^' if fallback[idx] else 's' if weak[idx] else 'o'
                    points(ax, a[ens]**2 * 1000, center[idx], sd[idx], color, marker, marker == 'o')
                good = Q[at] >= QMIN
                color = '.25' if good else '#ad3439'
                ax.plot(x * 1000, b[0][at] + b[1][at] * x, color=color,
                        linestyle='-' if good else '--', lw=.9)
                points(ax, 0, b[0][at], error[0][at], color, 'D', False)
                ax.set_title(f'{z[j]:.2f} fm · λ={lam[p,j]:.2f} · Q={Q[at]:.2g}', fontsize=8)
                ax.tick_params(labelsize=7)
            axes.flat[-1].axis('off')
            axes[-1, 2].set_xlabel(r'$a^2$ [$10^{-3}$ fm$^2$]')
            fig.supylabel(r'$H_U$ after adjoint line subtraction')
            finish(pdf, fig, fr'$a^2$ fits · $r_f={rf[f]:.5f}$ fm · $P_z={TARGET[p]:g}$ GeV',
                   [*legends, key('Weak denominator', marker='s', filled=False),
                    key('Intercept', marker='D', filled=False),
                    key('Q < 0.01', '#ad3439', marker='', line='--')])


def continuum_matrices(d):
    rf, lam, Q = d['rf_fm'], d['ioffe_time'], d['line_Q']
    center, error = d['line_parameters'][0], d['line_sd'][0]
    weak = d['upstream_weak'].any(axis=0)
    fallback = d['upstream_fallback'].any(axis=0)
    colors = plt.colormaps['viridis'](np.linspace(.08, .86, len(rf)))
    radii = [key(f'{r:.5f} fm', c) for r, c in zip(rf, colors)]
    with PdfPages(PLOTS / '03_continuum_matrix_elements.pdf') as pdf:
        fig, axes = panels(1, 3, (14, 4.9))
        for p, ax in enumerate(axes.flat):
            for f, color in enumerate(colors):
                marked(ax, lam[p] + .012 * (f - 4), center[f, p], error[f, p], color,
                       weak[f, p], fallback[f, p], Q[f, p] < QMIN)
            ax.plot(0, d['H_local'], '+', color='.2')
            ax.set(title=fr'$P_z={TARGET[p]:g}$ GeV', xlabel=r'Ioffe time $\lambda$')
        axes.flat[0].set_ylabel(r'$H_U(a=0)$')
        finish(pdf, fig, 'Finite-flow continuum matrix elements · colors show $r_f$',
               [*radii, key('Weak denominator', marker='s', filled=False),
                key('Q < 0.01', marker='x'), key('Local normalization', marker='+')])

        fig, axes = panels(1, 3, (14, 4.8))
        x = lam[:, -len(d['legacy_z_fm']):]
        for p, ax in enumerate(axes.flat):
            for f, color in enumerate(colors):
                points(ax, x[p] + .012 * (f - 4), d['paired_delta'][f, p],
                       d['paired_sd'][f, p], color)
            ax.set(title=fr'$P_z={TARGET[p]:g}$ GeV', xlabel=r'Ioffe time $\lambda$')
        axes.flat[0].set_ylabel(r'$H_U^{\mathrm{common}\ P_z}-H_U^{\mathrm{same}\ n}$')
        finish(pdf, fig, 'Change from matching physical momenta · paired bootstrap differences', radii)


def main():
    PLOTS.mkdir(exist_ok=True)
    with np.load(ROOT / 'continuum.npz', allow_pickle=False) as source:
        unused = {'ensemble_flow_contributions'}
        data = {k: source[k] for k in source.files if k not in unused}
    aligned_inputs(data)
    continuum_fits(data, PLOTS / '02_continuum_fits.pdf')
    continuum_matrices(data)


if __name__ == '__main__':
    main()
