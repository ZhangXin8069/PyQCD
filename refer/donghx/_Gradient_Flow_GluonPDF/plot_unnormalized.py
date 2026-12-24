"""Plot the absolute analysis and the matched comparison to the local ratio."""

import csv
from importlib.util import module_from_spec, spec_from_file_location
import json

import numpy as np

from analyze_unnormalized import HBARC, OUT, PRIOR, QMIN, WINDOWS, Z, sha, zms

spec = spec_from_file_location('prior_tu_plots', PRIOR / 'plot.py')
prior_plots = module_from_spec(spec)
spec.loader.exec_module(prior_plots)
BLUE, GRAY, GREEN, PURPLE, RED = (prior_plots.BLUE, prior_plots.GRAY, prior_plots.GREEN,
                                  prior_plots.PURPLE, prior_plots.RED)
plt, PdfPages, X_Z = prior_plots.plt, prior_plots.PdfPages, prior_plots.X_Z
dots, finish, zero_page = prior_plots.dots, prior_plots.finish, prior_plots.zero_page
flow_series, flow_legend = prior_plots.flow_series, prior_plots.flow_legend


def draw_zero_comparison(pdf, zero, prior):
    fig, axes = plt.subplots(2, 2, figsize=(11.1, 7.7), layout='constrained')
    for row, (label, data, unit) in enumerate([
        ('Without local normalization', zero, r'$H_0\;[\mathrm{fm}^{-1}]$'),
        ('With local normalization', prior, r'$H_0$'),
    ]):
        bad = data['Q'] < QMIN
        for col, mask in enumerate([Z > 0., (Z > 0.) & (Z <= .30+1e-12)]):
            ax = axes[row, col]
            for part, color, filled in [(mask & ~bad, BLUE, True), (mask & bad, RED, False)]:
                dots(ax, Z[part], data['parameters'][part, 0], data['errors'][part, 0], color,
                     filled=filled)
            ax.set(xlabel=X_Z, ylabel=unit,
                   title=label + (' | All separations' if col == 0 else ' | Short distances'))
            if col == 0:
                ax.axhline(0, color=GRAY, lw=.65)
    finish(pdf, fig, r'Zero-flow $T_U$ matrix elements at $P_z=0$',
           r'Red open markers indicate zero-flow $Q<0.01$. Each row uses its own matrix-element units.')


def draw_mass(pdf, zero, prior, mass_rows, fits):
    z = Z[1:7]
    for branch, (title, data, unit) in enumerate([
        ('Without local normalization', zero, r'$\mathrm{fm}^{-1}$'),
        ('With local normalization', prior, 'dimensionless'),
    ]):
        fig, axes = plt.subplots(2, 3, figsize=(11.7, 7.5), sharey=True, layout='constrained')
        ratio = data['parameters'][1:7, 0] / zms(z)
        sd = data['errors'][1:7, 0] / zms(z)
        bad = data['Q'][1:7] < QMIN
        for window, (ax, (lo, hi)) in enumerate(zip(axes.flat, WINDOWS)):
            use = (z >= lo-1e-12) & (z <= hi+1e-12)
            ax.axvspan(lo, hi, color='#eaf0f4', alpha=.55, zorder=0)
            for mask, alpha in [(use, 1.), (~use, .35)]:
                for flag, color, filled in [(~bad, BLUE, True), (bad, RED, False)]:
                    this = mask & flag
                    dots(ax, z[this], ratio[this], sd[this], color, filled=filled, alpha=alpha)
            x = np.linspace(lo, hi, 120)
            amplitude, m0 = fits[window, branch, 0]
            ax.plot(x, amplitude*np.exp(m0*x/HBARC), color=GREEN, lw=1.45)
            row = mass_rows[window*2 + branch]
            low, high = (float(row[key]) for key in ('m0_boot_p16_GeV', 'm0_boot_p84_GeV'))
            fit_label = fr'$m_0={m0:+.3f}$ GeV'
            edge = int(row['search_limit_boot_count'])
            if edge > .16*(fits.shape[2]-1):
                fit_label += f'\n{edge} replicas at search limit'
            else:
                fit_label += f'\n68% bootstrap [{low:+.3f}, {high:+.3f}] GeV'
            chi = float(row['chi2_dof'])
            fit_label += '\n' + fr'$\chi^2/\mathrm{{dof}}={chi:.2f}$'
            ax.text(.04, .045, fit_label, transform=ax.transAxes, fontsize=8,
                    bbox=dict(boxstyle='round,pad=.26', fc='white', ec='#dddddd', alpha=.95))
            ax.set(title=f'{lo:.2f}–{hi:.2f} fm', xlabel=X_Z, xlim=(.035, .318))
            if window % 3 == 0:
                ax.set_ylabel(r'$H_0/Z_{\overline{\rm MS}}$' + f'  [{unit}]')
        axes.flat[-1].set_visible(False)
        finish(pdf, fig, fr'{title}  |  $H_0=N Z_{{\overline{{\rm MS}}}} e^{{m_0|z|/(\hbar c)}}$',
               r'Green curves are correlated matrix-space fits. Red open markers indicate zero-flow $Q<0.01$.')


def draw_stages(pdf, native, cont, zero):
    rf = zero['rf_fm']
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6), layout='constrained')
    for ax, ensemble in zip(axes.flat, cont['ensembles']):
        y = native[f'{ensemble}_line_subtracted_per_fm']
        flow_series(ax, native[f'{ensemble}_z_fm'], y[0], y[1:].std(axis=0, ddof=1), rf)
        ax.set(title=ensemble, ylabel=r'$M_{\rm sub}/a\;[\mathrm{fm}^{-1}]$')
    flow_legend(fig, axes[0, 0])
    finish(pdf, fig, r'01  Adjoint line subtraction on native $z$')

    for number, title, center, sd in [
        ('02', r'Continuum $a^2$ intercept', cont['parameters'][0], cont['errors'][0]),
        ('03', 'NNLO GF endpoint conversion', zero['matched'], zero['matched_sd']),
    ]:
        fig, ax = plt.subplots(figsize=(10.6, 5.9), layout='constrained')
        selected = zero['selected'] if number == '03' else None
        flow_series(ax, Z, center, sd, rf, selected=selected)
        ax.set_ylabel(r'$H\;[\mathrm{fm}^{-1}]$')
        flow_legend(fig, ax)
        finish(pdf, fig, f'{number}  {title}')

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.), layout='constrained')
    a2 = cont['spacings_fm']**2
    x = np.linspace(0, 1.03*max(a2), 100)
    f = np.flatnonzero(zero['selected'])[0]
    for j, ax in enumerate(axes.flat):
        for i, (ensemble, color) in enumerate(zip(cont['ensembles'], (BLUE, GREEN, PURPLE, RED))):
            dots(ax, a2[i], cont['aligned_center'][i, f, j], cont['aligned_sd'][i, f, j],
                 color, label=ensemble)
        intercept, slope = cont['parameters'][:, f, j]
        ax.plot(x, intercept+slope*x, color=GRAY, lw=1.1)
        dots(ax, 0, intercept, cont['errors'][0, f, j], GRAY, filled=False, marker='s')
        ax.set(xlabel=r'$a^2\;[\mathrm{fm}^2]$', ylabel=r'$H_{\rm sub}\;[\mathrm{fm}^{-1}]$',
               title=fr'$|z|={Z[j]:.2f}$ fm, $Q={cont["Q"][f, j]:.2g}$')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc='outside lower center')
    finish(pdf, fig, fr'02  Continuum fits at $r_f={rf[f]:.5f}$ fm')
    for start in range(1, len(Z), 8):
        zero_page(pdf, Z, cont, zero, range(start, min(start+8, len(Z))))


def main():
    plt.rcParams.update({'axes.grid': True, 'grid.alpha': .2, 'axes.axisbelow': True,
                         'legend.frameon': False, 'pdf.fonttype': 42})
    with (OUT / 'm0_fits.csv').open() as stream:
        mass_rows = list(csv.DictReader(stream))
    with np.load(OUT / 'zero_flow.npz') as zero, np.load(PRIOR / 'zero_flow.npz') as prior, \
            np.load(OUT / 'm0.npz') as mass:
        with PdfPages(OUT / 'zero_flow_m0_comparison.pdf') as pdf:
            draw_zero_comparison(pdf, zero, prior)
            draw_mass(pdf, zero, prior, mass_rows, mass['fits'])
    with np.load(OUT / 'line_subtracted.npz') as native, np.load(OUT / 'continuum.npz') as cont, \
            np.load(OUT / 'zero_flow.npz') as zero:
        with PdfPages(OUT / 'GF_stages.pdf') as pdf:
            draw_stages(pdf, native, cont, zero)
    files = [path for path in sorted(OUT.iterdir())
             if path.is_file() and path.suffix in ('.csv', '.npz', '.pdf', '.md', '.py')]
    files.append(OUT / 'provenance.json')
    (OUT / 'complete.json').write_text(json.dumps({p.name: sha(p) for p in files}, indent=2) + '\n')


if __name__ == '__main__':
    main()
