"""Plot fixed-window fits with panel limits set by the 0.840 fm difference."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
COLORS = ('#1e5e87', '#9b3f36')


def draw_fit(ax, data, channel, momentum):
    times = data['tseps'][:-1] * data['a_fm']
    signal = data['difference'][:, channel, momentum]
    values = signal[0]
    errors = signal[1:].std(axis=0, ddof=1)
    reference = int(data['axis_reference_index'])
    low = values[reference] - 5 * errors[reference]
    high = values[reference] + 5 * errors[reference]
    color = COLORS[channel]
    value = data['parameters'][channel, momentum, 0]
    error = data['parameters_sd'][channel, momentum, 0]
    passed = data['quality_accepted'][channel, momentum]
    ax.axhspan(value - error, value + error, color=color, alpha=.16)
    ax.axhline(value, color=color, lw=1, ls='-' if passed else '--')
    ax.errorbar(times, values, yerr=errors, fmt='o', ms=4, capsize=2.4,
                lw=.9, color=color, zorder=3)
    span = high - low
    for t, y in zip(times, values):
        if y < low or y > high:
            marker, position = ('v', low + .025 * span) if y < low else ('^', high - .025 * span)
            ax.plot(t, position, marker=marker, ms=5, mfc='white', mec=color, zorder=4)
    outside = '\nFit center outside axis' if not low <= value <= high else ''
    ax.text(.05, .95,
            fr'$M={value:.4g}\pm{error:.3g}$' + '\n'
            + fr'$\chi^2/\mathrm{{dof}}={data["chi2_dof"][channel, momentum]:.3g}$'
            + f', $Q={data["Q"][channel, momentum]:.3g}$' + outside,
            fontsize=8.5, transform=ax.transAxes, va='top',
            bbox=dict(facecolor='white', edgecolor='none', alpha=.82), zorder=5)
    ax.set(xlabel=r'Lower endpoint $T_{\rm sep}$ [fm]', ylabel=r'$D_3(T_{\rm sep})$',
           title=fr'$T_{("U", "H")[channel]},\ n_z={data["momenta"][momentum]},\ '
                 fr'z={data["root_fm"][channel]:.3f}$ fm',
           xlim=(.70, 1.20), xticks=times, ylim=(low, high))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    np.testing.assert_array_equal(ax.get_ylim(), [low, high])


def main():
    manifest = json.loads((ROOT / 'fit_manifest.json').read_bytes())
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'pdf.fonttype': 42,
                         'axes.grid': True, 'grid.alpha': .17, 'axes.axisbelow': True})
    directory = ROOT / 'plots'
    directory.mkdir(exist_ok=True)
    filename = directory / 'C24P29_start_sumratio_difference_T0p7_1p2.pdf'
    paths = sorted(key for key in manifest['outputs_sha256'] if key.endswith('_starts.npz'))
    assert len(paths) == 9
    with PdfPages(filename) as pdf:
        for path in paths:
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == manifest['outputs_sha256'][path]
            with np.load(ROOT / path, allow_pickle=False) as archive:
                data = dict(archive)
            fig, axes = plt.subplots(2, len(data['momenta']), figsize=(17, 7.6), layout='constrained')
            for channel, momentum in np.ndindex(axes.shape):
                draw_fit(axes[channel, momentum], data, channel, momentum)
            fig.suptitle(fr'C24P29 · $r_f={float(data["rf_fm"]):.5f}$ fm · Sumratio difference at the fit start'
                         '\n' + r'$0.7<T_{\rm sep}<1.2$ fm · cut 3 · 4 differences · '
                         r'$D_3(0.840\,\mathrm{fm})\pm 5\sigma_D$ in each panel')
            fig.supxlabel('Dashed fit lines indicate failed fit checks. Open triangles mark data centers outside the y limits.',
                          fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)
    print(filename, flush=True)


if __name__ == '__main__':
    main()
