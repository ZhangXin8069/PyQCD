"""Plot zero-momentum start fits on the requested per-panel y scale."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
COLORS = ('#255b83', '#9d493f')


def draw_fit(ax, data, channel, bounds, error_multiple):
    times = data['tseps'][:-1] * data['a_fm']
    difference = data['difference'][:, channel, 0]
    values, errors = difference[0], difference[1:].std(axis=0, ddof=1)
    reference = int(data['axis_reference_index'])
    center, radius = values[reference], error_multiple * errors[reference]
    low, high = center - radius, center + radius
    color = COLORS[channel]
    value = data['parameters'][channel, 0, 0]
    error = data['parameters_sd'][channel, 0, 0]
    passed = data['quality_accepted'][channel, 0]

    ax.axvline(times[reference], color='.65', lw=.8, ls=':')
    ax.axhspan(value - error, value + error, color=color, alpha=.15)
    ax.axhline(value, color=color, lw=1.15, ls='-' if passed else '--')
    ax.errorbar(times, values, yerr=errors, fmt='o', ms=4.5, capsize=2.5, lw=.95,
                color=color, zorder=3)
    for mask, location, marker in ((values < low, low + .05 * radius, 'v'),
                                   (values > high, high - .05 * radius, '^')):
        ax.plot(times[mask], np.full(mask.sum(), location), marker=marker, ls='none',
                ms=5.5, mfc='white', mec=color, zorder=4)
    status = '' if low <= value <= high else '\nFit center outside y limits'
    ax.text(.03, .95, fr'$M={value:.4g}\pm{error:.3g}$' + '\n'
            + fr'$\chi^2/\mathrm{{dof}}={data["chi2_dof"][channel, 0]:.3g}$'
            + f', $Q={data["Q"][channel, 0]:.3g}$' + status,
            transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(facecolor='white', edgecolor='none', alpha=.9), zorder=5)
    ax.set(title=fr'$T_{("U", "H")[channel]},\ |z|={data["root_fm"][channel]:.3f}$ fm'
           fr'   •   $r_f={data["rf_fm"]:.5f}$ fm', ylabel=r'$D_3(T_{\rm sep})$',
           xlim=bounds, xticks=times, ylim=(low, high))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    np.testing.assert_array_equal(ax.get_ylim(), [low, high])


def main():
    manifest = json.loads((ROOT / 'fit_manifest.json').read_bytes())
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
                         'axes.grid': True, 'grid.alpha': .16, 'axes.axisbelow': True})
    directory = ROOT / 'plots'
    directory.mkdir(exist_ok=True)
    filename = directory / 'C24P29_Pz0_sumratio_difference_T0p7_1p5.pdf'
    records = []
    for name, expected in sorted(manifest['outputs_sha256'].items()):
        if name.endswith('_starts.npz'):
            path = ROOT / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
            with np.load(path, allow_pickle=False) as data:
                records.append(dict(data))
    assert len(records) == 9
    bounds = manifest['physical_T_open_fm']
    reference = manifest['axis_reference_fm']
    multiple = manifest['axis_error_multiple']
    with PdfPages(filename) as pdf:
        for start in range(0, len(records), 3):
            fig, axes = plt.subplots(3, 2, figsize=(12.8, 10.2), layout='constrained')
            for row, data in enumerate(records[start:start + 3]):
                for channel in (0, 1):
                    draw_fit(axes[row, channel], data, channel, bounds, multiple)
            fig.suptitle(r'C24P29 $\quad P_z=0$   •   Sumratio differences at the fit starts'
                         '\n' + fr'${bounds[0]:g}<T_{{\rm sep}}<{bounds[1]:g}$ fm, cut {manifest["start_cut"]}'
                         + fr'   •   Panel limits $D_3({reference:.3f}\,\mathrm{{fm}})\pm {multiple}\sigma_D$',
                         fontsize=14)
            fig.supxlabel(r'Lower endpoint $T_{\rm sep}$ [fm]' '\n'
                          'Dashed lines denote failed fits. Open triangles mark data centers outside the y limits.',
                          fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)
    print(filename, flush=True)


if __name__ == '__main__':
    main()
