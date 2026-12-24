"""Compare absolute matrix elements from the three paired estimators."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
COLORS = ('#166b67', '#4664a1', '#ad563a')
MARKERS = ('o', 's', 'D')
LABELS = ('Direct sumratio difference', 'Adjacent at each flow radius', 'Same-z ratio to largest flow radius')


def read_records():
    manifest = json.loads((ROOT / 'fit_manifest.json').read_text())
    records = []
    for flow in manifest['flows']:
        path = ROOT / f'{flow}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['outputs_sha256'][path.name]
        with np.load(path, allow_pickle=False) as saved:
            records.append(dict(saved))
    return manifest, records


def plot_matrix(ax, data, c, reference):
    x = data['z_fm']
    weak = np.array([~data['fit_quality'][0, c], data['adjacent_weak'][c] | ~data['adjacent_fit_quality'][c],
                     data['crossflow_weak'][c] | ~data['crossflow_fit_quality'][c]])
    physical = ~data['exact_zero'][c]
    for method in range(2 if reference else 3):
        for flag in (False, True):
            draw = physical & (weak[method] == flag)
            ax.errorbar(x[draw] + (method-1)*.008, data['values'][method, 0, c, draw],
                        yerr=data['sd'][method, c, draw], fmt=MARKERS[method], ls='none',
                        color=COLORS[method], mfc='white' if flag else COLORS[method],
                        ms=4.3, lw=.8, capsize=2)
    if c:
        ax.plot(0, 0, '+', color='.3', ms=5)
    ax.axhline(0, color='.6', lw=.7)
    ax.set(xlim=(-.045, 1.20), ylabel=fr'Bare $T_{("U", "H")[c]}$')


def compare(records, manifest, directory):
    rf_ref = manifest['rf_ref_fm']
    legends = [Line2D([], [], color=c, marker=m, ls='none', label=label)
               for c, m, label in zip(COLORS, MARKERS, LABELS)]
    legends.append(Line2D([], [], color='.35', marker='s', mfc='white', ls='none',
                          label='Weak denominator or failed fit'))
    with PdfPages(directory / 'C24P29_Pz0_three_methods_bare.pdf') as pdf:
        for start in range(0, len(records), 3):
            fig, axes = plt.subplots(2, 3, figsize=(14.3, 7.6), sharex=True, sharey='row')
            fig.subplots_adjust(left=.065, right=.985, bottom=.14, top=.85, wspace=.18, hspace=.23)
            for j, data in enumerate(records[start:start+3]):
                reference = float(data['rf_fm']) == rf_ref
                for c in range(2):
                    ax = axes[c,j]
                    plot_matrix(ax, data, c, reference)
                    if c:
                        ax.set_xlabel(r'$|z|$ [fm]')
                    if j:
                        ax.set_ylabel('')
                    if not c:
                        title = fr'$r_f={float(data["rf_fm"]):.5f}$ fm'
                        if reference:
                            title += '  ·  cross-flow = adjacent'
                        ax.set_title(title)
            fig.suptitle(r'C24P29  $P_z=0$  ·  Bare matrix elements' + '\n'
                         + fr'Sumratio difference cut 3, $T_U$ 1.1–1.5 fm, $T_H$ 0.7–1.5 fm'
                         + fr'  ·  $r_{{f,\rm ref}}={rf_ref:.5f}$ fm')
            fig.legend(handles=legends, ncols=4, loc='lower center', bbox_to_anchor=(.5,.024), frameon=False)
            pdf.savefig(fig)
            plt.close(fig)


def signal_examples(records, manifest, directory):
    data = records[4]
    x = data['tseps'][:-1] * manifest['a_fm']
    delta = data['difference']
    sigma = delta[1:].std(axis=0, ddof=1)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.5), sharex=True, layout='constrained')
    for c, row in enumerate(axes):
        for ax, j in zip(row, (int((0, 2)[c]), 3, 8)):
            used = data['fit_mask'][c]
            value = data['values'][0,0,c,j]
            error = data['sd'][0,c,j]
            chi2, q, _ = data['statistics'][c,j]
            ax.axhspan(value - error, value + error, color=COLORS[0], alpha=.16)
            ax.axhline(value, color=COLORS[0], lw=1.1)
            for show in (False, True):
                use = used == show
                ax.errorbar(x[use], delta[0,c,j,use], sigma[c,j,use], fmt='o',
                            mfc=COLORS[0] if show else 'white', color=COLORS[0],
                            ms=4.5, lw=.9, capsize=2)
            ax.set(title=fr'$T_{("U", "H")[c]},\ z/a={j}$   $\chi^2/\mathrm{{dof}}={chi2:.2f}$, $Q={q:.2g}$')
    for ax in axes[-1]:
        ax.set_xlabel(r'Lower endpoint $T_{\rm sep}$ [fm]')
    for ax in axes[:,0]:
        ax.set_ylabel(r'$D_3(T_{\rm sep})$')
    fig.suptitle(fr'C24P29 $P_z=0$ · Direct sumratio difference · $r_f={float(data["rf_fm"]):.5f}$ fm')
    fig.legend(handles=[Line2D([], [], color=COLORS[0], marker='o', ls='none', label='In fixed fit window'),
                        Line2D([], [], color=COLORS[0], marker='o', mfc='white', ls='none', label='Earlier difference'),
                        Line2D([], [], color=COLORS[0], label='Constant fit ± bootstrap SD')],
               loc='outside lower center', ncols=3, frameon=False)
    fig.savefig(directory / 'C24P29_Pz0_direct_sumdiff_signals.pdf')
    plt.close(fig)


def main():
    manifest, records = read_records()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
                         'axes.grid': True, 'grid.alpha': .19, 'axes.axisbelow': True})
    directory = ROOT / 'plots'
    directory.mkdir(exist_ok=True)
    compare(records, manifest, directory)
    signal_examples(records, manifest, directory)


if __name__ == '__main__':
    main()
