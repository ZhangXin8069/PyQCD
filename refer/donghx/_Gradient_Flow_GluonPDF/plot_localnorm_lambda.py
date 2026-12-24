"""Plot the existing locally normalized bare products on their native lambda grids."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / '_plots' / 'localnorm_vs_lambda'
HBAR_C_GEV_FM = 0.1973269804
MOMENTUM_STYLE = dict(zip((3, 4, 5), (('#0072B2', 'o'), ('#D55E00', 's'), ('#009E73', '^'))))


def draw_page(data, ensemble):
    z_fm, pz_GeV, pz_n = (data[key] for key in ('z_fm', 'pz_GeV', 'pz_n'))
    lam = pz_GeV[:, None] * z_fm[None, :] / HBAR_C_GEV_FM
    values, error, quality = (data[f'localnorm_{key}'] for key in
                              ('M_selected', 'M_selected_sd', 'quality_accepted'))
    np.testing.assert_allclose(values[:, 0], 1 + 0j)
    np.testing.assert_allclose(error[:, :, 0], 0)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharex=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.19, top=.72, wspace=.29)
    fig.suptitle(f'{ensemble}  |  locally normalized bare $u-d$', y=.97, fontsize=13)
    fig.text(.5, .865, rf'$r_f={float(data["rf_fm"]):.5f}$ fm,  '
             rf'$z_*={float(data["anchor_fm"]):.4f}$ fm  |  {int(data["nconf"])} common configs', ha='center')

    for axis, component, uncertainty, ylabel, limits in zip(
            axes, (values.real, values.imag), error, ('Re', 'Im'), ((-.12, 1.1), (-.52, .32))):
        axis.axhline(0, color='0.64', lw=.75, zorder=0)
        for index, momentum in enumerate(pz_n):
            color, marker = MOMENTUM_STYLE[momentum]
            good = quality[index].copy()
            good[0] = False
            fallback = ~quality[index] & np.isfinite(component[index])
            fallback[0] = False
            axis.errorbar(lam[index, fallback], component[index, fallback], uncertainty[index, fallback],
                          fmt=marker, color=color, mfc='none', ms=4, alpha=.52, elinewidth=.85, capsize=1.5)
            axis.errorbar(lam[index, good], component[index, good], uncertainty[index, good],
                          fmt=marker, color=color, ms=4, elinewidth=.85, capsize=1.5)
        axis.plot(0, component[0, 0], 'D', color='.24', ms=4, zorder=4)
        axis.set(xlabel=r'$\lambda=zP_z/(\hbar c)$', ylabel=rf'$\mathrm{{{ylabel}}}\,M_{{\rm loc}}$',
                 xlim=(-.5, 20.35), ylim=limits, xticks=np.arange(0, 21, 4))
        axis.grid(axis='y', color='.90', lw=.65)
        axis.set_axisbelow(True)

    handles = [Line2D([], [], marker=marker, color=color, linestyle='none', markersize=4.5,
                     label=rf'$n_z={momentum}$ ({pz:.3f} GeV)')
               for momentum, pz in zip(pz_n, pz_GeV)
               for color, marker in (MOMENTUM_STYLE[momentum],)]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.5, .791), ncol=3, frameon=False)
    fig.text(.5, .047, 'Filled: central fit passed   |   Open: diagnostic fallback   |   Diamond: fixed normalization',
             ha='center', color='.29', fontsize=8)
    return fig


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for ensemble in ('C24P29', 'F32P30'):
        sources = sorted((ROOT / ensemble).glob('tau64_*/bare.npz'))
        if not sources:
            raise FileNotFoundError(f'No bare products found for {ensemble}')
        with PdfPages(OUTPUT / f'{ensemble}_localnorm_vs_lambda.pdf') as pdf:
            for source in sources:
                with np.load(source, allow_pickle=False) as data:
                    fig = draw_page(data, ensemble)
                    pdf.savefig(fig)
                    plt.close(fig)


if __name__ == '__main__':
    main()
