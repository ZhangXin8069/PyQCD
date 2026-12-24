"""Plot four-ensemble start signals and correlated fixed-upper-end window scans."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np

from build_signals import ENSEMBLES, ROOT
sys.path.insert(0, str(ROOT.parent / 'gluon_gf_C24P29_sumdiff_start_anchor070_20261215'))
from fit_sumdiff import checked, digest, read_engine, read_json, write_json, write_table

CHANNELS = ('U', 'H')
COLORS = ('#176d77', '#9a4637')


def draw_signal(ax, times, difference, color):
    sd = difference[1:].std(axis=0, ddof=1)
    ax.axhline(0, color='.65', lw=.65)
    ax.errorbar(times, difference[0], yerr=sd, fmt='o', ls='none', color=color,
                ms=4.4, lw=.90, capsize=2.2)
    ax.set_xlim(.70, 1.50)
    ax.yaxis.set_major_locator(MaxNLocator(5))


def scan_windows(data, manifest, channel, engine):
    t = data['tseps']
    a = manifest['a_fm']
    d = data['differences'][:, channel]
    fits = [engine.fit_constant(d[0, start:], d[1:, start:], 1, manifest['nconf'])
            for start in range(d.shape[1] - 1)]
    return [dict(ensemble=manifest['ensemble'], channel='T'+CHANNELS[channel],
                 root_a=int(data['root_a'][channel]), root_fm=data['root_fm'][channel],
                 rf_fm=float(data['rf_fm']), Tmin_fm=t[i]*a, Tmax_fm=t[-1]*a,
                 first_T_a=int(t[i]), last_T_a=int(t[-1]), ndiff=len(t)-1-i,
                 M=f['parameters'][0], sd=f['parameters_sd'][0],
                 chi2_dof=f['chi2_dof'], Q=f['Q'], dof=f['dof'], pass_Q001=f['Q']>=.01)
            for i, f in enumerate(fits)]


def draw_scan(ax, rows, color):
    array = np.array([[r[key] for key in ('Tmin_fm','M','sd','Q')] for r in rows])
    passes = array[:, 3] >= .01
    ax.axhline(0, color='.65', lw=.65)
    for mask, face in ((passes, color), (~passes, 'white')):
        x, y, sd = array[mask, :3].T
        ax.errorbar(x, y, sd, fmt='o', ls='none', color=color, mfc=face, ms=4.4, lw=.90, capsize=2.2)
    ax.set_xlim(.70, 1.50)
    ax.yaxis.set_major_locator(MaxNLocator(5))


def render(manifest, records, output, engine):
    a = manifest['a_fm']
    t = np.asarray(manifest['tseps'])
    x = t[:-1] * a
    rows = []
    with PdfPages(output) as pdf:
        for scan in (False, True):
            for c, ch in enumerate(CHANNELS):
                fig, axes = plt.subplots(3, 3, figsize=(11.8,8.5), sharex=True, layout='constrained')
                for ax, data in zip(axes.flat, records, strict=True):
                    color = COLORS[c]
                    if scan:
                        scan_rows = scan_windows(data, manifest, c, engine)
                        rows.extend(scan_rows)
                        draw_scan(ax, scan_rows, color)
                    else:
                        draw_signal(ax, x, data['differences'][:, c], color)
                    ax.set_title(fr'$r_f={float(data["rf_fm"]):.5f}$ fm', fontsize=10)
                subtitle = (fr'Correlated constant fits with $T_{{\max}}={t[-1]*a:.3f}$ fm'
                            if scan else fr'Sumratio differences, cut {manifest["cut"]}')
                fig.suptitle(fr'{manifest["ensemble"]}   $P_z=0,\ T_{ch},\ |z|={manifest["roots_fm"][c]:.4g}$ fm'
                             + '\n' + subtitle, fontsize=13)
                if scan:
                    fig.supxlabel(r'First $T_{\rm sep}$ in fit [fm]   ·   Open points have $Q<0.01$')
                    fig.supylabel('Fitted constant')
                else:
                    fig.supxlabel(r'Lower endpoint $T_{\rm sep}$ [fm]')
                    fig.supylabel(r'$S_3(T_{\rm sep}+a)-S_3(T_{\rm sep})$')
                pdf.savefig(fig)
                plt.close(fig)
    return rows


def main():
    provenance = {}
    products, rows = [], []
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'pdf.fonttype':42,
                         'axes.grid':True, 'grid.alpha':.18, 'axes.axisbelow':True})
    plots = ROOT / 'plots'
    plots.mkdir(exist_ok=True)
    engine = read_engine()
    for label in ENSEMBLES:
        folder = ROOT / label
        mf = folder / 'manifest.json'
        manifest = read_json(mf)
        provenance[str(mf)] = digest(mf)
        records = []
        for name, h in sorted(manifest['outputs_sha256'].items()):
            checked(folder / name, h, provenance)
            with np.load(folder / name, allow_pickle=False) as f:
                assert f['bootstrap_sha256'] == manifest['bootstrap_sha256']
                np.testing.assert_array_equal(f['tseps'], manifest['tseps'])
                np.testing.assert_array_equal(f['differences'], np.diff(f['sums'], axis=-1))
                assert f['differences'].shape == (manifest['nboot']+1, 2, len(manifest['tseps'])-1)
                records.append(dict(f))
        assert len(records) == 9
        output = plots / f'{label}_Pz0_sumratio_starts.pdf'
        rows.extend(render(manifest, records, output, engine))
        products.append(output)
        print(label, 'plotted', flush=True)
    csv = ROOT / 'window_scan.csv'
    write_table(csv, rows)
    products.append(csv)
    write_json(ROOT / 'complete.json', dict(inputs_sha256=provenance,
        code_sha256=digest(Path(__file__)), outputs_sha256={str(p.relative_to(ROOT)):digest(p) for p in products}))


if __name__ == '__main__':
    main()
