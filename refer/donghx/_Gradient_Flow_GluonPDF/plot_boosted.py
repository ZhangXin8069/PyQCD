"""Render boosted start signals and fit-window scans."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from build_boosted import ENSEMBLES, PRIOR, ROOT
sys.path.insert(0, str(PRIOR))
from plot_windows import CHANNELS, COLORS, draw_scan, draw_signal, scan_windows
from plot_windows import checked, digest, read_engine, read_json, write_json, write_table


def plot(label):
    folder = ROOT / label
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    provenance = {str(manifest_path): digest(manifest_path)}
    records = []
    times = np.array(manifest['tseps'])
    a = manifest['a_fm']
    for name, h in sorted(manifest['outputs_sha256'].items()):
        path = folder / name
        checked(path, h, provenance)
        if not name.startswith('flow'):
            continue
        with np.load(path, allow_pickle=False) as f:
            assert f['bootstrap_sha256'] == manifest['bootstrap_sha256']
            np.testing.assert_array_equal(f['tseps'], times)
            np.testing.assert_array_equal(f['momenta'], manifest['momenta'])
            np.testing.assert_array_equal(f['differences'], np.diff(f['sums'], axis=-1))
            shape = (manifest['nboot'] + 1, 2, len(manifest['momenta']), len(times) - 1)
            assert f['differences'].shape == shape and np.isfinite(f['differences']).all()
            records.append(dict(f))
    assert len(records) == 9
    with np.load(folder / 'c2_diagnostics.npz', allow_pickle=False) as f:
        branches = np.array([int(k.split(':')[0]) for k in f['branches']])
        flips = f['sign_crossing']
        snr = abs(f['mean']) / f['sd']
        np.testing.assert_array_equal(f['tseps'], times)

    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'pdf.fonttype':42,
                         'axes.grid':True, 'grid.alpha':.18, 'axes.axisbelow':True})
    engine = read_engine()
    rows = []
    output = ROOT / 'plots' / f'{label}_Pz_gt0_sumratio_starts.pdf'
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix('.partial.pdf')
    with PdfPages(temporary) as pdf:
        for ip, (n, pz) in enumerate(zip(manifest['momenta'], manifest['pz_gev'], strict=True)):
            weak_c2 = (snr[branches == n] < 3).any(axis=0)
            for scan in (False, True):
                for c, ch in enumerate(CHANNELS):
                    fig, axes = plt.subplots(3, 3, figsize=(11.8,8.5), sharex=True, layout='constrained')
                    for ax, record in zip(axes.flat, records, strict=True):
                        data = dict(record, differences=record['differences'][:, :, ip])
                        if scan:
                            candidates = scan_windows(data, manifest, c, engine)
                            for j, row in enumerate(candidates):
                                row.update(n_z=n, Pz_GeV=pz, min_C2_snr=snr[branches == n,j:].min(),
                                           max_C2_sign_crossing=flips[branches == n,j:].max())
                            rows.extend(candidates)
                            draw_scan(ax, candidates, COLORS[c])
                        else:
                            x = times[:-1]*a
                            draw_signal(ax, x, data['differences'][:, c], COLORS[c])
                            for t in x[weak_c2[:-1] | weak_c2[1:]]:
                                ax.axvspan(t-.18*a, t+.18*a, color='#ba7837', alpha=.15, lw=0)
                        ax.set_title(fr'$r_f={float(data["rf_fm"]):.5f}$ fm', fontsize=10)
                    title = (fr'{label}   $n_z={n},\ |P_z|={pz:.3f}$ GeV   '
                             fr'$T_{ch},\ |z|={manifest["roots_fm"][c]:.4g}$ fm')
                    subtitle = (fr'Correlated constant fits, cut {manifest["cut"]}, $T_{{\max}}={times[-1]*a:.3f}$ fm'
                                if scan else fr'Sumratio differences, cut {manifest["cut"]}')
                    fig.suptitle(title + '\n' + subtitle, fontsize=13)
                    if scan:
                        fig.supxlabel(r'First $T_{\rm sep}$ in fit [fm]   ·   Open points have $Q<0.01$')
                        fig.supylabel('Fitted constant')
                    else:
                        note = r'   ·   Shading marks a pair with $C_2$ SNR $<3$' if weak_c2.any() else ''
                        fig.supxlabel(r'Lower endpoint $T_{\rm sep}$ [fm]' + note)
                        fig.supylabel(r'$S_3(T_{\rm sep}+a)-S_3(T_{\rm sep})$')
                    pdf.savefig(fig)
                    plt.close(fig)
    temporary.replace(output)
    table = folder / 'window_scan.csv'
    write_table(table, rows)
    write_json(folder / 'plots_complete.json', dict(inputs_sha256=provenance,
        code_sha256=digest(Path(__file__)), outputs_sha256={str(p.relative_to(ROOT)): digest(p) for p in (output, table)}))
    print(label, len(rows), 'windows', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ensembles', nargs='+', choices=ENSEMBLES)
    for label in parser.parse_args().ensembles:
        plot(label)
