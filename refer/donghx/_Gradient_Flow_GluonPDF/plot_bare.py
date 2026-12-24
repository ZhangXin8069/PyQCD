"""Plot and verify the four-ensemble bare matrix products."""
import argparse
import csv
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
ENSEMBLES = ('C24P29', 'E32P29', 'F32P30', 'H48P32')
CHANNELS = ('TU', 'TH')


def verified(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    return path


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def save_rows(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_records(folder, manifest):
    records, root_rows, matrix_rows = [], [], []
    for relative, checksum in sorted(manifest['receipts_sha256'].items()):
        receipt_path = verified(folder / relative, checksum)
        receipt = json.loads(receipt_path.read_text())
        assert receipt['bootstrap_sha256'] == manifest['bootstrap_sha256']
        paths = {name: verified(receipt_path.parent / name, expected)
                 for name, expected in receipt['outputs_sha256'].items()}
        starts = read_rows(paths['starts.csv'])
        with np.load(paths['matrix.npz'], allow_pickle=False) as src, \
                np.load(paths['fits.npz'], allow_pickle=False) as fits:
            m, b = src['M_selected'], src['M_boot_selected']
            assert b.shape == (manifest['nboot'], *m.shape)
            assert np.isfinite(m).all() and np.isfinite(b).all()
            assert src['bootstrap_sha256'] == manifest['bootstrap_sha256']
            assert not src['local_normalization']
            np.testing.assert_array_equal(src['overall_sign'], manifest['overall_sign'])
            np.testing.assert_array_equal(src['momenta'], [0, 3, 4, 5, 6])
            np.testing.assert_array_equal(m[1, :, 0], 0.)
            np.testing.assert_array_equal(b[:, 1, :, 0], 0.)
            np.testing.assert_allclose(src['M_bootstrap_sd'], b.std(axis=0, ddof=1))
            anchor = int(src['anchor_a'])
            assert anchor == np.flatnonzero(src['z_fm'] < manifest['anchor_threshold_fm'])[-1]
            cube = np.concatenate((m[None], b))
            parents, factors = src['factor_parent_a'], src['factors']
            for c, channel in enumerate(CHANNELS):
                root = int(src['root_a'][c])
                for ip, n in enumerate(src['momenta']):
                    key = f'{channel}_n{n}'
                    time = fits[f'{key}_times'] * manifest['a_fm']
                    lo, hi = manifest['windows_fm'][f'{channel}_{"boosted" if n else "rest"}']
                    np.testing.assert_array_equal(
                        fits[f'{key}_times'],
                        np.arange(int(np.floor(lo / manifest['a_fm'])) + 1,
                                  int(np.ceil(hi / manifest['a_fm']))))
                    assert np.all((lo < time) & (time < hi))
                    weights = fits[f'{key}_aic_weights'].sum(-1)
                    expected_weights = np.broadcast_to(parents[c, ip] >= 0, weights.shape)
                    np.testing.assert_allclose(weights, expected_weights, atol=3e-7)
                    np.testing.assert_array_equal(cube[0, c, ip, root], fits[f'{key}_root_parameters'][0])
                    np.testing.assert_array_equal(b[:, c, ip, root], fits[f'{key}_root_parameters_boot'][:, 0])
                    for j, parent in enumerate(parents[c, ip]):
                        if parent >= 0:
                            expected = j + 1 if c and j < root else min(j - 1, anchor)
                            assert parent == expected
                            np.testing.assert_array_equal(cube[:, c, ip, j],
                                                          cube[:, c, ip, parent]*factors[:, c, ip, j])
            fields = ('rf_fm', 'z_fm', 'anchor_fm', 'root_a', 'momenta', 'Pz_GeV', 'M_selected',
                      'M_bootstrap_sd', 'exact_odd_zero', 'weak_denominator', 'weak_C2', 'quality_accepted')
            records.append({key: src[key] for key in fields})
        root_rows.extend(starts)
        matrix_rows.extend(read_rows(paths['matrix_elements.csv']))
    assert len(records) == 9
    assert len(root_rows) == 90
    assert len({(r['rf_fm'], r['channel'], r['n_z'], r['z_a']) for r in matrix_rows}) == len(matrix_rows)
    return records, root_rows, matrix_rows


def draw(ax, records, colors, p, c):
    for i, (data, color) in enumerate(zip(records, colors)):
        z = data['z_fm'] + .0031 * (i - 4)
        index = (c, p)
        center, sd = data['M_selected'][index], data['M_bootstrap_sd'][index]
        exact = data['exact_odd_zero'][index]
        weak = data['weak_denominator'][0][index]
        weak_c2 = data['weak_C2'][0][index]
        accepted = data['quality_accepted'][index]
        for mask, marker, fill in (
            (accepted & ~weak & ~weak_c2 & ~exact, 'o', color),
            (accepted & weak & ~weak_c2, 's', 'none'),
            (accepted & weak_c2, '^', 'none'),
            (~accepted & ~exact, 'x', 'none'),
        ):
            if mask.any():
                ax.errorbar(z[mask], center[mask], sd[mask], fmt=marker, ls='none', ms=4.5,
                            mfc=fill, color=color, capsize=2, lw=.8)
    if c:
        ax.plot(0., 0., '+', color='.38', ms=7)
        root = records[0]['z_fm'][records[0]['root_a'][c]]
        ax.axvline(root, color='.69', ls='--', lw=.85)
    ax.axvline(records[0]['anchor_fm'], color='.4', ls=':', lw=1)
    ax.axhline(0, color='.67', lw=.65)
    ax.set(xlabel=r'$|z|$ [fm]', ylabel=fr'Bare $T_{("U", "H")[c]}$')
    ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 3), useMathText=True)


def plot(label):
    folder = ROOT / label
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert manifest['ensemble'] == label
    records, root_rows, matrix_rows = load_records(folder, manifest)
    save_rows(folder / 'start_fits.csv', root_rows)
    save_rows(folder / 'matrix_elements.csv', matrix_rows)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'pdf.fonttype':42,
                         'axes.grid':True, 'grid.alpha':.16, 'axes.axisbelow':True})
    colors = plt.colormaps['viridis'](np.linspace(.08, .89, len(records)))
    flows = [Line2D([], [], marker='o', ls='none', color=color, label=f'{float(d["rf_fm"]):.5f}')
             for d, color in zip(records, colors)]
    styles = [Line2D([], [], marker=m, mfc='none' if m != 'o' else '.36', color='.36', ls='none', label=s)
              for m,s in (('o','Passes checks'), ('s','Weak adjacent denominator'),
                          ('^','Weak two-point denominator'), ('x','Fit or path fallback'), ('+','Odd zero'))]
    styles += [Line2D([], [], color='.4', ls=':', label=f'Anchor {float(records[0]["anchor_fm"]):.3f} fm'),
               Line2D([], [], color='.69', ls='--', label=r'$T_H$ start')]
    directory = ROOT / 'plots'
    directory.mkdir(exist_ok=True)
    filename = directory / f'{label}_TU_TH_bare.pdf'
    temporary = filename.with_suffix('.partial.pdf')
    with PdfPages(temporary) as pdf:
        for i, n in enumerate(records[0]['momenta']):
            fig, axes = plt.subplots(1, 2, figsize=(12.9,5.65), sharex=True)
            fig.subplots_adjust(left=.078, right=.98, bottom=.25, top=.83, wspace=.24)
            for c, ax in enumerate(axes):
                draw(ax, records, colors, i, c)
                lo, hi = manifest['windows_fm'][f'{CHANNELS[c]}_{"boosted" if n else "rest"}']
                ax.set_title(fr'$T_{("U", "H")[c]}\quad {lo:g}<T_{{\rm sep}}<{hi:g}$ fm')
            p = records[0]['Pz_GeV'][i]
            fig.suptitle(fr'{label}   $n_z={n},\ |P_z|={p:.3f}$ GeV' + '\n'
                         'Sumratio difference at the start, adjacent self ratio + AIC at other separations',
                         y=.97, fontsize=13)
            fig.legend(handles=flows, title=r'$r_f$ [fm]', ncols=9, loc='lower center',
                       bbox_to_anchor=(.52,.081), frameon=False, handletextpad=.25, columnspacing=1.15)
            fig.legend(handles=styles, ncols=7, loc='lower center', bbox_to_anchor=(.52,.019),
                       frameon=False, fontsize=8.6, handletextpad=.3, columnspacing=1.0)
            pdf.savefig(fig)
            plt.close(fig)
    temporary.replace(filename)
    print(label, len(matrix_rows), 'matrix elements', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ensembles', nargs='+', choices=ENSEMBLES)
    for label in parser.parse_args().ensembles:
        plot(label)
