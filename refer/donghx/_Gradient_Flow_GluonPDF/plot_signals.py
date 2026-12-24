"""Draw the measured ratio signals and archived AIC plateaux side by side."""

import csv
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator, NullLocator
import matplotlib.pyplot as plt
import numpy as np

from fit_crossflow import BASE, CHANNELS, NAMES, ROOT, SOURCE, WINDOW_CODE
from fit_crossflow import checked, digest, load_flow, read_json, write_json, write_table

EDGE = ROOT.parent / 'gluon_gf_C24P29_bare_anchor070_20261215'
LABELS = ('Adjacent self ratio at each flow radius', 'Same-$z$ ratio to the largest flow radius')
COLORS = ('#235e87', '#9a4231')


def read_table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def collect_flow(flow, raw, raw_ref, manifest, edge, masks, common, global_candidates, provenance):
    path = ROOT / f'{flow}.npz'
    checked(path, manifest['outputs_sha256'][path.name], provenance)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['masks'], masks)
        np.testing.assert_array_equal(saved['common_mask'], common)
        assert saved['bootstrap_sha256'] == manifest['bootstrap_sha256'] and not saved['reference']
        across = {key: saved[key] for key in ('ratio_observed', 'factor', 'factor_sd', 'factor_aic_weights')}
    with np.load(BASE / f'{flow}_matrix.npz', allow_pickle=False) as saved:
        local = {key: saved[key] for key in ('factors', 'edge_aic_weights', 'factor_parent_a')}
    receipt = EDGE / flow / 'complete.json'
    checked(receipt, edge['outputs_sha256'][str(receipt.relative_to(EDGE))], provenance)
    candidate_path = receipt.parent / 'aic/candidate_fits.csv'
    checked(candidate_path, read_json(receipt)['outputs_sha256']['aic/candidate_fits.csv'], provenance)
    candidates = {(CHANNELS.index(row['channel']), int(row['z_a']), int(row['candidate'])): row
                  for row in read_table(candidate_path) if row['momentum'] == '0'}
    rf = float(raw['rf_fm'])
    result = {}
    for c, z in np.ndindex(local['factor_parent_a'].shape):
        parent = local['factor_parent_a'][c, z]
        if parent < 0:
            continue
        numerator = raw['ratio'][:, c, z][:, common]
        den_local = raw['ratio'][:, c, parent][:, common]
        den_across = raw_ref['ratio'][:, c, z][:, common]
        signal_local = numerator / den_local
        signal_across = across['ratio_observed'][:, c, z][:, common]
        np.testing.assert_array_equal(signal_across, numerator / den_across)
        assert np.isfinite(signal_local).all() and np.isfinite(signal_across).all()
        rows = []
        for method, signal, denominator, fit, weights in (
            (0, signal_local, den_local, local['factors'][:, c, 0, z], local['edge_aic_weights'][0, c, 0, z]),
            (1, signal_across, den_across, across['factor'][:, c, z], across['factor_aic_weights'][0, c, z]),
        ):
            chosen = int(weights.argmax())
            np.testing.assert_allclose(weights.sum(), 1., atol=2e-7)
            candidate = candidates[c, z, chosen] if method == 0 else global_candidates[rf, NAMES[c], z, chosen]
            used = masks[chosen][common]
            den_sd = denominator[1:].std(axis=0, ddof=1)
            den_snr = np.abs(denominator[1:].mean(axis=0)) / den_sd
            flips = (np.sign(denominator[1:]) != np.sign(denominator[0])).mean(axis=0)
            dof = int(candidate['dof'])
            assert dof > 0
            rows.append(dict(center=signal[0], sd=signal[1:].std(axis=0, ddof=1),
                used=used, fit=fit[0], fit_sd=fit[1:].std(ddof=1), candidate=chosen,
                chi2_dof=float(candidate['chi2']) / dof, Q=float(candidate['Q']),
                weak=candidate['weak_denominator'] == 'True', snr=den_snr, flips=flips,
                weight=weights[chosen]))
        result[c, z] = (parent, rows)
    assert len(result) == 21
    return result


def pair_scale(signals):
    peak = max(np.max(abs(s['center']) + s['sd']) for s in signals)
    linear = max(1e-8, *(abs(s['fit']) + s['fit_sd'] for s in signals))
    if peak <= 25 * linear:
        return None
    first = int(np.ceil(np.log10(linear)))
    last = int(np.floor(np.log10(peak)))
    powers = np.unique(np.linspace(first, last, min(3, last - first + 1), dtype=int))
    ticks = 10. ** powers
    return linear, peak * 1.18, np.r_[-ticks[::-1], 0., ticks]


def draw_signal(ax, data, plan, rows, common, color, label, scale):
    t_index, ins = np.where(common)
    t_sep = np.asarray(plan['tseps'])[t_index]
    # Each group has the same insertion-time scale relative to its midpoint.
    x = 8 * t_index + ins - .5 * t_sep
    times = np.arange(len(plan['tseps'])) * 8
    y, sd, used = data['center'], data['sd'], data['used']
    ax.axhspan(data['fit']-data['fit_sd'], data['fit']+data['fit_sd'], color=color, alpha=.14)
    ax.axhline(data['fit'], color=color, lw=1.)
    if scale is not None or np.min(y - sd) <= 0. <= np.max(y + sd):
        ax.axhline(0., color='.72', lw=.55, zorder=0)
    for boundary in times[:-1] + 4:
        ax.axvline(boundary, color='.84', ls=':', lw=.7)
    for use, face, opacity in ((used, color, .92), (~used, 'white', .58)):
        ax.errorbar(x[use], y[use], yerr=sd[use], fmt='o', ls='none', ms=3.5, lw=.72,
                    capsize=1.5, color=color, mfc=face, alpha=opacity)
    if scale is not None:
        cutoff, limit, ticks = scale
        ax.set_yscale('symlog', linthresh=cutoff)
        ax.set_ylim(-limit, limit)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(linthresh=cutoff))
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(y=.2)
    window = rows[data['candidate']]
    diag = (fr'$A={data["fit"]:.4g}\pm{data["fit_sd"]:.2g}$' + '\n'
            + fr'$\chi^2/\mathrm{{dof}}={data["chi2_dof"]:.3g}$, $Q={data["Q"]:.2g}$'
            + '   ' + f'cut {window["cut"]}, $w={data["weight"]:.2f}$')
    risk = f'Weak denominator, min SNR {data["snr"][used].min():.2f}' if data['weak'] else ''
    note = ', '.join(part for part in (risk, 'shared symlog y' if scale is not None else '') if part)
    ax.set_title(label + '\n' + diag.replace('\n', '   ') + ('\n'+note if note else ''), fontsize=8.5, pad=5)
    ax.set(xlim=(-4, times[-1]+4), xticks=times,
           xticklabels=[f'{t*plan["a_fm"]:.3f}' for t in plan['tseps']])
    ax.tick_params(axis='both', labelsize=8)


def page(pdf, data, selections, plan, registry, common, rf, rf_ref, blocks):
    nrow = (len(selections) + blocks - 1) // blocks
    fig, axes = plt.subplots(nrow, blocks*2, figsize=(8.7*blocks, 2.55*nrow+1.5), squeeze=False)
    fig.subplots_adjust(left=.066, right=.985, bottom=.095 if nrow <= 3 else .060,
                        top=.842 if nrow <= 3 else .900, wspace=.27, hspace=.63)
    for ax in axes.flat:
        ax.set_visible(False)
    for i, (c, z) in enumerate(selections):
        block, row = divmod(i, nrow)
        parent, signals = data[c, z]
        name = NAMES[c][1]
        scale = pair_scale(signals)
        for method, signal in enumerate(signals):
            ax = axes[row, 2*block+method]
            ax.set_visible(True)
            divisor = fr'$z_{{\mathrm{{den}}}}/a={parent}$' if method == 0 else fr'$z_{{\mathrm{{den}}}}/a={z}$'
            draw_signal(ax, signal, plan, registry, common, COLORS[method],
                        fr'$T_{name},\ z/a={z}$   ·   ' + divisor, scale)
            if row == 0:
                pos = ax.get_position()
                fig.text((pos.x0 + pos.x1) / 2, .931 if nrow <= 3 else .953, LABELS[method], ha='center', fontsize=11)
    fig.suptitle(fr'C24P29 $P_z=0$ · $r_f={rf:.5f}$ fm · $r_{{f,\rm ref}}={rf_ref:.5f}$ fm', fontsize=14, y=.988)
    fig.supxlabel(r'$T_{\rm sep}$ [fm] at each group center. Points run from early to late insertion times.',
                  fontsize=9, y=.047 if nrow <= 3 else .034)
    handles = [Line2D([], [], ls='none', marker='o', color='.3', label='In highest-weight window'),
               Line2D([], [], ls='none', marker='o', color='.3', mfc='white', label='Other cut-2 coordinates'),
               Line2D([], [], color='.3', label='AIC average ± bootstrap SD')]
    fig.legend(handles=handles, frameon=False, ncols=3, loc='lower center', bbox_to_anchor=(.5, .006))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    provenance = {}
    manifest_path = ROOT / 'fit_manifest.json'
    checked(manifest_path, read_json(ROOT / 'complete.json')['fit_manifest_sha256'], provenance)
    manifest = read_json(manifest_path)
    base = read_json(BASE / 'fit_manifest.json')
    edge = read_json(EDGE / 'fit_manifest.json')
    inputs = read_json(SOURCE / 'inputs_complete.json')
    plan = read_json(SOURCE / 'input_manifest.json')
    checked(SOURCE/'input_manifest.json', inputs['input_manifest.json'], provenance)
    for name in ('candidate_windows.csv', 'candidate_fits.csv'):
        checked(ROOT/name, manifest['outputs_sha256'][name], provenance)
    ref = load_flow(manifest['flow_reference'], base, plan, inputs, provenance)
    spec = importlib.util.spec_from_file_location('signal_windows', WINDOW_CODE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    registry, masks, common = module.windows(ref['tseps'], ref['valid'])
    for row, saved in zip(registry, read_table(ROOT/'candidate_windows.csv'), strict=True):
        assert all(str(row[key]) == saved[key] for key in row)
    candidates = {(float(row['rf_fm']), row['channel'], int(row['z_a']), int(row['candidate'])): row
                  for row in read_table(ROOT/'candidate_fits.csv')}

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'axes.grid': True, 'grid.alpha': .16, 'axes.axisbelow': True})
    directory = ROOT/'plots'
    overview = directory/'C24P29_Pz0_ratio_signals_overview.pdf'
    full = directory/'C24P29_Pz0_ratio_signals_all.pdf'
    examples = [(0, 1), (0, 3), (0, 8), (1, 1), (1, 3), (1, 8)]
    report = []
    with PdfPages(overview) as preview, PdfPages(full) as archive:
        for flow in manifest['flows']:
            if flow == manifest['flow_reference']:
                continue
            raw = load_flow(flow, base, plan, inputs, provenance)
            rf = float(raw['rf_fm'])
            data = collect_flow(flow, raw, ref, manifest, edge, masks, common, candidates, provenance)
            for c in range(2):
                selected = [key for key in data if key[0] == c]
                for start in range(0, len(selected), 6):
                    page(archive, data, selected[start:start+6], plan, registry, common,
                         rf, manifest['rf_ref_fm'], blocks=1)
            if flow in ('flow00', 'flow04'):
                page(preview, data, examples, plan, registry, common, rf, manifest['rf_ref_fm'], blocks=2)
            for (c, z), (parent, signals) in data.items():
                t_index, insertion = np.where(common)
                for method, values in enumerate(signals):
                    for j, (t, ins) in enumerate(zip(t_index, insertion)):
                        report.append(dict(rf_fm=rf, channel=NAMES[c], z_a=z, method=('adjacent', 'same_z')[method],
                            denominator_z_a=parent if method == 0 else z,
                            denominator_rf_fm=rf if method == 0 else manifest['rf_ref_fm'],
                            T_a=plan['tseps'][t], t_ins_a=ins, ratio=values['center'][j], sd=values['sd'][j],
                            AIC_mean=values['fit'], AIC_sd=values['fit_sd'],
                            highest_weight_candidate=values['candidate'], in_highest_weight_window=values['used'][j],
                            highest_weight=values['weight'], chi2_dof=values['chi2_dof'], Q=values['Q'],
                            weak_denominator=values['weak'], denominator_snr=values['snr'][j],
                            denominator_sign_flip_fraction=values['flips'][j]))
            print(f'{flow}  r_f={rf:.5f} fm  compared 21 signals', flush=True)
    assert len(report) == 8*21*2*common.sum()
    csv_path = ROOT/'signal_comparison.csv'
    write_table(csv_path, report)
    write_json(ROOT/'signal_plots_manifest.json', dict(inputs_sha256=provenance,
        code_sha256=digest(Path(__file__)), outputs_sha256={str(p.relative_to(ROOT)): digest(p)
        for p in (overview, full, csv_path)}))


if __name__ == '__main__':
    main()
