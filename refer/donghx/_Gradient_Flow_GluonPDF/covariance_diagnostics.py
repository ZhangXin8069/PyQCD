"""Compare covariance treatments for the fixed H48P32 four-flow fits."""
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
sys.path.insert(0, str(WORK / 'wilson_line_arxiv2611_41421_check_20261203'))
import compare_paper as paper

with np.load(WORK/'wilson_line_paper_current_20261213/paired_data.npz', allow_pickle=False) as data:
    raw = data['H48P32_paper_ref020_W']
    confs = data['H48P32_paper_ref020_conf_ids']
    z = data['H48P32_paper_ref020_z_fm']
stats = paper.STAT.log_statistics(raw, confs, 1)
radii = np.array([.12, .14, .16, .18, .20])
x = 1/radii[:-1]-1/radii[-1]
rows, weights_rows = [], []
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')

for name, begin, end in (('reference', 8, 17), ('long', 12, 22)):
    ix = np.arange(begin, end+1)
    length = z[ix]
    design = np.column_stack([-length, np.ones(len(ix))])
    for rep_i, rep in enumerate(paper.REPS):
        values = stats['mean'][:-1, rep_i][:, ix]-stats['mean'][-1, rep_i, ix]
        draws = stats['replicas'][:, :-1, rep_i][:, :, ix]-stats['replicas'][:, [-1], rep_i][:, :, ix]
        for mode, cut in (('full', None), ('cut1e-8', 1e-8), ('cut1e-6', 1e-6),
                          ('cut1e-4', 1e-4), ('diagonal_length', 1e-8)):
            all_cov = paper.STAT.jackknife_covariance(draws.reshape(len(confs), -1))
            slope_map = np.zeros((4, 4*len(ix)))
            fit_results = []
            for f in range(4):
                sl = slice(f*len(ix), (f+1)*len(ix))
                cov = all_cov[sl, sl]
                if mode == 'diagonal_length':
                    cov = np.diag(np.diag(cov))
                fit, mapping = paper.FIT.gls(values[f], cov, design, cut)
                if mapping is None:
                    break
                slope_map[f, sl] = mapping[0]
                fit_results.append(fit)
            if len(fit_results) != 4:
                rows.append(dict(window=name, rep=rep, mode=mode, status='unidentifiable_length'))
                continue
            slope = slope_map @ values.ravel()
            slope_draws = draws.reshape(len(confs), -1) @ slope_map.T
            slope_cov = paper.STAT.jackknife_covariance(slope_draws)
            flow, mapping = paper.FIT.gls(slope, slope_cov, x[:, None], cut)
            if mapping is None:
                rows.append(dict(window=name, rep=rep, mode=mode, status='unidentifiable_flow'))
                continue
            coeff_draws = (slope_draws @ mapping.T)[:, 0]
            sd = paper.FIT.error(coeff_draws, paper.STAT.jackknife_covariance)
            rows.append(dict(window=name, rep=rep, mode=mode, status='identifiable', A=flow['d'],
                             A_sd=sd, flow_chi2_dof=flow['chi2_dof'], flow_Q=flow['Q'],
                             stage1_chi2_dof_max=max(f['chi2_dof'] for f in fit_results),
                             min_stage1_rank=min(f['effective_rank'] for f in fit_results),
                             flow_rank=flow['effective_rank']))
            if mode in ('cut1e-8', 'diagonal_length') and rep == 'fundamental':
                for f in range(4):
                    sl = slice(f*len(ix), (f+1)*len(ix))
                    for point, weight in zip(length, slope_map[f, sl]):
                        weights_rows.append(dict(window=name, mode=mode, rf_fm=radii[f], z=point, weight=weight))
                ax = axes[0 if name=='reference' else 1, 0 if mode=='cut1e-8' else 1]
                for f in range(4):
                    sl = slice(f*len(ix), (f+1)*len(ix))
                    ax.plot(length, slope_map[f, sl], 'o-', ms=3, label=f'{radii[f]:.2f} fm')
                ax.axhline(0, color='gray', lw=.8)
                ax.set(title=f'{name} · {mode}', xlabel=r'$z$ [fm]', ylabel='Length-fit slope weight [1/fm]')
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
paper.STAT.write_csv(ROOT/'covariance_comparison.csv', rows)
paper.STAT.write_csv(ROOT/'length_fit_weights.csv', weights_rows)
fig.savefig(ROOT/'length_fit_weights.pdf')
plt.close(fig)
