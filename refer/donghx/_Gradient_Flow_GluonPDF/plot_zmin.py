"""Plot the sensitivity to the lower end of a fixed-upper length window."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
with (ROOT/'window_scan.csv').open(newline='') as stream:
    rows = [r for r in csv.DictReader(stream) if r['group']=='four' and r['z_a_max']=='22']
rows.sort(key=lambda r: float(r['z_min']))
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex='col', layout='constrained')
for col, rep in enumerate(('fundamental', 'adjoint')):
    x = np.array([float(r['z_min']) for r in rows])
    val = np.array([float(r[rep+'_A']) for r in rows])
    err = np.array([float(r[rep+'_A_sd']) for r in rows])
    axes[0,col].errorbar(x, val, err, fmt='o-', capsize=2, ms=4)
    axes[0,col].set(title=rep.capitalize(), ylabel=fr'$A_{{{("F", "A")[col]}}}$')
    for key, label in ((rep+'_stage1_chi2_dof_max', 'maximum length-fit'),
                       (rep+'_flow_chi2_dof', 'flow fit')):
        axes[1,col].plot(x, [float(r[key]) for r in rows], 'o-', ms=4, label=label)
    axes[1,col].set(yscale='log', xlabel=r'$z_{\min}$ [fm]', ylabel=r'$\chi^2/\mathrm{dof}$')
    axes[1,col].axhline(1, color='gray', ls='--')
    axes[1,col].legend(fontsize=8)
    for ax in axes[:,col]:
        ax.grid(alpha=.2)
fig.suptitle(r'H48P32 · $z_{\max}=1.1418$ fm · $r_{f,\rm ref}=0.20$ fm')
fig.savefig(ROOT/'zmin_dependence.pdf')
plt.close(fig)
