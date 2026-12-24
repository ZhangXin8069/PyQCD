"""Verify fitted products, plot bare matrix elements and compare paired T windows."""
import csv
import importlib.util
from pathlib import Path

import numpy as np

from prepare import ROOT, SOURCE, LABELS, T_MIN, T_MAX, parent, raw

spec = importlib.util.spec_from_file_location('previous_collect',SOURCE/'collect.py')
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)
collector.ROOT = ROOT
plt = collector.plt
TARGET_RF = .21227


def paired_row_set(label, index, plan):
    directory = ROOT/label/f'flow{index:02d}'
    source = SOURCE/label/directory.name
    previous_hashes = raw.json_read(source/'complete.json')['artifacts']
    previous_file = source/'matrix.npz'
    assert raw.sha(previous_file.read_bytes()) == previous_hashes['matrix.npz']
    receipt = raw.json_read(directory/'complete.json')
    assert receipt['code_sha256'] == raw.sha((ROOT/'fit_window.py').read_bytes())
    assert receipt['inputs'] == raw.json_read(ROOT/label/'inputs_complete.json')
    with (directory/'candidate_registry.csv').open() as f:
        registry = list(csv.DictReader(f))
    times = np.asarray(plan['tseps'])
    n = len(times)
    assert np.all((T_MIN < times*plan['a_fm']) & (times*plan['a_fm'] < T_MAX))
    assert len(registry) == len(raw.CUTS)*n*(n+1)//2
    full = [r for r in registry if r['full_T']=='True']
    assert {int(r['cut']) for r in full} == set(raw.CUTS)
    assert all(r['T_a']==';'.join(map(str,times)) for r in full)
    nz = len(plan['z_a'])
    sheets = {f'fit_{c}_{p}_{j:02d}.npz' for c in range(2)
              for p in parent.MOMENTA for j in range(c,nz)}
    assert set(receipt['candidate_npz']) == sheets
    assert {p.name for p in directory.glob('fit_*.npz')} == sheets
    audit = raw.json_read(directory/'ratio_complete.json')
    assert set(audit['constants_max_abs_difference']) == {str(t) for t in plan['overlapping_tseps']}
    assert audit['parent_ratio_sha256'] == previous_hashes['ratio.npz']
    rows = []
    with np.load(previous_file,allow_pickle=False) as old, np.load(directory/'matrix.npz',allow_pickle=False) as new:
        for key in ('channels','momenta','z_a','z_fm','rf_fm','root_a','anchor_a','factor_parent_a','estimator'):
            np.testing.assert_array_equal(new[key],old[key])
        new_boot, old_boot = new['M_boot_selected'],old['M_boot_selected']
        assert new_boot.shape == old_boot.shape == (parent.NBOOT,2,len(parent.MOMENTA),nz)
        np.testing.assert_array_equal(new_boot[:,1,:,0],0.)
        delta = new_boot-old_boot
        change, paired_sd = delta.mean(axis=0),delta.std(axis=0,ddof=1)
        for c,channel in enumerate(parent.CHANNELS):
            for p,momentum in enumerate(parent.MOMENTA):
                for j,z in enumerate(new['z_fm']):
                    k = c,p,j
                    error = paired_sd[k]
                    rows.append(dict(ensemble=label, rf_fm=float(new['rf_fm']), channel=channel, n=momentum,
                                     z_a=j, z_fm=z, old_mean=old['M_bootstrap_mean'][k], old_sd=old['M_bootstrap_sd'][k],
                                     new_mean=new['M_bootstrap_mean'][k], new_sd=new['M_bootstrap_sd'][k],
                                     delta=change[k], paired_sd=error, paired_pull=change[k]/error if error>0 else np.nan,
                                     old_status=str(old['fallback_status'][k]),new_status=str(new['fallback_status'][k]),
                                     old_weak=bool(old['weak_denominator'][(0,*k)]),
                                     new_weak=bool(new['weak_denominator'][(0,*k)])))
    return rows,dict(ensemble=label,rf_fm=float(plan['points'][index]['rf_fm']),
                     t_a=' '.join(map(str,times)), candidates=len(registry),
                     max_overlap_ratio_difference=max(audit['constants_max_abs_difference'].values()))


def plot_target(plans):
    with collector.PdfPages(ROOT/'plots/matrix_elements_rf0p21227.pdf') as pdf:
        for plan in plans:
            index, = [i for i,p in enumerate(plan['points']) if abs(p['rf_fm']-TARGET_RF)<2e-6]
            with np.load(ROOT/plan['ensemble']/f'flow{index:02d}'/'matrix.npz',allow_pickle=False) as data:
                z,mean,sd,status,weak,root,anchor = (data[k] for k in (
                    'z_fm','M_bootstrap_mean','M_bootstrap_sd','fallback_status','weak_denominator','root_a','anchor_a'))
            fig,axes = plt.subplots(2,len(parent.MOMENTA),figsize=(14.8,6.1),layout='constrained')
            markers = (('o','Accepted'),('s','Weak denominator'),('^','Fallback'),('+','Exact odd zero'))
            for c in range(2):
                for p,momentum in enumerate(parent.MOMENTA):
                    ax = axes[c,p]
                    ok = status[c,p]=='quality_accepted'
                    masks = (ok&~weak[0,c,p],ok&weak[0,c,p],status[c,p]=='finite_factor_or_upstream_fallback',
                             status[c,p]=='exact_odd_symmetry_zero')
                    for (marker,_),take in zip(markers,masks):
                        ax.errorbar(z[take],mean[c,p,take],yerr=sd[c,p,take],fmt=marker,color=f'C{c}',
                                    mfc=f'C{c}' if marker=='o' else 'none',ms=4,capsize=2,lw=.8)
                    ax.axhline(0,color='.6',lw=.7)
                    ax.axvline(z[anchor],color='.5',ls=':',lw=.8)
                    if c:
                        ax.axvline(z[root[c]],color='.5',ls='--',lw=.8)
                    ax.set(xlabel='$|z|$ [fm]', title=f'$n={momentum}$')
                    ax.grid(alpha=.16)
                axes[c,0].set_ylabel(rf'Bare $T_{"UH"[c]}$')
            fig.legend(handles=[collector.Line2D([],[],marker=m,ls='',color='.3',mfc='.3' if m=='o' else 'none',
                                                  label=name) for m,name in markers],
                       loc='outside lower center',ncols=4,frameon=False)
            fig.suptitle(f'{plan["ensemble"]} · $r_f=0.21227$ fm · $0.7<T<1.1$ fm')
            pdf.savefig(fig)
            plt.close(fig)


def main():
    plans, paired, audited = [], [], []
    for label in LABELS:
        plan = raw.json_read(ROOT/label/'input_manifest.json')
        assert plan['physical_T_open_fm'] == [T_MIN,T_MAX]
        plans.append(plan)
        for index in range(len(plan['points'])):
            rows, audit = paired_row_set(label,index,plan)
            paired.extend(rows)
            audited.append(audit)
    raw.table(ROOT/'paired_window_comparison.csv',paired)
    raw.table(ROOT/'flow_input_audit.csv',audited)
    plot_target(plans)
    collector.main(LABELS)


if __name__ == '__main__':
    main()
