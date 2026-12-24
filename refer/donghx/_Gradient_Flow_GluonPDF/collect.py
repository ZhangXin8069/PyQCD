"""Validate and summarize all finite-flow bare fits."""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from inputs import ROOT, MOMENTA, CHANNELS, NBOOT, raw

LABELS = tuple(label for label,_ in raw.ENSEMBLES.values())
CHANNEL_NAMES = ('$T_U$', '$T_H$')
COLORS = plt.colormaps['viridis'](np.linspace(.08,.9,9))


def load(label):
    root = ROOT/label
    hashes = raw.json_read(root/'inputs_complete.json')
    plan = raw.json_read(root/'input_manifest.json')
    assert plan['nboot']==NBOOT
    for name in ('input_manifest.json','bootstrap.npz'):
        assert raw.sha((root/name).read_bytes())==hashes[name]
    with np.load(root/'bootstrap.npz',allow_pickle=False) as bootstrap:
        assert bootstrap['boot_indices'].shape==(NBOOT,plan['nconf'])
        assert np.all((0<=bootstrap['boot_indices'])&(bootstrap['boot_indices']<plan['nconf']))
        np.testing.assert_array_equal(bootstrap['confs'],[r['conf'] for r in plan['rows']])
    records = []
    for i,point in enumerate(plan['points']):
        directory = root/f'flow{i:02d}'
        complete = raw.json_read(directory/'complete.json')
        assert complete['inputs']==hashes
        for name,digest in complete['artifacts'].items():
            assert raw.sha((directory/name).read_bytes())==digest
        with np.load(directory/'matrix.npz',allow_pickle=False) as data:
            assert data['M_boot_selected'].shape==(NBOOT,2,5,len(plan['z_a']))
            assert data['rf_fm']==point['rf_fm']
            np.testing.assert_array_equal(data['channels'],CHANNELS)
            np.testing.assert_array_equal(data['momenta'],MOMENTA)
            np.testing.assert_allclose(data['M_boot_selected'].std(axis=0,ddof=1),
                                       data['M_bootstrap_sd'],equal_nan=True)
            assert np.all(data['M_boot_selected'][:,1,:,0]==0)
            records.append({key:data[key] for key in ('M_bootstrap_mean','M_bootstrap_sd','M_selected',
                       'z_fm','anchor_a','root_a','rf_fm','weak_denominator',
                       'selected_available','fallback_status','fallback_fraction')})
    return plan,records


def mean_plot(plan,records,c):
    label = plan['ensemble']
    fig,axes = plt.subplots(2,3,figsize=(12.8,7.0),layout='constrained')
    markers = [
        ('o','Accepted'),('s','Weak denominator'),('^','Fallback'),('+','Exact odd zero'),
    ]
    for p,(momentum,axis) in enumerate(zip(MOMENTA,axes.flat)):
        for i,(rec,color) in enumerate(zip(records,COLORS)):
            z = rec['z_fm']+(i-(len(records)-1)/2)*.035*plan['a_fm']
            mean,sd = rec['M_bootstrap_mean'][c,p],rec['M_bootstrap_sd'][c,p]
            status = rec['fallback_status'][c,p]
            available = rec['selected_available'][c,p]
            weak = rec['weak_denominator'][0,c,p]
            accept = (status=='quality_accepted')&available
            masks = [accept&~weak,accept&weak,
                     (status=='finite_factor_or_upstream_fallback')&available]
            for (marker,_),keep in zip(markers,masks):
                axis.errorbar(z[keep],mean[keep],yerr=sd[keep],fmt=marker,color=color,
                              mfc=color if marker=='o' else 'none',ms=3.3,capsize=1.4,lw=.75)
        if c:
            axis.plot(0,0,'+',color='.2',ms=5)
            axis.axvline(rec['z_fm'][rec['root_a'][c]],color='.35',ls='--',lw=.7)
        axis.axvline(rec['z_fm'][rec['anchor_a']],color='.35',ls=':',lw=.75)
        axis.axhline(0,color='.5',lw=.7)
        axis.set(xlabel='$|z|$ [fm]',ylabel='Bare matrix element',title=f'$n={momentum}$')
        axis.grid(alpha=.2)
    legend = axes.flat[-1]
    legend.axis('off')
    legend.legend(handles=[Line2D([],[],marker='o',color=color,ls='',label=f'{rec["rf_fm"]:.5f}')
                           for rec,color in zip(records,COLORS)],ncols=3,loc='upper center',
                  frameon=False,title='$r_f$ [fm]',fontsize=9)
    legend.add_artist(legend.get_legend())
    legend.legend(handles=[Line2D([],[],marker=m,ls='',color='.35',
                               mfc='.35' if m=='o' else 'none',label=name) for m,name in markers],
                  ncols=2,loc='lower center',frameon=False,fontsize=9)
    fig.suptitle(f'{label} · {CHANNEL_NAMES[c]} · {plan["nconf"]} configurations · {NBOOT} replicas')
    fig.savefig(ROOT/'plots'/f'{label}_T{"UH"[c]}_all_rf.pdf')
    plt.close(fig)


def starting_signals(plans):
    with PdfPages(ROOT/'plots/direct_start_signals_rf0p21227.pdf') as pdf:
        for plan in plans:
            label = plan['ensemble']
            directory = ROOT/label/'flow01'
            with np.load(directory/'ratio.npz',allow_pickle=False) as data:
                ratio,times,valid = (data[k] for k in ('ratio','tseps','valid_nd_mask'))
                assert abs(float(data['rf_fm'])-.21227)<2e-6
            _,masks,_ = raw.windows(times,valid)
            with np.load(directory/'matrix.npz',allow_pickle=False) as data:
                roots,z,weights,factors = (data[k] for k in ('root_a','z_fm','weights','factors'))
            colors = plt.colormaps['tab10'](np.arange(len(times)))
            fig,axes = plt.subplots(2,5,figsize=(15.0,5.6),layout='constrained')
            for c,start in enumerate(roots):
                for p,(momentum,axis) in enumerate(zip(MOMENTA,axes[c])):
                    aic = weights[0,c,p,start]
                    chosen = masks[aic.argmax()] & bool(aic.max()>0)
                    values = factors[1:,c,p,start]
                    if np.isfinite(values).all():
                        mean,sd = values.mean(),values.std(ddof=1)
                        axis.axhspan(mean-sd,mean+sd,color='.3',alpha=.18)
                        axis.axhline(mean,color='.15',lw=.8)
                    axis.axhline(0,color='.6',ls=':',lw=.7)
                    for t,(time,color) in enumerate(zip(times,colors)):
                        ins = np.flatnonzero(valid[t])
                        x = ins-time/2+(t-(len(times)-1)/2)*.15
                        sample = ratio[1:,c,p,start,t,ins]
                        mean,sd = sample.mean(axis=0),sample.std(axis=0,ddof=1)
                        keep = chosen[t,ins]
                        for sel,fill in ((keep,color),(~keep,'none')):
                            axis.errorbar(x[sel],mean[sel],yerr=sd[sel],color=color,fmt='o',
                                          mfc=fill,ms=3,capsize=1.3,lw=.7)
                    axis.set(title=f'{CHANNEL_NAMES[c]} · $n={momentum}$',xlabel='$t_{ins}/a-T/(2a)$')
                    axis.grid(alpha=.18)
                axes[c,0].set_ylabel(rf'$C_3/C_2$ at $z={z[start]:.4f}$ fm')
            fig.legend(handles=[Line2D([],[],marker='o',ls='',color=color,label=f'$T/a={T}$')
                                for T,color in zip(times,colors)],loc='outside lower center',
                       ncols=len(times),frameon=False)
            fig.suptitle(f'{label} · $r_f=0.21227$ fm · direct starting ratios')
            pdf.savefig(fig)
            plt.close(fig)


def main(labels):
    rows,cover,plans,starts=[],[],[],[]
    counts = Counter()
    for label in labels:
        plan,records = load(label)
        plans.append(plan)
        for c,channel in enumerate(CHANNELS):
            mean_plot(plan,records,c)
        for p,n in enumerate(MOMENTA):
            slot = plan['slots'][str(n)]
            dirs = [plan['directions'][int(k.split(':')[1])] for k in slot['keys']]
            cover.append(dict(ensemble=label,n=n,axes=' '.join(dirs),
                              nconf=plan['nconf'],nconf_within_momentum=len(slot['rows']),
                              nboot=NBOOT,tseps=' '.join(map(str,plan['tseps'])),
                              helicity_root_fm=records[0]['z_fm'][records[0]['root_a'][1]],
                              anchor_fm=records[0]['z_fm'][records[0]['anchor_a']]))
            for rec in records:
                for c,channel in enumerate(CHANNELS):
                    start = int(rec['root_a'][c])
                    m = rec['M_bootstrap_mean'][c,p,start]
                    error = rec['M_bootstrap_sd'][c,p,start]
                    starts.append(dict(ensemble=label,channel=channel,n=n,rf_fm=float(rec['rf_fm']),
                        z_a=start,z_fm=rec['z_fm'][start],mean=m,sd=error,
                        snr=abs(m)/error if error>0 else np.nan,
                        status=str(rec['fallback_status'][c,p,start]),
                        replica_fallback=rec['fallback_fraction'][c,p,start]))
                    for j,z in enumerate(rec['z_fm']):
                        status = str(rec['fallback_status'][c,p,j])
                        counts[(label,channel,status)] += 1
                        rows.append(dict(ensemble=label,channel=channel,n=n,rf_fm=float(rec['rf_fm']),
                                         z_a=j,z_fm=z,M_bootstrap_mean=rec['M_bootstrap_mean'][c,p,j],
                                         sd=rec['M_bootstrap_sd'][c,p,j],M_central=rec['M_selected'][c,p,j],
                                         weak=bool(rec['weak_denominator'][0,c,p,j]),status=status,
                                         replica_fallback=rec['fallback_fraction'][c,p,j]))
    starting_signals(plans)
    raw.table(ROOT/'matrix_elements.csv',rows)
    raw.table(ROOT/'matrix_elements_rf0p21227.csv',[r for r in rows if abs(r['rf_fm']-.21227)<2e-6])
    raw.table(ROOT/'coverage.csv',cover)
    raw.table(ROOT/'direct_start_fits.csv',starts)
    raw.store_json(ROOT/'complete.json',dict(
        labels=labels,rows=len(rows),counts={' / '.join(key):count for key,count in counts.items()},
        sha256={str(p.relative_to(ROOT)):raw.sha(p.read_bytes()) for p in
                [*ROOT.glob('*.csv'),*ROOT.glob('plots/*.pdf')]}))
    print('VERIFIED',len(rows),'points',dict(counts),flush=True)


if __name__=='__main__':
    import sys
    main(sys.argv[1:] or LABELS)
