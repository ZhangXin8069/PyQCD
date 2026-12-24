"""Common fit-window audit."""
import os,csv
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MPLCONFIGDIR']='/tmp/donghx_C24_adjacent_mpl'
os.environ['XDG_CACHE_HOME']='/tmp/donghx_C24_C2gap_prior_cache'
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
'axes.labelcolor':'#243f50','axes.edgecolor':'#9daeb2','text.color':'#1d3846','xtick.color':'#354f63','ytick.color':'#354f63',
'font.size':10,'mathtext.fontset':'dejavusans','pdf.fonttype':42})
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
def floats(cols):
    return [{k:float(v) for k,v in r.items()} for r in cols]
allrows=floats(read('windows.csv'))
cand=floats(read('candidate_checks.csv'))
times=read('per_T.csv')
points=read('pointwise.csv')
def key(x):return tuple(int(float(x[k])) for k in ['n','Tmin_a','Tmax_a','cut'])
def label(x):return f"{int(x['Tmin_a'])}–{int(x['Tmax_a'])}"
blue,green,brick,amber,grey='#145b92','#007b74','#ac4220','#b06a11','#587083'
names=[r'$T_U$',r'$T_U-S_U$']
ops=['TU','TU_minus_SU']
def title(fig,heading,sub):
    fig.text(.06,.965,heading,fontsize=18,weight='bold',va='top')
    fig.text(.06,.919,sub,fontsize=10,color=grey,va='top')
    fig.text(.962,.96,r'C24P29     /     $r_f=0.30019$ fm',ha='right',fontsize=11,va='top')
def overview():
    fig=plt.figure(figsize=(12.2,9.6))
    title(fig,'Common time windows across all displacements','Two-state fits (A) and adjacent constants (F)    /    One trial window per momentum    /    2,000 paired bootstrap replicas')
    tab=fig.add_axes([.055,.585,.91,.277]);tab.axis('off')
    cols=['n','P [GeV]','T/a','cut','dof A','min Q(A)','min Q(F)','First weak\nTU  /  T−S','Outside A\nlow  /  high']
    vals=[]
    def fmt(x):return '—' if np.isnan(x) else '%.2f'%x
    for x in cand:
        vals.append([int(x['n']),f"{x['Pz_GeV']:.3f}",label(x),int(x['cut']),int(x['dof_A']),f"{x['A_minQ']:.3f}",f"{x['F_minQ']:.3f}",
            f"{x['TU_first_warning']:.0f}  /  {x['TS_first_warning']:.0f}",fmt(x['earlier_p90_abs_pred_pull'])+'  /  '+fmt(x['later_p90_abs_pred_pull'])])
    t=tab.table(cellText=vals,colLabels=cols,colWidths=[.05,.095,.095,.07,.09,.115,.115,.145,.16],bbox=[0,0,1,1],cellLoc='center')
    t.auto_set_font_size(False);t.set_fontsize(10.7)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#1c4358' if not i else ('#eaf1f4' if i%2 else '#f7f9fb'))
        if i==0:cell.set_text_props(color='white',weight='bold')
        if i and j in (2,3):cell.set_text_props(color=green,weight='bold')
    fig.text(.057,.552,'First weak gives the first z/a affected by a weak denominator. Outside A shows the 90th percentile of absolute paired prediction pulls',fontsize=10)
    fig.text(.057,.528,'at the nearest earlier and later time. A dash indicates unavailable data at this cut. These diagnostics do not establish a plateau.',fontsize=10)
    for io,op in enumerate(ops):
        ax=fig.add_axes([.082+.47*io,.116,.395,.318])
        for x,c in zip(cand,[blue,green,amber,brick,'#815495']):
            rr=[r for r in times if r['operator']==op and int(r['n'])==x['n'] and r['cut']=='3']
            xx=np.array([int(r['T_a']) for r in rr]); yy=np.array([float(r['min_local_ratio_SNR']) for r in rr])
            ax.semilogy(xx,yy,'o-',color=c,ms=4,lw=1.4,label='n = %d'%x['n'])
        ax.axhspan(.14,3,color='#fae7dc',zorder=-1)
        ax.axhline(3,color=brick,lw=.9,ls='--')
        ax.set_ylim(.16,100);ax.set_xticks(range(6,15));ax.set_xlabel(r'$T/a$')
        ax.set_title(names[io]+'     /     First denominator, cut 3',loc='left',fontsize=12,weight='bold')
        ax.set_ylabel('Minimum local ratio SNR')
        ax.grid(axis='y',alpha=.23)
        if not io:ax.legend(frameon=False,ncol=2,fontsize=9,loc='lower left')
    fig.text(.06,.028,'The lower panels use cut 3 at all momenta for a controlled comparison. The shaded region indicates an SNR below 3.',fontsize=9.8,color=grey)
    return fig
def trial(x):
    n,l,h,c=key(x)
    fig,axs=plt.subplots(3,2,figsize=(12.5,10.8))
    fig.subplots_adjust(left=.083,right=.967,top=.82,bottom=.092,hspace=.48,wspace=.22)
    title(fig,fr'$n_z={n}$     /     $P_z={x["Pz_GeV"]:.3f}$ GeV     /     T/a = {l}–{h}, cut {c}',
      'Trial and one-step endpoint changes    /    Same time and insertion cuts for both operators and all z    /    Intervals include both endpoints')
    p={key(r) for r in points}
    opts=[((n,l,h,c),'Trial',blue,'o'),((n,l+1,h,c),'Remove first',green,'s'),((n,l,h-1,c),'Remove last',amber,'D'),
          ((n,l-1,h,c),'Add earlier','#895692','^'),((n,l,h+1,c),'Add later',brick,'v')]
    opts=[z for z in opts if z[0] in p]
    zz=np.arange(12)
    for io,op in enumerate(ops):
        a,b,w=axs[:,io]
        for k,(k1,txt,color,sym) in enumerate(opts):
            rr=[r for r in points if key(r)==k1 and r['operator']==op]
            xx=zz+.09*(k-(len(opts)-1)/2)
            y=np.array([float(r['A']) for r in rr]); err=np.array([float(r['A_sd']) for r in rr])
            a.errorbar(xx,y,yerr=err,fmt=sym,ms=4,capsize=1.6,color=color,label=f'{txt}   {k1[1]}–{k1[2]}',lw=1)
        a.set_title(names[io]+r'     /     Two-state amplitude',loc='left',fontsize=11.5)
        a.set_ylabel(r'$M_A$')
        rr=[r for r in points if key(r)==key(x) and r['operator']==op]
        get=lambda field: np.array([float(r[field]) for r in rr])
        first=int(x['TU_first_warning' if io==0 else 'TS_first_warning'])
        for ax in [b,w]:ax.axvspan(first-.5,11.4,fc='#fff1cd',zorder=-2)
        b.errorbar(zz[1:],get('diff_B_minus_A')[1:],yerr=np.abs(get('diff_B_minus_A')[1:]/get('paired_pull')[1:]),fmt='o',color=green,ms=4,capsize=2)
        b.set_title('Reconstructed adjacent result minus two-state result',loc='left',fontsize=10.5)
        for ax in (a,b):
            ax.axhline(0,color='#8b9da7',lw=.8,zorder=0)
            ax.grid(axis='y',alpha=.23)
            ax.set_xticks(range(0,12,2));ax.set_xlim(-.35,11.35)
        b.set_ylabel(r'$M_B-M_A$')
        w.semilogy(zz-.07,get('A_Q'),'o',color=blue,label='Two-state Q',ms=5)
        w.semilogy(zz+.07,get('F_Q'),'s',color=green,label='Adjacent step Q',ms=4)
        w.set_ylim(.005,1.4)
        w.axhline(.05,color=grey,lw=.8,ls='--');w.axhline(.01,color=brick,lw=.8,ls='--')
        w.legend(frameon=False,loc='lower right',fontsize=9,ncol=2)
        w.set_ylabel('Nominal Q');w.set_xlabel(r'$z/a$');w.set_xticks(range(12));w.set_xlim(-.35,11.35)
        w.set_title('Data residuals for the trial window',loc='left',fontsize=10.5)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.899),frameon=False,ncol=len(opts),fontsize=9.3)
    fig.text(.06,.021,'Shading marks a weak denominator on the adjacent path. The shared origin has zero difference. A missing variation has insufficient data at this cut.',fontsize=9.5,color=grey)
    return fig
def scan(n,cuts):
    rr=[r for r in allrows if r['n']==n and r['cut'] in cuts]
    metrics=[('A_low01','A low Q',6),('F_low01','F low Q',6),('TU_first_warning','First weak\nTU',11),('TS_first_warning','First weak\nT−S',11),
     ('A_drop_first_p90_shift_SD','Remove first\nshift / SD',2),('A_drop_last_p90_shift_SD','Remove last\nshift / SD',2),
     ('earlier_p90_abs_pred_pull','Earlier\npull',3),('later_p90_abs_pred_pull','Later\npull',3)]
    fig=plt.figure(figsize=(12.5,10.4))
    title(fig,f'Window scan     /     n = {n}     /     cut '+', '.join(map(str,cuts)),'A low Q counts two-state fits out of 24. F low Q counts adjacent steps out of 22. Both columns use Q < 0.01.')
    ax=fig.add_axes([.18,.112,.78,.705])
    cm=LinearSegmentedColormap.from_list('risk',['#e3f4f0','#fff4cf','#f2ac91'])
    ax.set_xlim(-.5,len(metrics)-.5);ax.set_ylim(len(rr)-.5,-.5)
    ax.set_xticks(np.arange(len(metrics)),[v[1] for v in metrics],fontsize=10)
    ax.set_yticks(np.arange(len(rr)),[f"c{int(r['cut'])}      {label(r)}"+('  *' if r['candidate'] else '   ') for r in rr],fontsize=10)
    ax.xaxis.tick_top();ax.tick_params(length=0,pad=7)
    for sp in ax.spines.values():sp.set_visible(False)
    for i,r in enumerate(rr):
        for j,(k,_,mx) in enumerate(metrics):
            x=r[k]
            val=1-(x-1)/mx if j in [2,3] else x/mx
            color=cm(float(np.clip(val,0,1))) if np.isfinite(x) else '#f0f2f5'
            ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=color,edgecolor='white',lw=1.6))
            ax.text(j,i,('%.0f'%x if j<4 else '%.2f'%x) if np.isfinite(x) else '—',ha='center',va='center')
        if r['candidate']:ax.add_patch(Rectangle((-.5,i-.5),8,1,fill=False,ec=blue,lw=1.8,zorder=4))
    ax.text(-.72,-.93,'Cut      T/a',ha='right',va='bottom',weight='bold')
    fig.text(.06,.063,'* Trial window. First weak gives the first affected z/a. Endpoint and prediction columns show the 90th percentile of absolute shifts or pulls.',fontsize=9.5)
    fig.text(.06,.037,'Warmer cells highlight more warnings, earlier onset or larger variation. Grey cells lack enough observations for that check.',fontsize=9.5,color=grey)
    return fig
def main():
    for title_,figs in [('common_windows',[overview()]+[trial(x) for x in cand]),('all_windows',[scan(0,[c]) for c in (2,3,4)]+[scan(n,[2,3]) for n in (3,4,5,6)])]:
        with PdfPages(root/(title_+'.pdf')) as pdf:
            for fig in figs:pdf.savefig(fig);plt.close(fig)
        print(title_,len(figs))
if __name__=='__main__':main()

