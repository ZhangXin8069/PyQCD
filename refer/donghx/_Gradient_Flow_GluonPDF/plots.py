"""Plot linear zero-flow fits and the P=0 short-distance test."""
import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from run import HBARC, PLOTS, QMIN, SCHEME_LABELS, WINDOWS
from plot import finish, panels, points


def marker(label,shape,color='.3',filled=False):
    return Line2D([],[],ls='',marker=shape,color=color,mfc=color if filled else 'none',label=label)


def plot_zero_fits(path,zero):
    z,tf,P = (zero[k] for k in ('z_fm','tf_fm2','nominal_GeV'))
    values,sd,b,error,Q = (zero[k] for k in ('continuum_matched','continuum_matched_sd',
                                             'parameters','stat_sd','Q'))
    selected = zero['selected_rf']
    clean = zero['upstream_clean']
    t = np.linspace(0,tf.max()*1.04,50)
    handles = [marker('Used in fit','o',filled=True),marker('Used, upstream quality flag','s'),
               marker('Outside fit window','o','.65'),marker('Intercept','D','C0'),
               marker('Intercept with Q < 0.01','^','C0')]
    with PdfPages(path) as pdf:
        for i,p in np.ndindex(len(SCHEME_LABELS),len(P)):
            fig,axes = panels(4,6,(15.8,9.6))
            for j,ax in enumerate(axes.flat[:len(z)]):
                for use,shape,color,filled in ((~selected,'o','.65',False),
                        (selected&clean[:,p,j],'o','.18',True),(selected&~clean[:,p,j],'s','.18',False)):
                    if use.any():
                        points(ax,tf[use]*1e3,values[i,use,p,j],sd[i,use,p,j],color,shape,filled)
                h0,slope = b[i,p,j]
                good = Q[i,p,j]>=QMIN
                ax.plot(t*1e3,h0+slope*t,c='C0',lw=1,ls='-' if good else '--')
                points(ax,0.,h0,error[i,p,j,0],'C0','D' if good else '^',False)
                ax.set_title(f'{z[j]:.2f} fm | Q={Q[i,p,j]:.2g}',fontsize=8)
                ax.tick_params(labelsize=7)
            for ax in axes.flat[len(z):]:
                ax.axis('off')
            axes.flat[-2].legend(handles=handles,loc='center',frameon=False,fontsize=8)
            fig.supxlabel(r'$t_f=r_f^2/8$ [$10^{-3}$ fm$^2$]')
            fig.supylabel('$H_U$')
            finish(pdf,fig,f'06 | Linear zero-flow fits · {SCHEME_LABELS[i]} · $P_z\\simeq {P[p]:g}$ GeV')


def plot_zero_intercepts(path,zero):
    z,P = (zero[k] for k in ('z_fm','nominal_GeV'))
    b,e,Q = (zero[k] for k in ('parameters','stat_sd','Q'))
    fig,axes = panels(2,2,(12,8))
    for p,ax in enumerate(axes.flat):
        for i in range(len(SCHEME_LABELS)):
            good = Q[i,p]>=QMIN
            x = z+(i-1)*.004
            for use,shape in ((good,'o'),(~good,'^')):
                if use.any():
                    points(ax,x[use],b[i,p,use,0],e[i,p,use,0],f'C{i}',shape,False)
        ax.set(title=f'$P_z\\simeq {P[p]:g}$ GeV',xlabel='$|z|$ [fm]',ylabel='$H_U(t_f=0)$')
    with PdfPages(path) as pdf:
        finish(pdf,fig,r'07 | Zero-flow matrix elements · linear, $r_f>0.25$ fm',
               [marker(label,'o',f'C{i}') for i,label in enumerate(SCHEME_LABELS)]+[
                   marker('Q < 0.01','^')])


def plot_mass(path,zero,mass):
    z = zero['z_fm']
    h,sd = (zero[k][:,0] for k in ('parameters','stat_sd'))
    h,sd = h[...,0],sd[...,0]
    short = z<=.4+1e-12
    colors = ('#286890','#aa4d36','#218574')
    with PdfPages(path) as pdf:
        fig,axes = panels(1,3,(14,4.9))
        for i,(ax,color) in enumerate(zip(axes.flat,colors)):
            points(ax,z,h[i],sd[i],color,'o',False)
            ax.axvspan(.15,.40,color=color,alpha=.08)
            ax.axhline(1,color='.4',ls=':',lw=1)
            ax.set(title=SCHEME_LABELS[i],xlabel='$|z|$ [fm]',ylabel='$H_U(t_f=0,P_z=0)$')
        finish(pdf,fig,'08 | P=0 matrix elements and tree-level short-distance reference',
               [marker('Linear zero-flow intercept','o'),Line2D([],[],ls=':',c='.4',label='Tree-level reference')])

        fit_colors = ('#225f8d','#c0742a','#38846c','#88539a')
        for i,color in enumerate(colors):
            fig,axes = panels(1,2,(11.7,4.8))
            ax,slope_ax = axes.flat
            points(ax,z[short],h[i,short],sd[i,short],color,'o')
            ax.axhline(1,color='.5',ls=':',lw=.8)
            slope_ax.fill_between(z[short],mass['eff_p16'][i,short],mass['eff_p84'][i,short],color=color,alpha=.2)
            slope_ax.plot(z[short],mass['effective'][i,short],'o',c=color,ms=3)
            handles = []
            for w,((lo,hi),fit_color) in enumerate(zip(WINDOWS,fit_colors)):
                m,e,q = (mass[k][i,w] for k in ('m_eff','m_sd','Q'))
                if not np.isfinite(m):
                    continue
                x = np.linspace(lo,hi,60)
                alpha = .8 if q>=QMIN else .5
                ax.plot(x,np.exp(-m*x/HBARC),ls='-' if q>=QMIN else '--',color=fit_color,alpha=alpha,lw=1.8)
                slope_ax.hlines(m,lo,hi,linestyles='-' if q>=QMIN else '--',color=fit_color,alpha=alpha)
                handles.append(Line2D([],[],color=fit_color,ls='-' if q>=QMIN else '--',
                    label=f'{lo:.2f}–{hi:.2f} fm  {m:+.3f} ± {e:.3f} GeV  Q={q:.2g}'))
            ax.set(xlabel='$|z|$ [fm]',ylabel='$H_U(t_f=0,P_z=0)$')
            slope_ax.set(xlabel='$|z|$ [fm]',ylabel='$-\\hbar c\\log(H_U)/|z|$ [GeV]')
            ax.set_ylim(bottom=min(.8,h[i,short].min()-.10))
            fig.legend(handles=handles,loc='outside lower center',ncols=2,frameon=False,fontsize=8)
            finish(pdf,fig,f'08 | P=0 tree-level mass test · {SCHEME_LABELS[i]}')


def plot(zero,mass):
    paths = tuple(PLOTS/name for name in ('06_linear_zero_flow_fits.pdf',
                  '07_linear_zero_flow_matrix_elements.pdf','08_P0_effective_mass.pdf'))
    plot_zero_fits(paths[0],zero)
    print('Linear zero-flow fit figures completed.',flush=True)
    plot_zero_intercepts(paths[1],zero)
    plot_mass(paths[2],zero,mass)
    return paths
