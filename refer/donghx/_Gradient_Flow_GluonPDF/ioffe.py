"""Finite-range Fourier and model tail sensitivity of the TU/TH diagnostics."""
from itertools import product

from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze import ROOT, CHANNELS, HBARC, QMIN, write_table, extrapolate
from plot import PLOTS, finish, panels, plt, Line2D


def trapezoid_weights(x):
    dx = np.diff(x)/2
    return np.r_[dx,0]+np.r_[0,dx]


def tail_diagnostics(lam, y, independent, momentum, channel):
    rows, candidates = [], []
    z = lam*HBARC/momentum
    for z_min,power,decay in product((.60,.70,.80),(0,1,2),(2.,4.,8.)):
        use = z>=z_min-1e-12
        origin = lam[use][0]
        shape = (lam[use]/origin)**(-power)*np.exp(-(lam[use]-origin)/decay)
        # Fitting y/shape to a constant keeps the same original GLS likelihood.
        parts = independent[:,:,use]/shape
        cov = sum(np.cov(part,rowvar=False,ddof=1) for part in parts)
        fitted = extrapolate(lam[use],y[use]/shape,cov,0)
        if fitted is None:
            continue
        amplitude,sd,weight,ch,dof,Q = fitted
        delta = np.sum((weight[0]/shape)[None,None,:]*independent[:,:,use],axis=-1)
        rows.append(dict(channel=channel,p_GeV=momentum,z_start_fm=z_min,lambda_start=origin,
            power=power,decay_lambda=decay,amplitude=amplitude[0],sd=sd[0],chi2=ch,dof=dof,Q=Q,
            n_points=int(use.sum()),AIC=ch+2+2*(len(lam)-use.sum())))
        candidates.append((rows[-1],delta,use))
    passing = [case for case in candidates if case[0]['Q']>=QMIN]
    best = min(passing,key=lambda item:item[0]['AIC']) if passing else None
    for row in rows:
        row['selected_diagnostic'] = best is not None and row is best[0]
    return rows,best


def mean_sd(linear_weights, y, independent):
    value = linear_weights@y
    errors = [np.var(x@linear_weights.T,axis=0,ddof=1) for x in independent]
    return value,np.sqrt(sum(errors))


def main():
    with np.load(ROOT/'zero_flow.npz') as zero, np.load(ROOT/'continuum.npz') as continuum:
        z,P = zero['z_fm'],zero['nominal_GeV']
        y = zero['parameters'][1,0,...,0]
        sd = zero['stat_sd'][1,0,...,0]
        weight = zero['intercept_weight_on_line'][1,0]
        samples = continuum['ensemble_flow_contributions']
        independent = np.einsum('ebfcpz,cpzf->ebcpz',samples,weight)
    np.testing.assert_allclose(independent.var(axis=1,ddof=1).sum(axis=0),sd**2,rtol=1e-10)
    x = np.linspace(0,2.,201)
    result,rows,tail_rows = {},[],[]
    with PdfPages(PLOTS/'ioffe_time_and_tail.pdf') as io_pdf, PdfPages(PLOTS/'fourier_diagnostics.pdf') as f_pdf:
        fig,axes = panels(2,3,(12.5,6.3))
        ffig,faxes = panels(2,3,(12.5,6.3))
        for c,channel in enumerate(CHANNELS):
            kernel = np.cos if c==0 else np.sin
            for p in range(1,len(P)):
                lam = z*P[p]/HBARC
                ax,fax = axes[c,p-1],faxes[c,p-1]
                signal,parts = y[c,p],independent[:,:,c,p]
                ax.errorbar(lam,signal,yerr=sd[c,p],fmt='o',mfc='none',color='.25',ms=3,capsize=1.8)
                table,best = tail_diagnostics(lam,signal,parts,P[p],channel)
                tail_rows.extend(table)
                branches = []
                for zmax in (.70,.90,1.15):
                    use = z<=zmax+1e-12
                    native = lam[use]
                    w = kernel(x[:,None]*native)*trapezoid_weights(native)/np.pi
                    values,err = mean_sd(w,signal[use],parts[:,:,use])
                    branches.append((f'z_max={zmax:.2f} fm',values,err))
                if best:
                    row,part_amplitude,use = best
                    tail = np.linspace(lam[-1],lam[-1]+20*row['decay_lambda'],1601)
                    model = lambda t:(t/row['lambda_start'])**(-row['power'])*np.exp(-(t-row['lambda_start'])/row['decay_lambda'])
                    show = np.linspace(lam[use][0],lam[-1]+3,101)
                    ax.plot(show,row['amplitude']*model(show),c='C3',ls='--',lw=1)
                    ax.fill_between(show,(row['amplitude']-row['sd'])*model(show),
                                    (row['amplitude']+row['sd'])*model(show),color='C3',alpha=.16)
                    # Only join at the last measured point. The lower limit stays at the first one.
                    native_w = kernel(x[:,None]*lam)*trapezoid_weights(lam)/np.pi
                    tail_w = (kernel(x[:,None]*tail)*model(tail)*trapezoid_weights(tail)).sum(axis=1)/np.pi
                    values = native_w@signal+row['amplitude']*tail_w
                    shift = parts@native_w.T+part_amplitude[:,:,None]*tail_w
                    branches.append(('With model tail',values,np.sqrt(shift.var(axis=1,ddof=1).sum(axis=0))))
                for i,(branch,values,err) in enumerate(branches):
                    fax.plot(x,values,c=f'C{i}',lw=1)
                    fax.fill_between(x,values-err,values+err,color=f'C{i}',alpha=.13)
                    for j,val in enumerate(x):
                        rows.append(dict(channel=channel,p_GeV=P[p],branch=branch,x=val,value=values[j],stat_sd=err[j]))
                    result[f'{channel}_p{p}_branch{i}'] = np.stack((values,err))
                ax.set(xlabel=r'$\lambda$',title=f'{channel} · {P[p]:g} GeV')
                fax.set(xlabel='$x$',title=f'{channel} · {P[p]:g} GeV')
            axes[c,0].set_ylabel('Zero-flow $M/a$ [fm$^{-1}$]')
            faxes[c,0].set_ylabel('Fourier integral [fm$^{-1}$]')
        finish(io_pdf,fig,'NLO zero-flow Ioffe-time amplitudes · dashed curve is the diagnostic tail fit')
        finish(f_pdf,ffig,'Finite-interval transforms · TU cosine and TH sine',
               [Line2D([],[],color=f'C{i}',label=lab) for i,lab in enumerate((
                    r'$z_{\rm max}=0.70$ fm',r'$z_{\rm max}=0.90$ fm',r'$z_{\rm max}=1.15$ fm','With model tail'))])
    write_table(ROOT/'ioffe_tail_fits.csv',tail_rows)
    write_table(ROOT/'fourier_diagnostics.csv',rows)
    np.savez_compressed(ROOT/'fourier_diagnostics.npz',x=x,**result)
    print('Fourier windows and diagnostic tail candidates',len(rows),len(tail_rows))


if __name__=='__main__':
    main()
