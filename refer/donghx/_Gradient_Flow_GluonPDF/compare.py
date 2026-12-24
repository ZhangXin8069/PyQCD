"""Paired all-z Gaussian vs Gaussian root with scalar adjacent GLS, C24P29."""
from fill_rest import root, rfile, ffile, g, p, sha, check, plan, a, Path, json, np, sys
import csv
old=root.parent/'gluon_gf_TU_TS_five_ensembles_anchor050_AIC_20261220'/'code'
sys.path.insert(0,str(old))
from constant_fit import constant,CovarianceMoments,SETTINGS
sys.path.pop(0)
assert SETTINGS==dict(svdcut=1.e-8,q_min=1.e-6,chi2_dof_max=1000.,min_finite_boot_fraction=.90)
res=root/'results'
ins=root/'inputs'
def load_checked(path,receipt):
    verify=json.loads(receipt.read_text())
    for file,h in verify['inputs'].items():check(Path(file),h)
    with np.load(check(path,verify['sha256'])) as src:return dict(src)
def save_table(name,rows):
    with (res/name).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def sd(x):return x[1:].std(ddof=1)
def pull(x):return x[0]/sd(x) if sd(x)>0 else np.nan
def encode(x):return ';'.join(map(str,x))
def main():
    extra=load_checked(res/'rest_nonlocal_gaussian.npz',res/'rest_receipt.json')
    loc=load_checked(ins/'z0_on_nonlocal_grid.npz',ins/'local_receipt.json')
    check(ins/'input_manifest.json',sha(plan))
    for sample in p['mode_inputs']:check(ins/Path(sample['bootstrap']).name,sample['bootstrap_sha256'])
    with np.load(rfile) as src: ratios=dict(src)
    with np.load(ffile) as src:
        j=list(src['methods']).index('C2_Gaussian_prior')
        pars={k:src[k][j].copy() for k in ['parameters','quality_accepted','chi2_data','prior_penalty','Q','converged','lower_hit','upper_hit']}
        meta={k:src[k] for k in ['operators','modes','z_a','prior_c2_gap','prior_c2_gap_sd','prior_summary','parameter_names','flow_index','rf_fm']}
    ops,ns,zs=meta['operators'],meta['modes'],meta['z_a']
    for k in ['z_a','operators']:np.testing.assert_array_equal(meta[k],p[k])
    np.testing.assert_array_equal(ns,[m['n'] for m in p['mode_inputs']])
    np.testing.assert_array_equal(zs,np.arange(12))
    assert p['nboot']==2000 and float(meta['rf_fm'])==p['points'][8]['rf_fm']
    assert np.isfinite(pars['parameters'][...,0,0]).sum()==98
    for i in range(2):
        for z in zs[1:]:
            for k in pars:
                field={'quality_accepted':'quality','Q':'q_values'}.get(k,k)
                pars[k][i,0,z]=extra[f'n0_o{i}_z{z}_'+field]
    A=pars['parameters'][...,0]
    qa=pars['quality_accepted']
    assert np.isfinite(A).all()
    shape=A.shape
    assert shape==(2,5,12,2001)
    B=np.empty_like(A)
    qB=np.empty_like(qa)
    V=B.copy()
    fac=np.full_like(B,np.nan)
    fq=fac.copy()
    fc=fac.copy()
    passed=np.zeros_like(qa)
    weak=np.zeros(shape[:-1],bool)
    sep=np.zeros(shape[:-1],int)
    dof=np.zeros(shape[:-1],int)
    g_rank=dof.copy()
    pz=2*np.pi*g.HBARC*ns/(a*p['ls'])
    edges,rows,variants,signals=[],[],[],{}
    c2=json.loads(str(meta['prior_summary']))
    for io,op in enumerate(ops):
        for ip,n in enumerate(ns):
            d=p['mode_inputs'][ip]
            tag=f'n{n}_o{io}_z'
            key=tag+'0'
            q=loc[key+'_coords']
            q0=np.rint(ratios[key+'_coords']*g.HBARC/a).astype(int)
            common=np.array([tuple(v) in set(map(tuple,q0)) for v in q])
            assert common.sum()==6
            data=np.stack([loc[key]]+[ratios[tag+str(z)] for z in zs[1:]])
            raw=data[0].copy()
            for j in zs:
                ix=(io,ip,j)
                k=tag+str(j)
                x=A[ix]
                base=dict(operator=op,n=n,Pz_GeV=pz[ip],z_a=j,z_fm=a*j,nconf=d['nconf'],ndir=d['ndir'])
                w=g.spectrum.whiten(ratios[k][1:])
                g_rank[ix]=w['cov_rank']
                gdof=w['cov_rank']-4
                assert gdof>0
                if j==0:
                    B[ix]=x
                    V[ix]=x
                    qB[ix]=qa[ix]
                    weak_here=False
                else:
                    prev=(io,ip,j-1)
                    parent=data[j-1]
                    assert np.all(parent!=0)
                    ratio=data[j]/parent
                    raw*=ratio
                    np.testing.assert_allclose(raw,data[j],atol=5e-13,rtol=5e-12)
                    r=parent[1:]
                    q01,q50=np.quantile(abs(r),[.01,.5],axis=0)
                    snr=abs(r.mean(0))/r.std(0,ddof=1)
                    flip=(np.sign(r)!=np.sign(parent[0])).mean(0)
                    warn=(snr<3)|(q01<.05*q50)
                    weak_here=bool(warn.any())
                    mom=CovarianceMoments(ratio[1:])
                    mask=np.ones(len(q),bool)
                    fit=constant(ratio,mom,mask,d['nconf'])
                    assert fit['status']=='fitted' and np.isfinite(fit['value']).all()
                    fw=g.spectrum.whiten(ratio[1:])
                    W=fw['W']
                    T=W.sum(axis=1)
                    weights=(T@W)/(T@T)
                    np.testing.assert_allclose(fit['value'],ratio@weights,atol=1.e-8,rtol=1.e-7)
                    np.testing.assert_allclose(weights.sum(),1.,atol=1e-9)
                    for fld,v in dict(coords=q,central=ratio[0],sd=ratio[1:].std(0,ddof=1),
                                      covariance=np.cov(ratio[1:],rowvar=False),weights=weights,
                                      eigenvalues=fit['eigenvalues'],regularized=fit['regularized'],
                                      SNR=snr,flip=flip,q01_over_median=q01/q50,weak=warn).items():
                        signals[k+'_'+fld]=v
                    f=fit['value']
                    fac[ix],fq[ix],fc[ix],passed[ix]=f,fit['q'],fit['chi2'],fit['quality']
                    dof[ix]=fit['dof']
                    B[ix]=B[prev]*f
                    qB[ix]=qB[prev]&passed[ix]
                    weak[ix]=weak[prev] or weak_here
                    sep[ix]=sep[prev] or (j if weak_here else 0)
                    if j==1:
                        alt=constant(ratio,mom,common,d['nconf'])
                        V[ix]=V[prev]*alt['value']
                        signals[k+'_intersection_factors']=alt['value']
                        signals[k+'_intersection_mask']=common
                        variants.append(dict(**base,full_n=len(q),full_factor=f[0],full_sd=sd(f),full_Q=fq[ix][0],
                            overlap_n=common.sum(),overlap_factor=alt['value'][0],overlap_sd=alt['sd'],overlap_Q=alt['q'][0],
                            full_M=B[ix][0],overlap_M=V[ix][0],overlap_minus_full=V[ix][0]-B[ix][0],
                            paired_sd=sd(V[ix]-B[ix]),paired_pull=pull(V[ix]-B[ix])))
                    else:V[ix]=V[prev]*f
                    edges.append(dict(**base,parent_z_a=j-1,cut=2,T_a=encode(np.unique(q[:,0])),observations=len(q),
                                      factor=f[0],sd=sd(f),bootstrap_mean=f[1:].mean(),median=np.median(f[1:]),
                                      chi2=fc[ix][0],dof=dof[ix],chi2_dof=fc[ix][0]/dof[ix],Q=fq[ix][0],rank=fit['rank'],
                                      Q_pass=int(passed[ix][0]),bootstrap_pass=passed[ix][1:].mean(),finite_fraction=np.isfinite(f[1:]).mean(),
                                      shrink=fit['shrinkage'],condition=fit['condition'],min_snr=snr.min(),
                                      min_q01_over_median=(q01/q50).min(),max_flip_fraction=flip.max(),
                                      weak_here=int(weak_here),weak_path=int(weak[ix]),fallback=int(not passed[ix][0])))
                y=B[ix]
                delta=y-x
                r0=np.corrcoef(x[1:],y[1:])[0,1]
                ab=bool(qB[ix][0] and qa[ix][0])
                row=dict(**base,A=x[0],sd_A=sd(x),B=y[0],sd_B=sd(y),sd_B_over_A=sd(y)/sd(x),
                         mean_A=x[1:].mean(),mean_B=y[1:].mean(),B_p16=np.quantile(y[1:],.16),B_p84=np.quantile(y[1:],.84),
                         B_minus_A=delta[0],paired_sd=sd(delta),paired_pull=pull(delta),corr=r0,abs_spread=abs(delta[0]),
                         A_data_chi2=pars['chi2_data'][ix][0],A_dof=gdof,A_Q=pars['Q'][ix][0],
                         A_prior_chi2=pars['prior_penalty'][ix][0],gap_GeV=pars['parameters'][ix][0,3],
                         C2_Q=c2[str(n)]['Q'],C2_boot_pass=c2[str(n)]['quality_fraction'],
                         A_pass=int(qa[ix][0]),B_step_pass=int(passed[ix][0] if j else qa[ix][0]),B_path_pass=int(qB[ix][0]),
                         A_boot_pass=qa[ix][1:].mean(),B_boot_path_pass=qB[ix][1:].mean(),weak_here=int(weak_here),
                         weak_path=int(weak[ix]),first_weak_z_a=sep[ix],both_pass=int(ab),both_pass_strong_den=int(ab and not weak[ix]),
                         B_first_overlap=V[ix][0],B_first_overlap_sd=sd(V[ix]),B_intersection_shift=V[ix][0]-y[0])
                rows.append(row)
            np.testing.assert_allclose(B[io,ip,1:],A[io,ip,0]*np.cumprod(fac[io,ip,1:],axis=0),rtol=1e-12,atol=1e-12)
    assert np.isfinite(B).all()
    np.testing.assert_array_equal(A[:,:,0],B[:,:,0])
    save_table('pointwise.csv',rows)
    save_table('adjacent_fits.csv',edges)
    save_table('first_edge_check.csv',variants)
    np.savez_compressed(res/'signals.npz',**signals)
    np.savez_compressed(res/'gaussian.npz',**pars,**meta,cov_rank=g_rank)
    M=np.stack([A,B]).transpose(0,4,1,2,3)
    ok=np.stack([qa,qB]).transpose(0,4,1,2,3)
    np.savez_compressed(res/'matrix.npz',**meta,methods=['Gaussian_1sigma','Gaussian_root_adjacent_constant'],
        Pz_GeV=pz,z_fm=zs*a,a_fm=a,local_normalization=False,bootstrap_id=np.arange(2000),
        M_selected=M[:,0],M_boot_selected=M[:,1:],M_quality=np.where(ok[:,0],M[:,0],np.nan),
        M_boot_quality=np.where(ok[:,1:],M[:,1:],np.nan),statistical_error=M[:,1:].std(axis=1,ddof=1),
        quality_accepted=ok[:,0],quality_boot=ok[:,1:],selected_available=np.isfinite(M),
        fallback_used=~ok,fallback_fraction=(~ok[:,1:]).mean(axis=1),fallback_candidate_index=np.where(ok,-1,0),
        fallback_status=np.where(ok,'accepted','finite_full_window_failed_gate_or_parent'),
        candidate_statistical_error=M[:,1:].std(axis=1,ddof=1),weak_den_path=weak,
        paired_B_minus_A=M[1]-M[0],factor=fac,factor_chi2=fc,factor_Q=fq,factor_pass=passed,factor_dof=dof,
        B_first_intersection=V,nconf=[d['nconf'] for d in p['mode_inputs']])
    summary=[]
    for op in list(ops)+['both']:
        for n in list(ns)+['all']:
            rr=[r for r in rows if r['z_a'] and (r['operator']==op or op=='both') and (r['n']==n or n=='all')]
            for subset in ['all','both_pass','both_pass_strong_den']:
                ss=[r for r in rr if subset=='all' or r[subset]]
                def col(k):return np.array([r[k] for r in ss])
                def median(k):return np.median(abs(col(k))) if ss else np.nan
                summary.append(dict(operator=op,n=n,subset=subset,N=len(ss),A_pass=int(sum(col('A_pass'))),B_step_pass=int(sum(col('B_step_pass'))),
                        B_path_pass=int(sum(col('B_path_pass'))),weak_path=int(sum(col('weak_path'))),B_smaller_SD=int(sum(col('sd_B_over_A')<1)),
                        median_sd_B_over_A=median('sd_B_over_A'),median_abs_pull=median('paired_pull'),median_abs_shift=median('B_minus_A'),
                        abs_pull_gt2=int(sum(abs(col('paired_pull'))>2)),abs_pull_gt3=int(sum(abs(col('paired_pull'))>3))))
    save_table('summary.csv',summary)
    print('Final summaries',summary[-3:])
    print('Max first-step sensitivity',max(abs(r['paired_pull']) for r in variants))
if __name__=='__main__':main()
