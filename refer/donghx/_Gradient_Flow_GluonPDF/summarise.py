"""Summarise an exploratory common-window scan without window averaging."""
from rebuild import *
from scipy.special import gammaincc
import csv
def save(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def ident(w):return w['lo'],w['hi'],w['cut']
def deviation(d):
    s=d[...,1:].std(axis=-1,ddof=1)
    return np.divide(d[...,0],s,out=np.full_like(s,np.nan),where=s>0)
def percentile(x,q):
    xx=x[np.isfinite(x)]
    return float(np.quantile(xx,q)) if len(xx) else np.nan
def first(w):
    return np.where(np.r_[w,True])[0][0]+1
def assemble():
    candidates={0:(10,13,4),3:(7,10,3),4:(6,10,3),5:(6,9,3),6:(6,8,2)}
    p=load(old/'inputs/input_manifest.json')
    unit=p['a_fm']/reg.HBARC
    points,table,c2info,held,changes=[],[],[],[],[]
    for ip,sample in enumerate(p['mode_inputs']):
        n=sample['n']
        with np.load(root/f'window_n{n}.npz') as f:
            wn=json.loads(str(f['windows']))
            aa=f['A'];ff=f['Bfac'];risk=f['risk']
            gap=f['prior_center'];info=f['info_A'];ib=f['info_B']
        with np.load(root/'matched_ratios.npz') as mat:
            co=mat[f'n{n}_coords']
            R=mat[f'n{n}_R']
            den=mat[f'n{n}_den']
            dirden=mat[f'n{n}_dir_den']
        with np.load(joint/f'results/C24P29/spectrum_n{n}.npz') as sp:
            prm=sp['parameters'];r=prm[:,1]/prm[:,0]
            tref=sp['t_a'][0]
            np.testing.assert_array_equal(prm[:,3],gap)
            cq=float(sp['Q'][0])
        for t in np.unique(co[:,0]):
            mask=co[:,0]==t
            d=den[:,mask][:,0]
            dd=dirden[:,:,mask][:,:,0]
            for cut in [2,3,4]:
                include=mask&(co[:,1]>=cut)
                if not include.any():continue
                for io,op in enumerate(p['operators']):
                    ru=R[io,0][:,include]
                    snr=abs(ru[1:].mean(0))/ru[1:].std(axis=0,ddof=1)
                    flip=(np.sign(ru[1:])!=np.sign(ru[0])).mean(0)
                    c2info.append(dict(n=n,operator=op,T_a=t,T_fm=t*.105,cut=cut,N_u=include.sum(),C2_Q=cq,
                        C2_pooled_SNR=d[0]/d[1:].std(ddof=1),C2_min_direction_SNR=(dd[:,0]/dd[:,1:].std(1,ddof=1)).min(),
                        C2_max_direction_flip=(dd[:,1:]<0).mean(1).max(),min_local_ratio_SNR=snr.min(),max_local_ratio_flip=flip.max()))
        keys=list(map(ident,wn))
        A=aa[...,0]
        B=np.concatenate([A[:,:,:1,:],A[:,:,:1,:]*np.cumprod(ff[:,:,:,:,0],axis=2)],axis=2)
        assert np.isfinite(A).all() and np.isfinite(B).all() and (info[...,0]==4).all()
        weak=(risk[...,0]<3)|(risk[...,1]<.05)
        path=np.concatenate([np.zeros_like(weak[:,:,:1]),np.maximum.accumulate(weak,axis=2)],axis=2)
        for iw,w in enumerate(wn):
            l,h,c=ident(w)
            ob=w['nobs']
            assert (info[iw,:,:,1]==ob).all()
            D=aa[iw,:,:,:,4]
            F=ff[iw,:,:,:,1]
            qa=gammaincc((ob-4)/2,D/2)
            qf=gammaincc((ob-1)/2,F/2)
            qb=np.minimum.accumulate(np.concatenate([qa[:,:1],qf],1),axis=1)
            q=qa[:,:,0]
            v=qf[:,:,0]
            a,b=A[iw],B[iw]
            s=a[:,:,1:].std(-1,ddof=1)
            sb=b[:,:,1:].std(-1,ddof=1)
            mode=dict(n=n,Pz_GeV=2*np.pi*reg.HBARC*n/(.105*24),Tmin_a=l,Tmax_a=h,cut=c)
            row=dict(**mode,Tmin_fm=l*.105,Tmax_fm=h*.105,N_T=h-l+1,nobs=ob,dof_A=ob-4,dof_F=ob-1,
                     candidate=int((l,h,c)==candidates[n]),A_low01=int((q<.01).sum()),A_low05=int((q<.05).sum()),
                     F_low01=int((v<.01).sum()),F_low05=int((v<.05).sum()),A_minQ=q.min(),F_minQ=v.min(),
                     TU_first_warning=first(weak[iw,1]),TS_first_warning=first(weak[iw,0]),B_clear=int((~path[iw,:,1:]).sum()),
                     C2_Q=cq,condition_max=info[iw,:,:,3].max(),boundary_A=int(((aa[iw,...,3]<.1001)|(aa[iw,...,3]>2.9999)).sum()))
            method=deviation(b-a)
            clear=(~path[iw])&np.isfinite(method)
            row.update(method_max_pull_on_clear=percentile(abs(method[clear]),1),method_gt2_on_clear=(abs(method[clear])>2).sum())
            # Predict same-cut insertion signals at the nearest T outside each window.
            for tag,t in [('earlier',l-1),('later',h+1)]:
                mask=(co[:,0]==t)&(co[:,1]>=c)
                if not mask.any():
                    row[tag+'_p90_abs_pred_pull']=np.nan
                    row[tag+'_max_abs_pred_pull']=np.nan
                    continue
                u=co[mask,1]
                m,bt,d,g=[aa[iw,...,i,None] for i in range(4)]
                pred=(m+bt*(np.exp(-g*u*unit)+np.exp(-g*(t-u)*unit))+d*np.exp(-g*t*unit))/(1+r[:,None]*np.exp(-gap[:,None]*(t-tref)*unit))
                obs=R[:,:,:,mask]
                assert obs.shape==pred.shape
                dpull=deviation((obs-pred).transpose(0,1,3,2))
                row[tag+'_p90_abs_pred_pull']=percentile(abs(dpull),.9)
                row[tag+'_max_abs_pred_pull']=percentile(abs(dpull),1)
                for io,op in enumerate(p['operators']):
                    for z in range(12):
                        for ix,ui in enumerate(u):
                            held.append(dict(**mode,operator=op,z_a=z,test=tag,T_a=t,u_a=ui,
                                signal=obs[io,z,0,ix],pred=pred[io,z,0,ix],pull=dpull[io,z,ix]))
            for label,k in [('drop_first',(l+1,h,c)),('drop_last',(l,h-1,c)),('add_first',(l-1,h,c)),
                              ('add_last',(l,h+1,c)),('cut_down',(l,h,c-1)),('cut_up',(l,h,c+1))]:
                valid=k in keys
                for methodname in ['A','B']:
                    prefix=methodname+'_'+label
                    if not valid:
                        row[prefix+'_p90_shift_SD']=row[prefix+'_p90_paired_pull']=np.nan
                        continue
                    idx=keys.index(k)
                    arr,sd=(A,s) if methodname=='A' else (B,sb)
                    good=np.ones((2,12),bool) if methodname=='A' else (~path[iw])&(~path[idx])
                    if methodname=='B':good[:,0]=False
                    dr=arr[idx]-arr[iw]
                    shift=dr[:,:,0]/sd
                    pull=deviation(dr)
                    row[prefix+'_p90_shift_SD']=percentile(abs(shift[good]),.9)
                    row[prefix+'_p90_paired_pull']=percentile(abs(pull[good]),.9)
                    for io,op in enumerate(p['operators']):
                        for z in range(12):
                            changes.append(dict(**mode,operator=op,z_a=z,change=label,method=methodname,
                                comparable=int(good[io,z]),delta=dr[io,z,0],sd_delta=dr[io,z,1:].std(ddof=1),
                                delta_over_ref_sd=shift[io,z],paired_pull=pull[io,z]))
            for io,op in enumerate(p['operators']):
                for z in range(12):
                    ix=io,z
                    i=z-1
                    points.append(dict(**mode,operator=op,z_a=z,z_fm=z*.105,A=a[io,z,0],A_sd=s[ix],B=b[io,z,0],B_sd=sb[ix],
                        diff_B_minus_A=b[io,z,0]-a[io,z,0],paired_pull=method[ix],A_Q=q[ix],A_chi2_dof=D[io,z,0]/(ob-4),
                        A_Q01_bootfrac=np.mean(qa[io,z,1:]>=.01),A_gap=aa[iw,io,z,0,3],A_jacrank=info[iw,io,z,0],
                        A_shrink=info[iw,io,z,2],A_condition=info[iw,io,z,3],F_Q=v[io,i] if z else np.nan,
                        F_chi2_dof=F[io,i,0]/(ob-1) if z else np.nan,F_shrink=ib[iw,io,i,1] if z else np.nan,
                        F_value=ff[iw,io,i,0,0] if z else np.nan,F_sd=ff[iw,io,i,1:,0].std(ddof=1) if z else np.nan,
                        B_path_minQ=qb[io,z,0],B_path_Q01_bootfrac=np.mean(qb[io,z,1:]>=.01),B_path_warning=int(path[iw,io,z]),
                        F_min_parent_SNR=risk[iw,io,i,0] if z else np.nan,F_q01_ratio=risk[iw,io,i,1] if z else np.nan,
                        F_max_parent_flip=risk[iw,io,i,2] if z else np.nan))
            table.append(row)
    save('windows.csv',table)
    save('candidate_checks.csv',[r for r in table if r['candidate']])
    save('pointwise.csv',points)
    save('endpoint_shifts.csv',changes)
    save('outside_window.csv',held)
    save('per_T.csv',c2info)
    print('Windows',len(table),'cases',len(points),'edge tests',len(changes),'held out',len(held))
if __name__=='__main__':assemble()

