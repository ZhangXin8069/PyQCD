import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json
from scipy.special import gammaincc
cases={0:[(10,13,4),(10,14,4),(10,14,3)],3:[(7,10,3),(6,10,3)],4:[(6,9,3),(6,10,3)],5:[(6,9,3),(7,9,2)],6:[(6,8,2),(6,9,3)]}
for n in cases:
 f=np.load(f'window_n{n}.npz')
 wn=json.loads(str(f['windows']))
 a=f['A'];b=f['Bfac'];r=f['risk']
 keys=[(x['lo'],x['hi'],x['cut']) for x in wn]
 for l,h,c in cases[n]:
    iw=keys.index((l,h,c))
    obs=wn[iw]['nobs']
    q=gammaincc(.5*(obs-4),.5*a[iw,:,:,0,4])
    s=gammaincc(.5*(obs-1),.5*b[iw,:,:,0,-1])
    weak=(r[iw,...,0]<3)|(r[iw,...,1]<.05)
    m=a[iw,...,0]
    sd=m[...,1:].std(-1,ddof=1)
    B=m[:,0,None,:]*np.cumprod(b[iw,:,:,:,0],1)
    d=m[:,1:]-B
    weak2=np.maximum.accumulate(weak,axis=1)
    md=(abs(d[:,:,0])/d[:,:,1:].std(-1,ddof=1))[~weak2]
    print(n,(l,h,c),'obs',obs,'dof',obs-4,'qmin A B %.3g %.3g'%(q.min(),s.min()),'AminQ',np.unravel_index(q.argmin(),q.shape),'BminQ',np.unravel_index(s.argmin(),s.shape),'weak',weak2.sum(1)[::-1],'paired_methods', (round(md.max(),2),int(sum(md>2))) if len(md) else None)
    for other in [(l+1,h,c),(l,h-1,c),(l-1,h,c),(l,h+1,c),(l,h,c-1),(l,h,c+1)]:
        if other not in keys:continue
        idx=keys.index(other)
        f2=a[idx,...,0];d=f2-m
        pull=np.abs(d[...,0])/d[...,1:].std(-1,ddof=1)
        pp=abs(d[...,0])/sd
        print('vs',other,'median and p90 change in baseline SD, p90 paired pull max pull %.2f %.2f %.2f %.2f'%(np.median(pp),np.quantile(pp,.9),np.quantile(pull,.9),pull.max()),'max relative sd %.2f'%np.max(f2[...,1:].std(-1,ddof=1)/sd))
