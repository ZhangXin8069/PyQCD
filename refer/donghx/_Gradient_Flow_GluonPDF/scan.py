"""Window sensitivity of two-state and constant fits with a shared local origin."""
from rebuild import *
import ctypes as ct
from scipy.special import gammaincc
from spectrum import whiten
import time
lib=ct.CDLL(str(root/'profile.so'))
f=lib.profile
pd=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
pi=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
f.argtypes=[ct.c_int,ct.c_int,pi,pi,ct.c_double,pd,pd,pd,pd,ct.c_double,pd]
f.restype=None
unit=.105/reg.HBARC
def fit(y,t,u,den,gap,sd):
    info=whiten(y[1:])
    W=np.ascontiguousarray(info['W'])
    assert info['cov_rank']==len(t) and t.max()<40 and len(t)<=40
    yy=np.ascontiguousarray(y@W.T)
    out=np.full((len(y),5),np.nan)
    f(len(y),len(t),t,u,unit,yy,W,den,gap,sd,out)
    assert np.isfinite(out).all() and (out[:,3]>=.099999).all() and (out[:,3]<=3.000001).all()
    m,b,d,g=out[:,:4].T[:,:,None]
    xt=np.exp(-g*unit*t)
    xu=np.exp(-g*unit*u)+np.exp(-g*unit*(t-u))
    pred=(m+b*xu+d*xt)*den
    chi=np.sum(((pred-y)@W.T)**2,axis=1)
    np.testing.assert_allclose(chi,out[:,-1],rtol=1e-7,atol=2e-7)
    jac=np.column_stack([np.ones(len(t)),xu[0],xt[0],-unit*(b[0]*(u*np.exp(-g[0]*unit*u)+(t-u)*np.exp(-g[0]*unit*(t-u)))+d[0]*t*xt[0])])
    j=W@(jac*den[0,:,None])
    rank=np.linalg.matrix_rank(j,tol=1.e-10)
    return out,[rank,info['raw_rank'],info['shrinkage'],np.linalg.cond(j/np.linalg.norm(j,axis=0))]
def const(y):
    info=whiten(y[1:])
    W=info['W']
    assert W.shape==(y.shape[1],y.shape[1])
    b=W.sum(1)
    v=y@(b@W/(b@b))
    chi=np.sum(((y-v[:,None])@W.T)**2,axis=1)
    return np.stack([v,chi],1),[info['raw_rank'],info['shrinkage']]
def main():
    ar=load(root/'audit.json')
    checked(root/'matched_ratios.npz',ar['matched'])
    r=load(checked(root/'registry.json',ar['registry']))['windows']
    p=load(old/'inputs/input_manifest.json')
    src=joint/'results/C24P29'
    spec=load(src/'spectrum_complete.json')
    checked(joint/'code/spectrum.py',spec['code_sha256'])
    assert spec['input_sha256']==ar['source_manifest_sha256']
    marks=load(old/'complete.json')['files']
    with np.load(checked(old/'results/gaussian.npz',marks['results/gaussian.npz'])) as q:previous=q['parameters']
    with np.load(checked(old/'results/matrix.npz',marks['results/matrix.npz'])) as q:constant=q['factor']
    start=time.monotonic()
    for i in (1,2,3,4,0):
        sample=p['mode_inputs'][i]
        n=sample['n']
        name=f'spectrum_n{n}.npz'
        with np.load(checked(src/name,spec['outputs'][name])) as s:
            param=s['parameters']
            gap=np.ascontiguousarray(param[:,3])
            tref=s['t_a'][0]
            sd=gap[1:].std(ddof=1)
        with np.load(root/'matched_ratios.npz') as data:
            co=data[f'n{n}_coords']
            obs=data[f'n{n}_R']
        wn=[w for w in r if w['eligible'] and w['n']==n]
        a=np.empty((len(wn),2,12,2001,5))
        b=np.empty((len(wn),2,11,2001,2))
        ra=np.empty((len(wn),2,12,4))
        rb=np.empty((len(wn),2,11,2))
        risk=np.empty((len(wn),2,11,3))
        for iw,w in enumerate(wn):
            lo,hi,c=w['lo'],w['hi'],w['cut']
            sel=(co[:,0]>=lo)&(co[:,0]<=hi)&(co[:,1]>=c)
            t,u=np.ascontiguousarray(co[sel].T,dtype=np.int32)
            assert t.flags.c_contiguous and u.flags.c_contiguous
            assert len(t)==w['nobs']
            den=np.ascontiguousarray(1/(1+(param[:,1]/param[:,0])[:,None]*np.exp(-gap[:,None]*(t-tref)*unit)))
            for io in (0,1):
                for z in range(12):
                    y=np.ascontiguousarray(obs[io,z][:,sel])
                    aa,ai=fit(y,t,u,den,gap,sd)
                    a[iw,io,z]=aa
                    ra[iw,io,z]=ai
                    base=((lo,hi,c)==((10,14,3) if n==0 else (6,10,3))) if not z else ((lo,hi,c)==((7,11,2) if n==0 else (5,9,2)))
                    if base:
                        pref=previous[io,i,z]
                        delta=abs(aa[:,0]-pref[:,0])
                        scale=pref[1:,0].std(ddof=1)
                        print('ref',n,io,z,'max err in SD',delta.max()/scale,'central',delta[0]/scale,flush=True)
                        assert delta[0]/scale<.002 and delta.max()/scale<.03
                    if not z:continue
                    parent=obs[io,z-1][:,sel]
                    assert (parent!=0).all()
                    bb,bi=const(y/parent)
                    if base:np.testing.assert_allclose(bb[:,0],constant[io,i,z],rtol=1.e-6,atol=1.e-8)
                    b[iw,io,z-1]=bb
                    rb[iw,io,z-1]=bi
                    par=parent[1:]
                    q1,q50=np.quantile(abs(par),[.01,.5],0)
                    risk[iw,io,z-1]=[(abs(par.mean(0))/par.std(0,ddof=1)).min(),(q1/q50).min(),(np.sign(par)!=np.sign(parent[0])).mean(0).max()]
            if iw%4==0:print(n,iw,'/',len(wn),round(time.monotonic()-start,2),flush=True)
        fpath=root/f'window_n{n}.npz'
        np.savez(fpath,windows=json.dumps(wn),A=a,Bfac=b,info_A=ra,info_B=rb,risk=risk,prior_center=gap,prior_sd=sd)
        print('DONE',n,time.monotonic()-start,flush=True)
if __name__=='__main__':main()

