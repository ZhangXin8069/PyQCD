"""Reconstruct same-time C3/C2 measurements, using only the previous C2 cache."""
import os,sys,hashlib,json
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np
root=Path(__file__).resolve().parent
old=root.parent/'gluon_gf_C24P29_Gaussian1_vs_adjacent_20261224'
joint=root.parent/'gluon_gf_TU_TS_five_ensembles_joint_C2_two_state_20261220'
pilot=root.parent/'gluon_gf_C24P29_C2_gap_prior_C3C2_20261222'
sys.path.insert(0,str(joint/'code'))
import registered_inputs as reg
import correlators as corr
def h(p):
    with open(p,'rb') as f:
        sha=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):sha.update(chunk)
        return sha.hexdigest()
def checked(p,d):
    assert h(p)==d,p
    return p
def load(p):return json.loads(p.read_text())
def coords(t,cut):return np.array([(ti,u) for ti in t for u in range(cut,ti//2+1)],int).reshape(-1,2)
def main():
    manifest=load(old/'complete.json')['files']
    p=load(checked(old/'inputs/input_manifest.json',manifest['inputs/input_manifest.json']))
    assert p['ensemble']=='C24P29' and p['nboot']==2000 and p['a_fm']==.105
    assert (p['operator_formulas']==['-(U_ti+U_tj-2*U_ij)','-(U_ti+U_tj)'] and p['projection']=='real plus-z traceless clover' and not p['local_normalization'])
    rfile=pilot/'results/ratio_bootstrap_rf030019.npz'
    receipt=load(checked(old/'inputs/local_receipt.json',manifest['inputs/local_receipt.json']))
    for file,d in receipt['inputs'].items():checked(Path(file),d)
    with np.load(rfile) as src:prev=dict(src)
    assert p['points'][8]['rf_fm']==.30019361752042634
    output={}
    entries=[]
    for m in p['mode_inputs']:
        n=m['n']
        t=m['c3_times']
        assert t==list(range(7,15) if n==0 else range(5,11))
        for c in [2,3,4]:
            for start in range(t[0],t[-1]+1):
                for end in range(start,t[-1]+1):
                    co=coords(range(start,end+1),c)
                    usable=len(np.unique(co[:,0])) if len(co) else 0
                    entries.append(dict(n=n,cut=c,lo=start,hi=end,lo_fm=(start-.5)*.105,hi_fm=(end+.5)*.105,
                                        Tcount=usable,nobs=len(co),eligible=(usable==end-start+1 and usable>=3 and len(co)>=6)))
    (root/'registry.json').write_text(json.dumps(dict(windows=entries,preselection='Common across all z, operators and methods for given n. All requested times represented, at least 3 distinct T and 6 independent insertion coordinates. Compare Q at .01 and .05 as diagnostics, paired endpoint shifts, SD, and denominator warnings separately. No AIC or automatic selection.'),indent=1))
    pos,ope=corr.load_operators(p,p['points'][8])
    print('raw',ope.shape,flush=True)
    cache={}
    for m in p['mode_inputs']:
        n=m['n']
        k=f'n{n}_'
        with np.load(checked(joint/'results/C24P29'/m['file'],m['sha256'])) as src:d=dict(src)
        np.testing.assert_array_equal(reg.load_sample(m,p['nboot']),d['weights'])
        co=coords(m['c3_times'],2)
        d['q']=d['q0']=co
        zero,non=corr.contract(ope,pos,m,d,cache)
        c2=d['den'][:,np.searchsorted(m['den_times'],co[:,0])]
        assert (c2>0).all()
        R=np.concatenate([zero[:,:,None,:],non],2)/c2[:,None,None,:]
        assert np.isfinite(R).all()
        positions={tuple(q):j for j,q in enumerate(co)}
        for io in (0,1):
            for z in p['z_a']:
                name=f'n{n}_o{io}_z{z}'
                ixs=[positions[tuple(pair)] for pair in np.rint(prev[name+'_coords']*reg.HBARC/p['a_fm']).astype(int)]
                np.testing.assert_allclose(R[:,io,z,:][:,ixs],prev[name],rtol=1.e-9,atol=1.e-11)
        print(n,co.shape,'full archive verified',flush=True)
        output.update({k+'R':R.transpose(1,2,0,3),k+'coords':co,k+'den':c2,k+'dir_den':d['dir_den'][:,:,np.searchsorted(m['den_times'],co[:,0])]})
    target=root/'matched_ratios.npz'
    np.savez(target,**output)
    (root/'audit.json').write_text(json.dumps(dict(raw_inputs_sha256=receipt['inputs'],source_manifest_sha256=manifest['inputs/input_manifest.json'],
        rf_fm=p['points'][8]['rf_fm'],a_fm=.105,bootstrap=2000,operators=p['operators'],axes=['operator','z','bootstrap incl central at 0','T and u'],
        rebuild=h(__file__),registry=h(root/'registry.json'),matched=h(target)),indent=1))
if __name__=='__main__':main()
