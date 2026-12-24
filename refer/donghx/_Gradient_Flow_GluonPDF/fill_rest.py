"""Complete the P=0 nonlocal Gaussian branch skipped by the previous width test."""
import os,sys,hashlib,json
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/numba_C24_1sigma_adj_20261224')
import numpy as np
root=Path(__file__).resolve().parent
pilot=root.parent/'gluon_gf_C24P29_C2_gap_prior_C3C2_20261222'
sys.path.insert(0,str(pilot))
import run_gap_prior_test as g
sha=g.sha256
rec=json.loads((pilot/'complete.json').read_text())
def check(p,h):
    assert sha(p)==h,p
    return p
rfile=pilot/'results/ratio_bootstrap_rf030019.npz'
ffile=pilot/'results/fit_results.npz'
plan=g.RESULTS/'input_manifest.json'
spec=g.RESULTS/'spectrum_complete.json'
for f in (plan,spec,rfile): check(f,rec['input_sha256'][str(f)])
for f in (ffile,pilot/'run_gap_prior_test.py'): check(f,rec['output_sha256'][str(f.relative_to(pilot))])
p=json.loads(plan.read_text())
sr=json.loads(spec.read_text())
a=p['a_fm']
check(g.CODE/'spectrum.py',sr['code_sha256'])
sfile=check(g.RESULTS/'spectrum_n0.npz',sr['outputs']['spectrum_n0.npz'])
out=root/'results'/'rest_nonlocal_gaussian.npz'
def compute():
    with np.load(sfile) as sp, np.load(rfile) as data, np.load(ffile) as old:
        params=sp['parameters']
        tr=float(sp['t_a'][0])*a/g.HBARC
        np.testing.assert_allclose([params[0,3],params[1:,3].std(ddof=1)],[old['prior_c2_gap'][0],old['prior_c2_gap_sd'][0]])
        j=list(old['methods']).index('C2_Gaussian_prior')
        test=old['parameters'][j,:,0]
        assert np.isnan(test[:,1:]).all()
        dest={}
        for io in range(2):
            for z in range(12):
                k=f'n0_o{io}_z{z}'
                ratio=data[k]
                coords=data[k+'_coords']
                r=g.fit_ratio_bootstrap(ratio,coords,params,tr,'C2_Gaussian_prior')
                if z==0: np.testing.assert_allclose(r['parameters'],test[io,0],atol=1e-7,rtol=1e-7)
                for fld in ['parameters','chi2_data','prior_penalty','converged','quality','q_values','lower_hit','upper_hit','dof','design_rank','full_rank']:
                    dest[k+'_'+fld]=r[fld]
                print(k,r['parameters'][0,0],r['parameters'][1:,0].std(ddof=1),r['q_values'][0],flush=True)
        np.savez_compressed(out,**dest)
        (root/'results/rest_receipt.json').write_text(json.dumps({'inputs':{str(x):sha(x) for x in [rfile,ffile,sfile,plan,g.CODE/'spectrum.py',pilot/'run_gap_prior_test.py',Path(__file__)]},'sha256':sha(out)},indent=2))
if __name__=='__main__': compute()
