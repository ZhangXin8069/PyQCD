"""Rebuild the measured local correlator at every nonlocal time for the first quotient."""
from fill_rest import root, rfile, g, p, sha, check, plan, a, Path, json, np
import shutil
def build():
    inputs=root/'inputs'
    files={}
    for key,x in [('manifest',plan),('C3_builder',g.CODE/'correlators.py'),('C2_builder',g.CODE/'registered_inputs.py'),('ratios',rfile),('script',Path(__file__))]:
        files[str(x)]=sha(x)
    shutil.copyfile(plan,inputs/'input_manifest.json')
    assert p['projection']=='real plus-z traceless clover' and not p['local_normalization']
    assert p['operator_formulas']==['-(U_ti+U_tj-2*U_ij)','-(U_ti+U_tj)']
    pos,ope=g.correlators.load_operators(p,p['points'][g.FLOW_INDEX])
    print('Verified raw OPE',ope.shape,flush=True)
    out,cache={},{}
    with np.load(rfile) as raw:
        for sample in p['mode_inputs']:
            n=sample['n']
            fn=check(g.RESULTS/sample['file'],sample['sha256'])
            boot=check(Path(sample['bootstrap']),sample['bootstrap_sha256'])
            files[str(fn)]=sha(fn)
            files[str(boot)]=sha(boot)
            if not (inputs/boot.name).exists():shutil.copyfile(boot,inputs/boot.name)
            check(inputs/boot.name,sample['bootstrap_sha256'])
            with np.load(fn) as f: d=dict(f)
            with np.load(boot) as b:
                ids=b['boot_indices']
                np.testing.assert_array_equal(b['confs'],sample['confs'])
                assert ids.shape==(p['nboot'],sample['nconf']) and int(b['resample_size'])==ids.shape[1]
                cnt=np.stack([np.bincount(i,minlength=ids.shape[1]) for i in ids])
                np.testing.assert_allclose(d['weights'][1:]*ids.shape[1],cnt,rtol=1e-12)
                np.testing.assert_allclose(d['weights'][0]*ids.shape[1],1.)
            for flag,k in [('root','q0'),('nonlocal','q')]:
                t=g.registered_inputs.window(sample[flag+'_window_fm'],a,p['nt'])
                np.testing.assert_array_equal(t,sample[flag+'_times'])
                np.testing.assert_array_equal(d[k],g.registered_inputs.coords(t,p[flag+'_cut']))
            q0,q=d['q0'],d['q']
            d['q0']=np.unique(np.vstack([q0,q]),axis=0)
            loc,other=g.correlators.contract(ope,pos,sample,d,cache)
            ind=np.searchsorted(sample['den_times'],d['q0'][:,0])
            assert (d['den'][:,ind]>0).all()
            loc/=d['den'][:,None,ind]
            inds={tuple(k):j for j,k in enumerate(d['q0'])}
            for io in range(2):
                k=f'n{n}_o{io}_z0'
                np.testing.assert_allclose(raw[k],loc[:,io,[inds[tuple(x)] for x in q0]],rtol=1e-9,atol=1e-11)
                out[k]=loc[:,io,[inds[tuple(x)] for x in q]]
                out[k+'_coords']=q
                den=d['den'][:,np.searchsorted(sample['den_times'],q[:,0])]
                for j in range(1,len(p['z_a'])):
                    key=f'n{n}_o{io}_z{j}'
                    np.testing.assert_allclose(raw[key],other[:,io,j-1]/den,rtol=1e-9,atol=1e-11)
                    np.testing.assert_allclose(raw[key+'_coords'],q*a/g.HBARC)
            print('Verified all rows, n',n,flush=True)
    target=inputs/'z0_on_nonlocal_grid.npz'
    np.savez_compressed(target,**out)
    (inputs/'local_receipt.json').write_text(json.dumps({'inputs':files,'sha256':sha(target),'validation':'All archived local and nonlocal observations reproduced over central and all replicas. Added measured local insertions for z=1 ratios only.'},indent=2))
if __name__=='__main__':build()
