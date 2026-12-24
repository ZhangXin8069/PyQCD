from rebuild import *
import csv,subprocess
def table(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
rr=table('windows.csv')
cc=table('candidate_checks.csv')
assert len(rr)==106 and len(cc)==5 and len(table('pointwise.csv'))==2544
assert max(int(row['B_clear']) for row in rr)==18
a=load(root/'audit.json')
assert a['matched']==h(root/'matched_ratios.npz')
assert a['registry']==h(root/'registry.json')
log=[l.split() for l in (root/'scan.log').read_text().splitlines() if l.startswith('ref')]
assert len(log)==120
ref=float(max(float(l[8]) for l in log))
assert ref<.001
with np.load(old/'results/gaussian.npz') as f:
    orig=f['parameters'][...,0]
with np.load(old/'results/matrix.npz') as f:
    prevf=f['factor']
for i,n in enumerate([0,3,4,5,6]):
    with np.load(root/f'window_n{n}.npz') as src:
        wn=json.loads(str(src['windows']))
        A=src['A']
        B=src['Bfac']
        assert wn==[r for r in load(root/'registry.json')['windows'] if r['eligible'] and r['n']==n]
        assert np.isfinite(A).all() and np.isfinite(B).all() and (src['info_A'][...,0]==4).all()
        keys=[(r['lo'],r['hi'],r['cut']) for r in wn]
        iz=keys.index((10,14,3) if n==0 else (6,10,3))
        ik=keys.index((7,11,2) if n==0 else (5,9,2))
        combined=A[ik,:,:,:,0].copy()
        combined[:,0]=A[iz,:,0,:,0]
        dif=abs(combined-orig[:,i])/orig[:,i,:,1:].std(-1,ddof=1)[:,:,None]
        assert dif.max()<.001
        np.testing.assert_allclose(B[ik,...,0],prevf[:,i,1:],rtol=1e-6,atol=1e-8)
for name,num in [('common_windows',6),('all_windows',7)]:
    out=subprocess.check_output(['pdfinfo',str(root/(name+'.pdf'))],text=True)
    assert int(next(x.split()[1] for x in out.splitlines() if x.startswith('Pages:')))==num
receipt={'status':'verified sensitivity study','windows':len(rr),'ref_cases':120,'largest_deviation_in_old_sd':ref,
         'sha256':{x.name:h(x) for x in root.iterdir() if x.is_file() and x.name!='complete.json'}}
(root/'complete.json').write_text(json.dumps(receipt,indent=2))
print('Verified windows and reproducibility',ref)
