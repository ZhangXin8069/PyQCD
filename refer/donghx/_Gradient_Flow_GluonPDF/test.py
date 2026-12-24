import json,sys
from contextlib import closing
from pathlib import Path
import numpy as np
base=Path(sys.argv[1])
out=Path(sys.argv[2])
sys.path.insert(0,str(base/'code'))
import pyquda
import gpu_ope as gpu
from common import sha,tag
from flow_candidates import checkpoints
from pyquda_utils.io import readILDGGauge
pyquda.init(grid_size=[1,1,1,1],backend='cupy')
request=json.loads((base/'jobs/request.json').read_text())
ens=request['ensembles']['H48P32']
item=next(i for i in ens['items'] if str(i['conf_id'])=='1000')
path=base/'runs/H48P32/conf1000'
md=json.loads((path/'metadata.json').read_text())
receipt=json.loads((path/'complete.json').read_text())
assert sha(path/'metadata.json')==receipt['metadata_sha256']
raw=gpu.prepare(readILDGGauge(item['gauge_path'],checksum=True))
from run_campaign import fingerprint
assert fingerprint(raw)==md['raw_sha256']
eps=md['epsilon']
taus=[p['tau'] for p in ens['points']]
refs=[]
for tau in taus:
    row=[]
    for axis in range(3):
        rel=f'{tag(tau)}/zdir{axis}/ope.npy'
        assert sha(path/rel)==receipt['artifacts_sha256'][rel]
        row.append(np.load(path/rel)[1,0,:,0:3].real)
    refs.append(row)
refs=np.array(refs)
values=[refs]
for div in (2,4):
    rows=[]
    with closing(checkpoints(raw,taus,eps/div,'trajectory',gpu)) as it:
        for tau,gauge,_ in it:
            links=gpu.from_gauge(gauge)
            rows.append([v[1,0,:,0:3].real.copy() for v in gpu.ope_xyz(links,request['execution']['z_count'])])
            del links
            print(div,tau,flush=True)
    values.append(np.array(rows))
values=np.array(values)
assert np.isfinite(values).all()
np.savez_compressed(out/'ope.npz',values=values,epsilon=eps/np.array([1,2,4]),tau=taus,rf_fm=np.sqrt(8*np.array(taus))*md['a_fm'],axes=['epsilon','tau','direction','orientation','operator','z','t'],operators=['T-S','T','S'])
summary=[]
for coarse,fine in [(0,1),(1,2),(0,2)]:
    for i,tau in enumerate(taus):
        for axis in range(3):
            for op,name in enumerate(['T-S','T','S']):
                a=values[coarse,i,axis,2,op]
                b=values[fine,i,axis,2,op]
                summary.append(dict(coarse=eps/(2**coarse),fine=eps/(2**fine),tau=tau,axis=axis,operator=name,relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(b)),max_abs=float(np.max(abs(a-b)))))
import csv
with (out/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
