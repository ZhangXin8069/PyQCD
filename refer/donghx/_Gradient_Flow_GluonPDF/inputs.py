"""Inventory raw flowed operators and matching nucleon C2 projections."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
NOTE = Path('/public/home/donghx/Note/Gluon_PDF/hyp_gluon_pdf.pdf')
PREVIOUS = WORK/'gluon_gf_adjacent_anchor060_TU_TH_four_ensembles_20261203'/'run.py'
spec = importlib.util.spec_from_file_location('flowed_gluon',PREVIOUS)
raw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(raw)

MOMENTA = (0,3,4,5,6)
CHANNELS = ('unpolarized_TU_plus_Re','helicity_TH_odd_Im')
ESTIMATOR = 'paired_disconnected_tu_plus_th_odd_signed_axes'
NBOOT = 2000
SEED = 20261204


def inventory(key):
    label, ls = raw.ENSEMBLES[key]
    larger = key=='H48P32'
    campaign = raw.OPE_L48 if larger else raw.OPE
    request_path = campaign/('jobs/request.json' if larger else 'request.json')
    request = raw.json_read(request_path)
    settings = request['ensembles'][key]
    spacing = settings['a_fm']
    nt = settings['lattice_xyzt'][-1]
    c2_names = raw.json_read(raw.OLD/'config.json')['ensemble_names']
    c2_names.update(L24x72='beta6.20_mu-0.2770_ms-0.2400_L24x72',
                    H48P32='beta6.72_mu-0.1850_ms-0.1700_L48x144')
    c2 = Path('/public/group/lqcd/donghx/2pt_Result')/c2_names[key]
    lock = raw.sha((campaign/'source_lock.json').read_bytes())
    directions = [[axis, sign] for sign in (1,-1) for axis in range(3)]
    branch_dirs = [c2/f'momsmear{2*sign}{raw.DIRECTIONS[axis]}' for axis,sign in directions]

    def select(item):
        conf = item['conf_id']
        folder = campaign/('runs' if larger else 'results')/key/f'conf{conf}'
        receipt_path = folder/'complete.json'
        if not receipt_path.is_file():
            return None
        receipt_blob = receipt_path.read_bytes()
        meta_blob = (folder/'metadata.json').read_bytes()
        receipt = raw.json.loads(receipt_blob)
        meta = raw.json.loads(meta_blob)
        assert receipt['status']=='PASS_COMPLETE' and receipt['metadata_sha256']==raw.sha(meta_blob)
        assert receipt['source_lock_sha256']==meta['source_lock_sha256']==lock
        assert meta['ensemble']==key and meta['conf_id']==conf and meta['schema']==request['schema']
        assert meta['a_fm']==spacing and meta['lattice_xyzt']==settings['lattice_xyzt']
        assert meta['axes']==['field_projection','channel','z_orientation','component','z','t']
        assert meta['axis_labels']['z_orientation']==['plus_z_raw','minus_z_raw','even_sum','odd_difference']
        assert meta['axis_labels']['field_projection']==['legacy_untraced','traceless']
        assert meta['axis_labels']['channel']==['unpolarized','helicity']
        assert meta['axis_labels']['component'][1]=='Mtiti'
        assert [item['flow'] for item in meta['points']]==settings['points']
        c2_paths = {}
        for direction, branch in enumerate(branch_dirs):
            axis, sign = directions[direction]
            for n in MOMENTA:
                if n==0 and sign<0:
                    continue
                location = (c2/'momsmear0_Cg5g4' if n==0 else branch)/conf
                px,py,pz = [sign*n*int(i==axis) for i in range(3)]
                phase = sign*2 if n else 0
                stem = f'twopt_slice_pp_Px{px}Py{py}Pz{pz}_eginphase{phase}_Cg5g4'
                paths = [location/f'{stem}_{pol}_ss_conf{conf}.npy' for pol in ('nopol',raw.POLS[axis])]
                if all(path.is_file() for path in paths):
                    c2_paths[f'{n}:{direction}'] = list(map(str,paths))
        return dict(conf=conf,ope=str(folder),receipt_sha256=raw.sha(receipt_blob),
                    artifacts_sha256=receipt['artifacts_sha256'],c2=c2_paths)

    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = [r for r in pool.map(select,settings['items']) if r is not None]
    slots = {}
    for n in MOMENTA:
        keys = [f'{n}:{j}' for j in range(3 if n==0 else 6)]
        counts = {k:sum(k in row['c2'] for row in rows) for k in keys}
        used = [k for k in keys if counts[k]]
        common = [i for i,row in enumerate(rows) if all(k in row['c2'] for k in used)]
        assert used and common, (label,n,counts)
        slots[str(n)] = dict(keys=used,rows=common,coverage=counts)
    shared = sorted(set.intersection(*(set(s['rows']) for s in slots.values())))
    direction_names = ['+'+d for d in raw.DIRECTIONS]+['-'+d for d in raw.DIRECTIONS]
    doc = dict(ensemble=label,lattice=key,a_fm=spacing,ls=ls,nt=nt,points=settings['points'],
               tseps=raw.times_for(spacing).tolist(),z_a=list(range(ls//2)),rows=rows,
               slots=slots,directions=direction_names,analysis_shared_rows=shared,
               nboot=NBOOT,seed=SEED,estimator=ESTIMATOR,c2_root=str(c2),
               operator_note=str(NOTE),operator_note_sha256=raw.sha(NOTE.read_bytes()),
               ope_lock_sha256=lock)
    for n,slot in slots.items():
        print(label,n,{direction_names[int(k.split(':')[1])]:v for k,v in slot['coverage'].items()},
              'intersection',len(slot['rows']),'all momenta',len(shared),flush=True)
    return doc


if __name__=='__main__':
    key = sys.argv[1]
    doc = inventory(key)
    raw.store_json(ROOT/'jobs'/f'{doc["ensemble"]}_inventory.json',doc)
