"""Reindex audited gradient-flow OPE sources by ensemble, direction and flow."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
STAGE = ROOT / 'Gradient_flow'
XYZ = WORK / 'gluon_flow_matched_rf_xyz_20261125'
LARGE = WORK / 'gluon_flow_matched_rf_xyz_C48_H48_20261203'
C24 = WORK / 'gluon_flow_L24x72_gpu025_tau06_12_20261114'
DENSE = WORK / 'gluon_flow_gpu025_dense_tau_20261113_v3'
E32 = WORK / 'gluon_l32x64_allconf_20261009'
ALIASES = {'C24P29':'L24x72', 'E32P29':'L32x64', 'F32P30':'L32x96', 'H48P32':'H48P32'}
DIRECTIONS = ('xdir', 'ydir', 'zdir')
PAIRS = (('31','32','12'), ('32','30','20'), ('30','31','01'))
EARLY = (.1,.2,.3,.4,.5,.6,1.,1.4,1.8,2.2,2.6,3.,3.4,3.8)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tag(tau):
    return ('tau%.12f' % tau).replace('.','p').rstrip('0')


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def relative_links(destination, targets):
    destination.mkdir(parents=True, exist_ok=True)
    for name, target in targets.items():
        assert target.is_file(), target
        link = destination/name
        if link.is_symlink():
            assert link.resolve() == target.resolve(), link
        else:
            link.symlink_to(target)


def write_components(destination, array, direction):
    assert array.ndim==6 and tuple(array.shape[:5])==(2,2,4,6,25)
    assert array.dtype==np.complex128 and np.isfinite(array).all()
    np.testing.assert_allclose(array[1,0,2,1],array[1,0,0,1]+array[1,0,1,1],
                               rtol=2e-13,atol=1e-10)
    np.testing.assert_allclose(array[1,1,3,1],array[1,1,0,1]-array[1,1,1,1],
                               rtol=2e-13,atol=1e-10)
    for slot, pair in enumerate(PAIRS[DIRECTIONS.index(direction)],start=3):
        for channel, orient, name in (
                (0,0,f'Unpol_F{pair}_F{pair}_dz24.npy'),
                (1,0,f'Helicity_F{pair}_Ft{pair}_dz24.npy'),
                (1,1,f'Helicity_F{pair}_Ft{pair}_minus_dz24.npy')):
            path = destination/name
            expected = np.ascontiguousarray(array[1,channel,orient,slot].T)
            if path.exists():
                np.testing.assert_array_equal(np.load(path,allow_pickle=False),expected)
                continue
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as stream:
                np.save(stream,expected,allow_pickle=False)
            temp.replace(path)


def item_index(root, key):
    return {row['conf_id'] for row in read(root/'request.json')['ensembles'][key]['items']}


def records(label):
    key = ALIASES[label]
    large = label == 'H48P32'
    campaign = LARGE if large else XYZ
    request_file = 'jobs/request.json' if large else 'request.json'
    request = read(campaign/request_file)['ensembles'][key]
    xyz_lock = digest(campaign/'source_lock.json')
    a = request['a_fm']
    confs = sorted({row['conf_id'] for row in request['items']}, key=int)
    if large:
        audit = read(campaign/'validation/H48P32_audit.json')
        assert audit['status']=='PASS_ALL_COMPLETE' and not audit['errors']
        assert audit['source_lock_sha256']==xyz_lock
        assert len(confs)==len(request['items'])==audit['expected_confs']==audit['verified_confs']==1361
        assert len(request['points'])==9 and audit['verified_direction_flow_products']==len(confs)*9*3

    def row(conf, axis, tau, epsilon, source, layout, paths, rf=None):
        return dict(ensemble=label,direction=DIRECTIONS[axis],tau_a2=tau,
                    rf_fm=(8*tau)**.5*a if rf is None else rf,epsilon=epsilon,
                    conf=conf,source=source,layout=layout,paths=paths)

    def common(conf):
        directory = campaign/('runs' if large else 'results')/key/f'conf{conf}'
        metadata_path, marker_path = (directory/name for name in ('metadata.json','complete.json'))
        metadata, marker = read(metadata_path),read(marker_path)
        assert marker['status']=='PASS_COMPLETE' and marker['metadata_sha256']==digest(metadata_path)
        assert xyz_lock==marker['source_lock_sha256']==metadata['source_lock_sha256']
        assert metadata['conf_id']==conf and metadata['ensemble']==key
        assert metadata['a_fm']==a and [entry['flow'] for entry in metadata['points']]==request['points']
        if large:
            done = read(campaign/'done'/key/f'conf{conf}.json')
            assert done['result_marker_sha256']==digest(marker_path)
            assert done['artifacts_sha256']==marker['artifacts_sha256']
            assert metadata['lattice_xyzt']==[48,48,48,144]
        data = []
        for point in request['points']:
            flow = ('tau%.12f' % point['tau']).replace('.','p')
            for axis in range(3):
                relative = f'{flow}/zdir{axis}/ope.npy'
                assert relative in marker['artifacts_sha256']
                source = campaign.name if large else 'matched_rf_xyz'
                data.append(row(conf,axis,point['tau'],request['epsilon'],source,'packed_v2',
                                {'ope.npy':directory/relative,'metadata.json':metadata_path,
                                 'source_complete.json':marker_path},point['rf_fm']))
        return data

    with ThreadPoolExecutor(8) as pool:
        for data in pool.map(common,confs):
            yield from data

    if large:
        return
    audited = C24 if label=='C24P29' else DENSE
    assert read(audited/'completion_audit.json')['status']=='PASS_ALL_COMPLETE'
    assert item_index(audited,key)==set(confs)
    history = read(audited/'request.json')
    matched_tags = {tag(point['tau']) for point in request['points']}
    for tau in history['taus']:
        if tag(tau) in matched_tags:
            continue
        flow = f'tau{tau:.3f}'.replace('.','p')
        for conf in confs:
            directory = audited/'results'/key/f'conf{conf}'/flow/'zdir2'
            yield row(conf,2,tau,history['epsilon'],audited.name,'packed_v2',
                      {'ope.npy':directory/'ope.npy','metadata.json':directory/'metadata.json',
                       'source_complete.json':directory/'complete.json'})
    if label=='E32P29':
        audit = read(E32/'validation/final_audit.json')
        assert audit['final'] and audit['missing_count']==0 and audit['request_count']==len(confs)*len(EARLY)
        for tau in EARLY:
            if tag(tau) in matched_tags:
                continue
            flow = f'tau{tau:.3f}'.replace('.','p')
            for conf in confs:
                directory = E32/'results'/f'conf{conf}'/flow/'zdir2'
                yield row(conf,2,tau,.01,E32.name,'split_T_S',
                          {name:directory/name for name in ('metadata.json','complete.json')} |
                          {name:directory/'unpolarized'/name for name in ('TU.npy','SU.npy')} |
                          {name:directory/'helicity'/name for name in ('TH.npy','SH.npy')})
    if label=='F32P30':
        for tau in EARLY:
            if tag(tau) in matched_tags:
                continue
            flow = f'tau{tau:.3f}'.replace('.','p')
            for axis in range(3):
                for conf in confs:
                    directory = WORK/'output_v5'/f'conf{conf}'/flow
                    stem = directory/f'conf{conf}_{flow}_eps0.010_zdir{axis}'
                    yield row(conf,axis,tau,.01,'output_v5','packed_v2',
                              {'ope.npy':Path(str(stem)+'.npy'),
                               'metadata.json':Path(str(stem)+'.json')})


def materialize(output, record):
    paths = record.pop('paths')
    path = Path(record['direction'])/tag(record['tau_a2'])/record['conf']
    destination = output/path
    relative_links(destination,paths)
    if record['layout']=='packed_v2':
        blob=paths['ope.npy'].read_bytes()
        if record['source'] in ('matched_rf_xyz', LARGE.name):
            info=read(paths['source_complete.json'])
            prefix=paths['ope.npy'].relative_to(paths['metadata.json'].parent)
            assert hashlib.sha256(blob).hexdigest()==info['artifacts_sha256'][str(prefix)]
        elif 'source_complete.json' in paths:
            info=read(paths['source_complete.json'])
            assert hashlib.sha256(blob).hexdigest()==info['artifacts_sha256']['ope.npy']
        else:
            meta=read(paths['metadata.json'])
            assert meta['status']=='flowed_bare_ope_observable' and meta['conf_id']==record['conf']
            assert meta['operator']['z_dir']==DIRECTIONS.index(record['direction'])
            assert meta['flow']['tau_t_over_a2']==record['tau_a2']
            assert meta['flow']['epsilon']==record['epsilon']
        array = np.load(BytesIO(blob),allow_pickle=False)
        if record['ensemble']=='H48P32':
            assert array.shape==(2,2,4,6,25,144)
        write_components(destination,array,record['direction'])
    else:
        info=read(paths['complete.json'])
        assert info['status']=='validated_complete' and info['metadata_sha256']==digest(paths['metadata.json'])
    return dict(record,archive_path=str(path),
                original_path=str(paths.get('ope.npy',paths['metadata.json'])))


def organize(label):
    output = STAGE/label
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    seen = set()
    flows = {}
    with (output/'index.csv').open('w',newline='') as stream:
        fields = ['ensemble','direction','tau_a2','rf_fm','epsilon','conf','source','layout','archive_path','original_path']
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        with ThreadPoolExecutor(12) as pool:
            iterator = iter(records(label))
            while batch := list(islice(iterator,240)):
                for record in pool.map(lambda obj:materialize(output,obj),batch):
                    conf = record['conf']
                    direction, tau, epsilon = (record[key] for key in ('direction','tau_a2','epsilon'))
                    group = direction,tag(tau)
                    if group in flows:
                        prior = flows[group]
                        assert abs(prior['tau_a2']-tau)<1e-12 and abs(prior['epsilon']-epsilon)<1e-12, (label,group)
                    else:
                        flows[group] = {key:value for key,value in record.items() if key not in (
                            'conf','archive_path','original_path')}
                    key = (*group,conf)
                    assert key not in seen, (label,key)
                    seen.add(key)
                    counts[group]+=1
                    writer.writerow(record)
                if len(seen)%2400==0:
                    print(label,len(seen),'products',flush=True)
    summary = []
    for key, data in sorted(flows.items(),key=lambda x:(x[0][0],x[1]['tau_a2'])):
        item = dict(data,flow_folder=key[1],nconf=counts[key])
        write_json(output/Path(*key)/'flow.json',item)
        summary.append(item)
    with (output/'flow_grid.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_json(output/'complete.json',dict(ensemble=label,group_count=len(summary),product_count=len(seen),
               index_sha256=digest(output/'index.csv'),flow_grid_sha256=digest(output/'flow_grid.csv')))
    print(label,len(summary),'direction/flow groups',len(seen),'products',flush=True)


if __name__ == '__main__':
    organize(sys.argv[1])
