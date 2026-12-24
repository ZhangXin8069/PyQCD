"""Freeze the existing 120-conf sample and references to the original flow caches."""

import csv
import json
from pathlib import Path

import common


ROOT = common.HERE
OLD = ROOT.parent / 'quark_gf_adjacent_ref75_boot500_T0p8_1p1_20261122' / 'L24x72'
LINEAGE = (
    'quark_l24x72_B_50conf_matched_radius_20261104_v2',
    'quark_l24x72_B_conf51to100_matched_radius_20261105',
    'quark_l24x72_B_conf101to120_matched_radius_20261114',
)


def freeze():
    assert not (ROOT/'manifest.json').exists()
    settings = {}
    upstream = {}
    for predecessor in LINEAGE:
        parent = ROOT.parent / predecessor / 'manifest.json'
        manifest_sha = common.sha256(parent)
        upstream[str(parent)] = manifest_sha
        old = json.loads(parent.read_text())
        assert old['a_fm'] == common.A_FM and old['weight_scheme'] == common.SCHEME
        assert old['basis_schema'] == common.BASIS_SCHEMA
        assert tuple(old['currents']) == common.CURRENTS and tuple(old['tseps']) == common.TSEPS
        for task in old['tasks']:
            key = (task['conf'], task['tau64'])
            assert key not in settings
            settings[key] = dict(task, parent_manifest_sha256=manifest_sha, cache_root=str(parent.parent/'basis_cache'))
    audited = {}
    for path in sorted(OLD.glob('tau*/status/bootstrap.json')):
        receipt = json.loads(path.read_text())
        assert receipt['status'] == 'PASS' and receipt['nconf'] == 120
        ledger_path = Path(receipt['raw_ledger'])
        assert common.sha256(ledger_path) == receipt['raw_ledger_sha256']
        upstream[str(path)] = common.sha256(path)
        with ledger_path.open(newline='') as stream:
            audited[receipt['tau64']] = {entry['conf'] for entry in csv.DictReader(stream)}
    assert set(audited) == set(common.FLOWS64)
    confs = sorted(set.intersection(*audited.values()), key=int)
    assert len(confs) == 120
    schedules, rows = {}, []
    library_digest = common.sha256(common.QUDA_LIBRARY)
    for slot, conf in enumerate(confs):
        for tau in common.FLOWS64:
            row = dict(settings[conf, tau])
            peram_records = [record for record in row['inputs'] if record.get('shape') == [72,4,4,650,650]]
            assert len(peram_records) == len(row['endpoint_times']) and peram_records
            parent_peram = Path(peram_records[0]['path']).parents[1]
            sample_peram = common.PERAM_ROOT/conf/Path(peram_records[0]['path']).name
            root = common.PERAM_ROOT if sample_peram.is_file() else parent_peram
            sample = root/conf/sample_peram.name
            assert sample.is_file(), sample
            row.update(task=len(rows), array_slot=slot//3, peram_root=str(root), parent_task=row['task'])
            assert row['quda_library_sha256'] == library_digest
            config = common.config_for(row)
            assert row['tag'] == config.tag
            assert config.basis_done_path(0).is_file() and (config.gauge_flow_root/'index.json').is_file()
            rows.append(row)
            schedules.setdefault(tau, {key: row[key] for key in ('tau64','flow_time_a2','epsilon','nstep','tf_fm2','radius_fm','window')})
    copied = sorted([*ROOT.glob('*.py'), *ROOT.glob('*.slurm'), *ROOT.glob('reference/*.py')])
    common.atomic_json(ROOT/'request.json', dict(ensemble='C24P29', confs=confs, momenta=list(common.MOMENTA),
                       peram_root=str(common.PERAM_ROOT), schedule=list(schedules.values()),
                       files_sha256={str(path.relative_to(ROOT)): common.sha256(path) for path in copied},
                       upstream_sha256=upstream))
    common.atomic_json(ROOT/'manifest.json', dict(schema=common.SCHEMA, confs=confs, a_fm=common.A_FM,
        momenta_z=list(common.MOMENTA), peram_root=str(common.PERAM_ROOT), weight_scheme=common.SCHEME,
        tasks=rows, basis_schema=common.BASIS_SCHEMA, algebra_relative_l2_gate=2e-10,
        quda_library_path=str(common.QUDA_LIBRARY.resolve()), quda_library_sha256=library_digest,
        request_sha256=common.sha256(ROOT/'request.json')))
    with (ROOT/'task_manifest.csv').open('w', newline='') as stream:
        fields = ['task','array_slot','conf','tau64','flow_time_a2','epsilon','nstep','window','radius_fm','tag','cache_root','peram_root']
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print('PLAN_READY', len(confs), len(rows), flush=True)


if __name__ == '__main__':
    freeze()
