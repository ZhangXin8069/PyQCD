"""Measure three-axis fundamental and adjoint lines at strict Landau convergence."""
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'landau_wilson_start0_larger_rf_20261123'
sys.path.insert(0, str(BASE))
import core as c
import segments as s


def load_request():
    lock = ROOT / 'jobs/source_lock.json'
    for path, digest in json.loads(lock.read_bytes())['sha256'].items():
        assert c.sha(path) == digest, path
    return json.loads((ROOT / 'jobs/request.json').read_bytes()), c.sha(lock)


def validate(path, request, ensemble, conf, digest):
    record = json.loads(path.read_bytes())
    assert record['status'] == 'PASS_OVR_PAPER_RADII'
    assert (record['ensemble'], record['conf_id'], record['source_lock_sha256']) == (ensemble, conf, digest)
    config = request['ensembles'][ensemble]
    assert record['method'] == request['method'] and record['precision'] == request['precision']
    measure = record['measurements']
    assert [row['flow'] for row in measure] == config['schedule']
    lines = []
    for row in measure:
        assert 0 <= row['theta'] < request['theta_target']
        artifact = ROOT / row['path']
        assert c.sha(artifact) == row['npz_sha256'], artifact
        with np.load(artifact, allow_pickle=False) as data:
            np.testing.assert_array_equal(data['directions'], ['x', 'y', 'z'])
            np.testing.assert_array_equal(data['signs'], [1, -1])
            np.testing.assert_array_equal(data['lengths_a'], np.arange(config['line_nmax']+1))
            array = np.stack([data[rep].real for rep in ('fundamental', 'adjoint')])
            assert array.shape == (2, 3, 2, config['line_nmax']+1)
            assert np.isfinite(array).all() and np.all(array[..., 0] == 1.)
            lines.append(array.mean(axis=(1, 2)))
    return np.asarray(lines)


def run(ensemble, index):
    request, digest = load_request()
    config = request['ensembles'][ensemble]
    item = config['items'][index]
    conf = item['conf_id']
    marker = ROOT / 'done' / ensemble / f'conf{conf}.json'
    if marker.exists():
        validate(marker, request, ensemble, conf, digest)
        print('ALREADY_COMPLETE', ensemble, conf, flush=True)
        return
    import cupy as cp
    import pyquda
    from pyquda.enum_quda import QudaPrecision, QudaReconstructType
    from pyquda.field import LatticeGauge, LatticeInfo
    from pyquda_utils.io import readILDGGauge

    assert os.environ['SLURM_JOB_PARTITION'] == request['partition']
    assert socket.gethostname().split('.')[0] in ('gpu025', 'gpu026', 'gpu027', 'gpu029')
    assert cp.cuda.runtime.getDeviceCount() == 1 and not cp.cuda.runtime.is_hip
    device = str(cp.cuda.runtime.getDeviceProperties(0)['name'])
    assert 'A100' in device and pyquda.__version__ == '0.10.54'
    pyquda.init(grid_size=[1, 1, 1, 1], backend='cupy')
    assert pyquda.getMPISize() == 1
    c.cp, c.np = cp, np
    c.LatticeGauge, c.LatticeInfo = LatticeGauge, LatticeInfo
    c.QudaPrecision, c.QudaReconstructType = QudaPrecision, QudaReconstructType
    c.CONTRACT = config['contract']
    assert c.identity(item['gauge']) == item['identity']

    output = ROOT / 'runs' / ensemble / f'conf{conf}' / f"job{os.environ['SLURM_JOB_ID']}_{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True)
    if index == config['pilot_index']:
        c.write_json(output / 'tiny_contract.json', c.tiny_contract())
    deadline = time.monotonic() + request['conf_budget_seconds']
    flow = c.prepare(readILDGGauge(item['gauge'], checksum=True))
    assert list(flow.latt_info.global_size) == config['lattice']
    measurements = []
    for step in config['schedule']:
        output_flow = output / f"rf{step['rf_fm']:.2f}"
        output_flow.mkdir()
        flow.wilsonFlow(step['steps'], step['epsilon'], compute_plaquette=False, compute_qcharge=False)
        flow_hash = s.data_hash(flow)
        links = c.to_lex(flow)
        closed = c.closed_loops(links)
        del links
        gauge = c.prepare(flow.copy())
        # The shared segment recorder requires a Python float to get a Python bool.
        phase = s.phase(gauge, 'OVR', math.nextafter(request['theta_target'], 0.),
                        request['max_ovr_steps'], output_flow, 'ovr', deadline, save_failure=False)
        if not phase['converged']:
            raise RuntimeError(f"{ensemble} conf{conf} {step['rf_fm']}: {phase['status']} theta={phase['final']['theta']}")
        quality, _, _ = c.measure(gauge, output_flow, 'W', closed)
        assert quality['theta'] < request['theta_target'] and s.data_hash(flow) == flow_hash
        measurements.append(dict(quality, flow=step, path=str((output_flow/'W.npz').relative_to(ROOT)),
                                 ovr_iterations=phase['iterations'], unfixed_sha256=flow_hash))
        del gauge
        cp.get_default_memory_pool().free_all_blocks()
        c.write_json(output / 'progress.json', measurements)
    assert c.identity(item['gauge']) == item['identity']
    result = dict(status='PASS_OVR_PAPER_RADII', ensemble=ensemble, conf_id=conf, device=device,
                  job_id=os.environ['SLURM_JOB_ID'], measurements=measurements, source_lock_sha256=digest,
                  input_identity=item['identity'], precision=request['precision'], method=request['method'])
    checked = output / 'complete.json'
    c.write_json(checked, result)
    validate(checked, request, ensemble, conf, digest)
    c.write_json(marker, result)
    print('COMPLETE', ensemble, conf, flush=True)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
