"""Check allocation, transfer, FP64 arithmetic and FFT on the allocated GPU."""
import json
import os
from pathlib import Path
import socket
import time
import traceback

root = Path(__file__).resolve().parent
job = os.environ['SLURM_JOB_ID']
report = dict(job_id=job, host=socket.gethostname(),
              cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
              started=time.strftime('%Y-%m-%d %H:%M:%S %z'), stages=[])
exit_code = 0
try:
    print('Importing NumPy/CuPy', flush=True)
    import numpy as np
    import cupy as cp
    report.update(cupy_version=cp.__version__, cuda_driver=cp.cuda.runtime.driverGetVersion(),
                  cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), device_count=cp.cuda.runtime.getDeviceCount())
    print(json.dumps(report, indent=2), flush=True)
    assert report['device_count'] >= 1
    with cp.cuda.Device(0):
        prop = cp.cuda.runtime.getDeviceProperties(0)
        name = prop['name']
        report['device_name'] = name.decode() if isinstance(name, bytes) else str(name)
        print('Allocating and copying 64 MiB', flush=True)
        n = 8*1024*1024
        data = cp.arange(n, dtype=cp.float64)
        value = float(cp.sum(data).get())
        expected = n*(n-1)/2
        assert value == expected, (value, expected)
        host = cp.asnumpy(data)
        np.testing.assert_array_equal(host, np.arange(n, dtype=np.float64))
        report['stages'].append('Allocation, kernel, reduction and host transfer passed')
        del data, host
        cp.get_default_memory_pool().free_all_blocks()
        print('Checking GEMM, FFT and synchronized kernels', flush=True)
        gen = cp.random.RandomState(20261207)
        a = gen.standard_normal((512,512), dtype=cp.float64)
        product = a@a.T
        reference = cp.asnumpy(a)
        np.testing.assert_allclose(cp.asnumpy(product), reference@reference.T, rtol=2e-11, atol=2e-10)
        x = gen.standard_normal((32,32,32), dtype=cp.float64)
        restored = cp.fft.ifftn(cp.fft.fftn(x)).real
        fft_error = float(cp.max(cp.abs(restored-x)).get())
        assert fft_error < 1e-11
        start = time.monotonic()
        for iteration in range(40):
            answer = a@a.T
            assert bool(cp.isfinite(answer).all().get())
            cp.cuda.runtime.deviceSynchronize()
        report.update(fft_max_error=fft_error, gemm_iterations=40, elapsed_seconds=time.monotonic()-start)
        report['stages'].append('FP64 GEMM, 3D FFT and 40 synchronized GEMMs passed')
        free, total = cp.cuda.runtime.memGetInfo()
        report.update(free_device_bytes=int(free), total_device_bytes=int(total), status='PASS')
except BaseException as error:
    exit_code = 1
    report.update(status='FAIL', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
    traceback.print_exc()
finally:
    report['finished'] = time.strftime('%Y-%m-%d %H:%M:%S %z')
    output = root/'runs'/f'{job}.json'
    output.write_text(json.dumps(report, indent=2)+'\n')
    if report.get('status') == 'PASS':
        (root/'done'/f'{job}.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
raise SystemExit(exit_code)
