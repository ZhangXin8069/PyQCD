from threading import Event, Thread
from time import perf_counter

import numpy as np


def error(reference, actual, label, tolerance):
    ref, got = np.asarray(reference), np.asarray(actual)
    assert ref.shape == got.shape, (label, ref.shape, got.shape)
    assert ref.dtype == got.dtype and np.isfinite(ref).all() and np.isfinite(got).all(), label
    delta = np.abs(ref - got)
    rel = float(np.linalg.norm(delta.ravel()) / max(float(np.linalg.norm(ref.ravel())), 1e-300))
    result = dict(relative_L2=rel, max_absolute=float(delta.max()),
                  max_absolute_over_reference_peak=float(delta.max()/max(float(np.abs(ref).max()), 1e-300)))
    if max(rel, result["max_absolute_over_reference_peak"]) > tolerance:
        raise AssertionError((label, result, tolerance))
    return result


def measured(cp, function, sample_memory=True):
    cp.cuda.get_current_stream().synchronize()
    before, total = cp.cuda.runtime.memGetInfo()
    samples = [before]
    stop = Event()

    def poll():
        cp.cuda.Device(0).use()
        while not stop.wait(0.02):
            samples.append(cp.cuda.runtime.memGetInfo()[0])

    thread = Thread(target=poll, daemon=True)
    if sample_memory:
        thread.start()
    try:
        tic = perf_counter()
        result = function()
        cp.cuda.get_current_stream().synchronize()
        wall = perf_counter() - tic
    finally:
        stop.set()
        if sample_memory:
            thread.join()
    samples.append(cp.cuda.runtime.memGetInfo()[0])
    return result, dict(seconds=wall, peak_device_bytes_sampled=total-min(samples),
                        extra_device_bytes_sampled=before-min(samples))
