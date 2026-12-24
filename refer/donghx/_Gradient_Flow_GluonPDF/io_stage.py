"""Read each cropped time block once for all four GPU workers."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import resource

import numpy as np

from setup_paths import NE, NV, config_for, input_plan, local_dir, run_dir, TASK
from common import atomic_json, check_inputs, load_manifest
from flow_common_l32x96 import atomic_npy


def counters():
    values = dict(line.split(":") for line in Path("/proc/self/io").read_text().splitlines())
    return {**{key: int(values[key]) for key in ("rchar", "wchar", "read_bytes", "write_bytes")},
            "major_faults": resource.getrusage(resource.RUSAGE_SELF).ru_majflt}


def delta(before, after):
    return {key: after[key]-value for key, value in before.items()}


def stage(row):
    started, before = perf_counter(), counters()
    cfg = config_for(row)
    shared = local_dir() / "inputs"
    shared.mkdir(parents=True, exist_ok=True)

    def write_time(item):
        t, times = item
        start = perf_counter()
        peram = np.load(cfg.peram_path(t), mmap_mode="r")
        crop = np.ascontiguousarray(peram[:, :, :, :NV, :NE][times])
        atomic_npy(shared / f"peram_{t}.npy", crop)
        eig = np.load(cfg.eigen_path(t), mmap_mode="r")[:NE]
        atomic_npy(shared / f"eigen_{t}.npy", eig)
        return str(t), dict(times=times, peram_bytes=crop.nbytes, eigen_bytes=eig.nbytes,
                            seconds=perf_counter()-start)

    with ThreadPoolExecutor(max_workers=4) as pool:
        items = dict(pool.map(write_time, input_plan(row).items()))
    atomic_json(shared / "index.json", items)
    result = dict(files=len(items)*2, perambulator_times=len(items),
                  payload_bytes=sum(x["peram_bytes"]+x["eigen_bytes"] for x in items.values()),
                  seconds=perf_counter()-started, process_io=delta(before, counters()), inputs=items)
    atomic_json(run_dir() / "input_stage.json", result)
    print("STAGING_PASS", result["seconds"], result["payload_bytes"], flush=True)
    return result


class LocalInputs:
    def __init__(self):
        self.path = local_dir() / "inputs"
        self.times = json.loads((self.path / "index.json").read_text())
        self.maps = {}

    def peram(self, t):
        if t not in self.maps:
            data = np.load(self.path / f"peram_{t}.npy", mmap_mode="r")
            self.maps[t] = data, {s: i for i, s in enumerate(self.times[str(t)]["times"])}
        return self.maps[t]

    def eigen(self, t):
        return np.load(self.path / f"eigen_{t}.npy", mmap_mode="r")


if __name__ == "__main__":
    row = load_manifest()["tasks"][TASK]
    check_inputs(row)
    stage(row)
