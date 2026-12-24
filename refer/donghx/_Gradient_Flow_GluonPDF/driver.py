"""Launch four workers and retain stage wall time and I/O receipts."""
import argparse
from contextlib import ExitStack
import os
import shutil
import subprocess
import sys
from time import perf_counter, sleep

from setup_paths import ROOT, TASK, local_dir, run_dir, test_cfg
from common import atomic_json, check_inputs, load_manifest


def launch(program, mode):
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(visible) == len(set(visible)) == 4, visible
    with ExitStack() as stack:
        children = []
        started = perf_counter()
        try:
            for worker, gpu in enumerate(visible):
                tune = local_dir() / f"quda{worker}"
                tune.mkdir(exist_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, QUDA_RESOURCE_PATH=str(tune))
                logfile = stack.enter_context((run_dir() / f"{program}{worker}.log").open("w"))
                children.append(subprocess.Popen(
                    [sys.executable, "-B", "-u", str(ROOT / f"{program}.py"), mode, str(worker)],
                    env=env, stdout=logfile, stderr=subprocess.STDOUT))
            while any(child.poll() is None for child in children):
                for i, child in enumerate(children):
                    if child.returncode not in (0, None):
                        raise RuntimeError((program, i, child.returncode))
                sleep(1)
            codes = [child.wait() for child in children]
            if any(codes):
                raise RuntimeError((program, codes))
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                if child.poll() is None:
                    try:
                        child.wait(10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
    return perf_counter()-started


def read_json(path):
    import json
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("baseline", "optimized", "smoke"))
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    mode = "optimized" if smoke else args.mode
    os.environ["BENCH_SMOKE"] = str(int(smoke))
    job = os.environ["SLURM_JOB_ID"]
    out = run_dir()
    out.mkdir(parents=True, exist_ok=False)
    result = dict(job=job, mode=args.mode, host=os.uname().nodename, status="RUNNING")
    receipt = out / "run.json"
    started = perf_counter()
    row = load_manifest()["tasks"][TASK]
    check_inputs(row)
    result.update(conf=row["conf"], radius_fm=row["radius_fm"], tau_a2=row["flow_time_a2"],
                  scratch_free_bytes=shutil.disk_usage(local_dir()).free)
    if mode == "optimized" and result["scratch_free_bytes"] < 75*1024**3:
        raise RuntimeError("The cropped perambulators, eigenvectors and basis need about 70 GiB of local space")
    atomic_json(receipt, result)
    if mode == "optimized":
        from io_stage import stage
        result["input_stage"] = stage(row)
        atomic_json(receipt, result)
    result["basis_wall_seconds"] = launch("basis_worker", mode)
    result["basis"] = [read_json(out / f"basis_worker{i}.json") for i in range(4)]
    assert all(x["status"] == "PASS" for x in result["basis"])
    result["basis_columns"] = sum(len(x["completed"]) for x in result["basis"])
    cfg = test_cfg(row, mode)
    result["intermediate"] = dict(location="local" if mode == "optimized" else "shared",
                                  files=sum(p.is_file() for p in cfg.root.rglob("*")),
                                  bytes=sum(p.stat().st_size for p in cfg.root.rglob("*.npy")))
    atomic_json(receipt, result)
    result["correlator_wall_seconds"] = launch("corr_worker", mode)
    result["correlators"] = [read_json(out / f"corr_worker{i}.json") for i in range(4)]
    assert all(x["status"] == "PASS" for x in result["correlators"])
    assert len({x["pci_bus"] for x in result["correlators"]}) == 4
    result["correlator_cases"] = sum(len(x["cases"]) for x in result["correlators"])
    assert result["correlator_cases"] == (4 if smoke else 252)
    assert result["basis_columns"] == (4 if smoke else 70)
    result["max_relative_l2"] = max(value for worker in result["correlators"] for case in worker["cases"].values()
                                    for value in case["relative_l2"].values())
    result["output_npz_bytes"] = sum(c["output_bytes"] for w in result["correlators"] for c in w["cases"].values())
    result["wall_seconds"] = perf_counter()-started
    result["status"] = "PASS"
    atomic_json(receipt, result)
    atomic_json(ROOT / "done" / f"{args.mode}_{job}.json", result)
    print("FOUR_GPU_PASS", args.mode, job, result["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
