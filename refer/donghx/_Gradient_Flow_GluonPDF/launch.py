"""Run one conf-flow task on four GPUs using the original progress ledger."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

import settings as s


def launch(kind, ensemble, task, logdir):
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == len(set(devices)) == 4
    with ExitStack() as stack:
        children = []
        try:
            for worker, gpu in enumerate(devices):
                tune = Path(os.environ["QGF_JOB_SCRATCH"]) / f"quda{worker}"
                tune.mkdir(exist_ok=True, parents=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, QUDA_RESOURCE_PATH=str(tune))
                stdout = stack.enter_context((logdir / f"{kind}{worker}.log").open("a"))
                children.append(subprocess.Popen(
                    [sys.executable,"-B","-u",__file__,ensemble,str(task),"--worker",kind,str(worker)],
                    env=env, stdout=stdout, stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in children):
                if any(p.returncode not in (0,None) for p in children):
                    raise RuntimeError((ensemble,task,kind,[p.returncode for p in children]))
                sleep(1)
            if any(p.wait() for p in children):
                raise RuntimeError((ensemble,task,kind,[p.returncode for p in children]))
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for p in children:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def audit(common,row):
    currents = []
    for t in common.CURRENTS:
        results = {(sep,dt): common.read_case(row,t,sep,dt)
                   for sep,dt,*_ in s.cases(common,t)}
        info = dict(t_current=t,verified_cases=len(results))
        if s.LABEL != "E32P29":
            checks = results[7,3][-1]["real_H_and_Wick_regressions"]
            assert len(checks) == 1+6*len(common.MOMENTA)
            info["regressions"] = checks
        currents.append(info)
    assert sum(x["verified_cases"] for x in currents) == 252
    return currents


def production(common,row,manifest):
    ensemble, task, job = s.LABEL,row["task"],os.environ["SLURM_JOB_ID"]
    logdir = s.ROOT/"runs"/job/f"{ensemble}_task{task}"
    logdir.mkdir(parents=True,exist_ok=True)
    marker = s.SOURCE/"status"/f"task{task}.json"
    lock = s.SOURCE/"locks"/f"task{task}.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        common.check_inputs(row)
        if not marker.exists():
            from correlators import stage
            launch("basis",ensemble,task,logdir)
            stage(common,row)
            launch("correlators",ensemble,task,logdir)
            currents = audit(common,row)
            common.check_inputs(row)
            common.atomic_json(marker,dict(status="PASS",task=task,conf=row["conf"],
                              flow_time_a2=row["flow_time_a2"],case_count=252,currents=currents,
                              manifest_sha256=common.manifest_hash(),job=job,smoke=False,
                              momenta=list(common.MOMENTA),contraction_backend="cuda_reuse"))
        else:
            old = json.loads(marker.read_bytes())
            assert old["status"]=="PASS" and old["task"]==task and old["conf"]==row["conf"]
            assert old["flow_time_a2"]==row["flow_time_a2"] and old["case_count"]==252
            assert old["manifest_sha256"]==common.manifest_hash()
        common.atomic_json(s.ROOT/"done"/f"{ensemble}_task{task}.json",json.loads(marker.read_bytes()))
        print("TASK_PASS",ensemble,task,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ensemble",choices=s.SOURCES)
    parser.add_argument("task",type=int)
    parser.add_argument("--worker",nargs=2)
    parser.add_argument("--smoke", choices=("basis","correlators"))
    args = parser.parse_args()
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Slurm allocation required")
    common = s.configure(args.ensemble)
    manifest = common.load_manifest()
    assert 0 <= args.task < len(manifest["tasks"])
    row = manifest["tasks"][args.task]
    assert row["task"] == args.task
    if args.smoke:
        common.check_inputs(row)
        if args.smoke == "basis":
            import basis
            basis.run(common,row,manifest,0,smoke=True)
        else:
            import correlators
            correlators.run(common,row,manifest,0,smoke=True)
            common.atomic_json(s.ROOT/"done"/f"{args.ensemble}_gpu_regression.json",
                               dict(status="PASS",job=os.environ["SLURM_JOB_ID"],ensemble=args.ensemble,
                                    task=args.task,manifest_sha256=common.manifest_hash()))
    elif args.worker:
        kind, worker = args.worker
        if kind == "basis":
            import basis
            basis.run(common,row,manifest,int(worker))
        else:
            import correlators
            correlators.run(common,row,manifest,int(worker))
    else:
        production(common,row,manifest)


if __name__ == "__main__":
    main()
