# -*- coding: utf-8 -*-
"""Parallel CPU job runner for DDQN (each job = 1 process x 1 thread, nice 19, skip if done.flag).

python run_grid.py grid   --mu_mult 0.5 0 1.0 --workers 10        # HP grid lr{1e-4,5e-4,1e-3} x sync{250,500}
python run_grid.py extra  --workers 10                              # ablations with the per-fold selected HP
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ALG = os.path.dirname(os.path.abspath(__file__))
PY = os.path.expanduser("~/aecrl/.venv/bin/python")
LRS, SYNCS, SEEDS, FOLDS = (1e-4, 5e-4, 1e-3), (250, 500), range(5), range(5)


def grid_jobs(mu_mults, B=3, arms="DEP", prefix="main"):
    jobs = []
    for mm in mu_mults:
        tag = "%s_B%d_mu%.2f%s" % (prefix, B, mm, "" if arms == "DEP" else "_K2")
        for lr, sy, f, s in itertools.product(LRS, SYNCS, FOLDS, SEEDS):
            jobs.append(["--tag", tag, "--mu_mult", str(mm), "--B", str(B), "--arms", arms, "--lr", str(lr),
                         "--sync", str(sy), "--fold", str(f), "--seed", str(s)])
    return jobs


def selected(tag):
    """per-fold HP selected on inner_val (written by analyze.py select)."""
    return json.load(open(os.path.join(ALG, "runs", tag, "selection.json")))


def extra_jobs():
    jobs = []
    for mm in (0.5, 0.0):
        tag = "main_B3_mu%.2f" % mm
        sel = selected(tag)
        for f, s in itertools.product(FOLDS, SEEDS):
            lr, sy = sel["per_fold"][str(f)]
            base = ["--mu_mult", str(mm), "--B", "3", "--lr", str(lr), "--sync", str(sy), "--fold", str(f), "--seed", str(s)]
            jobs.append(["--tag", "abl_vanilla_mu%.2f" % mm, "--double", "0"] + base)
            jobs.append(["--tag", "ctl_shuffle_mu%.2f" % mm, "--shuffle", "1"] + base)
            if mm == 0.5:
                jobs.append(["--tag", "sens_h128_mu%.2f" % mm, "--hidden", "128", "128"] + base)
                jobs.append(["--tag", "sens_lin_mu%.2f" % mm, "--hidden"] + base)
    # Pareto: HP fixed at the mu=0.5 selection (formulation: selection only in the main setting)
    sel = selected("main_B3_mu0.50")
    for mm in (0.1, 0.25, 0.75, 1.5):
        for f, s in itertools.product(FOLDS, (0, 1, 2)):
            lr, sy = sel["per_fold"][str(f)]
            jobs.append(["--tag", "pareto_B3_mu%.2f" % mm, "--mu_mult", str(mm), "--B", "3", "--lr", str(lr),
                         "--sync", str(sy), "--fold", str(f), "--seed", str(s)])
    return jobs


def run(job, logdir):
    name = "_".join(x.strip("-") for x in job).replace("/", "")[:180]
    log = os.path.join(logdir, name + ".log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", AECRL_THREADS="1")
    for attempt in range(2):                                   # re-run failed jobs once
        with open(log, "a") as fh:
            rc = subprocess.call(["nice", "-n", "19", PY, "-W", "ignore", os.path.join(ALG, "train.py")] + job,
                                 stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ALG)
        if rc == 0:
            return 0
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["grid", "extra"])
    ap.add_argument("--mu_mult", type=float, nargs="+", default=[0.5, 0.0, 1.0])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], help="k n: run jobs[k::n] (no overlap between runners)")
    a = ap.parse_args()
    jobs = grid_jobs(a.mu_mult) if a.phase == "grid" else extra_jobs()
    jobs = jobs[a.shard[0]::a.shard[1]]
    logdir = os.path.join(ALG, "logs"); os.makedirs(logdir, exist_ok=True)
    t0 = time.time(); n = len(jobs)
    print("%d jobs, %d workers" % (n, a.workers), flush=True)
    fails = []
    with ThreadPoolExecutor(a.workers) as ex:
        for k, (job, rc) in enumerate(zip(jobs, ex.map(lambda j: run(j, logdir), jobs))):
            if rc != 0:
                fails.append(job)
            if (k + 1) % 10 == 0 or k + 1 == n:
                print("%d/%d done, %d failed, %.1f min" % (k + 1, n, len(fails), (time.time() - t0) / 60), flush=True)
    json.dump(fails, open(os.path.join(logdir, "failed_%s_%d.json" % (a.phase, a.shard[0])), "w"))
    print("ALL DONE", a.phase, "failed", len(fails), flush=True)


if __name__ == "__main__":
    main()
