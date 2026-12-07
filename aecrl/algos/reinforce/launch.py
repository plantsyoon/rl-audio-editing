# -*- coding: utf-8 -*-
"""Job queue: runs run_job.py configurations as parallel CPU processes (1 thread each), skipping jobs
with done.flag (resume = relaunch). Usage: python launch.py <stage> [--par 6]
Stages:
  sel    : main grid lr{1e-4,3e-4,1e-3} x G{1,4,8}, mu in {0, 0.5} mu*, B=3, K=3, 5 folds x 5 seeds
  abl    : vanilla REINFORCE (no baseline) G=1, lr grid, mu 0.5  + reward-shuffle control (needs sel.json)
  ext    : Pareto mu {0.1,0.25,0.75,1.0,1.5}, B=1, K=2, sensitivity (hidden, reward, w/beta) with the
           per-fold selected config (needs sel.json written by aggregate.py --select)
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
PY = os.path.expanduser("~/aecrl/.venv/bin/python")
LRS = (1e-4, 3e-4, 1e-3)
GS = (1, 4, 8)
FOLDS = range(5)
SEEDS = range(5)


def name(d):
    keys = ["mu_mult", "B", "arms", "lr", "G", "baseline", "hidden", "reward", "w", "beta", "shuffle"]
    return "_".join("%s%s" % (k, d[k]) for k in keys if k in d)


def jobs_sel():
    J = []
    for mm in (0.5, 0.0):
        for lr in LRS:
            for G in GS:
                for f in FOLDS:
                    for s in SEEDS:
                        J.append(dict(tag="sel", mu_mult=mm, B=3, arms="DEP", lr=lr, G=G, fold=f, seed=s))
    return J


def selected():
    return json.load(open(os.path.join(HERE, "sel.json")))     # {"mu0.50": {fold: {lr, G}}, "mu0.00": ...}


def jobs_abl():
    J = []
    for lr in LRS:
        for f in FOLDS:
            for s in SEEDS:
                J.append(dict(tag="abl_none", mu_mult=0.5, B=3, arms="DEP", lr=lr, G=1, baseline="none", fold=f, seed=s))
    sel = selected()
    for mm in (0.5, 0.0):
        for f in FOLDS:
            c = sel["mu%.2f" % mm][str(f)]
            for s in SEEDS:
                J.append(dict(tag="shuffle", mu_mult=mm, B=3, arms="DEP", lr=c["lr"], G=c["G"], fold=f, seed=s, shuffle=1))
    return J


def jobs_ext():
    J = []; sel = selected()
    for f in FOLDS:
        c = sel["mu0.50"][str(f)]; c0 = sel["mu0.00"][str(f)]
        for s in SEEDS:
            for mm in (0.1, 0.25, 0.75, 1.0, 1.5):
                J.append(dict(tag="pareto", mu_mult=mm, B=3, arms="DEP", lr=c["lr"], G=c["G"], fold=f, seed=s))
            for mm, cc in ((0.0, c0), (0.5, c), (1.0, c)):
                J.append(dict(tag="B1", mu_mult=mm, B=1, arms="DEP", lr=cc["lr"], G=cc["G"], fold=f, seed=s))
            for mm, cc in ((0.0, c0), (0.5, c)):
                J.append(dict(tag="K2", mu_mult=mm, B=2, arms="DEP2", lr=cc["lr"], G=cc["G"], fold=f, seed=s))
            if s < 3:   # sensitivity: 3 seeds, main setting mu=0.5
                for extra in (dict(hidden=""), dict(hidden="128,128"), dict(reward="maj"), dict(w=0.7), dict(beta=0.5)):
                    J.append(dict(tag="sens", mu_mult=0.5, B=3, arms="DEP", lr=c["lr"], G=c["G"], fold=f, seed=s, **extra))
    return J


def jobs_edge():
    """Exploratory only (NOT used for selection): lr above the pre-registered grid edge."""
    return [dict(tag="edge", mu_mult=mm, B=3, arms="DEP", lr=3e-3, G=G, fold=f, seed=s)
            for mm in (0.5, 0.0) for G in (1, 4) for f in FOLDS for s in SEEDS]


def cmd(j):
    out = os.path.join(RUNS, j["tag"], name(j), "f%d_s%d" % (j["fold"], j["seed"]))
    c = [PY, "-W", "ignore", os.path.join(HERE, "run_job.py"), "--out", out]
    for k, v in j.items():
        if k == "tag":
            continue
        if k == "shuffle":
            c.append("--shuffle"); continue
        c += ["--%s" % k, str(v)]
    return c, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--par", type=int, default=6)
    a = ap.parse_args()
    J = {"sel": jobs_sel, "abl": jobs_abl, "ext": jobs_ext, "edge": jobs_edge}[a.stage]()
    todo = [(c, o) for c, o in map(cmd, J) if not os.path.exists(os.path.join(o, "done.flag"))]
    print("%s: %d jobs, %d to run" % (a.stage, len(J), len(todo)), flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    run, t0, nfail = [], time.time(), 0
    while todo or run:
        while todo and len(run) < a.par:
            c, o = todo.pop(0); os.makedirs(o, exist_ok=True)
            lf = open(os.path.join(o, "log.txt"), "w")
            p = subprocess.Popen(["nice", "-n", "19"] + c, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=HERE)
            run.append((p, o, lf))
        time.sleep(1)
        for p, o, lf in list(run):
            if p.poll() is not None:
                lf.close(); run.remove((p, o, lf))
                if p.returncode != 0:
                    nfail += 1; print("FAIL", o, flush=True)
        if int(time.time() - t0) % 60 == 0:
            print("%.0fs left %d running %d fail %d" % (time.time() - t0, len(todo), len(run), nfail), flush=True)
    print("finished %s in %.0fs, failures %d" % (a.stage, time.time() - t0, nfail), flush=True)


if __name__ == "__main__":
    main()
