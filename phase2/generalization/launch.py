# -*- coding: utf-8 -*-
"""Group D job queue (priority order D1 -> D2 -> D4 -> D3). Skips jobs with done.flag.
python launch.py [stage ...] --par 10
Per-fold G (lr 1e-3) comes from algos/reinforce/sel.json (inner_val selection, unchanged)."""
import argparse
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.expanduser("~/aecrl/.venv/bin/python")
SEL = json.load(open(os.path.expanduser("~/aecrl/algos/reinforce/sel.json")))
F, S = range(5), range(5)


def G(mm, f):
    return SEL["mu%.2f" % mm][str(f)]["G"]


def name(d):
    return "_".join("%s%s" % (k, v) for k, v in d.items())


def jobs(stage):
    J = []
    if stage == "D1":
        for fr in (1.0, 0.25, 0.5, 0.75, 0.1):
            for mm in (0.5, 0.0):
                J += [("D1", dict(mu_mult=mm, train_frac=fr), f, s) for f in F for s in S]
    if stage == "D2":
        for h in ("", "32,32", "128,128"):
            for mm in (0.5, 0.0):
                J += [("D2", dict(mu_mult=mm, hidden=h or "lin"), f, s) for f in F for s in S]
    if stage == "D4":
        for rw in ("v1", "v23"):
            J += [("D4vote", dict(mu_mult=0.5, reward=rw), f, s) for f in F for s in S]
        for i in S:
            J += [("D4init", dict(mu_mult=0.5, init_seed=i), f, 0) for f in F]
            J += [("D4samp", dict(mu_mult=0.5, init_seed=0, sseed=i), f, i) for f in F]
            J += [("D4boot", dict(mu_mult=0.5, boot=i), f, 0) for f in F]
    if stage == "D3":
        for extra in (dict(wd=1e-3), dict(wd=1e-2), dict(obs_dropout=0.1), dict(obs_dropout=0.3),
                      dict(ent=0.0), dict(ent=0.03), dict(patience=1000)):
            J += [("D3", dict(mu_mult=0.5, **extra), f, s) for f in F for s in S]
    return J


def cmd(stage, d, f, s):
    out = os.path.join(HERE, "runs", stage, name(d), "f%d_s%d" % (f, s))
    args = [PY, "-W", "ignore", os.path.join(HERE, "gen_job.py"), "--G", str(G(d["mu_mult"], f)),
            "--fold", str(f), "--seed", str(s), "--out", out]
    for k, v in d.items():
        if k == "sseed":
            continue
        if k == "hidden" and v == "lin":
            v = ""
        args += ["--" + k, str(v)]
    return out, args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="*", default=["D1", "D2", "D4", "D3"])
    ap.add_argument("--par", type=int, default=10)
    a = ap.parse_args()
    Q = []
    for st in a.stages:
        Q += [cmd(*j) for j in jobs(st)]
    Q = [q for q in Q if not os.path.exists(os.path.join(q[0], "done.flag"))]
    print("jobs", len(Q), flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    run, t0, nd = [], time.time(), 0
    while Q or run:
        while Q and len(run) < a.par:
            out, args = Q.pop(0); os.makedirs(out, exist_ok=True)
            lg = open(os.path.join(out, "log.txt"), "w")
            run.append((subprocess.Popen(["nice", "-n", "19"] + args, stdout=lg, stderr=subprocess.STDOUT, env=env), out, lg))
        time.sleep(1)
        for p in list(run):
            if p[0].poll() is not None:
                run.remove(p); p[2].close(); nd += 1
                if p[0].returncode != 0:
                    print("FAIL", p[1], flush=True)
                if nd % 25 == 0:
                    print("done %d left %d  %.0fs" % (nd, len(Q) + len(run), time.time() - t0), flush=True)
    print("all done %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
