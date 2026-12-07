# -*- coding: utf-8 -*-
"""Job queue: runs train_job.py jobs with <= --par concurrent CPU processes (1 thread each), skipping jobs
that already have done.flag (resume = re-run this script). Waves:
  grid    : P2, P1 x 5 folds x eps{0.1,0.2,0.3} x c2{0,0.01,0.05} x 5 seeds          (HP selection + main)
  control : reward-shuffle control, P2/P1, default HP (0.2, 0.01), 5 folds x 5 seeds
  diag    : 200k-step budget (P2/P1, default HP, 5 folds x 2 seeds); net size linear / 128x128 (P1, 3 seeds)
  explore : selected-per-fold HP of P1 applied to M1 (mu=1.0mu*), B1m05, K2m0 (5 folds x 5 seeds)
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.expanduser("~/aecrl/.venv/bin/python")
EPS = (0.1, 0.2, 0.3)
C2 = (0.0, 0.01, 0.05)


def jd(wave, setting, fold, eps, c2, seed, extra=""):
    return os.path.join(HERE, "runs", wave, setting, "f%d" % fold, "e%g_c%g%s" % (eps, c2, extra), "s%d" % seed)


def jobs(wave):
    J = []
    if wave == "grid":
        for st, f, e, c, s in itertools.product(("P2", "P1"), range(5), EPS, C2, range(5)):
            J.append((jd("grid", st, f, e, c, s), ["--setting", st, "--fold", str(f), "--eps", str(e), "--c2", str(c), "--seed", str(s)]))
    elif wave == "control":
        for st, f, s in itertools.product(("P2", "P1"), range(5), range(5)):
            J.append((jd("control", st, f, 0.2, 0.01, s, "_shuffle"), ["--setting", st, "--fold", str(f), "--seed", str(s), "--control", "shuffle"]))
    elif wave == "diag":
        for st, f, s in itertools.product(("P2", "P1"), range(5), range(2)):
            J.append((jd("diag", st, f, 0.2, 0.01, s, "_200k"), ["--setting", st, "--fold", str(f), "--seed", str(s), "--steps", "204800"]))
        for h, f, s in itertools.product(("lin", "128,128"), range(5), range(3)):
            J.append((jd("diag", "P1", f, 0.2, 0.01, s, "_h" + h.replace(",", "x")),
                      ["--setting", "P1", "--fold", str(f), "--seed", str(s), "--hidden", "" if h == "lin" else h]))
    elif wave == "explore":
        sel = json.load(open(os.path.join(HERE, "runs", "selection.json")))["P1"]
        for st, f, s in itertools.product(("M1", "B1m05", "K2m0"), range(5), range(5)):
            e, c = sel[str(f)]
            J.append((jd("explore", st, f, e, c, s), ["--setting", st, "--fold", str(f), "--eps", str(e), "--c2", str(c), "--seed", str(s)]))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("waves", nargs="+")
    ap.add_argument("--par", type=int, default=12)
    a = ap.parse_args()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", AECRL_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    todo = [j for w in a.waves for j in jobs(w) if not os.path.exists(os.path.join(j[0], "done.flag"))]
    print("%s: %d jobs to run" % (time.strftime("%H:%M:%S"), len(todo)), flush=True)
    run, done, fail, t0 = [], 0, 0, time.time()
    while todo or run:
        while todo and len(run) < a.par:
            out, args = todo.pop(0)
            os.makedirs(out, exist_ok=True)
            lf = open(os.path.join(out, "train.log"), "w")
            p = subprocess.Popen(["nice", "-n", "19", PY, "-W", "ignore", os.path.join(HERE, "train_job.py"), *args, "--out", out],
                                 stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=HERE)
            run.append((p, out, lf))
        time.sleep(1.0)
        for item in list(run):
            p, out, lf = item
            if p.poll() is not None:
                lf.close(); run.remove(item)
                if p.returncode == 0 and os.path.exists(os.path.join(out, "done.flag")):
                    done += 1
                else:
                    fail += 1; print("FAIL rc=%s %s" % (p.returncode, out), flush=True)
                if (done + fail) % 25 == 0:
                    print("%s done %d fail %d left %d running %d (%.0fs)" % (time.strftime("%H:%M:%S"), done, fail, len(todo), len(run), time.time() - t0), flush=True)
    print("%s ALL FINISHED done %d fail %d (%.0fs)" % (time.strftime("%H:%M:%S"), done, fail, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
