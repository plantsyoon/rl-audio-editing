# -*- coding: utf-8 -*-
"""Local (Windows) job queue used after fourier became unreachable (11/28). Same scripts, splits, seeds.
  python localq.py A1 A2 A3p [--n 10]
Each job: python -W ignore <script> <args> ; skipped when <out>/done.flag exists. CPU only, 1 thread/job."""
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           AECRL_ROOT=os.path.join(os.path.dirname(os.path.dirname(HERE)), "aecrl"))


def jobs(tag):
    J = []
    if tag == "A1":
        for s in range(5):
            for f in range(5):
                for m in ("0.5", "0", "0.25", "1.0"):
                    for w in ("0.5", "0.6", "0.7", "0.8", "0.9"):
                        J.append(("run_w.py", ["--w", w, "--beta", "0", "--mu_mult", m, "--fold", str(f), "--seed", str(s)],
                                  "runs/A1/w%s_b0_mu%s/f%d_s%d" % (w, m, f, s)))
    if tag == "A2":
        for s in range(5):
            for f in range(5):
                for w in ("0.6", "0.5"):
                    for b in ("0.1", "0.25", "0.5", "1.0"):
                        J.append(("run_w.py", ["--w", w, "--beta", b, "--mu_mult", "0.5", "--fold", str(f), "--seed", str(s)],
                                  "runs/A2/w%s_b%s_mu0.5/f%d_s%d" % (w, b, f, s)))
    if tag == "A3p":
        for s in (0, 1):
            for f in range(5):
                for t in ("0.8363", "0.85", "0.87"):
                    for b in ("0.25", "0.15"):
                        for l in ("0.05", "0.2"):
                            J.append(("run_lag.py", ["--tau", t, "--budget", b, "--lr_dual", l, "--fold", str(f), "--seed", str(s)],
                                      "runs/A3p/t%s_b%s_l%s/f%d_s%d" % (t, b, l, f, s)))
    if tag.startswith("A3main:"):            # A3main:lr_dual
        l = tag.split(":")[1]
        for s in range(5):
            for f in range(5):
                for t in ("0.8363", "0.85", "0.87"):
                    for b in ("0.25", "0.15"):
                        J.append(("run_lag.py", ["--tau", t, "--budget", b, "--lr_dual", l, "--fold", str(f), "--seed", str(s)],
                                  "runs/A3/t%s_b%s_l%s/f%d_s%d" % (t, b, l, f, s)))
    if tag.startswith("P5:"):                # P5:w:beta:mu
        _, w, b, m = tag.split(":")
        for s in range(5):
            for f in range(5):
                J.append(("run_ppo_w.py", ["--w", w, "--beta", b, "--mu_mult", m, "--fold", str(f), "--seed", str(s)],
                          "runs/P5/w%s_b%s_mu%s/f%d_s%d" % (w, b, m, f, s)))
    return J


def run(j):
    script, args, out = j
    if os.path.exists(os.path.join(HERE, out, "done.flag")):
        return 0
    os.makedirs(os.path.join(HERE, out), exist_ok=True)
    with open(os.path.join(HERE, out, "log.txt"), "w") as lg:
        p = subprocess.run([PY, "-W", "ignore", script] + args + ["--out", out], cwd=HERE, env=ENV, stdout=lg, stderr=subprocess.STDOUT,
                           creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    return p.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tags", nargs="+"); ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    for t in a.tags:
        J = jobs(t)
        with ThreadPoolExecutor(a.n) as ex:
            rc = list(ex.map(run, J))
        print(t, "done", len(J), "failed", sum(r != 0 for r in rc), flush=True)
