# -*- coding: utf-8 -*-
"""Parallel queue for state-variant REINFORCE jobs (1 thread each, nice 19, skips done.flag).
  python launch_state.py --states T TS ... --mu 0.5 0 [--shuffle] [--par 12]
Per-fold lr/G = the fold-selected config of algos/reinforce (sel.json), identical across states.
"""
import argparse
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("STATE_PY", os.path.expanduser("~/aecrl/.venv/bin/python"))
SEL = json.load(open(os.path.join(os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl")), "algos", "reinforce", "sel.json")))


def tag(state, mm, shuf):
    return "%s_mu%.2f%s" % (state.replace(";", "__").replace("=", "-").replace(":", "-").replace("+", "."), mm, "_shuf" if shuf else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--mu", nargs="+", type=float, default=[0.5, 0.0])
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--par", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    jobs = []
    for st in a.states:
        for mm in a.mu:
            for f in range(5):
                c = SEL["mu%.2f" % mm][str(f)]
                for s in range(a.seeds):
                    out = os.path.join(HERE, "runs", tag(st, mm, a.shuffle), "f%d_s%d" % (f, s))
                    if os.path.exists(os.path.join(out, "done.flag")):
                        continue
                    cmd = ([] if os.name == "nt" else ["nice", "-n", "19"]) + [PY, "-W", "ignore", os.path.join(HERE, "run_state_job.py"), "--state", st,
                           "--lr", str(c["lr"]), "--G", str(c["G"]), "--mu_mult", str(mm), "--B", "3",
                           "--fold", str(f), "--seed", str(s), "--out", out] + (["--shuffle"] if a.shuffle else [])
                    jobs.append((cmd, out))
    print("jobs:", len(jobs), flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    run, t0, nfail = [], time.time(), 0
    while jobs or run:
        while jobs and len(run) < a.par:
            cmd, out = jobs.pop(0); os.makedirs(out, exist_ok=True)
            run.append((subprocess.Popen(cmd, env=env, stdout=open(out + "/log.txt", "w"), stderr=subprocess.STDOUT), out))
        time.sleep(1)
        for p, out in list(run):
            if p.poll() is not None:
                run.remove((p, out))
                if p.returncode != 0:
                    nfail += 1; print("FAIL", out, flush=True)
    print("all done %.0fs fails %d" % (time.time() - t0, nfail), flush=True)


if __name__ == "__main__":
    main()
