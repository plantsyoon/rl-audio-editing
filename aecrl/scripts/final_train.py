# -*- coding: utf-8 -*-
"""Final models for the one-shot RL-test evaluation (FREEZE.json). Never reads RL-test.

Stage 1 (select): grid with seed 0 on dev_inner (train inner_train, select inner_val), per setting.
Stage 2 (main):   selected config x seeds 0-4.
All jobs run run_job.py / train_job.py with --final. Outputs: runs/final/<algo>/<setting>/<cfg>/s<seed>/

  python scripts/final_train.py --par 12
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "final")
RF = os.path.join(ROOT, "algos", "reinforce", "run_job.py")
PP = os.path.join(ROOT, "algos", "ppo", "train_job.py")
SETTINGS = {"mu0.50": 0.5, "mu0.00": 0.0}
PPO_SETTING = {"mu0.50": "P1", "mu0.00": "P2"}


def env():
    e = dict(os.environ, AECRL_ROOT=ROOT, PYTHONPATH=ROOT, CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8")
    return e


def job(algo, st, cfg, seed):
    out = os.path.join(OUT, algo, st, cfg_name(algo, cfg), "s%d" % seed)
    if algo == "reinforce":
        lr, m = cfg
        cmd = [sys.executable, "-W", "ignore", RF, "--final", "--lr", str(lr), "--G", str(m),
               "--mu_mult", str(SETTINGS[st]), "--B", "3", "--seed", str(seed), "--out", out]
    else:
        eps, c2 = cfg
        cmd = [sys.executable, "-W", "ignore", PP, "--final", "--setting", PPO_SETTING[st], "--eps", str(eps),
               "--c2", str(c2), "--seed", str(seed), "--out", out]
    return out, cmd


def cfg_name(algo, cfg):
    return ("lr%g_M%d" % cfg) if algo == "reinforce" else ("eps%g_c2%g" % cfg)


def run(args):
    out, cmd = args
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "done.flag")):
        return out, 0
    with open(os.path.join(out, "log.txt"), "w", encoding="utf-8") as lg:
        r = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env(), cwd=os.path.dirname(cmd[3]))
    return out, r.returncode


def val_score(algo, out):
    r = json.load(open(os.path.join(out, "result.json")))
    return r["val_best"]["J_mu"] if algo == "reinforce" else r["best_val_J_mu"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--par", type=int, default=12)
    a = ap.parse_args()
    grids = {"reinforce": list(itertools.product([1e-4, 3e-4, 1e-3], [1, 4, 8])),
             "ppo": list(itertools.product([0.1, 0.2, 0.3], [0.0, 0.01, 0.05]))}
    pool = ThreadPoolExecutor(a.par)
    sel_jobs = [(al, st, c) for al in grids for st in SETTINGS for c in grids[al]]
    res = list(pool.map(run, [job(al, st, c, 0) for al, st, c in sel_jobs]))
    bad = [o for o, rc in res if rc != 0]
    assert not bad, bad
    sel = {}
    for al in grids:
        for st in SETTINGS:
            sc = {cfg_name(al, c): val_score(al, job(al, st, c, 0)[0]) for c in grids[al]}
            best = max(grids[al], key=lambda c: sc[cfg_name(al, c)])
            sel.setdefault(al, {})[st] = dict(cfg=list(best), name=cfg_name(al, best), val_scores=sc)
            print(al, st, "selected", cfg_name(al, best), "%.2f" % sc[cfg_name(al, best)], flush=True)
    json.dump(sel, open(os.path.join(OUT, "selection.json"), "w"), indent=1)
    main_jobs = [job(al, st, tuple(sel[al][st]["cfg"]), s) for al in grids for st in SETTINGS for s in range(5)]
    res = list(pool.map(run, main_jobs))
    bad = [o for o, rc in res if rc != 0]
    assert not bad, bad
    print("all final jobs done:", len(main_jobs))


if __name__ == "__main__":
    main()
