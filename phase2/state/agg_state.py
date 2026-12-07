# -*- coding: utf-8 -*-
"""Aggregate state-variant runs -> results/state_summary.json + results/TABLE_<name>.md
  python agg_state.py [--behav] [--tags ...]
Per tag (= state x mu [x shuffle]): OOF over 5 folds per seed (test_best = inner_val-selected checkpoint),
seed mean / t-CI / sd, paired stratified bootstrap of seed-mean per-clip J_mu contributions vs reference.
--behav: reload best.pt and replay outer_test greedily, logging each decision, compared with the clairvoyant
optimum under the training reward R (soft, fold constants) and true costs:
  regret     = V*(s0) - realised return (x100, J units)
  stop_acc   = agreement of SUBMIT-vs-CALL with argmax_a Q*(s,a) at visited states (t=0 and t>=1 separately)
  choice_acc = at the submit step, submitted output == argmax over {identity} U executed of R_ij
"""
import argparse
import glob
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl"))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "algos", "reinforce")); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
from rl.data import DEP, Table, macro_metrics, per_clip_J  # noqa: E402
from rl.stats import holm, paired_bootstrap, seed_t_ci  # noqa: E402

tab = Table()
RUNS = os.path.join(HERE, "runs")


def load(tag):
    res = {}
    for p in glob.glob(os.path.join(RUNS, tag, "f*_s*", "result.json")):
        f, s = os.path.basename(os.path.dirname(p))[1:].split("_s")
        res[(int(f), int(s))] = json.load(open(p))
    return res


def summarize(tag):
    res = load(tag)
    seeds = sorted({s for _, s in res}); folds = sorted({f for f, _ in res})
    if len(res) < 25:
        return None
    mu = res[(0, 0)]["mu"]
    per_seed, clips = [], []
    gap, vals = [], []
    for s in seeds:
        rows, ch, cost = [], [], []
        for f in folds:
            tb = res[(f, s)]["test_best"]
            rows += tb["rows"]; ch += tb["choice"]; cost += tb["cost"]
        rows, ch, cost = np.array(rows), np.array(ch), np.array(cost)
        o = np.argsort(rows); rows, ch, cost = rows[o], ch[o], cost[o]
        m = macro_metrics(tab, rows, ch)
        m["J_mu"] = m["J"] - 100 * mu * cost.mean(); m["cost"] = float(cost.mean())
        m["prestop"] = float(np.mean([res[(f, s)]["test_best"]["prestop_rate"] for f in folds]))
        m["identity"] = float((ch == 0).mean()); m["n_arms"] = float(np.mean([res[(f, s)]["test_best"]["n_arms"] for f in folds]))
        per_seed.append(m)
        clips.append(per_clip_J(tab, rows, ch) - 100 * mu * cost)
        for f in folds:
            r = res[(f, s)]
            ev = {e["step"]: e for e in json.load(open(os.path.join(RUNS, tag, "f%d_s%d" % (f, s), "curves.json")))["ev"]}
            e = ev.get(r["best_step"])
            if e is not None:
                gap.append(e["train_J_mu"] - r["test_best"]["J_mu"])
            vals.append(r["val_best"]["J_mu"])
    out = dict(tag=tag, mu=mu, n_jobs=len(res), rows=rows.tolist())
    for k in ("IF", "CR", "EMR", "J", "J_mu", "cost", "prestop", "identity", "n_arms"):
        v = [m[k] for m in per_seed]
        out[k] = seed_t_ci(v); out[k]["sd"] = float(np.std(v, ddof=1)); out[k]["seeds"] = v
    out["clip"] = np.mean(clips, 0).tolist()
    out["gen_gap"] = float(np.mean(gap)) if gap else None      # inner_train-subset J_mu at best step - OOF J_mu
    out["inner_val"] = float(np.mean(vals))
    out["sec"] = float(np.mean([r["sec"] for r in res.values()]))
    w = torch.load(os.path.join(RUNS, tag, "f0_s0", "best.pt"), weights_only=False)["pi"]
    out["obs_dim"] = int(next(v for k, v in w.items() if k.endswith("weight")).shape[1])
    return out


# ---------------- behaviour replay ----------------
def vstar(R, C, i, cols, mu, B):
    K = len(cols); memo = {}

    def V(m, b):
        key = (m, b)
        if key in memo:
            return memo[key]
        q = {}
        q[K] = R[i, 0]
        for k in range(K):
            if m >> k & 1:
                q[K + 1 + k] = R[i, cols[k]]
        if b > 0:
            for k in range(K):
                if not m >> k & 1:
                    q[k] = -mu * C[i, cols[k]] + V(m | 1 << k, b - 1)[0]
        best = max(q.values()); memo[key] = (best, q)
        return memo[key]
    return V


def behaviour(tag, state):
    from rl.env import CascadeEnv
    from rl.evaluate import build_fold
    from reinforce import PolicyNet
    from statefeat import StateFeat, parse_state
    res = load(tag)
    mu = res[(0, 0)]["mu"]; B = 3
    acc = dict(regret=[], stop0=[], stop1=[], choice=[], choice_after_call=[])
    for f in sorted({f for f, _ in res}):
        feat, R, _ = build_fold(tab, f, DEP)
        sf = StateFeat(feat, tab, tab.idx(tab.split_ids("outer_train", f)), parse_state(state))
        env = CascadeEnv(tab, sf, tab.split_ids("outer_test", f), DEP, B, mu, R)
        C = env.C; cols = env.cols; K = env.K
        for s in sorted({s for ff, s in res if ff == f}):
            hid = tuple(int(h) for h in res[(f, s)]["cfg"]["hidden"].split(","))
            net = PolicyNet(env.obs_dim, env.n_actions, hid)
            net.load_state_dict(torch.load(os.path.join(RUNS, tag, "f%d_s%d" % (f, s), "best.pt"), weights_only=False)["pi"])
            for i in env.rows:
                obs, info = env.reset(clip=int(i)); V = vstar(R, C, i, cols, mu, B)
                ret, m, b = 0.0, 0, B; called = False
                while True:
                    mask = env.action_mask()
                    with torch.no_grad():
                        a = int(net.dist(torch.as_tensor(obs)[None], torch.as_tensor(mask)[None]).probs[0].argmax())
                    _, q = V(m, b)
                    best_submit = max(v for kk, v in q.items() if kk >= K)
                    best_call = max([v for kk, v in q.items() if kk < K], default=-1e9)
                    opt_stop = best_submit >= best_call - 1e-12
                    if mask[:K].any():
                        (acc["stop1"] if env.t > 0 else acc["stop0"]).append(float((a >= K) == opt_stop))
                    if a >= K:
                        subm = {kk: v for kk, v in q.items() if kk >= K}
                        hit = float(abs(subm[a] - max(subm.values())) < 1e-12)
                        acc["choice"].append(hit)
                        if called:
                            acc["choice_after_call"].append(hit)
                    else:
                        m |= 1 << a; b -= 1; called = True
                    obs, r, done, info = env.step(a); ret += r
                    if done:
                        break
                acc["regret"].append(100 * (V(0, B)[0] - ret))
    return {k: (float(np.mean(v)) if v else None) for k, v in acc.items()} | {"n_" + k: len(v) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--behav", action="store_true")
    ap.add_argument("--ref", default="full")
    a = ap.parse_args()
    tags = sorted(os.path.basename(d) for d in glob.glob(os.path.join(RUNS, "*")))
    summ = {}
    prev = os.path.join(HERE, "results", "state_summary.json")
    old = json.load(open(prev)) if os.path.exists(prev) else {}
    for t in tags:
        o = summarize(t)
        if o is None:
            continue
        if a.behav and not t.endswith("_shuf"):
            if t in old and old[t].get("behav") and old[t]["n_jobs"] == o["n_jobs"]:
                o["behav"] = old[t]["behav"]
            else:
                o["behav"] = behaviour(t, t.rsplit("_mu", 1)[0])
        elif t in old and "behav" in old[t]:
            o["behav"] = old[t]["behav"]
        summ[t] = o
        print(t, "J_mu %.2f [%.2f,%.2f]" % (o["J_mu"]["mean"], o["J_mu"]["lo"], o["J_mu"]["hi"]), flush=True)
    strata = tab.meta_complexity
    for mu in ("0.50", "0.00"):
        ref = summ.get("%s_mu%s" % (a.ref, mu))
        if ref is None:
            continue
        rows = np.array(ref["rows"])
        for t, o in summ.items():
            if t.endswith("_mu" + mu) or (t.endswith("_shuf") and ("_mu" + mu) in t):
                assert np.array_equal(np.array(o["rows"]), rows)
                o["vs_ref"] = paired_bootstrap(o["clip"], ref["clip"], strata[rows], 10000, seed=0)
            base = t.replace("_shuf", "")
            if t.endswith("_shuf") and base in summ:
                o["shuffle_gap"] = paired_bootstrap(summ[base]["clip"], o["clip"], strata[rows], 10000, seed=0)
    json.dump(summ, open(prev, "w"), default=float)
    print("saved", prev)


if __name__ == "__main__":
    main()
