# -*- coding: utf-8 -*-
"""C1 (H1 test): x-only direct expected-utility router (non-sequential, supervised full-information policy optimisation).
pi_theta(k | x) over {identity, E15, E12, E13}; maximise mean_i sum_k pi(k|x_i) * (R_ik - mu * c_ik) (soft decomposed reward,
tool cost; identity: R_i0, cost 0) on inner_train with Adam. Same protocol as the RL jobs: early stopping / checkpoint
selection on inner_val official J_mu (greedy), evaluated once on outer_test. Same MLP 64x64 as REINFORCE/PPO.
HP (weight decay) chosen per fold by mean inner_val score over seeds (nested, like the RL studies).
  python direct.py --mu_mult 0.5 --B 3
"""
import argparse
import copy
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
from rl.baselines import CALL, SUB, SUB0, Policy  # noqa: E402
from rl.data import DEP, Table, macro_metrics  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import build_fold, evaluate  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class Router(Policy):
    name = "direct_mlp"

    def __init__(self, net, X, K):
        self.net, self.X, self.K = net, X, K

    def choose(self, i):
        with torch.no_grad():
            return int(self.net(torch.as_tensor(self.X[i][None]))[0].argmax())

    def act(self, obs, mask, info):
        ex = info["executed"]
        if ex.any():
            return SUB(int(np.flatnonzero(ex)[0]), self.K)
        k = self.choose(int(info["row"]))          # x_i only
        return SUB0(self.K) if k == 0 else CALL(k - 1)


def train(feat, R, C, cols, tr, va, mu, wd, seed, tab, epochs=400, patience=40):
    torch.manual_seed(seed)
    X = torch.as_tensor(feat.X)
    opts = [0] + cols
    Uall = torch.as_tensor(np.stack([R[:, c] - (mu * C[:, c] if c else 0.0) for c in opts], 1), dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, len(opts)))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=wd)
    tr_t = torch.as_tensor(tr); g = torch.Generator().manual_seed(seed)

    def val_score():
        with torch.no_grad():
            k = net(X[va]).argmax(1).numpy()
        ch = np.array(opts)[k]; cost = np.where(ch > 0, C[va, ch], 0.0)
        return macro_metrics(tab, va, ch)["J"] - 100 * mu * cost.mean()
    best = (val_score(), copy.deepcopy(net.state_dict()), 0); bad = 0
    for ep in range(1, epochs + 1):
        perm = tr_t[torch.randperm(len(tr_t), generator=g)]
        for b in range(0, len(perm), 64):
            idx = perm[b:b + 64]
            p = torch.softmax(net(X[idx]), 1)
            loss = -(p * Uall[idx]).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        s = val_score()
        if s > best[0] + 1e-9:
            best = (s, copy.deepcopy(net.state_dict()), ep); bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best[1])
    return net, best[0], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu_mult", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    tab = Table(); mu = a.mu_mult * tab.mu_star; C = tab.cost["tool"]
    WDS = (1e-4, 1e-3, 1e-2); SEEDS = range(5)
    out = dict(mu_mult=a.mu_mult, B=a.B, folds={}, seeds={str(s): dict(rows=[], choice=[], cost=[]) for s in SEEDS})
    for f in range(5):
        feat, R, _ = build_fold(tab, f, DEP)
        cols = tab.arm_cols(DEP)
        tr, va, te = (tab.idx(tab.split_ids(s, f)) for s in ("inner_train", "inner_val", "outer_test"))
        runs = {wd: [train(feat, R, C, cols, tr, va, mu, wd, s + 100 * f, tab) for s in SEEDS] for wd in WDS}
        sc = {wd: float(np.mean([r[1] for r in runs[wd]])) for wd in WDS}
        wd = max(sc, key=sc.get)
        env = CascadeEnv(tab, feat, tab.split_ids("outer_test", f), DEP, a.B, mu, R)
        out["folds"][str(f)] = dict(sel_wd=wd, val_scores=sc, best_epochs=[r[2] for r in runs[wd]])
        for s, (net, _, _) in zip(SEEDS, runs[wd]):
            res, rec = evaluate(Router(net, feat.X, 3), env)
            d = out["seeds"][str(s)]
            d["rows"] += [int(x) for x in rec["row"]]; d["choice"] += [int(x) for x in rec["choice"]]; d["cost"] += [float(x) for x in rec["cost"]]
            d.setdefault("executed", []).extend(rec["executed"]); d.setdefault("prestop", []).extend([bool(x) for x in rec["prestop"]])
        print("fold", f, "wd", wd, sc, "%.0fs" % (time.time() - t0), flush=True)
    J = []
    for s in SEEDS:
        d = out["seeds"][str(s)]
        m = macro_metrics(tab, np.array(d["rows"]), np.array(d["choice"]))
        J.append(m["J"] - 100 * mu * np.mean(d["cost"]))
    out["J_mu_per_seed"] = J
    os.makedirs(os.path.join(HERE, "runs/direct"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "runs/direct/direct_mu%.2f_B%d.json" % (a.mu_mult, a.B)), "w"))
    print("direct_mlp J_mu per seed", np.round(J, 2), "mean %.2f" % np.mean(J), "%.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
