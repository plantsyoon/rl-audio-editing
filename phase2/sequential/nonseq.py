# -*- coding: utf-8 -*-
"""C1/C2: strong NON-RL baselines on the same CascadeEnv / folds / OOF pipeline (rl.evaluate.evaluate_oof).

family 'oneshot' : supervised router on the initial state x only. Predict D_k = R_k - R_0 (soft decomposed
                   reward, identity = 0) and tool cost c_k for every arm from x; choose argmax_k D_k - mu*c_k;
                   if the best utility <= tau0 submit identity without any CALL, else CALL k and SUBMIT k.
                   (no intermediate observation is used: decision fixed at t=0)
family 'myopic'  : supervised quality+cost predictor on the observed state s=(x, m, m*phi) (all executed
                   traces), trained on every reachable executed subset S. Greedy one-step lookahead at each
                   step: submit value  = max(0 [identity], D_j(s) for executed j);
                   call value(j)      = D_j(s) - mu*c_j(s) - tau_t  (t=0: tau0, t>=1: tau1);
                   take the best (budget permitting). This uses intermediate observations but no
                   multi-step value backup (no RL, no DP).
HP (model HP, tau0, tau1) chosen on inner_val (official maj J_mu) with models fit on inner_train; final
models refit on outer_train with the chosen HP, evaluated once on outer_test.  RL-test never touched.
Feature lookup uses info['row'] only to read x_i and the phi of EXECUTED arms (same as rl.baselines.PrestopE15).
"""
import argparse
import itertools
import json
import os
import sys
import time
import warnings

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, os.path.expanduser("~/aecrl"))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402

from rl.baselines import CALL, SUB, SUB0, Policy  # noqa: E402
from rl.data import DEP, DEP2, Table, macro_metrics  # noqa: E402
from rl.evaluate import evaluate_oof  # noqa: E402

TAU0 = np.round(np.arange(-0.06, 0.1001, 0.005), 4)
TAU1 = np.round(np.arange(-0.06, 0.1001, 0.01), 4)


def hp_grid(model):
    if model == "ridge":
        g = os.environ.get("RIDGE_GRID")                    # exploratory override (grid-edge check)
        return [dict(alpha=float(a)) for a in (g.split(",") if g else (1, 10, 100, 1000, 3000))]
    if model == "lgbm":
        return [dict(leaves=l, n=n) for l in (4, 8, 16) for n in (100, 300)]
    if model == "mlp":
        return [dict(alpha=a) for a in (1e-2, 1e-1, 1.0, 10.0)]
    raise ValueError(model)


class Est:
    def __init__(self, model, hp, seed):
        self.model, self.hp, self.seed = model, hp, seed

    def fit(self, X, Y):
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-8
        Z = (Y - self.ym) / self.ys
        if self.model == "ridge":
            self.m = [Ridge(alpha=self.hp["alpha"]).fit(X, Z)]
        elif self.model == "mlp":
            self.m = [MLPRegressor(hidden_layer_sizes=(64,), alpha=self.hp["alpha"], max_iter=400, early_stopping=True,
                                   validation_fraction=0.15, n_iter_no_change=20, random_state=self.seed).fit(X, Z)]
        else:
            import lightgbm as lgb
            self.m = [lgb.LGBMRegressor(n_estimators=self.hp["n"], learning_rate=0.03, num_leaves=self.hp["leaves"],
                                        min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                        reg_lambda=1.0, random_state=self.seed + 17 * j, n_jobs=1, verbose=-1).fit(X, Z[:, j])
                      for j in range(Z.shape[1])]
        return self

    def predict(self, X):
        if self.model == "lgbm":
            Z = np.stack([m.predict(X) for m in self.m], 1)
        else:
            Z = self.m[0].predict(X).reshape(len(X), -1)
        return Z * self.ys + self.ym


def subsets(K, B):
    return [S for r in range(0, B + 1) for S in itertools.combinations(range(K), r)]


def design(feat, rows, S, K):
    m = np.zeros((len(rows), K), np.float32); m[:, list(S)] = 1
    Phi = (feat.PHI[rows] * m[:, :, None]).reshape(len(rows), -1)
    return np.concatenate([feat.X[rows], m, Phi], 1)


def targets(R, C, rows, cols):
    D = np.stack([R[rows, c] - R[rows, 0] for c in cols], 1)
    Cc = np.stack([C[rows, c] for c in cols], 1)
    return np.concatenate([D, Cc], 1)


class Predictor:
    """Fitted reward/cost model. family oneshot: S=() only; myopic: every subset reachable within B."""

    def __init__(self, family, model, hp, seed, feat, R, C, rows, K, B):
        self.family, self.K, self.B, self.feat = family, K, B, feat
        self.S_list = [()] if family == "oneshot" else subsets(K, B)
        cols = feat.arm_cols
        Y = targets(R, C, rows, cols)
        X = np.concatenate([design(feat, rows, S, K) for S in self.S_list], 0)
        self.est = Est(model, hp, seed).fit(X, np.tile(Y, (len(self.S_list), 1)))

    def table(self, rows):
        """-> {S: [n, 2K] predictions}"""
        return {S: self.est.predict(design(self.feat, rows, S, self.K)) for S in self.S_list}


def decide(P, n, K, B, mu, tau0, tau1, family, executed):
    """Greedy step given the prediction table for clip position n and executed set -> action index."""
    S = tuple(k for k in range(K) if executed[k])
    if family == "oneshot":
        p = P[()][n]
        u = p[:K] - mu * p[K:]
        k = int(np.argmax(u))
        if not executed.any():
            return CALL(k) if u[k] > tau0 and B > 0 else SUB0(K)
        return SUB(int(np.flatnonzero(executed)[0]), K)
    p = P[S][n]
    D, Cp = p[:K], p[K:]
    sub_val, sub_a = 0.0, SUB0(K)
    for j in S:
        if D[j] > sub_val:
            sub_val, sub_a = D[j], SUB(j, K)
    if len(S) < B:
        tau = tau0 if len(S) == 0 else tau1
        cand = [j for j in range(K) if not executed[j]]
        cv = [D[j] - mu * Cp[j] - tau for j in cand]
        jb = int(np.argmax(cv))
        if cv[jb] > sub_val:
            return CALL(cand[jb])
    return sub_a


def sim(P, rows, K, B, mu, tau0, tau1, family, cols, C):
    ch = np.zeros(len(rows), int); cost = np.zeros(len(rows))
    for n, i in enumerate(rows):
        ex = np.zeros(K, bool)
        while True:
            a = decide(P, n, K, B, mu, tau0, tau1, family, ex)
            if a < K:
                ex[a] = True; cost[n] += C[i, cols[a]]
                continue
            ch[n] = 0 if a == K else cols[a - K - 1]
            break
    return ch, cost


class NonSeqPolicy(Policy):
    def __init__(self, ctx, family, model, seed, cost="tool"):
        tab, feat, R, K, B, mu = ctx["tab"], ctx["feat"], ctx["R"], ctx["K"], ctx["B"], ctx["mu"]
        C = tab.cost[cost]
        self.name = "%s_%s" % (family, model)
        self.family, self.K, self.B, self.mu = family, K, B, mu
        tr, va = ctx["sel_train_idx"], ctx["sel_val_idx"]
        best = (-1e9, None)
        sel_log = []
        t1grid = TAU1 if family == "myopic" and B > 1 else [0.0]
        for hp in hp_grid(model):
            pr = Predictor(family, model, hp, seed, feat, R, C, tr, K, B)
            P = pr.table(va)
            for t0 in TAU0:
                for t1 in t1grid:
                    ch, cs = sim(P, va, K, B, mu, t0, t1, family, feat.arm_cols, C)
                    s = macro_metrics(tab, va, ch)["J"] - 100 * mu * cs.mean()
                    if s > best[0] + 1e-9:
                        best = (s, dict(hp=hp, tau0=float(t0), tau1=float(t1)))
            sel_log.append(dict(hp=hp, best_so_far=best[0]))
        self.sel = dict(val_J_mu=best[0], **best[1])
        self.tau0, self.tau1 = best[1]["tau0"], best[1]["tau1"]
        self.pred = Predictor(family, model, best[1]["hp"], seed, feat, R, C, ctx["fit_idx"], K, B)
        self.cache = {}

    def act(self, obs, mask, info):
        i = int(info["row"])
        if i not in self.cache:
            self.cache[i] = self.pred.table(np.array([i]))
        return decide(self.cache[i], 0, self.K, self.B, self.mu, self.tau0, self.tau1, self.family, info["executed"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["oneshot", "myopic"])
    ap.add_argument("--model", required=True, choices=["ridge", "lgbm", "mlp"])
    ap.add_argument("--mu_mult", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--arms", default="DEP")
    ap.add_argument("--cost", default="tool", choices=["tool", "wall"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("exists"); return
    t0 = time.time()
    tab = Table()
    arms = DEP if a.arms == "DEP" else DEP2
    mu = a.mu_mult * (tab.mu_star if a.cost == "tool" else tab.mu["mu_star_wall"])
    sels = []

    def mk(ctx):
        p = NonSeqPolicy(ctx, a.family, a.model, a.seed + 100 * ctx["fold"], cost=a.cost)
        sels.append(dict(fold=ctx["fold"], **p.sel)); return p
    res, rec = evaluate_oof(mk, tab, arms, a.B, mu, cost=a.cost)
    keep = ("IF", "CR", "EMR", "J", "J_mu", "cost_min", "wall_min", "n_arms", "tool_calls", "ep_len", "identity_rate",
            "prestop_rate", "arm_dist", "per_fold_J")
    out = dict(args=vars(a), mu=mu, **{k: res[k] for k in keep}, sel=sels,
               rows=[int(x) for x in rec["row"]], choice=[int(x) for x in rec["choice"]],
               cost=[float(x) for x in rec["cost"]], executed=rec["executed"], len=rec["len"],
               prestop=[bool(x) for x in rec["prestop"]], wall=rec["wall"], sec=time.time() - t0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), default=float)
    print("%s %s mu%.2f B%d s%d: J %.2f J_mu %.2f cost %.3f prestop %.3f n_arms %.2f (%.0fs)" % (
        a.family, a.model, a.mu_mult, a.B, a.seed, res["J"], res["J_mu"], res["cost_min"], res["prestop_rate"],
        res["n_arms"], time.time() - t0))


if __name__ == "__main__":
    main()
