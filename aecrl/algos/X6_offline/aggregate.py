# -*- coding: utf-8 -*-
"""Aggregate X6 runs: OOF tables (official macro), HP comparison on inner_val, seed CIs, paired bootstrap vs
random / pre-training / E15 / pi_beta / DP plug-in, OPE accuracy (IS/WIS/PDIS/DR/DM vs simulator truth),
OPE-based vs simulator-based selection, curves. RL-test is never touched.
python aggregate.py  -> summary.json, figs/*.png
"""
import collections
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x6lib as L  # noqa: E402
import torch  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = ["Noto Sans CJK KR", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import rl.evaluate as E  # noqa: E402
from rl import baselines as BL  # noqa: E402
from rl.data import DEP, macro_metrics, per_clip_J  # noqa: E402
from rl.dp_plugin import DPPlugIn  # noqa: E402
from rl.stats import paired_bootstrap, seed_t_ci  # noqa: E402

torch.set_num_threads(2)
HERE = L.HERE
METHODS = ["bc", "dqn_max", "ddqn", "cql_a0.1", "cql_a1", "cql_a3"]
LABEL = {"bc": "BC", "dqn_max": "naive offline DQN (max 타깃)", "ddqn": "naive offline DDQN (α=0)",
         "cql_a0.1": "CQL α=0.1", "cql_a1": "CQL α=1", "cql_a3": "CQL α=3 (탐색적)"}
COVS = ["wide", "narrow"]

# cache featurizers inside the official pipeline (same deterministic fit; avoids refitting TF-IDF/SVD per call)
_orig_build = E.build_fold
_cache = {}


def _cached(tab, fold, arms, *a, **k):
    key = (fold, tuple(arms), a, tuple(sorted(k.items())))
    if key not in _cache:
        _cache[key] = _orig_build(tab, fold, arms, *a, **k)
    return _cache[key]


E.build_fold = _cached


def load_runs():
    runs = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(HERE, "runs", "*", "*", "f*_s*", "result.json")):
        r = json.load(open(f)); runs[(r["cov"], r["name"])][(r["fold"], r["seed"])] = r
    return runs


def oof_seed(tab, mu, rs, seed, key="best"):
    """Concatenate the 5 outer_test folds of one seed -> official macro on RL-dev 1,347."""
    rows, ch, cost = [], [], []
    for k in range(5):
        r = rs[(k, seed)]
        rows += r["ot_rows"]; ch += r["ot_choice" if key == "best" else "ot_init_choice"]
        cost += r["ot_cost" if key == "best" else "ot_init_cost"]
    rows, ch, cost = np.array(rows), np.array(ch), np.array(cost)
    o = np.argsort(rows); rows, ch, cost = rows[o], ch[o], cost[o]
    m = macro_metrics(tab, rows, ch)
    m["J_mu"] = m["J"] - 100 * mu * cost.mean(); m["cost_min"] = float(cost.mean())
    m["identity_rate"] = float((ch == 0).mean())
    m["clip_Jmu"] = per_clip_J(tab, rows, ch) - 100 * mu * cost
    m["rows"] = rows
    return m


def double_bootstrap(clipmat, base, strata, n=4000, seed=0):
    """Resample seeds and clips together: clipmat [n_seed, n_clip] (policy), base [n_clip]."""
    rng = np.random.RandomState(seed); S, N = clipmat.shape
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    out = np.zeros(n)
    for b in range(n):
        sidx = rng.randint(0, S, S); d = clipmat[sidx].mean(0) - base
        tot = 0.0
        for g in groups:
            tot += d[g][rng.randint(0, len(g), len(g))].sum()
        out[b] = tot / N
    return dict(mean=float((clipmat.mean(0) - base).mean()), lo=float(np.quantile(out, .025)), hi=float(np.quantile(out, .975)))


class Stoch(BL.Policy):
    """pi_beta as an evaluable policy (stochastic)."""

    def __init__(self, K, names, eps, seed):
        self.K, self.names, self.eps, self.rng = K, names, eps, np.random.RandomState(seed)
        self.name = "pi_beta(eps=%g)" % eps

    def act(self, obs, mask, info):
        p = L.behaviour_probs(info, mask, self.K, self.names, self.eps)
        return int(self.rng.choice(len(p), p=p))


class Greedy(BL.Policy):
    def __init__(self, path, obs_dim, nA):
        self.net = L.make_net(obs_dim, nA); self.net.load_state_dict(torch.load(path)); self.sc = L.net_scores(self.net)

    def act(self, obs, mask, info):
        s = np.where(mask, self.sc(obs[None], mask[None])[0], -np.inf)
        return int(s.argmax())


def main():
    t0 = time.time()
    tab = L.Table(); mu = L.MU_MULT_MAIN * tab.mu_star; B = L.B_MAIN
    runs = load_runs()
    seeds = sorted({s for v in runs.values() for (_, s) in v})
    S = {}
    # ------------------------------------------------ baselines through the official pipeline
    base = {}
    def add(name, mk, n_rep=1):
        rs = [E.evaluate_oof(mk(s), tab, DEP, B, mu)[0] for s in range(n_rep)]
        r = rs[0]
        clip = np.mean([x["per_clip_J"] - 100 * mu * x["per_clip_cost"] for x in rs], 0)
        base[name] = dict(J=float(np.mean([x["J"] for x in rs])), J_mu=float(np.mean([x["J_mu"] for x in rs])),
                          IF=float(np.mean([x["IF"] for x in rs])), CR=float(np.mean([x["CR"] for x in rs])),
                          cost_min=float(np.mean([x["cost_min"] for x in rs])),
                          prestop=float(np.mean([x["prestop_rate"] for x in rs])), rows=np.sort(r["rows"]),
                          clip=clip[np.argsort(r["rows"])])
        print("baseline %-24s J %.2f J_mu %.2f (%.0fs)" % (name, base[name]["J"], base[name]["J_mu"], time.time() - t0), flush=True)
    names = tab.phi_names
    import pickle
    bfile = os.path.join(HERE, "baselines_cache.pkl")
    if os.path.exists(bfile):
        base.update(pickle.load(open(bfile, "rb")))
    _add = add
    def add(name, mk, n_rep=1):
        if name not in base:
            _add(name, mk, n_rep)
    add("random", lambda s: (lambda c: BL.RandomPolicy(s + 1000 * c["fold"])), 20)
    add("identity", lambda s: (lambda c: BL.IdentityPolicy(c["K"])))
    add("E15", lambda s: (lambda c: BL.AlwaysArm(0, c["K"], "E15")))
    add("rule_cascade", lambda s: (lambda c: BL.RuleCascade(0, c["K"], names)))
    add("pi_beta wide(ε=0.5)", lambda s: (lambda c: Stoch(c["K"], names, 0.5, s + 1000 * c["fold"])), 20)
    add("pi_beta narrow(ε=0.05)", lambda s: (lambda c: Stoch(c["K"], names, 0.05, s + 1000 * c["fold"])), 20)
    add("dp_plugin", lambda s: (lambda c: DPPlugIn(tab, c["feat"], c["R"], tab.cost[c["cost"]], c["mu"], c["B"], c["fit_idx"],
                                                     c["sel_train_idx"], c["sel_val_idx"])))
    pickle.dump(base, open(bfile, "wb"))
    rows = base["E15"]["rows"]; strata = tab.meta_complexity[rows]
    # ------------------------------------------------ official-pipeline check of one learned policy
    chk = runs[("wide", "cql_a1")]
    if all((k, 0) in chk for k in range(5)):
        mk = lambda c: Greedy(os.path.join(HERE, "runs/wide/cql_a1/f%d_s0/ckpt_best.pt" % c["fold"]), c["feat"].obs_dim, 2 * c["K"] + 1)
        r, _ = E.evaluate_oof(mk, tab, DEP, B, mu)
        mine = oof_seed(tab, mu, chk, 0)
        S["pipeline_check"] = dict(official_J_mu=r["J_mu"], vectorised_J_mu=mine["J_mu"], equal=abs(r["J_mu"] - mine["J_mu"]) < 1e-6)
        print("pipeline check", S["pipeline_check"], flush=True)
    # ------------------------------------------------ per method tables
    tables = {}
    for cov in COVS:
        for m in METHODS:
            rs = runs.get((cov, m), {})
            ss = [s for s in seeds if all((k, s) in rs for k in range(5))]
            if not ss:
                continue
            per = [oof_seed(tab, mu, rs, s) for s in ss]; ini = [oof_seed(tab, mu, rs, s, "init") for s in ss]
            for p in per:
                assert np.array_equal(p["rows"], rows)
            clipmat = np.stack([p["clip_Jmu"] for p in per]); initmat = np.stack([p["clip_Jmu"] for p in ini])
            vals = list(rs.values())
            T = dict(n_seeds=len(ss),
                     J=[p["J"] for p in per], J_mu=[p["J_mu"] for p in per], cost=[p["cost_min"] for p in per],
                     IF=[p["IF"] for p in per], CR=[p["CR"] for p in per], EMR=[p["EMR"] for p in per],
                     identity=[p["identity_rate"] for p in per],
                     prestop=float(np.mean([v["ot_best"]["prestop"] for v in vals])),
                     init_J_mu=[p["J_mu"] for p in ini],
                     inner_val_best=float(np.mean([v["val_best"]["J_mu"] for v in vals])),
                     inner_val_best_sd=float(np.std([v["val_best"]["J_mu"] for v in vals])),
                     inner_val_final=float(np.mean([v["val_final"]["J_mu"] for v in vals])),
                     best_step=float(np.mean([v["best_step"] for v in vals])),
                     q0_best=float(np.mean([v["val_best"]["q0_mean"] for v in vals])),
                     truth_val_ret=float(np.mean([v["val_best"]["ret"] for v in vals])),
                     seed_ci=seed_t_ci([p["J_mu"] for p in per]),
                     vs_random=paired_bootstrap(clipmat.mean(0), base["random"]["clip"], strata),
                     vs_init=paired_bootstrap(clipmat.mean(0), initmat.mean(0), strata),
                     vs_E15=paired_bootstrap(clipmat.mean(0), base["E15"]["clip"], strata),
                     vs_pibeta=paired_bootstrap(clipmat.mean(0), base["pi_beta %s" % ("wide(ε=0.5)" if cov == "wide" else "narrow(ε=0.05)")]["clip"], strata),
                     vs_rule=paired_bootstrap(clipmat.mean(0), base["rule_cascade"]["clip"], strata),
                     vs_dp=paired_bootstrap(clipmat.mean(0), base["dp_plugin"]["clip"], strata),
                     vs_E15_double=double_bootstrap(clipmat, base["E15"]["clip"], strata),
                     vs_random_double=double_bootstrap(clipmat, base["random"]["clip"], strata))
            tables[(cov, m)] = T
            print("%s %-10s OOF J_mu %.2f±%.2f (init %.2f)  vs E15 %+.2f [%+.2f,%+.2f]" % (
                cov, m, np.mean(T["J_mu"]), np.std(T["J_mu"], ddof=1) if len(ss) > 1 else 0, np.mean(T["init_J_mu"]),
                T["vs_E15"]["mean"], T["vs_E15"]["lo"], T["vs_E15"]["hi"]), flush=True)
    # ------------------------------------------------ selection: per fold, pick method/alpha by inner_val (sim) or by OPE on D_val
    sel = {}
    for cov in COVS:
        for crit in ("sim_inner_val", "WIS_D_val", "DR_D_val", "IS_D_val"):
            for pool_name, pool in (("CQL α", ["cql_a0.1", "cql_a1", "cql_a3"]), ("전체", METHODS)):
                pool = [m for m in pool if (cov, m) in tables]
                if not pool:
                    continue
                chosen = {}; per_seed = collections.defaultdict(lambda: dict(rows=[], ch=[], cost=[]))
                for k in range(5):
                    def score(m):
                        vs = [runs[(cov, m)][(k, s)] for s in seeds if (k, s) in runs[(cov, m)]]
                        if crit == "sim_inner_val":
                            return np.mean([v["val_best"]["J_mu"] for v in vs])
                        est = crit.split("_")[0]
                        return np.mean([v["ope"]["val"]["point"][est] for v in vs])
                    mbest = max(pool, key=score); chosen[k] = mbest
                    for s in seeds:
                        r = runs[(cov, mbest)].get((k, s))
                        if r is None:
                            continue
                        per_seed[s]["rows"] += r["ot_rows"]; per_seed[s]["ch"] += r["ot_choice"]; per_seed[s]["cost"] += r["ot_cost"]
                Js = []
                for s, d in per_seed.items():
                    if len(d["rows"]) != len(rows):
                        continue
                    o = np.argsort(d["rows"]); ch = np.array(d["ch"])[o]; c = np.array(d["cost"])[o]
                    Js.append(macro_metrics(tab, np.array(d["rows"])[o], ch)["J"] - 100 * mu * c.mean())
                sel["%s|%s|%s" % (cov, pool_name, crit)] = dict(chosen=chosen, J_mu=Js, ci=seed_t_ci(Js) if len(Js) > 1 else None)
    # ------------------------------------------------ OPE accuracy
    opeacc = {}
    for cov in COVS:
        for where in ("val", "ot"):
            err = collections.defaultdict(list); se = collections.defaultdict(list); ess, nz, wmax = [], [], []
            per_m = collections.defaultdict(lambda: collections.defaultdict(list))
            for m in METHODS:
                for v in runs.get((cov, m), {}).values():
                    o = v["ope"][where]; truth = v["ope"]["truth_" + where]
                    for est in ("IS", "WIS", "PDIS", "DR", "DM"):
                        e = 100 * (o["point"][est] - truth)
                        err[est].append(e); se[est].append(100 * o["se"][est]); per_m[m][est].append(e)
                    ess.append(o["ess"]); nz.append(o["frac_nonzero"]); wmax.append(o["w_max"])
            if not err:
                continue
            opeacc["%s|%s" % (cov, where)] = dict(
                n=len(ess), ess=float(np.mean(ess)), frac_nonzero=float(np.mean(nz)), w_max=float(np.max(wmax)),
                **{est: dict(bias=float(np.mean(err[est])), rmse=float(np.sqrt(np.mean(np.square(err[est])))),
                             mean_boot_se=float(np.mean(se[est])), sd_err=float(np.std(err[est])))
                   for est in err},
                per_method={m: {est: float(np.sqrt(np.mean(np.square(v)))) for est, v in d.items()} for m, d in per_m.items()})
    # ------------------------------------------------ write summary
    clean = lambda d: {k: v for k, v in d.items() if k not in ("rows", "clip")}
    S.update(mu=mu, mu_mult=L.MU_MULT_MAIN, B=B, seeds=seeds, baselines={k: clean(v) for k, v in base.items()},
             tables={"%s|%s" % k: v for k, v in tables.items()}, selection=sel, ope=opeacc, sec=time.time() - t0)
    json.dump(S, open(os.path.join(HERE, "summary.json"), "w"), indent=1, default=float, ensure_ascii=False)
    # ------------------------------------------------ figures
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    plot_curves(runs, base, tab, mu)
    plot_ope(runs)
    plot_bars(tables, base)
    print("done %.0fs" % (time.time() - t0))


def plot_bars(tables, base):
    fig, ax = plt.subplots(figsize=(12, 4.8)); w = 0.38
    for j, cov in enumerate(COVS):
        ms = [m for m in METHODS if (cov, m) in tables]
        x = np.arange(len(ms)) + (j - 0.5) * w
        mean = [np.mean(tables[(cov, m)]["J_mu"]) for m in ms]
        ci = [tables[(cov, m)]["seed_ci"] for m in ms]
        err = np.array([[mm - c["lo"], c["hi"] - mm] for mm, c in zip(mean, ci)]).T
        ax.bar(x, mean, w, yerr=err, capsize=3, label="커버리지 %s" % cov, alpha=.85)
        ax.scatter(np.repeat(x, [len(tables[(cov, m)]["J_mu"]) for m in ms]),
                   np.concatenate([tables[(cov, m)]["J_mu"] for m in ms]), s=8, color="k", zorder=3)
        ax.scatter(x, [np.mean(tables[(cov, m)]["init_J_mu"]) for m in ms], marker="x", color="r", zorder=4,
                   label="학습 전(init)" if j == 0 else None)
    for name, ls in (("E15", "--"), ("random", ":"), ("rule_cascade", "-."), ("dp_plugin", "-")):
        ax.axhline(base[name]["J_mu"], ls=ls, color="gray", lw=1, label=name)
    ax.set_xticks(np.arange(len(METHODS))); ax.set_xticklabels([LABEL[m] for m in METHODS], fontsize=8)
    lo = min(base["random"]["J_mu"], min(np.min(t["init_J_mu"]) for t in tables.values())) - 0.5
    ax.set_ylim(lo, max(base["E15"]["J_mu"], max(np.max(t["J_mu"]) for t in tables.values())) + 1)
    ax.set_ylabel("RL-dev OOF J_μ (n=1,347)"); ax.legend(fontsize=7, ncol=3); ax.grid(axis="y", alpha=.3)
    ax.set_title("X6 offline RL: 방법·α·커버리지별 OOF J_μ (막대=seed 평균, 오차막대=seed 95% t-CI, 점=seed)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "oof_bars.png"), dpi=110); plt.close(fig)


def curves_of(runs, cov, m):
    out = collections.defaultdict(list)
    for (k, s), v in runs.get((cov, m), {}).items():
        f = os.path.join(HERE, "runs", cov, m, "f%d_s%d" % (k, s), "curve.jsonl")
        recs = [json.loads(l) for l in open(f)]
        for key in ("step", "loss", "td", "cql", "val_Jmu", "tr_Jmu", "val_q0", "val_ret", "tr_q0", "tr_ret"):
            out[key].append([np.nan if r[key] is None else r[key] for r in recs])
    return {k: np.array(v, float) for k, v in out.items()}


def band(ax, x, Y, label, c=None):
    mu_, sd = np.nanmean(Y, 0), np.nanstd(Y, 0)
    ax.plot(x, mu_, label=label, color=c, lw=1.4); ax.fill_between(x, mu_ - sd, mu_ + sd, color=c, alpha=0.15)


def plot_curves(runs, base, tab, mu):
    cols = dict(zip(METHODS, ["#4C78A8", "#E45756", "#F58518", "#72B7B2", "#54A24B", "#B279A2"]))
    for cov in COVS:
        fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
        for m in METHODS:
            C = curves_of(runs, cov, m)
            if not C:
                continue
            x = C["step"][0]
            band(ax[0, 0], x[1:], C["loss"][:, 1:], LABEL[m], cols[m])
            band(ax[0, 1], x, C["val_Jmu"], LABEL[m], cols[m])
            ax[1, 0].plot(x, np.nanmean(C["tr_Jmu"] - C["val_Jmu"], 0), color=cols[m], label=LABEL[m])
            if m != "bc":
                band(ax[1, 1], x, 100 * C["val_q0"], LABEL[m] + " Q̂(s0)", cols[m])
                ax[1, 1].plot(x, 100 * np.nanmean(C["val_ret"], 0), color=cols[m], ls=":", lw=1)
        ax[0, 0].set_yscale("log"); ax[0, 0].set_title("학습 loss (TD+α·CQL / BC NLL), 5 fold × 5 seed 평균±sd")
        ax[0, 1].axhline(base["E15"]["J_mu"], color="k", ls="--", lw=1, label="E15 (OOF)")
        ax[0, 1].axhline(base["random"]["J_mu"], color="gray", ls=":", lw=1, label="random (OOF)")
        ax[0, 1].set_title("inner_val J_μ (greedy 정책 시뮬레이터 return, 공식 macro)")
        ax[1, 0].axhline(0, color="k", lw=.6); ax[1, 0].set_title("train(inner_train) − inner_val J_μ 격차")
        ax[1, 1].set_title("과대추정 진단: max_a Q̂(s0,a) (실선) vs 실제 soft return (점선), ×100")
        for a in ax.flat:
            a.set_xlabel("gradient step"); a.grid(alpha=.3)
        ax[0, 1].legend(fontsize=7); ax[1, 1].legend(fontsize=6)
        fig.suptitle("X6 offline RL — 로그 커버리지 %s (π_β = %s rule + %s uniform), B=3, μ=0.5μ*" % (
            cov, "50%" if cov == "wide" else "95%", "50%" if cov == "wide" else "5%"))
        fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "curves_%s.png" % cov), dpi=110); plt.close(fig)


def plot_ope(runs):
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for r_, cov in enumerate(COVS):
        for c_, est in enumerate(("IS", "WIS", "DR", "DM")):
            a = ax[r_, c_]; tr, es, se = [], [], []
            for m in METHODS:
                for v in runs.get((cov, m), {}).values():
                    tr.append(100 * v["ope"]["truth_ot"]); es.append(100 * v["ope"]["ot"]["point"][est]); se.append(100 * v["ope"]["ot"]["se"][est])
            if not tr:
                continue
            a.errorbar(tr, es, yerr=1.96 * np.array(se), fmt="o", ms=3, alpha=.5, elinewidth=.6)
            lo, hi = min(tr + es), max(tr + es); a.plot([lo, hi], [lo, hi], "k--", lw=.8)
            rmse = np.sqrt(np.mean((np.array(es) - np.array(tr)) ** 2))
            a.set_title("%s / %s  RMSE %.2f" % (cov, est, rmse)); a.set_xlabel("시뮬레이터 참값 (outer_test, ×100)"); a.set_ylabel("OPE 추정")
            a.grid(alpha=.3)
    fig.suptitle("OPE 정확도: 학습된 정책들의 outer_test 로그 기반 추정 vs 참값 (오차막대 = ±1.96 bootstrap SE)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "ope_scatter.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
