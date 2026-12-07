# -*- coding: utf-8 -*-
"""C1: Delta_seq = utility(sequential RL) - utility(best non-sequential policy), OOF n=1,347, mu=0.5mu*, B=3.
Per-clip utility u_i = per_clip_J(maj) - 100*mu*cost_i (mean = official J_mu). Seed-averaged per clip.
Stratified (meta_complexity, stratification only) paired bootstrap 10,000 + Holm.
  python compare.py --mu_mult 0.5 --B 3 --tag main
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.expanduser("~/aecrl")
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402

from rl.data import Table, macro_metrics, per_clip_J  # noqa: E402
from rl.stats import holm, paired_bootstrap, seed_t_ci  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RFD = os.path.join(ROOT, "algos/reinforce")
PPOD = os.path.join(ROOT, "algos/PPO-clip (masked, GAE) — Track B 주 알고리즘")
LUD = os.path.join(ROOT, "algos/linucb_lints")
tab = Table()
DEV = np.array(sorted(tab.idx(tab.split_ids("dev")).tolist()))


def util(rows, ch, cost, mu):
    rows, ch, cost = map(np.asarray, (rows, ch, cost))
    o = np.argsort(rows); rows, ch, cost = rows[o], ch[o], cost[o]
    assert np.array_equal(rows, DEV)
    m = macro_metrics(tab, rows, ch)
    return per_clip_J(tab, rows, ch) - 100 * mu * cost, m["J"], cost.mean(), ch


def method(runs, mu, label, kind):
    """runs: list of (rows, choice, cost) per seed."""
    us = [util(*r, mu) for r in runs]
    U = np.stack([u[0] for u in us])
    jmu = U.mean(1)
    return dict(label=label, kind=kind, clip=U.mean(0), seeds=len(us), J_mu=float(jmu.mean()),
                J=float(np.mean([u[1] for u in us])), cost=float(np.mean([u[2] for u in us])),
                tci=seed_t_ci(jmu) if len(us) > 1 else None, per_seed=jmu.tolist(),
                identity_rate=float(np.mean([(u[3] == 0).mean() for u in us])))


def load_all(mm, B):
    mu = mm * tab.mu_star; M = {}
    # --- sequential RL (saved OOF records of the selected checkpoints; no retraining) ---
    sel = json.load(open(os.path.join(RFD, "sel.json")))["mu%.2f" % mm]
    rdir = {3: os.path.join(RFD, "runs/sel"), 1: os.path.join(RFD, "runs/B1"), 2: os.path.join(HERE, "runs/rf_B2")}[B]
    runs = []
    for s in range(5):
        rr, cc, co = [], [], []
        for f in range(5):
            cfg = sel[str(f)]["cfg"].replace("_B3_", "_B%d_" % B)
            p = os.path.join(rdir, cfg, "f%d_s%d" % (f, s), "result.json") if B != 2 else os.path.join(rdir, "f%d_s%d" % (f, s), "result.json")
            if not os.path.exists(p):
                rr = None; break
            t = json.load(open(p))["test_best"]; rr += t["rows"]; cc += t["choice"]; co += t["cost"]
        if rr:
            runs.append((rr, cc, co))
    if runs:
        M["REINFORCE"] = method(runs, mu, "REINFORCE (중첩 선택, 5 seed)", "seq_rl")
    if B in (1, 3) and mm == 0.5:
        ps = json.load(open(os.path.join(PPOD, "runs/selection.json")))["P1"]
        base = {3: "runs/grid/P1", 1: "runs/explore/B1m05"}[B]
        runs = []
        for s in range(5):
            rr, cc, co = [], [], []
            for f in range(5):
                e, c2 = ps[str(f)]
                t = json.load(open(os.path.join(PPOD, base, "f%d" % f, "e%g_c%g" % (e, c2), "s%d" % s, "result.json")))
                rr += t["rows"]; cc += t["choice"]; co += t["cost"]
            runs.append((rr, cc, co))
        M["PPO"] = method(runs, mu, "PPO (중첩 선택, 5 seed)", "seq_rl")
    # --- existing non-RL baselines (same folds, cached by the REINFORCE study) ---
    bc = os.path.join(RFD, "runs/cache/base_B%d_DEP_mu%.2f.json" % (B, mm))
    if os.path.exists(bc):
        d = json.load(open(bc))
        kinds = {"identity": "init", "E15": "init", "best_single": "init", "prestop_x+E15": "init",
                 "rule_cascade": "obs_myopic", "dp_plugin": "seq_dp"}
        for n, k in kinds.items():
            if n in d:
                M[n] = method([(d[n]["rows"], d[n]["choice"], d[n]["cost"])], mu, n, k)
    # --- LinUCB (Track A: executes all 3 arms, pays full cost; selection on inner_val by its study) ---
    if B == 3:
        summ = json.load(open(os.path.join(LUD, "summary.json")))["fam"]
        for fam, tagn in (("LinUCB-full|spec", "ucb_full"), ("LinUCB-bandit|spec", "ucb_bandit")):
            runs = []
            for s in range(5):
                rr, cc = [], []
                for f in range(5):
                    a_, l_ = summ[fam]["sel"][str(f)]
                    t = json.load(open(os.path.join(LUD, "runs", "DEP_%s_%s_l%g_f%d_s%d.json" % (tagn, a_, l_, f, s))))
                    rr += t["ote_rows"]; cc += t["ote_choice_best"]
                rr = np.array(rr); co = tab.cost["tool"][rr][:, [1, 2, 3]].sum(1)
                runs.append((rr, cc, co))
            M["LinUCB_" + tagn.split("_")[1]] = method(runs, mu, fam + " (Track A, 3 arm 전부 실행)", "allarms")
    # --- new supervised non-sequential baselines (this study) ---
    tagdir = {(0.5, 3): "main", (0.0, 3): "mu0", (0.5, 1): "B1", (0.5, 2): "B2"}.get((mm, B))
    for fam in ("oneshot", "myopic"):
        for mdl in ("ridge", "lgbm", "mlp"):
            fs = sorted(glob.glob(os.path.join(HERE, "runs", tagdir, "%s_%s_s*.json" % (fam, mdl))))
            if not fs:
                continue
            rs = [json.load(open(f)) for f in fs]
            m = method([(r["rows"], r["choice"], r["cost"]) for r in rs], mu, "%s_%s (%d seed)" % (fam, mdl, len(rs)),
                       "init" if fam == "oneshot" else "obs_myopic")
            m["val"] = float(np.mean([np.mean([s["val_J_mu"] for s in r["sel"]]) for r in rs]))
            m["prestop"] = float(np.mean([np.mean(r["prestop"]) for r in rs])); m["n_arms"] = float(np.mean([r["n_arms"] for r in rs]))
            M["%s_%s" % (fam, mdl)] = m
    fd = os.path.join(HERE, "runs/direct/direct_mu%.2f_B%d.json" % (mm, B))
    if os.path.exists(fd):
        d = json.load(open(fd))
        m = method([(v["rows"], v["choice"], v["cost"]) for v in d["seeds"].values()], mu, "direct_mlp (x만, 기대 효용 직접 최적화, 5 seed)", "init")
        m["val"] = float(np.mean([max(f["val_scores"].values()) for f in d["folds"].values()]))
        M["direct_mlp"] = m
    return M, mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu_mult", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    M, mu = load_all(a.mu_mult, a.B)
    strata = tab.meta_complexity[DEV]
    nonseq = [k for k, v in M.items() if v["kind"] in ("init", "obs_myopic", "allarms")]
    init_only = [k for k, v in M.items() if v["kind"] in ("init", "allarms")]
    best_ns = max(nonseq, key=lambda k: M[k]["J_mu"])
    best_init = max(init_only, key=lambda k: M[k]["J_mu"])
    obs = [k for k, v in M.items() if v["kind"] == "obs_myopic"]
    best_obs = max(obs, key=lambda k: M[k]["J_mu"]) if obs else None
    # pair list: every RL x every non-RL comparator; Holm over the whole table (per RL algo)
    cmp = {}
    for rl in [k for k, v in M.items() if v["kind"] == "seq_rl"]:
        others = [k for k in M if M[k]["kind"] != "seq_rl"]
        res = {o: paired_bootstrap(M[rl]["clip"], M[o]["clip"], strata, 10000, seed=0) for o in others}
        adj = holm([res[o]["p_two"] for o in others])
        for o, p in zip(others, adj):
            res[o]["p_holm"] = float(p)
        cmp[rl] = res
    # RL - RL
    if "PPO" in M and "REINFORCE" in M:
        cmp["REINFORCE_vs_PPO"] = paired_bootstrap(M["REINFORCE"]["clip"], M["PPO"]["clip"], strata, 10000, seed=0)
    # myopic (obs) vs init-only: value of intermediate observation without RL
    extra = {}
    if best_obs:
        extra["best_obs_minus_best_init"] = paired_bootstrap(M[best_obs]["clip"], M[best_init]["clip"], strata, 10000, seed=0)
    out = dict(mu_mult=a.mu_mult, B=a.B, mu=mu, best_nonseq=best_ns, best_init_only=best_init, best_obs_myopic=best_obs,
               methods={k: {kk: vv for kk, vv in v.items() if kk != "clip"} for k, v in M.items()}, cmp=cmp, extra=extra)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results/c1_%s.json" % a.tag), "w"), indent=1, default=float, ensure_ascii=False)
    np.savez(os.path.join(HERE, "results/c1_%s_clip.npz" % a.tag), rows=DEV, **{k: v["clip"] for k, v in M.items()})
    # markdown table
    L = ["### μ=%.2fμ*, B=%d (OOF n=%d)" % (a.mu_mult, a.B, len(DEV)), "",
         "| 정책 | 종류 | seed | J | J_μ [seed t-CI] | 비용(분) | identity 제출 | inner-val J_μ |", "|---|---|---:|---:|---|---:|---:|---:|"]
    kname = {"seq_rl": "순차 RL", "seq_dp": "순차 DP(FQI)", "init": "초기 상태만", "obs_myopic": "중간 관측·근시안", "allarms": "전부 실행(Track A)"}
    for k in sorted(M, key=lambda k: -M[k]["J_mu"]):
        v = M[k]; t = v["tci"]
        L.append("| %s | %s | %d | %.2f | %.2f%s | %.3f | %.1f%% | %s |" % (
            k, kname[v["kind"]], v["seeds"], v["J"], v["J_mu"], " [%.2f, %.2f]" % (t["lo"], t["hi"]) if t else "",
            v["cost"], 100 * v["identity_rate"], "%.2f" % v["val"] if "val" in v else "—"))
    for rl in [k for k in cmp if k in M]:
        L += ["", "**Δ = %s − 비교 대상 (J_μ, paired bootstrap 95%% CI, Holm은 %s 비교 %d개 안에서)**" % (rl, rl, len(cmp[rl])), "",
              "| 비교 대상 | Δ [95% CI] | p | p_Holm |", "|---|---|---:|---:|"]
        for o in sorted(cmp[rl], key=lambda o: -M[o]["J_mu"]):
            c = cmp[rl][o]
            L.append("| %s%s | %+.2f [%+.2f, %+.2f] | %.4f | %.4f |" % (o, " ★best non-seq" if o == best_ns else "", c["mean"], c["lo"], c["hi"], c["p_two"], c["p_holm"]))
    if "REINFORCE_vs_PPO" in cmp:
        c = cmp["REINFORCE_vs_PPO"]; L += ["", "REINFORCE − PPO: %+.2f [%+.2f, %+.2f], p=%.4f" % (c["mean"], c["lo"], c["hi"], c["p_two"])]
    if extra:
        c = extra["best_obs_minus_best_init"]
        L += ["", "중간 관측 이용(비RL) 최선 %s − 초기 상태만 최선 %s: %+.2f [%+.2f, %+.2f], p=%.4f" % (best_obs, best_init, c["mean"], c["lo"], c["hi"], c["p_two"])]
    open(os.path.join(HERE, "results/c1_%s.md" % a.tag), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
