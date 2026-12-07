# -*- coding: utf-8 -*-
"""Aggregate A3 REINFORCE-Lagrangian runs.  python agg_lag.py --tag A3p|A3 [--a1 results/A1_own.json]
-> results/<tag>.json, <tag>_TABLES.md, figs/<tag>_dual.png, figs/<tag>_pareto.png"""
import argparse, collections, glob, gzip, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from agg_w import tab, ORDER, n, STRATA, clipvec, ref_policies, MUS
from rl.data import macro_metrics
from rl.stats import paired_bootstrap, seed_t_ci, holm

MU_REP = 0.5 * MUS     # J_mu reported at the phase-1 main mu for comparability


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="A3p"); ap.add_argument("--a1", default="results/A1_own.json")
    a = ap.parse_args()
    D = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(HERE, "runs", a.tag, "*", "f*_s*", "result.json")):
        cfg = f.split(os.sep)[-3]; fs = f.split(os.sep)[-2]
        D[cfg][(int(fs[1:fs.index("_")]), int(fs[fs.index("_s") + 2:]))] = f
    refs = ref_policies(MU_REP)
    S = {}
    for cfg, runs in sorted(D.items()):
        t, b, l = [float(x) for x in re.match(r"t([\d.]+)_b([\d.]+)_l([\d.]+)", cfg).groups()]
        seeds = sorted({s for (_, s) in runs if all((f, s) in runs for f in range(5))})
        if not seeds:
            continue
        per = []; vf = []; lam = []; valIF = []; foldsat = []
        for s in seeds:
            rr, cc, co = [], [], []
            for f in range(5):
                r = json.load(open(runs[(f, s)])); tb = r["test_best"]
                rr += tb["rows"]; cc += tb["choice"]; co += tb["cost"]
                vf.append(r["val_feasible"]); lam.append((r["lam_final"]["l_cr"], r["lam_final"]["l_c"])); valIF.append(r["val_best"]["IF"])
                foldsat.append((tb["CR"] >= 100 * t - 1e-9) and (tb["cost_min"] <= b + 1e-9))
            rr, cc, co = np.array(rr), np.array(cc), np.array(co)
            m = macro_metrics(tab, rr, cc); cv = clipvec(rr, cc, co, MU_REP)
            crc = tab.CR[rr, cc]
            per.append(dict(cv=cv, IF=m["IF"], CR=m["CR"], EMR=m["EMR"], J=m["J"], J_mu=m["J"] - 100 * MU_REP * co.mean(),
                            cost=co.mean(), identity=100 * (cc == 0).mean(),
                            sat_avg=float((m["CR"] >= 100 * t - 1e-9) and (co.mean() <= b + 1e-9)),
                            sat_CR=float(m["CR"] >= 100 * t - 1e-9), sat_cost=float(co.mean() <= b + 1e-9),
                            persample_CR=100 * float(np.nanmean(crc >= t)), persample_cost=100 * float(np.mean(co <= b + 1e-9))))
        o = {"n_seeds": len(per), "val_feasible_rate": 100 * float(np.mean(vf)), "val_IF": float(np.mean(valIF)),
             "fold_sat_rate": 100 * float(np.mean(foldsat)),
             "lam_cr": [float(np.mean([x[0] for x in lam])), float(np.std([x[0] for x in lam]))],
             "lam_c": [float(np.mean([x[1] for x in lam])), float(np.std([x[1] for x in lam]))]}
        for k in ("IF", "CR", "EMR", "J", "J_mu", "cost", "identity", "sat_avg", "sat_CR", "sat_cost", "persample_CR", "persample_cost"):
            v = [p[k] for p in per]; o[k] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, seeds=v)
        o["clip"] = {k: np.mean([p["cv"][k] for p in per], 0) for k in per[0]["cv"]}
        S[(t, b, l)] = o
    M = ("IF", "CR", "EMR", "J", "J_mu")
    L = ["# %s REINFORCE-Lagrangian (OOF n=1,347; 공식 다수결 ×100; J_μ는 μ=0.5μ*로 보고)" % a.tag, "",
         "| τ_CR | budget | lr_dual | seeds | inner_val 실현가능률 | inner_val IF | IF | CR | EMR | J | J_μ | 비용 | identity% | OOF 평균제약 충족(seed%) | CR충족 | cost충족 | fold별 충족% | clip별 CR_i≥τ % | clip별 cost_i≤b % | λ_CR 최종 | λ_c 최종 |",
         "|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    e = refs["E15"]; crc = tab.CR[ORDER, 1]
    L.append("| E15 | | | | | | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | 0 | | | | | %.1f | | | |" % (
        e["IF"].mean(), e["CR"].mean(), e["EMR"].mean(), e["J"].mean(), e["J_mu"].mean(), e["cost"].mean(), 100 * np.nanmean(crc >= 0.8363)))
    for k, o in sorted(S.items()):
        f = lambda m: "%.2f ± %.2f" % (o[m]["mean"], o[m]["sd"])
        L.append("| %.4g | %.2f | %.2g | %d | %.0f | %.2f | %s | %s | %s | %s | %s | %.3f | %.1f | %.0f | %.0f | %.0f | %.0f | %.1f | %.1f | %.2f ± %.2f | %.2f ± %.2f |" % (
            k[0], k[1], k[2], o["n_seeds"], o["val_feasible_rate"], o["val_IF"], f("IF"), f("CR"), f("EMR"), f("J"), f("J_mu"),
            o["cost"]["mean"], o["identity"]["mean"], 100 * o["sat_avg"]["mean"], 100 * o["sat_CR"]["mean"], 100 * o["sat_cost"]["mean"],
            o["fold_sat_rate"], o["persample_CR"]["mean"], o["persample_cost"]["mean"], *o["lam_cr"], *o["lam_c"]))
    L += ["", "Δ(CMDP − 대상), 층화 paired bootstrap 95% CI, Holm은 대상별로 설정 묶음에 적용", "",
          "| 설정 | 대상 | ΔIF | ΔCR | ΔEMR | ΔJ | ΔJ_μ(0.5μ*) | Holm p(ΔIF) |", "|---|---|---|---|---|---|---|---:|"]
    js = {"configs": {"t%.4g_b%.2f_l%.2g" % k: {m: v for m, v in o.items() if m != "clip"} for k, o in S.items()}, "cmp": {}}
    for tn, tcv in refs.items():
        rows = []; ps = []
        for k, o in sorted(S.items()):
            res = {m: paired_bootstrap(o["clip"][m], tcv[m], strata=STRATA) for m in M}; rows.append((k, res)); ps.append(res["IF"]["p_two"])
        for (k, res), hp in zip(rows, holm(ps) if ps else []):
            L.append("| τ%.4g b%.2f l%.2g | %s | %s | %s | %s | %s | %s | %.3f |" % (k[0], k[1], k[2], tn,
                     *["%+.2f [%+.2f, %+.2f]" % (res[m]["mean"], res[m]["lo"], res[m]["hi"]) for m in M], hp))
            js["cmp"]["t%.4g_b%.2f_l%.2g_vs_%s" % (*k, tn)] = dict(res, holm_p_IF=float(hp))
    json.dump(js, open(os.path.join(HERE, "results", "%s.json" % a.tag), "w"), indent=1, default=float)
    open(os.path.join(HERE, "%s_TABLES.md" % a.tag), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    # dual curves (mean over folds/seeds of logged batches, interpolated on a step grid)
    keys = sorted(S); nc = len(keys)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8)); grid = np.arange(0, 50001, 1000)
    cm = plt.get_cmap("tab20")
    for i, k in enumerate(keys):
        cfgdir = [d for d in glob.glob(os.path.join(HERE, "runs", a.tag, "*")) if
                  tuple(float(x) for x in re.match(r"t([\d.]+)_b([\d.]+)_l([\d.]+)", os.path.basename(d)).groups()) == k][0]
        arr = collections.defaultdict(list)
        for c in glob.glob(os.path.join(cfgdir, "f*_s*", "curves.json")):
            d = json.load(open(c))["dual"]; st = np.array([x["step"] for x in d])
            for key in ("l_cr", "l_c", "cr_hat", "c_hat"):
                arr[key].append(np.interp(grid, st, [x[key] for x in d], right=np.nan))
        lab = "τ%.4g b%.2f l%.2g" % k
        for j, key in enumerate(("l_cr", "l_c", "cr_hat", "c_hat")):
            a_ = ax.flat[j]; a_.plot(grid, np.nanmean(arr[key], 0), color=cm(i % 20), label=lab, lw=1.2)
            a_.set_title({"l_cr": "λ_CR", "l_c": "λ_cost", "cr_hat": "batch CR estimate (EMA)", "c_hat": "batch cost estimate (EMA, min)"}[key])
    for a_ in ax.flat:
        a_.grid(alpha=.3); a_.set_xlabel("env steps")
    ax[0, 0].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "%s_dual.png" % a.tag), dpi=120)
    # Pareto vs fixed weighted rewards (A1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    if os.path.exists(os.path.join(HERE, a.a1)):
        A1 = json.load(open(os.path.join(HERE, a.a1)))["configs"]
        for nm, c in A1.items():
            ax[0].plot(c["CR"]["mean"], c["IF"]["mean"], "o", color="gray", ms=4); ax[1].plot(c["cost"]["mean"], c["IF"]["mean"], "o", color="gray", ms=4)
        ax[0].plot([], [], "o", color="gray", label="A1 fixed weights (w, μ)")
    for i, (k, o) in enumerate(sorted(S.items())):
        ax[0].plot(o["CR"]["mean"], o["IF"]["mean"], "^", color=cm(i % 20), ms=8, label="CMDP τ%.4g b%.2f l%.2g" % k)
        ax[1].plot(o["cost"]["mean"], o["IF"]["mean"], "^", color=cm(i % 20), ms=8)
    for nm, cv, mk in [(x, refs[k], m) for x, k, m in (("E15", "E15", "s"), ("REINFORCE(P1)", "REINFORCE_p1", "*")) if k in refs]:
        ax[0].plot(cv["CR"].mean(), cv["IF"].mean(), mk, color="red", ms=11, label=nm); ax[1].plot(cv["cost"].mean(), cv["IF"].mean(), mk, color="red", ms=11)
    ax[0].set_xlabel("CR"); ax[0].set_ylabel("IF"); ax[1].set_xlabel("cost (min/clip)"); ax[1].set_ylabel("IF")
    for a_ in ax:
        a_.grid(alpha=.3)
    ax[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "%s_pareto.png" % a.tag), dpi=130)


if __name__ == "__main__":
    main()
