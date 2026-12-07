# -*- coding: utf-8 -*-
"""Aggregate A1/A2 (reward sensitivity / EM reward) runs. Official metrics only for comparison.
  python agg_w.py --tags A1 [A2] --which own|off --out A1
-> results/<out>_<which>.json, <out>_<which>_TABLES.md, figs/<out>_<which>_pareto.png
RL-test is never read.
"""
import argparse, collections, glob, json, os, re, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl")); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rl.data import Table, macro_metrics
from rl.stats import paired_bootstrap, seed_t_ci, holm

tab = Table(); MUS = tab.mu_star
DEV = tab.idx(tab.split_ids("dev")); ORDER = np.sort(DEV)
n = len(ORDER)
n_if = np.isfinite(tab.IF[ORDER, 0]).sum(); n_cr = np.isfinite(tab.CR[ORDER, 0]).sum()
STRATA = tab.f["meta_complexity"][ORDER]   # stratification only (as in rl.stats usage); never state


def clipvec(rows, ch, cost, mu):
    o = np.argsort(rows); rows, ch, cost = rows[o], ch[o], cost[o]
    assert (rows == ORDER).all()
    IF = 100 * n / n_if * np.nan_to_num(tab.IF[rows, ch]); CR = 100 * n / n_cr * np.nan_to_num(tab.CR[rows, ch])
    EM = 100 * tab.EM[rows, ch]; J = 0.5 * IF + 0.5 * CR
    return dict(IF=IF, CR=CR, EMR=EM, J=J, J_mu=J - 100 * mu * cost, cost=cost, identity=100.0 * (ch == 0))


def load(tag, which):
    D = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(HERE, "runs", tag, "*", "f*_s*", "result.json")):
        cfg = f.split(os.sep)[-3]; fs = f.split(os.sep)[-2]
        fo, se = int(fs[1:fs.index("_")]), int(fs[fs.index("_s") + 2:])
        D[cfg][(fo, se)] = json.load(open(f))
    return D


def summarize(runs, which, mu):
    seeds = sorted({s for (_, s) in runs}); per = []; vals = collections.defaultdict(list)
    for s in seeds:
        if not all((f, s) in runs for f in range(5)):
            continue
        rows, ch, cost, pre, narm = [], [], [], [], []
        vI = collections.defaultdict(float); nv = 0
        for f in range(5):
            r = runs[(f, s)]; t = r["test_" + which]
            rows += t["rows"]; ch += t["choice"]; cost += t["cost"]; pre += t["prestop"]
            narm += [sum(e) for e in t["executed"]]
            v = r["val_" + which]; k = len(r["val_" + which]) and 1
            for m in ("IF", "CR", "EMR", "J", "J_mu", "cost_min", "identity_rate"):
                vals[m + "_val_f%d" % f].append(v[m])
        rows, ch, cost = np.array(rows), np.array(ch), np.array(cost)
        cv = clipvec(rows, ch, cost, mu)
        m = macro_metrics(tab, rows, ch)
        per.append(dict(cv=cv, IF=m["IF"], CR=m["CR"], EMR=m["EMR"], J=m["J"], J_mu=m["J"] - 100 * mu * cost.mean(),
                        cost=cost.mean(), identity=100 * (ch == 0).mean(), prestop=100 * np.mean(pre), n_arms=np.mean(narm)))
    if not per:
        return None
    out = {"n_seeds": len(per)}
    for k in ("IF", "CR", "EMR", "J", "J_mu", "cost", "identity", "prestop", "n_arms"):
        v = [p[k] for p in per]; ci = seed_t_ci(v)
        out[k] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, lo=ci["lo"], hi=ci["hi"], seeds=v)
    # inner_val (selection only): mean over folds of seed-mean
    for m in ("IF", "CR", "EMR", "J", "J_mu", "cost_min", "identity_rate"):
        out["val_" + m] = float(np.mean([np.mean(vals[m + "_val_f%d" % f]) for f in range(5)]))
    out["clip"] = {k: np.mean([p["cv"][k] for p in per], 0) for k in per[0]["cv"]}
    return out


def ref_policies(mu):
    """E15 (always E15, cost of E15) and the current REINFORCE (phase-1 nested selection, if available at this mu)."""
    refs = {}
    rows = ORDER; ch = np.ones(n, int); cost = tab.cost["tool"][rows, 1]
    refs["E15"] = clipvec(rows, ch, cost, mu)
    key = {0.5: "mu0.50", 0.0: "mu0.00"}.get(round(mu / MUS, 3))
    RE0 = os.path.join(ROOT, "algos", "reinforce", "runs", "sel")
    if key and os.path.isdir(RE0):
        RE = os.path.join(ROOT, "algos", "reinforce"); sel = json.load(open(os.path.join(RE, "sel.json")))[key]
        cvs = []
        for s in range(5):
            rr, cc, co = [], [], []
            for f in range(5):
                t = json.load(open(os.path.join(RE, "runs", "sel", sel[str(f)]["cfg"], "f%d_s%d" % (f, s), "result.json")))["test_best"]
                rr += t["rows"]; cc += t["choice"]; co += t["cost"]
            cvs.append(clipvec(np.array(rr), np.array(cc), np.array(co), mu))
        refs["REINFORCE_p1"] = {k: np.mean([c[k] for c in cvs], 0) for k in cvs[0]}
    return refs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", default=["A1"])
    ap.add_argument("--which", default="own"); ap.add_argument("--out", default="A1")
    a = ap.parse_args()
    D = {}
    for t in a.tags:
        D.update(load(t, a.which))
    S = {}
    for cfg, runs in sorted(D.items()):
        w, b, mm = [float(x) for x in re.match(r"w([\d.]+)_b([\d.]+)_mu([\d.]+)", cfg).groups()]
        r = summarize(runs, a.which, mm * MUS)
        if r:
            S[(w, b, mm)] = r
    mus = sorted({k[2] for k in S})
    L = ["# %s 결과 (%s 조기종료; OOF n=1,347, 5 fold, 공식 다수결 ×100; seed mean ± sd [seed t-CI])" % (a.out, a.which), ""]
    js = {"configs": {}, "comparisons": {}}
    M = ("IF", "CR", "EMR", "J", "J_mu")
    for mm in mus:
        mu = mm * MUS; refs = ref_policies(mu)
        L += ["## μ = %.2gμ*" % mm, "",
              "| w | β | seeds | inner_val J_μ | inner_val IF | IF | CR | EMR | J | J_μ | 비용 | identity% | prestop% | arm 실행 |",
              "|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|---:|---:|"]
        for rname, cv in refs.items():
            L.append("| %s | | | | | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %.1f | | |" % (
                rname, cv["IF"].mean(), cv["CR"].mean(), cv["EMR"].mean(), cv["J"].mean(), cv["J_mu"].mean(), cv["cost"].mean(), cv["identity"].mean()))
        keys = sorted(k for k in S if k[2] == mm)
        for k in keys:
            r = S[k]; f = lambda m: "%.2f ± %.2f" % (r[m]["mean"], r[m]["sd"])
            L.append("| %.2f | %.2f | %d | %.2f | %.2f | %s | %s | %s | %s | %s | %.3f | %.1f | %.1f | %.2f |" % (
                k[0], k[1], r["n_seeds"], r["val_J_mu"], r["val_IF"], f("IF"), f("CR"), f("EMR"), f("J"), f("J_mu"),
                r["cost"]["mean"], r["identity"]["mean"], r["prestop"]["mean"], r["n_arms"]["mean"]))
            js["configs"]["w%.2f_b%.2f_mu%.2f" % k] = {m: r[m] for m in r if m != "clip"}
        # paired bootstrap of seed-mean per-clip contributions vs refs and vs w=0.5,b=0 (same mu)
        L += ["", "Δ(설정 − 대상), 층화 paired bootstrap 95%% CI (10,000회), p는 Holm 보정 전/후 (μ=%.2gμ* 안 비교 묶음별)" % mm, "",
              "| 설정 | 대상 | ΔIF | ΔCR | ΔEMR | ΔJ | ΔJ_μ | Holm p(ΔJ_μ) | Holm p(ΔIF) |", "|---|---|---|---|---|---|---|---:|---:|"]
        base = S.get((0.5, 0.0, mm))
        targets = dict(refs)
        if base:
            targets["w0.5_b0(동일 하네스)"] = base["clip"]
        for tn, tcv in targets.items():
            rowsL, pj, pi = [], [], []
            for k in keys:
                if tn.startswith("w0.5_b0") and k[0] == 0.5 and k[1] == 0.0:
                    continue
                cv = S[k]["clip"]; res = {m: paired_bootstrap(cv[m], tcv[m], strata=STRATA) for m in M}
                rowsL.append((k, res)); pj.append(res["J_mu"]["p_two"]); pi.append(res["IF"]["p_two"])
            hj, hi = (holm(pj), holm(pi)) if pj else ([], [])
            for (k, res), a1, a2 in zip(rowsL, hj, hi):
                L.append("| w%.1f β%.2g | %s | %s | %s | %s | %s | %s | %.3f | %.3f |" % (
                    k[0], k[1], tn, *["%+.2f [%+.2f, %+.2f]" % (res[m]["mean"], res[m]["lo"], res[m]["hi"]) for m in M], a1, a2))
                js["comparisons"]["w%.2f_b%.2f_mu%.2f_vs_%s" % (k[0], k[1], mm, tn)] = dict(res, holm_p_Jmu=float(a1), holm_p_IF=float(a2))
        L.append("")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True); os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    json.dump(js, open(os.path.join(HERE, "results", "%s_%s.json" % (a.out, a.which)), "w"), indent=1, default=float)
    open(os.path.join(HERE, "%s_%s_TABLES.md" % (a.out, a.which)), "w").write("\n".join(L) + "\n")
    # Pareto figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    cmap = plt.get_cmap("viridis")
    for i, mm in enumerate(mus):
        keys = sorted(k for k in S if k[2] == mm); col = cmap(i / max(1, len(mus) - 1))
        X = [S[k]["CR"]["mean"] for k in keys]; Y = [S[k]["IF"]["mean"] for k in keys]; C = [S[k]["cost"]["mean"] for k in keys]
        E = [S[k]["EMR"]["mean"] for k in keys]
        ax[0].plot(X, Y, "o-", color=col, label="μ=%.2gμ*" % mm); ax[1].plot(C, Y, "o-", color=col, label="μ=%.2gμ*" % mm)
        ax[2].plot(X, E, "o-", color=col, label="μ=%.2gμ*" % mm)
        for k, x, y in zip(keys, X, Y):
            ax[0].annotate("w%.1f%s" % (k[0], "" if k[1] == 0 else " β%.2g" % k[1]), (x, y), fontsize=7)
    e = ref_policies(0.5 * MUS)
    for nm, cv, mk in [(x, e[k], m) for x, k, m in (("E15", "E15", "s"), ("REINFORCE(P1)", "REINFORCE_p1", "*")) if k in e]:
        ax[0].plot(cv["CR"].mean(), cv["IF"].mean(), mk, color="red", ms=10, label=nm)
        ax[1].plot(cv["cost"].mean(), cv["IF"].mean(), mk, color="red", ms=10, label=nm)
        ax[2].plot(cv["CR"].mean(), cv["EMR"].mean(), mk, color="red", ms=10, label=nm)
    ax[0].set_xlabel("CR"); ax[0].set_ylabel("IF"); ax[1].set_xlabel("cost (min/clip)"); ax[1].set_ylabel("IF")
    ax[2].set_xlabel("CR"); ax[2].set_ylabel("EMR")
    for x in ax:
        x.grid(alpha=.3); x.legend(fontsize=7)
    fig.suptitle("%s (%s early stop): OOF official metrics, 5-seed mean" % (a.out, a.which))
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "%s_%s_pareto.png" % (a.out, a.which)), dpi=130)
    print("\n".join(L))


if __name__ == "__main__":
    main()
