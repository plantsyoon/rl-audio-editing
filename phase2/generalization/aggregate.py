# -*- coding: utf-8 -*-
"""Group D aggregation: OOF (5 folds concatenated, n=1347) per seed, seed t-CI, train/val/OOF gaps,
paired stratified (fold) bootstrap vs reference on seed-averaged per-clip J_mu contributions, Holm per family.
python aggregate.py  -> results/*.json, results/TABLES.md, figs/*.png"""
import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.expanduser("~/aecrl")
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from rl.data import Table, macro_metrics, per_clip_J  # noqa: E402
from rl.stats import holm, paired_bootstrap, seed_t_ci  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
tab = Table()
FOLD_OF = {}
for k in range(5):
    for i in tab.idx(tab.split_ids("outer_test", k)):
        FOLD_OF[int(i)] = k
ALL = np.array(sorted(FOLD_OF)); STRATA = np.array([FOLD_OF[i] for i in ALL])
MU = {0.5: 0.5 * tab.mu_star, 0.0: 0.0}
E15 = tab.arms.index("E15")


def load(stage, cfg):
    out = defaultdict(dict)
    for p in glob.glob(os.path.join(RUNS, stage, cfg, "f*_s*", "result.json")):
        f, s = os.path.basename(os.path.dirname(p)).split("_")
        out[int(s[1:])][int(f[1:])] = json.load(open(p))
    return out


def oof_seed(res_by_fold, mu, key="test_best", kind="maj"):
    """Concatenate fold test records -> official macro + per-clip J_mu contributions (row order = ALL)."""
    rows, ch, cost = [], [], []
    for f in range(5):
        r = res_by_fold[f][key]
        rows += r["rows"]; ch += r["choice"]; cost += r["cost"]
    rows, ch, cost = np.array(rows), np.array(ch), np.array(cost)
    o = np.argsort(rows); rows, ch, cost = rows[o], ch[o], cost[o]
    assert (rows == ALL).all()
    m = macro_metrics(tab, rows, ch, kind=kind)
    m["J_mu"] = m["J"] - 100 * mu * cost.mean(); m["cost_min"] = float(cost.mean())
    pc = per_clip_J(tab, rows, ch, kind=kind) - 100 * mu * cost
    return m, pc, ch


def side(res_by_fold, key, field="J_mu"):
    """n-weighted mean over folds of a fold-level metric (train/val)."""
    v = [res_by_fold[f][key][field] for f in range(5)]
    return float(np.mean(v))


def summarize(stage, cfg, mu, need=25):
    R = load(stage, cfg)
    seeds = sorted(s for s in R if len(R[s]) == 5)
    if len(seeds) == 0:
        return None
    rec = defaultdict(list); pcs = []
    for s in seeds:
        m, pc, _ = oof_seed(R[s], mu)
        mf, pcf, _ = oof_seed(R[s], mu, key="test_final")
        pcs.append(pc)
        for k in ("J", "J_mu", "IF", "CR", "EMR", "cost_min"):
            rec["oof_" + k].append(m[k])
        rec["oof_final_J_mu"].append(mf["J_mu"])
        rec["train_J_mu"].append(side(R[s], "train_best")); rec["train_J"].append(side(R[s], "train_best", "J"))
        rec["val_J_mu"].append(side(R[s], "val_best"))
        rec["train_final_J_mu"].append(side(R[s], "train_final")); rec["val_final_J_mu"].append(side(R[s], "val_final"))
        rec["gap_train_oof"].append(rec["train_J_mu"][-1] - m["J_mu"])
        rec["gap_train_val"].append(rec["train_J_mu"][-1] - rec["val_J_mu"][-1])
        rec["gap_final_train_oof"].append(rec["train_final_J_mu"][-1] - mf["J_mu"])
        rec["n_distinct"].append(np.mean([R[s][f]["n_distinct"] for f in range(5)]))
        rec["best_step"].append(np.mean([R[s][f]["best_step"] for f in range(5)]))
        rec["steps"].append(np.mean([R[s][f]["steps"] for f in range(5)]))
        rec["prestop"].append(np.mean([R[s][f]["test_best"]["prestop_rate"] for f in range(5)]))
    out = dict(stage=stage, cfg=cfg, mu_mult=[k for k, v in MU.items() if v == mu][0], n_seeds=len(seeds),
               complete=len(seeds) * 5 >= need)
    for k, v in rec.items():
        out[k] = seed_t_ci(v); out[k]["sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
        out[k]["values"] = [float(x) for x in v]
    out["_pc"] = np.mean(pcs, 0)
    return out


def compare(fam, ref, holm_on=True):
    rows = []
    for name, s in fam:
        if s is None or ref is None or s is ref:
            continue
        b = paired_bootstrap(s["_pc"], ref["_pc"], strata=STRATA, n_boot=10000, seed=0)
        rows.append(dict(name=name, d=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p_two"]))
    if rows and holm_on:
        adj = holm([r["p"] for r in rows])
        for r, q in zip(rows, adj):
            r["p_holm"] = float(q)
    return rows


def fmt(c, k="mean"):
    return "%.2f [%.2f, %.2f]" % (c["mean"], c["lo"], c["hi"]) if c and c.get("lo") is not None and np.isfinite(c["lo"]) else ("%.2f" % c["mean"] if c else "-")


def table(title, fam, ref_name, cmp):
    L = ["### " + title, "",
         "| 설정 | seed | 고유 clip | OOF J_μ [seed t-CI] | OOF J | IF | CR | EMR | inner_train J_μ | inner_val J_μ | 격차 train−OOF | 격차 train−val | best step | Δ vs %s [paired bootstrap 95%%] | p(Holm) |" % ref_name,
         "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|"]
    cm = {r["name"]: r for r in cmp}
    for name, s in fam:
        if s is None:
            L.append("| %s | 0 | - | (미완료) |" % name); continue
        c = cm.get(name)
        L.append("| %s | %d | %.0f | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s | %.2f | %.0f | %s | %s |" % (
            name, s["n_seeds"], s["n_distinct"]["mean"], fmt(s["oof_J_mu"]), s["oof_J"]["mean"], s["oof_IF"]["mean"],
            s["oof_CR"]["mean"], s["oof_EMR"]["mean"], s["train_J_mu"]["mean"], s["val_J_mu"]["mean"],
            fmt(s["gap_train_oof"]), s["gap_train_val"]["mean"], s["best_step"]["mean"],
            ("%+.2f [%+.2f, %+.2f]" % (c["d"], c["lo"], c["hi"])) if c else "(기준)",
            ("%.3f" % c["p_holm"]) if c and "p_holm" in c else "-"))
    return "\n".join(L) + "\n"


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")} if d else None


def e15_pc(mu):
    ch = np.full(len(ALL), E15); cost = tab.cost["tool"][ALL, E15]
    return per_clip_J(tab, ALL, ch) - 100 * mu * cost


def main():
    md = ["# Group D 집계 표 (자동 생성, aggregate.py)", "",
          "- OOF = RL-dev 바깥 5-fold outer_test 합 n=1,347, 공식 macro(다수결). seed별 OOF를 만든 뒤 seed t-CI.",
          "- Δ는 seed 평균 clip별 J_μ 기여의 fold 층화 paired bootstrap(10,000회), Holm은 표(family) 안에서만.",
          "- inner_train J_μ = 실제로 학습한 clip 전체(부분집합이면 그 부분집합)에서의 greedy best 체크포인트 점수.", ""]
    allres = {}
    # ---------- D1 ----------
    for mm in (0.5, 0.0):
        fam = [("frac %.2f" % fr, summarize("D1", "mu_mult%s_train_frac%s" % (mm, fr), MU[mm])) for fr in (0.1, 0.25, 0.5, 0.75, 1.0)]
        ref = fam[-1][1]
        cmp = compare(fam, ref)
        md.append(table("D1 학습 데이터 크기, μ=%.1fμ*" % mm, fam, "frac 1.00", cmp))
        allres["D1_mu%.1f" % mm] = dict(rows={n: strip(s) for n, s in fam}, cmp=cmp)
        # trend fit (hypothesis): J_mu = a + b*log(n), gap = c * n^-1/2
        pts = [(s["n_distinct"]["mean"], s["oof_J_mu"]["mean"], s["gap_train_oof"]["mean"]) for _, s in fam if s]
        if len(pts) >= 3:
            n, j, g = map(np.array, zip(*pts))
            A = np.c_[np.ones_like(n), np.log(n)]; ab = np.linalg.lstsq(A, j, rcond=None)[0]
            cg = np.linalg.lstsq(np.c_[n ** -0.5], g, rcond=None)[0]
            nn = np.array([861, 1077, 1722, 3444])
            allres["D1_mu%.1f" % mm]["trend"] = dict(a=float(ab[0]), b_per_log=float(ab[1]), J_per_doubling=float(ab[1] * np.log(2)),
                                                    gap_c=float(cg[0]), extrap_n=nn.tolist(),
                                                    extrap_J_mu=(ab[0] + ab[1] * np.log(nn)).tolist(), extrap_gap=(cg[0] * nn ** -0.5).tolist())
            t = allres["D1_mu%.1f" % mm]["trend"]
            md.append("- 추세 적합(가설): OOF J_μ ≈ %.2f + %.3f·ln n (2배당 %+.2f J). 격차 ≈ %.1f·n^(-1/2). 외삽 n=%s → J_μ %s, 격차 %s\n" % (
                t["a"], t["b_per_log"], t["J_per_doubling"], t["gap_c"], t["extrap_n"],
                ["%.2f" % x for x in t["extrap_J_mu"]], ["%.2f" % x for x in t["extrap_gap"]]))
    # ---------- D2 ----------
    for mm in (0.5, 0.0):
        fam = [("linear", summarize("D2", "mu_mult%s_hiddenlin" % mm, MU[mm])),
               ("32x32", summarize("D2", "mu_mult%s_hidden32,32" % mm, MU[mm])),
               ("64x64", summarize("D1", "mu_mult%s_train_frac1.0" % mm, MU[mm])),
               ("128x128", summarize("D2", "mu_mult%s_hidden128,128" % mm, MU[mm]))]
        ref = fam[2][1]; cmp = compare(fam, ref)
        md.append(table("D2 모델 용량, μ=%.1fμ*" % mm, fam, "64x64", cmp))
        allres["D2_mu%.1f" % mm] = dict(rows={n: strip(s) for n, s in fam}, cmp=cmp)
    # ---------- D3 ----------
    base = summarize("D1", "mu_mult0.5_train_frac1.0", MU[0.5])
    d3 = [("base (wd1e-4, ent0.01, drop0, ES p10)", base)]
    for nm, cfg in (("wd 1e-3", "mu_mult0.5_wd0.001"), ("wd 1e-2", "mu_mult0.5_wd0.01"),
                    ("obs dropout 0.1", "mu_mult0.5_obs_dropout0.1"), ("obs dropout 0.3", "mu_mult0.5_obs_dropout0.3"),
                    ("ent 0", "mu_mult0.5_ent0.0"), ("ent 0.03", "mu_mult0.5_ent0.03"),
                    ("조기종료 없음(50k), best 체크포인트", "mu_mult0.5_patience1000")):
        d3.append((nm, summarize("D3", cfg, MU[0.5])))
    cmp = compare(d3, base)
    md.append(table("D3 정규화, μ=0.5μ* (탐색적)", d3, "base", cmp))
    allres["D3"] = dict(rows={n: strip(s) for n, s in d3}, cmp=cmp)
    # early stopping effect: best vs final, and no-ES final
    es = []
    for nm, s in d3:
        if s:
            es.append((nm, s["oof_J_mu"]["mean"], s["oof_final_J_mu"]["mean"], s["gap_train_oof"]["mean"],
                       s["gap_final_train_oof"]["mean"], s["steps"]["mean"], s["best_step"]["mean"]))
    md.append("### D3 조기 종료 효과 (best = inner_val 최고, final = 멈춘 시점)\n\n| 설정 | OOF J_μ best | OOF J_μ final | 격차 best | 격차 final | 평균 step | best step |\n|---|---:|---:|---:|---:|---:|---:|")
    md += ["| %s | %.2f | %.2f | %.2f | %.2f | %.0f | %.0f |" % e for e in es]
    md.append("")
    allres["D3_es"] = es
    # nested inner_val-only selection among D3 variants (per fold, mean over seeds of inner_val J_mu)
    cfgs = [("base", "D1", "mu_mult0.5_train_frac1.0")] + [(nm, "D3", c) for nm, c in (
        ("wd 1e-3", "mu_mult0.5_wd0.001"), ("wd 1e-2", "mu_mult0.5_wd0.01"), ("obs dropout 0.1", "mu_mult0.5_obs_dropout0.1"),
        ("obs dropout 0.3", "mu_mult0.5_obs_dropout0.3"), ("ent 0", "mu_mult0.5_ent0.0"), ("ent 0.03", "mu_mult0.5_ent0.03"))]
    L = {nm: load(st, c) for nm, st, c in cfgs}
    if all(len(L[nm]) == 5 and all(len(L[nm][s]) == 5 for s in L[nm]) for nm in L):
        pick = {}
        for f in range(5):
            sc = {nm: np.mean([L[nm][s][f]["val_sel_score"] for s in range(5)]) for nm in L}
            pick[f] = max(sc, key=sc.get)
        vals, pcs = [], []
        for s in range(5):
            m, pc, _ = oof_seed({f: L[pick[f]][s][f] for f in range(5)}, MU[0.5]); vals.append(m["J_mu"]); pcs.append(pc)
        b = paired_bootstrap(np.mean(pcs, 0), base["_pc"], strata=STRATA, seed=0)
        allres["D3_nested"] = dict(pick=pick, oof_J_mu=seed_t_ci(vals), d_vs_base=b)
        md.append("- D3 중첩 선택(fold별 inner_val J_μ seed 평균 최대): %s → OOF J_μ %s, base 대비 %+.2f [%+.2f, %+.2f]\n" % (
            pick, fmt(seed_t_ci(vals)), b["mean"], b["lo"], b["hi"]))
    # vs E15 for reference rows
    for nm, s in (("D1 frac1.0 μ0.5", base),):
        if s:
            b = paired_bootstrap(s["_pc"], e15_pc(MU[0.5]), strata=STRATA, seed=0)
            allres["base_vs_E15"] = b
            md.append("- 참고: base(64×64, 100%%) vs E15(항상 실행) μ=0.5: %+.2f [%+.2f, %+.2f]\n" % (b["mean"], b["lo"], b["hi"]))
    json.dump(allres, open(os.path.join(HERE, "results", "summary.json"), "w"), indent=1, default=float)
    open(os.path.join(HERE, "results", "TABLES.md"), "w").write("\n".join(md))
    print("\n".join(md))
    figs(allres)


def figs(allres):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for mm, c in ((0.5, "#2a6fdb"), (0.0, "#d9822b")):
        R = allres.get("D1_mu%.1f" % mm)
        if not R:
            continue
        pts = [(s["n_distinct"]["mean"], s) for s in R["rows"].values() if s]
        n = np.array([p[0] for p in pts])
        for key, ls, lab in (("oof_J_mu", "-", "OOF"), ("train_J_mu", "--", "inner_train"), ("val_J_mu", ":", "inner_val")):
            y = np.array([p[1][key]["mean"] for p in pts]); lo = np.array([p[1][key]["lo"] for p in pts]); hi = np.array([p[1][key]["hi"] for p in pts])
            ax[0].plot(n, y, ls, color=c, marker="o", label="μ=%.1fμ* %s" % (mm, lab))
            if key == "oof_J_mu":
                ax[0].fill_between(n, lo, hi, color=c, alpha=0.15)
        g = np.array([p[1]["gap_train_oof"]["mean"] for p in pts])
        ax[1].plot(n, g, "-o", color=c, label="μ=%.1fμ*" % mm)
        t = R.get("trend")
        if t:
            xx = np.linspace(n.min(), 1722, 100)
            ax[0].plot(xx, t["a"] + t["b_per_log"] * np.log(xx), color=c, alpha=0.4, lw=1)
            ax[1].plot(xx, t["gap_c"] * xx ** -0.5, color=c, alpha=0.4, lw=1)
    ax[0].set_xlabel("distinct training clips"); ax[0].set_ylabel("J_mu (x100)"); ax[0].set_title("D1 learning curve (REINFORCE, 5 folds x 5 seeds)")
    ax[0].legend(fontsize=7); ax[1].set_xlabel("distinct training clips"); ax[1].set_ylabel("train - OOF J_mu"); ax[1].set_title("generalization gap (thin = fit, hypothesis)")
    ax[1].axhline(0, color="gray", lw=0.5); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "D1_learning_curve.png"), dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, mm in enumerate((0.5, 0.0)):
        R = allres.get("D2_mu%.1f" % mm)
        if not R:
            continue
        names = [k for k, s in R["rows"].items() if s]
        x = np.arange(len(names))
        for key, mk, lab in (("oof_J_mu", "o", "OOF"), ("train_J_mu", "s", "inner_train"), ("val_J_mu", "^", "inner_val")):
            y = [R["rows"][k][key]["mean"] for k in names]
            e = [[R["rows"][k][key]["mean"] - R["rows"][k][key]["lo"] for k in names], [R["rows"][k][key]["hi"] - R["rows"][k][key]["mean"] for k in names]]
            ax[i].errorbar(x, y, yerr=e, marker=mk, capsize=3, label=lab)
        ax[i].set_xticks(x); ax[i].set_xticklabels(names); ax[i].set_title("D2 capacity, mu=%.1f mu*" % mm); ax[i].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "D2_capacity.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
