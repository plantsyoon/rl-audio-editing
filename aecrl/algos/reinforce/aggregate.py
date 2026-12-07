# -*- coding: utf-8 -*-
"""Aggregate REINFORCE runs: nested HP selection on inner_val, OOF metrics, CIs, curves, RESULT tables.
  python aggregate.py --select      -> sel.json (per outer fold, config with max mean inner_val J_mu over seeds)
  python aggregate.py --report      -> tables (results/*.json, RESULT_TABLES.md) and figures (figs/*.png)
RL-test is never read.
"""
import argparse
import collections
import glob
import gzip
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np  # noqa: E402

from rl.data import DEP, DEP2, Table, macro_metrics, per_clip_J, reward_matrix  # noqa: E402
from rl.evaluate import build_fold  # noqa: E402
from rl.stats import holm, paired_bootstrap, seed_t_ci  # noqa: E402

RUNS = os.path.join(HERE, "runs")
FOLDS, SEEDS = range(5), range(5)
tab = Table()


def load(tag):
    """-> {cfgname: {(fold, seed): result}}"""
    D = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(RUNS, tag, "*", "f*_s*", "result.json")):
        cfg = f.split(os.sep)[-3]; fs = f.split(os.sep)[-2]
        fo, se = int(fs[1:fs.index("_")]), int(fs[fs.index("_s") + 2:])
        D[cfg][(fo, se)] = json.load(open(f))
    return D


def jload(p):
    """curves.json is gzipped after the runs finish (disk budget); read either form."""
    if os.path.exists(p):
        return json.load(open(p))
    return json.load(gzip.open(p + ".gz", "rt"))


def curves(tag, cfg, fold, seed):
    return jload(os.path.join(RUNS, tag, cfg, "f%d_s%d" % (fold, seed), "curves.json"))


def oof(results, pick, seed, which="test_best"):
    """pick: fold -> cfgname (or a single cfgname). Concatenate the outer_test records of fold 0..4."""
    rows, ch, cost = [], [], []
    for f in FOLDS:
        c = pick[f] if isinstance(pick, dict) else pick
        res = results[c][(f, seed)]
        r = {"init_sample": lambda: res["init"]["test_sample"], "init_greedy": lambda: res["init"]["test_greedy"]}.get(which, lambda: res[which])()
        rows += r["rows"]; ch += r["choice"]; cost += r["cost"]
    return np.array(rows), np.array(ch), np.array(cost)


def metrics(rows, ch, cost, mu):
    m = macro_metrics(tab, rows, ch)
    m["J_mu"] = m["J"] - 100 * mu * cost.mean(); m["cost_min"] = float(cost.mean())
    m["identity_rate"] = float((ch == 0).mean())
    m["clip"] = per_clip_J(tab, rows, ch) - 100 * mu * cost
    return m


def base_cache(B, arms, mm):
    fn = os.path.join(RUNS, "cache", "base_B%d_%s_mu%.2f.json" % (B, arms, mm))
    if not os.path.exists(fn):
        return None
    d = json.load(open(fn)); mu = mm * tab.mu_star; out = {}
    for n, r in d.items():
        rows = np.array(r["rows"])
        if n == "random":
            cl = np.mean([per_clip_J(tab, rows, np.array(s["choice"])) - 100 * mu * np.array(s["cost"]) for s in r["seeds"]], 0)
            out[n] = dict(J=r["J"], J_mu=r["J_mu"], clip=cl, rows=rows,
                          cost_min=float(np.mean([np.mean(s["cost"]) for s in r["seeds"]])))
        else:
            m = metrics(rows, np.array(r["choice"]), np.array(r["cost"]), mu); m["rows"] = rows
            m["prestop_rate"] = r["prestop_rate"]; out[n] = m
    return out


def double_boot(D, strata, n_boot=10000, seed=0):
    """D[s, i]: per-clip difference for training seed s. Resample seeds and clips (stratified) jointly."""
    rng = np.random.RandomState(seed); S, N = D.shape
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    out = np.zeros(n_boot)
    for b in range(n_boot):
        ss = rng.randint(0, S, S)
        idx = np.concatenate([g[rng.randint(0, len(g), len(g))] for g in groups])
        out[b] = D[ss][:, idx].mean()
    return dict(mean=float(D.mean()), lo=float(np.quantile(out, 0.025)), hi=float(np.quantile(out, 0.975)))


def cfg_label(c):
    lr = c.split("_lr")[1].split("_")[0]; G = c.split("_G")[1].split("_")[0]
    extra = c.split("_G%s" % G)[1]
    return "lr=%s M=%s%s" % (lr, G, extra.replace("_", " "))


def select():
    R = load("sel"); sel = {}
    tbl = {}
    for mm in (0.5, 0.0):
        cfgs = sorted(c for c in R if c.startswith("mu_mult%s_" % mm))
        sel["mu%.2f" % mm] = {}
        for f in FOLDS:
            sc = {c: np.mean([R[c][(f, s)]["val_best"]["J_mu"] for s in SEEDS if (f, s) in R[c]]) for c in cfgs}
            best = max(sc, key=sc.get)
            lr = float(best.split("_lr")[1].split("_")[0]); G = int(best.split("_G")[1].split("_")[0])
            sel["mu%.2f" % mm][str(f)] = dict(cfg=best, lr=lr, G=G, val_score=sc[best])
            tbl.setdefault(mm, {})[f] = sc
    json.dump(sel, open(os.path.join(HERE, "sel.json"), "w"), indent=1)
    print(json.dumps(sel, indent=1))


def summarize(results, pick, mu, base, strata, label):
    """Selected-policy OOF summary over seeds + paired comparisons."""
    seeds = [s for s in SEEDS if all((f, s) in results[pick[f] if isinstance(pick, dict) else pick] for f in FOLDS)]
    per = [metrics(*oof(results, pick, s), mu) for s in seeds]
    rows = oof(results, pick, seeds[0])[0]
    out = dict(label=label, n_seeds=len(seeds))
    for k in ("J", "J_mu", "IF", "CR", "EMR", "cost_min", "identity_rate", "IF_micro", "CR_micro"):
        v = [p[k] for p in per]; out[k] = float(np.mean(v)); out[k + "_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        out[k + "_tci"] = seed_t_ci(v)
    out["per_seed_J_mu"] = [p["J_mu"] for p in per]; out["per_seed_J"] = [p["J"] for p in per]
    clip = np.mean([p["clip"] for p in per], 0); out["_clip"] = clip; out["_rows"] = rows
    # pre-stop rate and arm count from records
    pre, narm = [], []
    for s in seeds:
        for f in FOLDS:
            c = pick[f] if isinstance(pick, dict) else pick
            r = results[c][(f, s)]["test_best"]; pre.append(r["prestop_rate"] * len(r["rows"])); narm.append(r["n_arms"] * len(r["rows"]))
    out["prestop_rate"] = float(np.sum(pre) / (len(seeds) * len(rows))); out["n_arms"] = float(np.sum(narm) / (len(seeds) * len(rows)))
    out["val_score"] = float(np.mean([results[pick[f] if isinstance(pick, dict) else pick][(f, s)]["val_best"]["J_mu"] for f in FOLDS for s in seeds]))
    if base is not None:
        assert np.array_equal(base["E15"]["rows"], rows)
        out["cmp"] = {}
        Dm = np.stack([p["clip"] for p in per])
        for n in ("E15", "identity", "random", "best_single", "rule_cascade", "prestop_x+E15", "dp_plugin"):
            if n in base:
                out["cmp"][n] = paired_bootstrap(clip, base[n]["clip"], strata, 10000, seed=0)
                out["cmp"][n]["double"] = double_boot(Dm - base[n]["clip"][None], strata, 4000, seed=1)
        # untrained (initial network) on the same clips, same seeds
        for w in ("init_sample", "init_greedy"):
            pi = [metrics(*oof(results, pick, s, w), mu) for s in seeds]
            out[w] = dict(J_mu=float(np.mean([p["J_mu"] for p in pi])), J=float(np.mean([p["J"] for p in pi])))
            out["cmp"][w] = paired_bootstrap(clip, np.mean([p["clip"] for p in pi], 0), strata, 10000, seed=0)
    return out


def interp(x, y, grid, binned=False):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if binned:      # mean of update-level values inside each grid bin (smoother than point sampling)
        out = np.full(len(grid), np.nan); w = grid[1] - grid[0]
        for k, g in enumerate(grid):
            sel = (x > g - w / 2) & (x <= g + w / 2)
            if sel.any():
                out[k] = y[sel].mean()
        return out
    return np.interp(grid, x, y, right=np.nan)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True); os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    sel = json.load(open(os.path.join(HERE, "sel.json")))
    R = load("sel")
    L = []
    allres = {}
    grid = np.arange(0, 50001, 1000)
    for mm in (0.5, 0.0):
        mu = mm * tab.mu_star; key = "mu%.2f" % mm
        base = base_cache(3, "DEP", mm)
        rows0 = None
        cfgs = sorted(c for c in R if c.startswith("mu_mult%s_" % mm))
        strata = None
        if base is not None:
            strata = tab.meta_complexity[base["E15"]["rows"]]
        # ---- HP grid (exploratory: OOF of every fixed config) ----
        L += ["## HP 격자 — B=3, K=3, μ=%.2fμ* (RL-dev 바깥 5-fold OOF, seed 5개)" % mm, "",
              "| 설정 | baseline | inner-val J_μ (선택 점수, 평균±sd) | OOF J | OOF J_μ (seed 평균 [t-CI]) | 비용(분) | 사전 정지 | 최고 step(평균) | 조기 종료 비율 | adv sd | 학습 시간(s) |",
              "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
        grid_rows = {}
        for c in cfgs:
            sm = summarize(R, c, mu, None, None, c)
            vals = [R[c][k]["val_best"]["J_mu"] for k in R[c]]
            bs = np.mean([R[c][k]["best_step"] for k in R[c]]); es = np.mean([R[c][k]["early_stopped"] for k in R[c]])
            advsd = np.mean([np.mean([u["adv_std"] for u in curves("sel", c, f, s)["upd"]]) for (f, s) in R[c]])
            sec = np.mean([R[c][k]["sec"] for k in R[c]])
            base_name = R[c][(0, 0)]["baseline"]
            t = sm["J_mu_tci"]
            L.append("| %s | %s | %.2f ± %.2f | %.2f | %.2f [%.2f, %.2f] | %.3f | %.1f%% | %.0f | %.0f%% | %.4f | %.0f |" % (
                cfg_label(c), base_name, np.mean(vals), np.std(vals), sm["J"], sm["J_mu"], t["lo"], t["hi"], sm["cost_min"],
                100 * sm["prestop_rate"], bs, 100 * es, advsd, sec))
            grid_rows[c] = dict(val=float(np.mean(vals)), val_sd=float(np.std(vals)), J=sm["J"], J_mu=sm["J_mu"], tci=t,
                                cost=sm["cost_min"], prestop=sm["prestop_rate"], best_step=float(bs), adv_sd=float(advsd))
        L.append("")
        # ---- nested selection ----
        pick = {f: sel[key][str(f)]["cfg"] for f in FOLDS}
        sm = summarize(R, pick, mu, base, strata, "REINFORCE (fold별 inner-val 선택)")
        allres[key] = dict(grid=grid_rows, selected=pick, summary={k: v for k, v in sm.items() if not k.startswith("_")})
        L += ["### 중첩 선택(nested selection) 결과 — μ=%.2fμ*" % mm, "",
              "fold별 선택: " + ", ".join("f%d: %s" % (f, cfg_label(pick[f])) for f in FOLDS), "",
              "- OOF J_μ = **%.2f** (seed 5개 평균, seed t-CI [%.2f, %.2f], sd %.2f), J = %.2f (IF %.2f / CR %.2f / EMR %.2f), 비용 %.3f분, 사전 정지 %.1f%%, identity 제출 %.1f%%, arm 실행 %.2f개" % (
                  sm["J_mu"], sm["J_mu_tci"]["lo"], sm["J_mu_tci"]["hi"], sm["J_mu_sd"], sm["J"], sm["IF"], sm["CR"], sm["EMR"],
                  sm["cost_min"], 100 * sm["prestop_rate"], 100 * sm["identity_rate"], sm["n_arms"]),
              "- seed별 OOF J_μ: " + ", ".join("%.2f" % v for v in sm["per_seed_J_mu"]),
              "- inner-val 선택 점수(최고 체크포인트) 평균 %.2f ↔ OOF %.2f: 낙관 편향(optimism) %.2f" % (sm["val_score"], sm["J_mu"], sm["val_score"] - sm["J_mu"]),
              ""]
        # diagnostics: train(subset) vs inner-val gap at the selected checkpoint, train return / naive oracle
        gaps, ratios = [], []
        for f in FOLDS:
            feat, Rf, _ = build_fold(tab, f, DEP)
            tr = tab.idx(tab.split_ids("inner_train", f)); cols = tab.arm_cols(DEP)
            orc = np.max(np.stack([Rf[tr, 0]] + [Rf[tr, c] - mu * tab.cost["tool"][tr, c] for c in cols], 1), 1).mean()
            for s in SEEDS:
                cv = curves("sel", pick[f], f, s)["ev"]; bst = R[pick[f]][(f, s)]["best_step"]
                e = [x for x in cv if x["step"] == bst][0]
                gaps.append(e["train_J_mu"] - e["J_mu"]); ratios.append(e["train_ret"] / orc)
        allres[key]["diag"] = dict(gap_train_minus_val=float(np.mean(gaps)), gap_sd=float(np.std(gaps)),
                                   train_ret_over_naive_oracle=float(np.mean(ratios)))
        L += ["- 선택 체크포인트에서 inner-train 부분집합(216) J_μ − inner-val J_μ = %.2f ± %.2f (일반화 격차), 학습 리턴/naive oracle(soft, 비용 포함) = %.3f" % (
            np.mean(gaps), np.std(gaps), np.mean(ratios)), ""]
        if base is not None:
            L += ["| 비교 대상 | 대상 J_μ | ΔJ_μ (REINFORCE − 대상), clip 층화 paired bootstrap 95% CI | 이중 bootstrap(seed×clip) 95% CI | p(양측) |",
                  "|---|---:|---|---|---:|"]
            for n, ci in sm["cmp"].items():
                bj = base[n]["J_mu"] if n in base else sm[n]["J_mu"]
                dbl = ci.get("double")
                L.append("| %s | %.2f | %+.2f [%+.2f, %+.2f] | %s | %.4f |" % (
                    {"init_sample": "학습 전(초기망, 확률 표집)", "init_greedy": "학습 전(초기망, greedy)"}.get(n, n), bj,
                    ci["mean"], ci["lo"], ci["hi"], "[%+.2f, %+.2f]" % (dbl["lo"], dbl["hi"]) if dbl else "—", ci["p_two"]))
            L.append("")
            allres[key]["base"] = {n: dict(J=float(v["J"]), J_mu=float(v["J_mu"]), cost=float(v.get("cost_min", np.nan))) for n, v in base.items()}
        # ---- curves: grid (inner-val J_mu vs step) ----
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
        for c in cfgs:
            ys = np.array([interp([e["step"] for e in curves("sel", c, f, s)["ev"]], [e["J_mu"] for e in curves("sel", c, f, s)["ev"]], grid) for (f, s) in R[c]])
            ax[0].plot(grid, np.nanmean(ys, 0), label=cfg_label(c))
            ys = np.array([interp([u["step"] for u in curves("sel", c, f, s)["upd"]], [u["ret"] for u in curves("sel", c, f, s)["upd"]], grid) for (f, s) in R[c]])
            ax[1].plot(grid, 100 * np.nanmean(ys, 0), label=cfg_label(c))
            ys = np.array([interp([u["step"] for u in curves("sel", c, f, s)["upd"]], [u["loss_pg"] for u in curves("sel", c, f, s)["upd"]], grid) for (f, s) in R[c]])
            ax[2].plot(grid, np.nanmean(ys, 0), label=cfg_label(c))
        ax[0].set_title("inner-val J_mu (greedy, official maj) mu=%.2f mu*" % mm); ax[1].set_title("train episode return x100 (sampled, soft)")
        ax[2].set_title("policy-gradient loss"); [a.set_xlabel("env steps") for a in ax]; ax[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "grid_curves_mu%.2f.png" % mm), dpi=110); plt.close(fig)
    json.dump(allres, open(os.path.join(HERE, "results", "main.json"), "w"), indent=1, default=float)
    # ---- ablations / shuffle / ext ----
    L += ext_tables(sel, grid, plt)
    for k in allres:
        allres[k]["base"] = allres[k].get("base", {})
    if any(t == "pareto" for (t, _, _) in EXT):
        pareto_fig(plt, allres)
    json.dump({"|".join(k): v for k, v in EXT.items()}, open(os.path.join(HERE, "results", "ext.json"), "w"), indent=1, default=float)
    open(os.path.join(HERE, "RESULT_TABLES.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main_curves(plt, sel, grid, mm, extra):
    """Selected config (per fold) learning curves, mean ± sd over 5 folds x 5 seeds, + controls."""
    key = "mu%.2f" % mm
    R = load("sel")
    pick = {f: sel[key][str(f)]["cfg"] for f in FOLDS}
    def stack(tag, picks, fld, src):
        out = []
        for f in FOLDS:
            for s in SEEDS:
                p = os.path.join(RUNS, tag, picks[f], "f%d_s%d" % (f, s), "curves.json")
                if not (os.path.exists(p) or os.path.exists(p + ".gz")):
                    continue
                c = jload(p)
                out.append(interp([e["step"] for e in c[src]], [e[fld] for e in c[src]], np.arange(0, 50001, 2000) if src == "upd" else grid, binned=src == "upd"))
        return np.array(out)
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    series = [("REINFORCE (selected)", "sel", pick)] + extra
    for lab, tag, pk in series:
        for a_, fld, src, sc in ((ax[0, 0], "ret", "upd", 100), (ax[0, 1], "J_mu", "ev", 1), (ax[0, 2], "train_J_mu", "ev", 1),
                                 (ax[1, 0], "loss_pg", "upd", 1), (ax[1, 1], "loss_v", "upd", 1), (ax[1, 2], "norm_entropy", "upd", 1)):
            Y = stack(tag, pk, fld, src)
            if len(Y) == 0:
                continue
            m, sd = np.nanmean(Y, 0) * sc, np.nanstd(Y, 0) * sc
            gx = np.arange(0, 50001, 2000) if src == "upd" else grid
            a_.plot(gx, m, label="%s (n=%d)" % (lab, len(Y))); a_.fill_between(gx, m - sd, m + sd, alpha=0.15)
    titles = ["train episode return x100 (sampled, soft reward incl. cost)", "inner-val J_mu (greedy, official)",
              "inner-train subset J_mu (greedy) - gap vs inner-val", "policy-gradient loss", "critic MSE (V_psi vs G_t)",
              "normalized entropy H/ln|A(s)|"]
    for a_, t in zip(ax.flat, titles):
        a_.set_title(t, fontsize=10); a_.set_xlabel("env steps")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("REINFORCE + baseline, B=3, K=3, mu=%.2f mu* (mean +- sd over folds x seeds)" % mm)
    fig.tight_layout(); fn = os.path.join(HERE, "figs", "curves_main_mu%.2f.png" % mm); fig.savefig(fn, dpi=110); plt.close(fig)
    return fn


EXT = {}


def pareto_fig(plt, main):
    """J (official) vs mean cost, and J_mu vs mu/mu*, for REINFORCE (selected config) and the baselines."""
    pts = {0.0: main["mu0.00"], 0.5: main["mu0.50"]}
    for (tag, stem, rest), v in EXT.items():
        if tag == "pareto":
            pts[v["mm"]] = dict(summary=dict(J=v["J"], J_mu=v["J_mu"], cost_min=v["cost"]), base=v["base"])
    mms = sorted(pts)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].plot([pts[m]["summary"]["cost_min"] for m in mms], [pts[m]["summary"]["J"] for m in mms], "o-", label="REINFORCE (per mu)")
    for m in mms:
        ax[0].annotate("%.2g" % m, (pts[m]["summary"]["cost_min"], pts[m]["summary"]["J"]), fontsize=7)
    for n, mk in (("dp_plugin", "s--"), ("prestop_x+E15", "^--")):
        xs = [pts[m]["base"][n]["cost"] for m in mms if n in pts[m].get("base", {})]
        ys = [pts[m]["base"][n]["J"] for m in mms if n in pts[m].get("base", {})]
        ax[0].plot(xs, ys, mk, label=n, alpha=0.7)
    b0 = pts[0.0]["base"]
    for n in ("E15", "identity", "rule_cascade"):
        ax[0].plot([b0[n]["cost"]], [b0[n]["J"]], "x", ms=9, label=n)
    ax[0].set_xlabel("mean cost (min/clip, tool-count model)"); ax[0].set_ylabel("J (official macro)"); ax[0].legend(fontsize=7)
    ax[0].set_title("quality-cost (labels = mu/mu*)")
    for n, mk in (("REINFORCE", "o-"), ("dp_plugin", "s--"), ("prestop_x+E15", "^--"), ("E15", "x:"), ("identity", "d:")):
        ys = [pts[m]["summary"]["J_mu"] if n == "REINFORCE" else pts[m]["base"].get(n, {}).get("J_mu", np.nan) for m in mms]
        ax[1].plot(mms, ys, mk, label=n)
    ax[1].set_xlabel("mu / mu*"); ax[1].set_ylabel("J_mu"); ax[1].legend(fontsize=7); ax[1].set_title("J_mu vs cost weight (B=3, K=3)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "pareto.png"), dpi=110); plt.close(fig)


def ext_tables(sel, grid, plt):
    L = []
    # curves with controls
    for mm in (0.5, 0.0):
        extra = []
        Sh = load("shuffle")
        if Sh:
            k = {f: sel["mu%.2f" % mm][str(f)] for f in FOLDS}
            pk = {f: "mu_mult%s_B3_armsDEP_lr%s_G%d_shuffle1" % (mm, k[f]["lr"], k[f]["G"]) for f in FOLDS}
            extra.append(("reward-shuffle control", "shuffle", pk))
        if mm == 0.5 and load("abl_none"):
            lr = sel["mu0.50"]["0"]["lr"]
            extra.append(("no baseline (lr=%s)" % lr, "abl_none", {f: "mu_mult0.5_B3_armsDEP_lr%s_G1_baselinenone" % lr for f in FOLDS}))
        main_curves(plt, sel, grid, mm, extra)
    # ablation table
    A = load("abl_none"); Sh = load("shuffle")
    if A or Sh:
        L += ["## 대조 실험: baseline 없음(vanilla REINFORCE)과 보상 셔플(reward shuffle)", "",
              "| 설정 | μ/μ* | inner-val J_μ | OOF J | OOF J_μ (seed 평균 [t-CI]) | 비용 | 사전 정지 | adv sd | ΔJ_μ vs E15 [paired CI] | ΔJ_μ vs 선택된 REINFORCE [paired CI] |",
              "|---|---:|---:|---:|---|---:|---:|---:|---|---|"]
        Rsel = load("sel")
        for tag, D in (("abl_none", A), ("shuffle", Sh)):
            for c in sorted(D):
                mm = float(c.split("mu_mult")[1].split("_")[0]); mu = mm * tab.mu_star
                base = base_cache(3, "DEP", mm)
                if not all((f, s) in D[c] for f in FOLDS for s in SEEDS) and tag == "abl_none":
                    continue
                if tag == "shuffle":
                    # shuffle configs are per-fold: build pick across cfg names
                    continue
                sm = summarize(D, c, mu, base, tab.meta_complexity[base["E15"]["rows"]], c)
                pick = {f: sel["mu%.2f" % mm][str(f)]["cfg"] for f in FOLDS}
                ref = summarize(Rsel, pick, mu, None, None, "")
                ci = paired_bootstrap(sm["_clip"], ref["_clip"], tab.meta_complexity[sm["_rows"]], 10000)
                advsd = np.mean([np.mean([u["adv_std"] for u in curves(tag, c, f, s)["upd"]]) for (f, s) in D[c]])
                L.append("| no baseline, %s | %.2f | %.2f | %.2f | %.2f [%.2f, %.2f] | %.3f | %.1f%% | %.4f | %+.2f [%+.2f, %+.2f] | %+.2f [%+.2f, %+.2f] |" % (
                    cfg_label(c).split(" baseline")[0], mm, sm["val_score"], sm["J"], sm["J_mu"], sm["J_mu_tci"]["lo"], sm["J_mu_tci"]["hi"],
                    sm["cost_min"], 100 * sm["prestop_rate"], advsd, sm["cmp"]["E15"]["mean"], sm["cmp"]["E15"]["lo"], sm["cmp"]["E15"]["hi"],
                    ci["mean"], ci["lo"], ci["hi"]))
        if Sh:
            for mm in (0.5, 0.0):
                mu = mm * tab.mu_star; base = base_cache(3, "DEP", mm)
                k = {f: sel["mu%.2f" % mm][str(f)] for f in FOLDS}
                pk = {f: "mu_mult%s_B3_armsDEP_lr%s_G%d_shuffle1" % (mm, k[f]["lr"], k[f]["G"]) for f in FOLDS}
                if not all(pk[f] in Sh and all((f, s) in Sh[pk[f]] for s in SEEDS) for f in FOLDS):
                    continue
                sm = summarize(Sh, pk, mu, base, tab.meta_complexity[base["E15"]["rows"]], "shuffle")
                ref = summarize(Rsel, {f: k[f]["cfg"] for f in FOLDS}, mu, None, None, "")
                ci = paired_bootstrap(sm["_clip"], ref["_clip"], tab.meta_complexity[sm["_rows"]], 10000)
                advsd = np.mean([np.mean([u["adv_std"] for u in curves("shuffle", pk[f], f, s)["upd"]]) for f in FOLDS for s in SEEDS])
                L.append("| 보상 셔플(선택 설정) | %.2f | %.2f | %.2f | %.2f [%.2f, %.2f] | %.3f | %.1f%% | %.4f | %+.2f [%+.2f, %+.2f] | %+.2f [%+.2f, %+.2f] |" % (
                    mm, sm["val_score"], sm["J"], sm["J_mu"], sm["J_mu_tci"]["lo"], sm["J_mu_tci"]["hi"], sm["cost_min"],
                    100 * sm["prestop_rate"], advsd, sm["cmp"]["E15"]["mean"], sm["cmp"]["E15"]["lo"], sm["cmp"]["E15"]["hi"],
                    ci["mean"], ci["lo"], ci["hi"]))
        L.append("")
    # exploratory: lr above the grid edge (not part of selection)
    E = load("edge")
    if E:
        Rsel = load("sel")
        L += ["## 탐색적: 격자 밖 lr=3e-3 (선택에 쓰지 않음, 격자 끝 lr=1e-3이 매번 뽑힌 데 대한 확인)", "",
              "| 설정 | μ/μ* | inner-val J_μ | OOF J | OOF J_μ (seed 평균 [t-CI]) | 비용 | 사전 정지 | ΔJ_μ vs 같은 M의 lr=1e-3 [paired CI] |",
              "|---|---:|---:|---:|---|---:|---:|---|"]
        for c in sorted(E):
            if not all((f, s) in E[c] for f in FOLDS for s in SEEDS):
                continue
            mm = float(c.split("mu_mult")[1].split("_")[0]); mu = mm * tab.mu_star
            sm = summarize(E, c, mu, None, None, c)
            ref = summarize(Rsel, c.replace("lr0.003", "lr0.001"), mu, None, None, "")
            ci = paired_bootstrap(sm["_clip"], ref["_clip"], tab.meta_complexity[sm["_rows"]], 10000)
            L.append("| %s | %.2f | %.2f | %.2f | %.2f [%.2f, %.2f] | %.3f | %.1f%% | %+.2f [%+.2f, %+.2f] |" % (
                cfg_label(c), mm, sm["val_score"], sm["J"], sm["J_mu"], sm["J_mu_tci"]["lo"], sm["J_mu_tci"]["hi"], sm["cost_min"],
                100 * sm["prestop_rate"], ci["mean"], ci["lo"], ci["hi"]))
        L.append("")
    # extended settings
    for tag, title in (("pareto", "Pareto(μ 격자, B=3, μ=0.5μ* 선택 설정 고정)"), ("B1", "B=1"), ("K2", "K=2(E13 제외), B=2"), ("sens", "민감도(μ=0.5μ*, seed 3개)")):
        D = load(tag)
        if not D:
            continue
        L += ["## %s" % title, "",
              "| 설정 | OOF J | OOF J_μ (seed 평균 [t-CI]) | 비용 | 사전 정지 | 대상 E15 J_μ | ΔJ_μ vs E15 [CI] | DP plug-in J_μ | ΔJ_μ vs DP [CI] | prestop J_μ | identity J_μ |",
              "|---|---:|---|---:|---:|---:|---|---:|---|---:|---:|"]
        groups = collections.defaultdict(dict)
        for c in D:   # group per-fold config names into one setting (lr/G differ by fold)
            stem = c.split("_lr")[0]; rest = "_".join(c.split("_G")[1].split("_")[1:])
            for (f, s), r in D[c].items():
                groups[(stem, rest)][(f, s)] = r
        for (stem, rest), d in sorted(groups.items()):
            mm = float(stem.split("mu_mult")[1].split("_")[0]); B = int(stem.split("_B")[1].split("_")[0]); arms = stem.split("_arms")[1]
            mu = mm * tab.mu_star
            seeds = sorted({s for (f, s) in d if all((ff, s) in d for ff in FOLDS)})
            if not seeds:
                continue
            fake = {"x": {k: v for k, v in d.items()}}
            base = base_cache(B, arms, mm)
            strata = tab.meta_complexity[base["E15"]["rows"]] if base else None
            sm = summarize(fake, "x", mu, base, strata, stem)
            EXT[(tag, stem, rest)] = dict(mm=mm, B=B, arms=arms, J=sm["J"], J_mu=sm["J_mu"], cost=sm["cost_min"], tci=sm["J_mu_tci"],
                                         prestop=sm["prestop_rate"], cmp={k: {kk: vv for kk, vv in v.items() if kk != "double"} for k, v in sm.get("cmp", {}).items()},
                                         base={n: dict(J=float(v["J"]), J_mu=float(v["J_mu"]), cost=float(v.get("cost_min", np.nan))) for n, v in (base or {}).items()})
            row = "| %s %s | %.2f | %.2f [%.2f, %.2f] | %.3f | %.1f%% | " % (stem.replace("mu_mult", "μ/μ*=").replace("_arms", " ").replace("_", " "), rest,
                                                                          sm["J"], sm["J_mu"], sm["J_mu_tci"]["lo"], sm["J_mu_tci"]["hi"], sm["cost_min"], 100 * sm["prestop_rate"])
            if base:
                e, dp = sm["cmp"]["E15"], sm["cmp"]["dp_plugin"]
                row += "%.2f | %+.2f [%+.2f, %+.2f] | %.2f | %+.2f [%+.2f, %+.2f] | %.2f | %.2f |" % (
                    base["E15"]["J_mu"], e["mean"], e["lo"], e["hi"], base["dp_plugin"]["J_mu"], dp["mean"], dp["lo"], dp["hi"],
                    base["prestop_x+E15"]["J_mu"], base["identity"]["J_mu"])
            else:
                row += "— | — | — | — | — | — |"
            L.append(row)
        L.append("")
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--select", action="store_true"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.select:
        select()
    if a.report:
        report()
