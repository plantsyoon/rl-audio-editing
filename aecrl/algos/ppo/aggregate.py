# -*- coding: utf-8 -*-
"""Aggregate PPO jobs -> HP selection (inner_val only), OOF results, CIs, plots, RESULT.md.
python aggregate.py select        # writes runs/selection.json (needed by the 'explore' wave)
python aggregate.py report        # everything (baselines cached in runs/baseline_cache_<setting>.npz)
"""
import glob
import itertools
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
AEC = os.path.expanduser("~/aecrl")
sys.path.insert(0, AEC)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

from rl.data import DEP, DEP2, Table, macro_metrics, per_clip_J  # noqa: E402
from rl.stats import paired_bootstrap, seed_t_ci, holm  # noqa: E402
from train_job import SETTINGS  # noqa: E402

EPS = (0.1, 0.2, 0.3); C2 = (0.0, 0.01, 0.05); SEEDS = range(5); FOLDS = range(5)
RUNS = os.path.join(HERE, "runs")
tab = Table()


def load(path):
    f = os.path.join(path, "result.json")
    return json.load(open(f)) if os.path.exists(os.path.join(path, "done.flag")) else None


def jdir(wave, st, f, e, c, s, extra=""):
    return os.path.join(RUNS, wave, st, "f%d" % f, "e%g_c%g%s" % (e, c, extra), "s%d" % s)


def select():
    sel, table = {}, {}
    for st in ("P2", "P1"):
        sel[st], table[st] = {}, {}
        for f in FOLDS:
            sc = {}
            for e, c in itertools.product(EPS, C2):
                rs = [load(jdir("grid", st, f, e, c, s)) for s in SEEDS]
                rs = [r for r in rs if r]
                if len(rs) < len(SEEDS):
                    raise SystemExit("incomplete grid: %s f%d e%g c%g (%d seeds)" % (st, f, e, c, len(rs)))
                sc[(e, c)] = float(np.mean([r["best_val_J_mu"] for r in rs]))
            best = max(sc, key=sc.get)
            sel[st][str(f)] = list(best)
            table[st][str(f)] = {"%g,%g" % k: v for k, v in sc.items()}
    json.dump(dict(rule="per outer fold: argmax over (eps,c2) of mean over 5 seeds of best inner_val J_mu (greedy, official maj)",
                   P2=sel["P2"], P1=sel["P1"], scores=table), open(os.path.join(RUNS, "selection.json"), "w"), indent=1)
    return sel


# ---------------- OOF assembly ----------------
def oof_from_jobs(jobs_by_fold, key_choice="choice", key_cost="cost"):
    """jobs_by_fold: list over folds of result dicts (same seed). -> rows, choice, cost (concatenated)."""
    rows = np.concatenate([r["rows"] for r in jobs_by_fold]); ch = np.concatenate([r[key_choice] for r in jobs_by_fold])
    cost = np.concatenate([r[key_cost] for r in jobs_by_fold])
    return rows, ch, cost


def metrics(rows, ch, cost, mu):
    m = macro_metrics(tab, rows, ch)
    m["J_mu"] = m["J"] - 100 * mu * cost.mean(); m["cost_min"] = float(cost.mean())
    m["identity_rate"] = float((ch == 0).mean())
    return m


def clipval(rows, ch, cost, mu):
    return per_clip_J(tab, rows, ch) - 100 * mu * cost


def double_boot(D, strata, n_boot=10000, seed=1):
    """D: [n_seed, n_clip] per-clip differences. Resample seeds (with replacement) and clips (stratified)."""
    rng = np.random.RandomState(seed); S, N = D.shape
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    out = np.zeros(n_boot)
    for b in range(n_boot):
        ss = rng.randint(0, S, S)
        idx = np.concatenate([g[rng.randint(0, len(g), len(g))] for g in groups])
        out[b] = D[ss][:, idx].mean()
    lo, hi = np.quantile(out, [0.025, 0.975])
    return dict(mean=float(D.mean()), lo=float(lo), hi=float(hi))


def boot_dist(d, strata, n_boot=10000, seed=0):
    rng = np.random.RandomState(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    boots = np.zeros(n_boot)
    for g in groups:
        boots += d[g][rng.randint(0, len(g), size=(n_boot, len(g)))].sum(1)
    return boots / len(d)


def baselines(st):
    """E15 / identity / random(20 seeds) / prestop / DP plug-in on the same OOF rows; cached."""
    cache = os.path.join(RUNS, "baseline_cache_%s.npz" % st)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); return z["out"].item()
    from rl.evaluate import evaluate_oof
    from scripts.run_baselines import makers
    B, mm, arms = SETTINGS[st]; mu = mm * tab.mu_star
    M, mk_random = makers(tab)
    out = {}
    for name, key in (("E15 (기존 LLM agent)", "E15"), ("identity", "identity"), ("prestop_x+E15", "prestop"),
                      ("rule_cascade(사후 게이트)", "rule_cascade"), ("dp_plugin(Track B, FQI)", "dp_plugin")):
        r, rec = evaluate_oof(M[name], tab, arms, B, mu)
        out[key] = dict(rows=np.array(rec["row"]), choice=np.array(rec["choice"]), cost=np.array(rec["cost"]),
                        J=r["J"], J_mu=r["J_mu"], IF=r["IF"], CR=r["CR"], EMR=r["EMR"], cost_min=r["cost_min"],
                        identity_rate=r["identity_rate"], prestop_rate=r["prestop_rate"])
        print(st, key, "J %.2f J_mu %.2f" % (r["J"], r["J_mu"]), flush=True)
    rv = []
    for s in range(20):
        r, rec = evaluate_oof(mk_random(s), tab, arms, B, mu)
        rv.append(clipval(np.array(rec["row"]), np.array(rec["choice"]), np.array(rec["cost"]), mu))
        if s == 0:
            rr = np.array(rec["row"])
    out["random"] = dict(rows=rr, clip=np.mean(rv, 0), J_mu=float(np.mean(rv, 0).mean()))
    np.savez(cache, out=np.array(out, dtype=object))
    return out


def ppo_oof(wave, st, sel_fold, extra="", key="choice", seeds=SEEDS):
    """Per seed: concatenate folds with fold-specific selected HP. Returns list of (rows, choice, cost, results)."""
    per_seed = []
    for s in seeds:
        rs = [load(jdir(wave, st, f, *sel_fold[str(f)], s, extra)) for f in FOLDS]
        if any(r is None for r in rs):
            continue
        kc = {"choice": "cost", "choice_stoch": "cost_stoch", "choice_init_g": "cost_init_g", "choice_init_s": "cost_init_s"}[key]
        per_seed.append(oof_from_jobs(rs, key, kc) + (rs,))
    return per_seed


def fmt_ci(d):
    return "%+.2f [%+.2f, %+.2f]" % (d["mean"], d["lo"], d["hi"])


# ---------------- plots ----------------
def curves_for(paths):
    C = [json.load(open(os.path.join(p, "curve.json"))) for p in paths if os.path.exists(os.path.join(p, "curve.json"))]
    return C


def arr(C, f):
    n = min(len(c) for c in C)
    return np.array([[f(c[u]) for u in range(n)] for c in C], float)


def plots(sel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = os.path.join(HERE, "figures"); os.makedirs(fig_dir, exist_ok=True)
    out = []
    for st in ("P2", "P1"):
        paths = [jdir("grid", st, f, *sel[st][str(f)], s) for f in FOLDS for s in SEEDS]
        sh = [jdir("control", st, f, 0.2, 0.01, s, "_shuffle") for f in FOLDS for s in SEEDS]
        C, CS = curves_for(paths), curves_for(sh)
        steps = arr(C, lambda r: r["steps"])[0] / 1000
        fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
        def band(a, x, y, lab, col):
            m, sd = y.mean(0), y.std(0) / np.sqrt(len(y)) * 1.96
            a.plot(x, m, color=col, label=lab); a.fill_between(x, m - sd, m + sd, color=col, alpha=0.2)
        band(ax[0, 0], steps, arr(C, lambda r: r["val"]["J_mu"]), "inner_val (greedy)", "C0")
        band(ax[0, 0], steps, arr(C, lambda r: r["train"]["J_mu"]), "inner_train (greedy)", "C1")
        if CS:
            band(ax[0, 0], steps, arr(CS, lambda r: r["val"]["J_mu"]), "reward-shuffle inner_val", "C3")
        ax[0, 0].set_title("%s: official J_mu (x100) vs env steps" % st); ax[0, 0].set_xlabel("env steps (k)"); ax[0, 0].legend(fontsize=8)
        st1 = steps[1:]
        band(ax[0, 1], st1, 100 * arr(C, lambda r: r.get("roll_ret") or np.nan)[:, 1:], "rollout episode return (soft reward)", "C0")
        if CS:
            band(ax[0, 1], st1, 100 * arr(CS, lambda r: r.get("roll_ret") or np.nan)[:, 1:], "reward-shuffle", "C3")
        ax[0, 1].set_title("training episode return (x100, stochastic)"); ax[0, 1].legend(fontsize=8); ax[0, 1].set_xlabel("env steps (k)")
        band(ax[0, 2], st1, arr(C, lambda r: r.get("pi_loss", np.nan))[:, 1:], "policy loss -L^CLIP", "C0")
        a2 = ax[0, 2].twinx(); m = arr(C, lambda r: r.get("v_loss", np.nan))[:, 1:]
        a2.plot(st1, m.mean(0), color="C2", label="value loss (V-V^targ)^2"); a2.set_yscale("log")
        ax[0, 2].set_title("losses"); ax[0, 2].legend(loc="upper left", fontsize=8); a2.legend(loc="upper right", fontsize=8)
        band(ax[1, 0], st1, arr(C, lambda r: r.get("norm_entropy", np.nan))[:, 1:], "normalised entropy H/ln|A(s)|", "C0")
        band(ax[1, 0], st1, arr(C, lambda r: r.get("roll_identity", np.nan))[:, 1:], "identity submit rate", "C1")
        band(ax[1, 0], st1, arr(C, lambda r: r.get("roll_prestop", np.nan))[:, 1:], "pre-stop rate", "C2")
        ax[1, 0].set_title("policy statistics (rollout)"); ax[1, 0].legend(fontsize=8)
        band(ax[1, 1], st1, arr(C, lambda r: r.get("approx_kl", np.nan))[:, 1:], "approx KL", "C0")
        a3 = ax[1, 1].twinx(); m = arr(C, lambda r: r.get("clip_frac", np.nan))[:, 1:]
        a3.plot(st1, m.mean(0), color="C3", label="clip fraction"); ax[1, 1].legend(loc="upper left", fontsize=8); a3.legend(loc="upper right", fontsize=8)
        ax[1, 1].set_title("trust region diagnostics")
        band(ax[1, 2], st1, arr(C, lambda r: r.get("explained_var", np.nan))[:, 1:], "critic explained variance", "C0")
        ax[1, 2].set_title("critic"); ax[1, 2].legend(fontsize=8)
        for a in ax.flat:
            a.grid(alpha=0.3)
        fig.suptitle("PPO-clip (masked, GAE) %s, selected HP per fold, mean ± 95%% (n=%d runs = 5 folds x 5 seeds)" % (st, len(C)))
        fig.tight_layout(); p = os.path.join(fig_dir, "curves_%s.png" % st); fig.savefig(p, dpi=110); plt.close(fig); out.append(p)
    # HP heatmaps (inner_val)
    S = json.load(open(os.path.join(RUNS, "selection.json")))["scores"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, st in zip(ax, ("P2", "P1")):
        H = np.array([[np.mean([S[st][str(f)]["%g,%g" % (e, c)] for f in FOLDS]) for c in C2] for e in EPS])
        im = a.imshow(H, cmap="viridis"); a.set_xticks(range(3)); a.set_xticklabels(C2); a.set_yticks(range(3)); a.set_yticklabels(EPS)
        a.set_xlabel("c2 (entropy)"); a.set_ylabel("eps (clip)"); a.set_title("%s: best inner_val J_mu (mean 5 folds x 5 seeds)" % st)
        for i, j in itertools.product(range(3), range(3)):
            a.text(j, i, "%.2f" % H[i, j], ha="center", va="center", color="w")
        fig.colorbar(im, ax=a)
    fig.tight_layout(); p = os.path.join(fig_dir, "hp_heatmap_val.png"); fig.savefig(p, dpi=110); plt.close(fig); out.append(p)
    # 200k budget diagnostic
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, st in zip(ax, ("P2", "P1")):
        C = curves_for([jdir("diag", st, f, 0.2, 0.01, s, "_200k") for f in FOLDS for s in range(2)])
        if not C:
            continue
        x = arr(C, lambda r: r["steps"])[0] / 1000
        for key, col in (("val", "C0"), ("train", "C1")):
            y = arr(C, lambda r: r[key]["J_mu"]); a.plot(x, y.mean(0), color=col, label="inner_%s" % key)
            a.fill_between(x, y.mean(0) - 1.96 * y.std(0) / np.sqrt(len(y)), y.mean(0) + 1.96 * y.std(0) / np.sqrt(len(y)), color=col, alpha=0.2)
        a.axvline(51.2, color="k", ls="--", lw=0.8, label="50k budget"); a.set_title("%s: 200k-step run (eps .2, c2 .01, n=%d)" % (st, len(C)))
        a.set_xlabel("env steps (k)"); a.set_ylabel("J_mu"); a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.tight_layout(); p = os.path.join(fig_dir, "budget_200k.png"); fig.savefig(p, dpi=110); plt.close(fig); out.append(p)
    return out


def report():
    sel = select()
    t0 = time.time()
    figs = plots(sel)
    L, summary = [], {}
    res_tables = {}
    for st in ("P2", "P1"):
        B, mm, arms = SETTINGS[st]; mu = mm * tab.mu_star
        bl = baselines(st)
        rows0 = bl["E15"]["rows"]; strata = tab.meta_complexity[rows0]
        ps = ppo_oof("grid", st, sel[st])
        assert all(np.array_equal(p[0], rows0) for p in ps)
        PV = np.stack([clipval(r, c, k, mu) for r, c, k, _ in ps])      # [seed, clip]
        mets = [metrics(r, c, k, mu) for r, c, k, _ in ps]
        init_g = [clipval(*p[:3], mu) for p in ppo_oof("grid", st, sel[st], key="choice_init_g")]
        init_s = [clipval(*p[:3], mu) for p in ppo_oof("grid", st, sel[st], key="choice_init_s")]
        stoch = ppo_oof("grid", st, sel[st], key="choice_stoch")
        stoch_m = [metrics(r, c, k, mu) for r, c, k, _ in stoch]
        base = {k: clipval(bl[k]["rows"], bl[k]["choice"], bl[k]["cost"], mu) for k in ("E15", "identity", "prestop", "rule_cascade", "dp_plugin")}
        base["random"] = bl["random"]["clip"]
        base["init_greedy"] = np.mean(init_g, 0); base["init_stoch"] = np.mean(init_s, 0)
        pm = PV.mean(0)
        comp = {}
        for k, v in base.items():
            comp[k] = dict(paired=paired_bootstrap(pm, v, strata, 10000, seed=0),
                           double=double_boot(PV - v[None], strata, 10000, seed=1))
        # per-seed t-CI
        Jmu_seeds = [m["J_mu"] for m in mets]
        tci = seed_t_ci(Jmu_seeds)
        # shuffle control
        shs = ppo_oof("control", st, {str(f): (0.2, 0.01) for f in FOLDS}, extra="_shuffle")
        sh_J = [metrics(r, c, k, mu)["J_mu"] for r, c, k, _ in shs]
        dft = ppo_oof("grid", st, {str(f): (0.2, 0.01) for f in FOLDS})
        dft_J = [metrics(r, c, k, mu)["J_mu"] for r, c, k, _ in dft]
        sh_pv = np.mean([clipval(r, c, k, mu) for r, c, k, _ in shs], 0)
        dft_pv = np.mean([clipval(r, c, k, mu) for r, c, k, _ in dft], 0)
        comp["shuffle_vs_default"] = dict(paired=paired_bootstrap(dft_pv, sh_pv, strata, 10000, seed=0))
        # HP table: val (selection) and OOF (not used for selection)
        hp = []
        for e, c in itertools.product(EPS, C2):
            rs = [[load(jdir("grid", st, f, e, c, s)) for f in FOLDS] for s in SEEDS]
            bv = [r["best_val_J_mu"] for x in rs for r in x]
            lastv = [json.load(open(os.path.join(jdir("grid", st, f, e, c, s), "curve.json")))[-1]["val"]["J_mu"] for f in FOLDS for s in SEEDS]
            oo = [metrics(*oof_from_jobs(x), mu)["J_mu"] for x in rs]
            bu = [r["best_update"] for x in rs for r in x]
            ne = [json.load(open(os.path.join(jdir("grid", st, f, e, c, s), "curve.json")))[-1].get("norm_entropy") for f in FOLDS for s in SEEDS]
            nsel = sum(1 for f in FOLDS if tuple(sel[st][str(f)]) == (e, c))
            hp.append(dict(eps=e, c2=c, val_best=np.mean(bv), val_best_sd=np.std(bv), val_last=np.mean(lastv), val_last_sd=np.std(lastv),
                           oof=np.mean(oo), oof_sd=np.std(oo, ddof=1), best_upd=np.mean(bu), ent_last=np.mean(ne), n_sel=nsel))
        # optimism: inner_val selected score vs OOF
        sel_val = np.mean([np.mean([load(jdir("grid", st, f, *sel[st][str(f)], s))["best_val_J_mu"] for s in SEEDS]) for f in FOLDS])
        restore = [r["restore_ok"] and r["final_restore_ok"] for _, _, _, rs in ps for r in rs]
        agree = {k: float(np.mean([np.mean(c == bl[k]["choice"]) for _, c, _, _ in ps])) for k in ("E15", "rule_cascade", "prestop", "dp_plugin")}
        cols = [0] + tab.arm_cols(arms)
        armd = {tab.arms[c]: float(np.mean([np.mean(ch == c) for _, ch, _, _ in ps])) for c in cols}
        prestop = float(np.mean([sum(r["test_best"]["prestop_rate"] * len(r["rows"]) for r in rs) / sum(len(r["rows"]) for r in rs) for _, _, _, rs in ps]))
        res_tables[st] = dict(mets=mets, stoch_m=stoch_m, tci=tci, comp=comp, bl=bl, hp=hp, sh_J=sh_J, dft_J=dft_J,
                              sel_val=sel_val, restore=restore, agree=agree, armd=armd, prestop=prestop, PV=PV, base=base, strata=strata, mu=mu,
                              init_g=[float(x.mean()) for x in init_g], init_s=[float(x.mean()) for x in init_s])
    # ---- P1 / P2 ----
    P1 = res_tables["P1"]; P2 = res_tables["P2"]
    d1 = P1["PV"].mean(0) - P1["base"]["dp_plugin"]
    b1 = boot_dist(d1, P1["strata"], 10000, seed=0)
    p1_tost = float(max((b1 <= -1.0).mean(), (b1 >= 1.0).mean()))
    ci90 = np.quantile(b1, [0.05, 0.95]); ci95 = np.quantile(b1, [0.025, 0.975])
    d2 = P2["PV"].mean(0) - P2["base"]["E15"]
    b2 = boot_dist(d2, P2["strata"], 10000, seed=0)
    p2 = float(min(1.0, 2 * min((b2 <= 0).mean(), (b2 >= 0).mean())))
    adj = holm([p1_tost, p2])
    summary["P1"] = dict(diff=float(d1.mean()), ci90=ci90.tolist(), ci95=ci95.tolist(), p_tost=p1_tost, p_holm=float(adj[0]),
                         equivalent=bool(ci90[0] > -1 and ci90[1] < 1), double=P1["comp"]["dp_plugin"]["double"])
    summary["P2"] = dict(diff=float(d2.mean()), ci95=np.quantile(b2, [0.025, 0.975]).tolist(), p=p2, p_holm=float(adj[1]),
                         double=P2["comp"]["E15"]["double"])
    # ---- explore wave (optional) ----
    explore = {}
    selp1 = sel["P1"]
    for st in ("M1", "B1m05", "K2m0"):
        ps = ppo_oof("explore", st, selp1)
        if len(ps) < 5:
            continue
        B, mm, arms = SETTINGS[st]; mu = mm * tab.mu_star
        bl = baselines(st)
        strata = tab.meta_complexity[bl["E15"]["rows"]]
        PV = np.stack([clipval(r, c, k, mu) for r, c, k, _ in ps]); mets = [metrics(r, c, k, mu) for r, c, k, _ in ps]
        e = dict(mets=mets, tci=seed_t_ci([m["J_mu"] for m in mets]), bl=bl, mu=mu)
        for k in ("E15", "dp_plugin", "prestop"):
            e["vs_" + k] = paired_bootstrap(PV.mean(0), clipval(bl[k]["rows"], bl[k]["choice"], bl[k]["cost"], mu), strata, 10000, seed=0)
        e["vs_random"] = paired_bootstrap(PV.mean(0), bl["random"]["clip"], strata, 10000, seed=0)
        explore[st] = e
    # ---- diag: net size ----
    diag = {}
    for h in ("lin", "128x128"):
        ps = ppo_oof("diag", "P1", {str(f): (0.2, 0.01) for f in FOLDS}, extra="_h" + h, seeds=range(3))
        if ps:
            diag[h] = [metrics(r, c, k, SETTINGS["P1"][1] * tab.mu_star)["J_mu"] for r, c, k, _ in ps]
    diag["64x64"] = res_tables["P1"]["dft_J"][:3]
    d200 = {}
    for st in ("P2", "P1"):
        ps = ppo_oof("diag", st, {str(f): (0.2, 0.01) for f in FOLDS}, extra="_200k", seeds=range(2))
        if ps:
            mu = SETTINGS[st][1] * tab.mu_star
            cj = lambda f, s: json.load(open(os.path.join(jdir("diag", st, f, 0.2, 0.01, s, "_200k"), "curve.json")))[-1]
            d200[st] = dict(best_oof=[metrics(r, c, k, mu)["J_mu"] for r, c, k, _ in ps],
                            final_fold_mean=[float(np.mean([r["test_final"]["J_mu"] for r in rs])) for _, _, _, rs in ps],
                            best_upd=float(np.mean([r["best_update"] for _, _, _, rs in ps for r in rs])),
                            last_train=float(np.mean([cj(f, s)["train"]["J_mu"] for f in FOLDS for s in range(2)])),
                            last_val=float(np.mean([cj(f, s)["val"]["J_mu"] for f in FOLDS for s in range(2)])))
    json.dump(dict(selection=sel, summary=summary, diag_net=diag, diag_200k=d200,
                   per_setting={st: dict(J_mu_seeds=[m["J_mu"] for m in T["mets"]], J_seeds=[m["J"] for m in T["mets"]],
                                         tci=T["tci"], comp={k: v for k, v in T["comp"].items()}, hp=T["hp"], shuffle=T["sh_J"],
                                         default=T["dft_J"], sel_val=T["sel_val"], restore_ok=all(T["restore"]), agree=T["agree"], arm_dist=T["armd"], prestop=T["prestop"],
                                         init_g=T["init_g"], init_s=T["init_s"])
                                for st, T in res_tables.items()},
                   explore={st: dict(J_mu_seeds=[m["J_mu"] for m in e["mets"]], tci=e["tci"],
                                     **{k: v for k, v in e.items() if k.startswith("vs_")}) for st, e in explore.items()}),
              open(os.path.join(HERE, "results_summary.json"), "w"), indent=1, default=float, ensure_ascii=False)
    write_md(sel, res_tables, summary, explore, diag, d200, figs)
    print("report done (%.0fs)" % (time.time() - t0))


def write_md(sel, T, S, explore, diag, d200, figs):
    from report_md import render
    open(os.path.join(HERE, "RESULT.md"), "w").write(render(sel, T, S, explore, diag, d200, figs, tab, SETTINGS))


if __name__ == "__main__":
    if sys.argv[1] == "select":
        print(json.dumps(select(), indent=1))
    else:
        report()
