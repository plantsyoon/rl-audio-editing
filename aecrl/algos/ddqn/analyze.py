# -*- coding: utf-8 -*-
"""DDQN result analysis (RL-dev outer 5-fold OOF only; RL-test is never read).

python analyze.py select main_B3_mu0.50 main_B3_mu0.00 main_B3_mu1.00   # per-fold HP selection on inner_val
python analyze.py report                                               # tables, CIs, figures, results.json
"""
import functools
import glob
import json
import os
import sys

ALG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/aecrl")
sys.path.insert(0, ROOT); sys.path.insert(0, ALG)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from rl import cpu_guard  # noqa: E402,F401
import numpy as np  # noqa: E402

from rl.data import DEP, Table, macro_metrics, per_clip_J, reward_matrix  # noqa: E402
from rl.stats import holm, paired_bootstrap, seed_t_ci  # noqa: E402

RUNS = os.path.join(ALG, "runs")
FIG = os.path.join(ALG, "figures"); os.makedirs(FIG, exist_ok=True)
SEEDS = range(5)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # validated categorical order
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


@functools.lru_cache(None)
def TAB():
    return Table()


def load(tag):
    out = []
    for p in glob.glob(os.path.join(RUNS, tag, "*", "f*_s*", "summary.json")):
        s = json.load(open(p)); cfg = os.path.basename(os.path.dirname(os.path.dirname(p)))
        s["cfg"], s["dir"] = cfg, os.path.dirname(p)
        s["fold"], s["seed"] = s["args"]["fold"], s["args"]["seed"]
        out.append(s)
    return out


def cfg_hp(cfg):
    lr = float(cfg.split("_")[0][2:]); sy = int(cfg.split("_")[1][4:])
    return lr, sy


def select(tag):
    S = load(tag)
    cfgs = sorted({s["cfg"] for s in S})
    per_fold, table = {}, {}
    for f in range(5):
        sc = {c: np.mean([s["best_val_Jmu"] for s in S if s["cfg"] == c and s["fold"] == f]) for c in cfgs}
        best = max(sc, key=sc.get)
        per_fold[str(f)] = list(cfg_hp(best)); table[str(f)] = sc
    json.dump(dict(per_fold=per_fold, inner_val_score=table, rule="per outer fold: argmax_cfg mean_seed max_step inner_val J_mu"),
              open(os.path.join(RUNS, tag, "selection.json"), "w"), indent=1)
    print(tag, per_fold)


def cfg_name(lr, sy, suffix=""):
    return "lr%g_sync%d%s" % (lr, sy, suffix)


def oof(S, which="best", cfg_of_fold=None):
    """concatenate fold records (fold order 0..4) for one seed -> rows, choice, cost."""
    rows, ch, cost, narm, tool, pre = [], [], [], [], [], []
    for f in range(5):
        cand = [s for s in S if s["fold"] == f and (cfg_of_fold is None or s["cfg"] == cfg_of_fold[f])]
        assert len(cand) == 1, (f, len(cand))
        r = cand[0]["rec"][which]
        rows += r["row"]; ch += r["choice"]; cost += r["cost"]; narm += r["n_arms"]; tool += r["tool"]; pre += r["prestop"]
    return dict(rows=np.array(rows, int), choice=np.array(ch, int), cost=np.array(cost), n_arms=np.mean(narm),
                tool=np.mean(tool), prestop=np.mean(pre))


def metr(o, mu):
    m = macro_metrics(TAB(), o["rows"], o["choice"])
    m["J_mu"] = m["J"] - 100 * mu * o["cost"].mean(); m["cost"] = float(o["cost"].mean())
    m["identity_rate"] = float((o["choice"] == 0).mean()); m["n_arms"] = float(o["n_arms"])
    m["tool_calls"] = float(o["tool"]); m["prestop"] = float(o["prestop"])
    m["pc"] = per_clip_J(TAB(), o["rows"], o["choice"]) - 100 * mu * o["cost"]          # per-clip J_mu contributions
    return m


def seed_policies(S, which="best", cfg_of_fold=None):
    out = []
    for sd in SEEDS:
        Ss = [s for s in S if s["seed"] == sd]
        if len({s["fold"] for s in Ss}) < 5:
            continue
        out.append(oof(Ss, which, cfg_of_fold))
    return out


# ---------------- reference policies on the same OOF rows ----------------
def ref_policies(rows, mu, B=3, arms=DEP):
    tab = TAB(); cols = tab.arm_cols(arms); C = tab.cost["tool"]
    Rm, _ = reward_matrix(tab, rows, "maj")
    e15 = 100 * Rm[rows, cols[0]] - 100 * mu * C[rows, cols[0]]
    ide = 100 * Rm[rows, 0]

    def rand_val(i, mu_):
        K = len(cols)

        @functools.lru_cache(None)
        def V(S, b):
            vals = [Rm[i, 0]] + [Rm[i, cols[k]] for k in range(K) if S >> k & 1]
            if b > 0:
                vals += [-mu_ * C[i, cols[k]] + V(S | 1 << k, b - 1) for k in range(K) if not S >> k & 1]
            return float(np.mean(vals))
        return V(0, B)
    rnd = np.array([100 * rand_val(i, mu) for i in rows])     # exact expectation of uniform masked random
    out = {"E15": e15, "identity": ide, "random(기댓값)": rnd}
    dp = dp_plugin(mu, B, arms)
    if dp is not None:
        pos = {r: n for n, r in enumerate(dp["rows"])}
        out["DP plug-in"] = np.array([dp["pc"][pos[r]] for r in rows])
    return out


def dp_plugin(mu, B=3, arms=DEP):
    """DP plug-in OOF per-clip J_mu (cached; same evaluate_oof pipeline as scripts/run_baselines)."""
    tab = TAB(); mm = mu / tab.mu_star
    path = os.path.join(ALG, "cache", "dp_B%d_mu%.2f.npz" % (B, mm))
    if os.path.exists(path):
        z = np.load(path); return dict(rows=z["rows"], pc=z["pc"])
    if os.environ.get("DDQN_NO_DP"):
        return None
    from rl.dp_plugin import DPPlugIn
    from rl.evaluate import evaluate_oof
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mk = lambda c: DPPlugIn(tab, c["feat"], c["R"], tab.cost[c["cost"]], c["mu"], c["B"], c["fit_idx"],
                            c["sel_train_idx"], c["sel_val_idx"])
    r, _ = evaluate_oof(mk, tab, arms, B, mu)
    pc = r["per_clip_J"] - 100 * mu * r["per_clip_cost"]
    np.savez(path, rows=r["rows"], pc=pc, J=r["J"], J_mu=r["J_mu"])
    return dict(rows=r["rows"], pc=pc)


def double_bootstrap(seed_pcs, base, strata, n=10000, rs=0):
    """resample seeds and clips simultaneously: CI of mean_seed mean_clip (pc_s - base)."""
    rng = np.random.RandomState(rs)
    D = np.stack([p - base for p in seed_pcs])          # [S, N]
    S, N = D.shape
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    out = np.zeros(n)
    for b in range(n):
        sd = rng.randint(0, S, S)
        tot = 0.0
        for g in groups:
            idx = g[rng.randint(0, len(g), len(g))]
            tot += D[sd][:, idx].mean(0).sum()
        out[b] = tot / N
    lo, hi = np.quantile(out, [0.025, 0.975])
    return dict(mean=float(D.mean()), lo=float(lo), hi=float(hi))


def summarize_selected(tag, mu, cfg_of_fold=None):
    S = load(tag)
    pols = seed_policies(S, "best", cfg_of_fold)
    init = seed_policies(S, "init", cfg_of_fold)
    final = seed_policies(S, "final", cfg_of_fold)
    M = [metr(o, mu) for o in pols]; Mi = [metr(o, mu) for o in init]; Mf = [metr(o, mu) for o in final]
    rows = pols[0]["rows"]
    assert all(np.array_equal(o["rows"], rows) for o in pols + init + final)
    strata = TAB().meta_complexity[rows]
    refs = ref_policies(rows, mu)
    mean_pc = np.mean([m["pc"] for m in M], 0)
    res = dict(tag=tag, mu=mu, n_seeds=len(M), n=len(rows),
               per_seed=[{k: m[k] for k in ("J", "J_mu", "IF", "CR", "EMR", "cost", "identity_rate", "n_arms",
                                             "tool_calls", "prestop", "IF_micro", "CR_micro")} for m in M],
               seed_ci_Jmu=seed_t_ci([m["J_mu"] for m in M]), seed_ci_J=seed_t_ci([m["J"] for m in M]),
               init_seed_ci_Jmu=seed_t_ci([m["J_mu"] for m in Mi]), final_seed_ci_Jmu=seed_t_ci([m["J_mu"] for m in Mf]),
               refs={k: float(v.mean()) for k, v in refs.items()}, boot={}, dboot={})
    res["boot"]["vs_init"] = paired_bootstrap(mean_pc, np.mean([m["pc"] for m in Mi], 0), strata)
    res["boot"]["best_vs_final"] = paired_bootstrap(mean_pc, np.mean([m["pc"] for m in Mf], 0), strata)
    for k, v in refs.items():
        res["boot"]["vs_" + k] = paired_bootstrap(mean_pc, v, strata)
        res["dboot"]["vs_" + k] = double_bootstrap([m["pc"] for m in M], v, strata, n=2000)
    res["dboot"]["vs_init"] = double_bootstrap([m["pc"] for m in M], np.mean([m["pc"] for m in Mi], 0), strata, n=2000)
    res["mean_metrics"] = {k: float(np.mean([m[k] for m in M])) for k in res["per_seed"][0]}
    # selection optimism: inner-val best score of the selected runs vs their OOF
    sel = [s for s in S if cfg_of_fold is None or s["cfg"] == cfg_of_fold[s["fold"]]]
    res["inner_val_sel_Jmu"] = float(np.mean([s["best_val_Jmu"] for s in sel]))
    res["restore_ok"] = all(s["restore_ok"] for s in sel)
    res["best_step_mean"] = float(np.mean([s["best_step"] for s in sel]))
    res["best_step_0_frac"] = float(np.mean([s["best_step"] == 0 for s in sel]))
    res["r_max"] = float(np.mean([s["r_max"] for s in sel]))
    res["q0"] = {w: float(np.mean([s[w + "_val"]["q0_mean"] for s in sel])) for w in ("init", "final")}
    res["val_ret_final"] = float(np.mean([s["final_val"]["val_ret"] for s in sel]))
    res["q0_frac_gt_rmax_final"] = float(np.mean([s["final_val"]["q0_frac_gt_rmax"] for s in sel]))
    arm = np.concatenate([o["choice"] for o in pols]); tab = TAB()
    res["submit_dist"] = {tab.arms[c]: float((arm == c).mean()) for c in [0] + tab.arm_cols(DEP)}
    return res, M


def hp_table(tag, mu):
    S = load(tag); rows = []
    for cfg in sorted({s["cfg"] for s in S}, key=lambda c: cfg_hp(c)):
        Sc = [s for s in S if s["cfg"] == cfg]
        pols = seed_policies(Sc, "best")
        M = [metr(o, mu) for o in pols]
        rows.append(dict(cfg=cfg, inner_val=float(np.mean([s["best_val_Jmu"] for s in Sc])),
                         inner_val_sd=float(np.std([s["best_val_Jmu"] for s in Sc])),
                         oof_Jmu=seed_t_ci([m["J_mu"] for m in M]), oof_J=float(np.mean([m["J"] for m in M])),
                         cost=float(np.mean([m["cost"] for m in M])), ident=float(np.mean([m["identity_rate"] for m in M])),
                         best_step=float(np.mean([s["best_step"] for s in Sc])), sec=float(np.mean([s["sec"] for s in Sc]))))
    return rows


# ---------------- figures ----------------
def _ax_style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def curve_stats(S, key, src="curve"):
    xs, ys = None, []
    for s in S:
        c = json.load(open(os.path.join(s["dir"], "curve.json")))[src]
        x = [e["step"] for e in c if e.get(key) is not None]; y = [e[key] for e in c if e.get(key) is not None]
        xs = x if xs is None or len(x) < len(xs) else xs; ys.append(y)
    L = len(xs); Y = np.array([y[-L:] if src == "logs" else y[:L] for y in ys])
    return np.array(xs), Y.mean(0), Y.std(0)


def fig_curves(tag, mu, sel_cfgs, extra=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 9, "axes.labelsize": 8})
    S = load(tag); cfgs = sorted({s["cfg"] for s in S}, key=cfg_hp)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [(axs[0, 0], "ep_return", "logs", "training episode return (eps-greedy, soft reward)"),
              (axs[0, 1], "loss", "logs", "Huber TD loss (log scale)"),
              (axs[1, 0], "val_Jmu", "curve", "inner-val J_mu (official macro, greedy)")]
    for ax, key, src, title in panels:
        for n, c in enumerate(cfgs):
            x, m, sd = curve_stats([s for s in S if s["cfg"] == c], key, src)
            ax.plot(x, m, color=COLORS[n], lw=2, label=c)
            ax.fill_between(x, m - sd, m + sd, color=COLORS[n], alpha=0.12, lw=0)
        ax.set_title(title, color=INK, loc="left"); ax.set_xlabel("env step"); _ax_style(ax)
        if key == "loss":
            ax.set_yscale("log")
    axs[0, 0].legend(fontsize=7, frameon=False, ncol=2)
    ax = axs[1, 1]
    Ssel = [s for s in S if s["cfg"] == sel_cfgs[s["fold"]]]
    for n, (key, lab) in enumerate((("tr_Jmu", "train subset (inner_train)"), ("val_Jmu", "inner-val"))):
        x, m, sd = curve_stats(Ssel, key)
        ax.plot(x, m, color=COLORS[n], lw=2, label="selected HP: " + lab)
        ax.fill_between(x, m - sd, m + sd, color=COLORS[n], alpha=0.12, lw=0)
    if extra:
        Ssh = load(extra)
        if Ssh:
            x, m, sd = curve_stats(Ssh, "val_Jmu")
            ax.plot(x, m, color=COLORS[2], lw=2, ls="--", label="reward-shuffle control: inner-val")
    ax.set_title("train vs inner-val gap, shuffle control", color=INK, loc="left"); ax.set_xlabel("env step")
    ax.legend(fontsize=7, frameon=False); _ax_style(ax)
    fig.suptitle("Masked Double DQN  |  %s  (mean ± sd over 5 folds × 5 seeds)" % tag, color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); p = os.path.join(FIG, "curves_%s.png" % tag); fig.savefig(p, dpi=130); plt.close(fig)
    return p


def fig_overest(pairs):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(pairs), figsize=(5.5 * len(pairs), 3.8), squeeze=False)
    for ax, (title, tagD, tagV, sel) in zip(axs[0], pairs):
        for n, (tg, lab) in enumerate(((tagD, "Double DQN"), (tagV, "vanilla DQN (ablation)"))):
            S = load(tg)
            if tg == tagD:
                S = [s for s in S if s["cfg"] == sel[s["fold"]]]
            if not S:
                continue
            x, m, _ = curve_stats(S, "q0_mean"); ax.plot(x, m, color=COLORS[n], lw=2, label=lab + ": mean max_a Q(s0,a)")
            x, m, _ = curve_stats(S, "val_ret"); ax.plot(x, m, color=COLORS[n], lw=1.5, ls=":", label=lab + ": realised greedy return")
            rmax = np.mean([s["r_max"] for s in S])
        ax.axhline(rmax, color=MUTED, lw=1, ls="--"); ax.text(x[-1], rmax, " R_max", color=MUTED, fontsize=7, va="bottom", ha="right")
        ax.set_title(title, color=INK, loc="left", fontsize=9); ax.set_xlabel("env step", fontsize=8); _ax_style(ax)
        ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); p = os.path.join(FIG, "overestimation.png"); fig.savefig(p, dpi=130); plt.close(fig)
    return p


def fig_pareto(points, refs):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    pts = sorted(points)
    ax.plot([p[1] for p in pts], [p[2] for p in pts], color=COLORS[0], lw=2, marker="o", ms=6, label="DDQN (μ/μ* labelled)")
    for mm, c, j in pts:
        ax.annotate("%.2g" % mm, (c, j), textcoords="offset points", xytext=(5, 4), fontsize=7, color=MUTED)
    for n, (k, (c, j)) in enumerate(refs.items()):
        ax.plot([c], [j], marker="s", ms=7, color=COLORS[n + 1], ls="none", label=k)
    ax.set_xlabel("mean cost (min/clip, tool-count model)"); ax.set_ylabel("OOF J (official macro)")
    ax.set_title("Quality-cost trade-off (RL-dev OOF, B=3)", color=INK, loc="left", fontsize=9)
    ax.legend(fontsize=7, frameon=False); _ax_style(ax)
    fig.tight_layout(); p = os.path.join(FIG, "pareto.png"); fig.savefig(p, dpi=130); plt.close(fig)
    return p


def report():
    tab = TAB(); out = {}
    sel = {}
    for mm in (0.5, 0.0, 1.0):
        tag = "main_B3_mu%.2f" % mm
        if not os.path.exists(os.path.join(RUNS, tag, "selection.json")):
            continue
        sj = json.load(open(os.path.join(RUNS, tag, "selection.json")))
        cof = {int(f): cfg_name(*v) for f, v in sj["per_fold"].items()}
        sel[mm] = cof
        mu = mm * tab.mu_star
        r, _ = summarize_selected(tag, mu, cof)
        r["hp_table"] = hp_table(tag, mu); r["selection"] = sj["per_fold"]
        out[tag] = r
        fig_curves(tag, mu, cof, extra="ctl_shuffle_mu%.2f" % mm)
        for kind, sfx in (("abl_vanilla", "_vanilla"), ("ctl_shuffle", "_shuf"), ("sens_h128", ""), ("sens_lin", "")):
            t2 = "%s_mu%.2f" % (kind, mm)
            if len({(s["fold"], s["seed"]) for s in load(t2)}) == 25:
                r2, _ = summarize_selected(t2, mu, {f: cof[f] + sfx for f in cof})
                out[t2] = r2
    pareto = []
    for mm in (0.1, 0.25, 0.75, 1.5):
        t2 = "pareto_B3_mu%.2f" % mm
        if len({(s["fold"], s["seed"]) for s in load(t2)}) == 15 and 0.5 in sel:
            r2, _ = summarize_selected(t2, mm * tab.mu_star, sel[0.5]); out[t2] = r2
    for t, r in out.items():
        if t.startswith(("main", "pareto")):
            pareto.append((r["mu"] / tab.mu_star, r["mean_metrics"]["cost"], r["mean_metrics"]["J"]))
    if pareto:
        rows = tab.idx(tab.split_ids("dev"))
        e15c = tab.cost["tool"][rows, tab.arm_cols(DEP)[0]].mean()
        fig_pareto(pareto, {"E15 (always)": (e15c, 62.64), "identity": (0.0, 60.09)})
    if 0.5 in sel and 0.0 in sel:
        fig_overest([("μ=0.5μ*: Q(s0) vs realised return", "main_B3_mu0.50", "abl_vanilla_mu0.50", sel[0.5]),
                     ("μ=0: Q(s0) vs realised return", "main_B3_mu0.00", "abl_vanilla_mu0.00", sel[0.0])])
    # Holm over the two pre-registered-style DDQN comparisons (exploratory for DDQN; P1/P2 belong to PPO)
    if "main_B3_mu0.50" in out and "main_B3_mu0.00" in out:
        p = [out["main_B3_mu0.50"]["boot"]["vs_DP plug-in"]["p_two"], out["main_B3_mu0.00"]["boot"]["vs_E15"]["p_two"]]
        out["holm_P1like_P2like"] = dict(raw=p, adj=holm(p).tolist())
    json.dump(out, open(os.path.join(ALG, "results.json"), "w"), indent=1, default=float, ensure_ascii=False)
    print(json.dumps({t: dict(J=r["mean_metrics"]["J"], J_mu=r["seed_ci_Jmu"], vsE15=r["boot"]["vs_E15"],
                              vsDP=r["boot"].get("vs_DP plug-in"), vsRand=r["boot"]["vs_random(기댓값)"], vsInit=r["boot"]["vs_init"])
                      for t, r in out.items() if isinstance(r, dict) and "mean_metrics" in r}, indent=1, default=float, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "select":
        for t in sys.argv[2:]:
            select(t)
    else:
        report()
