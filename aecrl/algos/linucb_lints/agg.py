# -*- coding: utf-8 -*-
"""Aggregate LinUCB/LinTS runs: nested HP selection on inner_val, OOF tables, CIs, regret, curves.
python agg.py [--stage select|final]
  select: writes cache/selected.json (per family, per fold chosen config) + jobs for shuffle/ckpt/K2 runs
  final : also reads shuffle/ckpt/K2 runs, writes summary.json, figs/*.png
"""
import argparse, glob, json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
ROOT = os.path.expanduser("~/aecrl"); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from rl.data import DEP, DEP2, Table, macro_metrics, per_clip_J  # noqa
from rl.stats import paired_bootstrap, seed_t_ci, holm  # noqa

ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="select"); A = ap.parse_args()
tab = Table()
SEEDS = range(5); FOLDS = range(5)
FAM = {("ucb", "bandit"): "LinUCB-bandit", ("ts", "bandit"): "LinTS-bandit",
       ("ucb", "full"): "LinUCB-full", ("ts", "full"): "LinTS-full"}
SPEC_LAM = (0.1, 1.0, 10.0); EXT_LAM = (0.1, 1.0, 10.0, 100.0, 1000.0)


def hpkey(c):
    return ("a%g" % c["alpha"]) if c["mode"] == "ucb" else ("v%g" % c["v"])


def load(pattern):
    out = {}
    for p in glob.glob(os.path.join(HERE, "runs", pattern)):
        d = json.load(open(p)); c = d["config"]
        out[d["name"]] = d
    return out


runs = {n: d for n, d in load("DEP_*.json").items() if not d["config"]["shuffle"] and d["config"]["T"] == 50000}
print("runs", len(runs))
idx = {}
for n, d in runs.items():
    c = d["config"]
    if float(c["lam"]) >= 100 and c["seed"] >= 3:      # off-spec lambdas were run with seeds 0-2 only
        continue
    idx[(c["mode"], c["feedback"], hpkey(c), float(c["lam"]), c["fold"], c["seed"])] = d


def select(mode, fb, lams):
    hps = ["a0.1", "a0.5", "a1", "a2"] if mode == "ucb" else ["v0.1", "v0.5", "v1"]
    if fb == "full":          # learned theta is invariant to alpha/v under full feedback (checked on seed 0)
        hps = ["a1"] if mode == "ucb" else ["v0.5"]
    sel, table = {}, {}
    for h in hps:
        for l in lams:
            v = [[idx[(mode, fb, h, l, f, s)]["best_val_J"] for s in SEEDS if (mode, fb, h, l, f, s) in idx] for f in FOLDS]
            bt = [idx[(mode, fb, h, l, f, s)]["best_t"] for f in FOLDS for s in SEEDS if (mode, fb, h, l, f, s) in idx]
            table[(h, l)] = dict(per_fold=[float(np.mean(x)) if x else np.nan for x in v],
                                 mean=float(np.mean([y for x in v for y in x])) if any(v) else np.nan,
                                 sd=float(np.std([y for x in v for y in x])) if any(v) else np.nan,
                                 n=sum(len(x) for x in v), best_t_median=float(np.median(bt)) if bt else np.nan,
                                 finalT_val=float(np.mean([idx[(mode, fb, h, l, f, s)]["final_val_J"] for f in FOLDS for s in SEEDS
                                                           if (mode, fb, h, l, f, s) in idx])) if bt else np.nan)
    for f in FOLDS:
        sc = {k: t["per_fold"][f] for k, t in table.items() if np.isfinite(t["per_fold"][f])}
        sel[f] = max(sc, key=sc.get)
    return sel, table


S = {}
for (mode, fb), fam in FAM.items():
    for gname, lams in (("spec", SPEC_LAM), ("ext", EXT_LAM)):
        sel, table = select(mode, fb, lams)
        S[fam + "|" + gname] = dict(mode=mode, fb=fb, sel={f: list(v) for f, v in sel.items()},
                                    table={"%s_l%g" % k: v for k, v in table.items()})

if A.stage == "select":
    json.dump(S, open(os.path.join(HERE, "cache", "selected.json"), "w"), indent=1)
    jobs = set()
    for key, s in S.items():
        if not key.endswith("|spec"):
            continue
        for f, (h, l) in s["sel"].items():
            hp = ("--alpha %s" % h[1:]) if s["mode"] == "ucb" else ("--v %s" % h[1:])
            base = "--fold %s --mode %s --feedback %s %s --lam %g" % (f, s["mode"], s["fb"], hp, l)
            for sd in SEEDS:
                jobs.add(base + " --seed %d --shuffle 1" % sd)
                jobs.add(base + " --seed %d --arms DEP2" % sd)
                if sd < 3:
                    nm = "DEP_%s_%s_%s_l%g_f%s_s%d" % (s["mode"], s["fb"], h, l, f, sd)
                    jobs.add(base + " --seed %d --save_ckpt 1 --tag ck_%s" % (sd, nm))
    open(os.path.join(HERE, "jobs_post.txt"), "w").write("\n".join(sorted(jobs, key=lambda x: " ts " not in x)) + "\n")
    for k, s in S.items():
        print(k, s["sel"])
    print("post jobs", len(jobs))
    sys.exit(0)

# ======================= final =======================
dev_rows = []; comp = {}
for f in FOLDS:
    c = np.load(os.path.join(HERE, "cache", "comp_DEP_f%d.npz" % f)); comp[f] = c; dev_rows += c["rows_ote"].tolist()
rows = np.array(dev_rows); strata = tab.meta_complexity[rows]
cols = tab.arm_cols(DEP); armcols = np.array([0] + cols)


def oof_choice(get):           # get(f) -> choices on outer_test(f)
    return np.concatenate([np.asarray(get(f)) for f in FOLDS])


def pcj(ch):
    return per_clip_J(tab, rows, ch)


def mm(ch):
    return macro_metrics(tab, rows, ch)


ref = {"E15 (기존 LLM agent)": oof_choice(lambda f: np.full(len(comp[f]["rows_ote"]), cols[0])),
       "identity (=학습 전 greedy, θ=0)": np.zeros(len(rows), int),
       "best_single(train)": oof_choice(lambda f: np.full(len(comp[f]["rows_ote"]), int(comp[f]["bs_out_col"]))),
       "plugin_ridge (Track A, batch ridge)": oof_choice(lambda f: comp[f]["pr_ote"]),
       "dp_plugin (FQI, B=3, μ=0)": oof_choice(lambda f: comp[f]["dp_ote"])}
refPC = {k: pcj(v) for k, v in ref.items()}
refM = {k: mm(v) for k, v in ref.items()}
allPC = np.stack([pcj(np.full(len(rows), c)) for c in armcols], 1)           # [n, K+1]
refPC["random (팔 4개 균등, 기댓값)"] = allPC.mean(1)
refM["random (팔 4개 균등, 기댓값)"] = dict(J=float(allPC.mean(1).mean()))
oracle = allPC.max(1); refM["oracle (사후 최선, naive)*"] = dict(J=float(oracle.mean()))
cost_all = float(tab.cost["tool"][rows][:, cols].sum(1).mean())


def fam_oof(key, runs_idx=idx, arms_prefix=None):
    """per-seed OOF choices of the nested-selected configs; seeds missing for some fold are dropped (>=3 needed)."""
    s = S[key]; per_seed = []
    for sd in SEEDS:
        ch = []
        for f in FOLDS:
            h, l = s["sel"][str(f)] if str(f) in s["sel"] else s["sel"][f]
            d = runs_idx.get((s["mode"], s["fb"], h, float(l), f, sd))
            if d is None:
                break
            ch.append(d["ote_choice_best"])
        if len(ch) == len(FOLDS):
            per_seed.append(np.concatenate(ch))
    return per_seed if len(per_seed) >= 3 else None


def double_boot(D, strata, n_boot=10000, seed=0):
    """D [n_seed, n_clip] per-clip differences; resample seeds and clips (stratified) jointly."""
    rng = np.random.RandomState(seed); ns, n = D.shape
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    out = np.zeros(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.randint(0, ns, ns), minlength=ns) / ns
        dm = w @ D
        out[b] = sum(dm[g[rng.randint(0, len(g), len(g))]].sum() for g in groups) / n
    lo, hi = np.quantile(out, [0.025, 0.975])
    return dict(mean=float(D.mean()), lo=float(lo), hi=float(hi))


summary = dict(refs={k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv) for kk, vv in v.items()}
                     for k, v in refM.items()}, cost_all_arms=cost_all, mu_star=tab.mu_star, fam={})
main_p = {}
for key in S:
    ps = fam_oof(key)
    if ps is None:
        print("incomplete", key); continue
    PC = np.stack([pcj(ch) for ch in ps])                 # [5, n]
    Js = [mm(ch)["J"] for ch in ps]
    mets = [mm(ch) for ch in ps]
    r = dict(sel=S[key]["sel"], J_seeds=Js, J_tci=seed_t_ci(Js),
             IF=float(np.mean([m["IF"] for m in mets])), CR=float(np.mean([m["CR"] for m in mets])),
             EMR=float(np.mean([m["EMR"] for m in mets])), IF_micro=float(np.mean([m["IF_micro"] for m in mets])),
             CR_micro=float(np.mean([m["CR_micro"] for m in mets])),
             J_mu_half=float(np.mean(Js) - 100 * 0.5 * tab.mu_star * cost_all),
             arm_dist={tab.arms[c]: float(np.mean([(ch == c).mean() for ch in ps])) for c in armcols},
             vs={})
    pm = PC.mean(0)
    for name, b in refPC.items():
        bb = paired_bootstrap(pm, b, strata, 10000, seed=0)
        db = double_boot(PC - b[None], strata, 10000, seed=1) if key.endswith("|spec") else None
        dseed = seed_t_ci([float((PC[s] - b).mean()) for s in range(len(PC))])
        r["vs"][name] = dict(clip_boot=bb, double_boot=db, seed_tci=dseed)
    # inner-val selection score of chosen configs (optimism check)
    r["innerval_sel_J"] = float(np.mean([S[key]["table"]["%s_l%g" % (h, l)]["per_fold"][int(f)]
                                         for f, (h, l) in S[key]["sel"].items()]))
    summary["fam"][key] = r
    print(key, "OOF J %.2f ±%.2f" % (np.mean(Js), np.std(Js)), "vsE15", r["vs"]["E15 (기존 LLM agent)"]["clip_boot"])
    if key.endswith("|spec"):
        main_p[key] = r["vs"]["E15 (기존 LLM agent)"]["clip_boot"]["p_two"]
ks = list(main_p); adj = holm([main_p[k] for k in ks])
summary["holm_vsE15_spec_families_exploratory"] = dict(zip(ks, map(float, adj)))

# ---- regret / exploration cost from training curves of selected configs (spec grid) ----
def sel_runs(key, prefix_idx):
    s = S[key]; out = []
    for f in FOLDS:
        h, l = s["sel"][f] if f in s["sel"] else s["sel"][str(f)]
        for sd in SEEDS:
            d = prefix_idx.get((s["mode"], s["fb"], h, float(l), f, sd))
            if d is not None:
                out.append(d)
    return out

reg = {}
for key in S:
    if not key.endswith("|spec"):
        continue
    rs = sel_runs(key, idx)
    def at(t, field):
        return float(np.mean([next(c[field] for c in d["curve"] if c["t"] == t) for d in rs]))
    reg[key] = {str(t): dict(bs=at(t, "regret_bs") / max(t, 1), dp=at(t, "regret_dp") / max(t, 1),
                             oracle=at(t, "regret_oracle") / max(t, 1)) for t in (1000, 10000, 50000)}
    reg[key]["best_t_median"] = float(np.median([d["best_t"] for d in rs]))
    reg[key]["final_vs_best_ote_J"] = dict(best=float(np.mean([d["ote_best"]["J"] for d in rs])),
                                           final=float(np.mean([d["ote_final"]["J"] for d in rs])))
summary["regret_per_step_Jpts"] = reg

# ---- shuffle control, K=2, checkpoints ----
shuf = load("DEP_*_shuf.json"); k2 = load("DEP2_*.json"); ck = load("ck_*.json")
def idx_of(rr):
    o = {}
    for d in rr.values():
        c = d["config"]; o[(c["mode"], c["feedback"], hpkey(c), float(c["lam"]), c["fold"], c["seed"])] = d
    return o
ish, ik2 = idx_of(shuf), idx_of(k2)
summary["shuffle"] = {}; summary["K2"] = {}
for key in S:
    if not key.endswith("|spec"):
        continue
    rs = sel_runs(key, ish)
    if rs:
        summary["shuffle"][key] = dict(n=len(rs), best_val_J=float(np.mean([d["best_val_J"] for d in rs])),
                                       finalT_val_J=float(np.mean([d["final_val_J"] for d in rs])),
                                       train_J_T=float(np.mean([d["curve"][-1]["J_train"] for d in rs])),
                                       real_best_val_J=float(np.mean([d["best_val_J"] for d in sel_runs(key, idx)])),
                                       real_train_J_T=float(np.mean([d["curve"][-1]["J_train"] for d in sel_runs(key, idx)])),
                                       ote_J=float(np.mean([d["ote_best"]["J"] for d in rs])))
    ps = fam_oof(key, ik2)
    if ps is not None:
        rows2 = rows  # same dev rows
        e15 = per_clip_J(tab, rows2, np.full(len(rows2), cols[0]))
        PC2 = np.stack([per_clip_J(tab, rows2, ch) for ch in ps]); J2 = [macro_metrics(tab, rows2, ch)["J"] for ch in ps]
        dp2 = np.concatenate([np.load(os.path.join(HERE, "cache", "comp_DEP2_f%d.npz" % f))["dp_ote"] for f in FOLDS])
        summary["K2"][key] = dict(J_seeds=J2, J_tci=seed_t_ci(J2), vsE15=paired_bootstrap(PC2.mean(0), e15, strata, 10000),
                                  dp_plugin_K2_J=macro_metrics(tab, rows2, dp2)["J"],
                                  vs_dp=paired_bootstrap(PC2.mean(0), per_clip_J(tab, rows2, dp2), strata, 10000))
summary["ckpt"] = dict(n=len(ck), all_restore_ok=all(d["ckpt_check"]["same_choices"] for d in ck.values()) if ck else None,
                       max_theta_diff=max((d["ckpt_check"]["max_theta_diff"] for d in ck.values()), default=None),
                       identical_to_grid=all(abs(d["ote_best"]["J"] - runs[d["name"][3:]]["ote_best"]["J"]) < 1e-9
                                             for d in ck.values() if d["name"][3:] in runs))
json.dump(summary, open(os.path.join(HERE, "summary.json"), "w"), indent=1, default=float, ensure_ascii=False)

# ======================= figures =======================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Noto Sans CJK KR", "axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984",
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "text.color": "#0b0b0b"})
COL = {"LinUCB-bandit": "#2a78d6", "LinTS-bandit": "#eb6834", "LinUCB-full": "#1baf7a", "LinTS-full": "#eda100"}
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)


def curve_stats(rs, field):
    ts = [c["t"] for c in rs[0]["curve"]]
    M = np.array([[c[field] if c[field] is not None else np.nan for c in d["curve"]] for d in rs], float)
    return np.array(ts), np.nanmean(M, 0), np.nanstd(M, 0)

# fig1: inner-val / inner-train J vs step + shuffle control
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
e15_val = np.mean([macro_metrics(tab, comp[f]["rows_iva"], np.full(len(comp[f]["rows_iva"]), cols[0]))["J"] for f in FOLDS])
for ax, (mf, fam) in zip(axes, FAM.items()):
    key = fam + "|spec"; rs = sel_runs(key, idx); c = COL[fam]
    t, m, s = curve_stats(rs, "J_val"); tt = np.maximum(t, 50)
    ax.plot(tt, m, color=c, lw=2, label="inner-val J (greedy)"); ax.fill_between(tt, m - s, m + s, color=c, alpha=0.15, lw=0)
    t, m2, _ = curve_stats(rs, "J_train"); ax.plot(tt, m2, color=c, lw=1.2, ls="--", label="inner-train J")
    rsh = sel_runs(key, ish)
    if rsh:
        t, m3, _ = curve_stats(rsh, "J_val"); ax.plot(tt, m3, color="#52514e", lw=1.2, ls=":", label="보상 셔플 대조 inner-val")
    ax.axhline(e15_val, color="#8a8984", lw=1, label="E15 (inner-val)")
    ax.set_xscale("log"); ax.set_title(fam + " (선택 설정, 5 fold×5 seed)"); ax.set_xlabel("환경 step (t=0은 50에 표시)")
axes[0].set_ylabel("공식 macro J (×100)"); axes[0].legend(fontsize=7, loc="lower right")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "figs", "fig1_J_curve.png"), dpi=150); plt.close()

# fig2: loss (online squared prediction error of the played arm) and episode return (window mean reward)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for mf, fam in FAM.items():
    rs = sel_runs(fam + "|spec", idx); c = COL[fam]
    t, m, s = curve_stats(rs, "loss"); axes[0].plot(t[1:], m[1:], color=c, lw=2, label=fam)
    t, m, s = curve_stats(rs, "r_mean"); axes[1].plot(t[1:], 100 * m[1:], color=c, lw=2, label=fam)
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_title("학습 loss: 고른 팔의 온라인 예측 제곱오차 (구간 평균)")
axes[1].set_xscale("log"); axes[1].set_title("episode return: 구간 평균 보상 (soft 분해 보상 ×100)")
for ax in axes:
    ax.set_xlabel("환경 step")
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "figs", "fig2_loss_return.png"), dpi=150); plt.close()

# fig3: per-step regret vs comparators
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, (fld, ttl) in zip(axes, (("regret_bs", "vs best-single(train) [주]"), ("regret_dp", "vs DP plug-in [주]"),
                                 ("regret_oracle", "vs 사후 최선 [보조]"))):
    for mf, fam in FAM.items():
        rs = sel_runs(fam + "|spec", idx); t, m, s = curve_stats(rs, fld)
        ax.plot(t[1:], m[1:], color=COL[fam], lw=2, label=fam)
    ax.set_xscale("log"); ax.set_title("누적 후회 " + ttl); ax.set_xlabel("환경 step"); ax.axhline(0, color="#8a8984", lw=0.8)
axes[0].set_ylabel("누적 후회 (J점·clip)"); axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "figs", "fig3_regret.png"), dpi=150); plt.close()

# fig4: HP heatmaps (inner-val J mean over folds x seeds), extended lambda grid
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
for ax, (mf, fam) in zip(axes, FAM.items()):
    tb = S[fam + "|ext"]["table"]
    hps = ["a0.1", "a0.5", "a1", "a2"] if mf[0] == "ucb" else ["v0.1", "v0.5", "v1"]
    if mf[1] == "full":
        hps = ["a1"] if mf[0] == "ucb" else ["v0.5"]
    M = np.array([[tb["%s_l%g" % (h, l)]["mean"] for l in EXT_LAM] for h in hps])
    im = ax.imshow(M, cmap="Blues", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=7,
                    color="white" if (M[i, j] - np.nanmin(M)) > 0.55 * (np.nanmax(M) - np.nanmin(M)) else "#0b0b0b")
    ax.set_xticks(range(len(EXT_LAM))); ax.set_xticklabels(["%g" % l for l in EXT_LAM]); ax.set_xlabel("λ (100·1000은 명세 밖 탐색)")
    ax.set_yticks(range(len(hps))); ax.set_yticklabels(hps); ax.set_title(fam + " inner-val J"); ax.grid(False)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "figs", "fig4_hp_heatmap.png"), dpi=150); plt.close()
print("figs done")
