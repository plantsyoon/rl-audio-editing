# -*- coding: utf-8 -*-
"""D4 noise decomposition in J points (OOF n=1347 unless noted). Uses only RL-dev rows.
(a) judge disagreement: v1 vs v23 (2-vote mean) per-clip differences -> per-vote variance -> SD of 3-vote J
(b) stochastic editing: E5b / E5bR / E5bR2 (same agent config, 3 reruns) -> rerun SD of J, minus judge part
(c) policy init / rollout-sampling / both: seed SD of OOF J_mu (D4init, D4samp, D1 base)
(d) training-sample variance: bootstrap of inner_train clips (D4boot, fixed seed)
(e) evaluation-sample variance: clip bootstrap SD of OOF J (n=1347), of a fold (n~269), of inner_val (n~216)
plus crossfit-vote training (D4vote): train/select on v1 (or v23), evaluate on the held-out vote subset."""
import json
import os
import sys

ROOT = os.path.expanduser("~/aecrl")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from rl.data import macro_metrics, per_clip_J  # noqa: E402
from rl.stats import paired_bootstrap, seed_t_ci  # noqa: E402
from aggregate import ALL, MU, STRATA, load, oof_seed, side, summarize, tab  # noqa: E402

mu5 = MU[0.5]
col = {a: tab.arms.index(a) for a in tab.arms}
n = len(ALL)
out = {}


def pcj(choice, kind, rows=ALL):
    return per_clip_J(tab, rows, choice, kind=kind)


def Jk(choice, kind, rows=ALL):
    return macro_metrics(tab, rows, choice, kind=kind)["J"]


def judge_sd(ch_a, ch_b=None, rows=ALL):
    """SD (J points) of the 3-vote judged J (or of a difference a-b) from vote resampling.
    d_i = c_v1 - c_v23; with iid votes E[d^2] = s^2 (1 + 1/2) -> var of 3-vote mean = s^2/3 = E[d^2]/4.5."""
    d = pcj(ch_a, "v1", rows) - pcj(ch_a, "v23", rows)
    if ch_b is not None:
        d = d - (pcj(ch_b, "v1", rows) - pcj(ch_b, "v23", rows))
    d = np.nan_to_num(d)
    return float(np.sqrt((d ** 2).mean() / 4.5 / len(rows))), float(np.sqrt((d ** 2).mean() / 1.5 / len(rows)))


# base RL policy choices (D1 frac1.0, mu 0.5), per seed
base = load("D1", "mu_mult0.5_train_frac1.0")
rl_ch = [oof_seed(base[s], mu5)[2] for s in sorted(base)]
e15 = np.full(n, col["E15"]); ident = np.zeros(n, int)

# (a) judge
A = {}
for nm, ch in (("identity", ident), ("E15", e15), ("RL base s0", rl_ch[0])):
    A[nm] = dict(J_maj=Jk(ch, "maj"), J_v1=Jk(ch, "v1"), J_v23=Jk(ch, "v23"), J_soft=Jk(ch, "soft"),
                 sd_J_3vote=judge_sd(ch)[0], sd_J_1vote=judge_sd(ch)[1])
sds = [judge_sd(c, e15)[0] for c in rl_ch]
A["RL−E15 차이"] = dict(sd_J_3vote=float(np.mean(sds)), frac_clips_differ=float(np.mean([(c != e15).mean() for c in rl_ch])),
                       d_maj=float(np.mean([Jk(c, "maj") - Jk(e15, "maj") for c in rl_ch])),
                       d_v1=float(np.mean([Jk(c, "v1") - Jk(e15, "v1") for c in rl_ch])),
                       d_v23=float(np.mean([Jk(c, "v23") - Jk(e15, "v23") for c in rl_ch])))
out["a_judge"] = A

# (b) stochastic editing: 3 reruns
rr = ["E5b", "E5bR", "E5bR2"]
ok = np.all([np.isfinite(tab.IF[ALL, col[a]]) | ~np.isfinite(tab.IF[ALL, 0]) for a in rr], 0) & tab.has_pred[ALL][:, [col[a] for a in rr]].all(1)
rows = ALL[ok]
Jr = [Jk(np.full(len(rows), col[a]), "maj", rows) for a in rr]
pc = np.array([pcj(np.full(len(rows), col[a]), "maj", rows) for a in rr])     # [3, n]
pc = np.nan_to_num(pc)
var_tot = pc.var(0, ddof=1)                                                     # per clip, across reruns (judge + editing)
jud = np.array([np.nan_to_num(pcj(np.full(len(rows), col[a]), "v1", rows) - pcj(np.full(len(rows), col[a]), "v23", rows)) for a in rr])
var_j = (jud ** 2).mean(0) / 4.5                                                # per clip judge var of 3-vote score
B = dict(n_rows=int(len(rows)), J_reruns=Jr, sd_J_reruns_obs=float(np.std(Jr, ddof=1)),
         sd_J_rerun_total_model=float(np.sqrt(var_tot.mean() / len(rows))),
         sd_J_judge_part=float(np.sqrt(var_j.mean() / len(rows))),
         sd_J_editing_part=float(np.sqrt(max(var_tot.mean() - var_j.mean(), 0) / len(rows))),
         per_clip_sd_total=float(np.sqrt(var_tot.mean())), per_clip_sd_judge=float(np.sqrt(var_j.mean())),
         frac_clips_rerun_changes_score=float((pc.max(0) - pc.min(0) > 1e-9).mean()))
# implied editing noise on an RL policy comparison: only clips where the policy differs from E15
f = A["RL−E15 차이"]["frac_clips_differ"]
B["sd_editing_on_RL_vs_E15_diff_n1347"] = float(np.sqrt(2 * f * max(var_tot.mean() - var_j.mean(), 0) / n))
B["note"] = "E5b 계열(같은 설정 3회 재실행)의 분산을 E15/E12/E13 재실행 분산의 대리로 쓴다(가정)."
out["b_editing"] = B

# (c)/(d) training-side variance
C = {}
for nm, st, cfg in (("init만 (sampling seed 고정)", "D4init", "mu_mult0.5_init_seed{}"),
                    ("sampling만 (init 고정)", "D4samp", "mu_mult0.5_init_seed0_sseed{}"),
                    ("bootstrap 학습 clip (seed 고정)", "D4boot", "mu_mult0.5_boot{}")):
    vals, gaps = [], []
    for i in range(5):
        R = load(st, cfg.format(i))
        s = 0 if st != "D4samp" else i
        if s in R and len(R[s]) == 5:
            m, _, _ = oof_seed(R[s], mu5); vals.append(m["J_mu"]); gaps.append(side(R[s], "train_best") - m["J_mu"])
    if len(vals) >= 2:
        C[nm] = dict(n=len(vals), sd_J_mu=float(np.std(vals, ddof=1)), values=vals, mean=float(np.mean(vals)),
                     mean_gap=float(np.mean(gaps)))
sb = summarize("D1", "mu_mult0.5_train_frac1.0", mu5)
C["seed 전체 (init+sampling, D1 base)"] = dict(n=sb["n_seeds"], sd_J_mu=sb["oof_J_mu"]["sd"], mean=sb["oof_J_mu"]["mean"])
# fold-to-fold SD (confounded with test-set composition)
pf = [[base[s][f]["test_best"]["J_mu"] for f in range(5)] for s in base]
C["fold 간 SD (outer_test 구성과 혼재)"] = dict(sd_J_mu=float(np.std(np.mean(pf, 0), ddof=1)))
out["cd_training"] = C

# (e) evaluation-sample variance
rs = np.random.RandomState(0)
pc0 = oof_seed(base[0], mu5)[1]
bs = [pc0[rs.randint(n, size=n)].mean() for _ in range(4000)]
pcd = pc0 - (pcj(e15, "maj") - 100 * mu5 * tab.cost["tool"][ALL, col["E15"]])
bsd = [pcd[rs.randint(n, size=n)].mean() for _ in range(4000)]
E = dict(sd_J_mu_OOF1347=float(np.std(bs)), sd_J_mu_fold269=float(np.std(bs) * np.sqrt(n / 269)),
         sd_J_mu_innerval216=float(np.std(bs) * np.sqrt(n / 216)), sd_diff_RL_vs_E15_OOF=float(np.std(bsd)))
out["e_eval_sample"] = E

# crossfit votes
V = {}
for rw, other in (("v1", "v23"), ("v23", "v1")):
    R = load("D4vote", "mu_mult0.5_reward%s" % rw)
    seeds = [s for s in sorted(R) if len(R[s]) == 5]
    if not seeds:
        continue
    rec = {k: [] for k in ("oof_same", "oof_heldout", "oof_maj", "train_same", "train_heldout", "e15_same", "e15_heldout", "d_heldout_vs_e15")}
    pcs_h = []
    for s in seeds:
        for kd, key in ((rw, "oof_same"), (other, "oof_heldout"), ("maj", "oof_maj")):
            m, p, ch = oof_seed(R[s], mu5, kind=kd); rec[key].append(m["J_mu"])
            if key == "oof_heldout":
                pcs_h.append(p)
        rec["train_same"].append(np.mean([R[s][f]["train_best_%s" % rw]["J_mu"] for f in range(5)]))
        rec["train_heldout"].append(np.mean([R[s][f]["train_best_%s" % other]["J_mu"] for f in range(5)]))
    c15 = tab.cost["tool"][ALL, col["E15"]].mean()
    e_same = Jk(e15, rw) - 100 * mu5 * c15; e_held = Jk(e15, other) - 100 * mu5 * c15
    pe = pcj(e15, other) - 100 * mu5 * tab.cost["tool"][ALL, col["E15"]]
    b = paired_bootstrap(np.mean(pcs_h, 0), pe, strata=STRATA, seed=0)
    V["train %s → eval %s" % (rw, other)] = dict(
        n_seeds=len(seeds), **{k: seed_t_ci(v) for k, v in rec.items() if v},
        E15_same=e_same, E15_heldout=e_held, d_vs_E15_heldout=b,
        train_own_vote_advantage=float(np.mean(rec["train_same"]) - np.mean(rec["train_heldout"])),
        oof_own_vote_advantage=float(np.mean(rec["oof_same"]) - np.mean(rec["oof_heldout"])),
        E15_vote_offset=float(e_same - e_held))
out["crossfit_votes"] = V
json.dump(out, open(os.path.join(HERE, "results", "noise.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda x: float(x) if np.isscalar(x) else str(x), ensure_ascii=False))
