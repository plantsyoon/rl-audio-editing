# -*- coding: utf-8 -*-
"""Extract every deck number from raw result files into figure_data/*.json.

Run:  PYTHONUTF8=1 python scripts/extract_numbers.py   (from presentation/)
Reads only local files under audio_rl/ (aecrl/, phase2/) and presentation/figure_data/
(server_copies/, curves_raw.json, dataset_granularity_server.json; produced by the two
read-only server extractors). Writes figure_data/numbers.json and figure_data/figXX_*.json.
No training, no GPU, nothing written outside presentation/figure_data/.
"""
import json, os, collections, gzip
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PRES = os.path.dirname(HERE)
ROOT = os.path.dirname(PRES)
FD = os.path.join(PRES, "figure_data")


def P(*a):
    return os.path.join(ROOT, *a)


def L(rel):
    p = rel if os.path.isabs(rel) else P(rel)
    with open(p, encoding="utf8") as f:
        return json.load(f)


N = collections.OrderedDict()


def put(key, value, src, setting, status="verified-raw", note=None):
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    N[key] = {"value": value, "source": src, "setting": setting, "status": status}
    if note:
        N[key]["note"] = note


def r2(x, k=2):
    return None if x is None else round(float(x), k)


def tci(vals):
    v = np.asarray(vals, float); m = v.mean(); se = v.std(ddof=1) / np.sqrt(len(v))
    h = stats.t.ppf(0.975, len(v) - 1) * se
    return [m, m - h, m + h]


def dump(name, obj):
    with open(os.path.join(FD, name), "w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


OOF = "RL-dev outer 5-fold OOF, n=1,347, official sample macro (majority judge) x100"
P1 = OOF + ", B=3, K=3 (E15/E12/E13), mu=0.5mu*"
P2 = OOF + ", B=3, K=3, mu=0"

# ------------------------------------------------------------------ dataset / splits
sp = L("aecrl/data/splits.json")
tab = np.load(P("aecrl/data/table.npz"), allow_pickle=True)
ids = list(tab["ids"]); idx = {x: i for i, x in enumerate(ids)}
dev = [idx[x] for x in sp["rl_dev"]]
SRC_SPL = "aecrl/data/splits.json (md5 42ca8167 = server ~/aecrl/data/splits.json)"
put("data.eval1686", len(ids), "aecrl/data/table.npz (ids)", "eval1686 clip table")
put("data.overlap_excluded", len(sp["excluded_test500_overlap"]), SRC_SPL, "eval1686 ∩ test500")
put("data.pool", sp["n_pool"], SRC_SPL, "1686 − 39")
put("data.rl_dev", len(sp["rl_dev"]), SRC_SPL, "RL-dev")
put("data.rl_test", len(sp["rl_test"]), SRC_SPL, "RL-test (sealed; complexity×modality stratified)")
put("data.rl_test_status", "sealed: no FREEZE.json, no test_once.json anywhere under server ~/aecrl (find, 2026-11-28 ~14:53); evaluate.py refuses split='test' without FREEZE.json",
    SRC_SPL + " note field + server find", "RL-test", note="Final held-out evaluation pending")
put("data.n_folds", len(sp["folds"]), SRC_SPL, "outer folds")
put("data.fold_sizes", [{k: len(v) for k, v in f.items()} for f in sp["folds"]], SRC_SPL, "outer_train/outer_test/inner_train/inner_val per fold", note="inner split ≈80/20 of outer_train (861–863 / 216–217)")
grp = sp["groups"]
put("data.md5_groups", len(set(grp.values())), SRC_SPL, "groups sharing identical input wav md5 (whole group kept in one split)", note="370 clips belong to the 137 shared groups; 119 groups / 325 clips are in RL-dev")
put("data.md5_group_clips", len(grp), SRC_SPL, "clips in shared-md5 groups")
put("data.split_seed", sp["seed"], SRC_SPL, "make_splits seed")
cat = {}
for m in ["meta_complexity", "meta_modality"]:
    c = collections.Counter(tab[m][dev].tolist()); cat[m] = dict(sorted(c.items(), key=lambda kv: -kv[1]))
    put("data.rl_dev." + m, cat[m], "aecrl/data/table.npz (%s) × splits rl_dev" % m, "RL-dev n=1,347")
gr = L(os.path.join(FD, "dataset_granularity_server.json"))
put("data.rl_dev.granularity_clip", gr["rl_dev"]["clip_granularity"], "figure_data/dataset_granularity_server.json (server MMAE-meta-*.json, read-only)", "RL-dev n=1,347; clip label = set of op granularities",
    note="granularity is not a column in table.npz; taken from dataset metadata on the server")
put("data.rl_dev.operations", gr["rl_dev"]["operation_counts"], "figure_data/dataset_granularity_server.json", "RL-dev, operation instances (1,634 ops over 1,347 clips)")
dump("fig01_dataset.json", {"n": 1347, "split": "RL-dev", "complexity": cat["meta_complexity"], "modality": cat["meta_modality"],
                            "granularity": gr["rl_dev"]["clip_granularity"], "operations": gr["rl_dev"]["operation_counts"],
                            "source": "aecrl/data/table.npz meta_* + splits.json; granularity from server dataset metadata"})

mu = L("aecrl/data/mu_star.json")
put("metric.mu_star", mu["mu_star"], "aecrl/data/mu_star.json", "J fraction per minute; = 10.19 J points/min", note="μ* = ΔJ(E15−identity)/cost(E15) on RL-dev")
put("metric.mu_main", 0.5 * mu["mu_star"], "aecrl/data/mu_star.json", "μ=0.5μ* = 0.0509 /min (5.09 J points/min)")
put("cost.nnls_fit_r2", mu["r2"], "aecrl/data/mu_star.json (r2, n_fit=3815 of 4016, 'NNLS + 5% trim', sam cache_hits==0)", "in-sample R² of NNLS unit-cost fit on trimmed cells",
    note="this is the '0.40' quoted in PPO RESULT §8.4; NOT the validation R²")
put("cost.unit_sec", mu["t_unit_sec"], "aecrl/data/mu_star.json", "NNLS unit cost (s/call)")
put("cost.mean_min_dev", {k: mu["mean_cost_min_dev"][k] for k in ["identity", "E15", "E12", "E13"]}, "aecrl/data/mu_star.json", "mean tool-count cost per clip on RL-dev (min)")
a5 = L("phase2/sequential/results/a5_cost.json")
put("cost.tool_vs_wall_r2", a5["fit"]["r2_all"], "phase2/sequential/results/a5_cost.json fit.r2_all", "tool-count NNLS cost vs logged wall-clock, all %d (clip,arm) cells, RL-dev E15/E12/E13" % a5["fit"]["n"],
    note="'0.28' = out-of-trim validation against wall time; '0.40' = in-sample trimmed fit R² (mu_star.json). Both correct, different quantities.")
put("cost.shared_overhead_min", a5["shared_overhead_min"], "a5_cost.json", "OLS intercept 13.6 s used as upper-bound shared classifier/x cost")
rc = a5["reinforce_cmp"]["wall + 공유 고정비(분류기 등, x 사용 정책)"]["E15"]
put("stat.REINFORCE_minus_E15_with_shared_cost", [rc["mean"], rc["lo"], rc["hi"]], "a5_cost.json reinforce_cmp['wall + 공유 고정비'].E15", P1 + ", wall cost + shared overhead", note="p_Holm %.2f" % rc["p_holm"])
put("cost.kendall_tau", a5["kendall_tau_vs_tool"], "a5_cost.json", "rank agreement of 13 policies vs tool-cost ranking")

# ------------------------------------------------------------------ Phase 1 main table
rfm = L(os.path.join(FD, "server_copies/reinforce_results/main.json"))
RFS = "figure_data/server_copies/reinforce_results/main.json (= server ~/aecrl/algos/reinforce/results/main.json)"
ppo = L("aecrl/algos/ppo/results_summary.json")
cur = L(os.path.join(FD, "curves_raw.json"))
dd = L("aecrl/algos/ddqn/results.json")
x6 = L("aecrl/algos/X6_offline/summary.json")
lin = L("aecrl/algos/linucb_lints/summary.json")
bas = L("aecrl/runs/baselines/oof_baselines.json")
FOLDN = {0: 269, 1: 270, 2: 270, 3: 270, 4: 268}


def ppo_metrics(P):
    seeds = collections.defaultdict(list)
    for r in cur["ppo"][P]["runs"]:
        seeds[r["seed"]].append((FOLDN[r["fold"]], r["test_best"]))
    out = {}
    for m in ["IF", "CR", "EMR", "J", "J_mu", "cost_min", "identity_rate", "prestop_rate"]:
        v = [sum(n * t[m] for n, t in rs) / sum(n for n, t in rs) for rs in seeds.values()]
        out[m] = float(np.mean(v)); out[m + "_seeds"] = v
    return out


rows1, rows0 = [], []
s = rfm["mu0.50"]["summary"]
rows1.append(dict(policy="REINFORCE", kind="RL", J=s["J"], J_ci=[s["J_tci"]["lo"], s["J_tci"]["hi"]], J_mu=s["J_mu"], J_mu_ci=[s["J_mu_tci"]["lo"], s["J_mu_tci"]["hi"]],
                  IF=s["IF"], CR=s["CR"], EMR=s["EMR"], cost=s["cost_min"], identity=s["identity_rate"], prestop=s["prestop_rate"],
                  vsE15=[s["cmp"]["E15"]["mean"], s["cmp"]["E15"]["lo"], s["cmp"]["E15"]["hi"]], src=RFS + " mu0.50.summary", seeds=5))
pm = ppo_metrics("P1"); ps = ppo["per_setting"]["P1"]
rows1.append(dict(policy="PPO", kind="RL", J=pm["J"], J_ci=tci(ps["J_seeds"])[1:], J_mu=ps["tci"]["mean"], J_mu_ci=[ps["tci"]["lo"], ps["tci"]["hi"]],
                  IF=pm["IF"], CR=pm["CR"], EMR=pm["EMR"], cost=pm["cost_min"], identity=pm["identity_rate"], prestop=pm["prestop_rate"],
                  vsE15=[ps["comp"]["E15"]["paired"][k] for k in ("mean", "lo", "hi")],
                  src="aecrl/algos/ppo/results_summary.json per_setting.P1 (J_mu, CIs); IF/CR/EMR/cost/rates = fold-size-weighted test_best of 25 server runs (figure_data/curves_raw.json), equal to PPO RESULT.md", seeds=5))
for tag, lab in (("wide|cql_a0.1", "CQL α=0.1 (selected)"), ("wide|bc", "BC"), ("wide|dqn_max", "offline DQN (naive)")):
    t = x6["tables"][tag]
    jm = x6["selection"]["wide|CQL α|sim_inner_val"]["ci"] if tag == "wide|cql_a0.1" else t["seed_ci"]
    rows1.append(dict(policy=lab, kind="offline RL" if "BC" not in lab else "imitation", J=np.mean(t["J"]), J_ci=tci(t["J"])[1:], J_mu=jm["mean"], J_mu_ci=[jm["lo"], jm["hi"]],
                      IF=np.mean(t["IF"]), CR=np.mean(t["CR"]), EMR=np.mean(t["EMR"]), cost=np.mean(t["cost"]), identity=np.mean(t["identity"]), prestop=t["prestop"],
                      vsE15=[t["vs_E15"][k] for k in ("mean", "lo", "hi")] if "vs_E15" in t else None,
                      src="aecrl/algos/X6_offline/summary.json tables['%s']" % tag + (" + selection['wide|CQL α|sim_inner_val'] (all 5 folds chose cql_a0.1)" if "cql" in tag else ""), seeds=5))
m = dd["main_B3_mu0.50"]; mm = m["mean_metrics"]
rows1.append(dict(policy="Double DQN", kind="RL", J=m["seed_ci_J"]["mean"], J_ci=[m["seed_ci_J"]["lo"], m["seed_ci_J"]["hi"]], J_mu=m["seed_ci_Jmu"]["mean"], J_mu_ci=[m["seed_ci_Jmu"]["lo"], m["seed_ci_Jmu"]["hi"]],
                  IF=mm["IF"], CR=mm["CR"], EMR=mm["EMR"], cost=mm["cost"], identity=mm["identity_rate"], prestop=mm["prestop"],
                  vsE15=[m["boot"]["vs_E15"][k] for k in ("mean", "lo", "hi")], src="aecrl/algos/ddqn/results.json main_B3_mu0.50", seeds=5))
B = bas["B3_mu0.50"]
for k, lab in (("rule_cascade(사후 게이트)", "rule_cascade"), ("prestop_x+E15", "prestop_x+E15"), ("dp_plugin(Track B, FQI)", "DP plug-in (FQI)"),
               ("E15 (기존 LLM agent)", "E15 (LLM agent)"), ("identity", "identity"), ("random(20 seeds 평균)", "random (20 seeds)")):
    b = B[k]
    rows1.append(dict(policy=lab, kind="non-RL", J=b["J"], J_ci=None, J_mu=b["J_mu"], J_mu_ci=None, IF=b["IF"], CR=b["CR"], EMR=b["EMR"], cost=b["cost_min"],
                      identity=b["identity_rate"], prestop=b["prestop_rate"], vsE15=None, src="aecrl/runs/baselines/oof_baselines.json B3_mu0.50['%s']" % k, seeds=1 if "random" not in k else 20))
for r in rows1:
    put("p1.%s" % r["policy"], {k: v for k, v in r.items() if k not in ("src", "policy")}, r["src"], P1, note="J_mu_ci = seed t-CI (training randomness only); vsE15 = clip-stratified paired bootstrap 95%")
# comparisons quoted in INTEGRATED_RESULTS
for k, lab in (("rule_cascade", "rule_cascade"), ("dp_plugin", "dp_plugin"), ("prestop_x+E15", "prestop_x+E15"), ("identity", "identity")):
    c = s["cmp"][k]; put("stat.REINFORCE_minus_%s" % lab, [c["mean"], c["lo"], c["hi"]], RFS + " mu0.50.summary.cmp", P1)
for k in ("rule_cascade", "dp_plugin", "prestop"):
    c = ps["comp"][k]["paired"]; put("stat.PPO_minus_%s" % k, [c["mean"], c["lo"], c["hi"]], "aecrl/algos/ppo/results_summary.json per_setting.P1.comp", P1)
put("stat.REINFORCE_minus_E15", rows1[0]["vsE15"], RFS + " mu0.50.summary.cmp.E15", P1, note="double bootstrap (seed×clip) [%.2f, %.2f]" % (s["cmp"]["E15"]["double"]["lo"], s["cmp"]["E15"]["double"]["hi"]))
put("stat.PPO_minus_E15", rows1[1]["vsE15"], "results_summary.json per_setting.P1.comp.E15.paired", P1)
put("stat.PPO_P1_prereg_vs_DP", {"diff": ppo["summary"]["P1"]["diff"], "ci95": ppo["summary"]["P1"]["ci95"], "ci90": ppo["summary"]["P1"]["ci90"], "p_tost": ppo["summary"]["P1"]["p_tost"], "equivalent": ppo["summary"]["P1"]["equivalent"]},
    "results_summary.json summary.P1", P1 + " (pre-specified P1: equivalence ±1 vs DP plug-in)")
put("stat.PPO_P2_prereg_vs_E15", ppo["summary"]["P2"], "results_summary.json summary.P2", P2 + " (pre-specified P2)")
put("cost.reduction", {"REINFORCE": rows1[0]["cost"], "PPO": rows1[1]["cost"], "E15": B["E15 (기존 LLM agent)"]["cost_min"],
                       "REINFORCE_pct": 100 * (1 - rows1[0]["cost"] / B["E15 (기존 LLM agent)"]["cost_min"]), "PPO_pct": 100 * (1 - rows1[1]["cost"] / B["E15 (기존 LLM agent)"]["cost_min"])},
    "derived from p1.REINFORCE/PPO/E15 cost", P1, status="derived")

# mu = 0 table
s0 = rfm["mu0.00"]["summary"]; ps0 = ppo["per_setting"]["P2"]; pm0 = ppo_metrics("P2"); m0 = dd["main_B3_mu0.00"]
rows0.append(dict(policy="PPO", kind="RL", J=ps0["tci"]["mean"], J_ci=[ps0["tci"]["lo"], ps0["tci"]["hi"]], vsE15=[ps0["comp"]["E15"]["paired"][k] for k in ("mean", "lo", "hi")], IF=pm0["IF"], CR=pm0["CR"], EMR=pm0["EMR"], cost=pm0["cost_min"], src="results_summary.json per_setting.P2"))
rows0.append(dict(policy="REINFORCE", kind="RL", J=s0["J"], J_ci=[s0["J_tci"]["lo"], s0["J_tci"]["hi"]], vsE15=[s0["cmp"]["E15"][k] for k in ("mean", "lo", "hi")], IF=s0["IF"], CR=s0["CR"], EMR=s0["EMR"], cost=s0["cost_min"], src=RFS + " mu0.00.summary"))
for f, lab in (("LinUCB-full|spec", "LinUCB/LinTS-full"), ("LinTS-bandit|spec", "LinTS-bandit"), ("LinUCB-bandit|spec", "LinUCB-bandit")):
    t = lin["fam"][f]
    rows0.append(dict(policy=lab, kind="RL (bandit)", J=t["J_tci"]["mean"], J_ci=[t["J_tci"]["lo"], t["J_tci"]["hi"]], vsE15=None, IF=t["IF"], CR=t["CR"], EMR=t["EMR"], cost=lin["cost_all_arms"],
                      src="aecrl/algos/linucb_lints/summary.json fam['%s']" % f, note="runs all 3 arms (cost 0.885 min) — Track A, μ>0 not comparable"))
rows0.append(dict(policy="Double DQN", kind="RL", J=m0["seed_ci_J"]["mean"], J_ci=[m0["seed_ci_J"]["lo"], m0["seed_ci_J"]["hi"]], vsE15=[m0["boot"]["vs_E15"][k] for k in ("mean", "lo", "hi")], IF=m0["mean_metrics"]["IF"], CR=m0["mean_metrics"]["CR"], EMR=m0["mean_metrics"]["EMR"], cost=m0["mean_metrics"]["cost"], src="ddqn/results.json main_B3_mu0.00"))
B0 = bas["B3_mu0.00"]
for k, lab in (("rule_cascade(사후 게이트)", "rule_cascade"), ("prestop_x+E15", "prestop_x+E15"), ("E15 (기존 LLM agent)", "E15 (LLM agent)"), ("dp_plugin(Track B, FQI)", "DP plug-in (FQI)"), ("identity", "identity")):
    b = B0[k]; rows0.append(dict(policy=lab, kind="non-RL", J=b["J"], J_ci=None, vsE15=None, IF=b["IF"], CR=b["CR"], EMR=b["EMR"], cost=b["cost_min"], src="oof_baselines.json B3_mu0.00['%s']" % k))
for r in rows0:
    put("p2.%s" % r["policy"], {k: v for k, v in r.items() if k not in ("src", "policy")}, r["src"], P2)
dump("fig04_algorithms.json", {"setting_mu05": P1, "setting_mu0": P2, "mu05": rows1, "mu0": rows0})


# ------------------------------------------------------------------ learning evidence (fig06/07)
RT = "aecrl/algos/reinforce/RESULT_TABLES.md (paired CIs printed by server aggregate.py; not stored in JSON)"
SHUF = "server runs ~/aecrl/algos/reinforce/runs/shuffle/*_shuffle1/f*_s*/result.json (25 runs, mean test_best J_mu recomputed 2026-11-28)"
pp = ppo["per_setting"]
learn = [
    dict(algo="REINFORCE", mu=0.5, trained=s["J_mu"], before=s["init_greedy"]["J_mu"], d_before=[3.68, 3.06, 4.31], shuffle=60.601, d_shuffle=[2.09, 1.58, 2.61],
         def_before="selected REINFORCE − same network at init (greedy)", def_shuffle="selected REINFORCE − reward-shuffle run of the same per-fold selected config",
         src=RFS + " summary.init_greedy; " + RT + "; shuffle mean " + SHUF),
    dict(algo="REINFORCE", mu=0.0, trained=s0["J_mu"], before=s0["init_greedy"]["J_mu"], d_before=[2.38, 1.73, 3.03], shuffle=62.271, d_shuffle=[0.59, 0.19, 1.01],
         def_before="vs init greedy (INTEGRATED_RESULTS quotes +2.28 = vs init stochastic)", def_shuffle="as above", src=RFS + "; " + RT),
    dict(algo="PPO", mu=0.5, trained=pp["P1"]["tci"]["mean"], before=float(np.mean(pp["P1"]["init_g"])), d_before=[pp["P1"]["comp"]["init_greedy"]["paired"][k] for k in ("mean", "lo", "hi")],
         shuffle=float(np.mean(pp["P1"]["shuffle"])), shuffle_ref=float(np.mean(pp["P1"]["default"])), d_shuffle=[pp["P1"]["comp"]["shuffle_vs_default"]["paired"][k] for k in ("mean", "lo", "hi")],
         def_before="selected PPO − update-0 policy (greedy)", def_shuffle="PPO with FIXED HP eps0.2,c2 0.01 (normal reward, 62.39) − same HP with shuffled reward (NOT the selected PPO 62.29)",
         src="aecrl/algos/ppo/results_summary.json per_setting.P1 (init_g, shuffle, default, comp)"),
    dict(algo="PPO", mu=0.0, trained=pp["P2"]["tci"]["mean"], before=float(np.mean(pp["P2"]["init_g"])), d_before=[pp["P2"]["comp"]["init_greedy"]["paired"][k] for k in ("mean", "lo", "hi")],
         shuffle=float(np.mean(pp["P2"]["shuffle"])), shuffle_ref=float(np.mean(pp["P2"]["default"])), d_shuffle=[pp["P2"]["comp"]["shuffle_vs_default"]["paired"][k] for k in ("mean", "lo", "hi")],
         def_before="as above", def_shuffle="fixed HP eps0.2,c2 0.01 normal − shuffled", src="results_summary.json per_setting.P2"),
]
for mtag, mul in (("0.50", 0.5), ("0.00", 0.0)):
    m = dd["main_B3_mu" + mtag]; sh = dd["ctl_shuffle_mu" + mtag]
    learn.append(dict(algo="Double DQN", mu=mul, trained=m["seed_ci_Jmu"]["mean"], before=m["init_seed_ci_Jmu"]["mean"], d_before=[m["boot"]["vs_init"][k] for k in ("mean", "lo", "hi")],
                      shuffle=sh["seed_ci_Jmu"]["mean"], d_shuffle=[m["seed_ci_Jmu"]["mean"] - sh["seed_ci_Jmu"]["mean"], None, None],
                      def_before="selected DDQN − initial Q-network (greedy)", def_shuffle="point estimate only (no paired CI stored): main − ctl_shuffle seed means",
                      src="aecrl/algos/ddqn/results.json main_B3_mu%s / ctl_shuffle_mu%s" % (mtag, mtag)))
for r in learn:
    put("learn.%s.mu%s" % (r["algo"], r["mu"]), {k: v for k, v in r.items() if k not in ("src", "algo")}, r["src"], OOF + ", B=3, mu=%s mu*, 5 seeds" % r["mu"],
        status="verified-raw (point) / doc-CI" if r["algo"] == "REINFORCE" else "verified-raw")
dump("fig06_learning_evidence.json", {"setting": OOF + ", B=3, 5 seeds", "rows": learn})


# ------------------------------------------------------------------ learning curves (fig05, fig14)
def agg_curves(runs, xkey, keys):
    out = {}
    for k in keys:
        L_ = max(len(r[k]) for r in runs)
        x, mean, lo, hi, n = [], [], [], [], []
        for i in range(L_):
            v = [r[k][i] for r in runs if i < len(r[k]) and r[k][i] is not None]
            xs = [r[xkey][i] for r in runs if i < len(r[xkey])]
            if len(v) < 5:
                break
            x.append(float(np.mean(xs))); mean.append(float(np.mean(v))); lo.append(float(np.min(v))); hi.append(float(np.max(v))); n.append(len(v))
        out[k] = dict(x=x, mean=mean, min=lo, max=hi, n_runs=n)
    return out


C5 = {"note": "per eval point: mean and min-max over all fold x seed runs of the selected config (25 runs). REINFORCE runs early-stop (patience 10), so later points average only surviving runs (n_runs given; curve cut when <5 runs remain). REINFORCE 'train' = train_J_mu logged on an inner_train subset (216 clips); PPO 'train' = full inner_train (~861).",
      "source": "figure_data/curves_raw.json (server runs/*/curves.json.gz and curve.json, read-only)"}
for mtag in ("mu0.50", "mu0.00"):
    C5["REINFORCE_" + mtag] = agg_curves(cur["reinforce"][mtag]["runs"], "step", ["val_J_mu", "train_J_mu"])
for Pk in ("P1", "P2"):
    C5["PPO_" + Pk] = agg_curves(cur["ppo"][Pk]["runs"], "steps", ["val_J_mu", "train_J_mu", "norm_entropy"])
    C5["PPO_" + Pk + "_200k"] = agg_curves(cur["ppo"][Pk + "_200k"], "steps", ["val_J_mu", "train_J_mu"])
    C5["PPO_" + Pk + "_200k"]["note"] = "diagnostic eps0.2,c2 0.01, 2 seeds x 5 folds = 10 runs"
dump("fig05_curves.json", C5)
put("curve.PPO_200k_last", {Pk: {k: ppo["diag_200k"][Pk][k] for k in ("last_train", "last_val", "best_upd")} for Pk in ("P1", "P2")}, "results_summary.json diag_200k", OOF + ", PPO eps0.2 c2 0.01, 2 seeds, 200k steps")

# ------------------------------------------------------------------ Pareto (fig08)
ext = L(os.path.join(FD, "server_copies/reinforce_results/ext.json"))
sweep = [dict(mu_mult=0.5, J=s["J"], J_mu=s["J_mu"], cost=s["cost_min"], prestop=s["prestop_rate"], vsE15=rows1[0]["vsE15"])]
for k, v in ext.items():
    if k.startswith("pareto|"):
        sweep.append(dict(mu_mult=v["mm"], J=v["J"], J_mu=v["J_mu"], cost=v["cost"], prestop=v["prestop"], vsE15=[v["cmp"]["E15"][q] for q in ("mean", "lo", "hi")]))
sweep.sort(key=lambda d: d["mu_mult"])
put("pareto.REINFORCE_sweep", sweep, "figure_data/server_copies/reinforce_results/ext.json pareto|* + main.json mu0.50", OOF + ", B=3, mu/mu* in {0.1,0.25,0.5,0.75,1.0,1.5}, HP fixed to mu=0.5 selection")
pts = [dict(policy=r["policy"], kind=r["kind"], J=r["J"], cost=r["cost"]) for r in rows1 if not r["policy"].startswith("random")]
pts.append(dict(policy="REINFORCE (μ=0 학습)", kind="RL", J=s0["J"], cost=s0["cost_min"]))
pts.append(dict(policy="PPO (μ=0 학습)", kind="RL", J=pm0["J"], cost=pm0["cost_min"]))
dump("fig08_pareto.json", {"setting": OOF + ", B=3; policies at mu=0.5mu* unless noted", "points": pts, "reinforce_sweep": sweep})

# ------------------------------------------------------------------ Phase 2 reward (A1-A4, P5)
a4 = L("phase2/reward/results/a4_identity.json")
put("A4.rates", a4["rates"], "phase2/reward/results/a4_identity.json rates", P1 + ", REINFORCE & PPO phase-1 selected policies, 5 seeds mean, sd (% of all clips)")
put("A4.attrib", a4["attrib"], "a4_identity.json attrib", P1 + ", dIF/dCR/dEMR vs E15 decomposed by decision group")
put("A4.noise", a4["noise"], "a4_identity.json noise", "share of C2 clips where soft (3-vote mean) agrees")
dump("fig10_prestop.json", {"setting": P1, "rates": a4["rates"], "attrib": a4["attrib"], "source": "phase2/reward/results/a4_identity.json"})
A1 = L("phase2/reward/results/A1_own.json")
gv = lambda v, q: v[q]["mean"] if isinstance(v[q], dict) else v[q]
wg = []
for k, v in A1["configs"].items():
    w = float(k[1:5]); muv = float(k.split("_mu")[1])
    wg.append(dict(w=w, mu_mult=muv, IF=gv(v, "IF"), IF_sd=v["IF"]["sd"], CR=gv(v, "CR"), CR_sd=v["CR"]["sd"], EMR=gv(v, "EMR"), J=gv(v, "J"), J_mu=gv(v, "J_mu"), cost=gv(v, "cost"), identity=gv(v, "identity")))
cmpw = {k: v for k, v in A1["comparisons"].items() if "mu0.50" in k and ("vs_E15" in k or "REINFORCE_p1" in k)}
put("A1.grid", wg, "phase2/reward/results/A1_own.json configs (own early stop, server)", OOF + ", REINFORCE lr1e-3 G4, B=3, 5 seeds, w x mu/mu*")
w06 = [g for g in wg if g["w"] == 0.6 and g["mu_mult"] == 0.5][0]
put("A1.w0.6_mu0.5", w06, "A1_own.json configs['w0.60_b0.00_mu0.50']", P1)
put("A1.w0.6_vs_E15", A1["comparisons"]["w0.60_b0.00_mu0.50_vs_E15"], "A1_own.json comparisons", P1)
put("A1.w0.6_vs_REINFORCE_p1", A1["comparisons"]["w0.60_b0.00_mu0.50_vs_REINFORCE_p1"], "A1_own.json comparisons", P1)
p5 = L("phase2/reward/results/P5_cmp.json")
put("P5.summary", p5["summary"], "phase2/reward/results/P5_cmp.json summary", P1 + ", PPO trained LOCALLY (server reboot) - environment differs from phase-1 PPO", status="verified-raw (exploratory)")
put("P5.PPOw0.6_vs_PPO_p1", p5["cmp"]["PPO w0.6_b0_mu0.5_vs_PPO_phase1(w0.5)"], "P5_cmp.json cmp", P1, status="verified-raw (exploratory)")
dump("fig11_reward_weight.json", {"setting": OOF + ", B=3, REINFORCE, 5 seeds; own early stop", "grid": wg, "E15": {"IF": B["E15 (기존 LLM agent)"]["IF"], "CR": B["E15 (기존 LLM agent)"]["CR"]},
                                   "REINFORCE_p1": {"IF": s["IF"], "CR": s["CR"]}, "comparisons_mu0.5": cmpw})
fig9 = [dict(policy="E15 (LLM agent)", kind="non-RL", **{q: B["E15 (기존 LLM agent)"][q] for q in ("IF", "CR", "EMR", "J", "J_mu")}),
        dict(policy="REINFORCE (w=0.5)", kind="RL", **{q: rows1[0][q] for q in ("IF", "CR", "EMR", "J", "J_mu")}),
        dict(policy="PPO (w=0.5)", kind="RL", **{q: rows1[1][q] for q in ("IF", "CR", "EMR", "J", "J_mu")}),
        dict(policy="REINFORCE w=0.6", kind="RL-variant", **{q: w06[q] for q in ("IF", "CR", "EMR", "J", "J_mu")})]
pv = p5["summary"].get("PPO w0.6_b0_mu0.5")
if pv:
    fig9.append(dict(policy="PPO w=0.6 (로컬 학습)", kind="RL-variant", **{q: gv(pv, q) for q in ("IF", "CR", "EMR", "J", "J_mu")}))
dump("fig09_if_cr_emr.json", {"setting": P1, "rows": fig9, "note": "REINFORCE w=0.6 = A1 server run; PPO w=0.6 = Task-5 local run (exploratory)"})

a1p = L("phase2/reward/results/a1_prestop.json"); put("A1.prestop_precision", a1p, "phase2/reward/results/a1_prestop.json", OOF + " w x mu grid")
a2 = L("phase2/reward/results/a2_headroom.json")
put("A2.headroom", {k: a2[k] for k in ("EM_sparsity_DEP_clipxarm", "oracle_EMR_any_of_identity_DEP", "oracle_EMR_any_of_DEP", "EMR_E15", "P(J-best arm has EM=1 | some arm EM=1)")}, "phase2/reward/results/a2_headroom.json", OOF)
put("A2.auc", a2["predictability_OOF"], "a2_headroom.json predictability_OOF", OOF + " (fold-wise featurizer)")
A2 = L("phase2/reward/results/A2_own.json")
put("A2.grid", {k: {q: gv(v, q) for q in ("IF", "CR", "EMR", "J", "J_mu")} for k, v in A2["configs"].items()}, "phase2/reward/results/A2_own.json configs", P1 + ", beta x w")
A3 = L("phase2/reward/results/A3.json")
put("A3.configs", {k: {q: (v[q]["mean"] if isinstance(v.get(q), dict) else v.get(q)) for q in ("IF", "CR", "EMR", "J", "J_mu")} for k, v in A3["configs"].items()}, "phase2/reward/results/A3.json configs", P1 + ", REINFORCE-Lagrangian lr_dual 0.01, 5 seeds", status="verified-raw (exploratory)")

# ------------------------------------------------------------------ Phase 2 state
ST = L("phase2/state/results/state_summary.json")
order = ["full", "TSP", "TSC", "TS", "SCP", "init", "TP", "full_noise32", "CP", "T", "P", "S1_bge", "S1_bge_rp", "S1_e5", "S1_clapt", "S2_bge", "S2_clapt", "A_only", "TA_nophi", "TA_all", "TA_dsp", "TA_clap", "TA_clap_rp"]
srows = []
for st in order:
    for mtag in ("0.50", "0.00"):
        k = "%s_mu%s" % (st, mtag)
        if k not in ST:
            continue
        v = ST[k]
        srows.append(dict(state=st, mu=float(mtag), dim=v.get("obs_dim"), J_mu=v["J_mu"]["mean"], J_mu_ci=[v["J_mu"]["lo"], v["J_mu"]["hi"]], J=v["J"]["mean"], IF=v["IF"]["mean"], CR=v["CR"]["mean"],
                          d_vs_full=None if st == "full" else [v["vs_ref"][q] for q in ("mean", "lo", "hi")], gen_gap=v.get("gen_gap")))
put("B.states", srows, "phase2/state/results/state_summary.json (vs_ref = paired bootstrap delta vs full)", OOF + ", REINFORCE fold-selected config, 5 seeds")
dump("fig12_state.json", {"setting": OOF + ", B=3, REINFORCE, 5 seeds", "rows": srows,
                          "groups": {"B1": ["TSP", "TSC", "TS", "SCP", "init", "TP", "full_noise32", "CP", "T", "P"], "B2": ["S1_bge", "S1_bge_rp", "S1_e5", "S1_clapt", "S2_bge", "S2_clapt"], "B3": ["A_only", "TA_nophi", "TA_all", "TA_dsp", "TA_clap", "TA_clap_rp"]}})
PS = L("phase2/state/results/prestop_state.json")
put("B.prestop_P0_P1", {k: PS[k] for k in ("full_mu0.50", "TA_all_mu0.50", "TA_nophi_mu0.50", "A_only_mu0.50")}, "phase2/state/results/prestop_state.json", P1 + " (P0=full text state, P1=TA_all text+audio)")

# ------------------------------------------------------------------ Phase 2 sequential (C1-C3)
c1 = L("phase2/sequential/results/c1_main.json")
put("C1.direct_mlp", {k: c1["methods"]["direct_mlp"][k] for k in ("J", "J_mu", "cost", "tci", "identity_rate")}, "phase2/sequential/results/c1_main.json methods.direct_mlp", P1)
for alg in ("REINFORCE", "PPO"):
    cc = c1["cmp"][alg]
    for tgt in ("direct_mlp", "oneshot_ridge", "E15"):
        if tgt in cc:
            put("C1.%s_minus_%s" % (alg, tgt), [cc[tgt]["mean"], cc[tgt]["lo"], cc[tgt]["hi"], cc[tgt].get("p_holm")], "c1_main.json cmp.%s.%s" % (alg, tgt), P1, note="[mean, lo, hi, p_Holm]")
c2 = L("phase2/sequential/results/c2_horizon.json")
put("C2.rl", c2["rl"], "phase2/sequential/results/c2_horizon.json rl", OOF + ", mu=0.5mu*, B in {1,2,3}")
put("C2.budget", c2["budget"], "c2_horizon.json budget", OOF + ", paired delta between budgets")
bud = []
for pol, keys in (("REINFORCE", [("reinforce_B%d" % b, b) for b in (1, 2, 3)]), ("PPO", [("ppo_B%d" % b, b) for b in (1, 3)])):
    for k, b in keys:
        v = c2["rl"][k]; bud.append(dict(policy=pol, kind="RL", B=b, J_mu=v["J_mu"], call2=v["call2"], n_arms=v["n_arms"], d_adapt=[v["d_adapt"][q] for q in ("mean", "lo", "hi")]))
for pol in ("dp_plugin", "myopic_ridge", "oneshot_ridge", "rule_cascade"):
    for b in (1, 2, 3):
        k = "%s_B%d" % (pol, b)
        if k in c2["nonrl"]:
            v = c2["nonrl"][k]; bud.append(dict(policy=pol, kind="non-RL", B=b, J_mu=v["J_mu"], call2=v.get("call2"), n_arms=v.get("n_arms")))
dump("fig15_budget.json", {"setting": OOF + ", mu=0.5mu*", "rows": bud, "budget_deltas": c2["budget"], "source": "phase2/sequential/results/c2_horizon.json"})
c3 = L("phase2/sequential/results/c3_diversity.json")
put("C3.headroom", c3["headroom"], "phase2/sequential/results/c3_diversity.json headroom", "RL-dev 1,347, naive (maj->maj) vs crossfit (v1 select -> v23 eval)")
put("C3.functional", c3["noise"]["functional"], "c3_diversity.json noise.functional", "variance decomposition of clip-level soft-J differences")

# ------------------------------------------------------------------ Phase 2 generalization (D1-D4)
G = L("phase2/generalization/results/summary.json")


def drow(r):
    g = lambda k: [r[k]["mean"], r[k]["lo"], r[k]["hi"]] if isinstance(r.get(k), dict) else r.get(k)
    return dict(oof_J_mu=g("oof_J_mu"), oof_J=g("oof_J"), train_J_mu=g("train_J_mu"), val_J_mu=g("val_J_mu"), gap_train_oof=g("gap_train_oof"), n_distinct=r.get("n_distinct"))


D1 = {m: {k: drow(v) for k, v in G["D1_mu%s" % m]["rows"].items()} for m in ("0.5", "0.0")}
D2 = {m: {k: drow(v) for k, v in G["D2_mu%s" % m]["rows"].items()} for m in ("0.5", "0.0")}
D3 = {k: drow(v) for k, v in G["D3"]["rows"].items()}
put("D1", {"rows": D1, "cmp": {m: G["D1_mu%s" % m]["cmp"] for m in ("0.5", "0.0")}, "trend": {m: G["D1_mu%s" % m]["trend"] for m in ("0.5", "0.0")}}, "phase2/generalization/results/summary.json D1_*", OOF + ", REINFORCE, nested stratified inner_train subsets, 5 seeds")
put("D2", {"rows": D2, "cmp": {m: G["D2_mu%s" % m]["cmp"] for m in ("0.5", "0.0")}}, "generalization/results/summary.json D2_*", OOF)
put("D3", {"rows": D3, "cmp": G["D3"]["cmp"], "nested": G["D3_nested"], "es": G["D3_es"]}, "generalization/results/summary.json D3*", P1)
NZ = L("phase2/generalization/results/noise.json")
put("D4.noise", NZ, "phase2/generalization/results/noise.json", P1 + " (J-point SDs)")
dump("fig13_datasize.json", {"setting": OOF + ", REINFORCE, 5 seeds", "D1": D1, "cmp": {m: G["D1_mu%s" % m]["cmp"] for m in ("0.5", "0.0")}})
dump("fig14_gap.json", {"setting": OOF + ", REINFORCE (D2 capacity, D3 regularisation) + PPO 200k diagnostic", "D2": D2, "D3": D3, "PPO_200k": {Pk: ppo["diag_200k"][Pk] for Pk in ("P1", "P2")}})

# ------------------------------------------------------------------ SeqEnv audit + pilot
AU = L("phase2/seqenv/audit/summary.json"); TI = L("phase2/seqenv/audit/tiers_summary.json")
put("audit.files", AU["files"], "phase2/seqenv/audit/summary.json files", "newarch outputs work/**/*.wav")
ev = AU["transitions"]["evidence"]
put("audit.transitions", {"step_files": AU["transitions"]["step_files_as_transitions"], "consistent": AU["transitions"]["valid"], "strong": ev["trace+bitwise"] + ev["trace+shape"] + ev["bitwise"],
                          "strong_trace": ev["trace+bitwise"] + ev["trace+shape"], "strong_bitwise_only": ev["bitwise"], "none": AU["transitions"]["none"]}, "audit/summary.json transitions.evidence", "strong = trace(+bitwise/shape) or bitwise")
put("audit.episodes", AU["episodes"], "audit/summary.json episodes", "work dirs")
put("audit.strong_chains", {"ge1": [1320, 280, 112], "ge2": [368, 85, 31], "ge3": [99, 26, 9]}, "phase2/seqenv/TRAJECTORY_AUDIT.md 3.2 (not stored in summary.json)", "[episodes, distinct clips, RL-dev clips], strong connection from original input",
    status="doc-only; approx re-derived", note="independent recompute from server audit/episodes.jsonl with a simplified prefix rule gives ge2 = 366-372 ep / 83-84 clips / 31-32 RL-dev, ge3 = 90 / 19 / 8; doc values (audit_summary.py) used as official")
put("audit.tiers", {k: TI[k] for k in ("n", "tier", "tier_rl_dev", "tier_rl_test", "unique_outputs", "dup_output_transitions")}, "phase2/seqenv/audit/tiers_summary.json", "A=link+args+reward, B=link+args, C=link+kind, D=path/shape only")

nodes = [json.loads(l) for l in open(P("phase2/seqenv/pilot/nodes_all.jsonl"), encoding="utf8")]
T = collections.defaultdict(dict)
for n in nodes:
    T[n["clip_id"]][n["node"]] = n
children = collections.defaultdict(list)
for n in nodes:
    if n["parent_node"] is not None and n["node"] != "S1r" and n["parent_node"] != "S0":
        children[(n["clip_id"], n["parent_node"])].append(n)
bp = [k for k, v in children.items() if len(v) >= 2]
diff = sum(1 for k in bp if len({c["state_id"] for c in children[k]}) > 1)
put("pilot.counts", {"clips": len(T), "nodes": len(nodes), "transitions": sum(1 for n in nodes if n["depth"] >= 1), "branch_points": len(bp), "branch_points_outputs_differ": diff,
                     "depth2_clips": sum(1 for c in T if "S1.RR.RR" in T[c]), "S1r_clips": sum(1 for c in T if "S1r" in T[c]),
                     "categories": dict(collections.Counter(T[c]["S0"]["category"] for c in T)), "start_hash_ok": sum(1 for n in nodes if n["depth"] >= 1 and n["start_hash_matches_parent"])},
    "phase2/seqenv/pilot/nodes_all.jsonl (recounted)", "SeqEditEnv pilot, RL-dev random 120 clips", note="branch point = node (S1 or S2) with 2 executed child actions (RR and RV)")

GF = L("phase2/seqenv/results_gates_final.json"); HF = L("phase2/seqenv/results_headroom_final.json")
RS = L("phase2/seqenv/results_rescore_exploratory.json"); JR = L("phase2/seqenv/results_judge_retest.json"); P2P = L("phase2/seqenv/results_p2_prestop.json")
TD1 = L(os.path.join(FD, "server_copies/seqenv_analysis_results/tree_d1.json")); TD2 = L(os.path.join(FD, "server_copies/seqenv_analysis_results/tree_d2.json"))
put("gate.F4", GF["F4"], "phase2/seqenv/results_gates_final.json F4", "120 clips, original re-scored vs table.npz identity")
put("gate.official", GF["gates"], "phase2/seqenv/results_gates_final.json gates (owner, prereg gates.py)", "120 clips (G4: 60 depth-2 clips), mu=0.5mu* (5.09 pts/min), v1 select -> v23 eval, Holm over G1-G5")
put("gate.helper_d1", TD1["gates"], "figure_data/server_copies/seqenv_analysis_results/tree_d1.json gates (helper, max_depth=1)", "120 clips, only depth-1 repair nodes (S1.RR, S1.RV); G4 = 0 by construction", status="verified-raw (alternative calc)")
put("gate.helper_d2", TD2["gates"], "server_copies/seqenv_analysis_results/tree_d2.json gates (helper, depth-2 subset)", "60 depth-2 clips only", status="verified-raw (alternative calc)")
put("gate.helper_g1_all", L(os.path.join(FD, "server_copies/seqenv_analysis_results/g1_all120.json")), "server_copies/seqenv_analysis_results/g1_all120.json", "helper G1 over all depths, 3 tie rules (60% of clips have tied v1 maxima)", status="verified-raw (alternative calc)")
put("gate.exploratory_rescore", {"G1prime_depth1": RS["G1_exploratory_depth1_independent_crossfit"], "G2prime": RS["G2_exploratory_independent_crossfit"], "RV_RR_agreement": RS["RV_vs_RR_preference_agreement_P0_vs_AB"],
                                 "reliability_soft": RS["reliability_soft"], "action_differences_soft": RS["action_differences_soft"]},
    "phase2/seqenv/results_rescore_exploratory.json", "POST-HOC exploratory: 2 extra independent judge passes on 373 STOP outputs; select on original pass, evaluate on mean of A,B", status="verified-raw (exploratory, not prereg)")
put("pilot.fixed_policies", HF["RQ6_fixed_policies"], "phase2/seqenv/results_headroom_final.json RQ6_fixed_policies", "same 120 clips except 2-step paths (60 depth-2 clips); U = V(v23) - mu_pts * router minutes")
put("pilot.mean_V_maj", HF["mean_V_maj"], "results_headroom_final.json mean_V_maj", "STOP-here outputs, majority V, no cost")
put("pilot.edges", HF["edges"], "results_headroom_final.json edges", "child - parent, majority")
put("pilot.RQ", {k: HF[k] for k in ("RQ1", "RQ2", "RQ3", "RQ4")}, "results_headroom_final.json", "120 clips")
put("pilot.cost_minutes", HF["cost_minutes"], "results_headroom_final.json cost_minutes", "mean router wall minutes per path")
put("pilot.P2_prestop", P2P, "phase2/seqenv/results_p2_prestop.json", "120 clips, keep/UNDO decision after first edit")
put("noise.judge_retest_smoke43", JR, "phase2/seqenv/results_judge_retest.json", "43 smoke STOP outputs re-scored, same judge config, different call batch")
put("noise.run_rerun_S1r", {"maj_abs_diff (headroom.py)": HF["RQ2"]["rerun_reference_abs_diff_S1r_vs_S1"], "soft_abs_diff (gates.py)": GF["run_variance_S1r_minus_S1"]["mean_abs"], "frac_same_output": GF["run_variance_S1r_minus_S1"]["frac_same_hash"], "n": 15},
    "results_headroom_final.json RQ2 / results_gates_final.json run_variance_S1r_minus_S1", "15 smoke clips, same-config INITIAL_RETRY vs S1", note="8.6 (majority V) is the value quoted in reports; 7.31 is the same comparison on soft V")
TH = {"G1": 2.0, "G2": 1.0, "G3": 0.5, "G4": 0.5, "G5": 0.5}
gates_fig = []
for g in ("G1", "G2", "G3", "G4", "G5"):
    v = GF["gates"][g]; gates_fig.append(dict(gate=g, mean=v["mean"], lo=v["lo"], hi=v["hi"], n=v["n"], p_holm=v["p_holm"], threshold=TH[g], metric=v["metric"], passed=v["pass"]))
dump("fig17_gates.json", {"setting": "SeqEditEnv pilot, 120 RL-dev clips (G4: 60), mu=0.5mu*, v1->v23 crossfit, clip-stratified bootstrap 10k, Holm", "gates": gates_fig,
                          "exploratory_rescore": {"G1prime": RS["G1_exploratory_depth1_independent_crossfit"], "G2prime": RS["G2_exploratory_independent_crossfit"]},
                          "helper_alt": {"G1_depth1_only": TD1["gates"]["G1"], "G4_depth1_tree": TD1["gates"]["G4"], "G4_depth2_subset": TD2["gates"]["G4"]},
                          "source": "phase2/seqenv/results_gates_final.json; results_rescore_exploratory.json; server_copies/seqenv_analysis_results"})
put("abc.d1_gains", TD1["gains"], "server_copies/seqenv_analysis_results/tree_d1.json gains", "120 clips, 1 follow-up decision, U(v23)", status="verified-raw (exploratory)")
put("abc.d2_gains", TD2["gains"], "server_copies/seqenv_analysis_results/tree_d2.json gains", "60 clips, 2 follow-up decisions", status="verified-raw (exploratory)")
put("abc.d1_policies", {k: v["mean"] for k, v in TD1["policies"].items()}, "tree_d1.json policies", "120 clips", status="verified-raw (exploratory)")
put("abc.d2_policies", {k: v["mean"] for k, v in TD2["policies"].items()}, "tree_d2.json policies", "60 clips", status="verified-raw (exploratory)")
dump("fig18_abc.json", {"setting": "SeqEditEnv cached tree, helper analysis (exploratory; gates failed), dU v23, clip-stratified bootstrap", "d1": TD1["gains"], "d2": TD2["gains"],
                        "source": "figure_data/server_copies/seqenv_analysis_results/tree_d{1,2}.json"})
dump("fig19_noise.json", {"setting": "SeqEditEnv pilot (V = 0.5 IF + 0.5 CR, x100)", "items": [
    dict(label="행동 차이 |RV−RR|\n(S1, 다수결)", value=HF["RQ2"]["abs_diff_mean"], n=HF["RQ2"]["n"], kind="action", src="results_headroom_final.json RQ2.abs_diff_mean"),
    dict(label="같은 설정 재실행\n|S1r−S1| (다수결)", value=HF["RQ2"]["rerun_reference_abs_diff_S1r_vs_S1"], n=HF["RQ2"]["n_rerun"], kind="run", src="results_headroom_final.json RQ2"),
    dict(label="judge 재채점 |Δ|\n(다수결, smoke 43)", value=JR["maj"]["mean_abs_diff"], n=JR["maj"]["n"], kind="judge", src="results_judge_retest.json maj"),
    dict(label="행동 차이 |RV−RR|\n(soft, 단일 pass)", value=RS["action_differences_soft"]["RV-RR"]["mean_abs_single"], n=120, kind="action", src="results_rescore_exploratory.json", exploratory=True),
    dict(label="행동 차이 |RV−RR|\n(soft, 3 pass 평균)", value=RS["action_differences_soft"]["RV-RR"]["mean_abs_averaged"], n=120, kind="action", src="results_rescore_exploratory.json", exploratory=True),
    dict(label="judge 재채점 |Δ|\n원본 S0 (soft)", value=RS["reliability_soft"]["S0"]["P0-A"]["mean_abs"], n=120, kind="judge", src="results_rescore_exploratory.json P0-A", exploratory=True),
    dict(label="judge 재채점 |Δ|\n편집 S1 (soft)", value=RS["reliability_soft"]["S1"]["P0-A"]["mean_abs"], n=120, kind="judge", src="results_rescore_exploratory.json P0-A", exploratory=True)]})

# ------------------------------------------------------------------ tree example (fig16)
deep = [c for c in T if "S1.RR.RR" in T[c]]


def Vm(n):
    return 100 * (0.5 * n["IF"] + 0.5 * n["CR"]) if n.get("IF") is not None and n.get("CR") is not None else np.nan


feat = []
for c in deep:
    t = T[c]; d1 = Vm(t["S1"]) - Vm(t["S0"]); best = np.nanmax([Vm(t[k]) for k in t if k.startswith("S1") and k != "S1r"]) - Vm(t["S1"])
    if np.isfinite(d1) and np.isfinite(best):
        feat.append((c, d1, best))
n_excl = len(deep) - len(feat)
d1s = np.array([f[1] for f in feat]); bs = np.array([f[2] for f in feat])
rk = lambda a: np.argsort(np.argsort(a, kind="stable"), kind="stable") / (len(a) - 1)
q1, q2 = rk(d1s), rk(bs)
score = np.abs(q1 - 0.5) + np.abs(q2 - 0.5)
pick = None
for i in np.argsort(score, kind="stable"):
    if all(T[feat[i][0]][k].get("IF") is not None and T[feat[i][0]][k].get("CR") is not None for k in T[feat[i][0]]):
        pick = int(i); break
c = feat[pick][0]; t = T[c]
tree = {"clip_id": c, "category": t["S0"]["category"], "collection": t["S0"]["collection"], "instruction": t["S0"]["instruction"],
        "selection_rule": "among the 60 depth-2 clips: closest to the median on both (a) S1-S0 majority V and (b) best-descendant - S1 majority V (sum of |percentile-0.5|); first with all nodes scored. Deterministic, chosen before looking at the picture.",
        "selection_stats": {"S1_minus_S0": float(feat[pick][1]), "median_S1_minus_S0": float(np.median(d1s)), "best_minus_S1": float(feat[pick][2]), "median_best_minus_S1": float(np.median(bs)),
                            "percentiles": [float(q1[pick]), float(q2[pick])], "n_candidates": len(feat), "n_excluded_missing_rubric": n_excl},
        "mu_pts_per_min": 100 * 0.5 * mu["mu_star"], "nodes": []}
for k, n in sorted(t.items(), key=lambda kv: (kv[1]["depth"], kv[0])):
    rc_ = n.get("reward_components") or {}
    vv = lambda q: 100 * (0.5 * rc_["IF_" + q] + 0.5 * rc_["CR_" + q]) if rc_.get("IF_" + q) is not None and rc_.get("CR_" + q) is not None else None
    tools = n.get("tools") or []
    tree["nodes"].append(dict(node=k, parent=n["parent_node"], depth=n["depth"], action=n["action"], V_maj=Vm(n), IF=100 * n["IF"], CR=100 * n["CR"], EM=n.get("EM"),
                              V_v1=vv("v1"), V_v23=vv("v23"), edge_s=(n.get("execution_time_s") or {}).get("edge"), path_s=(n.get("execution_time_s") or {}).get("path"),
                              changed=n.get("changed"), tools=[x if isinstance(x, str) else str(x.get("tool", x.get("name", "?"))) for x in tools][:6], state_id=n["state_id"][:8], stop_hash=n["stop_output_hash"][:8], collection=n["collection"]))
dump("fig16_tree.json", tree)
put("pilot.example_tree_clip", {"clip_id": c, "category": tree["category"], "rule": tree["selection_rule"], "stats": tree["selection_stats"]}, "phase2/seqenv/pilot/nodes_all.jsonl", "fig16")

# C' rows (RL on cached tree) are printed by make_reports.py from rl_d*.json per-clip values; not stored as a gains entry.
CPRIME = {"source": "phase2/seqenv/analysis/SUMMARY_SECTIONS.md appendix (make_reports.py from rl_d1/rl_d2.json; fold seed 0, 3 seeds)", "status": "doc (auto-generated from raw)",
          "d1": {"REINFORCE (S1 start) - P4": [0.14, -1.37, 1.70], "PPO (S1 start) - P4": [-1.14, -3.06, 0.84], "REINFORCE (S0 start) - P4": [1.30, -0.68, 3.34], "PPO (S0 start) - P4": [-0.18, -2.37, 1.98]},
          "d2": {"REINFORCE (S1 start) - P4": [-0.51, -3.46, 2.12], "PPO (S1 start) - P4": [-1.23, -4.45, 1.67], "REINFORCE B2 (S0 start) - P4": [1.98, -1.21, 5.10], "PPO B2 (S0 start) - P4": [0.65, -2.33, 3.52]}}
RLD1 = L(os.path.join(FD, "server_copies/seqenv_analysis_results/rl_d1.json")); RLD2 = L(os.path.join(FD, "server_copies/seqenv_analysis_results/rl_d2.json"))
CPRIME["raw_U_check"] = {"d1": {k: v["mean"]["U"] for k, v in RLD1["conditions"].items()}, "d2": {k: v["mean"]["U"] for k, v in RLD2["conditions"].items()},
                         "P0_d1": RLD1["P0"]["mean"]["U"] if isinstance(RLD1.get("P0"), dict) and "mean" in RLD1["P0"] else None}
put("abc.Cprime_RL", CPRIME, CPRIME["source"], "SeqEditEnv cached tree, helper RL (exploratory)", status=CPRIME["status"])
dump("fig18_cprime.json", CPRIME)

dump("numbers.json", N)
print("numbers:", len(N))
