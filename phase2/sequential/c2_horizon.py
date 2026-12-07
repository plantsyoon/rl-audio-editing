# -*- coding: utf-8 -*-
"""C2: horizon / budget B in {1,2,3} at mu=0.5mu*. Episode statistics + value of intermediate observations.
Open-loop truncation (RL only; trajectories from reeval.py): keep the policy's FIRST action; if it is CALL_k,
submit k right after (no use of phi_k, no further calls). Delta_adapt = U(policy) - U(open-loop) isolates what
the policy gains by reacting to intermediate observations (same x-dependent first decision).
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np  # noqa: E402

from rl.data import DEP, Table, per_clip_J  # noqa: E402
from rl.stats import holm, paired_bootstrap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
tab = Table(); K = 3
dev = np.array(sorted(tab.idx(tab.split_ids("dev")).tolist()))
cols = tab.arm_cols(DEP)
mu = 0.5 * tab.mu_star
C = tab.cost["tool"]
strata = tab.meta_complexity[dev]


def U(rows, ch, cost):
    return per_clip_J(tab, rows, ch) - 100 * mu * cost


def sort_by_row(*arrs):
    o = np.argsort(arrs[0]); return [np.asarray(a)[o] for a in arrs]


def traj_stats(seeds):
    """seeds: list of episode lists with acts. -> stats + per-clip utilities (seed mean) for full and open-loop."""
    S = dict(len=[], n_arms=[], call2=[], prestop=[], revert=[], switch=[]); Uf, Uo, Ucond = [], [], []
    for eps in seeds:
        rows = np.array([e["row"] for e in eps]); ch = np.array([e["choice"] for e in eps]); cost = np.array([e["cost"] for e in eps])
        acts = [e["acts"] for e in eps]
        first = np.array([a[0] for a in acts])
        ncall = np.array([sum(x < K for x in a) for a in acts])
        S["len"].append(np.mean([len(a) for a in acts])); S["n_arms"].append(ncall.mean()); S["call2"].append((ncall >= 2).mean())
        S["prestop"].append((first == K).mean())
        called = first < K
        S["revert"].append(((ch == 0) & called).sum() / max(called.sum(), 1))
        S["switch"].append(np.mean([(c != cols[f]) and c != 0 for f, c in zip(first[called], ch[called])]) if called.any() else 0.0)
        ch_o = np.where(called, np.array(cols)[np.minimum(first, K - 1)], 0)
        cost_o = np.where(called, C[rows, ch_o], 0.0)
        r, a1, a2, a3, a4 = sort_by_row(rows, ch, cost, ch_o, cost_o)
        Uf.append(U(r, a1, a2)); Uo.append(U(r, a3, a4)); Ucond.append(sort_by_row(rows, called)[1])
    st = {k: float(np.mean(v)) for k, v in S.items()}
    uf, uo = np.mean(Uf, 0), np.mean(Uo, 0); cmask = np.mean(Ucond, 0) > 0.5
    st["J_mu"], st["J_mu_openloop"] = float(uf.mean()), float(uo.mean())
    st["cond_gain_after_first_call"] = float((uf - uo)[cmask].mean()) if cmask.any() else None
    return st, uf, uo


out = {}; L = ["## C2 결과 표 (μ=0.5μ*, OOF n=1,347)", "",
               "| 정책 | B | J_μ | 평균 길이 | 평균 arm 실행 | P(CALL≥2) | 사전 정지 | CALL 뒤 identity 복귀 | 첫 arm과 다른 arm 제출 | open-loop J_μ | Δ_adapt = 전체 − open-loop [95% CI] | 첫 CALL 뒤 조건부 개선 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
pv = []
for algo in ("reinforce", "ppo"):
    for B in (1, 2, 3):
        f = os.path.join(HERE, "runs/reeval/%s_B%d_mu0.50.json" % (algo, B))
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        st, uf, uo = traj_stats(list(d["seeds"].values()))
        st["d_adapt"] = paired_bootstrap(uf, uo, strata, 10000, 0); pv.append(st["d_adapt"]["p_two"])
        out["%s_B%d" % (algo, B)] = st
        c = st["d_adapt"]
        L.append("| %s | %d | %.2f | %.2f | %.2f | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.2f | %+.2f [%+.2f, %+.2f] | %s |" % (
            algo.upper() if algo == "ppo" else "REINFORCE", B, st["J_mu"], st["len"], st["n_arms"], 100 * st["call2"], 100 * st["prestop"],
            100 * st["revert"], 100 * st["switch"], st["J_mu_openloop"], c["mean"], c["lo"], c["hi"],
            "%+.2f" % st["cond_gain_after_first_call"] if st["cond_gain_after_first_call"] is not None else "—"))
adj = holm(pv) if pv else []
for k, p in zip([k for k in out], adj):
    out[k]["d_adapt"]["p_holm"] = float(p)

# non-RL policies: executed sets only (no action order) -> episode stats from executed + prestop
L += ["", "| 비RL 정책 | B | J_μ | 평균 길이 | 평균 arm 실행 | P(CALL≥2) | 사전 정지 | 실행 후 identity 제출 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
nr = {}
for B in (1, 2, 3):
    bf = os.path.join(HERE, "runs/base/base_B%d_mu0.50.json" % B)
    src = {}
    if os.path.exists(bf):
        for n, r in json.load(open(bf)).items():
            src[n] = [r]
    tag = {3: "main", 1: "B1", 2: "B2"}[B]
    for fam in ("oneshot", "myopic"):
        for m in ("ridge", "lgbm", "mlp"):
            fs = sorted(glob.glob(os.path.join(HERE, "runs", tag, "%s_%s_s*.json" % (fam, m))))
            if fs:
                src["%s_%s" % (fam, m)] = [json.load(open(x)) for x in fs]
    for n, rs in src.items():
        ex = np.array([np.array(r["executed"]).sum(1) for r in rs]); ch = np.array([r["choice"] for r in rs])
        us = [U(*sort_by_row(r["rows"], r["choice"], r["cost"])) for r in rs]
        pre = np.array([r["prestop"] for r in rs])
        st = dict(J_mu=float(np.mean(us, 0).mean()), len=float(np.mean([np.mean(r["len"]) for r in rs])), n_arms=float(ex.mean()),
                  call2=float((ex >= 2).mean()), prestop=float(pre.mean()), revert=float(((ch == 0) & (ex > 0)).sum() / max((ex > 0).sum(), 1)))
        nr["%s_B%d" % (n, B)] = st; nr["%s_B%d" % (n, B)]["_u"] = np.mean(us, 0)
        L.append("| %s | %d | %.2f | %.2f | %.2f | %.1f%% | %.1f%% | %.1f%% |" % (n, B, st["J_mu"], st["len"], st["n_arms"], 100 * st["call2"], 100 * st["prestop"], 100 * st["revert"]))

# budget effect within each method: B3 - B1, B2 - B1 (paired)
L += ["", "### 예산 효과 (같은 정책 계열, paired bootstrap)", "", "| 정책 | B2 − B1 | B3 − B1 | B3 − B2 |", "|---|---|---|---|"]
uall = {}
for algo in ("reinforce", "ppo"):
    for B in (1, 2, 3):
        f = os.path.join(HERE, "runs/reeval/%s_B%d_mu0.50.json" % (algo, B))
        if os.path.exists(f):
            uall["%s_B%d" % (algo, B)] = traj_stats(list(json.load(open(f))["seeds"].values()))[1]
for k, v in nr.items():
    uall[k] = v.pop("_u")
fams = sorted(set(k.rsplit("_B", 1)[0] for k in uall))
bud = {}
for fm in fams:
    cell = []
    for a, b in ((2, 1), (3, 1), (3, 2)):
        ka, kb = "%s_B%d" % (fm, a), "%s_B%d" % (fm, b)
        if ka in uall and kb in uall:
            c = paired_bootstrap(uall[ka], uall[kb], strata, 10000, 0); bud["%s:%s-%s" % (fm, a, b)] = c
            cell.append("%+.2f [%+.2f, %+.2f]" % (c["mean"], c["lo"], c["hi"]))
        else:
            cell.append("—")
    L.append("| %s | %s |" % (fm, " | ".join(cell)))
# observation-using vs initial-state-only at each B
L += ["", "### 중간 관측 사용 vs 초기 상태만 (각 B에서, paired bootstrap)", "", "| B | 비교 | Δ [95% CI] |", "|---:|---|---|"]
obs_cmp = {}
for B in (1, 2, 3):
    for a, b in (("reinforce", "oneshot_ridge"), ("reinforce", "prestop_x+E15"), ("myopic_ridge", "oneshot_ridge"), ("myopic_lgbm", "oneshot_lgbm"),
                 ("rule_cascade", "prestop_x+E15"), ("dp_plugin", "oneshot_ridge"), ("ppo", "oneshot_ridge")):
        ka, kb = "%s_B%d" % (a, B), "%s_B%d" % (b, B)
        if ka in uall and kb in uall:
            c = paired_bootstrap(uall[ka], uall[kb], strata, 10000, 0); obs_cmp["%s-%s_B%d" % (a, b, B)] = c
            L.append("| %d | %s − %s | %+.2f [%+.2f, %+.2f] |" % (B, a, b, c["mean"], c["lo"], c["hi"]))
json.dump(dict(rl=out, nonrl=nr, budget=bud, obs_vs_init=obs_cmp), open(os.path.join(HERE, "results/c2_horizon.json"), "w"), indent=1, default=float)
open(os.path.join(HERE, "results/c2_horizon.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
