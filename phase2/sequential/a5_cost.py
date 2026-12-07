# -*- coding: utf-8 -*-
"""A5: validate the NNLS tool-count cost model against recorded wall-clock, and re-rank the main policies
under each cost definition (needs per-clip executed sets: runs/base/*.json, runs/reeval/*.json, runs/main/*.json).
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

from rl.data import DEP, Table, per_clip_J  # noqa: E402
from rl.stats import holm, paired_bootstrap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
tab = Table()
dev = np.array(sorted(tab.idx(tab.split_ids("dev")).tolist()))
cols = tab.arm_cols(DEP)
units = tab.units
out = {}

# ---------- 1. model vs wall on (clip, arm) cells of RL-dev, deployable arms ----------
rows, arms_, Xc, ct, cw, hit = [], [], [], [], [], []
for k, c in enumerate(cols):
    ok = np.isfinite(tab.wall[dev, c]) & tab.f["has_timing"][dev, c].astype(bool)
    rows += dev[ok].tolist(); arms_ += [DEP[k]] * ok.sum()
    Xc.append(tab.cnt[dev[ok], c]); ct.append(tab.cost["tool"][dev[ok], c]); cw.append(tab.cost["wall"][dev[ok], c])
    hit.append(tab.sam_cache_hits[dev[ok], c] > 0)
Xc = np.concatenate(Xc).astype(float); ct = np.concatenate(ct); cw = np.concatenate(cw); hit = np.concatenate(hit); arms_ = np.array(arms_)
res = cw - ct


def r2(y, yh):
    return float(1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum())


fit = dict(n=int(len(cw)), r2_all=r2(cw, ct), r2_cache_miss=r2(cw[~hit], ct[~hit]), r2_cache_hit=r2(cw[hit], ct[hit]) if hit.any() else None,
           pearson=float(np.corrcoef(cw, ct)[0, 1]), spearman=float(st.spearmanr(cw, ct)[0]),
           frac_cache_hit=float(hit.mean()),
           resid_min=dict(mean=float(res.mean()), sd=float(res.std()), q=dict(zip(["p5", "p25", "p50", "p75", "p95"], map(float, np.quantile(res, [.05, .25, .5, .75, .95])))),
                          mae=float(np.abs(res).mean())),
           wall_mean=float(cw.mean()), tool_mean=float(ct.mean()))
fit["per_arm"] = {a: dict(wall=float(cw[arms_ == a].mean()), tool=float(ct[arms_ == a].mean()), bias=float(res[arms_ == a].mean()),
                          mae=float(np.abs(res[arms_ == a]).mean()), r2=r2(cw[arms_ == a], ct[arms_ == a])) for a in DEP}
# per-tool: count usage, unit price, residual association
price = tab.mu["t_unit_sec"]
fit["per_tool"] = {u: dict(price_sec=float(price[u]), mean_count=float(Xc[:, j].mean()), frac_used=float((Xc[:, j] > 0).mean()),
                           corr_resid=float(np.corrcoef(Xc[:, j], res)[0, 1]) if Xc[:, j].std() > 0 else None)
                   for j, u in enumerate(units)}
# unconstrained OLS with intercept (diagnostic: what do zero-priced units cost?), seconds
D = np.concatenate([np.ones((len(cw), 1)), Xc], 1)
used = [0] + [j + 1 for j in range(Xc.shape[1]) if Xc[:, j].std() > 0]
beta, *_ = np.linalg.lstsq(D[:, used][~hit], 60 * cw[~hit], rcond=None)
names = ["intercept"] + list(units)
yh = D[:, used] @ beta
# bootstrap CI for OLS coefficients (cache-miss cells)
rng = np.random.RandomState(0); Dm, ym = D[:, used][~hit], 60 * cw[~hit]; B = []
for _ in range(500):
    ix = rng.randint(0, len(ym), len(ym)); B.append(np.linalg.lstsq(Dm[ix], ym[ix], rcond=None)[0])
B = np.array(B)
fit["ols_intercept_sec"] = {names[u]: dict(coef=float(b), lo=float(np.quantile(B[:, n], .025)), hi=float(np.quantile(B[:, n], .975)))
                            for n, (u, b) in enumerate(zip(used, beta))}
fit["ols_r2_cache_miss_min"] = r2(cw[~hit], yh[~hit] / 60)
out["fit"] = fit


# ---------- 2. re-ranking policies under cost definitions ----------
def recs():
    P = {}
    b = os.path.join(HERE, "runs/base/base_B3_mu0.50.json")
    if os.path.exists(b):
        for n, r in json.load(open(b)).items():
            P[n] = [(r["rows"], r["choice"], r["executed"])]
    for algo in ("reinforce", "ppo"):
        f = os.path.join(HERE, "runs/reeval/%s_B3_mu0.50.json" % algo)
        if os.path.exists(f):
            d = json.load(open(f))
            P[algo.upper() if algo == "ppo" else "REINFORCE"] = [([e["row"] for e in v], [e["choice"] for e in v], [e["executed"] for e in v]) for v in d["seeds"].values()]
    for fam in ("oneshot", "myopic"):
        for m in ("ridge", "lgbm", "mlp"):
            fs = sorted(glob.glob(os.path.join(HERE, "runs/main/%s_%s_s*.json" % (fam, m))))
            if fs:
                P["%s_%s" % (fam, m)] = [(r["rows"], r["choice"], r["executed"]) for r in map(lambda f: json.load(open(f)), fs)]
    return P


shared_min = max(0.0, fit["ols_intercept_sec"]["intercept"]["coef"]) / 60.0   # per-clip fixed overhead estimate (minutes)
uses_x = lambda n: n not in ("identity", "E15")
defs = {"tool (주 설정, μ=0.5μ*)": ("tool", 0.5 * tab.mu_star, False),
        "wall, 같은 μ (0.5μ*_tool)": ("wall", 0.5 * tab.mu_star, False),
        "wall, μ=0.5μ*_wall": ("wall", 0.5 * tab.mu["mu_star_wall"], False),
        "wall + 공유 고정비(분류기 등, x 사용 정책)": ("wall", 0.5 * tab.mu["mu_star_wall"], True)}
P = recs()
strata = tab.meta_complexity[dev]
rank = {}
clipU = {}
for dn, (ck, mu, shared) in defs.items():
    rank[dn] = {}; clipU[dn] = {}
    for n, runs in P.items():
        us = []
        for rr, ch, ex in runs:
            rr = np.array(rr); o = np.argsort(rr); rr = rr[o]; ch = np.array(ch)[o]; ex = np.array(ex)[o]
            assert np.array_equal(rr, dev), n
            c = (tab.cost[ck][rr][:, cols] * ex).sum(1)
            if shared and uses_x(n):
                c = c + shared_min
            us.append(per_clip_J(tab, rr, ch) - 100 * mu * c)
        u = np.mean(us, 0); clipU[dn][n] = u
        rank[dn][n] = float(u.mean())
order = {dn: sorted(r, key=lambda n: -r[n]) for dn, r in rank.items()}
base_order = order["tool (주 설정, μ=0.5μ*)"]
kt = {dn: float(st.kendalltau([base_order.index(n) for n in base_order], [o.index(n) for n in base_order])[0]) for dn, o in order.items()}
cmpw = {}
if "REINFORCE" in P:
    for dn in defs:
        oth = [n for n in P if n != "REINFORCE"]
        r = {n: paired_bootstrap(clipU[dn]["REINFORCE"], clipU[dn][n], strata, 10000, 0) for n in oth}
        adj = holm([r[n]["p_two"] for n in oth])
        for n, p in zip(oth, adj):
            r[n]["p_holm"] = float(p)
        cmpw[dn] = r
out.update(rank=rank, order=order, kendall_tau_vs_tool=kt, shared_overhead_min=shared_min, reinforce_cmp=cmpw)
json.dump(out, open(os.path.join(HERE, "results/a5_cost.json"), "w"), indent=1, default=float, ensure_ascii=False)

L = ["## A5 결과 표", "", "### 도구 횟수 NNLS 비용 vs 기록 wall-clock ((clip, arm) 칸 %d개, RL-dev, E15/E12/E13)" % fit["n"], "",
     "- R²(전체) %.3f, R²(SAM 캐시 미적중) %.3f, R²(캐시 적중) %s, Pearson %.3f, Spearman %.3f, 캐시 적중 칸 %.1f%%" % (
         fit["r2_all"], fit["r2_cache_miss"], "%.3f" % fit["r2_cache_hit"] if fit["r2_cache_hit"] is not None else "—", fit["pearson"], fit["spearman"], 100 * fit["frac_cache_hit"]),
     "- 잔차(wall − tool, 분): 평균 %+.3f, sd %.3f, MAE %.3f, 분위수 p5 %+.3f / p25 %+.3f / p50 %+.3f / p75 %+.3f / p95 %+.3f" % (
         fit["resid_min"]["mean"], fit["resid_min"]["sd"], fit["resid_min"]["mae"], *fit["resid_min"]["q"].values()),
     "", "| arm | wall 평균(분) | tool 평균(분) | 편향(wall−tool) | MAE | R² |", "|---|---:|---:|---:|---:|---:|"]
for a, r in fit["per_arm"].items():
    L.append("| %s | %.3f | %.3f | %+.3f | %.3f | %.3f |" % (a, r["wall"], r["tool"], r["bias"], r["mae"], r["r2"]))
L += ["", "| 도구 단위 | NNLS 단가(초) | 평균 횟수 | 사용 칸 비율 | 잔차와 상관 | OLS(절편 포함) 계수 [95% CI] |", "|---|---:|---:|---:|---:|---|"]
for u, r in fit["per_tool"].items():
    o = fit["ols_intercept_sec"].get(u)
    L.append("| %s | %.2f | %.2f | %.1f%% | %s | %s |" % (u, r["price_sec"], r["mean_count"], 100 * r["frac_used"],
             "%+.3f" % r["corr_resid"] if r["corr_resid"] is not None else "—", "%.2f [%.2f, %.2f]" % (o["coef"], o["lo"], o["hi"]) if o else "—(분산 0)"))
o = fit["ols_intercept_sec"]["intercept"]
L += ["| (절편) | — | — | — | — | %.2f [%.2f, %.2f] |" % (o["coef"], o["lo"], o["hi"]), "",
      "OLS(절편 포함, 캐시 미적중) R² %.3f. 공유 고정비 민감도에는 절편 %.3f분/clip을 x를 쓰는 모든 정책에 더했다." % (fit["ols_r2_cache_miss_min"], shared_min), "",
      "### 비용 정의별 J_μ와 순위 (OOF n=1,347, seed 평균)", "",
      "| 정책 | " + " | ".join(defs) + " |", "|---|" + "---:|" * len(defs)]
for n in base_order:
    L.append("| %s | " % n + " | ".join("%.2f (%d)" % (rank[dn][n], order[dn].index(n) + 1) for dn in defs) + " |")
L += ["", "Kendall τ (tool 순위 대비): " + ", ".join("%s %.3f" % (k, v) for k, v in kt.items())]
if cmpw:
    L += ["", "### REINFORCE − 비교 대상 (각 비용 정의, paired bootstrap, Holm)", "", "| 비교 대상 | " + " | ".join(defs) + " |", "|---|" + "---|" * len(defs)]
    for n in base_order:
        if n == "REINFORCE":
            continue
        L.append("| %s | " % n + " | ".join("%+.2f [%+.2f, %+.2f] p_H=%.3f" % (cmpw[dn][n]["mean"], cmpw[dn][n]["lo"], cmpw[dn][n]["hi"], cmpw[dn][n]["p_holm"]) for dn in defs) + " |")
open(os.path.join(HERE, "results/a5_cost.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
