# -*- coding: utf-8 -*-
"""C3: action diversity / complementarity / noise decomposition on RL-dev (n=1,347). Table only (no services).
Per-clip utility U_ij = 100 * R_ij (decomposed reward, constants on RL-dev) -> mean over clips = official J (maj).
Noise decomposition uses the soft (3-vote mean) per-clip J and vote-split v1 / v23 versions.
meta_* used ONLY for the per-category breakdown, never for any policy.
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

from rl.data import DEP, EXT, Table, macro_metrics, reward_matrix  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
tab = Table()
dev = np.array(sorted(tab.idx(tab.split_ids("dev")).tolist()))
A = ["identity"] + list(EXT)
col = {a: tab.arms.index(a) for a in A}
U = {k: 100 * reward_matrix(tab, dev, k)[0][dev] for k in ("maj", "soft", "v1", "v23")}   # [n, 9]
rng = np.random.RandomState(0)
out = {}

# ---------- 1. pairwise outcome correlation / disagreement ----------
pairs = {}
for a, b in itertools.combinations(A, 2):
    x, y = U["maj"][:, col[a]], U["maj"][:, col[b]]
    xs, ys = U["soft"][:, col[a]], U["soft"][:, col[b]]
    pairs["%s|%s" % (a, b)] = dict(
        pearson_maj=float(np.corrcoef(x, y)[0, 1]), spearman_soft=float(st.spearmanr(xs, ys)[0]),
        mean_abs_diff_maj=float(np.abs(x - y).mean()), frac_diff_maj=float((np.abs(x - y) > 1e-9).mean()),
        mean_abs_diff_soft=float(np.abs(xs - ys).mean()),
        trace_sig_equal=float((tab.trace_sig[dev, col[a]] == tab.trace_sig[dev, col[b]]).mean()) if a != "identity" else None,
        phi_cos=float(np.mean([np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q) + 1e-9)
                               for p, q in zip(tab.phi[dev, col[a]], tab.phi[dev, col[b]])])) if a != "identity" else None,
        first_tool_equal=float(np.mean(np.argmax(tab.phi[dev, col[a]][:, [tab.phi_names.index(n) for n in
                               ("first_gen", "first_sam", "first_dsp", "first_tta", "first_none")]], 1) ==
                               np.argmax(tab.phi[dev, col[b]][:, [tab.phi_names.index(n) for n in
                               ("first_gen", "first_sam", "first_dsp", "first_tta", "first_none")]], 1))) if a != "identity" else None)
out["pairs"] = pairs

# ---------- 2. arm means, complementarity vs E15 ----------
arm = {}
for a in A:
    m = macro_metrics(tab, dev, np.full(len(dev), col[a]))
    d = U["maj"][:, col[a]] - U["maj"][:, col["E15"]]
    arm[a] = dict(J=m["J"], IF=m["IF"], CR=m["CR"], cost_tool=float(tab.cost["tool"][dev, col[a]].mean()),
                  cost_wall=float(tab.cost["wall"][dev, col[a]].mean()),
                  win_vs_E15=float((d > 1e-9).mean()), loss_vs_E15=float((d < -1e-9).mean()),
                  gain_when_better=float(d[d > 1e-9].mean()) if (d > 1e-9).any() else 0.0)
out["arms"] = arm


# ---------- 3. oracle headroom: naive vs vote-split crossfit (judge-noise corrected) ----------
def oracle(cands, sel="maj", ev="maj"):
    cc = [col[c] for c in cands]
    ch = np.array(cc)[np.argmax(U[sel][:, cc], 1)]
    return macro_metrics(tab, dev, ch, kind=ev)["J"]


def best_single(cands, ev="maj"):
    return max(macro_metrics(tab, dev, np.full(len(dev), col[c]), kind=ev)["J"] for c in cands)


H = {}
sets = {"DEP+id": ["identity", "E15", "E12", "E13"], "DEP": ["E15", "E12", "E13"],
        "E15+id": ["identity", "E15"], "rerun3(E5b,E5bR,E5bR2)": ["E5b", "E5bR", "E5bR2"],
        "rerun3+id": ["identity", "E5b", "E5bR", "E5bR2"], "EXT+id": ["identity"] + list(EXT)}
for n, c in sets.items():
    H[n] = dict(best_single_maj=best_single(c), naive_oracle_maj=oracle(c),
                best_single_v23=best_single(c, "v23"), crossfit_v1_to_v23=oracle(c, "v1", "v23"),
                naive_v23=oracle(c, "v23", "v23"))
    H[n]["naive_headroom"] = H[n]["naive_oracle_maj"] - H[n]["best_single_maj"]
    H[n]["crossfit_headroom"] = H[n]["crossfit_v1_to_v23"] - H[n]["best_single_v23"]
out["headroom"] = H

# ---------- 4. variance decomposition (soft per-clip J) ----------
# judge noise: for one arm, Var(J_v1 - J_v23) = s2 + s2/2 = 1.5 s2 (s2 = single-vote variance, votes iid within clip)
#   -> judge variance of the 3-vote soft mean = s2/3 = Var(v1 - v23)/4.5
# same-config rerun pair (E5b vs E5bR): Var(diff) = 2(s2_run + s2_judge3)
# functional pair (E15 vs E12):          Var(diff) = s2_func + 2(s2_run + s2_judge3)   [assumes same run/judge noise]
def jsoft(kind, a):
    return U[kind][:, col[a]]


judge = {a: float(np.var(jsoft("v1", a) - jsoft("v23", a)) / 4.5) for a in A if a != "identity"}
judge["identity"] = float(np.var(jsoft("v1", "identity") - jsoft("v23", "identity")) / 4.5)
rerun = {}
for a, b in itertools.combinations(["E5b", "E5bR", "E5bR2"], 2):
    v = float(np.var(jsoft("soft", a) - jsoft("soft", b)))
    rerun["%s|%s" % (a, b)] = dict(var_diff=v, run_var=v / 2 - (judge[a] + judge[b]) / 2,
                                   mean_abs_diff_maj=float(np.abs(U["maj"][:, col[a]] - U["maj"][:, col[b]]).mean()),
                                   frac_diff_maj=float((np.abs(U["maj"][:, col[a]] - U["maj"][:, col[b]]) > 1e-9).mean()))
same_cfg_var = float(np.mean([r["var_diff"] for r in rerun.values()]))
func = {}
for a, b in itertools.combinations(["E15", "E12", "E13"], 2):
    v = float(np.var(jsoft("soft", a) - jsoft("soft", b)))
    func["%s|%s" % (a, b)] = dict(var_diff=v, functional_var=v - same_cfg_var, functional_share=(v - same_cfg_var) / v)
# bootstrap CI of functional share for each DEP pair (clip resampling)
for a, b in itertools.combinations(["E15", "E12", "E13"], 2):
    dd = jsoft("soft", a) - jsoft("soft", b)
    rd = [jsoft("soft", x) - jsoft("soft", y) for x, y in itertools.combinations(["E5b", "E5bR", "E5bR2"], 2)]
    bs = []
    for _ in range(2000):
        ix = rng.randint(0, len(dev), len(dev))
        v = dd[ix].var(); s = np.mean([r[ix].var() for r in rd]); bs.append((v - s) / v)
    func["%s|%s" % (a, b)]["share_ci"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
out["noise"] = dict(judge_var_soft3=judge, rerun=rerun, same_config_var_diff=same_cfg_var, functional=func,
                    note="soft 3-vote mean per-clip J (x100). Assumes rerun noise of E5b-family ~ E15/E12/E13 run noise and iid votes.")

# ---------- 5. per-category strength (meta_* for breakdown only) ----------
cat = {}
for mname in ("meta_complexity", "meta_modality", "meta_ops"):
    mv = np.array([str(x) for x in tab.f[mname][dev]])
    cat[mname] = {}
    for g in sorted(set(mv)):
        ix = np.flatnonzero(mv == g)
        if len(ix) < 25:
            continue
        r = {}
        for a in ["identity", "E15", "E12", "E13"]:
            d = U["maj"][ix, col[a]] - U["maj"][ix, col["E15"]]
            r[a] = dict(mean=float(U["maj"][ix, col[a]].mean()), d_vs_E15=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(ix))))
        r["n"] = int(len(ix)); r["best"] = max(["identity", "E15", "E12", "E13"], key=lambda a: r[a]["mean"])
        cat[mname][g] = r
out["category"] = cat

# ---------- 6. extra-arm screening (exploratory, NOT deployable: E10/E10b/E5b* use metadata) ----------
# select the 4th arm on each fold's outer_train by crossfit headroom gain; report gain on outer_test
ext = []
for f in range(5):
    tr = tab.idx(tab.split_ids("outer_train", f)); te = tab.idx(tab.split_ids("outer_test", f))
    R1 = 100 * reward_matrix(tab, tr, "v1")[0]; R23 = 100 * reward_matrix(tab, tr, "v23")[0]

    def cf(rows, cands):
        cc = [col[c] for c in cands]
        ch = np.array(cc)[np.argmax(R1[rows][:, cc], 1)]
        return R23[rows, ch].mean()
    base = ["identity", "E15", "E12", "E13"]
    gains = {e: cf(tr, base + [e]) - cf(tr, base) for e in ("E10", "E10b", "E5b", "E5bR", "E5bR2")}
    pick = max(gains, key=gains.get)
    ext.append(dict(fold=f, train_gain=gains, pick=pick, test_gain=float(cf(te, base + [pick]) - cf(te, base))))
out["extra_arm_screen"] = ext
json.dump(out, open(os.path.join(HERE, "results/c3_diversity.json"), "w"), indent=1, default=float)

# ---------- markdown ----------
L = ["## C3 결과 표", "", "### arm별 OOF 전체(RL-dev 1,347) 평균", "",
     "| arm | J | IF | CR | 비용 tool(분) | 비용 wall(분) | E15보다 나은 clip | 나쁜 clip | 나을 때 평균 이득 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for a in A:
    r = arm[a]
    L.append("| %s | %.2f | %.2f | %.2f | %.3f | %.3f | %.1f%% | %.1f%% | %.1f |" % (a, r["J"], r["IF"], r["CR"], r["cost_tool"], r["cost_wall"],
                                                                            100 * r["win_vs_E15"], 100 * r["loss_vs_E15"], r["gain_when_better"]))
L += ["", "### 쌍별 결과 상관·차이 (주요 쌍)", "", "| 쌍 | Pearson(maj) | Spearman(soft) | 평균 \\|ΔU\\|(maj) | 결과 다른 clip | trace 서명 동일 | φ cos | 첫 도구 동일 |",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
for p in ["E15|E12", "E15|E13", "E12|E13", "E5b|E5bR", "E5b|E5bR2", "E5bR|E5bR2", "E15|E10", "E15|E10b", "E15|E5b", "identity|E15"]:
    r = pairs[p]
    L.append("| %s | %.3f | %.3f | %.2f | %.1f%% | %s | %s | %s |" % (p, r["pearson_maj"], r["spearman_soft"], r["mean_abs_diff_maj"], 100 * r["frac_diff_maj"],
             "%.1f%%" % (100 * r["trace_sig_equal"]) if r["trace_sig_equal"] is not None else "—",
             "%.3f" % r["phi_cos"] if r["phi_cos"] is not None else "—", "%.1f%%" % (100 * r["first_tool_equal"]) if r["first_tool_equal"] is not None else "—"))
L += ["", "### oracle headroom (J점): naive(다수결로 고르고 다수결로 평가) vs vote-split crossfit(표1로 고르고 표2·3으로 평가)", "",
      "| 후보 집합 | 단일 최선(maj) | naive oracle | naive headroom | 단일 최선(v23) | crossfit oracle | crossfit headroom |", "|---|---:|---:|---:|---:|---:|---:|"]
for n, r in H.items():
    L.append("| %s | %.2f | %.2f | %+.2f | %.2f | %.2f | %+.2f |" % (n, r["best_single_maj"], r["naive_oracle_maj"], r["naive_headroom"], r["best_single_v23"], r["crossfit_v1_to_v23"], r["crossfit_headroom"]))
L += ["", "### 분산 분해 (clip별 soft J ×100, 분산 단위 J점²)", "",
      "- judge 잡음 분산(3표 평균): " + ", ".join("%s %.1f" % (a, v) for a, v in judge.items() if a in ("identity", "E15", "E12", "E13", "E5b")),
      "- 같은 설정 재실행 쌍 Var(diff) 평균: %.1f → run 분산(추정) " % same_cfg_var + ", ".join("%s %.1f" % (k, v["run_var"]) for k, v in rerun.items()),
      "", "| 기능 쌍 | Var(diff) | 기능적 분산 = Var − 같은설정 Var | 기능적 몫 [95% CI] |", "|---|---:|---:|---|"]
for k, v in func.items():
    L.append("| %s | %.1f | %.1f | %.1f%% [%.1f%%, %.1f%%] |" % (k, v["var_diff"], v["functional_var"], 100 * v["functional_share"], 100 * v["share_ci"][0], 100 * v["share_ci"][1]))
L += ["", "### 범주별 arm 강점 (meta_*는 분해에만 사용, ΔE15 ± SE)", ""]
for mname, d in cat.items():
    L += ["| %s | n | identity | E12 | E13 | 최선 |" % mname, "|---|---:|---:|---:|---:|---|"]
    for g, r in d.items():
        L.append("| %s | %d | %+.1f±%.1f | %+.1f±%.1f | %+.1f±%.1f | %s |" % (g, r["n"], r["identity"]["d_vs_E15"], r["identity"]["se"], r["E12"]["d_vs_E15"], r["E12"]["se"],
                                                                         r["E13"]["d_vs_E15"], r["E13"]["se"], r["best"]))
    L.append("")
L += ["### 추가 arm 선별 (탐색적, 배포 불가 arm으로만 가능): outer_train에서 crossfit 이득 최대 arm 선택 → outer_test 이득", "",
      "| fold | 선택 | train 이득 | test 이득 |", "|---:|---|---:|---:|"]
for e in ext:
    L.append("| %d | %s | %+.2f | %+.2f |" % (e["fold"], e["pick"], e["train_gain"][e["pick"]], e["test_gain"]))
L.append("| 평균 | | | %+.2f |" % np.mean([e["test_gain"] for e in ext]))
open(os.path.join(HERE, "results/c3_diversity.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
