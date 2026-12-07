# -*- coding: utf-8 -*-
"""False-prestop diagnosis per state variant, using EXACTLY the A4 categories (phase2/reward/a4_identity.py:
classify, contrib imported, not re-implemented). Re-evaluates saved best.pt (no retraining) on outer_test of
every fold, asserts the replayed choices equal result.json, 5 seeds.
  python prestop_state.py full TSC TA_all ... [--mu 0.5]  -> results/prestop_state.json, results/PRESTOP_TABLE.md
End-to-end cost = env tool-count cost (min/clip) + state feature extraction time (min/clip, results/extract_cost.json).
"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl"))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "algos", "reinforce")); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "phase2", "reward"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
from rl.data import DEP, Table, macro_metrics  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import build_fold, evaluate  # noqa: E402
from rl.stats import paired_bootstrap  # noqa: E402
from reinforce import GreedyPolicy, PolicyNet  # noqa: E402
from statefeat import StateFeat, parse_state  # noqa: E402
from a4_identity import classify, contrib  # noqa: E402  (A4 definitions)

tab = Table()
CATS = ["C1_correct_abstention", "C2b_false_prestop", "C2a_false_identity_after_exec", "C3_reasonable_fallback",
        "C3b_fallback_but_unexecuted_better", "C5_correct_edit", "C5b_edit_ok_but_unexecuted_better",
        "C4a_wrong_edit_identity_better", "C4b_wrong_edit_other_executed_better"]
COST = json.load(open(os.path.join(HERE, "results", "extract_cost.json")))


def feat_sec(state):
    spec = parse_state(state); s = 0.0; used = set()
    for b in spec["x"]:
        n = b.split(":")[0]
        if n in ("clap_audio", "clap_zs"):
            n = "clap_audio"                       # one shared CLAP forward
        if n in COST and n not in used and isinstance(COST[n].get("sec_per_clip"), float):
            s += COST[n]["sec_per_clip"]; used.add(n)
    return s


def run(state, mu_mult):
    tag = "%s_mu%.2f" % (state, mu_mult)
    mu = mu_mult * tab.mu_star
    seeds = []
    for s in range(5):
        R = {k: [] for k in ("row", "choice", "cost", "prestop", "executed")}
        for f in range(5):
            feat, Rm, _ = build_fold(tab, f, DEP)
            sf = StateFeat(feat, tab, tab.idx(tab.split_ids("outer_train", f)), parse_state(state))
            env = CascadeEnv(tab, sf, tab.split_ids("outer_test", f), DEP, 3, mu, Rm)
            d = os.path.join(HERE, "runs", tag, "f%d_s%d" % (f, s))
            res = json.load(open(os.path.join(d, "result.json")))
            hid = tuple(int(h) for h in res["cfg"]["hidden"].split(","))
            net = PolicyNet(env.obs_dim, env.n_actions, hid)
            net.load_state_dict(torch.load(os.path.join(d, "best.pt"), weights_only=False)["pi"])
            _, rec = evaluate(GreedyPolicy(net), env)
            assert list(map(int, rec["choice"])) == list(map(int, res["test_best"]["choice"])), (tag, f, s)
            for k in R:
                R[k] += rec[k]
        r = {k: np.array(v) for k, v in R.items()}; o = np.argsort(r["row"]); r = {k: v[o] for k, v in r.items()}
        J = contrib(r["row"], "maj"); Js = contrib(r["row"], "soft")
        cat, _ = classify(r, J, Js)
        pre = r["prestop"].astype(bool)
        m = macro_metrics(tab, r["row"], r["choice"])
        x = {c: 100 * np.mean(cat == c) for c in CATS}
        x.update(prestop_rate=100 * pre.mean(), identity_rate=100 * np.mean(r["choice"] == 0),
                 false_prestop_rate_given_prestop=100 * np.mean(cat[pre] == "C2b_false_prestop"),
                 correct_abstention_given_prestop=100 * np.mean(cat[pre] == "C1_correct_abstention"),
                 missed_opportunity=100 * np.mean(np.isin(cat, ["C2b_false_prestop", "C2a_false_identity_after_exec",
                                                                 "C3b_fallback_but_unexecuted_better"])),
                 IF=m["IF"], CR=m["CR"], EMR=m["EMR"], J=m["J"], cost_tool=float(r["cost"].mean()))
        x["J_mu"] = m["J"] - 100 * mu * x["cost_tool"]
        x["clip_C2b"] = (cat == "C2b_false_prestop").astype(float)
        seeds.append(x)
    fs = feat_sec(state) / 60.0
    out = {}
    for k in seeds[0]:
        if k == "clip_C2b":
            continue
        v = np.array([x[k] for x in seeds]); out[k] = [float(v.mean()), float(v.std(ddof=1))]
    out["feat_min_per_clip"] = fs
    out["cost_e2e_min"] = [out["cost_tool"][0] + fs, out["cost_tool"][1]]
    out["J_mu_e2e"] = [out["J_mu"][0] - 100 * mu * fs, out["J_mu"][1]]
    out["_clip_C2b"] = np.mean([x["clip_C2b"] for x in seeds], 0).tolist()
    return tag, out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mu_mult = 0.5
    allout = {}
    p = os.path.join(HERE, "results", "prestop_state.json")
    if os.path.exists(p):
        allout = json.load(open(p))
    for st in args:
        tag, o = run(st, mu_mult); allout[tag] = o
        print(tag, "prestop %.1f false|pre %.1f C1 %.1f C2b %.1f missed %.1f IF %.2f" % (
            o["prestop_rate"][0], o["false_prestop_rate_given_prestop"][0], o["C1_correct_abstention"][0],
            o["C2b_false_prestop"][0], o["missed_opportunity"][0], o["IF"][0]), flush=True)
    ref = allout.get("full_mu0.50")
    strata = tab.meta_complexity[np.sort(tab.idx(sum((tab.split_ids("outer_test", f) for f in range(5)), [])))]
    for t, o in allout.items():
        if ref is not None and t != "full_mu0.50":
            o["dC2b_vs_full"] = paired_bootstrap(100 * np.array(o["_clip_C2b"]), 100 * np.array(ref["_clip_C2b"]), strata, 10000, seed=0)
    json.dump(allout, open(p, "w"), indent=1)
    L = ["# 상태 변형별 false prestop 진단 (A4 범주 그대로, μ=0.5μ*, B=3, OOF n=1,347, 5 seed mean ± sd)", "",
         "| state | prestop % | false prestop \\| prestop % | 정당한 기권 C1 % (전체) | false prestop C2b % (전체) | ΔC2b vs full [95%] | 놓친 편집 기회 % | IF | CR | EMR | J | J_μ | 도구비용 분/clip | 특징추출 분/clip | e2e 비용 | J_μ(e2e) |",
         "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    f2 = lambda v: "%.2f ± %.2f" % tuple(v)
    for t, o in allout.items():
        d = o.get("dC2b_vs_full")
        L.append("| %s | %s | %s | %s | %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %.4f | %.3f | %.2f |" % (
            t, f2(o["prestop_rate"]), f2(o["false_prestop_rate_given_prestop"]), f2(o["C1_correct_abstention"]),
            f2(o["C2b_false_prestop"]), "—" if d is None else "%+.2f [%+.2f, %+.2f]" % (d["mean"], d["lo"], d["hi"]),
            f2(o["missed_opportunity"]), o["IF"][0], o["CR"][0], o["EMR"][0], o["J"][0], o["J_mu"][0],
            o["cost_tool"][0], o["feat_min_per_clip"], o["cost_e2e_min"][0], o["J_mu_e2e"][0]))
    L += ["", "- 범주 정의는 `~/aecrl/phase2/reward/a4_identity.py`의 `classify`를 import해 그대로 썼다.",
          "  - C1 = 호출 없이 identity를 냈고 identity가 모든 편집 이상(정당한 기권).",
          "  - C2b = 호출 없이 identity를 냈는데 더 나은 편집이 있었음(false prestop).",
          "  - 놓친 편집 기회 = C2b + C2a + C3b.",
          "- 특징추출 시간: 로컬 RTX 5070 GPU 기준. cls(E15 분류기 LLM 호출)의 비용은 미측정이라 0으로 두었다. 모든 상태에 공통이라 상태 간 차이에는 영향이 없다.",
          "- full의 수치는 A4 REINFORCE와 같은 체크포인트 계열이다(같은 sel 설정을 재학습했고, 비트 단위로 재현됨)."]
    open(os.path.join(HERE, "results", "PRESTOP_TABLE.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
