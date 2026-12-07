# -*- coding: utf-8 -*-
"""One-shot RL-test 300 evaluation, exactly as frozen in FREEZE.json. The only script that reads RL-test.

Requires FREEZE.json and the finished final models (scripts/final_train.py). Every call is appended to
test_once.json (time, FREEZE sha1, per-policy summary). Writes runs/final/test_results.json and FINAL_TEST.md.

  python scripts/final_test.py
"""
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("AECRL_ROOT", ROOT)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for p in (ROOT, os.path.join(ROOT, "algos", "reinforce"), os.path.join(ROOT, "algos", "ppo")):
    sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
from rl.data import DEP, Table, macro_metrics, per_clip_J, reward_matrix  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import FREEZE, TEST_LOCK, _check_test, build_fold, evaluate, evaluate_split  # noqa: E402
from rl.stats import holm, paired_bootstrap  # noqa: E402
from reinforce import GreedyPolicy, PolicyNet  # noqa: E402
from ppo import PPO, PPOPolicy  # noqa: E402
from scripts.run_baselines import makers  # noqa: E402

OUT = os.path.join(ROOT, "runs", "final")
SETTINGS = {"mu0.50": 0.5, "mu0.00": 0.0}
BASES = {"identity": "identity", "E15": "E15 (기존 LLM agent)", "rule_cascade": "rule_cascade(사후 게이트)",
         "prestop_x+E15": "prestop_x+E15", "dp_plugin": "dp_plugin(Track B, FQI)"}
FIXED_MIN = 13.56 / 60      # shared fixed cost of x (phase2/sequential A5), upper-bound approximation
X_USERS = {"REINFORCE", "PPO", "prestop_x+E15", "dp_plugin"}


def fmt_p(p):
    return "<1e-4" if p == 0 else "%.4f" % p


def false_prestop(tab, rows, rec):
    """A4 definition: pre-stopped (nothing executed, identity submitted) while some DEP arm beats identity."""
    R, _ = reward_matrix(tab, rows, "maj")
    cols = [0] + tab.arm_cols(DEP)
    J = R[np.asarray(rows)][:, cols]
    pre = np.array(rec["prestop"], bool) & (np.array(rec["choice"]) == 0)
    false = pre & (J[:, 0] < J[:, 1:].max(1) - 1e-12)
    return pre, false


def summarize(tab, rows, rec, mu):
    ch = np.array(rec["choice"]); cost = np.array(rec["cost"]); wall = np.array(rec["wall"])
    m = macro_metrics(tab, rows, ch)
    pre, false = false_prestop(tab, rows, rec)
    return dict(m, J_mu=m["J"] - 100 * mu * cost.mean(), cost_min=float(cost.mean()), wall_min=float(wall.mean()),
                prestop_rate=100 * float(pre.mean()), false_prestop_given_prestop=100 * float(false[pre].mean()) if pre.any() else None,
                identity_rate=100 * float((ch == 0).mean())), per_clip_J(tab, rows, ch), cost, wall


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _check_test("test")
    freeze_sha = hashlib.sha1(open(FREEZE, "rb").read()).hexdigest()
    sel = json.load(open(os.path.join(OUT, "selection.json")))
    tab = Table()
    ids = tab.split_ids("test"); rows = tab.idx(ids)
    strata = tab.meta_complexity[rows]
    M, _ = makers(tab)
    results, clips = {}, {}
    for st, mm in SETTINGS.items():
        mu = mm * tab.mu_star
        feat, R, _ = build_fold(tab, None, DEP, reward="soft")
        env = CascadeEnv(tab, feat, ids, DEP, 3, mu, R)
        assert list(env.rows) == list(rows)
        res, cl = {}, {}
        for algo, lab in (("reinforce", "REINFORCE"), ("ppo", "PPO")):
            name = sel[algo][st]["name"]; seeds = []
            for s in range(5):
                d = os.path.join(OUT, algo, st, name, "s%d" % s)
                if algo == "reinforce":
                    cfg = json.load(open(os.path.join(d, "result.json")))["cfg"]
                    net = PolicyNet(env.obs_dim, env.n_actions, tuple(int(h) for h in cfg["hidden"].split(",")))
                    net.load_state_dict(torch.load(os.path.join(d, "best.pt"), weights_only=False)["pi"])
                    pol = GreedyPolicy(net)
                else:
                    ac, _ = PPO.load_model(os.path.join(d, "best.pt"), env.obs_dim, env.n_actions)
                    pol = PPOPolicy(ac, greedy=True, seed=s)
                _, rec = evaluate(pol, env)
                assert list(rec["row"]) == list(rows)
                seeds.append(summarize(tab, rows, rec, mu))
            keys = [k for k, v in seeds[0][0].items() if isinstance(v, (int, float)) or v is None]
            res[lab] = {}
            for k in keys:   # seeds with no pre-stop have false_prestop None -> mean over the others
                vals = [x[0][k] for x in seeds if isinstance(x[0][k], (int, float))]
                res[lab][k] = float(np.mean(vals)) if vals else None
            res[lab].update({k + "_sd": float(np.std([x[0][k] for x in seeds], ddof=1)) for k in ("J", "J_mu")})
            res[lab]["config"] = name
            cl[lab] = dict(J=np.mean([x[1] for x in seeds], 0), cost=np.mean([x[2] for x in seeds], 0),
                           wall=np.mean([x[3] for x in seeds], 0))
        for lab, key in BASES.items():
            r, rec = evaluate_split(M[key], tab, "test", None, DEP, 3, mu)
            assert list(rec["row"]) == list(rows)
            sm = summarize(tab, rows, rec, mu)
            res[lab] = sm[0]; cl[lab] = dict(J=sm[1], cost=sm[2], wall=sm[3])
        for lab in res:
            res[lab]["n"] = len(rows)
        results[st], clips[st] = res, cl

    def jmu(st, lab, mu, wall=False):
        c = clips[st][lab]
        if not wall:
            return c["J"] - 100 * mu * c["cost"]
        return c["J"] - 100 * mu * (c["wall"] + (FIXED_MIN if lab in X_USERS else 0.0))

    mu5 = 0.5 * tab.mu_star
    comp = {}
    # preregistered primary P1, P2 (Holm over the two)
    p1 = paired_bootstrap(jmu("mu0.50", "PPO", mu5), jmu("mu0.50", "dp_plugin", mu5), strata, 10000, seed=0)
    p1["equivalent_within_1"] = bool(p1["lo"] > -1.0 and p1["hi"] < 1.0)
    p2 = paired_bootstrap(clips["mu0.00"]["PPO"]["J"], clips["mu0.00"]["E15"]["J"], strata, 10000, seed=0)
    h = holm([p1["p_two"], p2["p_two"]]); p1["p_holm"], p2["p_holm"] = float(h[0]), float(h[1])
    comp["P1: PPO - dp_plugin (J_mu, mu=0.5mu*)"] = p1
    comp["P2: PPO - E15 (J, mu=0)"] = p2
    # secondary family: REINFORCE vs four comparators (J_mu, mu=0.5mu*), Holm over 4
    fam = {}
    for lab in ("E15", "rule_cascade", "prestop_x+E15", "dp_plugin"):
        fam[lab] = paired_bootstrap(jmu("mu0.50", "REINFORCE", mu5), jmu("mu0.50", lab, mu5), strata, 10000, seed=0)
    h = holm([fam[k]["p_two"] for k in fam])
    for k, hp in zip(fam, h):
        fam[k]["p_holm"] = float(hp); comp["REINFORCE - %s (J_mu, mu=0.5mu*)" % k] = fam[k]
    comp["REINFORCE - E15 (J, mu=0.5mu*, quality, not in family)"] = paired_bootstrap(
        clips["mu0.50"]["REINFORCE"]["J"], clips["mu0.50"]["E15"]["J"], strata, 10000, seed=0)
    comp["REINFORCE - E15 (J_mu, wall + shared fixed cost, sensitivity)"] = paired_bootstrap(
        jmu("mu0.50", "REINFORCE", mu5, True), jmu("mu0.50", "E15", mu5, True), strata, 10000, seed=0)
    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), freeze_sha1=freeze_sha, n_test=len(rows),
               selection={a: {s: sel[a][s]["name"] for s in sel[a]} for a in sel}, results=results, comparisons=comp)
    json.dump(out, open(os.path.join(OUT, "test_results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    hist = json.load(open(TEST_LOCK)) if os.path.exists(TEST_LOCK) else []
    hist.append(dict(time=out["time"], policy="final_test.py (REINFORCE, PPO x 5 seeds)", freeze_sha1=freeze_sha,
                     result={st: {k: dict(J=v["J"], J_mu=v["J_mu"]) for k, v in results[st].items()} for st in results}))
    json.dump(hist, open(TEST_LOCK, "w"), indent=1, default=str)

    L = ["# RL-test 300 1회 평가 결과", "",
         "- 실행: %s · FREEZE.json sha1 `%s` · n = %d" % (out["time"], freeze_sha[:12], len(rows)),
         "- 선택된 설정: " + ", ".join("%s %s = %s" % (a, s, out["selection"][a][s]) for a in out["selection"] for s in out["selection"][a]),
         "- RL은 seed 5개 평균(± sd). 비교는 clip 단위 paired bootstrap(복잡도 층화, 10,000회).", ""]
    for st in results:
        L += ["## %s" % st, "", "| 정책 | J | J_μ | IF | CR | EMR | 비용(분) | 사전 정지 % | 오판 \\| 사전 정지 % |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lab, v in results[st].items():
            fp = v.get("false_prestop_given_prestop")
            L.append("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %.1f | %s |" % (
                lab + (" (%s)" % v["config"] if "config" in v else ""), v["J"], v["J_mu"], v["IF"], v["CR"], v["EMR"],
                v["cost_min"], v["prestop_rate"], "—" if fp is None else "%.1f" % fp))
        L.append("")
    L += ["## 비교", "", "| 비교 | Δ [95% CI] | p | Holm p |", "|---|---|---|---|"]
    for k, v in comp.items():
        L.append("| %s | %+.2f [%+.2f, %+.2f] | %s | %s |" % (k, v["mean"], v["lo"], v["hi"], fmt_p(v["p_two"]),
                                                       fmt_p(v["p_holm"]) if "p_holm" in v else "—"))
    L.append("")
    L.append("P1 동등(95%% CI ⊂ [−1, +1]): %s" % comp["P1: PPO - dp_plugin (J_mu, mu=0.5mu*)"]["equivalent_within_1"])
    open(os.path.join(OUT, "FINAL_TEST.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
