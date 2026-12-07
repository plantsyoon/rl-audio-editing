# -*- coding: utf-8 -*-
"""X1: all non-RL baselines on RL-dev outer 5-fold OOF (RL-test untouched).
python -m scripts.run_baselines [--mu_mult 0 0.5 1.0] [--B 3]
-> runs/baselines/oof_baselines.json, checkpoints/BASELINES_VAL.md
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl import baselines as BL  # noqa: E402
from rl.data import DEP, DEP2, ROOT, Table, macro_metrics, per_clip_J, reward_matrix  # noqa: E402
from rl.evaluate import evaluate_oof  # noqa: E402
from rl.dp_plugin import DPPlugIn  # noqa: E402
from rl.stats import paired_bootstrap  # noqa: E402


def makers(tab):
    names = tab.phi_names
    def mk_random(seed):
        return lambda c: BL.RandomPolicy(seed + 1000 * (c["fold"] or 0))
    return {
        "identity": lambda c: BL.IdentityPolicy(c["K"]),
        "E15 (기존 LLM agent)": lambda c: BL.AlwaysArm(0, c["K"], "E15"),
        "E12": lambda c: BL.AlwaysArm(1, c["K"], "E12"),
        "E13†": lambda c: BL.AlwaysArm(2, c["K"], "E13") if c["K"] > 2 else None,
        "best_single(train)": lambda c: BL.BestSingle(tab, c["fit_idx"], c["cols"], c["mu"], c["cost"], include_identity=c["mu"] > 0),
        "rule_cascade(사후 게이트)": lambda c: BL.RuleCascade(0, c["K"], names),
        "prestop_x+E15": lambda c: BL.PrestopE15(tab, c["feat"], 0, c["K"], c["R"], c["sel_train_idx"], c["sel_val_idx"],
                                                c["fit_idx"], c["mu"], c["cost"]),
        "plugin_ridge(Track A)": lambda c: BL.PlugInTrackA(tab, c["feat"], c["R"], c["sel_train_idx"], c["sel_val_idx"], c["fit_idx"]),
        "dp_plugin(Track B, FQI)": lambda c: DPPlugIn(tab, c["feat"], c["R"], tab.cost[c["cost"]], c["mu"], c["B"], c["fit_idx"],
                                                      c["sel_train_idx"], c["sel_val_idx"]),
        "oracle_one(naive, 비용 포함)*": lambda c: BL.OracleOne(reward_matrix(tab, c["fit_idx"], "maj")[0], c["cols"], tab.cost[c["cost"]], c["mu"]),
        "oracle_all(naive, 전부 실행)*": lambda c: BL.OracleAll(reward_matrix(tab, c["fit_idx"], "maj")[0], c["cols"]),
    }, mk_random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu_mult", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--random_seeds", type=int, default=20)
    ap.add_argument("--arms", default="DEP", choices=["DEP", "DEP2"], help="DEP=E15/E12/E13, DEP2=E15/E12 (K=2 robustness)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ARMS = DEP if a.arms == "DEP" else DEP2
    a.B = min(a.B, len(ARMS))
    t0 = time.time()
    tab = Table()
    dev = tab.idx(tab.split_ids("dev"))
    v2val = set(tab.idx(tab.split_ids("v2val")).tolist())
    strata = None
    out = {}
    M, mk_random = makers(tab)
    for mm in a.mu_mult:
        mu = mm * tab.mu_star
        key = "%sB%d_mu%.2f" % ("K2_" if a.arms == "DEP2" else "", a.B, mm)
        res = {}; clips = {}
        for name, mk in M.items():
            if name.startswith("E13") and len(ARMS) < 3:
                continue
            r, rec = evaluate_oof(mk, tab, ARMS, a.B, mu)
            res[name] = r; clips[name] = r["per_clip_J"] - 100 * mu * r["per_clip_cost"]
            print("[%s] %-32s J %.2f  J_mu %.2f  IF %.2f CR %.2f EMR %.2f cost %.3f  (%.0fs)" % (
                key, name, r["J"], r["J_mu"], r["IF"], r["CR"], r["EMR"], r["cost_min"], time.time() - t0), flush=True)
        # random: average over seeds (single-run evaluation is itself random)
        rs = [evaluate_oof(mk_random(s), tab, ARMS, a.B, mu)[0] for s in range(a.random_seeds)]
        r = dict(rs[0]);
        for k in ("IF", "CR", "EMR", "J", "J_mu", "cost_min", "wall_min", "n_arms", "tool_calls", "ep_len",
                  "identity_rate", "prestop_rate", "IF_micro", "CR_micro", "ret"):
            r[k] = float(np.mean([x[k] for x in rs]))
        r["J_sd_over_seeds"] = float(np.std([x["J"] for x in rs]))
        r["per_clip_J"] = np.mean([x["per_clip_J"] for x in rs], 0)
        r["per_clip_cost"] = np.mean([x["per_clip_cost"] for x in rs], 0)
        res["random(%d seeds 평균)" % a.random_seeds] = r
        clips["random(%d seeds 평균)" % a.random_seeds] = r["per_clip_J"] - 100 * mu * r["per_clip_cost"]
        rows = res["identity"]["rows"]
        strata = tab.meta_complexity[rows]
        base = clips["E15 (기존 LLM agent)"]
        for name in res:
            res[name]["vs_E15_Jmu"] = paired_bootstrap(clips[name], base, strata, 10000, seed=0)
            assert np.array_equal(res[name]["rows"], rows)
            sub = np.array([i in v2val for i in rows])
            res[name]["v2val195_J"] = float(np.mean(res[name]["per_clip_J"][sub]))   # subset mean of decomposed J (dev constants)
        # judge-noise-corrected bound: select with vote 1, evaluate with votes 2-3 (privileged)
        cols = tab.arm_cols(ARMS)
        R1, _ = reward_matrix(tab, dev, "v1")
        cand = [0] + cols
        ch = np.array(cand)[np.argmax(np.stack([R1[rows, c] for c in cand], 1), 1)]
        naive23 = np.array(cand)[np.argmax(np.stack([reward_matrix(tab, dev, "v23")[0][rows, c] for c in cand], 1), 1)]
        res["crossfit_vote(표1 선택→표2·3 평가)*"] = dict(
            policy="crossfit", **macro_metrics(tab, rows, ch, kind="v23"), cost_min=float(tab.cost["tool"][rows, ch].mean()),
            ref_E15_v23=macro_metrics(tab, rows, np.full(len(rows), cols[0]), kind="v23")["J"],
            ref_naive_v23=macro_metrics(tab, rows, naive23, kind="v23")["J"])
        out[key] = res
    # ---- write ----
    os.makedirs(os.path.join(ROOT, "runs/baselines"), exist_ok=True); os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)
    def clean(d):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items() if k not in ("per_clip_J", "rows", "per_clip_cost")}
    json.dump({k: {n: clean(r) for n, r in v.items()} for k, v in out.items()},
              open(os.path.join(ROOT, "runs/baselines/oof_baselines%s.json" % a.tag), "w"), indent=1, default=float, ensure_ascii=False)
    L = ["# 기준선(baseline) 수치 — RL-dev 바깥 5-fold OOF (n=1,347), RL-test 미사용, arm=%s" % "/".join(ARMS), "",
         "생성: scripts/run_baselines.py, %s. 평가 = 공식 sample macro(다수결, ×100). 학습 가능한 기준선(best_single, prestop, plug-in)은 "
         "각 fold의 outer_train에서만 맞추고 HP는 inner_val로 골랐다. J_μ = J − 100·μ·평균 비용(분). μ* = %.4f (J 비율/분, = %.2f J점/분). "
         "*는 사후 정보(정답 보상)를 쓰는 상한이며 배포 불가. CI는 E15 대비 J_μ 차의 clip 단위 complexity 층화 paired bootstrap 95%% (10,000회)." % (
             time.strftime("%Y-%m-%d %H:%M"), tab.mu_star, 100 * tab.mu_star), ""]
    for key, res in out.items():
        L += ["## %s" % key, "",
              "| 정책 | IF | CR | EMR | J | J_μ | ΔJ_μ vs E15 [95% CI] | 비용(분) | arm 실행 | 도구 호출 | 길이 | identity 제출 | 사전 정지 | IF/CR micro | v2val195 J |",
              "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|"]
        for n, r in res.items():
            if n.startswith("crossfit"):
                continue
            ci = r["vs_E15_Jmu"]
            L.append("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %+.2f [%+.2f, %+.2f] | %.3f | %.2f | %.2f | %.2f | %.1f%% | %.1f%% | %.2f/%.2f | %.2f |" % (
                n, r["IF"], r["CR"], r["EMR"], r["J"], r["J_mu"], ci["mean"], ci["lo"], ci["hi"], r["cost_min"], r["n_arms"],
                r["tool_calls"], r["ep_len"], 100 * r["identity_rate"], 100 * r["prestop_rate"], r["IF_micro"], r["CR_micro"], r["v2val195_J"]))
        cf = res["crossfit_vote(표1 선택→표2·3 평가)*"]
        L += ["", "- judge 잡음 보정 상한(vote-split crossfit, 표1로 선택 → 표2·3 평균으로 평가): J %.2f (같은 표2·3 기준 E15 %.2f, 표2·3 naive %.2f). 3표가 같은 세션이라 편향이 남고 run 잡음은 못 걷어 낸다." % (
            cf["J"], cf["ref_E15_v23"], cf["ref_naive_v23"]), ""]
        for n in ("best_single(train)", "prestop_x+E15", "plugin_ridge(Track A)"):
            pass
    L += ["## 메모", "",
          "- random은 마스크 안 균등 선택을 %d개 seed로 평가한 평균이다." % a.random_seeds,
          "- rule_cascade는 E15를 실행한 뒤 실패 표시(error, llm_loop_error, no_tool_call, budget_hit, fallback이면서 changed_spans 없음)면 identity로 되돌린다. 비용 절감은 0이다.",
          "- dp_plugin(Track B)은 실행 부분집합 S 위의 역방향 귀납(FQI)이다. Q(S,SUBMIT_j)=f(x,Φ_S)→R_ij, Q(S,CALL_k)=g(x,Φ_S)→−μc_ik+V_oof(S∪k), 부트스트랩 타깃은 학습부 안 5-fold OOF. 모형(ridge α∈{1,10,100,1000}, GBM)은 inner_val J_μ로 고른 뒤 outer_train 전체로 다시 맞춘다. P1의 비교 대상이다.",
          "- plug-in(Track A)은 세 arm을 모두 실행(B=3)한 뒤 ridge 예측 최대를 낸다. μ>0이면 전체 비용을 낸다.",
          "- oracle_one은 clip별 사후 최선 출력 하나만 실행한 비용 포함 상한, oracle_all은 전부 실행 후 사후 최선이다(잡음으로 부풀려짐).",
          "- v2val195 J는 OOF clip 중 v2 val200에 속한 195개의 분해 J 평균(상수는 dev 전체 기준)이라 공식 macro와 소수점 아래가 약간 다를 수 있다.",
          "", "소요 %.0f초." % (time.time() - t0)]
    open(os.path.join(ROOT, "checkpoints/BASELINES_VAL%s.md" % a.tag), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
