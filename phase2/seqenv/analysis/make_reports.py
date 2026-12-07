# -*- coding: utf-8 -*-
"""Write the analysis reports (Korean) from results/*.json.  python make_reports.py <results_dir> <out_dir>
Inputs (any may be missing): tree_d1.json (all clips, 1 follow-up decision + UNDO), tree_d2.json (depth-2 subset),
rl_d1.json, rl_d2.json. Numbers are copied from the JSONs only; nothing is typed by hand."""
import json
import os
import sys
import time

R, O = sys.argv[1], sys.argv[2]
NL = chr(10)


def J(n):
    p = os.path.join(R, n)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    if n.startswith("tree") and "gates" not in d:
        return None
    if n.startswith("rl") and "conditions" not in d:
        return None
    return d


d1, d2, r1, r2 = J("tree_d1.json"), J("tree_d2.json"), J("rl_d1.json"), J("rl_d2.json")
NOW = time.strftime("%Y-%m-%d %H:%M KST")


def ci(b, k="mean"):
    if b is None:
        return "—"
    return "%+.2f [%+.2f, %+.2f]" % (b["mean"], b["lo"], b["hi"])


def pf(p):
    return "<0.0001" if p < 1e-4 else "%.4f" % p


def verdict(b, thr=0.0):
    if b is None:
        return "—"
    if b["lo"] > 0 and b["mean"] >= thr:
        return "유의한 이득"
    if b["hi"] < 0:
        return "유의한 손해"
    return "유의하지 않음(동등성은 판정 못 함)"


def label(d):
    if d is None:
        return ""
    s = "**합성 점수 단위시험(결과 아님)**" if d.get("synthetic") else "실제 파일럿 트리(judge 채점)"
    return "%s · 수집 %s · 사용 clip %d · 후속 결정 최대 %d회" % (s, "+".join(d["names"]), d["n_clips"], d.get("max_depth", 2))


def data_block(d):
    if d is None:
        return "- (데이터 없음: 아직 채점이 끝나지 않았다)\n"
    ex = {}
    for v in d["excluded"].values():
        k = v.split(" ")[0] + " " + (v.split(" ")[1] if len(v.split(" ")) > 1 else "")
        ex[k] = ex.get(k, 0) + 1
    return ("- %s\n- 범주: %s\n- 제외 clip %d (%s)\n- 후속 결정이 2번 가능한 clip(S1과 S1.a 둘 다 수리 가지가 실행됨): %d\n- 관측 특징 추출 시간(검증기 비용, 노드당 CPU): 평균 %.2f s, p95 %.2f s (n=%d)\n" %
            (label(d), ", ".join("%s %d" % kv for kv in d["categories"].items()), len(d["excluded"]),
             ", ".join("%s %d" % kv for kv in ex.items()) or "없음", d["n_two_followups"], d["verifier_sec_per_node"]["mean"],
             d["verifier_sec_per_node"]["p95"], d["verifier_sec_per_node"]["n"]))


def gate_rows(d):
    if d is None:
        return ""
    L = ["| 게이트 | 지표 | 평균 [95% CI] | p(양측) | Holm p | 기준 | 판정 |", "|---|---|---|---:|---:|---|---|"]
    for g in ("G1", "G2", "G3", "G4", "G5"):
        x = d["gates"][g]
        extra = ""
        if g == "G2":
            extra = "; 최빈 행동과 다른 clip %.0f%%" % (100 * x["frac_not_modal"])
        if g == "G4":
            extra = "; S1 선택이 다른 clip %.0f%%" % (100 * x["frac_diff_S1_choice"])
        L.append("| %s | %s%s | %s | %s | %s | %s | %s |" % (g, x["metric"], extra, ci(x), pf(x["p_two"]), pf(x["p_holm"]), x["threshold"],
                                                               "통과" if x["pass"] else "실패"))
    return "\n".join(L)


def pol_table(d, keys=None):
    if d is None:
        return ""
    L = ["| 정책 | V(v23) | IF | CR | EM(maj) | 비용(분) | U | 첫 행동(S1) |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for k, v in d["policies"].items():
        if keys and not any(k.startswith(x) for x in keys):
            continue
        m = v["mean"]; fa = v.get("first_action_freq")
        fs = ", ".join("%s %.0f%%" % (a, 100 * p) for a, p in fa.items() if p > 0) if fa else "—"
        L.append("| %s | %.2f | %.2f | %.2f | %.1f | %.2f | %.2f | %s |" % (k, m["V"], m["IF"], m["CR"], m["EM"], m["cost"], m["U"], fs))
    return "\n".join(L)


def gains_table(d):
    if d is None:
        return ""
    L = ["| 비교 | ΔU [95% CI] | ΔV | ΔIF | ΔCR | ΔEM | Δ비용(분) | 판정(U) |", "|---|---|---|---|---|---|---|---|"]
    for k, g in d["gains"].items():
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (k, ci(g["U"]), ci(g["V"]), ci(g["IF"]), ci(g["CR"]), ci(g["EM"]), ci(g["cost"]), verdict(g["U"])))
    return "\n".join(L)


# ------------------------------------------------------------------ OBSERVABILITY
def observability():
    s = ["# OBSERVABILITY_ANALYSIS — 편집 결과 관측에 행동 선택 정보가 있는가 (G3)", "", "작성 %s · 서버 `~/aecrl/phase2/seqenv/analysis/` (`feats_edit.py`, `treedata.py`, `tree_analysis.py`). CPU만 썼다. 분석 결과는 탐색적이며, G3 판정만 PREREG_GATES.md의 기준을 그대로 적용했다(사전 등록 판정은 120-clip 전체 트리 기준)." % NOW, ""]
    s += ["## 1. 상태 정의 (배포 시 관측 가능한 것만)", "",
          "| 상태 | 포함 블록 |", "|---|---|",
          "| S0 | 지시문: CLAP 텍스트 임베딩 → fold 학습부 PCA 8 + 단어 수·턴 수·입력 오디오 수 |",
          "| S1 | S0 + 원본 오디오: 레벨(RMS dB, 무음 비율, 동적 범위, 길이, 클리핑), CLAP zero-shot 10개 프롬프트, 지시문–원본 CLAP 유사도, 지시문에서 뽑은 제거/추가 대상의 CLAP 유사도 |",
          "| S2 | S1 + 현재(편집된) 오디오의 같은 특징 |",
          "| S3 | S2 + 원본·부모 대비 차이: 스펙트럼 거리(전체/편집 구간 안/밖), 구간 안팎 에너지 변화, 바뀐 프레임 비율(구간 밖 = 비편집 구간 손상), 동일 샘플 비율, CLAP 코사인(원본–현재, 부모–현재), zero-shot 변화, 지시문 정렬 변화, 대상 소리 존재 변화(제거 대상↓·추가 대상↑ = progress) |",
          "| S4 | S3 + 편집 이력·실패 특징: 도구 목록, 실패 호출 수, Read 호출 수, 무변화 여부, REPAIR_VERIFY 청취 결과의 'no' 수, 경로의 행동 열·no-op 수, 깊이, 누적 라우터 비용 |",
          "| S4−cur (절제) | S0+S1+이력 (현재 오디오와 차이 특징 제거) |", "",
          "judge 점수, rubric, 실행하지 않은 가지의 결과, 미래 오디오는 어떤 상태에도 넣지 않았다. ASR 변화 특징은 넣지 않았다(CPU Whisper 비용 대비 시간 부족; 후속 과제).", ""]
    for nm, d in (("전체 clip, 후속 결정 1회(+UNDO)", d1), ("깊이 2 부분집합", d2)):
        s += ["## 2. 데이터 — %s" % nm, "", data_block(d)]
        if d is None:
            continue
        g = d["gates"]["G3"]; ob = d["observability"]
        s += ["### G3 (사전 등록 지표)", "",
              "- 정책: S1의 S4 특징만으로 {STOP, UNDO, RR, RV} 중 하나를 고르는 CV 정책(범주 층화·원본 오디오 그룹 5-fold, 5회 반복, ridge 회귀로 즉시 U(v1) 예측 → argmax), 평가는 v23, 비용 포함 U.",
              "- **CV 정책 − 최선 고정 행동 = %s J점, p=%s, Holm p=%s → %s** (기준: 평균 ≥ +0.5, CI 하한 > 0, Holm p < 0.05)." % (ci(g), pf(g["p_two"]), pf(g["p_holm"]), "통과" if g["pass"] else "실패"),
              "- 관측 가치(보고만): 같은 모형에서 S4 − S0 = %s, S4 − S1 = %s." % (ci(g["observation_value_vs_S0"]), ci(g["observation_value_vs_S1"])), "",
              "### 상태 사다리: one-step 정책의 U(v23)", "", pol_table(d, ["P3 "]), "",
              "### 예측 가능성 (hindsight 라벨, v1)", "",
              "- 라벨 1 '수리가 최종 효용을 높인다' = S1 아래 수리 하위 트리 최선 U(v1) > U(S1 STOP)(v1). 기저율 %.2f." % ob["base_rate_repair_helps"],
              "- 라벨 2 'UNDO(원본 제출)가 S1보다 낫다' 기저율 %.2f." % ob["base_rate_undo_helps"],
              "- 라벨 3 최선 S1 행동 분포: %s." % ob["best_action_dist"], "",
              "| 상태 | AUC 수리 이득 [CI] | AUC UNDO 이득 [CI] | 최선 행동 정확도 − 최빈 기준 [CI] (최빈 기준) |", "|---|---|---|---|"]
        for st, x in ob["states"].items():
            a1 = x.get("repair_helps_auc"); a2 = x.get("undo_helps_auc"); ba = x["best_action_acc"]
            s.append("| %s | %s | %s | %s (%.2f) |" % (st, "%.3f [%.3f, %.3f]" % (a1["auc"], a1["lo"], a1["hi"]) if a1 else "—",
                                                       "%.3f [%.3f, %.3f]" % (a2["auc"], a2["lo"], a2["hi"]) if a2 else "—", ci(ba), ba["majority_baseline"]))
        s += ["", "AUC CI는 clip 단위 범주 층화 bootstrap 2,000회다. 같은 clip 안의 가지는 독립이 아니므로 clip을 단위로 했다.", ""]
    s += ["## 3. 해석 규칙과 한계", "",
          "- '유의하지 않음'은 '효과 없음'의 증거가 아니다. clip 수가 적어 CI가 넓다.",
          "- 라벨은 v1으로 만들고 정책은 v23으로 평가했다(vote-split crossfit). 같은 judge의 다른 표이므로 judge 고유 편향은 남는다.",
          "- 지시문 대상 추출은 정규식이다(놓친 대상은 0으로 둔다). CLAP은 laion/clap-htsat-unfused(CPU)다.",
          "- 기존 CascadeEnv에서 편집 전 특징의 성공 예측 AUC는 ≈0.54였다. 위 표의 S0/S1 행이 같은 질문의 새 데이터 버전이고, S2–S4가 '실제 편집 결과를 본 뒤' 버전이다."]
    return "\n".join(s) + "\n"


# ------------------------------------------------------------------ NON-MYOPIC
def nonmyopic():
    s = ["# NON_MYOPIC_ANALYSIS — 순차 계획의 가치 (G4)", "", "작성 %s · `tree_analysis.py`. 학습 정책은 모두 clip 그룹 5-fold CV의 out-of-fold 값(5회 반복 평균)이다. 선택·학습 표적 v1, 평가 v23. U = V − 5.09·라우터 분." % NOW, "",
         "## 정책 정의", "",
         "| 정책 | 정의 |", "|---|---|",
         "| P0 | INITIAL_EDIT 후 STOP (initial-only) |",
         "| P1 | 고정 행동열 중 학습 fold 평균 U(v1)가 최고인 것 |",
         "| P2 | one-shot 지도: 초기 상태(S1 = 지시문+원본) 특징으로 행동열 전체를 미리 고른다(관측 없이 open-loop) |",
         "| PA | 초기 결정만: 초기 특징으로 편집 결과 제출(S1) vs 원본 제출(UNDO) |",
         "| P3 [S] | 관측 기반 지도 one-step: S1을 관측한 뒤 {STOP, UNDO, RR, RV} 하나를 고르고 끝 |",
         "| P4 | greedy: 매 노드에서 '즉시' 예측 값(자식에서 바로 멈출 때의 U)으로 고르고, 다음 노드에서 다시 관측·결정 |",
         "| P5 | lookahead(FQI): 수리 행동의 Q 표적 = 자식 노드에서의 max Q̂(예측값; 학습 fold의 실제 종료 보상만 사용). 시험 clip의 미실행 가지 값은 쓰지 않는다 |",
         "| P6 | 순차 RL (SEQUENTIAL_RL_TRAINING.md) |",
         "| P7 | hindsight 트리 oracle: 트리 전체에서 v1 최고 노드를 고르고 v23으로 평가 — **상한**. P7'은 같은 judge(maj)로 고르고 채점해 낙관 편향이 더 크다 |", ""]
    ts = os.path.join(R, "tree_stats.txt")
    if os.path.exists(ts):
        s += ["## 실행된 트리의 구조 (점수 불필요, `tree_stats.py`)", "", "```", open(ts).read().strip(), "```", "",
              "- no-op = 행동 뒤 상태 md5가 부모와 같다(REPAIR_VERIFY에서 청취기가 고칠 것을 찾지 못한 경우가 대부분). no-op 가지는 비용만 쓰고 결과가 같으므로 그 행동의 선택 가치는 '비용을 들일지'뿐이다.", ""]
    for nm, d in (("전체 clip, 후속 결정 1회(+UNDO)", d1), ("깊이 2 부분집합(후속 결정 2회)", d2)):
        s += ["## %s" % nm, "", data_block(d)]
        if d is None:
            continue
        g = d["gates"]["G4"]
        s += ["### 측정한 정책", "", pol_table(d), "",
              "### G4 (사전 등록, 사후 점수 사용 → 상한)", "",
              "- lookahead − greedy = %s J점, S1 선택이 다른 clip %.0f%%, Holm p=%s → **%s** (기준 ≥ +0.5, CI 하한 > 0, 다른 clip ≥ 10%%)." % (ci(g), 100 * g["frac_diff_S1_choice"], pf(g["p_holm"]), "통과" if g["pass"] else "실패"),
              "- 이 값은 사후 점수로 고른 것이라 RL 이득이 아니다. 배포 가능한 대응물은 아래 C(P5 − P4)다.", "",
              "### 이득 분해 (clip 단위 paired bootstrap 10,000, 범주 층화)", "", gains_table(d), "",
              "- A = 초기 결정 이득, B = 관측 이득, C = 순차 계획 이득(P5 − P4; RL과 관련된 몫). 비용만 줄고 V가 같으면 품질 이득이 아니다(ΔV·ΔIF·ΔCR 열을 따로 본다).", ""]
    s += ["## 사전 등록 게이트 전체 (참고: 판정 주체는 파일럿 소유자의 gates.py)", ""]
    for nm, d in (("전체 clip", d1), ("깊이 2 부분집합", d2)):
        if d:
            s += ["### %s" % nm, "", gate_rows(d), ""]
    s += ["- G1–G5는 이 분석 코드로 독립 계산한 값이다. 파일럿 소유자의 `gates.py` 결과와 다르면 소유자 값을 우선하고 차이를 기록한다.",
          "- μ 해석: PREREG §1의 μ_pts = 100·0.5·μ* = 5.09 J점/분을 기본으로 썼다. G5의 'μ=μ*'는 2배(10.19)로 따로 보고했다."]
    return "\n".join(s) + "\n"


# ------------------------------------------------------------------ RL
def rl_block(r):
    if r is None:
        return ["- (아직 실행 전)", ""]
    s = ["- 라벨: **%s** · 수집 %s · clip %d · fold %d (fold seed %d) · seed %d · update %d · 예산 B = %d" % (r["label"], "+".join(r["names"]), r["n_clips"], r["n_folds"], r["fold_seed"], r["seeds"], r["updates"], r["max_depth"]), ""]
    s += ["| 조건 (algo·보상·상태·B·보상 순서) | U(v23) | V | IF | CR | EM | 비용 | vs P0 | vs 항상 원본(편집 안 함) | vs P4 greedy | vs P5 FQI | S0 행동 | S1 행동 | 깊이2 행동 |", "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|"]
    for k, v in sorted(r["conditions"].items()):
        m = v["mean"]
        s.append("| %s | %.2f | %.2f | %.2f | %.2f | %.1f | %.2f | %s | %s | %s | %s | %s | %s | %s |" % (k, m["U"], m["V"], m["IF"], m["CR"], m["EM"], m["cost"], ci(v["vs_P0"]), ci(v.get("vs_identity")), ci(v["vs_P4"]), ci(v["vs_P5"]), v["action_at_S0"], v["action_at_S1"], v["action_at_depth2"]))
    b = r["baselines_same_folds"]
    s += ["", "같은 fold의 기준선 U(v23): 항상 원본 %.2f, P0 %.2f, P3 %.2f, P4 %.2f, P5 %.2f." % (r.get("identity", {}).get("mean", {}).get("U", float("nan")), r["P0"]["mean"]["U"], b["P3"]["mean"]["U"], b["P4"]["mean"]["U"], b["P5"]["mean"]["U"]), ""]
    return s


def case_lines():
    d = d2 if d2 else d1
    if d is None:
        return ["- 채점된 트리가 없어 판정하지 않았다."]
    g = (d1 or d)["gates"]
    G4 = d["gates"]["G4"]; C = d["gains"]["C sequential-planning gain: P5 - P4 [S4]"]["U"]
    out = ["- 사용한 근거: G1–G3·G5는 전체 clip(후속 결정 1회) 분석, G4와 C는 %s 분석." % ("깊이 2 부분집합" if d2 else "전체 clip")]
    if not (g["G1"]["pass"] and g["G2"]["pass"]):
        case = "Case D (환경 병목): G1 또는 G2 실패 — 수리로 얻을 headroom이나 행동 간 차이가 통계적으로 확인되지 않았다. 순차 RL을 주장하지 않는다."
    elif not g["G3"]["pass"]:
        case = "Case C (상태 병목): G1·G2 통과, G3 실패 — 관측 특징으로 행동을 고를 수 없다. 특징 보강 전 RL 학습은 근거가 없다."
    elif not (G4["pass"] and C["lo"] > 0):
        case = "Case B (문맥 밴딧으로 충분): G1–G3 통과, 비근시안 가치(G4 또는 C) 미확인 — S1 한 번의 선택(밴딧/지도 수리)만 정당화된다."
    else:
        case = "Case A (순차 가치 있음): G1–G4 통과이고 배포 가능한 C(P5 − P4)의 CI 하한 > 0."
    out.append("- **" + case + "**")
    out.append("- G4(사후 상한) %s, C(P5−P4, 예측값) %s." % (ci(G4), ci(C)))
    out.append("- 이 판정과 무관하게 RL 학습 결과는 위에 그대로 보고했다. Case B–D에서 RL 결과는 '순차 RL의 이득'이 아니라 '같은 캐시 트리 위에서 정책 경사로 배운 밴딧/정지 규칙'으로 읽어야 한다.")
    out.append("- 비근시안 문제로 만들 수 있는 행동 후보(트리 구조 통계 근거): REPAIR_VERIFY는 대부분 no-op이라 두 번째 결정의 선택지가 사실상 '비용을 들일지'뿐이다. 실제로 다음 결정의 가치를 바꾸는 행동은 (1) 실패한 도구를 금지하고 다시 계획하는 SWITCH_TOOL(라우터의 rejected 목록 주입 인터페이스 필요), (2) 수치 인자(gain_db 등)를 단계적으로 바꾸는 ADJUST_PARAMETER, (3) 다중 지시문을 하위 지시 단위로 나눠 순서대로 실행하는 부분 편집(앞 단계 결과가 뒤 단계 선택을 바꾼다)이다. 에피소드를 인위적으로 늘리는 것은 하지 않았다.")
    return out


def rl_training():
    s = ["# SEQUENTIAL_RL_TRAINING — 캐시된 실제 트리 위 RL 학습 (pilot)", "", "작성 %s · `rl_tree.py`. **cached real-tree training (pilot)**: 실제로 실행된 가지만 행동으로 열린다. 합성 점수 단위시험(`results/UNITTEST_*.json`)은 파이프라인 확인용이며 결과로 쓰지 않는다." % NOW, "",
         "## 환경", "",
         "- 노드 = 파일럿 트리의 실제 상태(오디오 md5). S0: {STOP(편집 안 함), EDIT(→ 실행된 INITIAL_EDIT 결과 S1)}. S1·S1.a: {STOP, UNDO(부모 제출 후 종료), RR, RV} — RR/RV는 그 가지가 실행·채점된 경우에만 마스크가 열린다. 남은 예산이 0이면 STOP/UNDO만.",
         "- 종료 보상: 제출 노드의 FINALIZE(preserve) 출력 점수(소유자 기록 그대로) − 5.09·(가장 깊이 실행한 노드까지의 라우터 분). 중간 보상 0. 학습은 v1 성분, 평가는 v23(crossfit). R0 = 0.5IF+0.5CR, R1 = 0.6IF+0.4CR, R2 = R1 + 0.1·EM(×100). 최적화 때만 /10 스케일.",
         "- 관측: 현재 노드의 S4 특징(학습 fold에서 표준화) + 지시문 PCA8 + 깊이 one-hot + 남은 예산.",
         "- 분할: 범주 층화·원본 오디오 그룹 단위 fold. 같은 clip의 노드(지시문, 원본, 부모 상태)는 한 fold에만 있다. RL-test 300 clip은 로드 단계에서 assert로 막았다(파일럿 clip은 RL-dev).",
         "- 알고리즘: 강의 구현 그대로 import — REINFORCE+가치 baseline(`algos/reinforce/reinforce.py`), 마스크 PPO-clip+GAE(`algos/PPO-clip…/ppo.py`). 은닉층 (32,32), CPU 1 thread/run.", ""]
    for nm, r in (("후속 결정 1회(+UNDO), 전체 clip", r1), ("후속 결정 2회, 깊이 2 부분집합", r2)):
        s += ["## %s" % nm, ""] + rl_block(r)
        if r:
            ex = r["examples"]
            s += ["### 학습 기록 (fold 0, seed 0)", "", "| 조건 | 학습 clip | 에피소드 | 전이 | 파라미터 갱신 | 체크포인트 reload (sha/행동/U 일치) | 마지막 return(학습 보상, J점) |", "|---|---:|---:|---:|---|---|---:|"]
            for e in ex:
                j = e["job"]; ck = e.get("checkpoint") or {}
                lr = e["log"][-1] if e["log"] else {}
                s.append("| %s %s %s | %d | %d | %d | %s (%s→%s) | %s/%s/%s | %s |" % (j["algo"], j["reward"], j["state"], e["n_train_clips"], e["train_episodes"], e["train_transitions"],
                                                                         e["sha_init"] != e["sha_trained"], e["sha_init"], e["sha_trained"], ck.get("reload_same_sha"), ck.get("reload_same_actions"), ck.get("reload_same_U"),
                                                                         "%.2f" % lr["ret"] if lr.get("ret") is not None else "—"))
            s += ["", "학습 곡선(return, policy/value loss, 정규화 엔트로피)은 `results/%s`의 `examples[].log`, 실행별 검증 U는 `runs`에 있다. 체크포인트: `analysis/checkpoints/*_init.pt`, `*_trained.pt`." % ("rl_d1.json" if r is r1 else "rl_d2.json"), ""]
    s += ["## Case 판정 (PREREG §4 결정 규칙에 맞춘 분석 측 판정)", ""] + case_lines() + [""]
    s += ["## 한계", "", "- 학습 clip이 수십~백 개 수준이다. 같은 clip을 여러 번 도는 에피소드 수는 독립 표본 수가 아니다. 독립 단위는 clip이다.",
          "- 가지가 2개(RR, RV)뿐이고 많은 RV가 no-op(청취기가 고칠 것을 못 찾음)이라 행동 공간이 작다."]
    return "\n".join(s) + "\n"


def contribution():
    s = ["# RL_CONTRIBUTION_ANALYSIS — RL이 무엇을 배웠는가", "", "작성 %s · `rl_tree.py` 절제 조건(REINFORCE, R0). 모든 비교는 clip 단위 paired bootstrap(범주 층화)." % NOW, ""]
    for nm, r in (("후속 결정 1회(+UNDO)", r1), ("후속 결정 2회", r2)):
        s += ["## %s" % nm, ""]
        if r is None:
            s += ["- (아직 실행 전)", ""]; continue
        C = r["conditions"]
        main = [k for k in C if k.startswith("reinforce|R0|S4|B%d|real" % r["max_depth"])]
        mk = main[0] if main else None
        s += ["| 절제 | U(v23) | 주 조건 대비 ΔU | vs P0 | vs 항상 원본 | S0 행동 | S1 행동 분포 | 깊이2 행동 |", "|---|---:|---|---|---|---|---|---|"]
        import numpy as np
        for k, v in sorted(C.items()):
            if not k.startswith("reinforce|R0"):
                continue
            d = None
            if mk and k != mk:
                a = np.array(v["per_clip"]["U"]); b = np.array(C[mk]["per_clip"]["U"])
                d = "%+.2f" % float((a - b).mean())
            s.append("| %s | %.2f | %s | %s | %s | %s | %s | %s |" % (k, v["mean"]["U"], d or "(주 조건)", ci(v["vs_P0"]), ci(v.get("vs_identity")), v["action_at_S0"], v["action_at_S1"], v["action_at_depth2"]))
        s += ["", "- `|startS1` = INITIAL_EDIT를 강제하고 S1에서 시작(P0–P5와 같은 출발점). 그 외 조건은 S0에서 편집/건너뛰기부터 결정한다.", "- 상태 절제: S0(지시문만), S1(+원본), S3(현재 오디오+차이, 이력 없음), S4−cur(현재 오디오 제거). B 절제: 예산 1 vs 주 조건. 보상 순서 섞기(shuffled): 학습 clip 사이에서 보상 표를 섞은 대조군 — 이 조건과 차이가 없으면 정책은 보상의 clip별 구조를 배우지 못한 것이다.", ""]
        if mk:
            v = C[mk]
            pc = v["path_counts"]
            s += ["### 정책이 초기 선택만 배우는가", "", "- 주 조건 경로 분포(검증 clip×seed): %s" % ", ".join("%s %d" % kv for kv in sorted(pc.items(), key=lambda x: -x[1])),
                  "- S0에서의 선택(편집/건너뛰기): %s · S1에서의 선택: %s · 깊이 2에서의 선택: %s" % (v["action_at_S0"], v["action_at_S1"], v["action_at_depth2"]), ""]
    return "\n".join(s) + "\n"


def summary():
    s = ["# SUMMARY_SECTIONS — FOUR_HOUR_SUMMARY.md용 초안 (분석 담당)", "", "작성 %s. 숫자는 `analysis/results/*.json`에서 자동으로 옮겼다." % NOW, ""]
    d = d1 or d2
    s += ["## 기준선 비교표 (측정한 정책만)", ""]
    for nm, dd in (("전체 clip, 후속 결정 1회(+UNDO)", d1), ("깊이 2 부분집합", d2)):
        if dd:
            keys = ["P0", "P1", "P2", "PA0", "PA ", "P3 one-step supervised [S4]", "P3 one-step supervised [S0]", "P4 greedy multi-step [S4]", "P5 lookahead FQI (predicted) [S4]", "S0 identity", "P7"]
            s += ["### %s (%s)" % (nm, label(dd)), "", pol_table(dd, keys), ""]
            rr = r1 if dd is d1 else r2
            if rr:
                s += ["P6 순차 RL (같은 데이터, fold seed %d):" % rr["fold_seed"], "", "| P6 조건 | U | V | IF | CR | EM | 비용 | vs P4 |", "|---|---:|---:|---:|---:|---:|---:|---|"]
                for k, v in sorted(rr["conditions"].items()):
                    if "|S4|" in k and "|shuf" not in k and "|R0|" in k:
                        m = v["mean"]; s.append("| %s | %.2f | %.2f | %.2f | %.2f | %.1f | %.2f | %s |" % (k, m["U"], m["V"], m["IF"], m["CR"], m["EM"], m["cost"], ci(v["vs_P4"])))
                s.append("")
    s += ["## 순차 RL 기여 분해 (A/B/C)", ""]
    for nm, dd in (("후속 결정 1회(+UNDO)", d1), ("후속 결정 2회", d2)):
        if dd:
            G = dd["gains"]
            s += ["### %s" % nm, "",
                  "- A 초기 결정 이득: 편집 전 건너뛰기 결정 PA0 − P0 = ΔU %s → %s (ΔV %s, Δ비용 %s); 편집 뒤 UNDO 결정 PA − P0 = %s. 참고: 항상 원본 − P0 = %s, PA0 − 항상 원본 = %s" % (ci(G["A0 pre-edit skip decision: PA0 - P0"]["U"]), verdict(G["A0 pre-edit skip decision: PA0 - P0"]["U"]), ci(G["A0 pre-edit skip decision: PA0 - P0"]["V"]), ci(G["A0 pre-edit skip decision: PA0 - P0"]["cost"]), ci(G["A initial-decision gain: PA - P0"]["U"]), ci(G["identity (never edit) - P0"]["U"]), ci(G["PA0 - identity"]["U"])),
                  "- B 관측 이득 (P3[S4] − P3[S1]): ΔU %s → %s; vs one-shot(P2): %s" % (ci(G["B observation gain: P3[S4] - P3[S1]"]["U"]), verdict(G["B observation gain: P3[S4] - P3[S1]"]["U"]), ci(G["B' observation gain vs one-shot: P3[S4] - P2"]["U"])),
                  "- C 순차 계획 이득 (P5 − P4, S4): ΔU %s → %s (ΔV %s, Δ비용 %s)" % (ci(G["C sequential-planning gain: P5 - P4 [S4]"]["U"]), verdict(G["C sequential-planning gain: P5 - P4 [S4]"]["U"]), ci(G["C sequential-planning gain: P5 - P4 [S4]"]["V"]), ci(G["C sequential-planning gain: P5 - P4 [S4]"]["cost"])),
                  "- 상한: P7 − P0 = %s (사후 선택, RL 이득 아님)" % ci(G["P7 oracle - P0 (upper bound)"]["U"]), ""]
            rr = r1 if dd is d1 else r2
            if rr:
                for k, v in sorted(rr["conditions"].items()):
                    if "|S4|" in k and "|shuf" not in k and "|R0|" in k:
                        s.append("- C' RL (%s%s) − P4 greedy: %s → %s; − P5: %s; − 항상 원본: %s; S0 행동 %s, S1 행동 %s" % (k.split("|")[0], ", S1 시작(편집 강제)" if k.endswith("startS1") else ", S0 시작(편집/건너뛰기 포함)", ci(v["vs_P4"]), verdict(v["vs_P4"]), ci(v["vs_P5"]), ci(v.get("vs_identity")), v["action_at_S0"], v["action_at_S1"]))
                s.append("")
    s += ["## 게이트 (분석 측 독립 계산)", ""]
    if d1:
        s += [gate_rows(d1), ""]
    s += ["## 실패 분석", "", "- (make_reports가 채우지 않는다: FAILURE_NOTES 절은 수동 요약을 아래에 덧붙인다)", ""]
    return "\n".join(s) + "\n"


os.makedirs(O, exist_ok=True)
for fn, f in (("OBSERVABILITY_ANALYSIS.md", observability), ("NON_MYOPIC_ANALYSIS.md", nonmyopic), ("SEQUENTIAL_RL_TRAINING.md", rl_training),
              ("RL_CONTRIBUTION_ANALYSIS.md", contribution), ("SUMMARY_SECTIONS.auto.md", summary)):
    txt = f()
    nf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes", fn)
    if os.path.exists(nf):
        txt += NL + open(nf, encoding="utf-8").read()
    open(os.path.join(O, fn), "w", encoding="utf-8").write(txt)
    print("wrote", fn)
ns = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes", "SUMMARY_SECTIONS.md")
if os.path.exists(ns):
    auto = summary().split(NL, 2)[2]
    open(os.path.join(O, "SUMMARY_SECTIONS.md"), "w", encoding="utf-8").write(
        open(ns, encoding="utf-8").read() + NL + NL + "---" + NL + NL + "# 부록: 자동 생성 표 (results/*.json에서 옮김)" + NL + NL + auto)
    print("wrote SUMMARY_SECTIONS.md")
