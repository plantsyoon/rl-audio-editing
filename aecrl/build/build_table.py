# -*- coding: utf-8 -*-
"""Build the logged clip x arm table (the simulator) from read-only score/trace files.

Sources (read only, no audio is opened):
  ~/aec-agent-v2/outputs/<ARM>_1686/{traces/<id>.json, scores/per_sample.json, scores/results.jsonl}
  ~/aec/outputs/identity_baseline/{per_sample.json, results.jsonl}     (identity = arm 0)
  ~/aec-agent-v2/splits/MMAE-meta-eval1686.json                        (instruction text, messages)

Output: ~/aecrl/data/table.npz + ~/aecrl/data/table_meta.json + ~/aecrl/data/build_report.md

Rules (MDP_FORMULATION v2 §1, §4.1):
  * IF/CR are NaN when the clip has no rubric of that category (official _mean -> None).
  * has_prediction=False keeps the official value (rubric score 0) and is a separate flag.
  * official sample macro is reproduced and asserted (E15 40.56/83.56, identity 26.09/93.97).
  * soft = per-rubric mean of the 3 judge votes; v1 = first vote; v23 = mean of votes 2,3.
"""
import collections
import hashlib
import json
import os
import sys

import numpy as np

H = os.path.expanduser("~")
V2 = H + "/aec-agent-v2/outputs/"
ID_DIR = H + "/aec/outputs/identity_baseline/"
META = H + "/aec-agent-v2/splits/MMAE-meta-eval1686.json"
OUT = H + "/aecrl/data/"

# arm 0 = identity (no edit). Deployable arms first, then the non-deployable extension arms.
ARMS = ["identity", "E15", "E12", "E13", "E10", "E10b", "E5b", "E5bR", "E5bR2"]
DEP = ["E15", "E12", "E13"]
EXT = ["E10", "E10b", "E5b", "E5bR", "E5bR2"]

READ = {"transcribe", "detect_events", "diarize", "describe", "analyze_music"}
SAMT = {"separate", "residual", "gain_stem"}
AUK = {"generative_edit"}
TTA = {"generate_sound"}
DSP = {"volume", "speed", "pitch", "cut", "mute", "insert", "mix", "repeat", "stretch_span",
       "reverb", "eq", "fade", "normalize", "reverse"}
# unit index for the tool-count cost model
UNITS = ["read", "sam", "auk", "tta", "dsp", "other", "llm"]
FAM = ["gen", "sam", "dsp", "tta", "none"]          # edit-tool family one-hot

PHI_NAMES = (["n_tool", "n_read", "n_sep", "n_auk", "n_llm_rounds", "fallback_used", "budget_hit",
              "error", "n_failure_kinds", "n_alternates", "gate_block", "n_no_tool_call",
              "n_llm_loop_error", "n_llm_text_stop", "n_edit_tools", "n_step_errors"]
             + ["first_" + f for f in FAM] + ["last_" + f for f in FAM]
             + ["span_total_sec", "n_spans", "preserve_applied", "length_changed"])
# columns that must never enter a state (asserted by rl/featurize.py too)
FORBIDDEN_TRACE_KEYS = {"modality", "e10", "e10b", "instruction_augmented", "forced_read",
                        "forced_a", "forced_b", "forced_c", "reduction"}


def fam(tool):
    if tool in AUK:
        return "gen"
    if tool in SAMT:
        return "sam"
    if tool in DSP:
        return "dsp"
    if tool in TTA:
        return "tta"
    return "none" if tool is None else "dsp"     # unknown edit tools (swap/move/...) -> dsp-like


def unit_of(tool):
    if tool in READ:
        return "read"
    if tool in SAMT:
        return "sam"
    if tool in AUK:
        return "auk"
    if tool in TTA:
        return "tta"
    if tool in DSP:
        return "dsp"
    return "other"


def arm_dir(a):
    return ID_DIR if a == "identity" else V2 + a + "_1686/"


def load_scores(a):
    d = arm_dir(a)
    ps_p = d + "scores/per_sample.json" if os.path.isdir(d + "scores") else d + "per_sample.json"
    rs_p = d + "scores/results.jsonl" if os.path.isdir(d + "scores") else d + "results.jsonl"
    ps = {x["sample_id"]: x for x in json.load(open(ps_p))}
    rub = collections.defaultdict(dict)       # id -> rubric_id -> row(summary)
    with open(rs_p) as f:
        for line in f:
            x = json.loads(line)
            votes = [v for v in (x.get("scores") or []) if v in (0, 1)]
            rub[x["sample_id"]][x["rubric_id"]] = (
                x["category"], int(x.get("score") == 1), votes)
    return ps, rub, ps_p, rs_p


def trace_features(t):
    steps = t.get("steps") or []
    tools = [s for s in steps if s.get("stage") == "tool"]
    stage = collections.Counter(s.get("stage") for s in steps)
    cnt = collections.Counter(unit_of(s.get("tool")) for s in tools)
    fb = t.get("fallback_used")
    if isinstance(fb, dict) and fb.get("tool"):
        cnt[unit_of(fb["tool"])] += 1          # keyword fallback executes one more tool
    tim = t.get("timing") or {}
    n_llm = tim.get("n_llm_rounds_est")
    if n_llm is None:
        n_llm = len(tools) + 1
    cnt["llm"] = n_llm
    edit = [s.get("tool") for s in tools if s.get("tool") not in READ]
    if isinstance(fb, dict) and fb.get("tool"):
        edit.append(fb["tool"])
    first = fam(edit[0]) if edit else "none"
    last = fam(edit[-1]) if edit else "none"
    spans = t.get("changed_spans") or []
    span_tot = float(sum(max(0.0, float(b) - float(a)) for a, b in spans)) if spans else 0.0
    pres = str(t.get("preserve") or "")
    lenchg = any(bool(s.get("length_changed")) for s in tools)
    phi = [len(tools) + (1 if isinstance(fb, dict) and fb.get("tool") else 0),
           cnt["read"], tim.get("n_sep_calls", cnt["sam"]), tim.get("n_auk_calls", cnt["auk"]), n_llm,
           float(bool(fb)), float(bool(t.get("budget_hit"))), float(bool(t.get("error"))),
           len(t.get("failure_kinds") or {}), len(t.get("alternates_used") or []),
           float(t.get("gate_block") or 0), stage["no_tool_call"], stage["llm_loop_error"],
           stage["llm_text_stop"], len(edit), sum(1 for s in tools if s.get("error"))]
    phi += [float(first == f) for f in FAM] + [float(last == f) for f in FAM]
    phi += [span_tot, len(spans), float(pres.startswith("적용")), float(lenchg)]
    assert len(phi) == len(PHI_NAMES)
    sig = hashlib.md5(json.dumps([(s.get("tool"), s.get("args")) for s in tools]
                                 + [("fb", fb.get("tool") if isinstance(fb, dict) else None)],
                                 sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    sam = t.get("sam_total") or tim.get("sam") or {}
    rule_flag = bool(t.get("error")) or stage["llm_loop_error"] > 0 or stage["no_tool_call"] > 0 \
        or bool(t.get("budget_hit")) or (bool(fb) and not spans)
    return dict(phi=phi, cnt=[cnt[u] for u in UNITS], wall=float(tim.get("wall_seconds", np.nan)),
                sam_cache_hits=float(sam.get("cache_hits", 0) or 0), sig=sig,
                has_timing=bool(tim), rule_flag=float(rule_flag),
                n_tool_timing=float(tim.get("n_tool_calls", np.nan)))


def main():
    meta = json.load(open(META))
    ids = [m["id"] for m in meta]
    N, A = len(ids), len(ARMS)
    idx = {i: n for n, i in enumerate(ids)}
    print("clips", N, "arms", A)

    IF = np.full((N, A), np.nan); CR = np.full((N, A), np.nan); EM = np.zeros((N, A))
    IFs = np.full((N, A), np.nan); CRs = np.full((N, A), np.nan)
    IF1 = np.full((N, A), np.nan); CR1 = np.full((N, A), np.nan)
    IF23 = np.full((N, A), np.nan); CR23 = np.full((N, A), np.nan)
    EM1 = np.zeros((N, A)); EM23s = np.zeros((N, A))
    IFp = np.zeros((N, A)); CRp = np.zeros((N, A))                   # pass counts (micro)
    nIF = np.zeros(N, int); nCR = np.zeros(N, int)
    has_pred = np.zeros((N, A), bool)
    nvotes_bad = np.zeros(A, int)
    rubric_sets = {}
    sources = {}
    for a_i, a in enumerate(ARMS):
        ps, rub, ps_p, rs_p = load_scores(a)
        sources[a] = [ps_p, rs_p]
        miss = [i for i in ids if i not in ps]
        assert not miss, (a, len(miss))
        for i in ids:
            n = idx[i]; x = ps[i]; r = rub[i]
            has_pred[n, a_i] = bool(x.get("has_prediction", True))
            IF[n, a_i] = np.nan if x["instruction_following"] is None else x["instruction_following"]
            CR[n, a_i] = np.nan if x["consistency"] is None else x["consistency"]
            EM[n, a_i] = float(x["exact_match"])
            rs = frozenset(r)
            if a_i == 0:
                rubric_sets[i] = rs
                nIF[n] = sum(1 for c, _, _ in r.values() if c == "Instruction Following")
                nCR[n] = sum(1 for c, _, _ in r.values() if c == "Consistency")
            else:
                assert rs == rubric_sets[i], ("rubric set differs", a, i)
            # recompute majority macro from rubric rows and check against per_sample
            for cat, M, S, S1, S23, P in (("Instruction Following", IF, IFs, IF1, IF23, IFp),
                                          ("Consistency", CR, CRs, CR1, CR23, CRp)):
                rows = [v for v in r.values() if v[0] == cat]
                if not rows:
                    assert np.isnan(M[n, a_i]), (a, i, cat)
                    continue
                maj = np.mean([v[1] for v in rows])
                assert abs(maj - M[n, a_i]) < 1e-9, (a, i, cat, maj, M[n, a_i])
                P[n, a_i] = sum(v[1] for v in rows)
                soft, v1, v23 = [], [], []
                for _, m_, votes in rows:
                    if len(votes) == 0:          # has_prediction False -> official score 0
                        soft.append(float(m_)); v1.append(float(m_)); v23.append(float(m_))
                        continue
                    if len(votes) < 3:
                        nvotes_bad[a_i] += 1
                    soft.append(float(np.mean(votes))); v1.append(float(votes[0]))
                    v23.append(float(np.mean(votes[1:])) if len(votes) > 1 else float(votes[0]))
                S[n, a_i] = np.mean(soft); S1[n, a_i] = np.mean(v1); S23[n, a_i] = np.mean(v23)
            allr = list(r.values())
            EM1[n, a_i] = float(all((v[2][0] if v[2] else v[1]) == 1 for v in allr))
            EM23s[n, a_i] = float(all(((np.mean(v[2][1:]) >= 0.5) if len(v[2]) > 1 else v[1]) for v in allr))
    assert (nIF + nCR > 0).all()

    # ---- traces / phi / tool counts (identity has no trace) ----
    dphi = len(PHI_NAMES)
    phi = np.zeros((N, A, dphi), np.float32); cnt = np.zeros((N, A, len(UNITS)), np.float32)
    wall = np.zeros((N, A)); samch = np.zeros((N, A)); rule = np.zeros((N, A))
    has_trace = np.zeros((N, A), bool); has_timing = np.zeros((N, A), bool)
    ntool_timing = np.full((N, A), np.nan)
    sig = np.empty((N, A), dtype="U16"); sig[:, 0] = "identity"
    x_cls_raw = [None] * N
    forbidden_seen = collections.Counter()
    for a_i, a in enumerate(ARMS):
        if a == "identity":
            continue
        for i in ids:
            n = idx[i]
            p = arm_dir(a) + "traces/%s.json" % i
            if not os.path.exists(p):
                sig[n, a_i] = "missing"
                continue
            t = json.load(open(p))
            for k in FORBIDDEN_TRACE_KEYS:
                if k in t:
                    forbidden_seen[(a, k)] += 1
            f = trace_features(t)
            has_trace[n, a_i] = True
            phi[n, a_i] = f["phi"]; cnt[n, a_i] = f["cnt"]; wall[n, a_i] = f["wall"]
            samch[n, a_i] = f["sam_cache_hits"]; sig[n, a_i] = f["sig"]; rule[n, a_i] = f["rule_flag"]
            has_timing[n, a_i] = f["has_timing"]; ntool_timing[n, a_i] = f["n_tool_timing"]
            if a == "E15":
                x_cls_raw[n] = t.get("classifier")

    # ---- context x: instruction text + observable input structure + E15 classifier ----
    texts, n_audio, n_turns, lens = [], [], [], []
    for m in meta:
        users = [msg for msg in m["messages"] if msg["role"] == "user"]
        tx = " ".join(c["text"] for msg in users for c in msg["content"] if c["type"] == "text")
        au = {c["audio_url"] for msg in users for c in msg["content"] if c["type"] == "audio"}
        texts.append(tx); n_audio.append(len(au)); n_turns.append(len(users)); lens.append(len(tx.split()))
    OPS = ["addition", "removal", "replacement", "extraction", "alteration", "reordering",
           "foreground change", "background change"]
    MODS = ["sound", "music", "speech"]
    RT = ["none", "transcribe", "detect_events", "diarize", "analyze_music", "describe"]
    cls_names = (["cls_op_" + o.replace(" ", "_") for o in OPS] + ["cls_mod_" + m for m in MODS]
                 + ["cls_needs_span", "cls_needs_ref"] + ["cls_read_" + r for r in RT])
    x_cls = np.zeros((N, len(cls_names)), np.float32)
    cls_missing = 0
    for n, c in enumerate(x_cls_raw):
        if not c:
            cls_missing += 1
            continue
        ops = c.get("operation") or []
        ops = ops if isinstance(ops, list) else [ops]
        for o in ops:
            if o in OPS:
                x_cls[n, OPS.index(o)] = 1
        for j, mm in enumerate(MODS):
            x_cls[n, 8 + j] = float(mm in str(c.get("modality") or ""))
        x_cls[n, 11] = float(bool(c.get("needs_span"))); x_cls[n, 12] = float(bool(c.get("needs_ref")))
        rt = c.get("read_tool") or "none"
        x_cls[n, 13 + (RT.index(rt) if rt in RT else 0)] = 1
    x_struct = np.array([lens, n_audio, n_turns], np.float32).T
    struct_names = ["instr_len_words", "n_input_audios", "n_turns"]

    # ---- meta (stratification / breakdown ONLY, never state) ----
    meta_complexity = np.array([m["complexity"] for m in meta])
    meta_modality = np.array([m["modality"] for m in meta])
    meta_ops = np.array(["|".join(sorted({o["operation"] for o in m["operations"]})) for m in meta])

    # ---- official macro reproduction ----
    def macro(a):
        j = ARMS.index(a)
        return (100 * np.nanmean(IF[:, j]), 100 * np.nanmean(CR[:, j]), 100 * EM[:, j].mean())
    def micro(a):
        j = ARMS.index(a)
        return (100 * IFp[:, j].sum() / nIF.sum(), 100 * CRp[:, j].sum() / nCR.sum())
    e15 = macro("E15"); idn = macro("identity")
    print("E15 macro", e15, "identity macro", idn)
    assert abs(e15[0] - 40.56) < 0.01 and abs(e15[1] - 83.56) < 0.01, e15
    assert abs(idn[0] - 26.09) < 0.01 and abs(idn[1] - 93.97) < 0.01, idn
    # official overall from taxonomy.json of E15 (exact)
    tax = json.load(open(V2 + "E15_1686/scores/taxonomy.json"))["overall"]
    assert abs(100 * tax["instruction_following"] - e15[0]) < 1e-6
    assert abs(100 * tax["consistency"] - e15[1]) < 1e-6
    assert abs(100 * tax["exact_match"] - e15[2]) < 1e-6
    # identity 26.80 provenance: official overall over all 2,000 clips
    tax_id = json.load(open(ID_DIR + "taxonomy.json"))["overall"]

    # ---- decomposed reward check (full 1,686) ----
    Nif, Ncr = np.isfinite(IF[:, 0]).sum(), np.isfinite(CR[:, 0]).sum()
    for a_i, a in enumerate(ARMS):
        assert (np.isfinite(IF[:, a_i]) == np.isfinite(IF[:, 0])).all()
        assert (np.isfinite(CR[:, a_i]) == np.isfinite(CR[:, 0])).all()
        R = 0.5 * N / Nif * np.nan_to_num(IF[:, a_i]) + 0.5 * N / Ncr * np.nan_to_num(CR[:, a_i])
        J = 0.5 * np.nanmean(IF[:, a_i]) + 0.5 * np.nanmean(CR[:, a_i])
        assert abs(R.mean() - J) < 1e-12, (a, R.mean(), J)

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(
        OUT + "table.npz", ids=np.array(ids), arms=np.array(ARMS),
        IF=IF, CR=CR, EM=EM, IF_soft=IFs, CR_soft=CRs, IF_v1=IF1, CR_v1=CR1, IF_v23=IF23, CR_v23=CR23,
        EM_v1=EM1, EM_v23=EM23s, IF_pass=IFp, CR_pass=CRp, n_IF_rub=nIF, n_CR_rub=nCR,
        has_pred=has_pred, has_trace=has_trace, has_timing=has_timing,
        phi=phi, phi_names=np.array(PHI_NAMES), cnt=cnt, units=np.array(UNITS),
        wall=wall, sam_cache_hits=samch, rule_flag=rule, trace_sig=sig, ntool_timing=ntool_timing,
        x_cls=x_cls, x_cls_names=np.array(cls_names), x_struct=x_struct, x_struct_names=np.array(struct_names),
        texts=np.array(texts), meta_complexity=meta_complexity, meta_modality=meta_modality, meta_ops=meta_ops)

    # ---- report ----
    rep = ["# build_table 보고 (자동 생성)", "",
           "clip %d, arm %d (%s). 오디오는 열지 않았다." % (N, A, ", ".join(ARMS)), "",
           "## 공식 sample macro 재현 (×100, NaN 제외, has_prediction=False는 공식대로 0점 포함)", "",
           "| arm | IF macro | CR macro | EMR | J | IF micro | CR micro | has_pred=False | trace 없음 | timing 없음 | 3표 미만 rubric |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a_i, a in enumerate(ARMS):
        m = macro(a); mi = micro(a)
        rep.append("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %d | %s | %s | %d |" % (
            a, m[0], m[1], m[2], (m[0] + m[1]) / 2, mi[0], mi[1], (~has_pred[:, a_i]).sum(),
            "-" if a == "identity" else (~has_trace[:, a_i]).sum(),
            "-" if a == "identity" else (has_trace[:, a_i] & ~has_timing[:, a_i]).sum(), nvotes_bad[a_i]))
    rep += ["", "## 결측 (모든 arm 공통, rubric 집합이 arm 간 동일함을 assert)", "",
            "- IF rubric 없는 clip: %d, CR rubric 없는 clip: %d, 둘 다 없음: %d" % (
                (~np.isfinite(IF[:, 0])).sum(), (~np.isfinite(CR[:, 0])).sum(),
                ((~np.isfinite(IF[:, 0])) & (~np.isfinite(CR[:, 0]))).sum()),
            "- rubric 총 %d (IF %d / CR %d)" % (nIF.sum() + nCR.sum(), nIF.sum(), nCR.sum()),
            "- 분해 보상 assert: 9 arm 모두 (1/N)Σ_i R_ij = J_j (오차 < 1e-12, 전체 1,686)", "",
            "## 확인 항목", "",
            "- identity 26.80 출처: `identity_baseline/taxonomy.json` overall = 2,000 clip sample macro "
            "IF %.2f / CR %.2f / EMR %.2f. eval1686 부분집합으로 다시 내면 26.09 / 93.97이다. 즉 26.80은 집합이 다른 값이고, 이 프로젝트 표에서는 쓰지 않는다." % (
                100 * tax_id["instruction_following"], 100 * tax_id["consistency"], 100 * tax_id["exact_match"]),
            "- E15 classifier 누락: %d / %d" % (cls_missing, N),
            "- 예측표 출처: `~/aec-agent-v2/src/classifier/e9_llm.py`. gpt-oss-20b에 지시문 텍스트와 입력 오디오 수만 넣는 zero-shot 호출이다(build()가 instruction, n_audio만 사용). 정답 라벨은 프롬프트에 들어가지 않는다. 다만 시스템 프롬프트 문구는 개발자가 정답과 비교해 고쳤다(재현율 측정 후 정정). → 분류기 특징은 **사용 가능**(배포 시 같은 호출로 얻을 수 있음), 한계로 '프롬프트가 이 데이터로 다듬어짐'을 적는다.",
            "- trace의 금지 키 출현(상태에 넣지 않음, 기록만): %s" % dict(collections.Counter({"%s:%s" % k: v for k, v in forbidden_seen.items()})),
            "- SAM cache_hits>0 비율: " + ", ".join("%s %.1f%%" % (a, 100 * (samch[:, j] > 0).mean()) for j, a in enumerate(ARMS) if j),
            "- trace 도구 수와 timing.n_tool_calls 불일치 clip: " + ", ".join("%s %d" % (a, int(np.nansum(np.abs(phi[:, j, 0] - (phi[:, j, 5] > 0) - ntool_timing[:, j]) > 0))) for j, a in enumerate(ARMS) if j),
            "",
            "## trace 동일성(도구·인자 시퀀스 해시 일치 비율, 배포 3팔)", ""]
    for a, b in (("E15", "E12"), ("E15", "E13"), ("E12", "E13"), ("E5b", "E5bR"), ("E5b", "E5bR2")):
        ja, jb = ARMS.index(a), ARMS.index(b)
        same = (sig[:, ja] == sig[:, jb]).mean()
        dj = np.abs((np.nan_to_num(IF[:, ja]) - np.nan_to_num(IF[:, jb]))) + np.abs(np.nan_to_num(CR[:, ja]) - np.nan_to_num(CR[:, jb]))
        rep.append("- %s vs %s: 시퀀스 동일 %.1f%%, 그중 점수(IF/CR) 완전 동일 %.1f%%" % (
            a, b, 100 * same, 100 * ((dj == 0) & (sig[:, ja] == sig[:, jb])).sum() / max(1, (sig[:, ja] == sig[:, jb]).sum())))
    open(OUT + "build_report.md", "w").write("\n".join(rep) + "\n")
    json.dump(dict(arms=ARMS, dep=DEP, ext=EXT, units=UNITS, phi_names=PHI_NAMES, x_cls_names=cls_names,
                   x_struct_names=struct_names, sources=sources, N=N, N_IF=int(Nif), N_CR=int(Ncr),
                   official={"E15": e15, "identity": idn, "identity_2000_overall": tax_id}),
              open(OUT + "table_meta.json", "w"), ensure_ascii=False, indent=1)
    print("\n".join(rep))


if __name__ == "__main__":
    sys.exit(main())
