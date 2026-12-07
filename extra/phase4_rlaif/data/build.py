"""Phase 4 데이터 만들기 (CPU, 읽기만). ~/aec-work 의 파일은 읽기만 하고 고치지 않는다.
  cd ~/aecrl/phase4/rlhf && ~/aecrl/.venv/bin/python data/build.py

출력 (data/):
  gb1.jsonl  — GB1 게인 6 팔. 행 = 클립, 행동 = 팔 6 개. 특징 (확인기 문항별 prob, 신호 측정) 과 심사기 라벨 (회차별 EM/IF/CR, soft).
  c11.jsonl  — train 255 의 11 후보 선택 (outputs/COMBO). 행 = 클립, 행동 = 고유 파형 (md5). 특징 = 확인기 combo k3 기록, 후보 출처.
  split.json — 원본 오디오 묶음 단위 분할. c11 의 30 % 묶음을 모델을 만들기 전에 봉인 (sealed_test). sha 를 적는다.
  audit.json — PREFERENCE_DATA_AUDIT.md 의 수치.
규칙: mirror_val·mirror_test·test500 겹침 53 의 ID 는 학습에 넣지 않는다 (GB1 mirror_val 21 은 'seen_mv' 로 따로 두고 학습·선택에 안 씀).
"""
import hashlib, itertools, json, os, random, sys
from collections import Counter, defaultdict

AW = os.path.expanduser("~/aec-work/newarch")
WAV = os.path.expanduser("~/aec/MMAE_data/wav")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)))
GA = ["A03", "A06", "A09", "A12", "A15", "A20"]
MAG = {a: float(a[1:]) for a in GA}
SPL = AW + "/splits/cat_mirror202/"


def ids(f):
    return {l.split()[0] for l in open(SPL + f) if l.strip()}


TRAIN, MV, MT, OV = ids("train.txt"), ids("mirror_val.txt"), ids("mirror_test.txt"), ids("test500_overlap_ids.txt")
_g = {}


def group(i):
    """원본 오디오 묶음: audio1.wav (없으면 audio.wav) 의 md5 앞 8 자."""
    if i not in _g:
        for n in ("audio1.wav", "audio.wav"):
            p = os.path.join(WAV, i, n)
            if os.path.exists(p):
                _g[i] = hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
                break
        else:
            _g[i] = "none_" + i
    return _g[i]


def maj(v):
    return 1.0 if sum(v) * 2 > len(v) else 0.0


def per_round(att, k):
    """att: 루브릭 → 6 시도 (회차 1 의 3 + 회차 2 의 3). 회차 k 의 루브릭 다수결."""
    return {r: maj(v[3 * k:3 * k + 3]) for r, v in att.items() if len(v) >= 3 * k + 3}


def lab_from_att(att, if_ids):
    o = {}
    for k in (0, 1):
        m = per_round(att, k)
        ifs = [m[r] for r in m if r in if_ids]
        crs = [m[r] for r in m if r not in if_ids]
        o["em%d" % k] = float(all(m.values())) if m else None
        o["if%d" % k] = sum(ifs) / len(ifs) if ifs else None
        o["cr%d" % k] = sum(crs) / len(crs) if crs else None
    return o


def if_rubrics():
    """MMAE 메타에서 루브릭별 범주 (IF/CR)."""
    M = json.load(open(os.path.expanduser("~/aec/MMAE/MMAE-meta.json")))
    o = {}
    for m in M:
        s = set()
        for j, r in enumerate(m.get("rubrics", [])):      # 채점기 rubric_id 는 R1, R2, ... (순서)
            if (r.get("category") or "").lower().startswith("instruction"):
                s.add("R%d" % (j + 1))
        o[m["id"]] = s
    return o


def gb1(IFR):
    prob = {}
    for l in open(AW + "/outputs/GB_SEL/choices.jsonl"):
        r = json.loads(l)
        prob[r["id"]] = r
    rows = []
    for half in ("design", "eval", "mv"):
        for l in open(AW + "/docs/research/gain_bandit/step2_table_%s.jsonl" % half):
            r = json.loads(l)
            if not r["trig"] or r["ctx"]["empty_only"] or r["id"] not in prob or not all(a in r["arms"] for a in GA):
                continue
            c = prob[r["id"]]
            ifr = IFR.get(r["id"], set())
            acts = []
            for a in GA:
                d = c["detail"]["GB_" + a]
                ch = d["checks"]
                pi = [x["p_right"] for x in ch if x["kind"] == "if"]
                pk = [x["p_right"] for x in ch if x["kind"] != "if"]
                di = [x["pd_right"] for x in ch if x["kind"] == "if"]
                dk = [x["pd_right"] for x in ch if x["kind"] != "if"]
                A = r["arms"][a]
                lab = lab_from_att(A["att"], ifr)
                lab.update(em=A["em"], ifr=A["ifr"], cr=A["cr"], soft=A["soft"])
                ds = A.get("d_span") or [0.0]
                acts.append(dict(a=a, ver=dict(score=c["scores"]["GB_" + a], pi=pi, pk=pk, di=di, dk=dk),
                                 sig=dict(clip=A.get("clip") or 0.0, peak=A.get("peak") or 0.0, dspan=sum(ds) / len(ds),
                                          mag=MAG[a], dmag=abs(MAG[a] - r["ctx"]["b0_mag"])), lab=lab))
            ref = min(GA, key=lambda x: (abs(MAG[x] - r["ctx"]["b0_mag"]), MAG[x]))
            b0 = lab_from_att(r["b0"]["att"], ifr)
            b0.update(em=r["b0"]["em"], ifr=r["b0"]["ifr"], cr=r["b0"]["cr"], soft=r["b0"]["soft"])
            rows.append(dict(ds="gb1", id=r["id"], half=half, cat=r["cat"], group=group(r["id"]),
                             ctx=dict(dir=r["ctx"]["dir"], scope=r["ctx"]["scope"], b0_mag=r["ctx"]["b0_mag"]),
                             ref=GA.index(ref), b0=b0, acts=acts))
    # 라벨 확인: 회차별 EM 평균 = 표의 em
    bad = sum(1 for r in rows for x in r["acts"] if x["lab"]["em0"] is not None and abs((x["lab"]["em0"] + x["lab"]["em1"]) / 2 - x["lab"]["em"]) > 1e-9)
    return rows, bad


def c11():
    rows_tr = json.load(open(AW + "/docs/research/selcheck/tr255_rows.json"))
    R = {}
    for l in open(AW + "/outputs/COMBO/choices.jsonl"):
        r = json.loads(l)
        R[r["id"]] = r
    CA = json.load(open(AW + "/splits/f4/combo_cands.json"))
    names = list(CA)
    rows = []
    for t in rows_tr:
        if not t.get("rec") or t["id"] not in R:
            continue
        rec = R[t["id"]]
        acts = []
        for w in t["wav"]:
            if None in w["em"] or None in w["cr"] or None in w["ifr"]:
                continue
            ds = [rec["detail"][c] for c in w["cands"] if c in rec["detail"]]
            if not ds:
                continue
            k = [x for d in ds for x in d["_k"]]
            chk = [ch for d in ds for ch in d["checks"]]
            fi = [float(ch["ok"]) for ch in chk if ch["kind"] == "if" and not ch.get("none")]
            fk = [float(ch["ok"]) for ch in chk if ch["kind"] != "if" and not ch.get("none")]
            hi = [x for d in ds for x in d.get("hol_if", [])]
            hk = [x for d in ds for x in d.get("hol_keep", [])]
            acts.append(dict(md5=w["md5"], cands=w["cands"], pick=w["pick"],
                             ver=dict(kmean=sum(k) / len(k), kmin=min(k), kmax=max(k),
                                      fi=sum(fi) / len(fi) if fi else 0.5, fk=sum(fk) / len(fk) if fk else 0.5,
                                      hi=sum(hi) / len(hi) if hi else 0.5, hk=sum(hk) / len(hk) if hk else 0.5,
                                      nif=len(fi) / len(ds), nkeep=len(fk) / len(ds)),
                             src=[names.index(c) for c in w["cands"]],
                             lab=dict(em0=w["em"][0], em1=w["em"][1], if0=w["ifr"][0], if1=w["ifr"][1], cr0=w["cr"][0], cr1=w["cr"][1],
                                      em=(w["em"][0] + w["em"][1]) / 2, ifr=(w["ifr"][0] + w["ifr"][1]) / 2, cr=(w["cr"][0] + w["cr"][1]) / 2)))
        if len(acts) < 1:
            continue
        refs = [j for j, x in enumerate(acts) if x["pick"]]
        rows.append(dict(ds="c11", id=t["id"], half="train", cat=t["cat"], group=group(t["id"]), ref=refs[0] if refs else None,
                         acts=acts, n_cand_total=len(t["wav"])))
    return rows, names


def pairs_stats(rows, key, thr):
    n = inf = tie = dis = 0
    for r in rows:
        for x, y in itertools.combinations(r["acts"], 2):
            n += 1
            d = x["lab"][key] - y["lab"][key]
            if abs(d) <= 1e-9:
                tie += 1
                continue
            if abs(d) > thr:
                inf += 1
            if key in ("em", "ifr", "cr"):
                k = {"em": "em", "ifr": "if", "cr": "cr"}[key]
                d0 = x["lab"][k + "0"] - y["lab"][k + "0"]
                d1 = x["lab"][k + "1"] - y["lab"][k + "1"]
                if d0 * d1 < 0:
                    dis += 1
    return dict(pairs=n, informative=inf, tied=tie, round_disagree=dis)


def main():
    IFR = if_rubrics()
    g, bad = gb1(IFR)
    c, names = c11()
    for r in g + c:
        assert r["id"] not in OV, r["id"]
        if r["half"] != "mv":
            assert r["id"] in TRAIN and r["id"] not in MV and r["id"] not in MT, r["id"]
    # 봉인: c11 묶음 30 % (GB1 학습 반과 겹치는 묶음은 봉인에서 뺌). 모델 전에 고정.
    gb_groups = {r["group"] for r in g}
    cg = sorted({r["group"] for r in c} - gb_groups)
    rng = random.Random(20261201)
    rng.shuffle(cg)
    sealed = set(cg[:round(0.3 * len(cg))])
    split = dict(seed=20261201, rule="c11 원본 묶음 가운데 GB1 묶음과 겹치지 않는 것의 30 % 를 봉인. GB1: design=학습, eval=검증 (이미 본 적 있음), mv=이미 본 mirror_val (학습·선택 안 씀)",
                 sealed_groups=sorted(sealed),
                 sealed_ids=sorted(r["id"] for r in c if r["group"] in sealed))
    for r in c:
        r["half"] = "sealed" if r["group"] in sealed else "train"
    for name, rows in (("gb1", g), ("c11", c)):
        with open(os.path.join(OUT, name + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = json.dumps(split, sort_keys=True, ensure_ascii=False)
    split["sha256"] = hashlib.sha256(s.encode()).hexdigest()
    json.dump(split, open(os.path.join(OUT, "split.json"), "w"), ensure_ascii=False, indent=1)
    # 감사 수치
    A = {}
    for name, rows in (("gb1", g), ("c11", c)):
        for half in sorted({r["half"] for r in rows}):
            R_ = [r for r in rows if r["half"] == half]
            na = [len(r["acts"]) for r in R_]
            allsame = sum(1 for r in R_ if len({x["lab"]["em"] for x in r["acts"]}) == 1)
            e = dict(clips=len(R_), groups=len({r["group"] for r in R_}), instr=len({r["id"] for r in R_}),
                     acts_mean=sum(na) / max(1, len(na)), acts_min=min(na) if na else 0, acts_max=max(na) if na else 0,
                     all_actions_same_em=allsame, ref_missing=sum(1 for r in R_ if r["ref"] is None),
                     cats=dict(Counter(r["cat"] for r in R_)))
            for key, thr in (("em", 0.0), ("ifr", 0.05), ("cr", 0.05)) + ((("soft", 0.05), ("soft", 0.2)) if name == "gb1" else ()):
                e["pairs_%s_%g" % (key, thr)] = pairs_stats(R_, key, thr)
            A["%s/%s" % (name, half)] = e
    A["gb1_label_check_bad"] = bad
    A["c11_candidates"] = names
    A["split_sha256"] = split["sha256"]
    json.dump(A, open(os.path.join(OUT, "audit.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(A, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
