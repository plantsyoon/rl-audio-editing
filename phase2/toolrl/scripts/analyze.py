# -*- coding: utf-8 -*-
"""toolrl 파일럿 분석 -> pilot/ANALYSIS.json + 표 (markdown) 를 stdout 으로."""
import json, os, sys, itertools
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.expanduser("~/aecrl/phase2/toolrl/pilot")
PRIM = {"C1": "htd", "C2": "dnr", "C3": "dnr", "C4": "dnr", "C5": "dnr", "C6": "dnr"}
CROSS = {"C1": "dnr", "C2": "htd", "C3": "htd", "C4": "htd", "C5": "htd", "C6": "htd"}

def load(ck):
    od = os.path.join(ROOT, "out", ck)
    A = {json.loads(l)["exp"]: json.loads(l) for l in open(os.path.join(od, "actions.jsonl"))}
    M = {json.loads(l)["exp"]: json.loads(l) for l in open(os.path.join(od, "metrics.jsonl"))}
    Cl = {}
    p = os.path.join(od, "clap.jsonl")
    if os.path.exists(p): Cl = {json.loads(l)["exp"]: json.loads(l) for l in open(p)}
    return od, A, M, Cl

def wav(p):
    y, sr = sf.read(p, always_2d=True, dtype="float64"); return y, sr

def diff_db(a, b):
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    return 10 * np.log10((np.mean((a - b) ** 2) + 1e-20) / (np.mean(a ** 2) + 1e-20))

def cost(a):
    t = 0.0; sep = 0.0
    for o in a["op_times"]:
        t += o["wall"]; sep += sum(sum(v) for v in o["sep_computed"].values())
    return round(t, 2), round(sep, 2)

def main():
    out = {}
    for ck in sys.argv[1:]:
        od, A, M, Cl = load(ck); pe, xe = PRIM[ck], CROSS[ck]
        print("\n### %s (%s), 1차 평가=%s, 교차=%s\n" % (ck, A[next(iter(A))]["clip"], pe, xe))
        print("| exp | family | R(1차) | R(교차) | 주요 Δ (1차, dB) | clip Δ | 영역밖 dB | CLAP Δ | 실행 s (그중 분리 계산) |")
        print("|---|---|---|---|---|---|---|---|---|")
        rows = []
        for e, m in M.items():
            a = A.get(e); c = cost(a) if a else ("-", "-")
            d = m["delta"][pe]; key = {k: v for k, v in d.items() if not k.endswith("|sfx") or ck == "C3"}
            cl = Cl.get(e, {}).get("clap_delta", "")
            print("| %s | %s | %.2f | %.2f | %s | %.4f | %s | %s | %s (%s) |" % (
                e, m["family"], m["R"][pe], m["R"][xe], ", ".join("%s %+.1f" % (k, v) for k, v in key.items()),
                m["clip_frac_delta"], m["oos_db"], cl, c[0], c[1]))
            rows.append(dict(exp=e, family=m["family"], R=m["R"][pe], Rx=m["R"][xe], clap=cl))
        # 평가기 일치 (Spearman)
        from scipy.stats import spearmanr
        R = np.array([r["R"] for r in rows]); Rx = np.array([r["Rx"] for r in rows])
        rho = spearmanr(R, Rx).correlation if len(R) > 3 else None
        cl = [(r["R"], r["clap"]) for r in rows if r["clap"] != ""]
        rho_c = spearmanr([x for x, _ in cl], [y for _, y in cl]).correlation if len(cl) > 3 else None
        fam = {}
        for r in rows: fam.setdefault(r["family"], []).append(r["R"])
        print("\n- R 범위(행동 전체): %.2f ~ %.2f (폭 %.2f). 평가기 간 Spearman ρ(R1차, R교차) = %s, ρ(R1차, CLAPΔ) = %s" % (
            R.min(), R.max(), R.max() - R.min(), None if rho is None else round(rho, 3), None if rho_c is None else round(rho_c, 3)))
        for f, v in fam.items():
            print("  - family %s: n=%d, R 폭 %.2f (sd %.2f)" % (f, len(v), max(v) - min(v), float(np.std(v))))
        # 순서 쌍
        pairs = []
        for e in A:
            if ">" in e:
                a, b = e.split(">", 1); rev = b + ">" + a
                if rev in A and e < rev:
                    y1, _ = wav(A[e]["wav"]); y2, _ = wav(A[rev]["wav"])
                    pairs.append(dict(a=e, b=rev, R_a=M[e]["R"][pe], R_b=M[rev]["R"][pe], dR=round(M[e]["R"][pe] - M[rev]["R"][pe], 2),
                                      wave_diff_db=round(diff_db(y1, y2), 1)))
        for nm, x, y in (("rev_order", "b4.8", "rev_order"), ("cut>gs", "cut>gs", "gs>cut"), ("vol-6>m+10", "vol-6>m+10", "m+10>vol-6")):
            if x in A and y in A and not any(p["a"] == x or p["b"] == x for p in pairs):
                y1, _ = wav(A[x]["wav"]); y2, _ = wav(A[y]["wav"])
                pairs.append(dict(a=x, b=y, R_a=M[x]["R"][pe], R_b=M[y]["R"][pe], dR=round(M[x]["R"][pe] - M[y]["R"][pe], 2),
                                  wave_diff_db=round(diff_db(y1, y2), 1), len_a=len(y1), len_b=len(y2)))
        if pairs:
            print("\n순서 쌍 (R 은 1차 평가):")
            for p in pairs: print("  - %s vs %s: R %.2f vs %.2f (Δ %+.2f), 파형 차 %.1f dB re 출력" % (p["a"], p["b"], p["R_a"], p["R_b"], p["dR"], p["wave_diff_db"]))
        out[ck] = dict(rows=rows, rho_eval=rho, rho_clap=rho_c, pairs=pairs)
        # C1: greedy vs lookahead (2단계)
        if ck == "C1":
            first = {e: M[e]["R"][pe] for e in M if e in ("m-6", "m-15", "v+3", "v+6", "v+10", "v+15")}
            seqs = {e: M[e]["R"][pe] for e in M if M[e]["family"] == "order"}
            def comp(a1):
                return {e: v for e, v in seqs.items() if e.startswith(a1 + ">")}
            g1 = max(first, key=first.get)
            g_final = max([first[g1]] + list(comp(g1).values()))
            la = max(list(seqs.values()) + list(first.values()))
            la_seq = max({**seqs, **first}, key={**seqs, **first}.get)
            # 근시안 1단계 최적 vs 2단계 최적
            print("\nC1 greedy vs lookahead: 1단계 R = %s" % first)
            print("  greedy: 1단계 %s (R %.2f) -> 최선 완성 R %.2f;  lookahead 최선 %s R %.2f;  차 %.2f" % (g1, first[g1], g_final, la_seq, la, la - g_final))
            out[ck]["greedy"] = dict(first=first, g1=g1, greedy_final=g_final, lookahead=la, lookahead_seq=la_seq)
    json.dump(out, open(os.path.join(ROOT, "ANALYSIS.json"), "w"), ensure_ascii=False, indent=1, default=float)

if __name__ == "__main__":
    main()
