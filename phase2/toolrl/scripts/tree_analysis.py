# -*- coding: utf-8 -*-
"""작은 완전 트리 분석: 상호작용(가법성), 교환성(순서), greedy vs 완전 탐색(DP), 고정 규칙. usage: python tree_analysis.py C1T:htd C2T:dnr C4T:dnr
결정적 전이이므로 완전 탐색 = DP (Bellman 최적, γ=1, 종료 보상 = R(최종 상태) − λ·행동 수).
사전 정의 고정 규칙 (결과 보기 전): C1T m-15>v+15, C2T res>s+6, C4T s+10>m-10 (지시문 순서, 강한 인자, eq 없음)."""
import json, os, sys, itertools
import numpy as np
ROOT = os.path.expanduser("~/aecrl/phase2/toolrl/pilot/out")
RULE = {"C1T": "m-15>v+15", "C2T": "res>s+6", "C4T": "s+10>m-10"}

def load(ck, ev):
    M = {}
    for f in sorted(os.listdir(os.path.join(ROOT, ck))):
        if f.startswith("metrics") and f.endswith(".jsonl"):
            for l in open(os.path.join(ROOT, ck, f)):
                r = json.loads(l); M[r["exp"]] = r
    V = {"": dict(R=0.0, G=0.0, P=0.0)}
    for e, r in M.items():
        V[e] = dict(R=r["R"][ev], G=r["G"][ev], P=r["P"][ev])
    return V

def typ(a):
    return a[0] if not a.startswith("res") else "r"

def children(node, V):
    pre = node + ">" if node else ""
    used = {typ(a) for a in node.split(">")} if node else set()
    return [k for k in V if k and k.startswith(pre) and k.count(">") == (node.count(">") + 1 if node else 0)
            and typ(k.split(">")[-1]) not in used]

def best_from(node, V, lam, key="R"):
    """DP: max over STOP 또는 자식 (결정적). 반환 (값, 경로)."""
    v_stop = V[node][key] - lam * (node.count(">") + 1 if node else 0)
    best = (v_stop, node)
    for c in children(node, V):
        b = best_from(c, V, lam, key)
        if b[0] > best[0]: best = b
    return best

def greedy_from(node, V, lam, key="R"):
    cur = node
    while True:
        ch = children(cur, V)
        here = V[cur][key] - lam * (cur.count(">") + 1 if cur else 0)
        if not ch: return here, cur
        c = max(ch, key=lambda k: V[k][key])
        if V[c][key] - lam * (c.count(">") + 1) <= here: return here, cur
        cur = c

def main():
    out = {}
    for arg in sys.argv[1:]:
        ck, ev = arg.split(":"); V = load(ck, ev)
        res = dict(n_states=len(V))
        # 가법성: 쌍 A>B 에 대해 I = R(A>B) − R(A) − R(B)  (R(S0)=0)
        inter, comm = [], []
        for k in V:
            if k.count(">") == 1:
                a, b = k.split(">")
                if a in V and b in V:
                    for key in ("R", "G", "P"):
                        inter.append(dict(pair=k, key=key, I=round(V[k][key] - V[a][key] - V[b][key], 2)))
                if b + ">" + a in V and k < b + ">" + a:
                    for key in ("R", "G", "P"):
                        comm.append(dict(pair=k, key=key, d=round(V[k][key] - V[b + ">" + a][key], 2)))
        # 삼중 순열 폭
        perm = []
        trip = [k for k in V if k.count(">") == 2]
        seen = set()
        for k in trip:
            s = tuple(sorted(k.split(">")))
            if s in seen: continue
            seen.add(s)
            vals = [V[">".join(p)]["R"] for p in itertools.permutations(s) if ">".join(p) in V]
            perm.append(dict(set=">".join(s), n=len(vals), spread=round(max(vals) - min(vals), 2)))
        res["interaction"] = inter; res["commute"] = comm; res["perm_spread"] = perm
        for lam in (0.0, 0.5, 2.0):
            b = best_from("", V, lam); g = greedy_from("", V, lam)
            rule = RULE[ck]; rv = V[rule]["R"] - lam * (rule.count(">") + 1)
            # 모든 내부 노드에서 greedy vs DP
            diffs = []
            for k in V:
                if children(k, V):
                    bb = best_from(k, V, lam)[0]; gg = greedy_from(k, V, lam)[0]
                    diffs.append(bb - gg)
            diffs = np.array(diffs)
            res["lam%.1f" % lam] = dict(dp=(round(b[0], 2), b[1]), greedy=(round(g[0], 2), g[1]), rule=(round(rv, 2), rule),
                                        best_single=max(((round(V[k]["R"] - lam, 2), k) for k in V if k and ">" not in k)),
                                        n_internal=len(diffs), frac_greedy_suboptimal=round(float(np.mean(diffs > 1e-9)), 3),
                                        mean_gap=round(float(diffs.mean()), 2), max_gap=round(float(diffs.max()), 2))
        out[ck] = res
        print("\n##", ck, ev, "states", len(V))
        for lam in (0.0, 0.5, 2.0):
            print(" λ=%.1f" % lam, res["lam%.1f" % lam])
        ri = [x["I"] for x in inter if x["key"] == "R"]; rc = [x["d"] for x in comm if x["key"] == "R"]
        print(" 상호작용 I(R): n=%d, mean|I| %.2f, max|I| %.2f" % (len(ri), np.mean(np.abs(ri)), np.max(np.abs(ri))))
        print(" 순서 Δ(R) (A>B − B>A): n=%d, mean|Δ| %.2f, max|Δ| %.2f" % (len(rc), np.mean(np.abs(rc)), np.max(np.abs(rc))))
        for key in ("G", "P"):
            a = [x["I"] for x in inter if x["key"] == key]; c = [x["d"] for x in comm if x["key"] == key]
            print("   %s: mean|I| %.2f max|I| %.2f; mean|Δorder| %.2f max %.2f" % (key, np.mean(np.abs(a)), np.max(np.abs(a)), np.mean(np.abs(c)), np.max(np.abs(c))))
        print(" 삼중 순열 R 폭:", perm)
        top = sorted(V.items(), key=lambda kv: -kv[1]["R"])[:6]
        print(" 상위:", [(k, v["R"], v["G"], v["P"]) for k, v in top])
    json.dump(out, open(os.path.join(ROOT, "..", "TREE_ANALYSIS.json"), "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
