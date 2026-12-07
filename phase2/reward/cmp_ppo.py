# -*- coding: utf-8 -*-
"""Task 5: PPO with the A1/A2 reward configs (runs/P5, run locally on Windows) vs phase-1 PPO P1 (w=0.5, server)
and vs REINFORCE with the same reward (runs/A1, runs/A2). Paired stratified bootstrap of seed-mean clip contributions.
  python cmp_ppo.py -> results/P5_cmp.json, P5_CMP.md"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from agg_w import ROOT, MUS, STRATA, clipvec, load, summarize, ref_policies
from rl.stats import paired_bootstrap, holm

MU = 0.5 * MUS; M = ("IF", "CR", "EMR", "J", "J_mu")
PP = glob.glob(os.path.join(ROOT, "algos", "PPO-clip*"))[0]
sel = json.load(open(os.path.join(PP, "results_summary.json")))["selection"]["P1"]
cvs = []
for s in range(5):
    rr, cc, co = [], [], []
    for f in range(5):
        e, c = sel[str(f)]
        r = json.load(open(os.path.join(PP, "runs", "grid", "P1", "f%d" % f, "e%s_c%g" % (e, c), "s%d" % s, "result.json")))
        rr += r["rows"]; cc += r["choice"]; co += r["cost"]
    cvs.append(clipvec(np.array(rr), np.array(cc), np.array(co), MU))
ppo1 = {k: np.mean([c[k] for c in cvs], 0) for k in cvs[0]}
refs = ref_policies(MU); refs["PPO_phase1(w0.5)"] = ppo1
P5 = load("P5", "own"); RE = {}
for t in ("A1", "A2"):
    RE.update(load(t, "own"))
L = ["# Task 5: PPO 확인 (μ=0.5μ*, OOF n=1,347, own 조기종료, 5 seed)", "",
     "PPO 재학습은 로컬(Windows, torch 2.11 CPU)에서, phase-1 PPO와 REINFORCE는 서버에서 실행했다.", "",
     "| 정책 | IF | CR | EMR | J | J_μ | 비용 | identity% |", "|---|---|---|---|---|---|---:|---:|"]
for n, cv in refs.items():
    L.append("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %.1f |" % (n, *[cv[m].mean() for m in M], cv["cost"].mean(), cv["identity"].mean()))
out = {}
S = {}
for cfg, runs in sorted(P5.items()):
    S["PPO " + cfg] = summarize(runs, "own", MU)
    if cfg in RE:
        S["REINFORCE " + cfg] = summarize(RE[cfg], "own", MU)
for n, r in S.items():
    L.append("| %s | %s | %.3f | %.1f |" % (n, " | ".join("%.2f ± %.2f" % (r[m]["mean"], r[m]["sd"]) for m in M), r["cost"]["mean"], r["identity"]["mean"]))
L += ["", "| 비교 | ΔIF | ΔCR | ΔEMR | ΔJ | ΔJ_μ | Holm p(ΔJ_μ) |", "|---|---|---|---|---|---|---:|"]
rows = []
for n, r in S.items():
    if not n.startswith("PPO"):
        continue
    tg = dict(refs); rk = n.replace("PPO", "REINFORCE")
    if rk in S:
        tg["같은 보상의 REINFORCE"] = S[rk]["clip"]
    for tn, tcv in tg.items():
        res = {m: paired_bootstrap(r["clip"][m], tcv[m], strata=STRATA) for m in M}; rows.append((n, tn, res))
hp = holm([x[2]["J_mu"]["p_two"] for x in rows])
for (n, tn, res), h in zip(rows, hp):
    L.append("| %s − %s | %s | %.3f |" % (n, tn, " | ".join("%+.2f [%+.2f, %+.2f]" % (res[m]["mean"], res[m]["lo"], res[m]["hi"]) for m in M), h))
    out["%s_vs_%s" % (n, tn)] = dict(res, holm_p_Jmu=float(h))
json.dump(dict(cmp=out, summary={n: {k: v for k, v in r.items() if k != "clip"} for n, r in S.items()}),
          open(os.path.join(HERE, "results", "P5_cmp.json"), "w"), indent=1, default=float)
open(os.path.join(HERE, "P5_CMP.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
