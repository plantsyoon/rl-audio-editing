# -*- coding: utf-8 -*-
"""Dimension-matched / same-dynamics paired comparisons (J_mu, seed-mean per-clip, stratified bootstrap, Holm).
  -> results/extra_cmp.json, results/EXTRA_CMP.md"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl")))
import numpy as np  # noqa: E402
from rl.data import Table  # noqa: E402
from rl.stats import holm, paired_bootstrap  # noqa: E402

tab = Table()
S = json.load(open(os.path.join(HERE, "results", "state_summary.json")))
PAIRS = [  # (a, b, family, note)
    ("S1_bge", "full", "B2", "같은 149차원: SVD32 → bge PCA32"),
    ("S1_e5", "full", "B2", "같은 149차원: SVD32 → e5 PCA32"),
    ("S1_clapt", "full", "B2", "같은 149차원: SVD32 → CLAP-text PCA32"),
    ("S1_bge", "S1_bge_rp", "B2", "PCA32 vs 고정 random projection 32"),
    ("S2_bge", "full_noise32", "B2", "같은 181차원: +bge PCA32 vs +잡음32"),
    ("S2_clapt", "full_noise32", "B2", "같은 181차원: +CLAP-text PCA32 vs +잡음32"),
    ("TA_clap", "full_noise32", "B3", "같은 181차원: +CLAP-audio PCA32 vs +잡음32"),
    ("TA_clap", "TA_clap_rp", "B3", "CLAP-audio PCA32 vs RP32"),
    ("TA_dsp", "full", "B3", "+dsp 13"),
    ("TA_all", "full", "B3", "+오디오 전체 55"),
    ("TA_nophi", "TSC", "B3", "Φ 없음: text vs text+audio"),
    ("A_only", "TSC", "B3", "Φ 없음: audio vs text"),
]
out = {}
for mu in ("0.50", "0.00"):
    res = []
    for a, b, fam, note in PAIRS:
        ta, tb = "%s_mu%s" % (a, mu), "%s_mu%s" % (b, mu)
        if ta not in S or tb not in S:
            continue
        rows = np.array(S[ta]["rows"])
        assert np.array_equal(rows, np.array(S[tb]["rows"]))
        ci = paired_bootstrap(S[ta]["clip"], S[tb]["clip"], tab.meta_complexity[rows], 10000, seed=0)
        res.append(dict(a=a, b=b, fam=fam, note=note, **ci))
    for fam in ("B2", "B3"):
        idx = [k for k, r in enumerate(res) if r["fam"] == fam]
        if idx:
            for k, p in zip(idx, holm([res[k]["p_two"] for k in idx])):
                res[k]["p_holm"] = float(p)
    out[mu] = res
json.dump(out, open(os.path.join(HERE, "results", "extra_cmp.json"), "w"), indent=1)
L = ["# 차원 일치·동일 동역학 paired 비교 (ΔJ_μ = a − b, 층화 paired bootstrap 95%, Holm은 가족 내)", ""]
for mu, res in out.items():
    L += ["## μ=%s·μ*" % mu, "", "| a | b | 비교 | ΔJ_μ [95%] | Holm p |", "|---|---|---|---|---:|"]
    for r in res:
        L.append("| %s | %s | %s | %+.2f [%+.2f, %+.2f] | %.3f |" % (r["a"], r["b"], r["note"], r["mean"], r["lo"], r["hi"], r["p_holm"]))
    L.append("")
open(os.path.join(HERE, "results", "EXTRA_CMP.md"), "w").write("\n".join(L))
print("\n".join(L))
