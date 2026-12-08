# -*- coding: utf-8 -*-
"""DDQN - reward-shuffle control: seed-level Welch 95% CI (5 seeds vs 5 seeds).

The per-clip records of the DDQN shuffle runs were not saved, so the clip-paired bootstrap used for
REINFORCE/PPO cannot be computed. This uses the per-seed OOF J_mu stored in aecrl/algos/ddqn/results.json.
It is a seed-level (unpaired) interval, not the clip-level paired bootstrap.

  python presentation/scripts/ddqn_shuffle_seed_ci.py
"""
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
r = json.load(open(os.path.join(ROOT, "aecrl", "algos", "ddqn", "results.json"), encoding="utf-8"))
for mu in ("0.50", "0.00"):
    a = np.array([s["J_mu"] for s in r["main_B3_mu" + mu]["per_seed"]])
    b = np.array([s["J_mu"] for s in r["ctl_shuffle_mu" + mu]["per_seed"]])
    t = stats.ttest_ind(a, b, equal_var=False)
    ci = t.confidence_interval(0.95)
    print("mu=%s*mu*: DDQN %.2f - shuffle %.2f = %+.2f [%+.2f, %+.2f] (Welch, seed-level, p=%.4f)"
          % (mu, a.mean(), b.mean(), a.mean() - b.mean(), ci.low, ci.high, t.pvalue))
