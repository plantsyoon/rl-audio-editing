# -*- coding: utf-8 -*-
"""Statistics: stratified paired bootstrap (clip level) [10 p.29], seed t-CI, Holm."""
import numpy as np
from scipy import stats as st


def paired_bootstrap(a, b, strata=None, n_boot=10000, seed=0, alpha=0.05):
    """CI of mean(a - b) resampling clips within strata. a, b: per-clip contributions (same rows)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.RandomState(seed)
    if strata is None:
        strata = np.zeros(len(d), int)
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    boots = np.zeros(n_boot)
    for g in groups:
        idx = rng.randint(0, len(g), size=(n_boot, len(g)))
        boots += d[g][idx].sum(1)
    boots /= len(d)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), p_two=float(2 * min((boots <= 0).mean(), (boots >= 0).mean())))


def seed_t_ci(values, alpha=0.05):
    v = np.asarray(values, float); n = len(v)
    if n < 2:
        return dict(mean=float(v.mean()), lo=np.nan, hi=np.nan)
    h = st.t.ppf(1 - alpha / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return dict(mean=float(v.mean()), lo=float(v.mean() - h), hi=float(v.mean() + h))


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, k in enumerate(order):
        run = max(run, (m - r) * p[k]); adj[k] = min(1.0, run)
    return adj
