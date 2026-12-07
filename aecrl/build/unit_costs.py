# -*- coding: utf-8 -*-
"""Tool-count cost model and break-even mu* -> ~/aecrl/data/mu_star.json (frozen once, RL-dev only).

Traces have only per-clip wall_seconds (no per-call timing), so the per-unit time t_u is estimated by
non-negative least squares   wall_ik ~ sum_u n_u,ik * t_u   on RL-dev clips of the deployable arms whose
SAM cache_hits == 0 (cache-miss runs), with one trimming pass (drop top 5% |residual|, refit).
c_ik = (1/60) sum_u n_u,ik t_u  [minutes]. Wall cost (wall/60) is kept for sensitivity only.
mu* = (J_E15 - J_identity) / mean_i c_i,E15 on RL-dev   [J fraction per minute; x100 = J points/min].
"""
import json
import os

import numpy as np
from scipy.optimize import nnls

H = os.path.expanduser("~")
D = H + "/aecrl/data/"


def macroJ(IF, CR):
    return 0.5 * np.nanmean(IF) + 0.5 * np.nanmean(CR)


def main():
    t = np.load(D + "table.npz"); sp = json.load(open(D + "splits.json"))
    ids = list(t["ids"]); arms = list(t["arms"]); units = list(t["units"])
    dev = np.array([ids.index(i) for i in sp["rl_dev"]])
    dep = [arms.index(a) for a in ("E15", "E12", "E13")]
    X, y, tag = [], [], []
    for j in dep:
        ok = (t["sam_cache_hits"][dev, j] == 0) & np.isfinite(t["wall"][dev, j]) & t["has_timing"][dev, j]
        X.append(t["cnt"][dev[ok], j]); y.append(t["wall"][dev[ok], j]); tag += [arms[j]] * ok.sum()
    X = np.concatenate(X).astype(float); y = np.concatenate(y)
    coef, _ = nnls(X, y)
    res = np.abs(y - X @ coef); keep = res <= np.quantile(res, 0.95)
    coef2, _ = nnls(X[keep], y[keep])
    r2 = 1 - ((y[keep] - X[keep] @ coef2) ** 2).sum() / ((y[keep] - y[keep].mean()) ** 2).sum()
    per_arm = {}
    tag = np.array(tag)
    for a in ("E15", "E12", "E13"):
        m = (tag == a) & keep
        c_a, _ = nnls(X[m], y[m]); per_arm[a] = dict(zip(units, map(float, c_a)))
    tu = dict(zip(units, map(float, coef2)))
    cost = (t["cnt"].astype(float) @ coef2) / 60.0          # [N, A] minutes; identity row cnt=0 -> 0
    cost[:, 0] = 0.0
    wallc = np.nan_to_num(t["wall"]) / 60.0; wallc[:, 0] = 0.0
    e15, idn = arms.index("E15"), 0
    dJ = macroJ(t["IF"][dev, e15], t["CR"][dev, e15]) - macroJ(t["IF"][dev, idn], t["CR"][dev, idn])
    mu_star = dJ / cost[dev, e15].mean()
    mu_star_wall = dJ / wallc[dev, e15].mean()
    out = dict(
        frozen_at="2026-11-27", fit_on="RL-dev, arms E15/E12/E13, sam cache_hits==0, NNLS + 5% trim",
        n_fit=int(keep.sum()), n_all=int(len(y)), r2=float(r2), t_unit_sec=tu, t_unit_sec_untrimmed=dict(zip(units, map(float, coef))),
        t_unit_sec_per_arm=per_arm,
        mean_cost_min_dev={a: float(cost[dev, j].mean()) for j, a in enumerate(arms)},
        mean_wall_min_dev={a: float(wallc[dev, j].mean()) for j, a in enumerate(arms)},
        dJ_E15_minus_identity_dev=float(dJ), mu_star=float(mu_star), mu_star_points_per_min=float(100 * mu_star),
        mu_star_wall=float(mu_star_wall), mu_grid_mult=[0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5],
        unit="reward in J fraction (0..1 scale); cost in minutes; mu in J fraction per minute")
    json.dump(out, open(D + "mu_star.json", "w"), indent=1)
    np.save(D + "cost_tool.npy", cost.astype(np.float32)); np.save(D + "cost_wall.npy", wallc.astype(np.float32))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
