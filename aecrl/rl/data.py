# -*- coding: utf-8 -*-
"""Table loader, split access, decomposed reward (MDP v2 §4.1) and official macro metrics."""
import json
import os

import numpy as np

ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl"))
DATA = os.path.join(ROOT, "data")
DEP = ("E15", "E12", "E13")
DEP2 = ("E15", "E12")
EXT = ("E15", "E12", "E13", "E10", "E10b", "E5b", "E5bR", "E5bR2")


class Table:
    """The logged clip x arm simulator. Column 0 of every [N, A] array is identity (no edit)."""

    def __init__(self, data_dir=DATA):
        t = np.load(os.path.join(data_dir, "table.npz"))
        self.f = {k: t[k] for k in t.files}
        self.ids = [str(i) for i in self.f["ids"]]
        self.pos = {i: n for n, i in enumerate(self.ids)}
        self.arms = [str(a) for a in self.f["arms"]]
        self.N, self.A = len(self.ids), len(self.arms)
        self.splits = json.load(open(os.path.join(data_dir, "splits.json")))
        self.mu = json.load(open(os.path.join(data_dir, "mu_star.json")))
        self.mu_star = float(self.mu["mu_star"])
        self.cost = {"tool": np.load(os.path.join(data_dir, "cost_tool.npy")).astype(np.float64),
                     "wall": np.load(os.path.join(data_dir, "cost_wall.npy")).astype(np.float64)}
        self.phi_names = [str(x) for x in self.f["phi_names"]]
        self.units = [str(x) for x in self.f["units"]]

    def __getattr__(self, k):
        f = self.__dict__.get("f")
        if f is not None and k in f:
            return f[k]
        raise AttributeError(k)

    def arm_cols(self, arms):
        return [self.arms.index(a) for a in arms]

    def idx(self, ids):
        return np.array([self.pos[i] for i in ids], dtype=int)

    def split_ids(self, name, fold=None):
        """name in {'dev','test','v2val', 'outer_train','outer_test','inner_train','inner_val'}."""
        s = self.splits
        if name == "test":
            return list(s["rl_test"])
        if name == "dev":
            return list(s["rl_dev"])
        if name == "v2val":
            return list(s["v2_val200_in_dev"])
        assert fold is not None, "fold required for %s" % name
        return list(s["folds"][fold][name])


def reward_matrix(tab, fit_idx, kind="soft", w=0.5, beta=0.0):
    """Decomposed submit reward R[N, A] (MDP v2 §4.1).

    R_ij = w*(N/N_IF)*1[IF!=NaN]*IF_ij + (1-w)*(N/N_CR)*1[CR!=NaN]*CR_ij + beta*EM_ij
    The constants N/N_IF, N/N_CR are computed on fit_idx (the training rows of the fold), so that
    (1/N) sum_{i in fit} R_ij == w*macroIF_j + (1-w)*macroCR_j + beta*EMR_j exactly.
    kind: 'soft' (3-vote mean, training), 'maj' (official majority, evaluation), 'v1', 'v23'.
    """
    IF, CR, EM = {"soft": (tab.IF_soft, tab.CR_soft, tab.EM), "maj": (tab.IF, tab.CR, tab.EM),
                  "v1": (tab.IF_v1, tab.CR_v1, tab.EM_v1), "v23": (tab.IF_v23, tab.CR_v23, tab.EM_v23)}[kind]
    fit_idx = np.asarray(fit_idx)
    n = len(fit_idx)
    n_if = np.isfinite(tab.IF[fit_idx, 0]).sum(); n_cr = np.isfinite(tab.CR[fit_idx, 0]).sum()
    R = (w * n / n_if * np.nan_to_num(IF) + (1 - w) * n / n_cr * np.nan_to_num(CR) + beta * EM)
    r_max = w * n / n_if + (1 - w) * n / n_cr + beta
    return R, float(r_max)


def macro_metrics(tab, idx, choice, kind="maj"):
    """Official sample macro of the submitted outputs. choice[n] = table column submitted for idx[n]."""
    idx = np.asarray(idx); choice = np.asarray(choice)
    IF, CR, EM = {"maj": (tab.IF, tab.CR, tab.EM), "soft": (tab.IF_soft, tab.CR_soft, tab.EM),
                  "v23": (tab.IF_v23, tab.CR_v23, tab.EM_v23), "v1": (tab.IF_v1, tab.CR_v1, tab.EM_v1)}[kind]
    i_f = IF[idx, choice]; c_r = CR[idx, choice]; em = EM[idx, choice]
    ifm, crm = 100 * np.nanmean(i_f), 100 * np.nanmean(c_r)
    ifp = tab.IF_pass[idx, choice].sum() / tab.n_IF_rub[idx].sum()
    crp = tab.CR_pass[idx, choice].sum() / tab.n_CR_rub[idx].sum()
    return dict(IF=ifm, CR=crm, EMR=100 * em.mean(), J=0.5 * ifm + 0.5 * crm,
                IF_micro=100 * ifp, CR_micro=100 * crp, n=len(idx),
                n_IF_missing=int((~np.isfinite(tab.IF[idx, 0])).sum()),
                n_CR_missing=int((~np.isfinite(tab.CR[idx, 0])).sum()))


def per_clip_J(tab, idx, choice, kind="maj"):
    """Per-clip contributions whose mean equals macro J on idx (used for paired bootstrap)."""
    R, _ = reward_matrix(tab, idx, kind=kind, w=0.5, beta=0.0)
    return 100 * R[np.asarray(idx), np.asarray(choice)]
