# -*- coding: utf-8 -*-
"""DP plug-in (Track B): backward induction over executed subsets S with learned regressors
(fitted Q iteration, Ernst et al. 2005), the strongest non-RL baseline with the same features (P1).

  Q(S, SUBMIT_j) = f_{S,j}(x, Phi_S)                   target R_ij          (j = identity or k in S)
  Q(S, CALL_k)   = g_{S,k}(x, Phi_S)                   target -mu*c_ik + V_oof(S u {k})   (|S| < B)
  V(S)           = max over valid actions of Q(S, .)
Subsets are processed from largest to smallest; the bootstrap targets V(S u {k}) use within-train K-fold
out-of-fold predictions (so a regressor's in-sample fit does not inflate its parent's target).
gamma = 1 (MDP v2). The model class / ridge alpha is chosen on inner_val by official J_mu, then refit on
the fold's whole training part. State features are read from obs (no clip identity), except for
model='lookup' (true reward, clip-indexed) which is a privileged unit-test oracle.
"""
import itertools
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from .baselines import CALL, SUB, SUB0, Policy
from .data import macro_metrics


def subsets(K, B):
    return [S for n in range(min(B, K), -1, -1) for S in itertools.combinations(range(K), n)]


class _Lookup:
    """True-reward 'regressor': returns the training target of the same row (privileged)."""
    def fit(self, rows, X, y):
        self.d = dict(zip(rows.tolist(), y.tolist())); return self

    def predict(self, rows, X):
        return np.array([self.d[r] for r in rows.tolist()])


class _Sk:
    def __init__(self, est):
        self.est = est

    def fit(self, rows, X, y):
        self.est.fit(X, y); return self

    def predict(self, rows, X):
        return self.est.predict(X)


def make_model(spec, seed=0):
    if spec == "lookup":
        return _Lookup()
    if spec.startswith("ridge"):
        return _Sk(Ridge(alpha=float(spec[5:])))
    if spec == "gbm":
        return _Sk(HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
                                                 min_samples_leaf=20, l2_regularization=1.0, random_state=seed))
    raise ValueError(spec)


class FQIModel:
    """Fitted Q tables for one model spec on training rows T."""

    def __init__(self, feat, R, cost_mat, mu, B, spec, n_inner=5, seed=0):
        self.feat, self.R, self.C, self.mu, self.B, self.spec = feat, R, cost_mat, float(mu), int(B), spec
        self.K, self.cols = feat.K, list(feat.arm_cols)
        self.n_inner, self.seed = (0 if spec == "lookup" else n_inner), seed

    def design(self, S, X, PHI):
        """X [n,dx], PHI [n,K,dphi] -> [x, Phi_S] (only executed arms' summaries)."""
        return X if not S else np.concatenate([X, PHI[:, list(S), :].reshape(len(X), -1)], 1)

    def _fit_oof(self, rows, D, y):
        m = make_model(self.spec, self.seed).fit(rows, D, y)
        if self.n_inner <= 1:
            return m, m.predict(rows, D)
        oof = np.empty(len(y))
        for tr, te in KFold(self.n_inner, shuffle=True, random_state=self.seed).split(D):
            oof[te] = make_model(self.spec, self.seed).fit(rows[tr], D[tr], y[tr]).predict(rows[te], D[te])
        return m, oof

    def fit(self, T):
        T = np.asarray(T)
        X, PHI = self.feat.X[T].astype(np.float64), self.feat.PHI[T].astype(np.float64)
        self.sub, self.call, V = {}, {}, {}
        for S in subsets(self.K, self.B):
            D = self.design(S, X, PHI)
            cand = []
            for j in [-1] + list(S):                                # -1 = identity
                col = 0 if j < 0 else self.cols[j]
                m, oof = self._fit_oof(T, D, self.R[T, col]); self.sub[(S, j)] = m; cand.append(oof)
            if len(S) < self.B:
                for k in range(self.K):
                    if k in S:
                        continue
                    S2 = tuple(sorted(S + (k,)))
                    y = -self.mu * self.C[T, self.cols[k]] + V[S2]
                    m, oof = self._fit_oof(T, D, y); self.call[(S, k)] = m; cand.append(oof)
            V[S] = np.max(np.stack(cand, 1), 1)
        self.V0_train = float(V[()].mean())
        return self

    def q_values(self, S, rows, X, PHI):
        """Q over the 2K+1 actions for states with executed set S (invalid -> -inf)."""
        D = self.design(S, X, PHI)
        Q = np.full((len(rows), 2 * self.K + 1), -np.inf)
        Q[:, self.K] = self.sub[(S, -1)].predict(rows, D)
        for k in S:
            Q[:, self.K + 1 + k] = self.sub[(S, k)].predict(rows, D)
        if len(S) < self.B:
            for k in range(self.K):
                if k not in S:
                    Q[:, k] = self.call[(S, k)].predict(rows, D)
        return Q

    def rollout(self, rows):
        """Greedy simulated rollout on rows -> submitted table column, cost (minutes)."""
        rows = np.asarray(rows)
        X, PHI = self.feat.X[rows].astype(np.float64), self.feat.PHI[rows].astype(np.float64)
        Qs = {S: self.q_values(S, rows, X, PHI) for S in subsets(self.K, self.B)}
        choice, cost = np.zeros(len(rows), int), np.zeros(len(rows))
        for n, i in enumerate(rows):
            S = ()
            while True:
                a = int(np.argmax(Qs[S][n]))
                if a < self.K:
                    cost[n] += self.C[i, self.cols[a]]; S = tuple(sorted(S + (a,)))
                    continue
                choice[n] = 0 if a == self.K else self.cols[a - self.K - 1]
                break
        return choice, cost


class DPPlugIn(Policy):
    name = "dp_plugin"

    def __init__(self, tab, feat, R, cost_mat, mu, B, fit_idx, sel_train_idx=None, sel_val_idx=None,
                 specs=("ridge1", "ridge10", "ridge100", "ridge1000", "gbm"), n_inner=5, seed=0):
        t0 = time.time()
        self.K, self.feat, self.B = feat.K, feat, B
        self.privileged = specs == ("lookup",)
        self.inner_scores = {}
        if len(specs) > 1:
            assert sel_train_idx is not None and sel_val_idx is not None
            for sp in specs:
                m = FQIModel(feat, R, cost_mat, mu, B, sp, n_inner, seed).fit(sel_train_idx)
                ch, c = m.rollout(sel_val_idx)
                self.inner_scores[sp] = macro_metrics(tab, sel_val_idx, ch)["J"] - 100 * mu * c.mean()
            self.spec = max(self.inner_scores, key=self.inner_scores.get)
        else:
            self.spec = specs[0]
        self.model = FQIModel(feat, R, cost_mat, mu, B, self.spec, n_inner, seed).fit(fit_idx)
        self.fit_sec = time.time() - t0

    def act(self, obs, mask, info):
        f, K = self.feat, self.K
        x = obs[:f.dx][None].astype(np.float64)
        m = obs[f.dx:f.dx + K] > 0.5
        PHI = obs[f.dx + K:f.dx + K + K * f.dphi].reshape(1, K, f.dphi).astype(np.float64)
        S = tuple(int(k) for k in np.flatnonzero(m))
        rows = np.array([info["row"]])                         # used only by the privileged 'lookup' model
        Q = self.model.q_values(S, rows, x, PHI)[0]
        Q[~mask] = -np.inf
        return int(np.argmax(Q))
