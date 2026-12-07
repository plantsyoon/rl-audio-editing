# -*- coding: utf-8 -*-
"""Non-RL baseline policies for CascadeEnv. Interface: act(obs, mask, info) -> action index.

Action layout (K arms): CALL_k = k, SUBMIT_identity = K, SUBMIT_k = K+1+k.
Policies flagged privileged=True read the clip identity (info['row']) and the true reward: they are
upper bounds, never deployable.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from .data import macro_metrics


def CALL(k):
    return k


def SUB0(K):
    return K


def SUB(k, K):
    return K + 1 + k


class Policy:
    name = "policy"
    privileged = False

    def act(self, obs, mask, info):
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.RandomState(seed)

    def act(self, obs, mask, info):
        return int(self.rng.choice(np.flatnonzero(mask)))

    def probs(self, obs, mask, info):
        return mask / mask.sum()


class IdentityPolicy(Policy):
    name = "identity"

    def __init__(self, K):
        self.K = K

    def act(self, obs, mask, info):
        return SUB0(self.K)


class AlwaysArm(Policy):
    """CALL_k then SUBMIT_k. With k = E15 this is the existing LLM agent (E15)."""

    def __init__(self, k, K, name=None):
        self.k, self.K = k, K
        self.name = name or "always_%d" % k

    def act(self, obs, mask, info):
        if info["executed"][self.k]:
            return SUB(self.k, self.K)
        return CALL(self.k) if mask[CALL(self.k)] else SUB0(self.K)


class BestSingle(AlwaysArm):
    """Arm with the largest official J_mu on the training rows (identity optional)."""

    def __init__(self, tab, train_idx, cols, mu=0.0, cost="tool", include_identity=False):
        K = len(cols)
        cand = ([(-1, 0)] if include_identity else []) + list(enumerate(cols))
        score = {}
        for k, c in cand:
            m = macro_metrics(tab, train_idx, np.full(len(train_idx), c))
            score[k] = m["J"] - 100 * mu * tab.cost[cost][train_idx, c].mean()
        self.scores = score
        best = max(score, key=score.get)
        self.identity = best == -1
        super().__init__(max(best, 0), K, name="best_single")
        self.chosen = "identity" if self.identity else tab.arms[cols[best]]

    def act(self, obs, mask, info):
        if self.identity:
            return SUB0(self.K)
        return super().act(obs, mask, info)


def rule_flag(phi, names):
    """Post-hoc gate failure flag from an executed arm's trace summary (observable)."""
    g = lambda n: phi[names.index(n)]
    return bool(g("error") > 0 or g("n_llm_loop_error") > 0 or g("n_no_tool_call") > 0 or g("budget_hit") > 0
                or (g("fallback_used") > 0 and g("n_spans") == 0))


class RuleCascade(Policy):
    """Rule-based: run arm k (E15); if its trace shows a failure flag, revert to identity (post-hoc gate:
    changes quality only, cost saving is zero)."""
    name = "rule_cascade"

    def __init__(self, k, K, phi_names):
        self.k, self.K, self.names = k, K, list(phi_names)

    def act(self, obs, mask, info):
        if not info["executed"][self.k]:
            return CALL(self.k) if mask[CALL(self.k)] else SUB0(self.K)
        return SUB0(self.K) if rule_flag(info["phi_raw"][self.k], self.names) else SUB(self.k, self.K)


class OracleOne(Policy):
    """Hindsight best single output per clip with its cost: argmax_j R_sel[i,j] - mu*c_ij over identity and
    the arms, then execute only that arm (cost-aware naive oracle). R_sel = 'maj' -> naive (noise-inflated);
    R_sel = vote-1 matrix -> selection half of the judge-noise crossfit bound (evaluate with kind='v23')."""
    name = "oracle_one"
    privileged = True

    def __init__(self, R_sel, cols, cost_mat, mu):
        self.R, self.cols, self.C, self.mu, self.K = R_sel, list(cols), cost_mat, mu, len(cols)

    def act(self, obs, mask, info):
        i = info["row"]
        vals = [self.R[i, 0]] + [self.R[i, c] - self.mu * self.C[i, c] for c in self.cols]
        best = int(np.argmax(vals))                     # ties -> identity first, then arm order
        if best == 0:
            return SUB0(self.K)
        k = best - 1
        return SUB(k, self.K) if info["executed"][k] else CALL(k)


class OracleAll(Policy):
    """Execute every arm (B=K) and submit the hindsight best (pays the full cost)."""
    name = "oracle_all"
    privileged = True

    def __init__(self, R_sel, cols):
        self.R, self.cols, self.K = R_sel, list(cols), len(cols)

    def act(self, obs, mask, info):
        for k in range(self.K):
            if mask[CALL(k)]:
                return CALL(k)
        i = info["row"]
        vals = [self.R[i, 0]] + [self.R[i, c] if info["executed"][k] else -np.inf for k, c in enumerate(self.cols)]
        b = int(np.argmax(vals))
        return SUB0(self.K) if b == 0 else SUB(b - 1, self.K)


class PrestopE15(Policy):
    """x-only pre-stop + E15: a logistic model on x predicts P(R_E15 > R_identity); below the threshold
    submit identity without any CALL (the only path that saves cost), otherwise run E15 and submit it.
    Threshold chosen on inner_val for the given mu; final model refitted on outer_train."""
    name = "prestop_e15"

    def __init__(self, tab, feat, k, K, R_train, inner_train, inner_val, outer_train, mu, cost="tool",
                 grid=np.linspace(0.0, 1.0, 41), C=1.0):
        self.k, self.K = k, K
        col = feat.arm_cols[k]
        X = feat.X
        def fit(idx):
            y = (R_train[idx, col] > R_train[idx, 0]).astype(int)
            return LogisticRegression(C=C, max_iter=2000).fit(X[idx], y)
        def jmu(idx, p, tau):
            ch = np.where(p >= tau, col, 0)
            m = macro_metrics(tab, idx, ch)
            return m["J"] - 100 * mu * tab.cost[cost][idx, ch].mean()
        m0 = fit(inner_train); p = m0.predict_proba(X[inner_val])[:, 1]
        sc = [jmu(inner_val, p, t) for t in grid]
        self.tau = float(grid[int(np.argmax(sc))]); self.inner_scores = dict(zip(map(float, grid), sc))
        self.model = fit(outer_train)
        self.feat = feat

    def act(self, obs, mask, info):
        if info["executed"][self.k]:
            return SUB(self.k, self.K)
        p = self.model.predict_proba(self.feat.X[info["row"]][None])[0, 1]   # x_i only (same as obs[:dx])
        return CALL(self.k) if p >= self.tau and mask[CALL(self.k)] else SUB0(self.K)


class PlugInTrackA(Policy):
    """Track A plug-in: execute all arms (B=K), predict R_ij with ridge on [x_i, phi_ij] per arm (identity:
    ridge on x_i), submit argmax. Ridge alpha chosen on inner_val (official J), refit on outer_train."""
    name = "plugin_ridge"

    def __init__(self, tab, feat, R_train, inner_train, inner_val, outer_train, alphas=(0.1, 1, 10, 100, 1000)):
        self.feat, self.K = feat, feat.K
        self.cols = [0] + list(feat.arm_cols)
        def design(idx, j):
            return feat.X[idx] if j == 0 else np.concatenate([feat.X[idx], feat.PHI[idx, j - 1]], 1)
        def fit(idx, alpha):
            return [Ridge(alpha=alpha).fit(design(idx, j), R_train[idx, c]) for j, c in enumerate(self.cols)]
        def choose(models, idx):
            P = np.stack([m.predict(design(idx, j)) for j, m in enumerate(models)], 1)
            return np.array(self.cols)[P.argmax(1)]
        sc = {a: macro_metrics(tab, inner_val, choose(fit(inner_train, a), inner_val))["J"] for a in alphas}
        self.alpha = max(sc, key=sc.get); self.inner_scores = sc
        self.models = fit(outer_train, self.alpha)
        self._design = design

    def act(self, obs, mask, info):
        for k in range(self.K):
            if mask[CALL(k)]:
                return CALL(k)
        i = info["row"]
        P = [m.predict(self._design(np.array([i]), j))[0] if (j == 0 or info["executed"][j - 1]) else -np.inf
             for j, m in enumerate(self.models)]                  # B<K: only executed arms can be submitted
        b = int(np.argmax(P))
        return SUB0(self.K) if b == 0 else SUB(b - 1, self.K)
