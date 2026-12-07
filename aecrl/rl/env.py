# -*- coding: utf-8 -*-
"""Cost-aware editing cascade (MDP v2) as a self-contained environment. No Gymnasium.

Actions (|A| = 2K+1):  a in [0, K)      -> CALL_k   (execute arm k: reveal phi_ik, pay mu*c_ik)
                       a == K           -> SUBMIT_0 (identity, always valid)
                       a in [K+1, 2K]   -> SUBMIT_j (submit executed arm j = a-K-1)
Mask: CALL_k iff m_k == 0 and b > 0; SUBMIT_0 always; SUBMIT_j iff m_j == 1.
Reward: CALL_k -> -mu * c_ik ; SUBMIT_j -> R_ij (decomposed reward matrix passed in). gamma = 1.
Every episode ends with terminated=True (budget exhaustion leaves only SUBMIT actions; no truncation).

The simulator is a deterministic lookup given the clip; it looks stochastic to an agent that does not
know i (empirical kernel P(phi_ik | s)).
"""
import numpy as np


class CascadeEnv:
    def __init__(self, tab, feat, ids, arms, B, mu, R, cost="tool", seed=0, order="random"):
        """tab: rl.data.Table; feat: fitted Featurizer whose arm_cols == arms; ids: clip ids of the split;
        R: [N, A] submit-reward matrix (table columns); mu: cost weight (J fraction per minute)."""
        self.tab, self.feat = tab, feat
        self.arm_names = list(arms)
        self.cols = tab.arm_cols(arms)
        assert list(feat.arm_cols) == self.cols, "featurizer fitted for other arms"
        self.K = len(self.cols)
        assert 0 <= B <= self.K
        self.B, self.mu, self.R = int(B), float(mu), R
        self.C = tab.cost[cost]
        self.rows = tab.idx(ids)
        self.n_actions = 2 * self.K + 1
        self.obs_dim = feat.obs_dim
        self.rng = np.random.RandomState(seed)
        self.order, self._ptr = order, 0
        self.i = None

    # ---- core API ----
    def reset(self, seed=None, clip=None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        if clip is not None:                                  # table row or clip id
            self.i = self.tab.pos[clip] if isinstance(clip, str) else int(clip)
        elif self.order == "sequential":
            self.i = self.rows[self._ptr % len(self.rows)]; self._ptr += 1
        else:
            self.i = self.rows[self.rng.randint(len(self.rows))]
        self.m = np.zeros(self.K, bool)
        self.cum_cost, self.b, self.t, self.done = 0.0, self.B, 0, False
        self.n_tool = 0.0
        return self._obs(), self._info(step_cost=0.0)

    def action_mask(self):
        mask = np.zeros(self.n_actions, bool)
        if not self.done:
            mask[:self.K] = (~self.m) & (self.b > 0)
            mask[self.K] = True
            mask[self.K + 1:] = self.m
        return mask

    def step(self, a):
        a = int(a)
        assert not self.done, "episode finished: call reset()"
        mask = self.action_mask()
        assert mask[a], "invalid action %d under mask %s" % (a, mask.astype(int))
        self.t += 1
        if a < self.K:
            col = self.cols[a]
            c = float(self.C[self.i, col])
            self.m[a] = True; self.b -= 1; self.cum_cost += c
            self.n_tool += float(self.tab.phi[self.i, col, 0])
            r = -self.mu * c
            return self._obs(), r, False, self._info(step_cost=c, action=a)
        j = 0 if a == self.K else self.cols[a - self.K - 1]
        r = float(self.R[self.i, j])
        self.done, self.submitted = True, j
        return self._obs(), r, True, self._info(step_cost=0.0, action=a, submitted=j)

    # ---- helpers ----
    def _obs(self):
        return self.feat.obs(self.i, self.m, self.cum_cost, self.b, self.B)

    def _info(self, step_cost, action=None, submitted=None):
        """Observable info + bookkeeping. 'row' is the clip identity: only oracle baselines may use it."""
        return dict(row=self.i, clip=self.tab.ids[self.i], mask=self.action_mask(), cost=step_cost,
                    cum_cost=self.cum_cost, n_tool_calls=self.n_tool, executed=self.m.copy(), b=self.b,
                    t=self.t, action=action, submitted=submitted, truncated=False,
                    phi_raw={k: self.tab.phi[self.i, self.cols[k]] for k in np.flatnonzero(self.m)})

    def action_name(self, a):
        if a < self.K:
            return "CALL_" + self.arm_names[a]
        if a == self.K:
            return "SUBMIT_identity"
        return "SUBMIT_" + self.arm_names[a - self.K - 1]


class BanditEnv:
    """Track A: one-step best-of-(K+1) selection. Context = [x_i, phi_i1..phi_iK]; arm 0 = identity.
    feedback='full' reveals the reward of every arm; 'bandit' only the chosen one."""

    def __init__(self, tab, feat, ids, arms, R, feedback="bandit", seed=0, order="random"):
        self.tab, self.feat, self.R = tab, feat, R
        self.cols = [0] + tab.arm_cols(arms)
        self.arm_names = ["identity"] + list(arms)
        self.n_arms = len(self.cols)
        self.rows = tab.idx(ids)
        self.feedback = feedback
        self.rng = np.random.RandomState(seed)
        self.order, self._ptr = order, 0
        self.ctx_dim = feat.dx + feat.K * feat.dphi

    def reset(self, seed=None, clip=None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        if clip is not None:
            self.i = self.tab.pos[clip] if isinstance(clip, str) else int(clip)
        elif self.order == "sequential":
            self.i = self.rows[self._ptr % len(self.rows)]; self._ptr += 1
        else:
            self.i = self.rows[self.rng.randint(len(self.rows))]
        return self.feat.bandit_context(self.i), dict(row=self.i, clip=self.tab.ids[self.i])

    def action_mask(self):
        return np.ones(self.n_arms, bool)

    def step(self, a):
        r = float(self.R[self.i, self.cols[a]])
        info = dict(row=self.i, arm=self.arm_names[a])
        if self.feedback == "full":
            info["all_rewards"] = self.R[self.i, self.cols].astype(np.float64)
        return None, r, True, info
