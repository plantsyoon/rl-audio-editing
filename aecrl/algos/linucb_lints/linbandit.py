# -*- coding: utf-8 -*-
"""LinUCB / LinTS (disjoint linear contextual bandit) in PyTorch, CPU only.

Track A (MDP v2): one-step best-of-(K+1) selection over {identity, E15, E12, E13}.
Context x = [x_i, phi_i1..phi_iK, 1]   (shared by every arm; the arm's own model is disjoint).

Contextual bandit setting  [05 p.38]: observe a d-dim context, pick an arm, learn how context relates to reward.
UCB rule                   [05 p.26]: UCB(a) = Q(a) + sqrt(2 log t / N(a))  ->  linear version (Li et al. 2010, Alg. 1):
    A_a = lam*I + sum_{t: a_t=a} x_t x_t^T,   b_a = sum r_t x_t,   theta_a = A_a^{-1} b_a
    p_a(x) = theta_a^T x + alpha * sqrt(x^T A_a^{-1} x)          (Q(a) -> theta_a^T x, 1/N(a) -> x^T A_a^{-1} x)
Thompson sampling          [05 p.36]: sample from the posterior, pull the arm with the highest sample, update it
    -> linear-Gaussian version (Agrawal & Goyal 2013): theta~_a ~ N(theta_a, v^2 A_a^{-1}),  a = argmax theta~_a^T x
    (Beta(alpha,beta) win/lose counts on the slide  <->  Gaussian posterior of the ridge here).
Updates use Sherman-Morrison: A^{-1} <- A^{-1} - (A^{-1}x)(A^{-1}x)^T / (1 + x^T A^{-1} x), with an exact re-inverse
of A every `refresh` updates to stop numerical drift.

feedback='bandit': only the chosen arm's (A_a, b_a) is updated (the standard bandit protocol, replayed on logged data).
feedback='full'  : every arm is updated with its own reward each round (= online ridge regression; the exploration
                   bonus then only changes which arm is *played* during training, never what is learned).
"""
import torch

torch.set_default_dtype(torch.float64)


class LinBandit:
    def __init__(self, n_arms, d, lam=1.0, alpha=1.0, v=0.5, mode="ucb", seed=0, refresh=2000):
        assert mode in ("ucb", "ts")
        self.n, self.d, self.lam, self.alpha, self.v, self.mode = n_arms, d, float(lam), float(alpha), float(v), mode
        self.refresh = refresh
        eye = torch.eye(d)
        self.A = lam * eye.repeat(n_arms, 1, 1)               # [n,d,d]
        self.Ainv = eye.repeat(n_arms, 1, 1) / lam
        self.b = torch.zeros(n_arms, d)
        self.theta = torch.zeros(n_arms, d)
        self.counts = torch.zeros(n_arms)
        self.n_updates = 0
        self.gen = torch.Generator().manual_seed(int(seed))
        self._L = None                                         # cached Cholesky factors of A^{-1} (TS)
        self._dirty = torch.ones(n_arms, dtype=torch.bool)

    # ----- action selection -----
    def scores(self, x, explore=True):
        """x: [d] context. explore=False -> greedy posterior mean theta_a^T x (deployment policy)."""
        mean = self.theta @ x                                  # [n]
        if not explore:
            return mean
        if self.mode == "ucb":                                 # [05 p.26] / Li 2010 eq. (5)
            var = torch.einsum("d,nde,e->n", x, self.Ainv, x).clamp_min(0.0)
            return mean + self.alpha * var.sqrt()
        # Thompson sampling [05 p.36] / Agrawal & Goyal 2013: theta~_a ~ N(theta_a, v^2 A_a^{-1}), score theta~_a^T x.
        # For a single context x the score is a linear map of a Gaussian, so it is sampled exactly as the scalar
        # theta~_a^T x ~ N(theta_a^T x, v^2 x^T A_a^{-1} x) (same distribution, no d x d Cholesky per step).
        var = torch.einsum("d,nde,e->n", x, self.Ainv, x).clamp_min(0.0)
        z = torch.randn(self.n, generator=self.gen)
        return mean + self.v * var.sqrt() * z

    def select(self, x, explore=True):
        s = self.scores(x, explore)
        s = s + 1e-12 * torch.rand(self.n, generator=self.gen)  # random tie-break (t=0: all scores equal)
        return int(torch.argmax(s))

    def greedy_batch(self, X):
        """X: [m,d] -> greedy arm per row (deterministic)."""
        return torch.argmax(X @ self.theta.T, 1)

    # ----- updates (Sherman-Morrison) -----
    def update(self, k, x, r):
        Ax = self.Ainv[k] @ x
        self.Ainv[k] -= torch.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.A[k] += torch.outer(x, x)
        self.b[k] += r * x
        self.theta[k] = self.Ainv[k] @ self.b[k]
        self.counts[k] += 1
        self._dirty[k] = True
        self._tick()

    def update_full(self, x, rvec):
        Ax = self.Ainv @ x                                     # [n,d]
        den = 1.0 + Ax @ x                                     # [n]
        self.Ainv -= Ax[:, :, None] * Ax[:, None, :] / den[:, None, None]
        self.A += torch.outer(x, x)[None]
        self.b += rvec[:, None] * x[None]
        self.theta = torch.einsum("nde,ne->nd", self.Ainv, self.b)
        self.counts += 1
        self._dirty[:] = True
        self._tick()

    def _tick(self):
        self.n_updates += 1
        if self.refresh and self.n_updates % self.refresh == 0:
            self.Ainv = torch.linalg.inv(self.A)
            self.theta = torch.einsum("nde,ne->nd", self.Ainv, self.b)

    def pred_sq_err(self, k, x, r):
        return float((r - self.theta[k] @ x) ** 2)

    # ----- checkpoint -----
    def state_dict(self):
        return dict(n=self.n, d=self.d, lam=self.lam, alpha=self.alpha, v=self.v, mode=self.mode,
                    refresh=self.refresh, A=self.A.clone(), Ainv=self.Ainv.clone(), b=self.b.clone(),
                    theta=self.theta.clone(), counts=self.counts.clone(), n_updates=self.n_updates,
                    gen=self.gen.get_state())

    @classmethod
    def from_state(cls, sd):
        m = cls(sd["n"], sd["d"], sd["lam"], sd["alpha"], sd["v"], sd["mode"], 0, sd["refresh"])
        for k in ("A", "Ainv", "b", "theta", "counts"):
            setattr(m, k, sd[k].clone())
        m.n_updates = sd["n_updates"]; m.gen.set_state(sd["gen"])
        return m


class TrackAPolicy:
    """Deploys a frozen LinBandit in the shared CascadeEnv: CALL every arm, then SUBMIT the greedy arm.
    The context is read from obs only (no clip identity): obs = [x, m, Phi=[m_k phi_k], C, b/B]."""
    name = "lin_bandit"

    def __init__(self, model, feat, name=None):
        self.m, self.f, self.K = model, feat, feat.K
        if name:
            self.name = name

    def act(self, obs, mask, info):
        for k in range(self.K):
            if mask[k]:
                return k                                       # CALL_k
        f, K = self.f, self.K
        ctx = torch.as_tensor(list(obs[:f.dx]) + list(obs[f.dx + K:f.dx + K + K * f.dphi]) + [1.0])
        a = int(torch.argmax(self.m.theta @ ctx))              # arm 0 = identity
        return K if a == 0 else K + a                          # SUBMIT_0 / SUBMIT_{a-1}
