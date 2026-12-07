# -*- coding: utf-8 -*-
"""Replay buffer (DQN family) and on-policy rollout buffer with GAE (PPO / REINFORCE)."""
import numpy as np
import torch


class ReplayBuffer:
    """Uniform replay storing (s, a, r, s', d, mask(s), mask(s')). Masks are needed for the masked
    argmax in the Double-DQN target and the masked logsumexp in CQL."""

    def __init__(self, capacity, obs_dim, n_actions, seed=0):
        self.cap, self.n, self.p = int(capacity), 0, 0
        self.s = np.zeros((self.cap, obs_dim), np.float32); self.s2 = np.zeros_like(self.s)
        self.a = np.zeros(self.cap, np.int64); self.r = np.zeros(self.cap, np.float32)
        self.d = np.zeros(self.cap, np.float32)
        self.m = np.zeros((self.cap, n_actions), bool); self.m2 = np.zeros_like(self.m)
        self.rng = np.random.RandomState(seed)

    def add(self, s, a, r, s2, d, m, m2):
        p = self.p
        self.s[p], self.a[p], self.r[p], self.s2[p], self.d[p], self.m[p], self.m2[p] = s, a, r, s2, d, m, m2
        self.p = (p + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def __len__(self):
        return self.n

    def sample(self, batch, device="cpu"):
        k = self.rng.randint(0, self.n, size=batch)
        T = lambda x, dt=torch.float32: torch.as_tensor(x[k], dtype=dt, device=device)
        return dict(s=T(self.s), a=T(self.a, torch.int64), r=T(self.r), s2=T(self.s2), d=T(self.d),
                    m=T(self.m, torch.bool), m2=T(self.m2, torch.bool))

    def save(self, path):
        np.savez_compressed(path, s=self.s[:self.n], a=self.a[:self.n], r=self.r[:self.n], s2=self.s2[:self.n],
                            d=self.d[:self.n], m=self.m[:self.n], m2=self.m2[:self.n])


class RolloutBuffer:
    """Fixed-length on-policy storage. old log-probs are stored at collection time (PPO ratio)."""

    def __init__(self, size, obs_dim, n_actions):
        self.size = size
        self.s = np.zeros((size, obs_dim), np.float32); self.m = np.zeros((size, n_actions), bool)
        self.a = np.zeros(size, np.int64); self.logp = np.zeros(size, np.float32)
        self.v = np.zeros(size, np.float32); self.r = np.zeros(size, np.float32); self.d = np.zeros(size, np.float32)
        self.ptr = 0

    def add(self, s, m, a, logp, v, r, d):
        k = self.ptr
        self.s[k], self.m[k], self.a[k], self.logp[k], self.v[k], self.r[k], self.d[k] = s, m, a, logp, v, r, d
        self.ptr += 1

    def full(self):
        return self.ptr >= self.size

    def compute(self, last_v=0.0, gamma=1.0, lam=0.95):
        """GAE  A_t = sum_k (gamma*lam)^k delta_{t+k},  delta_t = r_t + gamma*(1-d_t)*V(s_{t+1}) - V(s_t).
        d_t = 1 at the terminal step (V of terminal = 0). Returns = A + V (critic target)."""
        n = self.ptr
        adv = np.zeros(n, np.float32); g = 0.0
        for t in reversed(range(n)):
            nv = last_v if t == n - 1 else self.v[t + 1]
            nonterm = 1.0 - self.d[t]
            delta = self.r[t] + gamma * nonterm * nv - self.v[t]
            g = delta + gamma * lam * nonterm * g
            adv[t] = g
        self.adv, self.ret = adv, adv + self.v[:n]
        return self.adv, self.ret

    def reward_to_go(self, gamma=1.0):
        """Monte-Carlo G_t = sum_{t'>=t} gamma^{t'-t} r_{t'} within each episode (REINFORCE)."""
        n = self.ptr; G = np.zeros(n, np.float32); g = 0.0
        for t in reversed(range(n)):
            g = self.r[t] + gamma * (1.0 - self.d[t]) * g
            G[t] = g
        return G

    def tensors(self, device="cpu"):
        n = self.ptr
        T = lambda x, dt=torch.float32: torch.as_tensor(x[:n], dtype=dt, device=device)
        return dict(s=T(self.s), m=T(self.m, torch.bool), a=T(self.a, torch.int64), logp=T(self.logp),
                    v=T(self.v), adv=torch.as_tensor(self.adv, device=device), ret=torch.as_tensor(self.ret, device=device))

    def reset(self):
        self.ptr = 0
