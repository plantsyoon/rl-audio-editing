# -*- coding: utf-8 -*-
"""REINFORCE with baseline for the cost-aware editing cascade (MDP v2), implemented directly in PyTorch.

Lecture references (00_강의자료):
  [07_PG_r2 p.31]   REINFORCE with reward-to-go:  grad J ~= (1/N) sum_i sum_t grad log pi(a_t|s_t) * G_t,
                    G_t = sum_{t'>=t} gamma^{t'-t} r_{t'}   (gamma = 1 here: finite episodes, terminal reward).
  [07_PG_r2 p.33-37] Baseline b(s_t) does not change the expected gradient (E[grad log pi * b(s)] = 0) and
                    reduces variance; b = learned state value V_psi(s_t) fitted by MSE to G_t.
  [09_PPO_v2 p.49]  GRPO (Shao et al. 2024, DeepSeekMath): baseline = mean return of a group of G rollouts
                    from the same prompt (here: the same clip). We use the leave-one-out mean of the other G-1
                    returns (RLOO, Kool et al. 2019) so the baseline does not depend on the rollout's own actions
                    and the estimator stays unbiased; no std normalisation (Dr. GRPO, Liu et al. 2025).
  [10_RL_Practice p.24] normalised entropy H/ln|A(s)| is logged.

Group baseline and reward-to-go: with b_t = mean_{-g}(G_0) - sum_{t'<t} r_{t'}  (a function of the other
rollouts and of s_t, since the cumulative cost C_t is part of s_t) the advantage is A_t = G_t - b_t
= G_0^{(g)} - mean_{-g} G_0, the same for every step of the episode.

Masked policy:  pi(a|s) = 1[a in A(s)] e^{z_a} / sum_b 1[b in A(s)] e^{z_b}  (rl.nets.masked_dist).
"""
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn

from rl.nets import MLP, masked_dist, normalized_entropy


class PolicyNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=(64, 64)):
        super().__init__()
        self.pi = MLP(obs_dim, n_actions, hidden)

    def dist(self, s, m):
        return masked_dist(self.pi(s), m)


class GreedyPolicy:
    """Deployable wrapper used by rl.evaluate: act = argmax of the masked policy (or a sample)."""

    def __init__(self, net, sample=False, seed=0, name="reinforce"):
        self.net, self.sample, self.name = net, sample, name
        self.g = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def _d(self, obs, mask):
        return self.net.dist(torch.as_tensor(obs, dtype=torch.float32)[None],
                             torch.as_tensor(mask, dtype=torch.bool)[None])

    def act(self, obs, mask, info):
        d = self._d(obs, mask)
        if self.sample:
            return int(torch.multinomial(d.probs[0], 1, generator=self.g))
        return int(d.probs[0].argmax())

    def probs(self, obs, mask, info):
        return self._d(obs, mask).probs[0].numpy()


class Reinforce:
    """baseline in {'value', 'group', 'none'}; G = rollouts per clip (G=1 -> 'value' or 'none')."""

    def __init__(self, obs_dim, n_actions, lr=3e-4, lr_v=1e-3, G=1, baseline="value", ent_coef=0.01,
                 batch_episodes=64, hidden=(64, 64), weight_decay=1e-4, v_iters=4, seed=0):
        torch.manual_seed(seed)
        self.pi = PolicyNet(obs_dim, n_actions, hidden)
        self.v = MLP(obs_dim, 1, hidden)
        self.opt = torch.optim.Adam(self.pi.parameters(), lr=lr, weight_decay=weight_decay)
        self.opt_v = torch.optim.Adam(self.v.parameters(), lr=lr_v, weight_decay=weight_decay)
        assert batch_episodes % G == 0
        self.G, self.baseline, self.ent_coef = int(G), baseline, ent_coef
        self.batch_episodes, self.v_iters = batch_episodes, v_iters
        self.rng = np.random.RandomState(seed)
        self.tg = torch.Generator().manual_seed(seed)
        self.steps, self.updates = 0, 0

    # ---------------- rollout ----------------
    @torch.no_grad()
    def collect(self, env):
        """64 episodes = (64/G) clips x G rollouts each. Returns flat step arrays + episode bookkeeping."""
        S, M, A, Rw, EP = [], [], [], [], []
        ep_ret, ep_clip, ep_cost = [], [], []
        n_clips = self.batch_episodes // self.G
        clips = env.rows[self.rng.randint(len(env.rows), size=n_clips)]
        e = 0
        for c in clips:
            for _ in range(self.G):
                obs, info = env.reset(clip=int(c))
                ret = 0.0
                while True:
                    mask = env.action_mask()
                    d = self.pi.dist(torch.as_tensor(obs)[None], torch.as_tensor(mask)[None])
                    a = int(torch.multinomial(d.probs[0], 1, generator=self.tg))
                    S.append(obs); M.append(mask); A.append(a); EP.append(e)
                    obs, r, done, info = env.step(a)
                    Rw.append(r); ret += r
                    if done:
                        break
                ep_ret.append(ret); ep_clip.append(int(c)); ep_cost.append(info["cum_cost"]); e += 1
        self.steps += len(A)
        return dict(s=np.asarray(S, np.float32), m=np.asarray(M, bool), a=np.asarray(A, np.int64),
                    r=np.asarray(Rw, np.float64), ep=np.asarray(EP), ep_ret=np.asarray(ep_ret),
                    ep_clip=np.asarray(ep_clip), ep_cost=np.asarray(ep_cost))

    @staticmethod
    def reward_to_go(r, ep):
        """G_t = sum_{t'>=t} r_{t'} within each episode (gamma = 1) [07 p.31]."""
        G = np.zeros_like(r); g = 0.0
        for t in reversed(range(len(r))):
            if t == len(r) - 1 or ep[t + 1] != ep[t]:
                g = 0.0
            g = r[t] + g
            G[t] = g
        return G

    # ---------------- update ----------------
    def update(self, b):
        s = torch.as_tensor(b["s"]); m = torch.as_tensor(b["m"]); a = torch.as_tensor(b["a"])
        Gt = self.reward_to_go(b["r"], b["ep"])
        Gt_t = torch.as_tensor(Gt, dtype=torch.float32)
        n_ep = int(b["ep"].max()) + 1
        if self.baseline == "value":                      # b(s_t) = V_psi(s_t)  [07 p.33-37]
            with torch.no_grad():
                base = self.v(s).squeeze(-1)
            adv = Gt_t - base
        elif self.baseline == "group":                    # RLOO: leave-one-out group mean (group idea from GRPO [09 p.49], but no std normalisation)
            R0 = b["ep_ret"].reshape(-1, self.G)            # [n_clips, G]  (episodes are grouped by clip)
            loo = (R0.sum(1, keepdims=True) - R0) / (self.G - 1)
            adv_ep = (R0 - loo).reshape(-1)
            adv = torch.as_tensor(adv_ep[b["ep"]], dtype=torch.float32)
        else:                                             # vanilla REINFORCE (ablation)
            adv = Gt_t
        d = self.pi.dist(s, m)
        logp = d.log_prob(a)
        ent = d.entropy()
        # loss whose gradient is -(1/N) sum_i sum_t grad log pi(a_t|s_t) A_t  - c_H * grad mean H
        loss_pg = -(logp * adv).sum() / n_ep
        loss = loss_pg - self.ent_coef * ent.mean()
        self.opt.zero_grad(); loss.backward()
        gnorm = float(nn.utils.clip_grad_norm_(self.pi.parameters(), 1e9))   # logged only (no clipping)
        self.opt.step()
        # critic: MSE(V(s_t), G_t)  (fitted in every mode for diagnostics; used only when baseline='value')
        lv = 0.0
        for _ in range(self.v_iters):
            lv_t = ((self.v(s).squeeze(-1) - Gt_t) ** 2).mean()
            self.opt_v.zero_grad(); lv_t.backward(); self.opt_v.step(); lv = float(lv_t)
        self.updates += 1
        with torch.no_grad():
            hn = float(normalized_entropy(d, m).mean())
        return dict(loss_pg=float(loss_pg), loss_v=lv, entropy=float(ent.mean()), norm_entropy=hn,
                    adv_std=float(adv.std()), gnorm=gnorm, ret=float(b["ep_ret"].mean()),
                    cost=float(b["ep_cost"].mean()), ep_len=len(b["a"]) / n_ep)

    # ---------------- checkpoint ----------------
    def state(self, with_opt=True):
        st = dict(pi=self.pi.state_dict(), v=self.v.state_dict(), steps=self.steps, updates=self.updates)
        if with_opt:
            st.update(opt=self.opt.state_dict(), opt_v=self.opt_v.state_dict(), rng=self.rng.get_state(),
                      tg=self.tg.get_state())
        return st

    def load(self, st):
        self.pi.load_state_dict(st["pi"]); self.v.load_state_dict(st["v"])
        self.steps, self.updates = st["steps"], st["updates"]
        if "opt" in st:
            self.opt.load_state_dict(st["opt"]); self.opt_v.load_state_dict(st["opt_v"])
            self.rng.set_state(st["rng"]); self.tg.set_state(st["tg"])
