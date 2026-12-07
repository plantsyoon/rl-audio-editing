# -*- coding: utf-8 -*-
"""Masked Double DQN for CascadeEnv (MDP v2, Track B). Pure PyTorch, CPU only, no RL library.

Update rule (lecture 06_r1):
  * DQN loss  L(theta) = 1/K sum_i (y_i - Q_theta(s_i, a_i))^2, y_i = r_i if s' terminal          [06 p.14-15]
    (here the squared error is replaced by the Huber loss, as specified in the formulation)
  * target network theta' frozen and copied from theta every `target_sync` gradient steps         [06 p.16-17]
  * replay buffer D, epsilon-greedy behaviour, minibatch K                                         [06 p.18, p.30-32]
  * Double DQN target  y = r + gamma * (1-d) * Q_theta'(s', argmax_{a'} Q_theta(s', a'))            [06 p.37-38]
    - action SELECTION with the online net theta, EVALUATION with the target net theta'           [06 p.38-39]
    - masked: argmax only over valid next actions A(s') (CALL_k iff m_k=0 & b>0, SUBMIT_0, SUBMIT_j iff m_j=1)
  * gamma = 1 (finite horizon H <= B+1, terminal reward; cost is explicit via mu)                  [MDP v2]
  * vanilla DQN target (ablation, double=False): y = r + gamma*(1-d) * max_{a' in A(s')} Q_theta'(s', a')  [06 p.36-37]
"""
import copy
import os

import numpy as np
import torch
import torch.nn.functional as F

from rl.nets import MLP, NEG


class DDQN:
    name = "ddqn"

    def __init__(self, obs_dim, n_actions, hidden=(64, 64), lr=5e-4, wd=1e-4, target_sync=500, gamma=1.0,
                 double=True, grad_clip=10.0, seed=0):
        torch.manual_seed(seed)
        self.q = MLP(obs_dim, n_actions, hidden)
        self.q_targ = copy.deepcopy(self.q)                 # theta' <- theta  [06 p.18 step 2]
        for p in self.q_targ.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr, weight_decay=wd)
        self.n_actions, self.gamma, self.double = n_actions, gamma, double
        self.target_sync, self.grad_clip = int(target_sync), grad_clip
        self.n_updates = 0
        self.cfg = dict(obs_dim=obs_dim, n_actions=n_actions, hidden=list(hidden), lr=lr, wd=wd,
                        target_sync=target_sync, gamma=gamma, double=double, grad_clip=grad_clip, seed=seed)

    # ---------------- acting ----------------
    @torch.no_grad()
    def qvalues(self, obs):
        return self.q(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()

    def act(self, obs, mask, info=None):
        """Greedy masked argmax a = argmax_{a in A(s)} Q_theta(s, a) (evaluation policy)."""
        q = self.qvalues(obs)
        q = np.where(mask, q, -np.inf)
        return int(np.argmax(q))

    def act_eps(self, obs, mask, eps, rng):
        """epsilon-greedy restricted to valid actions [06 p.18 step 5.1]."""
        if rng.rand() < eps:
            return int(rng.choice(np.flatnonzero(mask)))
        return self.act(obs, mask)

    # ---------------- learning ----------------
    def target(self, b):
        """y = r + gamma (1-d) Q_theta'(s', a*),  a* = argmax_{a' in A(s')} Q_theta(s', a')   [06 p.37-38]."""
        with torch.no_grad():
            m2 = b["m2"].clone()
            m2[b["d"] > 0.5] = True                          # terminal s' has empty mask; value is zeroed by (1-d)
            q_t = self.q_targ(b["s2"])                       # evaluation network theta'
            if self.double:
                q_on = self.q(b["s2"])                       # selection network theta
                a_star = torch.where(m2, q_on, torch.full_like(q_on, NEG)).argmax(-1)
                q_next = q_t.gather(1, a_star[:, None]).squeeze(1)
            else:                                            # vanilla DQN (ablation)
                q_next = torch.where(m2, q_t, torch.full_like(q_t, NEG)).max(-1).values
            return b["r"] + self.gamma * (1.0 - b["d"]) * q_next

    def update(self, b):
        y = self.target(b)
        q_sa = self.q(b["s"]).gather(1, b["a"][:, None]).squeeze(1)
        loss = F.smooth_l1_loss(q_sa, y)                     # Huber instead of MSE [06 p.15]
        self.opt.zero_grad()
        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.opt.step()
        self.n_updates += 1
        if self.n_updates % self.target_sync == 0:           # theta' <- theta every C steps [06 p.17]
            self.q_targ.load_state_dict(self.q.state_dict())
        return float(loss), float(q_sa.mean())

    # ---------------- checkpoint ----------------
    def state(self, extra=None):
        return dict(cfg=self.cfg, q=self.q.state_dict(), q_targ=self.q_targ.state_dict(),
                    opt=self.opt.state_dict(), n_updates=self.n_updates, extra=extra or {})

    def save(self, path, extra=None):
        tmp = path + ".tmp"
        torch.save(self.state(extra), tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        c = st["cfg"]
        ag = cls(c["obs_dim"], c["n_actions"], tuple(c["hidden"]), c["lr"], c["wd"], c["target_sync"],
                 c["gamma"], c["double"], c["grad_clip"], c["seed"])
        ag.q.load_state_dict(st["q"]); ag.q_targ.load_state_dict(st["q_targ"])
        ag.opt.load_state_dict(st["opt"]); ag.n_updates = st["n_updates"]
        ag.extra = st.get("extra", {})
        return ag
