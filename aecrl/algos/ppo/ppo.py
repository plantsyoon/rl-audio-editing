# -*- coding: utf-8 -*-
"""Masked PPO-clip with GAE for CascadeEnv (Track B main algorithm). Pure PyTorch, no RL library.

Update rule (lecture 09_PPO_v2):
  rho_t(theta) = pi_theta(a_t|s_t) / pi_old(a_t|s_t)                                   [09 p.24]
  L^CLIP = E_t[ min(rho_t A_t, clip(rho_t, 1-eps, 1+eps) A_t) ]                          [09 p.24]
  L = L^CLIP - c1 (V_psi(s_t) - V^targ_t)^2 + c2 H[pi_theta(.|s_t)]   (maximised)          [09 p.30]
  A_t = sum_l (gamma*lam)^l delta_{t+l},  delta_t = r_t + gamma (1-d_t) V(s_{t+1}) - V(s_t)  [09 p.38]
  V^targ_t = A_t + V_old(s_t)   (lambda-return)
with gamma = 1 (finite horizon <= 4, terminal reward; MDP v2 §5) and lam = 0.95 fixed.
Masking: pi(a|s) = 1[a in A(s)] e^{z_a} / sum_b 1[b in A(s)] e^{z_b} (logit -1e9 on invalid actions).
The SAME stored mask is used when the old log-prob is computed (collection time, then frozen) and when the
new log-prob / ratio / entropy are recomputed in every epoch, so invalid actions never enter rho or H.
Structure follows lecture code ex022_cartpole_ppo.py (collect T steps -> GAE once under pi_old -> K epochs),
extended with minibatches, separate actor/critic MLPs, advantage normalisation and grad clipping.
"""
import copy
import hashlib
import io
import time

import numpy as np
import torch
import torch.nn as nn

from rl.buffers import RolloutBuffer
from rl.nets import ActorCritic, masked_dist, normalized_entropy


class PPOConfig:
    def __init__(self, **kw):
        self.rollout = 2048          # T (steps per update)
        self.epochs = 4              # K_epoch
        self.mb = 256                # minibatch size
        self.lr = 3e-4
        self.wd = 1e-4               # Adam weight decay (common setting)
        self.eps = 0.2               # clip epsilon            (grid {0.1, 0.2, 0.3})
        self.c1 = 0.5                # value loss coefficient
        self.c2 = 0.01               # entropy bonus           (grid {0, 0.01, 0.05})
        self.gamma = 1.0             # fixed (not tuned)
        self.lam = 0.95              # fixed (critic bias-variance only) [09 p.38]
        self.max_grad = 0.5
        self.hidden = (64, 64)
        self.total_steps = 51200     # 25 updates x 2048 (~50k env-step budget, same for all algorithms)
        self.adv_norm = True
        for k, v in kw.items():
            assert hasattr(self, k), k
            setattr(self, k, v)

    def dict(self):
        return dict(self.__dict__)


def param_sha(model):
    h = hashlib.sha1()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class PPOPolicy:
    """Evaluation wrapper for rl.evaluate.evaluate: greedy (argmax of masked pi) or stochastic."""

    def __init__(self, ac, greedy=True, seed=0, name="ppo"):
        self.ac, self.greedy, self.name = ac, greedy, name
        self.g = torch.Generator().manual_seed(seed)
        self._cache = None

    @torch.no_grad()
    def probs(self, obs, mask, info=None):
        d, _ = self.ac(torch.as_tensor(obs)[None], torch.as_tensor(mask)[None])
        p = d.probs[0].numpy().astype(np.float64)
        p[~mask] = 0.0
        self._cache = (obs.tobytes(), mask.tobytes(), p)
        return p

    def act(self, obs, mask, info=None):
        if self._cache is not None and self._cache[0] == obs.tobytes() and self._cache[1] == mask.tobytes():
            p = self._cache[2]
        else:
            p = self.probs(obs, mask, info)
        if self.greedy:
            q = np.where(mask, p, -1.0)
            return int(np.argmax(q))
        u = float(torch.rand(1, generator=self.g))
        return int(min(np.searchsorted(np.cumsum(p / p.sum()), u), len(p) - 1))


class PPO:
    def __init__(self, obs_dim, n_actions, cfg, seed=0):
        self.cfg = cfg
        torch.manual_seed(seed)
        self.ac = ActorCritic(obs_dim, n_actions, cfg.hidden)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
        self.buf = RolloutBuffer(cfg.rollout, obs_dim, n_actions)
        self.n_actions = n_actions
        self.updates = 0
        self.steps = 0

    # ----- collection -----
    @torch.no_grad()
    def collect(self, env, state):
        """Fill the buffer with T on-policy steps. state = (obs, mask) carried across updates
        (an episode may straddle the boundary; it is bootstrapped with V(s_T))."""
        self.buf.reset()
        obs, mask = state
        ep = dict(ret=[], prestop=[], identity=[], len=[], cost=[])
        cur_ret = getattr(self, "_cur_ret", 0.0); cur_len = getattr(self, "_cur_len", 0)
        cur_first = getattr(self, "_cur_first", None)
        while not self.buf.full():
            st = torch.as_tensor(obs)[None]; mt = torch.as_tensor(mask)[None]
            d, v = self.ac(st, mt)
            a = d.sample()
            logp = float(d.log_prob(a))                       # old log-prob, frozen at collection time
            a = int(a)
            assert mask[a]
            obs2, r, done, info = env.step(a)
            self.buf.add(obs, mask, a, logp, float(v), r, float(done))
            cur_ret += r; cur_len += 1
            if cur_first is None:
                cur_first = a
            if done:
                ep["ret"].append(cur_ret); ep["len"].append(cur_len)
                ep["prestop"].append(cur_first == env.K); ep["identity"].append(info["submitted"] == 0)
                ep["cost"].append(info["cum_cost"])
                cur_ret, cur_len, cur_first = 0.0, 0, None
                obs2, info = env.reset()
            obs = obs2; mask = env.action_mask()
            self.steps += 1
        self._cur_ret, self._cur_len, self._cur_first = cur_ret, cur_len, cur_first
        last_done = cur_len == 0
        last_v = 0.0 if last_done else float(self.ac(torch.as_tensor(obs)[None], torch.as_tensor(mask)[None])[1])
        self.buf.compute(last_v=last_v, gamma=self.cfg.gamma, lam=self.cfg.lam)   # GAE once under pi_old
        return (obs, mask), ep

    # ----- update -----
    def update(self):
        c = self.cfg
        B = self.buf.tensors()
        n = len(B["a"])
        adv = B["adv"]
        if c.adv_norm:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = dict(pi_loss=[], v_loss=[], entropy=[], norm_entropy=[], approx_kl=[], clip_frac=[], grad_norm=[])
        for _ in range(c.epochs):
            perm = torch.randperm(n)
            for s0 in range(0, n, c.mb):
                k = perm[s0:s0 + c.mb]
                d, v = self.ac(B["s"][k], B["m"][k])                 # same stored mask as at collection
                logp = d.log_prob(B["a"][k])
                ratio = torch.exp(logp - B["logp"][k])                # rho = pi_theta / pi_old  [09 p.24]
                surr1 = ratio * adv[k]
                surr2 = torch.clamp(ratio, 1 - c.eps, 1 + c.eps) * adv[k]
                pi_loss = -torch.min(surr1, surr2).mean()             # -L^CLIP
                v_loss = ((v - B["ret"][k]) ** 2).mean()              # (V - V^targ)^2
                H = d.entropy().mean()                                # masked-softmax entropy
                loss = pi_loss + c.c1 * v_loss - c.c2 * H             # -(L^CLIP - c1 L^VF + c2 H)  [09 p.30]
                self.opt.zero_grad()
                loss.backward()
                gn = nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad)
                self.opt.step()
                with torch.no_grad():
                    lr_ = logp - B["logp"][k]
                    stats["approx_kl"].append(float(((torch.exp(lr_) - 1) - lr_).mean()))   # k3 estimator
                    stats["clip_frac"].append(float(((ratio - 1).abs() > c.eps).float().mean()))
                    stats["norm_entropy"].append(float(normalized_entropy(d, B["m"][k]).mean()))
                stats["pi_loss"].append(float(pi_loss)); stats["v_loss"].append(float(v_loss))
                stats["entropy"].append(float(H)); stats["grad_norm"].append(float(gn))
        self.updates += 1
        with torch.no_grad():
            yv = B["ret"]; ev = 1 - float(torch.var(yv - B["v"]) / (torch.var(yv) + 1e-12))
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out["explained_var"] = ev
        return out

    # ----- checkpoint -----
    def state(self, with_opt=True):
        st = dict(model=copy.deepcopy(self.ac.state_dict()), updates=self.updates, steps=self.steps,
                  cfg=self.cfg.dict(), sha=param_sha(self.ac))
        if with_opt:
            st["opt"] = copy.deepcopy(self.opt.state_dict())
        return st

    def save(self, path, with_opt=True, extra=None):
        st = self.state(with_opt)
        if extra:
            st.update(extra)
        torch.save(st, path)
        return st["sha"]

    @staticmethod
    def load_model(path, obs_dim, n_actions):
        st = torch.load(path, map_location="cpu", weights_only=False)
        ac = ActorCritic(obs_dim, n_actions, tuple(st["cfg"]["hidden"]))
        ac.load_state_dict(st["model"])
        assert param_sha(ac) == st["sha"], "checkpoint sha mismatch"
        return ac, st
