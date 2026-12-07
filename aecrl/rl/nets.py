# -*- coding: utf-8 -*-
"""Small PyTorch building blocks shared by all agents: MLP, masked categorical, masked max."""
import math

import torch
import torch.nn as nn

NEG = -1e9   # invalid-action logit


class MLP(nn.Module):
    def __init__(self, inp, out, hidden=(64, 64), act=nn.ReLU):
        super().__init__()
        layers, d = [], inp
        for h in hidden:
            layers += [nn.Linear(d, h), act()]; d = h
        layers.append(nn.Linear(d, out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def masked_logits(z, mask):
    return torch.where(mask, z, torch.full_like(z, NEG))


def masked_dist(z, mask):
    """pi(a|s) = 1[a in A(s)] e^{z_a} / sum_b 1[b in A(s)] e^{z_b}."""
    return torch.distributions.Categorical(logits=masked_logits(z, mask))


def normalized_entropy(dist, mask):
    """H(pi(.|s)) / ln|A(s)|  (0 when only one action is valid) [10 p.24]."""
    n = mask.sum(-1).float()
    H = dist.entropy()
    return torch.where(n > 1, H / torch.log(n.clamp(min=2)), torch.zeros_like(H))


def masked_max(q, mask):
    return masked_logits(q, mask).max(-1)


def masked_logsumexp(q, mask):
    return torch.logsumexp(masked_logits(q, mask), -1)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=(64, 64)):
        super().__init__()
        self.pi = MLP(obs_dim, n_actions, hidden)
        self.v = MLP(obs_dim, 1, hidden)

    def forward(self, s, mask):
        return masked_dist(self.pi(s), mask), self.v(s).squeeze(-1)

    @torch.no_grad()
    def act(self, s, mask, greedy=False):
        st = torch.as_tensor(s, dtype=torch.float32)[None]; mt = torch.as_tensor(mask, dtype=torch.bool)[None]
        d, v = self.forward(st, mt)
        a = d.probs.argmax(-1) if greedy else d.sample()
        return int(a), float(d.log_prob(a)), float(v)
