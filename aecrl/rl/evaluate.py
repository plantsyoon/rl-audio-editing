# -*- coding: utf-8 -*-
"""Common evaluation pipeline.

evaluate(policy, env)  -> runs every clip of env's split exactly once (sequential, deterministic order)
                          and returns metrics + per-clip records.
evaluate_split(make_policy, tab, split, fold, ...) -> builds featurizer/env for that fold and evaluates.
evaluate_oof(make_policy, tab, ...) -> outer 5-fold OOF on RL-dev (the main comparison).

Metrics (official sample macro on the submitted outputs, majority vote, x100):
  IF, CR, EMR, J, J_mu = J - 100*mu*mean cost, IF/CR micro (aux), return (env training reward incl. cost),
  cost_min (tool-count model), wall_min (sensitivity), n_arms (executed), tool_calls, ep_len,
  identity_rate, prestop_rate, arm distribution, normalised entropy (if the policy exposes probs), eval_sec.
split='test' is refused unless ~/aecrl/FREEZE.json exists; the first test run writes test_once.json.
"""
import collections
import hashlib
import json
import os
import time

import numpy as np

from .data import ROOT, macro_metrics, per_clip_J, reward_matrix
from .env import CascadeEnv
from .featurize import Featurizer

FREEZE = os.path.join(ROOT, "FREEZE.json")
TEST_LOCK = os.path.join(ROOT, "test_once.json")


def evaluate(policy, env, kind="maj"):
    t0 = time.time()
    tab = env.tab
    rec = collections.defaultdict(list)
    ent = []
    for i in env.rows:
        obs, info = env.reset(clip=int(i))
        ret, steps, pre = 0.0, 0, None
        if hasattr(policy, "reset_episode"):
            policy.reset_episode()
        while True:
            mask = env.action_mask()
            if hasattr(policy, "probs"):
                p = np.asarray(policy.probs(obs, mask, info), dtype=np.float64)
                n = mask.sum()
                if n > 1:
                    q = p[mask]; q = q[q > 0]
                    ent.append(float(-(q * np.log(q)).sum() / np.log(n)))
            a = policy.act(obs, mask, info)
            if pre is None:
                pre = (a == env.K)
            obs, r, done, info = env.step(a)
            ret += r; steps += 1
            if done:
                break
        rec["row"].append(int(i)); rec["choice"].append(info["submitted"]); rec["ret"].append(ret)
        rec["cost"].append(info["cum_cost"]); rec["n_arms"].append(int(info["executed"].sum()))
        rec["tool"].append(info["n_tool_calls"]); rec["len"].append(steps); rec["prestop"].append(bool(pre))
        rec["executed"].append(info["executed"].astype(int).tolist())
        rec["wall"].append(float(sum(tab.cost["wall"][int(i), c] for k, c in enumerate(env.cols) if info["executed"][k])))
    rows = np.array(rec["row"]); ch = np.array(rec["choice"])
    m = macro_metrics(tab, rows, ch, kind=kind)
    cost = np.array(rec["cost"])
    out = dict(policy=getattr(policy, "name", type(policy).__name__), **m,
               J_mu=m["J"] - 100 * env.mu * cost.mean(), mu=env.mu, B=env.B, arms=env.arm_names,
               ret=float(np.mean(rec["ret"])), cost_min=float(cost.mean()), wall_min=float(np.mean(rec["wall"])),
               n_arms=float(np.mean(rec["n_arms"])), tool_calls=float(np.mean(rec["tool"])),
               ep_len=float(np.mean(rec["len"])), identity_rate=float((ch == 0).mean()),
               prestop_rate=float(np.mean(rec["prestop"])),
               arm_dist={tab.arms[c]: int((ch == c).sum()) for c in [0] + env.cols},
               norm_entropy=float(np.mean(ent)) if ent else None, eval_sec=time.time() - t0)
    return out, dict(rec)


def build_fold(tab, fold, arms, svd_dim=32, use_cls=True, reward="soft", w=0.5, beta=0.0, fit_split="outer_train"):
    """Featurizer + training reward fitted on the fold's training part only."""
    fit_ids = tab.split_ids(fit_split, fold) if fold is not None else tab.split_ids("dev")
    fit_idx = tab.idx(fit_ids)
    cols = tab.arm_cols(arms)
    feat = Featurizer(svd_dim=svd_dim, use_cls=use_cls).fit(tab, fit_idx, cols)
    R, r_max = reward_matrix(tab, fit_idx, kind=reward, w=w, beta=beta)
    return feat, R, r_max


def _check_test(split):
    if split != "test":
        return
    if not os.path.exists(FREEZE):
        raise PermissionError("split='test' is sealed: write FREEZE.json first (RL_WORKFLOW §7.7)")


def evaluate_split(make_policy, tab, split, fold=None, arms=("E15", "E12", "E13"), B=3, mu=0.0,
                   cost="tool", reward="soft", w=0.5, beta=0.0, svd_dim=32, use_cls=True):
    """make_policy(ctx) -> policy, ctx has tab, feat, R, fold, arms, B, mu, cost, cols, K."""
    _check_test(split)
    # what the policy/featurizer may be fitted on, per evaluated split
    fit_of = {"outer_test": "outer_train", "inner_val": "inner_train", "test": None,
              "outer_train": "outer_train", "inner_train": "inner_train"}
    assert split in fit_of, "split must be one of %s" % list(fit_of)
    if split == "test":
        feat, R, r_max = build_fold(tab, None, arms, svd_dim, use_cls, reward, w, beta)   # fit on all RL-dev
        ids = tab.split_ids("test")
    else:
        assert fold is not None
        feat, R, r_max = build_fold(tab, fold, arms, svd_dim, use_cls, reward, w, beta, fit_split=fit_of[split])
        ids = tab.split_ids(split, fold)
    env = CascadeEnv(tab, feat, ids, arms, B, mu, R, cost=cost)
    if split == "outer_test":
        fit_ids, sel = tab.split_ids("outer_train", fold), (tab.split_ids("inner_train", fold), tab.split_ids("inner_val", fold))
    elif split == "test":
        fit_ids, sel = tab.split_ids("dev"), (tab.splits["dev_inner"]["inner_train"], tab.splits["dev_inner"]["inner_val"])
    else:
        fit_ids, sel = tab.split_ids(fit_of[split], fold), (None, None)
    ctx = dict(tab=tab, feat=feat, R=R, r_max=r_max, fold=fold, arms=list(arms), B=B, mu=mu, cost=cost,
               cols=tab.arm_cols(arms), K=len(arms), split=split,
               fit_idx=tab.idx(fit_ids),                       # rows the policy may be trained on
               sel_train_idx=None if sel[0] is None else tab.idx(sel[0]),   # inner split for HP selection
               sel_val_idx=None if sel[1] is None else tab.idx(sel[1]))
    pol = make_policy(ctx)
    res, rec = evaluate(pol, env)
    if split == "test":
        log = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), policy=res["policy"],
                   freeze_sha1=hashlib.sha1(open(FREEZE, "rb").read()).hexdigest(), result=res)
        hist = json.load(open(TEST_LOCK)) if os.path.exists(TEST_LOCK) else []
        hist.append(log); json.dump(hist, open(TEST_LOCK, "w"), indent=1, default=str)
    return res, rec


def evaluate_oof(make_policy, tab, arms=("E15", "E12", "E13"), B=3, mu=0.0, cost="tool", reward="soft",
                 w=0.5, beta=0.0, svd_dim=32, use_cls=True, folds=range(5)):
    """Outer 5-fold OOF on RL-dev: fold k's policy is built from outer_train(k) (and its inner split) and
    evaluated on outer_test(k). Metrics are recomputed on the concatenated 1,347 clips."""
    allrec = collections.defaultdict(list); per_fold = []
    for k in folds:
        res, rec = evaluate_split(make_policy, tab, "outer_test", k, arms, B, mu, cost, reward, w, beta, svd_dim, use_cls)
        per_fold.append(res)
        for key, v in rec.items():
            allrec[key] += v
    rows = np.array(allrec["row"]); ch = np.array(allrec["choice"]); cst = np.array(allrec["cost"])
    m = macro_metrics(tab, rows, ch)
    out = dict(policy=per_fold[0]["policy"], **m, J_mu=m["J"] - 100 * mu * cst.mean(), mu=mu, B=B,
               arms=list(arms), ret=float(np.mean(allrec["ret"])), cost_min=float(cst.mean()),
               wall_min=float(np.mean(allrec["wall"])), n_arms=float(np.mean(allrec["n_arms"])),
               tool_calls=float(np.mean(allrec["tool"])), ep_len=float(np.mean(allrec["len"])),
               identity_rate=float((ch == 0).mean()), prestop_rate=float(np.mean(allrec["prestop"])),
               arm_dist={tab.arms[c]: int((ch == c).sum()) for c in [0] + tab.arm_cols(arms)},
               per_fold_J=[r["J"] for r in per_fold],
               norm_entropy=(float(np.mean([r["norm_entropy"] for r in per_fold if r["norm_entropy"] is not None]))
                             if any(r["norm_entropy"] is not None for r in per_fold) else None))
    out["per_clip_J"] = per_clip_J(tab, rows, ch)
    out["rows"] = rows
    out["per_clip_cost"] = cst
    return out, dict(allrec)
