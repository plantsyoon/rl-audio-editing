# -*- coding: utf-8 -*-
"""A3: REINFORCE-Lagrangian (CMDP; beyond lecture scope; Altman 1999, Tessler et al. 2019 RCPO,
Ray et al. 2019 Lagrangian PPO). Reuses the unchanged REINFORCE agent (group LOO baseline [09 p.49],
reward-to-go [07 p.31]) from ~/aecrl/algos/reinforce.

  max_pi E[IF]  s.t.  E[CR] >= tau,  E[cost] <= budget
  Lagrangian  L(pi, l) = E[IF] + l_cr (E[CR] - tau) - l_c (E[cost] - budget)
  primal: REINFORCE on the per-episode scalarised return  r = (IF_i + l_cr CR_i - l_c cost_i) / (1 + l_cr)
  dual  : l <- max(0, l + lr_dual * violation), violation estimated from the batch rollouts (EMA 0.9)
IF_i, CR_i are the per-clip decomposed soft terms (mean over fit rows = macro IF/CR, rl.data.reward_matrix w=1/w=0).
Checkpoint (inner_val only): max val IF among checkpoints satisfying both constraints on inner_val
(official majority), else min total violation. OOF evaluation with the common official metrics.
"""
import argparse, copy, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl"))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "algos", "reinforce"))
import numpy as np
import torch
torch.set_num_threads(1)
from rl.data import DEP, Table, reward_matrix
from rl.env import CascadeEnv
from rl.evaluate import build_fold, evaluate
from reinforce import GreedyPolicy, PolicyNet, Reinforce

KEEP = ("IF", "CR", "EMR", "J", "J_mu", "cost_min", "n_arms", "identity_rate", "prestop_rate", "arm_dist")


class LagReinforce(Reinforce):
    def setup(self, Rif, Rcr, tau, budget, lr_dual, ema=0.9):
        self.Rif, self.Rcr, self.tau, self.budget, self.lr_dual, self.ema = Rif, Rcr, tau, budget, lr_dual, ema
        self.l_cr, self.l_c = 0.0, 0.0
        self.cr_hat, self.c_hat = None, None

    @torch.no_grad()
    def collect(self, env):
        S, M, A, Rw, EP = [], [], [], [], []
        ep_ret, ep_clip, ep_cost, ep_if, ep_cr = [], [], [], [], []
        clips = env.rows[self.rng.randint(len(env.rows), size=self.batch_episodes // self.G)]
        e = 0
        for c in clips:
            for _ in range(self.G):
                obs, info = env.reset(clip=int(c))
                while True:
                    mask = env.action_mask()
                    d = self.pi.dist(torch.as_tensor(obs)[None], torch.as_tensor(mask)[None])
                    a = int(torch.multinomial(d.probs[0], 1, generator=self.tg))
                    S.append(obs); M.append(mask); A.append(a); EP.append(e)
                    obs, _, done, info = env.step(a)
                    Rw.append(0.0)
                    if done:
                        break
                row, sub, cost = info["row"], info["submitted"], info["cum_cost"]
                fi, fc = self.Rif[row, sub], self.Rcr[row, sub]
                ret = (fi + self.l_cr * fc - self.l_c * cost) / (1.0 + self.l_cr)
                Rw[-1] = ret                                 # terminal scalarised reward (cost folded in)
                ep_ret.append(ret); ep_clip.append(int(c)); ep_cost.append(cost); ep_if.append(fi); ep_cr.append(fc); e += 1
        self.steps += len(A)
        return dict(s=np.asarray(S, np.float32), m=np.asarray(M, bool), a=np.asarray(A, np.int64),
                    r=np.asarray(Rw, np.float64), ep=np.asarray(EP), ep_ret=np.asarray(ep_ret),
                    ep_clip=np.asarray(ep_clip), ep_cost=np.asarray(ep_cost), ep_if=np.asarray(ep_if), ep_cr=np.asarray(ep_cr))

    def dual_step(self, b):
        cr, c = float(b["ep_cr"].mean()), float(b["ep_cost"].mean())
        self.cr_hat = cr if self.cr_hat is None else self.ema * self.cr_hat + (1 - self.ema) * cr
        self.c_hat = c if self.c_hat is None else self.ema * self.c_hat + (1 - self.ema) * c
        self.l_cr = max(0.0, self.l_cr + self.lr_dual * (self.tau - self.cr_hat) * 10)   # x10: CR violation in 0.1 units
        self.l_c = max(0.0, self.l_c + self.lr_dual * (self.c_hat - self.budget) * 10)
        return dict(cr_batch=cr, cost_batch=c, if_batch=float(b["ep_if"].mean()), cr_hat=self.cr_hat, c_hat=self.c_hat,
                    l_cr=self.l_cr, l_c=self.l_c)


def ev(net, env, rows=False):
    res, rec = evaluate(GreedyPolicy(net), env)
    out = {k: res[k] for k in KEEP}
    if rows:
        out.update(rows=[int(x) for x in rec["row"]], choice=[int(x) for x in rec["choice"]],
                   cost=[float(x) for x in rec["cost"]], prestop=[int(x) for x in rec["prestop"]])
    return out


def score(r, tau, budget):
    viol = max(0.0, 100 * tau - r["CR"]) + max(0.0, 100 * (r["cost_min"] - budget))
    return (r["IF"], 0.0) if viol <= 1e-9 else (-1e3 - viol, viol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.8363); ap.add_argument("--budget", type=float, default=0.25)
    ap.add_argument("--lr_dual", type=float, default=0.1); ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50000); ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=15); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "done.flag")):
        return
    t0 = time.time(); tab = Table()
    feat, Rif, _ = build_fold(tab, a.fold, DEP, reward="soft", w=1.0)
    fit = tab.idx(tab.split_ids("outer_train", a.fold))
    Rcr, _ = reward_matrix(tab, fit, kind="soft", w=0.0)
    _, R05, _ = build_fold(tab, a.fold, DEP)
    tr, va, te = (tab.split_ids(s, a.fold) for s in ("inner_train", "inner_val", "outer_test"))
    seed = a.seed + 100 * a.fold
    env_tr = CascadeEnv(tab, feat, tr, DEP, a.B, 0.0, Rif, seed=seed)
    env_va = CascadeEnv(tab, feat, va, DEP, a.B, 0.0, R05)
    env_te = CascadeEnv(tab, feat, te, DEP, a.B, 0.0, R05)
    ag = LagReinforce(env_tr.obs_dim, env_tr.n_actions, lr=a.lr, G=a.G, baseline="group", ent_coef=a.ent,
                      batch_episodes=64, hidden=(64, 64), seed=seed)
    ag.setup(Rif, Rcr, a.tau, a.budget, a.lr_dual)
    dual, curves = [], []
    r = ev(ag.pi, env_va); sc = score(r, a.tau, a.budget)
    curves.append(dict(step=0, l_cr=0.0, l_c=0.0, **{k: r[k] for k in KEEP if k != "arm_dist"}))
    best = dict(score=sc[0], step=0, state=copy.deepcopy(ag.pi.state_dict())); bad = 0; nxt = a.eval_every
    while ag.steps < a.steps:
        b = ag.collect(env_tr); ag.update(b); d = ag.dual_step(b); d["step"] = ag.steps; dual.append(d)
        if ag.steps >= nxt:
            nxt += a.eval_every
            r = ev(ag.pi, env_va); sc = score(r, a.tau, a.budget)
            curves.append(dict(step=ag.steps, l_cr=ag.l_cr, l_c=ag.l_c, **{k: r[k] for k in KEEP if k != "arm_dist"}))
            if sc[0] > best["score"] + 1e-9:
                best = dict(score=sc[0], step=ag.steps, state=copy.deepcopy(ag.pi.state_dict())); bad = 0
            else:
                bad += 1
            if bad >= a.patience:
                break
    net = PolicyNet(env_tr.obs_dim, env_tr.n_actions, (64, 64)); net.load_state_dict(best["state"])
    torch.save(dict(pi=best["state"], step=best["step"], score=best["score"]), os.path.join(a.out, "best.pt"))
    fin = PolicyNet(env_tr.obs_dim, env_tr.n_actions, (64, 64)); fin.load_state_dict(ag.pi.state_dict())
    out = dict(cfg=vars(a), steps=ag.steps, best_step=best["step"], val_feasible=best["score"] > -1e3,
               val_best=ev(net, env_va), test_best=ev(net, env_te, rows=True), test_final=ev(fin, env_te, rows=True),
               lam_final=dict(l_cr=ag.l_cr, l_c=ag.l_c), sec=time.time() - t0)
    json.dump(out, open(os.path.join(a.out, "result.json"), "w"), default=float)
    json.dump(dict(curves=curves, dual=dual[::2]), open(os.path.join(a.out, "curves.json"), "w"), default=float)
    open(os.path.join(a.out, "done.flag"), "w").write("%.1f\n" % out["sec"])
    print("tau %.4f b %.2f lrd %.2f f%d s%d feas %s test IF %.2f CR %.2f cost %.3f lam %.2f/%.2f %.0fs" % (
        a.tau, a.budget, a.lr_dual, a.fold, a.seed, out["val_feasible"], out["test_best"]["IF"], out["test_best"]["CR"],
        out["test_best"]["cost_min"], ag.l_cr, ag.l_c, out["sec"]))


if __name__ == "__main__":
    main()
