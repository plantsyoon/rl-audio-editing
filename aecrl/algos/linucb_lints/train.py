# -*- coding: utf-8 -*-
"""One LinUCB/LinTS training run on one outer fold (Track A, B=K, mu=0).

Protocol (RL_WORKFLOW v2): learn online on a stream of inner_train clips (sampled with replacement; the same clip
recurs ~T/861 times, so the i.i.d.-context assumption of the regret bounds is violated - stated in RESULT.md),
evaluate the greedy policy on inner_val at fixed steps, early-stop on inner_val official J, then evaluate the
early-stopped policy once on outer_test through the shared pipeline (rl.evaluate.evaluate + CascadeEnv).
Training reward = soft decomposed reward R (3-vote mean); evaluation = official majority macro J.

python train.py --fold 0 --mode ucb --feedback bandit --alpha 1 --lam 1 --seed 0 [--T 50000] [--save_ckpt]
"""
import argparse, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
torch.set_num_threads(1)
ROOT = os.path.expanduser("~/aecrl"); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from rl.data import DEP, DEP2, Table, macro_metrics, per_clip_J  # noqa
from rl.evaluate import build_fold, evaluate  # noqa
from rl.env import CascadeEnv  # noqa
from linbandit import LinBandit, TrackAPolicy  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--mode", choices=["ucb", "ts"], required=True)
ap.add_argument("--feedback", choices=["bandit", "full"], required=True)
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--v", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--T", type=int, default=50000)
ap.add_argument("--arms", default="DEP", choices=["DEP", "DEP2"])
ap.add_argument("--shuffle", type=int, default=0, help="1 = reward-shuffle control (permute R rows over inner_train)")
ap.add_argument("--save_ckpt", type=int, default=0)
ap.add_argument("--tag", default="")
ap.add_argument("--skip_done", type=int, default=0)
a = ap.parse_args()
ARMS = DEP if a.arms == "DEP" else DEP2
hp = ("a%g" % a.alpha) if a.mode == "ucb" else ("v%g" % a.v)
name = a.tag or "%s_%s_%s_%s_l%g_f%d_s%d%s" % (a.arms, a.mode, a.feedback, hp, a.lam, a.fold, a.seed, "_shuf" if a.shuffle else "")
if a.skip_done and os.path.exists(os.path.join(HERE, "runs", name + ".done")):
    sys.exit(0)
t0 = time.time()

tab = Table()
feat, R, r_max = build_fold(tab, a.fold, ARMS)              # featurizer + soft reward fitted on outer_train only
cols = tab.arm_cols(ARMS); K = len(cols); armcols = np.array([0] + cols)   # arm 0 = identity
itr = tab.idx(tab.split_ids("inner_train", a.fold)); iva = tab.idx(tab.split_ids("inner_val", a.fold))
ote = tab.idx(tab.split_ids("outer_test", a.fold))
comp = np.load(os.path.join(HERE, "cache", "comp_%s_f%d.npz" % (a.arms, a.fold)))
assert np.array_equal(comp["rows_itr"], itr) and np.array_equal(comp["rows_ote"], ote)

X = np.concatenate([feat.X, feat.PHI.reshape(tab.N, -1), np.ones((tab.N, 1), np.float32)], 1)   # [x, phi_1..phi_K, 1]
Xt = torch.as_tensor(X, dtype=torch.float64)
Rtr = R[:, armcols].astype(np.float64)                       # [N, K+1] training reward (soft)
rng = np.random.RandomState(1000 * a.fold + a.seed)
if a.shuffle:                                                # control: break the context->reward link
    perm = rng.permutation(itr); Rtr = Rtr.copy(); Rtr[itr] = Rtr[perm]
Rt = torch.as_tensor(Rtr)
dp_col = dict(zip(itr.tolist(), comp["dp_itr"].tolist()))
col2arm = {int(c): j for j, c in enumerate(armcols)}
bs_arm = col2arm[int(comp["bs_in_col"])]

model = LinBandit(K + 1, X.shape[1], a.lam, a.alpha, a.v, a.mode, seed=1000 * a.fold + a.seed)

def greedy_J(rows):
    ch = armcols[model.greedy_batch(Xt[rows]).numpy()]
    return macro_metrics(tab, rows, ch)["J"], ch

eval_pts = sorted(set([0, 100, 250, 500, 1000] + list(range(2000, a.T + 1, 2000)) + [a.T]))
curve = []; best = (-1e9, -1, None); snaps = {}
win_r, win_l, cum = [], [], dict(bs=0.0, dp=0.0, oracle=0.0)
pulls = np.zeros(K + 1)
stream = rng.randint(0, len(itr), size=a.T)
for t in range(a.T + 1):
    if t in eval_pts:
        jv, _ = greedy_J(iva); jt, _ = greedy_J(itr)
        curve.append(dict(t=t, J_val=jv, J_train=jt, r_mean=float(np.mean(win_r)) if win_r else None,
                          loss=float(np.mean(win_l)) if win_l else None, regret_bs=cum["bs"], regret_dp=cum["dp"],
                          regret_oracle=cum["oracle"], pulls=(pulls / max(pulls.sum(), 1)).tolist()))
        win_r, win_l = [], []
        if jv > best[0] + 1e-9:
            best = (jv, t, model.state_dict())
    if t == a.T // 2:
        snaps["mid"] = model.state_dict()
    if t == a.T:
        break
    i = int(itr[stream[t]]); x = Xt[i]
    k = model.select(x, explore=True)
    r = float(Rt[i, k])
    win_l.append(model.pred_sq_err(k, x, r)); win_r.append(r); pulls[k] += 1
    # online regret (J points, training reward) vs fixed comparators [main: best-single(train), DP plug-in]
    cum["bs"] += 100 * (float(Rt[i, bs_arm]) - r)
    cum["dp"] += 100 * (float(Rt[i, col2arm[dp_col[i]]]) - r)
    cum["oracle"] += 100 * (float(Rt[i].max()) - r)
    if a.feedback == "full":
        model.update_full(x, Rt[i])
    else:
        model.update(k, x, r)
snaps["final"] = model.state_dict(); snaps["best"] = best[2]

def ote_eval(sd, label):
    m = LinBandit.from_state(sd)
    ch_mat = armcols[m.greedy_batch(Xt[ote]).numpy()]
    env = CascadeEnv(tab, feat, tab.split_ids("outer_test", a.fold), ARMS, K, 0.0, R, cost="tool")
    res, rec = evaluate(TrackAPolicy(m, feat, "lin"), env)   # shared pipeline (CALL all, SUBMIT greedy)
    assert np.array_equal(np.array(rec["row"]), ote)
    assert np.array_equal(np.array(rec["choice"]), ch_mat), "pipeline/matrix greedy mismatch"
    keep = {k: res[k] for k in ("IF", "CR", "EMR", "J", "J_mu", "IF_micro", "CR_micro", "cost_min", "tool_calls",
                                "identity_rate", "arm_dist")}
    return keep, ch_mat

res_best, ch_best = ote_eval(snaps["best"], "best")
res_final, ch_final = ote_eval(snaps["final"], "final")
ckpt_check = None
if a.save_ckpt:
    os.makedirs(os.path.join(HERE, "ckpt"), exist_ok=True)
    for lab in ("mid", "final", "best"):
        sd = dict(snaps[lab]); sd.pop("Ainv")                 # compact: A^{-1} is recomputed on load
        torch.save(dict(state=sd, config=vars(a), arms=list(ARMS), t=(best[1] if lab == "best" else
                        (a.T // 2 if lab == "mid" else a.T))), os.path.join(HERE, "ckpt", "%s_%s.pt" % (name, lab)))
    # save/restore verification: reload best, recompute A^{-1}, compare decisions + theta
    ck = torch.load(os.path.join(HERE, "ckpt", "%s_best.pt" % name), weights_only=False)
    sd = ck["state"]; sd["Ainv"] = torch.linalg.inv(sd["A"])
    m2 = LinBandit.from_state(sd); m2.theta = torch.einsum("nde,ne->nd", m2.Ainv, m2.b)
    ch2 = armcols[m2.greedy_batch(Xt[ote]).numpy()]
    ckpt_check = dict(same_choices=bool(np.array_equal(ch2, ch_best)),
                      max_theta_diff=float((m2.theta - snaps["best"]["theta"]).abs().max()))
    assert ckpt_check["same_choices"], ckpt_check

out = dict(name=name, config=vars(a), arms=list(ARMS), best_t=best[1], best_val_J=best[0],
           final_val_J=curve[-1]["J_val"], curve=curve, ote_best=res_best, ote_final=res_final,
           ote_rows=ote.tolist(), ote_choice_best=ch_best.tolist(), ote_choice_final=ch_final.tolist(),
           ote_pcJ_best=per_clip_J(tab, ote, ch_best).tolist(),
           regret_at_T=dict(cum), ckpt_check=ckpt_check, sec=time.time() - t0)
os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "runs", name + ".json"), "w"), default=float)
open(os.path.join(HERE, "runs", name + ".done"), "w").write("ok\n")
print(name, "best_t", best[1], "valJ %.2f" % best[0], "oteJ %.2f" % res_best["J"], "%.0fs" % out["sec"])
