# -*- coding: utf-8 -*-
"""One offline-RL training job (CPU only). Learns from the fixed log D only.
python train.py --algo {bc,dqn_max,ddqn,cql} [--alpha A] --cov {wide,narrow} --fold k --seed s
Outputs runs/<cov>/<name>/f<k>_s<s>/: curve.jsonl, ckpt_{init,mid,best,final}.pt, result.json, done.flag
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x6lib as L  # noqa: E402
import torch  # noqa: E402


def name_of(a):
    return a.algo if a.algo != "cql" else "cql_a%g" % a.alpha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["bc", "dqn_max", "ddqn", "cql"])
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--cov", default="wide")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--sync", type=int, default=500)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    name = name_of(a)
    out = os.path.join(L.HERE, "runs", a.cov, name, "f%d_s%d" % (a.fold, a.seed)); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "done.flag")):
        print("done already", out); return
    t0 = time.time()
    tab = L.Table(); ctx = L.Ctx(tab, a.fold)
    ld = lambda p: dict(np.load(os.path.join(L.HERE, "logs_data", "f%d_%s_%s.npz" % (a.fold, a.cov, p))))
    D, Dv, Do = ld("train"), ld("val"), ld("ot")
    assert set(np.unique(D["row"])) <= set(ctx.rows["inner_train"].tolist())       # train only on inner_train logs
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    net = L.make_net(ctx.obs_dim, ctx.nA); tgt = L.make_net(ctx.obs_dim, ctx.nA); tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sc = lambda: L.net_scores(net)
    rows_tr, rows_va, rows_ot = ctx.rows["inner_train"], ctx.rows["inner_val"], ctx.rows["outer_test"]

    def evaluate(step, losses):
        ev = L.rollout(ctx, rows_va, sc(), return_q0=True); tr = L.rollout(ctx, rows_tr, sc(), return_q0=True)
        rec = dict(step=step, td=float(np.mean([l[1] for l in losses])) if losses else None,
                   cql=float(np.mean([l[2] for l in losses])) if losses else None,
                   loss=float(np.mean([l[0] for l in losses])) if losses else None,
                   val_J=ev["J"], val_Jmu=ev["J_mu"], val_ret=ev["ret"], val_q0=ev["q0_mean"], val_cost=ev["cost_min"],
                   val_prestop=ev["prestop"], val_identity=ev["identity_rate"], val_a0=ev["a0_dist"],
                   tr_J=tr["J"], tr_Jmu=tr["J_mu"], tr_ret=tr["ret"], tr_q0=tr["q0_mean"], sec=time.time() - t0)
        with open(os.path.join(out, "curve.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    if os.path.exists(os.path.join(out, "curve.jsonl")):
        os.remove(os.path.join(out, "curve.jsonl"))
    torch.save(net.state_dict(), os.path.join(out, "ckpt_init.pt"))
    init_val = evaluate(0, [])
    init_ot = L.rollout(ctx, rows_ot, sc())
    best = (init_val["val_Jmu"], 0); torch.save(net.state_dict(), os.path.join(out, "ckpt_best.pt"))
    losses = []; n = len(D["a"])
    for it in range(1, a.steps + 1):
        bt = L.to_t(D, rng.randint(0, n, a.batch))
        if a.algo == "bc":
            loss, l1, l2 = L.bc_loss(net, bt)
        else:
            loss, l1, l2 = L.q_loss(net, tgt, bt, a.algo, a.alpha)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append((float(loss), l1, l2))
        if a.algo != "bc" and it % a.sync == 0:
            tgt.load_state_dict(net.state_dict())
        if it % a.eval_every == 0:
            rec = evaluate(it, losses); losses = []
            if rec["val_Jmu"] > best[0] + 1e-9:                 # early stopping / model selection on inner_val only
                best = (rec["val_Jmu"], it); torch.save(net.state_dict(), os.path.join(out, "ckpt_best.pt"))
        if it == a.steps // 2:
            torch.save(net.state_dict(), os.path.join(out, "ckpt_mid.pt"))
    torch.save(net.state_dict(), os.path.join(out, "ckpt_final.pt"))
    final_val = L.rollout(ctx, rows_va, sc())
    # ---- restore check: reload best checkpoint into a fresh net, re-evaluate inner_val
    net2 = L.make_net(ctx.obs_dim, ctx.nA); net2.load_state_dict(torch.load(os.path.join(out, "ckpt_best.pt")))
    net = net2
    bv = L.rollout(ctx, rows_va, sc(), return_q0=True)
    assert abs(bv["J_mu"] - best[0]) < 1e-6, (bv["J_mu"], best)
    bo = L.rollout(ctx, rows_ot, sc(), return_q0=True)
    # ---- OPE of the selected (best) policy, FQE Q-hat fitted on the training log D only
    qhat = L.fqe(D, sc(), ctx.obs_dim, ctx.nA, seed=a.seed)
    ope_val = L.ope(Dv, sc(), qhat, seed=a.seed); ope_ot = L.ope(Do, sc(), qhat, seed=a.seed)
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    res = dict(algo=a.algo, alpha=a.alpha, name=name, cov=a.cov, fold=a.fold, seed=a.seed, args=vars(a),
               best_step=best[1], val_best=strip(bv), val_final=strip(final_val), val_init=init_val,
               ot_best=strip(bo), ot_init=strip(init_ot),
               ot_rows=rows_ot.tolist(), ot_choice=bo["_choice"].tolist(), ot_cost=bo["_cost"].tolist(),
               ot_init_choice=init_ot["_choice"].tolist(), ot_init_cost=init_ot["_cost"].tolist(),
               ope=dict(val=ope_val, ot=ope_ot, truth_val=bv["ret"], truth_ot=bo["ret"]),
               r_max=ctx.r_max, sec=time.time() - t0)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), default=float)
    open(os.path.join(out, "done.flag"), "w").write("ok\n")
    print("%s fold %d seed %d: best step %d val Jmu %.2f -> ot Jmu %.2f (J %.2f, prestop %.2f)  OPE val truth %.4f IS %.4f WIS %.4f DR %.4f  %.0fs" % (
        name, a.fold, a.seed, best[1], best[0], bo["J_mu"], bo["J"], bo["prestop"], bv["ret"], ope_val["point"]["IS"],
        ope_val["point"]["WIS"], ope_val["point"]["DR"], time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
