# -*- coding: utf-8 -*-
"""Checkpoint save/restore verification, independent of the training process.
For the selected configuration of every outer fold (mu=0.5 mu* and mu=0, seed 0..4) it rebuilds the fold's
featurizer and environments from scratch, loads best.pt / final.pt / mid25k.pt into a fresh PolicyNet and
re-evaluates: best.pt must reproduce the recorded inner_val and outer_test numbers exactly, final.pt the
recorded final numbers. Writes results/ckpt_verify.json.  python verify_ckpt.py
"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/aecrl")); sys.path.insert(0, HERE)
import torch  # noqa: E402

torch.set_num_threads(1)
from rl.data import DEP, Table  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import build_fold, evaluate  # noqa: E402
from reinforce import GreedyPolicy, PolicyNet  # noqa: E402


def main():
    tab = Table(); sel = json.load(open(os.path.join(HERE, "sel.json"))); out = []
    for key, mm in (("mu0.50", 0.5), ("mu0.00", 0.0)):
        mu = mm * tab.mu_star
        for f in range(5):
            cfg = sel[key][str(f)]["cfg"]
            feat, R, _ = build_fold(tab, f, DEP)
            env_va = CascadeEnv(tab, feat, tab.split_ids("inner_val", f), DEP, 3, mu, R)
            env_te = CascadeEnv(tab, feat, tab.split_ids("outer_test", f), DEP, 3, mu, R)
            for s in range(5):
                d = os.path.join(HERE, "runs", "sel", cfg, "f%d_s%d" % (f, s))
                rec = json.load(open(os.path.join(d, "result.json")))
                row = dict(cfg=cfg, fold=f, seed=s)
                for ck, kv, kt in (("best.pt", "val_best", "test_best"), ("final.pt", "val_final", "test_final")):
                    st = torch.load(os.path.join(d, ck), weights_only=False)
                    net = PolicyNet(feat.obs_dim, 7); net.load_state_dict(st["pi"])
                    rv = evaluate(GreedyPolicy(net), env_va)[0]; rt = evaluate(GreedyPolicy(net), env_te)[0]
                    row[ck] = dict(val=rv["J_mu"], test=rt["J_mu"], ok=bool(abs(rv["J_mu"] - rec[kv]["J_mu"]) < 1e-9 and abs(rt["J_mu"] - rec[kt]["J_mu"]) < 1e-9))
                if os.path.exists(os.path.join(d, "mid25k.pt")):
                    st = torch.load(os.path.join(d, "mid25k.pt"), weights_only=False)
                    net = PolicyNet(feat.obs_dim, 7); net.load_state_dict(st["pi"])
                    row["mid25k.pt"] = dict(steps=st["steps"], val=evaluate(GreedyPolicy(net), env_va)[0]["J_mu"])
                out.append(row)
                print(row, flush=True)
    ok = bool(all(r["best.pt"]["ok"] and r["final.pt"]["ok"] for r in out))
    json.dump(dict(all_ok=ok, n=len(out), rows=out), open(os.path.join(HERE, "results", "ckpt_verify.json"), "w"), indent=1, default=float)
    print("ALL OK" if ok else "MISMATCH", len(out))


if __name__ == "__main__":
    main()
