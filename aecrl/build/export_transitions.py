# -*- coding: utf-8 -*-
"""Export the verified experience dataset: every reachable (clip, executed-set S, action) transition of the
K=3 deployable cascade (B=3 covers B=1,2 too), with raw reward components, costs and split labels.
-> ~/aecrl/data/transitions_K3.npz (+ logged behaviour flag: the original run CALL_k -> SUBMIT_k).

State features are NOT stored (they are fold-dependent: TF-IDF/SVD/standardisation fitted per outer fold);
rl.featurize builds them from (row, S). Rewards are stored as components so any (w, beta, soft/maj) and
any mu can be applied: r = -mu*cost for CALL, R_ij for SUBMIT.
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/aecrl"))
from rl.data import Table  # noqa: E402

ARMS = ("E15", "E12", "E13")


def main():
    tab = Table()
    cols = tab.arm_cols(ARMS); K = len(cols)
    sp = tab.splits
    label = np.full(tab.N, -9, np.int8)                 # -9 excluded (test500 overlap), -1 test, k = dev fold
    for k, f in enumerate(sp["folds"]):
        label[tab.idx(f["outer_test"])] = k
    label[tab.idx(sp["rl_test"])] = -1
    rows = np.flatnonzero(label != -9)
    rec = {k: [] for k in ("row", "split", "S", "a", "S2", "done", "arm_col", "cost_tool", "cost_wall",
                           "IF", "CR", "EM", "IF_soft", "CR_soft", "logged")}
    for i in rows:
        for size in range(K + 1):
            for S in itertools.combinations(range(K), size):
                bm = sum(1 << k for k in S)
                acts = [k for k in range(K) if k not in S] + [K] + [K + 1 + k for k in S]
                for a in acts:
                    if a < K:
                        c = cols[a]; S2 = bm | (1 << a); done = 0
                        vals = (np.nan,) * 5
                        ct, cw = tab.cost["tool"][i, c], tab.cost["wall"][i, c]
                        logged = int(bm == 0)
                    else:
                        c = 0 if a == K else cols[a - K - 1]; S2 = bm; done = 1; ct = cw = 0.0
                        vals = (tab.IF[i, c], tab.CR[i, c], tab.EM[i, c], tab.IF_soft[i, c], tab.CR_soft[i, c])
                        logged = int(a > K and bm == (1 << (a - K - 1)))
                    for key, v in zip(("row", "split", "S", "a", "S2", "done", "arm_col", "cost_tool", "cost_wall"),
                                      (i, label[i], bm, a, S2, done, c, ct, cw)):
                        rec[key].append(v)
                    for key, v in zip(("IF", "CR", "EM", "IF_soft", "CR_soft"), vals):
                        rec[key].append(v)
                    rec["logged"].append(logged)
    out = {k: np.array(v) for k, v in rec.items()}
    # ---- verification against the table ----
    n_per_clip = sum(len([k for k in range(K) if k not in S]) + 1 + len(S)
                     for size in range(K + 1) for S in itertools.combinations(range(K), size))
    assert len(out["row"]) == len(rows) * n_per_clip
    sub = out["done"] == 1
    assert np.allclose(np.nan_to_num(out["IF"][sub], nan=-1), np.nan_to_num(tab.IF[out["row"][sub], out["arm_col"][sub]], nan=-1))
    assert (out["cost_tool"][sub] == 0).all() and (out["cost_tool"][~sub] >= 0).all()
    # logged behaviour trajectories: CALL_k at S=0 then SUBMIT_k at S={k}
    lg = out["logged"] == 1
    assert lg.sum() == len(rows) * 2 * K
    np.savez_compressed(os.path.join(os.path.expanduser("~/aecrl/data"), "transitions_K3.npz"),
                        arms=np.array(ARMS), cols=np.array(cols), **out)
    info = dict(n_transitions=int(len(out["row"])), per_clip=n_per_clip, clips=int(len(rows)),
                dev=int((label >= 0).sum()), test=int((label == -1).sum()), logged=int(lg.sum()),
                fields=list(out), split_codes="k=0..4 RL-dev outer fold (outer_test), -1 RL-test (sealed)")
    json.dump(info, open(os.path.expanduser("~/aecrl/data/transitions_K3.json"), "w"), indent=1)
    print(info)


if __name__ == "__main__":
    main()
