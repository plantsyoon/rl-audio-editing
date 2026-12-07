# -*- coding: utf-8 -*-
"""Fixed splits (seed 20261127) -> ~/aecrl/data/splits.json

1. eval1686 minus the 53 newarch test500-overlap ids  -> pool (1,633)
2. clips that share an input wav (md5 of the input files, read only) form one group; a group never
   straddles two splits (input-audio leakage, newarch holdout_plan).
3. RL-test 300 (sealed): drawn from v2 train_eval only (not v2 val), stratified by complexity x modality
   at group level.
4. RL-dev = the rest (v2 val 200 + remaining train_eval): outer 5-fold StratifiedGroupKFold, and for each
   outer fold one inner 80/20 group-stratified holdout (inner_train / inner_val).
Meta labels are used for stratification only.
"""
import collections
import hashlib
import json
import os

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

H = os.path.expanduser("~")
SEED = 20261127
D = H + "/aecrl/data/"
SPL = H + "/aec-agent-v2/splits/"
OVL = H + "/aec-work/newarch/splits/cat_mirror202/test500_overlap_ids.txt"
WAV = H + "/aec/MMAE_data/"


def ids_of(p):
    return [l.split()[0] for l in open(p) if l.strip()]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    t = np.load(D + "table.npz")
    ids = list(t["ids"]); cx = t["meta_complexity"]; md = t["meta_modality"]
    meta = {m["id"]: m for m in json.load(open(SPL + "MMAE-meta-eval1686.json"))}
    val200 = set(ids_of(SPL + "val_ids.txt")); ovl = set(ids_of(OVL))
    pool = [i for i in ids if i not in ovl]
    print("pool", len(pool), "overlap removed", len(set(ids) & ovl))

    # input-audio groups (union-find over md5 of input files)
    parent = {i: i for i in pool}
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    by_hash = collections.defaultdict(list)
    for i in pool:
        urls = {c["audio_url"] for msg in meta[i]["messages"] if msg["role"] == "user"
                for c in msg["content"] if c["type"] == "audio"}
        for u in urls:
            by_hash[md5(WAV + u)].append(i)
    for hs, members in by_hash.items():
        for m in members[1:]:
            parent[find(m)] = find(members[0])
    grp = {i: find(i) for i in pool}
    gsize = collections.Counter(grp.values())
    n_shared = sum(1 for i in pool if gsize[grp[i]] > 1)
    print("groups", len(gsize), "clips in shared groups", n_shared)

    pos = {i: n for n, i in enumerate(ids)}
    strat = {i: "%s|%s" % (cx[pos[i]], md[pos[i]]) for i in pool}
    rng = np.random.RandomState(SEED)

    # ---- RL-test 300 from train_eval groups only (groups touching v2 val stay in dev) ----
    members = collections.defaultdict(list)
    for i in pool:
        members[grp[i]].append(i)
    cand = [g for g, ms in members.items() if not any(m in val200 for m in ms)]
    n_cand = sum(len(members[g]) for g in cand)
    by_s = collections.defaultdict(list)
    for g in cand:
        by_s[strat[members[g][0]]].append(g)
    quota = {s: 300.0 * sum(len(members[g]) for g in gs) / n_cand for s, gs in by_s.items()}
    test = []
    # largest-remainder allocation at clip level, filled with whole groups
    alloc = {s: int(np.floor(q)) for s, q in quota.items()}
    rest = 300 - sum(alloc.values())
    for s in sorted(quota, key=lambda s: -(quota[s] - alloc[s]))[:rest]:
        alloc[s] += 1
    left = []
    for s in sorted(by_s):
        gs = list(by_s[s]); rng.shuffle(gs); got = 0
        for g in gs:
            if got + len(members[g]) > alloc[s]:
                left.append(g)
                continue
            test += members[g]; got += len(members[g])
    # top up to exactly 300 with leftover singleton groups (random order)
    rng.shuffle(left)
    for g in left:
        if len(test) >= 300:
            break
        if len(members[g]) == 1:
            test += members[g]
    assert len(test) == 300, len(test)
    test = sorted(test)
    tset = set(test)
    dev = sorted(i for i in pool if i not in tset)
    print("test", len(test), "dev", len(dev), "dev∩val200", len(set(dev) & val200))

    # ---- outer 5-fold + inner 80/20 on dev ----
    y = np.array([strat[i] for i in dev]); g = np.array([grp[i] for i in dev])
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = []
    for k, (tr, te) in enumerate(sgk.split(np.zeros(len(dev)), y, g)):
        tr_ids = [dev[n] for n in tr]; te_ids = [dev[n] for n in te]
        ytr = np.array([strat[i] for i in tr_ids]); gtr = np.array([grp[i] for i in tr_ids])
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1 + k)
        itr, iva = next(inner.split(np.zeros(len(tr_ids)), ytr, gtr))
        folds.append(dict(outer_train=sorted(tr_ids), outer_test=sorted(te_ids),
                          inner_train=sorted(tr_ids[n] for n in itr),
                          inner_val=sorted(tr_ids[n] for n in iva)))
    # one inner 80/20 holdout of the whole RL-dev, used only by the frozen final procedure (XT)
    ydv = np.array([strat[i] for i in dev]); gdv = np.array([grp[i] for i in dev])
    dtr, dva = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 99).split(np.zeros(len(dev)), ydv, gdv))
    dev_inner = dict(inner_train=sorted(dev[n] for n in dtr), inner_val=sorted(dev[n] for n in dva))
    assert not {grp[i] for i in dev_inner["inner_train"]} & {grp[i] for i in dev_inner["inner_val"]}
    # integrity checks
    allte = [i for f in folds for i in f["outer_test"]]
    assert sorted(allte) == dev and len(set(allte)) == len(dev)
    for f in folds:
        assert not set(f["outer_train"]) & set(f["outer_test"])
        assert set(f["inner_train"]) | set(f["inner_val"]) == set(f["outer_train"])
        assert not set(f["inner_train"]) & set(f["inner_val"])
        for a, b in (("outer_train", "outer_test"), ("inner_train", "inner_val")):
            ga = {grp[i] for i in f[a]}; gb = {grp[i] for i in f[b]}
            assert not ga & gb, "group straddles"
    assert not ({grp[i] for i in test} & {grp[i] for i in dev})
    assert not (tset & ovl) and not (set(dev) & ovl) and not (tset & val200)

    h = lambda L: hashlib.sha1("\n".join(L).encode()).hexdigest()[:12]
    out = dict(seed=SEED, n_pool=len(pool), excluded_test500_overlap=sorted(set(ids) & ovl),
               rl_test=test, rl_dev=dev, v2_val200_in_dev=sorted(set(dev) & val200), folds=folds, dev_inner=dev_inner,
               groups={i: grp[i] for i in pool if gsize[grp[i]] > 1},
               hashes=dict(rl_test=h(test), rl_dev=h(dev)),
               note="rl_test is sealed: rl/evaluate.py refuses split='test' without FREEZE.json")
    json.dump(out, open(D + "splits.json", "w"), indent=1)

    rep = ["# 분할 보고 (make_splits.py, seed %d)" % SEED, "",
           "- eval1686 − test500 겹침 %d = pool %d" % (len(set(ids) & ovl), len(pool)),
           "- 입력 wav md5 공유 그룹: %d개 그룹, 공유 그룹에 속한 clip %d (그룹은 한 분할에만)" % (
               sum(1 for v in gsize.values() if v > 1), n_shared),
           "- RL-test(봉인) %d (v2 train_eval에서만, complexity×modality 층화, 해시 %s)" % (len(test), out["hashes"]["rl_test"]),
           "- RL-dev %d (v2 val200 중 %d 포함, 해시 %s)" % (len(dev), len(out["v2_val200_in_dev"]), out["hashes"]["rl_dev"]), "",
           "| fold | outer_train | outer_test | inner_train | inner_val |", "|---|---:|---:|---:|---:|"]
    for k, f in enumerate(folds):
        rep.append("| %d | %d | %d | %d | %d |" % (k, len(f["outer_train"]), len(f["outer_test"]),
                                                   len(f["inner_train"]), len(f["inner_val"])))
    rep += ["", "complexity 분포 (dev / test):", ""]
    for c in sorted(set(cx)):
        rep.append("- %s: %d / %d" % (c, sum(1 for i in dev if cx[pos[i]] == c), sum(1 for i in test if cx[pos[i]] == c)))
    open(D + "splits_report.md", "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
