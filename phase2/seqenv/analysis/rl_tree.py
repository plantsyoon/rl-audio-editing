# -*- coding: utf-8 -*-
"""Cached real-tree training (pilot): REINFORCE (+value baseline) and masked PPO-clip on the executed SeqEditEnv trees.

Environment (CachedTreeEnv): only branches that were REALLY executed exist; everything else is masked.
  S0 : {STOP (= skip editing, submit x0, cost 0), EDIT (-> S1, the executed INITIAL_EDIT)}
  S1, S1.a (depth < B) : {STOP, UNDO (submit parent, terminate), RR (REROUTE), RV (REPAIR_VERIFY)} (RR/RV only if executed)
  deepest node          : {STOP, UNDO}
Terminal reward = R(output node) - mu*(path router minutes of the deepest executed node). Post-processing (preserve) is
exactly as recorded by the pilot owner (scores are of the FINALIZE output of each node). No intermediate rewards.
Train reward uses vote 1 (v1) components; evaluation uses votes 2-3 (v23) -> crossfit, as in PREREG.
  R0 = 0.5 IF + 0.5 CR - cost ; R1 = 0.6 IF + 0.4 CR - cost ; R2 = R1 + eta*EM (EM = majority exact match x100, eta=0.1)
Observation = standardised deployment-observable features of the CURRENT node (treedata STATES) + PCA8(instruction
CLAP text) + depth one-hot + remaining budget. Fit on the training clips of the fold only.
  CUDA_VISIBLE_DEVICES= .venv/bin/python analysis/rl_tree.py --names smoke p105 --max_depth 1 --out analysis/results/rl_d1.json
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import multiprocessing as mp

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser("~/aecrl"))
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from rl.stats import paired_bootstrap
from treedata import STATES, Tree, text_embeddings

torch.set_num_threads(1)
ALGO = os.path.expanduser("~/aecrl/algos")
from algos.reinforce.reinforce import Reinforce, GreedyPolicy          # noqa: E402  (lecture-style implementation, unmodified)
_spec = importlib.util.spec_from_file_location("ppo_mod", os.path.join(ALGO, "PPO-clip (masked, GAE) — Track B 주 알고리즘", "ppo.py"))
ppo_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ppo_mod)
A5 = ["STOP", "UNDO", "RR", "RV", "EDIT"]
CK = os.path.join(HERE, "checkpoints")


def sha(model):
    h = hashlib.sha1()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:12]


class Obs:
    def __init__(self, T, train, state, TE):
        self.T, self.state, self.TE = T, state, TE
        rows = [(c, nd) for c in train for nd in self.nodes(c)]
        X, self.names = T.X(rows, state)
        self.sx = StandardScaler().fit(X)
        self.use_text = "text" in STATES[state]
        if self.use_text:
            E = np.array([TE[c] for c in train])
            self.pca = PCA(n_components=max(1, min(8, len(train) - 1)), random_state=0).fit(E)
            self.sp = StandardScaler().fit(self.pca.transform(E))
        self.cache = {}

    def nodes(self, c):
        return [nd for nd in self.T.byclip[c] if nd != "S1r" and self.T.n(c, nd)["ok"] and self.T.n(c, nd)["key"] in self.T.feats]

    def __call__(self, c, node, budget_left, B):
        k = (c, node)
        if k not in self.cache:
            X, _ = self.T.X([k], self.state)
            z = np.nan_to_num(self.sx.transform(X)[0])
            z = np.clip(z, -6, 6)
            if self.use_text:
                z = np.concatenate([z, self.sp.transform(self.pca.transform(self.TE[c][None]))[0]])
            self.cache[k] = z
        d = np.zeros(4); d[min(0 if node == "S0" else node.count(".") + 1, 3)] = 1
        return np.concatenate([self.cache[k], d, [budget_left / max(B, 1)]]).astype(np.float32)


class CachedTreeEnv:
    def __init__(self, T, clips, obs, B=2, reward="R0", which="v1", shuffle=None, seed=0, start="S0"):
        self.start = start               # "S0": edit/skip decision included; "S1": INITIAL_EDIT forced (same start as P0-P5)
        self.T, self.clip_ids, self.obs, self.B = T, list(clips), obs, B
        self.rows = np.arange(len(self.clip_ids))
        self.reward, self.which = reward, which
        self.K = 0                       # STOP index (PPO logs 'prestop' = first action STOP = skip editing)
        self.rng = np.random.RandomState(seed)
        self.shuffle = shuffle           # dict clip -> clip whose reward table is used (shuffled-reward control)
        self.n_actions = len(A5)

    def R(self, c, out, deep):
        T = self.T
        rc = self.shuffle[c] if self.shuffle else c
        if out == "S0" and deep == "S0":
            o = T.outcome(rc, "S0", "S0", self.which)
        else:
            o = T.outcome(rc, out, deep, self.which, w=(0.6, 0.4) if self.reward in ("R1", "R2") else (0.5, 0.5),
                          eta=0.1 if self.reward == "R2" else 0.0)
        return o["U"]

    def reset(self, clip=None):
        k = int(self.rng.randint(len(self.rows))) if clip is None else int(clip)
        self.c = self.clip_ids[k]; self.node = self.start; self.done = False; self.path = [] if self.start == "S0" else ["EDIT"]
        self.cum = 0.0
        return self._o(), {}

    def _o(self):
        used = 0 if self.node == "S0" else self.node.count(".")
        return self.obs(self.c, self.node, self.B - used, self.B)

    def action_mask(self):
        m = np.zeros(5, bool)
        if self.node == "S0":
            m[0] = True; m[4] = True
            return m
        m[0] = m[1] = True
        if self.node.count(".") < self.B:
            m[2] = self.T.avail(self.c, self.node, "RR"); m[3] = self.T.avail(self.c, self.node, "RV")
        return m

    def step(self, a):
        assert self.action_mask()[a], (self.node, a)
        A = A5[a]; self.path.append(A)
        if self.node == "S0":
            if A == "STOP":
                return self._term("S0", "S0")
            self.node = "S1"
        elif A == "STOP":
            return self._term(self.node, self.node)
        elif A == "UNDO":
            return self._term(self.T.parent(self.node), self.node)
        else:
            self.node = self.node + "." + A
        self.cum = self.T.cost(self.c, self.node)
        return self._o(), 0.0, False, dict(cum_cost=self.cum, submitted=1)

    def _term(self, out, deep):
        r = self.R(self.c, out, deep)
        self.cum = 0.0 if deep == "S0" else self.T.cost(self.c, deep)
        info = dict(cum_cost=self.cum, submitted=0 if out == "S0" else 1, out=out, deep=deep, path=list(self.path))
        return self._o(), r / 10.0, True, info            # reward scaled /10 for optimisation only


def greedy_eval(env_eval, act_fn):
    """greedy rollout on every clip of env_eval; returns per-clip v23 outcomes (R0 metrics) and paths."""
    T = env_eval.T
    outs = []
    for k in range(len(env_eval.clip_ids)):
        obs, _ = env_eval.reset(clip=k)
        while True:
            a = act_fn(obs, env_eval.action_mask())
            obs, r, done, info = env_eval.step(a)
            if done:
                break
        c = env_eval.c
        o = T.outcome(c, info["out"], info["deep"], "v23") if info["deep"] != "S0" else T.outcome(c, "S0", "S0", "v23")
        o["path"] = info["path"]; outs.append(o)
    return outs


def train_one(job):
    """one (fold, seed, algo, reward, state, B, shuffle) run."""
    T, TE = G["T"], G["TE"]
    clips = T.clips
    fold = T.folds(5, seed=job["fold_seed"])
    tr = [c for c, f in zip(clips, fold) if f != job["fold"]]
    va = [c for c, f in zip(clips, fold) if f == job["fold"]]
    obs = Obs(T, tr, job["state"], TE)
    sh = None
    if job.get("shuffle"):
        rng = np.random.RandomState(job["seed"] + 77); perm = list(tr); rng.shuffle(perm); sh = dict(zip(tr, perm))
    st0 = job.get("start", "S0")
    env = CachedTreeEnv(T, tr, obs, B=job["B"], reward=job["reward"], shuffle=sh, seed=job["seed"], start=st0)
    ev = CachedTreeEnv(T, va, obs, B=job["B"], reward="R0", which="v23", start=st0)
    evtr = CachedTreeEnv(T, tr, obs, B=job["B"], reward="R0", which="v23", start=st0)
    od = len(env.reset()[0])
    t0 = time.time(); log = []
    if job["algo"] == "reinforce":
        ag = Reinforce(od, 5, lr=1e-3, lr_v=3e-3, baseline="value", ent_coef=0.01, batch_episodes=64, hidden=(32, 32), seed=job["seed"])
        sha0 = sha(ag.pi); init_state = {k: v.clone() for k, v in ag.pi.state_dict().items()}
        n_ep = n_tr = 0
        for u in range(job["updates"]):
            b = ag.collect(env); st = ag.update(b)
            n_ep += int(b["ep"].max()) + 1; n_tr += len(b["a"])
            if u % 25 == 0 or u == job["updates"] - 1:
                log.append(dict(update=u, episodes=n_ep, transitions=n_tr, ret=st["ret"] * 10, loss_pg=st["loss_pg"], loss_v=st["loss_v"],
                                norm_entropy=st["norm_entropy"]))
        net = ag.pi
        act = lambda o, m: int(net.dist(torch.as_tensor(o)[None], torch.as_tensor(m)[None]).probs[0].argmax())
    else:
        cfg = ppo_mod.PPOConfig(rollout=256, epochs=4, mb=64, lr=1e-3, hidden=(32, 32), total_steps=256 * job["updates"], c2=0.01)
        ag = ppo_mod.PPO(od, 5, cfg, seed=job["seed"])
        sha0 = sha(ag.ac); init_state = {k: v.clone() for k, v in ag.ac.state_dict().items()}
        state = (env.reset()[0], env.action_mask())
        n_ep = n_tr = 0
        for u in range(job["updates"]):
            state, ep = ag.collect(env, state); st = ag.update()
            n_ep += len(ep["ret"]); n_tr += cfg.rollout
            if u % 25 == 0 or u == job["updates"] - 1:
                log.append(dict(update=u, episodes=n_ep, transitions=n_tr, ret=float(np.mean(ep["ret"]) * 10) if ep["ret"] else None,
                                loss_pi=st["pi_loss"], loss_v=st["v_loss"], norm_entropy=st["norm_entropy"], approx_kl=st["approx_kl"]))
        net = ag.ac
        act = lambda o, m: int(net(torch.as_tensor(o)[None], torch.as_tensor(m)[None])[0].probs[0].argmax())
    sha1 = sha(net)
    with torch.no_grad():
        val = greedy_eval(ev, act)
        trn = greedy_eval(evtr, act)
    rec = dict(job=job, n_train_clips=len(tr), n_val_clips=len(va), train_episodes=n_ep, train_transitions=n_tr, wall_s=time.time() - t0,
               sha_init=sha0, sha_trained=sha1, params_updated=sha0 != sha1, log=log,
               val=[dict(clip=c, **{k: o[k] for k in ("V", "IF", "CR", "EM", "cost", "U")}, path=o["path"]) for c, o in zip(va, val)],
               train_U=float(np.mean([o["U"] for o in trn])))
    if job.get("save"):
        os.makedirs(CK, exist_ok=True)
        tag = "%s_%s_%s_B%d_f%d_s%d" % (job["algo"], job["reward"], job["state"], job["B"], job["fold"], job["seed"])
        p_init, p_tr = os.path.join(CK, tag + "_init.pt"), os.path.join(CK, tag + "_trained.pt")
        torch.save(dict(model=init_state, obs_dim=od, job=job), p_init)
        torch.save(dict(model=net.state_dict(), obs_dim=od, job=job, sha=sha1), p_tr)
        # reload verification: rebuild the net, load trained weights, same greedy actions on validation
        if job["algo"] == "reinforce":
            from algos.reinforce.reinforce import PolicyNet
            n2 = PolicyNet(od, 5, (32, 32)); n2.load_state_dict(torch.load(p_tr, weights_only=False)["model"])
            act2 = lambda o, m: int(n2.dist(torch.as_tensor(o)[None], torch.as_tensor(m)[None]).probs[0].argmax())
        else:
            from rl.nets import ActorCritic
            n2 = ActorCritic(od, 5, (32, 32)); n2.load_state_dict(torch.load(p_tr, weights_only=False)["model"])
            act2 = lambda o, m: int(n2(torch.as_tensor(o)[None], torch.as_tensor(m)[None])[0].probs[0].argmax())
        with torch.no_grad():
            val2 = greedy_eval(ev, act2)
        rec["checkpoint"] = dict(init=p_init, trained=p_tr, reload_sha=sha(n2), reload_same_sha=sha(n2) == sha1,
                                 reload_same_actions=[o["path"] for o in val2] == [o["path"] for o in val],
                                 reload_same_U=bool(np.allclose([o["U"] for o in val2], [o["U"] for o in val])))
    return rec


G = {}


def _init(names, synthetic, max_depth):
    T = Tree(names, synthetic=synthetic, require_depth=max_depth)
    G["T"] = T; G["TE"] = text_embeddings(T.clips, T.meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["smoke", "p105"])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--max_depth", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fold_seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=150)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--suite", default="full", choices=["full", "main", "smoke"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    _init(a.names, a.synthetic, a.max_depth)
    T = G["T"]
    print("usable clips", len(T.clips), flush=True)
    if len(T.clips) < 8:
        json.dump(dict(n_clips=len(T.clips), note="too few usable clips"), open(a.out, "w")); print("too few clips"); return
    nf = int(max(T.folds(5, a.fold_seed)) + 1)
    jobs = []
    base = dict(fold_seed=a.fold_seed, updates=a.updates, B=a.max_depth, state="S4", reward="R0", shuffle=False)
    seeds = range(a.seeds)
    algos = ["reinforce", "ppo"]
    rewards = ["R0", "R1", "R2"] if a.suite != "smoke" else ["R0"]
    for algo in algos:
        for rw in rewards:
            for s in seeds:
                for f in range(nf):
                    jobs.append(dict(base, algo=algo, reward=rw, seed=s, fold=f, save=(f == 0 and s == 0), cond="main"))
                    if rw == "R0":
                        jobs.append(dict(base, algo=algo, reward=rw, seed=s, fold=f, start="S1", cond="start=S1"))
    if a.suite == "full":
        for s in seeds:
            for f in range(nf):
                for st in ("S0", "S1", "S3", "S4-cur"):
                    jobs.append(dict(base, algo="reinforce", state=st, seed=s, fold=f, cond="state=" + st))
                jobs.append(dict(base, algo="reinforce", shuffle=True, seed=s, fold=f, cond="shuffled reward"))
                for B in range(1, a.max_depth):
                    jobs.append(dict(base, algo="reinforce", B=B, seed=s, fold=f, cond="B=%d" % B))
    print("jobs", len(jobs), flush=True)
    with mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(a.names, a.synthetic, a.max_depth)) as pool:
        recs = pool.map(train_one, jobs, chunksize=1)
    # aggregate: per condition -> per clip mean over seeds -> bootstrap vs baselines
    clips = T.clips; strata = [T.cat[c] for c in clips]
    conds = {}
    for r in recs:
        j = r["job"]
        key = "%s|%s|%s|B%d|%s" % (j["algo"], j["reward"], j["state"], j["B"], "shuf" if j["shuffle"] else "real") + ("|startS1" if j.get("start") == "S1" else "")
        for v in r["val"]:
            conds.setdefault(key, {}).setdefault(v["clip"], []).append(v)
    summ = {}
    p0 = [T.outcome(c, "S1", "S1", "v23") for c in clips]
    # supervised baselines on the SAME folds (fold_seed): P3 one-step, P4 greedy, P5 FQI (S4 features, v1 targets)
    import tree_analysis as TA
    fold = T.folds(5, seed=a.fold_seed)
    base_pc = {k: [None] * len(clips) for k in ("P3", "P4", "P5")}
    for f in np.unique(fold):
        tr = [c for c, ff in zip(clips, fold) if ff != f]
        my = TA.ValueModels(T, tr, "S4", G["TE"], "myopic"); fq = TA.ValueModels(T, tr, "S4", G["TE"], "fqi")
        for i in np.flatnonzero(fold == f):
            c = clips[i]
            o, d, _ = my.rollout(c, max_steps=a.max_depth, one_shot=True); base_pc["P3"][i] = T.outcome(c, o, d)
            o, d, _ = my.rollout(c, max_steps=a.max_depth); base_pc["P4"][i] = T.outcome(c, o, d)
            o, d, _ = fq.rollout(c, max_steps=a.max_depth); base_pc["P5"][i] = T.outcome(c, o, d)
    baselines = {k: dict(mean={m: float(np.mean([o[m] for o in v])) for m in ("V", "IF", "CR", "EM", "cost", "U")}) for k, v in base_pc.items()}
    for key, d in conds.items():
        pc = {m: [float(np.mean([v[m] for v in d[c]])) for c in clips] for m in ("V", "IF", "CR", "EM", "cost", "U")}
        paths = [v["path"] for c in clips for v in d[c]]
        first = {}
        for p in paths:
            first[p[0]] = first.get(p[0], 0) + 1
        second = {}
        for p in paths:
            if len(p) > 1:
                second[p[1]] = second.get(p[1], 0) + 1
        third = {}
        for p in paths:
            if len(p) > 2:
                third[p[2]] = third.get(p[2], 0) + 1
        summ[key] = dict(mean={m: float(np.mean(v)) for m, v in pc.items()}, per_clip=pc,
                         vs_P0=paired_bootstrap(pc["U"], [o["U"] for o in p0], strata=strata),
                         vs_identity=paired_bootstrap(pc["U"], [T.outcome(c, "S0", "S0", "v23")["U"] for c in clips], strata=strata),
                         vs_P4=paired_bootstrap(pc["U"], [o["U"] for o in base_pc["P4"]], strata=strata),
                         vs_P5=paired_bootstrap(pc["U"], [o["U"] for o in base_pc["P5"]], strata=strata),
                         vs_P3=paired_bootstrap(pc["U"], [o["U"] for o in base_pc["P3"]], strata=strata),
                         action_at_S0=first, action_at_S1=second, action_at_depth2=third,
                         path_counts={">".join(k): paths.count(list(k)) for k in {tuple(p) for p in paths}})
    seed_runs = {}
    for r in recs:
        j = r["job"]
        key = "%s|%s|%s|B%d|%s" % (j["algo"], j["reward"], j["state"], j["B"], "shuf" if j["shuffle"] else "real") + ("|startS1" if j.get("start") == "S1" else "")
        seed_runs.setdefault(key, []).append(dict(fold=j["fold"], seed=j["seed"], val_U=float(np.mean([v["U"] for v in r["val"]])),
                                                  train_U=r["train_U"], params_updated=r["params_updated"], episodes=r["train_episodes"],
                                                  transitions=r["train_transitions"], n_train_clips=r["n_train_clips"], wall_s=r["wall_s"]))
    out = dict(synthetic=a.synthetic, label="UNIT TEST (synthetic scores)" if a.synthetic else "cached real-tree training (pilot)",
               names=a.names, max_depth=a.max_depth, n_clips=len(clips), n_folds=nf, fold_seed=a.fold_seed, seeds=a.seeds, updates=a.updates,
               clips=clips, identity=dict(mean={m: float(np.mean([T.outcome(c, "S0", "S0", "v23")[m] for c in clips])) for m in ("V", "IF", "CR", "EM", "cost", "U")}), P0=dict(mean={m: float(np.mean([o[m] for o in p0])) for m in ("V", "IF", "CR", "EM", "cost", "U")}),
               conditions=summ, runs=seed_runs, baselines_same_folds=baselines,
               examples=[dict(job=r["job"], log=r["log"], checkpoint=r.get("checkpoint"), sha_init=r["sha_init"], sha_trained=r["sha_trained"],
                              n_train_clips=r["n_train_clips"], train_episodes=r["train_episodes"], train_transitions=r["train_transitions"])
                         for r in recs if r["job"].get("save")],
               wall_s=time.time() - t0)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False, default=float)
    for k, v in sorted(summ.items()):
        print("%-36s U %.2f vsP0 %+.2f [%+.2f,%+.2f] vsP4 %+.2f [%+.2f,%+.2f] S0:%s S1:%s d2:%s" % (k, v["mean"]["U"], v["vs_P0"]["mean"], v["vs_P0"]["lo"], v["vs_P0"]["hi"],
              v["vs_P4"]["mean"], v["vs_P4"]["lo"], v["vs_P4"]["hi"], v["action_at_S0"], v["action_at_S1"], v["action_at_depth2"]))
    print("baselines", {k: round(v["mean"]["U"], 2) for k, v in baselines.items()}, "P0", round(out["P0"]["mean"]["U"], 2))
    print("wall %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
