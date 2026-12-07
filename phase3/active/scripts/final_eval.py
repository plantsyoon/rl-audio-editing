# -*- coding: utf-8 -*-
"""FREEZE 뒤 test 1회 평가. usage: python final_eval.py freeze   -> FREEZE.json (설정·체크포인트·스크립트 sha256, 시각)
                                   python final_eval.py run      -> results/final/*.jsonl (FREEZE 가 없거나 해시가 다르면 거부)
평가 대상은 FREEZE.json 에 적힌 것만. test 를 본 뒤 FREEZE 를 바꾸지 않는다 (바꾸면 PREREG_DEVIATIONS 에 기록)."""
import json, os, sys, glob, hashlib, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np, torch
import active_env as A, env_core as E, policies as PL, supervised as SUP
from rl_train import PiV, greedy_policy
from rl.nets import MLP
R = A.R


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def freeze():
    items = {}
    # 템플릿 계열 (train 으로 고른 것)
    T = {}
    for f in glob.glob(R + "/results/templates/part?.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r["H"] == 4 and r["lam"] == 1.0 and r["split"] == "train": T.setdefault(r["pol"], []).append(r["J"])
    tr = {p: np.mean(v) for p, v in T.items()}
    for fam, pre in (("B1", ("blind", "stop", "global")), ("B2", ("read_",)), ("B3", ("readdesc_",))):
        items[fam] = dict(kind="template", name=max([p for p in tr if p.startswith(pre)], key=tr.get))
    items["B0"] = dict(kind="random", seeds=[0, 1, 2, 3, 4])
    for tag in ("main", "noread", "H1"):
        for k in ("B4", "B5", "B6", "B7", "B8"):
            p = R + "/results/supervised/%s_%s.pkl" % (tag, k)
            if os.path.exists(p): items["%s%s" % (k, "" if tag == "main" else "_" + tag)] = dict(kind="sup", tag=tag, model=k, path=p, sha=sha(p))
    # H=1 템플릿 (G3a): train 으로 고른 최선
    T1 = {}
    for f in glob.glob(R + "/results/templates/part?.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r["H"] == 1 and r["lam"] == 1.0 and r["split"] == "train": T1.setdefault(r["pol"], []).append(r["J"])
    items["TPL_H1"] = dict(kind="template", name=max(T1, key=lambda p: np.mean(T1[p])), H=1)
    best = json.load(open(R + "/results/rl_best_cfg.json"))
    for algo in ("dqn", "ddqn", "reinforce", "ppo"):
        cfg = best[algo]["cfg"]; runs = sorted(glob.glob(R + "/runs/%s_seed*" % cfg))
        items["RL_" + algo] = dict(kind="rl", runs=[dict(dir=d, sha=sha(d + "/best.pt")) for d in runs])
    for pre in ("abl_noreadact", "abl_noreadfeat", "abl_nobudget", "abl_shuffle", "abl_H2", "hsweep_H1"):
        runs = sorted(glob.glob(R + "/runs/%s_seed*" % pre))
        if runs: items["RL_" + pre] = dict(kind="rl", runs=[dict(dir=d, sha=sha(d + "/best.pt")) for d in runs])
    for pre in ("explo_bc_b4", "explo_dagger_b4", "explo_bcppo_b4"):
        runs = sorted(glob.glob(R + "/runs/%s_seed*" % pre))
        if runs: items["X_" + pre] = dict(kind="rl", runs=[dict(dir=d, sha=sha(d + "/best.pt")) for d in runs], exploratory=True)
    for d in sorted(glob.glob(R + "/runs/pilot_*")):
        if os.path.exists(d + "/best.pt"): items["X_" + os.path.basename(d)] = dict(kind="rl_single", dir=d, sha=sha(d + "/best.pt"), exploratory=True)
    scripts = {os.path.basename(p): sha(p) for p in glob.glob(R + "/scripts/*.py")}
    fz = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), env=dict(H=4, lam=1.0, cmax=4.5), items=items, scripts=scripts,
              prereg_sha=sha(R + "/PREREG_EXPERIMENTS.md"))
    json.dump(fz, open(R + "/FREEZE.json", "w"), indent=1); print("FREEZE written", len(items), "items")


def load_net(d):
    c = json.load(open(d + "/config.json")); s = json.load(open(d + "/summary.json"))
    kind = s.get("kind") or ("q" if c.get("algo") in ("dqn", "ddqn") else "pi")
    if c.get("mode") == "offline" and c.get("algo") in ("dqn", "cql"): kind = "q"
    net = MLP(A.OBS_DIM, E.NA, (128, 128)) if kind == "q" else PiV(A.OBS_DIM, E.NA)
    net.load_state_dict(torch.load(d + "/best.pt")); return net, kind, c


def run():
    fz = json.load(open(R + "/FREEZE.json"))
    assert fz["prereg_sha"] == sha(R + "/PREREG_EXPERIMENTS.md")
    te = A.load_insts("test"); od = R + "/results/final"; os.makedirs(od, exist_ok=True)
    assert not os.path.exists(od + "/DONE"), "test 는 이미 평가했다 (1회만)"
    lib = PL.template_library()
    for name, it in fz["items"].items():
        if it.get("sha"): assert sha(it["path"] if it["kind"] == "sup" else it["dir"] + "/best.pt") == it["sha"], name
        rows = []
        if it["kind"] == "template":
            env = A.Env(H=it.get("H", 4)); rows = [A.run_policy(env, i, lib[it["name"]]) for i in te]
        elif it["kind"] == "random":
            env = A.Env()
            for s in it["seeds"]:
                for i in te: r = A.run_policy(env, i, PL.random_policy(s)); r["seed"] = s; rows.append(r)
        elif it["kind"] == "sup":
            env = A.Env(H=1 if it["tag"] == "H1" else 4, allow_read=(it["tag"] != "noread"))
            if it["model"] in ("B4", "B5", "B6"):
                pol = SUP.greedy_from(pickle.load(open(it["path"], "rb")), it["model"], 1.0); rows = [A.run_policy(env, i, pol) for i in te]
            else:
                P = pickle.load(open(it["path"], "rb")); names = P["names"]; X = np.stack([env.reset(i) for i in te])
                if it["model"] == "B7": k = np.argmax(np.stack([r.predict(X) for r in P["regs"]], 1), 1)
                else: k = np.argmax(np.stack([np.c_[X, np.ones(len(X))] @ t for t in P["th"]], 1), 1)
                rows = [A.run_policy(env, i, lib[names[kk]]) for i, kk in zip(te, k)]
        else:
            dirs = [x["dir"] for x in it["runs"]] if it["kind"] == "rl" else [it["dir"]]
            for d in dirs:
                net, kind, c = load_net(d)
                env = A.Env(H=c.get("H", 4), lam=c.get("lam", 1.0), allow_read=bool(c.get("allow_read", 1)), read_feat=bool(c.get("read_feat", 1)),
                            budget_feat=bool(c.get("budget_feat", 1)))
                for i in te: r = A.run_policy(env, i, greedy_policy(net, kind)); r["seed"] = c.get("seed"); r["run"] = os.path.basename(d); rows.append(r)
        with open(od + "/%s.jsonl" % name, "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        print(name, round(float(np.mean([r["J"] for r in rows])), 3), flush=True)
    open(od + "/DONE", "w").write(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    {"freeze": freeze, "run": run}[sys.argv[1]]()
