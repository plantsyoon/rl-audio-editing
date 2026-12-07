# -*- coding: utf-8 -*-
"""사전 등록 게이트 G1–G5 판정 (test, 배경 그룹 cluster bootstrap 10,000회, Holm). results/GATES.json + 표 출력."""
import json, os, glob, sys
from collections import defaultdict
import numpy as np
R = os.path.expanduser("~/aecrl/phase3/active")
B = 10000
rng = np.random.default_rng(20261130)

def jl(p): return [json.loads(l) for l in open(p)]

# ---------- 정책별 test 에피소드 ----------
def templates(H=4, lam=1.0):
    rows = [r for f in glob.glob(R + "/results/templates/part*.jsonl") for r in jl(f) if r["H"] == H and abs(r["lam"] - lam) < 1e-9]
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows: by[r["pol"]][r["split"]][r["iid"]] = r
    return by

def pick_template(by, prefix_ok):
    cands = [p for p in by if prefix_ok(p)]
    tr = {p: np.mean([r["J"] for r in by[p]["train"].values()]) for p in cands}
    p = max(tr, key=tr.get)
    return p, by[p]

def sup(tag, kind):
    p = R + "/results/supervised/%s_%s.jsonl" % (tag, kind)
    if not os.path.exists(p): return None
    meta = json.load(open(R + "/results/supervised/%s.json" % tag))["models"][kind]
    return dict(val=meta["val_J"], test={r["iid"]: r for r in jl(p)})

def rl_runs(pattern):
    """같은 설정의 seed 들 -> 인스턴스별 평균 J, val = seed 평균 best_val_J, 첫 행동 목록."""
    runs = [d for d in glob.glob(R + "/runs/" + pattern) if os.path.exists(d + "/summary.json")]
    if not runs: return None
    test = defaultdict(list); first = defaultdict(list); reads = defaultdict(list); vals = []
    for d in runs:
        vals.append(json.load(open(d + "/summary.json"))["best_val_J"])
        for r in jl(d + "/test.jsonl"):
            test[r["iid"]].append(r["J"]); first[r["iid"]].append(r["hist"][0]); reads[r["iid"]].append(sum(r["reads"].values()))
    return dict(val=float(np.mean(vals)), n_seeds=len(runs), test={k: dict(J=float(np.mean(v))) for k, v in test.items()},
                first=dict(first), reads={k: float(np.mean(v)) for k, v in reads.items()}, runs=runs)

def boot(diff_by_iid, bg_of, thr):
    iids = sorted(diff_by_iid); groups = defaultdict(list)
    for i in iids: groups[bg_of[i]].append(diff_by_iid[i])
    G = list(groups.values()); sums = np.array([sum(g) for g in G]); ns = np.array([len(g) for g in G])
    est = sums.sum() / ns.sum(); idx = rng.integers(0, len(G), (B, len(G)))
    bs = sums[idx].sum(1) / ns[idx].sum(1)
    return dict(est=round(float(est), 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                p_le0=float(np.mean(bs <= 0)), thr=thr, pass_num=bool(est >= thr and np.percentile(bs, 2.5) > 0), n=len(iids), clusters=len(G),
                dz=round(float(np.mean(list(diff_by_iid.values())) / (np.std(list(diff_by_iid.values())) + 1e-12)), 3))

def J(pol, i):
    v = pol["test"][i]; return v["J"] if isinstance(v, dict) else v

def main():
    T = templates()
    insts = {x["iid"]: x for x in jl(R + "/data/instances.jsonl")}; test_ids = sorted(T["stop"]["test"])
    bg_of = {i: insts[i]["bg"] for i in test_ids}
    pols = {}
    # 템플릿 계열 (train 으로 선택)
    for name, ok in (("B1", lambda p: p.startswith("blind") or p in ("stop", "global")), ("B2", lambda p: p.startswith("read_")),
                     ("B3", lambda p: p.startswith("readdesc_"))):
        p, d = pick_template(T, ok)
        pols[name] = dict(choice=p, val=float(np.mean([r["J"] for r in d["val"].values()])), test={i: d["test"][i] for i in test_ids})
    rand = [T["random_s%d" % s] for s in range(5)]
    pols["B0"] = dict(choice="random(5 seeds)", val=float(np.mean([np.mean([r["J"] for r in t["val"].values()]) for t in rand])),
                      test={i: dict(J=float(np.mean([t["test"][i]["J"] for t in rand]))) for i in test_ids})
    for k in ("B4", "B5", "B6", "B7", "B8"):
        s = sup("main", k)
        if s: pols[k] = s
    rl = {}
    for algo in ("dqn", "ddqn", "reinforce", "ppo"):
        best = None
        cfgs = sorted({os.path.basename(d).rsplit("_seed", 1)[0] for d in glob.glob(R + "/runs/main_%s_*_seed*" % algo)})
        for cfg in cfgs:
            rr = rl_runs(cfg + "_seed*")
            if rr and rr["n_seeds"] >= 5 and (best is None or rr["val"] > best["val"]): best = rr; best["cfg"] = cfg
        if best: rl[algo] = best; pols["RL_" + algo] = best
    nore = rl_runs("abl_noreadact_seed*")
    orc = defaultdict(dict)
    for f in glob.glob(R + "/results/oracle/part*.jsonl"):
        for r in jl(f): orc[(r["H"], r["lam"])][r["iid"]] = r
    O = orc[(4, 1.0)]
    deploy = {k: v for k, v in pols.items()}
    nonrl = {k: v for k, v in pols.items() if not k.startswith("RL_")}
    best_dep = max(deploy, key=lambda k: deploy[k]["val"]); best_nonrl = max(nonrl, key=lambda k: nonrl[k]["val"])
    best_rl = max((k for k in pols if k.startswith("RL_")), key=lambda k: pols[k]["val"], default=None)
    out = dict(policies={k: dict(val=v["val"], test_mean=float(np.mean([J(v, i) for i in test_ids])), choice=v.get("choice") or v.get("cfg"),
                                 n_seeds=v.get("n_seeds")) for k, v in pols.items()},
               oracle={k: float(np.mean([O[i][k] for i in test_ids])) for k in ("O1", "O2", "O3")} if O else None,
               best_deployable=best_dep, best_nonrl=best_nonrl, best_rl=best_rl)
    gates = {}
    # G1
    noread = {"B1": pols["B1"]}
    if nore: noread["RL_noread"] = nore
    bnr = max(noread, key=lambda k: noread[k]["val"])
    gates["G1"] = dict(compare="%s - %s" % (best_dep, bnr), **boot({i: J(deploy[best_dep], i) - J(noread[bnr], i) for i in test_ids}, bg_of, 1.0))
    # G2
    adaptive = {k: v for k, v in deploy.items() if k not in ("B1", "B2", "B3", "B0")}
    ba = max(adaptive, key=lambda k: adaptive[k]["val"])
    gates["G2"] = dict(compare="%s - B2" % ba, **boot({i: J(adaptive[ba], i) - J(pols["B2"], i) for i in test_ids}, bg_of, 0.3))
    # G3 (a) H4 - H1 best, (b) oracle det_after_read fraction
    if os.path.exists(R + "/results/H1_best.json"):
        h1 = json.load(open(R + "/results/H1_best.json"))
        gates["G3a"] = dict(compare="%s(H4) - %s(H1)" % (best_dep, h1["name"]), **boot({i: J(deploy[best_dep], i) - h1["test"][i] for i in test_ids}, bg_of, 1.0))
    if O: gates["G3b_frac_oracle_read_then_det"] = float(np.mean([O[i]["O1_det_after_read"] for i in test_ids]))
    # G4
    if O: gates["G4a"] = dict(compare="O1 - O2", **boot({i: O[i]["O1"] - O[i]["O2"] for i in test_ids}, bg_of, 0.5))
    myo = {k: pols[k] for k in ("B4", "B5") if k in pols}; nonmyo = {k: pols[k] for k in pols if k == "B6" or k.startswith("RL_")}
    if myo and nonmyo:
        bm = max(myo, key=lambda k: myo[k]["val"]); bn = max(nonmyo, key=lambda k: nonmyo[k]["val"])
        gates["G4b"] = dict(compare="%s - %s" % (bn, bm), **boot({i: J(nonmyo[bn], i) - J(myo[bm], i) for i in test_ids}, bg_of, 0.5))
        def firsts(p, i):
            if "first" in p: return p["first"][i]
            return [p["test"][i]["hist"][0]]
        gates["G4c_first_action_differs"] = float(np.mean([np.mean([fa != fb for fa in firsts(nonmyo[bn], i) for fb in firsts(myo[bm], i)]) for i in test_ids]))
    # G5
    if best_rl:
        gates["G5"] = dict(compare="%s - %s" % (best_rl, best_nonrl), **boot({i: J(pols[best_rl], i) - J(nonrl[best_nonrl], i) for i in test_ids}, bg_of, 0.5))
    # Holm
    keys = [k for k in ("G1", "G2", "G3a", "G4a", "G4b", "G5") if k in gates]
    main_keys = [k for k in ("G1", "G2", "G3a", "G4b", "G5") if k in gates]
    ps = sorted((gates[k]["p_le0"], k) for k in main_keys); m = len(ps)
    for r, (p, k) in enumerate(ps):
        gates[k]["p_holm"] = min(1.0, max(pp * (m - j) for j, (pp, kk) in enumerate(ps[:r + 1])))
    out["gates"] = gates
    json.dump(out, open(R + "/results/GATES.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str)[:6000])

if __name__ == "__main__":
    main()
