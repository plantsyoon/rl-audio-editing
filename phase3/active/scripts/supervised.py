# -*- coding: utf-8 -*-
"""지도 학습 기준선 B4 Immediate Greedy, B5 Greedy VOI, B6 Supervised action-value (신탁 Q 회귀), B7 whole-path, B8 LinUCB.
학습은 train 인스턴스만, 하이퍼파라미터 선택은 val. 정책은 배포 가능한 관측 특징 + 행동 one-hot 만 본다.
usage: python supervised.py --H 4 --lam 1.0 [--tag main]  -> results/supervised/<tag>.json (+ 에피소드별 jsonl)"""
import argparse, json, os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import active_env as A, env_core as E, policies as PL


def oracle_value_fn(env, inst, memo):
    """현재 env 상태에서의 신탁 최적 가치 (정답 미래). memo 는 인스턴스별로 공유."""
    def key():
        od = tuple(None if x is None else tuple((it["start"], it["end"]) for it in x[:3]) for x in env.obs_det)
        return (env.t, env.L.tobytes(), od, env.desc is not None, round(env.cost, 3))
    def V():
        k = key()
        if k in memo: return memo[k]
        best = inst.quality(env.L)
        if env.t < env.H and not env.done:
            m = env.mask(); m[E.UNDO] = False; m[E.STOP] = False; st = env.clone_state()
            for a in np.flatnonzero(m):
                env.step(int(a)); v = inst.quality(env.L) if env.done else V(); v -= env.lam * E.action_cost(int(a))
                best = max(best, v); env.set_state(st)
        memo[k] = best; return best
    return V


def featurize(s, a):
    x = np.zeros(A.OBS_DIM + E.NA, np.float32); x[:A.OBS_DIM] = s; x[A.OBS_DIM + a] = 1.0; return x


def collect(env, insts, rng, n_rollouts=6, eps=0.5):
    """행동 정책: 템플릿 하나 + ε 무작위. 방문 상태마다 모든 유효 행동의 표적 3종을 계산."""
    T = list(PL.template_library().values())
    X, y4, y5, y6 = [], [], [], []
    for inst in insts:
        memo = {}
        for r in range(n_rollouts):
            pol = T[rng.integers(len(T))]; s = env.reset(inst)
            while not env.done:
                st = env.clone_state(); q0 = inst.quality(env.L); m = env.mask()
                for a in np.flatnonzero(m):
                    a = int(a); env.set_state(st)
                    _, rr, done = env.step(a)
                    dq = inst.quality(env.L) - q0
                    if E.is_read(a) and not done:          # VOI 표적: 읽은 뒤 최선 1단계 편집의 즉시 변화
                        st2 = env.clone_state(); best = 0.0; m2 = env.mask()
                        for b in np.flatnonzero(m2):
                            b = int(b)
                            if not E.is_edit(b): continue
                            env.step(b); best = max(best, inst.quality(env.L) - q0); env.set_state(st2)
                        v5 = best
                    else:
                        v5 = dq
                    v6 = (inst.quality(env.L) if done else oracle_value_fn(env, inst, memo)()) - env.lam * E.action_cost(a)
                    if a == E.STOP: v6 = q0
                    X.append(featurize(s, a)); y4.append(dq); y5.append(v5); y6.append(v6)
                env.set_state(st)
                a = int(rng.choice(np.flatnonzero(m))) if rng.random() < eps else pol(env, s)
                s, _, _ = env.step(a)
    return np.array(X), np.array(y4), np.array(y5), np.array(y6)


def greedy_from(model, kind, lam):
    def pi(env, s):
        m = env.mask(); acts = np.flatnonzero(m)
        Xa = np.stack([featurize(s, int(a)) for a in acts]); p = model.predict(Xa)
        if kind in ("B4", "B5"):
            val = p - lam * np.array([E.action_cost(int(a)) for a in acts]); val[acts == E.STOP] = 0.0
        else:
            val = p
        return int(acts[int(np.argmax(val))])
    return pi


def evaluate(env, insts, pol):
    return [A.run_policy(env, i, pol) for i in insts]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--H", type=int, default=4); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--tag", default="main"); ap.add_argument("--allow_read", type=int, default=1); ap.add_argument("--read_feat", type=int, default=1)
    ap.add_argument("--budget_feat", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    env = A.Env(H=a.H, lam=a.lam, allow_read=bool(a.allow_read), read_feat=bool(a.read_feat), budget_feat=bool(a.budget_feat))
    tr, va = A.load_insts("train"), A.load_insts("val")
    rng = np.random.default_rng(a.seed)
    X, y4, y5, y6 = collect(env, tr, rng)
    out = dict(cfg=vars(a), n_rows=len(X), collect_sec=round(time.time() - t0, 1), models={})
    od = A.R + "/results/supervised"; os.makedirs(od, exist_ok=True)
    for kind, y in (("B4", y4), ("B5", y5), ("B6", y6)):
        best = None
        for lr in (0.05, 0.1):
            for leaf in (20, 50):
                mdl = HistGradientBoostingRegressor(learning_rate=lr, max_leaf_nodes=31, min_samples_leaf=leaf, max_iter=300, random_state=a.seed).fit(X, y)
                vj = float(np.mean([r["J"] for r in evaluate(env, va, greedy_from(mdl, kind, a.lam))]))
                if best is None or vj > best[0]: best = (vj, lr, leaf, mdl)
        res = evaluate(env, va, greedy_from(best[3], kind, a.lam))      # test 는 FREEZE 뒤 final_eval.py 에서만
        out["models"][kind] = dict(val_J=best[0], lr=best[1], leaf=best[2])
        with open(od + "/%s_%s.jsonl" % (a.tag, kind), "w") as f:
            for r in res: f.write(json.dumps(r) + "\n")
        pickle.dump(best[3], open(od + "/%s_%s.pkl" % (a.tag, kind), "wb"))
        print(kind, out["models"][kind], flush=True)
    # B7 whole-path / B8 LinUCB: 템플릿 선택 (초기 관측 -> 템플릿)
    T = PL.template_library(); names = list(T)
    def tmpl_J(insts):
        return np.array([[A.run_policy(env, i, T[n])["J"] for n in names] for i in insts])
    Jtr, Jva = tmpl_J(tr), tmpl_J(va); Jte_res = None
    S0 = lambda insts: np.stack([env.reset(i) for i in insts])
    Xtr, Xva = S0(tr), S0(va)
    # B7: 템플릿별 J 회귀 (다중 출력을 템플릿마다 하나씩) -> argmax
    regs = [HistGradientBoostingRegressor(max_iter=200, random_state=a.seed).fit(Xtr, Jtr[:, k]) for k in range(len(names))]
    pick = lambda X: np.argmax(np.stack([r.predict(X) for r in regs], 1), 1)
    res7 = [A.run_policy(env, i, T[names[k]]) for i, k in zip(va, pick(Xva))]
    out["models"]["B7"] = dict(val_J=float(np.mean([r["J"] for r in res7])))
    pickle.dump(dict(names=names, regs=regs), open(od + "/%s_B7.pkl" % a.tag, "wb"))
    # B8: LinUCB (α 격자, train 을 3 epoch 온라인, 평가는 greedy)
    def linucb(alpha):
        d = Xtr.shape[1] + 1; Am = [np.eye(d) for _ in names]; bm = [np.zeros(d) for _ in names]; r_ = np.random.default_rng(a.seed)
        for ep in range(3):
            for i in r_.permutation(len(tr)):
                x = np.append(Xtr[i], 1.0)
                sc = [x @ np.linalg.solve(Am[k], bm[k]) + alpha * np.sqrt(x @ np.linalg.solve(Am[k], x)) for k in range(len(names))]
                k = int(np.argmax(sc)); Am[k] += np.outer(x, x); bm[k] += Jtr[i, k] * x
        th = [np.linalg.solve(Am[k], bm[k]) for k in range(len(names))]
        f = lambda X: np.argmax(np.stack([np.c_[X, np.ones(len(X))] @ t for t in th], 1), 1); f.th = th; return f
    best8 = max(((float(np.mean(Jva[np.arange(len(va)), linucb(al)(Xva)])), al) for al in (0.1, 0.5, 1.0)))
    p8 = linucb(best8[1]); res8 = [A.run_policy(env, i, T[names[k]]) for i, k in zip(va, p8(Xva))]
    out["models"]["B8"] = dict(val_J=best8[0], alpha=best8[1])
    pickle.dump(dict(names=names, th=p8.th), open(od + "/%s_B8.pkl" % a.tag, "wb"))
    for kind, res in (("B7", res7), ("B8", res8)):
        with open(od + "/%s_%s.jsonl" % (a.tag, kind), "w") as f:
            for r in res: f.write(json.dumps(r) + "\n")
    out["sec"] = round(time.time() - t0, 1)
    json.dump(out, open(od + "/%s.json" % a.tag, "w"), indent=1)
    print(json.dumps(out["models"]), flush=True)


if __name__ == "__main__":
    main()
