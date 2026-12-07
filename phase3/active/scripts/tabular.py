# -*- coding: utf-8 -*-
"""R0: 작은 결정적 버전에서 표 기반 Q-learning 을 정확한 관측-이력 DP 와 비교 (구현 검증, PREREG §1).
버전: train 인스턴스 60개 (remove·absent), H = 3, 행동 {DETECT(A), A 항목 1–3 MUTE, 1 s 칸 MUTE ×10, STOP}, λ = 1.
상태 = 관측 이력 (행동, 그 행동의 관측) 튜플 — 인스턴스를 구별하는 것은 Read 결과뿐이다."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import active_env as A, env_core as E

ACTS = [E.READ_A, E.DET0 + 0, E.DET0 + 2, E.DET0 + 4] + [E.BLIND0 + 2 * c for c in range(10)] + [E.STOP]


def obs_key(env, a):
    if a == E.READ_A: return (a, tuple((it["start"], it["end"]) for it in (env.obs_det[0] or [])[:3]))
    return (a,)


def valid(env):
    m = env.mask(); return [a for a in ACTS if m[a]]


def dp(insts, env, H):
    """정확한 이력 DP: V(h, 인스턴스 집합) = max_a mean_i [r_i + V(h', 그룹)] (관측으로 그룹이 갈린다)."""
    def solve(states):   # states: [(inst, env_state)]
        best = (-1e9, None)
        st0 = states[0][1]; env.set_state(st0); env.inst = states[0][0]; acts = valid(env)
        for a in acts:
            groups = {}; tot = 0.0
            for inst, st in states:
                env.inst = inst; env.set_state(st); _, r, d = env.step(a)
                k = obs_key(env, a)
                if d: tot += r
                else: groups.setdefault(k, []).append((inst, env.clone_state(), r))
            for k, g in groups.items():
                tot += sum(x[2] for x in g) + len(g) * solve([(x[0], x[1]) for x in g])[0]
            v = tot / len(states)
            if v > best[0]: best = (v, a)
        return best
    init = []
    for inst in insts: env.reset(inst); init.append((inst, env.clone_state()))
    return solve(init)


def qlearn(insts, env, episodes=200000, seed=0, alpha=0.1, sched="const", eps_fixed=None):
    """sched='const': α 고정. sched='count': α = 1/N(h,a)^0.6 (확률적 전이의 표본 평균에 수렴; Robbins–Monro 조건)."""
    rng = np.random.default_rng(seed); Q = {}; N = {}
    for ep in range(episodes):
        eps = eps_fixed if eps_fixed is not None else max(0.05, 1 - ep / (episodes * 0.6)); inst = insts[rng.integers(len(insts))]; env.reset(inst); h = ()
        while not env.done:
            acts = valid(env); qs = Q.setdefault(h, {})
            a = int(rng.choice(acts)) if rng.random() < eps else max(acts, key=lambda x: qs.get(x, 0.0))
            _, r, d = env.step(a); h2 = h + (obs_key(env, a),)
            if d: target = r
            else:
                acts2 = valid(env); q2 = Q.setdefault(h2, {}); target = r + max(q2.get(x, 0.0) for x in acts2)
            if sched == "count":
                n = N[(h, a)] = N.get((h, a), 0) + 1; al = 1.0 / n ** 0.6
            else:
                al = alpha
            qs[a] = qs.get(a, 0.0) + al * (target - qs.get(a, 0.0)); h = h2
    return Q


def eval_q(Q, insts, env):
    J = []
    for inst in insts:
        env.reset(inst); h = (); ret = 0.0
        while not env.done:
            acts = valid(env); qs = Q.get(h, {}); a = max(acts, key=lambda x: qs.get(x, -1e9 if x not in qs else qs[x]))
            _, r, _ = env.step(a); ret += r; h = h + (obs_key(env, a),)
        J.append(ret)
    return float(np.mean(J))


if __name__ == "__main__":
    t0 = time.time()
    tr = [i for i in A.load_insts("train") if i.task in ("remove", "absent")][:60]
    env = A.Env(H=3, lam=1.0)
    v, a0 = dp(tr, env, 3); t1 = time.time()
    out = dict(n=len(tr), dp_J=v, dp_first_action=int(a0), dp_sec=round(t1 - t0, 1), runs=[])
    EP = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    SCHED = sys.argv[3] if len(sys.argv) > 3 else "const"; EPSF = float(sys.argv[4]) if len(sys.argv) > 4 else None
    out["sched"] = SCHED; out["eps_fixed"] = EPSF
    SEEDS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
    out["episodes"] = EP
    for seed in SEEDS:
        Q = qlearn(tr, env, episodes=EP, seed=seed, sched=SCHED, eps_fixed=EPSF); j = eval_q(Q, tr, env)
        out["runs"].append(dict(seed=seed, q_J=j, gap=v - j, n_states=len(Q)))
        print(out["runs"][-1], flush=True)
    out["pass"] = all(abs(r["gap"]) <= 0.1 for r in out["runs"])
    json.dump(out, open(A.R + "/results/R0_tabular_ep%d_s%s_%s%s.json" % (EP, "-".join(map(str, SEEDS)), SCHED, "" if EPSF is None else "_eps%g" % EPSF), "w"), indent=1); print(json.dumps(out))
