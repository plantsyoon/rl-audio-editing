# -*- coding: utf-8 -*-
"""신탁 O1 (완전 탐색 DP), O2 (greedy-oracle), O3 (lookahead-2 oracle). 정답 미래를 쓰므로 배포 불가 — 상한·진단 전용.
usage: python oracle_all.py --part=i/n   -> results/oracle/part<i>.jsonl"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import active_env as A, env_core as E

CONFIGS = [dict(H=h, lam=1.0) for h in (1, 2, 3, 4, 5)] + [dict(H=4, lam=0.25), dict(H=4, lam=4.0)]


def greedy_oracle(env, inst, depth=1):
    s = env.reset(inst); ret = 0.0
    while not env.done:
        q0 = inst.quality(env.L); m = env.mask(); m[E.UNDO] = False
        best_a, best_v = E.STOP, 0.0
        st = env.clone_state()
        for a in np.flatnonzero(m):
            a = int(a)
            if a == E.STOP: continue
            env.step(a); v = inst.quality(env.L) - q0 - env.lam * E.action_cost(a)
            if depth == 2 and not env.done:
                st2 = env.clone_state(); m2 = env.mask(); m2[E.UNDO] = False; add = 0.0
                for b in np.flatnonzero(m2):
                    b = int(b)
                    if b == E.STOP: continue
                    env.step(b); add = max(add, inst.quality(env.L) - inst.quality(st2[0]) - env.lam * E.action_cost(b)); env.set_state(st2)
                v += add
            env.set_state(st)
            if v > best_v + 1e-12: best_v, best_a = v, a
        _, r, _ = env.step(best_a); ret += r
    inf = env.info(); inf["J"] = ret; return inf


def main():
    part = [s for s in sys.argv if s.startswith("--part=")]
    pi, pn = (map(int, part[0][7:].split("/")) if part else (0, 1))
    sp = [x for x in sys.argv if x.startswith("--splits=")]; splits = (sp[0][9:] if sp else "train,val").split(",")
    insts = [i for i in A.load_insts() if i.split in splits][pi::pn]
    od = A.R + "/results/oracle"; os.makedirs(od, exist_ok=True)
    with open(od + "/part%d%s.jsonl" % (pi, "" if splits != ["test"] else "_test"), "w") as f:
        for inst in insts:
            for cfg in CONFIGS:
                env = A.Env(H=cfg["H"], lam=cfg["lam"]); t0 = time.time()
                v, seq, memo = A.oracle_dp(env, inst)
                # 최적 경로를 다시 실행해 정보 확인
                env.reset(inst); ret = 0.0
                for a in seq:
                    if env.done: break
                    _, r, _ = env.step(a); ret += r
                if not env.done: _, r, _ = env.step(E.STOP); ret += r
                inf = env.info()
                det_after_read = any(E.DET0 <= a < E.BLIND0 for a in seq)
                rec = dict(iid=inst.iid, split=inst.split, task=inst.task, bg=inst.bg, H=cfg["H"], lam=cfg["lam"], O1=round(v, 4), O1_replay=round(ret, 4),
                           O1_seq=seq, O1_Q=inf["Q"], O1_reads=inf["reads"], O1_det_after_read=det_after_read, n_memo=len(memo), sec=round(time.time() - t0, 2))
                if cfg["H"] <= 4:
                    g1 = greedy_oracle(env, inst, 1); g2 = greedy_oracle(env, inst, 2)
                    rec.update(O2=round(g1["J"], 4), O2_hist=g1["hist"], O3=round(g2["J"], 4), O3_hist=g2["hist"])
                f.write(json.dumps(rec) + "\n"); f.flush()
            print(inst.iid, flush=True)


if __name__ == "__main__":
    main()
