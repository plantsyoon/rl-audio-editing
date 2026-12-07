# -*- coding: utf-8 -*-
"""비-RL 기준선 B0–B3, 템플릿 라이브러리 (B7/B8 이 고르는 대상). PREREG_EXPERIMENTS §1."""
import numpy as np
import env_core as E


def tool_for(task, q=0):
    if task == "compound": return E.MUTE if q == 0 else E.VOL
    return E.VOL if task == "lower" else E.MUTE      # remove / absent(관측상 remove)


def random_policy(seed=0):
    rng = np.random.default_rng(seed)
    def pi(env, s):
        return int(rng.choice(np.flatnonzero(env.mask())))
    return pi


def noread_energy(delta, m, tool_mode):
    """원본 RMS 가 1 s 칸 중앙값보다 delta dB 넘는 칸 상위 m 개를 편집. tool_mode: 'task' (과제별) | 'mute' | 'vol'. delta=None 이면 STOP, 'global' 이면 전역 VOL."""
    def pi(env, s):
        if delta is None: return E.STOP
        if delta == "global": return E.GLOBAL_VOL if env.t == 0 else E.STOP
        if not hasattr(env, "_plan") or env._plan_iid != (env.inst.iid, id(pi)):
            r = env.inst.rms0.reshape(10, 2); cell = 10 * np.log10(np.mean(10 ** (r / 10), 1) + 1e-12)
            ex = cell - np.median(cell); order = [c for c in np.argsort(-ex) if ex[c] > delta][:m]
            tool = tool_for(env.inst.task) if tool_mode == "task" else (E.MUTE if tool_mode == "mute" else E.VOL)
            env._plan = [E.BLIND0 + 2 * int(c) + tool for c in order]; env._plan_iid = (env.inst.iid, id(pi))
        k = sum(1 for a in env.hist if E.is_edit(a))
        return env._plan[k] if k < len(env._plan) else E.STOP
    return pi


def always_read(n, tau, with_desc=False):
    """첫 단계 DETECT(A) (compound 면 DETECT(B)), (B3 이면 DESCRIBE), 그다음 상위 n 항목 (점수 ≥ tau) 편집, STOP."""
    def pi(env, s):
        comp = env.inst.task == "compound"; m = env.mask()
        reads = [E.READ_A] + ([E.READ_DESC] if with_desc else []) + ([E.READ_B] if comp else [])
        for ra in reads:
            if ra not in env.hist:
                return ra if m[ra] else E.STOP
        for q in ([0, 1] if comp else [0]):
            it = env.obs_det[q] or []
            for j in range(min(n, len(it))):
                if it[j]["score"] < tau: continue
                a = E.DET0 + q * 6 + j * 2 + tool_for(env.inst.task, q)
                if a not in env.hist and m[a]: return a
        return E.STOP
    return pi


def template_library():
    T = {"stop": noread_energy(None, 0, "task"), "global": noread_energy("global", 0, "task")}
    for d in (0, 3, 6, 9):
        for mm in (1, 2, 3):
            for tm in ("task", "mute", "vol"):
                T["blind_d%d_m%d_%s" % (d, mm, tm)] = noread_energy(d, mm, tm)
    for n in (1, 2, 3):
        for tau in (0.05, 0.08, 0.12):
            T["read_n%d_t%.2f" % (n, tau)] = always_read(n, tau)
            T["readdesc_n%d_t%.2f" % (n, tau)] = always_read(n, tau, with_desc=True)
    return T
