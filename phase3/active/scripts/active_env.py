# -*- coding: utf-8 -*-
"""Budgeted Active Audio Editing — 실행 환경 (학습 venv). 빌드된 data/inst/<iid>.npz 와 data/instances.jsonl 만 쓴다.
관측 = 배포 가능한 것만 (지시문 유형, 현재 레벨, 원본 RMS, 받은 Read 결과, stale, 예산). GT 는 종료 품질에만."""
import json, os
import numpy as np
import env_core as E

R = os.path.expanduser("~/aecrl/phase3/active")
TASK_OBS = {"remove": 0, "absent": 0, "lower": 1, "compound": 2}   # absent 는 관측상 remove 와 같다
OBS_DIM = 3 + 20 + 20 + 20 + 20 + 2 + 2 + 2 + 2 + 1 + 1


class Inst:
    __slots__ = ("meta", "det", "desc", "S", "rms0", "task", "iid", "split", "bg", "_q", "_d")

    def __init__(self, meta):
        z = np.load(R + "/data/inst/%s.npz" % meta["iid"])
        self.meta = meta; self.iid = meta["iid"]; self.task = meta["task"]; self.split = meta["split"]; self.bg = meta["bg"]
        self.det = z["det"].astype(np.float64); self.desc = z["desc"].astype(np.float64)
        self.S = dict(full=z["full"], ramp=z["ramp"], E=z["E"], base=float(z["base"]), gg=float(z["gg"]))
        self.rms0 = z["rms0"].astype(np.float64); self._q = {}; self._d = {}

    def quality(self, L):
        k = L.tobytes()
        if k not in self._q: self._q[k] = E.quality_fast(self.S, L)
        return self._q[k]

    def detect(self, L, qi):
        k = (L.tobytes(), qi)
        if k not in self._d:
            rel = np.array([self.det[w, E.window_key(L, w), qi] for w in range(E.NW)])
            self._d[k] = E.detect_from_rel(rel)
        return self._d[k]

    def describe_q(self, L):
        k = (L.tobytes(), "d")
        if k not in self._d:
            best = np.max(np.stack([self.desc[w, E.window_key(L, w)] for w in range(E.NW)]), 0)
            self._d[k] = float(best[-1])            # 질문(질의 A) 의 점수 (clap_describe 의 qa)
        return self._d[k]


def load_insts(split=None):
    out = []
    for l in open(R + "/data/instances.jsonl"):
        m = json.loads(l)
        if (split is None or m["split"] == split) and os.path.exists(R + "/data/inst/%s.npz" % m["iid"]):
            out.append(Inst(m))
    return out


class Env:
    def __init__(self, H=4, lam=1.0, cmax=4.5, allow_read=True, allow_desc=True, budget_feat=True, read_feat=True):
        self.H, self.lam, self.cmax = H, lam, cmax
        self.allow_read, self.allow_desc, self.budget_feat, self.read_feat = allow_read, allow_desc, budget_feat, read_feat

    # ---- 상태 ----
    def reset(self, inst):
        self.inst = inst; self.L = np.zeros(E.NH, np.int64); self.t = 0; self.cost = 0.0
        self.obs_det = [None, None]; self.stale = [0, 0]; self.desc = None; self.stack = []; self.done = False
        self.hist = []; self.n_read = {0: 0, 1: 0, 2: 0}
        return self.observe()

    def clone_state(self):
        return (self.L.copy(), self.t, self.cost, list(self.obs_det), list(self.stale), self.desc, [s.copy() for s in self.stack],
                self.done, list(self.hist), dict(self.n_read))

    def set_state(self, st):
        (L, self.t, self.cost, od, sl, self.desc, stk, self.done, h, nr) = st
        self.L = L.copy(); self.obs_det = list(od); self.stale = list(sl); self.stack = [s.copy() for s in stk]; self.hist = list(h); self.n_read = dict(nr)

    def mask(self):
        m = np.zeros(E.NA, bool)
        if self.done: return m
        comp = self.inst.task == "compound"
        if self.allow_read:
            if self.cost + E.COST_S["read_detect"] <= self.cmax + 1e-9:
                m[E.READ_A] = True; m[E.READ_B] = comp
            if self.allow_desc and self.cost + E.COST_S["read_describe"] <= self.cmax + 1e-9: m[E.READ_DESC] = True
        for q in (0, 1):
            it = self.obs_det[q]
            if it is None or (q == 1 and not comp): continue
            for j in range(min(3, len(it))):
                m[E.DET0 + q * 6 + j * 2 + 0] = m[E.DET0 + q * 6 + j * 2 + 1] = True
        m[E.BLIND0:E.GLOBAL_VOL + 1] = True
        m[E.UNDO] = len(self.stack) > 0
        m[E.STOP] = True
        return m

    def edit_target(self, a):
        """편집 행동 -> (반칸 목록, 도구)."""
        if E.DET0 <= a < E.BLIND0:
            r = a - E.DET0; q, j, tool = r // 6, (r % 6) // 2, r % 2
            return E.item_hcs(self.obs_det[q][j]), tool
        if E.BLIND0 <= a < E.GLOBAL_VOL:
            r = a - E.BLIND0; c, tool = r // 2, r % 2
            return [2 * c, 2 * c + 1], tool
        return list(range(E.NH)), E.VOL

    def step(self, a):
        assert not self.done
        c = E.action_cost(a); self.cost += c; r = -self.lam * c; self.t += 1; self.hist.append(a)
        if a in (E.READ_A, E.READ_B):
            q = a - E.READ_A; self.obs_det[q] = self.inst.detect(self.L, q); self.stale[q] = 0; self.n_read[q] += 1
        elif a == E.READ_DESC:
            self.desc = self.inst.describe_q(self.L); self.n_read[2] += 1
        elif a == E.UNDO:
            self.L = self.stack.pop()
        elif a == E.STOP:
            self.done = True
        else:
            hcs, tool = self.edit_target(a)
            self.stack.append(self.L.copy()); self.L = E.apply_level(self.L, hcs, tool)
            self.stale = [s + 1 for s in self.stale]
        if not self.done and self.t >= self.H: self.done = True
        if self.done: r += self.inst.quality(self.L)
        return self.observe(), r, self.done

    def observe(self):
        o = np.zeros(OBS_DIM, np.float32); i = 0
        o[TASK_OBS[self.inst.task]] = 1; i = 3
        o[i:i + 20] = self.L / 3.0; i += 20
        r0 = self.inst.rms0; o[i:i + 20] = (r0 - np.median(r0)) / 10.0; i += 20
        for q in (0, 1):
            it = self.obs_det[q] if self.read_feat else None
            if it:
                for rank, x in enumerate(it[:3]):
                    for h in E.item_hcs(x): o[i + h] = max(o[i + h], x["score"] * 5 + (3 - rank) * 0.1)
            i += 20
        rf = self.read_feat
        o[i] = float(rf and self.obs_det[0] is not None); o[i + 1] = float(rf and self.obs_det[1] is not None); i += 2
        o[i] = min(self.stale[0], 3) / 3.0 if rf else 0; o[i + 1] = min(self.stale[1], 3) / 3.0 if rf else 0; i += 2
        o[i] = len(self.obs_det[0] or []) / 3.0 if rf else 0; o[i + 1] = len(self.obs_det[1] or []) / 3.0 if rf else 0; i += 2
        o[i] = float(rf and self.desc is not None); o[i + 1] = (self.desc or 0.0) * 5 if rf else 0; i += 2
        if self.budget_feat:
            o[i] = (self.H - self.t) / self.H; o[i + 1] = max(0.0, self.cmax - self.cost) / self.cmax
        return o

    def info(self):
        return dict(Q=self.inst.quality(self.L), cost=self.cost, reads=dict(self.n_read), len=self.t, hist=list(self.hist),
                    n_edit=sum(1 for a in self.hist if E.is_edit(a)))


def run_policy(env, inst, policy):
    s = env.reset(inst); ret = 0.0
    while not env.done:
        a = policy(env, s); s, r, d = env.step(a); ret += r
    inf = env.info(); inf["J"] = ret; inf["iid"] = inst.iid; inf["task"] = inst.task; inf["bg"] = inst.bg
    return inf


# ---------------- 신탁 DP (정답 미래 사용; 배포 불가) ----------------
def oracle_dp(env, inst, edits_only_useful=True):
    """메모이즈 완전 탐색. UNDO 는 신탁에게 쓸모가 없으므로 제외 (같은 효과를 그 편집을 안 하는 것으로 얻는다).
    반환: (최적 리턴, 최적 행동열, memo)."""
    env.reset(inst); memo = {}

    def key():
        od = tuple(None if x is None else tuple((it["start"], it["end"]) for it in x[:3]) for x in env.obs_det)
        return (env.t, env.L.tobytes(), od, env.desc is not None, round(env.cost, 3))

    def V():
        k = key()
        if k in memo: return memo[k]
        stop_v = inst.quality(env.L)
        best = (stop_v, [E.STOP])
        if env.t < env.H:
            m = env.mask(); m[E.UNDO] = False; m[E.STOP] = False
            st = env.clone_state()
            for a in np.flatnonzero(m):
                c = E.action_cost(a)
                env.step(int(a))
                if env.done: v, seq = inst.quality(env.L), []
                else: v, seq = V()
                v = v - env.lam * c
                if v > best[0] + 1e-12: best = (v, [int(a)] + seq)
                env.set_state(st)
        memo[k] = best
        return best

    v, seq = V()
    return v, seq, memo
