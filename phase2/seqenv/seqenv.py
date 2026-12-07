# -*- coding: utf-8 -*-
"""SeqEditEnv: real sequential audio-editing environment (SEQUENTIAL_MDP_V2.md). CPU side (~/aecrl/.venv).

Actions (index): 0 INITIAL_EDIT (t=0 only), 1 REPAIR (targeted: router final-check repair from x_1),
                 2 REROUTE (route(x_t, q) again), 3 RETRY (re-sample the last edit from x_{t-1}, other seed),
                 4 UNDO (x_t <- x_{t-1}), 5 STOP.
Offline mode: transitions come ONLY from a cache of really executed transitions (pilot runs); a (state, action)
pair not in the cache raises KeyError (never synthesised). Online mode: calls route_worker.py (router venv) via
subprocess and appends the new transition to the cache.
Reward on STOP: decomposed judge reward of the submitted audio (score table filled by the judge stage), minus
mu * tool minutes for every executed edit action.
"""
import hashlib
import json
import os
import subprocess

import numpy as np
from scipy.io import wavfile

ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")
ACTIONS = ["INITIAL_EDIT", "REPAIR", "REROUTE", "RETRY", "UNDO", "STOP"]
A = {n: i for i, n in enumerate(ACTIONS)}


def md5f(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _mono(p):
    sr, y = wavfile.read(p)
    y = np.asarray(y)
    if y.dtype.kind == "i":
        y = y.astype(np.float64) / np.iinfo(y.dtype).max
    y = y.astype(np.float64)
    return sr, (y.mean(1) if y.ndim > 1 else y), y


def audio_feats(p):
    sr, m, _ = _mono(p)
    if len(m) == 0:
        return np.zeros(9)
    rms = np.sqrt(np.mean(m ** 2) + 1e-12)
    fr = 1024; n = max(1, len(m) // fr)
    F = np.abs(np.fft.rfft(m[: n * fr].reshape(n, fr) * np.hanning(fr), axis=1)) + 1e-9
    f = np.fft.rfftfreq(fr, 1 / sr)
    cen = (F * f).sum(1) / F.sum(1); bw = np.sqrt((F * (f - cen[:, None]) ** 2).sum(1) / F.sum(1))
    flat = np.exp(np.log(F).mean(1)) / F.mean(1)
    fe = np.sqrt((m[: n * fr].reshape(n, fr) ** 2).mean(1))
    return np.array([len(m) / sr, 20 * np.log10(rms), 20 * np.log10(np.abs(m).max() + 1e-12), cen.mean() / 1000, bw.mean() / 1000,
                     flat.mean(), float((fe < 1e-3).mean()), float((np.diff(np.sign(m)) != 0).mean()), float(np.log1p(n))])


def change_feats(p0, p1):
    sr0, m0, y0 = _mono(p0); sr1, m1, y1 = _mono(p1)
    k = min(len(m0), len(m1))
    if k == 0 or sr0 != sr1:
        return np.array([len(m1) / max(len(m0), 1), 0, 0, 1, 0])
    eq = float((m0[:k] == m1[:k]).mean())
    d = m1[:k] - m0[:k]
    fr = 1024; n = max(1, k // fr)
    ch = float((np.sqrt((d[: n * fr].reshape(n, fr) ** 2).mean(1)) > 1e-4).mean())
    return np.array([len(m1) / len(m0), 20 * np.log10(np.sqrt(np.mean(m1 ** 2) + 1e-12) / np.sqrt(np.mean(m0 ** 2) + 1e-12)),
                     eq, ch, 20 * np.log10(np.sqrt(np.mean(d ** 2)) + 1e-9)])


def trace_feats(tr):
    if not tr:
        return np.zeros(8)
    st = tr.get("steps", [])
    ed = [s for s in st if s.get("stage") == "tool" and s.get("output")]
    fc = tr.get("final_check") or {}
    return np.array([len(ed), sum(1 for s in st if s.get("stage") == "tool" and s.get("error")), float(bool(tr.get("error"))),
                     float(bool(tr.get("fallback_used"))), float(bool(tr.get("budget_hit"))), len(tr.get("nochange_guard") or []),
                     float(bool(tr.get("edit_cap_block"))), float(bool(fc.get("answers")))])


class SeqEditEnv:
    def __init__(self, clips, x0_of, cache, scores, B=2, mu=0.0, online=False, worker_cmd=None):
        """clips: list of clip ids; x0_of: {clip: original wav}; cache: {(clip, md5_in, action): rec};
        scores: {md5_out: R} decomposed judge reward of an audio for its clip (identity included)."""
        self.clips, self.x0_of, self.cache, self.scores = list(clips), x0_of, cache, scores
        self.B, self.mu, self.online, self.worker_cmd = B, mu, online, worker_cmd
        self.n_actions = len(ACTIONS)
        self.rng = None                      # set np.random.RandomState(seed) to sample among real realisations

    def reset(self, clip):
        self.clip = clip
        self.hist = [self.x0_of[clip]]; self.md5 = [md5f(self.x0_of[clip])]
        self.acts, self.cost, self.b, self.t, self.last_trace = [], 0.0, self.B, 0, None
        return self.obs()

    def obs(self):
        x0, xt = self.hist[0], self.hist[-1]
        return dict(clip=self.clip, f0=audio_feats(x0), ft=audio_feats(xt), dchg=change_feats(x0, xt),
                    trace=trace_feats(self.last_trace), hist=list(self.acts), t=self.t, b=self.b, cost=self.cost)

    def action_mask(self):
        m = np.zeros(self.n_actions, bool)
        m[A["STOP"]] = True
        if self.b > 0:
            if self.t == 0:
                m[A["INITIAL_EDIT"]] = True
            else:
                m[A["REPAIR"]] = True
                m[A["REROUTE"]] = True
                m[A["RETRY"]] = True
        m[A["UNDO"]] = len(self.hist) > 1
        return m

    def _transition(self, act):
        key_state = self.md5[-2] if act == "RETRY" else self.md5[-1]
        key = (self.clip, key_state, act)
        if key not in self.cache:
            if not self.online:
                raise KeyError("transition not executed in the real env: %s" % (key,))
            self.cache[key] = self._run_online(act)
        rec = self.cache[key]
        if isinstance(rec, list):            # several REAL realisations of the same (state, action): pick one
            rec = rec[self.rng.randint(len(rec))] if getattr(self, "rng", None) is not None else rec[0]
        return rec

    def _run_online(self, act):
        raise NotImplementedError("online execution goes through pilot_driver.py / route_worker.py job files")

    def step(self, a):
        act = ACTIONS[a]
        assert self.action_mask()[a], act
        if act == "STOP":
            r = self.scores[(self.clip, self.md5[-1])] - self.mu * self.cost
            return self.obs(), r, True, dict(submitted=self.hist[-1])
        if act == "UNDO":
            self.hist.pop(); self.md5.pop(); self.acts.append(act); self.t += 1
            return self.obs(), 0.0, False, {}
        rec = self._transition(act)
        if act == "RETRY":
            self.hist.pop(); self.md5.pop()
        self.hist.append(rec["output"]); self.md5.append(rec["md5_out"])
        self.cost += rec["tool_min"]; self.b -= 1; self.t += 1; self.acts.append(act)
        self.last_trace = json.load(open(rec["trace"])) if rec.get("trace") and os.path.exists(rec["trace"]) else None
        return self.obs(), 0.0, False, dict(rec=rec)


def load_cache(pilot_dir=os.path.join(ROOT, "pilot")):
    """Build the offline cache from pilot results: {(clip, md5_in, action): rec}."""
    cache = {}
    for f in ("A", "B", "C", "R"):
        p = os.path.join(pilot_dir, "runs", f, "results.jsonl")
        if not os.path.exists(p):
            continue
        act = {"A": "INITIAL_EDIT", "B": "REPAIR", "C": "REROUTE", "R": "RETRY"}[f]
        for l in open(p):
            r = json.loads(l)
            if not r.get("ok"):
                continue
            r["tool_min"] = (r["time"]["tool"] + r["time"]["llm"] + r["time"]["listen"] + r["time"]["other"]) / 60.0
            key_in = r.get("md5_x1") if act == "REPAIR" else r["md5_in"]
            cache[(r["id"], key_in, act)] = r
    return cache


ACT_OF = {"INITIAL_EDIT": "INITIAL_EDIT", "REPAIR_VERIFY": "REPAIR", "REROUTE": "REROUTE", "INITIAL_RETRY": "RETRY"}


def load_from_nodes(path=os.path.join(ROOT, "pilot", "nodes_all.jsonl"), kind="maj", w=0.5, eta=0.0):
    """Offline mode from the scored pilot tree. Returns (cache, scores, x0_of, clips).
    cache[(clip, parent_state_md5, action)] = edge record (output = raw state wav, md5_out = state_id, tool_min = edge wall min)
    scores[(clip, state_md5)] = V of the STOP-here (post-preserve) output of that state (kind: maj | v1 | v23 | soft).
    Only executed edges exist; anything else raises KeyError in SeqEditEnv.step (no synthesis)."""
    cache, scores, x0_of = {}, {}, {}
    for l in open(path):
        n = json.loads(l)
        c = n["clip_id"]
        if n["node"] == "S0":
            x0_of[c] = n["output_wav"]
        if kind == "maj":
            IF, CR = n.get("IF"), n.get("CR")
        else:
            rc = n.get("reward_components") or {}
            IF, CR = rc.get("IF_" + kind), rc.get("CR_" + kind)
        if IF is not None or CR is not None:
            v = 100 * (w * (IF if IF is not None else CR) + (1 - w) * (CR if CR is not None else IF)) + 100 * eta * (n.get("EM") or 0)
            scores[(c, n["state_id"])] = v
        if n["node"] != "S0" and n.get("tool_execution_status") == "ok" and n.get("action") in ACT_OF:
            cache.setdefault((c, n["parent_state_id"], ACT_OF[n["action"]]), []).append(dict(
                output=n["output_wav"], md5_out=n["state_id"], tool_min=(n["execution_time_s"] or {}).get("edge", 0.0) / 60.0,
                trace=n.get("trace"), node=n["node"]))
    return cache, scores, x0_of, sorted(x0_of)
