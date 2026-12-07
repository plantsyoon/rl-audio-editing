# -*- coding: utf-8 -*-
"""Policies P0-P7, prereg gates G1-G5, observability (G3) and non-myopic (G4) analyses on the REAL pilot trees.
Selection/training target = v1 (first judge vote), evaluation = v23 (votes 2-3 mean): vote-split crossfit (PREREG §1).
Learned policies are evaluated out-of-fold (category-stratified, audio-group-grouped 5-fold, repeated R times;
per-clip outcomes averaged over repeats). CIs: clip-level paired bootstrap 10,000, strata = category.
  CUDA_VISIBLE_DEVICES= .venv/bin/python analysis/tree_analysis.py --names smoke p105 [--synthetic] --out analysis/results/tree.json
"""
import argparse
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser("~/aecrl"))
from rl.stats import holm, paired_bootstrap   # read-only reuse
from treedata import ACTS, STATES, Tree, text_embeddings

FIXED_SEQS = [(), ("UNDO",), ("RR",), ("RV",), ("RR", "RR"), ("RR", "RV"), ("RV", "RR"), ("RV", "RV"),
              ("RR", "UNDO"), ("RV", "UNDO")]


def seq_name(s):
    return "S1-STOP" if not s else ">".join(s) + (">STOP" if s[-1] != "UNDO" else "")


# ---------------------------------------------------------------- model
class Reg:
    """standardise -> [base | PCA8(text emb)] -> ridge (or logistic)."""

    def __init__(self, alpha=10.0, n_pc=8, kind="ridge"):
        self.alpha, self.n_pc, self.kind = alpha, n_pc, kind

    def _z(self, X, E, fit):
        if fit:
            self.sx = StandardScaler().fit(X)
            if E is not None:
                self.pca = PCA(n_components=min(self.n_pc, len(E) - 1, E.shape[1]), random_state=0).fit(E)
        Z = self.sx.transform(X)
        Z = np.nan_to_num(Z)
        if E is not None:
            P = self.pca.transform(E)
            if fit:
                self.sp = StandardScaler().fit(P)
            Z = np.hstack([Z, self.sp.transform(P)])
        return Z

    def fit(self, X, E, y):
        Z = self._z(X, E, True)
        if self.kind == "ridge":
            self.m = Ridge(alpha=self.alpha).fit(Z, y)
        else:
            if len(np.unique(y)) < 2:
                self.const = float(np.mean(y)); self.m = None; return self
            self.m = LogisticRegression(C=1.0 / self.alpha, max_iter=2000).fit(Z, y)
        return self

    def predict(self, X, E):
        Z = self._z(X, E, False)
        if self.kind == "ridge":
            return self.m.predict(Z)
        if self.m is None:
            return np.full(len(Z), self.const)
        return self.m.predict_proba(Z)[:, 1]


def rows_X(T, rows, state, TE):
    X, _ = T.X(rows, state)
    E = np.array([TE[c] for c, _ in rows]) if "text" in STATES[state] else None
    return X, E


# ---------------------------------------------------------------- tree values (true, for targets/oracles)
def U(T, c, out, deep, which):
    return T.outcome(c, out, deep, which)["U"]


def subtree_best(T, c, node, which):
    """best achievable U from `node` (true values; hindsight)."""
    best = max(U(T, c, node, node, which), U(T, c, T.parent(node), node, which))
    m = T.mask(c, node)
    for j, a in enumerate(ACTS[2:], 2):
        if m[j]:
            best = max(best, subtree_best(T, c, node + "." + a, which))
    return best


def run_seq(T, c, seq):
    node = "S1"
    for a in seq:
        if a == "UNDO":
            return T.parent(node), node
        if not T.mask(c, node)[ACTS.index(a)]:
            return node, node            # unavailable -> stop where we are
        node = node + "." + a
    return node, node


# ---------------------------------------------------------------- learned value models
class ValueModels:
    """Fitted on TRAIN clips only, v1 targets. Q(n,STOP)=Vhat(n)-mu c(n); Q(n,UNDO)=Vhat(parent)-mu c(n);
    Q(n,a) for a in RR/RV: 'myopic' target U(child stop) or 'fqi' target max_a' Qhat(child,a')."""

    def __init__(self, T, train, state, TE, mode="myopic", alpha=10.0, target="v1"):
        self.T, self.state, self.TE, self.mode, self.target = T, state, TE, mode, target
        # V-hat on every node's own features (S0 included: parent value for UNDO)
        rows = [(c, nd) for c in train for nd in ["S0"] + [x for x in T.byclip[c] if x.startswith("S1") and x != "S1r"]
                if T.n(c, nd) and T.n(c, nd)["ok"] and T.n(c, nd).get("score") is not None and T.n(c, nd)["key"] in T.feats]
        X, E = rows_X(T, rows, state, TE)
        y = np.array([T.V(c, nd, target) for c, nd in rows])
        self.vhat = Reg(alpha).fit(X, E, y)
        self.q = {}
        for depth in (1, 0):           # node depth index: 0 -> S1, 1 -> S1.a  (fit deepest first for FQI)
            for a in ("RR", "RV"):
                rr, yy = [], []
                for c in train:
                    for nd in (["S1"] if depth == 0 else ["S1.RR", "S1.RV"]):
                        if T.n(c, nd) is None or not T.n(c, nd)["ok"] or not T.mask(c, nd)[ACTS.index(a)]:
                            continue
                        ch = nd + "." + a
                        if mode == "myopic":
                            t = U(T, c, ch, ch, target)
                        else:   # FQI: true terminal rewards, predicted continuation
                            t = self.best_q(c, ch, use_true_terminal=True)
                        rr.append((c, nd)); yy.append(t)
                if len(rr) >= 4:
                    X, E = rows_X(T, rr, state, TE)
                    self.q[(depth, a)] = Reg(alpha).fit(X, E, np.array(yy))

    def qvals(self, c, node):
        T = self.T
        d = node.count(".")
        X, E = rows_X(T, [(c, node)], self.state, self.TE)
        Xp, Ep = rows_X(T, [(c, T.parent(node))], self.state, self.TE)
        q = np.full(4, -np.inf)
        q[0] = float(self.vhat.predict(X, E)[0]) - T.mu * T.cost(c, node)
        q[1] = float(self.vhat.predict(Xp, Ep)[0]) - T.mu * T.cost(c, node)
        m = T.mask(c, node)
        for j, a in enumerate(("RR", "RV"), 2):
            if m[j] and (d, a) in self.q:
                q[j] = float(self.q[(d, a)].predict(X, E)[0])
        q[~m] = -np.inf
        return q

    def best_q(self, c, node, use_true_terminal=False):
        T = self.T
        if use_true_terminal:
            vals = [U(T, c, node, node, self.target), U(T, c, T.parent(node), node, self.target)]
            m = T.mask(c, node); d = node.count(".")
            if d < 2:
                X, E = rows_X(T, [(c, node)], self.state, self.TE)
                for j, a in enumerate(("RR", "RV"), 2):
                    if m[j] and (d, a) in self.q:
                        vals.append(float(self.q[(d, a)].predict(X, E)[0]))
            return max(vals)
        return float(np.max(self.qvals(c, node)))

    def rollout(self, c, max_steps=2, first_only=False, allowed=ACTS, one_shot=False):
        node = "S1"; acts = []
        for step in range(max_steps + 1):
            if one_shot and step == 1:          # P3: a single decision at S1, then the env terminates (STOP)
                acts.append("STOP"); return node, node, acts
            q = self.qvals(c, node)
            for j, a in enumerate(ACTS):
                if a not in allowed:
                    q[j] = -np.inf
            if step == max_steps or (first_only and step == 1):
                q[2:] = -np.inf
            a = ACTS[int(np.argmax(q))]
            acts.append(a)
            out, deep, nxt = self.T.act_result(c, node, a)
            if nxt is None:
                return out, deep, acts
            node = nxt
        return node, node, acts


# ---------------------------------------------------------------- policy evaluation
def evaluate_policies(T, TE, R=5, alpha=10.0, states_g3=("S0", "S1", "S2", "S3", "S4", "S4-cur", "S4-hist")):
    clips = T.clips
    N = len(clips)
    res = {}          # name -> list over clips of dict outcome (v23) averaged over repeats
    acc = {}          # name -> [N][R] outcomes
    first = {}        # name -> [N][R] first action

    def put(name, i, r, o, a0=None):
        acc.setdefault(name, [[None] * R for _ in range(N)])[i][r] = o
        if a0 is not None:
            first.setdefault(name, [[None] * R for _ in range(N)])[i][r] = a0

    for r in range(R):
        fold = T.folds(5, seed=r)
        for f in np.unique(fold):
            tr = [clips[i] for i in range(N) if fold[i] != f]
            te = [i for i in range(N) if fold[i] == f]
            # P1 fixed rule chosen on train (v1)
            best_seq = max(FIXED_SEQS, key=lambda s: np.mean([U(T, c, *run_seq(T, c, s), "v1") for c in tr]))
            # P2 one-shot (open-loop) sequence choice from initial features (S1 = instruction + original audio, no S1 obs)
            seq_models = {}
            for s in FIXED_SEQS:
                rows = [(c, "S0") for c in tr]
                X, E = rows_X(T, rows, "S1", TE)
                seq_models[s] = Reg(alpha).fit(X, E, np.array([U(T, c, *run_seq(T, c, s), "v1") for c in tr]))
            # initial-decision only (A): S0 vs S1 from initial features
            mA = {}
            for s in [(), ("UNDO",)]:
                mA[s] = seq_models[s]
            # pre-edit skip decision: predict U(S1 STOP) and V(S0) (skip costs 0) from initial features
            rows0 = [(c, "S0") for c in tr]
            X0, E0 = rows_X(T, rows0, "S1", TE)
            m_edit = Reg(alpha).fit(X0, E0, np.array([U(T, c, "S1", "S1", "v1") for c in tr]))
            m_skip = Reg(alpha).fit(X0, E0, np.array([T.outcome(c, "S0", "S0", "v1")["U"] for c in tr]))
            VM = {}
            for st in states_g3:
                VM[("myopic", st)] = ValueModels(T, tr, st, TE, "myopic", alpha)
            VM[("fqi", "S4")] = ValueModels(T, tr, "S4", TE, "fqi", alpha)
            VM[("fqi", "S3")] = ValueModels(T, tr, "S3", TE, "fqi", alpha)
            for i in te:
                c = clips[i]
                put("P0 initial-only (S1 STOP)", i, r, T.outcome(c, "S1", "S1"), "STOP")
                o, d = run_seq(T, c, best_seq); put("P1 fixed rule (train-chosen)", i, r, T.outcome(c, o, d), (best_seq or ("STOP",))[0])
                X, E = rows_X(T, [(c, "S0")], "S1", TE)
                s2 = max(FIXED_SEQS, key=lambda s: float(seq_models[s].predict(X, E)[0]))
                o, d = run_seq(T, c, s2); put("P2 one-shot supervised (initial state)", i, r, T.outcome(c, o, d), (s2 or ("STOP",))[0])
                if float(m_skip.predict(X, E)[0]) > float(m_edit.predict(X, E)[0]):
                    put("PA0 pre-edit skip/edit (initial state, skip cost 0)", i, r, T.outcome(c, "S0", "S0"), "SKIP")
                else:
                    put("PA0 pre-edit skip/edit (initial state, skip cost 0)", i, r, T.outcome(c, "S1", "S1"), "STOP")
                sA = max(mA, key=lambda s: float(mA[s].predict(X, E)[0]))
                o, d = run_seq(T, c, sA); put("PA initial decision only (edit/skip, initial state)", i, r, T.outcome(c, o, d), (sA or ("STOP",))[0])
                for st in states_g3:
                    o, d, acts = VM[("myopic", st)].rollout(c, max_steps=1, one_shot=True)
                    put("P3 one-step supervised [%s]" % st, i, r, T.outcome(c, o, d), acts[0])
                o, d, acts = VM[("myopic", "S4")].rollout(c, max_steps=2)
                put("P4 greedy multi-step [S4]", i, r, T.outcome(c, o, d), acts[0])
                o, d, acts = VM[("myopic", "S3")].rollout(c, max_steps=2)
                put("P4 greedy multi-step [S3]", i, r, T.outcome(c, o, d), acts[0])
                o, d, acts = VM[("fqi", "S4")].rollout(c, max_steps=2)
                put("P5 lookahead FQI (predicted) [S4]", i, r, T.outcome(c, o, d), acts[0])
                o, d, acts = VM[("fqi", "S3")].rollout(c, max_steps=2)
                put("P5 lookahead FQI (predicted) [S3]", i, r, T.outcome(c, o, d), acts[0])
                o, d, acts = VM[("fqi", "S4")].rollout(c, max_steps=1)
                put("P5 FQI budget B=1 [S4]", i, r, T.outcome(c, o, d), acts[0])
    for name, M in acc.items():
        res[name] = dict(per_clip={k: [float(np.mean([M[i][r][k] for r in range(R)])) for i in range(N)]
                                   for k in ("V", "IF", "CR", "EM", "cost", "U")})
        if name in first:
            fa = first[name]
            res[name]["first_action_freq"] = {a: float(np.mean([[fa[i][r] == a for r in range(R)] for i in range(N)])) for a in ACTS + ["SKIP"]}
            res[name]["first_actions"] = [[fa[i][r] for r in range(R)] for i in range(N)]
    # non-learned
    for s in FIXED_SEQS:
        res["fixed " + seq_name(s)] = dict(per_clip={k: [T.outcome(c, *run_seq(T, c, s))[k] for c in clips] for k in ("V", "IF", "CR", "EM", "cost", "U")})
    res["S0 identity (no edit)"] = dict(per_clip={k: [T.outcome(c, "S0", "S0")[k] for c in clips] for k in ("V", "IF", "CR", "EM", "cost", "U")})
    # P7 hindsight oracle: v1-select, v23-eval (crossfit) and maj-select/maj-eval (same judge, optimistic)
    for sel, ev, nm in (("v1", "v23", "P7 hindsight tree oracle (v1 select, v23 eval)"), ("maj", "maj", "P7' oracle same-judge (maj/maj, optimistic)")):
        outs = []
        for c in clips:
            cand = []
            for nd in T.byclip[c]:
                if nd != "S0" and not T.in_scope(nd):
                    continue
                if not T.n(c, nd)["ok"] or T.n(c, nd).get("score") is None:
                    continue
                if nd == "S0":
                    cand.append(("S0", "S1")); continue
                cand.append((nd, nd))
                if nd != "S1":
                    cand.append((T.parent(nd), nd))
            cand = [x for x in cand if T.n(c, x[0]).get("score") is not None]
            b = max(cand, key=lambda x: U(T, c, x[0], x[1], sel))
            outs.append(T.outcome(c, b[0], b[1], ev))
        res[nm] = dict(per_clip={k: [o[k] for o in outs] for k in ("V", "IF", "CR", "EM", "cost", "U")})
    for nm, d in res.items():
        d["mean"] = {k: float(np.mean(v)) for k, v in d["per_clip"].items()}
    return res


def boot(a, b, strata, **kw):
    r = paired_bootstrap(np.asarray(a), np.asarray(b), strata=strata, **kw)
    r["p_two"] = min(1.0, r["p_two"])
    return r


# ---------------------------------------------------------------- prereg gates
def gates(T, TE, res, R=5, alpha=10.0):
    clips = T.clips; N = len(clips)
    strata = [T.cat[c] for c in clips]
    out = {}
    # G1: crossfit oracle over S1 and its repair subtree (no cost) - S1 (v23)
    g1 = []
    for c in clips:
        cand = [nd for nd in T.byclip[c] if T.in_scope(nd) and T.n(c, nd)["ok"] and T.n(c, nd).get("score")]
        b = max(cand, key=lambda nd: T.V(c, nd, "v1"))
        g1.append(T.V(c, b, "v23") - T.V(c, "S1", "v23"))
    bt = boot(g1, np.zeros(N), strata)
    out["G1"] = dict(metric="crossfit repair-oracle V(v23) - V_S1(v23), no cost", **bt, threshold="mean>=2.0 & lo>0",
                     pass_raw=bool(bt["mean"] >= 2.0 and bt["lo"] > 0))
    # G2: per-clip crossfit best S1 action vs best fixed S1 action (post-hoc by mean v23), with cost
    def s1u(c, a, which):
        if a == "STOP":
            return U(T, c, "S1", "S1", which)
        if a == "UNDO":
            return U(T, c, "S0", "S1", which)
        return U(T, c, "S1." + a, "S1." + a, which) if T.mask(c, "S1")[ACTS.index(a)] else -np.inf
    fixed_mean = {a: np.mean([s1u(c, a, "v23") if np.isfinite(s1u(c, a, "v23")) else U(T, c, "S1", "S1", "v23") for c in clips]) for a in ACTS}
    bfa = max(fixed_mean, key=fixed_mean.get)
    best_fixed = [s1u(c, bfa, "v23") if np.isfinite(s1u(c, bfa, "v23")) else U(T, c, "S1", "S1", "v23") for c in clips]
    choice = [max(ACTS, key=lambda a: s1u(c, a, "v1")) for c in clips]
    cf = [s1u(c, a, "v23") for c, a in zip(clips, choice)]
    vals, cnts = np.unique(choice, return_counts=True); modal = vals[np.argmax(cnts)]
    bt = boot(cf, best_fixed, strata)
    frac = float(np.mean([a != modal for a in choice]))
    out["G2"] = dict(metric="per-clip crossfit best S1 action - best fixed S1 action (%s), U v23" % bfa, **bt, frac_not_modal=frac,
                     modal=str(modal), fixed_means={a: float(v) for a, v in fixed_mean.items()}, threshold="mean>=1.0 & lo>0 & frac>=0.30",
                     pass_raw=bool(bt["mean"] >= 1.0 and bt["lo"] > 0 and frac >= 0.30))
    # G3: CV policy over S1 actions from observable features (S4 at S1) - best fixed action; S0-state model for comparison
    g3 = res["P3 one-step supervised [S4]"]["per_clip"]["U"]
    bt = boot(g3, best_fixed, strata)
    out["G3"] = dict(metric="CV one-step policy [S4 feats at S1] - best fixed S1 action (%s), U v23" % bfa, **bt, threshold="mean>=0.5 & lo>0",
                     pass_raw=bool(bt["mean"] >= 0.5 and bt["lo"] > 0),
                     observation_value_vs_S0=boot(g3, res["P3 one-step supervised [S0]"]["per_clip"]["U"], strata),
                     observation_value_vs_S1=boot(g3, res["P3 one-step supervised [S1]"]["per_clip"]["U"], strata))
    # G4: tree lookahead (true v1 subtree best) vs greedy (true v1 immediate, then best at S2), v23 eval, with cost
    la, gr, diff_choice = [], [], []
    for c in clips:
        def sub(a, which):
            if a == "STOP":
                return U(T, c, "S1", "S1", which)
            if a == "UNDO":
                return U(T, c, "S0", "S1", which)
            if not T.mask(c, "S1")[ACTS.index(a)]:
                return -np.inf
            return subtree_best(T, c, "S1." + a, which)
        a_la = max(ACTS, key=lambda a: sub(a, "v1"))
        a_gr = max(ACTS, key=lambda a: s1u(c, a, "v1"))

        def finish(a):   # after S1 action a: best stop/action by v1 in its subtree, evaluated v23
            if a in ("STOP", "UNDO"):
                return s1u(c, a, "v23")
            nd = "S1." + a
            cand = [(nd, nd), ("S1", nd)]
            for b in ("RR", "RV"):
                if T.mask(c, nd)[ACTS.index(b)]:
                    ch = nd + "." + b
                    cand += [(ch, ch), (nd, ch)]
            bb = max(cand, key=lambda x: U(T, c, x[0], x[1], "v1"))
            return U(T, c, bb[0], bb[1], "v23")
        la.append(finish(a_la)); gr.append(finish(a_gr)); diff_choice.append(a_la != a_gr)
    bt = boot(la, gr, strata)
    out["G4"] = dict(metric="tree lookahead - greedy (true v1 select, v23 eval, with cost) [UPPER BOUND, not RL gain]", **bt,
                     frac_diff_S1_choice=float(np.mean(diff_choice)), threshold="mean>=0.5 & lo>0 & frac>=0.10",
                     pass_raw=bool(bt["mean"] >= 0.5 and bt["lo"] > 0 and np.mean(diff_choice) >= 0.10))
    # G5: best deployable (G3 CV policy, or the learned 2-step policy if G4 passes) - initial-only, mu = 0.5mu* (=5.09) and mu*
    dep = "P5 lookahead FQI (predicted) [S4]" if out["G4"]["pass_raw"] else "P3 one-step supervised [S4]"
    a = res[dep]["per_clip"]; p0 = res["P0 initial-only (S1 STOP)"]["per_clip"]
    bt = boot(a["U"], p0["U"], strata)
    Vd = np.array(a["V"]) - 2 * T.mu * np.array(a["cost"]); V0 = np.array(p0["V"]) - 2 * T.mu * np.array(p0["cost"])
    out["G5"] = dict(metric="%s - P0, U v23 (mu_pts=5.09)" % dep, **bt, threshold="mean>=0.5 & lo>0",
                     pass_raw=bool(bt["mean"] >= 0.5 and bt["lo"] > 0), at_mu_star=boot(Vd, V0, strata))
    adj = holm([out[g]["p_two"] for g in ("G1", "G2", "G3", "G4", "G5")])
    for g, p in zip(("G1", "G2", "G3", "G4", "G5"), adj):
        out[g]["p_holm"] = float(p); out[g]["pass"] = bool(out[g]["pass_raw"] and p < 0.05)
    return out


# ---------------------------------------------------------------- observability (G3 deep-dive)
def observability(T, TE, R=5, alpha=10.0):
    """Can observed S1 state predict (a) 'repair (best of RR/RV subtree) beats S1-STOP' and (b) best S1 action?
    Labels from v1 (hindsight subtree value, true), clip-grouped CV AUC/accuracy by state; bootstrap by clip."""
    clips = T.clips; N = len(clips)
    strata = [T.cat[c] for c in clips]
    lab_rep, lab_best, lab_rr_beats = [], [], []
    for c in clips:
        s = U(T, c, "S1", "S1", "v1")
        rep = max([subtree_best(T, c, "S1." + a, "v1") for a in ("RR", "RV") if T.mask(c, "S1")[ACTS.index(a)]] or [-np.inf])
        lab_rep.append(int(rep > s + 1e-9))
        opts = {"STOP": s, "UNDO": U(T, c, "S0", "S1", "v1")}
        for a in ("RR", "RV"):
            if T.mask(c, "S1")[ACTS.index(a)]:
                opts[a] = subtree_best(T, c, "S1." + a, "v1")
        lab_best.append(max(opts, key=opts.get))
        lab_rr_beats.append(int(U(T, c, "S0", "S1", "v1") > s + 1e-9))
    y = np.array(lab_rep); yb = np.array(lab_best); yu = np.array(lab_rr_beats)
    out = dict(n=N, base_rate_repair_helps=float(y.mean()), base_rate_undo_helps=float(yu.mean()),
               best_action_dist={a: int((yb == a).sum()) for a in ACTS}, states={})
    for st in STATES:
        P = np.zeros((R, N)); Pu = np.zeros((R, N)); A = np.zeros((R, N), object)
        for r in range(R):
            fold = T.folds(5, seed=r)
            for f in np.unique(fold):
                tr = [i for i in range(N) if fold[i] != f]; te = [i for i in range(N) if fold[i] == f]
                Xtr, Etr = rows_X(T, [(clips[i], "S1") for i in tr], st, TE)
                Xte, Ete = rows_X(T, [(clips[i], "S1") for i in te], st, TE)
                P[r, te] = Reg(alpha, kind="logit").fit(Xtr, Etr, y[tr]).predict(Xte, Ete)
                Pu[r, te] = Reg(alpha, kind="logit").fit(Xtr, Etr, yu[tr]).predict(Xte, Ete)
                # best-action classifier: one-vs-rest logits, argmax
                sc = []
                for a in ACTS:
                    sc.append(Reg(alpha, kind="logit").fit(Xtr, Etr, (yb[tr] == a).astype(int)).predict(Xte, Ete))
                A[r, te] = np.array(ACTS)[np.argmax(np.array(sc), 0)]
        p = P.mean(0); pu = Pu.mean(0)
        acc = np.mean(A == yb[None, :], 0)
        d = dict()
        for nm, yy, pp in (("repair_helps", y, p), ("undo_helps", yu, pu)):
            if 0 < yy.mean() < 1:
                auc = roc_auc_score(yy, pp)
                rng = np.random.RandomState(0); bs = []
                for _ in range(2000):
                    idx = np.concatenate([rng.choice(np.flatnonzero(np.array(strata) == s), (np.array(strata) == s).sum()) for s in np.unique(strata)])
                    if 0 < yy[idx].mean() < 1:
                        bs.append(roc_auc_score(yy[idx], pp[idx]))
                d[nm + "_auc"] = dict(auc=float(auc), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))
        maj = max(ACTS, key=lambda a: (yb == a).mean())
        d["best_action_acc"] = boot(acc, (yb == maj).astype(float), strata)
        d["best_action_acc"]["majority_baseline"] = float((yb == maj).mean())
        out["states"][st] = d
    return out


def table(res, keys=None):
    lines = ["| 정책 | V(v23) | IF | CR | EM(maj) | 비용(분) | U=V−5.09·비용 | 첫 행동 분포 |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for k in keys or res:
        m = res[k]["mean"]
        fa = res[k].get("first_action_freq")
        fs = ", ".join("%s %.0f%%" % (a, 100 * v) for a, v in fa.items() if v > 0) if fa else "—"
        lines.append("| %s | %.2f | %.2f | %.2f | %.1f | %.2f | %.2f | %s |" % (k, m["V"], m["IF"], m["CR"], m["EM"], m["cost"], m["U"], fs))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["smoke", "p105"])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_depth", type=int, default=2, help="number of follow-up decisions available (tree levels used)")
    a = ap.parse_args()
    t0 = time.time()
    T = Tree(a.names, synthetic=a.synthetic, require_depth=a.max_depth)
    print("usable clips", len(T.clips), "excluded", len(T.excluded), flush=True)
    if len(T.clips) < 8:
        json.dump(dict(n=len(T.clips), excluded=T.excluded, note="too few usable clips"), open(a.out, "w"), indent=1, ensure_ascii=False)
        print("too few clips"); return
    TE = text_embeddings(T.clips, T.meta)
    res = evaluate_policies(T, TE, R=a.R, alpha=a.alpha)
    g = gates(T, TE, res, R=a.R, alpha=a.alpha)
    obs = observability(T, TE, R=a.R, alpha=a.alpha)
    strata = [T.cat[c] for c in T.clips]
    P = lambda k: res[k]["per_clip"]
    gains = {}
    for nm, x, y in (("A0 pre-edit skip decision: PA0 - P0", "PA0 pre-edit skip/edit (initial state, skip cost 0)", "P0 initial-only (S1 STOP)"),
                     ("identity (never edit) - P0", "S0 identity (no edit)", "P0 initial-only (S1 STOP)"),
                     ("PA0 - identity", "PA0 pre-edit skip/edit (initial state, skip cost 0)", "S0 identity (no edit)"),
                     ("P3[S4] - identity", "P3 one-step supervised [S4]", "S0 identity (no edit)"),
                     ("A initial-decision gain: PA - P0", "PA initial decision only (edit/skip, initial state)", "P0 initial-only (S1 STOP)"),
                     ("B observation gain: P3[S4] - P3[S1]", "P3 one-step supervised [S4]", "P3 one-step supervised [S1]"),
                     ("B' observation gain vs one-shot: P3[S4] - P2", "P3 one-step supervised [S4]", "P2 one-shot supervised (initial state)"),
                     ("C sequential-planning gain: P5 - P4 [S4]", "P5 lookahead FQI (predicted) [S4]", "P4 greedy multi-step [S4]"),
                     ("C sequential-planning gain: P5 - P4 [S3]", "P5 lookahead FQI (predicted) [S3]", "P4 greedy multi-step [S3]"),
                     ("second decision: P4 - P3 [S4]", "P4 greedy multi-step [S4]", "P3 one-step supervised [S4]"),
                     ("budget: P5(B=2) - P5(B=1) [S4]", "P5 lookahead FQI (predicted) [S4]", "P5 FQI budget B=1 [S4]"),
                     ("P5 - P0", "P5 lookahead FQI (predicted) [S4]", "P0 initial-only (S1 STOP)"),
                     ("P7 oracle - P0 (upper bound)", "P7 hindsight tree oracle (v1 select, v23 eval)", "P0 initial-only (S1 STOP)")):
        gains[nm] = {k: boot(P(x)[k], P(y)[k], strata) for k in ("U", "V", "IF", "CR", "EM", "cost")}
    # verifier cost (feature extraction time per node)
    ft = [T.feat_time(c, nd) for c in T.clips for nd in T.byclip[c] if T.n(c, nd)["key"] in T.feats]
    two = sum(1 for c in T.clips if T.mask(c, "S1")[2:].any() and any(T.mask(c, "S1." + x)[2:].any() for x in ("RR", "RV") if T.n(c, "S1." + x)))
    out = dict(synthetic=a.synthetic, max_depth=a.max_depth, names=a.names, n_clips=len(T.clips), excluded=T.excluded, n_two_followups=two,
               categories={k: int(v) for k, v in zip(*np.unique(strata, return_counts=True))},
               policies={k: dict(mean=v["mean"], first_action_freq=v.get("first_action_freq")) for k, v in res.items()},
               per_clip={k: v["per_clip"] for k, v in res.items()}, clips=T.clips, gates=g, observability=obs, gains=gains,
               verifier_sec_per_node=dict(mean=float(np.mean(ft)), p95=float(np.percentile(ft, 95)), n=len(ft)),
               table_md=table(res), wall_s=time.time() - t0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False, default=float)
    print(out["table_md"])
    for k, v in g.items():
        print(k, {x: v[x] for x in ("mean", "lo", "hi", "p_two", "p_holm", "pass")})
    for k, v in gains.items():
        print(k, "U %.2f [%.2f, %.2f]" % (v["U"]["mean"], v["U"]["lo"], v["U"]["hi"]))
    print("wall %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
