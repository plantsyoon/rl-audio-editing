# -*- coding: utf-8 -*-
"""Tree dataset for analysis/RL: joins pilot nodes + judge scores + observable features (analysis/feats).
Tree per clip: S0 -INITIAL_EDIT-> S1 -{RR,RV}-> S1.a -{RR,RV}-> S1.a.b ; STOP everywhere, UNDO = back to parent.
A clip is USABLE when S0, S1 and every executed (ok) descendant node have v1 and v23 scores and features.
--synthetic: fills missing scores with random numbers ONLY for pipeline unit tests (never reported as results).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as L

ACTS = ["STOP", "UNDO", "RR", "RV"]
NODES = ["S1", "S1.RR", "S1.RV", "S1.RR.RR", "S1.RR.RV", "S1.RV.RR", "S1.RV.RV"]
SPLITS = os.path.expanduser("~/aecrl/data/splits.json")

# observable feature blocks (prefixes) -> state ladder
BLK = dict(
    text=["txt_"],                                   # instruction (CLAP text emb, PCA in fold) + struct
    orig=["orig_", "asr_orig_", "zs_orig_", "clap_instr_orig", "tgt_rm_orig", "tgt_add_orig"],
    cur=["cur_", "asr_cur_", "zs_cur_", "clap_instr_cur", "tgt_rm_cur", "tgt_add_cur"],
    diff=["d0_", "dp_", "asr_d_", "zs_delta_", "clap_cos_", "clap_instr_delta", "tgt_rm_delta", "tgt_add_delta", "tgt_rm_progress",
          "tgt_add_progress"],
    hist=["tr_", "tool_", "h_"],
)
STATES = {"S0": ["text"], "S1": ["text", "orig"], "S2": ["text", "orig", "cur"], "S3": ["text", "orig", "cur", "diff"],
          "S4": ["text", "orig", "cur", "diff", "hist"],
          "S4-cur": ["text", "orig", "hist"],            # ablation: remove current-audio observation (keeps trace)
          "S4-hist": ["text", "orig", "cur", "diff"]}    # = S3 (remove history/failure)


def _ed(a, b):
    """word-level Levenshtein distance."""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
            prev, d[j] = d[j], cur
    return d[len(b)]


def load_feats(names=None):
    import glob
    F = {}
    for f in sorted(glob.glob(os.path.join(L.ROOT, "analysis", "feats", "*.jsonl"))):
        if True:
            for l in open(f):
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                F[r["key"]] = r
    return F


def instr_struct(m):
    users = [msg for msg in m["messages"] if msg["role"] == "user"]
    txt = L.instruction(m)
    na = sum(1 for msg in users for c in msg["content"] if c.get("type") == "audio")
    return dict(txt_n_words=float(np.log1p(len(txt.split()))), txt_n_turns=float(len(users)), txt_n_audio=float(na))


class Tree:
    def __init__(self, names, synthetic=False, seed=0, require_depth=2):
        self.meta = L.load_meta()
        x0 = L.x0_paths()
        sp = json.load(open(SPLITS))
        test = set(sp["rl_test"])
        self.groups = sp["groups"]
        feats = load_feats(names)
        self.max_depth = require_depth
        self.nodes, self.clips, self.excluded = {}, [], {}
        rng = np.random.RandomState(seed)
        names = [n for n in names if os.path.isdir(os.path.join(L.PILOT, n, "runs"))]
        self.nodes.update(L.load_tree(names, x0))
        byclip = {}
        for k, n in self.nodes.items():
            byclip.setdefault(n["episode_id"], {})[n["node"]] = n
        self.cat = {}
        for c, d in sorted(byclip.items()):
            assert c not in test, "RL-test clip in pilot data: " + c
            self.cat[c] = self.meta[c]["complexity"]
            why = None
            need = ["S0", "S1"] + [x for x in NODES[1:] if x in d and d[x]["ok"] and x.count(".") <= require_depth]
            # every executed child of an ok node must exist (level finished) up to require_depth
            for p in ["S1"] + NODES[1:3]:
                if p in d and d[p]["ok"] and p.count(".") < require_depth:
                    for a in ("RR", "RV"):
                        if p + "." + a not in d:
                            why = why or "level not finished (%s.%s)" % (p, a)
            for x in need:
                n = d.get(x)
                if n is None:
                    why = why or "missing " + x; continue
                if synthetic and (n.get("score") is None):
                    q = rng.rand(); n["score"] = dict(IF=q, CR=rng.rand(), EM=float(rng.rand() < .1), IF_v1=q + .05 * rng.randn(),
                                                      CR_v1=rng.rand(), IF_v23=q + .05 * rng.randn(), CR_v23=rng.rand(), synthetic=True)
                if L.value(n.get("score"), "v1") is None or L.value(n.get("score"), "v23") is None:
                    why = why or "unscored " + x
                if n["key"] not in feats:
                    why = why or "no feats " + x
            if not d.get("S1", {}).get("ok"):
                why = why or "S1 failed"
            if why:
                self.excluded[c] = why
            else:
                self.clips.append(c)
        self.byclip = byclip
        self.feats = feats
        self.mu = L.MU_PTS
        self.fnames = None
        self._rf = {}
        self.asr = {}
        import glob
        for f in glob.glob(os.path.join(L.ROOT, "analysis", "feats", "asr_transcripts.*.json")):
            try:
                self.asr.update({m: v["text"] for m, v in json.load(open(f)).items()})
            except Exception:
                pass

    # ---------- per-node quantities ----------
    def n(self, c, node):
        return self.byclip[c].get(node)

    def avail(self, c, node, a):
        """is action a executable at node (child exists, ok, scored)?"""
        if a in ("STOP",):
            return True
        if a == "UNDO":
            return True
        ch = self.n(c, node + "." + a)
        return bool(ch and ch["ok"] and L.value(ch.get("score"), "v1") is not None and ch["key"] in self.feats)

    def in_scope(self, node):
        """node reachable within the analysed budget (S0, S1r excluded)."""
        return node.startswith("S1") and node != "S1r" and node.count(".") <= self.max_depth

    def cost(self, c, node):
        return float(self.n(c, node)["cost_s"]) / 60.0

    def V(self, c, node, which):
        return L.value(self.n(c, node)["score"], which)

    def C(self, c, node, which):
        return L.comps(self.n(c, node)["score"], which)

    def outcome(self, c, out_node, deep_node, which="v23", mu=None, w=(0.5, 0.5), eta=0.0):
        """terminal: output = out_node's final audio, cost = path cost of deepest executed node."""
        mu = self.mu if mu is None else mu
        cp = self.C(c, out_node, which); em = self.C(c, out_node, "maj")["EM"]
        cost = self.cost(c, deep_node)
        V = w[0] * cp["IF"] + w[1] * cp["CR"]
        return dict(V=V, IF=cp["IF"], CR=cp["CR"], EM=em, cost=cost, U=V - mu * cost + eta * em, node=out_node, deep=deep_node)

    @staticmethod
    def parent(node):
        return "S0" if node == "S1" else node.rsplit(".", 1)[0]

    def act_result(self, c, node, a):
        """-> (out_node, deep_node, next_node or None)"""
        if a == "STOP":
            return node, node, None
        if a == "UNDO":
            return self.parent(node), node, None
        return None, None, node + "." + a

    def mask(self, c, node):
        d = node.count(".")
        m = [True, True, False, False]
        if d < self.max_depth:
            m[2], m[3] = self.avail(c, node, "RR"), self.avail(c, node, "RV")
        return np.array(m)

    # ---------- features ----------
    def raw_feats(self, c, node):
        k = (c, node)
        if k in self._rf:
            return self._rf[k]
        r = self.feats[self.n(c, node)["key"]]["feats"]
        f = dict(r)
        f.update(instr_struct(self.meta[c]))
        f.update(self.asr_feats(c, node))
        self._rf[k] = f
        return f

    def asr_feats(self, c, node):
        """CPU-ASR features (speech-related clips only; zeros otherwise). orig/cur/diff blocks by prefix."""
        import re as _re
        o = dict(asr_orig_applicable=0.0, asr_orig_nwords=0.0, asr_cur_nwords=0.0, asr_d_wer_orig=0.0, asr_d_wer_parent=0.0,
                 asr_d_quote_progress=0.0)
        T0 = self.asr.get(self.n(c, "S0")["state_id"]); Tc = self.asr.get(self.n(c, node)["state_id"])
        pn = self.n(c, self.parent(node)) if node != "S0" else self.n(c, "S0")
        Tp = self.asr.get(pn["state_id"]) if pn else None
        if T0 is None or Tc is None:
            return o
        w = lambda t: _re.findall(r"[a-z']+", t.lower())
        a0, ac, ap = w(T0), w(Tc), w(Tp) if Tp is not None else w(T0)
        o.update(asr_orig_applicable=1.0, asr_orig_nwords=float(np.log1p(len(a0))), asr_cur_nwords=float(np.log1p(len(ac))),
                 asr_d_wer_orig=_ed(a0, ac) / max(1, len(a0)), asr_d_wer_parent=_ed(ap, ac) / max(1, len(ap)))
        q = [x for x in _re.findall(r'"([^"]{3,120})"', L.instruction(self.meta[c]))]
        if q:
            qw = set(w(" ".join(q)))
            if qw:
                o["asr_d_quote_progress"] = len(qw & set(ac)) / len(qw) - len(qw & set(a0)) / len(qw)
        return o

    def feat_names(self):
        if self.fnames is None:
            c = self.clips[0]
            self.fnames = sorted(self.raw_feats(c, "S1").keys())
        return self.fnames

    def X(self, rows, state, text_emb=None):
        """rows: list of (clip, node). Returns matrix with the columns of `state` (text emb columns appended)."""
        pre = [p for b in STATES[state] for p in BLK[b]]
        names = [f for f in self.feat_names() if any(f.startswith(p) for p in pre)]
        M = np.array([[self.raw_feats(c, nd).get(f, 0.0) for f in names] for c, nd in rows], float)
        if "text" in STATES[state] and text_emb is not None:
            M = np.hstack([M, np.array([text_emb[c] for c, _ in rows])])
        return M, names

    def feat_time(self, c, node):
        t = self.feats[self.n(c, node)["key"]].get("time", {})
        return t.get("t_dsp", 0.0) + t.get("t_clap", 0.0)

    def folds(self, k=5, seed=0):
        """category-stratified, original-audio-group-grouped folds over usable clips (whole groups go to one fold;
        groups are dealt round-robin within their category after a seeded shuffle)."""
        rng = np.random.RandomState(1000 + seed)
        k = max(2, min(k, len(self.clips) // 3))
        grp = {}
        for i, c in enumerate(self.clips):
            grp.setdefault(self.groups.get(c, c), []).append(i)
        bycat = {}
        for g, idx in grp.items():
            bycat.setdefault(self.cat[self.clips[idx[0]]], []).append(g)
        out = np.zeros(len(self.clips), int)
        off = 0
        for cat in sorted(bycat):
            gs = sorted(bycat[cat]); rng.shuffle(gs)
            for j, g in enumerate(gs):
                out[grp[g]] = (j + off) % k
            off += len(gs)
        return out


def text_embeddings(clips, meta):
    """CLAP text embedding (512) of the instruction, cached."""
    fo = os.path.join(L.ROOT, "analysis", "feats", "instr_clap.json")
    E = json.load(open(fo)) if os.path.exists(fo) else {}
    todo = [c for c in clips if c not in E]
    if todo:
        import feats_edit as FE
        for c in todo:
            E[c] = FE.text_emb([L.instruction(meta[c])[:400]])[0].tolist()
        json.dump(E, open(fo, "w"))
    return {c: np.array(E[c]) for c in clips}
