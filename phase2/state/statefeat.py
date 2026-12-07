# -*- coding: utf-8 -*-
"""State-representation variants for Phase 2 group B. Wraps the common rl.featurize.Featurizer (fitted on
outer_train by rl.evaluate.build_fold) without modifying it.

x blocks (all standardised with fit-row statistics):
  svd    : TF-IDF(1-2gram)->SVD32 of the instruction text (columns 0..31 of Featurizer.X)
  struct : log1p(instr_len_words), n_input_audios, n_turns
  cls    : E15 LLM classifier outputs (19)
  <name> : external cached block feats/<name>.npz (key 'X' [N, d], key 'ids' aligned to table ids),
           optionally reduced: ':pca32' (PCA fit on fit rows only), ':rp32' (fixed Gaussian projection, no fit),
           e.g. 'bge:pca32'. 'noise32' = N(0,1) per clip (seeded, label-free dimension control).
dyn:
  full   : [m, Phi(K*30), C_t, b/B]      (= original obs)
  nophi  : [m, C_t, b/B]                  (no trace results)
  none   : []                             (initial-state-only, open-loop: action mask still applies)
  dynonly handled by x=[]
"""
import os

import numpy as np
from sklearn.decomposition import PCA

from rl.featurize import FORBIDDEN_SUBSTR

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = os.path.join(HERE, "feats")

STATES = {
    # ---- B1: ablation of the existing state ----
    "T":        dict(x=["svd"], dyn="nophi"),
    "TS":       dict(x=["svd", "struct"], dyn="nophi"),
    "TSC":      dict(x=["svd", "struct", "cls"], dyn="nophi"),
    "TP":       dict(x=["svd"], dyn="full"),
    "TSP":      dict(x=["svd", "struct"], dyn="full"),
    "full":     dict(x=["svd", "struct", "cls"], dyn="full"),
    "SCP":      dict(x=["struct", "cls"], dyn="full"),          # full minus text
    "CP":       dict(x=["cls"], dyn="full"),
    "P":        dict(x=[], dyn="full"),                         # trace + mask only
    "init":     dict(x=["svd", "struct", "cls"], dyn="none"),   # initial-state-only (open loop)
    "full_noise32": dict(x=["svd", "struct", "cls", "noise32"], dyn="full"),
    # ---- B2: semantic text embeddings (frozen encoders), dimension-matched ----
    "S1_bge":   dict(x=["bge:pca32", "struct", "cls"], dyn="full"),
    "S1_bge_rp": dict(x=["bge:rp32", "struct", "cls"], dyn="full"),
    "S1_e5":    dict(x=["e5:pca32", "struct", "cls"], dyn="full"),
    "S1_clapt": dict(x=["clap_text:pca32", "struct", "cls"], dyn="full"),
    "S2_bge":   dict(x=["svd", "bge:pca32", "struct", "cls"], dyn="full"),
    "S2_clapt": dict(x=["svd", "clap_text:pca32", "struct", "cls"], dyn="full"),
    # ---- B3: original input audio (S_text = TSC, S_text+trace = full) ----
    "A_clap":   dict(x=["clap_audio:pca32"], dyn="nophi"),
    "A_dsp":    dict(x=["dsp"], dyn="nophi"),
    "A_zs":     dict(x=["clap_zs"], dyn="nophi"),
    "A_only":   dict(x=["clap_audio:pca32", "dsp", "clap_zs"], dyn="nophi"),               # S_audio
    "TA_nophi": dict(x=["svd", "struct", "cls", "clap_audio:pca32", "dsp", "clap_zs"], dyn="nophi"),  # S_text+audio
    "TA_dsp":   dict(x=["svd", "struct", "cls", "dsp"], dyn="full"),
    "TA_zs":    dict(x=["svd", "struct", "cls", "clap_zs"], dyn="full"),
    "TA_clap":  dict(x=["svd", "struct", "cls", "clap_audio:pca32"], dyn="full"),
    "TA_clap_rp": dict(x=["svd", "struct", "cls", "clap_audio:rp32"], dyn="full"),
    "TA_all":   dict(x=["svd", "struct", "cls", "clap_audio:pca32", "dsp", "clap_zs"], dyn="full"),  # S_text+audio+trace
}


def _load_block(name, tab):
    if name == "noise32":
        return np.random.RandomState(12345).randn(tab.N, 32)
    d = np.load(os.path.join(FEATS, name + ".npz"), allow_pickle=True)
    ids = [str(i) for i in d["ids"]]
    assert ids == list(tab.ids), "feature block %s not aligned with table ids" % name
    for bad in FORBIDDEN_SUBSTR:
        if bad == "IF":
            continue
        for n in (d["names"] if "names" in d.files else []):
            assert bad not in str(n), (name, n)
    return d["X"].astype(np.float64)


class StateFeat:
    """Drop-in replacement for a fitted Featurizer inside CascadeEnv."""

    def __init__(self, base, tab, fit_idx, spec, seed=0):
        self.base, self.spec = base, spec
        fit_idx = np.asarray(fit_idx)
        X = base.X; nm = base.x_names
        cols = {"svd": [k for k, n in enumerate(nm) if n.startswith("svd_")],
                "struct": [nm.index(str(n)) for n in tab.x_struct_names],
                "cls": [k for k, n in enumerate(nm) if n.startswith("cls_")]}
        parts, names = [], []
        for b in spec["x"]:
            if b in cols:
                parts.append(X[:, cols[b]]); names += [nm[k] for k in cols[b]]
                continue
            bn, _, red = b.partition(":")
            Z = _load_block(bn, tab)
            Z = np.nan_to_num(Z)
            if red.startswith("pca"):
                d = int(red[3:])
                mu = Z[fit_idx].mean(0)
                p = PCA(n_components=d, random_state=seed).fit(Z[fit_idx] - mu)
                Z = p.transform(Z - mu)
            elif red.startswith("rp"):
                d = int(red[2:])
                W = np.random.RandomState(777).randn(Z.shape[1], d) / np.sqrt(d)
                Z = Z @ W
            m, s = Z[fit_idx].mean(0), Z[fit_idx].std(0) + 1e-6
            Z = np.clip((Z - m) / s, -10, 10)
            parts.append(Z); names += ["%s_%02d" % (b, k) for k in range(Z.shape[1])]
        self.X = (np.concatenate(parts, 1) if parts else np.zeros((tab.N, 0))).astype(np.float32)
        self.x_names = names
        self.PHI, self.arm_cols, self.K, self.dphi = base.PHI, base.arm_cols, base.K, base.dphi
        self.phi_names = base.phi_names
        self.dx = self.X.shape[1]
        self.dyn = spec["dyn"]

    @property
    def obs_dim(self):
        return self.dx + {"full": self.K + self.K * self.dphi + 2, "nophi": self.K + 2, "none": 0}[self.dyn]

    def obs(self, i, m, cum_cost, b, B):
        if self.dyn == "none":
            return self.X[i].astype(np.float32)
        m = np.asarray(m, dtype=np.float32)
        tail = np.array([cum_cost, b / max(B, 1)], np.float32)
        if self.dyn == "nophi":
            return np.concatenate([self.X[i], m, tail]).astype(np.float32)
        Phi = (self.PHI[i] * m[:, None]).reshape(-1)
        return np.concatenate([self.X[i], m, Phi, tail]).astype(np.float32)


def make_state(tab, fold, state="full", arms=("E15", "E12", "E13"), **build_kw):
    """Reusable loader: common build_fold (fit on outer_train(fold)) + state variant. Returns (feat, R, r_max);
    feat is a drop-in for CascadeEnv(tab, feat, ...)."""
    from rl.evaluate import build_fold
    feat, R, r_max = build_fold(tab, fold, arms, **build_kw)
    fit = tab.idx(tab.split_ids("outer_train", fold))
    return StateFeat(feat, tab, fit, parse_state(state)), R, r_max


def load_block(name):
    """Raw cached block: returns (X [1686,d] float32, ids list, names list). Rows follow table.npz 'ids'."""
    d = np.load(os.path.join(FEATS, name + ".npz"), allow_pickle=True)
    return d["X"], [str(i) for i in d["ids"]], [str(n) for n in d["names"]]


def parse_state(name):
    """Registry name, or ad-hoc 'x=svd+struct+bge:pca32;dyn=full'."""
    if name in STATES:
        return STATES[name]
    kv = dict(p.split("=", 1) for p in name.split(";"))
    return dict(x=[b for b in kv.get("x", "").split("+") if b], dyn=kv.get("dyn", "full"))
