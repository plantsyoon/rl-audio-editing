# -*- coding: utf-8 -*-
"""State encoder. Everything that is fitted (TF-IDF, SVD, standardisation) is fitted on the given
training rows only (the outer-fold training part). Column names are checked against a whitelist.

x_i   = [svd_00..svd_{d-1}, log1p(instr_len_words), n_input_audios, n_turns, cls_* (E15 classifier)]
phi_ik = trace summary of arm k on clip i (table phi_names), standardised with train statistics
obs(s) = [x_i, m (K), Phi = [m_k * phi_ik]_k (K*d_phi), C_t (minutes), b_t / B]
"""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ALLOWED_PREFIX = ("svd_", "instr_len_words", "n_input_audios", "n_turns", "cls_")
FORBIDDEN_SUBSTR = ("complexity", "granularity", "operations", "meta_", "e10", "instruction_augmented",
                    "forced", "IF", "CR", "EM", "score", "rubric", "judge", "wall")


def check_whitelist(names, phi_names):
    for n in names:
        assert n.startswith(ALLOWED_PREFIX), "x column not whitelisted: %s" % n
        assert not any(b in n for b in FORBIDDEN_SUBSTR if b != "IF"), "forbidden x column: %s" % n
    for n in phi_names:
        assert not any(b in n for b in FORBIDDEN_SUBSTR), "forbidden phi column: %s" % n
        assert n != "modality"


class Featurizer:
    def __init__(self, svd_dim=32, use_cls=True, seed=0):
        self.svd_dim, self.use_cls, self.seed = svd_dim, use_cls, seed

    def fit(self, tab, fit_idx, arm_cols):
        fit_idx = np.asarray(fit_idx)
        texts = np.array(tab.texts)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        T = self.tfidf.fit_transform(texts[fit_idx])
        d = min(self.svd_dim, T.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=d, random_state=self.seed).fit(T)
        self.x_names = ["svd_%02d" % k for k in range(d)] + [str(n) for n in tab.x_struct_names]
        if self.use_cls:
            self.x_names += [str(n) for n in tab.x_cls_names]
        self.phi_names = list(tab.phi_names)
        check_whitelist(self.x_names, self.phi_names)
        X = self._raw_x(tab, np.arange(tab.N))
        self.x_mu = X[fit_idx].mean(0); self.x_sd = X[fit_idx].std(0) + 1e-6
        self.X = ((X - self.x_mu) / self.x_sd).astype(np.float32)          # all clips, train stats
        P = tab.phi[:, arm_cols, :].astype(np.float64)                      # [N, K, dphi]
        P[..., self.phi_names.index("span_total_sec")] = np.log1p(P[..., self.phi_names.index("span_total_sec")])
        Pf = P[fit_idx].reshape(-1, P.shape[-1])
        self.p_mu = Pf.mean(0); self.p_sd = Pf.std(0) + 1e-6
        self.PHI = ((P - self.p_mu) / self.p_sd).astype(np.float32)        # [N, K, dphi]
        self.arm_cols = list(arm_cols)
        self.dx, self.dphi, self.K = self.X.shape[1], self.PHI.shape[2], len(arm_cols)
        return self

    def _raw_x(self, tab, idx):
        T = self.tfidf.transform(np.array(tab.texts)[idx])
        S = self.svd.transform(T)
        st = tab.x_struct[idx].astype(np.float64).copy()
        st[:, 0] = np.log1p(st[:, 0])
        parts = [S, st] + ([tab.x_cls[idx]] if self.use_cls else [])
        return np.concatenate(parts, 1)

    @property
    def obs_dim(self):
        return self.dx + self.K + self.K * self.dphi + 2

    def obs(self, i, m, cum_cost, b, B):
        """i: table row, m: bool[K] executed mask."""
        m = np.asarray(m, dtype=np.float32)
        Phi = (self.PHI[i] * m[:, None]).reshape(-1)
        return np.concatenate([self.X[i], m, Phi, np.array([cum_cost, b / max(B, 1)], np.float32)]).astype(np.float32)

    def bandit_context(self, i):
        """Track A context [x_i, phi_i1..phi_iK] (all arms executed)."""
        return np.concatenate([self.X[i], self.PHI[i].reshape(-1)]).astype(np.float32)

    def obs_names(self):
        arms = ["k%d" % k for k in range(self.K)]
        return (self.x_names + ["m_" + a for a in arms]
                + ["phi_%s_%s" % (a, n) for a in arms for n in self.phi_names] + ["C_t", "b_frac"])
