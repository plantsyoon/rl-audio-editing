"""Phase 4 공용: 데이터 읽기, 특징, 묶음 교차검증, 보상 모델 (RM0–RM7), 정책 (M0–M7), 평가. CPU 만.
특징은 추론 때 볼 수 있는 것만 쓴다 (확인기 기록, 신호 측정, 후보 출처, 기준 행동 표시). 심사기 라벨은 특징에 넣지 않는다.
"""
import itertools, json, math, os, random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge

torch.set_num_threads(8)
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
EPS = 1e-6


def load(name):
    return [json.loads(l) for l in open(os.path.join(D, name + ".jsonl"))]


# ---------- 특징 ----------
def _st(v, f, default=0.5):
    return f(v) if v else default


def feats(r, fset):
    """행 r 의 행동별 특징 행렬 (n_act, d) 와 이름. fset: F0 확인기만, F1 + 편집 값, F2 + 신호 (GB1) / 출처 (c11)."""
    X, names = [], None
    for j, a in enumerate(r["acts"]):
        v, f = a["ver"], {}
        if r["ds"] == "gb1":
            lg = lambda p: math.log(max(p, EPS))
            f["v_logscore"] = lg(v["score"])
            for k in ("pi", "pk", "di", "dk"):
                vk = [p for p in v[k] if p is not None]   # 12-02: GB1 mv 한 행동에 None 하나 (설계 자료에는 없음)
                f["v_%s_mean" % k] = _st(vk, lambda x: sum(x) / len(x))
                f["v_%s_min" % k] = _st(vk, min)
                f["v_%s_logprod" % k] = sum(lg(p) for p in vk) / 10.0
            if fset >= 1:
                s, c = a["sig"], r["ctx"]
                f["e_mag"] = s["mag"] / 20
                f["e_dmag"] = s["dmag"] / 20
                f["e_mag_up"] = s["mag"] / 20 * (c["dir"] == "+")
                f["e_mag_vol"] = s["mag"] / 20 * (c["scope"] == "volume")
                f["e_isref"] = float(j == r["ref"])
            if fset >= 2:
                f["s_clip"] = s["clip"]
                f["s_peak"] = s["peak"]
                f["s_dspan"] = abs(s["dspan"]) / 20
        else:
            for k in ("kmean", "kmin", "kmax", "fi", "fk", "hi", "hk"):
                f["v_" + k] = v[k]
            f["v_nif"] = v["nif"] / 5
            f["v_nkeep"] = v["nkeep"] / 5
            if fset >= 1:
                f["e_isref"] = float(j == r["ref"])
                f["e_nsrc"] = len(a["src"]) / 11
            if fset >= 2:
                for q in range(11):
                    f["o_src%d" % q] = float(q in a["src"]) / max(1, len(a["src"]))
        names = list(f)
        X.append([f[k] for k in names])
    return np.array(X, dtype=np.float64), names


def util(a, key):
    L = a["lab"]
    if key == "J":
        return (L["ifr"] + L["cr"]) / 2
    return L[key]


def util_round(a, key, k):
    L = a["lab"]
    if key == "J":
        return (L["if%d" % k] + L["cr%d" % k]) / 2
    return L[{"em": "em", "ifr": "if", "cr": "cr"}[key] + str(k)]


# ---------- 묶음 교차검증 ----------
def folds(rows, K=5, seed=0):
    gs = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(gs)
    f = {g: i % K for i, g in enumerate(gs)}
    return [f[r["group"]] for r in rows]


class Scaler:
    def fit(self, Xs):
        A = np.vstack(Xs)
        self.m, self.s = A.mean(0), A.std(0) + 1e-6
        return self

    def __call__(self, X):
        return (X - self.m) / self.s


# ---------- 선호 쌍 ----------
def pref_pairs(rows, Xs, pdef, margin):
    """(i_row, w, l, weight, soft_target). 묶음 균형: 한 클립의 쌍 가중치 합 = 1."""
    out = []
    for i, r in enumerate(rows):
        P = []
        for w, l in itertools.permutations(range(len(r["acts"])), 2):
            A, B = r["acts"][w], r["acts"][l]
            if pdef == "P5":    # EM 우선, EM 같으면 J 차 > margin
                de = util(A, "em") - util(B, "em")
                d = de if abs(de) > 1e-9 else (util(A, "J") - util(B, "J") if abs(util(A, "J") - util(B, "J")) > margin else 0)
            else:
                key = {"P1": "em", "P2": "ifr", "P3": "cr", "P4": "J", "PS": "soft"}[pdef]
                d = util(A, key) - util(B, key)
                if abs(d) <= max(margin, 1e-9):
                    d = 0
            if d > 0:
                # 회차 일치로 만든 soft 목표 (RM4), 회차 정보가 없으면 1
                t = 1.0
                if pdef in ("P1", "P2", "P3", "P4"):
                    key = {"P1": "em", "P2": "ifr", "P3": "cr", "P4": "J"}[pdef]
                    s = [np.sign(util_round(A, key, k) - util_round(B, key, k)) for k in (0, 1)]
                    t = sum(0.5 * (1 + x) for x in s) / 2
                P.append((i, w, l, abs(d), t))
        for p in P:
            out.append(p[:3] + (1.0 / len(P), p[3], p[4]))
    return out   # (i, w, l, clip_w, |d|, t)


# ---------- 보상 모델 ----------
class RM:
    """kind: rm0 확인기, bt 선형 BT, btw 신뢰도 가중 BT, bts soft BT, mlp MLP BT, reg 직접 회귀, emp EM 확률."""

    def __init__(self, kind, C=1.0, pdef="P1", margin=0.0, util_key="em", seed=0):
        self.kind, self.C, self.pdef, self.margin, self.util_key, self.seed = kind, C, pdef, margin, util_key, seed

    def fit(self, rows, Xs):
        if self.kind == "rm0":
            return self
        self.sc = Scaler().fit(Xs)
        Z = [self.sc(X) for X in Xs]
        if self.kind in ("bt", "btw", "bts", "mlp"):
            P = pref_pairs(rows, Xs, self.pdef, self.margin)
            if not P:
                self.w = np.zeros(Z[0].shape[1])
                return self
            dX = np.array([Z[i][w] - Z[i][l] for i, w, l, *_ in P])
            cw = np.array([p[3] for p in P])
            if self.kind == "btw":
                cw = cw * np.array([p[4] for p in P])
            if self.kind == "mlp":
                return self._fit_mlp(Z, P)
            if self.kind == "bts":     # soft 목표: 교차 엔트로피 t log σ + (1−t) log(1−σ) 를 두 방향 표본으로
                t = np.array([p[5] for p in P])
                Xa = np.vstack([dX, -dX])
                ya = np.r_[np.ones(len(P)), np.zeros(len(P))]
                sw = np.r_[cw * t, cw * (1 - t)] + 1e-9
            else:                     # 선형 BT = 절편 없는 로지스틱 회귀, 대칭 확장
                Xa = np.vstack([dX, -dX])
                ya = np.r_[np.ones(len(P)), np.zeros(len(P))]
                sw = np.r_[cw, cw]
            m = LogisticRegression(C=self.C, fit_intercept=False, max_iter=2000).fit(Xa, ya, sample_weight=sw / sw.mean())
            self.w = m.coef_[0]
            return self
        A = np.vstack(Z)
        cwt = np.concatenate([np.full(len(z), 1.0 / len(z)) for z in Z])
        y = np.array([util(a, self.util_key) for r in rows for a in r["acts"]])
        if self.kind == "reg":
            self.m = Ridge(alpha=1.0 / self.C).fit(A, y, sample_weight=cwt / cwt.mean())
        elif self.kind == "emp":
            yb = (np.array([util(a, "em") for r in rows for a in r["acts"]]) >= 0.5).astype(int)
            if yb.min() == yb.max():
                self.m = None
            else:
                self.m = LogisticRegression(C=self.C, max_iter=2000).fit(A, yb, sample_weight=cwt / cwt.mean())
        return self

    def _fit_mlp(self, Z, P):
        torch.manual_seed(self.seed)
        d = Z[0].shape[1]
        self.net = torch.nn.Sequential(torch.nn.Linear(d, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-2, weight_decay=1.0 / self.C * 1e-2)
        Xw = torch.tensor(np.array([Z[i][w] for i, w, *_ in P]), dtype=torch.float32)
        Xl = torch.tensor(np.array([Z[i][l] for i, _, l, *_ in P]), dtype=torch.float32)
        cw = torch.tensor([p[3] for p in P], dtype=torch.float32)
        for _ in range(300):
            opt.zero_grad()
            s = self.net(Xw).squeeze(-1) - self.net(Xl).squeeze(-1)
            loss = -(cw * torch.nn.functional.logsigmoid(s)).sum() / cw.sum()   # 강의 p.14 손실
            loss.backward()
            opt.step()
        return self

    def score(self, r, X):
        if self.kind == "rm0":
            if r["ds"] == "gb1":
                return np.log(np.array([a["ver"]["score"] for a in r["acts"]]) + EPS)
            return np.array([a["ver"]["kmean"] for a in r["acts"]])
        Z = self.sc(X)
        if self.kind == "mlp":
            with torch.no_grad():
                return self.net(torch.tensor(Z, dtype=torch.float32)).squeeze(-1).numpy().astype(np.float64)
        if self.kind in ("bt", "btw", "bts"):
            return Z @ self.w
        if self.kind == "reg":
            return self.m.predict(Z)
        if self.kind == "emp":
            if self.m is None:
                return np.zeros(len(Z))
            p = self.m.predict_proba(Z)[:, 1]
            return np.log(p + EPS) - np.log(1 - p + EPS)


# ---------- 정책 ----------
def ref_dist(r, eps):
    n = len(r["acts"])
    p = np.full(n, eps / n)
    p[r["ref"]] += 1 - eps
    return p


def pick_argmax(s, ref):
    """동점이면 기준 행동, 그다음 앞 번호."""
    m = s.max()
    cand = [j for j in range(len(s)) if s[j] >= m - 1e-12]
    return ref if ref in cand else cand[0]


def pol_dist(name, r, s, prm):
    """정책의 행동 분포 (결정적이면 one-hot)."""
    n = len(r["acts"])
    o = np.zeros(n)
    if name == "M0":
        o[r["ref"]] = 1
    elif name in ("M1", "M2"):
        o[pick_argmax(s, r["ref"])] = 1
    elif name == "M3":
        j = pick_argmax(s, r["ref"])
        o[j if s[j] - s[r["ref"]] > prm["tau"] else r["ref"]] = 1
    elif name == "M4":   # 정확한 KL 정책 π* ∝ π_ref exp(s/β), log 공간 (강의 p.25)
        lp = np.log(ref_dist(r, prm["eps"])) + s / prm["beta"]
        lp -= lp.max()
        o = np.exp(lp) / np.exp(lp).sum()
    return o


def kl(p, q):
    m = p > 0
    return float((p[m] * (np.log(p[m]) - np.log(q[m]))).sum())


# ---------- 매개변수 정책 (M5 REINFORCE-KL, M6 PPO-KL, M7 DPO) ----------
class LinPolicy:
    """π_θ(a|x) = softmax(log π_ref(a|x) + θ·z(x,a)). θ=0 이면 π_ref. 후보 수가 클립마다 달라 마스크 없이 클립별로 계산."""

    def __init__(self, d, seed=0):
        torch.manual_seed(seed)
        self.th = torch.zeros(d, dtype=torch.float64, requires_grad=True)

    def logp(self, Zt, lref):
        return torch.log_softmax(lref + Zt @ self.th, 0)


def train_pg(rows, Zs, R, eps, beta, algo="reinforce", iters=400, lr=0.05, seed=0, clip=0.2, kepochs=4, l2=1e-3):
    """보상 R[i] (행동별 배열, 고정 보상 모델 점수 또는 심사기 점수) 로 max E[R] − β KL(π_θ‖π_ref).
    REINFORCE: 샘플 행동 하나, 기준선 = 정책 아래 기대 보상, 점수 함수 + KL 의 정확한 기울기.
    PPO: 같은 표본으로 K 번, 비율 clip (강의 9 장), KL 벌점은 목적에 정확히 넣음."""
    rng = np.random.default_rng(seed)
    pol = LinPolicy(Zs[0].shape[1], seed)
    opt = torch.optim.Adam([pol.th], lr=lr)
    Zt = [torch.tensor(z) for z in Zs]
    Lr = [torch.tensor(np.log(ref_dist(r, eps))) for r in rows]
    Rt = [torch.tensor(x) for x in R]
    curve = []
    for it in range(iters):
        idx = rng.choice(len(rows), size=min(64, len(rows)), replace=False)
        with torch.no_grad():
            old = {i: pol.logp(Zt[i], Lr[i]) for i in idx}
            acts = {i: int(rng.choice(len(rows[i]["acts"]), p=np.exp(old[i].numpy()) / np.exp(old[i].numpy()).sum())) for i in idx}
        for _ in range(kepochs if algo == "ppo" else 1):
            opt.zero_grad()
            loss = 0.0
            for i in idx:
                lp = pol.logp(Zt[i], Lr[i])
                p = lp.exp()
                a = acts[i]
                b = float((old[i].exp() * Rt[i]).sum())      # 기준선
                adv = float(Rt[i][a]) - b
                if algo == "ppo":
                    ratio = torch.exp(lp[a] - old[i][a])
                    pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
                else:
                    pg = -lp[a] * adv
                klv = (p * (lp - Lr[i])).sum()
                loss = loss + pg + beta * klv
            loss = loss / len(idx) + l2 * (pol.th ** 2).sum()
            loss.backward()
            opt.step()
        if it % 20 == 0 or it == iters - 1:
            with torch.no_grad():
                J = np.mean([float((pol.logp(Zt[i], Lr[i]).exp() * Rt[i]).sum() - beta * (pol.logp(Zt[i], Lr[i]).exp() * (pol.logp(Zt[i], Lr[i]) - Lr[i])).sum()) for i in range(len(rows))])
            curve.append((it, J))
    return pol, curve


def train_dpo(rows, Zs, P, eps, beta, iters=300, lr=0.05, seed=0, l2=1e-3):
    """강의 p.26 DPO 손실을 유한 행동 정책에 그대로: −log σ(β[log π(w)/π_ref(w) − log π(l)/π_ref(l)])."""
    pol = LinPolicy(Zs[0].shape[1], seed)
    opt = torch.optim.Adam([pol.th], lr=lr)
    Zt = [torch.tensor(z) for z in Zs]
    Lr = [torch.tensor(np.log(ref_dist(r, eps))) for r in rows]
    W = torch.tensor([p[3] for p in P])
    curve = []
    for it in range(iters):
        opt.zero_grad()
        cache = {}
        terms = []
        for (i, w, l, *_r) in P:
            if i not in cache:
                cache[i] = pol.logp(Zt[i], Lr[i]) - Lr[i]
            h = cache[i]
            terms.append(torch.nn.functional.logsigmoid(beta * (h[w] - h[l])))
        loss = -(torch.stack(terms) * W).sum() / W.sum() + l2 * (pol.th ** 2).sum()
        loss.backward()
        opt.step()
        if it % 20 == 0 or it == iters - 1:
            curve.append((it, float(loss)))
    return pol, curve


def pol_param_dist(pol, r, Z, eps):
    with torch.no_grad():
        return pol.logp(torch.tensor(Z), torch.tensor(np.log(ref_dist(r, eps)))).exp().numpy()


# ---------- 평가 ----------
def evaluate(rows, dists, keys=("em", "ifr", "cr", "J")):
    """정책 분포 아래 기대 효용과 기준 대비 차, 교체 통계."""
    o = {k: 0.0 for k in keys}
    o.update({"d_" + k: 0.0 for k in keys})
    rep = wrong = right = 0.0
    per = []
    for r, p in zip(rows, dists):
        ref = r["ref"]
        row = {}
        for k in keys:
            u = np.array([util(a, k) for a in r["acts"]])
            v = float((p * u).sum())
            o[k] += v
            o["d_" + k] += v - u[ref]
            row[k] = v - u[ref]
        ue = np.array([util(a, "em") for a in r["acts"]])
        moved = 1 - p[ref]
        rep += moved
        wrong += float((p * (ue < ue[ref] - 1e-9)).sum())
        right += float((p * (ue > ue[ref] + 1e-9)).sum())
        per.append((r["group"], row))
    n = len(rows)
    o = {k: v / n for k, v in o.items()}
    o.update(replace=rep / n, wrong_replace=wrong / n, right_replace=right / n, n=n)
    return o, per


def boot(per, key, B=5000, seed=0):
    by = {}
    for g, row in per:
        by.setdefault(g, []).append(row[key])
    gs = sorted(by)
    rng = random.Random(seed)
    f = lambda sel: sum(sum(by[g]) for g in sel) / sum(len(by[g]) for g in sel)
    bs = sorted(f([gs[rng.randrange(len(gs))] for _ in gs]) for _ in range(B))
    return f(gs), bs[int(.025 * B)], bs[int(.975 * B) - 1]


def rm_metrics(rows, scores, key="em"):
    """쌍 정확도 (정보 있는 쌍), top-1 적중 (최고 후보 집합에 들면 적중), Spearman."""
    acc = n = hit = nh = 0
    for r, s in zip(rows, scores):
        u = np.array([util(a, key) for a in r["acts"]])
        for w, l in itertools.combinations(range(len(u)), 2):
            if abs(u[w] - u[l]) > 1e-9:
                n += 1
                acc += float(np.sign(s[w] - s[l]) == np.sign(u[w] - u[l])) if abs(s[w] - s[l]) > 1e-12 else 0.5
        if u.max() - u.min() > 1e-9:
            nh += 1
            hit += float(u[pick_argmax(s, r["ref"])] >= u.max() - 1e-9)
    return dict(pair_acc=acc / max(1, n), n_pairs=n, top1=hit / max(1, nh), n_clips_var=nh)
