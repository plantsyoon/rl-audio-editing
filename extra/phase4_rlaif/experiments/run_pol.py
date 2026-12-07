"""정책 학습 (M4 정확 KL, M5 REINFORCE-KL, M6 PPO-KL, M7 DPO, M5-GT 심사기 보상 REINFORCE) 의 OOF 비교. sealed 는 열지 않는다.
  cd ~/aecrl/phase4/rlhf && ~/aecrl/.venv/bin/python experiments/run_pol.py c11
보상 모델 두 개: PROTOCOL 2 절이 고른 것 (cv_<ds>.md 끝 줄) 과 선호 기반 최선 (bt 가운데 ΔJ 최대).
출력: results/pol_<ds>.json, results/pol_<ds>.md, checkpoints/pol_<ds>_<rm>_<method>_fold<k>.pt (θ), 학습 곡선은 json 안.
"""
import json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, "experiments")
import lib as L  # noqa: E402

DS = sys.argv[1]
rows = [r for r in L.load(DS) if r["half"] == ("train" if DS == "c11" else "design")]
F = L.folds(rows)
K = 5
EPS_REF = 0.1
cv = json.load(open("results/cv_%s.json" % DS))


def best_of(pred):
    c = [r for r in cv if pred(r)]
    def key(r):
        ok = [v for v in r["pol"].values() if v["d_em"] >= -1e-12]
        return max([v["d_J"] for v in ok] or [-9])
    return max(c, key=key)


SEL = best_of(lambda r: True)
BTB = best_of(lambda r: r["rm"] in ("bt", "btw", "bts", "mlp"))
RMS = [("sel_" + SEL["rm"], SEL), ("pref_" + BTB["rm"], BTB)]
os.makedirs("checkpoints", exist_ok=True)


def main():
    t0 = time.time()
    res = {}
    for tag, rc in RMS:
        Xs = [L.feats(r, rc["fs"])[0] for r in rows]
        for beta in (0.3, 1.0, 3.0):
            D = {m: [None] * len(rows) for m in ("M4", "M5", "M6", "M7", "M5GT")}
            curves = {m: [] for m in D}
            kls = {m: [] for m in D}
            gap = []
            for k in range(K):
                tr = [i for i in range(len(rows)) if F[i] != k]
                te = [i for i in range(len(rows)) if F[i] == k]
                Rtr = [rows[i] for i in tr]
                rm = L.RM(rc["rm"], **rc["kw"]).fit(Rtr, [Xs[i] for i in tr])
                sc = rm.sc if hasattr(rm, "sc") else L.Scaler().fit([Xs[i] for i in tr])
                Ztr = [sc(Xs[i]) for i in tr]
                Rw = [rm.score(rows[i], Xs[i]) for i in tr]                       # 학습 보상 = 고정 보상 모델 점수
                Rgt = [np.array([L.util(a, "J") for a in rows[i]["acts"]]) / 0.1 for i in tr]   # 심사기 J (단위를 로짓 크기로)
                pol5, c5 = L.train_pg(Rtr, Ztr, Rw, EPS_REF, beta, "reinforce", seed=k)
                pol6, c6 = L.train_pg(Rtr, Ztr, Rw, EPS_REF, beta, "ppo", iters=200, seed=k)
                polg, cg = L.train_pg(Rtr, Ztr, Rgt, EPS_REF, beta, "reinforce", seed=k)
                P = L.pref_pairs(Rtr, [Xs[i] for i in tr], "P5", 0.05)
                pol7, c7 = L.train_dpo(Rtr, Ztr, P, EPS_REF, beta, seed=k)
                for m, p, c in (("M5", pol5, c5), ("M6", pol6, c6), ("M7", pol7, c7), ("M5GT", polg, cg)):
                    curves[m].append(c)
                    torch.save(p.th.detach(), "checkpoints/pol_%s_%s_%s_b%g_fold%d.pt" % (DS, tag, m, beta, k))
                for i in te:
                    z = sc(Xs[i])
                    s = rm.score(rows[i], Xs[i])
                    D["M4"][i] = L.pol_dist("M4", rows[i], s, dict(beta=beta, eps=EPS_REF))
                    for m, p in (("M5", pol5), ("M6", pol6), ("M7", pol7), ("M5GT", polg)):
                        D[m][i] = L.pol_param_dist(p, rows[i], z, EPS_REF)
                    gap.append(L.kl(D["M4"][i], D["M5"][i] + 1e-12))
            ent = {}
            for m in D:
                ev, per = L.evaluate(rows, D[m])
                ev["kl_ref"] = float(np.mean([L.kl(d, L.ref_dist(r, EPS_REF)) for d, r in zip(D[m], rows)]))
                ev["ci_J"] = L.boot(per, "J")
                ev["ci_em"] = L.boot(per, "em")
                ent[m] = ev
            ent["KL(M4||M5) 평균"] = float(np.mean(gap))
            ent["curves"] = {m: curves[m][0] for m in curves if curves[m]}   # M4 는 닫힌 꼴이라 곡선 없음
            res["%s b%g" % (tag, beta)] = ent
            print(tag, beta, {m: round(100 * ent[m]["d_J"], 2) for m in D}, "KL(M4||M5)", round(ent["KL(M4||M5) 평균"], 4), "%.0fs" % (time.time() - t0), flush=True)
    json.dump(dict(rms={t: dict(rm=r["rm"], kw=r["kw"], fs=r["fs"]) for t, r in RMS}, res=res), open("results/pol_%s.json" % DS, "w"), ensure_ascii=False)
    ref = L.evaluate(rows, [L.pol_dist("M0", r, None, {}) for r in rows])[0]
    lines = ["# 정책 학습 OOF, %s (클립 %d). 보상 모델: %s" % (DS, len(rows), {t: (r["rm"], r["kw"], "F%d" % r["fs"]) for t, r in RMS}), "",
             "기준 M0: EM %.2f IF %.2f CR %.2f J %.2f. π_ref = 기준 행동 0.9 + 균등 0.1." % tuple(100 * ref[k] for k in ("em", "ifr", "cr", "J")), "",
             "| 보상 | β | 정책 | ΔEM [95%] | ΔIF | ΔCR | ΔJ [95%] | KL(π‖π_ref) | 교체 | 잘못 교체 |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, ent in res.items():
        tag, b = key.rsplit(" b", 1)
        for m in ("M4", "M5", "M6", "M7", "M5GT"):
            v = ent[m]
            lines.append("| %s | %s | %s | %+.2f [%+.2f, %+.2f] | %+.2f | %+.2f | %+.2f [%+.2f, %+.2f] | %.3f | %.2f | %.2f |" % (
                tag, b, m, 100 * v["d_em"], 100 * v["ci_em"][1], 100 * v["ci_em"][2], 100 * v["d_ifr"], 100 * v["d_cr"],
                100 * v["d_J"], 100 * v["ci_J"][1], 100 * v["ci_J"][2], v["kl_ref"], v["replace"], v["wrong_replace"]))
        lines.append("| %s | %s | KL(M4‖M5) | %.4f | | | | | | |" % (tag, b, ent["KL(M4||M5) 평균"]))
    open("results/pol_%s.md" % DS, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
