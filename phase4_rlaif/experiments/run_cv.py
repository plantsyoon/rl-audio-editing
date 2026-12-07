"""보상 모델 (RM0–RM7) 과 정책 (M0–M4) 을 원본 묶음 5-fold OOF 로 잰다. PROTOCOL.md 2 절. sealed 는 열지 않는다.
  cd ~/aecrl/phase4/rlhf && ~/aecrl/.venv/bin/python experiments/run_cv.py c11|gb1
출력: results/cv_<ds>.json, results/cv_<ds>.md
"""
import json, sys, time

import numpy as np

sys.path.insert(0, "experiments")
import lib as L  # noqa: E402

DS = sys.argv[1]
rows = [r for r in L.load(DS) if r["half"] == ("train" if DS == "c11" else "design")]
F = L.folds(rows)
K = 5

CFG = [("rm0", {}, 0)]
for fs in (0, 1, 2):
    for C in (0.1, 1.0):
        for pdef, m in (("P1", 0), ("P2", 0.05), ("P3", 0.05), ("P4", 0.0), ("P4", 0.05), ("P5", 0.05)) + ((("PS", 0.05),) if DS == "gb1" else ()):
            CFG.append(("bt", dict(C=C, pdef=pdef, margin=m), fs))
        CFG.append(("btw", dict(C=C, pdef="P4", margin=0.0), fs))
        CFG.append(("bts", dict(C=C, pdef="P4", margin=0.0), fs))
        CFG.append(("reg", dict(C=C, util_key="J"), fs))
        CFG.append(("reg", dict(C=C, util_key="em"), fs))
        CFG.append(("emp", dict(C=C), fs))
    CFG.append(("mlp", dict(C=1.0, pdef="P4", margin=0.0), fs))

POL = [("M2", {})] + [("M3", dict(tau=t)) for t in (0.0, 0.5, 1.0)] + [("M4", dict(beta=b, eps=0.1)) for b in (0.3, 1.0, 3.0)]


def oof_scores(kind, kw, fs):
    S = [None] * len(rows)
    Xs = [L.feats(r, fs)[0] for r in rows]
    for k in range(K):
        tr = [i for i in range(len(rows)) if F[i] != k]
        te = [i for i in range(len(rows)) if F[i] == k]
        m = L.RM(kind, **kw).fit([rows[i] for i in tr], [Xs[i] for i in tr])
        for i in te:
            S[i] = m.score(rows[i], Xs[i])
    return S


def main():
    t0 = time.time()
    out = []
    for kind, kw, fs in CFG:
        S = oof_scores(kind, kw, fs)
        rec = dict(rm=kind, kw=kw, fs=fs, rm_em=L.rm_metrics(rows, S, "em"), rm_J=L.rm_metrics(rows, S, "J"))
        rec["pol"] = {}
        for name, prm in POL:
            D = [L.pol_dist(name, r, s, prm) for r, s in zip(rows, S)]
            ev, per = L.evaluate(rows, D)
            ev["kl"] = float(np.mean([L.kl(d, L.ref_dist(r, 0.1)) if name == "M4" else 0.0 for d, r in zip(D, rows)]))
            rec["pol"]["%s %s" % (name, json.dumps(prm))] = ev
        out.append(rec)
    json.dump(out, open("results/cv_%s.json" % DS, "w"), ensure_ascii=False, indent=0)
    # 표: 각 설정의 가장 좋은 정책 (PROTOCOL 2 절 기준: J 차 최대, EM 차 ≥ 0)
    ref = L.evaluate(rows, [L.pol_dist("M0", r, None, {}) for r in rows])[0]
    lines = ["# OOF 5-fold, %s (클립 %d, 묶음 %d), %.0f 초" % (DS, len(rows), len({r["group"] for r in rows}), time.time() - t0), "",
             "기준 정책 M0: EM %.2f IF %.2f CR %.2f J %.2f" % tuple(100 * ref[k] for k in ("em", "ifr", "cr", "J")), "",
             "| RM | 설정 | F | 쌍정확 EM | 쌍정확 J | top1 J | 최선 정책 | ΔEM | ΔIF | ΔCR | ΔJ | 교체 | 잘못 교체 |",
             "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    best = None
    for rec in out:
        ok = [(k, v) for k, v in rec["pol"].items() if v["d_em"] >= -1e-12]
        k, v = max(ok or rec["pol"].items(), key=lambda kv: kv[1]["d_J"])
        rec["best"] = (k, v)
        lines.append("| %s | %s | F%d | %.3f | %.3f | %.3f | %s | %+.2f | %+.2f | %+.2f | %+.2f | %.2f | %.2f |" % (
            rec["rm"], json.dumps(rec["kw"], ensure_ascii=False), rec["fs"], rec["rm_em"]["pair_acc"], rec["rm_J"]["pair_acc"], rec["rm_J"]["top1"],
            k, 100 * v["d_em"], 100 * v["d_ifr"], 100 * v["d_cr"], 100 * v["d_J"], v["replace"], v["wrong_replace"]))
        if ok and (best is None or v["d_J"] > best[2]["d_J"] + 1e-12):
            best = (rec, k, v)
    lines += ["", "PROTOCOL 2 절로 고른 것: %s %s F%d / %s (ΔJ %+.2f, ΔEM %+.2f)" % (
        best[0]["rm"], json.dumps(best[0]["kw"], ensure_ascii=False), best[0]["fs"], best[1], 100 * best[2]["d_J"], 100 * best[2]["d_em"])]
    open("results/cv_%s.md" % DS, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-3:]))


if __name__ == "__main__":
    main()
