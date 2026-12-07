"""PROTOCOL 3 절 + FREEZE.json: c11 sealed 69 에서 한 번 잰다. FREEZE.json 에 적힌 비교군만, 적힌 설정 그대로 돌린다 (여기서 고르지 않음).
  cd ~/aecrl/phase4/rlhf && ~/aecrl/.venv/bin/python experiments/run_sealed.py
학습은 c11 train 183 전체. 정책 학습 (M5, M6, M7, M5GT) 은 seed 5 개 (0–4) 의 정책 분포 평균으로 잰다.
GB1 eval·mv 는 이미 본 자료라 참고값 (GB1 design 으로 학습, 같은 FREEZE 의 gb1 항목).
출력: results/sealed.json, results/sealed.md, checkpoints/final_<ds>_<name>_s<seed>.pt
"""
import hashlib, json, sys

import numpy as np
import torch

sys.path.insert(0, "experiments")
import lib as L  # noqa: E402

FZ = json.load(open("docs/FREEZE.json"))


def run(ds, train_half, test_halves):
    allr = L.load(ds)
    tr = [r for r in allr if r["half"] == train_half]
    cfg = FZ[ds]
    out = {}
    fitted = {}
    for c in cfg["comparators"]:
        fs = c["fs"]
        Xtr = [L.feats(r, fs)[0] for r in tr]
        rm = L.RM(c["rm"], **c["kw"]).fit(tr, Xtr)
        pols = []
        if c["policy"] in ("M5", "M6", "M7", "M5GT"):
            sc = rm.sc if hasattr(rm, "sc") else L.Scaler().fit(Xtr)
            Ztr = [sc(x) for x in Xtr]
            for seed in range(5):
                if c["policy"] == "M7":
                    P = L.pref_pairs(tr, Xtr, "P5", 0.05)
                    p, _ = L.train_dpo(tr, Ztr, P, c["eps"], c["beta"], seed=seed)
                elif c["policy"] == "M5GT":
                    R = [np.array([L.util(a, "J") for a in r["acts"]]) / 0.1 for r in tr]
                    p, _ = L.train_pg(tr, Ztr, R, c["eps"], c["beta"], "reinforce", seed=seed)
                else:
                    R = [rm.score(r, x) for r, x in zip(tr, Xtr)]
                    p, _ = L.train_pg(tr, Ztr, R, c["eps"], c["beta"], "reinforce" if c["policy"] == "M5" else "ppo",
                                      iters=400 if c["policy"] == "M5" else 200, seed=seed)
                torch.save(p.th.detach(), "checkpoints/final_%s_%s_s%d.pt" % (ds, c["name"].replace(" ", "_"), seed))
                pols.append((p, sc))
        fitted[c["name"]] = (c, rm, pols)
    for th in test_halves:
        te = [r for r in allr if r["half"] == th]
        res = {}
        for name, (c, rm, pols) in fitted.items():
            S = [rm.score(r, L.feats(r, c["fs"])[0]) for r in te]
            if pols:
                D = [np.mean([L.pol_param_dist(p, r, sc(L.feats(r, c["fs"])[0]), c["eps"]) for p, sc in pols], 0) for r in te]
            else:
                prm = {k: c[k] for k in ("tau", "beta", "eps") if k in c}
                D = [L.pol_dist(c["policy"], r, s, prm) for r, s in zip(te, S)]
            ev, per = L.evaluate(te, D)
            for k in ("em", "ifr", "cr", "J"):
                ev["ci_" + k] = L.boot(per, k)
            ev["rm_J"] = L.rm_metrics(te, S, "J")
            ev["rm_em"] = L.rm_metrics(te, S, "em")
            ev["kl_ref"] = float(np.mean([L.kl(d, L.ref_dist(r, 0.1)) for d, r in zip(D, te)]))
            ev["role"] = c["role"]
            res[name] = ev
        ref = L.evaluate(te, [L.pol_dist("M0", r, None, {}) for r in te])[0]
        out[th] = dict(n=len(te), groups=len({r["group"] for r in te}), ref=ref, res=res)
    return out


def main():
    fz = open("docs/FREEZE.json", "rb").read()
    O = {"freeze_sha256": hashlib.sha256(fz).hexdigest(), "c11": run("c11", "train", ["sealed"]), "gb1": run("gb1", "design", ["eval", "mv"])}
    json.dump(O, open("results/sealed.json", "w"), ensure_ascii=False, indent=1)
    Ln = ["# 최종 평가 (FREEZE sha256 %s)" % O["freeze_sha256"][:12],
          "c11 sealed = 이 연구 개발에 안 쓴 내부 보류 (11-20 selcheck 집계에는 들어 있었음). GB1 eval·mv = 이미 본 자료, 참고값.", ""]
    for ds in ("c11", "gb1"):
        for th, e in O[ds].items():
            r0 = e["ref"]
            Ln += ["## %s %s (클립 %d, 묶음 %d). 기준: EM %.2f IF %.2f CR %.2f J %.2f" % (ds, th, e["n"], e["groups"], *(100 * r0[k] for k in ("em", "ifr", "cr", "J"))), "",
                   "| 이름 | 역할 | ΔJ [95%] | ΔEM [95%] | ΔIF [95%] | ΔCR [95%] | KL(π‖π_ref) | 교체 | 잘못 교체 | 바른 교체 | 쌍정확 J | top1 J |",
                   "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for name, v in e["res"].items():
                f = lambda k: "%+.2f [%+.2f, %+.2f]" % tuple(100 * x for x in v["ci_" + k])
                Ln.append("| %s | %s | %s | %s | %s | %s | %.3f | %.2f | %.2f | %.2f | %.3f | %.3f |" % (
                    name, v["role"], f("J"), f("em"), f("ifr"), f("cr"), v["kl_ref"], v["replace"], v["wrong_replace"], v["right_replace"],
                    v["rm_J"]["pair_acc"], v["rm_J"]["top1"]))
            Ln.append("")
    open("results/sealed.md", "w").write("\n".join(Ln) + "\n")
    print("\n".join(Ln))


if __name__ == "__main__":
    main()
