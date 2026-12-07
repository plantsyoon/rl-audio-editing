"""sealed 평가 전에 FREEZE.json 을 만든다. 모든 선택은 OOF 결과 (cv_*.json, pol_*.json) 와 PROTOCOL 2 절 규칙으로만 한다 (sealed 안 봄).
  cd ~/aecrl/phase4/rlhf && ~/aecrl/.venv/bin/python experiments/build_freeze.py
규칙: J 차 최대, 단 EM 차 점추정 ≥ 0. 같은 값이면 앞의 것 (작은 β).
"""
import json


def best_pol(rec):
    ok = [(k, v) for k, v in rec["pol"].items() if v["d_em"] >= -1e-12]
    return max(ok or rec["pol"].items(), key=lambda kv: kv[1]["d_J"])


def build(ds):
    cv = json.load(open("results/cv_%s.json" % ds))
    pol = json.load(open("results/pol_%s.json" % ds))
    key = lambda r: best_pol(r)[1]["d_J"]
    sel = max(cv, key=key)
    reg = max([r for r in cv if r["rm"] == "reg" and r["kw"].get("util_key") == "J"], key=key)
    pref = max([r for r in cv if r["rm"] in ("bt", "btw", "bts", "mlp")], key=key)
    base = lambda r: dict(rm=r["rm"], kw=r["kw"], fs=r["fs"])

    def pp(r):
        k = best_pol(r)[0]
        name, prm = k.split(" ", 1)
        return dict(policy=name, **json.loads(prm))

    comps = [dict(name="RM0 확인기 argmax", role="기존 확인기", rm="rm0", kw={}, fs=0, policy="M2"),
             dict(name="RM6 직접 회귀 J", role="직접 지도학습", **base(reg), **pp(reg)),
             dict(name="BT 선호 RM", role="선호 학습", **base(pref), **pp(pref)),
             dict(name="주: 고른 RM + 고른 정책", role="확증 (주)", **base(sel), **pp(sel)),
             dict(name="고른 RM argmax", role="보상 모델만", **base(sel), policy="M2")]
    tag = "sel_" + sel["rm"]
    for m in ("M4", "M5", "M6", "M7", "M5GT"):
        cand = []
        for k, ent in pol["res"].items():
            t, b = k.rsplit(" b", 1)
            if t != tag:
                continue
            v = ent[m]
            if v["d_em"] >= -1e-12:
                cand.append((v["d_J"], -float(b), float(b)))
        if not cand:
            cand = [(ent[m]["d_J"], -float(k.rsplit(" b", 1)[1]), float(k.rsplit(" b", 1)[1])) for k, ent in pol["res"].items() if k.startswith(tag + " ")]
        beta = max(cand)[2]
        role = {"M4": "정확한 KL 해", "M5": "REINFORCE-KL", "M6": "PPO-KL", "M7": "DPO", "M5GT": "심사기 보상 REINFORCE (보상 모델 없음)"}[m]
        comps.append(dict(name="%s β%g" % (m, beta), role=role, **base(sel), policy=m, beta=beta, eps=0.1))
    return dict(comparators=comps)


def main():
    F = {"c11": build("c11"), "gb1": build("gb1"),
         "primary_metric": "J = (IF + CR)/2 의 기준 정책 대비 차. 보조: EM, IF, CR",
         "stats": "원본 묶음 부트스트랩 5000, seed 0, 95% 구간. 정책 학습은 seed 0–4 정책 분포 평균",
         "pi_ref": "기준 행동 0.9 + 균등 0.1 (eps 0.1)",
         "sealed": "c11 sealed 69 (split.json sha256 80cdaad3…), 한 번만. 이후 튜닝 없음"}
    json.dump(F, open("docs/FREEZE.json", "w"), ensure_ascii=False, indent=1)
    for ds in ("c11", "gb1"):
        for c in F[ds]["comparators"]:
            print(ds, c["name"], c["role"], c["rm"], c["kw"], "F%d" % c["fs"], c["policy"], {k: c[k] for k in ("tau", "beta", "eps") if k in c})


if __name__ == "__main__":
    main()
