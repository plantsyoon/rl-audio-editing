"""4 절: 신탁 여지와 심사기 흔들림. CPU, 라벨만 읽음 (모델 없음).
  cd ~/aecrl/phase4/rlhf && ~/aecrl/.venv/bin/python experiments/headroom.py > results/headroom.txt
- naive 신탁: 두 회차 평균으로 고르고 같은 값으로 잼 (부풀려짐, 상한으로 쓰지 않음).
- 교차 신탁: 회차 k 로 고르고 (동점은 기준, 그다음 앞 번호) 회차 1−k 로 잰 뒤 두 방향 평균. 남은 편향: 같은 날·같은 심사기의 두 회차라 날짜 흔들림은 못 걷어 냄.
- sealed 는 열지 않는다 (train/design 과 이미 본 eval·mv 만).
"""
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "experiments")
import lib as L  # noqa: E402

KEYS = ("em", "ifr", "cr", "J")


def run(rows, title):
    print("## %s (클립 %d, 묶음 %d)" % (title, len(rows), len({r["group"] for r in rows})))
    S = {k: defaultdict(float) for k in KEYS}
    cat = defaultdict(lambda: defaultdict(float))
    for r in rows:
        v = L.RM("rm0").score(r, None)
        jv = L.pick_argmax(v, r["ref"])
        for k in KEYS:
            u = np.array([L.util(a, k) for a in r["acts"]])
            S[k]["ref"] += u[r["ref"]]
            S[k]["verifier"] += u[jv]
            S[k]["naive"] += u.max()
            cx = 0.0
            for q in (0, 1):
                uq = np.array([L.util_round(a, k, q) for a in r["acts"]])
                uo = np.array([L.util_round(a, k, 1 - q) for a in r["acts"]])
                cx += uo[L.pick_argmax(uq, r["ref"])] / 2
            S[k]["cross"] += cx
            if k == "em":
                c = cat[r["cat"]]
                c["n"] += 1
                c["ref"] += u[r["ref"]]
                c["ver"] += u[jv]
                c["cross"] += cx
    n = len(rows)
    print("| 지표 | 기준 | 확인기 argmax | 교차 신탁 | naive 신탁 | 여지 (교차−기준) | 확인기 차 (교차−확인기) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for k in KEYS:
        s = {a: 100 * b / n for a, b in S[k].items()}
        print("| %s | %.2f | %.2f | %.2f | %.2f | %+.2f | %+.2f |" % (k, s["ref"], s["verifier"], s["cross"], s["naive"], s["cross"] - s["ref"], s["cross"] - s["verifier"]))
    print("\n카테고리별 EM (기준 / 확인기 / 교차 신탁, %%):")
    for c, d in sorted(cat.items(), key=lambda x: -x[1]["n"]):
        m = d["n"]
        print("  %-7s n %3d | %.1f / %.1f / %.1f | 여지 %+.1f" % (c, m, 100 * d["ref"] / m, 100 * d["ver"] / m, 100 * d["cross"] / m, 100 * (d["cross"] - d["ref"]) / m))
    # 심사기 흔들림: 같은 출력의 두 회차 EM 이 다른 비율, 회차 간 선호 뒤집힘
    flip = tot = 0
    pf = pt = 0
    for r in rows:
        for a in r["acts"]:
            tot += 1
            flip += a["lab"]["em0"] != a["lab"]["em1"]
        for i in range(len(r["acts"])):
            for j in range(i + 1, len(r["acts"])):
                d0 = r["acts"][i]["lab"]["em0"] - r["acts"][j]["lab"]["em0"]
                d1 = r["acts"][i]["lab"]["em1"] - r["acts"][j]["lab"]["em1"]
                if d0 != 0 or d1 != 0:
                    pt += 1
                    pf += d0 != d1
    print("\n심사기 흔들림: 같은 출력의 EM 이 두 회차에서 다름 %d / %d (%.1f%%). EM 이 갈리는 쌍 가운데 두 회차 판단이 같지 않은 쌍 %d / %d (%.1f%%)\n" % (
        flip, tot, 100 * flip / max(1, tot), pf, pt, 100 * pf / max(1, pt)))


def main():
    g, c = L.load("gb1"), L.load("c11")
    run([r for r in c if r["half"] == "train"], "c11 train (11 후보 고유 파형)")
    run([r for r in g if r["half"] == "design"], "GB1 design (게인 6 팔)")
    run([r for r in g if r["half"] == "eval"], "GB1 eval (이미 본 적 있음)")
    run([r for r in g if r["half"] == "mv"], "GB1 mirror_val (이미 판정에 씀)")


if __name__ == "__main__":
    main()
