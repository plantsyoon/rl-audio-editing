# -*- coding: utf-8 -*-
"""C1 비-RL 강한 기준선: 원본 줄기(HTDemucs)로 한 번에 y = g_v·vocals + g_m·novocal 을 만들고,
피크가 0.99 를 넘으면 전체를 한 번 줄인다 (중간 soft clip 없음 = 순서 없음). 2차원 격자 탐색.
같은 평가 (htd 재분리, 같은 R) 로 tree DP 최선과 비교한다."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, soundfile as sf
import toolrl_lib as L
import eval_metrics as EM
od = os.path.join(L.ROOT, "pilot", "out", "C1A"); os.makedirs(od, exist_ok=True)
x0, sr = sf.read(os.path.join(L.ROOT, "pilot", "out", "C1", "S0.wav"), always_2d=True, dtype="float64")
st = L.stems(x0, sr, "htd"); st0 = {"htd": st}
res = []
for gv in (0, 3, 6, 10, 15):
    for gm in (0, -6, -10, -15, -30):
        y = st["vocals"] * 10 ** (gv / 20) + st["novocal"] * 10 ** (gm / 20)
        pk = float(np.max(np.abs(y))); s = min(1.0, 0.98 / pk)
        y = y * s
        p = os.path.join(od, "v%+d_m%+d.wav" % (gv, gm)); sf.write(p, y, sr, subtype="PCM_16")
        y2, _ = sf.read(p, always_2d=True, dtype="float64")
        m = EM.metrics("C1", x0, y2, sr, st0, {"htd": L.stems(y2, sr, "htd")}, ["htd"])
        res.append(dict(exp="v%+d_m%+d" % (gv, gm), gv=gv, gm=gm, scale_db=round(20 * np.log10(s), 2), R=m["R"]["htd"], G=m["G"]["htd"], P=m["P"]["htd"],
                        delta=m["delta"]["htd"], md5=L.md5f(p)))
        print(res[-1]["exp"], res[-1]["scale_db"], res[-1]["R"], flush=True)
json.dump(res, open(os.path.join(od, "analytic.json"), "w"), indent=1)
b = max(res, key=lambda r: r["R"]); print("best", b["exp"], b["R"])
