# -*- coding: utf-8 -*-
"""seqenv pilot 735 노드(judge 채점된 STOP 출력)에 CPU 대리지표를 계산한다. usage: python proxy_judge.py --part=i/n
사전 정의 (결과 보기 전, 2026-11-28 15:05). x0 = 그 clip 의 원본 입력 (S0 의 STOP 출력).
  wave_db   : 10log10(E[(y-x0)^2]/E[x0^2])  (길이가 다르면 짧은 쪽에 맞춤, length_changed 표시)
  mix_db    : RMS 변화 dB
  chg_frac  : 100 ms 프레임 중 |y-x0| 에너지가 그 프레임 x0 에너지보다 -30 dB 이상인 비율
  voc_db, nov_db : HTDemucs-6s 로 다시 분리한 vocals / (y - vocals) 의 RMS 변화 dB (분리 대리)
  abs_stem  : |voc_db| + |nov_db|
CLAP 은 clap_judge.py 에서 따로."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, soundfile as sf
import toolrl_lib as L
NODES = os.path.expanduser("~/aecrl/phase2/seqenv/pilot/nodes_all.jsonl")
OUT = os.path.expanduser("~/aecrl/phase2/toolrl/proxy_judge")
os.makedirs(OUT, exist_ok=True)

def frames_changed(y, x, sr):
    h = int(0.1 * sr); n = min(len(y), len(x)) // h
    if n == 0: return float("nan")
    a = L.C._2d(y)[:n * h].mean(1).reshape(n, h); b = L.C._2d(x)[:n * h].mean(1).reshape(n, h)
    e = np.mean((a - b) ** 2, 1); ex = np.mean(b ** 2, 1) + 1e-12
    return float(np.mean(e / ex > 10 ** (-3)))

def main():
    part = [a for a in sys.argv if a.startswith("--part=")]
    pi, pn = (map(int, part[0][7:].split("/")) if part else (0, 1))
    rows = [json.loads(l) for l in open(NODES)]
    x0p = {r["clip_id"]: r["stop_output_wav"] for r in rows if r["node"] == "S0"}
    clips = sorted({r["clip_id"] for r in rows})[pi::pn]
    with open(os.path.join(OUT, "proxies_part%d.jsonl" % pi), "w") as f:
        for c in clips:
            x0, sr = sf.read(x0p[c], always_2d=True, dtype="float64")
            s0 = L.stems(x0, sr, "htd")
            for r in [r for r in rows if r["clip_id"] == c]:
                y, s = sf.read(r["stop_output_wav"], always_2d=True, dtype="float64")
                if s != sr: y = L._rs(y, s, sr)
                lc = abs(len(y) - len(x0)) > int(0.01 * sr)
                yy = L.C._fit_len(L.C._fit_ch(y, x0.shape[1]), len(x0))
                st = L.stems(y if not lc else y, sr, "htd")
                rec = dict(clip=c, node=r["node"], category=r["category"], hash=r["stop_output_hash"], IF=r["IF"], CR=r["CR"], EM=r["EM"],
                           IF_v1=r["reward_components"].get("IF_v1"), CR_v1=r["reward_components"].get("CR_v1"),
                           IF_v23=r["reward_components"].get("IF_v23"), CR_v23=r["reward_components"].get("CR_v23"),
                           length_changed=bool(lc),
                           wave_db=round(L.lvl(yy - x0) - L.lvl(x0), 2), mix_db=round(L.lvl(y) - L.lvl(x0), 2),
                           chg_frac=round(frames_changed(yy, x0, sr), 4),
                           voc_db=round(L.lvl(st["vocals"]) - L.lvl(s0["vocals"]), 2),
                           nov_db=round(L.lvl(st["novocal"]) - L.lvl(s0["novocal"]), 2))
                rec["abs_stem"] = round(abs(rec["voc_db"]) + abs(rec["nov_db"]), 2)
                f.write(json.dumps(rec) + "\n"); f.flush()
            print("clip done", c, flush=True)

if __name__ == "__main__":
    main()
