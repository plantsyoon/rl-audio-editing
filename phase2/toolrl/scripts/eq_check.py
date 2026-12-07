# eq 도구(기본판 = V40L, AGENT_EQ_FIX 꺼짐)의 실제 대역 변화: 출력 vs 원본의 대역 에너지 차 (dB)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt
import toolrl_lib as L
def band(x, sr, lo, hi):
    s = L.C._2d(x).mean(1); sos = butter(4, [lo/(sr/2), min(hi, sr/2-1)/(sr/2)], btype="band", output="sos")
    return 10*np.log10(np.mean(sosfiltfilt(sos, s)**2)+1e-20)
x, sr = sf.read("pilot/out/C2/S0.wav", always_2d=True)
for name, A in [("bass_boost(+6 nominal)", {"preset":"bass_boost"}), ("treble_boost(+6)", {"preset":"treble_boost"}), ("bright(+4)", {"preset":"bright"}), ("treble_cut(-6)", {"preset":"treble_cut"}), ("bass_cut(-6)", {"preset":"bass_cut"})]:
    for fix in ("0", "1"):
        os.environ["AGENT_EQ_FIX"] = fix
        y = L.D.eq(x, sr, A, {"start": None, "end": None})["y"]
        print(name, "EQ_FIX=%s" % fix, " 20-250: %+.2f  4k-16k: %+.2f  3k-16k: %+.2f dB" % (band(y,sr,20,250)-band(x,sr,20,250), band(y,sr,4000,16000)-band(x,sr,4000,16000), band(y,sr,3000,16000)-band(x,sr,3000,16000)))
