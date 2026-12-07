import sys, time, os
sys.path.insert(0, os.path.expanduser("~/aec-work/newarch/src/perception")); sys.path.insert(0, os.path.expanduser("~/aec-work/newarch/src"))
t = time.time(); import perception_server as P; print("import", round(time.time() - t, 1), "DEV", P.DEV)
wav = os.path.expanduser("~/aec/MMAE_data/wav/69e89805bd490e32ff0d3c90/audio1.wav")
for k in range(2):
    t = time.time(); r = P.clap_detect(wav, "dog barking", 5, None, None); print("clap_detect", round(time.time() - t, 2), str(r)[:200])
t = time.time(); r = P.clap_describe(wav, "what sounds are there", None, None); print("describe", round(time.time() - t, 2), str(r)[:200])
for g in ("word", "segment"):
    t = time.time(); r = P.whisper_transcribe(wav, g, None, None); print("transcribe", g, round(time.time() - t, 2), str(r)[:300])
try:
    t = time.time(); r = P.analyze_music(P.Req(audio_path=wav)); print("analyze_music", round(time.time() - t, 2), str(r)[:300])
except Exception as e: print("analyze_music err", repr(e)[:200])
print("diarize avail", P.diarize_available())
