# -*- coding: utf-8 -*-
"""Disk pruning: keep best.pt everywhere; keep mid.pt + final.pt only for the per-fold selected HP of the
main settings (P2/P1 grid); explore keeps best + final. Writes runs/PRUNED.txt."""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs")
sel = json.load(open(os.path.join(R, "selection.json")))
keep = set()
for st in ("P2", "P1"):
    for f, (e, c) in sel[st].items():
        keep.add(os.path.join(R, "grid", st, "f%s" % f, "e%g_c%g" % (e, c)))
n = 0; freed = 0
for p in glob.glob(os.path.join(R, "**", "*.pt"), recursive=True):
    b = os.path.basename(p); d = os.path.dirname(os.path.dirname(p))
    if b == "best.pt":
        continue
    if d in keep:
        continue
    if "/explore/" in p and b == "final.pt":
        continue
    freed += os.path.getsize(p); os.remove(p); n += 1
open(os.path.join(R, "PRUNED.txt"), "w").write("removed %d mid/final checkpoints (%.0f MB) outside the selected HP; best.pt kept for every run\n" % (n, freed / 1e6))
print(n, freed / 1e6)
