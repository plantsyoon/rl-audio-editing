"""Pick ONE real false-prestop example (no fabrication), by a fixed rule, from REINFORCE seed-0 OOF decisions.
Input (read-only copy of server result.json test_best, fold 0-4, seed 0): figure_data/server_copies/reinforce_s0_oof/test_best_s0.json
Classification = phase2/reward/a4_identity.py (C2b: identity submitted with no arm executed, and the best logged
edit arm beats identity in majority per-clip J contribution).
Rule: among C2b clips, take the one whose IF gain (IF of the best-J edit arm - IF of identity) is closest to the median
IF gain over all C2b clips; ties -> smallest table row. Output: figure_data/prestop_example.json"""
import json, os, sys, io
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "..")
sys.path.insert(0, os.path.join(R, "aecrl"))
from rl.data import Table, DEP, reward_matrix
tab = Table(os.path.join(R, "aecrl", "data"))
cols = tab.arm_cols(DEP); ALL = [0] + cols
src = json.load(open(os.path.join(H, "..", "figure_data", "server_copies", "reinforce_s0_oof", "test_best_s0.json"), encoding="utf-8"))
recs = []
for f in range(5):
    d = src[str(f)]
    ids = tab.split_ids("outer_train", f); fit = tab.idx(ids)
    Rm, _ = reward_matrix(tab, fit, kind="maj")
    for row, ch, c in zip(d["rows"], d["choice"], d["cost"]):
        J = 100 * Rm[row, ALL]
        if ch == 0 and c == 0 and J[1:].max() > J[0] + 1e-12:
            a = ALL[1 + int(np.argmax(J[1:]))]
            recs.append(dict(fold=f, row=int(row), id=tab.ids[row], arm=tab.arms[a],
                             IF_id=float(tab.IF[row, 0]), CR_id=float(tab.CR[row, 0]),
                             IF_edit=float(tab.IF[row, a]), CR_edit=float(tab.CR[row, a]),
                             EM_edit=float(tab.EM[row, a])))
for r in recs:
    r["if_gain"] = (r["IF_edit"] if np.isfinite(r["IF_edit"]) else np.nan) - (r["IF_id"] if np.isfinite(r["IF_id"]) else np.nan)
gains = np.array([r["if_gain"] for r in recs]); med = float(np.nanmedian(gains))
cand = sorted([r for r in recs if np.isfinite(r["if_gain"])], key=lambda r: (abs(r["if_gain"] - med), r["row"]))
ex = cand[0]
_z = np.load(os.path.join(R, "aecrl", "data", "table.npz"), allow_pickle=True)
assert str(_z["ids"][ex["row"]]) == ex["id"]
ex.update(instruction=str(_z["texts"][ex["row"]]), complexity=str(_z["meta_complexity"][ex["row"]]),
          modality=str(_z["meta_modality"][ex["row"]]), n_IF_rub=int(_z["n_IF_rub"][ex["row"]]), n_CR_rub=int(_z["n_CR_rub"][ex["row"]]),
          text_source="aecrl/data/table.npz texts (MMAE public benchmark instruction)")
out = dict(rule=__doc__, n_false_prestop_seed0=len(recs), median_if_gain=med, example=ex)
print(json.dumps(out, ensure_ascii=False, indent=1)[:2500])
print([k for k in tab.f.keys()][:60])
json.dump(out, io.open(os.path.join(H, "..", "figure_data", "prestop_example.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
