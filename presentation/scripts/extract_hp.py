"""Collect per-config HP grid results (mu=0.5mu*, B=3) for the HP-comparison slide.
Sources (read-only): aecrl/algos/ppo/results_summary.json per_setting.P1.hp,
aecrl/algos/ddqn/results.json main_B3_mu0.50.hp_table, aecrl/algos/reinforce/RESULT_TABLES.md (HP 격자 μ=0.50μ*)."""
import json, re, io, os
R = os.path.join(os.path.dirname(__file__), "..", "..")
out = {"setting": "RL-dev 5-fold OOF, n=1,347, B=3, K=3, mu=0.5mu*, 5 seeds per config; HP chosen per fold on inner_val (OOF per config shown for comparison only)"}
p = json.load(open(os.path.join(R, "aecrl/algos/ppo/results_summary.json"), encoding="utf-8"))
out["ppo"] = [{"eps": h["eps"], "c2": h["c2"], "val": h["val_best"], "oof": h["oof"], "oof_sd": h["oof_sd"], "n_sel": h["n_sel"]} for h in p["per_setting"]["P1"]["hp"]]
d = json.load(open(os.path.join(R, "aecrl/algos/ddqn/results.json"), encoding="utf-8"))
out["ddqn"] = [{"cfg": h["cfg"], "val": h["inner_val"], "oof": h["oof_Jmu"]["mean"], "lo": h["oof_Jmu"]["lo"], "hi": h["oof_Jmu"]["hi"]} for h in d["main_B3_mu0.50"]["hp_table"]]
t = io.open(os.path.join(R, "aecrl/algos/reinforce/RESULT_TABLES.md"), encoding="utf-8").read()
sec = t.split("## HP 격자 — B=3, K=3, μ=0.50μ*")[1].split("##")[0]
rows = []
for m in re.finditer(r"\| lr=([\d.]+) G=(\d) \| \w+ \| ([\d.]+) ± [\d.]+ \| ([\d.]+) \| ([\d.]+) \[([\d.]+), ([\d.]+)\]", sec):
    rows.append({"lr": float(m.group(1)), "G": int(m.group(2)), "val": float(m.group(3)), "oof_J": float(m.group(4)), "oof": float(m.group(5)), "lo": float(m.group(6)), "hi": float(m.group(7))})
out["reinforce"] = rows
out["source"] = "ppo results_summary.json per_setting.P1.hp; ddqn results.json main_B3_mu0.50.hp_table; reinforce RESULT_TABLES.md L1-17"
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "figure_data", "hp_grid.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(out["ppo"]), len(out["ddqn"]), len(out["reinforce"]))
