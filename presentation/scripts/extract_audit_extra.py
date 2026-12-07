"""Values used to answer the deck audits (AUDIT_AB/CE), read from original result files (read-only)."""
import json, re, io, os
H = os.path.dirname(__file__); R = os.path.join(H, "..", "..")
def jl(p): return json.loads(io.open(os.path.join(R, p), encoding="utf-8").read().replace("NaN", "null"))
out = {}
ps = jl("phase2/state/results/prestop_state.json")
out["false_prestop_by_state"] = {k.replace("_mu0.50", ""): v["C2b_false_prestop"][0] for k, v in ps.items() if "C2b_false_prestop" in v}
out["false_prestop_by_state_src"] = "phase2/state/results/prestop_state.json (C2b_false_prestop, % of all clips, mu=0.5mu*)"
c1 = io.open(os.path.join(R, "phase2/sequential/results/c1_main.md"), encoding="utf-8").read()
m = re.search(r"REINFORCE − PPO: ([+\-−][\d.]+) \[([+\-−][\d.]+), ([+\-−][\d.]+)\], p=([\d.]+)", c1)
f = lambda s: float(s.replace("−", "-"))
out["REINFORCE_minus_PPO"] = [f(m.group(1)), f(m.group(2)), f(m.group(3)), float(m.group(4))]
out["REINFORCE_minus_PPO_src"] = "phase2/sequential/results/c1_main.md (mu=0.5mu*, B=3, exploratory, unadjusted)"
t = io.open(os.path.join(R, "aecrl/algos/reinforce/RESULT_TABLES.md"), encoding="utf-8").read()
rows = []
for mm in re.finditer(r"\| μ/μ\*=([\d.]+) B3 DEP\s*\| ([\d.]+) \| ([\d.]+) \[[^\]]+\] \| ([\d.]+) \| ([\d.]+)% \| ([\d.]+) \| ([+\-−][\d.]+) \[([+\-−][\d.]+), ([+\-−][\d.]+)\] \| ([\d.]+) \| ([+\-−][\d.]+) \[([+\-−][\d.]+), ([+\-−][\d.]+)\]", t):
    rows.append({"mu_mult": float(mm.group(1)), "E15_Jmu": float(mm.group(6)), "vsE15": [f(mm.group(7)), f(mm.group(8)), f(mm.group(9))], "DP_Jmu": float(mm.group(10)), "vsDP": [f(mm.group(11)), f(mm.group(12)), f(mm.group(13))]})
out["pareto_vs_DP"] = rows
out["pareto_vs_DP_src"] = "aecrl/algos/reinforce/RESULT_TABLES.md (Pareto table; mu=0.5 row is the main result: vs DP +1.13 [+0.67,+1.58])"
dd = jl("aecrl/algos/ddqn/results.json")["main_B3_mu0.50"]
out["ddqn_vs_identity"] = [dd["boot"]["vs_identity"][k] for k in ("mean", "lo", "hi")] if isinstance(dd["boot"].get("vs_identity"), dict) else dd["boot"].get("vs_identity")
out["ddqn_best_vs_final"] = dd["boot"].get("best_vs_final")
out["ddqn_final_Jmu"] = dd["final_seed_ci_Jmu"]
out["ddqn_inner_val_sel"] = dd["inner_val_sel_Jmu"]
ob = jl("aecrl/runs/baselines/oof_baselines.json")
out["plugin_ridge_mu0_J"] = ob["B3_mu0.00"]["plugin_ridge(Track A)"]["J"]
x6 = jl("aecrl/algos/X6_offline/summary.json")["tables"]
out["naive_dqn_vs_pibeta"] = {k.split("|")[0]: [x6[k]["vs_pibeta"][q] for q in ("mean", "lo", "hi")] for k in ("wide|dqn_max", "narrow|dqn_max")}
json.dump(out, io.open(os.path.join(H, "..", "figure_data", "audit_extra.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False)[:1500])
