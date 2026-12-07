# Read-only extractor: run on the server with
#   ssh fourier 'python3 -' < extract_server_curves.py > ../figure_data/curves_raw.json
# It only reads curve/result files under ~/aecrl/algos and prints one JSON to stdout.
import json, gzip, os, glob

H = os.path.expanduser("~/aecrl/algos")
RF = os.path.join(H, "reinforce", "runs")
PP = os.path.join(H, "PPO-clip (masked, GAE) — Track B 주 알고리즘", "runs")
out = {"_note": "extracted by presentation/scripts/extract_server_curves.py (read-only)", "reinforce": {}, "ppo": {}}

# REINFORCE fold-wise selection (from results/main.json -> mu*/selected)
main = json.load(open(os.path.join(H, "reinforce", "results", "main.json")))


def rf_runs(cfgdir, folds=None):
    runs = []
    for d in sorted(glob.glob(os.path.join(cfgdir, "f*_s*"))):
        name = os.path.basename(d)
        f = int(name[1:name.index("_")])
        if folds is not None and f not in folds:
            continue
        cj = os.path.join(d, "curves.json.gz")
        if not os.path.exists(cj):
            continue
        c = json.load(gzip.open(cj))
        r = json.load(open(os.path.join(d, "result.json")))
        runs.append({"run": name, "fold": f,
                     "step": [e["step"] for e in c["ev"]],
                     "val_J_mu": [e["J_mu"] for e in c["ev"]],
                     "train_J_mu": [e.get("train_J_mu") for e in c["ev"]],
                     "best_step": r.get("best_step"), "early_stopped": r.get("early_stopped"),
                     "test_best_J_mu": r["test_best"]["J_mu"], "init_test_greedy_J_mu": r["init"]["test_greedy"]["J_mu"]})
    return runs


for mu in ["0.50", "0.00"]:
    sel = main["mu" + mu]["selected"]
    sel = {int(k): v for k, v in sel.items() if k.isdigit()}
    runs = []
    for f, cfg in sel.items():
        runs += rf_runs(os.path.join(RF, "sel", cfg), folds=[f])
    out["reinforce"]["mu" + mu] = {"selection": sel, "runs": runs}

# PPO: selected HP per fold from results_summary.json
ps = json.load(open(os.path.join(os.path.dirname(PP), "results_summary.json")))


def ppo_run(d):
    c = json.load(open(os.path.join(d, "curve.json")))
    r = json.load(open(os.path.join(d, "result.json")))
    return {"steps": [e["steps"] for e in c], "update": [e["update"] for e in c],
            "val_J_mu": [e["val"]["J_mu"] for e in c], "train_J_mu": [e["train"]["J_mu"] for e in c],
            "norm_entropy": [e.get("norm_entropy") for e in c],
            "approx_kl": [e.get("approx_kl") for e in c], "clip_frac": [e.get("clip_frac") for e in c],
            "best_update": r["best_update"], "test_best_J_mu": r["test_best"]["J_mu"],
            "test_best": {k: v for k, v in r["test_best"].items() if not isinstance(v, (dict, list))}}


for P in ["P1", "P2"]:
    runs = []
    for f, (eps, c2) in ps["selection"][P].items():
        hp = "e%g_c%g" % (eps, c2)
        for d in sorted(glob.glob(os.path.join(PP, "grid", P, "f" + f, hp, "s*"))):
            rr = ppo_run(d); rr["fold"] = int(f); rr["seed"] = os.path.basename(d); rr["hp"] = hp
            runs.append(rr)
    out["ppo"][P] = {"selection": ps["selection"][P], "runs": runs}
    # 200k diagnostic (eps 0.2, c2 0.01)
    d2 = []
    for d in sorted(glob.glob(os.path.join(PP, "diag", P, "f*", "e0.2_c0.01_200k", "s*"))):
        rr = ppo_run(d); rr["fold"] = int(d.split(os.sep)[-3][1:]); rr["seed"] = os.path.basename(d)
        d2.append(rr)
    out["ppo"][P + "_200k"] = d2

print(json.dumps(out))
