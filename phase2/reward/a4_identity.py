# -*- coding: utf-8 -*-
"""A4 identity diagnosis. Re-evaluates the saved best.pt checkpoints (no retraining) of the selected
REINFORCE and PPO P1 configs (B=3, mu=0.5mu*) on outer_test of every fold (OOF n=1347), records executed
arms, and classifies each clip decision against the logged reward table.
meta_* columns are used ONLY for the result breakdown (never as state). RL-test is never touched.
  python a4_identity.py  -> results/a4_identity.json, A4_TABLES.md
"""
import collections, glob, json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl")); HERE = os.path.dirname(os.path.abspath(__file__))
RE = os.path.join(ROOT, "algos", "reinforce")
PP = glob.glob(os.path.join(ROOT, "algos", "PPO-clip*"))[0]
sys.path.insert(0, ROOT)
import numpy as np
import torch
torch.set_num_threads(1)
from rl.data import DEP, Table, reward_matrix, macro_metrics
from rl.env import CascadeEnv
from rl.evaluate import build_fold, evaluate
from rl.stats import paired_bootstrap

tab = Table(); MU = 0.5 * tab.mu_star; COLS = tab.arm_cols(DEP)   # [1,2,3]
ALL = [0] + COLS
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)


def load_reinforce(f, s):
    sys.path.insert(0, RE)
    from reinforce import GreedyPolicy, PolicyNet
    sel = json.load(open(os.path.join(RE, "sel.json")))["mu0.50"][str(f)]
    d = os.path.join(RE, "runs", "sel", sel["cfg"], "f%d_s%d" % (f, s))
    ck = torch.load(os.path.join(d, "best.pt"), weights_only=False)
    res = json.load(open(os.path.join(d, "result.json")))
    return ck, res, GreedyPolicy, PolicyNet


def records():
    out = {}
    sys.path.insert(0, PP)
    from ppo import PPO, PPOPolicy
    ppsel = json.load(open(os.path.join(PP, "results_summary.json")))["selection"]["P1"]
    for algo in ("reinforce", "ppo"):
        for s in range(5):
            R = collections.defaultdict(list)
            for f in range(5):
                feat, Rm, _ = build_fold(tab, f, DEP)
                env = CascadeEnv(tab, feat, tab.split_ids("outer_test", f), DEP, 3, MU, Rm)
                if algo == "reinforce":
                    ck, res, GP, PN = load_reinforce(f, s)
                    net = PN(env.obs_dim, env.n_actions, (64, 64)); net.load_state_dict(ck["pi"])
                    pol = GP(net); saved = res["test_best"]["choice"]
                else:
                    e, c = ppsel[str(f)]
                    cdir = "e%s_c%s" % (e, ("%g" % c))
                    d = os.path.join(PP, "runs", "grid", "P1", "f%d" % f, cdir, "s%d" % s)
                    ac, _ = PPO.load_model(os.path.join(d, "best.pt"), env.obs_dim, env.n_actions)
                    pol = PPOPolicy(ac, greedy=True); saved = json.load(open(os.path.join(d, "result.json")))["choice"]
                _, rec = evaluate(pol, env)
                assert list(map(int, rec["choice"])) == list(map(int, saved)), (algo, f, s, "re-eval mismatch")
                for k in ("row", "choice", "cost", "prestop", "executed"):
                    R[k] += rec[k]
            out[(algo, s)] = {k: np.array(v) for k, v in R.items()}
            print(algo, s, "ok", flush=True)
    return out


def contrib(rows, kind):
    Rm, _ = reward_matrix(tab, rows, kind=kind, w=0.5, beta=0.0)
    return 100 * Rm[rows][:, ALL]          # [n, 4] per-clip J contribution, col order identity,E15,E12,E13


def classify(rec, J, Js):
    """J: maj contribution [n,4]; Js: soft contribution (3-vote mean) for the noise check."""
    n = len(rec["row"]); ch = rec["choice"]; ex = rec["executed"].astype(bool)   # ex [n,3]
    pos = np.array([ALL.index(c) for c in ch])
    best_edit = J[:, 1:].max(1); id_best = J[:, 0] >= best_edit - 1e-12
    ex_best = np.where(ex, J[:, 1:], -1e9).max(1)
    cat = np.empty(n, dtype=object); robust = np.zeros(n, bool)
    for i in range(n):
        if pos[i] == 0:
            if not ex[i].any():
                if id_best[i]:
                    cat[i] = "C1_correct_abstention"
                else:
                    cat[i] = "C2b_false_prestop"
                    a = 1 + int(np.argmax(J[i, 1:])); robust[i] = Js[i, a] > Js[i, 0]
            else:
                if ex_best[i] > J[i, 0] + 1e-12:
                    cat[i] = "C2a_false_identity_after_exec"
                    a = 1 + int(np.argmax(np.where(ex[i], J[i, 1:], -1e9))); robust[i] = Js[i, a] > Js[i, 0]
                elif not id_best[i]:
                    cat[i] = "C3b_fallback_but_unexecuted_better"
                else:
                    cat[i] = "C3_reasonable_fallback"
        else:
            alt = max(J[i, 0], np.where(ex[i], J[i, 1:], -1e9).max())
            if J[i, pos[i]] + 1e-12 >= alt:
                cat[i] = "C5_correct_edit"
                if J[i, 1:].max() > J[i, pos[i]] + 1e-12:
                    cat[i] = "C5b_edit_ok_but_unexecuted_better"
            elif J[i, 0] > J[i, pos[i]] + 1e-12 and J[i, 0] >= np.where(ex[i], J[i, 1:], -1e9).max() - 1e-12:
                cat[i] = "C4a_wrong_edit_identity_better"
            else:
                cat[i] = "C4b_wrong_edit_other_executed_better"
    return cat, robust


def main():
    recs = records()
    IFm, CRm, EM = tab.IF, tab.CR, tab.EM
    out = dict(cats={}, rates={}, meta={}, attrib={}, noise={})
    meta_tab = collections.defaultdict(lambda: collections.defaultdict(list))
    for algo in ("reinforce", "ppo"):
        per = collections.defaultdict(list); att = collections.defaultdict(list); noi = collections.defaultdict(list)
        clipJ = []; clipIF = []; clipEM = []
        for s in range(5):
            r = recs[(algo, s)]; o = np.argsort(r["row"]); r = {k: v[o] for k, v in r.items()}
            rows = r["row"]; ch = r["choice"]; n = len(rows)
            J = contrib(rows, "maj"); Js = contrib(rows, "soft")
            cat, rob = classify(r, J, Js)
            for c in ["C1_correct_abstention", "C2b_false_prestop", "C2a_false_identity_after_exec",
                      "C3_reasonable_fallback", "C3b_fallback_but_unexecuted_better", "C5_correct_edit",
                      "C5b_edit_ok_but_unexecuted_better", "C4a_wrong_edit_identity_better", "C4b_wrong_edit_other_executed_better"]:
                per[c].append(100 * np.mean(cat == c))
            pre = r["prestop"].astype(bool); idsub = ch == 0; post_id = idsub & ~pre
            per["identity_rate"].append(100 * idsub.mean()); per["prestop_rate"].append(100 * pre.mean())
            per["false_prestop_rate|prestop"].append(100 * np.mean(cat[pre] == "C2b_false_prestop"))
            per["false_identity_rate|identity_after_exec"].append(100 * np.mean(cat[post_id] == "C2a_false_identity_after_exec") if post_id.any() else np.nan)
            per["missed_opportunity_rate(all)"].append(100 * np.mean(np.isin(cat, ["C2b_false_prestop", "C2a_false_identity_after_exec", "C3b_fallback_but_unexecuted_better"])))
            per["identity_better_than_all_edits(clip prior)"].append(100 * np.mean(J[:, 0] >= J[:, 1:].max(1) - 1e-12))
            per["identity_better_than_E15(clip prior)"].append(100 * np.mean(J[:, 0] > J[:, 1] + 1e-12))
            per["tie_identity_E15(clip prior)"].append(100 * np.mean(np.abs(J[:, 0] - J[:, 1]) < 1e-12))
            m2 = np.isin(cat, ["C2b_false_prestop", "C2a_false_identity_after_exec"])
            noi["robust_share_of_C2(soft agrees)"].append(100 * rob[m2].mean() if m2.any() else np.nan)
            # identity-truly-better robustness: identity best by maj AND by soft
            idb = (J[:, 0] >= J[:, 1:].max(1) - 1e-12); idbs = (Js[:, 0] >= Js[:, 1:].max(1) - 1e-12)
            noi["C1_soft_agrees"].append(100 * np.mean(idbs[cat == "C1_correct_abstention"]))
            # ---- attribution of IF / EMR / CR change vs E15 by RL decision group ----
            ifp = IFm[rows, ch]; ife = IFm[rows, 1]; crp = CRm[rows, ch]; cre = CRm[rows, 1]
            emp = EM[rows, ch]; eme = EM[rows, 1]
            nif = np.isfinite(ife).sum(); ncr = np.isfinite(cre).sum()
            groups = {"identity_prestop": idsub & pre, "identity_after_exec": post_id, "E15": ch == 1, "E12/E13": ch >= 2}
            for g, msk in groups.items():
                att["dIF_" + g].append(100 * np.nansum((ifp - ife)[msk]) / nif)
                att["dCR_" + g].append(100 * np.nansum((crp - cre)[msk]) / ncr)
                att["dEMR_" + g].append(100 * np.sum((emp - eme)[msk]) / n)
            att["dIF_total"].append(100 * (np.nanmean(ifp) - np.nanmean(ife)))
            att["dCR_total"].append(100 * (np.nanmean(crp) - np.nanmean(cre)))
            att["dEMR_total"].append(100 * (emp.mean() - eme.mean()))
            # counterfactual: on C2a/C2b clips submit the best edit instead (upper bound of fixing identity errors)
            fix = ch.copy(); bi = np.array([ALL[1 + int(np.argmax(J[i, 1:]))] for i in range(n)])
            fix[m2] = bi[m2]
            mm = macro_metrics(tab, rows, fix); m0 = macro_metrics(tab, rows, ch)
            for k in ("IF", "CR", "EMR", "J"):
                att["fix_C2_d" + k].append(mm[k] - m0[k])
            # counterfactual: identity -> E15 on every identity-submitted clip
            f2 = ch.copy(); f2[idsub] = 1; mm2 = macro_metrics(tab, rows, f2)
            for k in ("IF", "CR", "EMR", "J"):
                att["idToE15_d" + k].append(mm2[k] - m0[k])
            clipJ.append(J[np.arange(n), [ALL.index(c) for c in ch]])
            # meta breakdown
            for key in ("meta_modality", "meta_complexity"):
                v = tab.f[key][rows]
                for u in np.unique(v):
                    msk = v == u
                    meta_tab[algo][(key, u, "n")].append(int(msk.sum()))
                    meta_tab[algo][(key, u, "id")].append(100 * idsub[msk].mean())
                    meta_tab[algo][(key, u, "pre")].append(100 * pre[msk].mean())
                    meta_tab[algo][(key, u, "idbest")].append(100 * idb[msk].mean())
                    meta_tab[algo][(key, u, "C2")].append(100 * m2[msk].mean())
            ops = tab.f["meta_ops"][rows]
            for op in sorted({o for x in ops for o in str(x).split("|")}):
                msk = np.array([op in str(x).split("|") for x in ops])
                meta_tab[algo][("op", op, "n")].append(int(msk.sum()))
                meta_tab[algo][("op", op, "id")].append(100 * idsub[msk].mean())
                meta_tab[algo][("op", op, "pre")].append(100 * pre[msk].mean())
                meta_tab[algo][("op", op, "idbest")].append(100 * idb[msk].mean())
                meta_tab[algo][("op", op, "C2")].append(100 * m2[msk].mean())
        ms = lambda v: [float(np.nanmean(v)), float(np.nanstd(v, ddof=1))]
        out["rates"][algo] = {k: ms(v) for k, v in per.items()}
        out["attrib"][algo] = {k: ms(v) for k, v in att.items()}
        out["noise"][algo] = {k: ms(v) for k, v in noi.items()}
        out["meta"][algo] = {"|".join(k): float(np.mean(v)) for k, v in meta_tab[algo].items()}
    # E15 / identity reference prior over the same clips
    json.dump(out, open(os.path.join(HERE, "results", "a4_identity.json"), "w"), indent=1)
    # ---- markdown ----
    L = ["# A4 identity 진단 표 (OOF n=1,347, B=3, μ=0.5μ*, 5 seed mean ± sd, 공식 다수결)", ""]
    L += ["## 분류 (전체 clip 대비 %)", "", "| 항목 | REINFORCE | PPO |", "|---|---|---|"]
    for k in out["rates"]["reinforce"]:
        a, b = out["rates"]["reinforce"][k], out["rates"]["ppo"].get(k, [np.nan, np.nan])
        L.append("| %s | %.2f ± %.2f | %.2f ± %.2f |" % (k, a[0], a[1], b[0], b[1]))
    L += ["", "## judge 잡음 점검", "", "| 항목 | REINFORCE | PPO |", "|---|---|---|"]
    for k in out["noise"]["reinforce"]:
        a, b = out["noise"]["reinforce"][k], out["noise"]["ppo"][k]
        L.append("| %s | %.1f ± %.1f | %.1f ± %.1f |" % (k, a[0], a[1], b[0], b[1]))
    L += ["", "## E15 대비 IF/CR/EMR 변화의 결정 그룹별 분해 (점, ×100)", "", "| 항목 | REINFORCE | PPO |", "|---|---|---|"]
    for k in out["attrib"]["reinforce"]:
        a, b = out["attrib"]["reinforce"][k], out["attrib"]["ppo"][k]
        L.append("| %s | %+.2f ± %.2f | %+.2f ± %.2f |" % (k, a[0], a[1], b[0], b[1]))
    L += ["", "## 범주별 identity 제출률 (meta_*: 결과 분해 전용, 상태 아님)", "",
          "| 범주 | n | identity 최선 비율(사전) | REINFORCE identity | REINFORCE prestop | REINFORCE C2(놓친 편집) | PPO identity | PPO C2 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    mr, mp = out["meta"]["reinforce"], out["meta"]["ppo"]
    keys = sorted({tuple(k.split("|")[:2]) for k in mr})
    for g, u in keys:
        n = mr["%s|%s|n" % (g, u)]
        if n < 15:
            continue
        L.append("| %s=%s | %d | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
            g.replace("meta_", ""), u, n, mr["%s|%s|idbest" % (g, u)], mr["%s|%s|id" % (g, u)], mr["%s|%s|pre" % (g, u)],
            mr["%s|%s|C2" % (g, u)], mp["%s|%s|id" % (g, u)], mp["%s|%s|C2" % (g, u)]))
    open(os.path.join(HERE, "A4_TABLES.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
