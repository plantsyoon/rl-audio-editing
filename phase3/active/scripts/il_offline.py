# -*- coding: utf-8 -*-
"""[탐색적, 사전 등록 뒤 추가 — PREREG_DEVIATIONS D5] 모방학습(BC, DAgger, BC→PPO)과 오프라인 RL(BC, offline DQN, CQL).
같은 관측·행동 공간·보상·네트워크(MLP 128-128)·평가(val greedy J). test 는 쓰지 않는다 (FREEZE 뒤 final_eval).
usage:
  python il_offline.py bc      --expert {b2,b4,b5,b6,oracle} --seed S --tag T
  python il_offline.py dagger  --expert ... --iters 5 --seed S --tag T
  python il_offline.py bcppo   --expert ... --steps 300000 --seed S --tag T      (BC 초기화 뒤 PPO; rl_train 과 같은 PPO 갱신)
  python il_offline.py collect --behavior {narrow,medium,wide} --episodes N --seed S   (오프라인 데이터셋 기록)
  python il_offline.py offline --algo {bc,dqn,cql} --data narrow|medium|wide --seed S --tag T [--cql_alpha 1.0]
"""
import argparse, json, os, sys, time, copy, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np, torch, torch.nn as nn
from rl.nets import MLP, masked_dist, masked_logits
import active_env as A, env_core as E, policies as PL, supervised as SUP
from rl_train import PiV, greedy_policy, eval_J
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
D, NA = A.OBS_DIM, E.NA


# ---------------- 전문가 ----------------
def make_expert(name, env, lam):
    if name == "oracle":                      # 사후 신탁 (정답 미래) — 배포 불가, 모방 대상으로만
        memos = {}
        def pi(env_, s):
            inst = env_.inst; memo = memos.setdefault(inst.iid, {}); st = env_.clone_state()
            best_a, best_v = E.STOP, inst.quality(env_.L)
            m = env_.mask(); m[E.UNDO] = False; m[E.STOP] = False
            for a in np.flatnonzero(m):
                a = int(a); env_.step(a)
                v = (inst.quality(env_.L) if env_.done else SUP.oracle_value_fn(env_, inst, memo)()) - env_.lam * E.action_cost(a)
                env_.set_state(st)
                if v > best_v + 1e-12: best_v, best_a = v, a
            return best_a
        return pi
    if name == "b2":
        meta = json.load(open(A.R + "/results/expert_b2.json")); n, tau = meta["n"], meta["tau"]
        return PL.always_read(n, tau)
    mdl = pickle.load(open(A.R + "/results/supervised/main_%s.pkl" % name.upper(), "rb"))
    return SUP.greedy_from(mdl, name.upper(), lam)


def rollout_states(env, insts, policy, expert, rng, n_per=4, beta=0.0):
    """policy 로 굴리며 방문 상태에서 expert 행동을 묻는다 (beta 확률로 expert 행동을 실행)."""
    S, M, Y, q = [], [], [], 0
    for inst in insts:
        for _ in range(n_per):
            s = env.reset(inst)
            while not env.done:
                st = env.clone_state(); ae = expert(env, s); env.set_state(st); q += 1
                S.append(s); M.append(env.mask()); Y.append(ae)
                a = ae if rng.random() < beta else policy(env, s)
                s, _, _ = env.step(a)
    return np.array(S), np.array(M), np.array(Y), q


def fit_bc(net, S, M, Y, epochs=30, lr=1e-3, seed=0):
    opt = torch.optim.Adam(net.pi.parameters(), lr=lr); g = torch.Generator().manual_seed(seed)
    St, Mt, Yt = torch.as_tensor(S), torch.as_tensor(M), torch.as_tensor(Y)
    for ep in range(epochs):
        for idx in torch.randperm(len(S), generator=g).split(256):
            loss = nn.functional.cross_entropy(masked_logits(net.pi(St[idx]), Mt[idx]), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = float((masked_logits(net.pi(St), Mt).argmax(-1) == Yt).float().mean())
    return float(loss), acc


def ppo_train(net, env, tr, va, steps, lr, seed, log, ent=0.0, eval_every=10000):
    """rl_train.py 의 PPO 갱신과 같다 (γ=1, GAE 0.95, clip 0.2, 4 epoch, minibatch 256)."""
    rng = np.random.default_rng(seed); opt = torch.optim.Adam(net.parameters(), lr=lr); step = 0; nxt = 0; best = (-1e9, None, 0)
    while step < steps:
        if step >= nxt:
            vj, _ = eval_J(env, va, greedy_policy(net, "pi")); log.write(json.dumps(dict(step=step, val_J=vj)) + "\n"); log.flush(); nxt += eval_every
            if vj > best[0]: best = (vj, copy.deepcopy(net.state_dict()), step)
        buf = []
        while len(buf) < 2048:
            s = env.reset(tr[rng.integers(len(tr))])
            while not env.done:
                m = env.mask()
                with torch.no_grad():
                    dist = masked_dist(net.pi(torch.as_tensor(s)[None]), torch.as_tensor(m)[None]); a = dist.sample()
                    lp = float(dist.log_prob(a)); v = float(net.v(torch.as_tensor(s)[None]))
                s2, r, d = env.step(int(a)); buf.append((s, m, int(a), lp, v, r, d)); s = s2
        step += len(buf)
        S = torch.as_tensor(np.stack([b[0] for b in buf])); M = torch.as_tensor(np.stack([b[1] for b in buf])); Aa = torch.as_tensor([b[2] for b in buf])
        LP = torch.as_tensor([b[3] for b in buf]); V = np.array([b[4] for b in buf]); R_ = np.array([b[5] for b in buf]); Dn = np.array([b[6] for b in buf])
        adv = np.zeros(len(buf)); gae = 0.0
        for i in reversed(range(len(buf))):
            vn = 0.0 if Dn[i] else V[i + 1]
            if Dn[i]: gae = 0.0
            gae = R_[i] + vn - V[i] + 0.95 * gae; adv[i] = gae
        At = torch.as_tensor(adv, dtype=torch.float32); ret = At + torch.as_tensor(V, dtype=torch.float32); At = (At - At.mean()) / (At.std() + 1e-8)
        for _ in range(4):
            for idx in torch.randperm(len(buf)).split(256):
                dist = masked_dist(net.pi(S[idx]), M[idx]); ratio = torch.exp(dist.log_prob(Aa[idx]) - LP[idx])
                pl = -torch.min(ratio * At[idx], ratio.clamp(0.8, 1.2) * At[idx]).mean() - ent * dist.entropy().mean()
                vl = ((net.v(S[idx]).squeeze(-1) - ret[idx]) ** 2).mean()
                opt.zero_grad(); (pl + 0.5 * vl).backward(); nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step()
    vj, _ = eval_J(env, va, greedy_policy(net, "pi")); log.write(json.dumps(dict(step=step, val_J=vj)) + "\n")
    if vj > best[0]: best = (vj, copy.deepcopy(net.state_dict()), step)
    return best


# ---------------- 오프라인 ----------------
BEHAV = {"narrow": ("expert", 0.05), "medium": ("templates", 0.3), "wide": ("uniform", 1.0)}


def collect(env, tr, behavior, episodes, seed, lam):
    rng = np.random.default_rng(seed); kind, eps = BEHAV[behavior]
    T = list(PL.template_library().values())
    ex = make_expert(json.load(open(A.R + "/results/deployable_expert.json"))["name"], env, lam) if kind == "expert" else None
    rows = []; t0 = time.time()
    for e in range(episodes):
        inst = tr[rng.integers(len(tr))]; s = env.reset(inst); pol = T[rng.integers(len(T))] if kind == "templates" else ex
        while not env.done:
            m = env.mask()
            a = int(rng.choice(np.flatnonzero(m))) if (kind == "uniform" or rng.random() < eps) else pol(env, s)
            s2, r, d = env.step(a)
            rows.append((s, m, a, r, s2, env.mask() if not d else np.eye(NA, dtype=bool)[E.STOP], float(d), inst.iid)); s = s2
    out = dict(S=np.stack([x[0] for x in rows]), M=np.stack([x[1] for x in rows]), A=np.array([x[2] for x in rows]), R=np.array([x[3] for x in rows], np.float32),
               S2=np.stack([x[4] for x in rows]), M2=np.stack([x[5] for x in rows]), D=np.array([x[6] for x in rows], np.float32), iid=np.array([x[7] for x in rows]))
    od = A.R + "/data/offline"; os.makedirs(od, exist_ok=True)
    np.savez_compressed(od + "/%s.npz" % behavior, **out)
    meta = dict(behavior=behavior, policy=kind, eps=eps, episodes=episodes, transitions=len(rows), clips=int(len(set(out["iid"]))),
                bgs=int(len({i.rsplit("_", 1)[0] for i in out["iid"]})), action_hist=np.bincount(out["A"], minlength=NA).tolist(),
                sa_pairs_unique=int(len({(hash(x.tobytes()), int(a)) for x, a in zip(out["S"], out["A"])})),
                states_unique=int(len({hash(x.tobytes()) for x in out["S"]})), collect_sec=round(time.time() - t0, 1),
                mean_return=float(out["R"].sum() / episodes))
    json.dump(meta, open(od + "/%s.json" % behavior, "w"), indent=1); print(json.dumps(meta)[:600])


def offline_train(env, va, data, algo, seed, log, steps=100000, lr=1e-3, cql_alpha=1.0):
    z = np.load(A.R + "/data/offline/%s.npz" % data); N = len(z["A"])
    S, M, Aa, Rr, S2, M2, Dn = (torch.as_tensor(z[k]) for k in ("S", "M", "A", "R", "S2", "M2", "D"))
    torch.manual_seed(seed); rng = np.random.default_rng(seed); best = (-1e9, None, 0); diag = []
    if algo == "bc":
        net = PiV(D, NA); opt = torch.optim.Adam(net.pi.parameters(), lr=lr); kind = "pi"
    else:
        net = MLP(D, NA, (128, 128)); tgt = copy.deepcopy(net); opt = torch.optim.Adam(net.parameters(), lr=lr); kind = "q"
    for step in range(1, steps + 1):
        idx = torch.as_tensor(rng.integers(0, N, 256))
        if algo == "bc":
            loss = nn.functional.cross_entropy(masked_logits(net.pi(S[idx]), M[idx]), Aa[idx])
        else:
            with torch.no_grad():
                an = masked_logits(net(S2[idx]), M2[idx]).argmax(-1, keepdim=True)
                y = Rr[idx] + (1 - Dn[idx]) * tgt(S2[idx]).gather(1, an).squeeze(1)      # Double-DQN 표적, 로그의 (s,a,r,s') 만
            q = net(S[idx]); qa = q.gather(1, Aa[idx][:, None]).squeeze(1); loss = nn.functional.smooth_l1_loss(qa, y)
            if algo == "cql":   # CQL(H): α·E[logsumexp_a Q(s,a) − Q(s,a_data)] (마스크 안 행동만) [12 p.15/17]
                loss = loss + cql_alpha * (torch.logsumexp(masked_logits(q, M[idx]), -1) - qa).mean()
            if step % 1000 == 0: tgt.load_state_dict(net.state_dict())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step()
        if step % 5000 == 0:
            vj, rs = eval_J(env, va, greedy_policy(net, kind))   # 검증은 환경 접근 (엄격 오프라인 학습과 분리해 표시)
            rec = dict(step=step, loss=float(loss), val_J=vj)
            if kind == "q":     # 외삽 오차 진단: 초기 상태 max Q 예측 vs 실제 리턴 [12 p.8–9]
                with torch.no_grad():
                    s0 = torch.as_tensor(np.stack([env.reset(i) for i in va])); m0 = torch.as_tensor(np.stack([env.mask() for _ in va]))
                    rec["maxQ_s0"] = float(masked_logits(net(s0), m0).max(-1).values.mean()); rec["true_J"] = vj
            log.write(json.dumps(rec) + "\n"); log.flush(); diag.append(rec)
            if vj > best[0]: best = (vj, copy.deepcopy(net.state_dict()), step)
    return best, kind, diag


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode")
    for k, v in dict(expert="b5", seed=0, tag="", iters=5, steps=300000, lr=3e-4, behavior="narrow", episodes=5000, data="narrow", algo="cql",
                     cql_alpha=1.0, H=4, lam=1.0, n_per=4, ent=0.01).items():
        ap.add_argument("--" + k, type=type(v), default=v)
    a = ap.parse_args(); t0 = time.time()
    env = A.Env(H=a.H, lam=a.lam); tr, va = A.load_insts("train"), A.load_insts("val")
    if a.mode == "collect":
        collect(env, tr, a.behavior, a.episodes, a.seed, a.lam); return
    od = A.R + "/runs/" + (a.tag or "%s_%s_s%d" % (a.mode, a.expert if a.mode != "offline" else a.algo + "_" + a.data, a.seed)); os.makedirs(od, exist_ok=True)
    json.dump(vars(a), open(od + "/config.json", "w"), indent=1); log = open(od + "/log.jsonl", "w")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); costs = dict(expert_queries=0, env_steps=0)
    if a.mode in ("bc", "dagger", "bcppo"):
        expert = make_expert(a.expert, env, a.lam); net = PiV(D, NA)
        S, M, Y, q = rollout_states(env, tr, expert, expert, rng, n_per=a.n_per, beta=1.0); costs["expert_queries"] += q; costs["env_steps"] += q
        loss, acc = fit_bc(net, S, M, Y, seed=a.seed); vj, _ = eval_J(env, va, greedy_policy(net, "pi"))
        log.write(json.dumps(dict(iter=0, n=len(S), loss=loss, train_acc=acc, val_J=vj, expert_queries=costs["expert_queries"])) + "\n"); log.flush()
        best = (vj, copy.deepcopy(net.state_dict()), 0)
        # 전문가 자신의 val J (모방 상한 비교용)
        ej, _ = eval_J(env, va, expert)
        if a.mode == "dagger":
            for it in range(1, a.iters + 1):      # 학습한 정책으로 굴리고, 방문 상태에서 전문가에게 묻고, 모아서 다시 학습 [11 p.24/26]
                S2, M2, Y2, q = rollout_states(env, tr, greedy_policy(net, "pi"), expert, rng, n_per=a.n_per, beta=0.0)
                costs["expert_queries"] += q; costs["env_steps"] += q
                S, M, Y = np.concatenate([S, S2]), np.concatenate([M, M2]), np.concatenate([Y, Y2])
                net = PiV(D, NA); loss, acc = fit_bc(net, S, M, Y, seed=a.seed + it); vj, _ = eval_J(env, va, greedy_policy(net, "pi"))
                log.write(json.dumps(dict(iter=it, n=len(S), loss=loss, train_acc=acc, val_J=vj, expert_queries=costs["expert_queries"])) + "\n"); log.flush()
                if vj > best[0]: best = (vj, copy.deepcopy(net.state_dict()), it)
        if a.mode == "bcppo":
            best = ppo_train(net, env, tr, va, a.steps, a.lr, a.seed, log, ent=a.ent); costs["env_steps"] += a.steps
        kind = "pi"; extra = dict(expert=a.expert, expert_val_J=ej)
    else:
        best, kind, diag = offline_train(env, va, a.data, a.algo, a.seed, log, cql_alpha=a.cql_alpha)
        meta = json.load(open(A.R + "/data/offline/%s.json" % a.data)); costs["env_steps"] = 0; costs["logged_transitions"] = meta["transitions"]
        extra = dict(data=a.data, algo=a.algo, last_diag=diag[-1] if diag else None)
    torch.save(best[1], od + "/best.pt")
    net2 = PiV(D, NA) if kind == "pi" else MLP(D, NA, (128, 128)); net2.load_state_dict(torch.load(od + "/best.pt"))
    vj2, rs = eval_J(env, va, greedy_policy(net2, kind))
    with open(od + "/val.jsonl", "w") as f:
        for r in rs: f.write(json.dumps(r) + "\n")
    summ = dict(tag=os.path.basename(od), mode=a.mode, kind=kind, best_val_J=best[0], best_at=best[2], reload_ok=abs(vj2 - best[0]) < 1e-9,
                train_sec=round(time.time() - t0, 1), **costs, **extra)
    json.dump(summ, open(od + "/summary.json", "w"), indent=1); print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
