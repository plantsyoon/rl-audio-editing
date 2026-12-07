# -*- coding: utf-8 -*-
"""RL (CPU, ~/aecrl/.venv): DQN, DDQN, REINFORCE(+가치 기준선), PPO-clip(GAE). rl/nets.py 의 MLP·마스크 분포 재사용.
usage: python rl_train.py --algo dqn|ddqn|reinforce|ppo --seed 0 --lr 1e-3 [--eps_decay 50000] [--ent 0.0] [--H 4 --lam 1.0]
       [--allow_read 1 --read_feat 1 --budget_feat 1 --shuffle_reward 0] --tag NAME
출력: runs/<tag>/ (config.json, log.jsonl, best.pt, test.jsonl, summary.json). 선택은 val greedy J, test 는 마지막에 한 번."""
import argparse, json, os, sys, time, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np, torch, torch.nn as nn
from rl.nets import MLP, masked_dist, masked_max, masked_logits
import active_env as A, env_core as E
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))


def greedy_policy(net, kind):
    def pi(env, s):
        m = env.mask()
        with torch.no_grad():
            st = torch.as_tensor(s)[None]; mt = torch.as_tensor(m)[None]
            z = net(st) if kind == "q" else net.pi(st)
            return int(masked_logits(z, mt).argmax(-1))
    return pi


def eval_J(env, insts, pol):
    rs = [A.run_policy(env, i, pol) for i in insts]
    return float(np.mean([r["J"] for r in rs])), rs


class PiV(nn.Module):
    def __init__(self, d, n):
        super().__init__(); self.pi = MLP(d, n, (128, 128)); self.v = MLP(d, 1, (128, 128))


def main():
    ap = argparse.ArgumentParser()
    for k, v in dict(algo="dqn", seed=0, lr=1e-3, eps_decay=50000, ent=0.0, H=4, lam=1.0, allow_read=1, read_feat=1, budget_feat=1,
                     shuffle_reward=0, steps=300000, eval_every=10000, tag="", dataset="main").items():
        ap.add_argument("--" + k, type=type(v), default=v)
    a = ap.parse_args(); t0 = time.time()
    tag = a.tag or "%s_s%d_lr%g_e%d_ent%g" % (a.algo, a.seed, a.lr, a.eps_decay, a.ent)
    od = A.R + "/runs/" + tag; os.makedirs(od, exist_ok=True); json.dump(vars(a), open(od + "/config.json", "w"), indent=1)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    env = A.Env(H=a.H, lam=a.lam, allow_read=bool(a.allow_read), read_feat=bool(a.read_feat), budget_feat=bool(a.budget_feat))
    tr, va = A.load_insts("train"), A.load_insts("val")        # test 는 FREEZE 뒤 final_eval.py 에서만
    qshuf = None
    if a.shuffle_reward:     # 보상 섞기 제거 실험: 종료 품질을 다른 train 인스턴스의 것으로 바꾼다 (인스턴스 순열)
        perm = rng.permutation(len(tr)); qshuf = {tr[i].iid: tr[perm[i]] for i in range(len(tr))}
    D, NA = A.OBS_DIM, E.NA
    log = open(od + "/log.jsonl", "w"); best = (-1e9, None, 0)

    def env_step(act):
        s2, r, d = env.step(act)
        if d and qshuf is not None:
            r = r - env.inst.quality(env.L) + qshuf[env.inst.iid].quality(env.L)
        return s2, r, d

    def checkpoint(step, net, kind, extra):
        nonlocal best
        vj, _ = eval_J(env, va, greedy_policy(net, kind))
        rec = dict(step=step, val_J=vj, sec=round(time.time() - t0, 1), **extra); log.write(json.dumps(rec) + "\n"); log.flush()
        if vj > best[0]: best = (vj, copy.deepcopy(net.state_dict()), step)

    if a.algo in ("dqn", "ddqn"):
        q = MLP(D, NA, (128, 128)); qt = copy.deepcopy(q); opt = torch.optim.Adam(q.parameters(), lr=a.lr)
        N = 50000; S = np.zeros((N, D), np.float32); S2 = np.zeros((N, D), np.float32); Aa = np.zeros(N, np.int64); Rr = np.zeros(N, np.float32)
        Dn = np.zeros(N, np.float32); M2 = np.zeros((N, NA), bool); ptr = 0; full = False
        s = env.reset(tr[rng.integers(len(tr))]); losses = []; nact = np.zeros(NA)
        for step in range(1, a.steps + 1):
            eps = max(0.05, 1.0 - step / a.eps_decay); m = env.mask()
            if rng.random() < eps: act = int(rng.choice(np.flatnonzero(m)))
            else:
                with torch.no_grad(): act = int(masked_logits(q(torch.as_tensor(s)[None]), torch.as_tensor(m)[None]).argmax(-1))
            nact[act] += 1
            s2, r, d = env_step(act)
            S[ptr], Aa[ptr], Rr[ptr], Dn[ptr], S2[ptr] = s, act, r, float(d), s2; M2[ptr] = env.mask() if not d else np.eye(NA, dtype=bool)[E.STOP]
            ptr = (ptr + 1) % N; full = full or ptr == 0
            s = env.reset(tr[rng.integers(len(tr))]) if d else s2
            n = N if full else ptr
            if n >= 1000:
                idx = rng.integers(0, n, 64)
                st, at, rt, dt, s2t, m2t = (torch.as_tensor(x[idx]) for x in (S, Aa, Rr, Dn, S2, M2))
                with torch.no_grad():
                    if a.algo == "dqn": nxt = masked_logits(qt(s2t), m2t).max(-1).values
                    else:
                        an = masked_logits(q(s2t), m2t).argmax(-1, keepdim=True); nxt = qt(s2t).gather(1, an).squeeze(1)
                    y = rt + (1 - dt) * nxt          # γ = 1
                qa = q(st).gather(1, at[:, None]).squeeze(1); loss = nn.functional.smooth_l1_loss(qa, y)
                opt.zero_grad(); loss.backward(); gn = float(nn.utils.clip_grad_norm_(q.parameters(), 10.0)); opt.step(); losses.append(float(loss))
            if step % 1000 == 0: qt.load_state_dict(q.state_dict())
            if step % a.eval_every == 0:
                checkpoint(step, q, "q", dict(td_loss=float(np.mean(losses[-1000:])) if losses else None, eps=eps,
                                              read_frac=float(nact[:3].sum() / nact.sum()), grad_norm=gn if losses else None)); nact[:] = 0
                s = env.reset(tr[rng.integers(len(tr))])     # 평가가 같은 env 를 썼으므로 학습 에피소드를 새로 시작
        net, kind = q, "q"
    else:
        net = PiV(D, NA); opt = torch.optim.Adam(net.parameters(), lr=a.lr); kind = "pi"; step = 0; next_eval = a.eval_every
        while step < a.steps:
            buf = []   # (s, m, a, logp, v, r, done)
            n_target = 2048 if a.algo == "ppo" else 32 * a.H   # REINFORCE: 에피소드 32개 ~ 32*H 단계
            ep = []
            while len(buf) < n_target:
                inst = tr[rng.integers(len(tr))]; s = env.reset(inst); traj = []
                while not env.done:
                    m = env.mask()
                    with torch.no_grad():
                        dist = masked_dist(net.pi(torch.as_tensor(s)[None]), torch.as_tensor(m)[None]); act = dist.sample()
                        lp = float(dist.log_prob(act)); v = float(net.v(torch.as_tensor(s)[None]))
                    s2, r, d = env_step(int(act)); traj.append((s, m, int(act), lp, v, r, d)); s = s2
                buf += traj; ep.append(sum(t[5] for t in traj))
            step += len(buf)
            S = torch.as_tensor(np.stack([t[0] for t in buf])); M = torch.as_tensor(np.stack([t[1] for t in buf])); Aa = torch.as_tensor([t[2] for t in buf])
            LP = torch.as_tensor([t[3] for t in buf]); V = np.array([t[4] for t in buf]); R_ = np.array([t[5] for t in buf]); Dn = np.array([t[6] for t in buf])
            # 리턴 / GAE (γ = 1, λ_GAE = 0.95)
            G = np.zeros(len(buf)); adv = np.zeros(len(buf)); g = 0.0; gae = 0.0
            for i in reversed(range(len(buf))):
                if Dn[i]: g = 0.0; gae = 0.0; vnext = 0.0
                else: vnext = V[i + 1]
                g = R_[i] + g; G[i] = g
                delta = R_[i] + vnext - V[i]; gae = delta + 0.95 * gae; adv[i] = gae
            Gt = torch.as_tensor(G, dtype=torch.float32)
            if a.algo == "reinforce":
                At = Gt - torch.as_tensor(V, dtype=torch.float32)
                dist = masked_dist(net.pi(S), M); vpred = net.v(S).squeeze(-1)
                ploss = -(dist.log_prob(Aa) * At).mean() - a.ent * dist.entropy().mean(); vloss = ((vpred - Gt) ** 2).mean()
                opt.zero_grad(); (ploss + 0.5 * vloss).backward(); gn = float(nn.utils.clip_grad_norm_(net.parameters(), 10.0)); opt.step()
            else:
                At = torch.as_tensor(adv, dtype=torch.float32); At = (At - At.mean()) / (At.std() + 1e-8); ret_t = torch.as_tensor(adv + V, dtype=torch.float32)
                for _ in range(4):
                    for idx in torch.randperm(len(buf)).split(256):
                        dist = masked_dist(net.pi(S[idx]), M[idx]); ratio = torch.exp(dist.log_prob(Aa[idx]) - LP[idx])
                        ploss = -torch.min(ratio * At[idx], ratio.clamp(0.8, 1.2) * At[idx]).mean() - a.ent * dist.entropy().mean()
                        vloss = ((net.v(S[idx]).squeeze(-1) - ret_t[idx]) ** 2).mean()
                        opt.zero_grad(); (ploss + 0.5 * vloss).backward(); gn = float(nn.utils.clip_grad_norm_(net.parameters(), 10.0)); opt.step()
            if step >= next_eval:
                next_eval += a.eval_every
                checkpoint(step, net, kind, dict(train_ret=float(np.mean(ep)), pol_loss=float(ploss), v_loss=float(vloss), grad_norm=gn,
                                                 read_frac=float(np.mean([t[2] < 3 for t in buf])), ep_len=len(buf) / len(ep)))
    # 최선 체크포인트 저장·재적재 확인·test
    torch.save(best[1], od + "/best.pt")
    net2 = MLP(D, NA, (128, 128)) if kind == "q" else PiV(D, NA); net2.load_state_dict(torch.load(od + "/best.pt"))
    vj2, rs = eval_J(env, va, greedy_policy(net2, kind))
    with open(od + "/val.jsonl", "w") as f:
        for r in rs: f.write(json.dumps(r) + "\n")
    summ = dict(tag=tag, best_val_J=best[0], best_step=best[2], reload_val_J=vj2, reload_ok=abs(vj2 - best[0]) < 1e-9,
                val_read_rate=float(np.mean([sum(r["reads"].values()) > 0 for r in rs])), train_sec=round(time.time() - t0, 1), env_steps=a.steps)
    json.dump(summ, open(od + "/summary.json", "w"), indent=1); print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
