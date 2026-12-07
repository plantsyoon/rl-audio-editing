#!/usr/bin/env bash
# seed 0 격자에서 val 로 고른 알고리즘별 최선 설정 -> seed 1-4. + Read 행동 금지(제거 실험 ii) / Read 정보 제거(i) 를 최선 알고리즘 설정으로 seed 0-4.
cd ~/aecrl/phase3/active
PY=~/aecrl/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
J=logs/rl_seed_jobs.txt
$PY - > $J <<'PY'
import json, glob, os
best = {}
for f in glob.glob("runs/main_*_seed0/summary.json"):
    s = json.load(open(f)); c = json.load(open(os.path.dirname(f) + "/config.json")); algo = c["algo"]
    if algo not in best or s["best_val_J"] > best[algo][0]: best[algo] = (s["best_val_J"], c, os.path.basename(os.path.dirname(f)).rsplit("_seed", 1)[0])
top = max(best, key=lambda a: best[a][0])
json.dump({a: dict(val=v[0], cfg=v[2]) for a, v in best.items()} | {"top_algo": top}, open("results/rl_best_cfg.json", "w"), indent=1)
def args(c, extra=""):
    x = "--algo %s --lr %s" % (c["algo"], c["lr"])
    x += " --eps_decay %d" % c["eps_decay"] if c["algo"] in ("dqn", "ddqn") else " --ent %s" % c["ent"]
    return x + extra
for a, (v, c, name) in best.items():
    for s in (1, 2, 3, 4): print(args(c) + " --seed %d --tag %s_seed%d" % (s, name, s))
c = best[top][1]
for s in range(5):
    print(args(c) + " --allow_read 0 --seed %d --tag abl_noreadact_seed%d" % (s, s))
    print(args(c) + " --read_feat 0 --seed %d --tag abl_noreadfeat_seed%d" % (s, s))
PY
cat $J | xargs -P 8 -I{} sh -c "nice -n 19 $PY scripts/rl_train.py {} > logs/\$(echo '{}' | awk '{print \$NF}').log 2>&1"
echo RL_SEEDS_DONE
