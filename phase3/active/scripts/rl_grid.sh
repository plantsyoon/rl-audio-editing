#!/usr/bin/env bash
# seed 0 하이퍼파라미터 격자 (사전 등록 §1): 16 실행, 동시 8
cd ~/aecrl/phase3/active
PY=~/aecrl/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
J=logs/rl_grid_jobs.txt; : > $J
for algo in dqn ddqn; do for lr in 0.0003 0.001; do for e in 50000 150000; do
  echo "--algo $algo --lr $lr --eps_decay $e --seed 0 --tag main_${algo}_lr${lr}_x${e}_seed0" >> $J; done; done; done
for algo in reinforce ppo; do for lr in 0.0003 0.001; do for ent in 0.0 0.01; do
  echo "--algo $algo --lr $lr --ent $ent --seed 0 --tag main_${algo}_lr${lr}_x${ent}_seed0" >> $J; done; done; done
cat $J | xargs -P 8 -I{} sh -c "nice -n 19 $PY scripts/rl_train.py {} > logs/\$(echo '{}' | awk '{print \$NF}').log 2>&1"
echo RL_GRID_DONE
