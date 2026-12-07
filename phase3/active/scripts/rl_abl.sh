#!/usr/bin/env bash
# 최선 알고리즘(REINFORCE lr 3e-4, ent 0) 설정으로: H=1 (G3a 비교용), 제거 실험 iii 예산 특징, iv 보상 섞기, v H=2. seed 0-4.
cd ~/aecrl/phase3/active
PY=~/aecrl/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
J=logs/rl_abl_jobs.txt; : > $J
B="--algo reinforce --lr 0.0003 --ent 0.0"
for s in 0 1 2 3 4; do
  echo "$B --H 1 --seed $s --tag hsweep_H1_seed$s" >> $J
  echo "$B --H 2 --seed $s --tag abl_H2_seed$s" >> $J
  echo "$B --budget_feat 0 --seed $s --tag abl_nobudget_seed$s" >> $J
  echo "$B --shuffle_reward 1 --seed $s --tag abl_shuffle_seed$s" >> $J
done
cat $J | xargs -P ${P:-6} -I{} sh -c "nice -n 19 $PY scripts/rl_train.py {} > logs/\$(echo '{}' | awk '{print \$NF}').log 2>&1"
echo RL_ABL_DONE
