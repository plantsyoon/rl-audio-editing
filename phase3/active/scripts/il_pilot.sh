#!/usr/bin/env bash
# [탐색적] 모방·오프라인 파일럿 (구현 검증용, 작게). 3 갈래 병렬.
cd ~/aecrl/phase3/active
PY="nice -n 19 $HOME/aecrl/.venv/bin/python scripts/il_offline.py"
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
echo '{"name": "b4", "why": "val 에서 Read 허용 비-RL 기준선 중 최선 (B4 Immediate Greedy, val J 0.586); B5 Greedy VOI 는 -3.53"}' > results/deployable_expert.json
( $PY bc --expert b4 --seed 0 --tag pilot_bc_b4 --n_per 2 > logs/pilot_bc_b4.log 2>&1
  $PY dagger --expert b4 --iters 3 --seed 0 --tag pilot_dagger_b4 --n_per 2 > logs/pilot_dagger_b4.log 2>&1
  $PY bcppo --expert b4 --steps 60000 --seed 0 --tag pilot_bcppo_b4 --n_per 2 > logs/pilot_bcppo_b4.log 2>&1 ) &
( $PY bc --expert oracle --seed 0 --tag pilot_bc_oracle --n_per 2 > logs/pilot_bc_oracle.log 2>&1
  $PY dagger --expert oracle --iters 3 --seed 0 --tag pilot_dagger_oracle --n_per 2 > logs/pilot_dagger_oracle.log 2>&1 ) &
( for b in narrow medium wide; do $PY collect --behavior $b --episodes 2000 --seed 0 > logs/collect_$b.log 2>&1; done
  for d in narrow wide; do for al in bc dqn cql; do $PY offline --algo $al --data $d --seed 0 --tag pilot_off_${al}_$d > logs/pilot_off_${al}_$d.log 2>&1; done; done ) &
wait
echo IL_PILOT_DONE
