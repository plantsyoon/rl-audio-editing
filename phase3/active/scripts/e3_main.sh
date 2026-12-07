#!/usr/bin/env bash
# [탐색적 E3] 같은 네트워크(MLP 128-128)·같은 평가. 전문가 = B4 (배포 가능). PPO 설정은 scratch 최선과 같게 (lr 3e-4, ent 0.01, 300k 단계).
cd ~/aecrl/phase3/active
PY=~/aecrl/.venv/bin/python
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
J=logs/e3_jobs.txt; : > $J
for s in 0 1 2 3 4; do
  echo "bc --expert b4 --n_per 4 --seed $s --tag explo_bc_b4_seed$s" >> $J
  echo "dagger --expert b4 --iters 5 --n_per 2 --seed $s --tag explo_dagger_b4_seed$s" >> $J
  echo "bcppo --expert b4 --n_per 4 --steps 300000 --lr 0.0003 --ent 0.01 --seed $s --tag explo_bcppo_b4_seed$s" >> $J
done
cat $J | xargs -P ${P:-10} -I{} sh -c "nice -n 19 $PY scripts/il_offline.py {} > logs/\$(echo '{}' | awk '{print \$NF}').log 2>&1"
echo E3_DONE
