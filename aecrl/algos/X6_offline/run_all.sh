#!/bin/bash
# Launch all X6 offline-RL jobs (CPU only, nice 19, NPAR concurrent x 1 thread). Jobs with done.flag are skipped,
# so re-running this script resumes only the missing/failed jobs.
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export P="$HOME/aecrl/.venv/bin/python"
mkdir -p joblogs
COVS=${COVS:-"wide narrow"}
jobs() {
for cov in $COVS; do for seed in 0 1 2 3 4; do for fold in 0 1 2 3 4; do
  for spec in "bc 0" "dqn_max 0" "ddqn 0" "cql 0.1" "cql 1" "cql 3"; do
    set -- $spec; echo "$1 $2 $cov $fold $seed"
  done; done; done; done
}
one() {
  algo=$1; alpha=$2; cov=$3; fold=$4; seed=$5
  n=$algo; [ "$algo" = cql ] && n=cql_a$alpha
  d=runs/$cov/$n/f${fold}_s${seed}
  [ -f "$d/done.flag" ] && return 0
  nice -n 19 "$P" -W ignore train.py --algo $algo --alpha $alpha --cov $cov --fold $fold --seed $seed --threads 1 \
     > joblogs/${cov}_${n}_f${fold}_s${seed}.log 2>&1 || echo "FAIL $*"
}
export -f one
jobs | xargs -P ${NPAR:-8} -L 1 bash -c 'one "$@"' _
echo ALL_DONE
