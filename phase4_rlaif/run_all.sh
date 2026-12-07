#!/usr/bin/env bash
set -euo pipefail
# Phase 4 남은 단계를 서버에서 스스로 끝까지 돌린다 (CPU 만, NO_GPU_LAUNCH 유지). 접속이 끊겨도 계속.
#   cd ~/aecrl/phase4/rlhf && setsid nohup bash run_all.sh > results/run_all.log 2>&1 < /dev/null &
# 끝 줄: "## RUN_ALL_(DONE|ABORT) ..."
cd $HOME/aecrl/phase4/rlhf
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
PY=$HOME/aecrl/.venv/bin/python
say() { echo "## $* [$(date '+%m-%d %H:%M:%S')]"; }
fin() { local rc=$?; [ $rc -eq 0 ] && say "RUN_ALL_DONE" || say "RUN_ALL_ABORT rc $rc"; }
trap fin EXIT
say "시작 sha $(sha256sum "$0" | cut -c1-12)"
[ -f results/cv_c11.json ] && [ -f results/cv_gb1.json ] || { say "cv 결과 없음"; exit 2; }
say "1/3 정책 학습 OOF gb1"
nice -n 10 $PY -W ignore experiments/run_pol.py gb1 > results/pol_gb1.log 2>&1
say "2/3 정책 학습 OOF c11"
nice -n 10 $PY -W ignore experiments/run_pol.py c11 > results/pol_c11.log 2>&1
say "3/3 최종 평가 (c11 sealed 한 번, GB1 참고)"
nice -n 10 $PY -W ignore experiments/run_sealed.py > results/sealed.log 2>&1
mkdir -p "${HOME:?}/aec/backup/20261201/rlhf_phase4"
cp -a results docs data/split.json data/audit.json "${HOME:?}/aec/backup/20261201/rlhf_phase4/"
say "백업 ~/aec/backup/20261201/rlhf_phase4"
