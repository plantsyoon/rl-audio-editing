#!/usr/bin/env bash
set -euo pipefail
# FREEZE 뒤 sealed 한 번 + 백업. CPU 만. 접속이 끊겨도 계속.
#   cd ~/aecrl/phase4/rlhf && setsid nohup bash run_sealed.sh > results/sealed_run.log 2>&1 < /dev/null &
cd $HOME/aecrl/phase4/rlhf
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
PY=$HOME/aecrl/.venv/bin/python
say() { echo "## $* [$(date '+%m-%d %H:%M:%S')]"; }
fin() { local rc=$?; [ $rc -eq 0 ] && say "SEALED_DONE" || say "SEALED_ABORT rc $rc"; }
trap fin EXIT
say "시작 sha $(sha256sum "$0" | cut -c1-12) FREEZE $(sha256sum docs/FREEZE.json | cut -c1-12)"
[ -f results/sealed.json ] && { say "sealed.json 이미 있음, 다시 돌리지 않음"; exit 3; }
nice -n 10 $PY -W ignore experiments/run_sealed.py > results/sealed.log 2>&1
B="${HOME:?}/aec/backup/20261201/rlhf_phase4"
mkdir -p "$B"
cp -a results docs data/split.json data/audit.json "$B/"
say "백업 $B"
