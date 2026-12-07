#!/bin/bash
# usage: runq.sh jobs.txt NPROC  -- runs each line through train.py, skips runs whose .done exists
cd ~/aecrl/algos/linucb_lints
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cat "$1" | xargs -P "$2" -I{} bash -c 'nice -n 19 ~/aecrl/.venv/bin/python -W ignore train.py {} --skip_done 1 >> logs/post.log 2>&1 || echo "FAIL {}" >> logs/fail.log'
echo ALLDONE >> logs/post.log
