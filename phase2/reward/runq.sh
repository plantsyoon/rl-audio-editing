#!/bin/bash
# usage: runq.sh jobs.txt NPROC
export CUDA_VISIBLE_DEVICES=""; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd ~/aecrl/phase2/reward
xargs -P $2 -I CMD nice -n 19 bash -c CMD < $1
