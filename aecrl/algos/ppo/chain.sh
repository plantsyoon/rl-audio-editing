#!/bin/bash
cd "$HOME/aecrl/algos/PPO-clip (masked, GAE) — Track B 주 알고리즘"
while kill -0 678565 2>/dev/null; do sleep 20; done
nice -n 19 ~/aecrl/.venv/bin/python launch.py explore --par 5 > logs/launch_explore.log 2>&1
CUDA_VISIBLE_DEVICES="" AECRL_THREADS=2 OMP_NUM_THREADS=2 nice -n 19 ~/aecrl/.venv/bin/python -W ignore aggregate.py report > logs/aggregate.log 2>&1
echo CHAIN_DONE >> logs/aggregate.log
