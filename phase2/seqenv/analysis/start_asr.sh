#!/bin/bash
cd ~/aecrl && export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
for k in 0 1 2; do
nohup nice -n 19 .venv/bin/python phase2/seqenv/analysis/asr_feats.py smoke p105 L2x --loop 240 --shard $k/3 >> phase2/seqenv/analysis/logs/asr_$k.log 2>&1 &
done
