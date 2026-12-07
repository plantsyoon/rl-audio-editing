#!/bin/bash
cd ~/aecrl && export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
nohup nice -n 19 .venv/bin/python phase2/seqenv/analysis/feats_edit.py smoke p105 L2x --loop 180 >> phase2/seqenv/analysis/logs/feats.log 2>&1 &
