#!/bin/bash
for p in $(ps -eo pid,cmd | awk "/python .*analysis\/feats_edit.py/ && !/awk/ {print \$1}"); do kill $p; done
sleep 1
bash ~/aecrl/phase2/seqenv/analysis/start_feats_loop.sh
