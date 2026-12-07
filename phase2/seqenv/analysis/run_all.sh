#!/bin/bash
# Full analysis refresh on whatever pilot data is scored now (CPU only). Usage: bash analysis/run_all.sh [--synthetic]
set -u
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd ~/aecrl
A=phase2/seqenv/analysis
PY="nice -n 19 .venv/bin/python"
SYN="${1:-}"
RES=${RES:-$A/results}; REP=${REP:-$A}; mkdir -p $RES
NAMES=$(for d in phase2/seqenv/pilot/*/runs; do n=$(basename $(dirname $d)); [ "$n" != unit ] && echo -n "$n "; done)
D2=$(ls -d phase2/seqenv/pilot/*/runs/L2 >/dev/null 2>&1 && echo -n "$NAMES")   # depth-2 analysis uses all collections; clips without a finished level 2 are excluded
echo "[$(date +%H:%M:%S)] names: $NAMES | depth2: $D2"
$PY $A/feats_edit.py $NAMES 2>&1 | grep -v -i warn
$PY $A/tree_stats.py $NAMES > $RES/tree_stats.txt 2>&1
$PY $A/tree_analysis.py --names $NAMES --max_depth 1 --out $RES/tree_d1.json $SYN 2>&1 | grep -v -i warn | tail -30
if [ -n "$D2" ]; then
  $PY $A/tree_analysis.py --names $D2 --max_depth 2 --out $RES/tree_d2.json $SYN 2>&1 | grep -v -i warn | tail -30
fi
$PY $A/rl_tree.py --names $NAMES --max_depth 1 --seeds 3 --updates 150 --procs 10 --out $RES/rl_d1.json $SYN 2>&1 | grep -v -i warn | tail -40
if [ -n "$D2" ]; then
  $PY $A/rl_tree.py --names $D2 --max_depth 2 --seeds 3 --updates 150 --procs 10 --out $RES/rl_d2.json $SYN 2>&1 | grep -v -i warn | tail -40
fi
$PY $A/make_reports.py $RES $REP
echo "[$(date +%H:%M:%S)] done"
