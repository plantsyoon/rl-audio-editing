#!/bin/bash
export CUDA_VISIBLE_DEVICES=""
P=~/aecrl/.venv/bin/python
cd ~/aecrl/phase2/state
while pgrep -f chain_srv.sh >/dev/null; do sleep 10; done
$P launch_state.py --states S1_bge S1_bge_rp S1_e5 S1_clapt S2_bge S2_clapt A_only TA_nophi TA_all TA_dsp TA_clap TA_clap_rp --mu 0.5 --par 12 > logs/launch_b23_mu05.log 2>&1
$P launch_state.py --states S1_bge S1_bge_rp S1_e5 S1_clapt S2_bge S2_clapt A_only TA_nophi TA_all --mu 0 --par 12 > logs/launch_b23_mu0.log 2>&1
$P launch_state.py --states S1_bge S2_bge TA_all --mu 0.5 --shuffle --par 12 > logs/launch_shuf2.log 2>&1
