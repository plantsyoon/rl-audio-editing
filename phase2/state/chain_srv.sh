#!/bin/bash
export CUDA_VISIBLE_DEVICES=""
P=~/aecrl/.venv/bin/python
cd ~/aecrl/phase2/state
$P launch_state.py --states full T TS TSC TP TSP SCP CP P init full_noise32 --mu 0.5 0 --par 12 > logs/launch_b1_resume.log 2>&1
$P launch_state.py --states full TSC init T --mu 0.5 --shuffle --par 12 > logs/launch_shuf_srv.log 2>&1
