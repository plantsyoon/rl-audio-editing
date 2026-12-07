#!/usr/bin/env bash
# perception venv, CPU 전용, aec-work 바이트코드 없음
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${T:-4} MKL_NUM_THREADS=${T:-4} TOKENIZERS_PARALLELISM=false
cd $HOME/aecrl/phase3/active
exec nice -n 19 $HOME/aec-work/newarch/.venvs/perception/bin/python "$@"
