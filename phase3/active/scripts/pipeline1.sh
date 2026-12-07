#!/usr/bin/env bash
# 빌드 뒤 1단계: 계측 검증 → 신탁·템플릿 (병렬) → R0 → 지도 기준선. CPU 전용, nice 19, 동시 ≤ 12.
cd ~/aecrl/phase3/active
PY=~/aecrl/.venv/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
T=4 bash scripts/run_p.sh scripts/build_env.py --validate 20 > logs/validate.log 2>&1
for i in $(seq 0 7); do nice -n 19 $PY scripts/oracle_all.py --part=$i/8 > logs/oracle_$i.log 2>&1 & done
for i in 0 1; do nice -n 19 $PY scripts/run_templates.py --part=$i/2 > logs/templates_$i.log 2>&1 & done
nice -n 19 $PY scripts/tabular.py > logs/tabular.log 2>&1 &
wait
for tag in "main" "noread --allow_read 0" "H1 --H 1" "H2 --H 2" "H3 --H 3" "H5 --H 5"; do
  set -- $tag; t=$1; shift
  nice -n 19 $PY scripts/supervised.py --tag $t "$@" > logs/sup_$t.log 2>&1 &
done
wait
echo PIPELINE1_DONE
