#!/bin/bash
# Runs every experiment in parallel (CPU, one thread each). From the repo root:  bash run_all.sh
# Then: python src/experiments.py final; python src/experiments.py recheck   (need grid, ga_s0, bo_s0)
# Note: results/bo_s0_noguard.json is my first BO run without the duplicate guard (kept as evidence).
PY=${PY:-python}
export PYTHONPATH=src
mkdir -p results/logs
printf "%s\n" "grid" "ga --seed 0" "ga --seed 1" "ga --seed 2" "bo --seed 0" "bo --seed 1" "bo --seed 2" \
  "random --seed 0" "random --seed 1" "random --seed 2" "noise" "shuffle" "longrun" |
  xargs -P ${WORKERS:-7} -I{} sh -c '$0 src/experiments.py {} > "results/logs/$(echo {} | tr -d " -").log" 2>&1' $PY
