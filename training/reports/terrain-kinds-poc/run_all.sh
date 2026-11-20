#!/usr/bin/env bash
# The whole proof of concept: 48 short runs.
#
#   same-site    hold one court scan out, train on the others, grade on the one
#                held out. Three ways round. Scans 1 and 2 share a crater, so
#                they are always held out together.
#   competition  train on all four court scans, grade on the 20 May
#                competition run.
#
# Each is run four ways with the same seed and the same training crops:
#   shared   one network that outputs rocks and craters
#   rock     a network for rocks alone
#   crater   a network for craters alone
#   shared3  one network that outputs rocks, craters and trenches
# Trenches are never graded on the competition run: the robot keeps digging
# them, so one outline cannot describe them.
#
# Safe to stop and start again: finished runs are skipped.
#   STEPS=30 SEEDS=42 ./run_all.sh     two-minute check that everything runs
#                                      (delete training/experiments/terrain-kinds-poc after)
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [ -z "${PY:-}" ]; then
  # this folder's own, then the laptop's project, then the desktop's project
  for PY in .venv/bin/python "$HOME/Documents/rocklabel/.venv/bin/python" \
            "$HOME/Documents/Rocklabel/rocklabel/.venv/bin/python" python3; do
    command -v "$PY" >/dev/null && break
  done
fi
POC=training/reports/terrain-kinds-poc/poc.py
OUT=training/experiments/terrain-kinds-poc
STEPS=${STEPS:-1500}
SEEDS=${SEEDS:-"42 43 44"}
echo "python: $PY   steps: $STEPS   seeds: $SEEDS"
$PY -c 'import torch; print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - this will run on the processor and be slow")'

run() {  # stage, folder, arm, seed, "train scans", "test scans"
  local d=$OUT/$2/$3-seed$4
  [ -f "$d/results.json" ] && return 0
  mkdir -p "$OUT/$2"
  # shellcheck disable=SC2086
  $PY $POC train --stage "$1" --arm "$3" --seed "$4" --steps "$STEPS" \
      --train $5 --test $6 --out "$d" 2>&1 | tee "$d.log"
}

$PY $POC clouds
for seed in $SEEDS; do
  for arm in shared rock crater shared3; do
    run same-site   same-site/hold-scan3   $arm $seed "scan1 scan2 scan4" "scan3"
    run same-site   same-site/hold-scan4   $arm $seed "scan1 scan2 scan3" "scan4"
    run same-site   same-site/hold-scan1-2 $arm $seed "scan3 scan4"       "scan1 scan2"
    run competition competition            $arm $seed "scan1 scan2 scan3 scan4" "ksc"
  done
done
$PY $POC collect
