#!/bin/bash
# Small pilot: a handful of short headless runs, to test the pipeline end to end.
cd "$(dirname "$0")"
source /opt/ros/lyrical/setup.bash
source ../install/setup.bash
for s in 21 22 23 24 25 26 27 28; do
  [ -f runs/drive-s$s/raw.npz ] || timeout 400 python3 sim_run.py --scenario drive --seed $s --duration 150 --domain 77
done
for s in 31 32 33 34; do
  [ -f runs/mine-s$s/raw.npz ] || timeout 500 python3 sim_run.py --scenario mine --seed $s --duration 240 --domain 77
done
echo PILOT DONE
