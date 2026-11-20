#!/bin/bash
# Runs after round X3: round X4, then grades three-seed ensembles of each recipe.
cd "$(dirname "$0")"
while systemctl --user is-active -q xarms-x3; do sleep 60; done
./xarms.sh arms-x4.txt
PY=~/Documents/Rocklabel/rocklabel/.venv/bin/python
CAP="systemd-run --user --scope -q -p MemoryMax=${MEM_MAX:-14G} -p MemorySwapMax=0"
export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_ARENA_MAX=2
for r in x3-r1 x3-r2 x3-both x3-all x5-burst; do
  m=experiments/mapnet/$r
  [ -f $m-s42/final.pt ] && [ -f $m-s43/final.pt ] && [ -f $m-s44/final.pt ] || continue
  spec=${r}x3=$m-s42/final.pt,$m-s43/final.pt,$m-s44/final.pt
  [ -f experiments/live/KSC2-full/${r}x3.json ] || $CAP $PY live_eval.py KSC2 --mode full --step 5 $spec > /dev/null 2>&1
  [ -f experiments/live/LANCE-full/${r}x3.json ] || $CAP $PY live_eval.py LANCE --mode full --step 10 $spec > /dev/null 2>&1
  [ -f experiments/real/KSC2/${r}x3.json ] || $CAP $PY real_eval.py KSC2 $spec > /dev/null 2>&1
  [ -f experiments/real/LANCE/${r}x3.json ] || $CAP $PY real_eval.py LANCE $spec > /dev/null 2>&1
  echo "${r}x3: graded"
done
[ -f experiments/real/LANCE/sim85x3.json ] || $CAP $PY real_eval.py LANCE sim85x3=experiments/mapnet/final-sim85-s42/final.pt,experiments/mapnet/final-sim85-s43/final.pt,experiments/mapnet/final-sim85-s44/final.pt > /dev/null 2>&1
echo "X4 AFTER DONE"
