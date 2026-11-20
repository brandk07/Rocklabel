#!/bin/bash
# ./xarms.sh ARMS.txt    one training per line:   name | ENV=VALUE ... | train args
# After each training the model is graded live (map as it grows) on both
# competition runs and on run 2's finished map. Finished arms are skipped.
# One job at a time, each under a memory cap.
cd "$(dirname "$0")"
PY=~/Documents/Rocklabel/rocklabel/.venv/bin/python
# Hand freed memory back to the system: without this the loader keeps ~8 GB of freed arrays (85 clouds) and the run sits at 14 GB.
export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
CAP="systemd-run --user --scope -q -p MemoryMax=${MEM_MAX:-14G} -p MemorySwapMax=0"
grep -v '^#' "$1" | grep '|' | while IFS='|' read -r name envs args; do
  name=$(echo $name); out=experiments/mapnet/$name
  if [ ! -f $out/final.pt ]; then
    mkdir -p $out; t0=$(date +%s)
    env $envs $CAP $PY mapnet_sim.py train --out $out --val $args > $out/train.log 2>&1 < /dev/null
    ls $out/epoch-*.pt 2>/dev/null | head -n -1 | xargs -r rm -f
    ls -d $out/lance-epoch-* 2>/dev/null | head -n -1 | xargs -r rm -rf
    echo "$name: trained in $(( $(date +%s) - t0 ))s $([ -f $out/final.pt ] && echo ok || echo FAILED)"
  fi
  [ -f $out/final.pt ] || continue
  [ -f experiments/live/KSC2-full/$name.json ] || $CAP $PY live_eval.py KSC2 --mode full --step 5 $name=$out/final.pt > $out/live-ksc2.log 2>&1 < /dev/null
  [ -f experiments/live/LANCE-full/$name.json ] || $CAP $PY live_eval.py LANCE --mode full --step 10 $name=$out/final.pt > $out/live-lance.log 2>&1 < /dev/null
  [ -f experiments/real/KSC2/$name.json ] || $CAP $PY real_eval.py KSC2 $name=$out/final.pt > $out/real-ksc2.log 2>&1 < /dev/null
  [ -f experiments/real/LANCE/$name.json ] || $CAP $PY real_eval.py LANCE $name=$out/final.pt > $out/real-lance.log 2>&1 < /dev/null
  echo "$name: graded"
done
echo "XARMS DONE $1"
