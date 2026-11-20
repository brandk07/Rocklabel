#!/bin/bash
# ./run_arms.sh ARMS.txt    one map-model training per line:  name | train args
# Finished arms are skipped. Logs: experiments/mapnet/<name>/train.log
cd "$(dirname "$0")"
PY=~/Documents/Rocklabel/rocklabel/.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
grep -v '^#' "$1" | grep '|' | while IFS='|' read -r name args; do
  name=$(echo $name); out=experiments/mapnet/$name
  [ -f $out/final.pt ] && continue
  mkdir -p $out
  t0=$(date +%s)
  $PY mapnet_sim.py train --out $out --val $args > $out/train.log 2>&1 < /dev/null
  ls $out/epoch-*.pt 2>/dev/null | head -n -1 | xargs -r rm -f
  rm -rf $out/lance-epoch-0* 2>/dev/null
  echo "$name: $(( $(date +%s) - t0 ))s $([ -f $out/final.pt ] && echo ok || echo FAILED)"
done
echo "ARMS DONE $1"
