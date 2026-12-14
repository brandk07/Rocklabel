#!/bin/bash
# ./isaac/twin_arms.sh ARMS.txt    one training per line:   name | ENV=VALUE ... | train args
# Like xarms.sh, but each finished network is graded only on run 1's finished map
# (experiments/real/LANCE/<name>.json), the blind test for copies of run 2.
cd "$(dirname "$0")/.."
PY=~/Documents/Rocklabel/rocklabel/.venv/bin/python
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
  [ -f experiments/real/LANCE/$name.json ] || $CAP $PY real_eval.py LANCE $name=$out/final.pt > $out/real-lance.log 2>&1 < /dev/null
  echo "$name: graded $(date +%H:%M)"
done
echo "TWIN ARMS DONE $1"
