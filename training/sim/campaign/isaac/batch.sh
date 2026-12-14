#!/bin/bash
# ./batch.sh SET_DIR N_RUNS [JOBS]
# Replay the first N_RUNS runs of a set through Isaac Sim's lidar (no cameras),
# JOBS at a time (default 2; each needs about 10 GB of RAM), then make a twin
# set SET_DIR-isaac whose runs are the same in every way except raw.npz, so
# mapnet_sim.py and fuse.py read it as an ordinary set.
#   ./batch.sh ../data/mine-rough 12
set -u
SET=$(realpath "$1"); N=$2; JOBS=${3:-2}
HERE=$(dirname "$(realpath "$0")")
export OMNI_KIT_ACCEPT_EULA=YES HERE
one() {
  run=$1
  [ -f "$run/isaac/raw.npz" ] && { echo "$(basename $run): already done"; return; }
  mkdir -p "$run/isaac"
  mkdir "$run/isaac/.busy" 2>/dev/null || { echo "$(basename $run): another batch has it"; return; }
  trap 'rmdir "$run/isaac/.busy" 2>/dev/null' RETURN
  t0=$(date +%s)
  cd ~/isaacsim-trial && timeout 3000 systemd-run --user --scope -q -p MemoryMax=12G \
    ./env/bin/python "$HERE/replay.py" "$run" --no-camera > "$run/isaac/replay.log" 2>&1
  echo "$(basename $run): $(( $(date +%s) - t0 ))s $([ -f $run/isaac/raw.npz ] && echo ok || echo FAILED)"
}
export -f one
ls -d "$SET"/*-s* | sort -t s -k 2 -n | awk -F'-s' '{print $NF" "$0}' | sort -n | cut -d' ' -f2- | head -n "$N" \
  | xargs -P "$JOBS" -I{} bash -c 'one {}'
TWIN="$SET-isaac"; mkdir -p "$TWIN"
for run in $(ls -d "$SET"/*-s* | awk -F'-s' '{print $NF" "$0}' | sort -n | cut -d' ' -f2- | head -n "$N"); do
  [ -f "$run/isaac/raw.npz" ] || continue
  d="$TWIN/$(basename $run)"; mkdir -p "$d"
  ln -sfn "$run/isaac/raw.npz" "$d/raw.npz"; ln -sfn "$run/run.json" "$d/run.json"
  ln -sfn "$run/dump" "$d/dump"; ln -sfn "$run/env" "$d/env"
done
echo "BATCH DONE $(ls "$TWIN" | wc -l) runs in $TWIN"
