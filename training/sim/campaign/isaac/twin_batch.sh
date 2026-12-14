#!/bin/bash
# ./twin_batch.sh FIRST LAST [JOBS]
# Makes real-ground training copies FIRST..LAST of competition run 2: adds made-up
# rocks, pits and trenches (twin_dress.py), replays the stretch in Isaac Sim
# (replay.py, lidar only) and stacks a training map (twin_cloud.py --train).
# Finished steps are skipped. Result: data/twin-ksc2/tw-s<k>/mapnet-v2/.
HERE="$(cd "$(dirname "$0")" && pwd)"; SIM="$(dirname "$HERE")"
PY=~/Documents/Rocklabel/rocklabel/.venv/bin/python
one() {
  k=$1; d=$SIM/data/twin-ksc2-src/tw-s$k; dest=$SIM/data/twin-ksc2/tw-s$k
  [ -f $d/objects.json ] || $PY $HERE/twin_dress.py $SIM/runs/twin-KSC2 $d --seed $((100+k)) --window 300 > /dev/null || { echo "tw-s$k dress FAILED"; return; }
  read t0 t1 < <(python3 -c "import json;o=json.load(open('$d/objects.json'));print(o['t0'],o['t1'])")
  mkdir -p $d/isaac
  if [ ! -f $d/isaac/raw.npz ]; then
    (cd ~/isaacsim-trial && OMNI_KIT_ACCEPT_EULA=YES timeout 3600 systemd-run --user --scope -q -p MemoryMax=12G \
      ./env/bin/python $HERE/replay.py $d --no-camera --plain --bare --up 1 --t0 $t0 --t1 $t1 > $d/isaac/replay.log 2>&1 < /dev/null)
  fi
  [ -f $d/isaac/raw.npz ] || { echo "tw-s$k replay FAILED"; return; }
  [ -f $dest/mapnet-v2/cloud.npz ] || OMP_NUM_THREADS=2 $PY $HERE/twin_cloud.py $d --train $dest > $d/cloud.log 2>&1
  echo "tw-s$k $t0-$t1 $([ -f $dest/mapnet-v2/cloud.npz ] && echo ok || echo cloud FAILED) $(date +%H:%M)"
}
export -f one; export HERE SIM PY
seq $1 $2 | xargs -P ${3:-2} -I{} bash -c 'one {}'
echo "TWIN BATCH DONE $1 $2"
