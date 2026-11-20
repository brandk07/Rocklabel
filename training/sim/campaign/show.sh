#!/bin/bash
# Watch one simulated run in the Gazebo window.
#   ./show.sh drive 11          robot wanders a random arena (seed 11)
#   ./show.sh mine 12 300       robot digs, dumps and wanders for 300 simulated seconds
#   ./show.sh mine 12 300 1.0   same, on the roughest ground (0 = smooth, default 0.8)
#   ./show.sh mine 12 300 0.8 4 same, in arena style 4
# Arena styles (5th argument, default 0 = Sam's plain arena):
#   1 crowded: more rocks, touching clusters, some blocks
#   2 as 1 with bigger clusters, more blocks, irregular rimless craters
#   4 as 2 with rocks against walls and tall flat-topped boxes
#   (3, wide low rocks, made the models worse; kept only for reference)
# Each seed is a different arena. The run is also recorded under runs-shown/.
cd "$(dirname "$0")"
source /opt/ros/lyrical/setup.bash
source ../install/setup.bash
style=()
[ "${5:-0}" != "0" ] && style=(--crowd "$5")
exec python3 sim_run.py --scenario "${1:-drive}" --seed "${2:-11}" --duration "${3:-180}" --rough "${4:-0.8}" "${style[@]}" --gui --foxglove --domain 78 --out runs-shown
