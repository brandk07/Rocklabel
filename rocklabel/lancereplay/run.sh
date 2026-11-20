#!/bin/bash
# Replay a Lance recording through cardinal-perception - the robot's own
# localisation and KFC mapping, exactly as Lance runs it - and run the map
# model on the map it builds, live. Watch it in Foxglove.
#
#   run.sh [options] [RECORDING.mcap]     (default: the competition run)
#   (or: rocklabel lance-replay ..., which is what the dashboard runs)
#
#   --rate X          playback speed (default 1; perception keeps up at 1-2)
#   --robot lance1|lance2   which robot's perception/TF preset (default lance2)
#   --checkpoint P [P ...]  map model(s); each is shown on its own as m1..m4,
#                     side by side in Foxglove (default: hand-over model)
#   --average         average the checkpoints into one model (m1) instead
#   --threshold T     starting threshold (default 0.5; change it live in Foxglove)
#   --period S        seconds between model scorings (default 1)
#   --tta             also score the map rotated/mirrored and average
#   --port N          Foxglove bridge port (default 8766; 8765 is the dashboard's)
#   --paused          start paused; resume from Foxglove or with
#                     ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume
#   --open-foxglove   open the Foxglove app on this replay once it is up
#   --ros-ws DIR      the Lance ROS workspace (default $LANCE_WS or ~/Documents/lanceDataSim)
#
# Foxglove layout: foxglove-layout.json next to this script (the Lance layout
# plus a ROCK MODEL tab). Topics per model N (fixed frame "odom"):
# /rock_model/mN/cells (fields prob and height), /rock_model/mN/rocks,
# /rock_model/mN/outlines, /rock_model/mN/grid; readouts on /rock_model/stats.
# Settings are parameters of /rock_model (Foxglove's Parameters panel).
# ROS runs on domain ${ROS_DOMAIN_ID:-57}, this machine only; export the same to
# use ros2 topic from another terminal.
set -u
ORIG_ARGS=("$@")
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BAG="$REPO/recordings/archive/misc/lance_raw_data_2026_05_20-12_50_53_0.mcap"
RATE=1 ROBOT=lance2 PORT=8766 PAUSED=0 OPEN_FG=0 AVERAGE=0 NODE_ARGS=() CKPTS=()
ROS_WS=${LANCE_WS:-$HOME/Documents/lanceDataSim}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --rate) RATE=$2; shift 2 ;;
    --robot) ROBOT=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --ros-ws) ROS_WS=$2; shift 2 ;;
    --paused) PAUSED=1; shift ;;
    --open-foxglove) OPEN_FG=1; shift ;;
    --average) AVERAGE=1; shift ;;
    --threshold|--period|--bag-start|--bag-end) NODE_ARGS+=("$1" "$2"); shift 2 ;;
    --tta) NODE_ARGS+=("$1"); shift ;;
    --checkpoint) shift
      # Only .pt files: a recording given after the list stays the recording.
      while [[ $# -gt 0 && $1 == *.pt ]]; do CKPTS+=("$(readlink -f "$1")"); shift; done ;;
    -h|--help) sed -n 2,28p "$0"; exit 0 ;;
    --*) echo "unknown option $1"; exit 2 ;;
    *) BAG=$1; shift ;;
  esac
done
BAG=$(readlink -f "$BAG")
[ -e "$BAG" ] || { echo "no such recording: $BAG"; exit 1; }
[ -f "$ROS_WS/install/setup.bash" ] || { echo "no built ROS workspace at $ROS_WS (set --ros-ws)"; exit 1; }
[ -x "$REPO/.venv/bin/python" ] && NODE_ARGS+=(--python "$REPO/.venv/bin/python")
# One slot per model, or all of them averaged into one.
if [ ${#CKPTS[@]} -gt 0 ]; then
  if [ $AVERAGE = 1 ]; then
    NODE_ARGS+=(--slot "$(IFS=,; echo "${CKPTS[*]}")")
  else
    for c in "${CKPTS[@]}"; do NODE_ARGS+=(--slot "$c"); done
  fi
fi

# Everything below runs under one memory cap: if it grows past it, only this
# replay is stopped, not the desktop.
if [ -z "${LANCE_REPLAY_CAPPED:-}" ]; then
  export LANCE_REPLAY_CAPPED=1
  exec systemd-run --user --scope -q -p MemoryMax=${MEM_MAX:-10G} -p MemorySwapMax=0 \
    "$0" "${ORIG_ARGS[@]}"
fi

# The dashboard runs inside the rocklabel venv, whose python3 (3.12) would
# shadow the ROS one (3.14) for every ROS Python program - the model node and
# perception's own helper scripts died on `import rclpy` that way. Take the
# venv off PATH; the model worker still gets the venv Python by full path.
PATH=$(printf %s "$PATH" | tr : '\n' | grep -vxF -e "${VIRTUAL_ENV:-/nonexistent}/bin" \
  -e "$REPO/.venv/bin" | paste -sd:)
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
hash -r

set +u
source /opt/ros/lyrical/setup.bash
source "$ROS_WS/install/setup.bash"
set -u
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-57} ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if ! python3 -c "import rclpy" 2> /dev/null; then
  echo "error: $(command -v python3) cannot import rclpy; the ROS Python is needed for the model node"
  exit 1
fi
if ss -ltn | grep -q ":$PORT "; then
  echo "port $PORT is in use (another replay still running?); pick another with --port"; exit 1
fi
nvidia-smi > /dev/null 2>&1 || echo "WARNING: nvidia-smi fails - the model will run on the CPU (slow)"

# Each part runs in its own process group (setsid), so stopping it reaches
# everything ros2 launch started under it, not just the launcher. The whole
# stop takes under 4 s: the dashboard's Stop escalates to SIGKILL after 6 s,
# and a cleanup cut short would leave perception running.
pids=()
alive() { for p in "${pids[@]}"; do pgrep -g "$p" > /dev/null && return 0; done; return 1; }
STATUS=0
cleanup() {
  trap - EXIT INT TERM
  echo "stopping..."
  for p in "${pids[@]}"; do kill -INT -- "-$p" 2>/dev/null; done
  for i in $(seq 12); do alive || break; sleep 0.25; done
  for p in "${pids[@]}"; do kill -KILL -- "-$p" 2>/dev/null; done
  exit $STATUS
}
trap cleanup EXIT INT TERM

# A replay that was killed outright leaves FastDDS shared-memory segments
# behind, and enough of them make service replies go missing. This removes
# only segments no live process is using.
timeout 30 fastdds shm clean > /dev/null 2>&1 || true

echo "recording: $BAG"
setsid ros2 launch lance lance.launch.py replay:=${ROBOT}_perception foxglove_bridge:=null bag:="$BAG" &
LAUNCH=$!; pids+=($LAUNCH)
# Only the model's own settings go to Foxglove's Parameters panel: the replay
# runs dozens of perception nodes, and their parameters would bury these.
setsid ros2 run foxglove_bridge foxglove_bridge --ros-args -p port:=$PORT -p address:=127.0.0.1 \
  -p use_sim_time:=true -p "param_whitelist:=['^/rock_model\\.(threshold|period|scoring|outlines|outline_.*)$']" \
  > /dev/null 2>&1 &
pids+=($!)
setsid python3 "$HERE/model_node.py" "${NODE_ARGS[@]}" &
MODEL=$!; pids+=($MODEL)

# Anything that can block runs in the background and is waited for: bash only
# runs the Stop trap between commands, and `wait` is interruptible where a
# foreground command is not. Service replies can get lost (seen when old
# shared-memory segments were lying about), so every call has a timeout and
# playback is confirmed rather than assumed.
bg() { "$@" & wait $!; }
svc() { bg timeout 8 ros2 service call "$@"; }
playing() { svc /rosbag2_player/is_paused rosbag2_interfaces/srv/IsPaused 2>/dev/null | grep -q "paused=False"; }

# The player starts paused; wait for it, set the speed, and start it.
for i in $(seq 60); do
  bg ros2 service list 2>/dev/null | grep -q /rosbag2_player/resume && break
  bg sleep 1
done
if [ "$RATE" != 1 ]; then
  svc /rosbag2_player/set_rate rosbag2_interfaces/srv/SetRate "{rate: $RATE}" > /dev/null 2>&1
fi
bg sleep 3   # let perception and the model node subscribe before the first scan
if [ $PAUSED = 0 ]; then
  for i in 1 2 3 4 5; do
    svc /rosbag2_player/resume rosbag2_interfaces/srv/Resume > /dev/null 2>&1
    playing && break
    [ $i = 5 ] && echo "WARNING: could not confirm playback started; resume with" \
      "ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume"
  done
fi
echo
echo "=== Foxglove: open connection ws://localhost:$PORT"
echo "=== Layout: $HERE/foxglove-layout.json  (import once; ROCK MODEL tab)"
echo "=== Stop with Ctrl-C (or Stop on the dashboard)"
echo
if [ $OPEN_FG = 1 ]; then
  xdg-open "foxglove://open?ds=foxglove-websocket&ds.url=ws://localhost:$PORT/" > /dev/null 2>&1 \
    || echo "could not open Foxglove; connect to ws://localhost:$PORT by hand"
fi
# A replay without its model is not what anyone asked for: if the model node
# dies, say so and stop the lot (the dashboard shows the job as failed).
wait -n $LAUNCH $MODEL
if ! kill -0 $MODEL 2> /dev/null; then
  echo "ERROR: the model node exited (see its messages above); stopping the replay"
  STATUS=1
fi
