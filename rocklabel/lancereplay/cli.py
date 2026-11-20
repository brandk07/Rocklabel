"""``rocklabel lance-replay``: check the inputs, then hand over to ``run.sh``.

The replay itself is a ROS launch (cardinal-perception, the bag player, a
Foxglove bridge and the model node), so this only does what is cheaper to get
right in Python - refuse a recording or checkpoint that cannot work, with a
reason, before anything starts - and then replaces itself with the script, so
a Stop from the dashboard reaches the script's own cleanup.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RUN_SH = os.path.join(HERE, "run.sh")

#: The competition run: the only recording on disk with Lance's raw lidar and IMU.
DEFAULT_RECORDING = "recordings/archive/misc/lance_raw_data_2026_05_20-12_50_53_0.mcap"
#: The hand-over map model (sim + volleyball + arena).
DEFAULT_CHECKPOINT = os.path.expanduser(
    "~/Documents/lanceDataSim/simdata/experiments/mapnet/final-deploy-vb+arena+sim67/final.pt")
#: What cardinal-perception subscribes to on Lance.
NEEDED_TOPICS = ("/multiscan/lidar_scan", "/multiscan/imu")


def add_lance_replay_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("recording", nargs="?", default=DEFAULT_RECORDING, metavar="RECORDING.mcap",
                   help="a robot recording (ROS 2 bag with /multiscan/lidar_scan and "
                        f"/multiscan/imu); default: the competition run, {DEFAULT_RECORDING}")
    p.add_argument("--checkpoint", nargs="+", default=None, metavar="CKPT.pt",
                   help="map-model checkpoint(s); up to four are shown side by side in "
                        "Foxglove as m1..m4 (default: final-deploy-vb+arena+sim67)")
    p.add_argument("--average", action="store_true",
                   help="average the checkpoints into one model instead of comparing them")
    p.add_argument("--rate", type=float, default=1.0,
                   help="playback speed, a multiple of real time (default 1)")
    p.add_argument("--robot", choices=["lance2", "lance1"], default="lance2",
                   help="which robot's perception and body preset to use (default lance2)")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="starting threshold for detections and outlines (default 0.5; "
                        "change it live in Foxglove's Parameters panel)")
    p.add_argument("--period", type=float, default=1.0,
                   help="seconds between model scorings (default 1)")
    p.add_argument("--tta", action="store_true",
                   help="also score the map rotated and mirrored, and average")
    p.add_argument("--port", type=int, default=8766,
                   help="Foxglove bridge port (default 8766; the dashboard has 8765)")
    p.add_argument("--paused", action="store_true",
                   help="start with playback paused")
    p.add_argument("--open-foxglove", action="store_true",
                   help="open the Foxglove app on this replay once it is up")
    p.add_argument("--ros-ws", default=None, metavar="DIR",
                   help="the built Lance ROS workspace (default $LANCE_WS or "
                        "~/Documents/lanceDataSim)")


MAX_COMPARED = 4


def recording_span(path: str) -> tuple[float, float] | None:
    """First and last message time of a recording, in seconds, if it says."""
    try:
        from mcap.reader import make_reader
        with open(path, "rb") as f:
            st = make_reader(f).get_summary().statistics
        return st.message_start_time * 1e-9, st.message_end_time * 1e-9
    except Exception:  # noqa: BLE001 - only the progress readout needs it
        return None


def check_recording(path: str) -> str | None:
    """Why ``path`` cannot be replayed through cardinal-perception, or None."""
    if not os.path.isfile(path):
        return f"no such recording: {path}"
    try:
        from mcap.reader import make_reader
        with open(path, "rb") as f:
            summary = make_reader(f).get_summary()
    except Exception as e:  # noqa: BLE001 - any unreadable file gets the same answer
        return f"{path}: not a readable .mcap ({e})"
    topics = {c.topic for c in summary.channels.values()} if summary else set()
    missing = [t for t in NEEDED_TOPICS if t not in topics]
    if missing:
        hint = (" It is a lidarrig recording (/lidar/frames); those have no robot "
                "lidar/IMU topics to replay." if "/lidar/frames" in topics else "")
        return f"{path} has no {', '.join(missing)}.{hint}"
    return None


def check_checkpoint(path: str) -> str | None:
    """Why ``path`` is not a single-output map-model checkpoint, or None."""
    if not os.path.isfile(path):
        return f"no such checkpoint: {path}"
    import torch
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001 - any unreadable file gets the same answer
        return f"{path}: not a readable checkpoint ({type(e).__name__})"
    if not isinstance(ck, dict) or "arch" not in ck or "feature_set" not in ck:
        return (f"{path} is not a map-model checkpoint (the per-point classifiers "
                "run in Live view instead)")
    if ck.get("kinds"):
        return (f"{path} is a {len(ck['kinds'])}-kind model ({', '.join(ck['kinds'])}); "
                "the replay runs single-output rock models only")
    return None


def run(args: argparse.Namespace) -> int:
    recording = os.path.abspath(args.recording)
    if not os.path.exists(recording) and not os.path.isabs(args.recording):
        recording = os.path.join(REPO, args.recording)
    checkpoints = [os.path.abspath(c) for c in (args.checkpoint or [DEFAULT_CHECKPOINT])]
    problems = [p for p in [check_recording(recording), *map(check_checkpoint, checkpoints)] if p]
    if len(checkpoints) > MAX_COMPARED and not args.average:
        problems.append(f"{len(checkpoints)} models picked; Foxglove shows up to "
                        f"{MAX_COMPARED} side by side (or tick 'average them' to make one)")
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 1

    argv = [recording, "--rate", str(args.rate), "--robot", args.robot,
            "--threshold", str(args.threshold), "--period", str(args.period),
            "--port", str(args.port), "--checkpoint", *checkpoints]
    span = recording_span(recording)
    if span:
        argv += ["--bag-start", f"{span[0]:.3f}", "--bag-end", f"{span[1]:.3f}"]
    if args.average:
        argv.append("--average")
    if args.tta:
        argv.append("--tta")
    if args.paused:
        argv.append("--paused")
    if args.open_foxglove:
        argv.append("--open-foxglove")
    if args.ros_ws:
        argv += ["--ros-ws", os.path.abspath(args.ros_ws)]
    names = [os.path.basename(os.path.dirname(c)) for c in checkpoints]
    print(f"[rocklabel] lance-replay: {os.path.basename(recording)}", flush=True)
    if args.average:
        print(f"[rocklabel]   m1 = average of {', '.join(names)}", flush=True)
    else:
        for i, n in enumerate(names):
            print(f"[rocklabel]   m{i + 1} = {n}", flush=True)
    try:
        from .layout import ensure_layout
        print(f"[rocklabel] Foxglove layout: {ensure_layout(args.ros_ws)}", flush=True)
    except Exception as e:  # noqa: BLE001 - the replay runs without it
        print(f"[rocklabel] could not build the Foxglove layout: {e}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # Replace this process: the dashboard's Stop signals this pid's group, and
    # the script's trap is what shuts the ROS processes down.
    os.execv("/bin/bash", ["bash", RUN_SH, *argv])
    return 0  # not reached
