"""Console entry point: rocklabel {inspect, slam, label, driftcheck, generate,
trim, selfhits, nearview, fixpath, trackslam, preview, record, live, dash}.

Recording paths are positional (``rocklabel label run.mcap``); the old
``--mcap``/``--out`` flag spellings still work.

``rocklabel dash`` opens a local web dashboard over everything above - it runs
these same commands as subprocesses and shows the inventory they produce.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import ConfigError, apply_overrides, load_config
from .profiles import DEFAULT_PROFILE, PROFILES, ProfileError, apply_profile
from .recording.fixpath import DEFAULT_BLEND_S, DEFAULT_SCALE_M
from .recording.nearview import (DEFAULT_ALWAYS_KEEP_M, DEFAULT_CELL_M,
                                 DEFAULT_SLACK_M)
from .recording.selfhits import DEFAULT_RADIUS as DEFAULT_SELFHIT_RADIUS
from .recording.trackslam import DEFAULT_STRIDE as DEFAULT_TRACKSLAM_STRIDE


def _add_config_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="YAML config file (see config.example.yaml); "
                                    "omit to use built-in defaults")


def _add_mcap_arg(p: argparse.ArgumentParser) -> None:
    """Accept the recording either positionally or as --mcap (legacy)."""
    p.add_argument("mcap_pos", nargs="?", metavar="RECORDING.mcap",
                   help="path to the .mcap recording (ROS 2 bag or native lidarrig)")
    p.add_argument("--mcap", dest="mcap_flag", help=argparse.SUPPRESS)


def _add_level_args(p: argparse.ArgumentParser) -> None:
    """Levelling flags, shared by every command that replays a recording.

    All three must agree on the frame: labels are stored in world coordinates,
    so labelling levelled and generating unlevelled misplaces every rock.
    """
    p.add_argument("--level", choices=["auto", "off", "ground", "manual"],
                   help="undo a tilted sensor mount before anything sees the points: "
                        "'auto' (default) measures it and leaves already-level "
                        "recordings alone, 'ground' insists on a floor fit, "
                        "'manual' uses --mount-roll/--mount-pitch "
                        "(default from config: off)")
    p.add_argument("--mount-roll", type=float, metavar="DEG",
                   help="known sensor mount roll (deg); implies --level manual")
    p.add_argument("--mount-pitch", type=float, metavar="DEG",
                   help="known sensor mount pitch (deg); implies --level manual")


def _apply_level_args(cfg: dict, args: argparse.Namespace) -> dict:
    mode = args.level
    if mode is None and (args.mount_roll is not None or args.mount_pitch is not None):
        mode = "manual"
    return apply_overrides(cfg, {
        "level.mode": mode,
        "level.mount_roll_deg": args.mount_roll,
        "level.mount_pitch_deg": args.mount_pitch,
    })


def _resolve_mcap(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    path = getattr(args, "mcap_pos", None) or getattr(args, "mcap_flag", None)
    if not path:
        parser.error("missing recording path (rocklabel <command> RECORDING.mcap)")
    return path


def _parse_box(text: str, parser: argparse.ArgumentParser) -> tuple[float, ...]:
    """Parse a --box value: six comma-separated meters, x0,x1,y0,y1,z0,z1."""
    try:
        vals = tuple(float(v) for v in text.replace(" ", "").split(","))
    except ValueError:
        parser.error(f"--box {text!r}: every value must be a number")
    if len(vals) != 6:
        parser.error(f"--box {text!r}: expected 6 numbers (x0,x1,y0,y1,z0,z1), "
                     f"got {len(vals)}")
    return vals


def default_dataset_dir(profile: str, mcap_path: str) -> str:
    """Where a dataset lands when --out is left off: datasets/<profile>/<run>.

    Putting the profile in the path is the point. A directory called
    ``datasets/VolleyBallTest4.reslam`` says nothing about how its frames were
    cut, and two agents already drew wrong conclusions from exactly that.
    """
    import os.path

    stem = os.path.basename(mcap_path)
    if stem.endswith(".mcap"):
        stem = stem[: -len(".mcap")]
    return os.path.join("datasets", profile, stem)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rocklabel",
        description="Offline LiDAR rock labeling and training-dataset generation. "
                    "Works on ROS 2 bags (PointCloud2 + /tf) and native lidarrig "
                    "recordings (/lidar/frames) alike - the format is auto-detected.",
    )
    parser.add_argument("--version", action="version", version=f"rocklabel {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="print topics, fields, TF frames, and time span of an mcap")
    p.add_argument("mcap", help="path to the .mcap recording")
    _add_config_arg(p)

    from .slam.cli import add_slam_args

    p = sub.add_parser(
        "slam",
        help="re-solve a recording's sensor trajectory offline and write a new "
             "recording; the input file is never modified",
    )
    add_slam_args(p)

    p = sub.add_parser("label", help="interactively label rocks and craters on the fused world-frame cloud")
    _add_mcap_arg(p)
    _add_config_arg(p)
    p.add_argument("--labels", help="label JSON to resume editing (default: <mcap>.labels.json)")
    p.add_argument("--stride", type=int, help="accumulate every Nth scan (default from config: 1)")
    p.add_argument("--min-hits", type=int, metavar="N",
                   help="drop fused voxels that fewer than N scans ever hit "
                        "(default: 1 = keep everything). Real ground "
                        "and rocks come back in the same voxel on every look, "
                        "while a stray return claims a fresh voxel each scan, so "
                        "raising this clears scattered mid-air points without "
                        "thinning solid surfaces. Try 3-10 on a long recording; "
                        "lower it if rocks start disappearing")
    p.add_argument("--carve", action="store_true",
                   help="EXPERIMENTAL. Build "
                        "the cloud with ray carving instead of plain accumulation: "
                        "a point is removed only after repeated later observations "
                        "put it in visible free space. Rays retain their source "
                        "viewpoints and supporting returns protect confirmed geometry. "
                        "Keep it opt-in until the Lance per-rock visual audit passes")
    p.add_argument(
        "--carve-assumed-pose-uncertainty",
        type=float,
        metavar="M",
        help="fallback pose uncertainty for ray carving when the recording has "
             "no measured uncertainty. Omit to allow support but disable "
             "destructive carving; pass 0 only to explicitly treat replay "
             "poses as exact",
    )
    p.add_argument("--robot-map", action="store_true",
                   help="build the cloud the way the robot's own mapper "
                        "(cardinal-perception in lance-ws) does: 2 cm points, "
                        "any point a later beam passes near deleted. Returns are "
                        "taken out to --robot-map-range and the whole drive is "
                        "kept. Cannot be combined with --carve")
    p.add_argument("--robot-map-range", type=float, default=8.0, metavar="M",
                   help="with --robot-map: returns further than this from the "
                        "sensor never enter the map, and beams only delete "
                        "points out to it (default: 8; the robot itself uses 2.5)")
    p.add_argument("--z-min", type=float, help="initial lower z clip (meters)")
    p.add_argument("--z-max", type=float, help="initial upper z clip (meters)")
    p.add_argument("--dump-accumulated", metavar="CLOUD.PLY",
                   help="write the fused cloud to a PLY file and exit without opening a window")
    p.add_argument("--fallback-viewer", action="store_true",
                   help="use the legacy pick-then-terminal viewer instead of the GUI")
    _add_level_args(p)

    p = sub.add_parser("driftcheck", help="overlay first/last 10%% of scans around one rock to spot odometry drift")
    _add_mcap_arg(p)
    p.add_argument("--labels", required=True, help="label JSON produced by 'rocklabel label'")
    p.add_argument("--rock-id", type=int, required=True, help="id of the rock to inspect")
    p.add_argument("--report-only", action="store_true",
                   help="print the measured early-vs-late offset and exit without "
                        "opening the 3D window (works over SSH and in scripts)")
    _add_config_arg(p)
    _add_level_args(p)

    p = sub.add_parser("generate", help="write both training-dataset formats from a labeled recording")
    _add_mcap_arg(p)
    p.add_argument("--labels", help="label JSON (default: <mcap>.labels.json)")
    p.add_argument("--profile", default=DEFAULT_PROFILE, choices=sorted(PROFILES),
                   help="named way of cutting frames, which is the single "
                        "biggest lever on the resulting dataset; "
                        + "; ".join(f"{k} = {v.title}" for k, v in PROFILES.items())
                        + f" (default: {DEFAULT_PROFILE})")
    _add_config_arg(p)
    p.add_argument("--out", help="dataset output directory (default: "
                                 "datasets/<profile>/<recording name>)")
    p.add_argument("--sweep-cache", metavar="DIR",
                   help="read already-decoded sweeps from DIR instead of decoding "
                        "the recording (version-2 configs only; written by "
                        "`rocklabel-train nhcampaign --phase prepare`). Refused "
                        "if DIR was built from a different recording, label file "
                        "or levelling")
    _add_level_args(p)

    p = sub.add_parser(
        "trim",
        help="shrink/salvage a recording: keep only LiDAR+TF topics and an optional "
             "time window; also recovers truncated (never-finalized) mcaps",
    )
    _add_mcap_arg(p)
    p.add_argument("--out", required=True, help="output .mcap to write")
    _add_config_arg(p)
    p.add_argument("--start-s", type=float,
                   help="keep messages from this many seconds after the recording starts")
    p.add_argument("--end-s", type=float,
                   help="keep messages up to this many seconds after the recording starts")
    p.add_argument("--topic", action="append", default=[], metavar="TOPIC",
                   help="extra topic to keep (repeatable); LiDAR+TF topics are always kept")
    p.add_argument("--all-topics", action="store_true",
                   help="keep every topic (trim only by time)")

    p = sub.add_parser(
        "selfhits",
        help="write a copy of a recording with the points that hit the robot "
             "itself removed (the trail a robot-mounted sensor leaves behind)",
    )
    _add_mcap_arg(p)
    p.add_argument("--out", help="output .mcap to write (required unless --measure)")
    _add_config_arg(p)
    p.add_argument("--radius", type=float, default=DEFAULT_SELFHIT_RADIUS,
                   metavar="M",
                   help="drop every point closer than this to the sensor, in "
                        "meters. The sensor sits above the ground, so real "
                        "terrain can never come this close - only the machine "
                        "the sensor is bolted to "
                        f"(default: {DEFAULT_SELFHIT_RADIUS})")
    p.add_argument("--box", action="append", default=[], metavar="X0,X1,Y0,Y1,Z0,Z1",
                   help="also drop points inside this box in sensor coordinates "
                        "(meters, repeatable). For a part that reaches past the "
                        "radius, e.g. a mast or a raised blade")
    p.add_argument("--handheld", action="store_true",
                   help="the sensor was carried by hand: also drop the person "
                        "holding it, i.e. everything from the sensor back 1.6 m "
                        "and 0.8 m to either side")
    p.add_argument("--measure", action="store_true",
                   help="do not write anything: report how far the robot's own "
                        "structure reaches and what --radius to use")
    p.add_argument("--dry-run", action="store_true",
                   help="report how much would be removed without writing a file")

    p = sub.add_parser(
        "nearview",
        help="write a copy of a recording keeping only each patch of ground's "
             "closest views - removes the raised streaks far-away returns leave",
    )
    _add_mcap_arg(p)
    p.add_argument("--out", help="output .mcap to write (required unless --dry-run)")
    _add_config_arg(p)
    p.add_argument("--always-keep", type=float, default=DEFAULT_ALWAYS_KEEP_M,
                   metavar="M",
                   help="returns closer than this to the sensor are always kept "
                        f"(default: {DEFAULT_ALWAYS_KEEP_M})")
    p.add_argument("--slack", type=float, default=DEFAULT_SLACK_M, metavar="M",
                   help="further out, keep a return only if it is within this "
                        "much of the closest the robot ever saw that patch from "
                        f"(default: {DEFAULT_SLACK_M})")
    p.add_argument("--cell", type=float, default=DEFAULT_CELL_M, metavar="M",
                   help=f"size of a ground patch, in meters (default: {DEFAULT_CELL_M})")
    p.add_argument("--dry-run", action="store_true",
                   help="report how much would be removed without writing a file")

    p = sub.add_parser(
        "fixpath",
        help="write a copy of a robot recording with its jumpy onboard path "
             "rebuilt from the IMU and track encoders, so small rocks stop smearing",
    )
    _add_mcap_arg(p)
    p.add_argument("--out", help="output .mcap to write (required unless --dry-run)")
    _add_config_arg(p)
    p.add_argument("--scale", type=float, default=DEFAULT_SCALE_M, metavar="M",
                   help="metres of travel per track encoder count "
                        f"(default: {DEFAULT_SCALE_M})")
    p.add_argument("--blend", type=float, default=DEFAULT_BLEND_S, metavar="S",
                   help="seconds over which the onboard estimate pulls the "
                        f"rebuilt path back (default: {DEFAULT_BLEND_S})")
    p.add_argument("--dry-run", action="store_true",
                   help="report what would change without writing a file")

    p = sub.add_parser(
        "trackslam",
        help="write a copy of a robot recording with its path re-solved by "
             "fitting the scans together, guided by the IMU and track encoders "
             "- for open ground where the robot's own odometry falls apart",
    )
    _add_mcap_arg(p)
    p.add_argument("--out", help="output .mcap to write (required unless --dry-run)")
    _add_config_arg(p)
    p.add_argument("--scale", type=float, default=DEFAULT_SCALE_M, metavar="M",
                   help="metres of travel per track encoder count "
                        f"(default: {DEFAULT_SCALE_M})")
    p.add_argument("--stride", type=int, default=DEFAULT_TRACKSLAM_STRIDE, metavar="N",
                   help="use every Nth scan for the solve "
                        f"(default: {DEFAULT_TRACKSLAM_STRIDE})")
    p.add_argument("--lock-heading", action="store_true",
                   help="take which way the robot faces from the IMU alone; the "
                        "scans only correct position and tilt")
    p.add_argument("--dry-run", action="store_true",
                   help="solve and report without writing a file")

    from .live.run import add_live_args

    p = sub.add_parser(
        "record",
        help="run the live rig (SICK multiScan over UDP, or the simulator) and "
             "record the stream to a native .mcap - recording starts immediately",
    )
    add_live_args(p, record_cmd=True)

    p = sub.add_parser(
        "live",
        help="live rig viewer without auto-recording: S toggles recording, --play "
             "replays an mcap, --model colors points by a trained model's predictions",
    )
    add_live_args(p, record_cmd=False)

    p = sub.add_parser("preview", help="browse the frames of a generated dataset (BEV cells, "
                                       "sample centers, label spheres) with a transport bar")
    p.add_argument("out_pos", nargs="?", metavar="DATASET_DIR",
                   help="dataset directory written by 'rocklabel generate'")
    p.add_argument("--out", dest="out_flag", help=argparse.SUPPRESS)
    p.add_argument("--run", help="run_id (needed only if the dataset has several runs)")
    p.add_argument("--frame", type=int, help="frame index to start at (default: first frame)")
    p.add_argument("--list", action="store_true", help="list available frame indices and exit")

    p = sub.add_parser("coverage",
                       help="check a generated dataset actually contains every "
                            "labelled rock, and how far from the sensor they "
                            "appear")
    p.add_argument("dataset_dir", metavar="DATASET_DIR",
                   help="dataset directory written by 'rocklabel generate'")
    p.add_argument("--labels-dir", default=None,
                   help="where to look for label files if the paths recorded in "
                        "the manifest no longer exist (e.g. labels/volleyball)")
    p.add_argument("--json", dest="as_json", default=None, metavar="PATH",
                   help="also write the full per-rock numbers to this file")

    from .lancereplay.cli import add_lance_replay_args

    p = sub.add_parser(
        "lance-replay",
        help="replay a robot recording through cardinal-perception (Lance's own "
             "localisation and mapping) with a map model scoring the map it "
             "builds; watch in Foxglove",
    )
    add_lance_replay_args(p)

    p = sub.add_parser(
        "dash",
        help="open the web dashboard: run every command from a browser, with "
             "live sensor status and an inventory of recordings/datasets/models",
    )
    p.add_argument("--root", default=".",
                   help="project directory to manage (default: the current one)")
    p.add_argument("--port", type=int, default=8765, help="port to serve on (default 8765)")
    p.add_argument("--host", default="127.0.0.1",
                   help="interface to bind (default 127.0.0.1; the dashboard can "
                        "start processes, so only widen this on a trusted link)")
    p.add_argument("--no-browser", action="store_true",
                   help="do not open a browser window on startup")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "dash":
        # Before load_config: the dashboard manages a whole project directory
        # and has no single offline config of its own.
        try:
            from .dashboard import run_dashboard
        except ImportError as e:
            print(f"error: the dashboard needs Flask (pip install -e '.[dash]'): {e}",
                  file=sys.stderr)
            return 2
        try:
            run_dashboard(root=args.root, host=args.host, port=args.port,
                          open_browser=not args.no_browser)
        except KeyboardInterrupt:
            print("\n[rocklabel] dashboard stopped.")
        return 0

    if args.command == "lance-replay":
        # Before load_config: the replay is run by Lance's own ROS stack and
        # reads none of the offline settings.
        from .lancereplay.cli import run as run_lance_replay
        return run_lance_replay(args)

    if args.command == "slam":
        # Before load_config: the solver works on a recording's own frames and
        # poses and never touches the offline topics/crop/sample settings.
        from .slam.cli import run as run_slam
        return run_slam(args)

    cfg_path = getattr(args, "config", None)
    try:
        cfg = load_config(cfg_path)
    except (ConfigError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    from .dataset.generate import ManifestConflict
    from .geometry.leveling import LevelError
    from .recording.mcap_io import McapFormatError
    from .recording.selfhits import SelfHitError
    from .recording.pose import PoseUnavailable

    try:
        if args.command == "inspect":
            from .recording.inspect_cmd import run_inspect
            run_inspect(args.mcap, cfg)
        elif args.command == "label":
            mcap = _resolve_mcap(args, parser)
            cfg = apply_overrides(cfg, {
                "labeler.stride": args.stride,
                "labeler.z_min": args.z_min,
                "labeler.z_max": args.z_max,
            })
            cfg = _apply_level_args(cfg, args)
            from .gui.labeler import run_label
            run_label(mcap, cfg, args.labels, args.stride, args.z_min, args.z_max,
                      dump_accumulated=args.dump_accumulated,
                      fallback_viewer=args.fallback_viewer,
                      min_hits=args.min_hits, carve=args.carve,
                      carve_assumed_pose_uncertainty=(
                          args.carve_assumed_pose_uncertainty
                      ),
                      robot_map=args.robot_map,
                      robot_map_range=args.robot_map_range)
        elif args.command == "driftcheck":
            cfg = _apply_level_args(cfg, args)
            from .gui.driftcheck import run_driftcheck
            run_driftcheck(_resolve_mcap(args, parser), args.labels, args.rock_id, cfg,
                           report_only=args.report_only)
        elif args.command == "generate":
            mcap = _resolve_mcap(args, parser)
            labels = args.labels
            if not labels:
                from .gui.labeler import default_labels_path
                labels = default_labels_path(mcap)
            # Profile last, so it is the final word on the settings it owns
            # even when a --config file also named them.
            cfg = apply_profile(cfg, args.profile)
            cfg = _apply_level_args(cfg, args)
            out = args.out or default_dataset_dir(args.profile, mcap)
            from .dataset.generate import run_generate
            from .config import validate_generator
            validate_generator(cfg["generator"])
            run_generate(mcap, labels, out, cfg, profile=args.profile,
                         sweep_cache=args.sweep_cache)
        elif args.command == "trim":
            from .recording.trim import run_trim
            run_trim(_resolve_mcap(args, parser), args.out, cfg, extra_topics=args.topic,
                     start_s=args.start_s, end_s=args.end_s, all_topics=args.all_topics)
        elif args.command == "selfhits":
            from .recording.selfhits import (measure, print_measure,
                                             run_selfhits)
            mcap = _resolve_mcap(args, parser)
            if args.measure:
                print_measure(measure(mcap, cfg))
            else:
                if not args.out and not args.dry_run:
                    parser.error("selfhits needs --out (or --dry-run/--measure)")
                boxes = [_parse_box(b, parser) for b in args.box]
                if args.handheld:
                    from .recording.selfhits import HANDHELD_BOX
                    boxes.append(HANDHELD_BOX)
                run_selfhits(mcap, args.out or "", cfg, radius=args.radius,
                             boxes=boxes,
                             dry_run=args.dry_run)
        elif args.command == "nearview":
            from .recording.nearview import run_nearview
            mcap = _resolve_mcap(args, parser)
            if not args.out and not args.dry_run:
                parser.error("nearview needs --out (or --dry-run)")
            run_nearview(mcap, args.out or "", cfg, always_keep_m=args.always_keep,
                         slack_m=args.slack, cell_m=args.cell, dry_run=args.dry_run)
        elif args.command == "fixpath":
            from .recording.fixpath import run_fixpath
            mcap = _resolve_mcap(args, parser)
            if not args.out and not args.dry_run:
                parser.error("fixpath needs --out (or --dry-run)")
            run_fixpath(mcap, args.out or "", cfg, scale_m=args.scale,
                        blend_s=args.blend, dry_run=args.dry_run)
        elif args.command == "trackslam":
            from .recording.trackslam import run_trackslam
            mcap = _resolve_mcap(args, parser)
            if not args.out and not args.dry_run:
                parser.error("trackslam needs --out (or --dry-run)")
            run_trackslam(mcap, args.out or "", cfg, scale_m=args.scale,
                          stride=args.stride, lock_heading=args.lock_heading,
                          dry_run=args.dry_run)
        elif args.command in ("record", "live"):
            from .live.run import run_live
            run_live(args, record_cmd=(args.command == "record"))
        elif args.command == "coverage":
            from .dataset.coverage import measure_dataset, print_report
            result = measure_dataset(args.dataset_dir, args.labels_dir)
            print_report(result)
            if args.as_json:
                import json as _json
                with open(args.as_json, "w") as f:
                    _json.dump(result, f, indent=2)
                print(f"\nwrote {args.as_json}")
        elif args.command == "preview":
            out_dir = args.out_pos or args.out_flag
            if not out_dir:
                parser.error("missing dataset directory (rocklabel preview DATASET_DIR)")
            from .gui.preview import run_preview
            run_preview(out_dir, args.run, args.frame, args.list)
    except (ConfigError, ProfileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (McapFormatError, PoseUnavailable, ManifestConflict, LevelError,
            SelfHitError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
