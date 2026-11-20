"""`rocklabel fixpath`: rebuild a jumpy robot path from the IMU and track encoders.

The Lance robot's onboard odometry on the 2026-10-03 volleyball runs is wrong
in a way that smears every small rock: 40-51% of its motion over one-second
steps is *sideways*, which a tracked robot cannot do, and its heading changes
agree with neither the IMU (correlation ~0.2) nor the track encoders - while
those two agree with each other at 0.98. What the onboard estimate does get
right is the long run: it does not drift off the way pure dead reckoning does.

So this keeps each source for what it is good at - a complementary filter:

  heading   fast changes from the IMU orientation, slow correction from the
            onboard heading (the IMU has no compass, so it drifts)
  position  fast changes from track travel along that heading, slow
            correction from the onboard position (tracks slip on sand, and
            the metres-per-count scale is only approximate)
  height, roll, pitch   kept from the onboard estimate - the robot really
            does rock over the sand, and every smoother tried made it worse

"Slow" is a Gaussian of ``blend_s`` seconds. Measured on setup 8
(LanceVolleyBall9) the five known rocks come out ~25% tighter (24.4 -> 17.8 cm
RMS radius); re-solving with `rocklabel slam` made the same runs worse.

Only the ``odom -> base_link`` transforms on /tf change, patched in place, so
every other byte - clouds, IMU, telemetry - is copied through untouched. Run it
*before* `nearview`, which places points with these poses.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field

import numpy as np
from mcap.records import Message
from mcap_ros2.decoder import DecoderFactory
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .selfhits import SelfHitError, _Cdr, print_rewrite_footer, rewrite_clouds

#: Metres of robot travel per encoder count (mean of both tracks). Fitted on
#: setup 8; the slow correction absorbs the error of a rough value.
DEFAULT_SCALE_M = 0.003
#: Seconds over which the onboard estimate pulls the fast path back.
DEFAULT_BLEND_S = 2.0
IMU_TOPIC = "/multiscan/imu"
LEFT_TOPIC = "/lance/track_left/info"
RIGHT_TOPIC = "/lance/track_right/info"
#: A counter step bigger than this per second is a reset, not motion (the
#: tracks top out near 130 counts/s; resets jump ~28,000 at once).
MAX_COUNTS_PER_S = 1000.0


# --------------------------------------------------------------------------- #
# /tf byte layout
# --------------------------------------------------------------------------- #
@dataclass
class _TfEntry:
    stamp_ns: int        # whole nanoseconds: matched exactly, never via floats
    parent: str
    child: str
    offset: int          # byte offset of translation.x; 7 float64s follow


def _parse_tf(data: bytes) -> list[_TfEntry]:
    """Walk a CDR tf2_msgs/TFMessage, noting where each transform's numbers sit."""
    c = _Cdr(data)
    out = []
    for _ in range(c.u32()):
        sec = c.i32()
        nsec = c.u32()
        parent = c.string().lstrip("/")
        child = c.string().lstrip("/")
        c._align(8)
        out.append(_TfEntry(sec * 1_000_000_000 + nsec, parent, child, c.off))
        c.off += 7 * 8
    return out


def _patch_tf(data: bytes, entry: _TfEntry, T: np.ndarray) -> bytes:
    q = Rotation.from_matrix(T[:3, :3]).as_quat()   # x, y, z, w - ROS order
    buf = bytearray(data)
    struct.pack_into("<7d", buf, entry.offset, *T[:3, 3], *q)
    return bytes(buf)


# --------------------------------------------------------------------------- #
# reading the inputs
# --------------------------------------------------------------------------- #
@dataclass
class PathInputs:
    tf_t: np.ndarray                      # (n,) onboard pose stamps, s
    tf_ns: np.ndarray                     # (n,) the same, whole ns, for matching
    tf_T: np.ndarray                      # (n, 4, 4) onboard odom->base_link
    imu_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    imu_yaw: np.ndarray = field(default_factory=lambda: np.zeros(0))   # base yaw
    left: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (t, counts)
    right: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))


def _stamp(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def read_inputs(path: str, odom: str, base: str, imu_topic: str = IMU_TOPIC,
                left_topic: str = LEFT_TOPIC, right_topic: str = RIGHT_TOPIC) -> PathInputs:
    """One pass: onboard poses, IMU orientation (as base heading), encoders."""
    from mcap.reader import make_reader

    poses, imu, static = [], [], {}
    enc = {left_topic: [], right_topic: []}
    topics = ["/tf", "/tf_static", imu_topic, left_topic, right_topic]
    with open(path, "rb") as fh:
        reader = make_reader(fh, decoder_factories=[DecoderFactory()])
        for _s, ch, _m, msg in reader.iter_decoded_messages(topics=topics):
            if ch.topic in ("/tf", "/tf_static"):
                for t in msg.transforms:
                    parent = t.header.frame_id.lstrip("/")
                    child = t.child_frame_id.lstrip("/")
                    tr, rq = t.transform.translation, t.transform.rotation
                    rot = Rotation.from_quat([rq.x, rq.y, rq.z, rq.w])
                    if ch.topic == "/tf_static":
                        static[child] = (parent, rot)
                    elif parent == odom and child == base:
                        T = np.eye(4)
                        T[:3, :3] = rot.as_matrix()
                        T[:3, 3] = [tr.x, tr.y, tr.z]
                        st = t.header.stamp
                        poses.append((st.sec * 1_000_000_000 + st.nanosec, T))
            elif ch.topic == imu_topic:
                q = msg.orientation
                imu.append((_stamp(msg), msg.header.frame_id.lstrip("/"),
                            [q.x, q.y, q.z, q.w]))
            else:
                enc[ch.topic].append((_stamp(msg), float(msg.position)))
    if not poses:
        raise SelfHitError(f"{path}: no {odom} -> {base} poses on /tf")
    poses.sort(key=lambda p: p[0])
    ns = np.array([p[0] for p in poses], dtype=np.int64)
    out = PathInputs(ns / 1e9, ns, np.stack([p[1] for p in poses]))

    if imu:
        # The IMU reports its own frame's orientation; turn it into the base's
        # by walking the static mount back up to base_link.
        frame = imu[0][1]
        mount = Rotation.identity()
        while frame != base:
            if frame not in static:
                raise SelfHitError(f"{path}: no static transform from {base} to the "
                                   f"IMU frame {imu[0][1]!r}")
            parent, rot = static[frame]
            mount = rot * mount
            frame = parent
        q = Rotation.from_quat(np.array([r[2] for r in imu]))
        ok = np.linalg.norm(np.array([r[2] for r in imu]), axis=1) > 0.5
        base_rot = q * mount.inv()
        out.imu_t = np.array([r[0] for r in imu])[ok]
        out.imu_yaw = np.unwrap(base_rot.as_euler("zyx")[:, 0])[ok]
    out.left = np.array(enc[left_topic]).reshape(-1, 2)
    out.right = np.array(enc[right_topic]).reshape(-1, 2)
    return out


def clean_counter(track: np.ndarray, max_rate: float = MAX_COUNTS_PER_S) -> np.ndarray:
    """Cumulative encoder counts with resets taken out.

    A step bigger than the tracks could move in that time is a counter reset
    (seen mid-run on three of the twelve Oct 3 runs); it is dropped as zero
    motion rather than read as a 28,000-count lurch.
    """
    if len(track) == 0:
        return track
    order = np.argsort(track[:, 0], kind="stable")
    t, pos = track[order, 0], track[order, 1]
    step = np.diff(pos, prepend=pos[0])
    dt = np.diff(t, prepend=t[0])
    step[np.abs(step) > max_rate * np.maximum(dt, 0.05)] = 0.0
    return np.c_[t, np.cumsum(step)]


# --------------------------------------------------------------------------- #
# the blend
# --------------------------------------------------------------------------- #
def blend_path(inp: PathInputs, scale_m: float = DEFAULT_SCALE_M,
               blend_s: float = DEFAULT_BLEND_S) -> np.ndarray:
    """New odom->base_link at every onboard stamp (see the module docstring)."""
    t, T = inp.tf_t, inp.tf_T
    if len(inp.left) < 2 or len(inp.right) < 2:
        raise SelfHitError("fixpath needs both track encoder topics")
    rate = 1.0 / max(float(np.median(np.diff(t))), 1e-3) if len(t) > 1 else 1.0
    sigma = max(blend_s * rate, 1e-3)

    def slow(x):
        return gaussian_filter1d(x, sigma, axis=0, mode="nearest")

    euler = Rotation.from_matrix(T[:, :3, :3]).as_euler("zyx")
    onboard_yaw = np.unwrap(euler[:, 0])
    if len(inp.imu_t) >= 2:
        fast_yaw = np.interp(t, inp.imu_t, inp.imu_yaw)
        yaw = fast_yaw + slow(onboard_yaw - fast_yaw)
    else:
        yaw = onboard_yaw           # no IMU: only the position gets the fix

    left, right = clean_counter(inp.left), clean_counter(inp.right)
    travel = (np.interp(t, left[:, 0], left[:, 1])
              + np.interp(t, right[:, 0], right[:, 1])) / 2.0
    ds = scale_m * np.diff(travel, prepend=travel[0])
    mid = np.r_[yaw[0], (yaw[1:] + yaw[:-1]) / 2.0]
    fast_xy = np.c_[np.cumsum(ds * np.cos(mid)), np.cumsum(ds * np.sin(mid))]
    xy = fast_xy + slow(T[:, :2, 3] - fast_xy)

    out = T.copy()
    euler[:, 0] = yaw
    out[:, :3, :3] = Rotation.from_euler("zyx", euler).as_matrix()
    out[:, :2, 3] = xy
    return out


def sideways_share(t: np.ndarray, T: np.ndarray, step_s: float = 1.0) -> float:
    """Share of 1 s motion that is sideways in the robot's own frame (0 for
    a perfect tracked robot; the Oct 3 onboard paths read 40-51%)."""
    if len(t) < 2:
        return 0.0
    n = max(1, int(round(step_s / max(float(np.median(np.diff(t))), 1e-3))))
    fw = sd = 0.0
    for a in range(0, len(T) - n, n):
        local = T[a, :3, :3].T @ (T[a + n, :3, 3] - T[a, :3, 3])
        fw += abs(local[0])
        sd += abs(local[1])
    return sd / max(fw + sd, 1e-9)


def _path_length(T: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(T[:, :2, 3], axis=0), axis=1)))


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_fixpath(in_path: str, out_path: str, cfg: dict,
                scale_m: float = DEFAULT_SCALE_M, blend_s: float = DEFAULT_BLEND_S,
                dry_run: bool = False) -> None:
    """Write ``out_path``: ``in_path`` with its odom->base_link path rebuilt."""
    if not dry_run and os.path.abspath(in_path) == os.path.abspath(out_path):
        raise SelfHitError("fixpath: --out must differ from the input file")
    if blend_s <= 0 or scale_m <= 0:
        raise SelfHitError("fixpath: --blend and --scale must be > 0")
    odom = cfg["topics"]["odom_frame"]
    base = cfg["topics"]["base_frame"]
    inp = read_inputs(in_path, odom, base)
    new_T = blend_path(inp, scale_m, blend_s)
    by_stamp = {int(s): T for s, T in zip(inp.tf_ns, new_T)}
    patched = [0]

    def edit(topic: str, rec: Message):
        if topic != "/tf":
            return None
        data = rec.data
        changed = False
        for entry in _parse_tf(data):
            if entry.parent == odom and entry.child == base:
                T = by_stamp.get(entry.stamp_ns)
                if T is not None:
                    data = _patch_tf(data, entry, T)
                    changed = True
                    patched[0] += 1
        return data if changed else None

    stats = rewrite_clouds(
        in_path, None if dry_run else out_path, set(), set(), lambda *_: None,
        metadata=("rocklabel_fixpath", {
            "source": os.path.basename(in_path),
            "scale_m_per_count": str(scale_m),
            "blend_s": str(blend_s),
            "imu": "yes" if len(inp.imu_t) else "no",
        }),
        desc="fixpath", edit=edit,
    )

    print(f"\n=== fixpath summary: {out_path if not dry_run else '(dry run)'} ===")
    print(f"  poses rewritten: {patched[0]:,} of {len(inp.tf_t):,}")
    print(f"  heading from:    {'IMU + onboard' if len(inp.imu_t) else 'onboard only (no IMU)'}")
    print(f"  sideways motion: {100 * sideways_share(inp.tf_t, inp.tf_T):.0f}% -> "
          f"{100 * sideways_share(inp.tf_t, new_T):.0f}%")
    print(f"  path length:     {_path_length(inp.tf_T):.1f} m -> {_path_length(new_T):.1f} m")
    print_rewrite_footer(stats, in_path, None if dry_run else out_path)
