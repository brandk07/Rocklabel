"""`rocklabel trackslam`: re-solve a robot's path, guided by its IMU and tracks.

On an open sand court the Lance robot's onboard LiDAR odometry has nothing to
hold on to. Measured on the 2026-10-03 volleyball runs it reports 45-47% of
its motion as sideways, speeds up to 1.9 m/s and turns up to 144 deg/s; on
the competition arena, with walls a few metres away, the same software reads
14%, 0.4 m/s and 36 deg/s, and its heading matches the IMU at 1.00. The court
is the problem, not the sensors: on the court the IMU heading still matches
the track encoders within ~2 deg over a whole run.

So this re-solves the path with the scan-to-map solver behind `rocklabel
slam`, but feeds it what the court cannot:

  orientation   the IMU's own (gravity-referenced) orientation per scan,
                not the robot's tf rotation, which is what made plain
                `rocklabel slam` worse on these runs
  motion        each step predicted from track travel along that heading,
                instead of "keep the last velocity"; on sand the scans
                cannot pin sliding along the ground, and the solver's
                degeneracy guard leaves those directions at the prediction

The scans then correct what they can see (height, tilt, and anything the
fence or rocks pin down). Measured on Oct 3 runs 2, 4, 9 and 12, the 90th
percentile of ground-layer thickness out to 8 m fell from 34-51 cm to
3.5-4.1 cm; run 1 tied.

Only the ``odom -> base_link`` transforms on /tf change, patched in place, so
every other byte is copied through. Run it after `selfhits` and before
`nearview`, like `fixpath`. The path is anchored to the robot's own first
pose, so labels made on the onboard path do *not* carry over.
"""

from __future__ import annotations

import os

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from scipy.spatial.transform import Rotation, Slerp

from ..live.motion import quat_to_matrix
from ..slam.config import AltSlamConfig
from ..slam.evaluate import accumulate, detilt_rotation, surface_sharpness
from ..slam.register import register
from ..slam.reprocess import load_ros2_frames
from ..slam.solver import OfflineSolver
from ..slam.voxelmap import NormalVoxelMap
from .fixpath import (
    DEFAULT_SCALE_M,
    IMU_TOPIC,
    _patch_tf,
    _parse_tf,
    _path_length,
    clean_counter,
    read_inputs,
    sideways_share,
)
from .pose import build_pose_buffer
from .selfhits import SelfHitError, print_rewrite_footer, rewrite_clouds

#: Keep every Nth scan for the solve. The robot scans at ~20 Hz; 10 Hz is
#: plenty for the solver and halves the time and memory.
DEFAULT_STRIDE = 2


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def imu_orientation(path: str, topic: str = IMU_TOPIC) -> tuple[Slerp, tuple[float, float], str]:
    """Interpolator for the IMU's orientation, its time span, and its frame."""
    stamps, quats, frame = [], [], ""
    with open(path, "rb") as fh:
        reader = make_reader(fh, decoder_factories=[DecoderFactory()])
        for _s, _ch, _m, msg in reader.iter_decoded_messages(topics=[topic]):
            q = msg.orientation
            v = [q.x, q.y, q.z, q.w]
            if np.linalg.norm(v) < 0.5:       # an all-zero quaternion is "no estimate"
                continue
            stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            quats.append(v)
            frame = frame or msg.header.frame_id.lstrip("/")
    if len(stamps) < 2:
        raise SelfHitError(f"{path}: trackslam needs IMU orientation on {topic}")
    t = np.array(stamps)
    order = np.argsort(t, kind="stable")
    t = t[order]
    keep = np.r_[True, np.diff(t) > 0]
    rots = Rotation.from_quat(np.array(quats)[order][keep])
    return Slerp(t[keep], rots), (float(t[keep][0]), float(t[keep][-1])), frame


# --------------------------------------------------------------------------- #
# the solver
# --------------------------------------------------------------------------- #
class TrackGuidedSolver(OfflineSolver):
    """`OfflineSolver` whose first pass predicts each window from the tracks.

    The solver's world is the sensor frame at startup; each window's points
    arrive already rotated by the IMU, and ``rot`` is the correction on top.
    The robot base is tracked separately because the sensor sits ahead of the
    turning centre and swings sideways when the robot turns on the spot.
    """

    def set_odometry(self, t0: float, imu: Slerp, span: tuple[float, float],
                     travel, scale_m: float, T_base_sensor: np.ndarray) -> None:
        self._t0, self._imu, self._span = t0, imu, span
        self._travel, self._scale = travel, scale_m
        self._ref_inv = imu(np.clip(t0, *span)).inv()
        R_bs = T_base_sensor[:3, :3]
        self._fwd_sensor = R_bs.T @ np.array([1.0, 0.0, 0.0])   # base +x, sensor frame
        self._lever = R_bs.T @ T_base_sensor[:3, 3]              # sensor ahead of base, sensor frame

    def _imu_rot(self, t_rel: float) -> np.ndarray:
        t = np.clip(t_rel + self._t0, *self._span)
        return (self._ref_inv * self._imu(t)).as_matrix()

    def _pass_forward(self, progress) -> None:
        cfg = self.cfg
        vmap = NormalVoxelMap(cfg.voxel_size, cfg.map_max_points,
                              cfg.min_points_normal, cfg.map_capacity)
        up = self.up / np.linalg.norm(self.up)
        prev = None
        base = None
        for k, w in enumerate(self.windows):
            if prev is None:
                base = w.pos - (w.rot @ self._imu_rot(w.t_ref)) @ self._lever
            else:
                w.rot = prev.rot.copy()
                R_now = w.rot @ self._imu_rot(w.t_ref)
                R_prev = prev.rot @ self._imu_rot(prev.t_ref)
                # Drive along the mean heading of the step, flattened onto the
                # ground: the tracks measure travel over the sand, not up it.
                fwd = 0.5 * (R_now + R_prev) @ self._fwd_sensor
                fwd -= up * (fwd @ up)
                fwd /= max(np.linalg.norm(fwd), 1e-9)
                ds = self._scale * (self._travel(w.t_ref + self._t0)
                                    - self._travel(prev.t_ref + self._t0))
                base = base + fwd * ds
                w.pos = base + R_now @ self._lever
                w.vel = (w.pos - prev.pos) / max(w.t_ref - prev.t_ref, 1e-6)
            if vmap.size == 0:
                vmap.insert(w.world_dense())
                w.ok = True
                prev = w
                continue
            res = register(w.world(), w.pos, vmap, cfg, self.up)
            if res.ok:
                w.rot = res.rotation @ w.rot
                w.pos = w.pos + res.translation
                base = w.pos - (w.rot @ self._imu_rot(w.t_ref)) @ self._lever
            w.ok, w.rmse, w.ratio, w.suppressed = res.ok, res.rmse, res.ratio, res.suppressed
            vmap.insert(w.world_dense())
            prev = w
            if progress:
                progress("pass 1", k + 1, len(self.windows))


def _progress(stage: str, done: int, total: int) -> None:
    if done == total or done % 100 == 0:
        print(f"\r  {stage}: {done}/{total}", end="\n" if done == total else "", flush=True)


def solve_path(in_path: str, cfg: dict, scale_m: float = DEFAULT_SCALE_M,
               stride: int = DEFAULT_STRIDE, solver_cfg: AltSlamConfig | None = None,
               progress=None) -> dict:
    """Re-solved ``odom -> base_link`` at every onboard /tf stamp, plus a report."""
    topics = cfg["topics"]
    odom, base_frame = topics["odom_frame"], topics["base_frame"]
    inp = read_inputs(in_path, odom, base_frame)
    if len(inp.left) < 2 or len(inp.right) < 2:
        raise SelfHitError("trackslam needs both track encoder topics")
    left, right = clean_counter(inp.left), clean_counter(inp.right)

    def travel(t):
        return (np.interp(t, left[:, 0], left[:, 1]) + np.interp(t, right[:, 0], right[:, 1])) / 2.0

    imu, span, imu_frame = imu_orientation(in_path)
    frames = load_ros2_frames(in_path, stride=stride)
    if len(frames) < 10:
        raise SelfHitError(f"{in_path}: too few scans to solve ({len(frames)})")
    sensor_frame = topics["lidar_frame"]
    pb = build_pose_buffer(in_path, topics)
    t_mid = frames[len(frames) // 2].timestamp
    T_bs = pb.lookup(base_frame, sensor_frame, t_mid)
    if imu_frame and imu_frame != sensor_frame:
        # Points and IMU must share a frame for the IMU rotation to place them.
        T_is = pb.lookup(imu_frame, sensor_frame, t_mid)
        if not np.allclose(T_is[:3, :3], np.eye(3), atol=1e-6):
            raise SelfHitError(f"IMU frame {imu_frame!r} is rotated from the "
                               f"cloud frame {sensor_frame!r}; not supported")

    onboard_before = surface_sharpness(
        accumulate(frames, stride=max(1, len(frames) // 4000)), np.array([0.0, 0.0, 1.0]))
    for fr in frames:
        # The solver takes (w, x, y, z); scipy gives (x, y, z, w).
        fr.orientation = np.roll(imu(np.clip(fr.timestamp, *span)).as_quat(), 1)

    solver = TrackGuidedSolver(solver_cfg or AltSlamConfig())
    solver.build_windows(frames)
    solver.set_odometry(frames[0].timestamp, imu, span, travel, scale_m, T_bs)
    stats = solver.solve(progress=progress)
    P, Q = solver.batch_poses(frames)
    after = surface_sharpness(
        accumulate(frames, P, Q, stride=max(1, len(frames) // 4000)), solver.up)

    # Solver world (sensor at startup) -> z-up, then sensor pose -> base pose.
    D = detilt_rotation(solver.up)
    T_sb = np.linalg.inv(T_bs)
    ft = np.array([fr.timestamp for fr in frames])
    base_T = np.tile(np.eye(4), (len(frames), 1, 1))
    for i in range(len(frames)):
        S = np.eye(4)
        S[:3, :3] = D @ quat_to_matrix(Q[i])
        S[:3, 3] = D @ P[i]
        base_T[i] = S @ T_sb

    # Resample at the onboard /tf stamps (held at the ends outside the scans).
    t = np.clip(inp.tf_t, ft[0], ft[-1])
    keep = np.r_[True, np.diff(ft) > 0]
    slerp = Slerp(ft[keep], Rotation.from_matrix(base_T[keep, :3, :3]))
    new = np.tile(np.eye(4), (len(t), 1, 1))
    new[:, :3, :3] = slerp(t).as_matrix()
    for a in range(3):
        new[:, a, 3] = np.interp(t, ft[keep], base_T[keep, a, 3])

    # Anchor to the robot's own first pose so the arena lands where it used to.
    yaw_on = Rotation.from_matrix(inp.tf_T[0, :3, :3]).as_euler("zyx")[0]
    yaw_new = Rotation.from_matrix(new[0, :3, :3]).as_euler("zyx")[0]
    A = np.eye(4)
    A[:3, :3] = Rotation.from_euler("z", yaw_on - yaw_new).as_matrix()
    A[:3, 3] = inp.tf_T[0, :3, 3] - A[:3, :3] @ new[0, :3, 3]
    new = A @ new

    return {
        "tf_ns": inp.tf_ns, "old": inp.tf_T, "new": new, "tf_t": inp.tf_t,
        "windows": stats.windows, "registered": stats.registered,
        "thickness_before_mm": onboard_before["median_mm"],
        "thickness_before_p90_mm": onboard_before["p90_mm"],
        "thickness_after_mm": after["median_mm"],
        "thickness_after_p90_mm": after["p90_mm"],
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_trackslam(in_path: str, out_path: str, cfg: dict,
                  scale_m: float = DEFAULT_SCALE_M, stride: int = DEFAULT_STRIDE,
                  lock_heading: bool = False, dry_run: bool = False) -> dict:
    """Write ``out_path``: ``in_path`` with its odom->base_link path re-solved."""
    if not dry_run and os.path.abspath(in_path) == os.path.abspath(out_path):
        raise SelfHitError("trackslam: --out must differ from the input file")
    if scale_m <= 0:
        raise SelfHitError("trackslam: --scale must be > 0")
    if stride < 1:
        raise SelfHitError("trackslam: --stride must be >= 1")
    odom = cfg["topics"]["odom_frame"]
    base = cfg["topics"]["base_frame"]
    res = solve_path(in_path, cfg, scale_m, stride,
                     solver_cfg=AltSlamConfig(lock_yaw=lock_heading), progress=_progress)
    by_stamp = {int(s): T for s, T in zip(res["tf_ns"], res["new"])}
    patched = [0]

    def edit(topic: str, rec):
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
        metadata=("rocklabel_trackslam", {
            "source": os.path.basename(in_path),
            "scale_m_per_count": str(scale_m),
            "stride": str(stride),
            "lock_heading": str(lock_heading),
        }),
        desc="trackslam", edit=edit,
    )

    print(f"\n=== trackslam summary: {out_path if not dry_run else '(dry run)'} ===")
    print(f"  poses rewritten: {patched[0]:,} of {len(res['tf_t']):,}")
    print(f"  scan windows:    {res['registered']:,} of {res['windows']:,} aligned")
    print(f"  ground layer:    {res['thickness_before_mm']:.0f} mm -> "
          f"{res['thickness_after_mm']:.0f} mm thick (worst 10%: "
          f"{res['thickness_before_p90_mm']:.0f} -> {res['thickness_after_p90_mm']:.0f} mm)")
    print(f"  sideways motion: {100 * sideways_share(res['tf_t'], res['old']):.0f}% -> "
          f"{100 * sideways_share(res['tf_t'], res['new']):.0f}%")
    print(f"  path length:     {_path_length(res['old']):.1f} m -> {_path_length(res['new']):.1f} m")
    print_rewrite_footer(stats, in_path, None if dry_run else out_path)
    return res
