"""`rocklabel nearview`: keep each patch of ground's closest views only.

A LiDAR return gets less trustworthy the further it travels. Up close the beam
hits the ground steeply and the point lands where the ground is; far out it
grazes the surface at a shallow angle, and any small error - a degree of pose
tilt as the robot rocks over sand, a beam clipping a ridge - lifts the point
well clear of the floor. Fused over a whole run these far returns pile up into
the long raised streaks that make an arena hard to label, while the same patch
seen up close reads flat.

Measured on the 2026-10-03 Lance volleyball runs: of returns under 2 m from the
sensor, 0.06% sit more than 15 cm above the local ground; at 3-4 m it is 1%,
at 6-8 m 17%. The same 20 cm cell read more than 15 cm higher from 5-8 m than
from under 2 m 13% of the time.

The robot drives around, so almost every patch is seen up close at some point.
The rule is therefore per patch, not a flat range cut (a flat 3 m cut throws
away a third of the floor):

    keep a point if  range <= max(always_keep_m, closest_view_of_its_cell + slack_m)

Everything within ``always_keep_m`` stays. Further out, a point stays only if
its cell was never seen from much closer - the far edges the robot never drove
to keep their only views. A rock seen up close keeps its close-up returns.

Two passes over the file, each computing every message's pose from that
message's own stamp, so the passes cannot drift out of step. Cells are binned
in the odom frame; the input is never modified (see
:func:`rocklabel.recording.selfhits.rewrite_clouds`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from mcap.records import Channel, Message
from mcap.stream_reader import StreamReader
from tqdm import tqdm

from .pipeline import _STAMP_SANITY_S
from .pose import PoseUnavailable, build_pose_buffer
from .selfhits import (
    SelfHitError,
    _Cdr,
    _cloud_records,
    _cloud_xyz,
    _parse_cloud,
    _pick_cloud_topics,
    print_rewrite_footer,
    rewrite_clouds,
)

DEFAULT_ALWAYS_KEEP_M = 3.0
DEFAULT_SLACK_M = 1.0
DEFAULT_CELL_M = 0.2


@dataclass
class NearViewRule:
    always_keep_m: float = DEFAULT_ALWAYS_KEEP_M
    slack_m: float = DEFAULT_SLACK_M
    cell_m: float = DEFAULT_CELL_M

    def __post_init__(self) -> None:
        if self.always_keep_m < 0 or self.slack_m < 0:
            raise SelfHitError("nearview: --always-keep and --slack must be >= 0")
        if self.cell_m <= 0:
            raise SelfHitError("nearview: --cell must be > 0")

    def describe(self) -> str:
        return (f"keep range <= max({self.always_keep_m:g} m, closest view of "
                f"its {self.cell_m:g} m cell + {self.slack_m:g} m)")


def _cells(xy: np.ndarray, cell_m: float) -> np.ndarray:
    """One int64 key per point for its ground cell (any sane arena fits)."""
    ij = np.floor(xy / cell_m).astype(np.int64) + (1 << 30)
    return (ij[:, 0] << 31) | ij[:, 1]


class _Poser:
    """Sensor pose for a cloud message, from its header stamp (as ScanStream)."""

    def __init__(self, in_path: str, cfg: dict) -> None:
        self.topics = cfg["topics"]
        self.buffer = build_pose_buffer(in_path, self.topics, check_lidar_mount=False)

    def __call__(self, rec: Message) -> np.ndarray | None:
        c = _Cdr(rec.data)
        sec = c.i32()
        nsec = c.u32()
        frame = (c.string() or self.topics["lidar_frame"]).lstrip("/")
        t = sec + nsec * 1e-9
        log_t = rec.log_time / 1e9
        if t <= 0.0 or abs(t - log_t) > _STAMP_SANITY_S:
            t = log_t
        try:
            return self.buffer.lookup(self.topics["odom_frame"], frame, t)
        except PoseUnavailable:
            return None


def _sensor_points(rec: Message) -> np.ndarray:
    lay = _parse_cloud(rec.data)
    return _cloud_xyz(_cloud_records(rec.data, lay), lay)


def _world(xyz: np.ndarray, T: np.ndarray) -> np.ndarray:
    return xyz @ T[:3, :3].T + T[:3, 3]


def closest_views(in_path: str, topic: str, poser: _Poser,
                  rule: NearViewRule) -> tuple[np.ndarray, np.ndarray]:
    """Pass one: ``(sorted cell keys, closest range each cell was seen from)``."""
    keys, ranges = [], []
    channels: dict[int, Channel] = {}
    total = os.path.getsize(in_path)
    with open(in_path, "rb") as fin:
        progress = tqdm(total=total, unit="B", unit_scale=True, desc="nearview pass 1")
        pos = 0
        for rec in StreamReader(fin, emit_chunks=False).records:
            here = fin.tell()
            if here > pos:
                progress.update(here - pos)
                pos = here
            if isinstance(rec, Channel):
                channels[rec.id] = rec
                continue
            if not isinstance(rec, Message):
                continue
            ch = channels.get(rec.channel_id)
            if ch is None or ch.topic != topic:
                continue
            T = poser(rec)
            if T is None:
                continue
            xyz = _sensor_points(rec)
            ok = np.isfinite(xyz).all(axis=1)
            xyz = xyz[ok]
            if not len(xyz):
                continue
            keys.append(_cells(_world(xyz, T)[:, :2], rule.cell_m))
            ranges.append(np.linalg.norm(xyz, axis=1).astype(np.float32))
        progress.close()
    if not keys:
        raise SelfHitError(f"{in_path}: no cloud on {topic!r} had a pose - nothing to judge")
    k = np.concatenate(keys)
    r = np.concatenate(ranges)
    uniq, inv = np.unique(k, return_inverse=True)
    best = np.full(len(uniq), np.inf, dtype=np.float32)
    np.minimum.at(best, inv, r)
    return uniq, best


class _FarMask:
    """``hits()`` for one message: True where a return is a needlessly far view."""

    def __init__(self, T: np.ndarray, uniq: np.ndarray, best: np.ndarray,
                 rule: NearViewRule) -> None:
        self.T, self.uniq, self.best, self.rule = T, uniq, best, rule

    def hits(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        out = np.zeros(len(pts), dtype=bool)
        ok = np.isfinite(pts).all(axis=1)
        if not ok.any():
            return out
        p = pts[ok]
        rng = np.linalg.norm(p, axis=1)
        k = _cells(_world(p, self.T)[:, :2], self.rule.cell_m)
        idx = np.clip(np.searchsorted(self.uniq, k), 0, len(self.uniq) - 1)
        known = self.uniq[idx] == k
        closest = np.where(known, self.best[idx], np.inf)
        limit = np.maximum(self.rule.always_keep_m, closest + self.rule.slack_m)
        out[ok] = rng > limit
        return out


def run_nearview(in_path: str, out_path: str, cfg: dict,
                 always_keep_m: float = DEFAULT_ALWAYS_KEEP_M,
                 slack_m: float = DEFAULT_SLACK_M,
                 cell_m: float = DEFAULT_CELL_M,
                 dry_run: bool = False) -> None:
    """Write ``out_path``: ``in_path`` with needlessly far returns dropped."""
    if not dry_run and os.path.abspath(in_path) == os.path.abspath(out_path):
        raise SelfHitError("nearview: --out must differ from the input file")
    rule = NearViewRule(always_keep_m, slack_m, cell_m)
    cloud_topics, native_topics = _pick_cloud_topics(
        in_path, cfg["topics"]["pointcloud_topic"]
    )
    if not cloud_topics:
        raise SelfHitError(
            f"{in_path}: no PointCloud2 topic - nearview handles ROS 2 bags only"
        )
    (topic,) = cloud_topics
    poser = _Poser(in_path, cfg)
    uniq, best = closest_views(in_path, topic, poser, rule)

    def mask_for(_topic: str, rec: Message):
        T = poser(rec)
        return None if T is None else _FarMask(T, uniq, best, rule)

    stats = rewrite_clouds(
        in_path, None if dry_run else out_path, cloud_topics, set(), mask_for,
        metadata=("rocklabel_nearview", {
            "source": os.path.basename(in_path),
            "rule": rule.describe(),
            "always_keep_m": str(rule.always_keep_m),
            "slack_m": str(rule.slack_m),
            "cell_m": str(rule.cell_m),
        }),
        desc="nearview pass 2",
    )

    label = "would remove" if dry_run else "removed"
    print(f"\n=== nearview summary: {out_path if not dry_run else '(dry run)'} ===")
    print(f"  rule:            {rule.describe()}")
    print(f"  ground cells:    {len(uniq):,}")
    print(f"  scans filtered:  {stats.frames}")
    seen = stats.kept + stats.removed
    if seen:
        print(f"  points {label}:  {stats.removed:,} of {seen:,} "
              f"({100.0 * stats.removed / seen:.2f}%)")
        print(f"  points kept:     {stats.kept:,}")
    print_rewrite_footer(stats, in_path, None if dry_run else out_path)
