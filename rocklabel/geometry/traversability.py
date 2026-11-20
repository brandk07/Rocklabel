"""The robot's geometric traversability, ported, plus an optional memory.

The robot (cardinal-perception's ``TraversibilityGenerator``, run at KSC 2026
with the settings it printed at start-up and saved in the bag's /rosout) turns
the map around it into one cost per 10 cm voxel:

* **obstacle** where, within 30 cm, the ground rises at least 15 cm and does so
  steeply (more than about 17 degrees - the robot's "45 degree" setting is
  applied as ``1 - cos(45)``);
* **buffer** (weight 1-10) on drivable voxels within 35 cm of an obstacle,
  highest next to it;
* **drivable** (weight 0-1) everywhere else: 5 x the curvature of the ground
  within 20 cm plus 1 - cos(its tilt), capped at 1.

Every update is rebuilt from the map as it stands; nothing is remembered.

The planner reads that weight, so this module outputs it too, squeezed into
0..1 so it sits on the same slider as a network's confidence
(:func:`robot_score`): drivable 0-0.5, buffer 0.5-0.85, obstacle 1. Any
threshold above 0.85 is the robot's own obstacle line.

On top of that it adds the one thing the robot lacks: a per-cell memory that
averages the scores of a cell's recent looks, forgetting with a half-life.
With the half-life at 0 each cell is just its newest look - the robot as it
runs today.

The map the test reads is the robot's too: one point per 2 cm voxel, added
only within 2.5 m of the sensor, and deleted when a later beam passes through
it, by the robot's own rule (:class:`RobotMap`).

Differences from the robot, all deliberate:

* The 10 cm grid is aligned to the world, not to the corner of the chunk
  around the robot, so a cell does not change identity as the robot moves.
* A 2D cell's value is the highest of the voxels in its column (the robot
  publishes the voxels; the planner merges them).
* Ground normals are taken pointing up. The robot's never come out pointing
  down in its recorded output, so this changes nothing measurable.

Torch-free and window-free: the live scorer (rocklabel/live/geometric.py) and
the offline grader (rocklabel/train/map_eval.py) both drive the same
:class:`GeometricModel`.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, fields

import numpy as np

#: What a geometric "checkpoint" file says it is. A model file is a dict saved
#: with torch.save like any checkpoint, so every picker that lists best.pt
#: offers it; this key is how loaders tell it from a network.
KIND = "geometric"


@dataclass
class GeometricSettings:
    """Everything that defines one geometric model. Saved inside its file."""

    # -- the robot's test (lance-ws cardinal-perception/config/perception.json)
    #: Output resolution: the 10 cm cells the planner sees.
    cell_m: float = 0.10
    #: Neighbourhood the height difference is measured over (3D radius).
    grad_search_radius_m: float = 0.30
    #: Rise within that radius that makes an obstacle.
    min_grad_diff_m: float = 0.15
    #: The robot's angle setting; applied as 1 - cos(angle), as the robot does.
    non_trav_grad_angle_deg: float = 45.0
    #: Map points a 10 cm voxel needs before it counts as seen.
    min_cell_points: int = 3
    #: Neighbours averaged to fill an unseen cell as drivable (robot only;
    #: filled cells are not looks for the memory).
    interp_samples: int = 7
    #: Drivable voxels this close to an obstacle get the buffer weight.
    avoid_radius_m: float = 0.35
    #: Neighbourhood the ground's tilt and curvature are measured over.
    normal_radius_m: float = 0.20
    #: Drivable cost = curvature x this + (1 - cos tilt) x ``slope_weight``.
    curvature_weight: float = 5.0
    slope_weight: float = 1.0
    #: Half-width of the square chunk around the robot that each update covers.
    #: The robot ran 4 m at KSC 2026 (its recorded output spans +-3.95 m).
    chunk_range_m: float = 4.0
    #: Half-height of that chunk around the robot.
    chunk_vertical_m: float = 1.0

    # -- the map the test reads (the robot's KFC map, KSC 2026 settings)
    #: Returns further than this from the sensor are not added, and beams
    #: delete map points only out to this range.
    map_range_m: float = 2.5
    #: The map holds one point per voxel of this size.
    map_voxel_m: float = 0.02
    #: A beam deletes map points within this angle of it (radians)...
    map_frustum_rad: float = 0.015
    #: ...and within this distance of its line...
    map_radial_m: float = 0.008
    #: ...unless the point lies within this depth of the surface the beam hit.
    map_surface_width_m: float = 0.02
    #: The map is cropped to a box this far either side of the robot...
    map_crop_m: float = 9.0
    #: ...and this far above and below it.
    map_crop_vertical_m: float = 1.0

    # -- memory (not on the robot)
    #: How fast a cell forgets: a look this many seconds old counts half as
    #: much as a new one. 0 = no memory, the robot as it runs today.
    memory_half_life_s: float = 60.0
    #: Imaginary fully clear looks every cell starts with, so one stray look at
    #: a cell never makes it certain. Ignored without memory.
    prior_clear_looks: float = 1.0
    #: Default decision threshold on the output (0..1). Above 0.85 only
    #: obstacles pass, as on the robot (see :func:`robot_score`).
    threshold: float = 0.9

    # -- where the looks come from
    #: "computed": run the ported test on the replayed scans. "recorded": use
    #: what the robot itself published while the recording was made (needs
    #: the original bag; see :func:`find_recorded_bag`).
    source: str = "computed"
    #: The robot's traversability topic, read when ``source`` is "recorded".
    recorded_topic: str = "/cardinal_perception/traversibility_points"

    @property
    def has_memory(self) -> bool:
        return self.memory_half_life_s > 0.0

    @classmethod
    def from_dict(cls, d: dict) -> "GeometricSettings":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known})


SOURCES = ("computed", "recorded")

#: The robot's weight bands (cardinal-perception traversibility_def.hpp):
#: 0-1 drivable, above 1 up to 10 the buffer, above 10 (infinity) obstacle.
NOMINAL_MAX_WEIGHT = 1.0
EXTENDED_MAX_WEIGHT = 10.0
#: Where those bands land on the 0..1 output.
NOMINAL_TOP = 0.5
BUFFER_TOP = 0.85


def robot_score(weight: np.ndarray) -> np.ndarray:
    """The robot's traversability weight squeezed into 0..1, order kept.

    Drivable cost 0-1 -> 0-0.5, buffer 1-10 -> 0.5-0.85, obstacle -> 1.
    Unknown (NaN) and frontier (negative) markers read as 0.
    """
    w = np.nan_to_num(np.asarray(weight, np.float64), nan=0.0, posinf=np.inf)
    nominal = NOMINAL_TOP * np.clip(w, 0.0, NOMINAL_MAX_WEIGHT)
    buffer = NOMINAL_TOP + (BUFFER_TOP - NOMINAL_TOP) * (
        (np.clip(w, NOMINAL_MAX_WEIGHT, EXTENDED_MAX_WEIGHT) - NOMINAL_MAX_WEIGHT)
        / (EXTENDED_MAX_WEIGHT - NOMINAL_MAX_WEIGHT))
    out = np.where(w <= NOMINAL_MAX_WEIGHT, nominal, buffer)
    return np.where(w > EXTENDED_MAX_WEIGHT, 1.0, out)


def model_name(s: GeometricSettings) -> str:
    base = "robot-recorded" if s.source == "recorded" else "geometric"
    return base + "+memory" if s.has_memory else base


# --------------------------------------------------------------------------- #
# Model files
# --------------------------------------------------------------------------- #
def checkpoint_dict(s: GeometricSettings) -> dict:
    """What a geometric model file holds.

    Shaped like a training checkpoint (``config``, ``generator``,
    ``threshold``) so the code that lists, labels and caches checkpoints needs
    nothing new; ``kind`` is what the loaders branch on.
    """
    return {
        "kind": KIND,
        "settings": asdict(s),
        "config": {"model": model_name(s)},
        # The fields grading and the live viewer read off a generator.
        "generator": {"centers_voxel_m": float(s.cell_m), "boundary_shell_m": 0.05,
                      "frame_window_s": 0.0, "seed": 0},
        "threshold": float(s.threshold),
    }


def save_model(path: str, s: GeometricSettings) -> None:
    import torch  # model files are torch archives like every other checkpoint

    torch.save(checkpoint_dict(s), path)


def is_geometric(ck) -> bool:
    """True for a loaded checkpoint dict that is a geometric model."""
    return isinstance(ck, dict) and ck.get("kind") == KIND


def load_checkpoint_dict(path: str) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def settings_from_checkpoint(ck: dict) -> GeometricSettings:
    return GeometricSettings.from_dict(ck.get("settings", {}))


# --------------------------------------------------------------------------- #
# The test itself
# --------------------------------------------------------------------------- #
#: Packed voxel keys: 21 bits per axis, enough for +-10 km at 1 cm.
_BITS = 21
_OFF = 1 << (_BITS - 1)


def _pack(idx: np.ndarray) -> np.ndarray:
    """(N, 2|3) int64 voxel indices -> one sortable int64 each."""
    out = idx[:, 0] + _OFF
    for c in range(1, idx.shape[1]):
        out = (out << _BITS) | (idx[:, c] + _OFF)
    return out


def voxel_centroids(points: np.ndarray, voxel_m: float,
                    min_points: int = 1) -> np.ndarray:
    """Centroid of the points in each voxel holding at least ``min_points``."""
    if len(points) == 0:
        return np.zeros((0, 3))
    keys = _pack(np.floor(points / voxel_m).astype(np.int64))
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    keep = counts >= int(min_points)
    sums = np.stack([np.bincount(inv, weights=points[:, c], minlength=len(counts))
                     for c in range(3)], axis=1)
    return sums[keep] / counts[keep, None]


@dataclass
class HeightTest:
    """One update's answer, per 10 cm ground cell."""

    keys: np.ndarray       # (K, 2) int64 world cell index (floor(xy / cell_m))
    obstacle: np.ndarray   # (K,) bool
    z: np.ndarray          # (K,) height of the cell's top voxel
    seen: np.ndarray       # (K,) bool: False for cells filled in as drivable
    #: (K,) the robot's weight as :func:`robot_score` - the highest in the column.
    score: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.score is None:
            self.score = self.obstacle.astype(np.float64)


def _ground_cost(pts: np.ndarray, todo: np.ndarray, s: GeometricSettings) -> np.ndarray:
    """The robot's drivable cost of ``pts[todo]``, from its neighbours in ``pts``.

    ``curvature x curvature_weight + (1 - cos tilt) x slope_weight``, capped at
    1, with the plane fitted to every point within ``normal_radius_m`` (itself
    included). Fewer than three neighbours give no plane, which the robot's
    ``min(1, NaN)`` turns into the full cost 1.
    """
    from scipy.spatial import cKDTree

    n = len(pts)
    out = np.ones(int(todo.sum()))
    if n < 3 or not todo.any():
        return out
    pairs = cKDTree(pts).query_pairs(s.normal_radius_m, output_type="ndarray")
    own = np.arange(n)
    i = np.concatenate([pairs[:, 0], pairs[:, 1], own])
    j = np.concatenate([pairs[:, 1], pairs[:, 0], own])
    count = np.bincount(i, minlength=n).astype(np.float64)
    # Mean and covariance per point from sums over its neighbours.
    q = pts[j] - pts[i]          # centred on the point itself for precision
    mean = np.stack([np.bincount(i, q[:, c], n) for c in range(3)], 1) / count[:, None]
    second = np.empty((n, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            second[:, a, b] = second[:, b, a] = np.bincount(i, q[:, a] * q[:, b], n) / count
    cov = second - mean[:, :, None] * mean[:, None, :]
    idx = np.flatnonzero(todo)
    lam, vec = np.linalg.eigh(cov[idx])
    lam = np.maximum(lam, 0.0)
    curvature = lam[:, 0] / np.maximum(lam.sum(axis=1), 1e-12)
    up = np.abs(vec[:, 2, 0])    # z of the smallest-eigenvalue direction
    cost = curvature * s.curvature_weight + (1.0 - up) * s.slope_weight
    ok = count[idx] >= 3
    out[ok] = np.minimum(1.0, cost[ok])
    return out


def height_test(points: np.ndarray, base: np.ndarray, s: GeometricSettings,
                fill_unseen: bool = True, reduce: bool = True) -> HeightTest:
    """The robot's traversability generator on the map points of one chunk.

    ``points`` should already be cropped to the chunk; ``base`` is the robot
    position, used (as on the robot) as the height unseen cells are filled from.
    ``reduce=False`` when the points already come one per map voxel. Steps
    follow ``TraversibilityGenerator::process`` in order.
    """
    from scipy.spatial import cKDTree

    empty = HeightTest(np.zeros((0, 2), np.int64), np.zeros(0, bool),
                       np.zeros(0), np.zeros(0, bool))
    pts = np.asarray(points, np.float64)
    if reduce and len(pts):
        # One point per small voxel, as the robot's map holds them, so a dense
        # patch of returns counts once rather than hundreds of times.
        pts = voxel_centroids(pts, s.map_voxel_m)
    # 1-3. Centroid of each 10 cm voxel with enough map points.
    cent = voxel_centroids(pts, s.cell_m, s.min_cell_points)
    n = len(cent)
    if n == 0:
        return empty

    # 5. For every voxel, its lowest and highest neighbour within the radius
    # (itself included), exactly the pair the robot compares.
    tree = cKDTree(cent)
    pairs = tree.query_pairs(s.grad_search_radius_m, output_type="ndarray")
    own = np.arange(n)
    i = np.concatenate([pairs[:, 0], pairs[:, 1], own])
    j = np.concatenate([pairs[:, 1], pairs[:, 0], own])
    order = np.lexsort((cent[j, 2], i))
    i, j = i[order], j[order]
    first = np.r_[True, i[1:] != i[:-1]]
    last = np.r_[i[1:] != i[:-1], True]
    lo, hi = cent[j[first]], cent[j[last]]
    d = hi - lo
    rise = d[:, 2]
    length = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    steep = np.abs(rise) / length > 1.0 - math.cos(math.radians(s.non_trav_grad_angle_deg))
    voxel_obstacle = (rise >= s.min_grad_diff_m) & steep

    # 6-7. The robot fills every unseen cell of its chunk as drivable, at the
    # mean height of the nearest non-obstacle voxels to a point at robot
    # height. The filled points join the ground the buffer and the cost read,
    # so they are made even when the caller will not use them as looks.
    keys3 = np.floor(cent[:, :2] / s.cell_m).astype(np.int64)
    filled = np.zeros((0, 3))
    if fill_unseen and (~voxel_obstacle).any():
        r = float(s.chunk_range_m)
        lo_k = np.floor((base[:2] - r) / s.cell_m).astype(np.int64)
        hi_k = np.floor((base[:2] + r) / s.cell_m).astype(np.int64)
        gx, gy = np.meshgrid(np.arange(lo_k[0], hi_k[0] + 1), np.arange(lo_k[1], hi_k[1] + 1))
        grid = np.c_[gx.ravel(), gy.ravel()]
        missing = grid[~np.isin(_pack(grid), _pack(keys3))]
        if len(missing):
            q = np.c_[(missing + 0.5) * s.cell_m, np.full(len(missing), base[2])]
            k = min(int(s.interp_samples), n)
            _, nn = tree.query(q, k=k)
            nn = nn.reshape(len(q), k)
            ok = ~voxel_obstacle[nn]
            fz = (cent[nn, 2] * ok).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
            keep = ok.any(axis=1)
            filled = np.c_[q[keep, :2], fz[keep]]

    # 9. Buffer: drivable points within the avoidance radius of an obstacle
    # take 1 + 9 (1 - d^2 / r^2) from the nearest one.
    allp = np.vstack([cent, filled])
    weight = np.zeros(len(allp))
    weight[:n][voxel_obstacle] = np.inf
    trav = np.flatnonzero(~np.isinf(weight))
    if voxel_obstacle.any() and len(trav):
        dist, _ = cKDTree(cent[voxel_obstacle]).query(
            allp[trav], distance_upper_bound=s.avoid_radius_m)
        near = np.isfinite(dist)
        weight[trav[near]] = NOMINAL_MAX_WEIGHT + (EXTENDED_MAX_WEIGHT - NOMINAL_MAX_WEIGHT) * (
            1.0 - dist[near] ** 2 / s.avoid_radius_m ** 2)

    # 10. Everything else drivable: its ground cost, from the drivable points
    # (buffer included) around it.
    tp = allp[trav]
    todo = weight[trav] <= NOMINAL_MAX_WEIGHT
    weight[trav[todo]] = _ground_cost(tp, todo, s)

    # Down to ground cells: each takes the worst voxel in its column.
    keys_all = np.vstack([keys3, np.floor(filled[:, :2] / s.cell_m).astype(np.int64)])
    _, first_of, inv = np.unique(_pack(keys_all), return_index=True, return_inverse=True)
    inv = inv.ravel()
    ukeys = keys_all[first_of]
    score = np.zeros(len(ukeys))
    np.maximum.at(score, inv, robot_score(weight))
    z = np.full(len(ukeys), -np.inf)
    np.maximum.at(z, inv, allp[:, 2])
    seen = np.zeros(len(ukeys), bool)
    seen[inv[:n]] = True
    return HeightTest(ukeys, score >= 1.0, z, seen, score)


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #
class ObstacleMemory:
    """Per ground cell: the average score of its recent looks.

    Each look is weighted by ``0.5 ** (age / half_life)``, and a cell starts
    with ``prior_clear_looks`` imaginary looks scoring 0. A cell called an
    obstacle (1) in every look tends to 1; one the buffer always covers stays
    below 0.85, so the default threshold of 0.9 still asks for obstacle looks
    to dominate. A cell is only aged when
    it is looked at again, so ground the robot has driven away from keeps its
    last answer instead of fading - rocks do not move when unwatched.

    Without memory (half-life 0) a cell's value is simply its newest look.

    A cell's x, y is its centre. Its height is that of its newest look that
    called it an obstacle - the top of whatever is in the way - or, for a
    cell never called one, its newest real look. Taking the newest rather
    than the first matters on the KSC recording: for its first 158 s the
    robot's own output sat about 20 cm low, then jumped. Anything keyed on
    cells must key on x, y alone (see ``cells_2d`` in map_eval).
    """

    def __init__(self, s: GeometricSettings) -> None:
        self.s = s
        self.clear()

    def clear(self) -> None:
        self._n = 0
        #: Packed cell keys, sorted, and the row each one lives in: a lookup
        #: is one searchsorted, which matters at the robot's 18 looks a second.
        self._sorted_keys = np.zeros(0, np.int64)
        self._sorted_rows = np.zeros(0, np.int64)
        cap = 4096
        self.pos = np.zeros((cap, 3))
        self.w_score = np.zeros(cap)
        self.w_seen = np.zeros(cap)
        self.t_last = np.full(cap, -np.inf)
        #: Whether the cell has ever been called an obstacle; see :meth:`update`.
        self.z_obst = np.zeros(cap, bool)

    def _grow(self, need: int) -> None:
        cap = len(self.w_score)
        if need <= cap:
            return
        cap = max(need, 2 * cap)

        def grown(a, fill):
            out = np.full((cap,) + a.shape[1:], fill, a.dtype)
            out[:len(a)] = a
            return out
        self.pos = grown(self.pos, 0.0)
        self.w_score = grown(self.w_score, 0.0)
        self.w_seen = grown(self.w_seen, 0.0)
        self.t_last = grown(self.t_last, -np.inf)
        self.z_obst = grown(self.z_obst, False)

    def __len__(self) -> int:
        return self._n

    def _rows(self, keys: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Memory row of each cell, adding the ones never seen before."""
        packed = _pack(keys)
        rows = np.full(len(packed), -1, np.int64)
        if len(self._sorted_keys):
            at = np.minimum(np.searchsorted(self._sorted_keys, packed),
                            len(self._sorted_keys) - 1)
            hit = self._sorted_keys[at] == packed
            rows[hit] = self._sorted_rows[at[hit]]
        new = rows < 0
        if new.any():
            fresh, first, inv = np.unique(packed[new], return_index=True,
                                          return_inverse=True)
            n0 = self._n
            self._grow(n0 + len(fresh))
            k = keys[new][first]
            self.pos[n0:n0 + len(fresh)] = np.c_[(k + 0.5) * self.s.cell_m, z[new][first]]
            rows[new] = n0 + inv.ravel()
            self._n += len(fresh)
            allk = np.concatenate([self._sorted_keys, fresh])
            allr = np.concatenate([self._sorted_rows, np.arange(n0, self._n)])
            order = np.argsort(allk, kind="stable")
            self._sorted_keys, self._sorted_rows = allk[order], allr[order]
        return rows

    def update(self, test: HeightTest, t: float) -> np.ndarray:
        """Fold one update in. Returns the memory rows it touched."""
        s = self.s
        use = test.seen if s.has_memory else np.ones(len(test.keys), bool)
        rows = self._rows(test.keys[use], test.z[use])
        seen, z, is_obst = test.seen[use], test.z[use], test.obstacle[use]
        move = (seen & ~self.z_obst[rows]) | is_obst
        self.pos[rows[move], 2] = z[move]
        self.z_obst[rows[is_obst]] = True
        score = test.score[use]
        if s.has_memory:
            age = np.maximum(t - self.t_last[rows], 0.0)
            keep = np.where(np.isfinite(age), 0.5 ** (age / s.memory_half_life_s), 0.0)
            self.w_score[rows] = self.w_score[rows] * keep + score
            self.w_seen[rows] = self.w_seen[rows] * keep + 1.0
        else:
            self.w_score[rows] = score
            self.w_seen[rows] = 1.0
        self.t_last[rows] = t
        return rows

    def probabilities(self, rows: np.ndarray | None = None) -> np.ndarray:
        rows = np.arange(self._n) if rows is None else rows
        prior = self.s.prior_clear_looks if self.s.has_memory else 0.0
        return self.w_score[rows] / np.maximum(self.w_seen[rows] + prior, 1e-9)

    def positions(self, rows: np.ndarray | None = None) -> np.ndarray:
        return self.pos[:self._n] if rows is None else self.pos[rows]


# --------------------------------------------------------------------------- #
# The robot's own recorded output
# --------------------------------------------------------------------------- #
def _has_topic(path: str, topic: str) -> bool:
    from mcap.reader import make_reader

    try:
        with open(path, "rb") as f:
            summary = make_reader(f).get_summary()
    except Exception:
        return False
    return summary is not None and any(c.topic == topic for c in summary.channels.values())


def find_recorded_bag(recording: str, topic: str) -> str | None:
    """The bag holding the robot's ``topic`` for ``recording``, or None.

    The recordings that get labelled are LiDAR-only extracts
    (``run.lidar.mcap``, ``run.lidar.noselfhits.mcap``) of the robot's full
    bag (``run.mcap``), which they leave beside it. So the recording itself is
    tried first, then the same name with each extra suffix peeled off.
    """
    if _has_topic(recording, topic):
        return recording
    folder, name = os.path.split(recording)
    stem = name[:-len(".mcap")] if name.endswith(".mcap") else name
    parts = stem.split(".")
    for n in range(len(parts) - 1, 0, -1):
        candidate = os.path.join(folder, ".".join(parts[:n]) + ".mcap")
        if os.path.exists(candidate) and _has_topic(candidate, topic):
            return candidate
    return None


def _robot_filled(points: np.ndarray, cell_m: float) -> np.ndarray:
    """Which of the robot's points are cells it filled in rather than saw.

    The robot fills an unseen cell at the exact centre of its chunk's grid,
    so those points all share one offset from a multiple of the cell size,
    while the centroids of measured voxels land anywhere. The common offset is
    found as the most crowded 1 mm bin, on x and y separately.
    """
    if len(points) < 10:
        return np.zeros(len(points), bool)
    out = np.ones(len(points), bool)
    for c in (0, 1):
        frac = np.mod(points[:, c] / cell_m, 1.0)
        bins = np.floor(frac * 1000).astype(np.int64) % 1000
        mode = (np.argmax(np.bincount(bins, minlength=1000)) + 0.5) / 1000
        d = np.abs(frac - mode)
        out &= np.minimum(d, 1.0 - d) < 2e-3
    # A real lattice holds hundreds of cells; a chance pile-up holds a handful.
    return out if out.sum() >= 50 else np.zeros(len(points), bool)


def recorded_test(points: np.ndarray, weights: np.ndarray,
                  s: GeometricSettings) -> HeightTest:
    """One robot message as per-cell looks, in the same form as the port's.

    ``points`` must already be levelled into the frame the cells are keyed in.
    ``weights`` are the robot's own (infinite = obstacle); each cell takes the
    worst in its column, as :func:`height_test` does.
    """
    pts = np.asarray(points, np.float64)
    ok = np.isfinite(pts).all(axis=1)
    pts, w = pts[ok], np.asarray(weights)[ok]
    if not len(pts):
        return HeightTest(np.zeros((0, 2), np.int64), np.zeros(0, bool),
                          np.zeros(0), np.zeros(0, bool))
    filled = _robot_filled(pts, s.cell_m)
    keys = np.floor(pts[:, :2] / s.cell_m).astype(np.int64)
    _, first_of, inv = np.unique(_pack(keys), return_index=True, return_inverse=True)
    inv = inv.ravel()
    n = len(first_of)
    score = np.zeros(n)
    np.maximum.at(score, inv, robot_score(w))
    z = np.full(n, -np.inf)
    np.maximum.at(z, inv, pts[:, 2])
    seen = np.zeros(n, bool)
    np.logical_or.at(seen, inv, ~filled)
    return HeightTest(keys[first_of], score >= 1.0, z, seen, score)


class RecordedOutput:
    """Reads the robot's traversability messages in step with a replay.

    :meth:`until` returns every message stamped up to a time, in order, each
    exactly once. The replay can be paused, sought backwards or skipped ahead;
    a jump simply restarts reading near the new time.
    """

    def __init__(self, bag: str, topic: str, rotation: np.ndarray | None = None) -> None:
        self.bag = bag
        self.topic = topic
        self.rotation = np.eye(3) if rotation is None else np.asarray(rotation, np.float64)
        self._fh = None
        self._it = None
        self._next = None
        self._t = None
        self.messages = 0

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
        self._fh = self._it = self._next = None

    def _seek(self, t: float) -> None:
        from mcap.reader import make_reader

        self.close()
        self._fh = open(self.bag, "rb")
        # Log time runs a little behind the header stamp, so start early and
        # let the stamp check below drop what is already past.
        start = max(int((t - 2.0) * 1e9), 0)
        self._it = make_reader(self._fh).iter_messages(
            topics=[self.topic], start_time=start, log_time_order=True)
        self._next = None

    def _peek(self):
        from ..live.ros2bag import decode_pointcloud2

        if self._next is None and self._it is not None:
            for _, _, msg in self._it:
                frame = decode_pointcloud2(msg.data)
                self._next = (frame.stamp, frame.points, frame.intensity)
                break
        return self._next

    def until(self, t: float) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """``(stamp, levelled points, weights)`` of each message up to ``t``."""
        jumped_back = self._t is not None and t < self._t - 1.0
        jumped_ahead = self._t is not None and t > self._t + 30.0
        if self._it is None or jumped_back or jumped_ahead:
            # On a jump, start just before the new moment rather than replaying
            # half an hour of messages to get there.
            self._seek(t if self._t is None or jumped_back or jumped_ahead else self._t)
            floor = t - 1.0
        else:
            floor = self._t
        out = []
        while True:
            nxt = self._peek()
            if nxt is None or nxt[0] > t:
                break
            self._next = None
            if nxt[0] > floor:
                pts = nxt[1].astype(np.float64) @ self.rotation.T
                out.append((nxt[0], pts, nxt[2]))
        self._t = t
        self.messages += len(out)
        return out


class RecordedModel:
    """The robot's recorded output, through the same memory as the port.

    Same interface as :class:`GeometricModel`: :meth:`score` folds in every
    robot message up to ``t`` (one look each, at the robot's own ~18 a
    second) and returns the memory rows they touched.
    """

    def __init__(self, s: GeometricSettings, source: RecordedOutput) -> None:
        self.s = s
        self.source = source
        self.memory = ObstacleMemory(s)
        self.last = PassStats()

    def clear(self) -> None:
        self.memory.clear()

    def add(self, points: np.ndarray, origin: np.ndarray,
            base: np.ndarray | None = None) -> None:
        """Scans are not needed: the robot already turned them into cells."""

    def score(self, base: np.ndarray, t: float):
        import time
        t0 = time.perf_counter()
        touched, last = [], None
        for stamp, pts, w in self.source.until(t):
            last = recorded_test(pts, w, self.s)
            touched.append(self.memory.update(last, stamp))
        rows = np.unique(np.concatenate(touched)) if touched else np.zeros(0, np.int64)
        if last is not None:
            self.last = PassStats(0, int(len(last.keys)), int(last.obstacle.sum()),
                                  int((~last.seen).sum()), (time.perf_counter() - t0) * 1e3)
        return rows, last


# --------------------------------------------------------------------------- #
# Map + test + memory
# --------------------------------------------------------------------------- #
@dataclass
class PassStats:
    map_points: int = 0
    cells: int = 0
    obstacles: int = 0
    filled: int = 0
    ms: float = 0.0


def _tree(points: np.ndarray):
    """A search tree built for one query and thrown away: skipping the
    balancing halves the build, which is most of the map's time per scan."""
    from scipy.spatial import cKDTree

    return cKDTree(points, balanced_tree=False, compact_nodes=False)


class RobotMap:
    """The robot's KFC map (cardinal-perception ``KFCMap::updateMap``), ported.

    One point per 2 cm voxel, in odom. Per scan, in the robot's order:

    1. Crop the map to a box round the robot (9 m across, 1 m up and down).
    2. Every map point within ``map_range_m`` of the sensor that lies within
       ``map_frustum_rad`` of one of the scan's beams is deleted - unless it
       has a surface direction (normal) and is either more than
       ``map_radial_m`` off the beam, or on a plane that the beam crosses
       within half of ``map_surface_width_m`` of where it landed. There is no
       test that the point is in front of the return: a point hidden behind
       what the beam hit goes too, unless it is on the same surface. A point
       without a normal goes on any beam near it.
    3. Returns within ``map_range_m`` of the sensor (and inside the box) are
       added. A return landing in an occupied voxel moves its point 5% toward
       it; a new voxel takes the return as is.
    4. The normal of every new voxel is fitted from the map points within
       5 cm (fewer than three, counting itself twice as the robot does, leaves
       it without one).

    The very first scan is added whole, with no range or box test, as on the
    robot.

    One shortcut, for speed: the robot also refits the normal of a voxel a
    return merges into. A merge moves the point 5% of the way within a 2 cm
    voxel, under 1 mm, so here only voxels still without a normal are refitted
    on a merge. That keeps live replay at the scan rate.
    """

    #: The robot's POINT_MERGE_LPF_FACTOR.
    MERGE = 0.95

    def __init__(self, s: GeometricSettings) -> None:
        if s.map_voxel_m <= 0 or s.map_range_m <= 0:
            raise ValueError("the map voxel and range must be positive")
        self.s = s
        self.clear()

    def clear(self) -> None:
        self.pts = np.zeros((0, 3))
        #: Reflectivity per point, merged like the position (the robot's map
        #: does the same); NaN where the source gave none.
        self.inten = np.zeros(0)
        self.nrm = np.zeros((0, 3))
        self.has_normal = np.zeros(0, bool)
        #: Packed voxel key per point. Every array is kept sorted by it, so a
        #: lookup is one searchsorted and nothing ever needs re-sorting.
        self.keys = np.zeros(0, np.int64)
        #: Points deleted by beams in the last :meth:`add`.
        self.deleted = 0

    def __len__(self) -> int:
        return len(self.pts)

    def _keep(self, keep: np.ndarray) -> None:
        self.pts, self.nrm = self.pts[keep], self.nrm[keep]
        self.has_normal, self.keys = self.has_normal[keep], self.keys[keep]
        self.inten = self.inten[keep]

    def evict_farthest(self, max_points: int, origin: np.ndarray) -> None:
        """Keep at most ``max_points``, dropping the furthest from ``origin``
        first: a ceiling on memory and drawing cost, not part of the robot."""
        if len(self.pts) > max_points:
            d = np.linalg.norm(self.pts - np.asarray(origin, np.float64), axis=1)
            keep = np.zeros(len(self.pts), bool)
            keep[np.argpartition(d, max_points - 1)[:max_points]] = True
            self._keep(keep)

    def add(self, points: np.ndarray, origin: np.ndarray,
            base: np.ndarray | None = None,
            intensity: np.ndarray | None = None) -> None:
        """One scan, measured from the sensor at ``origin``; ``base`` is the
        robot position the crop box is centred on (default: the sensor)."""
        s = self.s
        pts = np.asarray(points, np.float64)
        inten = (np.full(len(pts), np.nan) if intensity is None
                 else np.asarray(intensity, np.float64))
        ok = np.isfinite(pts).all(axis=1)
        pts, inten = pts[ok], inten[ok]
        o = np.asarray(origin, np.float64).reshape(3)
        centre = o if base is None else np.asarray(base, np.float64).reshape(3)
        half = np.array([s.map_crop_m, s.map_crop_m, s.map_crop_vertical_m])
        lo, hi = centre - half, centre + half
        self.deleted = 0
        if not len(self.pts):
            if len(pts):
                self._insert(pts, inten)
            return
        inside = ((self.pts >= lo) & (self.pts <= hi)).all(axis=1)
        if not inside.all():
            self._keep(inside)
        if not len(pts):
            return

        v = pts - o
        rp = np.linalg.norm(v, axis=1)
        d = self.pts - o
        rm = np.linalg.norm(d, axis=1)
        sub = np.flatnonzero((rm <= s.map_range_m) & (rm > 0))
        aim = rp > 0
        if len(sub) and aim.any():
            beams = np.flatnonzero(aim)
            dirs = v[beams] / rp[beams, None]
            pair = _tree(dirs).sparse_distance_matrix(
                _tree(d[sub] / rm[sub, None]), s.map_frustum_rad, output_type="ndarray")
            i, k, ang = beams[pair["i"]], sub[pair["j"]], pair["v"]
            n = self.nrm[k]
            a = (v[i] / rp[i, None] * n).sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                cross = (d[k] * n).sum(axis=1) / a
            off_beam = rm[k] * ang > s.map_radial_m
            on_surface = (a == 0) | (np.abs(rp[i] - cross) <= 0.5 * s.map_surface_width_m)
            spared = self.has_normal[k] & (off_beam | on_surface)
            gone = np.unique(k[~spared])
            if len(gone):
                keep = np.ones(len(self.pts), bool)
                keep[gone] = False
                self._keep(keep)
                self.deleted = len(gone)
        new = (rp <= s.map_range_m) & ((pts > lo) & (pts < hi)).all(axis=1)
        if new.any():
            self._insert(pts[new], inten[new])

    def _insert(self, p: np.ndarray, inten: np.ndarray) -> None:
        """Add returns in order, merging those that share a voxel."""
        vk = _pack(np.floor(p / self.s.map_voxel_m).astype(np.int64))
        order = np.argsort(vk, kind="stable")
        vk, p, inten = vk[order], p[order], inten[order]
        start = np.r_[True, vk[1:] != vk[:-1]]
        gid = np.cumsum(start) - 1
        first = np.flatnonzero(start)
        groups = vk[start]
        m = np.bincount(gid)
        rank = np.arange(len(vk)) - first[gid]
        rows = np.full(len(groups), -1, np.int64)
        if len(self.keys):
            at = np.minimum(np.searchsorted(self.keys, groups), len(self.keys) - 1)
            hit = self.keys[at] == groups
            rows[hit] = at[hit]
        exists = rows >= 0
        # Merging m returns one after another: each takes 5% of the next, so
        # return j ends up weighted 0.05 * 0.95^(m-1-j); a new voxel's first
        # return is its starting point and keeps 0.95^(m-1).
        w = (1.0 - self.MERGE) * self.MERGE ** (m[gid] - 1 - rank)
        seed = (rank == 0) & ~exists[gid]
        w[seed] = self.MERGE ** (m[gid][seed] - 1)
        pos = np.stack([np.bincount(gid, w * p[:, c], len(groups)) for c in range(3)], 1)
        pos[exists] += (self.MERGE ** m[exists])[:, None] * self.pts[rows[exists]]
        self.pts[rows[exists]] = pos[exists]
        val = np.bincount(gid, w * inten, len(groups))
        val[exists] += self.MERGE ** m[exists] * self.inten[rows[exists]]
        self.inten[rows[exists]] = val[exists]
        lacking = rows[exists][~self.has_normal[rows[exists]]]
        # New voxels slot in at their sorted place.
        new_keys = groups[~exists]
        at = np.searchsorted(self.keys, new_keys)
        lacking += np.searchsorted(at, lacking, side="right")
        self.pts = np.insert(self.pts, at, pos[~exists], axis=0)
        self.inten = np.insert(self.inten, at, val[~exists])
        self.nrm = np.insert(self.nrm, at, 0.0, axis=0)
        self.has_normal = np.insert(self.has_normal, at, False)
        self.keys = np.insert(self.keys, at, new_keys)
        fresh_rows = at + np.arange(len(at))

        # Normals of the new voxels (and of any merged into that still had
        # none), from the map points within 5 cm.
        touched = np.r_[fresh_rows, lacking]
        if not len(touched):
            return
        radius = 2.5 * self.s.map_voxel_m
        tp = self.pts[touched]
        box_lo, box_hi = tp.min(axis=0) - radius, tp.max(axis=0) + radius
        near = np.flatnonzero(((self.pts >= box_lo) & (self.pts <= box_hi)).all(axis=1))
        pair = _tree(tp).sparse_distance_matrix(_tree(self.pts[near]), radius,
                                                output_type="ndarray")
        i, q = pair["i"], self.pts[near[pair["j"]]] - tp[pair["i"]]
        nt = len(touched)
        # The robot's search finds the point itself and then appends it again.
        count = np.bincount(i, minlength=nt) + 1.0
        mean = np.stack([np.bincount(i, q[:, c], nt) for c in range(3)], 1) / count[:, None]
        cov = np.empty((nt, 3, 3))
        for a in range(3):
            for b in range(a, 3):
                cov[:, a, b] = cov[:, b, a] = np.bincount(i, q[:, a] * q[:, b], nt) / count
        cov -= mean[:, :, None] * mean[:, None, :]
        _, vec = np.linalg.eigh(cov)
        self.nrm[touched] = vec[:, :, 0]
        self.has_normal[touched] = count >= 3

    def chunk(self, base: np.ndarray, range_m: float, vertical_m: float) -> np.ndarray:
        p = self.pts
        keep = ((np.abs(p[:, 0] - base[0]) <= range_m) & (np.abs(p[:, 1] - base[1]) <= range_m)
                & (np.abs(p[:, 2] - base[2]) <= vertical_m))
        return p[keep]


class GeometricModel:
    """The robot's map -> the robot's test -> memory.

    Feed every scan with :meth:`add` as it arrives, with the sensor position it
    was measured from; call :meth:`score` whenever an update is wanted. Times
    are in the recording's own clock, so replay speed changes nothing.
    """

    def __init__(self, s: GeometricSettings) -> None:
        self.s = s
        self.memory = ObstacleMemory(s)
        self.map = RobotMap(s)
        self.last = PassStats()

    def clear(self) -> None:
        self.memory.clear()
        self.map.clear()

    def add(self, points: np.ndarray, origin: np.ndarray,
            base: np.ndarray | None = None) -> None:
        self.map.add(points, origin, base)

    def chunk_points(self, base: np.ndarray) -> np.ndarray:
        return self.map.chunk(base, self.s.chunk_range_m, self.s.chunk_vertical_m)

    def score(self, base: np.ndarray, t: float):
        """One update around ``base``. Returns ``(rows, test)``: the memory rows
        this update touched, and the raw per-cell answer."""
        import time
        t0 = time.perf_counter()
        base = np.asarray(base, np.float64)
        pts = self.chunk_points(base)
        test = height_test(pts, base, self.s, reduce=False)
        rows = self.memory.update(test, t)
        self.last = PassStats(len(pts), int(len(test.keys)), int(test.obstacle.sum()),
                              int((~test.seen).sum()), (time.perf_counter() - t0) * 1e3)
        return rows, test
