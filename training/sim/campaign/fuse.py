"""Turn a simulated run into the map the terrain network reads, with labels.

The scans go through the same voxel fusing, range limit and hit threshold as
the real competition recording in ``poc.py``, and the result is loaded by the
same ``poc.Map`` class, so a sim map and a real map are built by one piece of
code. Labels come from the simulator's ground truth:

  rocks     outline of the part of each rock mesh that sticks out of the ground
  craters   the bowl of each generated crater
  trenches  ground that has dropped more than 3 cm since the start of the run
  piles     ground that has risen more than 3 cm (kept aside, not yet a kind)

What a real robot adds and Gazebo does not is imperfect knowledge of where the
robot is. ``NOISE`` is that error model: slow drift plus scan-to-scan jitter
in position and tilt, and a share of returns lost. It is applied here, after
the run, so one recording can be re-fused with different settings.

Run with the Rocklabel Python (needs rocklabel + scipy):
    python fuse.py runs/drive-s1            # fuse the whole run, print stats
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

POC_DIR = os.path.expanduser(
    "~/Downloads/terrain-kinds-run/training/reports/terrain-kinds-poc")
POC_ROOT = os.path.abspath(os.path.join(POC_DIR, "..", "..", ".."))
sys.path.insert(0, POC_DIR)
sys.path.insert(0, POC_ROOT)
import poc  # noqa: E402

#: lidar_link in base_link, from lance2/model.sdf (x y z roll pitch yaw).
LIDAR_IN_BASE = (0.5156, 0.0, 0.5691, 3.14159, 0.349066, 0.0)
#: Returns inside this box round the robot (base frame) are the robot itself.
SELF_BOX = ((-0.80, 1.15), (-0.50, 0.50), (-0.30, 0.95))

#: Robot-position error model. sigma = size of the slow drift, tau = how many
#: seconds it takes to wander, jitter = scan-to-scan noise, drop = share of
#: returns lost. Angles in degrees. Set from the competition map; see
#: compare.py for how each setting moves the sim map toward the real one.
NOISE = {"drift_xy": 0.02, "drift_z": 0.008, "drift_tilt": 0.25, "drift_yaw": 0.5,
         "tau": 20.0, "jitter_xy": 0.005, "jitter_z": 0.004, "jitter_tilt": 0.10,
         "drop": 0.10, "range_sigma": 0.0}


def random_noise(rng) -> dict:
    """NOISE scaled by a factor drawn per map (0.3x to 2.5x), so the training
    maps range from a well-localised robot to a badly drifting one."""
    s = float(np.exp(rng.uniform(np.log(0.3), np.log(2.5))))
    n = {k: v * s for k, v in NOISE.items()}
    n["tau"] = float(rng.uniform(8, 40))
    n["drop"] = float(rng.uniform(0.0, 0.3))
    n["range_sigma"] = float(rng.uniform(0.0, 0.01))
    return n
MAX_RANGE_M, MIN_HITS = 3.5, 3


def random_noise2(rng) -> dict:
    """Second error model: wider range of drift, plus badly placed scans and
    stray returns - the two things a long real map has that the first model
    lacked (see mapnet_compare.py)."""
    s = float(np.exp(rng.uniform(np.log(0.3), np.log(3.5))))
    n = {k: v * s for k, v in NOISE.items()}
    n["tau"] = float(rng.uniform(8, 40))
    n["drop"] = float(rng.uniform(0.0, 0.3))
    n["range_sigma"] = float(rng.uniform(0.0, 0.012))
    n["bad_p"] = float(np.exp(rng.uniform(np.log(0.002), np.log(0.05))))
    n["bad_tilt"] = float(rng.uniform(0.5, 2.5))
    n["bad_z"] = float(rng.uniform(0.0, 0.03))
    n["stray_p"] = float(np.exp(rng.uniform(np.log(0.0003), np.log(0.01))))
    return n


def random_noise5(rng) -> dict:
    """random_noise2 plus tilt bursts: the same share of badly tilted scans again,
    but in stretches of 0.3 to 1.5 s (see the comment in Run.scans)."""
    n = random_noise2(rng)
    n["bad_p"] = float(np.exp(rng.uniform(np.log(0.01), np.log(0.06))))
    n["bad_tilt"] = float(rng.uniform(0.8, 2.5))
    n["bad_len_s"] = float(rng.uniform(0.3, 1.5))
    return n


def random_noise3(rng) -> dict:
    """random_noise2 with more stray returns, spread over the full height band:
    on the real 35-minute map most cells of clear ground hold at least one
    return well above the ground."""
    n = random_noise2(rng)
    n["stray_p"] = float(np.exp(rng.uniform(np.log(0.001), np.log(0.02))))
    n["stray_lo"] = 0.0
    return n


def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _ou(rng, t, sigma, tau, dims):
    out = np.zeros((len(t), dims))
    out[0] = rng.normal(0, sigma, dims)
    for k in range(1, len(t)):
        a = np.exp(-max(t[k] - t[k - 1], 0.0) / tau)
        out[k] = out[k - 1] * a + rng.normal(0, sigma * np.sqrt(1 - a * a), dims)
    return out


class Run:
    def __init__(self, run_dir: str):
        self.dir = os.path.abspath(run_dir)
        self.info = json.load(open(os.path.join(self.dir, "run.json")))
        self.meta = json.load(open(os.path.join(self.info["env"], "terrain.json")))
        z = np.load(os.path.join(self.dir, "raw.npz"))
        self.scan_t, self.ptr = z["scan_t"], z["scan_ptr"]
        self.pts, self.pose_t, self.pose = z["pts_mm"], z["pose_t"], z["pose"]
        hf = self.meta["heightfield"]
        self.hf = hf
        self.shape = (hf["ny"], hf["nx"])
        dumps = sorted(glob.glob(os.path.join(self.dir, "dump", "z_*.f32")),
                       key=lambda p: int(os.path.basename(p)[2:-4]))
        self.dump_t = np.array([int(os.path.basename(p)[2:-4]) / 1000.0 for p in dumps]) \
            - self.info.get("t_start", 0.0)
        self.dumps = dumps

    def surface(self, t: float) -> np.ndarray:
        """True ground height [ny, nx] at run time ``t`` (latest dump before it)."""
        if not self.dumps:
            return np.fromfile(os.path.join(self.info["env"], self.hf["file"]),
                               np.float32).reshape(self.shape)
        k = max(int(np.searchsorted(self.dump_t, t, side="right")) - 1, 0)
        return np.fromfile(self.dumps[k], np.float32).reshape(self.shape)

    # ------------------------------------------------------------------ #
    def cloud(self, t0=0.0, t1=None, noise=None, seed=0):
        """Fused voxels (xyz, counts) from the scans in [t0, t1]."""
        from rocklabel.geometry.accumulate import VoxelAccumulator
        noise = NOISE if noise is None else noise
        rng = np.random.default_rng(seed)
        t1 = self.scan_t[-1] if t1 is None else t1
        idx = np.flatnonzero((self.scan_t >= t0) & (self.scan_t <= t1))
        t = self.scan_t[idx]
        d2r = np.pi / 180
        dxy = _ou(rng, t, noise["drift_xy"], noise["tau"], 2) \
            + rng.normal(0, noise["jitter_xy"], (len(t), 2))
        dz = _ou(rng, t, noise["drift_z"], noise["tau"], 1)[:, 0] \
            + rng.normal(0, noise["jitter_z"], len(t))
        tilt = (_ou(rng, t, noise["drift_tilt"], noise["tau"], 2)
                + rng.normal(0, noise["jitter_tilt"], (len(t), 2))) * d2r
        dyaw = _ou(rng, t, noise["drift_yaw"], noise["tau"], 1)[:, 0] * d2r
        R_bl, t_bl = rot(*LIDAR_IN_BASE[3:]), np.array(LIDAR_IN_BASE[:3])
        pk = np.clip(np.searchsorted(self.pose_t, t), 0, len(self.pose_t) - 1)
        acc = VoxelAccumulator(0.03)
        for n, (i, k) in enumerate(zip(idx, pk)):
            p = self.pts[self.ptr[i]:self.ptr[i + 1]].astype(np.float64) / 1000.0
            if noise["drop"] > 0:
                p = p[rng.random(len(p)) > noise["drop"]]
            if noise["range_sigma"] > 0 and len(p):
                r = np.linalg.norm(p, axis=1, keepdims=True)
                p = p * (1 + rng.normal(0, noise["range_sigma"], (len(p), 1)) / np.maximum(r, 0.1))
            pb = p @ R_bl.T + t_bl
            own = np.ones(len(pb), bool)
            for a, (lo, hi) in enumerate(SELF_BOX):
                own &= (pb[:, a] > lo) & (pb[:, a] < hi)
            pb = pb[~own & (np.hypot(pb[:, 0], pb[:, 1]) <= MAX_RANGE_M)]
            pos, R = self.pose[k, :3], quat_R(self.pose[k, 3:])
            Re = rot(tilt[n, 0], tilt[n, 1], dyaw[n])
            pw = (pb @ R.T) @ Re.T + pos + np.array([dxy[n, 0], dxy[n, 1], dz[n]])
            acc.add(pw, np.zeros(len(pw)))
        xyz, _i, counts = acc.result()
        return xyz.astype(np.float32), counts.astype(np.int32)

    # ------------------------------------------------------------------ #
    def scans(self, t0=0.0, t1=None, noise=None, seed=0, max_range=MAX_RANGE_M):
        """Yield (time, world points, lidar position, robot position) per scan,
        as a robot with the position errors in ``noise`` would have placed them."""
        noise = NOISE if noise is None else noise
        rng = np.random.default_rng(seed)
        t1 = self.scan_t[-1] if t1 is None else t1
        idx = np.flatnonzero((self.scan_t >= t0) & (self.scan_t <= t1))
        t = self.scan_t[idx]
        d2r = np.pi / 180
        dxy = _ou(rng, t, noise["drift_xy"], noise["tau"], 2) \
            + rng.normal(0, noise["jitter_xy"], (len(t), 2))
        dz = _ou(rng, t, noise["drift_z"], noise["tau"], 1)[:, 0] \
            + rng.normal(0, noise["jitter_z"], len(t))
        tilt = (_ou(rng, t, noise["drift_tilt"], noise["tau"], 2)
                + rng.normal(0, noise["jitter_tilt"], (len(t), 2))) * d2r
        dyaw = _ou(rng, t, noise["drift_yaw"], noise["tau"], 1)[:, 0] * d2r
        # Badly placed scans: now and then the robot's tilt is briefly wrong by
        # a degree or more (it pitched over a bump and the pose lagged).
        if noise.get("bad_p", 0) > 0:
            bad = rng.random(len(t)) < noise["bad_p"]
            tilt[bad] += rng.normal(0, noise["bad_tilt"], (int(bad.sum()), 2)) * d2r
            dz[bad] += rng.normal(0, noise.get("bad_z", 0.0), int(bad.sum()))
        # Tilt bursts (measured on competition run 2 with zwobble.py, 16 Nov): 4% of real
        # scans are tilted over 1 degree against the finished map, and nearly half of those
        # sit in stretches of 0.5 to 1.5 s, at the moments the robot starts to move. A burst
        # lays a whole sheet of ground returns too high; single bad scans (above) do not.
        if noise.get("bad_len_s", 0) > 0 and noise.get("bad_p", 0) > 0 and len(t) > 1:
            n_run = max(int(noise["bad_len_s"] / max(float(np.median(np.diff(t))), 1e-3)), 1)
            for s0 in np.flatnonzero(rng.random(len(t)) < noise["bad_p"] / n_run):
                m = min(n_run, len(t) - s0)
                swell = np.sin(np.linspace(0, np.pi, m + 2)[1:-1])[:, None]
                tilt[s0:s0 + m] += swell * rng.normal(0, noise["bad_tilt"], 2) * d2r
        stray = noise.get("stray_p", 0)
        R_bl, t_bl = rot(*LIDAR_IN_BASE[3:]), np.array(LIDAR_IN_BASE[:3])
        pk = np.clip(np.searchsorted(self.pose_t, t), 0, len(self.pose_t) - 1)
        for n, (i, k) in enumerate(zip(idx, pk)):
            p = self.pts[self.ptr[i]:self.ptr[i + 1]].astype(np.float64) / 1000.0
            if noise["drop"] > 0:
                p = p[rng.random(len(p)) > noise["drop"]]
            if stray > 0 and len(p):
                # Stray returns: dust and edge-straddling beams come back short,
                # so the point floats on the beam somewhere above the ground.
                m = rng.random(len(p)) < stray
                p[m] *= rng.uniform(noise.get("stray_lo", 0.4), 1.0, (int(m.sum()), 1))
            if noise["range_sigma"] > 0 and len(p):
                r = np.linalg.norm(p, axis=1, keepdims=True)
                p = p * (1 + rng.normal(0, noise["range_sigma"], (len(p), 1)) / np.maximum(r, 0.1))
            pb = p @ R_bl.T + t_bl
            own = np.ones(len(pb), bool)
            for a, (lo, hi) in enumerate(SELF_BOX):
                own &= (pb[:, a] > lo) & (pb[:, a] < hi)
            pb = pb[~own & (np.hypot(pb[:, 0], pb[:, 1]) <= max_range)]
            pos, R = self.pose[k, :3], quat_R(self.pose[k, 3:])
            Re = rot(tilt[n, 0], tilt[n, 1], dyaw[n])
            off = np.array([dxy[n, 0], dxy[n, 1], dz[n]])
            pw = (pb @ R.T) @ Re.T + pos + off
            yield float(t[n]), pw, (t_bl @ R.T) @ Re.T + pos + off, pos + off

    # ------------------------------------------------------------------ #
    def labels(self, t: float) -> dict:
        """Ground-truth outlines at run time ``t`` in the label-file format."""
        from scipy import ndimage
        from scipy.spatial import ConvexHull
        import contourpy
        hf, meta = self.hf, self.meta
        z0, zt = self.surface(0.0), self.surface(t)
        res = hf["resolution"]

        def ground(x, y):
            j = np.clip(np.round((y - hf["y0"]) / res).astype(int), 0, hf["ny"] - 1)
            i = np.clip(np.round((x - hf["x0"]) / res).astype(int), 0, hf["nx"] - 1)
            return zt[j, i]

        out = {"rocks": [], "craters": [], "trenches": [], "piles": []}
        nid = 1

        def add(kind, verts, zr):
            nonlocal nid
            verts = np.asarray(verts, float)
            c = verts.mean(0)
            out[kind].append({
                "id": nid, "kind": kind.rstrip("s").replace("trenche", "trench"),
                "shape": "polygon", "center": [float(c[0]), float(c[1]), float(np.mean(zr))],
                "radius": float(np.hypot(*(verts - c).T).max()),
                "vertices": verts.round(4).tolist(), "z_range": [float(zr[0]), float(zr[1])]})
            nid += 1

        for r in meta["rocks"]:
            v = np.array([[float(s) for s in ln.split()[1:4]]
                          for ln in open(os.path.join(self.info["env"], r["mesh"]))
                          if ln.startswith("v ")])
            w = v @ rot(0, 0, r["yaw"]).T + np.array([r["x"], r["y"], r["z"]])
            up = w[w[:, 2] > ground(w[:, 0], w[:, 1]) + 0.01]
            if len(up) >= 3:
                hull = up[ConvexHull(up[:, :2]).vertices, :2]
                add("rocks", hull, (up[:, 2].min(), up[:, 2].max()))
        ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        # Irregular craters (crowd.install_craters) come with their own outline.
        op = os.path.join(self.info["env"], "crater_outlines.json")
        outlines = json.load(open(op)) if os.path.exists(op) else []
        for c in meta["craters"]:
            rad = 0.95 * c["diameter"] / 2
            verts = np.c_[c["x"] + rad * np.cos(ang), c["y"] + rad * np.sin(ang)]
            for o in outlines:
                if abs(o["x"] - c["x"]) < 1e-6 and abs(o["y"] - c["y"]) < 1e-6:
                    verts = np.asarray(o["vertices"], float)
            add("craters", verts, (-c["depth"], 0.0))
        for kind, mask in (("trenches", zt - z0 < -0.03), ("piles", zt - z0 > 0.03)):
            mask = ndimage.binary_opening(mask, iterations=1)
            lab, n = ndimage.label(mask)
            for k in range(1, n + 1):
                m = lab == k
                if m.sum() * res * res < 0.02:
                    continue
                pad = np.pad(m.astype(float), 1)
                lines = contourpy.contour_generator(z=pad).lines(0.5)
                ln = max(lines, key=len)
                add(kind, np.c_[hf["x0"] + (ln[:, 0] - 1) * res, hf["y0"] + (ln[:, 1] - 1) * res],
                    (float((zt - z0)[m].min()), float((zt - z0)[m].max())))
        b = meta["bounds"]
        return {"schema_version": 7, "mcap_file": "", "run_id": os.path.basename(self.dir),
                "odom_frame": "gz_map", "intensity_available": False,
                "accumulator_voxel_m": 0.03, **out,
                "complete": {"rocks": True, "craters": True, "trenches": True},
                "arena": {"vertices": [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]}}

    # ------------------------------------------------------------------ #
    def make_map(self, tag="full", t0=0.0, t1=None, noise=None, seed=0, force=False) -> str:
        """Fuse and label one window; returns the name ``poc.Map`` loads it by."""
        t1 = float(self.scan_t[-1] if t1 is None else t1)
        mdir = os.path.join(self.dir, "maps")
        os.makedirs(mdir, exist_ok=True)
        cloud, lab = os.path.join(mdir, f"{tag}.npz"), os.path.join(mdir, f"{tag}.labels.json")
        if force or not (os.path.exists(cloud) and os.path.exists(lab)):
            if noise == "random":
                noise = random_noise(np.random.default_rng(seed + 7))
            xyz, counts = self.cloud(t0, t1, noise, seed)
            np.savez(cloud, xyz=xyz, counts=counts)
            json.dump(self.labels(t1), open(lab, "w"))
        return register(cloud, lab)


_SIM = {}
_real_build_cloud = poc.build_cloud


def _build_cloud(name, force=False):
    return _SIM[name] if name in _SIM else _real_build_cloud(name, force)


poc.build_cloud = _build_cloud


def register(cloud: str, lab: str) -> str:
    run = os.path.basename(os.path.dirname(os.path.dirname(cloud)))
    name = f"sim:{run}:{os.path.basename(cloud)[:-4]}"
    _SIM[name] = cloud
    poc.SOURCES[name] = ("", lab, MIN_HITS, None)
    return name


def channel_stats(m) -> dict:
    """Per kind, the spread of each map channel: what compare.py lines up."""
    out = {}
    for kind in ("clear", "rock", "crater", "trench"):
        if kind == "clear":
            mask = (m.y[0] == 0) & (m.y[1] != 1)
        else:
            mask = m.y[poc.KINDS.index(kind)] == 1
        mask = mask & m.seen
        if mask.sum() < 20:
            continue
        x = m.x[:, mask]
        q = lambda a: np.percentile(a, [5, 25, 50, 75, 95]).round(1).tolist()  # noqa: E731
        out[kind] = {"cells": int(mask.sum()), "hits": q(np.expm1(x[1] * 3)),
                     "low_cm": q(x[2] * 10), "mid_cm": q(x[3] * 10),
                     "high_cm": q(x[4] * 10), "spread_cm": q(x[5] * 10)}
    return out


if __name__ == "__main__":
    run = Run(sys.argv[1])
    name = run.make_map(force=True)
    m = poc.Map(name)
    print(m.summary())
    for k, v in channel_stats(m).items():
        print(k, v)
