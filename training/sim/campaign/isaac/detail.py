"""Fine ground for the Isaac Sim replay of a Gazebo run.

Gazebo's ground is a 2.5 cm grid of heights: good enough for the robot to drive
on, too smooth to look or scan like the real arena. This module turns one of
those grids into a 5 mm grid and adds what the competition arena has and the
Gazebo ground does not:

  grain        small lumps and clods of regolith
  old tracks   ladder-shaped marks left by other robots before this run
  footprints   boot prints from people placing rocks
  plates       patches of packed crust broken into flat slabs
  own tracks   the ladder marks of this robot, appearing as it drives
  loose soil   rough, darker soil wherever the robot has dug or dumped

None of it moves a rock, crater or trench, so Gazebo's ground truth still
holds. Everything is drawn from the run's seed, so a run always gets the same
ground. Numpy and scipy only: this file never imports Isaac Sim.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

#: Base colour of dry regolith simulant, linear RGB (neutral grey, sampled from the
#: 2026 competition livestream).
SOIL_RGB = np.array([0.270, 0.272, 0.245], np.float32)
#: Half the distance between the robot's two tracks, and the width of a mark.
TRACK_Y = 0.32385
TRACK_HALF_WIDTH = 0.048


def _smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _noise(shape, sigma_px, rng):
    """Smooth random field with unit spread."""
    n = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma_px, mode="wrap")
    return n / (n.std() + 1e-9)


class Ground:
    """Fine ground (heights + colour) for one run, at any time in the run."""

    def __init__(self, meta: dict, z0: np.ndarray, seed: int, up: int = 5, amount: float = 1.0):
        hf = meta["heightfield"]
        self.up = up
        self.res = hf["resolution"] / up
        self.x0, self.y0 = hf["x0"], hf["y0"]
        self.cny, self.cnx = hf["ny"], hf["nx"]
        self.ny, self.nx = (self.cny - 1) * up + 1, (self.cnx - 1) * up + 1
        self.shape = (self.ny, self.nx)
        self.z0 = z0.astype(np.float32)
        self.amount = amount
        self.rng = np.random.default_rng(seed * 7919 + 17)
        jj, ii = np.meshgrid(np.arange(self.ny, dtype=np.float32) / up,
                             np.arange(self.nx, dtype=np.float32) / up, indexing="ij")
        self._coords = np.stack([jj, ii])
        self.x = self.x0 + np.arange(self.nx, dtype=np.float32) * self.res
        self.y = self.y0 + np.arange(self.ny, dtype=np.float32) * self.res
        b = meta["bounds"]
        self.bounds = b
        # where people and other robots can have been: inside the walls
        self.inside = ((self.x[None, :] > b[0] + 0.05) & (self.x[None, :] < b[2] - 0.05)
                       & (self.y[:, None] > b[1] + 0.05) & (self.y[:, None] < b[3] - 0.05))

        self.h = np.zeros(self.shape, np.float32)       # static detail height
        self.tint = np.ones(self.shape, np.float32)     # static brightness factor
        self.smooth = np.zeros(self.shape, np.float32)  # 1 = packed smooth, hides grain
        self._plates()
        self._old_tracks()
        self._footprints()
        # marks get scuffed out in patches: nothing in the real arena is crisp everywhere
        wear = 0.2 + 0.8 * _smooth(_noise(self.shape, 45, self.rng), -0.9, 0.5)
        self.h *= wear.astype(np.float32)
        self.grain = self._grain(1.0)
        self.loose = self._grain(2.6)
        self.mottle = (1.0 + 0.07 * _noise(self.shape, 60, self.rng) + 0.035 * _noise(self.shape, 1.2, self.rng)).astype(np.float32)
        # this robot's own marks, filled in as the run is replayed
        self.own_h = np.zeros(self.shape, np.float32)
        self.own_w = np.zeros(self.shape, np.float32)
        self._own_t = None
        self._own_s = [0.0, 0.0]

    # ------------------------------------------------------------------ #
    def _grain(self, scale):
        rng, r = self.rng, self.res
        g = 0.0012 * _noise(self.shape, 0.012 / r, rng) + 0.0016 * _noise(self.shape, 0.035 / r, rng)
        for sigma_m, per_m2, hmax in ((0.006, 90, 0.007), (0.012, 25, 0.011)):
            n = int(per_m2 * self.nx * self.ny * r * r * scale)
            imp = np.zeros(self.shape, np.float32)
            j, i = rng.integers(0, self.ny, n), rng.integers(0, self.nx, n)
            s = sigma_m / r
            imp[j, i] = rng.uniform(0.3, 1.0, n) * hmax * 2 * np.pi * s * s
            g = g + ndimage.gaussian_filter(imp, s, mode="constant")
        return (g * scale ** 0.5).astype(np.float32)

    def _strip(self, path, half_width, margin=0.03):
        """Cells near a path: (rows, cols, distance along, distance across)."""
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        s_in = np.concatenate([[0.0], np.cumsum(seg)])
        if s_in[-1] < 1e-3:
            return None
        n = max(int(s_in[-1] / 0.0025), 2)
        s = np.linspace(0, s_in[-1], n)
        p = np.stack([np.interp(s, s_in, path[:, 0]), np.interp(s, s_in, path[:, 1])], axis=1)
        tan = np.gradient(p, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12
        reach = half_width + margin
        i0 = max(int((p[:, 0].min() - reach - self.x0) / self.res), 0)
        i1 = min(int((p[:, 0].max() + reach - self.x0) / self.res) + 2, self.nx)
        j0 = max(int((p[:, 1].min() - reach - self.y0) / self.res), 0)
        j1 = min(int((p[:, 1].max() + reach - self.y0) / self.res) + 2, self.ny)
        if i1 <= i0 or j1 <= j0:
            return None
        jj, ii = np.meshgrid(np.arange(j0, j1), np.arange(i0, i1), indexing="ij")
        q = np.stack([self.x[ii.ravel()], self.y[jj.ravel()]], axis=1)
        dist, k = cKDTree(p).query(q, distance_upper_bound=reach)
        ok = np.isfinite(dist)
        if not ok.any():
            return None
        k, q = k[ok], q[ok]
        rel = q - p[k]
        along = s[k] + (rel * tan[k]).sum(1)
        across = rel[:, 0] * -tan[k, 1] + rel[:, 1] * tan[k, 0]
        return jj.ravel()[ok], ii.ravel()[ok], along, across

    @staticmethod
    def _ladder(along, across, half_width, pitch, press, groove, berm, phase=0.0):
        """Height and coverage of a track mark: pressed strip, cross grooves, side ridges."""
        a = np.abs(across)
        w = 1.0 - _smooth(a, half_width - 0.012, half_width)
        bars = (0.5 + 0.5 * np.cos(2 * np.pi * (along + phase) / pitch)) ** 3
        h = -press * w - groove * w * bars + berm * np.exp(-(((a - half_width - 0.006) / 0.010) ** 2))
        cover = 1.0 - _smooth(a, half_width, half_width + 0.02)
        return h.astype(np.float32), cover.astype(np.float32)

    def _wander(self, start, heading, length, turn=0.5):
        n = int(length / 0.01)
        k = np.zeros(n)
        for i in range(1, n):
            k[i] = k[i - 1] * 0.985 + self.rng.normal(0, turn * 0.12)
        th = heading + np.cumsum(k) * 0.01
        return np.asarray(start) + np.cumsum(np.stack([np.cos(th), np.sin(th)], 1) * 0.01, axis=0)

    def _old_tracks(self):
        rng, b = self.rng, self.bounds
        for _ in range(int(rng.integers(5, 9) * self.amount)):
            start = rng.uniform([b[0] + 0.3, b[1] + 0.3], [b[2] - 0.3, b[3] - 0.3])
            mid = self._wander(start, rng.uniform(0, 2 * np.pi), rng.uniform(2.0, 6.0))
            tan = np.gradient(mid, axis=0)
            tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12
            nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
            sep, hw = rng.uniform(0.22, 0.34), rng.uniform(0.035, 0.085)
            pitch, age = rng.uniform(0.035, 0.07), rng.uniform(0.35, 1.0)
            for side in (-1, 1):
                got = self._strip(mid + side * sep * nrm, hw)
                if got is None:
                    continue
                j, i, along, across = got
                keep = self.inside[j, i]
                j, i, along, across = j[keep], i[keep], along[keep], across[keep]
                h, cover = self._ladder(along, across, hw, pitch, 0.004 * age, 0.008 * age, 0.004 * age, rng.uniform(0, 1))
                self.h[j, i] = self.h[j, i] * (1 - 0.9 * cover) + h
                self.smooth[j, i] = np.maximum(self.smooth[j, i] * (1 - cover), 0.6 * cover)
                self.tint[j, i] = self.tint[j, i] * (1 - cover) + 1.035 * cover

    def _footprints(self):
        rng, b, r = self.rng, self.bounds, self.res
        half = int(0.22 / r)
        for _ in range(int(rng.integers(6, 11) * self.amount)):
            pos = rng.uniform([b[0] + 0.4, b[1] + 0.4], [b[2] - 0.4, b[3] - 0.4])
            th = rng.uniform(0, 2 * np.pi)
            for step in range(int(rng.integers(3, 9))):
                th += rng.normal(0, 0.18)
                pos = pos + rng.uniform(0.32, 0.42) * np.array([np.cos(th), np.sin(th)])
                side = 1 if step % 2 else -1
                c = pos + side * 0.09 * np.array([-np.sin(th), np.cos(th)])
                ci, cj = int((c[0] - self.x0) / r), int((c[1] - self.y0) / r)
                if not (half < ci < self.nx - half and half < cj < self.ny - half) or not self.inside[cj, ci]:
                    continue
                sl = (slice(cj - half, cj + half + 1), slice(ci - half, ci + half + 1))
                dx = self.x[sl[1]][None, :] - c[0]
                dy = self.y[sl[0]][:, None] - c[1]
                foot_th = th + side * 0.12 + rng.normal(0, 0.08)
                u = dx * np.cos(foot_th) + dy * np.sin(foot_th)       # heel (-) to toe (+)
                v = -dx * np.sin(foot_th) + dy * np.cos(foot_th)
                width = 0.048 * (1 + 0.16 * np.tanh(u / 0.07)) * (1 - 0.22 * np.exp(-((u + 0.035) / 0.035) ** 2))
                d = (np.abs(u) / 0.145) ** 3 + (np.abs(v) / width) ** 3      # <1 inside the sole
                inside = 1.0 - _smooth(d, 0.75, 1.05)
                depth = rng.uniform(0.007, 0.018)
                tread = 0.0025 * np.sign(np.sin(2 * np.pi * (u + 0.35 * np.abs(v)) / 0.022))
                rim = 0.004 * np.exp(-((d - 1.25) / 0.22) ** 2)
                h = -(depth + tread) * inside + rim
                cover = 1.0 - _smooth(d, 1.0, 1.6)
                self.h[sl] = self.h[sl] * (1 - 0.9 * cover) + h.astype(np.float32)
                self.smooth[sl] = np.maximum(self.smooth[sl] * (1 - cover), 0.7 * inside).astype(np.float32)
                self.tint[sl] = (self.tint[sl] * (1 - inside) + 1.03 * inside).astype(np.float32)

    def _plates(self):
        rng, b, r = self.rng, self.bounds, self.res
        for _ in range(int(rng.integers(2, 5) * self.amount)):
            c = rng.uniform([b[0] + 0.5, b[1] + 0.5], [b[2] - 0.5, b[3] - 0.5])
            rad = rng.uniform(0.35, 0.9)
            i0, i1 = max(int((c[0] - rad - self.x0) / r), 0), min(int((c[0] + rad - self.x0) / r), self.nx)
            j0, j1 = max(int((c[1] - rad - self.y0) / r), 0), min(int((c[1] + rad - self.y0) / r), self.ny)
            sl = (slice(j0, j1), slice(i0, i1))
            X, Y = np.meshgrid(self.x[sl[1]], self.y[sl[0]])
            wob = _noise(X.shape, 0.12 / r, rng)
            patch = _smooth(1.0 - np.hypot(X - c[0], Y - c[1]) / rad + 0.25 * wob, 0.0, 0.12) * self.inside[sl]
            n = max(int(rng.uniform(18, 55) * (2 * rad) ** 2), 6)
            seeds = rng.uniform([c[0] - rad, c[1] - rad], [c[0] + rad, c[1] + rad], (n, 2))
            q = np.stack([X.ravel(), Y.ravel()], 1)
            dist, k = cKDTree(seeds).query(q, k=2)
            gap = (dist[:, 1] - dist[:, 0]).reshape(X.shape)
            k0 = k[:, 0].reshape(X.shape)
            off = rng.normal(0, 0.005, n)
            tilt = rng.normal(0, 0.035, (n, 2))
            keep = rng.random(n) < 0.8                      # some slabs have crumbled away
            top = off[k0] + tilt[k0, 0] * (X - seeds[k0, 0]) + tilt[k0, 1] * (Y - seeds[k0, 1]) + 0.006
            slab = _smooth(gap, 0.006, 0.016) * keep[k0] * patch
            crack = (1 - _smooth(gap, 0.0, 0.012)) * patch
            self.h[sl] += (top * slab - 0.006 * crack).astype(np.float32)
            self.smooth[sl] = np.maximum(self.smooth[sl], slab).astype(np.float32)
            self.tint[sl] *= (1 + 0.07 * slab - 0.16 * crack).astype(np.float32)

    # ------------------------------------------------------------------ #
    def drive(self, pose_t: np.ndarray, pose: np.ndarray, t: float):
        """Lay down this robot's own track marks for everything driven up to ``t``."""
        t_from = -1e9 if self._own_t is None else self._own_t
        sel = np.flatnonzero((pose_t > t_from) & (pose_t <= t))
        if len(sel) < 2:
            return
        sel = np.concatenate([[max(sel[0] - 1, 0)], sel])[::5]
        self._own_t = t
        x, y = pose[sel, 0], pose[sel, 1]
        qz, qw = pose[sel, 5], pose[sel, 6]
        yaw = 2 * np.arctan2(qz, qw)
        for n, side in enumerate((-1, 1)):
            path = np.stack([x - side * TRACK_Y * np.sin(yaw), y + side * TRACK_Y * np.cos(yaw)], 1)
            moved = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            got = self._strip(path, TRACK_HALF_WIDTH) if moved > 0.004 else None
            if got is not None:
                j, i, along, across = got
                h, cover = self._ladder(self._own_s[n] + along, across, TRACK_HALF_WIDTH, 0.046, 0.002, 0.009, 0.004)
                self.own_h[j, i] = h
                self.own_w[j, i] = np.maximum(self.own_w[j, i], cover)
            self._own_s[n] += moved

    def at(self, z_now: np.ndarray):
        """Fine heights [ny, nx] and linear RGB [ny, nx, 3] for Gazebo ground ``z_now``."""
        z_now = z_now.astype(np.float32)
        base = ndimage.map_coordinates(z_now, self._coords, order=3, mode="nearest")
        moved = ndimage.gaussian_filter(_smooth(np.abs(z_now - self.z0), 0.006, 0.02), 0.8)
        dug = np.clip(ndimage.map_coordinates(moved, self._coords, order=1, mode="nearest"), 0, 1)
        dug = dug * (1 - self.own_w)
        wipe = np.maximum(dug, 0.85 * self.own_w)
        a = self.amount
        h = a * (self.h * (1 - 0.92 * wipe)
                 + self.grain * (1 - 0.75 * np.maximum(self.smooth * (1 - wipe), 0.6 * self.own_w)) * (1 - dug)
                 + self.own_h + self.loose * dug)
        shade = self.mottle * (1 + (self.tint - 1) * (1 - wipe)) * (1 + 0.03 * self.own_w) * (1 - 0.17 * dug)
        # lumps catch light, hollows hold shadowed dust: tie brightness a little to the fine height
        shade = shade * (1 + np.clip(self.grain * 9.0, -0.07, 0.07))
        rgb = SOIL_RGB[None, None, :] * shade[:, :, None]
        return (base + h).astype(np.float32), rgb.astype(np.float32)


def hillshade(z, res, az_deg=315.0, alt_deg=35.0):
    """Quick shaded picture of a height grid, for checking without Isaac Sim."""
    gy, gx = np.gradient(z, res)
    az, alt = np.radians(az_deg), np.radians(alt_deg)
    lx, ly, lz = np.cos(alt) * np.cos(az), np.cos(alt) * np.sin(az), np.sin(alt)
    n = np.sqrt(gx * gx + gy * gy + 1)
    return np.clip((-gx * lx - gy * ly + lz) / n, 0, 1)


if __name__ == "__main__":
    import json
    import os
    import sys

    from PIL import Image

    run, out = sys.argv[1], sys.argv[2]
    info = json.load(open(os.path.join(run, "run.json")))
    meta = json.load(open(os.path.join(info["env"], "terrain.json")))
    hf = meta["heightfield"]
    z0 = np.fromfile(os.path.join(info["env"], hf["file"]), np.float32).reshape(hf["ny"], hf["nx"])
    g = Ground(meta, z0, info["seed"])
    raw = np.load(os.path.join(run, "raw.npz"))
    dumps = sorted((f for f in os.listdir(os.path.join(run, "dump")) if f.startswith("z_")), key=lambda f: int(f[2:-4]))
    z1 = np.fromfile(os.path.join(run, "dump", dumps[-1]), np.float32).reshape(hf["ny"], hf["nx"])
    g.drive(raw["pose_t"], raw["pose"], 1e9)
    z, rgb = g.at(z1)
    sh = hillshade(z, g.res)[::-1]
    img = (np.clip(rgb[::-1] / SOIL_RGB.max() * 0.8 * (0.35 + 0.9 * sh[:, :, None]), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    Image.fromarray(img).save(out)
    print("fine grid", g.shape, "cell", g.res, "detail spread mm", float((z - ndimage.map_coordinates(z1, g._coords, order=3, mode='nearest')).std() * 1000))
