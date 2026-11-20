"""Crowded arenas: rock clusters and blocky rocks, like the real competition arena.

Sam's generator spreads single rounded boulders apart. The real arena had about
twelve rocks, several touching each other in clusters, and one flat-topped
block. ``install()`` wraps the generator's obstacle placement so that, in this
process, some rocks get one or two companions touching them and some are
reshaped into a block. Companions are ordinary rocks: they are exported,
labelled and avoided by the robot like any other.
"""
import math

import numpy as np


def block_mesh(obs, diameter, height, subdivisions, rng, power=None):
    """A rounded box (superquadric) with a little surface lumpiness.
    ``power``: corner sharpness (4-8 rounded block, 10-20 a crate)."""
    dirs, F = obs.icosphere(subdivisions)
    p = rng.uniform(4.0, 8.0) if power is None else power
    r = (np.abs(dirs) ** p).sum(1) ** (-1.0 / p)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    r = r * (1.0 + 0.03 * np.sin(rng.uniform(2, 5) * dirs @ axis + rng.uniform(0, 6.28)))
    V = dirs * r[:, None]
    ext = V.max(0) - V.min(0)
    V -= (V.max(0) + V.min(0)) / 2.0
    V *= np.array([diameter / ext[0], diameter * rng.uniform(0.6, 1.0) / ext[1], height / ext[2]])
    V[:, 2] -= V[:, 2].min()
    N = obs.vertex_normals(V, F)
    UV = np.stack([np.arctan2(dirs[:, 1], dirs[:, 0]) / (2 * math.pi) + 0.5,
                   np.arccos(np.clip(dirs[:, 2], -1, 1)) / math.pi], axis=1)
    return V, F, N, UV


#: Outline of every crater shaped by ``install_craters`` in this process, in
#: the order they were cut; the driver saves the last arena's beside its world.
CRATER_OUTLINES = []


def install_craters(p_rimless: float = 0.45):
    """Irregular craters. Sam's are round bowls with a raised rim; the real
    arena's crater is a lopsided pit with no rim to speak of. Each crater gets
    an oval, wobbly outline (kept inside its nominal circle, so the planner's
    keep-out still holds), a rim that is often missing, and a lumpy floor."""
    import csm_sim.terrain.generator as gen
    import csm_sim.terrain.heightfield as hf

    def add_crater(grid, Z, crater):
        rng = np.random.default_rng(int(abs(crater.x) * 1e4) * 7919 + int(abs(crater.y) * 1e4))
        R = crater.diameter / 2.0
        extent = R * (1.0 + 3.0 * crater.rim_width)
        rows, cols = grid.window(crater.x - extent, crater.y - extent,
                                 crater.x + extent, crater.y + extent)
        X, Y = np.meshgrid(grid.xs[cols], grid.ys[rows])
        dx, dy = X - crater.x, Y - crater.y
        squash, ang = rng.uniform(0.7, 1.0), rng.uniform(0, math.pi)
        amp = [rng.uniform(0, 0.12) / (k - 1) for k in (2, 3, 4)]
        ph = rng.uniform(0, 2 * math.pi, 3)

        def scale(th):
            m = 1.0 + sum(a * np.cos(k * th + p) for a, k, p in zip(amp, (2, 3, 4), ph))
            u, v = np.cos(th - ang), np.sin(th - ang)
            return m / (1.0 + sum(amp)) / np.sqrt(u * u + (v / squash) ** 2)

        r = np.hypot(dx, dy) / (R * scale(np.arctan2(dy, dx)))
        rim = 0.0 if rng.random() < p_rimless else crater.rim_height * rng.uniform(0.2, 1.0)
        dz = hf.crater_profile(r, crater.depth, rim, crater.rim_width)
        lumps = hf.value_noise(grid.xs[cols], grid.ys[rows], rng.uniform(0.08, 0.2), rng)
        dz = dz + np.where(r < 1.0, rng.uniform(0.0, 0.2) * crater.depth * lumps * (1 - r), 0.0)
        Z[rows, cols] += dz
        th = np.linspace(0, 2 * math.pi, 40, endpoint=False)
        rad = 0.95 * R * scale(th)
        CRATER_OUTLINES.append({"x": crater.x, "y": crater.y, "vertices": np.c_[
            crater.x + rad * np.cos(th), crater.y + rad * np.sin(th)].round(4).tolist()})

    gen.add_crater = add_crater


def real_size(rng, p_big: float):
    """One rock's size as measured on the real scans (rock_sizes.py).

    Real rocks are wide and low: the part above ground is about 0.4 times as
    tall as it is wide at both sites (0.2 to 0.6 for most, a few up to 1.3),
    27-66 cm wide in the competition arena and 11-40 cm on the court. The
    generator's own rocks came out 22-26 cm wide and 0.6-0.75 times as tall.
    Returns (diameter, height, embed) for the generator.
    """
    w = float(rng.uniform(0.35, 0.72) if rng.random() < p_big else rng.uniform(0.15, 0.40))
    a = float(rng.uniform(0.20, 0.65) if rng.random() < 0.8 else rng.uniform(0.65, 1.25))
    e = float(rng.uniform(0.05, 0.30))
    return w / 0.9, min(a * w / (1.0 - e), 0.75), e


def install(p_cluster: float = 0.5, p_block: float = 0.15, companions: int = 2,
            reshape: bool = False, p_wall: float = 0.0, p_crate: float = 0.0):
    """``reshape``: redraw every rock's size from ``real_size``. ``p_wall``:
    chance that an arena gets one or two rocks right against a wall.
    ``p_crate``: chance that an arena gets one or two tall flat-topped boxes
    (40-60 cm tall, 35-65 cm wide), like the one in the real arena; the
    generator's own rocks almost never come out both that tall and that wide."""
    import csm_sim.terrain.generator as gen
    import csm_sim.terrain.obstacles as obs
    original = getattr(gen, "_plain_sample_obstacles", gen.sample_obstacles)
    gen._plain_sample_obstacles = original

    def sample_obstacles(cfg, rng, max_tries=200):
        out = original(cfg, rng, max_tries)
        if out is None:
            return None
        craters, rocks = out
        rcfg, b, gap = cfg["rocks"], cfg["bounds"], cfg.get("obstacle_gap", 0.1)
        radius = lambda mesh: float(np.hypot(mesh[0][:, 0], mesh[0][:, 1]).max())  # noqa: E731

        def free(x, y, rad):
            if not (b[0] + gap + rad < x < b[2] - gap - rad
                    and b[1] + gap + rad < y < b[3] - gap - rad):
                return False
            if any(obs.circle_hits_rect(x, y, rad, k) for k in cfg.get("keepout", [])):
                return False
            if any(obs.circle_hits_rect(x, y, rad + gap, f)
                   for f in cfg.get("fixed_obstacles", [])):
                return False
            return all(math.hypot(x - c.x, y - c.y) >= c.radius + rad + 0.05 for c in craters)

        p_big = float(rng.uniform(0.4, 1.0))

        def apart(x, y, rad, me):
            return all(o is me or math.hypot(x - o.x, y - o.y) >= rad + o.radius + 0.02
                       for o in rocks)

        if reshape:
            for r in rocks:
                d, h, e = real_size(rng, p_big)
                for _try in range(7):
                    mesh = obs.make_rock_mesh(d, h, rcfg["lumpiness"], rcfg["subdivisions"], rng)
                    rad = radius(mesh)
                    if free(r.x, r.y, rad) and apart(r.x, r.y, rad, r):
                        r.diameter, r.height, r.embed, r.mesh, r.radius = d, h, e, mesh, rad
                        break
                    d, h = d * 0.85, h * 0.85

        def wall_free(x, y, rad):
            if any(obs.circle_hits_rect(x, y, rad, k) for k in cfg.get("keepout", [])):
                return False
            if any(obs.circle_hits_rect(x, y, rad + gap, f)
                   for f in cfg.get("fixed_obstacles", [])):
                return False
            return (all(math.hypot(x - c.x, y - c.y) >= c.radius + rad + 0.05 for c in craters)
                    and apart(x, y, rad, None))

        if p_wall and rng.random() < p_wall:
            zones = [z for z in cfg.get("zones", {}) if any(r.zone == z for r in rocks)]
            for _ in range(int(rng.integers(1, 3)) if zones else 0):
                zone = zones[int(rng.integers(len(zones)))]
                zr = cfg["zones"][zone]
                if reshape:
                    d, h, e = real_size(rng, p_big)
                else:
                    d, h, e = (float(rng.uniform(*rcfg["diameter"])),
                               float(rng.uniform(*rcfg["height"])),
                               float(rng.uniform(*rcfg["embed"])))
                mesh = obs.make_rock_mesh(d, h, rcfg["lumpiness"], rcfg["subdivisions"], rng)
                rad = radius(mesh)
                for _try in range(40):
                    # Along one of the two side walls, inside this zone, the
                    # rock's edge 0 to 12 cm from the wall.
                    off = rad + float(rng.uniform(0.0, 0.12))
                    side = int(rng.integers(4))
                    lo_x, hi_x = max(zr[0], b[0]) + rad, min(zr[2], b[2]) - rad
                    lo_y, hi_y = max(zr[1], b[1]) + rad, min(zr[3], b[3]) - rad
                    if lo_x >= hi_x or lo_y >= hi_y:
                        break
                    x, y = float(rng.uniform(lo_x, hi_x)), float(rng.uniform(lo_y, hi_y))
                    if side == 0 and zr[0] <= b[0] + 0.3:
                        x = b[0] + off
                    elif side == 1 and zr[2] >= b[2] - 0.3:
                        x = b[2] - off
                    elif side == 2 and zr[1] <= b[1] + 0.3:
                        y = b[1] + off
                    elif side == 3 and zr[3] >= b[3] - 0.3:
                        y = b[3] - off
                    else:
                        continue
                    if wall_free(x, y, rad):
                        rocks.append(obs.Rock(float(x), float(y),
                                              float(rng.uniform(-math.pi, math.pi)), d, h,
                                              embed=e, zone=zone, radius=rad, mesh=mesh))
                        break

        crates = []
        if p_crate and rng.random() < p_crate:
            zones = [z for z in cfg.get("zones", {}) if any(r.zone == z for r in rocks)]
            for _ in range(int(rng.integers(1, 3)) if zones else 0):
                zone = zones[int(rng.integers(len(zones)))]
                zr = cfg["zones"][zone]
                d = float(rng.uniform(0.35, 0.65))
                e = float(rng.uniform(0.02, 0.08))
                h = float(rng.uniform(0.40, 0.58)) / (1.0 - e)
                mesh = block_mesh(obs, d, h, rcfg["subdivisions"], rng,
                                  power=float(rng.uniform(10.0, 20.0)))
                rad = radius(mesh)
                for _try in range(60):
                    lo_x, hi_x = max(zr[0], b[0] + gap) + rad, min(zr[2], b[2] - gap) - rad
                    lo_y, hi_y = max(zr[1], b[1] + gap) + rad, min(zr[3], b[3] - gap) - rad
                    if lo_x >= hi_x or lo_y >= hi_y:
                        break
                    x, y = float(rng.uniform(lo_x, hi_x)), float(rng.uniform(lo_y, hi_y))
                    if free(x, y, rad) and apart(x, y, rad + 0.08, None) and all(
                            math.hypot(x - c.x, y - c.y) >= rad + c.radius + 0.1 for c in crates):
                        crates.append(obs.Rock(x, y, float(rng.uniform(-math.pi, math.pi)), d, h,
                                               embed=e, zone=zone, radius=rad, mesh=mesh))
                        break

        extra = []
        for r in list(rocks):
            if rng.random() < p_block:
                if reshape:
                    # A block about as tall as it is wide, or lower: never a pillar.
                    h = min(r.diameter * float(rng.uniform(0.45, 1.0)), 0.65)
                else:
                    h = float(rng.uniform(0.25, 0.60)) if rng.random() < 0.5 else r.height
                r.mesh = block_mesh(obs, r.diameter, h, rcfg["subdivisions"], rng)
                r.height, r.embed = h, float(rng.uniform(0.02, 0.15))
                r.radius = radius(r.mesh)
            if rng.random() >= p_cluster:
                continue
            for _ in range(int(rng.integers(1, companions + 1))):
                if reshape:
                    d, h, emb = real_size(rng, p_big)
                    k = float(rng.uniform(0.6, 1.0))
                    d, h = d * k, h * k
                else:
                    d = float(rng.uniform(*rcfg["diameter"])) * float(rng.uniform(0.6, 1.0))
                    h = float(rng.uniform(*rcfg["height"]))
                    emb = float(rng.uniform(*rcfg["embed"]))
                mesh = obs.make_rock_mesh(d, h, rcfg["lumpiness"], rcfg["subdivisions"], rng)
                rad = radius(mesh)
                for _try in range(20):
                    ang = rng.uniform(0, 2 * math.pi)
                    dist = (r.radius + rad) * rng.uniform(0.6, 1.0)
                    x, y = r.x + dist * math.cos(ang), r.y + dist * math.sin(ang)
                    if free(x, y, rad):
                        extra.append(obs.Rock(float(x), float(y),
                                              float(rng.uniform(-math.pi, math.pi)), d, h,
                                              embed=emb,
                                              zone=r.zone, radius=rad, mesh=mesh))
                        break
        return craters, rocks + extra + crates

    gen.sample_obstacles = sample_obstacles
