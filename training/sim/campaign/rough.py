"""Worked-over regolith: the lumps, mounds, ruts and scrapes of a used arena.

Sam's generator makes a gently rolling surface with craters and rock meshes.
The real competition ground is not like that: compacted regolith holds steep
shapes, so it is full of mounds and clods that look a lot like rocks, plus
old track ruts, spoil ridges and shallow scrapes. None of these are rocks, so
they carry no label - they are exactly the "not a rock" examples the network
needs.

``install(level)`` wraps the generator's surface function so every arena it
builds gets these added. Nothing in csm-sim is edited. ``level`` (0-1) scales
how many features there are; ``FEATURES`` lists what the last arena received.
"""
import math

import numpy as np

FEATURES: list = []


def _blob(X, Y, cx, cy, sa, sb, ang, power):
    """Bump of unit height: sa / sb are its half-widths along and across
    ``ang``; power < 1 gives a peaked lump, > 1 a flat-topped one."""
    c, s = math.cos(ang), math.sin(ang)
    u, v = (X - cx) * c + (Y - cy) * s, -(X - cx) * s + (Y - cy) * c
    return np.exp(-((u / sa) ** 2 + (v / sb) ** 2) ** power)


#: No mound, ridge or stacked heap stands taller than this, metres. It was 0.11
#: for every set collected up to the evening of 15 Nov 2026 (drive-rough,
#: mine-rough, the crowd sets, mine-v2, mine-crowd-long); Brandon then asked for
#: about 5 cm, because the smallest half-buried rocks show only 3-6 cm and a
#: bump should not stand taller than a rock.
CAP_M = 0.05


def add_features(grid, cfg, Z, rng, level):
    from csm_sim.terrain.heightfield import fbm, value_noise
    FEATURES.clear()
    X, Y = grid.meshgrid()
    b = cfg["bounds"]
    add = np.zeros_like(Z)
    lump = 1.0 + 0.15 * value_noise(grid.xs, grid.ys, 0.12, rng)   # nothing is perfectly even

    # Hummocks everywhere: the competition ground rises and falls by several
    # centimetres over 30-80 cm, with no flat stretches between features.
    # Height scales with width so the slopes stay drivable.
    wl = rng.uniform(0.3, 0.8)
    # Past level 1 the ground gets busier (more ruts, scrapes, clods, mounds),
    # not hillier: taller hummocks would break the CAP_M rule between dips.
    add += min(level, 1.0) * rng.uniform(0.06, 0.11) * wl * fbm(grid.xs, grid.ys, wl, 2, 0.5, rng)
    start = cfg["zones"].get("start")
    # Soil heaps stay clearly lower than this arena's rocks: at most 60% of a
    # typical rock's height above ground, and never more than 11 cm.
    rk = cfg["rocks"]
    typical_rock = np.mean(rk["height"]) * (1.0 - np.mean(rk["embed"]))
    cap = float(min(0.6 * typical_rock, CAP_M))

    def in_start(cx, cy, r):
        return start is not None and (start[0] - r < cx < start[2] + r
                                      and start[1] - r < cy < start[3] + r)

    def window(cx, cy, r):
        rows, cols = grid.window(cx - r, cy - r, cx + r, cy + r)
        return rows, cols, X[rows, cols], Y[rows, cols]

    # Mounds: 20-75 cm across, 3-16 cm tall. The tall, steep ones are the
    # rock look-alikes.
    for _ in range(int(round(level * rng.uniform(14, 40)))):
        cx, cy = rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3])
        # Soil does not hold a point: every mound is a rounded dome or a
        # flat-topped heap, and its sides stay near the angle a pile of
        # regolith can hold (about 40 degrees).
        power = rng.uniform(1.0, 2.2)
        steep = 0.85 / power ** 0.6          # tallest height per unit half-width
        sa = rng.uniform(0.09, 0.30)
        sb = sa * rng.uniform(0.6, 1.0)
        # Most are low enough to drive over; about a third are tall, rock-like
        # ones the robot has to go round (and which never sit in the start zone).
        tall = rng.random() < 0.3
        if tall:
            sa, sb = max(sa, 0.14), max(sb, 0.11)
        h = min(rng.uniform(0.05, 0.11) if tall else rng.uniform(0.02, 0.05), steep * sb, cap)
        if h > 0.045 and in_start(cx, cy, 1.5 * sa + 0.3):
            continue
        rows, cols, x, y = window(cx, cy, 3 * sa)
        add[rows, cols] += h * _blob(x, y, cx, cy, sa, sb, rng.uniform(0, math.pi),
                                     power) * lump[rows, cols]
        FEATURES.append({"kind": "mound", "x": cx, "y": cy, "radius": 1.5 * sa, "height": h})

    # Clods: clusters of small hard lumps, 4-12 cm across, 1.5-6 cm tall.
    for _ in range(int(round(level * rng.uniform(8, 24)))):
        cx, cy, spread = rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3]), rng.uniform(0.15, 0.6)
        for _k in range(int(rng.integers(5, 30))):
            px, py = cx + rng.normal(0, spread / 2), cy + rng.normal(0, spread / 2)
            s = rng.uniform(0.03, 0.075)
            rows, cols, x, y = window(px, py, 3 * s)
            if x.size:
                add[rows, cols] += s * rng.uniform(0.25, 0.6) * _blob(
                    x, y, px, py, s, s * rng.uniform(0.6, 1.0), rng.uniform(0, math.pi), 1.0)
        FEATURES.append({"kind": "clods", "x": cx, "y": cy, "radius": spread, "height": 0.045})

    # Spoil ridges: long narrow heaps, as left beside an old trench or a dump.
    for _ in range(int(round(level * rng.uniform(3, 10)))):
        cx, cy, ang = rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3]), rng.uniform(0, math.pi)
        length, wid = rng.uniform(0.4, 1.8), rng.uniform(0.06, 0.16)
        h = min(rng.uniform(0.03, 0.11), 0.6 * wid, cap)
        if in_start(cx, cy, length / 2 + 0.3):
            continue
        rows, cols, x, y = window(cx, cy, length)
        add[rows, cols] += h * _blob(x, y, cx, cy, length / 2, wid, ang, 2.0) \
            * np.clip(lump[rows, cols] * 1.2 - 0.2, 0.3, 1.6)
        FEATURES.append({"kind": "ridge", "x": cx, "y": cy, "radius": length / 2, "height": h})

    # Old track ruts: two grooves a track-width apart, with a lip of pushed-up soil.
    for _ in range(int(round(level * rng.uniform(2, 9)))):
        cx, cy, ang = rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3]), rng.uniform(0, math.pi)
        length, depth = rng.uniform(1.0, 3.5), rng.uniform(0.008, 0.035)
        c, s = math.cos(ang), math.sin(ang)
        rows, cols, x, y = window(cx, cy, length / 2 + 0.5)
        u, v = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c
        along = np.clip((length / 2 - np.abs(u)) / 0.15, 0, 1)
        for side in (-0.29, 0.29):
            d = np.abs(v - side)
            add[rows, cols] += along * depth * (-np.exp(-(d / 0.045) ** 4)
                                                + 0.4 * np.exp(-((d - 0.075) / 0.02) ** 2))
        FEATURES.append({"kind": "rut", "x": cx, "y": cy, "radius": length / 2, "height": -depth})

    # Scrapes: broad shallow hollows where soil was taken or settled.
    for _ in range(int(round(level * rng.uniform(1, 5)))):
        cx, cy, sa = rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3]), rng.uniform(0.25, 0.7)
        d = rng.uniform(0.02, 0.06)
        rows, cols, x, y = window(cx, cy, 3 * sa)
        add[rows, cols] -= d * _blob(x, y, cx, cy, sa, sa * rng.uniform(0.5, 1.0),
                                     rng.uniform(0, math.pi), 1.3) * lump[rows, cols]
        FEATURES.append({"kind": "scrape", "x": cx, "y": cy, "radius": 1.5 * sa, "height": -d})

    # Patchy fine roughness: churned-up areas beside smoother ones.
    patch = np.clip(value_noise(grid.xs, grid.ys, rng.uniform(0.6, 1.5), rng), 0, 1)
    add += level * rng.uniform(0.01, 0.03) * patch * value_noise(
        grid.xs, grid.ys, rng.uniform(0.05, 0.12), rng)

    # Features pile on top of each other (a mound on a ridge on a hummock);
    # level off whatever rises past the cap, as a flat-topped heap.
    limit = (1.2 if CAP_M > 0.06 else 1.0) * max(cap, 0.04)
    add = np.where(add > 0, limit * np.tanh(add / limit), add)

    # Take the edge off anything sharper than two grid cells (5 cm).
    for axis in (0, 1):
        add = (np.roll(add, 1, axis) + 2 * add + np.roll(add, -1, axis)) / 4

    # Leave the generator's flat start pad flat, as it does itself.
    keep = np.ones_like(Z)
    blend = max(cfg.get("flat_blend", 0.3), 1e-6)
    for r in cfg.get("flat", []):
        dx = np.maximum(np.maximum(r[0] - X, X - r[2]), 0.0)
        dy = np.maximum(np.maximum(r[1] - Y, Y - r[3]), 0.0)
        t = np.clip(1.0 - np.hypot(dx, dy) / blend, 0.0, 1.0)
        keep *= 1.0 - t * t * (3.0 - 2.0 * t)
    return Z + add * keep


def install(level: float):
    """Make every arena generated from now on in this process rough."""
    import csm_sim.terrain.generator as gen
    original = getattr(gen, "_smooth_base_surface", gen.base_surface)
    gen._smooth_base_surface = original

    def base_surface(grid, cfg, rng):
        return add_features(grid, cfg, original(grid, cfg, rng), rng, level)

    gen.base_surface = base_surface
