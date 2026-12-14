"""Add made-up rocks and craters to a real-ground twin.

    ~/Documents/Rocklabel/rocklabel/.venv/bin/python twin_dress.py SRC_RUN OUT_RUN [--seed 1] [--rocks 8] [--craters 2]

SRC_RUN is a folder from twin_prep.py (real ground + real robot path). The new
folder has the same ground and path with sharp-edged rocks set into the ground
and lopsided rimless pits cut out of it, only where the real robot never drove
and nothing real already stands. OUT_RUN/labels.json holds the real run's rock
outlines plus the new ones; OUT_RUN/objects.json lists everything added.
"""
from __future__ import annotations
import argparse, json, os, shutil
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
BODY = ((-0.80, 1.15), (-0.50, 0.50))          # the robot's outline in its own frame, metres


def yaw_of(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


VIEW_BIN_S = 30.0
SWEEP_BIN_S = 15.0


def swept_bins(src, raw, gx, gy):
    """The ground under the robot's body in each 15 s of the real run (kept in SRC/swept_bins.npy)."""
    path = os.path.join(src, "swept_bins.npy")
    if os.path.exists(path):
        return np.load(path)
    t = raw["pose_t"]
    out = np.zeros((int(np.ceil(t[-1] / SWEEP_BIN_S)) + 1,) + gx.shape, bool)
    for i in range(0, len(t), 4):
        p = raw["pose"][i]
        c, s = np.cos(yaw_of(p[3:])), np.sin(yaw_of(p[3:]))
        dx, dy = gx - p[0], gy - p[1]
        bx, by = c * dx + s * dy, -s * dx + c * dy
        out[int(t[i] // SWEEP_BIN_S)] |= (bx > BODY[0][0]) & (bx < BODY[0][1]) & (by > BODY[1][0]) & (by < BODY[1][1])
    np.save(path, out)
    return out


def view_counts(src, meta, shape):
    """Real lidar returns per ground cell per 30 s of the real run (kept in SRC/view_counts.npy)."""
    path = os.path.join(src, "view_counts.npy")
    if os.path.exists(path):
        return np.load(path)
    hf = meta["heightfield"]; res = hf["resolution"]
    d = np.load(os.path.join(SIM, "data-real", meta["real"] + ".npz"))
    xyz, t = d["xyz"], d["t"]
    c = np.round((xyz[:, 0] - hf["x0"]) / res).astype(np.int64)
    r = np.round((xyz[:, 1] - hf["y0"]) / res).astype(np.int64)
    b = (t // VIEW_BIN_S).astype(np.int64)
    nb = int(b.max()) + 1
    ok = (c >= 0) & (c < shape[1]) & (r >= 0) & (r < shape[0]) & (xyz[:, 2] < float(d["floor_z"]) + 0.6)
    flat = (r[ok] * shape[1] + c[ok]) * nb + b[ok]
    out = np.bincount(flat, minlength=shape[0] * shape[1] * nb).reshape(shape[0], shape[1], nb)
    out = np.minimum(out, 65535).astype(np.uint16)
    np.save(path, out)
    return out


def rock_mesh(rng, length, width, height):
    """A flat-faced rock: the hull of a few points scattered in a box."""
    for _ in range(50):
        n = int(rng.integers(9, 16))
        p = rng.uniform(-1, 1, (n, 3))
        p[:, 2] = np.abs(p[:, 2]) * 2 - 1
        # slabs: most of the points near the top and bottom faces
        p[: n // 2, 2] = np.sign(rng.uniform(-1, 1, n // 2)) * rng.uniform(0.6, 1.0, n // 2)
        v = p * np.array([length / 2, width / 2, height / 2])
        hull = ConvexHull(v)
        if hull.volume > 0.3 * length * width * height:
            break
    used = np.unique(hull.simplices)
    remap = -np.ones(len(v), int); remap[used] = np.arange(len(used))
    v, f = v[used], remap[hull.simplices]
    # make every face point outward
    c = v.mean(0)
    for i, tri in enumerate(f):
        a, b, d = v[tri]
        if np.dot(np.cross(b - a, d - a), a - c) < 0:
            f[i] = tri[::-1]
    return v, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rocks", type=int, default=8)
    ap.add_argument("--craters", type=int, default=2)
    ap.add_argument("--t0", type=float, default=0.0, help="start of the stretch of the real run to replay, seconds")
    ap.add_argument("--t1", type=float, default=None, help="end of it; objects only avoid where the robot drives in this stretch")
    ap.add_argument("--trenches", type=int, default=0)
    ap.add_argument("--window", type=float, default=None,
                    help="pick a stretch this many seconds long at random (from the seed) instead of --t0/--t1, "
                         "and pick the numbers of rocks, pits and trenches at random too")
    ap.add_argument("--min-count", type=int, default=100,
                    help="ground the real lidar hit less often than this over the whole run is marked as a guess (ignore.npz)")
    ap.add_argument("--min-view", type=int, default=20,
                    help="... and where the 10 cm around it got at least this many real returns during the replayed stretch, so the new things are in view")
    a = ap.parse_args()
    src, out = os.path.abspath(a.src), os.path.abspath(a.out)
    rng = np.random.default_rng(a.seed)
    info = json.load(open(os.path.join(src, "run.json")))
    env0 = info["env"]
    meta = json.load(open(os.path.join(env0, "terrain.json")))
    hf = meta["heightfield"]; res = hf["resolution"]
    z = np.fromfile(os.path.join(env0, hf["file"]), np.float32).reshape(hf["ny"], hf["nx"]).copy()
    layers = np.load(os.path.join(env0, "layers.npz"))
    raw = np.load(os.path.join(src, "raw.npz"))
    labels = json.load(open(os.path.join(SIM, "data-real", meta["real"] + ".labels.json")))
    xs = hf["x0"] + np.arange(hf["nx"]) * res
    ys = hf["y0"] + np.arange(hf["ny"]) * res
    gx, gy = np.meshgrid(xs, ys)
    cxy = np.c_[gx.ravel(), gy.ravel()]
    shape = z.shape

    # ---- where something may be added ------------------------------------- #
    arena = Path(np.asarray(meta["arena"])).contains_points(cxy).reshape(shape)
    inner = ndimage.binary_erosion(arena, iterations=int(0.30 / res))
    taken = layers["tall"].copy()
    for r in labels["rocks"]:
        taken |= Path(np.asarray(r["vertices"])).contains_points(cxy).reshape(shape)
    taken = ndimage.binary_dilation(taken, iterations=int(0.20 / res))
    solid = layers["seen"] & (layers["count"] >= a.min_count)      # ground that is measured well, not guessed
    views = view_counts(src, meta, shape)                          # real returns per cell per 30 s
    sweeps = swept_bins(src, raw, gx, gy)                          # where the robot's body was, per 15 s

    def room_for(t0, t1):
        swept = sweeps[int(t0 // SWEEP_BIN_S):int(np.ceil(t1 / SWEEP_BIN_S))].any(0)
        swept = ndimage.binary_dilation(swept, iterations=int(0.10 / res))
        b0, b1 = int(t0 // VIEW_BIN_S), int(np.ceil(t1 / VIEW_BIN_S))
        # in view: at least min_view real returns in the 10 cm around the cell during the stretch
        near = ndimage.uniform_filter(views[:, :, b0:b1].sum(-1).astype(np.float32), size=4) * 16
        return swept, inner & ~swept & ~taken & layers["seen"] & (near >= a.min_view)

    t_end = float(raw["pose_t"][-1])
    if a.window:
        # Every stretch of 150 to 300 s is scored by how much ground has room for a
        # 45 cm thing; the stretch is drawn at random, roomier ones more often.
        cands, score = [], []
        for length in (150.0, 200.0, 250.0, 300.0):
            for t0 in np.arange(0.0, t_end - length, SWEEP_BIN_S):
                _, f = room_for(t0, t0 + length)
                cands.append((float(t0), float(t0 + length)))
                score.append(float((ndimage.distance_transform_edt(f) * res >= 0.22).sum()) / arena.sum())
        score = np.asarray(score); score[score < 0.25 * score.max()] = 0
        a.t0, t1 = cands[rng.choice(len(cands), p=score / score.sum())]
        swept, free = room_for(a.t0, t1)
        a.rocks = int(rng.integers(6, 13)); a.craters = int(rng.integers(1, 4)); a.trenches = int(rng.integers(0, 2))
    else:
        t1 = t_end if a.t1 is None else a.t1
        swept, free = room_for(a.t0, t1)
    free0 = free.copy()

    def place(radius):
        room = ndimage.distance_transform_edt(free) * res
        ok = np.argwhere(room >= radius)
        if len(ok) == 0:
            return None
        r, c = ok[rng.integers(len(ok))]
        return r, c

    def block(r, c, radius):
        free[np.hypot(gx - xs[c], gy - ys[r]) < radius + 0.20] = False

    env = os.path.join(out, "env", "real")
    os.makedirs(os.path.join(env, "rocks"), exist_ok=True)
    added, rocks_meta = [], []
    rock_labels = [dict(r) for r in labels["rocks"]]
    next_id = max([int(r["id"]) for r in rock_labels if str(r["id"]).isdigit()] + [0]) + 100

    # ---- rocks ------------------------------------------------------------- #
    for k in range(a.rocks):
        length = float(rng.uniform(0.25, 0.65)); width = float(length * rng.uniform(0.55, 1.0))
        height = float(np.clip(rng.lognormal(np.log(0.20), 0.4), 0.10, 0.50))
        spot = place(length / 2)
        if spot is None:
            break
        r, c = spot
        v, f = rock_mesh(rng, length, width, height)
        tilt = np.radians(rng.uniform(-12, 12, 2)); yaw = float(rng.uniform(0, 2 * np.pi))
        cr, sr, cp, sp = np.cos(tilt[0]), np.sin(tilt[0]), np.cos(tilt[1]), np.sin(tilt[1])
        Rt = np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])
        v = v @ Rt.T
        foot = np.hypot(gx - xs[c], gy - ys[r]) < length / 2
        g = float(np.median(z[foot]))
        sink = float(rng.uniform(0.10, 0.35)) * height
        zc = g - v[:, 2].min() - sink
        name = f"rocks/rock_{k:02d}.obj"
        with open(os.path.join(env, name), "w") as fh:
            for p in v:
                fh.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
            for t in f:
                fh.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
        rocks_meta.append({"x": float(xs[c]), "y": float(ys[r]), "z": zc, "yaw": yaw, "mesh": name})
        cy_, sy_ = np.cos(yaw), np.sin(yaw)
        w = v @ np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1]]).T + np.array([xs[c], ys[r], zc])
        # the outline is the part that stands above the ground: cut the hull's
        # edges at ground height + 1 cm and take the outline of what is above
        cut = g + 0.01
        up = [p for p in w if p[2] >= cut]
        for i, j in {tuple(sorted(e)) for t in f for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}:
            if (w[i, 2] - cut) * (w[j, 2] - cut) < 0:
                s = (cut - w[i, 2]) / (w[j, 2] - w[i, 2])
                up.append(w[i] + s * (w[j] - w[i]))
        up = np.asarray(up)
        poly = up[ConvexHull(up[:, :2]).vertices, :2]
        top = float(w[:, 2].max())
        cen = poly.mean(0)
        rock_labels.append({"id": next_id + k, "shape": "polygon",
                            "center": [float(cen[0]), float(cen[1]), (g + top) / 2],
                            "radius": float(np.abs(poly - cen).max()), "vertices": poly.round(4).tolist(),
                            "z_range": [round(g - 0.03, 4), round(top + 0.02, 4)],
                            "height_m": round(top - g, 3), "synthetic": True})
        added.append({"kind": "rock", "id": next_id + k, "center": [float(xs[c]), float(ys[r])],
                      "length_m": length, "width_m": width, "height_above_ground_m": top - g})
        block(r, c, length / 2)

    # ---- trenches: a dug channel, sometimes bent, with a low spoil ridge ---- #
    for k in range(a.trenches):
        length = float(rng.uniform(0.8, 2.0)); wid = float(rng.uniform(0.25, 0.45)); depth = float(rng.uniform(0.06, 0.18))
        for _ in range(60):
            spot = place(wid / 2 + 0.05)
            if spot is None:
                break
            r, c = spot
            ang = rng.uniform(0, np.pi); bend = rng.uniform(-0.25, 0.25) / (length / 2) ** 2
            dx, dy = gx - xs[c], gy - ys[r]
            u = np.cos(ang) * dx + np.sin(ang) * dy
            v = -np.sin(ang) * dx + np.cos(ang) * dy - bend * u ** 2
            d = np.hypot(np.maximum(np.abs(u) - length / 2, 0), v) / (wid / 2)
            if free[d < 1].mean() > 0.97:
                break
        else:
            continue
        if spot is None:
            break
        z -= (depth * np.clip(1 - d ** 3, 0, 1)).astype(np.float32)
        ridge = float(rng.uniform(0.0, 0.04))
        z += (ridge * np.exp(-((d - 1.4) / 0.3) ** 2) * (v > 0) * (d >= 1)).astype(np.float32)
        pts = np.c_[gx[d < 1], gy[d < 1]]
        added.append({"kind": "trench", "center": [float(xs[c]), float(ys[r])], "length_m": length + wid,
                      "width_m": wid, "depth_m": depth, "angle_rad": float(ang), "ridge_m": ridge,
                      "vertices": pts[ConvexHull(pts).vertices].round(4).tolist()})
        free[d < 1.9 + 0.2 / (wid / 2)] = False

    # ---- craters: lopsided pits with no rim ------------------------------- #
    for k in range(a.craters):
        rad = float(rng.uniform(0.22, 0.45)); depth = float(rng.uniform(0.07, 0.20))
        spot = place(rad)
        if spot is None:
            break
        r, c = spot
        ang = rng.uniform(0, np.pi); squash = rng.uniform(0.65, 1.0)
        dx, dy = gx - xs[c], gy - ys[r]
        u, v = np.cos(ang) * dx + np.sin(ang) * dy, (-np.sin(ang) * dx + np.cos(ang) * dy) / squash
        # deepest point pushed off-centre; edge wobbles
        off = rng.uniform(0.15, 0.45) * rad
        th = np.arctan2(v, u)
        edge = rad * (1 + 0.12 * np.sin(3 * th + rng.uniform(0, 6.28)) + 0.07 * np.sin(5 * th + rng.uniform(0, 6.28)))
        d = np.hypot(u - off * (1 - np.clip(np.hypot(u, v) / edge, 0, 1)), v) / edge
        pit = np.where(d < 1, np.cos(np.clip(d, 0, 1) * np.pi / 2) ** 1.5, 0.0)
        z -= (depth * pit).astype(np.float32)
        ring = pit > 0.05
        cs = ndimage.binary_dilation(ring, iterations=1) & ~ndimage.binary_erosion(ring, iterations=1)
        pts = np.c_[gx[cs], gy[cs]]
        hull = pts[ConvexHull(pts).vertices]
        added.append({"kind": "crater", "center": [float(xs[c]), float(ys[r])], "radius_m": rad,
                      "depth_m": depth, "vertices": hull.round(4).tolist()})
        block(r, c, rad)

    z.tofile(os.path.join(env, hf["file"]))
    shutil.copyfile(os.path.join(env0, "layers.npz"), os.path.join(env, "layers.npz"))
    meta["rocks"] = rocks_meta
    json.dump(meta, open(os.path.join(env, "terrain.json"), "w"), indent=1)
    if not os.path.lexists(os.path.join(out, "raw.npz")):
        os.symlink(os.path.join(src, "raw.npz"), os.path.join(out, "raw.npz"))
    info.update({"env": env, "seed": a.seed, "scenario": "real-twin-dressed", "t0": a.t0, "t1": t1})
    json.dump(info, open(os.path.join(out, "run.json"), "w"), indent=1)
    lab = dict(labels); lab["rocks"] = rock_labels
    json.dump(lab, open(os.path.join(out, "labels.json"), "w"), indent=1)
    share = float(free0.sum() / max(arena.sum(), 1))
    json.dump({"added": added, "free_share_of_arena": share, "t0": a.t0, "t1": t1},
              open(os.path.join(out, "objects.json"), "w"), indent=1)
    np.save(os.path.join(out, "swept.npy"), swept)
    # Where the copied ground is a guess (the real lidar barely saw it): training must not learn from it.
    # (The made-up rocks themselves and 10 cm around them stay in.)
    guess = arena & ~solid & ~layers["tall"]
    for r in rock_labels:
        if r.get("synthetic"):
            v = np.asarray(r["vertices"])
            guess &= ~ndimage.binary_dilation(Path(v).contains_points(cxy).reshape(shape), iterations=int(0.10 / res))
    np.savez_compressed(os.path.join(out, "ignore.npz"), guess=guess, x0=hf["x0"], y0=hf["y0"], res=res)
    print(json.dumps({"t0": round(a.t0, 1), "t1": round(t1, 1),
                      "rocks_added": sum(o["kind"] == "rock" for o in added),
                      "craters_added": sum(o["kind"] == "crater" for o in added),
                      "trenches_added": sum(o["kind"] == "trench" for o in added),
                      "free_share_of_arena": round(share, 3)}))


if __name__ == "__main__":
    main()
