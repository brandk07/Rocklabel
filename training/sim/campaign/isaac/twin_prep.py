"""Turn a REAL recording into a run folder the Isaac replay can load.

    ~/Documents/Rocklabel/rocklabel/.venv/bin/python twin_prep.py CLOUD_NAME OUT_DIR

CLOUD_NAME is a real cloud in data-real/ (KSC2) made by real_cloud.py. Writes

  OUT_DIR/env/real/terrain.json + heightfield.f32   the real ground, 2.5 cm cells
  OUT_DIR/raw.npz                                   the real robot path, with heading and tilt
  OUT_DIR/run.json, OUT_DIR/twin.json

The ground is the middle height of the real returns in every cell; walls and
anything that reaches the top of the stored height band are made tall; cells
the lidar never saw are filled from their neighbours. The path is read again
from the recording, because the stacked cloud keeps positions only.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
ROCKLABEL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")
CELL = 0.025
MARGIN = 0.8          # ground kept outside the arena outline, metres
WALL_TOP = 2.0        # how tall walls and the column are made, metres above the floor
BAND_TOP = 0.60       # the stored cloud is cut off this far above the floor
MIN_RETURNS = 20      # a cell with fewer real returns is treated as never seen


def height_map(xyz, floor, lo, hi):
    w = int(np.ceil((hi[0] - lo[0]) / CELL)) + 1
    h = int(np.ceil((hi[1] - lo[1]) / CELL)) + 1
    # vertices sit at lo + k*CELL; a return belongs to its nearest vertex
    c = np.round((xyz[:, 0] - lo[0]) / CELL).astype(np.int64)
    r = np.round((xyz[:, 1] - lo[1]) / CELL).astype(np.int64)
    ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
    ci, z = (r * w + c)[ok], xyz[ok, 2] - floor
    order = np.lexsort((z, ci))
    cs, zs = ci[order], z[order]
    start = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1]
    cnt = np.diff(np.r_[start, len(cs)])
    cells = cs[start]
    def q(f):
        out = np.full(w * h, np.nan, np.float32)
        out[cells] = zs[start + np.minimum((cnt * f).astype(np.int64), cnt - 1)]
        return out.reshape(h, w)
    count = np.zeros(w * h, np.int32); count[cells] = cnt
    return q(0.5), q(0.1), q(0.9), q(0.98), count.reshape(h, w)


def main():
    name, out = sys.argv[1], os.path.abspath(sys.argv[2])
    z = np.load(os.path.join(SIM, "data-real", name + ".npz"))
    xyz, floor = z["xyz"], float(z["floor_z"])
    labels = json.load(open(os.path.join(SIM, "data-real", name + ".labels.json")))
    arena = np.asarray(labels["arena"]["vertices"], float)
    lo, hi = arena.min(0) - MARGIN, arena.max(0) + MARGIN
    q50, q10, q90, q98, count = height_map(xyz, floor, lo, hi)
    seen = count >= MIN_RETURNS
    # Walls and the support column reach the top of the stored band. A lone
    # tall cell in the open is junk (a person, a stale return): only keep tall
    # cells that sit on the arena outline or form a solid block.
    tall = (count >= 4) & (q98 > BAND_TOP - 0.04) & (q90 - q10 > 0.15)
    xs = lo[0] + np.arange(q50.shape[1]) * CELL
    ys = lo[1] + np.arange(q50.shape[0]) * CELL
    gx, gy = np.meshgrid(xs, ys)
    from matplotlib.path import Path
    inside = Path(arena).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(q50.shape)
    core = ndimage.binary_erosion(inside, iterations=int(0.25 / CELL))
    lab, n = ndimage.label(tall & core)
    size = ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1)) if n else np.zeros(0)
    solid = np.isin(lab, 1 + np.flatnonzero(size >= 60))
    junk = tall & core & ~solid
    tall = tall & ~junk
    seen &= ~junk
    ground = np.where(seen, q50, np.nan)
    # holes: nearest seen neighbour, then smoothed so a fill has no steps in it
    idx = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
    filled = ground[tuple(idx)]
    soft = ndimage.gaussian_filter(np.where(tall, np.nanmedian(ground), filled), 2.0)
    ground = np.where(seen & ~tall, ground, soft)
    # single-cell spikes left by thinly seen cells
    ground = ndimage.median_filter(ground, 3)
    ground[tall] = WALL_TOP
    hf = (ground + floor).astype(np.float32)

    env = os.path.join(out, "env", "real")
    os.makedirs(env, exist_ok=True)
    hf.tofile(os.path.join(env, "heightfield.f32"))
    meta = {"heightfield": {"file": "heightfield.f32", "nx": int(hf.shape[1]), "ny": int(hf.shape[0]),
                            "x0": float(lo[0]), "y0": float(lo[1]), "resolution": CELL},
            "bounds": [float(arena[:, 0].min()), float(arena[:, 1].min()),
                       float(arena[:, 0].max()), float(arena[:, 1].max())],
            "arena": arena.tolist(), "floor_z": floor, "rocks": [], "real": name}
    json.dump(meta, open(os.path.join(env, "terrain.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(env, "layers.npz"), seen=seen, tall=tall, count=count,
                        q50=q50, q10=q10, q90=q90)

    if os.path.exists(os.path.join(out, "raw.npz")):
        print(json.dumps({"cells": list(hf.shape), "seen_share": float(seen.mean()), "tall_cells": int(tall.sum()), "junk_tall": int(junk.sum()), "path": "kept"}))
        return
    # ---- the real path, with heading, from the recording -------------------- #
    sys.path.insert(0, ROCKLABEL); os.chdir(ROCKLABEL)
    import rocklabel.config as rc
    import rocklabel.recording.pipeline as rp
    real_load = rc.load_config

    def load_config(path=None):
        cfg = real_load(path)
        cfg.setdefault("level", {})["mode"] = "ground"
        return cfg
    rc.load_config = load_config
    stream = rp.ScanStream(str(z["recording"]), load_config(None), stride=1, progress=False)
    t, Tb, Tl = [], [], []
    for s in stream:
        t.append(float(s.time_s)); Tb.append(np.asarray(s.T_odom_base, float)); Tl.append(np.asarray(s.T_odom_lidar, float))
    t = np.asarray(t) - t[0]; Tb, Tl = np.asarray(Tb), np.asarray(Tl)
    n = min(len(t), len(z["origins"]))
    err = np.linalg.norm(Tl[:n, :3, 3] - z["origins"][:n], axis=1)
    mount = np.linalg.inv(Tb[len(Tb) // 2]) @ Tl[len(Tl) // 2]
    from scipy.spatial.transform import Rotation as Rot
    np.savez_compressed(os.path.join(out, "raw.npz"), pose_t=t,
                        pose=np.c_[Tb[:, :3, 3], Rot.from_matrix(Tb[:, :3, :3]).as_quat()],
                        lidar_pose=np.c_[Tl[:, :3, 3], Rot.from_matrix(Tl[:, :3, :3]).as_quat()],
                        scan_t=t)
    json.dump({"env": env, "seed": 1, "scenario": "real-twin", "duration": float(t[-1]), "t_start": 0.0,
               "events": [], "real": name}, open(os.path.join(out, "run.json"), "w"), indent=1)
    info = {"cells": list(hf.shape), "seen_share": float(seen.mean()), "tall_cells": int(tall.sum()),
            "scans": int(len(t)), "duration_s": float(t[-1]),
            "origin_mismatch_m_max": float(err.max()), "origin_mismatch_m_median": float(np.median(err)),
            "mount_xyz": mount[:3, 3].round(4).tolist(),
            "mount_rpy": Rot.from_matrix(mount[:3, :3]).as_euler("xyz").round(4).tolist(),
            "mount_matrix": mount.round(5).tolist()}
    json.dump(info, open(os.path.join(out, "twin.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
