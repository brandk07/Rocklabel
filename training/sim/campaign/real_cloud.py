"""Stack a real robot recording for the map model in a LEVELLED frame, and move
a label file drawn in the recording's own (tilted) frame into it.

    python real_cloud.py RECORDING.mcap LABELS.json OUT_NAME

Writes data-real/OUT_NAME.npz (cloud), data-real/OUT_NAME.labels.json (labels in
the cloud's frame, rock height ranges re-measured from the returns) and
data-real/OUT_NAME.png (height map with the outlines, to check by eye).
Run with the Rocklabel Python, memory-capped.

Why: `rocklabel label` on a Lance bag does not level, so its labels sit in
Lance's odom frame, which is tilted about 2 degrees. The map model keeps a
fixed height band about one floor height, so a tilted cloud loses its floor at
one end of the arena.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROCKLABEL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")


def main():
    recording, labels_in, name = sys.argv[1:4]
    recording, labels_in = os.path.abspath(recording), os.path.abspath(labels_in)
    out_dir = os.path.join(HERE, "data-real")
    os.makedirs(out_dir, exist_ok=True)
    cloud_path = os.path.join(out_dir, name + ".npz")
    sys.path.insert(0, ROCKLABEL)
    os.chdir(ROCKLABEL)
    import rocklabel.config as rc
    import rocklabel.recording.pipeline as rp
    from rocklabel.train.mapnet import clouds as C

    # Force a ground-plane levelling fit and keep hold of the fitted rotation.
    real_load, real_stream, kept = rc.load_config, rp.ScanStream, {}

    def load_config(path=None):
        cfg = real_load(path)
        cfg.setdefault("level", {})["mode"] = "ground"
        return cfg

    def stream(*a, **k):
        s = real_stream(*a, **k)
        kept["solution"] = getattr(s, "solution", None)
        return s

    rc.load_config, rp.ScanStream = load_config, stream
    if not os.path.exists(cloud_path) or "--force" in sys.argv:
        C.dump_cloud(recording, None, cloud_path)
        sol = kept["solution"]
        if sol is None:
            raise SystemExit("levelling fit failed; cloud is in the raw frame")
        np.save(os.path.join(out_dir, name + ".rotation.npy"), np.asarray(sol.rotation, float))
    R = np.load(os.path.join(out_dir, name + ".rotation.npy"))

    z = np.load(cloud_path)
    xyz, floor = z["xyz"], float(z["floor_z"])
    lab = json.load(open(labels_in))
    from matplotlib.path import Path
    rocks = []
    for r in lab["rocks"]:
        v = np.asarray(r["vertices"], float)
        z0 = float(r["z_range"][0])
        v3 = np.c_[v, np.full(len(v), z0)] @ R.T               # odom -> levelled
        poly = v3[:, :2]
        lo, hi = poly.min(0) - 0.4, poly.max(0) + 0.4
        near = xyz[(xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0])
                   & (xyz[:, 1] >= lo[1]) & (xyz[:, 1] <= hi[1])]
        inside = Path(poly).contains_points(near[:, :2])
        ring = ~Path(poly).contains_points(near[:, :2], radius=0.12) & ~inside
        ground = float(np.median(near[ring, 2])) if ring.sum() > 50 else floor
        top = float(np.percentile(near[inside, 2], 99.5)) if inside.sum() > 20 else ground + 0.3
        c = poly.mean(0)
        rocks.append({"id": r["id"], "shape": "polygon",
                      "center": [float(c[0]), float(c[1]), (ground + top) / 2],
                      "radius": float(np.abs(poly - c).max()),
                      "vertices": poly.round(4).tolist(),
                      "z_range": [round(ground - 0.03, 4), round(top + 0.02, 4)],
                      "height_m": round(top - ground, 3),
                      "returns": int(inside.sum())})
    out = {"schema_version": 5, "mcap_file": os.path.basename(recording),
           "run_id": name, "odom_frame": "levelled", "intensity_available": True,
           "accumulator_voxel_m": 0.03, "rocks": rocks}
    arena_file = os.path.join(out_dir, name + ".arena.json")
    if os.path.exists(arena_file):
        out["arena"] = json.load(open(arena_file))
    lab_out = os.path.join(out_dir, name + ".labels.json")
    json.dump(out, open(lab_out, "w"), indent=1)

    # Picture: height above the floor with the outlines.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cell = 0.025
    x0, y0 = xyz[:, :2].min(0)
    w = int((xyz[:, 0].max() - x0) / cell) + 1
    h = int((xyz[:, 1].max() - y0) / cell) + 1
    ci = ((xyz[:, 1] - y0) / cell).astype(np.int64) * w + ((xyz[:, 0] - x0) / cell).astype(np.int64)
    order = np.argsort(ci, kind="stable")
    cs, zs = ci[order], xyz[order, 2] - floor
    start = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1]
    cnt = np.diff(np.r_[start, len(cs)])
    med = np.full(w * h, np.nan, np.float32)
    # median per cell without a python loop: sort by (cell, z) and pick the middle
    o2 = np.lexsort((zs, cs))
    med[cs[start]] = zs[o2][start + cnt // 2]
    fig, ax = plt.subplots(figsize=(15, 12))
    im = ax.imshow(med.reshape(h, w), origin="lower", cmap="gray", vmin=-0.08, vmax=0.35,
                   extent=[x0, x0 + w * cell, y0, y0 + h * cell])
    for r in rocks:
        v = np.asarray(r["vertices"]); v = np.vstack([v, v[:1]])
        ax.plot(v[:, 0], v[:, 1], color="cyan", lw=1.2)
        ax.annotate(f"{r['id']} ({r['height_m'] * 100:.0f} cm)", r["center"][:2], color="magenta",
                    fontsize=9)
    if "arena" in out:
        a = np.asarray(out["arena"]["vertices"]); a = np.vstack([a, a[:1]])
        ax.plot(a[:, 0], a[:, 1], color="yellow", lw=1)
    b = z["bases"]
    ax.plot(b[::20, 0], b[::20, 1], color="orange", lw=0.5, alpha=0.6)
    ax.set_aspect("equal"); ax.grid(alpha=0.25)
    ax.set_xticks(np.arange(np.floor(x0), x0 + w * cell, 0.5))
    ax.set_yticks(np.arange(np.floor(y0), y0 + h * cell, 0.5))
    fig.colorbar(im, shrink=0.6, label="median height above floor (m)")
    ax.set_title(f"{name}: levelled map, labels (cyan), robot path (orange)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, name + ".png"), dpi=80)
    print(f"cloud {cloud_path}: {len(xyz):,} returns, floor {floor:+.3f}, "
          f"duration {float(z['scan_t'][-1]):.0f}s")
    for r in rocks:
        print(f"  rock {r['id']:>2}: height {r['height_m'] * 100:5.1f} cm, returns {r['returns']:,}")


if __name__ == "__main__":
    main()
