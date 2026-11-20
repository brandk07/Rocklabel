"""How vertically smeared rocks and ground are, real against sim, per 2.5 cm cell.

    python smear.py SET [SET ...]     (real arena numbers come from experiments/look/arena-rocks.npz)

For the inner part of each rock: spread (q90-q10 of the returns' heights in a
cell) and the rock's top (rel_max); for clear ground 30-60 cm outside rocks:
spread. Sim rocks are thin shells if spread/top is small.
"""
import glob, json, os, sys
import numpy as np
import mapnet_sim
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, mapnet_sim.ROCKLABEL); os.chdir(mapnet_sim.ROCKLABEL)
from matplotlib.path import Path
from rocklabel.train.mapnet import grade as G
from rocklabel.train.mapnet.clouds import Cloud
from rocklabel.train.mapnet.grid import channels, features
CH = list(channels("profile"))
I = {k: CH.index(k) for k in ("observed", "rel_q10", "rel_q50", "rel_q90", "rel_max", "spread")}


def one(x, ext, v):
    _, H, W = x.shape
    X, Y = np.meshgrid(np.linspace(ext[0], ext[1], W), np.linspace(ext[2], ext[3], H))
    P = np.c_[X.ravel(), Y.ravel()]; c = v.mean(0)
    inner = Path(c + (v - c) * 0.6).contains_points(P).reshape(H, W) & (x[I["observed"]] > 0.5)
    ring = (Path(c + (v - c) * 2.2).contains_points(P) & ~Path(c + (v - c) * 1.6).contains_points(P)).reshape(H, W) & (x[I["observed"]] > 0.5)
    if inner.sum() < 8 or ring.sum() < 8:
        return None
    top = float(np.percentile(x[I["rel_max"]][inner], 90)) / 10
    return (top, float(np.median(x[I["spread"]][inner])) / 10, float(np.median(x[I["rel_q50"]][inner])) / 10,
            float(np.median(x[I["rel_q10"]][inner])) / 10, float(np.median(x[I["spread"]][ring])) / 10)


def show(name, rows):
    a = np.array([r for r in rows if r is not None and 0.12 <= r[0] <= 0.45])
    if not len(a):
        print(name, "none"); return
    print(f"{name:22s} rocks {len(a):3d} (12-45 cm tall) | top {np.median(a[:,0]):.2f} | in-cell spread on rock {np.median(a[:,1]):.3f} "
          f"(= {np.median(a[:,1]/a[:,0]):.2f} of top) | cell median height {np.median(a[:,2]/a[:,0]):.2f} of top | "
          f"cell low end {np.median(a[:,3]/a[:,0]):.2f} of top | spread on nearby ground {np.median(a[:,4]):.3f}", flush=True)


z = np.load(os.path.join(HERE, "experiments", "look", "arena-rocks.npz"))
show("REAL arena", [one(z[f"rock{i}_x"].astype(np.float32), z[f"rock{i}_ext"], z[f"rock{i}_outline"]) for i in (1, 3, 5, 6, 7, 8, 9, 10, 11, 12)])
for st in sys.argv[1:]:
    rows = []
    if st == "VB":
        from rocklabel.train.mapnet import train as tr
        clouds = [tr.load_cloud(n) for n in tr.VB_RUNS]
    else:
        clouds = [Cloud(p) for p in sorted(glob.glob(os.path.join(HERE, "data", st, "*", "mapnet-v2", "cloud.npz")))[:8]]
    for cl in clouds:
        g = G.map_grid(cl); x, _ = features(g, "profile"); xs, ys = g.cell_centers()
        for r in cl.labels.rocks:
            v = np.asarray(r.vertices, float) if getattr(r, "vertices", None) is not None else None
            if v is None or len(v) < 3:
                continue
            cx, cy = v.mean(0)
            c0, c1 = np.searchsorted(xs, [cx - 1, cx + 1]); r0, r1 = np.searchsorted(ys, [cy - 1, cy + 1])
            if c1 - c0 < 20 or r1 - r0 < 20:
                continue
            rows.append(one(x[:, r0:r1, c0:c1], [xs[c0], xs[c1 - 1], ys[r0], ys[r1 - 1]], v))
    show(("REAL volleyball" if st == "VB" else "SIM " + st), rows)
