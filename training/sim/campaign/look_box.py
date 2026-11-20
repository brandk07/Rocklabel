"""Raw returns on one real arena rock: top view, two side views, and height against time.

    python look_box.py ROCK_ID OUT.png
"""
import os, sys
import numpy as np
import mapnet_sim
HERE = os.path.dirname(os.path.abspath(__file__))
RID, OUT = int(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, mapnet_sim.ROCKLABEL); os.chdir(mapnet_sim.ROCKLABEL)
from rocklabel.train.mapnet import train as tr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
lance = tr.load_cloud("LANCE")
r = next(k for k in lance.labels.rocks if k.id == RID)
c = np.asarray(r.center[:2], float)
idx = lance.select(c, 0.7)
p = lance.xyz[idx].astype(np.float64); t = lance.t[idx]
z = p[:, 2] - lance.floor_z
v = np.asarray(r.vertices, float)
print("returns", len(p), "time span", float(t.min()), float(t.max()), "run length", lance.duration)
rng = np.random.default_rng(0)
s = rng.choice(len(p), min(len(p), 150000), replace=False)
fig, ax = plt.subplots(2, 3, figsize=(16, 10))
a = ax[0, 0]; a.scatter(p[s, 0], p[s, 1], c=z[s], s=0.3, cmap="viridis", vmin=-0.05, vmax=0.6); a.plot(*np.r_[v, v[:1]].T, "r", lw=1); a.set_aspect("equal"); a.set_title(f"rock {RID}: top view, colour = height")
a = ax[0, 1]; a.scatter(p[s, 0], z[s], c=t[s], s=0.3, cmap="plasma"); a.set_title("side view (x, height), colour = time"); a.set_aspect("equal")
a = ax[0, 2]; a.scatter(p[s, 1], z[s], c=t[s], s=0.3, cmap="plasma"); a.set_title("side view (y, height), colour = time"); a.set_aspect("equal")
from matplotlib.path import Path
ins = Path(v).contains_points(p[:, :2])
a = ax[1, 0]; a.hist2d(t[ins], z[ins], bins=[120, 70], cmap="magma", norm=matplotlib.colors.LogNorm()); a.set_title("inside outline: height against time (s)")
# early / late top views
for a, (lo, hi), name in ((ax[1, 1], (0, lance.duration / 3), "first third"), (ax[1, 2], (2 * lance.duration / 3, lance.duration), "last third")):
    m = (t >= lo) & (t <= hi); q = np.nonzero(m)[0]; q = q[rng.choice(len(q), min(len(q), 80000), replace=False)] if len(q) else q
    a.scatter(p[q, 0], p[q, 1], c=z[q], s=0.3, cmap="viridis", vmin=-0.05, vmax=0.6); a.plot(*np.r_[v, v[:1]].T, "r", lw=1); a.set_aspect("equal"); a.set_title(f"top view, {name} of run ({m.sum()} returns)")
fig.tight_layout(); fig.savefig(OUT, dpi=70); print("saved", OUT)
for lo, hi in ((0, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 0.7)):
    m = ins & (z >= lo) & (z < hi)
    print(f"inside outline, height {lo:.2f}-{hi:.2f}: {m.sum()} returns")
