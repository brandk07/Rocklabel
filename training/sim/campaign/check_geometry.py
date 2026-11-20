"""Self-check: with no position error added, does the fused sim map land on
the simulator's true ground? Prints the height error over clear ground and
saves a picture of the map with its generated labels."""
import sys
import numpy as np
import fuse
from fuse import poc

run = fuse.Run(sys.argv[1])
zero = {k: 0.0 for k in fuse.NOISE} | {"tau": 20.0}
xyz, counts = run.cloud(noise=zero)
xyz = xyz[counts >= 2]
hf, zt = run.hf, run.surface(1e9)
j = np.round((xyz[:, 1] - hf["y0"]) / hf["resolution"]).astype(int)
i = np.round((xyz[:, 0] - hf["x0"]) / hf["resolution"]).astype(int)
ok = (j >= 0) & (j < hf["ny"]) & (i >= 0) & (i < hf["nx"])
err = xyz[ok, 2] - zt[j[ok], i[ok]]
near = np.abs(err) < 0.05          # leave out rocks and walls
print(f"voxels {ok.sum()}, on the ground {near.mean():.0%}; height error there: "
      f"mean {err[near].mean()*100:.2f} cm, spread {err[near].std()*100:.2f} cm")
t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
name = run.make_map(t0=t0, force=True)
m = poc.Map(name)
print(m.summary())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ext = [m.x0, m.x0 + m.w * poc.CELL_M, m.y0, m.y0 + m.h * poc.CELL_M]
fig, axs = plt.subplots(1, 3, figsize=(24, 7))
for ax, (ch, title, kw) in zip(axs, [(3, "height above local ground (+-15 cm)", dict(cmap="RdBu_r", vmin=-1.5, vmax=1.5)),
                                    (5, "height spread in cell (0-10 cm)", dict(cmap="magma", vmin=0, vmax=1.0)),
                                    (1, "returns per cell", dict(cmap="viridis", vmin=0, vmax=1))]):
    ax.imshow(np.where(m.seen, m.x[ch], np.nan), origin="lower", extent=ext, **kw)
    ax.set_title(f"{m.name}: {title}")
    ax.set_facecolor("#333")
    for kind, col in (("rock", "red"), ("crater", "deepskyblue"), ("trench", "magenta")):
        for lab in m.labels.labels_of(kind):
            v = poc._outline(lab); v = np.r_[v, v[:1]]
            ax.plot(v[:, 0], v[:, 1], color=col, lw=1.2)
plt.tight_layout()
out = sys.argv[1].rstrip("/") + "/map.png"
plt.savefig(out, dpi=55)
print(out)
