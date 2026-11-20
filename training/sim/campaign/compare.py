"""Sim map against the real competition map, channel by channel.

    python compare.py runs/mine-s2 [t0] [key=value ...]   # noise overrides

Prints the same statistics for both and saves compare.png in the run folder.
"""
import sys
import numpy as np
import fuse
from fuse import poc

args = sys.argv[2:]
t0 = float(args.pop(0)) if args and "=" not in args[0] else 0.0
noise = dict(fuse.NOISE)
for a in args:
    k, v = a.split("=")
    noise[k] = float(v)
run = fuse.Run(sys.argv[1])
sim = poc.Map(run.make_map(tag="cmp", t0=t0, noise=noise, force=True))
real = poc.Map("ksc")
for m in (real, sim):
    print(m.summary())
    for k, v in fuse.channel_stats(m).items():
        print(f"  {k:6s} hits {v['hits']}  low {v['low_cm']}  mid {v['mid_cm']}  high {v['high_cm']}  spread {v['spread_cm']}")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(2, 3, figsize=(24, 13))
for row, m in zip(axs, (real, sim)):
    ext = [m.x0, m.x0 + m.w * poc.CELL_M, m.y0, m.y0 + m.h * poc.CELL_M]
    for ax, (ch, title, kw) in zip(row, [
            (3, "height above local ground (+-15 cm)", dict(cmap="RdBu_r", vmin=-1.5, vmax=1.5)),
            (5, "height spread in cell (0-15 cm)", dict(cmap="magma", vmin=0, vmax=1.5)),
            (1, "returns per cell", dict(cmap="viridis", vmin=0, vmax=1))]):
        ax.imshow(np.where(m.seen, m.x[ch], np.nan), origin="lower", extent=ext, **kw)
        ax.set_title(f"{'REAL' if m is real else 'SIM'} {m.name}: {title}")
        ax.set_facecolor("#333")
        for kind, col in (("rock", "red"), ("crater", "deepskyblue"), ("trench", "magenta")):
            for lab in m.labels.labels_of(kind):
                v = poc._outline(lab); v = np.r_[v, v[:1]]
                ax.plot(v[:, 0], v[:, 1], color=col, lw=1.0)
plt.tight_layout()
out = sys.argv[1].rstrip("/") + "/compare.png"
plt.savefig(out, dpi=50)
print(out)
