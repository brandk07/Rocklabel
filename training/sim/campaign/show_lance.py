"""Picture of a three-kind model's output on the real competition arena.

    python show_lance.py ARM          (name under experiments/mapnet3)

Four panels: the map's height above local ground, then rock / crater / trench
probability, each with the hand labels drawn on top (rock and crater labels
are trusted; the trench labels are not).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import mapnet3
import mapnet_sim

HERE = os.path.dirname(os.path.abspath(__file__))
arm = sys.argv[1]
sys.path.insert(0, mapnet_sim.ROCKLABEL)
os.chdir(mapnet_sim.ROCKLABEL)
from rocklabel.train.mapnet import grade as G  # noqa: E402
from rocklabel.train.mapnet import train as tr  # noqa: E402
from rocklabel.train.mapnet.gpu import features_from_grid  # noqa: E402
from rocklabel.train.mapnet.grid import channels  # noqa: E402
from rocklabel.train.mapnet.model import build  # noqa: E402

dev = torch.device("cuda")
out = os.path.join(HERE, "experiments", "mapnet3", arm)
ck = torch.load(os.path.join(out, "final.pt"), map_location=dev)
model = build(len(ck["channels"]), ck["arch"])
model.head = torch.nn.Conv2d(model.head.in_channels, len(ck["kinds"]), 1)
model.load_state_dict(ck["model"])
model = model.to(dev).eval()
lance = tr.load_cloud("LANCE")
grid = G.map_grid(lance)
x, valid, _ = features_from_grid(grid, dev, "profile")
CH = channels("profile")
height = (x[0, CH.index("rel_q90")] * 10).cpu().numpy()        # cm above local ground
x[:, ck["drop"]] = 0
with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
    prob = torch.sigmoid(model(x).float())[0].cpu().numpy()
ksc = json.load(open(mapnet3.KSC_LABELS))
arena = np.asarray(ksc["arena"]["vertices"], float)
ext = [grid.x0, grid.x0 + grid.w * grid.cell, grid.y0, grid.y0 + grid.h * grid.cell]
fig, axes = plt.subplots(2, 2, figsize=(17, 12))
panels = [("height above local ground (cm)", np.where(valid, height, np.nan), "gray", -5, 30)]
for k, kind in enumerate(mapnet3.KINDS):
    panels.append((f"{kind} probability", np.where(valid, prob[k], np.nan), "magma", 0, 1))
for ax, (title, img, cmap, lo, hi) in zip(axes.ravel(), panels):
    im = ax.imshow(img, origin="lower", extent=ext, cmap=cmap, vmin=lo, vmax=hi)
    fig.colorbar(im, ax=ax, shrink=0.8)
    for kind, colour in (("rock", "cyan"), ("crater", "lime"), ("trench", "orange")):
        if title.startswith("height") or title.startswith(kind):
            for o in mapnet3.objects(ksc, kind):
                v = np.r_[o.vertices, o.vertices[:1]]
                ax.plot(v[:, 0], v[:, 1], color=colour, lw=1.2,
                        ls="--" if kind == "trench" else "-")
    ax.plot(*np.r_[arena, arena[:1]].T, color="yellow", lw=0.8)
    ax.set_xlim(arena[:, 0].min() - 0.3, arena[:, 0].max() + 0.3)
    ax.set_ylim(arena[:, 1].min() - 0.3, arena[:, 1].max() + 0.3)
    ax.set_title(title + ("  (labels: rock cyan, crater green, trench orange dashed = not trusted)"
                          if title.startswith("height") else ""), fontsize=10)
fig.suptitle(f"{arm} on the real competition arena (trained on simulation only)")
fig.tight_layout()
fig.savefig(os.path.join(out, "lance-kinds.png"), dpi=110)
print(os.path.join(out, "lance-kinds.png"))
