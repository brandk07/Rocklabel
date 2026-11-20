"""Simulated map vs the real competition map, in the map model's own channels.

    python mapnet_compare.py SIM:drive-rough:6 [SIM:mine-rough:6 ...]

Prints, for clear ground and for rock cells, the spread (5/25/50/75/95th
percentile) of each channel on the real arena and on the simulated runs.
Heights are centimetres above the local ground.
"""
import os
import sys

import numpy as np
import torch

import mapnet_sim

sys.path.insert(0, mapnet_sim.ROCKLABEL)
os.chdir(mapnet_sim.ROCKLABEL)
from rocklabel.train.mapnet import grade as G  # noqa: E402
from rocklabel.train.mapnet import train as tr  # noqa: E402
from rocklabel.train.mapnet.clouds import Cloud  # noqa: E402
from rocklabel.train.mapnet.gpu import LabelImage, features_from_grid  # noqa: E402
from rocklabel.train.mapnet.grid import channels  # noqa: E402

CH = channels("profile")
SHOW = ("density", "rel_q10", "rel_q50", "rel_q90", "rel_max", "spread")


def stats(cloud, t_max=None):
    grid = G.map_grid(cloud, t_max)
    dev = torch.device("cuda")
    x, valid, _ = features_from_grid(grid, dev, "profile")
    x = x[0].cpu().numpy()
    xs, ys = grid.cell_centers()
    gx, gy = np.meshgrid(xs, ys)
    lab = LabelImage(cloud.labels, (grid.x0, grid.y0),
                     (grid.x0 + grid.w * grid.cell, grid.y0 + grid.h * grid.cell)).to("cpu")
    y = lab.sample(torch.from_numpy(np.stack([gx, gy], -1).astype(np.float32))).numpy()
    total = grid.hist.reshape(grid.h, grid.w, -1).sum(-1)
    out = {}
    for kind, mask in (("clear", (y == 0) & valid), ("rock", (y == 1) & valid)):
        d = {"cells": int(mask.sum()), "returns": total[mask]}
        for c in SHOW[1:]:
            d[c] = x[CH.index(c)][mask] * 10        # channels are metres x10 -> cm
        d["profile"] = np.stack([x[CH.index(f"profile_{i}")][mask] for i in range(16)], 1) / 4
        out[kind] = d
    return out


def show(title, parts):
    print(f"\n== {title}")
    for kind in ("clear", "rock"):
        cells = sum(p[kind]["cells"] for p in parts)
        print(f" {kind}: {cells} cells")
        for c in ("returns",) + SHOW[1:]:
            v = np.concatenate([p[kind][c] for p in parts])
            q = np.percentile(v, [5, 25, 50, 75, 95])
            print(f"   {c:8s} " + " ".join(f"{a:7.1f}" for a in q))
        prof = np.concatenate([p[kind]["profile"] for p in parts]).mean(0)
        print("   share of returns per 2.5 cm slice, -5 to +35 cm: "
              + " ".join(f"{a * 100:.0f}" for a in prof))


if __name__ == "__main__":
    lance = tr.load_cloud("LANCE")
    show("REAL competition arena (35 min)", [stats(lance)])
    show("REAL competition arena, first 4 min", [stats(lance, 240.0)])
    for name in sys.argv[1:]:
        parts = []
        for p in mapnet_sim.resolve(name):
            parts.append(stats(Cloud(p)))
        show(name, parts)
