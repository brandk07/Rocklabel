"""Per-rock coverage on the real arena for trained map models.

    python per_rock.py ARM [ARM ...]      (names under experiments/mapnet or mapnet3)

For each arm: the share of each labelled rock's surface claimed when the
threshold allows 500 and 100 wrongly-claimed cells.
"""
import json
import os
import sys

import numpy as np
import torch

import mapnet_sim

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, mapnet_sim.ROCKLABEL)
os.chdir(mapnet_sim.ROCKLABEL)
from rocklabel.train.mapnet import grade as G  # noqa: E402
from rocklabel.train.mapnet import train as tr  # noqa: E402
from rocklabel.train.mapnet.gpu import features_from_grid  # noqa: E402
from rocklabel.train.mapnet.model import build  # noqa: E402


def main():
    dev = torch.device("cuda")
    lance = tr.load_cloud("LANCE")
    grid = G.map_grid(lance)
    vis = G.visible_from_geometry(tr.LANCE_GEOMETRY, lance.labels)
    x, valid, q90 = features_from_grid(grid, dev, "profile")
    st = {"valid": valid, "q90_abs": q90}
    table = {}
    for arm in sys.argv[1:]:
        p = next(q for q in (os.path.join(HERE, "experiments", d, arm, "final.pt")
                             for d in ("mapnet", "mapnet3")) if os.path.exists(q))
        ck = torch.load(p, map_location=dev)
        model = build(len(ck["channels"]), ck["arch"])
        if "kinds" in ck:
            model.head = torch.nn.Conv2d(model.head.in_channels, len(ck["kinds"]), 1)
        model.load_state_dict(ck["model"])
        model = model.to(dev).eval()
        xx = x.clone()
        xx[:, ck.get("drop", [])] = 0
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            prob = torch.sigmoid(model(xx).float())[0, 0].cpu().numpy()
        cells = G.to_cells(prob, st, grid)
        r = G.grade(cells, lance.labels, vis, 0.5)
        for b in ("500", "100"):
            thr = r["budgets"][b]["threshold"]
            rb = G.grade(cells, lance.labels, vis, thr)
            table[(arm, b)] = {int(q["rock_id"]): q["coverage"] for q in rb["per_rock"]}
    ids = sorted(next(iter(table.values())))
    print(f"{'arm':28s} budget " + " ".join(f"r{i:<4d}" for i in ids))
    for (arm, b), cov in table.items():
        print(f"{arm:28s} {b:>5s}  " + " ".join(f"{cov[i]:5.2f}" for i in ids))


if __name__ == "__main__":
    main()
