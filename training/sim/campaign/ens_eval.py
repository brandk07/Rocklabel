"""Grade single models and averaged groups of models on the real arena.

    python ens_eval.py [--tta] NAME=arm[,arm...] [NAME=...]

Each arm is a folder under experiments/mapnet. A group with several arms is
graded on the mean of their logits (an ensemble). ``--tta`` also reads the map
rotated and mirrored and averages (8 views). The arena is loaded once.
Output: coverage at 1000/500/200/100/50 false cells and per-rock coverage at
the 200-cell setting; saved to experiments/ens/<NAME>.json.
"""
import json
import os
import sys

import numpy as np
import torch

import mapnet_sim

HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = [a for a in sys.argv[1:] if a != "--tta"]
TTA = "--tta" in sys.argv
sys.path.insert(0, mapnet_sim.ROCKLABEL)
os.chdir(mapnet_sim.ROCKLABEL)
from rocklabel.train.mapnet import grade as G  # noqa: E402
from rocklabel.train.mapnet import train as tr  # noqa: E402
from rocklabel.train.mapnet.gpu import features_from_grid  # noqa: E402
from rocklabel.train.mapnet.model import build  # noqa: E402

B = ("1000", "500", "200", "100", "50")


def logits(model, x):
    views = [(k, f) for k in range(4) for f in (False, True)] if TTA else [(0, False)]
    acc = None
    for k, flip in views:
        v = torch.rot90(x, k, (2, 3))
        if flip:
            v = torch.flip(v, (3,))
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(v).float()
        if flip:
            out = torch.flip(out, (3,))
        out = torch.rot90(out, -k, (2, 3))
        acc = out if acc is None else acc + out
    return (acc / len(views))[0, 0]


def main():
    dev = torch.device("cuda")
    lance = tr.load_cloud("LANCE")
    grid = G.map_grid(lance)
    vis = G.visible_from_geometry(tr.LANCE_GEOMETRY, lance.labels)
    x, valid, q90 = features_from_grid(grid, dev, "profile")
    st = {"valid": valid, "q90_abs": q90}
    del lance.xyz
    cache = {}

    def arm_logit(arm):
        if arm not in cache:
            ck = torch.load(os.path.join(HERE, "experiments", "mapnet", arm, "final.pt"),
                            map_location=dev, weights_only=False)
            model = build(len(ck["channels"]), ck["arch"])
            model.load_state_dict(ck["model"])
            model = model.to(dev).eval()
            xx = x.clone()
            xx[:, ck.get("drop", [])] = 0
            cache[arm] = logits(model, xx).cpu()
            del model, xx
        return cache[arm]

    os.makedirs(os.path.join(HERE, "experiments", "ens"), exist_ok=True)
    ids = [r.id for r in sorted(lance.labels.rocks, key=lambda r: r.id)]
    print(f"{'model':34s} " + " ".join(f"@{b:>4s}" for b in B) + "  | per rock at 200: "
          + " ".join(f"{i:>4d}" for i in ids), flush=True)
    for spec in ARGS:
        name, arms = spec.split("=", 1)
        z = torch.stack([arm_logit(a) for a in arms.split(",")]).mean(0)
        prob = torch.sigmoid(z).numpy()
        cells = G.to_cells(prob, st, grid)
        r = G.grade(cells, lance.labels, vis, 0.5)
        cov = [r["budgets"][b]["macro_coverage"] if r["budgets"].get(b) else float("nan")
               for b in B]
        r2 = G.grade(cells, lance.labels, vis, r["budgets"]["200"]["threshold"])
        per = {int(q["rock_id"]): q["coverage"] for q in r2["per_rock"]}
        json.dump({"arms": arms.split(","), "tta": TTA, "coverage": dict(zip(B, cov)),
                   "per_rock_at_200": per},
                  open(os.path.join(HERE, "experiments", "ens",
                                    name + ("-tta" if TTA else "") + ".json"), "w"), indent=1)
        print(f"{name + ('+tta' if TTA else ''):34s} " + " ".join(f"{v:5.2f}" for v in cov)
              + "  |                   " + " ".join(f"{per.get(i, float('nan')):4.2f}" for i in ids),
              flush=True)


if __name__ == "__main__":
    main()
