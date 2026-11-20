"""Grade saved map models on the 12 labelled volleyball-court recordings.

    python vb_eval.py NAME=checkpoint.pt [NAME=a.pt,b.pt ...]   (a,b = averaged ensemble)

Sim-only models have never seen any of these recordings. September's
volleyball-trained models held out only VB4 and VB6, so those two are the only
fair comparison against them. Result: experiments/vb/<NAME>.json and a table.

Per recording: rock coverage (share of each rock's visible surface claimed,
averaged over rocks) with the threshold set so 200 / 100 / 50 cells (10 cm) of
clear ground are wrongly claimed, plus how many rocks are "found" (at least a
fifth of the rock claimed) at the 100-cell setting.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROCKLABEL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")
FOUND = 0.2


def main():
    specs = [a.split("=", 1) for a in sys.argv[1:]]
    specs = [(n, [os.path.abspath(os.path.join(HERE, q)) if not os.path.isabs(q) else q
                  for q in p.split(",")]) for n, p in specs]
    sys.path.insert(0, ROCKLABEL)
    os.chdir(ROCKLABEL)
    import numpy as np
    import torch
    from rocklabel.train.mapnet import grade as G
    from rocklabel.train.mapnet import train as tr
    from rocklabel.train.mapnet.evaluate import Ensemble
    from rocklabel.train.mapnet.grid import channels
    from rocklabel.train.mapnet.model import build
    from rocklabel.train.map_eval import at_budget

    dev = torch.device("cuda")
    clouds = [tr.load_cloud(n) for n in tr.VB_RUNS]
    grids = [G.map_grid(c) for c in clouds]
    vis = [G.visible_from_cloud(c) for c in clouds]
    os.makedirs(os.path.join(HERE, "experiments", "vb"), exist_ok=True)

    def at(curve, budget):
        """Best coverage on the frontier with at most ``budget`` false cells."""
        return at_budget(curve, budget)

    table = []
    for name, paths in specs:
        models, fs = [], None
        for p in paths:
            ck = torch.load(p, map_location=dev, weights_only=False)
            fs = ck.get("feature_set", "base")
            m = build(len(channels(fs)), ck["arch"]).to(dev)
            m.load_state_dict(ck["model"])
            m.eval()
            models.append(tr._DropWrap(m, ck["drop"]) if ck.get("drop") else m)
        model = models[0] if len(models) == 1 else Ensemble(models)
        per = {}
        for c, g, v in zip(clouds, grids, vis):
            with torch.no_grad():
                prob, st = G.predict(model, g, dev, fs)
            cells = G.to_cells(prob, st, g)
            r = G.grade(cells, c.labels, v, 0.5)
            row = {"rocks": len(r["per_rock"]), "cov@0.5": r["macro_coverage"],
                   "false@0.5": r["false_cells_footprint"]}
            for b in (200, 100, 50):
                a = at(r["frontier"], b)
                row[f"cov@{b}"] = None if a is None else a["macro_coverage"]
                if b == 100:
                    thr = 1.1 if a is None else a["threshold"]
                    r2 = G.grade(cells, c.labels, v, thr)
                    row["found@100"] = sum(k["coverage"] >= FOUND for k in r2["per_rock"])
                    row["false_at_thr100"] = r2["false_cells_footprint"]
            per[c.name] = row
        json.dump(per, open(os.path.join(HERE, "experiments", "vb", name + ".json"), "w"),
                  indent=1)

        def mean(key, names):
            vals = [per[n][key] or 0.0 for n in names]
            return float(np.mean(vals))

        allv = list(per)
        held = ["VB4", "VB6"]
        table.append((name, [mean(k, allv) for k in ("cov@200", "cov@100", "cov@50")],
                      sum(per[n]["found@100"] for n in allv), sum(per[n]["rocks"] for n in allv),
                      [mean(k, held) for k in ("cov@200", "cov@100", "cov@50")],
                      sum(per[n]["found@100"] for n in held), sum(per[n]["rocks"] for n in held)))
        print(name, "done", flush=True)
    print(f"\n{'model':34s} | all 12 recordings: @200  @100  @ 50  found | "
          f"VB4+VB6 only: @200  @100  @ 50  found")
    for name, a, fa, na, h, fh, nh in table:
        print(f"{name:34s} |                    {a[0]:.2f}  {a[1]:.2f}  {a[2]:.2f}  {fa:2d}/{na:2d} |"
              f"               {h[0]:.2f}  {h[1]:.2f}  {h[2]:.2f}  {fh:2d}/{nh:2d}")


if __name__ == "__main__":
    main()
