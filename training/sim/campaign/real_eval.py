"""Grade map models on a real labelled recording stacked by real_cloud.py.

    python real_eval.py CLOUD_NAME NAME=ckpt[,ckpt] [NAME=...]

Same scoring as the arena and volleyball tables (rock coverage at false-cell
budgets, rocks found = at least a fifth covered at the 100-cell setting), plus
a picture per model in experiments/real/<CLOUD_NAME>/.
"""
from __future__ import annotations
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROCKLABEL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")
FOUND = 0.2

def main():
    cname = sys.argv[1]
    specs = [a.split("=", 1) for a in sys.argv[2:]]
    specs = [(n, [os.path.join(HERE, q) if not os.path.isabs(q) else q for q in p.split(",")])
             for n, p in specs]
    sys.path.insert(0, ROCKLABEL); os.chdir(ROCKLABEL)
    sys.path.insert(0, HERE)
    import archs
    archs.install()
    import beam
    if beam.needs_beams([q for _, p in specs for q in p]):
        beam.install()      # profile+beam models: the map also keeps where beams passed
    import numpy as np, torch
    from rocklabel.train.mapnet import grade as G, train as tr
    from rocklabel.train.mapnet.clouds import Cloud
    from rocklabel.train.mapnet.evaluate import Ensemble
    from rocklabel.train.mapnet.grid import channels
    from rocklabel.train.mapnet.model import build
    from rocklabel.train.map_eval import at_budget
    dev = torch.device(os.environ.get("LIVE_DEV", "cuda"))
    cloud = tr.load_cloud("LANCE") if cname == "LANCE" else Cloud(
        os.path.join(HERE, "data-real", cname + ".npz"),
        os.path.join(HERE, "data-real", cname + ".labels.json"))
    grid = G.map_grid(cloud); vis = G.visible_from_cloud(cloud)
    out = os.path.join(HERE, "experiments", "real", cname); os.makedirs(out, exist_ok=True)
    rows = []
    for name, paths in specs:
        models, fs = [], None
        for p in paths:
            ck = torch.load(p, map_location=dev, weights_only=False)
            fs = ck.get("feature_set", "base")
            m = build(len(channels(fs)), ck["arch"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
            models.append(tr._DropWrap(m, ck["drop"]) if ck.get("drop") else m)
        model = models[0] if len(models) == 1 else Ensemble(models)
        with torch.no_grad():
            prob, st = G.predict(model, grid, dev, fs)
        cells = G.to_cells(prob, st, grid)
        r = G.grade(cells, cloud.labels, vis, 0.5)
        res = {"cov@0.5": r["macro_coverage"], "false@0.5": r["false_cells_footprint"],
               "per_rock@0.5": {k["rock_id"]: round(k["coverage"], 2) for k in r["per_rock"]}}
        for b in (1000, 500, 200, 100, 50):
            a = at_budget(r["frontier"], b)
            res[f"cov@{b}"] = None if a is None else a["macro_coverage"]
            if b in (200, 100) and a is not None:
                r2 = G.grade(cells, cloud.labels, vis, a["threshold"])
                res[f"per_rock@{b}"] = {k["rock_id"]: round(k["coverage"], 2) for k in r2["per_rock"]}
                res[f"found@{b}"] = sum(k["coverage"] >= FOUND for k in r2["per_rock"])
        json.dump(res, open(os.path.join(out, name + ".json"), "w"), indent=1, default=float)
        G.plot(os.path.join(out, name + ".png"), cells, cloud.labels, 0.5, f"{name} on {cname}, threshold 0.5")
        rows.append((name, res))
    n = len(cloud.labels.rocks)
    print(f"\n{cname}: {n} rocks")
    print(f"{'model':28s} @1000 @500  @200  @100  @50  | found@100 | at 0.5: cov false | per rock at 200")
    for name, r in rows:
        f = lambda k: "  -  " if r.get(k) is None else f"{r[k]:.2f} "
        print(f"{name:28s} {f('cov@1000')} {f('cov@500')} {f('cov@200')} {f('cov@100')} {f('cov@50')}| "
              f"{r.get('found@100','-')}/{n}      | {r['cov@0.5']:.2f} {r['false@0.5']:4d}   | "
              + " ".join(f"{k}:{v:.2f}" for k, v in r.get('per_rock@200', {}).items()))

if __name__ == "__main__":
    main()
