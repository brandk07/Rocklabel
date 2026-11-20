"""What each real arena rock looks like to the map model, and what models say.

    python look_rocks.py OUT.png ARM [ARM ...]

One column per labelled rock (2 m crop). Rows: height above local ground
(90th percentile, metres), number of returns, then each model's probability.
Also saves the crops to OUT.npz for later use without loading the arena.
"""
import os
import sys

import numpy as np
import torch

import mapnet_sim

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(sys.argv[1])
ARMS = sys.argv[2:]
sys.path.insert(0, mapnet_sim.ROCKLABEL)
os.chdir(mapnet_sim.ROCKLABEL)
from rocklabel.train.mapnet import grade as G  # noqa: E402
from rocklabel.train.mapnet import train as tr  # noqa: E402
from rocklabel.train.mapnet.gpu import features_from_grid  # noqa: E402
from rocklabel.train.mapnet.model import build  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dev = torch.device("cuda")
    lance = tr.load_cloud("LANCE")
    grid = G.map_grid(lance)
    x, valid, q90 = features_from_grid(grid, dev, "profile")
    probs = {}
    for arm in ARMS:
        p = next(q for q in (os.path.join(HERE, "experiments", d, arm, "final.pt")
                             for d in ("mapnet", "mapnet3")) if os.path.exists(q))
        ck = torch.load(p, map_location=dev, weights_only=False)
        model = build(len(ck["channels"]), ck["arch"])
        if "kinds" in ck:
            model.head = torch.nn.Conv2d(model.head.in_channels, len(ck["kinds"]), 1)
        model.load_state_dict(ck["model"])
        model = model.to(dev).eval()
        xx = x.clone()
        xx[:, ck.get("drop", [])] = 0
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            probs[arm] = torch.sigmoid(model(xx).float())[0, 0].cpu().numpy()
    xn = x[0].float().cpu().numpy()
    xs, ys = grid.cell_centers()
    rocks = sorted(lance.labels.rocks, key=lambda r: r.id)
    half = 1.0
    rows = 2 + len(ARMS)
    fig, ax = plt.subplots(rows, len(rocks), figsize=(2.2 * len(rocks), 2.2 * rows))
    save = {"channels": np.array(list(tr.channels("profile")))} if hasattr(tr, "channels") else {}
    for j, r in enumerate(rocks):
        cx, cy = r.center[:2]
        c0, c1 = np.searchsorted(xs, [cx - half, cx + half])
        r0, r1 = np.searchsorted(ys, [cy - half, cy + half])
        ext = [xs[c0], xs[c1 - 1], ys[r0], ys[r1 - 1]]
        v = np.asarray(r.vertices if getattr(r, "vertices", None) is not None else [], float)
        panels = [(xn[4, r0:r1, c0:c1] / 10, dict(cmap="viridis", vmin=-0.05, vmax=0.4)),
                  (xn[1, r0:r1, c0:c1], dict(cmap="gray", vmin=0, vmax=1.1))]
        panels += [(probs[a][r0:r1, c0:c1], dict(cmap="magma", vmin=0, vmax=1)) for a in ARMS]
        save[f"rock{r.id}_x"] = xn[:, r0:r1, c0:c1].astype(np.float16)
        save[f"rock{r.id}_ext"] = np.array(ext)
        save[f"rock{r.id}_outline"] = v
        for i, (img, kw) in enumerate(panels):
            a = ax[i, j]
            a.imshow(img, origin="lower", extent=ext, **kw)
            if len(v):
                a.plot(*np.r_[v, v[:1]].T, color="cyan", lw=0.8)
            a.set_xticks([])
            a.set_yticks([])
            if i == 0:
                a.set_title(f"rock {r.id}", fontsize=10)
            if j == 0:
                a.set_ylabel((["height above ground", "returns"] + ARMS)[i][:26], fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT, dpi=80)
    np.savez_compressed(OUT.replace(".png", ".npz"), **save)
    print("saved", OUT)


if __name__ == "__main__":
    main()
