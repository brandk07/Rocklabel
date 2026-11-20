"""One sim run as the map model sees it: height above ground, with rock labels (cyan),
the arena's fixed obstacles (red: column and rock divider) and a model's answer.

    python look_sim.py RUN_DIR OUT.png [ARM]
"""
import json, os, sys
import numpy as np
import mapnet_sim
HERE = os.path.dirname(os.path.abspath(__file__))
RUN, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
ARM = sys.argv[3] if len(sys.argv) > 3 else None
sys.path.insert(0, mapnet_sim.ROCKLABEL); os.chdir(mapnet_sim.ROCKLABEL)
import torch
from rocklabel.train.mapnet import grade as G
from rocklabel.train.mapnet.clouds import Cloud
from rocklabel.train.mapnet.grid import features
from rocklabel.train.mapnet.model import build
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
_alt = os.path.join(RUN, "mapnet-v2", "labels-fixed.json")
cl = Cloud(os.path.join(RUN, "mapnet-v2", "cloud.npz"), _alt if os.path.exists(_alt) else None)
g = G.map_grid(cl); x, st = features(g, "profile"); xs, ys = g.cell_centers()
meta = json.load(open(os.path.join(json.load(open(os.path.join(RUN, "run.json")))["env"], "terrain.json")))
info = json.load(open(os.path.join(RUN, "mapnet-v2", "info.json"))) if os.path.exists(os.path.join(RUN, "mapnet-v2", "info.json")) else {}
print("info keys", list(info)[:12]); print("arena label", cl.labels.arena.tolist() if cl.labels.arena is not None else None)
n = 2 if ARM else 1
fig, ax = plt.subplots(1, n, figsize=(9 * n, 7)); ax = np.atleast_1d(ax)
ext = [xs[0], xs[-1], ys[0], ys[-1]]
ax[0].imshow(x[4] / 10, origin="lower", extent=ext, cmap="viridis", vmin=-0.05, vmax=0.5); ax[0].set_title("height above local ground (m)")
if ARM:
    ck = torch.load(os.path.join(HERE, "experiments", "mapnet", ARM, "final.pt"), map_location="cuda", weights_only=False)
    m = build(len(ck["channels"]), ck["arch"]); m.load_state_dict(ck["model"]); m = m.cuda().eval()
    t = torch.from_numpy(x)[None].cuda(); t[:, ck.get("drop", [])] = 0
    H, W = t.shape[2:]; t = torch.nn.functional.pad(t, (0, (-W) % 32, 0, (-H) % 32))
    with torch.no_grad(): p = torch.sigmoid(m(t).float())[0, 0, :H, :W].cpu().numpy()
    ax[1].imshow(p, origin="lower", extent=ext, cmap="magma", vmin=0, vmax=1); ax[1].set_title(f"{ARM}: rock probability")
for a in ax:
    for r in cl.labels.rocks:
        v = np.asarray(r.vertices, float); a.plot(*np.r_[v, v[:1]].T, color="cyan", lw=0.8)
    if cl.labels.arena is not None:
        v = cl.labels.arena; a.plot(*np.r_[v, v[:1]].T, color="yellow", lw=0.8)
fig.tight_layout(); fig.savefig(OUT, dpi=75); print("saved", OUT, "fixed obstacles (arena frame)", meta["fixed_obstacles"])
