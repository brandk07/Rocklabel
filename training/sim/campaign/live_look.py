"""Picture of what a model marks on the growing map at chosen moments.

    python live_look.py CLOUD T1,T2,... NAME=ckpt [--cpu]

Per moment: the map so far (height), cells marked on a rock (green), cells
marked on clear ground (red), the robot's path so far (orange) and position.
Saved to experiments/live/look-<CLOUD>-<NAME>.png.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROCKLABEL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")

def main():
    args = [a for a in sys.argv[1:] if a != "--cpu"]
    cname, times = args[0], [float(v) for v in args[1].split(",")]
    name, path = args[2].split("=", 1)
    path = path if os.path.isabs(path) else os.path.join(HERE, path)
    sys.path.insert(0, ROCKLABEL); sys.path.insert(0, HERE)
    import archs; archs.install()
    import live_eval as L
    os.chdir(ROCKLABEL)
    import numpy as np, torch
    from rocklabel.dataset.labeling import inside_arena
    from rocklabel.train.mapnet import grade as G, train as tr
    from rocklabel.train.mapnet.clouds import Cloud
    from rocklabel.train.mapnet.grid import CELL_M, HeightGrid
    from rocklabel.train.visual_audit import projected_rock_labels
    dev = torch.device("cpu" if "--cpu" in sys.argv else "cuda")
    cloud = tr.load_cloud("LANCE") if cname == "LANCE" else Cloud(
        os.path.join(HERE, "data-real", cname + ".npz"), os.path.join(HERE, "data-real", cname + ".labels.json"))
    labels = cloud.labels
    xyz, t, bases, scan_t = cloud.xyz, cloud.t, cloud.bases, cloud.scan_t
    model, fs = L.load_models([path], dev)
    lo, hi = labels.arena.min(0), labels.arena.max(0)
    grid = HeightGrid.around(lo, hi, cloud.floor_z, CELL_M, 1.5)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(times), figsize=(9 * len(times), 10))
    axs = np.atleast_1d(axs)
    a = 0
    for ax, ts in zip(axs, times):
        b = int(np.searchsorted(t, ts, "right"))
        grid.add(xyz[a:b].astype(np.float64), None); a = b
        grid.has_bright = False
        with torch.no_grad():
            prob, st = G.predict(model, grid, dev, fs)
        cm = G.to_cells(prob, st, grid)
        hot = (cm.probabilities >= 0.5) & inside_arena(cm.positions, labels.arena)
        on = projected_rock_labels(cm.positions, labels.rocks, 0.05) > 0
        # height picture of the map so far (5 cm cells, highest return)
        p = xyz[:b:4]; c = 0.05
        w, h = int((hi[0] - lo[0] + 2) / c), int((hi[1] - lo[1] + 2) / c)
        ix = ((p[:, 0] - lo[0] + 1) / c).astype(int); iy = ((p[:, 1] - lo[1] + 1) / c).astype(int)
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & (np.abs(p[:, 2] - cloud.floor_z) < 0.6)
        img = np.full((h, w), np.nan, np.float32)
        o = np.argsort(p[ok, 2]); img[iy[ok][o], ix[ok][o]] = p[ok, 2][o] - cloud.floor_z
        ax.imshow(img, origin="lower", cmap="gray", vmin=-0.15, vmax=0.35,
                  extent=[lo[0] - 1, lo[0] - 1 + w * c, lo[1] - 1, lo[1] - 1 + h * c])
        f = hot & ~on
        ax.scatter(cm.positions[hot & on, 0], cm.positions[hot & on, 1], s=14, c="lime", marker="s")
        ax.scatter(cm.positions[f, 0], cm.positions[f, 1], s=14, c="red", marker="s")
        k = int(np.searchsorted(scan_t, ts))
        ax.plot(bases[:k:10, 0], bases[:k:10, 1], color="orange", lw=1)
        ax.plot(bases[min(k, len(bases) - 1), 0], bases[min(k, len(bases) - 1), 1], "o", color="orange", ms=12)
        for r in labels.rocks:
            v = np.asarray(r.vertices if getattr(r, "vertices", None) is not None else [], float)
            if len(v):
                v = np.vstack([v, v[:1]]); ax.plot(v[:, 0], v[:, 1], color="cyan", lw=0.8)
        ar = np.vstack([labels.arena, labels.arena[:1]]); ax.plot(ar[:, 0], ar[:, 1], color="yellow", lw=1)
        ax.set_title(f"{cname} at {ts:.0f} s: {int(f.sum())} false cells (red), rock cells marked (green)")
        ax.set_aspect("equal")
    fig.tight_layout()
    out = os.path.join(HERE, "experiments", "live", f"look-{cname}-{name}.png")
    fig.savefig(out, dpi=55); print(out)

if __name__ == "__main__":
    main()
