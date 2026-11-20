"""Compare the real tall box (arena rock 13) with sim crates, as the map model sees them.

    python boxcmp.py        (needs experiments/look/arena-rocks.npz from look_rocks.py)
"""
import glob
import json
import os
import sys

import numpy as np

import mapnet_sim

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, mapnet_sim.ROCKLABEL)
os.chdir(mapnet_sim.ROCKLABEL)
from matplotlib.path import Path  # noqa: E402
from rocklabel.train.mapnet import grade as G  # noqa: E402
from rocklabel.train.mapnet.clouds import Cloud  # noqa: E402
from rocklabel.train.mapnet.grid import channels, features  # noqa: E402

CH = list(channels("profile"))


def describe(name, x, ext, v, shrink=0.7):
    _, H, W = x.shape
    xs = np.linspace(ext[0], ext[1], W)
    ys = np.linspace(ext[2], ext[3], H)
    X, Y = np.meshgrid(xs, ys)
    c = v.mean(0)
    inner = Path(c + (v - c) * shrink).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(H, W)
    obs = x[0][inner] > 0.5

    def f(k):
        return x[CH.index(k)][inner][obs].astype(float)

    prof = np.array([x[CH.index(f"profile_{i}")][inner][obs].astype(float).mean() / 4
                     for i in range(16)])
    print(f"{name:28s} cells {inner.sum():4d} observed {obs.mean():.2f} "
          f"density {f('density').mean():.2f} | rel q10 {np.median(f('rel_q10')) / 10:.2f} "
          f"q50 {np.median(f('rel_q50')) / 10:.2f} q90 {np.median(f('rel_q90')) / 10:.2f} "
          f"max {np.median(f('rel_max')) / 10:.2f} spread {np.median(f('spread')) / 10:.2f} "
          f"| profile share {prof.sum():.2f}; slices " + " ".join(f"{p:.2f}" for p in prof),
          flush=True)


def main():
    z = np.load(os.path.join(HERE, "experiments", "look", "arena-rocks.npz"))
    for i in (13, 5, 1):
        describe(f"REAL arena rock {i}", z[f"rock{i}_x"].astype(np.float32), z[f"rock{i}_ext"],
                 z[f"rock{i}_outline"])
    n = 0
    for run in sorted(glob.glob(os.path.join(HERE, "data", "mine-v4", "*"))):
        lab = json.load(open(os.path.join(run, "mapnet-v2", "labels.json")))
        env = json.load(open(os.path.join(run, "run.json")))["env"]
        T = json.load(open(os.path.join(env, "terrain.json")))["rocks"]
        big = [k for k, r in enumerate(T) if r["exposed_height"] >= 0.40 and r["diameter"] >= 0.35]
        if not big or len(T) != len(lab["rocks"]):
            continue
        g = G.map_grid(Cloud(os.path.join(run, "mapnet-v2", "cloud.npz")))
        x, _ = features(g, "profile")
        xs, ys = g.cell_centers()
        for k in big:
            v = np.array(lab["rocks"][k]["vertices"])
            cx, cy = v.mean(0)
            c0, c1 = np.searchsorted(xs, [cx - 1, cx + 1])
            r0, r1 = np.searchsorted(ys, [cy - 1, cy + 1])
            describe(f"SIM crate {os.path.basename(run)[-5:]} {T[k]['diameter']:.2f}x"
                     f"{T[k]['exposed_height']:.2f}", x[:, r0:r1, c0:c1],
                     [xs[c0], xs[c1 - 1], ys[r0], ys[r1 - 1]], v)
            n += 1
        if n >= 6:
            break


if __name__ == "__main__":
    main()
