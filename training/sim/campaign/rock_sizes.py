"""Measured rock sizes, real against sim, from the points themselves.

    python rock_sizes.py [LANCE] [VB] [SIM:set ...]

For every labelled rock: height = 98th percentile of the returns inside its
outline minus the median ground level in a ring 5-30 cm outside it; width =
diameter of a circle with the outline's area. Printed as percentiles.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROCKLABEL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")


def poly_area(v):
    x, y = v[:, 0], v[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def measure(cloud):
    from matplotlib.path import Path
    out = []
    for r in cloud.labels.rocks:
        v = np.asarray(getattr(r, "vertices", None) if getattr(r, "vertices", None) is not None
                       else [], float)
        c = np.asarray(r.center[:2], float)
        if len(v) < 3:
            a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            v = c + r.radius * np.c_[np.cos(a), np.sin(a)]
        rad = float(np.hypot(*(v - c).T).max())
        idx = cloud.select(c, rad + 0.35)
        p = cloud.xyz[idx]
        if len(p) < 50:
            continue
        inside = Path(v).contains_points(p[:, :2])
        grown = Path(c + (v - c) * (1 + 0.30 / max(rad, 0.05))).contains_points(p[:, :2])
        near = Path(c + (v - c) * (1 + 0.05 / max(rad, 0.05))).contains_points(p[:, :2])
        ring = grown & ~near
        if inside.sum() < 20 or ring.sum() < 20:
            continue
        floor = float(np.median(p[ring, 2]))
        height = float(np.percentile(p[inside, 2], 98)) - floor
        # Width of what actually stands up, not of the drawn outline (real
        # outlines are drawn generously): 2.5 cm cells inside the outline
        # (grown 5 cm) whose top is above a third of the rock's height.
        q = p[near]
        ij = np.floor(q[:, :2] / 0.025).astype(np.int64)
        key = ij[:, 0] * 1_000_003 + ij[:, 1]
        order = np.lexsort((q[:, 2], key))
        k = key[order]
        start = np.r_[0, np.nonzero(k[1:] != k[:-1])[0] + 1]
        end = np.r_[start[1:], len(k)]
        top = q[order, 2][np.minimum(start + ((end - start) * 0.9).astype(int), end - 1)]
        up = int((top - floor > max(0.04, 0.35 * height)).sum())
        out.append((height, 2 * np.sqrt(poly_area(v) / np.pi), int(inside.sum()), r.id,
                    2 * np.sqrt(up * 0.025 ** 2 / np.pi)))
    return out


def show(name, s, each=False):
    if not s:
        print(name, "no rocks measured")
        return
    h = np.array([x[0] for x in s])
    w = np.array([x[1] for x in s])
    q = lambda a: " ".join(f"{v:5.2f}" for v in np.percentile(a, [0, 10, 25, 50, 75, 90, 100]))  # noqa: E731
    t = np.array([x[4] for x in s])
    print(f"{name:24s} n={len(s):4d} | height: {q(h)} | outline width: {q(w)} | "
          f"standing width: {q(t)} | height/standing width median "
          f"{np.median(h / np.maximum(t, 0.03)):.2f}", flush=True)
    if each:
        for hh, ww, n, i, tt in sorted(s, key=lambda x: x[3]):
            print(f"     rock {i:2d}: height {hh:.2f}  outline width {ww:.2f}  "
                  f"standing width {tt:.2f}")


def main():
    args = sys.argv[1:] or ["VB"]
    sys.path.insert(0, ROCKLABEL)
    os.chdir(ROCKLABEL)
    from rocklabel.train.mapnet import train as tr
    from rocklabel.train.mapnet.clouds import Cloud
    for a in args:
        if a == "LANCE":
            show("REAL arena", measure(tr.load_cloud("LANCE")), each=True)
        elif a == "VB":
            s = []
            for n in tr.VB_RUNS:
                s += measure(tr.load_cloud(n))
            show("REAL volleyball", s)
        else:
            st = a.split(":", 1)[1]
            s = []
            for p in sorted(glob.glob(os.path.join(HERE, "data", st, "*", "mapnet-v2",
                                                   "cloud.npz")))[:16]:
                s += measure(Cloud(p))
            show("SIM " + st, s)


if __name__ == "__main__":
    main()
