"""Labels for the arena's built-in obstacles: the support column and the rock divider.

Every sim arena is the KSC arena, which has a square column and a fixed row of
three boulders between it and the wall (``rock-divider.dae``). The lidar sees
them in every run, but the terrain generator does not list them as rocks, so
the first label files left them as clear ground - while the real arena's
labels mark the column (rock 13) and the divider boulders as rocks. Models
trained on those labels learned to call them ground.

    python fixedobs.py data/<set> [data/<set> ...]

writes ``labels-fixed.json`` beside each run's map-model ``labels.json`` (same
rocks plus these), and ``labels-full-fixed.json`` beside ``labels-full.json``
when that exists. Train with ``SIM_LABELS=fixed`` to use them.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

DIVIDER = os.path.expanduser("~/Documents/lanceDataSim/lance-2026/csm-sim/assets/gz/worlds/"
                             "meshes/rocks/rock-divider.dae")
NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
_CACHE = {}


def divider_rocks() -> list[np.ndarray]:
    """World-frame vertices ``[N, 3]`` of each boulder in the divider mesh."""
    if "d" not in _CACHE:
        root = ET.parse(DIVIDER).getroot()
        geo = {}
        for g in root.iterfind(".//c:geometry", NS):
            for fa in g.iterfind(".//c:float_array", NS):
                if fa.get("id", "").endswith("positions-array"):
                    geo[g.get("id")] = np.array(fa.text.split(), float).reshape(-1, 3)
        out = []
        for node in root.iterfind(".//c:visual_scene//c:node", NS):
            inst = node.find("c:instance_geometry", NS)
            mat = node.find("c:matrix", NS)
            if inst is None or inst.get("url", "")[1:] not in geo:
                continue
            M = (np.array(mat.text.split(), float).reshape(4, 4) if mat is not None
                 else np.eye(4))
            v = geo[inst.get("url")[1:]]
            out.append(v @ M[:3, :3].T + M[:3, 3])
        _CACHE["d"] = out
    return _CACHE["d"]


def extra_rocks(meta: dict, ground, first_id: int) -> list[dict]:
    """Label entries for the column and the divider boulders.

    ``ground(x, y)`` is the terrain height at the time the labels describe."""
    from scipy.spatial import ConvexHull
    out = []

    def add(verts, zr):
        verts = np.asarray(verts, float)
        c = verts.mean(0)
        out.append({"id": first_id + len(out), "kind": "rock", "fixed": True, "shape": "polygon",
                    "center": [float(c[0]), float(c[1]), float(np.mean(zr))],
                    "radius": float(np.hypot(*(verts - c).T).max()),
                    "vertices": verts.round(4).tolist(),
                    "z_range": [float(zr[0]), float(zr[1])]})

    for w in divider_rocks():
        up = w[w[:, 2] > ground(w[:, 0], w[:, 1]) + 0.01]
        if len(up) >= 3:
            add(up[ConvexHull(up[:, :2]).vertices, :2], (up[:, 2].min(), up[:, 2].max()))
    for x0, y0, x1, y1 in meta.get("fixed_obstacles", []):
        if max(x1 - x0, y1 - y0) <= 0.7:        # the column; the long one is the divider strip
            g = float(ground(np.array([(x0 + x1) / 2]), np.array([(y0 + y1) / 2]))[0])
            add([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], (g, g + 1.0))
    return out


def relabel(run_dir: str, variant_dir: str = "mapnet-v2") -> int:
    import fuse
    d = os.path.join(run_dir, variant_dir)
    src = os.path.join(d, "labels.json")
    if not os.path.exists(src):
        return 0
    run = fuse.Run(run_dir)
    hf = run.hf
    zt = run.surface(float(run.scan_t[-1]))
    res = hf["resolution"]

    def ground(x, y):
        j = np.clip(np.round((np.asarray(y) - hf["y0"]) / res).astype(int), 0, hf["ny"] - 1)
        i = np.clip(np.round((np.asarray(x) - hf["x0"]) / res).astype(int), 0, hf["nx"] - 1)
        return zt[j, i]

    n = 0
    for name in ("labels", "labels-full"):
        p = os.path.join(d, name + ".json")
        if not os.path.exists(p):
            continue
        lab = json.load(open(p))
        extra = extra_rocks(run.meta, ground, 1 + max([r["id"] for r in lab["rocks"]] + [0])
                            + (1000 if name == "labels-full" else 0))
        if name == "labels":
            extra = [{k: r[k] for k in ("id", "shape", "center", "radius", "vertices", "z_range")}
                     for r in extra]
        lab["rocks"] = lab["rocks"] + extra
        json.dump(lab, open(os.path.join(d, name + "-fixed.json"), "w"))
        n = len(extra)
    return n


if __name__ == "__main__":
    for st in sys.argv[1:]:
        runs = sorted(glob.glob(os.path.join(st, "*", "run.json")))
        got = [relabel(os.path.dirname(r)) for r in runs]
        print(f"{st}: {len(runs)} runs, {sum(1 for g in got if g)} relabelled, "
              f"{got[0] if got else 0} fixed obstacles each", flush=True)
