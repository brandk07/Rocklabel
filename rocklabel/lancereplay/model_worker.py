"""Map-model worker: Lance's map in, rock probability out, over a pipe.

Runs under the rocklabel venv (torch), started by ``model_node.py`` (which runs
under the ROS Python and cannot import torch or SciPy). Each positional
argument is one *slot*: a model shown on its own, given as one checkpoint or
several joined with commas (averaged). Every slot scores the same height grid,
so slots compare cell for cell.

Protocol on stdin/stdout, arrays sent with ``pipe_io``:

  request : xyz float32 [N, 3]  the whole cardinal-perception map, odom frame;
                                N = 0 re-reads the last map's predictions
                                (a threshold or outline setting changed)
            opts float64 [9]    threshold, link_m, core_points, min_points,
                                max_diameter_m, max_height_m, min_mean_prob,
                                contour_m, outlines (0/1)
  reply   : head float64 [9]    x0, y0, cell_m, floor_z, ms, n_points,
                                tilt_x, tilt_y, n_slots
            slot_ms float64 [S] model time per slot
            valid bool   [H, W] cell holds at least one map point
            q90 float32  [H, W] surface height of the cell, odom frame
            per slot:
              prob float16  [H, W] rock probability per 2.5 cm cell
              rings float32 [M, 2] every outline's ring, concatenated
              lens int32    [K]    ring lengths
              info float32  [K, 6] centre x, y, z, mean prob, area m2, top z
              ostat float64 [3]    detections, noise detections, noise clumps

The odom frame is levelled first (see ``fit_ground_plane``); the grid's x/y
are odom x/y, so the reply drops straight onto the robot's map.

The map is rebuilt from scratch every request: it is at most ~100k points, so
the height grid costs milliseconds and nothing has to be kept in step with
cardinal-perception's own deletions.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

from pipe_io import recv, send

# Run as a script by model_node.py; the repo root makes ``rocklabel``
# importable even from a venv where it is not installed.
sys.path.insert(1, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from rocklabel.train.mapnet.evaluate import load  # noqa: E402
from rocklabel.train.mapnet.grade import predict  # noqa: E402
from rocklabel.train.mapnet.grid import CELL_M, Z_HI, Z_LO, HeightGrid  # noqa: E402
from rocklabel.live.clusters import find_rocks  # noqa: E402

MARGIN_M = 0.5
#: Ground tiles (0.5 m) needed before the map's tilt is measured at all.
MIN_TILES = 60
#: Tilts steeper than this (rise over run, ~4 degrees) are a bad fit, not the arena.
MAX_TILT = 0.07


def log(*a) -> None:
    print("[model_worker]", *a, file=sys.stderr, flush=True)


def fit_ground_plane(xyz: np.ndarray, tile_m: float = 0.5) -> np.ndarray | None:
    """Tilt of the ground, ``z = a*x + b*y + c``, or None with too little map.

    cardinal-perception runs with gravity alignment off, so its odom frame can
    sit a degree or more off level (2.6 degrees by the end of the competition
    run) - over a 7 m arena that is more than a rock is tall. Each 0.5 m tile
    offers its 10th-percentile height; tiles far off the plane (rocks, walls,
    dug-out ground) are dropped and the fit repeated.
    """
    k = np.floor(xyz[:, :2] / tile_m).astype(np.int64)
    key = k[:, 0] * 1_000_003 + k[:, 1]
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    starts = np.r_[0, np.nonzero(key_s[1:] != key_s[:-1])[0] + 1, len(key_s)]
    rows = []
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a >= 10:
            s = xyz[order[a:b]]
            rows.append((s[:, 0].mean(), s[:, 1].mean(), np.percentile(s[:, 2], 10)))
    # A parked robot's first map covers a few square metres, too little to
    # tell a tilt from a gentle slope; it read 7 degrees on the competition run.
    if len(rows) < MIN_TILES:
        return None
    L = np.asarray(rows)
    A = np.c_[L[:, 0], L[:, 1], np.ones(len(L))]
    keep = np.ones(len(L), bool)
    for _ in range(5):
        c, *_ = np.linalg.lstsq(A[keep], L[keep, 2], rcond=None)
        r = L[:, 2] - A @ c
        keep = np.abs(r) < max(0.05, 2 * np.median(np.abs(r[keep])))
        if keep.sum() < MIN_TILES // 2:
            return None
    if np.hypot(c[0], c[1]) > MAX_TILT:
        return None
    return c


def estimate_floor(z: np.ndarray) -> float:
    """Densest 1 cm height in the lower part of the (levelled) map: the floor."""
    lo = np.percentile(z, 5)
    sel = z[(z >= lo - 0.1) & (z < lo + 0.5)]
    if len(sel) == 0:
        return float(np.median(z))
    hist, edges = np.histogram(sel, bins=max(1, int(round(np.ptp(sel) / 0.01))))
    i = int(hist.argmax())
    return float((edges[i] + edges[i + 1]) / 2)


class _Drop(torch.nn.Module):
    """Zero the channels the checkpoint was trained without (as train.py does)."""

    def __init__(self, model, drop):
        super().__init__()
        self.model, self.drop = model, list(drop)

    def forward(self, x):
        x = x.clone()
        x[:, self.drop] = 0
        return self.model(x)


def load_slot(spec: str, dev):
    """One slot: its checkpoint(s) as an (averaged) model and its feature set."""
    paths = [p for p in spec.split(",") if p]
    model, fs, _ = load(paths, dev)
    drop = torch.load(paths[0], map_location="cpu", weights_only=False).get("drop", [])
    if drop:
        model = _Drop(model, drop)
    return model, fs


def outline(prob, valid, q90, xs, ys, opts):
    """The live view's rock outlines (same code, same settings) for one slot."""
    thr, link, core, min_pts, max_d, max_h, min_mean, contour, on = opts
    empty = (np.zeros((0, 2), np.float32), np.zeros(0, np.int32),
             np.zeros((0, 6), np.float32), np.zeros(3))
    if not on:
        return empty
    rows, cols = np.nonzero(valid & (prob >= thr))
    if len(rows) == 0:
        return empty
    centers = np.c_[xs[cols], ys[rows], q90[rows, cols]]
    o = find_rocks(centers, prob[rows, cols].astype(np.float64), link_m=link,
                   core_points=int(core), min_points=int(min_pts), pad_m=0.5 * CELL_M,
                   max_diameter_m=max_d, max_height_m=max_h, min_mean_prob=min_mean,
                   contour_m=contour)
    stat = np.array([o.input_points, o.noise_points, o.noise_groups], np.float64)
    if not o.rocks:
        return empty[:3] + (stat,)
    rings = np.concatenate([r.polygon for r in o.rocks]).astype(np.float32)
    lens = np.array([len(r.polygon) for r in o.rocks], np.int32)
    info = np.array([[*r.center, r.prob_mean, r.area_m2, r.z_max] for r in o.rocks], np.float32)
    return rings, lens, info, stat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slots", nargs="+",
                    help="one model per slot; checkpoints joined with ',' are averaged")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--floor", type=float, default=None,
                    help="floor height after levelling (default: estimate from the map)")
    ap.add_argument("--no-level", action="store_true",
                    help="score the odom frame as it is, without taking out its tilt")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slots = [load_slot(s, dev) for s in args.slots]
    log(f"loaded {len(slots)} model(s) on {dev}: "
        + "; ".join(f"{s} ({fs})" for s, (_, fs) in zip(args.slots, slots)))

    inp, out = sys.stdin.buffer, sys.stdout.buffer
    floors: list[float] = []
    planes: list[np.ndarray] = []
    last = None
    while True:
        try:
            xyz = recv(inp)
            opts = [float(v) for v in recv(inp)]
        except EOFError:
            break
        t0 = time.perf_counter()
        if len(xyz) or last is None:
            last = score(np.asarray(xyz, np.float64).reshape(-1, 3), slots, args, planes, floors)
            planes, floors = planes[-30:], floors[-30:]
        head, slot_ms, valid, q90, probs, xs, ys = last
        replies = [outline(p, valid, q90, xs, ys, opts) for p in probs]
        head = head.copy()
        head[4] = (time.perf_counter() - t0) * 1000
        for a in (head, slot_ms, valid, q90):
            send(out, a)
        for p, r in zip(probs, replies):
            send(out, p.astype(np.float16))
            for a in r:
                send(out, a)
        out.flush()


def score(xyz, slots, args, planes, floors):
    """Level the map, build its height grid once, and score it with every slot."""
    # Level: take the ground's tilt out (a shear; at a few degrees it is
    # the same as a rotation to well under a millimetre per metre). Running
    # medians keep the tilt and floor from jumping between maps.
    if len(xyz) == 0:
        xyz = np.zeros((1, 3))
    if not args.no_level:
        c = fit_ground_plane(xyz)
        if c is not None:
            planes.append(c[:2])
    tilt = np.median(planes[-30:], axis=0) if planes else np.zeros(2)
    lev = xyz.copy()
    lev[:, 2] -= xyz[:, 0] * tilt[0] + xyz[:, 1] * tilt[1]
    if args.floor is not None:
        floor = args.floor
    else:
        floors.append(estimate_floor(lev[:, 2]))
        floor = float(np.median(floors[-30:]))
    band = (lev[:, 2] >= floor + Z_LO) & (lev[:, 2] < floor + Z_HI)
    pts = lev[band]
    if len(pts) == 0:
        pts = lev[:1]
    grid = HeightGrid.around(pts[:, :2].min(0), pts[:, :2].max(0), floor, CELL_M, MARGIN_M)
    grid.add(pts, None)
    probs, slot_ms, st = [], [], None
    for model, fs in slots:
        t = time.perf_counter()
        prob, st = predict(model, grid, dev_of(model), fs, tta=args.tta)
        probs.append(np.asarray(prob, np.float32))
        slot_ms.append((time.perf_counter() - t) * 1000)
    # Surface heights back into the (tilted) odom frame for display.
    xs, ys = grid.cell_centers()
    q90 = (st["q90_abs"] + xs[None, :] * tilt[0] + ys[:, None] * tilt[1]).astype(np.float32)
    head = np.array([grid.x0, grid.y0, grid.cell, floor, 0.0, len(xyz),
                     tilt[0], tilt[1], len(slots)], np.float64)
    return (head, np.asarray(slot_ms, np.float64), st["valid"].astype(bool), q90,
            probs, np.asarray(xs), np.asarray(ys))


def dev_of(model) -> torch.device:
    return next(model.parameters()).device


if __name__ == "__main__":
    main()
