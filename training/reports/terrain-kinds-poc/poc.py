"""Proof of concept: can a small network on the fused map mark rocks and
craters, and is one network with several outputs as good as one network each?

Rocks and craters are what is graded. Trenches are a side question: they are
learned from the court scans, where they stay put, and never graded on the
competition run, where the robot digs its pit deeper as it goes.

Deliberately small and self-contained. It borrows the map model's U-Net and
ground estimate (``rocklabel/train/mapnet``) but not its data pipeline, which
only sees 10 cm below the floor and knows one kind of label. If this shows the
idea works, the real run is the plan in ``handoff/07-two-output-model.md``.

    python poc.py clouds                      # build the fused maps (once)
    python poc.py train --arm shared ...      # one training run
    python poc.py collect                     # results.csv + results-summary.md

``run_all.sh`` is the whole experiment; ``STEPS=30 SEEDS=42 ./run_all.sh`` is
a two-minute check that it all runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "training", "caches", "terrain-kinds-poc")
RUNS = os.path.join(ROOT, "training", "experiments", "terrain-kinds-poc")

KINDS = ("rock", "crater", "trench")
#: What each training arm's network outputs. "shared" is the main question
#: (rocks and craters from one network); "shared3" adds trenches as a third
#: output, to see whether learning them helps or hurts the other two.
ARMS = {"shared": ("rock", "crater"), "shared3": KINDS,
        "rock": ("rock",), "crater": ("crater",), "trench": ("trench",)}
IGNORE = -1
CELL_M = 0.03
#: Heights further than this from the local ground are clipped: poles, people
#: and the arena wall say nothing about the ground.
CLIP_M = 0.6

#: name -> recording, label file, and the fewest scans that must have hit a
#: 3 cm voxel for it to count.
#:
#: The competition run is treated differently from the hand-held scans, for two
#: measured reasons. The ground changes while the robot works (its dig pit is
#: 17 cm deep after 12 minutes and 21 cm at the end), so only the second half
#: of the run is fused. And returns from far away skim the ground and blur it
#: (fused whole, the same pit reads 6 cm deep), so only returns within 3.5 m of
#: the robot are kept - close to what the robot's own map does.
SOURCES = {
    "scan1": ("recordings/scan1.reslam.mcap",
              "labels/nov14-reviewed/scan1.reslam.labels.json", 2, None),
    "scan2": ("recordings/scan2.reslam.mcap",
              "labels/nov14-reviewed/scan2.reslam.labels.json", 2, None),
    "scan3": ("recordings/scan3v1.reslam.mcap",
              "labels/nov14-reviewed/scan3v1.reslam.labels.json", 2, None),
    "scan4": ("recordings/scan4v1.part1.reslam.mcap",
              "labels/nov14-reviewed/scan4v1.part1.reslam.labels.json", 2, None),
    "ksc": ("recordings/archive/misc/lance_raw_data_2026_05_20-12_50_53_0.lidar.noselfhits.mcap",
            "labels/ksc-proposed/lance_raw_data_2026_05_20-12_50_53_0.lidar.noselfhits.labels.json",
            3, {"from_fraction": 0.5, "max_range_m": 3.5}),
}

#: Kinds whose outlines cannot be trusted on a recording, so they are neither
#: taught nor graded there. One outline cannot describe the competition run's
#: trenches: the robot keeps digging them.
UNGRADED = {"ksc": ("trench",)}


# --------------------------------------------------------------------------- #
# fused maps
# --------------------------------------------------------------------------- #
def build_cloud(name: str, force: bool = False) -> str:
    """Fuse a recording exactly as the labeler does, in its labels' frame."""
    out = os.path.join(CACHE, f"{name}.npz")
    if os.path.exists(out) and not force:
        return out
    from rocklabel.config import load_config
    from rocklabel.geometry.leveling import pin_level_to_labels
    from rocklabel.gui.labeler import accumulate_cloud
    from rocklabel.labels import load_labels

    rec, lab, _, limit = SOURCES[name]
    cfg = pin_level_to_labels(load_config(None), load_labels(os.path.join(ROOT, lab)).level)
    if limit is None:
        xyz, _inten, counts, _stream = accumulate_cloud(
            os.path.join(ROOT, rec), cfg, cfg["labeler"]["stride"], 1)
    else:
        from rocklabel.geometry.accumulate import VoxelAccumulator
        from rocklabel.recording.pipeline import ScanStream
        stream = ScanStream(os.path.join(ROOT, rec), cfg, stride=1, progress=False)
        start_s = stream.info.duration_s * limit["from_fraction"]
        acc, t0 = VoxelAccumulator(cfg["labeler"]["accumulator_voxel_m"]), None
        for scan in stream:
            t0 = scan.time_s if t0 is None else t0
            if scan.time_s - t0 < start_s:
                continue
            d = np.linalg.norm(scan.xyz_odom[:, :2] - scan.T_odom_base[:2, 3], axis=1)
            near = d <= limit["max_range_m"]
            acc.add(scan.xyz_odom[near],
                    None if scan.intensity is None else scan.intensity[near])
        xyz, _inten, counts = acc.result()
    os.makedirs(CACHE, exist_ok=True)
    np.savez(out, xyz=xyz.astype(np.float32), counts=counts.astype(np.int32))
    print(f"cloud {name}: {len(xyz)} voxels -> {out}", flush=True)
    return out


class Map:
    """One recording as image channels plus a target plane per kind."""

    CHANNELS = ("observed", "density", "low", "middle", "high", "spread")

    def __init__(self, name: str):
        from rocklabel.dataset.labeling import distance_to_polygon_xy, points_in_polygon_xy
        from rocklabel.labels import load_labels
        from rocklabel.train.mapnet.grid import local_ground

        rec, lab, min_hits, _ = SOURCES[name]
        self.name = name
        self.labels = load_labels(os.path.join(ROOT, lab))
        with np.load(build_cloud(name)) as z:
            xyz, counts = z["xyz"].astype(np.float64), z["counts"]
        xyz = xyz[counts >= min_hits]
        # The map is cut to the labelled area plus a margin: nothing outside
        # the arena outline is trained or graded on.
        if self.labels.arena is not None:
            lo, hi = self.labels.arena.min(0) - 1.0, self.labels.arena.max(0) + 1.0
        else:
            v = np.concatenate([_outline(r) for r in self.labels.all_labels()])
            lo, hi = v.min(0) - 2.5, v.max(0) + 2.5
        self.x0, self.y0 = float(lo[0]), float(lo[1])
        self.w = int(np.ceil((hi[0] - lo[0]) / CELL_M))
        self.h = int(np.ceil((hi[1] - lo[1]) / CELL_M))
        c = np.floor((xyz[:, 0] - self.x0) / CELL_M).astype(np.int64)
        r = np.floor((xyz[:, 1] - self.y0) / CELL_M).astype(np.int64)
        ok = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        cell, z = (r * self.w + c)[ok], xyz[ok, 2]
        n = np.bincount(cell, minlength=self.h * self.w).astype(np.float32)
        zsum = np.bincount(cell, weights=z, minlength=self.h * self.w)
        zmin = np.full(self.h * self.w, np.inf)
        zmax = np.full(self.h * self.w, -np.inf)
        np.minimum.at(zmin, cell, z)
        np.maximum.at(zmax, cell, z)
        seen = n > 0
        zmean = np.where(seen, zsum / np.maximum(n, 1), 0.0)

        # First pass of ground from every return, then drop anything far above
        # it (poles, people, walls) and estimate the ground again.
        shape = (self.h, self.w)
        g = local_ground(zmean.reshape(shape).astype(np.float32), seen.reshape(shape), CELL_M)
        keep = np.abs(z - g.reshape(-1)[cell]) <= CLIP_M
        cell, z = cell[keep], z[keep]
        n = np.bincount(cell, minlength=self.h * self.w).astype(np.float32)
        zsum = np.bincount(cell, weights=z, minlength=self.h * self.w)
        zmin[:], zmax[:] = np.inf, -np.inf
        np.minimum.at(zmin, cell, z)
        np.maximum.at(zmax, cell, z)
        seen = n > 0
        zmean = np.where(seen, zsum / np.maximum(n, 1), 0.0)
        g = local_ground(zmean.reshape(shape).astype(np.float32),
                         seen.reshape(shape), CELL_M).reshape(-1)
        v = seen.astype(np.float32)
        # Heights in tenths of a metre above the local ground, so every channel
        # sits near unit range; unseen cells read zero and channel 0 says so.
        self.x = np.stack([
            v,
            np.log1p(np.minimum(n, 16)) / 3.0,
            np.where(seen, zmin - g, 0.0) * 10,
            np.where(seen, zmean - g, 0.0) * 10,
            np.where(seen, zmax - g, 0.0) * 10,
            np.where(seen, zmax - zmin, 0.0) * 10,
        ]).reshape(len(self.CHANNELS), *shape).astype(np.float32)
        self.seen = seen.reshape(shape)

        # Targets: 1 inside an outline, IGNORE in a 5 cm shell round it and
        # wherever nothing was seen or the arena ends, 0 elsewhere. A kind the
        # label file does not call complete teaches nothing at all, and nor
        # does one listed in UNGRADED for this recording.
        xs = self.x0 + (np.arange(self.w) + 0.5) * CELL_M
        ys = self.y0 + (np.arange(self.h) + 0.5) * CELL_M
        gx, gy = np.meshgrid(xs, ys)
        cxy = np.c_[gx.ravel(), gy.ravel()]
        base = seen.copy()
        if self.labels.arena is not None:
            base &= points_in_polygon_xy(cxy, self.labels.arena)
        self.y = np.full((len(KINDS), self.h * self.w), IGNORE, np.int8)
        #: Per kind, the cell indices of each labelled object (seen cells only).
        self.objects: dict[str, list[tuple[int, np.ndarray]]] = {k: [] for k in KINDS}
        for ki, kind in enumerate(KINDS):
            if not self.labels.is_complete(kind) or kind in UNGRADED.get(name, ()):
                continue
            y = np.where(base, 0, IGNORE).astype(np.int8)
            for lab_ in self.labels.labels_of(kind):
                poly = _outline(lab_)
                lo_, hi_ = poly.min(0) - 0.06, poly.max(0) + 0.06
                near = np.flatnonzero((cxy[:, 0] >= lo_[0]) & (cxy[:, 0] <= hi_[0])
                                      & (cxy[:, 1] >= lo_[1]) & (cxy[:, 1] <= hi_[1]))
                inside = points_in_polygon_xy(cxy[near], poly)
                shell = np.zeros(len(near), bool)
                if (~inside).any():
                    shell[~inside] = distance_to_polygon_xy(cxy[near][~inside], poly) <= 0.05
                y[near[shell & (y[near] != 1)]] = IGNORE
                y[near[inside]] = 1
                self.objects[kind].append((lab_.id, near[inside & base[near]]))
            # A trench is a hole too. Calling it "not a crater" would teach
            # the crater output to tell two kinds of hole apart, and on the
            # competition run would count the robot's dig pit as a mistake.
            # So trench footprints are neither right nor wrong for craters.
            if kind == "crater":
                for lab_ in self.labels.labels_of("trench"):
                    poly = _outline(lab_)
                    lo_, hi_ = poly.min(0) - 0.06, poly.max(0) + 0.06
                    near = np.flatnonzero((cxy[:, 0] >= lo_[0]) & (cxy[:, 0] <= hi_[0])
                                          & (cxy[:, 1] >= lo_[1]) & (cxy[:, 1] <= hi_[1]))
                    hole = points_in_polygon_xy(cxy[near], poly)
                    if (~hole).any():
                        hole[~hole] = distance_to_polygon_xy(cxy[near][~hole], poly) <= 0.05
                    y[near[hole & (y[near] != 1)]] = IGNORE
            y[~base] = IGNORE
            self.y[ki] = y
        self.y = self.y.reshape(len(KINDS), *shape)
        self.centres = np.array([np.asarray(r_.center[:2], float)
                                 for r_ in self.labels.all_labels()]).reshape(-1, 2)

    def summary(self) -> str:
        parts = [f"{len(self.objects[k])} {k}{'es' if k == 'trench' else 's'}" for k in KINDS]
        return (f"{self.name}: {self.w}x{self.h} cells, {int(self.seen.sum())} seen, "
                + ", ".join(parts))


def _outline(label) -> np.ndarray:
    """A label's footprint as a polygon, whatever shape it was drawn as."""
    if label.shape == "polygon":
        return np.asarray(label.vertices, float)
    c = np.asarray(label.center[:2], float)
    if label.shape == "box":
        hx, hy = np.asarray(label.size[:2], float) / 2
        return c + np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return c + float(label.radius) * np.c_[np.cos(t), np.sin(t)]


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def make_model(n_out: int, base: int):
    import torch.nn as nn
    from rocklabel.train.mapnet.model import MapUNet
    model = MapUNet(len(Map.CHANNELS), base=base)
    model.head = nn.Conv2d(base, n_out, 1)
    return model


def sample_batch(maps, tensors, rng, batch: int, size: int, device):
    """Random crops, each turned, mirrored and resized, straight from the
    finished maps. Nearest-cell sampling, so targets stay 0 / 1 / ignore."""
    import torch
    import torch.nn.functional as F
    xs, ys = [], []
    for _ in range(batch):
        i = int(rng.integers(len(maps)))
        m, (tx, ty) = maps[i], tensors[i]
        if len(m.centres) and rng.random() < 0.6:
            cx, cy = m.centres[rng.integers(len(m.centres))] + rng.uniform(-1.0, 1.0, 2)
        else:
            rr, cc = np.nonzero(m.seen)
            j = rng.integers(len(rr))
            cx, cy = m.x0 + (cc[j] + 0.5) * CELL_M, m.y0 + (rr[j] + 0.5) * CELL_M
        ang, s = rng.uniform(0, 2 * np.pi), rng.uniform(0.8, 1.3)
        flip = -1.0 if rng.random() < 0.5 else 1.0
        # Output cell (u, v) in [-1, 1] -> source position in metres -> source
        # grid coordinates in [-1, 1].
        half = size * CELL_M / 2 / s
        u = torch.linspace(-1, 1, size, device=device)
        vv, uu = torch.meshgrid(u, u, indexing="ij")
        px = cx + half * (np.cos(ang) * uu - np.sin(ang) * vv * flip)
        py = cy + half * (np.sin(ang) * uu + np.cos(ang) * vv * flip)
        gx = (px - m.x0) / (m.w * CELL_M) * 2 - 1
        gy = (py - m.y0) / (m.h * CELL_M) * 2 - 1
        grid = torch.stack([gx, gy], -1)[None].float()
        x = F.grid_sample(tx[None], grid, mode="nearest", padding_mode="zeros",
                          align_corners=False)[0]
        # Targets ride along as floats shifted by one so that "outside the map"
        # (zero padding) comes back as IGNORE.
        y = F.grid_sample((ty[None].float() + 1), grid, mode="nearest",
                          padding_mode="zeros", align_corners=False)[0] - 1
        # Rocks and holes of other sizes: stretch the heights, add a little noise.
        hs = float(rng.uniform(0.8, 1.3))
        x = x.clone()
        x[2:] = x[2:] * hs + torch.randn_like(x[2:]) * float(rng.uniform(0, 0.1)) * x[:1]
        xs.append(x)
        ys.append(y.long())
    return torch.stack(xs), torch.stack(ys)


def loss_fn(logit, y, pos_weight: float = 3.0, dice_w: float = 0.5):
    """Per output: weighted cross-entropy plus an overlap term, over the cells
    that carry a target. Same recipe as the map model, which did not go blank."""
    import torch
    import torch.nn.functional as F
    total = logit.sum() * 0.0
    for k in range(logit.shape[1]):
        valid = y[:, k] != IGNORE
        if not valid.any():
            continue
        t = (y[:, k] == 1).float()
        lg = logit[:, k]
        total = total + F.binary_cross_entropy_with_logits(
            lg[valid], t[valid], pos_weight=torch.tensor(pos_weight, device=lg.device))
        p = torch.sigmoid(lg) * valid
        inter = (p * t).sum()
        total = total + dice_w * (1 - (2 * inter + 1) / (p.sum() + (t * valid).sum() + 1))
    return total


def predict(model, m: Map, device) -> np.ndarray:
    import torch
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(m.x)[None].to(device)))[0]
    return p.cpu().numpy()


def grade(prob: np.ndarray, m: Map, kind: str) -> dict:
    """One kind on one map. ``prob`` is that kind's plane.

    Coverage is the share of an object's seen cells the model claims. False
    cells are claimed cells that are clear ground. The gap is how much more
    confident the model is on objects than on clear ground: under 0.2 means it
    has gone blank, whatever its ranking score says.
    """
    y = m.y[KINDS.index(kind)]
    objs = [cells for _id, cells in m.objects[kind] if len(cells)]
    clear = prob[y == 0]
    if not objs or not len(clear):
        return {}
    flat = prob.reshape(-1)

    def at(th):
        cov = [float((flat[c] >= th).mean()) for c in objs]
        return cov, int((clear >= th).sum())

    cov, false = at(0.5)
    out = {"objects": len(objs), "found": int(sum(c >= 0.3 for c in cov)),
           "mean_coverage": round(float(np.mean(cov)), 3),
           "worst_coverage": round(float(np.min(cov)), 3), "false_cells": false,
           "gap": round(float(np.median(np.concatenate([flat[c] for c in objs]))
                              - np.median(clear)), 3)}
    # Coverage at a fixed cost: the lowest threshold that keeps false cells
    # under the budget. Lets two models be compared at equal false area.
    srt = np.sort(clear)[::-1]
    for budget in (50, 200):
        th = float(srt[budget]) if budget < len(srt) else 0.0
        out[f"coverage_at_{budget}_false"] = round(float(np.mean(at(max(th, 1e-6))[0])), 3)
    return out


def save_picture(probs: dict, m: Map, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ext = [m.x0, m.x0 + m.w * CELL_M, m.y0, m.y0 + m.h * CELL_M]
    fig, axs = plt.subplots(1, 4, figsize=(28, 7 * m.h / m.w + 1))
    axs[0].imshow(np.where(m.seen, m.x[3] / 10, np.nan), origin="lower", extent=ext,
                  cmap="RdBu_r", vmin=-0.15, vmax=0.15)
    axs[0].set_title(f"{m.name}: height above local ground (+-15 cm)")
    colors = {"rock": "red", "crater": "deepskyblue", "trench": "magenta"}
    for ax, kind in zip(axs[1:], KINDS):
        if kind in probs:
            ax.imshow(probs[kind], origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"{kind}: model confidence, outlines = labels")
    for ax in axs:
        for kind in KINDS:
            for lab in m.labels.labels_of(kind):
                v = _outline(lab)
                v = np.r_[v, v[:1]]
                ax.plot(v[:, 0], v[:, 1], color=colors[kind], lw=1)
        ax.set_facecolor("#333")
    plt.tight_layout()
    plt.savefig(path, dpi=60)
    plt.close(fig)


def train(args) -> int:
    import torch
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kinds = ARMS[args.arm]
    ki = [KINDS.index(k) for k in kinds]
    maps = [Map(n) for n in args.train]
    for m in maps:
        print("train on", m.summary(), flush=True)
    tensors = [(torch.from_numpy(m.x).to(device),
                torch.from_numpy(m.y[ki]).to(device)) for m in maps]
    model = make_model(len(kinds), args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.monotonic()
    for step in range(args.steps):
        model.train()
        x, y = sample_batch(maps, tensors, rng, args.batch, args.size, device)
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == args.steps - 1:
            print(f"step {step:5d}  loss {loss.item():.4f}  "
                  f"{time.monotonic() - t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "kinds": kinds, "width": args.width,
                "channels": Map.CHANNELS, "cell_m": CELL_M, "args": vars(args)},
               os.path.join(args.out, "last.pt"))
    rows = []
    for name in args.test:
        m = Map(name)
        prob = predict(model, m, device)
        probs = {k: prob[i] for i, k in enumerate(kinds)}
        save_picture(probs, m, os.path.join(args.out, f"{name}.png"))
        for k in kinds:
            res = grade(probs[k], m, k)
            if res:
                rows.append({"stage": args.stage, "arm": args.arm, "kind": k,
                             "seed": args.seed, "test": name, **res})
                print(f"{name} {k}: {res}", flush=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(rows, f, indent=1)
    return 0


#: How each arm reads in the summary table.
ARM_TEXT = {"shared": "one network: rock + crater",
            "shared3": "one network: rock + crater + trench"}


def collect(_args) -> int:
    """Gather every run's results into one table, and a short summary that
    averages the seeds: one line per test map, kind and arm."""
    rows = []
    for d, _dirs, files in sorted(os.walk(RUNS)):
        if "results.json" in files:
            rows += json.load(open(os.path.join(d, "results.json")))
    if not rows:
        print("no finished runs under", RUNS)
        return 1
    out = os.path.join(HERE, "results.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")

    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["stage"], r["test"], r["kind"], r["arm"]), []).append(r)
    order = {a: i for i, a in enumerate(ARMS)}
    lines = [
        "# Rocks, craters and trenches from the fused map: results",
        "",
        "Each line is the average over the seeds. *Found* = objects with at least",
        "30% of their footprint claimed. *Covered* = share of the footprint claimed.",
        "*False cells* = 3 cm squares of clear ground wrongly claimed (median).",
        "*Covered at 200 false* = coverage when every model is allowed the same 200",
        "false squares, so two models can be compared at equal cost. *Blank* = runs",
        "whose confidence on objects is under 0.2 above clear ground: the model",
        "ranks things correctly but nothing would light up on screen.",
        "",
        "| stage | graded on | kind | network | found | covered | false cells "
        "| covered at 200 false | blank |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (stage, test, kind, arm), rs in sorted(
            groups.items(), key=lambda kv: (kv[0][0] != "same-site", kv[0][1],
                                            KINDS.index(kv[0][2]), order[kv[0][3]])):
        mean = lambda key: float(np.mean([r[key] for r in rs]))  # noqa: E731
        lines.append(
            f"| {stage} | {test} | {kind} | {ARM_TEXT.get(arm, f'own network: {arm} only')} "
            f"| {mean('found'):.1f} of {rs[0]['objects']} | {mean('mean_coverage'):.0%} "
            f"| {int(np.median([r['false_cells'] for r in rs]))} "
            f"| {mean('coverage_at_200_false'):.0%} "
            f"| {sum(r['gap'] < 0.2 for r in rs)} of {len(rs)} |")
    summary = os.path.join(HERE, "results-summary.md")
    with open(summary, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[10:]))
    print(f"\nsummary -> {summary}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clouds", help="build the fused map of every recording")
    c.add_argument("--force", action="store_true")
    c.add_argument("names", nargs="*", default=list(SOURCES))
    t = sub.add_parser("train", help="train one network and grade it")
    t.add_argument("--arm", required=True, choices=tuple(ARMS),
                   help="'shared' = one network for rocks and craters; 'shared3' = "
                        "the same plus trenches; a kind = a network for that kind alone")
    t.add_argument("--train", nargs="+", required=True)
    t.add_argument("--test", nargs="+", required=True)
    t.add_argument("--stage", default="")
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--steps", type=int, default=1500)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--size", type=int, default=128, help="crop side in 3 cm cells")
    t.add_argument("--width", type=int, default=16, help="channels in the first layer")
    t.add_argument("--lr", type=float, default=2e-3)
    sub.add_parser("collect", help="gather results.json files into results.csv")
    a = ap.parse_args(argv)
    if a.cmd == "clouds":
        for n in a.names:
            build_cloud(n, a.force)
        return 0
    if a.cmd == "collect":
        return collect(a)
    return train(a)


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    sys.exit(main())
