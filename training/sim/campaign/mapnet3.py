"""The map model with three outputs: rock, crater, trench. Trained on simulated runs.

Same inputs, network, crops and augmentation as rocklabel/train/mapnet (the
September rock model); only the last layer has three outputs instead of one and
the labels come from the simulator's ground truth for all three kinds.

    python mapnet3.py --out experiments/mapnet3/NAME --train SIM:mine-rough:28@v2 ...
                      [--held SIM:mine-rough:28-32@v2 ...] [--epochs 12] [--seed 42]

Graded every epoch on
  * the real competition arena, rocks: the September scoring, unchanged, so the
    numbers sit in the same table as the rock-only models (summary.py);
  * the real competition arena, its one labelled crater;
  * simulated runs held back from training, all three kinds.
There is no real trench check here: the competition trench labels are not
trusted and the court recordings are not on this machine.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import mapnet_sim

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("rock", "crater", "trench")
PLURAL = {"rock": "rocks", "crater": "craters", "trench": "trenches"}
KSC_LABELS = os.path.expanduser(
    "~/Downloads/terrain-kinds-run/labels/ksc-proposed/"
    "lance_raw_data_2026_05_20-12_50_53_0.lidar.noselfhits.labels.json")


def full_labels(cloud_path: str) -> dict:
    """All three kinds' outlines for a simulated run (written once, beside its cloud)."""
    d = os.path.dirname(cloud_path)
    p = os.path.join(d, "labels-full.json")
    if not os.path.exists(p):
        import fuse
        run = fuse.Run(os.path.dirname(d))
        json.dump(run.labels(float(run.scan_t[-1])), open(p, "w"))
    if os.environ.get("SIM_LABELS") == "fixed":
        # Also mark the arena's column and rock divider as rocks (fixedobs.py).
        q = os.path.join(d, "labels-full-fixed.json")
        if not os.path.exists(q):
            import fixedobs
            fixedobs.relabel(os.path.dirname(d))
        if os.path.exists(q):
            return json.load(open(q))
    return json.load(open(p))


def objects(full: dict, kind: str) -> list:
    return [SimpleNamespace(id=o["id"], shape="polygon",
                            vertices=np.asarray(o["vertices"], float),
                            center=np.asarray(o["center"], float), radius=float(o["radius"]))
            for o in full.get(PLURAL[kind], [])]


class MultiLabel:
    """Three label images packed into one number per 1 cm cell, so the map
    model's own crop builder can carry them: digit k (base 3) is kind k's
    label, 0 clear, 1 on the object, 2 unknown. -1 = unknown for every kind."""

    def __init__(self, gpu, full: dict, lo, hi, device, known=KINDS):
        arena = np.asarray(full["arena"]["vertices"], float)
        code = 0
        for k, kind in enumerate(KINDS):
            li = gpu.LabelImage(SimpleNamespace(rocks=objects(full, kind), arena=arena), lo, hi)
            img = np.where(li.img < 0, 2, li.img) if kind in known else np.full_like(li.img, 2)
            code = code + (3 ** k) * img.astype(np.int8)
        self.x0, self.y0, self.w, self.h = li.x0, li.y0, li.w, li.h
        self.t = torch.from_numpy(code.astype(np.int8)).to(device)
        self._sample = gpu.LabelImage.sample

    def sample(self, xy):
        return self._sample(self, xy)


def decode(y: torch.Tensor):
    """Packed labels [B,S,S] -> (target [B,3,S,S] float, valid [B,3,S,S] bool)."""
    none = y < 0
    c = y.clamp(min=0)
    v = torch.stack([(c // 3 ** k) % 3 for k in range(len(KINDS))], 1)
    return (v == 1).float(), (v != 2) & ~none.unsqueeze(1)


def loss_fn(logit, y, pos_weight=3.0, dice_w=0.5):
    target, valid = decode(y)
    total = logit.sum() * 0.0
    for k in range(len(KINDS)):
        m = valid[:, k]
        if not m.any():
            continue
        lg, t = logit[:, k], target[:, k]
        bce = F.binary_cross_entropy_with_logits(
            lg[m], t[m], pos_weight=torch.tensor(pos_weight, device=lg.device))
        p = torch.sigmoid(lg) * m
        dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * m).sum() + 1)
        total = total + bce + dice_w * dice
    return total / len(KINDS)


@torch.no_grad()
def predict(model, grid, device, drop):
    """Probabilities [3,h,w] for a whole map, and its stats."""
    from rocklabel.train.mapnet.gpu import features_from_grid
    x, valid, q90 = features_from_grid(grid, device, "profile")
    x[:, drop] = 0
    model.eval()
    with torch.autocast(device_type=device.type, dtype=torch.float16):
        out = model(x).float()
    return torch.sigmoid(out)[0].cpu().numpy(), {"valid": valid, "q90_abs": q90}


def simple_grade(prob, valid, grid, objs, arena, thr=0.5):
    """Per object: share of its seen cells claimed (found if a quarter or more).
    False cells: 10 cm ground cells claimed more than 5 cm from any object."""
    from rocklabel.dataset.labeling import distance_to_polygon_xy, points_in_polygon_xy
    xs, ys = grid.cell_centers()
    gx, gy = np.meshgrid(xs, ys)
    cxy = np.c_[gx.ravel(), gy.ravel()]
    seen = valid.ravel() & points_in_polygon_xy(cxy, arena)
    pred = (prob.ravel() >= thr) & seen
    near = np.zeros(len(cxy), bool)
    cov = []
    for o in objs:
        v = o.vertices
        lo, hi = v.min(0) - 0.06, v.max(0) + 0.06
        box = np.flatnonzero((cxy[:, 0] >= lo[0]) & (cxy[:, 0] <= hi[0])
                             & (cxy[:, 1] >= lo[1]) & (cxy[:, 1] <= hi[1]))
        if not len(box):
            continue
        inside = points_in_polygon_xy(cxy[box], v)
        near[box[inside]] = True
        out = box[~inside]
        near[out[distance_to_polygon_xy(cxy[out], v) <= 0.05]] = True
        cells = box[inside & seen[box]]
        if len(cells) >= 4:
            cov.append(float(pred[cells].mean()))
    false = pred & ~near
    ids = np.unique(np.floor(cxy[false] / 0.10).astype(np.int64), axis=0)
    return {"objects": len(cov), "found": int(sum(c >= 0.25 for c in cov)),
            "coverage": float(np.mean(cov)) if cov else float("nan"), "false_cells": int(len(ids))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--held", nargs="*", default=[])
    ap.add_argument("--arch", default="unet32")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--aug", default="{}")
    a = ap.parse_args(argv)
    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=1)
    train_paths = [p for n in a.train for p in mapnet_sim.resolve(n)]
    held_paths = [p for n in a.held for p in mapnet_sim.resolve(n)]

    sys.path.insert(0, mapnet_sim.ROCKLABEL)
    os.chdir(mapnet_sim.ROCKLABEL)
    mapnet_sim._lazy_sources()
    from rocklabel.train.mapnet import gpu
    from rocklabel.train.mapnet import grade as G
    from rocklabel.train.mapnet import train as tr
    from rocklabel.train.mapnet.clouds import Cloud
    from rocklabel.train.mapnet.data import Aug
    from rocklabel.train.mapnet.grid import channels
    from rocklabel.train.mapnet.model import build

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    CH = channels("profile")
    drop = [CH.index(c) for c in ("bright_mean", "bright_max", "has_bright")]

    def sim_cloud(p):
        c = Cloud(p)
        c.name = "SIM_" + "_".join(p.split(os.sep)[-3:-1])
        return c

    sources = []
    for p in train_paths:
        c = sim_cloud(p)
        full = full_labels(p)
        src = gpu.GpuSource(c, 1.0, None, dev)
        lo, hi = src.bounds
        src.labels = MultiLabel(gpu, full, lo, hi, dev)
        cen = [o.center[:2] for k in KINDS for o in objects(full, k)]
        src.rocks = np.array(cen, float).reshape(-1, 2)
        if full.get("trenches"):
            # The label is the ground as the run ended. A map cut off earlier
            # would show intact ground under a trench label, so runs that dug
            # are always used whole (time prefixes are for drive-only runs).
            c.duration = 1e9
        sources.append(src)
    ds = gpu.GpuCrops(sources, a.size, Aug(**json.loads(a.aug)), dev, "profile")
    brng = np.random.default_rng(a.seed)

    model = build(len(CH), a.arch)
    model.head = torch.nn.Conv2d(model.head.in_channels, len(KINDS), 1)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * (a.samples // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler()
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)

    # ---- what it is graded on ----
    lance = tr.load_cloud("LANCE")
    lance_grid = G.map_grid(lance)
    lance_vis = G.visible_from_geometry(tr.LANCE_GEOMETRY, lance.labels)
    ksc = json.load(open(KSC_LABELS))
    ksc_craters = objects(ksc, "crater")
    held = []
    for p in held_paths:
        c = sim_cloud(p)
        held.append((c, G.map_grid(c), full_labels(p)))

    rows = []
    for epoch in range(a.epochs):
        model.train()
        t0 = time.monotonic()
        losses = []
        for _ in range(a.samples // a.batch):
            x, y = ds.batch(a.batch, brng)
            x[:, drop] = 0
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logit = model(x)
            loss = loss_fn(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
            losses.append(float(loss.detach()))
        row = {"epoch": epoch, "loss": round(float(np.mean(losses)), 4),
               "train_s": round(time.monotonic() - t0, 1)}
        prob, st = predict(ema, lance_grid, dev, drop)
        r = G.grade(G.to_cells(prob[0], st, lance_grid), lance.labels, lance_vis, 0.5)
        row["LANCE_cov@0.5"] = round(r["macro_coverage"], 3)
        row["LANCE_false@0.5"] = r["false_cells_footprint"]
        for b in ("1000", "500", "200", "100"):
            v = r["budgets"].get(b)
            row[f"LANCE_cov@{b}"] = None if v is None else round(v["macro_coverage"], 3)
        g = simple_grade(prob[1], st["valid"], lance_grid, ksc_craters, lance.labels.arena)
        row["LANCE_crater_cov"] = round(g["coverage"], 3)
        row["LANCE_crater_false"] = g["false_cells"]
        tot = {k: {"objects": 0, "found": 0, "cov": [], "false_cells": 0} for k in KINDS}
        for c, grid, full in held:
            hp, hst = predict(ema, grid, dev, drop)
            for k, kind in enumerate(KINDS):
                g = simple_grade(hp[k], hst["valid"], grid, objects(full, kind), c.labels.arena)
                tot[kind]["objects"] += g["objects"]
                tot[kind]["found"] += g["found"]
                tot[kind]["false_cells"] += g["false_cells"]
                if g["objects"]:
                    tot[kind]["cov"].append(g["coverage"] * g["objects"])
        for kind in KINDS:
            t = tot[kind]
            row[f"held_{kind}_found"] = f"{t['found']}/{t['objects']}"
            row[f"held_{kind}_cov"] = round(sum(t["cov"]) / max(t["objects"], 1), 3)
            row[f"held_{kind}_false"] = t["false_cells"]
        rows.append(row)
        with open(os.path.join(out, "log.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(json.dumps(row), flush=True)
    torch.save({"model": ema.state_dict(), "channels": list(CH), "arch": a.arch,
                "kinds": KINDS, "drop": drop, "feature_set": "profile", "config": vars(a)},
               os.path.join(out, "final.pt"))
    np.savez_compressed(os.path.join(out, "lance-prob.npz"), prob=prob.astype(np.float16),
                        valid=st["valid"], x0=lance_grid.x0, y0=lance_grid.y0,
                        cell=lance_grid.cell)
    G.save(r, os.path.join(out, "lance-final"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
