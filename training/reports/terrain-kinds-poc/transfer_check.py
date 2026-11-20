"""Why did the court-trained networks fail on the competition run?

Three quick checks, all with the rock + crater network from ``poc.py``:

  size     court scans only, but crops are zoomed and stretched far more, so
           court rocks and craters appear as large as the competition ones.
           If this alone fixes it, the failure was object size.
  split    the competition map is cut in two (west / east at the median rock).
           Train on the court scans plus one half, grade on the other half.
           If this fixes it, the failure was missing competition-like data.
  ksconly  the same split without any court scans, to see what the court
           scans add on top.

    python transfer_check.py            # every check, seeds 42 43
    python transfer_check.py collect    # table only
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poc  # noqa: E402

OUT = os.path.join(poc.ROOT, "training", "experiments", "terrain-kinds-poc-transfer")
COURT = ("scan1", "scan2", "scan3", "scan4")
KINDS = ("rock", "crater")
GUARD_M = 0.3


def region(m: poc.Map, side: str, split_x: float) -> poc.Map:
    """A copy of ``m`` whose targets and objects exist only on one side."""
    r = copy.copy(m)
    xs = m.x0 + (np.arange(m.w) + 0.5) * poc.CELL_M
    keep = (xs < split_x - GUARD_M / 2) if side == "west" else (xs > split_x + GUARD_M / 2)
    r.y = m.y.copy()
    r.y[:, :, ~keep] = poc.IGNORE
    r.seen = m.seen & keep[None, :]
    cols = lambda cells: cells % m.w  # noqa: E731
    r.objects = {k: [(i, c) for i, c in v if len(c) and keep[cols(c)].mean() > 0.5]
                 for k, v in m.objects.items()}
    cx = m.centres[:, 0]
    r.centres = m.centres[(cx < split_x) if side == "west" else (cx > split_x)]
    r.name = f"{m.name}-{side}"
    return r


def sample_batch(maps, tensors, rng, batch, size, device, zoom, stretch):
    """``poc.sample_batch`` with the zoom and height-stretch ranges exposed."""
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
            cx, cy = m.x0 + (cc[j] + 0.5) * poc.CELL_M, m.y0 + (rr[j] + 0.5) * poc.CELL_M
        z, st = zoom[m.name.split("-")[0]], stretch[m.name.split("-")[0]]
        ang = rng.uniform(0, 2 * np.pi)
        s = float(np.exp(rng.uniform(np.log(z[0]), np.log(z[1]))))
        flip = -1.0 if rng.random() < 0.5 else 1.0
        half = size * poc.CELL_M / 2 / s
        u = torch.linspace(-1, 1, size, device=device)
        vv, uu = torch.meshgrid(u, u, indexing="ij")
        px = cx + half * (np.cos(ang) * uu - np.sin(ang) * vv * flip)
        py = cy + half * (np.sin(ang) * uu + np.cos(ang) * vv * flip)
        gx = (px - m.x0) / (m.w * poc.CELL_M) * 2 - 1
        gy = (py - m.y0) / (m.h * poc.CELL_M) * 2 - 1
        grid = torch.stack([gx, gy], -1)[None].float()
        x = F.grid_sample(tx[None], grid, mode="nearest", padding_mode="zeros",
                          align_corners=False)[0]
        y = F.grid_sample((ty[None].float() + 1), grid, mode="nearest",
                          padding_mode="zeros", align_corners=False)[0] - 1
        hs = float(np.exp(rng.uniform(np.log(st[0]), np.log(st[1]))))
        x = x.clone()
        x[2:] = (x[2:] * hs + torch.randn_like(x[2:]) * float(rng.uniform(0, 0.1)) * x[:1])
        x[2:5] = x[2:5].clamp(-poc.CLIP_M * 10, poc.CLIP_M * 10)
        xs.append(x)
        ys.append(y.long())
    return torch.stack(xs), torch.stack(ys)


def run(name, train_maps, test_maps, seed, zoom, stretch, steps=1500):
    import torch
    out = os.path.join(OUT, f"{name}-seed{seed}")
    if os.path.exists(os.path.join(out, "results.json")):
        return
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ki = [poc.KINDS.index(k) for k in KINDS]
    tensors = [(torch.from_numpy(m.x).to(device), torch.from_numpy(m.y[ki]).to(device))
               for m in train_maps]
    model = poc.make_model(len(KINDS), 16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    t0 = time.monotonic()
    for _ in range(steps):
        model.train()
        x, y = sample_batch(train_maps, tensors, rng, 16, 128, device, zoom, stretch)
        loss = poc.loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    torch.save({"model": model.state_dict(), "kinds": KINDS}, os.path.join(out, "last.pt"))
    rows = []
    for m in test_maps:
        prob = poc.predict(model, m, device)
        probs = {k: prob[i] for i, k in enumerate(KINDS)}
        poc.save_picture(probs, m, os.path.join(out, f"{m.name}.png"))
        for k in KINDS:
            res = poc.grade(probs[k], m, k)
            if res:
                rows.append({"check": name, "kind": k, "seed": seed, "test": m.name, **res})
    json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(f"{name} seed {seed}: {time.monotonic() - t0:.0f}s  "
          + "; ".join(f"{r['test']} {r['kind']} {r['found']}/{r['objects']} "
                      f"cov {r['mean_coverage']:.2f} false {r['false_cells']} gap {r['gap']:.2f}"
                      for r in rows), flush=True)


def collect():
    rows = []
    for d, _dirs, files in sorted(os.walk(OUT)):
        if "results.json" in files:
            rows += json.load(open(os.path.join(d, "results.json")))
    groups = {}
    for r in rows:
        groups.setdefault((r["check"], r["test"], r["kind"]), []).append(r)
    print("\n| check | graded on | kind | found | covered | false cells | covered at 200 false | blank |")
    print("|---|---|---|---|---|---|---|---|")
    for (check, test, kind), rs in groups.items():
        mean = lambda key: float(np.mean([r[key] for r in rs]))  # noqa: E731
        print(f"| {check} | {test} | {kind} | {mean('found'):.1f} of {rs[0]['objects']} "
              f"| {mean('mean_coverage'):.0%} | {int(np.median([r['false_cells'] for r in rs]))} "
              f"| {mean('coverage_at_200_false'):.0%} "
              f"| {sum(r['gap'] < 0.2 for r in rs)} of {len(rs)} |")


def main():
    if sys.argv[1:] == ["collect"]:
        return collect()
    court = [poc.Map(n) for n in COURT]
    ksc = poc.Map("ksc")
    rock_x = np.array([np.median(ksc.x0 + ((c % ksc.w) + 0.5) * poc.CELL_M)
                       for _i, c in ksc.objects["rock"]])
    split_x = float(np.median(rock_x))
    west, east = region(ksc, "west", split_x), region(ksc, "east", split_x)
    for r in (west, east):
        print(r.name, {k: len(v) for k, v in r.objects.items()}, flush=True)
    plain = {n: (0.8, 1.3) for n in COURT + ("ksc",)}
    # Court rocks are 11-29 cm wide and 7-18 cm tall; the competition ones are
    # 27-66 cm and 15-60 cm. Zooming court crops up to 3x and stretching
    # heights up to 3.5x covers that range.
    big_zoom = {**{n: (0.8, 3.0) for n in COURT}, "ksc": (0.8, 1.3)}
    big_stretch = {**{n: (0.8, 3.5) for n in COURT}, "ksc": (0.8, 1.3)}
    for seed in (42, 43):
        run("size: court only, zoomed + stretched", court, [ksc], seed, big_zoom, big_stretch)
        run("split: court + ksc west", court + [west], [east], seed, plain, plain)
        run("split: court + ksc east", court + [east], [west], seed, plain, plain)
        run("ksconly: ksc west", [west], [east], seed, plain, plain)
        run("ksconly: ksc east", [east], [west], seed, plain, plain)
        run("both: court zoomed + ksc west", court + [west], [east], seed, big_zoom, big_stretch)
        run("both: court zoomed + ksc east", court + [east], [west], seed, big_zoom, big_stretch)
    collect()


if __name__ == "__main__":
    os.chdir(poc.ROOT)
    sys.path.insert(0, poc.ROOT)
    main()
