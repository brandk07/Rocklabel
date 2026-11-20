"""Rock / crater / trench network (the small 3 cm map network from the proof of
concept) trained on simulated maps, graded on the real maps.

    python train_poc.py maps        # fuse every collected run into maps (slow, parallel)
    python train_poc.py             # train every arm below; finished ones are skipped
    python train_poc.py table       # print the results table

Graded on: the real competition map "ksc" (never trained on; its trench labels
are not trusted), the four real court scans (in-sample for arms that train on
them), and simulated runs held back from training (HELD).
"""
import glob
import json
import os
import sys
import time

import numpy as np

import fuse
from fuse import poc

sys.path.insert(0, fuse.POC_DIR)
import transfer_check as tc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "experiments", "poc")
KINDS = ("rock", "crater", "trench")
NOISE = "random_noise3"
#: Runs never trained on, for the simulated-side grade (index within the set).
HELD = {"drive-rough": (20, 24), "mine-rough": (10, 12)}
SEEDS = (42, 43)

# name: (simulated sets as (set, first, last), train on court too?, steps, width)
ARMS = {
    "court":            ([], True, 1500, 16),
    "sim-drive10":      ([("drive-rough", 0, 10)], False, 3000, 16),
    "sim-drive20":      ([("drive-rough", 0, 20)], False, 3000, 16),
    "sim-mine10":       ([("mine-rough", 0, 10)], False, 3000, 16),
    "sim-both30":       ([("drive-rough", 0, 20), ("mine-rough", 0, 10)], False, 3000, 16),
    "sim-both30-w32":   ([("drive-rough", 0, 20), ("mine-rough", 0, 10)], False, 6000, 32),
    "sim-both30+court": ([("drive-rough", 0, 20), ("mine-rough", 0, 10)], True, 3000, 16),
}


def run_dirs(sset):
    ds = [d for d in glob.glob(os.path.join(HERE, "data", sset, "*-s*"))
          if os.path.exists(os.path.join(d, "raw.npz"))]
    return sorted(ds, key=lambda d: int(d.rsplit("-s", 1)[1]))


def windows(run):
    end = float(run.scan_t[-1])
    return ((0.0, end), (0.0, 0.55 * end), (0.45 * end, end))


def make_maps(d):
    """Three windows per run, each with its own position-error draw."""
    run = fuse.Run(d)
    seed = int(run.info["seed"])
    names = []
    for k, (t0, t1) in enumerate(windows(run)):
        noise = getattr(fuse, NOISE)(np.random.default_rng(seed * 10 + k + 7))
        names.append(run.make_map(tag=f"n3w{k}", t0=t0, t1=t1, noise=noise, seed=seed * 10 + k))
    return names


def load(sset, a, b):
    maps = []
    for d in run_dirs(sset)[a:b]:
        for name in make_maps(d):
            m = poc.Map(name)
            m.name = name.replace("-", "_")
            maps.append(m)
    return maps


def train(name, sims, court, tests, steps, width, seed):
    import torch
    out = os.path.join(OUT, f"{name}-seed{seed}")
    if os.path.exists(os.path.join(out, "results.json")):
        return
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda")
    ki = [poc.KINDS.index(k) for k in KINDS]
    model = poc.make_model(len(KINDS), width).to(device)
    maps = sims + (court * max(len(sims) // 8, 1) if court else [])
    tensors = [(torch.from_numpy(m.x).to(device), torch.from_numpy(m.y[ki]).to(device))
               for m in maps]
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    t0 = time.monotonic()
    for _ in range(steps):
        model.train()
        x, y = tc.sample_batch(maps, tensors, rng, 16, 128, device, train_sim_ranges(),
                               train_sim_ranges())
        loss = poc.loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    torch.save({"model": model.state_dict(), "kinds": KINDS, "width": width},
               os.path.join(out, "last.pt"))
    rows = []
    for m in tests:
        prob = poc.predict(model, m, device)
        probs = {k: prob[i] for i, k in enumerate(KINDS)}
        if m.name == "ksc":
            poc.save_picture(probs, m, os.path.join(out, "ksc.png"))
        for k in KINDS:
            res = poc.grade(probs[k], m, k)
            if res:
                rows.append({"check": name, "kind": k, "seed": seed, "test": m.name, **res})
    json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(f"{name} seed {seed}: {time.monotonic() - t0:.0f}s  " + "; ".join(
        f"{r['kind']} {r['found']}/{r['objects']} cov {r['mean_coverage']:.2f} "
        f"false {r['false_cells']}" for r in rows if r["test"] == "ksc"), flush=True)


class train_sim_ranges(dict):
    def __missing__(self, key):
        return (0.8, 1.3)


def table():
    rows = []
    for p in glob.glob(os.path.join(OUT, "*", "results.json")):
        rows += json.load(open(p))
    arms = list(dict.fromkeys(r["check"] for r in sorted(rows, key=lambda r: list(ARMS).index(
        r["check"]) if r["check"] in ARMS else 99)))

    def cell(arm, group, kind):
        sel = [r for r in rows if r["check"] == arm and r["kind"] == kind and group(r["test"])]
        if not sel:
            return "      -      "
        seeds = sorted({r["seed"] for r in sel})
        n = len(seeds)
        found = sum(r["found"] for r in sel) / n
        objs = sum(r["objects"] for r in sel) / n
        cov = np.mean([r["mean_coverage"] for r in sel])
        false = sum(r["false_cells"] for r in sel) / n
        return f"{found:4.1f}/{objs:<3.0f} {cov * 100:3.0f}% {false:5.0f}"

    groups = (("real competition", lambda t: t == "ksc"),
              ("real court x4", lambda t: t in tc.COURT),
              ("held-back sim", lambda t: t.startswith("sim")))
    for kind in KINDS:
        print(f"\n{kind}:   found/of  coverage  false cells")
        print(f"{'arm':20s} " + " | ".join(f"{g:^19s}" for g, _ in groups))
        for arm in arms:
            print(f"{arm:20s} " + " | ".join(f"{cell(arm, fn, kind):^19s}" for _, fn in groups))


def main():
    held = [m for s, (a, b) in HELD.items() for m in load(s, a, b)
            if m.name.endswith("w0")]
    court = [poc.Map(s) for s in tc.COURT]
    tests = [poc.Map("ksc")] + court + held
    cache = {}
    for name, (sets, use_court, steps, width) in ARMS.items():
        sims = []
        for key in sets:
            if key not in cache:
                cache[key] = load(*key)
            sims += cache[key]
        for seed in SEEDS:
            train(name, sims, court if use_court else [], tests, steps, width, seed)
    table()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "maps":
        from multiprocessing import Pool
        dirs = [d for s in sys.argv[2:] or ["drive-rough", "mine-rough"] for d in run_dirs(s)]
        with Pool(int(os.environ.get("JOBS", "4"))) as pool:
            for names in pool.imap_unordered(make_maps, dirs):
                print(names[0], flush=True)
    elif cmd == "table":
        os.chdir(poc.ROOT)
        table()
    else:
        os.chdir(poc.ROOT)
        main()
