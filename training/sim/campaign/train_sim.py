"""Does training on simulated maps help on the real ones?

Same network, loss and grading as the terrain proof of concept. Every arm is
graded on the real competition map (never trained on) and on the four court
scans.

  court            the four real court scans only (the baseline that failed)
  sim              simulated maps only
  sim+court        both mixed in every batch
  sim->court       simulated maps first, then the court scans at a lower rate

    python train_sim.py [runs_dir]         # seeds 42 43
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

RUNS = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "runs")
OUT = os.path.join(os.path.dirname(RUNS), "experiments", "pilot")
KINDS = tc.KINDS


class Ranges(dict):
    def __missing__(self, key):
        return (0.8, 1.3)


def sim_maps():
    """Three windows per run, each with its own position-error draw."""
    maps = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*-s*"))):
        if not os.path.exists(os.path.join(d, "raw.npz")):
            continue
        run = fuse.Run(d)
        end = float(run.scan_t[-1])
        seed = int(run.info["seed"])
        for k, (t0, t1) in enumerate(((0.0, end), (0.0, 0.55 * end), (0.45 * end, end))):
            name = run.make_map(tag=f"w{k}", t0=t0, t1=t1, noise="random", seed=seed * 10 + k)
            m = poc.Map(name)
            m.name = name.replace("-", "_")
            maps.append(m)
    return maps


def train(name, stages, test_maps, seed):
    """``stages`` = [(maps, steps, lr)], run one after another on one network."""
    import torch
    out = os.path.join(OUT, f"{name}-seed{seed}")
    if os.path.exists(os.path.join(out, "results.json")):
        return
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda")
    ki = [poc.KINDS.index(k) for k in KINDS]
    model = poc.make_model(len(KINDS), 16).to(device)
    t0 = time.monotonic()
    for maps, steps, lr in stages:
        tensors = [(torch.from_numpy(m.x).to(device), torch.from_numpy(m.y[ki]).to(device))
                   for m in maps]
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
        for _ in range(steps):
            model.train()
            x, y = tc.sample_batch(maps, tensors, rng, 16, 128, device, Ranges(), Ranges())
            loss = poc.loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        del tensors
    torch.save({"model": model.state_dict(), "kinds": KINDS}, os.path.join(out, "last.pt"))
    rows = []
    for m in test_maps:
        prob = poc.predict(model, m, device)
        probs = {k: prob[i] for i, k in enumerate(KINDS)}
        if m.name == "ksc" or m.name.startswith("sim"):
            poc.save_picture(probs, m, os.path.join(out, f"{m.name.replace(':', '_')}.png"))
        for k in KINDS:
            res = poc.grade(probs[k], m, k)
            if res:
                rows.append({"check": name, "kind": k, "seed": seed, "test": m.name, **res})
    json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(f"{name} seed {seed}: {time.monotonic() - t0:.0f}s  " + "; ".join(
        f"{r['test']} {r['kind']} {r['found']}/{r['objects']} cov {r['mean_coverage']:.2f} "
        f"false {r['false_cells']}" for r in rows if r["test"] == "ksc"), flush=True)


def main():
    sims = sim_maps()
    held = [m for m in sims if "_s2:" in m.name or m.name.endswith("_s2:w0")]
    n = {k: sum(len(m.objects[k]) for m in sims) for k in poc.KINDS}
    print(f"{len(sims)} sim maps: {n}", flush=True)
    court = [poc.Map(s) for s in tc.COURT]
    ksc = poc.Map("ksc")
    tests = [ksc] + court
    for seed in (42, 43):
        train("court", [(court, 1500, 2e-3)], tests, seed)
        train("sim", [(sims, 3000, 2e-3)], tests, seed)
        train("sim+court", [(sims + court * max(len(sims) // 8, 1), 3000, 2e-3)], tests, seed)
        train("sim->court", [(sims, 3000, 2e-3), (court, 600, 5e-4)], tests, seed)
    tc.OUT = OUT
    tc.collect()


if __name__ == "__main__":
    os.chdir(poc.ROOT)
    main()
