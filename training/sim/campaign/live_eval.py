"""Grade map models the way they are used live: on the map as it grows.

    python live_eval.py CLOUD [--mode full|near|thin] [--step 5] NAME=ckpt[,ckpt] ...

CLOUD is LANCE (competition run 1) or a name in data-real/ (e.g. KSC2).
The recording is replayed in order. Every --step seconds the map built from
the returns so far is scored, and for every labelled rock we record

  seen      first moment the rock holds 30 returns (the robot can see it)
  found     first moment a fifth of its cells (at least two) are marked at 0.5
  delay     found - seen, and the robot's distance to the rock at both moments

plus the clear ground wrongly marked at every step. Modes:

  full  every return within 8 m goes in the map (what the models trained on)
  near  only returns within 2.5 m of the robot (Lance's map adds no further)
  thin  near, and one return per 2 cm box (a stand-in for Lance's own map)

Results: experiments/live/<CLOUD>-<mode>/<NAME>.json and a table.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROCKLABEL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")
THR = 0.5
SEEN_RETURNS = 30


def load_models(paths, dev):
    import torch
    from rocklabel.train.mapnet import train as tr
    from rocklabel.train.mapnet.evaluate import Ensemble
    from rocklabel.train.mapnet.grid import channels
    from rocklabel.train.mapnet.model import build
    models, fs = [], None
    for p in paths:
        ck = torch.load(p, map_location=dev, weights_only=False)
        fs = ck.get("feature_set", "base")
        m = build(len(channels(fs)), ck["arch"]).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()
        models.append(tr._DropWrap(m, ck["drop"]) if ck.get("drop") else m)
    return (models[0] if len(models) == 1 else Ensemble(models)), fs


def main():
    args = sys.argv[1:]
    mode, step = "full", 5.0
    if "--mode" in args:
        i = args.index("--mode"); mode = args[i + 1]; del args[i:i + 2]
    if "--step" in args:
        i = args.index("--step"); step = float(args[i + 1]); del args[i:i + 2]
    cname = args[0]
    global THR
    if os.environ.get("LIVE_THR"):
        THR = float(os.environ["LIVE_THR"])      # marking threshold (0.5 unless set)
        mode = f"{mode}-thr{int(round(THR * 100))}"
    specs = [a.split("=", 1) for a in args[1:]]
    specs = [(n, [os.path.join(HERE, q) if not os.path.isabs(q) else q for q in p.split(",")])
             for n, p in specs]
    sys.path.insert(0, ROCKLABEL)
    sys.path.insert(0, HERE)
    import archs
    archs.install()
    import beam
    use_beam = beam.needs_beams([q for _, p in specs for q in p])
    if use_beam:
        beam.install()      # profile+beam models: the map also keeps where beams passed
    os.chdir(ROCKLABEL)
    import numpy as np
    import torch
    from rocklabel.dataset.labeling import inside_arena, points_in_rock
    from rocklabel.train.mapnet import grade as G
    from rocklabel.train.mapnet import train as tr
    from rocklabel.train.mapnet.clouds import Cloud
    from rocklabel.train.mapnet.grid import CELL_M, HeightGrid
    from rocklabel.train.visual_audit import cell_ids, projected_rock_labels

    dev = torch.device(os.environ.get("LIVE_DEV", "cuda"))
    if cname == "LANCE":
        cloud = tr.load_cloud("LANCE")
    else:
        cloud = Cloud(os.path.join(HERE, "data-real", cname + ".npz"),
                      os.path.join(HERE, "data-real", cname + ".labels.json"))
    with np.load(os.path.join(HERE, "data-real", cname + ".npz") if cname != "LANCE"
                 else os.path.join(ROCKLABEL, "training/caches/mapnet-v1/clouds/LANCE.npz")) as z:
        scan = z["scan"]
        carve_cm = float(os.environ.get("LIVE_CARVE_CM", "0"))
        origins = z["origins"] if (use_beam or carve_cm) else None
    labels = cloud.labels
    xyz, t, bases, scan_t = cloud.xyz, cloud.t, cloud.bases, cloud.scan_t
    keep = np.ones(len(xyz), bool)
    if mode in ("near", "thin"):
        d = xyz[:, :2] - bases[scan, :2]
        keep = (d * d).sum(1) <= 2.5 ** 2
    min_m = float(os.environ.get("LIVE_MIN_M", "0"))
    if min_m > 0:
        # Drop returns closer than this to the robot (leftovers of its own body past the self-hit filter).
        d = xyz[:, :2] - bases[scan, :2]
        keep &= (d * d).sum(1) >= min_m ** 2
        mode = f"{mode}-min{int(round(min_m * 100))}"
    drop_tilt = float(os.environ.get("LIVE_DROP_TILT", "0"))
    if drop_tilt > 0:
        # Leave out scans that zwobble.py measured as tilted against the finished map
        # (and their two neighbours each side). A test of the cause, not a live method:
        # the finished map is not known while driving.
        zt = np.load(os.path.join(HERE, "experiments", "look", f"ztilt-{cname}.npy"))
        bad = np.zeros(len(scan_t), bool)
        k = np.clip(np.searchsorted(scan_t, zt[zt[:, 1] > drop_tilt, 0]), 0, len(scan_t) - 1)
        for o in range(-2, 3):
            bad[np.clip(k + o, 0, len(scan_t) - 1)] = True
        keep &= ~bad[scan]
        print(f"dropping {int(bad.sum())} of {len(scan_t)} scans as tilted over {drop_tilt} deg", flush=True)
        mode = f"{mode}-notilt{int(round(drop_tilt * 10))}"
    if mode.startswith("thin"):
        idx = np.flatnonzero(keep)
        v = np.floor(xyz[idx] / 0.02).astype(np.int64)
        key = (v[:, 0] + 5000) * 100_000_000 + (v[:, 1] + 5000) * 10_000 + (v[:, 2] + 5000)
        _, first = np.unique(key, return_index=True)      # points are in time order
        keep = np.zeros(len(xyz), bool)
        keep[idx[first]] = True
    xyz, t = xyz[keep], t[keep]
    scan_kept = scan[keep] if (use_beam or carve_cm) else None     # each kept return's scan, for its beam
    if carve_cm:
        mode = f"{mode}-carve{int(carve_cm)}"
    scan_all = scan[keep]
    scan_check = float(os.environ.get("LIVE_SCAN_CHECK", "0"))
    if scan_check > 0:
        mode = f"{mode}-check{int(round(scan_check * 10))}"
    bright = None if cloud.brightness is None else cloud.brightness[keep]
    print(f"{cname} [{mode}]: {len(xyz):,} of {len(keep):,} returns used", flush=True)

    # Per rock: when it is first seen (30 returns on it), its cells, its centre.
    rocks = []
    for rock in labels.rocks:
        c = np.asarray(rock.center[:2], float)
        r = float(rock.radius) + 0.1
        near = np.flatnonzero((np.abs(cloud.xyz[:, 0] - c[0]) <= r) & (np.abs(cloud.xyz[:, 1] - c[1]) <= r))
        on = near[points_in_rock(cloud.xyz[near].astype(np.float64), rock)]
        # 'seen' and the rock's cells use every return, whatever the map mode keeps.
        ts = np.sort(cloud.t[on])
        cells = {tuple(k) for k in cell_ids(cloud.xyz[on][:, :2], G.CELL_OUT_M)}
        rocks.append({"id": rock.id, "rock": rock, "c": c, "cells": cells,
                      "t_seen": float(ts[SEEN_RETURNS - 1]) if len(ts) >= SEEN_RETURNS else None,
                      "need": max(2, int(np.ceil(0.2 * len(cells))))})

    def dist_at(tt, c):
        k = int(np.clip(np.searchsorted(scan_t, tt), 0, len(scan_t) - 1))
        return float(np.linalg.norm(bases[k, :2] - c))

    persist = int(os.environ.get("LIVE_PERSIST_S", "0"))
    if persist:
        # A cell may only be marked once it has been hit on this many different seconds:
        # a burst from one misplaced scan is not a rock.
        mode = f"{mode}-persist{persist}"
    min_ret = int(os.environ.get("LIVE_MIN_RETURNS", "0"))
    if min_ret:
        mode = f"{mode}-ret{min_ret}"      # a 10 cm cell needs this many returns before it can be marked
    key_of = lambda ids: (ids[:, 0].astype(np.int64) + 2000) * 4000 + (ids[:, 1].astype(np.int64) + 2000)
    lo, hi = labels.arena.min(0), labels.arena.max(0)
    steps = np.arange(step, float(scan_t[-1]) + step, step)
    out_dir = os.path.join(HERE, "experiments", "live", f"{cname}-{mode}")
    os.makedirs(out_dir, exist_ok=True)
    table = []
    for name, paths in specs:
        model, fs = load_models(paths, dev)
        beams = beam.wants(fs) or bool(carve_cm)
        grid = (beam.BeamGrid if beams else HeightGrid).around(lo, hi, cloud.floor_z, CELL_M, 1.5)
        if beams:
            grid.device = dev
        a = 0
        secs = np.zeros(4000 * 4000, np.int32)
        n_checked = n_dropped = 0
        found = {r["id"]: None for r in rocks}
        line = []
        for ts_ in steps:
            b = int(np.searchsorted(t, ts_, "right"))
            if b > a and min_ret:
                np.add.at(secs, key_of(cell_ids(xyz[a:b, :2], G.CELL_OUT_M)), 1)
            if b > a and persist:
                kk = key_of(cell_ids(xyz[a:b, :2], G.CELL_OUT_M)) * 100000 + np.floor(t[a:b]).astype(np.int64)
                np.add.at(secs, np.unique(kk) // 100000, 1)
            if b > a and scan_check > 0:
                # Scan check, usable on the robot: before a scan goes into the map, fit a plane
                # to how far its flat-ground returns sit from the map so far. A scan that is
                # tilted more than scan_check degrees against the map is left out.
                from rocklabel.train.mapnet.grid import DZ_M, Z_LO
                cnt = grid.hist.sum(1)
                cum = grid.hist.cumsum(1)
                rank = lambda q: (cum < np.ceil(cnt[:, None] * q)).sum(1)
                flat_ok = (cnt >= 40) & ((rank(0.9) - rank(0.1)) * DZ_M < 0.08)
                medz = grid.floor_z + Z_LO + (rank(0.5) + 0.5) * DZ_M
                p, sk = xyz[a:b], scan_all[a:b]
                cc = np.floor((p[:, 0] - grid.x0) / grid.cell).astype(np.int64)
                rr = np.floor((p[:, 1] - grid.y0) / grid.cell).astype(np.int64)
                ci = np.clip(rr, 0, grid.h - 1) * grid.w + np.clip(cc, 0, grid.w - 1)
                dxy = (p[:, :2] - bases[sk, :2]).astype(np.float64)
                use = (cc >= 0) & (cc < grid.w) & (rr >= 0) & (rr < grid.h) & flat_ok[ci] & (np.abs(dxy) < 5).all(1)
                bad_scan = np.zeros(0, bool)
                if use.sum() > 1000:
                    k0 = int(sk.min()); kk = sk[use] - k0; nk = int(sk.max()) - k0 + 1
                    dx, dy, rs = dxy[use, 0], dxy[use, 1], (p[use, 2] - medz[ci[use]]).astype(np.float64)
                    S = lambda wgt: np.bincount(kk, wgt, nk)
                    one = np.ones_like(dx)
                    A = np.stack([np.stack([S(dx * dx), S(dx * dy), S(dx)], -1), np.stack([S(dx * dy), S(dy * dy), S(dy)], -1),
                                  np.stack([S(dx), S(dy), S(one)], -1)], -2)
                    rhs = np.stack([S(dx * rs), S(dy * rs), S(rs)], -1)
                    okk = (S(one) >= 150) & (np.linalg.det(A) > 1e-3)
                    sol = np.zeros((nk, 3)); sol[okk] = np.linalg.solve(A[okk] + 1e-9 * np.eye(3), rhs[okk][..., None])[..., 0]
                    bad_scan = np.degrees(np.arctan(np.hypot(sol[:, 0], sol[:, 1]))) > scan_check
                    good_ret = ~bad_scan[sk - k0]
                    n_checked += int(okk.sum()); n_dropped += int(bad_scan.sum())
                else:
                    good_ret = np.ones(b - a, bool)
                grid.add(p[good_ret].astype(np.float64), None)
                a = b
            if b > a:
                grid.add(xyz[a:b].astype(np.float64), None if bright is None else bright[a:b],
                         *(((scan_kept[a:b], origins),) if beams else ()))
                a = b
            if bright is None:
                grid.has_bright = False
            full_hist = grid.hist
            if carve_cm:
                # Phantom removal: a return standing more than carve_cm above a height
                # that beams crossed its cell at was not solid (dust, a misplaced scan).
                from rocklabel.train.mapnet.grid import DZ_M, NBINS, Z_LO
                ceil, _ = grid.beam_fine()
                top = Z_LO + (np.arange(NBINS) + 0.5) * DZ_M
                gone = top[None, :] > (ceil.reshape(-1, 1) + carve_cm / 100.0)
                grid.hist = np.where(gone, 0, full_hist).astype(full_hist.dtype)
            with torch.no_grad():
                prob, st = G.predict(model, grid, dev, fs)
            cm = G.to_cells(prob, st, grid)
            grid.hist = full_hist
            hot = (cm.probabilities >= THR) & inside_arena(cm.positions, labels.arena)
            if persist or min_ret:
                hot &= secs[key_of(np.asarray(cm.cell_ids))] >= (persist or min_ret)
            fp = projected_rock_labels(cm.positions, labels.rocks, 0.05)
            false_cells = int((hot & (fp == 0)).sum())
            cov = []
            for r in rocks:
                if r["t_seen"] is None or r["t_seen"] > ts_:
                    continue
                on = hot & points_in_rock(cm.positions, r["rock"])
                n = len({tuple(k) for k in cm.cell_ids[on]} & r["cells"])
                cov.append(n / max(len(r["cells"]), 1))
                if found[r["id"]] is None and n >= r["need"]:
                    found[r["id"]] = float(ts_)
            line.append({"t": float(ts_), "false": false_cells,
                         "seen": len(cov), "mean_cov": float(np.mean(cov)) if cov else None})
        per = []
        for r in rocks:
            ts0, tf = r["t_seen"], found[r["id"]]
            per.append({"rock": r["id"], "t_seen": ts0, "t_found": tf,
                        "delay_s": None if (ts0 is None or tf is None) else max(tf - ts0, 0.0),
                        "dist_seen": None if ts0 is None else dist_at(ts0, r["c"]),
                        "dist_found": None if tf is None else dist_at(tf, r["c"])})
        seen = [p for p in per if p["t_seen"] is not None]
        got = [p for p in seen if p["t_found"] is not None]
        fl = np.array([x["false"] for x in line])
        covs = np.array([x["mean_cov"] for x in line if x["mean_cov"] is not None])
        res = {"rocks_seen": len(seen), "rocks_found": len(got),
               "median_delay_s": float(np.median([p["delay_s"] for p in got])) if got else None,
               "mean_delay_s": float(np.mean([p["delay_s"] for p in got])) if got else None,
               "median_dist_found": float(np.median([p["dist_found"] for p in got])) if got else None,
               "median_dist_seen": float(np.median([p["dist_seen"] for p in seen])) if seen else None,
               "false_mean": float(fl.mean()), "false_max": int(fl.max()), "false_end": int(fl[-1]),
               "cov_time_avg": float(covs.mean()) if len(covs) else None,
               "cov_end": line[-1]["mean_cov"], "per_rock": per, "timeline": line}
        if scan_check > 0:
            res["scans_checked"], res["scans_dropped"] = n_checked, n_dropped
            print(f"scan check: {n_dropped} of {n_checked} checked scans left out", flush=True)
        json.dump(res, open(os.path.join(out_dir, name + ".json"), "w"), indent=1)
        table.append((name, res))
        print(name, "done", flush=True)
    print(f"\n{cname} [{mode}], threshold {THR}, step {step:.0f}s")
    print(f"{'model':24s} found  delay med/mean s  dist seen->found m | false mean/max/end | coverage time-avg/end")
    for name, r in table:
        f = lambda v, p="5.1f": "  -  " if v is None else format(v, p)
        print(f"{name:24s} {r['rocks_found']:2d}/{r['rocks_seen']:<2d}  {f(r['median_delay_s'])} /{f(r['mean_delay_s'])}    "
              f"{f(r['median_dist_seen'], '4.2f')} -> {f(r['median_dist_found'], '4.2f')}        | "
              f"{r['false_mean']:5.1f} /{r['false_max']:4d} /{r['false_end']:4d}  | "
              f"{f(r['cov_time_avg'], '4.2f')} / {f(r['cov_end'], '4.2f')}")
    for name, r in table[:1]:
        print(f"\nper rock, {name}:")
        for p in r["per_rock"]:
            g = lambda v, p_="6.1f": "   -  " if v is None else format(v, p_)
            print(f"  rock {p['rock']:>2}: seen {g(p['t_seen'])}s at {g(p['dist_seen'], '4.2f')} m | "
                  f"found {g(p['t_found'])}s at {g(p['dist_found'], '4.2f')} m | delay {g(p['delay_s'])}s")


if __name__ == "__main__":
    main()
