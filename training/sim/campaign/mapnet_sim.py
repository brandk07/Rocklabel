"""Feed simulated runs to the map model (rocklabel/train/mapnet), unchanged.

The map model is the best rock finder this project has trained. It learns from
"clouds": every return of a recording in the world frame with its time. This
writes one such cloud per simulated run (with the robot-position error model
from fuse.py applied), plus a label file from the simulator's ground truth,
and then runs the map model's own training and arena grading on them.

    VARIANT=v2 python mapnet_sim.py clouds data/drive-rough data/mine-rough   # once per set
    python mapnet_sim.py train --out experiments/mapnet/NAME --train SIM:drive-rough:30 VB2 ...

A training name ``SIM:<set>:<n>`` means the first n runs of that set;
``SIM:<set>:<a>-<b>`` runs a to b-1; add ``@v2`` to pick a cloud variant. Everything after ``train`` is passed to
``rocklabel-train mapnet-train``. Run with the Rocklabel Python.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROCKLABEL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")
Z_LO, Z_HI, MAX_RANGE_M = -0.10, 0.60, 8.0      # the map model's own band and range
POINTS = 2_000_000                              # per run, about one volleyball recording


def run_dirs(set_dir: str) -> list[str]:
    ds = [d for d in glob.glob(os.path.join(set_dir, "*-s*"))
          if os.path.exists(os.path.join(d, "raw.npz"))]
    return sorted(ds, key=lambda d: int(d.rsplit("-s", 1)[1]))


#: How a recording is turned into a cloud. ``cap`` keeps at most that many
#: returns per 2.5 cm cell (the real 35-minute map has hundreds per cell and the
#: model's density channel stops counting at 64); without it a flat random
#: sample of POINTS is kept. ``noise`` picks the robot-position error model.
VARIANTS = {"v1": {"dir": "mapnet", "cap": None, "noise": "random_noise"},
            "v1c": {"dir": "mapnet-v1c", "cap": 64, "noise": "random_noise"},
            "v2": {"dir": "mapnet-v2", "cap": 64, "noise": "random_noise2"},
            # v2 plus tilt bursts measured on the real run (fuse.random_noise5).
            "v5": {"dir": "mapnet-v5", "cap": 64, "noise": "random_noise5"},
            # v3 also always keeps each cell's highest return, so thinning to
            # the cap does not hide the stray returns a dense map would show.
            "v3": {"dir": "mapnet-v3", "cap": 64, "noise": "random_noise3", "keep_top": True}}


def _cap_per_cell(xyz, cap, rng, keep_top=False):
    cell = (np.floor(xyz[:, 0] / 0.025).astype(np.int64) * 100_003
            + np.floor(xyz[:, 1] / 0.025).astype(np.int64))
    key = rng.random(len(xyz))
    if keep_top:
        o = np.lexsort((-xyz[:, 2], cell))
        key[o[np.r_[True, cell[o][1:] != cell[o][:-1]]]] = -1.0
    order = np.lexsort((key, cell))
    c = cell[order]
    start = np.r_[0, np.flatnonzero(c[1:] != c[:-1]) + 1]
    rank = np.arange(len(c)) - np.repeat(start, np.diff(np.r_[start, len(c)]))
    return np.sort(order[rank < cap])


def build(run_dir: str, variant: str = "v1", force: bool = False) -> str:
    """Write ``<run>/<variant dir>/cloud.npz`` and ``labels.json``; returns the cloud path."""
    import fuse
    var = VARIANTS[variant]
    out = os.path.join(run_dir, var["dir"])
    cloud, lab = os.path.join(out, "cloud.npz"), os.path.join(out, "labels.json")
    if os.path.exists(cloud) and os.path.exists(lab) and not force:
        return cloud
    os.makedirs(out, exist_ok=True)
    run = fuse.Run(run_dir)
    seed = int(run.info["seed"])
    rng = np.random.default_rng(seed + 31)
    noise = getattr(fuse, var["noise"])(rng)
    floor = float(np.median(run.surface(0.0)))
    xs, ts, owner, origins, bases, times = [], [], [], [], [], []
    for k, (t, pw, origin, base) in enumerate(run.scans(noise=noise, seed=seed + 32,
                                                        max_range=MAX_RANGE_M)):
        keep = (pw[:, 2] >= floor + Z_LO) & (pw[:, 2] <= floor + Z_HI)
        origins.append(origin)
        times.append(t)
        bases.append(base)
        xs.append(pw[keep].astype(np.float32))
        ts.append(np.full(int(keep.sum()), t, np.float32))
        owner.append(np.full(int(keep.sum()), k, np.int32))
    xyz, t, scan = np.concatenate(xs), np.concatenate(ts), np.concatenate(owner)
    pick = None
    if var["cap"]:
        pick = _cap_per_cell(xyz, var["cap"], rng, var.get("keep_top", False))
    elif len(xyz) > POINTS:
        pick = np.sort(rng.choice(len(xyz), POINTS, replace=False))
    if pick is not None:
        xyz, t, scan = xyz[pick], t[pick], scan[pick]
    full = run.labels(float(run.scan_t[-1]))
    # The map model's own (older) label format: rock outlines and the arena.
    json.dump({"schema_version": 5, "mcap_file": "", "run_id": full["run_id"],
               "odom_frame": "gz_map", "intensity_available": False,
               "accumulator_voxel_m": 0.03, "arena": full["arena"],
               "rocks": [{k: r[k] for k in ("id", "shape", "center", "radius", "vertices",
                                            "z_range")} for r in full["rocks"]]},
              open(lab, "w"))
    scan_t = np.asarray(times, np.float64) - float(run.scan_t[0])
    np.savez(cloud, xyz=xyz, intensity=np.zeros(len(xyz), np.float16),
             t=t - np.float32(run.scan_t[0]), scan=scan,
             origins=np.asarray(origins, np.float32), bases=np.asarray(bases, np.float32),
             scan_t=scan_t, floor_z=floor, has_intensity=False,
             recording=os.path.abspath(run_dir), labels=os.path.abspath(lab))
    json.dump({"noise": noise, "points": int(len(xyz)), "floor_z": floor},
              open(os.path.join(out, "info.json"), "w"), indent=1)
    return cloud


def _build(job):
    d, variant = job
    try:
        return d, build(d, variant), None
    except Exception as e:                       # one bad run must not stop the set
        return d, None, repr(e)


def resolve(name: str) -> list[str]:
    """``SIM:<set>:<n>`` or ``SIM:<set>:<a>-<b>`` -> cloud paths."""
    name, _, variant = name.partition("@")
    _, sset, sel = name.split(":")
    dirs = run_dirs(os.path.join(HERE, "data", sset))
    if sel.startswith(("rough", "smooth")):
        # roughN / smoothN: the N runs on the roughest / smoothest ground of the set.
        n = int(sel.lstrip("roughsmt"))
        level = lambda d: json.load(open(os.path.join(d, "run.json")))["overrides"].get(  # noqa: E731
            "rough_level", 0.0)
        dirs = sorted(dirs, key=level, reverse=sel.startswith("rough"))[:n]
    else:
        a, b = (0, int(sel)) if "-" not in sel else map(int, sel.split("-"))
        dirs = dirs[a:b]
    paths = [os.path.join(d, VARIANTS[variant or "v1"]["dir"], "cloud.npz") for d in dirs]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        raise SystemExit(f"{name}: no clouds built")
    return paths


def train(argv: list[str]) -> int:
    sys.path.insert(0, ROCKLABEL)
    os.chdir(ROCKLABEL)
    from rocklabel.train.mapnet import train as tr
    from rocklabel.train.mapnet.clouds import Cloud
    # Expand SIM:... names in --train into one name per run.
    out, i = [], 0
    while i < len(argv):
        if argv[i] == "--out":
            argv[i + 1] = os.path.join(HERE, argv[i + 1]) if not os.path.isabs(argv[i + 1]) \
                else argv[i + 1]
        out.append(argv[i])
        i += 1
    argv = []
    for a in out:
        argv.extend(resolve(a) if a.startswith("SIM:") else [a])
    real_load = tr.load_cloud

    def load_cloud(name: str):
        if name.endswith("cloud.npz"):
            # SIM_LABELS=fixed: labels that also mark the arena's column and
            # rock divider as rocks (fixedobs.py).
            alt = os.path.join(os.path.dirname(name), "labels-fixed.json")
            use = alt if os.environ.get("SIM_LABELS") in FIXED_MODES and os.path.exists(alt) \
                else None
            c = Cloud(name, use)
            c.name = "SIM_" + "_".join(name.split(os.sep)[-3:-1])
            c.path = name                 # firstsight / beam code read extra arrays from the file
            return c
        if name.startswith("REAL:"):
            # A real recording stacked by real_cloud.py (data-real/NAME.npz + labels).
            # REAL_MULT sets how often it is drawn relative to one simulated run.
            base = os.path.join(HERE, "data-real", name[5:])
            c = Cloud(base + ".npz", base + ".labels.json")
            c.name = "REAL_" + name[5:]
            c.path = base + ".npz"
            return c
        return real_load(name)

    tr.load_cloud = load_cloud
    _lazy_sources()
    sys.path.insert(0, HERE)
    import archs                      # extra --arch names (archs.py)
    archs.install()
    if os.environ.get("WINDOW_P"):
        # First-sight crops: short time windows of a run (see firstsight.py).
        sys.path.insert(0, HERE)
        import firstsight
        firstsight.install()
    if os.environ.get("BEAM"):
        # Beam channels (--features profile+beam): where beams passed (see beam.py).
        sys.path.insert(0, HERE)
        import beam
        beam.install()
    return tr.main(argv) or 0


#: SIM_LABELS modes for the arena's built-in column and rock divider:
#: fixed = both are rocks; ignore = both unknown (no loss either way);
#: column = column is a rock, divider unknown; divider = the reverse.
FIXED_MODES = ("fixed", "ignore", "column", "divider")


def _soften_fixed(cloud, label_image, res):
    """Turn the built-in obstacles the mode does not want as rocks into
    'unknown' cells of ``label_image`` (in place)."""
    from matplotlib.path import Path
    mode = os.environ.get("SIM_LABELS")
    path = getattr(cloud, "labels_path", None) or ""
    if mode not in ("ignore", "column", "divider") or not path.endswith("labels-fixed.json"):
        return
    n_orig = len(json.load(open(os.path.join(os.path.dirname(path), "labels.json")))["rocks"])
    img = label_image.img
    for r in json.load(open(path))["rocks"][n_orig:]:
        v = np.asarray(r["vertices"], float)
        is_column = len(v) == 4
        if (mode == "column" and is_column) or (mode == "divider" and not is_column):
            continue
        c0 = max(int((v[:, 0].min() - 0.06 - label_image.x0) / res), 0)
        c1 = min(int((v[:, 0].max() + 0.06 - label_image.x0) / res) + 1, img.shape[1])
        r0 = max(int((v[:, 1].min() - 0.06 - label_image.y0) / res), 0)
        r1 = min(int((v[:, 1].max() + 0.06 - label_image.y0) / res) + 1, img.shape[0])
        if c1 <= c0 or r1 <= r0:
            continue
        gx, gy = np.meshgrid(label_image.x0 + (np.arange(c0, c1) + 0.5) * res,
                             label_image.y0 + (np.arange(r0, r1) + 0.5) * res)
        inside = Path(v).contains_points(np.c_[gx.ravel(), gy.ravel()], radius=0.05)
        sub = img[r0:r1, c0:c1]
        sub[inside.reshape(sub.shape)] = -1


def _twin_ignore(cloud, label_image, res):
    """Real-ground copies (isaac/twin_dress.py) come with ``ignore.npz`` next to
    the cloud: where the copied ground is a guess because the real lidar barely
    saw it. Those cells become 'unknown' (no loss). With TWIN_REAL=ignore the
    real rocks become unknown too, so only the made-up rocks teach "rock"."""
    from matplotlib.path import Path
    d = os.path.dirname(getattr(cloud, "path", "") or "")
    f = os.path.join(d, "ignore.npz")
    if not os.path.exists(f):
        return
    m = np.load(f)
    g, img = m["guess"], label_image.img
    r = np.round((label_image.y0 + (np.arange(img.shape[0]) + 0.5) * res - float(m["y0"])) / float(m["res"])).astype(int)
    c = np.round((label_image.x0 + (np.arange(img.shape[1]) + 0.5) * res - float(m["x0"])) / float(m["res"])).astype(int)
    sub = g[np.clip(r, 0, g.shape[0] - 1)][:, np.clip(c, 0, g.shape[1] - 1)]
    sub &= ((r >= 0) & (r < g.shape[0]))[:, None] & ((c >= 0) & (c < g.shape[1]))[None]
    img[sub & (img != 1)] = -1
    if os.environ.get("TWIN_REAL") != "ignore":
        return
    for rock in json.load(open(os.path.join(d, "labels.json")))["rocks"]:
        if rock.get("synthetic"):
            continue
        v = np.asarray(rock["vertices"], float)
        c0 = max(int((v[:, 0].min() - 0.08 - label_image.x0) / res), 0)
        c1 = min(int((v[:, 0].max() + 0.08 - label_image.x0) / res) + 1, img.shape[1])
        r0 = max(int((v[:, 1].min() - 0.08 - label_image.y0) / res), 0)
        r1 = min(int((v[:, 1].max() + 0.08 - label_image.y0) / res) + 1, img.shape[0])
        if c1 <= c0 or r1 <= r0:
            continue
        gx, gy = np.meshgrid(label_image.x0 + (np.arange(c0, c1) + 0.5) * res,
                             label_image.y0 + (np.arange(r0, r1) + 0.5) * res)
        cen = v.mean(0)
        grown = cen + (v - cen) * (1 + 0.07 / np.maximum(np.linalg.norm(v - cen, axis=1, keepdims=True), 1e-6))
        inside = Path(grown).contains_points(np.c_[gx.ravel(), gy.ravel()])
        sub = img[r0:r1, c0:c1]
        sub[inside.reshape(sub.shape)] = -1


def _lazy_sources():
    """Keep the clouds in main memory and only the recently used ones on the
    graphics card (GPU_DATA_GB, default 3), so a hundred runs fit on 8 GB."""
    from collections import OrderedDict

    import torch
    from rocklabel.train.mapnet import gpu

    budget = float(os.environ.get("GPU_DATA_GB", "3")) * 1e9
    cache, used = OrderedDict(), [0]

    def nbytes(item):
        return sum(x.numel() * x.element_size() for x in item if x is not None)

    class LazySource(gpu.GpuSource):
        def __init__(self, cloud, weight, region, device, **kw):
            self._dev = device
            if cloud.name.startswith("REAL_"):
                weight = weight * float(os.environ.get("REAL_MULT", "1"))
            super().__init__(cloud, weight, region, torch.device("cpu"), **kw)
            if cloud.name.startswith("SIM_"):
                _soften_fixed(cloud, self.labels, gpu.LABEL_RES_M)
                _twin_ignore(cloud, self.labels, gpu.LABEL_RES_M)
            self.labels.to(device)
            if cloud.name.startswith("SIM_") or (cloud.name.startswith("REAL_") and "--aug" not in sys.argv):
                # (data-real runs too: they are never graded during training. Run 1, "LANCE",
                # is graded every round whenever it is loaded, so it keeps its returns.)
                # The source now holds its own copy; a hundred clouds kept
                # twice (plus their tile index) is what ran the machine out of
                # memory on 15 Nov. Only rock transplants need the originals.
                self.bounds = (cloud.xyz[:, :2].min(0) - 0.5, cloud.xyz[:, :2].max(0) + 0.5)
                cloud.xyz = cloud.t = cloud._order = None

        def _get(self):
            key = id(self)
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
            cpu = (self._xyz, self._t, self._bright)
            size = nbytes(cpu)
            while cache and used[0] + size > budget:
                _, old = cache.popitem(last=False)
                used[0] -= nbytes(old)
            item = tuple(None if x is None else x.to(self._dev, non_blocking=True) for x in cpu)
            cache[key] = item
            used[0] += size
            return item

        xyz = property(lambda self: self._get()[0],
                       lambda self, v: self.__dict__.__setitem__("_xyz", v.pin_memory()))
        t = property(lambda self: self._get()[1],
                     lambda self, v: self.__dict__.__setitem__("_t", v.pin_memory()))
        bright = property(lambda self: self._get()[2],
                          lambda self, v: self.__dict__.__setitem__(
                              "_bright", None if v is None else v.pin_memory()))

    gpu.GpuSource = LazySource


if __name__ == "__main__":
    if sys.argv[1] == "clouds":
        from multiprocessing import Pool
        variant = os.environ.get("VARIANT", "v1")
        dirs = [(d, variant) for s in sys.argv[2:] for d in run_dirs(s)]
        with Pool(int(os.environ.get("JOBS", "3"))) as pool:
            for d, c, err in pool.imap_unordered(_build, dirs):
                print(os.path.basename(d), "ok" if c else f"FAILED {err}", flush=True)
    elif sys.argv[1] == "train":
        sys.exit(train(sys.argv[2:]))
