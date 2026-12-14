"""Stack an Isaac replay of a real-ground twin into a cloud the graders read.

    ~/Documents/Rocklabel/rocklabel/.venv/bin/python twin_cloud.py RUN_DIR OUT_NAME [none|v2] [SEED]
    ~/Documents/Rocklabel/rocklabel/.venv/bin/python twin_cloud.py RUN_DIR --train DEST_DIR

The second form writes a training map instead: DEST_DIR/mapnet-v2/cloud.npz
(v2 errors, at most 64 returns per 2.5 cm cell, like the Gazebo training maps)
with its labels and the "ground is a guess here" mask, so that
``SIM:<set>:<n>@v2`` in mapnet_sim.py picks it up when DEST_DIR is data/<set>/<name>-s<k>.

Reads RUN_DIR/isaac/raw.npz (written by replay.py), places every scan with the
real robot pose, and writes data-real/OUT_NAME.npz in the same layout as a
real cloud, plus OUT_NAME.labels.json (the real run's labels, or the twin's
own if it has added objects). ``none`` adds no errors at all; ``v2`` adds the
position errors, lost returns and stray returns the simulated training maps use.
"""
import json, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, SIM)
Z_LO, Z_HI, MAX_RANGE_M = -0.10, 0.60, 8.0


def train_map(run_dir, dest):
    import fuse, mapnet_sim
    os.makedirs(os.path.join(dest, "mapnet-v2"), exist_ok=True)
    for a, b in (("isaac/raw.npz", "raw.npz"), ("run.json", "run.json"), ("env", "env")):
        if not os.path.lexists(os.path.join(dest, b)):
            os.symlink(os.path.join(run_dir, a), os.path.join(dest, b))
    run = fuse.Run(dest)
    seed = int(run.info["seed"]); floor = float(run.meta["floor_z"])
    rng = np.random.default_rng(seed + 31)
    noise = fuse.random_noise2(rng)
    xs, ts, owner, origins, bases, times = [], [], [], [], [], []
    for k, (t, pw, origin, base) in enumerate(run.scans(noise=noise, seed=seed + 32, max_range=MAX_RANGE_M)):
        keep = (pw[:, 2] >= floor + Z_LO) & (pw[:, 2] <= floor + Z_HI)
        origins.append(origin); times.append(t); bases.append(base)
        xs.append(pw[keep].astype(np.float32))
        ts.append(np.full(int(keep.sum()), t, np.float32))
        owner.append(np.full(int(keep.sum()), k, np.int32))
    xyz, t, scan = np.concatenate(xs), np.concatenate(ts), np.concatenate(owner)
    pick = mapnet_sim._cap_per_cell(xyz, 64, rng)
    xyz, t, scan = xyz[pick], t[pick], scan[pick]
    out = os.path.join(dest, "mapnet-v2")
    lab = os.path.join(out, "labels.json")
    shutil.copyfile(os.path.join(run_dir, "labels.json"), lab)
    shutil.copyfile(os.path.join(run_dir, "ignore.npz"), os.path.join(out, "ignore.npz"))
    np.savez(os.path.join(out, "cloud.npz"), xyz=xyz, intensity=np.zeros(len(xyz), np.float16),
             t=t - np.float32(times[0]), scan=scan, origins=np.asarray(origins, np.float32),
             bases=np.asarray(bases, np.float32), scan_t=np.asarray(times, np.float64) - times[0],
             floor_z=floor, has_intensity=False, recording=run_dir, labels=lab)
    json.dump({"noise": noise, "points": int(len(xyz)), "floor_z": floor, "scans": len(times)},
              open(os.path.join(out, "info.json"), "w"), indent=1)
    print(json.dumps({"cloud": os.path.join(out, "cloud.npz"), "points": int(len(xyz)), "scans": len(times)}))


def main():
    if sys.argv[2] == "--train":
        return train_map(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[3]))
    run_dir, name = os.path.abspath(sys.argv[1]), sys.argv[2]
    variant = sys.argv[3] if len(sys.argv) > 3 else "none"
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    import fuse
    twin = run_dir + "-isaac"
    os.makedirs(twin, exist_ok=True)
    for a, b in (("isaac/raw.npz", "raw.npz"), ("run.json", "run.json"), ("env", "env")):
        if not os.path.lexists(os.path.join(twin, b)):
            os.symlink(os.path.join(run_dir, a), os.path.join(twin, b))
    run = fuse.Run(twin)
    floor = float(run.meta["floor_z"])
    rng = np.random.default_rng(seed + 31)
    if variant == "none":
        noise = {k: 0.0 for k in fuse.NOISE}; noise["tau"] = 20.0
    else:
        noise = fuse.random_noise2(rng)
    xs, ts, owner, origins, bases, times = [], [], [], [], [], []
    for k, (t, pw, origin, base) in enumerate(run.scans(noise=noise, seed=seed + 32, max_range=MAX_RANGE_M)):
        keep = (pw[:, 2] >= floor + Z_LO) & (pw[:, 2] <= floor + Z_HI)
        origins.append(origin); times.append(t); bases.append(base)
        xs.append(pw[keep].astype(np.float32))
        ts.append(np.full(int(keep.sum()), t, np.float32))
        owner.append(np.full(int(keep.sum()), k, np.int32))
    xyz = np.concatenate(xs)
    out = os.path.join(SIM, "data-real", name + ".npz")
    lab = os.path.join(SIM, "data-real", name + ".labels.json")
    src = os.path.join(run_dir, "labels.json")
    if not os.path.exists(src):
        src = os.path.join(SIM, "data-real", run.info["real"] + ".labels.json")
    shutil.copyfile(src, lab)
    np.savez(out, xyz=xyz, intensity=np.zeros(len(xyz), np.float16), t=np.concatenate(ts),
             scan=np.concatenate(owner), origins=np.asarray(origins, np.float32),
             bases=np.asarray(bases, np.float32), scan_t=np.asarray(times, np.float64) - times[0],
             floor_z=floor, has_intensity=False, recording=run_dir, labels=lab)
    print(json.dumps({"cloud": out, "points": int(len(xyz)), "scans": len(times),
                      "noise": {k: round(float(v), 4) for k, v in noise.items()}}))


if __name__ == "__main__":
    main()
