"""Collect many simulated runs side by side.

    python3 collect.py SET FIRST_SEED COUNT [--workers 6]

SET is one of the data sets below; each seed is a different random arena.
Finished runs are skipped, so it is safe to stop and start again.

  drive-rough   robot wanders, worked-over ground (random roughness), 240 s
  mine-rough    robot digs, dumps and wanders, worked-over ground, 420 s
  drive-smooth  robot wanders, Sam's smooth ground, 240 s
  mine-smooth   robot digs, dumps and wanders, Sam's smooth ground, 420 s
  drive-crowd   as drive-rough, with more rocks, rock clusters and blocky rocks
  mine-crowd    as mine-rough, with more rocks, rock clusters and blocky rocks
  mine-crowd-long  as mine-crowd, but 25 minutes per run instead of 7
  mine-crowd-rougher  as mine-crowd, on rougher ground than any other set (level 1 to 1.6)
  drive-v2      as drive-crowd, bigger clusters, more blocks, irregular rimless craters
  mine-v2       as mine-crowd, bigger clusters, more blocks, irregular rimless craters
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"drive-rough": ("drive", 240, "random", False),
        "mine-rough": ("mine", 420, "random", False),
        "drive-smooth": ("drive", 240, None, False),
        "mine-smooth": ("mine", 420, None, False),
        "drive-crowd": ("drive", 240, "random", True),
        "mine-crowd": ("mine", 420, "random", True),
        "mine-crowd-long": ("mine", 1500, "random", True),
        "mine-crowd-rougher": ("mine", 420, "random-high", True),
        "drive-v2": ("drive", 240, "random", 2),
        "mine-v2": ("mine", 420, "random", 2),
        "mine-v2-rougher": ("mine", 420, "random-high", 2),
        "mine-v3": ("mine", 420, "random-wide", 3),
        "drive-v3": ("drive", 240, "random-wide", 3),
        "mine-v3-long": ("mine", 1500, "random-wide", 3),
        "mine-v4": ("mine", 420, "random-wide", 4),
        "drive-v4": ("drive", 240, "random-wide", 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=SETS)
    ap.add_argument("first", type=int)
    ap.add_argument("count", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--domain0", type=int, default=90)
    a = ap.parse_args()
    scenario, duration, rough, crowd = SETS[a.set]
    out = os.path.join(HERE, "data", a.set)
    os.makedirs(out, exist_ok=True)
    free = list(range(a.domain0, a.domain0 + a.workers))

    def one(seed):
        run = os.path.join(out, f"{scenario}-s{seed}")
        if os.path.exists(os.path.join(run, "raw.npz")):
            return seed, "have", 0.0
        dom = free.pop()
        t0 = time.monotonic()
        cmd = ["python3", os.path.join(HERE, "sim_run.py"), "--scenario", scenario, "--seed",
               str(seed), "--duration", str(duration), "--domain", str(dom), "--out", out]
        if rough:
            cmd += ["--rough", rough]
        if crowd:
            cmd += ["--crowd", str(int(crowd))]
        os.makedirs(run, exist_ok=True)
        try:
            with open(os.path.join(run, "driver.log"), "w") as f:
                r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                   timeout=duration * 2.5 + 240, start_new_session=True)
            state = "ok" if r.returncode == 0 and os.path.exists(
                os.path.join(run, "raw.npz")) else f"failed({r.returncode})"
        except subprocess.TimeoutExpired:
            state = "timeout"
            subprocess.run(["pkill", "-9", "-f", f"{out}/{scenario}-s{seed}/"])
        free.append(dom)
        return seed, state, time.monotonic() - t0

    t0 = time.monotonic()
    with ThreadPoolExecutor(a.workers) as ex:
        for seed, state, dt in ex.map(one, range(a.first, a.first + a.count)):
            print(f"{a.set} seed {seed}: {state} {dt:.0f}s  (t+{time.monotonic() - t0:.0f}s)",
                  flush=True)
    print(f"{a.set} {a.first}+{a.count} DONE in {time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
