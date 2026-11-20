"""First-sight training crops for the map model (WINDOW_P=0.5 turns it on).

The map model was only ever trained on maps built from the start of a run up
to some moment at least 5% in, and the simulated robot drives off within
seconds. So it never saw what the real robot's map looks like at first sight:
a few scans from one spot, where a rock is one or two ring arcs standing above
the floor. Graded live on the 21 May competition run it took 100-145 s to mark
rocks that were in view from the first scan while the robot sat parked, and
1-5 s for rocks first seen on the move.

With probability WINDOW_P a training crop is built from a short time WINDOW of
a run instead (WINDOW_LO..WINDOW_HI seconds, log-uniform, default 0.5-60),
centred within reach of where the robot was. Cells the window never saw carry
no label, exactly as before. Installed by mapnet_sim.py when WINDOW_P is set.
"""
from __future__ import annotations

import math
import os

import numpy as np


def install() -> dict:
    import torch
    from rocklabel.train.mapnet import gpu

    p_win = float(os.environ["WINDOW_P"])
    lo = float(os.environ.get("WINDOW_LO", "0.5"))
    hi = float(os.environ.get("WINDOW_HI", "60"))
    reach = float(os.environ.get("WINDOW_REACH_M", "3.5"))
    # Share of window crops taken from stretches where the lidar stood still
    # (WINDOW_STILL_P). A parked lidar draws the same few ring lines over and
    # over: thin, dense arcs with blank floor between them. The real robot
    # stood still for half of the 21 May run (206 s at the start); a moving
    # window of a simulated run never looks like that.
    still_p = float(os.environ.get("WINDOW_STILL_P", "0"))
    orig = gpu.GpuCrops._plan

    def still_intervals(cl):
        """[(t0, t1)] where the lidar moved under 3 cm per second for 2 s or more."""
        if getattr(cl, "_still", None) is None:
            path = getattr(cl, "path", None)
            pos = np.load(path)["origins"] if path else np.asarray(cl.bases)
            t = np.asarray(cl.scan_t, float)
            k = np.searchsorted(t, t + 1.0).clip(max=len(t) - 1)
            calm = np.linalg.norm(pos[k] - pos, axis=1) < 0.03
            edges = np.flatnonzero(np.diff(np.r_[0, calm.astype(np.int8), 0]))
            cl._still = [(float(t[a]), float(min(t[b - 1] + 1.0, t[-1])))
                         for a, b in zip(edges[::2], edges[1::2])
                         if t[b - 1] + 1.0 - t[a] >= 2.0]
        return cl._still

    class View:
        """A source whose returns before ``t_min`` are pushed out of every
        time test, so ``src.t <= t_max`` selects the window."""

        def __init__(self, src, t_min):
            self._s, self._t_min = src, t_min

        def __getattr__(self, k):
            return getattr(self._s, k)

        @property
        def t(self):
            t = self._s.t
            return torch.where(t >= self._t_min, t, torch.full_like(t, float("inf")))

    def _plan(self, rng):
        if self.aug.off or rng.random() >= p_win:
            return orig(self, rng)
        src = self.sources[int(rng.choice(len(self.sources), p=self.p))]
        cl = src.cloud
        dur = float(cl.duration)
        w = min(math.exp(rng.uniform(math.log(lo), math.log(hi))), dur)
        t0 = rng.uniform(0.0, dur - w)
        if still_p and rng.random() < still_p:
            iv = still_intervals(cl)
            if iv:
                a, b = iv[int(rng.choice(len(iv), p=np.array([y - x for x, y in iv])
                                         / sum(y - x for x, y in iv)))]
                w = min(max(w, 1.0), b - a)
                t0 = rng.uniform(a, b - w)
        k = int(np.clip(np.searchsorted(cl.scan_t, t0 + w / 2), 0, len(cl.scan_t) - 1))
        base = np.asarray(cl.bases[k, :2], float)
        c = None
        if len(src.rocks) and rng.random() < self.rock_frac:
            near = np.flatnonzero(np.linalg.norm(src.rocks - base, axis=1) < reach + 1.0)
            if len(near):
                c = src.rocks[int(rng.choice(near))] + rng.uniform(-1.2, 1.2, 2)
        if c is None:
            r, a = reach * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
            c = base + r * np.array([math.cos(a), math.sin(a)])
        return View(src, float(t0)), float(t0 + w), np.asarray(c, float)

    gpu.GpuCrops._plan = _plan
    cfg = {"window_p": p_win, "window_lo_s": lo, "window_hi_s": hi, "reach_m": reach,
           "still_p": still_p}
    print(f"first-sight crops: {cfg}", flush=True)
    return cfg
