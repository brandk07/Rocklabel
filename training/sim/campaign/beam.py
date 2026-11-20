"""Beam channels for the map model (BEAM=1 turns them on in mapnet_sim.py train).

The map model's input is a per-cell height histogram: it says what was hit, but
nothing about where the sensor was. A beam from the sensor to its return also
proves that the space it crossed was empty. Walking every beam and keeping, per
map cell,

  ceil    a low height (above the floor) beams passed over the cell at: the 1%
          quantile of the cell's beam-sample heights, but never below the
          2nd-lowest sample (so one badly placed beam cannot set it)
  npass   how many beam samples passed over it

The plain minimum was tried first: on a whole run (real or simulated, with
pose noise) a few badly placed beams dragged it under the floor and through
most rocks. So each cell keeps a histogram of beam-sample heights (1 cm bins,
0.10 m below to 0.70 m above the floor; higher samples count in npass only,
lower ones go in the bottom bin) and ``ceil`` is read off it. A cell beams
passed over only above the band has ceil = 0.70 (free to the top of the band).

gives three extra channels (feature set ``profile+beam``, after the 27
``profile`` ones):

  beam_pass   log1p(min(npass, 64)) / 4
  beam_ceil   clip(ceil - ground, -0.1, 0.6) * 10 where a beam passed, else 6
              (no beam ever passed: unknown, which is what a shadow looks like)
  beam_over   clip(q90 - ceil, -0.3, 0.3) * 10 on observed cells a beam passed,
              else 0 (returns standing above where other beams passed freely)

A beam is sampled every 5 cm of horizontal distance from 0.4 m (past the
robot's own body) to 10 cm short of its return (so it never carves its own hit),
with height linear between origin and return, into 5 cm cells that are then
read at the map's 2.5 cm (nearest).

    import beam; beam.install()     # after mapnet_sim._lazy_sources(), if used
    python beam.py selftest         # synthetic geometry, CPU
    python beam.py look KSC2        # picture of the channels on a real map
    python beam.py bench --size 192 --batch 16 [CLOUD.npz ...]
"""
from __future__ import annotations

import math
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROCKLABEL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")
if ROCKLABEL not in sys.path:
    sys.path.insert(0, ROCKLABEL)

from rocklabel.train.mapnet import gpu as GPU                      # noqa: E402
from rocklabel.train.mapnet import grid as GRID                    # noqa: E402
from rocklabel.train.mapnet.grid import CELL_M, DZ_M, NBINS, Z_LO, HeightGrid  # noqa: E402

FEATURE_SET = "profile+beam"
BEAM_CHANNELS = ("beam_pass", "beam_ceil", "beam_over")
GROUND = GRID.CHANNELS.index("ground")    # holds ground * 10
D0_M = 0.40          # first sample, horizontal distance from the sensor
STOP_M = 0.10        # last sample at least this far short of the return
STEP_M = 0.05        # sample spacing along the beam (horizontal)
BEAM_CELL_M = 0.05   # cell the beam statistics are kept at
K = int(round(BEAM_CELL_M / CELL_M))      # map cells per beam cell, per side
PASS_CAP = 64
NO_PASS = 6.0
#: Beam-height histogram per beam cell: 1 cm bins over this band (above floor).
BEAM_Z_LO, BEAM_Z_HI, BEAM_DZ = -0.10, 0.70, 0.01
BEAM_NB = int(round((BEAM_Z_HI - BEAM_Z_LO) / BEAM_DZ))
#: ceil = this quantile of a cell's in-band beam heights ...
CEIL_Q = 0.01
#: ... but never below the sample of this rank (the 2nd-lowest); with
#: CEIL_Q = 1% that rank decides for cells with fewer than 200 samples.
CEIL_MIN_RANK = 2
CROP_BEAMS = 30_000          # beams per training crop
GRID_BEAMS = 1_500_000       # beams per BeamGrid.add call
CHUNK_SAMPLES = 2_000_000    # beam samples held at once


def wants(feature_set: str | None) -> bool:
    return feature_set == FEATURE_SET


# --------------------------------------------------------------------------- #
# The beam walk (torch; any device)
# --------------------------------------------------------------------------- #
def _slab(o: torch.Tensor, v: torch.Tensor, lo, hi) -> tuple[torch.Tensor, torch.Tensor]:
    """Range [tn, tx] of t for which o + t v lies in the box lo..hi (2-D slab
    test, per row). Empty when tn > tx."""
    tiny = 1e-9
    # A zero component becomes a tiny positive one: then the slab is either
    # crossed over a huge t range (origin inside it) or never (outside).
    safe = torch.where(v.abs() < tiny, torch.full_like(v, tiny), v)
    t1 = (lo - o) / safe
    t2 = (hi - o) / safe
    return torch.minimum(t1, t2).amax(1), torch.maximum(t1, t2).amin(1)


def walk(o: torch.Tensor, oh: torch.Tensor, p: torch.Tensor, ph: torch.Tensor,
         size_xy: tuple[float, float], max_samples: int = CHUNK_SAMPLES):
    """Samples of the beams o -> p that fall in the box [0, sx] x [0, sy].

    ``o``, ``p`` are [B, 2] xy of origin and return in the box's frame, ``oh``,
    ``ph`` [B] their heights above the floor. Samples sit at horizontal distance
    D0 + k STEP from the origin (a fixed lattice along each beam, so where the
    box is does not move them), up to STOP short of the return. Yields
    ``(xy [N, 2], h [N])`` a chunk at a time.
    """
    v = p - o
    L = v.norm(dim=1)
    lo = torch.zeros(2, device=o.device, dtype=o.dtype)
    hi = torch.tensor(size_xy, device=o.device, dtype=o.dtype)
    tn, tx = _slab(o, v, lo, hi)
    dmin = torch.clamp(tn * L, min=D0_M)
    dmax = torch.minimum(tx * L, L - STOP_M)
    k0 = torch.ceil((dmin - D0_M) / STEP_M)
    k1 = torch.floor((dmax - D0_M) / STEP_M)
    n = (k1 - k0 + 1).clamp(min=0)
    keep = torch.nonzero(n > 0, as_tuple=True)[0]
    if not len(keep):
        return
    o, v, L, oh, dh = o[keep], v[keep], L[keep], oh[keep], (ph - oh)[keep]
    k0, n = k0[keep].long(), n[keep].long()
    cum = n.cumsum(0)
    cum_np = cum.cpu().numpy()
    dev = o.device
    b0 = 0
    while b0 < len(n):
        base = int(cum_np[b0 - 1]) if b0 else 0
        b1 = max(int(np.searchsorted(cum_np, base + max_samples, "right")), b0 + 1)
        nn = n[b0:b1]
        tot = int(cum_np[b1 - 1]) - base
        bid = torch.repeat_interleave(torch.arange(b0, b1, device=dev), nn, output_size=tot)
        # Position of each sample within its beam.
        off = torch.arange(base, base + tot, device=dev) - (cum[b0:b1] - nn)[bid - b0]
        f = (D0_M + STEP_M * (k0[bid] + off).to(o.dtype)) / L[bid]
        yield o[bid] + f[:, None] * v[bid], oh[bid] + f * dh[bid]
        b0 = b1


def carve(hist: torch.Tensor, npass: torch.Tensor, o, oh, p, ph, wc: int, hc: int,
          z_of=None) -> None:
    """Walk the beams and fold them into ``hist`` (int32, flat [hc * wc *
    BEAM_NB]: beam-sample heights per cell) and ``npass`` (int32, flat
    [hc * wc]: samples per cell, any height), over 5 cm cells whose (0, 0)
    corner is the frame's origin. ``z_of(xy, h)`` maps a sample's height the way
    the map's points were mapped (training augmentation)."""
    for xy, h in walk(o, oh, p, ph, (wc * BEAM_CELL_M, hc * BEAM_CELL_M)):
        if z_of is not None:
            h = z_of(xy, h)
        c = torch.floor(xy[:, 0] / BEAM_CELL_M).long()
        r = torch.floor(xy[:, 1] / BEAM_CELL_M).long()
        zb = torch.floor((h - BEAM_Z_LO) / BEAM_DZ).long().clamp(min=0)
        ok = (c >= 0) & (c < wc) & (r >= 0) & (r < hc)
        idx, zb = (r * wc + c)[ok], zb[ok]
        npass.scatter_add_(0, idx, torch.ones_like(idx, dtype=npass.dtype))
        band = zb < BEAM_NB                  # above the band: npass only
        flat = idx[band] * BEAM_NB + zb[band]
        hist.scatter_add_(0, flat, torch.ones_like(flat, dtype=hist.dtype))


def ceiling(hist: torch.Tensor, npass: torch.Tensor) -> torch.Tensor:
    """``ceil`` per cell from ``hist`` [..., BEAM_NB] and ``npass`` [...]:
    the CEIL_Q quantile of the in-band samples, at least the CEIL_MIN_RANK-th
    lowest (or the only one), as its bin's centre; BEAM_Z_HI where beams passed
    only above the band; +inf where none passed."""
    cum = hist.long().cumsum(-1)
    n = cum[..., -1]
    k = torch.ceil(n.double() * CEIL_Q).long().clamp(min=CEIL_MIN_RANK)
    k = torch.minimum(k, n)
    b = (cum < k.unsqueeze(-1)).sum(-1)              # first bin holding the k-th sample
    h = BEAM_Z_LO + (b.float() + 0.5) * BEAM_DZ
    top = torch.full_like(h, BEAM_Z_HI)
    return torch.where(n > 0, h, torch.where(npass > 0, top, torch.full_like(h, float("inf"))))


def upsample(a, h: int, w: int):
    """5 cm cells [..., hc, wc] -> map cells [..., h, w] (nearest)."""
    if isinstance(a, np.ndarray):
        return np.repeat(np.repeat(a, K, axis=-2), K, axis=-1)[..., :h, :w]
    return a.repeat_interleave(K, -2).repeat_interleave(K, -1)[..., :h, :w]


def beam_channels(ceil: torch.Tensor, npass: torch.Tensor, g: torch.Tensor,
                  q90: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """The three channels, stacked before the last two (cell) dimensions.
    Heights are metres above the floor; ``g`` is the local ground."""
    has = npass > 0
    c = torch.where(has, ceil, g)                # keeps +inf out of the arithmetic
    bp = torch.log1p(npass.clamp(max=PASS_CAP).float()) / 4.0
    bc = torch.where(has, (c - g).clamp(-0.1, 0.6) * 10, torch.full_like(g, NO_PASS))
    bo = torch.where(has & valid, (q90 - c).clamp(-0.3, 0.3) * 10, torch.zeros_like(g))
    return torch.stack([bp, bc, bo], dim=-3)


# --------------------------------------------------------------------------- #
# Whole maps
# --------------------------------------------------------------------------- #
def load_beams(path: str) -> tuple[np.ndarray, np.ndarray]:
    """A cloud file's per-return scan index and per-scan sensor origin."""
    with np.load(path, allow_pickle=False) as z:
        return z["scan"], z["origins"].astype(np.float32)


class BeamGrid(HeightGrid):
    """A :class:`HeightGrid` that also keeps, per 5 cm cell, a histogram of the
    heights beams passed over it at and how many beam samples did. The beam
    walk runs on ``device`` (the card by default); the arrays stay on the CPU
    between calls."""

    def __init__(self, x0: float, y0: float, width: int, height: int, floor_z: float,
                 cell_m: float = CELL_M, device=None, max_beams: int = GRID_BEAMS,
                 seed: int = 0):
        super().__init__(x0, y0, width, height, floor_z, cell_m)
        assert abs(self.cell * K - BEAM_CELL_M) < 1e-9, "beam cells are two map cells"
        self.wc, self.hc = -(-self.w // K), -(-self.h // K)
        self.bhist = np.zeros(self.wc * self.hc * BEAM_NB, np.int32)
        self.npass = np.zeros(self.wc * self.hc, np.int32)
        self.device = torch.device(device if device is not None else
                                   ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_beams = int(max_beams)
        self.rng = np.random.default_rng(seed)

    def add(self, xyz: np.ndarray, brightness: np.ndarray | None, origins=None) -> None:
        """Add returns, and their beams when ``origins`` is given: per-return
        origin xyz [n, 3], or ``(scan [n], table [n_scans, 3])``. At most
        ``max_beams`` random beams of one call are walked."""
        super().add(xyz, brightness)
        if origins is None or len(xyz) == 0:
            return
        n = len(xyz)
        sel = (np.sort(self.rng.choice(n, self.max_beams, replace=False))
               if n > self.max_beams else slice(None))
        p = np.asarray(xyz[sel], np.float64)
        if isinstance(origins, tuple):
            scan, table = origins
            o = np.asarray(table, np.float64)[np.asarray(scan[sel], np.int64)]
        else:
            o = np.asarray(origins[sel], np.float64)
        dev = self.device
        corner = np.array([self.x0, self.y0])

        def t(a):
            return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)
        hist = torch.from_numpy(self.bhist).to(dev)
        npass = torch.from_numpy(self.npass).to(dev)
        carve(hist, npass, t(o[:, :2] - corner), t(o[:, 2] - self.floor_z),
              t(p[:, :2] - corner), t(p[:, 2] - self.floor_z), self.wc, self.hc)
        self.bhist = hist.cpu().numpy()
        self.npass = npass.cpu().numpy()

    def beam_coarse(self) -> tuple[np.ndarray, np.ndarray]:
        """``ceil`` and ``npass`` per 5 cm cell, [hc, wc]."""
        ceil = ceiling(torch.from_numpy(self.bhist).view(-1, BEAM_NB),
                       torch.from_numpy(self.npass)).numpy()
        return ceil.reshape(self.hc, self.wc), self.npass.reshape(self.hc, self.wc)

    def beam_fine(self) -> tuple[np.ndarray, np.ndarray]:
        """``ceil`` and ``npass`` at the map's own cells, [h, w]."""
        ceil, npass = self.beam_coarse()
        return upsample(ceil, self.h, self.w), upsample(npass, self.h, self.w)


def map_grid(cloud, t_max: float | None = None, margin_m: float = 1.5,
             bright: bool = True, step: int = 4_000_000) -> BeamGrid:
    """``grade.map_grid`` with beams: the cloud must know its file (install()
    makes every Cloud remember it)."""
    path = getattr(cloud, "path", None)
    if not path:
        raise ValueError(f"{cloud.name}: the cloud does not know its file; "
                         "call beam.install() before loading it")
    labels = cloud.labels
    if labels is not None and labels.arena is not None:
        lo, hi = labels.arena.min(0), labels.arena.max(0)
    else:
        lo, hi = cloud.xyz[:, :2].min(0), cloud.xyz[:, :2].max(0)
    grid = BeamGrid.around(lo, hi, cloud.floor_z, CELL_M, margin_m)
    scan, table = load_beams(path)
    assert len(scan) == len(cloud.xyz), f"{path}: scan index does not match the cloud"
    n = len(cloud.xyz) if t_max is None else int(np.searchsorted(cloud.t, t_max, "right"))
    use_b = bright and cloud.brightness is not None
    for a in range(0, n, step):
        b = min(a + step, n)
        grid.add(cloud.xyz[a:b].astype(np.float64),
                 cloud.brightness[a:b] if use_b else None, (scan[a:b], table))
    if not use_b:
        grid.has_bright = False
    return grid


def _grid_beams_t(grid, device):
    if not isinstance(grid, BeamGrid):
        raise TypeError(f"feature set {FEATURE_SET} needs a beam.BeamGrid, got "
                        f"{type(grid).__name__}")
    ceil, npass = grid.beam_fine()
    return (torch.from_numpy(np.ascontiguousarray(ceil)).to(device),
            torch.from_numpy(np.ascontiguousarray(npass)).to(device))


# --------------------------------------------------------------------------- #
# Training crops
# --------------------------------------------------------------------------- #
def _height_field(tilt: torch.Tensor, bumps: list):
    """The augmentation's synthetic terrain dz(xy): a tilt plus Gaussian bumps."""
    def dz(q: torch.Tensor) -> torch.Tensor:
        d = q @ tilt
        for cc, s, amp in bumps:
            d = d + amp * torch.exp(-((q - cc) ** 2).sum(1) / (2 * s * s))
        return d
    return dz


class BeamCrops(GPU.GpuCrops):
    """``GpuCrops`` whose crops also carry the beam channels. With any other
    feature set it is plain ``GpuCrops``."""

    max_beams = CROP_BEAMS
    last_beams = None          # (ceil, npass) of the last batch, [n, S, S] (tests)

    def _beams(self, src, win: torch.Tensor, ct: torch.Tensor, mt: torch.Tensor,
               half: float, scale: float):
        """Beams of the returns in ``win`` that cross the crop, at most
        ``max_beams`` at random, in the crop frame: (o_xy, o_h, p_xy, p_h)."""
        p = src.xyz
        cand = torch.nonzero(win, as_tuple=True)[0]
        q = p[cand]
        o = src.origin_table[src.scan[cand].long()]
        # The crop's square (any rotation) fits in this world-frame square.
        rc = half * math.sqrt(2.0) / scale + BEAM_CELL_M
        v = q[:, :2] - o[:, :2]
        tn, tx = _slab(o[:, :2], v, ct - rc, ct + rc)
        L = v.norm(dim=1) * scale                # crop-frame length
        ok = torch.clamp(tn * L, min=D0_M) <= torch.minimum(tx * L, L - STOP_M)
        k = torch.nonzero(ok, as_tuple=True)[0]
        if len(k) > self.max_beams:
            k = k[torch.randperm(len(k), device=k.device)[:self.max_beams]]
        floor = float(src.cloud.floor_z)
        o, q = o[k], q[k]
        return (o[:, :2] - ct) @ mt, o[:, 2] - floor, (q[:, :2] - ct) @ mt, q[:, 2] - floor

    def batch(self, n: int, rng):
        # A copy of GpuCrops.batch with the beams added; marked "beam" below.
        if not wants(self.feature_set):
            return super().batch(n, rng)
        assert self.bank is None, "rock transplants are not supported with beam channels"
        a = self.aug
        S = self.size
        Sc = -(-S // K)
        half = S * CELL_M / 2
        dev = self.dev
        flat_all, bright_all, cell_all = [], [], []
        ceil_all, npass_all = [], []                                      # beam
        has_b = torch.ones(n, device=dev)
        ys = []
        for b in range(n):
            src, t_max, c = self._plan(rng)
            scale = 1.0 if a.off else rng.uniform(*a.scale_xy)
            ang = 0.0 if (a.off or not a.rotate) else rng.uniform(0, 2 * np.pi)
            flip = (not a.off) and rng.random() < 0.5
            ca, sa = math.cos(ang), math.sin(ang)
            m = np.array([[ca, -sa], [sa, ca]]) * scale
            if flip:
                m = m @ np.diag([1.0, -1.0])
            mt = torch.tensor(m.T, dtype=torch.float32, device=dev)
            ct = torch.tensor(c, dtype=torch.float32, device=dev)
            r = half * 1.5 / scale
            p = src.xyz
            win = src.t <= t_max
            sel = ((p[:, 0] - ct[0]).abs() <= r) & ((p[:, 1] - ct[1]).abs() <= r) & win
            if not a.off and rng.random() < a.thin_p and bool(sel.any()):
                # beam: thinning is drawn per return of the whole source, so a
                # thinned-away return loses its beam as well as its point.
                live = torch.rand(len(p), device=dev) < rng.uniform(*a.thin)
                sel &= live
                win = win & live
            idx = torch.nonzero(sel, as_tuple=True)[0]
            pts = p[idx]
            xy = (pts[:, :2] - ct) @ mt
            zz = pts[:, 2] - float(src.cloud.floor_z)
            bright = None if src.bright is None else src.bright[idx].float()
            g = (torch.arange(S, device=dev, dtype=torch.float32) + 0.5) * CELL_M - half
            gy, gx = torch.meshgrid(g, g, indexing="ij")
            local = torch.stack([gx, gy], -1).reshape(-1, 2)
            world = local @ torch.tensor(np.linalg.inv(m).T, dtype=torch.float32, device=dev) + ct
            ylab = src.labels.sample(world)
            o_xy, o_h, b_xy, b_h = self._beams(src, win, ct, mt, half, scale)   # beam
            sz, dzf = 1.0, None
            if not a.off:
                sz = rng.uniform(*a.scale_z)
                zz = zz * sz
                if rng.random() < a.terrain_p:
                    tilt = torch.tensor(rng.uniform(-a.tilt, a.tilt, 2), dtype=torch.float32, device=dev)
                    bumps = []
                    for _ in range(int(rng.integers(1, 4))):
                        cc = torch.tensor(rng.uniform(-half, half, 2), dtype=torch.float32, device=dev)
                        s = rng.uniform(0.4, 1.5)
                        amp = rng.uniform(-a.bump_amp_m, a.bump_amp_m)
                        bumps.append((cc, s, amp))
                    dzf = _height_field(tilt, bumps)
                    zz = zz + dzf(xy)
                zz = zz + torch.randn_like(zz) * rng.uniform(*a.jitter_m)
            # beam: every sample's height goes through the same scale and
            # terrain as a point at its xy would (no jitter), so a deformed
            # surface is never carved by its own beams. The walk's frame has
            # its origin at the crop corner; the terrain's at the crop centre.
            def z_of(q, h, sz=sz, dzf=dzf):
                h = h * sz
                return h if dzf is None else h + dzf(q - half)
            bh = torch.zeros(Sc * Sc * BEAM_NB, dtype=torch.int32, device=dev)
            npass = torch.zeros(Sc * Sc, dtype=torch.int32, device=dev)
            carve(bh, npass, o_xy + half, o_h, b_xy + half, b_h, Sc, Sc, z_of)
            ceil = ceiling(bh.view(Sc * Sc, BEAM_NB), npass)
            del bh
            ceil_all.append(upsample(ceil.reshape(Sc, Sc), S, S))
            npass_all.append(upsample(npass.reshape(Sc, Sc), S, S))
            if bright is not None and not a.off:
                if rng.random() < a.bright_drop_p:
                    bright = None
                else:
                    bright = bright * rng.uniform(*a.bright_gain) + rng.normal(0, 0.1)
            if bright is None:
                has_b[b] = 0.0
            col = torch.floor((xy[:, 0] + half) / CELL_M).long()
            row = torch.floor((xy[:, 1] + half) / CELL_M).long()
            zb = torch.floor((zz - Z_LO) / DZ_M).long()
            ok = (col >= 0) & (col < S) & (row >= 0) & (row < S) & (zb >= 0) & (zb < NBINS)
            cell = (b * S * S + row * S + col)[ok]
            flat_all.append(cell * NBINS + zb[ok])
            cell_all.append(cell)
            bright_all.append(torch.zeros(int(ok.sum()), device=dev) if bright is None else bright[ok])
            ys.append(ylab.reshape(S, S))
        ceil_t, npass_t = torch.stack(ceil_all), torch.stack(npass_all)                  # beam
        self.last_beams = (ceil_t, npass_t)
        xs = []
        for c0 in range(0, n, 4):
            c1 = min(c0 + 4, n)
            base = c0 * S * S
            fl = torch.cat(flat_all[c0:c1]) - base * NBINS
            ce = torch.cat(cell_all[c0:c1]) - base
            bv = torch.cat(bright_all[c0:c1])
            k = c1 - c0
            hist = torch.bincount(fl, minlength=k * S * S * NBINS).to(torch.int32)
            hist = hist.reshape(k, S, S, NBINS)
            bsum = torch.bincount(ce, weights=bv, minlength=k * S * S).reshape(k, S, S).float()
            bmax = torch.full((k * S * S,), float("-inf"), device=dev)
            bmax = bmax.scatter_reduce(0, ce, bv, reduce="amax").reshape(k, S, S)
            x, valid, q90 = GPU.features_t(hist, bsum, bmax, has_b[c0:c1], "profile")
            bc = beam_channels(ceil_t[c0:c1], npass_t[c0:c1], x[:, GROUND] / 10, q90, valid)
            xs.append((torch.cat([x, bc], 1), valid))                                   # beam
            del hist
        x = torch.cat([a for a, _ in xs])
        valid = torch.cat([v for _, v in xs])
        y = torch.stack(ys).long()
        y[~valid] = GPU.IGNORE
        return x, y


_SCAN_CACHE: OrderedDict = OrderedDict()
_SCAN_USED = [0]


def _source_class(Base):
    """A subclass of the current ``gpu.GpuSource`` (plain, or mapnet_sim's
    LazySource) that also holds each return's scan index (thinned like
    ``xyz``) and the per-scan origin table, so ``origin_table[scan]`` is each
    return's sensor position."""
    lazy = isinstance(getattr(Base, "xyz", None), property)
    budget = float(os.environ.get("GPU_DATA_GB", "3")) * 1e9

    class BeamSource(Base):
        def __init__(self, cloud, weight, region, device, **kw):
            n_xyz = None if cloud.xyz is None else len(cloud.xyz)
            super().__init__(cloud, weight, region, device, **kw)
            scan, table = load_beams(cloud.path)
            n = len(scan)
            assert n_xyz is None or n_xyz == n, f"{cloud.path}: scan index does not match"
            max_points = kw.get("max_points", 12_000_000)
            if n > max_points:      # the same thinning GpuSource applied to xyz
                scan = scan[np.sort(np.random.default_rng(0).choice(n, max_points, replace=False))]
            # A 16-bit index when the run has few enough scans (most do).
            s = torch.from_numpy(scan.astype(np.int16 if len(table) <= 32767 else np.int32))
            dev = getattr(self, "_dev", device)
            self.origin_table = torch.from_numpy(table).to(dev)
            if lazy:
                self.__dict__["_scan"] = s.pin_memory()
            else:
                self.scan = s.to(device)

        if lazy:
            # LazySource's own cache, extended by the scan index: the four
            # arrays of a source are on the card together or not at all.
            def _get(self):
                key = id(self)
                if key in _SCAN_CACHE:
                    _SCAN_CACHE.move_to_end(key)
                    return _SCAN_CACHE[key]
                cpu = (self._xyz, self._t, self._bright, self._scan)

                def nbytes(item):
                    return sum(x.numel() * x.element_size() for x in item if x is not None)
                size = nbytes(cpu)
                while _SCAN_CACHE and _SCAN_USED[0] + size > budget:
                    _, old = _SCAN_CACHE.popitem(last=False)
                    _SCAN_USED[0] -= nbytes(old)
                item = tuple(None if x is None else x.to(self._dev, non_blocking=True)
                             for x in cpu)
                _SCAN_CACHE[key] = item
                _SCAN_USED[0] += size
                return item

            scan = property(lambda self: self._get()[3])

    return BeamSource


# --------------------------------------------------------------------------- #
# Installing
# --------------------------------------------------------------------------- #
_INSTALLED = [False]


def install() -> None:
    """Patch the map model's package for the ``profile+beam`` feature set:
    channel names and --features, GPU and CPU channels, whole-map grids (every
    Cloud remembers its file so its beams can be read), and training crops and
    sources. Call it after mapnet_sim's _lazy_sources() when that is used."""
    if _INSTALLED[0]:
        return
    from rocklabel.train.mapnet import clouds as CL
    from rocklabel.train.mapnet import grade as G
    from rocklabel.train.mapnet import train as T

    init = CL.Cloud.__init__

    def cloud_init(self, path, labels_path=None):
        init(self, path, labels_path)
        self.path = os.path.abspath(path)
    CL.Cloud.__init__ = cloud_init

    base_channels = GRID.channels

    def channels(feature_set: str = "base") -> tuple[str, ...]:
        return (base_channels("profile") + BEAM_CHANNELS if wants(feature_set)
                else base_channels(feature_set))
    GRID.channels = channels
    T.channels = channels
    try:
        from rocklabel.train.mapnet import evaluate as E
        E.channels = channels
    except Exception:
        pass

    add = T.add_arguments

    def add_arguments(ap):
        add(ap)
        for act in ap._actions:
            if "--features" in act.option_strings:
                act.choices = list(act.choices) + [FEATURE_SET]
    T.add_arguments = add_arguments

    gpu_features = GPU.features_from_grid

    def features_from_grid(grid, device, feature_set: str = "base"):
        if not wants(feature_set):
            return gpu_features(grid, device, feature_set)
        ceil, npass = _grid_beams_t(grid, device)
        x, valid, q90 = gpu_features(grid, device, "profile")
        vt = torch.from_numpy(valid).to(device)
        qt = torch.from_numpy(q90 - grid.floor_z).to(device).float()
        bc = beam_channels(ceil, npass, x[0, GROUND] / 10, qt, vt)
        return torch.cat([x, bc[None]], 1), valid, q90
    GPU.features_from_grid = features_from_grid

    cpu_features = GRID.features

    def features(grid, feature_set: str = "base"):
        if not wants(feature_set):
            return cpu_features(grid, feature_set)
        ceil, npass = _grid_beams_t(grid, torch.device("cpu"))
        x, st = cpu_features(grid, "profile")
        bc = beam_channels(ceil, npass, torch.from_numpy(x[GROUND] / 10),
                           torch.from_numpy((st["q90_abs"] - grid.floor_z).astype(np.float32)),
                           torch.from_numpy(st["valid"]))
        return np.concatenate([x, bc.numpy().astype(np.float32)]), st
    GRID.features = features
    G.features = features

    plain_map_grid = G.map_grid

    def grade_map_grid(cloud, t_max=None, margin_m: float = 1.5, bright: bool = True):
        if getattr(cloud, "path", None):
            return map_grid(cloud, t_max, margin_m, bright)
        return plain_map_grid(cloud, t_max, margin_m, bright)
    G.map_grid = grade_map_grid

    GPU.GpuSource = _source_class(GPU.GpuSource)
    GPU.GpuCrops = BeamCrops
    _INSTALLED[0] = True
    print(f"beam channels: {FEATURE_SET} = profile + {BEAM_CHANNELS}, "
          f"{CROP_BEAMS} beams per crop", flush=True)


def needs_beams(checkpoints) -> bool:
    """Whether any of these checkpoints was trained on beam channels."""
    for p in checkpoints:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if wants(ck.get("feature_set")):
            return True
    return False


# --------------------------------------------------------------------------- #
# Tests and pictures
# --------------------------------------------------------------------------- #
def _scene(els_deg=(-4, -6, -8, -11, -15, -20, -27), az_step: float = 0.25):
    """Flat floor at z=0, sensor 0.57 m up at the origin, beams at a few
    elevations all round, one 0.3 m box 2.0-2.3 m out along +x."""
    o = np.array([0.0, 0.0, 0.57])
    box_lo, box_hi = np.array([2.0, -0.25, 0.0]), np.array([2.3, 0.25, 0.30])
    els = np.radians(els_deg)
    azs = np.radians(np.arange(0, 360, az_step))
    E, A = np.meshgrid(els, azs)
    d = np.c_[(np.cos(E) * np.cos(A)).ravel(), (np.cos(E) * np.sin(A)).ravel(), np.sin(E).ravel()]
    t_floor = -o[2] / d[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (box_lo - o) / d, (box_hi - o) / d
    tn = np.nanmax(np.minimum(t1, t2), 1)
    tx = np.nanmin(np.maximum(t1, t2), 1)
    hit_box = (tn <= tx) & (tn > 0)
    t = np.where(hit_box & (tn < t_floor), tn, t_floor)
    p = o + t[:, None] * d
    keep = np.hypot(p[:, 0], p[:, 1]) <= 8.0
    return o, p[keep], box_lo, box_hi, els


def selftest() -> None:
    """Synthetic-geometry checks of the beam walk, on the CPU."""
    dev = torch.device("cpu")
    o, p, box_lo, box_hi, els = _scene()
    grid = BeamGrid(-5.0, -5.0, 400, 400, 0.0, device=dev)
    grid.add(p, None, np.tile(o, (len(p), 1)))
    ceil, npass = grid.beam_coarse()
    tol = BEAM_DZ / 2 + 1e-3        # a bin's centre may sit half a bin below its sample
    cx = grid.x0 + (np.arange(grid.wc) + 0.5) * BEAM_CELL_M
    cy = grid.y0 + (np.arange(grid.hc) + 0.5) * BEAM_CELL_M
    rings = np.sort(o[2] / np.tan(-els))
    rings = rings[rings <= 8.0]
    print(f"{len(p)} beams; floor rings at {np.round(rings, 3).tolist()} m")
    fails = []

    # (a) open floor along +y: the lowest beams over a cell are the next
    # ring's, whose height there is o_z (1 - d / r_next). ceil (2nd-lowest
    # sample here: cells hold < 200) is at least that at the cell's far corner
    # and, with several of that ring's beams per cell, close to it.
    i = int(np.argmin(np.abs(cx - 0.0)))
    rows = []
    for j in range(grid.hc):
        dc = math.hypot(cx[i], cy[j])
        if not (0.55 < dc < rings[-1] - 0.2) or cy[j] < 0:
            continue
        if np.min(np.abs(dc - (rings - STOP_M))) < 0.07:
            continue              # a cell straddling where a ring's beams stop
        r_next = rings[rings - STOP_M >= dc][0]
        hi_ = o[2] * (1 - dc / r_next)                          # at the cell centre
        lo_ = o[2] * (1 - (dc + BEAM_CELL_M / math.sqrt(2)) / r_next)   # far corner
        got = ceil[j, i]
        rows.append((dc, got, hi_))
        if not (lo_ - tol <= got <= hi_ + 0.02):
            fails.append(f"(a) d={dc:.2f}: ceil {got:.3f} not in [{lo_:.3f}, {hi_:.3f}]")
    err = np.array([g - h for _, g, h in rows])
    print(f"(a) open floor, {len(rows)} cells 0.55-{rings[-1] - 0.2:.1f} m along +y: "
          f"ceil {np.min([g for _, g, _ in rows]):.3f}-{np.max([g for _, g, _ in rows]):.3f} m; "
          f"ceil - analytic(next ring, cell centre) {err.min():+.4f}..{err.max():+.4f} m, "
          f"median {np.median(err):+.4f}")
    for dc, g, h in rows[::12]:
        print(f"    d={dc:.2f} m  ceil={g:.3f}  analytic={h:.3f}")

    # (b) shadow behind the box: a beam passing over (x, y) cleared the box's
    # far top edge, so its height there is at least o_z - (o_z - 0.3) x / 2.3.
    sh_x = (cx >= 2.45) & (cx <= 4.5)
    sh_y = np.abs(cy) <= 0.15
    sub_c, sub_n = ceil[np.ix_(sh_y, sh_x)], npass[np.ix_(sh_y, sh_x)]
    xs = np.broadcast_to(cx[sh_x] + BEAM_CELL_M / 2, sub_c.shape)
    los = o[2] - (o[2] - box_hi[2]) * xs / box_hi[0]
    passed = sub_n > 0
    margin = (sub_c - los)[passed]
    bad = int((margin < -tol).sum())
    print(f"(b) shadow 2.45-4.5 m behind the box: {sub_n.size} cells, {int((~passed).sum())} "
          f"never passed over; the rest {passed.sum()} have ceil - line of sight >= "
          f"{margin.min() if len(margin) else float('nan'):+.4f} m "
          f"(ceil {sub_c[passed].min() if passed.any() else float('nan'):.3f}+ m)")
    if bad:
        fails.append(f"(b) {bad} shadow cells carved below the line of sight")
    # The same ranges straight behind the box (+x) and on open floor (-x).
    j0 = int(np.argmin(np.abs(cy - 0.0)))
    print("    range m   ceil behind box (npass)   ceil open floor (npass)")
    for d in (2.4, 2.6, 2.8, 3.0, 3.5, 4.0, 4.5):
        kb, ko = int(np.argmin(np.abs(cx - d))), int(np.argmin(np.abs(cx + d)))
        print(f"    {d:4.1f}      {ceil[j0, kb]:.3f} ({npass[j0, kb]:3d})"
              f"              {ceil[j0, ko]:.3f} ({npass[j0, ko]:3d})")

    # (c) the box's own cells (map cells, 2.5 cm) are never carved below the
    # highest return in them.
    fc, fn = grid.beam_fine()
    col = np.floor((p[:, 0] - grid.x0) / grid.cell).astype(int)
    row = np.floor((p[:, 1] - grid.y0) / grid.cell).astype(int)
    on = (p[:, 0] >= box_lo[0]) & (p[:, 0] <= box_hi[0]) & (np.abs(p[:, 1]) <= box_hi[1]) \
        & (p[:, 2] > 0.005)
    zmax = {}
    for r_, c_, z_ in zip(row[on], col[on], p[on, 2]):
        zmax[(r_, c_)] = max(zmax.get((r_, c_), -1.0), z_)
    gap = np.array([fc[r_, c_] - z_ for (r_, c_), z_ in zmax.items()])
    print(f"(c) box: {len(zmax)} map cells with returns on it; ceil - highest return "
          f">= {gap.min():+.4f} m ({int(np.isinf(gap).sum())} never passed over)")
    if (gap < -tol).any():
        fails.append(f"(c) {(gap < -tol).sum()} box cells carved below their returns")

    # (d) the augmentation's terrain dz(x, y) applied to returns AND samples
    # leaves ceil - surface unchanged (up to dz's change across a 5 cm cell).
    tilt = torch.tensor([0.04, -0.03])
    bumps = [(torch.tensor([1.5, 1.0]), 0.8, 0.10), (torch.tensor([-2.0, 0.5]), 0.5, -0.12)]
    dzf = _height_field(tilt, bumps)
    corner = torch.tensor([grid.x0, grid.y0])
    pt = torch.tensor(p, dtype=torch.float32)
    p_aug_h = pt[:, 2] + dzf(pt[:, :2])
    ot = torch.tensor(np.tile(o, (len(p), 1)), dtype=torch.float32)

    def run(ret_h, z_of):
        h_ = torch.zeros(grid.hc * grid.wc * BEAM_NB, dtype=torch.int32)
        n_ = torch.zeros(grid.hc * grid.wc, dtype=torch.int32)
        carve(h_, n_, ot[:, :2] - corner, ot[:, 2], pt[:, :2] - corner, ret_h,
              grid.wc, grid.hc, z_of)
        hv = h_.view(-1, BEAM_NB)
        return (ceiling(hv, n_).numpy().reshape(grid.hc, grid.wc),
                hv.sum(1).numpy().reshape(grid.hc, grid.wc))
    # Right (what BeamCrops does): walk the undeformed beam, then move every
    # sample by dz at its own xy. Wrong, for contrast: returns moved, samples not.
    c_ok, n_ok = run(pt[:, 2], lambda q, h: h + dzf(q + corner))
    c_bad, _ = run(pt[:, 2], None)
    n_in = grid.bhist.reshape(-1, BEAM_NB).sum(1).reshape(grid.hc, grid.wc)
    gx, gy = np.meshgrid(cx, cy)
    dz_c = dzf(torch.tensor(np.c_[gx.ravel(), gy.ravel()], dtype=torch.float32)).numpy() \
        .reshape(gx.shape)
    # Cells where the field moved samples across either end of the band
    # (lifted over the top: a different count and rank; pushed under the
    # bottom: clamped into the bottom bin) are left out and counted.
    m0 = (npass > 0) & (n_in > 0)
    bottom = BEAM_Z_LO + BEAM_DZ
    m = m0 & (n_ok == n_in) & (ceil > bottom) & (c_ok > bottom)
    print(f"(d) {int((m0 & ~m).sum())} of {int(m0.sum())} cells left out: the field moved "
          "samples across an end of the band")
    diff = (c_ok - dz_c)[m] - ceil[m]
    print(f"(d) terrain dz on returns and samples: (ceil_aug - dz) - ceil over {m.sum()} cells: "
          f"{diff.min():+.4f}..{diff.max():+.4f} m, |diff| > 1 cm in {np.mean(np.abs(diff) > 0.01):.4f} "
          f"(bound: dz's change across a cell plus a 1 cm bin)")
    if np.abs(diff).max() > 0.02:
        fails.append(f"(d) ceil - surface changed by up to {np.abs(diff).max():.4f} m")
    # Floor cells with returns: none carved below their (deformed) returns.
    pa = p_aug_h.numpy()
    rc_ = np.floor((p[:, 1] - grid.y0) / BEAM_CELL_M).astype(int)
    cc_ = np.floor((p[:, 0] - grid.x0) / BEAM_CELL_M).astype(int)
    inb = (rc_ >= 0) & (rc_ < grid.hc) & (cc_ >= 0) & (cc_ < grid.wc)
    lowest = np.full(ceil.shape, np.inf)
    np.minimum.at(lowest, (rc_[inb], cc_[inb]), pa[inb])
    has = np.isfinite(lowest)
    under_ok = int((c_ok[has] < lowest[has] - 0.01).sum())
    under_bad = int((c_bad[has] < lowest[has] - 0.01).sum())
    print(f"    cells with returns carved >1 cm below their lowest return: {under_ok} of "
          f"{has.sum()} with samples deformed; {under_bad} if only the returns were")
    if under_ok:
        fails.append(f"(d) {under_ok} cells carved below their own returns")

    _crop_check(o, p)
    # A dense scan (a ring every 0.5 degrees), where low beams skim the floor.
    o, p, *_ = _scene(tuple(-np.arange(4.0, 30.0, 0.5)), 0.5)
    print(f"dense scene: {len(p)} beams")
    _crop_check(o, p)
    print("SELFTEST", "FAILED:\n  " + "\n  ".join(fails) if fails else "PASSED")


def _crop_check(o, p) -> None:
    """A training crop with augmentation off must carry the same beam
    statistics as a whole-map BeamGrid over the same square."""
    from rocklabel.train.mapnet.data import Aug
    dev = torch.device("cpu")

    class FakeCloud:
        floor_z, duration = 0.0, 1.0

    class Labels:
        # 1 within 10 cm of the box, so crops can tell box cells from floor.
        def sample(self, xy):
            near = ((xy[:, 0] >= 1.9) & (xy[:, 0] <= 2.4) & (xy[:, 1].abs() <= 0.35))
            return near.to(torch.int8)

    class Src:
        weight, region, bright = 1.0, None, None
        cloud, labels = FakeCloud(), Labels()
        xyz = torch.tensor(p, dtype=torch.float32)
        t = torch.zeros(len(p))
        scan = torch.zeros(len(p), dtype=torch.int16)
        origin_table = torch.tensor(o[None], dtype=torch.float32)

    # Off the 5 cm lattice the scene's samples sit on (sensor at 0, 0), so no
    # sample lies exactly on a cell border, where the two frames' rounding
    # may differ.
    c = np.array([2.6137, 0.4219])
    S = 96

    class Crops(BeamCrops):
        def _plan(self, rng):
            return Src(), 1.0, c

    crops = Crops([Src()], S, Aug(off=True), dev, FEATURE_SET)
    x, y = crops.batch(1, np.random.default_rng(0))
    half = S * CELL_M / 2
    g = BeamGrid(c[0] - half, c[1] - half, S, S, 0.0, device=dev)
    g.add(p, None, np.tile(o, (len(p), 1)))
    gc, gn = g.beam_fine()
    cc, cn = (a[0].numpy() for a in crops.last_beams)
    same_n = (gn == cn).mean()
    both = (gn > 0) & (cn > 0)
    dc = np.abs(gc[both] - cc[both]).max()
    print(f"crop vs grid (aug off, {S}x{S}): channels {x.shape[1]}, npass equal in "
          f"{same_n:.4f} of cells, max |ceil difference| {dc:.5f} m")
    assert x.shape[1] == len(GRID.channels("profile")) + 3
    assert same_n > 0.995 and dc < 0.002, "crop and whole-map beams disagree"
    # Augmented crops (rotation, scale, flip, z scale, terrain; no jitter):
    # floor returns must still not stand above where neighbouring beams
    # passed. (Cells at the box's sides do, by design: a 5 cm beam cell
    # straddling a side holds box-top returns and floor that low beams
    # skimmed past. They are counted separately.)
    names = GRID.channels("profile") + BEAM_CHANNELS
    over_i, obs_i = names.index("beam_over"), names.index("observed")
    plain_carve = carve
    cases = (("aug off", Aug(off=True), True),
             ("aug on", Aug(jitter_m=(0.0, 0.0), terrain_p=1.0, thin_p=0.0), True),
             ("aug on, samples NOT moved (wrong)", Aug(jitter_m=(0.0, 0.0), terrain_p=1.0,
                                                       thin_p=0.0), False))
    for label, aug, right in cases:
        if not right:
            globals()["carve"] = lambda *a_: plain_carve(*a_[:8])     # drops z_of
        try:
            crops = Crops([Src()], S, aug, dev, FEATURE_SET)
            x, y = crops.batch(8, np.random.default_rng(1))
        finally:
            globals()["carve"] = plain_carve
        obs = x[:, obs_i] > 0
        floor = obs & (y == 0)
        f_floor = float((x[:, over_i][floor] > 0.3).float().mean())
        f_all = float((x[:, over_i][obs] > 0.3).float().mean())
        print(f"crops {label}: q90 > 3 cm above ceil in {f_floor:.4f} of "
              f"{int(floor.sum())} floor cells ({f_all:.4f} of all observed)")
        if right:
            assert f_floor < 0.005, f"augmented crops carve their own floor ({label})"


def look(cname: str = "KSC2", t_first: float = 90.0) -> str:
    """Height above ground and the three beam channels on a real map, after
    the first ``t_first`` seconds and at the end, with the rock outlines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rocklabel.train.mapnet.clouds import Cloud
    install()
    os.chdir(ROCKLABEL)
    cloud = Cloud(os.path.join(HERE, "data-real", cname + ".npz"),
                  os.path.join(HERE, "data-real", cname + ".labels.json"))
    from rocklabel.train.mapnet import grade as G
    names = GRID.channels(FEATURE_SET)
    show = [("rel_q90", "height above ground (q90), m", -0.1, 0.4, 0.1),
            ("beam_pass", "beam_pass", 0, 1.05, 1.0),
            ("beam_ceil", "beam_ceil: ceil (1% beam quantile) - ground, m (white: none)", -0.1, 0.6, 0.1),
            ("beam_over", "beam_over: q90 - ceil, m", -0.3, 0.3, 0.1)]
    rows = []
    for label, t_max in ((f"first {t_first:.0f} s", t_first), ("whole run", None)):
        t0 = time.monotonic()
        grid = G.map_grid(cloud, t_max)
        sec = time.monotonic() - t0
        x, st = GRID.features(grid, FEATURE_SET)
        rows.append((label, grid, x, st, sec))
        print(f"{cname} {label}: grid {grid.w}x{grid.h} built in {sec:.1f} s", flush=True)
    path, cloud.path = cloud.path, None             # the same whole run without beams
    t0 = time.monotonic()
    G.map_grid(cloud)
    print(f"{cname} whole run without beams: {time.monotonic() - t0:.1f} s", flush=True)
    cloud.path = path
    fig, axes = plt.subplots(2, 4, figsize=(22, 11.5))
    for ri, (label, grid, x, st, sec) in enumerate(rows):
        ext = [grid.x0, grid.x0 + grid.w * grid.cell, grid.y0, grid.y0 + grid.h * grid.cell]
        for ci, (ch, title, vmin, vmax, unit) in enumerate(show):
            ax = axes[ri, ci]
            img = x[names.index(ch)] * unit
            if ch == "rel_q90":
                img = np.where(st["valid"], img, np.nan)
            cmap = plt.get_cmap("RdBu_r" if ch == "beam_over" else "viridis").copy()
            cmap.set_bad("0.85")
            if ch == "beam_ceil":
                img = np.where(img >= NO_PASS * unit - 1e-6, np.nan, img)
                cmap.set_bad("white")
            im = ax.imshow(img, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax,
                           interpolation="nearest")
            for rock in cloud.labels.rocks:
                v = np.asarray(rock.vertices)
                v = np.vstack([v, v[:1]])
                ax.plot(v[:, 0], v[:, 1], color="#ff2d55", lw=0.9)
            a = np.vstack([cloud.labels.arena, cloud.labels.arena[:1]])
            ax.plot(a[:, 0], a[:, 1], color="y", lw=0.8)
            lo, hi = cloud.labels.arena.min(0), cloud.labels.arena.max(0)
            ax.set_xlim(lo[0] - 0.8, hi[0] + 0.8)
            ax.set_ylim(lo[1] - 0.8, hi[1] + 0.8)
            ax.set_aspect("equal")
            ax.set_title(f"{label}: {title}", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        k = int(np.searchsorted(cloud.scan_t, 0.0 if ri == 0 else cloud.scan_t[-1]))
        axes[ri, 0].plot(*cloud.bases[min(k, len(cloud.bases) - 1), :2], "w^", ms=8)
    fig.suptitle(f"{cname}: beam channels (red: labelled rock outlines; yellow: arena; "
                 "triangle: robot at start / end)")
    fig.tight_layout()
    out = os.path.join(HERE, "experiments", "look", f"beam-channels-{cname}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=80)
    print("wrote", out)
    return out


def bench(paths: list[str], size: int, batch: int, reps: int = 5) -> None:
    """Seconds per training batch with and without beams, sim clouds."""
    sys.path.insert(0, HERE)
    os.chdir(ROCKLABEL)
    import mapnet_sim
    from rocklabel.train.mapnet.clouds import Cloud
    from rocklabel.train.mapnet.data import Aug
    mapnet_sim._lazy_sources()
    if os.environ.get("WINDOW_P"):
        import firstsight
        firstsight.install()
    install()
    dev = torch.device("cuda")
    srcs = []
    for p in paths:
        cl = Cloud(p)
        cl.name = "SIM_" + "_".join(p.split(os.sep)[-3:-1])
        srcs.append(GPU.GpuSource(cl, 1.0, None, dev))
    for fs in ("profile", FEATURE_SET, "profile", FEATURE_SET):
        crops = GPU.GpuCrops(srcs, size, Aug(), dev, fs)
        rng = np.random.default_rng(0)
        crops.batch(batch, rng)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for _ in range(reps):
            x, y = crops.batch(batch, rng)
        torch.cuda.synchronize()
        print(f"{fs:14s} size {size} batch {batch}: {(time.monotonic() - t0) / reps:.3f} s/batch "
              f"({x.shape[1]} channels), peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
              flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        selftest()
    elif cmd == "look":
        look(*(sys.argv[2:3] or ["KSC2"]))
    elif cmd == "bench":
        a = sys.argv[2:]
        size = int(a[a.index("--size") + 1]) if "--size" in a else 192
        nb = int(a[a.index("--batch") + 1]) if "--batch" in a else 16
        paths = [q for q in a if q.endswith(".npz")]
        bench(paths, size, nb)
