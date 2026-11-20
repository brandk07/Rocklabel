"""Find dug ground (craters, trenches) by geometry alone, no training.

    python dig.py LANCE|KSC2 [--t SECONDS] [--live STEP_SECONDS]

Per 5 cm cell: median height. Two measures of 'dug':
  below   how far the cell sits under the median ground of a 3 m window
  pond    how deep water would stand there if the arena were flooded and
          left to drain over its edge (so a slope down to a wall is not dug,
          a pit with a rim all round is)
A cell is dug when below >= BELOW_M and it belongs to a patch that holds
water (pond >= POND_M somewhere). Patches under AREA_M2 are dropped. A pit
hides its own bottom from a low lidar, so unseen cells ringed by dug cells
count as dug. Picture and numbers: experiments/dig/.
--t     use only the first SECONDS of the run
--live  rerun every STEP seconds of the run and report when each labelled
        (or finally found) dug patch first shows, and the false area over time
"""
import heapq, json, os, sys
import numpy as np
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.expanduser("~/Documents/Rocklabel/rocklabel")
CELL, WIN_M, BELOW_M, POND_M, AREA_M2, BIG_M2 = 0.05, 3.0, 0.05, 0.03, 0.15, 1.2


def cell_median(xyz, x0, y0, w, h):
    ci = ((xyz[:, 1] - y0) / CELL).astype(np.int64) * w + ((xyz[:, 0] - x0) / CELL).astype(np.int64)
    o = np.lexsort((xyz[:, 2], ci)); cs = ci[o]
    start = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1]
    cnt = np.diff(np.r_[start, len(cs)])
    med = np.full(w * h, np.nan, np.float32)
    med[cs[start]] = xyz[o[start + cnt // 2], 2]
    med[cs[start][cnt < 3]] = np.nan
    return med.reshape(h, w)


def pond_depth(z, inside):
    """Priority flood from the arena edge: depth of standing water per cell."""
    h, w = z.shape
    filled = np.full((h, w), np.inf)
    edge = inside & ~ndi.binary_erosion(inside)
    heap = [(float(z[r, c]), int(r), int(c)) for r, c in zip(*np.nonzero(edge))]
    for v, r, c in heap:
        filled[r, c] = v
    heapq.heapify(heap)
    while heap:
        v, r, c = heapq.heappop(heap)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and inside[rr, cc] and filled[rr, cc] == np.inf:
                filled[rr, cc] = max(float(z[rr, cc]), v)
                heapq.heappush(heap, (filled[rr, cc], rr, cc))
    return np.where(inside, filled - z, 0.0)


class Map:
    def __init__(self, name):
        if name == "LANCE":
            z = np.load(RL + "/training/caches/mapnet-v1/clouds/LANCE.npz")
            lab = json.load(open(os.path.expanduser("~/Downloads/terrain-kinds-run/labels/ksc-proposed/"
                                                    "lance_raw_data_2026_05_20-12_50_53_0.lidar.noselfhits.labels.json")))
        else:
            z = np.load(f"{HERE}/data-real/{name}.npz")
            lab = json.load(open(f"{HERE}/data-real/{name}.labels.json"))
        self.lab, self.floor = lab, float(z["floor_z"])
        xyz, t = z["xyz"][::3], z["t"][::3]
        self.bases, self.scan_t = z["bases"], z["scan_t"]
        arena = np.asarray(lab["arena"]["vertices"], float)
        self.x0, self.y0 = arena.min(0) - 0.5
        x1, y1 = arena.max(0) + 0.5
        ok = (np.abs(xyz[:, 2] - self.floor) < 0.8) & (xyz[:, 0] > self.x0) & (xyz[:, 0] < x1) \
            & (xyz[:, 1] > self.y0) & (xyz[:, 1] < y1)
        self.xyz, self.t = xyz[ok], t[ok]
        self.w, self.h = int((x1 - self.x0) / CELL) + 1, int((y1 - self.y0) / CELL) + 1
        from matplotlib.path import Path
        self.gx, self.gy = np.meshgrid(self.x0 + (np.arange(self.w) + 0.5) * CELL,
                                       self.y0 + (np.arange(self.h) + 0.5) * CELL)
        self.cxy = np.c_[self.gx.ravel(), self.gy.ravel()]
        self.inside = Path(arena).contains_points(self.cxy, radius=-0.15).reshape(self.h, self.w) \
            & Path(arena).contains_points(self.cxy).reshape(self.h, self.w)
        self.truth = [(s["kind"], s["id"], np.asarray(s["vertices"], float),
                       Path(np.asarray(s["vertices"], float)).contains_points(self.cxy).reshape(self.h, self.w))
                      for k_ in ("craters", "trenches") for s in lab.get(k_, [])]

    def analyse(self, tmax=None):
        xyz = self.xyz if tmax is None else self.xyz[: int(np.searchsorted(self.t, tmax, "right"))]
        med = cell_median(xyz, self.x0, self.y0, self.w, self.h) - self.floor
        obs = np.isfinite(med) & self.inside
        if obs.sum() < 400:
            return None
        idx = ndi.distance_transform_edt(~obs, return_distances=False, return_indices=True)
        fill = med[idx[0], idx[1]]
        smooth = ndi.median_filter(fill, size=3)
        ref = ndi.median_filter(fill, size=int(WIN_M / CELL) | 1, mode="nearest")
        below = np.where(obs, ref - smooth, 0.0)
        # only ground seen so far (grown a little) can hold water; the unseen rest drains
        seen = ndi.binary_fill_holes(ndi.binary_dilation(obs, iterations=3)) & self.inside   # a ringed blank is a hidden pit bottom
        pond = pond_depth(smooth.astype(np.float64), seen)
        dug = ndi.binary_opening(below >= BELOW_M, iterations=1)
        lbl, n = ndi.label(dug)
        found = []
        for i in range(1, n + 1):
            m = lbl == i
            area = m.sum() * CELL * CELL
            if area < AREA_M2 or pond[m].max() < POND_M:
                lbl[m] = 0; continue
            p = self.cxy[m.ravel()]
            ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((p - p.mean(0)).T)), 1e-9))
            found.append({"id": i, "area_m2": round(float(area), 2), "long": round(float(ev[1] / ev[0]), 2),
                          "below_cm": round(float(below[m].max() * 100), 1), "pond_cm": round(float(pond[m].max() * 100), 1),
                          "centre": [round(float(v), 2) for v in p.mean(0)],
                          "kind": "crater" if area <= BIG_M2 and ev[1] / ev[0] < 2.2 else "dug area"})
        keep = lbl > 0
        keep |= ndi.binary_fill_holes(keep | (ndi.binary_dilation(keep, iterations=2) & ~obs & self.inside)) & ~obs & self.inside
        return {"med": med, "obs": obs, "below": below, "pond": pond, "keep": keep, "lbl": lbl, "found": found}

    def score(self, a):
        rows, tmask = [], np.zeros((self.h, self.w), bool)
        for kind, sid, v, m in self.truth:
            tmask |= m
            ids = np.unique(a["lbl"][m & a["keep"]])
            rows.append({"label": f"{kind} {sid}", "covered": round(float((m & a["keep"]).sum() / max(m.sum(), 1)), 2),
                         "called": sorted({f["kind"] for f in a["found"] if f["id"] in ids})})
        false = float((a["keep"] & ~ndi.binary_dilation(tmask, iterations=3)).sum() * CELL * CELL) if self.truth else None
        return rows, false

    def dist(self, tt, c):
        k = int(np.clip(np.searchsorted(self.scan_t, tt), 0, len(self.scan_t) - 1))
        return float(np.linalg.norm(self.bases[k, :2] - np.asarray(c)))


def main():
    name = sys.argv[1]
    M = Map(name)
    if "--live" in sys.argv:
        step = float(sys.argv[sys.argv.index("--live") + 1])
        end = M.analyse()
        targets = [(f"{k} {i}", m, self_c) for k, i, v, m in M.truth for self_c in [v.mean(0)]] or \
                  [(f"{f['kind']} at {f['centre']}", end["lbl"] == f["id"], f["centre"]) for f in end["found"]]
        first, line = {n_: None for n_, _, _ in targets}, []
        for ts in np.arange(step, float(M.scan_t[-1]) + step, step):
            a = M.analyse(ts)
            if a is None:
                line.append((ts, 0.0, 0.0)); continue
            tm = np.zeros((M.h, M.w), bool)
            for n_, m, c in targets:
                tm |= m
                if first[n_] is None and (m & a["keep"]).sum() >= 0.3 * m.sum():
                    first[n_] = (float(ts), M.dist(ts, c))
            line.append((float(ts), float(a["keep"].sum() * CELL * CELL),
                         float((a["keep"] & ~ndi.binary_dilation(tm, iterations=3)).sum() * CELL * CELL)))
        print(f"{name} live, every {step:.0f} s. First time 30% of each patch is called dug:")
        for n_, m, c in targets:
            d0 = min(M.dist(ts, c) for ts in np.arange(0, float(M.scan_t[-1]), 5.0))
            print(f"   {n_}: " + ("never" if first[n_] is None else f"{first[n_][0]:.0f} s, robot {first[n_][1]:.1f} m away")
                  + f"   (closest the robot ever gets: {d0:.1f} m)")
        print("   dug area outside those patches over time (m2): " + " ".join(f"{int(t_)}:{f_:.1f}" for t_, _, f_ in line[:: max(len(line) // 20, 1)]))
        json.dump({"first": first, "timeline": line}, open(f"{HERE}/experiments/dig/{name}-live.json", "w"), indent=1)
        return
    tmax = float(sys.argv[sys.argv.index("--t") + 1]) if "--t" in sys.argv else None
    a = M.analyse(tmax)
    rows, false = M.score(a)
    tag = name + ("" if tmax is None else f"-t{int(tmax)}")
    json.dump({"found": a["found"], "labels": rows, "false_m2": false}, open(f"{HERE}/experiments/dig/{tag}.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(27, 9))
    ext = [M.x0, M.x0 + M.w * CELL, M.y0, M.y0 + M.h * CELL]
    ax[0].imshow(np.where(a["obs"], a["med"], np.nan), origin="lower", cmap="gray", vmin=-0.25, vmax=0.3, extent=ext)
    ax[0].set_title(f"{tag}: median height above floor (m)")
    ax[1].imshow(np.where(a["obs"], a["below"], np.nan), origin="lower", cmap="RdBu", vmin=-0.2, vmax=0.2, extent=ext)
    ax[1].set_title("below the 3 m ground (blue = low); black outline = called dug")
    ax[2].imshow(np.where(a["obs"], a["pond"], np.nan), origin="lower", cmap="Blues", vmin=0, vmax=0.12, extent=ext)
    ax[2].set_title("depth of standing water if flooded (m)")
    for a_ in ax[1:]:
        a_.contour(M.gx, M.gy, a["keep"].astype(float), [0.5], colors="k", linewidths=1.5)
    for f in a["found"]:
        ax[1].annotate(f"{f['kind']} {f['below_cm']:.0f}cm", f["centre"], color="k", fontsize=11, weight="bold")
    for a_ in ax:
        for kind, sid, v, m in M.truth:
            vv = np.vstack([v, v[:1]]); a_.plot(vv[:, 0], vv[:, 1], color="lime" if kind == "crater" else "orange", lw=2)
        for r in M.lab["rocks"]:
            v = np.asarray(r["vertices"]); vv = np.vstack([v, v[:1]]); a_.plot(vv[:, 0], vv[:, 1], color="cyan", lw=0.8)
        a_.set_aspect("equal")
    fig.tight_layout(); fig.savefig(f"{HERE}/experiments/dig/{tag}.png", dpi=50)
    print(tag, "dug patches:")
    for f in a["found"]: print("  ", f)
    for r in rows: print("  ", r)
    print("   dug area outside the labelled shapes (m2):", None if false is None else round(false, 2))


if __name__ == "__main__":
    main()
