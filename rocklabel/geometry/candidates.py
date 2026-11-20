"""Group the points left on screen into rock-sized blobs to jump between.

Once the labeler hides the sand (relief "hide below") and the one-off stray
returns ("seen by at least N scans"), what remains is mostly rocks - but on a
10 m arena they are a few dozen small specks, easy to miss and slow to hunt
for by orbiting. This groups those survivors into connected blobs on a fine
floor grid, so the labeler can fly to each one in turn.

It only *suggests* where to look. Nothing here becomes a label: the person
still decides what is a rock and places the shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, label

#: Floor grid the blobs are built on. Finer than a rock, coarse enough that
#: one rock's points join into one blob.
CELL_M = 0.05
#: A blob needs this many points to be worth flying to; fewer is a stray.
MIN_POINTS = 6
#: Anything wider than this is a wall or a berm, not a rock. Generous on
#: purpose: a rock pile with the sand dug out beside it can be 2 m across, and
#: it is better to fly past one wall than to skip a pile.
MAX_EXTENT_M = 2.5
#: Taller than this above the local ground is a person, a post or a net, not
#: a rock - and outside an arena there are plenty of them.
MAX_RELIEF_M = 0.6


@dataclass
class Candidate:
    center: np.ndarray      # (3,) xy centroid, z at the blob's median height
    lo: np.ndarray          # (3,) bounding box
    hi: np.ndarray
    n_points: int
    peak_relief_m: float    # tallest point above the local ground


def find_candidates(xyz: np.ndarray, relief: np.ndarray, cell_m: float = CELL_M,
                    min_points: int = MIN_POINTS,
                    max_extent_m: float = MAX_EXTENT_M,
                    max_relief_m: float = MAX_RELIEF_M) -> list[Candidate]:
    """Connected blobs of ``xyz`` (already filtered to what is on screen).

    Cells touching diagonally join, and the occupancy is grown by one cell
    first so a rock whose returns leave a one-cell gap is still one blob.
    Biggest blobs come first.
    """
    xyz = np.asarray(xyz, float)
    relief = np.asarray(relief, float)
    if len(xyz) == 0:
        return []
    ij = np.floor(xyz[:, :2] / cell_m).astype(np.int64)
    ij -= ij.min(axis=0)
    shape = tuple(ij.max(axis=0) + 1)
    occupied = np.zeros(shape, bool)
    occupied[ij[:, 0], ij[:, 1]] = True
    grown = binary_dilation(occupied, structure=np.ones((3, 3), bool))
    labels, n = label(grown, structure=np.ones((3, 3), bool))
    point_label = labels[ij[:, 0], ij[:, 1]]

    out: list[Candidate] = []
    order = np.argsort(point_label, kind="stable")
    sorted_labels = point_label[order]
    starts = np.flatnonzero(np.r_[True, np.diff(sorted_labels) != 0])
    ends = np.r_[starts[1:], len(order)]
    for s, e in zip(starts, ends):
        if e - s < min_points:
            continue
        idx = order[s:e]
        pts = xyz[idx]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        if max(hi[0] - lo[0], hi[1] - lo[1]) > max_extent_m:
            continue
        if float(relief[idx].max()) > max_relief_m:
            continue
        center = np.array([pts[:, 0].mean(), pts[:, 1].mean(), float(np.median(pts[:, 2]))])
        out.append(Candidate(center, lo, hi, int(e - s), float(relief[idx].max())))
    out.sort(key=lambda c: c.n_points, reverse=True)
    return out
