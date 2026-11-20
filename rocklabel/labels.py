"""Rock and crater label set: load/save of the versioned odom-frame JSON schema.

Schema v2 adds shaped labels. Every rock carries a bounding sphere
(center + radius) regardless of shape, so consumers that only care about
"roughly where / roughly how big" (driftcheck, preview, sample placement)
work for all shapes. Exact membership tests live in rocklabel.dataset.labeling.

Shapes:
  sphere   center [3], radius
  box      center [3], size [3] full extents, axis-aligned
  polygon  vertices [N, 2] odom xy, z_range (base, top); extruded prism

Schema v3 adds an optional ``arena``: one odom-frame xy polygon marking the
competition area. It is not a label - nothing inside it is called a rock -
it marks which ground is *eligible* to become a training sample at all. The
generator's crop is a box that follows the robot, so it cannot tell "four
metres to port, arena floor" from "four metres to port, a couch"; without an
arena the negative class ends up partly defined by whatever furniture shared
the room. Measured on the comforter runs, 29% of clear samples contained
structure over half a metre tall.

Schema v4 adds an optional ``level``: the mount rotation that was applied to
the cloud these centers were picked on (see :mod:`rocklabel.geometry.leveling`). It is
not geometry, it is a frame stamp - centers are world coordinates, so the
generator has to be able to tell that it is replaying the recording the same
way up. Absent (every v1-v3 file) means unlevelled.

Schema v5 adds an optional ``z_band``: the odom-frame (min, max) height slab
the labeler's z clip was left at. It is the vertical half of what ``arena``
does horizontally - together they bound the volume that is eligible to become
training data. Without it the only vertical bound is the generator's crop box,
which follows the sensor, so anything within crop_up_m *above* the sensor -
ceiling, lights, the person holding the rig - trains as clear ground. Absent
(every v1-v4 file) means no height restriction.

Schema v6 adds craters and completeness flags. Every label now has a
``kind``, "rock" or "crater", but craters are kept in their own top-level
``craters`` list, never in ``rocks``. That split is the safety property: every
existing consumer reads ``rocks`` (dataset generation, training, grading, the
live viewer), so none of them can ever be handed a crater and train or grade
it as a rock. A crater is an ordinary shape - in practice a polygon prism from
just under its floor up to its rim - and ids are unique across both lists.

v6 also adds ``complete``: ``{"rocks": bool, "craters": bool}``, whether
*every* rock / crater in the recording has been outlined. A recording whose
craters were never outlined must not teach a crater network that they are
flat ground, so training will read these to decide which outputs a recording
may supervise. Absent (every v1-v5 file) means rocks complete - today's
training already assumes that - and craters not.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from . import __version__

SCHEMA_VERSION = 7
# v1 = spheres only, v2 = shaped, v3 = + arena, v4 = + level, v5 = + z_band,
# v6 = + craters list, per-label kind, completeness flags,
# v7 = + trenches list (handled exactly like craters)
_READABLE_VERSIONS = (1, 2, 3, 4, 5, 6, 7)

#: Label kinds, and the LabelSet list / JSON key each one lives under.
KINDS = ("rock", "crater", "trench")
_LIST_OF = {"rock": "rocks", "crater": "craters", "trench": "trenches"}
#: Kinds that are dug into the ground, not standing on it. The labeler finds
#: and sizes these by depth below the ground around them.
SUNKEN_KINDS = ("crater", "trench")
#: Completeness assumed for a file that does not say (every v1-v5 file):
#: rock labelling has always been treated as complete, craters were never
#: labelled at all.
DEFAULT_COMPLETE = {"rocks": True, "craters": False, "trenches": False}


def _check_kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown label kind {kind!r} (expected one of {KINDS})")
    return kind


@dataclass
class Rock:
    id: int
    center: np.ndarray  # [3] odom-frame meters (bounding center for box/polygon)
    radius: float       # sphere radius; bounding radius for box/polygon
    shape: str = "sphere"
    size: np.ndarray | None = None       # box only: [sx, sy, sz] full extents
    vertices: np.ndarray | None = None   # polygon only: [N, 2] odom xy
    z_range: tuple[float, float] | None = None  # polygon only: (base, top)
    #: "rock" or "crater". Always matches the LabelSet list holding it.
    kind: str = "rock"


def sync_bounds(rock: Rock) -> None:
    """Recompute the bounding center/radius from the shape's own fields."""
    if rock.shape == "box":
        rock.radius = float(np.linalg.norm(np.asarray(rock.size, float)) / 2.0)
    elif rock.shape == "polygon":
        v = np.asarray(rock.vertices, float)
        z0, z1 = rock.z_range
        lo = np.array([v[:, 0].min(), v[:, 1].min(), z0])
        hi = np.array([v[:, 0].max(), v[:, 1].max(), z1])
        rock.center = (lo + hi) / 2.0
        rock.radius = float(np.linalg.norm(hi - lo) / 2.0)


def translate_rock(rock: Rock, delta) -> None:
    """Move a rock rigidly; keeps shape fields and bounds consistent."""
    delta = np.asarray(delta, float)
    rock.center = rock.center + delta
    if rock.shape == "polygon":
        rock.vertices = np.asarray(rock.vertices, float) + delta[:2]
        rock.z_range = (rock.z_range[0] + delta[2], rock.z_range[1] + delta[2])


@dataclass
class LabelSet:
    mcap_file: str = ""
    run_id: str = ""
    odom_frame: str = "odom"
    intensity_available: bool = True
    accumulator_voxel_m: float = 0.03
    #: Rocks only - never a crater. Every training/grading consumer reads this.
    rocks: list[Rock] = field(default_factory=list)
    #: Craters, kept apart from ``rocks`` so nothing downstream sees them by
    #: accident. Ids are unique across both lists.
    craters: list[Rock] = field(default_factory=list)
    #: Trenches: a third list, treated the same way as craters.
    trenches: list[Rock] = field(default_factory=list)
    #: Whether every rock / crater in the recording has been outlined.
    complete: dict = field(default_factory=lambda: dict(DEFAULT_COMPLETE))
    #: Optional arena footprint: [N, 2] odom xy, N >= 3. None = no boundary,
    #: which is the pre-v3 behavior (every candidate center is eligible).
    arena: np.ndarray | None = None
    #: Frame stamp: the levelling applied to the cloud these centers were
    #: picked on, as :func:`rocklabel.geometry.leveling.level_record` returns it.
    #: None = unlevelled, which is the pre-v4 behavior.
    level: dict | None = None
    #: Optional height slab, odom-frame (min, max) meters. The vertical
    #: partner of ``arena``. None = no height restriction, which is the
    #: pre-v5 behavior (the generator's crop box is the only vertical bound).
    z_band: tuple[float, float] | None = None
    _next_id: int = 1
    #: (path, mtime, size) of the file as this label set last read or wrote
    #: it, so :meth:`save` can tell when something else has written it since.
    _disk: tuple | None = field(default=None, repr=False, compare=False)
    #: Whether this label set has been saved at all since it was made/loaded.
    saved_here: bool = field(default=False, repr=False, compare=False)

    def set_arena(self, vertices) -> np.ndarray:
        """Replace the arena footprint. Only xy is used - the height slab is
        the separate ``z_band``, set from the labeler's z clip."""
        v = np.asarray(vertices, float).reshape(-1, 2)
        if len(v) < 3:
            raise ValueError(f"an arena polygon needs at least 3 vertices, got {len(v)}")
        self.arena = v
        return v

    def clear_arena(self) -> None:
        self.arena = None

    def set_z_band(self, z_min: float, z_max: float) -> tuple[float, float]:
        """Replace the eligible height slab. Ends are sorted, so a caller can
        hand over two slider values without caring which one is on top."""
        lo, hi = sorted((float(z_min), float(z_max)))
        self.z_band = (lo, hi)
        return self.z_band

    def clear_z_band(self) -> None:
        self.z_band = None

    def _append(self, rock: Rock) -> Rock:
        self._next_id += 1
        self.labels_of(rock.kind).append(rock)
        return rock

    def add(self, center, radius: float, kind: str = "rock") -> Rock:
        return self._append(Rock(self._next_id, np.asarray(center, float), float(radius),
                                 kind=_check_kind(kind)))

    def add_box(self, center, size, kind: str = "rock") -> Rock:
        rock = Rock(self._next_id, np.asarray(center, float), 0.0,
                    shape="box", size=np.asarray(size, float), kind=_check_kind(kind))
        sync_bounds(rock)
        return self._append(rock)

    def add_polygon(self, vertices, z_min: float, z_max: float,
                    kind: str = "rock") -> Rock:
        rock = Rock(self._next_id, np.zeros(3), 0.0, shape="polygon",
                    vertices=np.asarray(vertices, float).reshape(-1, 2),
                    z_range=(float(z_min), float(z_max)), kind=_check_kind(kind))
        sync_bounds(rock)
        return self._append(rock)

    def labels_of(self, kind: str) -> list[Rock]:
        """The list holding labels of ``kind`` (the live list, not a copy)."""
        return getattr(self, _LIST_OF[_check_kind(kind)])

    def all_labels(self) -> list[Rock]:
        """Every label of every kind, in id order (the order they were made)."""
        return sorted(self.rocks + self.craters + self.trenches, key=lambda r: r.id)

    def count(self, kind: str) -> int:
        return len(self.labels_of(kind))

    def remove(self, rock_id: int, kind: str | None = None) -> None:
        """Delete a label by id; ``kind=None`` looks in every list (ids are
        unique, so at most one label goes)."""
        for k in (KINDS if kind is None else (_check_kind(kind),)):
            setattr(self, _LIST_OF[k], [r for r in self.labels_of(k) if r.id != rock_id])

    def get(self, rock_id: int) -> Rock | None:
        """The label with this id, whichever kind it is."""
        for r in self.rocks + self.craters + self.trenches:
            if r.id == rock_id:
                return r
        return None

    def set_kind(self, rock_id: int, kind: str) -> Rock:
        """Move a label to the other list, keeping its id and shape - for a
        label drawn as the wrong kind, so it does not have to be redrawn."""
        kind = _check_kind(kind)
        rock = self.get(rock_id)
        if rock is None:
            raise KeyError(f"no label with id {rock_id}")
        if rock.kind != kind:
            # By id, not list.remove(): dataclass equality compares the numpy
            # fields and raises on them.
            self.remove(rock_id, rock.kind)
            rock.kind = kind
            self.labels_of(kind).append(rock)
            self.labels_of(kind).sort(key=lambda r: r.id)
        return rock

    def is_complete(self, kind: str) -> bool:
        key = _LIST_OF[_check_kind(kind)]
        return bool(self.complete.get(key, DEFAULT_COMPLETE[key]))

    def set_complete(self, kind: str, value: bool) -> None:
        self.complete[_LIST_OF[_check_kind(kind)]] = bool(value)

    def centers_radii(self) -> tuple[np.ndarray, np.ndarray]:
        """Bounding centers/radii for all rocks (exact for spheres). Rocks
        only: craters are never included."""
        if not self.rocks:
            return np.empty((0, 3)), np.empty(0)
        return (
            np.stack([r.center for r in self.rocks]).astype(float),
            np.array([r.radius for r in self.rocks], float),
        )

    def written_elsewhere(self, path: str) -> bool:
        """True when ``path`` holds something this label set neither read nor
        wrote - another labeling window saved it after this one opened."""
        return os.path.exists(path) and _disk_stamp(path) != self._disk

    def save(self, path: str) -> None:
        # Two windows on one recording each hold their own copy, and the last
        # one to save wins. Never let that silently destroy work: whatever is
        # on disk that this label set has not seen is kept beside the file
        # before it is replaced.
        if self.written_elsewhere(path):
            keep = f"{path}.bak-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            shutil.copy2(path, keep)
            print(f"WARNING: {path} was saved by another window after this one "
                  f"read it. That version is kept as {keep}")
        data = {
            "schema_version": SCHEMA_VERSION,
            "mcap_file": self.mcap_file,
            "run_id": self.run_id,
            "odom_frame": self.odom_frame,
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool_version": __version__,
            "intensity_available": self.intensity_available,
            "accumulator_voxel_m": self.accumulator_voxel_m,
            "rocks": [_rock_to_dict(r) for r in self.rocks],
            "craters": [_rock_to_dict(r) for r in self.craters],
            "trenches": [_rock_to_dict(r) for r in self.trenches],
            "complete": {key: self.is_complete(kind) for kind, key in _LIST_OF.items()},
        }
        if self.arena is not None:
            data["arena"] = {"vertices": [[_r4(x), _r4(y)]
                                          for x, y in np.asarray(self.arena, float)]}
        if self.level is not None:
            data["level"] = dict(self.level)
        if self.z_band is not None:
            data["z_band"] = [_r4(self.z_band[0]), _r4(self.z_band[1])]
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
        self._disk = _disk_stamp(path)
        self.saved_here = True


def _disk_stamp(path: str) -> tuple:
    st = os.stat(path)
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


def _r4(x) -> float:
    return round(float(x), 4)


def _rock_to_dict(r: Rock) -> dict:
    d = {"id": r.id, "kind": r.kind, "shape": r.shape,
         "center": [_r4(c) for c in r.center], "radius": _r4(r.radius)}
    if r.shape == "box":
        d["size"] = [_r4(s) for s in r.size]
    elif r.shape == "polygon":
        d["vertices"] = [[_r4(x), _r4(y)] for x, y in np.asarray(r.vertices, float)]
        d["z_range"] = [_r4(r.z_range[0]), _r4(r.z_range[1])]
    return d


def _rock_from_dict(d: dict, kind: str) -> Rock:
    # The list a label sits in decides its kind. A label whose own "kind"
    # disagrees is a damaged file, and guessing either way could put a crater
    # into the rock list, so refuse it instead.
    if d.get("kind", kind) != kind:
        raise ValueError(f"label #{d.get('id')} says kind {d.get('kind')!r} but is "
                         f"stored in the {_LIST_OF[kind]!r} list")
    shape = d.get("shape", "sphere")
    rock = Rock(int(d["id"]), np.asarray(d["center"], float),
                float(d.get("radius", 0.0)), shape=shape, kind=kind)
    if shape == "box":
        rock.size = np.asarray(d["size"], float)
    elif shape == "polygon":
        rock.vertices = np.asarray(d["vertices"], float).reshape(-1, 2)
        z0, z1 = d["z_range"]
        rock.z_range = (float(z0), float(z1))
    if shape != "sphere":
        sync_bounds(rock)
    return rock


def load_labels(path: str) -> LabelSet:
    with open(path, "r") as f:
        data = json.load(f)
    version = data.get("schema_version")
    if version not in _READABLE_VERSIONS:
        raise ValueError(f"{path}: unsupported label schema_version {version} "
                         f"(expected one of {_READABLE_VERSIONS})")
    ls = LabelSet(
        mcap_file=data.get("mcap_file", ""),
        run_id=data.get("run_id", ""),
        odom_frame=data.get("odom_frame", "odom"),
        intensity_available=data.get("intensity_available", True),
        accumulator_voxel_m=data.get("accumulator_voxel_m", 0.03),
        level=data.get("level"),
    )
    ls._disk = _disk_stamp(path)
    ls.rocks = [_rock_from_dict(r, "rock") for r in data.get("rocks") or []]
    ls.craters = [_rock_from_dict(r, "crater") for r in data.get("craters") or []]
    ls.trenches = [_rock_from_dict(r, "trench") for r in data.get("trenches") or []]
    ids = [r.id for r in ls.all_labels()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: label ids are not unique across rocks, craters "
                         "and trenches")
    complete = data.get("complete") or {}
    ls.complete = {key: bool(complete.get(key, default))
                   for key, default in DEFAULT_COMPLETE.items()}
    arena = data.get("arena")
    if arena:
        ls.arena = np.asarray(arena["vertices"], float).reshape(-1, 2)
    band = data.get("z_band")
    if band:
        ls.z_band = (float(band[0]), float(band[1]))
    ls._next_id = max(ids, default=0) + 1
    return ls
