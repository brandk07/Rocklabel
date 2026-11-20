"""Write a geometric traversability model file that every picker can offer.

The file is ``<root>/geometric/<name>/best.pt``: the settings of the robot's
height test plus the memory on top (rocklabel/geometry/traversability.py),
saved like a checkpoint. Nothing is trained, so writing one takes no time; it
exists so the live comparison and map evaluation can be pointed at "the
geometry" exactly as they are pointed at a network.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

from ..geometry.traversability import SOURCES, GeometricSettings, model_name, save_model
from .ablate import DEFAULT_ROOT as EXPERIMENTS_ROOT

DEFAULTS = GeometricSettings()

#: flag -> settings field. One table, so the parser and the file cannot drift.
FLAGS = {
    "memory_half_life": "memory_half_life_s",
    "prior_clear_looks": "prior_clear_looks",
    "threshold": "threshold",
    "min_rise": "min_grad_diff_m",
    "search_radius": "grad_search_radius_m",
    "min_cell_points": "min_cell_points",
    "chunk_range": "chunk_range_m",
    "map_range": "map_range_m",
    "map_voxel": "map_voxel_m",
    "source": "source",
}


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--name", required=True,
                    help="folder name under <root>/geometric/, e.g. robot-memory")
    ap.add_argument("--root", default=EXPERIMENTS_ROOT,
                    help=f"experiments folder (default: {EXPERIMENTS_ROOT})")
    ap.add_argument("--source", choices=SOURCES, default=DEFAULTS.source,
                    help="'computed' runs the ported height test on the replayed "
                         "scans; 'recorded' plays back what the robot itself "
                         "published while the recording was made (needs the "
                         "robot's full bag beside the recording). "
                         f"(default: {DEFAULTS.source})")
    ap.add_argument("--memory-half-life", type=float, default=DEFAULTS.memory_half_life_s,
                    metavar="S",
                    help="seconds for a look to count half as much; 0 = no memory, "
                         f"the robot as it runs today (default: {DEFAULTS.memory_half_life_s:g})")
    ap.add_argument("--prior-clear-looks", type=float, default=DEFAULTS.prior_clear_looks,
                    metavar="N",
                    help="imaginary clear looks each cell starts with "
                         f"(default: {DEFAULTS.prior_clear_looks:g})")
    ap.add_argument("--threshold", type=float, default=DEFAULTS.threshold,
                    help="output that makes an obstacle; above 0.85 only the "
                         "robot's own obstacles pass, lower also takes the buffer "
                         f"round them (default: {DEFAULTS.threshold:g})")
    ap.add_argument("--min-rise", type=float, default=DEFAULTS.min_grad_diff_m, metavar="M",
                    help="height rise that makes an obstacle "
                         f"(default: {DEFAULTS.min_grad_diff_m:g}, the robot's)")
    ap.add_argument("--search-radius", type=float, default=DEFAULTS.grad_search_radius_m,
                    metavar="M",
                    help="distance the rise is measured over "
                         f"(default: {DEFAULTS.grad_search_radius_m:g}, the robot's)")
    ap.add_argument("--min-cell-points", type=int, default=DEFAULTS.min_cell_points,
                    help="map points a 10 cm cell needs to count as seen "
                         f"(default: {DEFAULTS.min_cell_points})")
    ap.add_argument("--chunk-range", type=float, default=DEFAULTS.chunk_range_m, metavar="M",
                    help="half-width of the square each update covers "
                         f"(default: {DEFAULTS.chunk_range_m:g}, as at KSC 2026)")
    ap.add_argument("--map-range", type=float, default=DEFAULTS.map_range_m, metavar="M",
                    help="returns further than this from the sensor are not added "
                         "to the map, and beams carve only out to it "
                         f"(default: {DEFAULTS.map_range_m:g}, the robot's at KSC 2026)")
    ap.add_argument("--map-voxel", type=float, default=DEFAULTS.map_voxel_m, metavar="M",
                    help="the map holds one point per voxel of this size "
                         f"(default: {DEFAULTS.map_voxel_m:g}, the robot's map)")


def run(args: argparse.Namespace) -> int:
    values = {field: getattr(args, flag) for flag, field in FLAGS.items()}
    s = GeometricSettings(**values)
    if s.memory_half_life_s < 0 or not 0.0 <= s.threshold <= 1.0:
        raise SystemExit("--memory-half-life must be >= 0 and --threshold in 0..1")
    if s.map_voxel_m <= 0 or s.map_range_m <= 0:
        raise SystemExit("--map-voxel and --map-range must be positive")
    out = os.path.join(args.root, "geometric", args.name)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "best.pt")
    existed = os.path.exists(path)
    save_model(path, s)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({"model": model_name(s), "settings": asdict(s)}, f, indent=1)
    memory = (f"memory half-life {s.memory_half_life_s:g} s" if s.has_memory
              else "no memory (the robot as it runs today)")
    if s.source == "recorded":
        memory += ", playing back the robot's own recorded output"
    print(f"{'replaced' if existed else 'wrote'} {path}: {model_name(s)}, {memory}, "
          f"threshold {s.threshold:g}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_arguments(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
