"""The geometric traversability model as a live scorer.

A drop-in for :class:`~rocklabel.live.scoring.LiveScorer`: same settings
object, same threshold slider, same ``probs_for`` / ``detections`` the viewer
draws from. So a geometric model file can sit in either window of a live
comparison (rocklabel/live/compare.py) with a network in the other, both
reading the same replayed scans.

What it outputs per 10 cm ground cell is not a network's confidence but the
robot's own traversability weight squeezed into 0..1 - drivable 0-0.5, the
buffer round an obstacle 0.5-0.85, obstacle 1 - averaged over recent looks
when the model has memory (see :mod:`rocklabel.geometry.traversability`).

A "recorded" model computes nothing: it plays back what the robot itself
published on its traversability topic while the recording was made, kept in
step with the replay, through the same memory.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np

from ..geometry.traversability import (GeometricModel, RecordedModel, RecordedOutput,
                                       RobotMap, find_recorded_bag, load_checkpoint_dict,
                                       model_name, settings_from_checkpoint)
from .scoring import _MATCH_VOXELS, LiveScorer, ScoreSettings, _Result


class _EngineMap:
    """The engine's robot map, read in place of the model's own copy.

    When the live view's cloud already is the robot's map, building a second
    one from the same scans would cost a whole core for nothing; the model
    reads its chunks from the published copy instead. Clearing it is the
    engine's business (it clears on a seek back)."""

    def __init__(self, engine) -> None:
        self._engine = engine

    def _points(self) -> np.ndarray:
        got = self._engine.map_snapshot()
        return np.zeros((0, 3)) if got is None else np.asarray(got[0], np.float64)

    def __len__(self) -> int:
        return len(self._points())

    def add(self, points, origin, base=None, intensity=None) -> None:
        """The engine feeds its map itself."""

    def clear(self) -> None:
        """The engine clears its own map."""

    def chunk(self, base: np.ndarray, range_m: float, vertical_m: float) -> np.ndarray:
        p = self._points()
        keep = ((np.abs(p[:, 0] - base[0]) <= range_m) & (np.abs(p[:, 1] - base[1]) <= range_m)
                & (np.abs(p[:, 2] - base[2]) <= vertical_m))
        return p[keep]


class GeometricScorer(LiveScorer):
    """Runs a geometric model file against the live/replayed scans."""

    #: How far back each pass looks for scans it has not mapped yet; the
    #: engine's own buffer is five seconds.
    RECENT_S = 5.0

    def __init__(self, checkpoint: str, engine, device: str | None = None,
                 settings: ScoreSettings | None = None, batch: int = 512,
                 ck: dict | None = None) -> None:
        # Deliberately not LiveScorer.__init__: there are no weights to load
        # and no torch model to build. Everything the base class's viewer-facing
        # methods read is set here instead.
        ck = ck if ck is not None else load_checkpoint_dict(checkpoint)
        self.geo = settings_from_checkpoint(ck)
        self._engine = engine
        self.settings = settings or ScoreSettings()
        if self.settings.window_sec is None:
            self.settings.window_sec = 0.0
        self._gcfg = dict(ck["generator"])
        # The checkpoint crop box the base class's crop_mask applies: the
        # robot's chunk. Only the "in region" count uses it - the map takes
        # whole scans, as the robot's does, and crops by range itself.
        r, v = self.geo.chunk_range_m, self.geo.chunk_vertical_m
        self._gcfg.update(crop_forward_m=r, crop_backward_m=r, crop_left_m=r,
                          crop_right_m=r, crop_up_m=v, crop_down_m=v)
        self.threshold = float(ck.get("threshold", self.geo.threshold))
        self.tuned_threshold = self.threshold
        self.checkpoint = str(checkpoint)
        self.frame_window_s = 0.0
        self.model_name = model_name(self.geo)
        self.task = "geometric"
        self.floor_band = None
        self.frame_band = None
        self.floor_warning = None
        self.height_warning = None

        #: Built on the first pass for a "recorded" model, which needs the
        #: replayed recording's path to find the robot's bag.
        self._model = GeometricModel(self.geo) if self.geo.source != "recorded" else None
        #: Whether the model reads the engine's robot map (see _EngineMap)
        #: rather than mapping the scans itself.
        self._shares_map = False
        #: Newest batch stamp already folded into the map. Consecutive snapshot
        #: windows overlap, so without it every scan would be added several
        #: times.
        self._last_stamp = -np.inf

        self._clear_requested = False
        self._lock = threading.Lock()
        self._result: _Result | None = None
        self.version = 0
        self._last_ms = 0.0
        self._last_pass_centers = 0
        self._last_in_region = 0
        self._last_centers_capped = False
        self._last_miss = None
        self._last_thin = None
        self._last_error = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def clear_map(self) -> None:
        """'Clear predictions': forget the memory, keep the robot's map."""
        self._clear_requested = True
        with self._lock:
            self._result = None
            self.version += 1

    def _ingest(self, base: np.ndarray) -> float | None:
        """Fold scans that arrived since the last pass into the robot's map.

        Returns the newest stamp, or None when nothing has arrived yet.
        """
        # Everything the engine still holds (about five seconds): a map pass
        # can take longer than the scoring interval, and a window sized to the
        # interval silently dropped every scan that arrived meanwhile. Only a
        # scorer more than five seconds behind loses scans.
        pts, _, origins, stamps = self._engine.recent_snapshot(
            self.RECENT_S, with_origins=True, with_stamps=True)
        if not len(pts):
            return None
        newest = float(stamps.max())
        if newest < self._last_stamp - 1.0:
            # A seek backwards. The map and memory hold the future of the run;
            # carrying them over would stack two moments on each other. (A
            # jump ahead cannot be told from a scorer that fell behind, and
            # leaving the map is what the robot would do after a blind spell.)
            self._model.clear()
            self._last_stamp = -np.inf
        fresh = stamps > self._last_stamp
        if fresh.any():
            self._last_in_region = int((fresh & self.crop_mask(pts, base)).sum())
            if self.geo.source != "recorded" and not self._shares_map:
                # One map update per scan batch, from where it was measured,
                # as the robot's map takes them.
                for t in np.unique(stamps[fresh]):
                    one = stamps == t
                    self._model.add(pts[one], origins[one][0])
            self._last_stamp = float(stamps.max())
        return float(stamps.max())

    def _score_once(self) -> None:
        t0 = time.perf_counter()
        if self._model is None:
            self._model = self._recorded_model()
        if self.geo.source != "recorded":
            share = (self.settings.input == "map"
                     and getattr(self._engine, "map_snapshot", lambda: None)() is not None)
            if share != self._shares_map:
                self._shares_map = share
                self._model.map = _EngineMap(self._engine) if share else RobotMap(self.geo)
                self._last_stamp = -np.inf
        if self._clear_requested:
            self._clear_requested = False
            self._model.memory.clear()
        base = np.asarray(self._engine.current_pose()[0], np.float64)
        now = self._ingest(base)
        if now is None:
            return
        rows, _ = self._model.score(base, now)
        stats = self._model.last
        recorded = self.geo.source == "recorded"
        if recorded and not len(self._model.memory):
            return                      # the robot has not published yet
        if not recorded and stats.map_points == 0:
            z_lo, z_hi = self.region_band(base)
            self._last_miss = (float(base[2]), float(base[2]), z_lo, z_hi)
            return
        self._last_miss = None
        mem = self._model.memory
        if self.settings.persist:
            centers, probs = mem.positions(), mem.probabilities()
        else:
            centers, probs = mem.positions(rows), mem.probabilities(rows)
        result = _Result(np.array(centers, np.float64), probs.astype(np.float32),
                         max(_MATCH_VOXELS * self.geo.cell_m, 0.15))
        with self._lock:
            self._result = result
            self._last_ms = (time.perf_counter() - t0) * 1000.0
            self._last_pass_centers = stats.cells
            self.version += 1

    def _recorded_model(self) -> RecordedModel:
        """The robot's own output for the recording being replayed.

        Raises (which the panel shows as the scorer failing, with this message)
        when the replay is not of a recording whose robot bag is on disk.
        """
        source = getattr(self._engine, "source", None)
        path = getattr(source, "path", None)
        if not path:
            raise RuntimeError("the robot's recorded output needs a replayed "
                               "recording (--play), not a live sensor")
        bag = find_recorded_bag(str(path), self.geo.recorded_topic)
        if bag is None:
            raise RuntimeError(
                f"no {self.geo.recorded_topic} for {os.path.basename(str(path))}: "
                "the robot did not record it, or its full bag is not beside "
                "this recording")
        leveler = getattr(self._engine, "leveler", None)
        rot = (np.asarray(leveler.rotation) if leveler is not None
               and getattr(leveler, "active", False) else np.eye(3))
        print(f"[rocklabel] robot's recorded traversability from {bag}", flush=True)
        return RecordedModel(self.geo, RecordedOutput(bag, self.geo.recorded_topic, rot))

    def status_dict(self) -> dict:
        out = super().status_dict()
        if self._model is None:
            return out
        st = self._model.last
        out["geometric"] = {"map_points": st.map_points, "cells": st.cells,
                            "obstacles": st.obstacles, "filled": st.filled,
                            "memory_half_life_s": self.geo.memory_half_life_s,
                            "test_ms": st.ms}
        return out


def build_scorer(checkpoint: str, engine, device: str | None = None,
                 settings: ScoreSettings | None = None):
    """The right scorer for a checkpoint file: a network or a geometric model."""
    from ..geometry.traversability import is_geometric

    try:
        ck = load_checkpoint_dict(checkpoint)
    except Exception:
        ck = None          # let LiveScorer raise its usual, specific error
    if is_geometric(ck):
        return GeometricScorer(checkpoint, engine, device=device,
                               settings=settings, ck=ck)
    return LiveScorer(checkpoint, engine, device=device, settings=settings)
