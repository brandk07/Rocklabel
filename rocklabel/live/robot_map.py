"""The robot's own map as the live accumulated cloud.

The live view used to keep a window of recent scans (or, opt-in, the
conservative carving map in rocklabel/live/carving.py). This keeps instead the
map cardinal-perception builds on the robot - the KFC map as ported in
:class:`rocklabel.geometry.traversability.RobotMap`, with the settings the
robot ran at KSC 2026: one point per 2 cm voxel, returns added only within
2.5 m of the sensor, and a map point deleted the first time a beam passes
near it. Dust, phantom returns off the shallow beam rings and anything that
moved are carved away as the sensor looks through them, so the cloud is the
smooth surface the robot itself plans on.

Models read it too: :meth:`RobotMapAccum.map_snapshot` is what a scorer gets
when it scores from the map (see ``ScoreSettings.input``), and the geometric
model reads its chunks from it instead of keeping a second copy.

One worker thread owns the map; ingest only queues scans and the viewer only
reads the latest published copy, so neither waits for the map.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from ..geometry.traversability import GeometricSettings, RobotMap


class RobotMapAccum:
    """Drop-in for the engine's accumulated cloud, holding the robot's map."""

    #: Scans arriving faster than this are pooled into one map update. The
    #: robot updates once per assembled scan (~20 a second); a live multiScan
    #: sends ~225 telegrams a second, each a slice of one.
    MIN_UPDATE_S = 0.05
    #: How often the viewer's copy is refreshed.
    PUBLISH_S = 0.1

    def __init__(self, max_points: int, settings: GeometricSettings | None = None,
                 queue_limit: int = 256) -> None:
        self.settings = settings or GeometricSettings()
        self._map = RobotMap(self.settings)
        self._max_points = max(1, int(max_points))
        self._lock = threading.Lock()            # guards the published copy
        self._cond = threading.Condition()       # guards the queue
        self._queue: deque = deque()
        self._queue_limit = max(1, int(queue_limit))
        self._max_queued = 0
        self._waits = 0
        self._pending: list[tuple[np.ndarray, np.ndarray, float, np.ndarray]] = []
        self._first_stamp: float | None = None
        self._last_stamp = 0.0
        self._updates = 0
        self._deleted_total = 0
        self._last_work_ms = 0.0
        self._last_publish = 0.0
        empty = np.empty((0, 3), np.float32)
        self._published = (empty, np.empty(0, np.float32))
        self._version = 0
        self._error: BaseException | None = None
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="robot-map", daemon=True)
        self._worker.start()

    # -- the accumulator interface the engine and viewer use ------------------ #
    @property
    def max_frames(self) -> int:
        return 0

    def set_max_frames(self, value: int) -> None:
        """No-op: the map keeps what the beams have not carved away."""

    @property
    def max_points(self) -> int:
        return self._max_points

    def set_max_points(self, value: int) -> None:
        self._max_points = max(1, int(value))

    @property
    def deleted(self) -> int:
        return self._deleted_total

    def add(self, points: np.ndarray, intensity: np.ndarray | None = None,
            timestamp: float = 0.0, origin: np.ndarray | None = None,
            pose_uncertainty_m: float | None = None) -> None:
        if points.size == 0:
            return
        pts = np.array(points[:, :3], dtype=np.float64)
        inten = (np.array(intensity, dtype=np.float64)
                 if intensity is not None and np.shape(intensity) == (len(pts),)
                 else np.full(len(pts), np.nan))
        view = (np.zeros(3) if origin is None
                else np.asarray(origin, np.float64).reshape(-1)[:3].copy())
        self._enqueue(("add", (pts, inten, float(timestamp), view)))

    def flush(self) -> None:
        self._enqueue(("flush", None), wait=True)

    def sync(self) -> None:
        self._enqueue(("flush", None), wait=True)

    def clear(self) -> None:
        if self._closed:
            # Stopped engines still get reset; with no worker left, nothing
            # else can be touching the map.
            self._pending.clear()
            self._map.clear()
            self._first_stamp, self._updates = None, 0
            self._publish()
            return
        self._enqueue(("clear", None), wait=True)

    def close(self) -> None:
        if not self._closed:
            self._enqueue(("close", None), wait=True)
            self._worker.join()

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self._published

    def map_snapshot(self) -> tuple[np.ndarray, np.ndarray, int]:
        """``(points, reflectivity, version)`` of the latest published map."""
        with self._lock:
            return self._published[0], self._published[1], self._version

    def stats(self) -> tuple[int, int, float]:
        """``(map updates, points, source span seconds)``."""
        with self._lock:
            n = len(self._published[0])
        span = 0.0 if self._first_stamp is None else max(
            0.0, self._last_stamp - self._first_stamp)
        return self._updates, n, span

    def backlog_stats(self) -> tuple[int, int, int, float]:
        """``(queued, high-water, producer waits, last update ms)``."""
        with self._cond:
            return len(self._queue), self._max_queued, self._waits, self._last_work_ms

    # -- worker ---------------------------------------------------------------- #
    def _enqueue(self, item, wait: bool = False) -> None:
        done = threading.Event() if wait else None
        with self._cond:
            if self._error is not None:
                raise RuntimeError("robot map worker failed") from self._error
            if self._closed:
                if item[0] == "close":
                    return
                raise RuntimeError("robot map is closed")
            while len(self._queue) >= self._queue_limit:
                # Back-pressure: a replay slows down rather than the map
                # silently skipping scans.
                self._waits += 1
                self._cond.wait(timeout=0.1)
            self._queue.append((item, done))
            self._max_queued = max(self._max_queued, len(self._queue))
            self._cond.notify()
        if done is not None:
            done.wait()
            if self._error is not None:
                raise RuntimeError("robot map worker failed") from self._error

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                (kind, payload), done = self._queue.popleft()
                self._cond.notify_all()
            try:
                if kind == "add":
                    self._pending.append(payload)
                    stamp = payload[2]
                    if self._first_stamp is None:
                        self._first_stamp = stamp
                    if stamp - self._pending[0][2] >= self.MIN_UPDATE_S or not self._queue:
                        self._fold()
                elif kind == "flush":
                    self._fold(publish=True)
                elif kind == "clear":
                    self._pending.clear()
                    self._map.clear()
                    self._first_stamp, self._updates = None, 0
                    self._publish()
                elif kind == "close":
                    self._fold(publish=True)
                    with self._cond:
                        self._closed = True
                    if done is not None:
                        done.set()
                    return
            except BaseException as exc:          # surfaced on the next call
                with self._cond:
                    self._error = exc
                    self._closed = True
                    while self._queue:
                        _item, ev = self._queue.popleft()
                        if ev is not None:
                            ev.set()
                if done is not None:
                    done.set()
                return
            if done is not None:
                done.set()

    def _fold(self, publish: bool = False) -> None:
        """One map update from the pooled scans, from the newest viewpoint."""
        if self._pending:
            t0 = time.perf_counter()
            pending, self._pending = self._pending, []
            pts = np.concatenate([p[0] for p in pending])
            inten = np.concatenate([p[1] for p in pending])
            origin = pending[-1][3]
            self._last_stamp = pending[-1][2]
            self._map.add(pts, origin, intensity=inten)
            self._map.evict_farthest(self._max_points, origin)
            self._updates += 1
            self._deleted_total += self._map.deleted
            self._last_work_ms = (time.perf_counter() - t0) * 1e3
        now = time.perf_counter()
        if publish or now - self._last_publish >= self.PUBLISH_S:
            self._publish()

    def _publish(self) -> None:
        self._last_publish = time.perf_counter()
        pts = self._map.pts.astype(np.float32)
        inten = self._map.inten.astype(np.float32)
        pts.setflags(write=False)
        inten.setflags(write=False)
        with self._lock:
            self._published = (pts, inten)
            self._version += 1
