"""Live PointNet inference on the streaming LiDAR data.

**What gets scored — and why it is NOT the accumulated map.** The training
datasets are generated per *scan*: with ``frame_window_s: 0`` each sample
cloud is one raw sensor batch (~20 ms, a few thousand points), and the
model's ``true_counts`` input encodes that density. Feeding the fused
accumulated map (tens of overlapping scans, 10-50x denser, thickened by SLAM
drift) pushes every sample far out of the training distribution — live
predictions started fine and then decayed as the map filled in. So each pass
scores :meth:`IngestEngine.recent_snapshot`: the freshest scan (or a short
window of them), full resolution, exactly the distribution the checkpoint
was trained on. Quality no longer depends on how long the app has been
running.

**Region.** Before sampling, the scan is restricted to a z band + horizontal
radius around the current sensor pose (GUI-tunable; walls/ceiling never
reach the model), intersected with the checkpoint's own crop box, and two
hard caps (``max_cloud_points``, ``max_centers``) bound memory/latency.

**Persistence.** A single scan only covers the stripe the sensor is
currently sweeping, so scored centers are merged into a rolling prediction
map keyed by the candidate voxel grid (latest probability wins). The viewer
colors points from this map — coverage builds up as you sweep the room, and
re-visiting an area refreshes its predictions. Toggle/clear it from the GUI.

Torch is imported lazily so running without ``--model`` never requires the
training extra.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from . import clusters
from .evidence import EvidenceMap, EvidenceSettings

#: Points farther than this many candidate-voxel edges from every scored
#: center get no prediction (the viewer dims them instead of coloring).
_MATCH_VOXELS = 3.0

#: How far outside its trained floor band a recording may sit before the panel
#: says so. 0.2 m was measured survivable and 0.3 m was measured fatal, so the
#: warning fires in the gap rather than after the model has already gone quiet.
_FLOOR_SLACK_M = 0.2

#: Same idea for how tall a frame the z band lets through. Measured on the
#: competition bag, the deployment segmenter still detects at 0.10 m of extra
#: structure over its trained band and is down an order of magnitude by 0.25 m,
#: so the warning fires in between rather than once it has already gone quiet.
_FRAME_SPAN_SLACK_M = 0.1


@dataclass
class ScoreSettings:
    """Live-tunable scoring parameters (read fresh by every pass).

    ``z_min``/``z_max`` are relative to the sensor height (like the CLI crop
    flags: sensor 1 m above the floor -> floor band is roughly -1.5..-0.5), or
    to the levelled floor plane when ``floor_relative`` is set — which is the
    robust choice, since it does not silently break when the sensor is
    remounted at a different height.
    ``range_max`` is horizontal distance from the sensor; 0 disables it.
    """

    enabled: bool = True
    #: What each pass scores. "map": the robot's map the viewer shows (when
    #: the accumulated cloud is the robot's map; otherwise the scans), so
    #: carved-away phantom returns never reach the model. "scans": the
    #: freshest raw scans, the distribution the networks were trained on.
    input: str = "map"
    interval_sec: float = 0.5
    #: Seconds of recent scans scored per pass. 0 = the single latest batch,
    #: which matches how the training data was generated (frame_window_s: 0).
    #: None = resolve from the checkpoint's own frame_window_s on load.
    window_sec: float | None = None
    z_min: float = -3.0
    z_max: float = 1.0
    #: Anchor the z band to the measured floor plane instead of the sensor.
    floor_relative: bool = False
    range_max: float = 8.0
    #: Merge passes into a persistent per-voxel prediction map (latest prob
    #: wins) instead of showing only the current scan's stripe.
    persist: bool = True
    #: Retract remembered detections the beams have since gone through. Off by
    #: default, and never touches the current pass: it only removes entries
    #: from the persistent map, and only where a later beam crossed the spot
    #: and came back from beyond it. Measured on the competition recording it
    #: is safe but small - at the default separation it clears a few percent of
    #: the wrongly-claimed ground, never the weakest rock, and at most a few
    #: percent of one rock's cells - because most of that recording's false
    #: detections sit ON the ground rather than above it.
    #: See :mod:`rocklabel.live.evidence` and
    #: training/reports/map-evidence/summary.md.
    clear_looked_through: bool = False
    #: How far above the fitted local ground a detection must stand before
    #: clearing will consider it at all. The rocks measured here are
    #: 0.10-0.15 m tall, so this is what stands between the cleanup and
    #: deleting their tops.
    clear_separation_m: float = EvidenceSettings.min_separation_m
    #: Windows of "a beam went through here and came back from further away"
    #: needed to retract, counted from no evidence either way.
    clear_free_windows: float = EvidenceSettings.free_windows
    #: Cloud points fed to sampling per pass (random subsample above this).
    max_cloud_points: int = 60_000
    #: Candidate centers scored per pass (random subsample above this).
    max_centers: int = 5_000
    #: Rock outlines. Display only: these group detections the model already
    #: produced into objects (see :mod:`rocklabel.live.clusters`) and never
    #: change what is fed to the model, so moving them costs no scoring pass.
    #: ``legacy`` restores the old single-link + convex-hull path and ignores
    #: the robust-only density, object-prior, and contour settings.
    cluster_grouping: str = clusters.DEFAULT_GROUPING
    cluster_link_m: float = clusters.DEFAULT_LINK_M
    cluster_core_points: int = clusters.DEFAULT_CORE_POINTS
    cluster_min_points: int = clusters.DEFAULT_MIN_POINTS
    cluster_max_diameter_m: float = clusters.DEFAULT_MAX_DIAMETER_M
    cluster_max_height_m: float = clusters.DEFAULT_MAX_HEIGHT_M
    cluster_min_mean_prob: float = clusters.DEFAULT_MIN_MEAN_PROB
    cluster_contour_m: float = clusters.DEFAULT_CONTOUR_M
    #: Extra polygon padding.  Zero keeps the automatic half-voxel padding.
    cluster_padding_m: float = 0.0


class _Result:
    """One immutable scored-center set (swapped atomically under the lock)."""

    def __init__(self, centers: np.ndarray, probs: np.ndarray, match_radius: float) -> None:
        from scipy.spatial import cKDTree

        self.centers = centers
        self.probs = probs
        self.tree = cKDTree(centers) if len(centers) else None
        self.match_radius = match_radius


class LiveScorer:
    """Scores fresh scans with a trained checkpoint and keeps a prediction map.

    Call :meth:`start` after the engine started, :meth:`stop` on shutdown.
    """

    #: Class-level so a scorer built without ``__init__`` (the viewer tests do
    #: exactly this to skip loading torch) still answers ``status_dict``.
    floor_band: tuple[float, float] | None = None
    floor_warning: str | None = None
    frame_band: tuple[float, float] | None = None
    height_warning: str | None = None
    _last_thin: tuple[int, int] | None = None
    _cleared = 0
    _history_policy = None
    _last_history: dict | None = None

    def __init__(
        self,
        checkpoint: str,
        engine,
        device: str | None = None,
        settings: ScoreSettings | None = None,
        batch: int = 512,
    ) -> None:
        import torch  # lazy: only --model runs need the training extra

        from rocklabel.train.models import build_model_from_config, model_task

        self._torch = torch
        self._engine = engine
        self.settings = settings or ScoreSettings()
        self._batch = int(batch)

        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self._tcfg = ck["config"]
        self._gcfg = ck["generator"]
        self.threshold = float(ck.get("threshold", 0.5))
        #: The checkpoint's own tuned threshold, kept separately because
        #: ``threshold`` is a live knob — and when two models are being compared
        #: they share one slider, so the value each was tuned to is the only
        #: record of what its author intended.
        self.tuned_threshold = self.threshold
        #: (low, high) of where the floor sat relative to the sensor in the
        #: frames this checkpoint was trained on.  This is only a serving
        #: warning for legacy base-relative segmenters.  A floor-referenced
        #: model subtracts the observed floor before inference, so a uniform
        #: mounting-height change cancels and must not trigger the warning.
        self.floor_band = ck.get("floor_band")
        #: Set on each pass when the measured floor is outside that band.
        self.floor_warning: str | None = None
        #: (low, high) metres of vertical structure the frames this checkpoint
        #: trained on held. Segmenters only: a classifier is handed one 0.5 m
        #: ball at a time and never sees a whole slab.
        self.frame_band = ck.get("frame_band")
        #: Set on each pass when the z band lets in a much taller frame.
        self.height_warning: str | None = None
        #: Where this model came from, for the panel and for the comparison's
        #: "am I already running this one" check.
        self.checkpoint = str(checkpoint)
        #: Scan window the model was TRAINED with. Two checkpoints that
        #: disagree about this are not directly comparable on one setting, so
        #: the comparison says so rather than quietly feeding one the wrong
        #: density.
        self.frame_window_s = float(self._gcfg.get("frame_window_s") or 0.0)
        self.model_name = self._tcfg["model"]
        #: "classify" scores one 0.5 m ball at a time; "segment" labels every
        #: point of a whole frame in one pass. The two need different input
        #: tensors and return different shapes, so the scoring pass branches on
        #: this rather than assuming the classifier.
        self.task = model_task(self.model_name)
        if self.settings.window_sec is None:
            self.settings.window_sec = float(self._gcfg.get("frame_window_s") or 0.0)
        self._device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._model = build_model_from_config(self._tcfg)
        self._model.load_state_dict(ck["model"])
        self._model.eval().to(self._device)

        self._rng = np.random.default_rng(int(self._gcfg["seed"]))
        #: Version-2 passes draw candidates, point samples and the history cap
        #: from three separate streams, as dataset generation does. Sharing one
        #: let a policy that samples more points (a wider ball, more history)
        #: shift which candidates the *next* capped pass picked, so two
        #: policies watching the same scene were not offered the same balls.
        seed = int(self._gcfg["seed"])
        self._candidate_rng = np.random.default_rng([seed, 0])
        self._sample_rng = np.random.default_rng([seed, 1])
        self._cap_rng = np.random.default_rng([seed, 2])
        self._inten_scale: float | None = None

        #: Version-2 classifiers are fed from assembled sweeps and their own
        #: history/radius contract (rocklabel/dataset/history.py), never from
        #: the raw scoring window: a history model scored on one sweep is
        #: being measured on inputs it never trained on.
        from rocklabel.dataset.history import HistoryPolicy, is_legacy
        self._history_policy = None
        if self.task == "classify" and not is_legacy(self._gcfg):
            self._history_policy = HistoryPolicy.from_generator(self._gcfg)
            configure = getattr(engine, "configure_sweep_history", None)
            if callable(configure):
                configure(self.frame_window_s, self._history_policy.retention_s)
        #: Last pass's history instrumentation, for the panel and for tests:
        #: slots filled, their ages, support before/after the cloud cap, and
        #: candidates that had too few neighbours to score.
        self._last_history: dict | None = None

        #: Geometric free-space evidence beside the prediction map, rebuilt
        #: whenever the settings that define it change (they are live knobs and
        #: half-accumulated evidence under two different rules means nothing).
        self._evidence: EvidenceMap | None = None
        self._evidence_key: tuple | None = None

        #: Persistent prediction map: voxel key -> (center xyz, prob).
        #: Touched ONLY on the scorer thread; the GUI requests a clear via
        #: the flag so no lock is needed around the (possibly large) merge.
        self._map: dict[tuple[int, int, int], tuple[np.ndarray, float]] = {}
        self._clear_requested = False
        #: How many remembered detections the free-space layer has retracted.
        self._cleared = 0

        self._lock = threading.Lock()
        self._result: _Result | None = None
        self.version = 0  # bumps on every finished pass (viewer cache key)
        self._last_ms = 0.0
        self._last_pass_centers = 0
        self._last_in_region = 0
        self._last_centers_capped = False
        #: ``(scan_z_lo, scan_z_hi, band_lo, band_hi)`` of the last pass that
        #: found nothing in the region, else None.
        self._last_miss: tuple[float, float, float, float] | None = None
        #: ``(points_in_region, minimum_needed)`` of the last pass a segmenter
        #: refused for being too sparse, else None. Without this the panel goes
        #: on showing the previous pass's numbers as though nothing happened.
        self._last_thin: tuple[int, int] | None = None
        #: Last exception from the scoring thread. Printing it to the terminal
        #: was not enough: a scorer that raises every pass looks exactly like
        #: one that is still warming up, and the panel said "warming up…"
        #: forever with the reason only in a log nobody was watching.
        self._last_error: str | None = None

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------- #
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="live-scorer", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def clear_map(self) -> None:
        """Drop every remembered prediction (GUI 'Clear predictions')."""
        self._clear_requested = True
        with self._lock:
            self._result = None
            self.version += 1

    # -- scoring loop ------------------------------------------------------- #
    def _probe_intensity_scale(self, inten: np.ndarray) -> float:
        """Bring live intensity into [0, 1] — the range the model trained on.

        Same ladder as both offline stream classes, from one shared function:
        training and serving disagreeing about this would be invisible in every
        metric and fatal in the field.
        """
        from rocklabel.recording.mcap_io import intensity_scale_for_peak

        finite = inten[np.isfinite(inten)]
        return intensity_scale_for_peak(float(finite.max()) if finite.size else 0.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            if self.settings.enabled:
                try:
                    self._score_once()
                except Exception as e:  # never kill the app from the scorer
                    with self._lock:
                        self._last_error = f"{type(e).__name__}: {e}"
                    print(f"[rocklabel] live scorer error: {e}", flush=True)
                else:
                    with self._lock:
                        self._last_error = None
            elapsed = time.perf_counter() - t0
            self._stop.wait(max(0.05, float(self.settings.interval_sec) - elapsed))

    def region_band(self, base: np.ndarray) -> tuple[float, float]:
        """Absolute z band of the scoring region for the current pose."""
        s = self.settings
        anchor = base[2]
        if s.floor_relative:
            floor = getattr(self._engine, "floor_z", lambda: None)()
            if floor is not None:
                anchor = floor
        return anchor + s.z_min, anchor + s.z_max

    def crop_mask(self, pts: np.ndarray, base: np.ndarray) -> np.ndarray:
        """The user region (z band + horizontal radius) ∩ the checkpoint box."""
        s, g = self.settings, self._gcfg
        z_lo, z_hi = self.region_band(base)
        keep = (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
        if s.range_max > 0.0:
            dx = pts[:, 0] - base[0]
            dy = pts[:, 1] - base[1]
            keep &= dx * dx + dy * dy <= s.range_max * s.range_max
        lo = np.array([base[0] - g["crop_backward_m"], base[1] - g["crop_right_m"],
                       base[2] - g["crop_down_m"]])
        hi = np.array([base[0] + g["crop_forward_m"], base[1] + g["crop_left_m"],
                       base[2] + g["crop_up_m"]])
        keep &= ((pts >= lo) & (pts <= hi)).all(axis=1)
        return keep

    def _update_map(self, centers: np.ndarray, probs: np.ndarray) -> _Result:
        """Merge one pass into the per-voxel map; return the merged result.

        Candidate centers snap to the same ``centers_voxel_m`` grid every
        pass, so keying by voxel index dedupes revisits: the newest
        probability for a spot replaces the old one.
        """
        voxel = float(self._gcfg["centers_voxel_m"])
        keys = np.floor(centers / voxel).astype(np.int64)
        for key, c, p in zip(map(tuple, keys), centers, probs):
            self._map[key] = (c, float(p))
        all_centers = np.array([v[0] for v in self._map.values()])
        all_probs = np.array([v[1] for v in self._map.values()], np.float32)
        match_radius = max(_MATCH_VOXELS * voxel, 0.15)
        return _Result(all_centers, all_probs, match_radius)

    def _evidence_map(self) -> EvidenceMap | None:
        """The free-space accumulator for the current settings, or None.

        Rebuilt whenever a setting that defines what the evidence *means*
        changes. These are live sliders, and evidence banked under one
        separation and spent under another describes nothing.
        """
        s = self.settings
        if not s.clear_looked_through or not s.persist:
            self._evidence, self._evidence_key = None, None
            return None
        key = (float(s.clear_separation_m), float(s.clear_free_windows))
        if self._evidence is None or key != self._evidence_key:
            self._evidence = EvidenceMap(
                float(self._gcfg["centers_voxel_m"]),
                EvidenceSettings(enabled=True, min_separation_m=key[0],
                                 free_windows=key[1]))
            self._evidence_key = key
        return self._evidence

    def _observe_free_space(self, pts: np.ndarray, origins: np.ndarray,
                            stamps: np.ndarray) -> None:
        ev = self._evidence_map()
        if ev is not None and len(pts):
            # Stamped per point, because two consecutive windows overlap by
            # everything but the newest batch and a paused source hands over
            # the same one indefinitely. Only returns the layer has not already
            # folded in count.
            ev.observe(origins, pts, stamps)

    def _clear_looked_through(self):
        """Drop remembered detections later beams went straight through.

        Only detections are judged: everything below threshold is left alone,
        which keeps the cost proportional to what is actually being displayed
        rather than to the whole map. Returns a refreshed result when anything
        was dropped, else None.
        """
        ev = self._evidence_map()
        if ev is None or not self._map:
            return None
        hot = [(k, v) for k, v in self._map.items() if v[1] >= self.threshold]
        if not hot:
            return None
        drop = ev.retract(np.stack([v[0] for _, v in hot]))
        if not drop.any():
            return None
        for (key, _), gone in zip(hot, drop):
            if gone:
                del self._map[key]
        self._cleared += int(drop.sum())
        voxel = float(self._gcfg["centers_voxel_m"])
        all_centers = np.array([v[0] for v in self._map.values()])
        all_probs = np.array([v[1] for v in self._map.values()], np.float32)
        return _Result(all_centers, all_probs, max(_MATCH_VOXELS * voxel, 0.15))

    def _score_balls(self, xyz: np.ndarray, vals: np.ndarray):
        """Classifier path: cut the frame into candidate balls, one probability
        each. Returns ``(centers, probs)`` or None when nothing was scorable."""
        from rocklabel.dataset.neighborhoods import build_inference_samples

        torch, s, g = self._torch, self.settings, self._gcfg
        samples = build_inference_samples(xyz, vals, g, self._rng,
                                          max_centers=int(s.max_centers))
        if samples is None:
            return None
        self._last_centers_capped = len(samples["centers_odom"]) >= int(s.max_centers)
        neigh = torch.from_numpy(samples["neighborhoods"])
        cnt = torch.from_numpy(samples["true_counts"].astype(np.int64))
        out = []
        with torch.no_grad():
            for i in range(0, len(neigh), self._batch):
                logits = self._model(
                    neigh[i:i + self._batch].to(self._device),
                    cnt[i:i + self._batch].to(self._device),
                )
                out.append(torch.sigmoid(logits).float().cpu().numpy())
        return samples["centers_odom"].astype(np.float64), np.concatenate(out)

    def _score_frame(self, xyz: np.ndarray, vals: np.ndarray, base: np.ndarray):
        """Segmenter path: the whole frame in one pass, one probability per
        point. Returns ``(points, probs)`` in the same shape contract as
        :meth:`_score_balls`, so everything downstream is unchanged — the map,
        the nearest-neighbour lookup and the threshold all work on
        (position, probability) pairs and do not care which produced them.

        The prediction is put back on the point it came from via the frame
        builder's ``index``, and padding rows are dropped: a padded row is a
        duplicate of a real point, so keeping it would weight that point twice.
        """
        from rocklabel.dataset.neighborhoods import build_inference_frame

        torch, g = self._torch, self._gcfg
        frame = build_inference_frame(xyz, vals, base, g, self._rng)
        if frame is None:
            # Too few points for a whole-frame pass. Said out loud because the
            # panel is otherwise indistinguishable from a healthy scorer: the
            # last successful pass's numbers just sit there unchanged.
            self._last_thin = (len(xyz), int(g["segmentation_min_points"]))
            return None
        self._last_thin = None
        n_real = int(frame["true_count"])
        self._last_centers_capped = len(xyz) > int(g["segmentation_points"])
        pts = torch.from_numpy(frame["points"])[None]           # [1, N, 4]
        cnt = torch.tensor([n_real], dtype=torch.long)
        self._check_floor(pts, cnt)
        self._check_frame_height(pts, cnt)
        with torch.no_grad():
            logits = self._model(pts.to(self._device), cnt.to(self._device))
            probs = torch.sigmoid(logits)[0].float().cpu().numpy()
        keep = frame["index"][:n_real]
        return xyz[keep].astype(np.float64), probs[:n_real]

    def _check_floor(self, pts, cnt) -> None:
        """Warn a base-relative model when ground is far outside training.

        Measured on the trained seg-fine checkpoint, a uniform height shift of
        0.2 m was survivable, 0.3 m returned zero detections, and 0.51 m - the
        gap between the volleyball recordings and the competition bag - took its
        highest confidence anywhere to 0.0026. A model reading heights it has
        never seen reports an empty arena, which is indistinguishable from a
        clean one, so the panel has to say it out loud.
        """
        from rocklabel.train.models import frame_floor_offset

        if not self.floor_band or getattr(self._model, "height_ref", None) == "floor":
            self.floor_warning = None
            return
        lo, hi = self.floor_band
        here = float(frame_floor_offset(pts, cnt)[0])
        if lo - _FLOOR_SLACK_M <= here <= hi + _FLOOR_SLACK_M:
            self.floor_warning = None
            return
        off = here - (lo if here < lo else hi)
        self.floor_warning = (
            f"floor is {here:+.2f} m in this recording but this model was "
            f"trained on {lo:+.2f}..{hi:+.2f} m ({off:+.2f} m out) - "
            "expect it to report no rocks anywhere"
        )

    def _check_frame_height(self, pts, cnt) -> None:
        """Warn when the z band hands a segmenter a much taller frame than it saw.

        A whole-frame segmenter reads everything in the slab at once, and unlike
        a floor offset nothing in the model cancels a taller slab. The arena
        recordings are flat ground with rocks on it and nothing else: their
        frames hold about 0.2 m of vertical structure. Measured on the competition
        bag with the deployment segmenter, widening the band walks the model out:
        0.15 m of structure -> mean confidence 0.49, 0.25 m -> 0.27, 0.35 m ->
        0.07, 0.50 m -> 0.017, and the 0.70 m the floor-band preset lets in ->
        0.015 with six points over threshold in twelve frames. Thinning the cloud
        to the same point count changes nothing, so it is the extra structure and
        not the sampling. A narrower diagnostic crop can test this shift, but
        may also remove obstacles; clearing this warning does not validate a
        deployment band.
        """
        from rocklabel.train.models import frame_height_span

        if not self.frame_band:
            self.height_warning = None
            return
        lo, hi = self.frame_band
        here = float(frame_height_span(pts, cnt)[0])
        if here <= hi + _FRAME_SPAN_SLACK_M:
            self.height_warning = None
            return
        self.height_warning = (
            f"the z band is letting in {here:.2f} m of vertical structure but "
            f"this model trained on frames holding {lo:.2f}..{hi:.2f} m - "
            "predictions may miss rocks; use a model validated for the required floor band"
        )

    def _score_history_pass(self, base: np.ndarray):
        """Version-2 classifier input: newest sweep + its history, own crop.

        Returns ``(centers, probs)`` or None. The global cloud cap applies to
        the *historical* points only - the current sweep is where candidates
        come from and is never thinned - and how often it binds is recorded,
        because a history whose points are mostly discarded is not the history
        the model trained with.
        """
        from rocklabel.dataset.history import Support, assemble_support
        from rocklabel.train.policy_scoring import score_classifier

        s, g = self.settings, self._gcfg
        slots = self._engine.history_slots(self._history_policy)
        if slots is None:
            return None
        support = assemble_support(slots, lambda xyz: self.crop_mask(xyz, base))
        n_support = len(support)
        cur = support.current
        n_cur = int(cur.sum())
        self._last_in_region = n_cur
        # Candidates come from the current sweep, but the minimum-neighbour
        # rule belongs to each ball *after* history is added: a sparse newest
        # sweep over a well-seen patch is exactly what history is for. The
        # shared builder rejects the individual balls that stay too thin.
        if n_cur == 0:
            return None
        capped = False
        if n_support > int(s.max_cloud_points):
            old = np.flatnonzero(~cur)
            room = max(int(s.max_cloud_points) - n_cur, 0)
            take = np.sort(np.concatenate([np.flatnonzero(cur),
                                           self._cap_rng.choice(old, min(room, len(old)),
                                                            replace=False)]))
            support = Support(support.xyz[take], support.intensity[take],
                              support.age[take], support.slot[take],
                              support.slots, support.slot_points)
            cur = support.current
            capped = True
        inten = support.intensity.astype(np.float32, copy=True)
        inten[~np.isfinite(inten)] = 0.0
        if self._inten_scale is None and np.any(inten > 0):
            self._inten_scale = self._probe_intensity_scale(inten)
        inten *= (self._inten_scale or 1.0)
        support.intensity = inten
        centers, probs, diag = score_classifier(
            support.xyz[cur], inten[cur], g, self._model, self._device, 0,
            self._batch, support=support, max_centers=int(s.max_centers),
            rngs=(self._candidate_rng, self._sample_rng))
        self._last_centers_capped = bool(diag.get("capped"))
        self._last_history = {
            "slots_filled": int(sum(sl.sweep is not None for sl in slots)),
            "slots": len(slots),
            "ages_s": [None if sl.sweep is None else round(float(sl.age_s), 3)
                       for sl in slots],
            "support_points": int(n_support), "support_scored": int(len(support)),
            "support_capped": capped, "candidates": int(diag["candidates"]),
            "unscorable": int(diag["unscorable"]),
            "preprocess_ms": 1e3 * float(diag["preprocess_s"]),
            "network_ms": 1e3 * float(diag["network_s"]),
        }
        if not len(probs):
            return None
        return centers.astype(np.float64), probs

    def _score_once(self) -> None:
        t0 = time.perf_counter()
        s, g = self.settings, self._gcfg
        if self._clear_requested:
            self._clear_requested = False
            self._map.clear()
            self._evidence, self._evidence_key = None, None
            self._cleared = 0
        pts, inten, origins, stamps = self._engine.recent_snapshot(
            float(s.window_sec or 0.0), with_origins=True, with_stamps=True)
        if self._history_policy is not None:
            # Fed from assembled sweeps, not this window: its point count says
            # nothing about whether the model has enough support to score.
            base = self._engine.current_pose()[0]
            if pts.shape[0]:
                self._observe_free_space(pts, origins, stamps)
            self._last_miss = None
            scored = self._score_history_pass(base)
            if scored is None:
                return
            self._finish_pass(scored, t0)
            return
        if pts.shape[0] < int(g["min_neighbors"]):
            return

        base = self._engine.current_pose()[0]
        # Free-space evidence is fed the WHOLE fresh window, not the cropped
        # and subsampled cloud the model is about to see. A beam that ends on
        # the floor beyond a false detection is the evidence being looked for,
        # and the crop that keeps walls and ceilings out of the model would
        # throw exactly those beams away.
        self._observe_free_space(pts, origins, stamps)
        mapped = self.map_input()
        if mapped is not None:
            pts, inten = mapped
        keep = self.crop_mask(pts, base)
        n_in = int(keep.sum())
        self._last_in_region = n_in
        if n_in < int(g["min_neighbors"]):
            # An empty region is the single most common live-scoring failure
            # and looks identical to "the model found nothing", so record what
            # the band actually was against where the points actually were.
            z_lo, z_hi = self.region_band(base)
            self._last_miss = (
                float(np.percentile(pts[:, 2], 5)), float(np.percentile(pts[:, 2], 95)),
                z_lo, z_hi,
            )
            return
        self._last_miss = None
        xyz = pts[keep].astype(np.float32)
        vals = inten[keep].astype(np.float32)
        if n_in > int(s.max_cloud_points):
            sub = self._rng.choice(n_in, int(s.max_cloud_points), replace=False)
            xyz, vals = xyz[sub], vals[sub]

        vals[~np.isfinite(vals)] = 0.0
        if self._inten_scale is None and np.any(vals > 0):
            self._inten_scale = self._probe_intensity_scale(vals)
        vals = vals * (self._inten_scale or 1.0)

        scored = (self._score_frame(xyz, vals, base) if self.task == "segment"
                  else self._score_balls(xyz, vals))
        if scored is None:
            return
        self._finish_pass(scored, t0)

    def map_input(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The robot's map as this pass's cloud, when set to score from it and
        the engine keeps one; None means score the scans."""
        if self.settings.input != "map":
            return None
        snap = getattr(self._engine, "map_snapshot", None)
        got = snap() if callable(snap) else None
        if got is None or not len(got[0]):
            return None
        return np.asarray(got[0], np.float64), np.asarray(got[1], np.float32)

    def _finish_pass(self, scored, t0: float) -> None:
        """Merge one pass's ``(centers, probs)`` into the map and publish it."""
        s, g = self.settings, self._gcfg
        centers, probs = scored

        # Merge outside the lock (the map can be large); only swap under it.
        if s.persist:
            result = self._update_map(centers, probs)
            result = self._clear_looked_through() or result
        else:
            self._map.clear()
            result = _Result(
                centers, probs,
                max(_MATCH_VOXELS * float(g["centers_voxel_m"]), 0.15),
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._result = result
            self._last_ms = elapsed_ms
            self._last_pass_centers = len(probs)
            self.version += 1

    # -- viewer-facing API -------------------------------------------------- #
    @property
    def ready(self) -> bool:
        with self._lock:
            return self._result is not None

    def probs_for(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """``(probs (N,), matched (N,) bool)``: each point's nearest scored
        center's probability; unmatched points have prob 0. None before the
        first completed pass."""
        with self._lock:
            res = self._result
        if res is None or res.tree is None:
            return None
        dist, idx = res.tree.query(
            pts, k=1, distance_upper_bound=res.match_radius, workers=-1
        )
        matched = np.isfinite(dist)
        probs = np.zeros(pts.shape[0], np.float32)
        if matched.any():
            probs[matched] = res.probs[idx[matched]]
        return probs, matched

    @property
    def center_spacing_m(self) -> float:
        """Edge of the candidate voxel grid the prediction map is keyed on.

        Detections sit on this grid, so it is also how much ground one of them
        stands for — which is what the outline builder inflates its polygons by.
        """
        return float(self._gcfg["centers_voxel_m"])

    def detections(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Centers and probs of the current map (probs >= threshold only)."""
        with self._lock:
            res = self._result
        if res is None:
            return None
        keep = res.probs >= self.threshold
        return res.centers[keep], res.probs[keep]

    def all_probs(self) -> np.ndarray | None:
        """Every scored center's probability, threshold or not.

        :meth:`detections` answers "what counts as rock right now"; this answers
        "what did the model actually say", which is what a distribution over the
        whole map is drawn from — including the centers a higher threshold would
        discard. None before the first completed pass.
        """
        with self._lock:
            res = self._result
        return None if res is None else res.probs

    def status_dict(self) -> dict:
        """The numbers behind :meth:`status`, for callers that render them
        themselves (the web control panel, the viewer's readout cells).

        This is the source of truth; ``status()`` is one rendering of it. The
        viewer used to recover these by parsing the terminal string back apart,
        which broke the moment a line was reworded.
        """
        with self._lock:
            res = self._result
            ms = self._last_ms
            n_pass = self._last_pass_centers
            n_in = self._last_in_region
            capped = self._last_centers_capped
            miss = self._last_miss
            thin = self._last_thin
            error = self._last_error
        warning = ""
        if error is not None:
            warning = f"scoring is failing: {error}"
        elif miss is not None:
            s_lo, s_hi, b_lo, b_hi = miss
            warning = (f"region empty: scan z {s_lo:+.2f}..{s_hi:+.2f} m, "
                       f"band {b_lo:+.2f}..{b_hi:+.2f} m")
        elif thin is not None:
            n_have, n_need = thin
            warning = (f"region has {n_have} points, a whole-frame pass needs "
                       f"{n_need}: widen the z band or the range")
        elif self.floor_warning:
            warning = self.floor_warning
        elif self.height_warning:
            warning = self.height_warning
        return {
            "enabled": bool(self.settings.enabled),
            "ready": res is not None,
            "map_centers": int(len(res.probs)) if res is not None else 0,
            "detections": (int((res.probs >= self.threshold).sum())
                           if res is not None else 0),
            "pass_centers": int(n_pass),
            "pass_ms": float(ms),
            "in_region": int(n_in),
            "capped": bool(capped),
            "warning": warning,
            "error": error,
            "threshold": float(self.threshold),
            "model_name": self.model_name,
            "task": self.task,
            "cleared": int(self._cleared),
            # None for single-sweep checkpoints; see _score_history_pass.
            "history": self._last_history,
        }

    def status(self) -> str:
        s = self.status_dict()
        if not s["enabled"]:
            return "scoring off"
        hint = f"\n! {s['warning']}" if s["warning"] else ""
        if not s["ready"]:
            if s["error"]:
                return f"not scoring — every pass is failing{hint}"
            return f"warming up… (no pass finished yet){hint}"
        cap_note = " (capped)" if s["capped"] else ""
        return (
            f"map: {s['map_centers']} centers, {s['detections']} >= thr\n"
            f"pass: {s['pass_centers']} scored{cap_note} in {s['pass_ms']:.0f} ms\n"
            f"scan pts in region: {s['in_region']/1e3:.1f}k{hint}"
        )
