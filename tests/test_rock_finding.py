"""Labeler rock-finding aids: candidate blobs, the scan-count filter, the
15-degree R rotation and the robot start marker."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import open3d.visualization.gui as gui

from rocklabel.geometry.candidates import find_candidates
from rocklabel.gui.camera import PivotCamera
from rocklabel.gui.viewer import _LabelerApp
from rocklabel.labels import Rock


def _blob(center, n=40, spread=0.06, seed=0):
    rng = np.random.default_rng(seed)
    return np.asarray(center, float) + rng.uniform(-spread, spread, (n, 3))


# ---------------------------------------------------------------- candidates
def test_two_rocks_become_two_candidates_biggest_first():
    a, b = _blob([0, 0, 0.1], n=60), _blob([2, 0, 0.1], n=30, seed=1)
    xyz = np.vstack([a, b])
    cands = find_candidates(xyz, np.full(len(xyz), 0.1))
    assert len(cands) == 2
    assert cands[0].n_points == 60 and np.allclose(cands[0].center[:2], [0, 0], atol=0.05)
    assert np.allclose(cands[1].center[:2], [2, 0], atol=0.05)


def test_strays_and_walls_are_not_candidates():
    stray = np.array([[5.0, 5.0, 0.1], [5.01, 5.0, 0.1]])          # too few points
    wall = np.c_[np.linspace(-4, 4, 400), np.full(400, 9.0), np.full(400, 0.5)]
    xyz = np.vstack([stray, wall])
    assert find_candidates(xyz, np.full(len(xyz), 0.2)) == []


def test_a_rock_with_a_one_cell_gap_is_still_one_blob():
    xyz = np.vstack([_blob([0, 0, 0.1], spread=0.02), _blob([0.09, 0, 0.1], spread=0.02)])
    assert len(find_candidates(xyz, np.full(len(xyz), 0.1))) == 1


def test_no_points_no_candidates():
    assert find_candidates(np.zeros((0, 3)), np.zeros(0)) == []


# ------------------------------------------------------- labeler, headless
class _Widget(SimpleNamespace):
    pass


class _FindApp:
    """The pieces the rock-finding handlers touch, without a GL window."""

    _COLOR_MODES = _LabelerApp._COLOR_MODES
    _visible_mask = _LabelerApp._visible_mask
    _current_candidates = _LabelerApp._current_candidates
    _next_candidate = _LabelerApp._next_candidate
    _refresh_min_hits_label = _LabelerApp._refresh_min_hits_label

    def __init__(self, xyz, relief, counts, rocks=()):
        self.xyz, self.relief, self.counts = xyz, relief, counts
        self.z_min, self.z_max = -10.0, 10.0
        self.relief_min, self.min_hits = 0.0, 1
        self.color_mode = "height"
        self._candidates, self._cand_i = None, -1
        self.labelset = SimpleNamespace(arena=None, rocks=list(rocks))
        self.color_combo = _Widget(selected_index=0)
        self.relief_min_slider = _Widget(double_value=0.0)
        self.min_hits_slider = _Widget(int_value=1)
        self.rock_view_btn = _Widget(is_on=False)
        self.min_hits_label = _Widget(text="")
        self.cand_label = _Widget(text="")
        self.flown: list = []
        self.status: list = []
        self.rebuilds = 0
        self.scene = SimpleNamespace(scene=SimpleNamespace(add_geometry=lambda *a: None))

    def _refresh_relief_label(self):
        pass

    def _rebuild_cloud(self):
        self.rebuilds += 1
        self._candidates = None

    def _update_status(self, flash=""):
        self.status.append(flash)

    def _remove(self, name):
        pass

    def _fly_to(self, c, radius):
        self.flown.append(np.asarray(c))


def _scene():
    rock = _blob([1, 1, 0.15], n=50)
    sand = np.c_[np.random.default_rng(3).uniform(-3, 3, (500, 2)), np.zeros(500)]
    xyz = np.vstack([rock, sand])
    relief = np.r_[np.full(50, 0.15), np.zeros(500)]
    counts = np.r_[np.full(50, 20), np.ones(500, np.int64)]
    return xyz, relief, counts


def test_scan_count_filter_hides_rarely_seen_spots():
    xyz, relief, counts = _scene()
    app = _FindApp(xyz, relief, counts)
    assert app._visible_mask().sum() == len(xyz)
    app.min_hits = 3
    assert app._visible_mask().sum() == 50


def test_next_candidate_flies_to_the_rock_and_skips_labelled_ones():
    xyz, relief, counts = _scene()
    app = _FindApp(xyz, relief, counts)
    app.relief_min, app.min_hits = 0.08, 3
    app._next_candidate(1)
    assert len(app.flown) == 1 and np.allclose(app.flown[0][:2], [1, 1], atol=0.05)
    labelled = _FindApp(xyz, relief, counts,
                        rocks=[Rock(id=0, center=[1.0, 1.0, 0.15], radius=0.2)])
    labelled.relief_min, labelled.min_hits = 0.08, 3
    labelled._next_candidate(1)
    assert labelled.flown == [] and "nothing left" in labelled.cand_label.text


# ---------------------------------------------------------------- turn around
class _FakeCamera:
    def __init__(self, eye, target):
        f = np.asarray(target, float) - eye
        f /= np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, f)
        rot = np.vstack([right, up, -f])
        view = np.eye(4)
        view[:3, :3] = rot
        view[:3, 3] = -rot @ eye
        self.view = view

    def get_view_matrix(self):
        return self.view


class _TurnApp(PivotCamera):
    def __init__(self, eye, target):
        self.looked = None
        cam = _FakeCamera(np.asarray(eye, float), target)
        self._cam_scene = SimpleNamespace(
            scene=SimpleNamespace(camera=cam),
            look_at=lambda c, e, u: setattr(self, "looked", (np.asarray(c), np.asarray(e),
                                                              np.asarray(u))),
            center_of_rotation=None)
        self._cam_window = SimpleNamespace(post_redraw=lambda: None)


def test_r_turns_15_degrees_around_the_spot_in_the_middle():
    app = _TurnApp(eye=[0.0, -3.0, 2.0], target=[0.0, 0.0, 0.0])
    app._rotate_view_at(np.array([0.0, 0.0, 0.0]), 15.0)
    center, eye, up = app.looked
    assert np.allclose(center, [0, 0, 0])                 # same spot in the middle
    a = np.radians(15.0)
    assert np.allclose(eye, [3.0 * np.sin(a), -3.0 * np.cos(a), 2.0])  # 15 deg round
    assert up[2] > 0                                      # still right way up
    assert np.allclose(app._pivot, [0, 0, 0])             # and it is the pivot now


def test_twelve_presses_is_the_other_side_and_back_again_reverses():
    target = np.array([0.5, 0.5, 0.0])
    start = np.array([1.0, -2.0, 1.5])
    app = _TurnApp(eye=start, target=target)
    for _ in range(12):
        app._rotate_view_at(target, 15.0)
        app._cam_scene.scene.camera = _FakeCamera(app.looked[1], target)
    assert np.allclose(app.looked[1], [2 * target[0] - start[0], 2 * target[1] - start[1], 1.5])
    for _ in range(12):
        app._rotate_view_at(target, -15.0)
        app._cam_scene.scene.camera = _FakeCamera(app.looked[1], target)
    assert np.allclose(app.looked[1], start)


def test_r_and_g_keys_reach_their_handlers_and_shift_reverses():
    calls = []
    host = SimpleNamespace(
        _shift_down=False, tool="navigate", _lasso=[], _box_active=False,
        camera_key_result=lambda e: None,
        rotate_view=lambda deg: calls.append(("R", deg)),
        _next_candidate=lambda step: calls.append(("G", step)),
        _update_status=lambda flash="": None)
    for shift in (False, True):
        host._shift_down = shift
        for key in (gui.KeyName.R, gui.KeyName.G):
            ev = SimpleNamespace(key=key, type=gui.KeyEvent.Type.DOWN)
            assert _LabelerApp._on_key(host, ev) == gui.Widget.EventCallbackResult.HANDLED
    assert calls == [("R", 15.0), ("G", 1), ("R", -15.0), ("G", -1)]


def test_accumulate_records_where_the_robot_started(synthetic_recording):
    from rocklabel.config import load_config
    from rocklabel.gui.labeler import accumulate_cloud
    from rocklabel.recording.pipeline import ScanStream

    mcap_path, _ = synthetic_recording
    cfg = load_config(None)
    _xyz, _i, _c, stream = accumulate_cloud(mcap_path, cfg, stride=1)
    first = next(iter(ScanStream(mcap_path, cfg, progress=False)))
    assert np.allclose(stream.start_pose, first.T_odom_base)
