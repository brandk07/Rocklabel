"""`nearview`: keeping each ground patch's closest views, dropping far streaks."""

import numpy as np
import pytest

from rocklabel.config import load_config
from rocklabel.live.ros2bag import decode_pointcloud2
from rocklabel.recording.mcap_io import read_info
from rocklabel.recording.nearview import (
    NearViewRule,
    _cells,
    _FarMask,
    run_nearview,
)
from rocklabel.recording.selfhits import SelfHitError


def _mask_seen_from(close_points: np.ndarray, rule: NearViewRule) -> _FarMask:
    """A mask whose 'closest view' table was built from these sensor points."""
    k = _cells(close_points[:, :2], rule.cell_m)
    r = np.linalg.norm(close_points, axis=1).astype(np.float32)
    uniq, inv = np.unique(k, return_inverse=True)
    best = np.full(len(uniq), np.inf, dtype=np.float32)
    np.minimum.at(best, inv, r)
    return _FarMask(np.eye(4), uniq, best, rule)


# ------------------------------------------------------------------ the rule
def test_far_view_of_a_patch_seen_up_close_is_dropped():
    rule = NearViewRule(always_keep_m=3.0, slack_m=1.0, cell_m=0.2)
    # The patch at x=5.1 was once seen from 0.5 m away (from another robot
    # position, not modelled here): its 5.1 m view is now needlessly far.
    mask = _mask_seen_from(np.array([[5.1, 0.0, 0.0]]), rule)
    mask.best[:] = 0.5
    assert mask.hits(np.array([[5.1, 0.0, 0.0]])).tolist() == [True]


def test_far_patch_never_seen_closer_keeps_its_only_view():
    rule = NearViewRule(always_keep_m=3.0, slack_m=1.0, cell_m=0.2)
    pts = np.array([[6.0, 0.0, 0.0], [6.5, 0.0, 0.0]])
    assert _mask_seen_from(pts, rule).hits(pts).tolist() == [False, False]


def test_everything_inside_always_keep_stays():
    rule = NearViewRule(always_keep_m=3.0, slack_m=0.0, cell_m=0.2)
    mask = _mask_seen_from(np.array([[2.9, 0.0, 0.0]]), rule)
    mask.best[:] = 0.1
    assert mask.hits(np.array([[2.9, 0.0, 0.0]])).tolist() == [False]


def test_non_finite_points_are_never_judged():
    rule = NearViewRule()
    mask = _mask_seen_from(np.array([[1.0, 0.0, 0.0]]), rule)
    pts = np.array([[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert mask.hits(pts).tolist() == [False, False]


def test_rule_rejects_nonsense():
    with pytest.raises(SelfHitError):
        NearViewRule(cell_m=0.0)
    with pytest.raises(SelfHitError):
        NearViewRule(always_keep_m=-1.0)


# ------------------------------------------------------------- whole files
def test_run_nearview_keeps_every_message_and_drops_only_far_points(
    synthetic_recording, tmp_path
):
    from mcap.reader import make_reader

    src, _ = synthetic_recording
    out = str(tmp_path / "near.mcap")
    run_nearview(src, out, load_config(None), always_keep_m=1.0, slack_m=0.5)

    before, after = read_info(src), read_info(out)
    assert after.topics.keys() == before.topics.keys()
    for topic in before.topics:
        assert after.message_count(topic) == before.message_count(topic)

    def points(path):
        with open(path, "rb") as fh:
            return [decode_pointcloud2(m.data).points for _s, _c, m in
                    make_reader(fh).iter_messages(topics=["/multiscan/lidar_scan"])]

    a, b = points(src), points(out)
    assert sum(len(p) for p in b) < sum(len(p) for p in a)   # something went
    for orig, kept in zip(a, b):
        assert len(kept) > 0
        # Survivors are a subset of the original points, bit for bit.
        o = {tuple(r) for r in orig.astype(np.float32).tolist()}
        assert all(tuple(r) in o for r in kept.astype(np.float32).tolist())
        # Nothing within always-keep was touched.
        assert (np.linalg.norm(orig, axis=1) <= 1.0).sum() == \
               (np.linalg.norm(kept, axis=1) <= 1.0).sum()


def test_run_nearview_never_touches_the_input(synthetic_recording, tmp_path):
    src, _ = synthetic_recording
    before = open(src, "rb").read()
    run_nearview(src, str(tmp_path / "out.mcap"), load_config(None))
    assert open(src, "rb").read() == before


def test_run_nearview_refuses_to_overwrite_the_input(synthetic_recording):
    src, _ = synthetic_recording
    with pytest.raises(SelfHitError, match="must differ"):
        run_nearview(src, src, load_config(None))


def test_nearview_dry_run_writes_nothing(synthetic_recording, tmp_path):
    src, _ = synthetic_recording
    out = tmp_path / "nope.mcap"
    run_nearview(src, str(out), load_config(None), dry_run=True)
    assert not out.exists()


def test_nearview_output_still_generates_a_dataset(synthetic_recording, tmp_path):
    from rocklabel.dataset.generate import run_generate

    src, labels = synthetic_recording
    out = str(tmp_path / "near.mcap")
    cfg = load_config(None)
    run_nearview(src, out, cfg)
    entry = run_generate(out, labels, str(tmp_path / "ds"), cfg)
    assert entry["frames_kept"] > 0
    assert entry["frames_skipped_pose"] == 0
