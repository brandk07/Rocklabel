"""Tests for `rocklabel dash`: the command catalog, the job runner, and the API.

The dashboard's contract with the browser is "every endpoint the page calls
returns the shape the page destructures", so these tests hit the real Flask app
with a real project tree rather than mocking it. Flask is an optional extra, so
the whole module skips when it is missing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

flask = pytest.importorskip("flask", reason="dashboard needs the [dash] extra")

from rocklabel.dashboard import inventory, jobs as jobs_mod, spec  # noqa: E402
from rocklabel.dashboard.jobs import JobManager  # noqa: E402


# --------------------------------------------------------------------------- #
# catalog
# --------------------------------------------------------------------------- #
def test_every_command_has_prose_and_a_known_stage():
    stage_ids = {s["id"] for s in spec.STAGES}
    assert spec.COMMANDS, "the catalog must not be empty"
    for cmd in spec.COMMANDS:
        assert cmd.stage in stage_ids, f"{cmd.id} has an unknown stage"
        assert cmd.bin in ("rocklabel", "rocklabel-train")
        # The whole point of the drawer is the explanation, so it is required.
        assert len(cmd.what) > 40, f"{cmd.id} needs a real 'what it does'"
        assert len(cmd.why) > 30, f"{cmd.id} needs a real 'when you reach for it'"
        assert cmd.tagline and not cmd.tagline.endswith(".."), cmd.id
        for p in cmd.params:
            assert p.kind in ("path", "dir", "outpath", "outdir", "enum", "multi",
                              "int", "float", "bool", "text"), (cmd.id, p.name)
            if p.kind in ("enum", "multi"):
                assert p.choices, f"{cmd.id}.{p.name} needs choices"
            if p.kind == "enum":
                assert p.choices, f"{cmd.id}.{p.name} is an enum with no choices"
            assert p.help or p.kind == "bool" or p.arg is None or p.label, p.name


def test_catalog_matches_the_real_cli_parsers():
    """Every catalog flag must actually exist on the argparse parser.

    This is the test that catches the catalog drifting after someone renames a
    CLI flag — the failure mode would otherwise be a job that dies on
    "unrecognized arguments" only when a user clicks Run.
    """
    from rocklabel.cli import build_parser
    from rocklabel.train.cli import build_parser as build_train_parser

    parsers = {"rocklabel": build_parser(), "rocklabel-train": build_train_parser()}
    subs = {}
    for name, parser in parsers.items():
        for action in parser._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict):
                for sub_name, sub_parser in action.choices.items():
                    subs[(name, sub_name)] = sub_parser

    for cmd in spec.COMMANDS:
        sub = subs.get((cmd.bin, cmd.sub))
        assert sub is not None, f"{cmd.cli} is not a real subcommand"
        known = {opt for action in sub._actions for opt in action.option_strings}
        for p in cmd.params:
            if p.arg is not None:
                assert p.arg in known, f"{cmd.cli} has no flag {p.arg}"


def test_build_argv_orders_positionals_first_and_skips_blanks():
    cmd = spec.COMMANDS_BY_ID["generate"]
    argv = spec.build_argv(cmd, {"mcap": "recordings/a.mcap", "out": "datasets/d",
                                 "profile": "full-sweep", "labels": "", "config": None})
    assert argv == ["rocklabel", "generate", "recordings/a.mcap",
                    "--profile", "full-sweep", "--out", "datasets/d"]


def test_build_argv_handles_both_repeat_styles():
    # --topic is a repeatable flag; --datasets is one flag with nargs="+".
    trim = spec.build_argv(spec.COMMANDS_BY_ID["trim"],
                           {"mcap": "a.mcap", "out": "b.mcap", "topic": "/imu, /odom"})
    assert trim.count("--topic") == 2 and "/imu" in trim and "/odom" in trim

    cache = spec.build_argv(spec.COMMANDS_BY_ID["train-cache"],
                            {"datasets": "datasets/one, datasets/two"})
    assert cache == ["rocklabel-train", "cache", "--datasets",
                     "datasets/one", "datasets/two"]


def test_multi_select_emits_one_flag_with_every_ticked_choice():
    argv = spec.build_argv(spec.COMMANDS_BY_ID["train-train"],
                           {"model": "pointnet", "test_run": "r1",
                            "features": "dx, dy, dz"})
    i = argv.index("--features")
    assert argv[i + 1:i + 4] == ["dx", "dy", "dz"]
    # Leaving it empty falls through to the CLI's own default (all channels).
    plain = spec.build_argv(spec.COMMANDS_BY_ID["train-train"],
                            {"model": "pointnet", "test_run": "r1", "features": ""})
    assert "--features" not in plain


def test_build_argv_rejects_a_missing_required_value():
    with pytest.raises(ValueError, match="required"):
        spec.build_argv(spec.COMMANDS_BY_ID["generate"], {"mcap": "a.mcap"})


def test_bool_params_emit_a_bare_flag():
    argv = spec.build_argv(spec.COMMANDS_BY_ID["trim"],
                           {"mcap": "a.mcap", "out": "b.mcap", "all_topics": True})
    assert "--all-topics" in argv and argv[argv.index("--all-topics") - 1] != "--all-topics"
    off = spec.build_argv(spec.COMMANDS_BY_ID["trim"],
                          {"mcap": "a.mcap", "out": "b.mcap", "all_topics": False})
    assert "--all-topics" not in off


# --------------------------------------------------------------------------- #
# The live control panel: launched from a browser, controlled from that browser
# --------------------------------------------------------------------------- #
def test_panel_commands_get_the_web_ui_flags():
    """Launched from the dashboard, live/record serve their browser panel.

    --no-browser too: the dashboard embeds the page itself, and a child opening
    its own tab on top of that is noise.
    """
    for cid in ("live", "record"):
        cmd = spec.COMMANDS_BY_ID[cid]
        assert cmd.panel, f"{cid} should be a panel command"
        argv = spec.build_argv(cmd, {"source": "udp"})
        assert "--web-ui" in argv and "--no-browser" in argv


def test_only_the_live_rig_commands_serve_a_panel():
    """--web-ui is a live-pipeline flag; putting it on `inspect` would not parse."""
    panels = {c.id for c in spec.COMMANDS if c.panel}
    assert panels == {"live", "record"}
    assert "--web-ui" not in spec.build_argv(spec.COMMANDS_BY_ID["inspect"],
                                             {"mcap": "a.mcap"})


def test_the_default_port_is_left_implicit_but_others_are_spelled_out():
    """So the drawer's preview matches what runs, for one live job at a time."""
    cmd = spec.COMMANDS_BY_ID["live"]
    default = spec.build_argv(cmd, {}, panel_port=spec.PANEL_DEFAULT_PORT)
    assert "--web-port" not in default

    second = spec.build_argv(cmd, {}, panel_port=spec.PANEL_DEFAULT_PORT + 1)
    assert second[second.index("--web-port") + 1] == str(spec.PANEL_DEFAULT_PORT + 1)


def test_panel_port_matches_the_cli():
    """The preview hardcodes the port so it need not import the live stack."""
    pytest.importorskip("open3d")
    from rocklabel.live.webui.server import DEFAULT_PORT

    assert spec.PANEL_DEFAULT_PORT == DEFAULT_PORT


def test_concurrent_live_jobs_get_different_panel_ports():
    """Two viewers at once must not fight over one port."""
    from rocklabel.dashboard.server import _free_panel_port

    assert _free_panel_port(set()) == spec.PANEL_DEFAULT_PORT
    assert _free_panel_port({spec.PANEL_DEFAULT_PORT}) == spec.PANEL_DEFAULT_PORT + 1
    assert _free_panel_port({spec.PANEL_DEFAULT_PORT,
                             spec.PANEL_DEFAULT_PORT + 1}) == spec.PANEL_DEFAULT_PORT + 2


def test_panel_url_is_latched_from_the_childs_own_announcement(tmp_path):
    """The dashboard embeds the URL the process says it bound, not one it
    assembled — and only once the process has said it, which is the readiness
    signal that stops the frame pointing at a dead port."""
    job = jobs_mod.Job(id="j1", command_id="live", title="Live view", argv=[],
                       cwd=str(tmp_path), log_path=str(tmp_path / "j1.log"),
                       panel_port=8770)
    assert job.summary()["panel_url"] is None

    job._emit("[rocklabel] live model: pointnet (threshold 0.74; ...)")
    assert job.panel_url is None, "an unrelated line must not be read as a URL"

    job._emit("[rocklabel] control panel: http://localhost:8770/")
    assert job.summary()["panel_url"] == "http://localhost:8770/"

    job._emit("[rocklabel] control panel: http://localhost:9999/")
    assert job.panel_url == "http://localhost:8770/", "the first announcement wins"


def test_panel_url_survives_interleaved_output(tmp_path):
    """stdout and stderr are merged, so Flask's banner regularly lands *inside*
    the announcement line. Observed in a real two-job run, where the URL came
    out as 'http://localhost:8771/ * Serving Flask app ...'."""
    job = jobs_mod.Job(id="j1", command_id="live", title="Live view", argv=[],
                       cwd=str(tmp_path), log_path=str(tmp_path / "j1.log"),
                       panel_port=8771)
    job._emit("[rocklabel] control panel: http://localhost:8771/ * Serving Flask "
              "app 'rocklabel.live.webui.server'")
    assert job.panel_url == "http://localhost:8771/"


def test_a_job_with_no_panel_never_grows_a_url(tmp_path):
    job = jobs_mod.Job(id="j1", command_id="inspect", title="Inspect", argv=[],
                       cwd=str(tmp_path), log_path=str(tmp_path / "j1.log"))
    job._emit("[rocklabel] control panel: http://localhost:8770/")
    assert job.panel_url is None


def test_presets_only_reference_real_params():
    for cmd in spec.COMMANDS:
        names = {p.name for p in cmd.params}
        for preset in cmd.presets:
            assert set(preset.values) <= names, f"{cmd.id}: {preset.name}"


def test_every_command_that_replays_a_recording_offers_levelling():
    """All three must be givable the same answer.

    Rock centers are stored in world coordinates, so a form that let you level
    while labelling but not while generating would misplace every one of them.
    """
    for cid in ("live", "label", "driftcheck", "generate"):
        names = {p.name for p in spec.COMMANDS_BY_ID[cid].params}
        assert {"level", "mount_roll", "mount_pitch"} <= names, cid


def test_levelling_is_left_to_the_config_when_the_form_is_blank():
    argv = spec.build_argv(spec.COMMANDS_BY_ID["label"], {"mcap": "a.mcap"})
    assert "--level" not in argv


def test_a_manual_mount_angle_reaches_the_cli_intact():
    argv = spec.build_argv(spec.COMMANDS_BY_ID["label"], {
        "mcap": "a.mcap", "level": "manual", "mount_roll": -0.64, "mount_pitch": 39.25,
    })
    from rocklabel.cli import build_parser

    args = build_parser().parse_args(argv[1:])
    assert (args.level, args.mount_roll, args.mount_pitch) == ("manual", -0.64, 39.25)


# --------------------------------------------------------------------------- #
# inventory
# --------------------------------------------------------------------------- #
@pytest.fixture
def project(tmp_path):
    """A miniature project tree with one of everything."""
    (tmp_path / "recordings").mkdir()
    (tmp_path / "recordings" / "run1.mcap").write_bytes(b"not really an mcap")
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "run1.labels.json").write_text(json.dumps({
        "schema_version": 2, "run_id": "run1", "mcap_file": "run1.mcap",
        "created": "2026-01-01T00:00:00Z", "intensity_available": True,
        "rocks": [{"id": 1, "shape": "sphere"}, {"id": 2, "shape": "box"}],
    }))
    ds = tmp_path / "datasets" / "full-sweep" / "d1"
    ds.mkdir(parents=True)
    (ds / "manifest.json").write_text(json.dumps({
        "config_hash": "abc123def456789", "generated": "2026-01-02T00:00:00Z",
        "profile": "full-sweep",
        "config": {"generator": {"frame_stride": 5}},
        "runs": {"run1": {"run_id": "run1", "frames_kept": 100, "point_samples": 500,
                          "bev_frames": 100, "rock_count": 2,
                          "sample_labels": {"rock": 120, "clear": 380}}},
    }))
    run = tmp_path / "training" / "experiments" / "compare" / "pointnet_loro_run1"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(
        {"model": "pointnet", "test_run": "run1", "train_runs": ["run2"], "epochs": 30}))
    (run / "test_metrics.json").write_text(json.dumps(
        {"f1": 0.87, "precision": 0.92, "recall": 0.83, "pr_auc": 0.96,
         "threshold": 0.74, "tp": 1, "fp": 2, "fn": 3, "tn": 4, "n": 10}))
    (run / "best.pt").write_bytes(b"weights")
    (run / "history.csv").write_text("epoch,train_loss,val_loss\n0,0.5,0.4\n1,0.3,0.3\n")
    cache = tmp_path / "training" / "caches" / "full-sweep"
    cache.mkdir(parents=True)
    (cache / "meta.json").write_text(json.dumps({"runs": {"run1": {}, "run2": {}}}))
    return tmp_path


def test_a_run_and_its_re_solved_copy_group_together(tmp_path):
    """The Data view lists one card per capture, so raw/ and reslam/ copies of
    the same run must land in one collection under one run name."""
    raw = tmp_path / "recordings" / "volleyball" / "raw"
    slam = tmp_path / "recordings" / "volleyball" / "reslam"
    raw.mkdir(parents=True)
    slam.mkdir(parents=True)
    (raw / "VolleyBallTest9.mcap").write_bytes(b"x")
    (slam / "VolleyBallTest9.reslam.mcap").write_bytes(b"x")
    recs = {r["name"]: r for r in inventory.recordings(str(tmp_path))}
    assert {r["collection"] for r in recs.values()} == {"volleyball"}
    assert {r["run"] for r in recs.values()} == {"VolleyBallTest9"}
    assert recs["VolleyBallTest9.mcap"]["variant"] == "raw"
    assert recs["VolleyBallTest9.reslam.mcap"]["variant"] == "reslam"


@pytest.mark.parametrize("stem, run, variant", [
    ("VolleyBallTest9", "VolleyBallTest9", "raw"),
    ("VolleyBallTest9.reslam", "VolleyBallTest9", "reslam"),
    ("lance_0.lidar.noselfhits", "lance_0", "lidar+noselfhits"),
    # A dot that is not a known suffix is part of the run's own name.
    ("run.v2", "run.v2", "raw"),
])
def test_variant_suffixes_split_off_the_run_name(stem, run, variant):
    assert inventory._split_variant(stem) == (run, variant)


@pytest.mark.parametrize("group, collection", [
    ("volleyball/raw", "volleyball"),
    ("volleyball/reslam", "volleyball"),
    ("archive/comforter", "archive/comforter"),
    ("", ""),
])
def test_variant_folders_do_not_start_a_collection_of_their_own(group, collection):
    assert inventory._collection_of(group) == collection


def test_snapshot_links_recordings_to_their_labels(project):
    snap = inventory.snapshot(str(project))
    assert snap["totals"]["recordings"] == 1
    assert snap["totals"]["recordings_labeled"] == 1
    assert snap["totals"]["rocks"] == 2
    assert snap["recordings"][0]["labels"] == os.path.join("labels", "run1.labels.json")


def test_snapshot_summarizes_datasets_and_the_cache(project):
    snap = inventory.snapshot(str(project))
    assert snap["totals"]["samples"] == 500
    assert snap["totals"]["rock_samples"] == 120
    assert snap["datasets"][0]["config_hash"] == "abc123def456"  # truncated for display
    assert [r["name"] for r in snap["cache_runs"]] == ["run1", "run2"]


def test_a_retired_experiment_contributes_to_nothing(project):
    """The fixture's only trained run lives under "compare", which is retired:
    it was trained against a population nothing current matches, so its scores
    would only make the headline describe work nobody looks at. It must be
    absent from the totals and from the picker alike, not absent from one and
    quietly inflating the other."""
    snap = inventory.snapshot(str(project))
    assert snap["totals"]["runs_complete"] == 0
    assert snap["totals"]["best_f1"] == 0.0
    assert snap["checkpoints"] == []


def test_a_live_run_is_counted_and_offered(project):
    """The other half of the retirement test: an ordinary sweep fold does
    reach the totals, the picker and the run list."""
    _ablate_fold(project, "stray", "cls-stray", "run1", 0.83)
    snap = inventory.snapshot(str(project))
    assert snap["totals"]["runs_complete"] == 1
    assert [c["fold"] for c in snap["checkpoints"]] == ["run1"]
    assert snap["runs"][0]["metrics"]["pr_auc"] == pytest.approx(0.83)


def test_the_resume_point_is_not_offered_at_all(project):
    """last.pt carries optimizer state but no config, generator settings or
    threshold, so loading one raises. It used to be listed greyed out, which
    doubled the length of every picker with entries nobody can choose."""
    d = _ablate_fold(project, "stray", "cls-base", "run1", 0.9)
    (d / "last.pt").write_bytes(b"x")
    cks = inventory.snapshot(str(project))["checkpoints"]
    assert [os.path.basename(c["path"]) for c in cks] == ["best.pt"]
    assert not any(c["disabled"] for c in cks)


def test_a_fold_still_training_offers_nothing_yet(project):
    """Only a resume point on disk means the fold has not produced anything
    loadable, so the picker stays quiet about it — the training panel is what
    reports work in flight."""
    d = project / "training" / "experiments" / "stray" / "cls-base" / "loro_run7"
    d.mkdir(parents=True)
    (d / "last.pt").write_bytes(b"x")
    assert inventory.checkpoints(str(project)) == []


def test_a_folder_without_a_manifest_is_not_listed_as_a_dataset(project):
    """What makes a folder a dataset is its manifest, not where it sits.

    Datasets live under datasets/<profile>/ now, so the top level holds profile
    folders. Treating every folder as a dataset would list "full-sweep" itself
    as one and put it in every picker.
    """
    (project / "datasets" / "junk").mkdir()
    snap = inventory.snapshot(str(project))
    assert [d["name"] for d in snap["datasets"]] == ["full-sweep/d1"]
    assert snap["datasets"][0]["profile"] == "full-sweep"


DS1 = os.path.join("datasets", "full-sweep", "d1")
MCAP1 = os.path.join("recordings", "run1.mcap")
LABELS1 = os.path.join("labels", "run1.labels.json")


def test_rename_dataset_moves_the_folder_and_leaves_its_contents_alone(project):
    entry = inventory.rename(str(project), DS1, "gravel")
    assert entry["name"] == "gravel"
    assert entry["path"] == os.path.join("datasets", "full-sweep", "gravel")
    assert (project / "datasets" / "full-sweep" / "gravel" / "manifest.json").exists()
    assert not (project / "datasets" / "full-sweep" / "d1").exists()
    snap = inventory.snapshot(str(project))
    assert [d["name"] for d in snap["datasets"]] == ["full-sweep/gravel"]
    assert snap["totals"]["samples"] == 500  # the manifest is untouched


@pytest.mark.parametrize("bad", ["../escaped", "sub/dir", ".hidden", "", "no spaces"])
def test_rename_refuses_a_name_that_is_not_a_plain_filename(project, bad):
    for rel in (DS1, MCAP1, LABELS1):
        with pytest.raises(ValueError):
            inventory.rename(str(project), rel, bad)
    assert (project / "datasets" / "full-sweep" / "d1").is_dir()
    assert (project / "recordings" / "run1.mcap").is_file()


def test_rename_refuses_to_clobber_an_existing_name(project):
    (project / "datasets" / "full-sweep" / "d2").mkdir()
    (project / "recordings" / "run2.mcap").write_bytes(b"x")
    with pytest.raises(ValueError, match="already exists"):
        inventory.rename(str(project), DS1, "d2")
    with pytest.raises(ValueError, match="already exists"):
        inventory.rename(str(project), MCAP1, "run2")
    assert (project / "datasets" / "full-sweep" / "d1" / "manifest.json").exists()
    assert (project / "recordings" / "run1.mcap").is_file()


def test_rename_only_touches_the_three_project_folders(project):
    """`datasets/` itself, a training run, and a config file are not renameable."""
    (project / "config.yaml").write_text("topics: {}\n")
    for rel in ("labels", "datasets", "config.yaml",
                os.path.join("training", "runs", "pointnet_loro_run1")):
        with pytest.raises((ValueError, FileNotFoundError)):
            inventory.rename(str(project), rel, "whatever")
    assert (project / "labels").is_dir()


def test_renaming_a_recording_carries_its_labels_and_retags_them(project):
    entry = inventory.rename(str(project), MCAP1, "backroom")
    assert entry["path"] == os.path.join("recordings", "backroom.mcap")
    assert sorted(entry["renamed"]) == [os.path.join("labels", "backroom.labels.json"),
                                        os.path.join("recordings", "backroom.mcap")]
    assert not (project / "labels" / "run1.labels.json").exists()
    data = json.loads((project / "labels" / "backroom.labels.json").read_text())
    # Exactly what the next `label` session would have written for this stem.
    assert data["run_id"] == "backroom" and data["mcap_file"] == "backroom.mcap"
    assert len(data["rocks"]) == 2 and data["schema_version"] == 2  # nothing else lost
    snap = inventory.snapshot(str(project))
    assert snap["recordings"][0]["labels"] == os.path.join("labels", "backroom.labels.json")
    assert snap["totals"]["recordings_labeled"] == 1


def test_renaming_a_label_file_carries_its_recording_too(project):
    """Reached from the other tab, it is the same rename of the same run."""
    entry = inventory.rename(str(project), LABELS1, "backroom")
    assert entry["path"] == os.path.join("labels", "backroom.labels.json")
    assert (project / "recordings" / "backroom.mcap").is_file()
    assert len(entry["renamed"]) == 2


def test_renaming_a_recording_without_labels_moves_only_the_recording(project):
    (project / "labels" / "run1.labels.json").unlink()
    entry = inventory.rename(str(project), MCAP1, "backroom")
    assert entry["renamed"] == [os.path.join("recordings", "backroom.mcap")]


def test_renaming_labels_whose_recording_is_gone_keeps_the_old_mcap_file(project):
    """A `mcap_file` naming a recording that is not here would be a worse lie."""
    (project / "recordings" / "run1.mcap").unlink()
    inventory.rename(str(project), LABELS1, "backroom")
    data = json.loads((project / "labels" / "backroom.labels.json").read_text())
    assert data["run_id"] == "backroom" and data["mcap_file"] == "run1.mcap"


def test_rename_reports_the_whole_group_so_a_busy_check_can_cover_it(project):
    assert sorted(inventory.rename_targets(str(project), MCAP1)) == [
        str(project / "labels" / "run1.labels.json"),
        str(project / "recordings" / "run1.mcap"),
    ]


def test_delete_removes_a_dataset_folder_and_reports_what_it_freed(project):
    before = inventory.snapshot(str(project))["totals"]["datasets_bytes"]
    out = inventory.delete(str(project), DS1)
    assert out["kind"] == "dataset" and out["freed"] == before and out["files"] == 1
    assert not (project / "datasets" / "d1").exists()
    assert inventory.snapshot(str(project))["totals"]["datasets"] == 0


def test_delete_takes_only_what_it_was_asked_for(project):
    """Unlike rename, delete never takes the rest of the run with it."""
    inventory.delete(str(project), MCAP1)
    assert not (project / "recordings" / "run1.mcap").exists()
    assert (project / "labels" / "run1.labels.json").is_file()
    inventory.delete(str(project), LABELS1)
    assert not (project / "labels" / "run1.labels.json").exists()


def test_delete_refuses_anything_outside_the_three_project_folders(project):
    (project / "config.yaml").write_text("topics: {}\n")
    for rel in ("datasets", "config.yaml", os.path.join("training", "cache", "meta.json")):
        with pytest.raises((ValueError, FileNotFoundError)):
            inventory.delete(str(project), rel)
    assert (project / "config.yaml").is_file()
    assert (project / "training" / "caches" / "full-sweep" / "meta.json").is_file()


def test_delete_unlinks_a_symlinked_dataset_without_following_it(project, tmp_path):
    """rmtree through a link would empty a folder outside the project."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keepme").write_text("precious")
    (outside / "manifest.json").write_text("{}")   # what makes it a dataset
    (project / "datasets" / "full-sweep" / "linked").symlink_to(
        outside, target_is_directory=True)
    inventory.delete(str(project),
                     os.path.join("datasets", "full-sweep", "linked"))
    assert not (project / "datasets" / "full-sweep" / "linked").exists()
    assert (outside / "keepme").read_text() == "precious"


def test_recording_info_refuses_to_escape_the_project(project):
    with pytest.raises((ValueError, FileNotFoundError)):
        inventory.recording_info(str(project), "../../../etc/passwd")


def test_recording_info_reports_an_unreadable_file_instead_of_raising(project):
    info = inventory.recording_info(str(project), "recordings/run1.mcap")
    assert info["ok"] is False and info["error"]
    assert "Trim" in info["hint"]  # points at the tool that salvages it


# --------------------------------------------------------------------------- #
# jobs
# --------------------------------------------------------------------------- #
def _wait(job, timeout=15.0):
    deadline = time.time() + timeout
    while job.status == "running" and time.time() < deadline:
        time.sleep(0.05)
    return job


def test_job_captures_output_and_exit_code(tmp_path):
    jm = JobManager(str(tmp_path))
    job = _wait(jm.launch(["echo", "hello world"], command_id="t", title="echo"))
    assert job.status == "ok" and job.returncode == 0
    assert any("hello world" in line for line in job.lines)
    assert os.path.exists(job.log_path)


def test_job_merges_stderr_and_marks_failure(tmp_path):
    jm = JobManager(str(tmp_path))
    job = _wait(jm.launch(["sh", "-c", "echo oops >&2; exit 3"],
                          command_id="t", title="fail"))
    assert job.status == "failed" and job.returncode == 3
    assert any("oops" in line for line in job.lines)


def test_job_tail_is_a_cursor_not_a_full_replay(tmp_path):
    jm = JobManager(str(tmp_path))
    job = _wait(jm.launch(["sh", "-c", "echo a; echo b"], command_id="t", title="t"))
    first = job.tail(0)
    assert first["cursor"] > 0
    again = job.tail(first["cursor"])
    assert again["lines"] == [] and again["cursor"] == first["cursor"]


def test_stop_kills_a_running_job(tmp_path):
    jm = JobManager(str(tmp_path))
    job = jm.launch(["sleep", "60"], command_id="t", title="sleep")
    time.sleep(0.4)
    assert job.stop() is True
    _wait(job)
    assert job.status == "stopped"


def test_rerun_replays_the_same_command_as_a_separate_job(tmp_path):
    jm = JobManager(str(tmp_path))
    first = _wait(jm.launch(["echo", "again"], command_id="t", title="echo",
                            display="rocklabel echo again"))
    second = _wait(jm.rerun(first))
    assert second.id != first.id and second.log_path != first.log_path
    assert second.argv == first.argv
    # The short spelling survives, so the history does not sprout absolute paths.
    assert second.command_line == first.command_line == "rocklabel echo again"
    assert second.status == "ok" and any("again" in line for line in second.lines)


def test_history_survives_a_restart(tmp_path):
    first = JobManager(str(tmp_path))
    job = _wait(first.launch(["echo", "remember me"], command_id="t", title="Echo",
                             display="rocklabel echo"))
    assert os.path.exists(os.path.join(str(tmp_path), ".dashboard", "jobs.json"))

    # A brand new manager, as if the dashboard had been closed and reopened.
    second = JobManager(str(tmp_path))
    back = second.get(job.id)
    assert back is not None and back.restored is True
    assert back.status == "ok" and back.returncode == 0
    assert back.command_line == "rocklabel echo"
    assert [j["id"] for j in second.list()] == [job.id]


def test_a_restored_job_reads_its_output_back_from_its_log(tmp_path):
    first = JobManager(str(tmp_path))
    job = _wait(first.launch(["sh", "-c", "echo one; echo two"],
                             command_id="t", title="t"))
    back = JobManager(str(tmp_path)).get(job.id)
    tail = back.tail(0)
    assert any("one" in line for line in tail["lines"])
    assert any("two" in line for line in tail["lines"])
    # The log file stops where the process did; the ending is added back.
    assert "exited with code 0" in tail["lines"][-1]
    assert tail["cursor"] == len(tail["lines"])
    assert back.tail(tail["cursor"])["lines"] == []


def test_a_restored_job_does_not_reuse_an_old_job_number(tmp_path):
    first = JobManager(str(tmp_path))
    old = _wait(first.launch(["echo", "old"], command_id="t", title="t"))
    fresh = _wait(JobManager(str(tmp_path)).launch(["echo", "new"],
                                                   command_id="t", title="t"))
    assert fresh.id != old.id and fresh.log_path != old.log_path
    assert "old" in open(old.log_path).read()


def test_a_job_still_running_at_shutdown_is_remembered_as_interrupted(tmp_path):
    jm = JobManager(str(tmp_path))
    job = _wait(jm.launch(["echo", "hi"], command_id="t", title="Echo"))
    # The record a dashboard killed outright leaves behind: still marked
    # running, pointing at a process id that is long gone.
    history = tmp_path / ".dashboard" / "jobs.json"
    data = json.loads(history.read_text())
    data["jobs"][0] |= {"status": "running", "finished": None,
                        "returncode": None, "pid": 999999}
    history.write_text(json.dumps(data))

    back = JobManager(str(tmp_path)).get(job.id)
    assert back.status == "interrupted"
    # That process id is not this job any more, so it must not claim to be live.
    assert back.orphan is False and back.alive is False
    assert "dashboard closed" in back.tail(0)["lines"][-1]


def test_a_job_that_outlived_the_dashboard_is_still_stoppable(tmp_path):
    jm = JobManager(str(tmp_path))
    job = jm.launch(["sleep", "60"], command_id="t", title="sleep")
    time.sleep(0.3)

    # The history still says "running", because the job is: this is what a
    # second dashboard opening on the same project sees.
    back = JobManager(str(tmp_path)).get(job.id)
    assert back.status == "interrupted"
    assert back.orphan is True and back.alive is True
    assert back.stop() is True and back.status == "stopped"
    _wait(job)
    assert jobs_mod._still_running(back.pid, back.argv) is False


def test_a_corrupt_history_file_does_not_stop_the_dashboard(tmp_path):
    JobManager(str(tmp_path))        # creates .dashboard/
    (tmp_path / ".dashboard" / "jobs.json").write_text("{not json at all")
    jm = JobManager(str(tmp_path))
    assert jm.list() == []
    assert _wait(jm.launch(["echo", "fine"], command_id="t", title="t")).status == "ok"


def test_a_missing_binary_fails_the_job_rather_than_the_server(tmp_path):
    jm = JobManager(str(tmp_path))
    job = jm.launch(["definitely-not-a-real-binary-xyz"], command_id="t", title="x")
    assert job.status == "failed"
    assert any("could not start" in line for line in job.lines)


# --------------------------------------------------------------------------- #
# HTTP API
# --------------------------------------------------------------------------- #
@pytest.fixture
def client(project):
    from rocklabel.dashboard.server import create_app

    app = create_app(str(project))
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_index_renders(client):
    res = client.get("/")
    assert res.status_code == 200 and b"rocklabel" in res.data


def test_catalog_endpoint_serves_the_shape_the_page_destructures(client):
    body = client.get("/api/catalog").get_json()
    assert {"stages", "commands", "version", "root", "sensor"} <= set(body)
    assert body["sensor"]["port"] > 0
    cmd = body["commands"][0]
    assert {"id", "title", "cli", "params", "stage", "what", "why"} <= set(cmd)


def test_state_endpoint_carries_inventory_machine_and_jobs(client):
    body = client.get("/api/state").get_json()
    assert {"inventory", "machine", "jobs"} <= set(body)
    assert body["inventory"]["totals"]["recordings"] == 1


def test_preview_returns_the_command_line_without_running_anything(client):
    body = client.post("/api/preview", json={
        "command_id": "generate",
        "values": {"mcap": "recordings/run1.mcap", "out": "datasets/new",
                   "profile": "full-sweep"},
    }).get_json()
    assert body["command_line"] == ("rocklabel generate recordings/run1.mcap "
                                    "--profile full-sweep --out datasets/new")
    assert body["error"] == ""
    assert client.get("/api/jobs").get_json()["jobs"] == []


def test_preview_reports_a_missing_required_value_instead_of_500(client):
    body = client.post("/api/preview", json={"command_id": "generate", "values": {}}).get_json()
    assert body["error"] and not body["command_line"]


def test_run_launches_a_job_and_shows_the_short_command_line(client):
    body = client.post("/api/run", json={"command_id": "inspect",
                                         "values": {"mcap": "recordings/run1.mcap"}})
    job = body.get_json()["job"]
    # argv[0] is resolved to a real executable, but the display stays typeable.
    assert job["command_line"].startswith("rocklabel inspect")
    tail = client.get(f"/api/jobs/{job['id']}?since=0").get_json()
    assert "lines" in tail and "cursor" in tail


def test_rerun_endpoint_launches_the_same_command_line_again(client):
    """The Rerun button on a past job: same command, new job, new log."""
    jm = client.application.config["JOBS"]
    first = client.post("/api/run", json={"command_id": "inspect",
                                          "values": {"mcap": "recordings/run1.mcap"}}
                        ).get_json()["job"]
    _wait(jm.get(first["id"]))
    again = client.post(f"/api/jobs/{first['id']}/rerun").get_json()["job"]
    assert again["id"] != first["id"]
    assert again["command_id"] == first["command_id"]
    assert again["command_line"] == first["command_line"]
    _wait(jm.get(again["id"]))
    assert {j["id"] for j in client.get("/api/jobs").get_json()["jobs"]} == \
        {first["id"], again["id"]}


def test_rerun_refuses_while_the_job_is_still_running(client):
    """Two copies of a `live` would fight over the sensor port; stop it first."""
    jm = client.application.config["JOBS"]
    job = jm.launch([sys.executable, "-c", "import time; time.sleep(30)"],
                    command_id="live", title="Live view")
    try:
        res = client.post(f"/api/jobs/{job.id}/rerun")
        assert res.status_code == 409
        assert "still running" in res.get_json()["error"]
        assert len(jm.list()) == 1
    finally:
        job.stop()


def test_rerun_endpoint_404s_on_a_job_it_never_ran(client):
    assert client.post("/api/jobs/j9999/rerun").status_code == 404


def test_run_rejects_an_unknown_command(client):
    assert client.post("/api/run", json={"command_id": "rm-rf"}).status_code == 400


def test_rename_endpoint_renames_and_the_next_state_shows_the_new_name(client):
    body = client.post("/api/rename",
                       json={"path": "datasets/full-sweep/d1", "name": "gravel"}).get_json()
    assert body["path"] == os.path.join("datasets", "full-sweep", "gravel")
    state = client.get("/api/state").get_json()
    assert [d["name"] for d in state["inventory"]["datasets"]] == ["full-sweep/gravel"]


def test_rename_endpoint_moves_a_recording_and_its_labels_together(client):
    body = client.post("/api/rename",
                       json={"path": "recordings/run1.mcap", "name": "backroom"}).get_json()
    assert len(body["renamed"]) == 2
    inv = client.get("/api/state").get_json()["inventory"]
    assert inv["recordings"][0]["name"] == "backroom.mcap"
    assert inv["labels"][0]["run_id"] == "backroom"
    assert inv["totals"]["recordings_labeled"] == 1  # still linked


def test_rename_endpoint_reports_a_bad_name_as_400_not_500(client):
    res = client.post("/api/rename", json={"path": "datasets/full-sweep/d1", "name": "a/b"})
    assert res.status_code == 400 and "name must" in res.get_json()["error"]


def test_rename_endpoint_refuses_a_path_outside_the_project(client):
    res = client.post("/api/rename", json={"path": "../../etc", "name": "pwned"})
    assert res.status_code in (403, 404)


def test_rename_endpoint_refuses_while_a_job_holds_the_dataset(client):
    """A rename under a running `generate` would fail that job halfway."""
    jm = client.application.config["JOBS"]
    job = jm.launch([sys.executable, "-c", "import time; time.sleep(30)",
                     "--out", "datasets/full-sweep/d1"], command_id="generate", title="Generate")
    try:
        res = client.post("/api/rename", json={"path": "datasets/full-sweep/d1", "name": "gravel"})
        assert res.status_code == 409
        assert "in use by a running job" in res.get_json()["error"]
    finally:
        job.stop()
    assert client.get("/api/state").get_json()["inventory"]["datasets"][0]["name"] == "full-sweep/d1"


def test_rename_endpoint_refuses_when_a_job_holds_the_labels_of_the_recording(client):
    """The busy check covers the whole group a rename would move, not just the
    file that was clicked."""
    jm = client.application.config["JOBS"]
    job = jm.launch([sys.executable, "-c", "import time; time.sleep(30)",
                     "--labels", "labels/run1.labels.json"],
                    command_id="generate", title="Generate")
    try:
        res = client.post("/api/rename",
                          json={"path": "recordings/run1.mcap", "name": "backroom"})
        assert res.status_code == 409
    finally:
        job.stop()
    assert (client.get("/api/state").get_json()["inventory"]["recordings"][0]["name"]
            == "run1.mcap")


def test_delete_endpoint_removes_the_file_and_reports_the_space(client, project):
    res = client.post("/api/delete", json={"path": "recordings/run1.mcap"})
    assert res.status_code == 200 and res.get_json()["freed"] > 0
    assert not (project / "recordings" / "run1.mcap").exists()
    inv = client.get("/api/state").get_json()["inventory"]
    assert inv["totals"]["recordings"] == 0
    assert inv["totals"]["labels"] == 1  # the labels were not collateral


def test_delete_endpoint_refuses_a_path_it_does_not_own(client, project):
    res = client.post("/api/delete",
                      json={"path": "training/caches/full-sweep/meta.json"})
    assert res.status_code == 400
    assert (project / "training" / "caches" / "full-sweep" / "meta.json").is_file()


def test_delete_endpoint_refuses_while_a_job_holds_the_path(client, project):
    jm = client.application.config["JOBS"]
    job = jm.launch([sys.executable, "-c", "import time; time.sleep(30)",
                     "recordings/run1.mcap"], command_id="label", title="Label")
    try:
        res = client.post("/api/delete", json={"path": "recordings/run1.mcap"})
        assert res.status_code == 409
    finally:
        job.stop()
    assert (project / "recordings" / "run1.mcap").is_file()


def test_figure_endpoint_refuses_paths_outside_the_project(client):
    assert client.get("/api/figure?path=../../etc/passwd").status_code in (403, 404)


def test_figure_endpoint_refuses_non_png(client, project):
    assert client.get("/api/figure?path=config.yaml").status_code in (403, 404)


# --------------------------------------------------------------------------- #
# ablation sweeps
# --------------------------------------------------------------------------- #
def _ablate_fold(root, suite, arm, fold, pr_auc=None):
    d = root / "training" / "experiments" / suite / arm / f"loro_{fold}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "arm.json").write_text(json.dumps({"arm": arm, "label": arm, "model": "pointnet",
                                            "features": ["dx", "dy", "dz"]}))
    (d / "best.pt").write_bytes(b"weights")
    if pr_auc is not None:
        (d / "test_metrics.json").write_text(json.dumps(
            {"test_run": fold, "pr_auc": pr_auc, "f1": 0.5}))
    return d


def test_ablation_progress_counts_the_whole_declared_matrix(project):
    """Half an hour into an overnight sweep the denominator must be the full
    matrix, not the two arms that happen to have folders yet."""
    from rocklabel.train.ablate import SUITES

    _ablate_fold(project, "reflectivity", "pointnet-geom", "run1", 0.8)
    _ablate_fold(project, "reflectivity", "pointnet-geom", "run2")  # started, unfinished

    suites = inventory.ablations(str(project))
    assert len(suites) == 1
    s = suites[0]
    n_arms = len(SUITES["reflectivity"]["arms"])
    assert len(s["arms"]) == n_arms, "arms that have not started must still be listed"
    assert s["folds"] == 2                     # from the cache, not from disk
    assert s["runs_total"] == n_arms * 2
    assert s["runs_done"] == 1                 # only the evaluated fold counts
    done = {a["name"]: a["folds_done"] for a in s["arms"]}
    assert done["pointnet-geom"] == 1 and done["pointnet2-refl"] == 0


def test_ablation_arms_report_their_average_score(project):
    _ablate_fold(project, "reflectivity", "pointnet-refl", "run1", 0.60)
    _ablate_fold(project, "reflectivity", "pointnet-refl", "run2", 0.80)
    arms = {a["name"]: a for a in inventory.ablations(str(project))[0]["arms"]}
    assert arms["pointnet-refl"]["pr_auc"] == pytest.approx(0.70)
    assert arms["pointnet-geom"]["pr_auc"] is None


def test_ablation_checkpoints_join_the_picker_under_their_arm(project):
    """A sweep arm is offered under its plain-English name, not its directory."""
    from rocklabel.train import catalog

    _ablate_fold(project, "stray", "cls-base", "run1", 0.8)
    cks = inventory.checkpoints(str(project))
    arm = next(c for c in cks if c["experiment"] == "stray")
    assert arm["group"] == catalog.title("stray", "cls-base") != "stray · cls-base"
    assert arm["fold"] == "run1"
    assert arm["verdict"] == catalog.note("stray", "cls-base")
    assert arm["path"].endswith(os.path.join("loro_run1", "best.pt"))


def test_a_settled_question_is_archived_rather_than_offered(project):
    """Settings that answer a closed question stay reachable, behind the same
    toggle as superseded runs, instead of filling a picker nobody can read."""
    _ablate_fold(project, "fullsweep", "pointnet-geom", "run1", 0.8)
    ck = next(c for c in inventory.checkpoints(str(project))
              if c["experiment"] == "fullsweep")
    assert ck["status"] == "settled"
    assert ck["archived"] is True and ck["group"].endswith("· archived")
    assert ck["best_of_experiment"] is False


def test_snapshot_exposes_ablation_totals(project):
    _ablate_fold(project, "reflectivity", "pointnet-geom", "run1", 0.8)
    t = inventory.snapshot(str(project))["totals"]
    assert t["ablation_runs_done"] == 1
    assert t["ablation_runs_total"] > 1


def test_figures_are_tagged_with_the_report_that_wrote_them(project):
    for rel, name in [("training/reports/compare", "comparison.png"),
                      ("training/reports/reflect", "brightness_drift.png"),
                      ("training/reports/reflectivity", "paired_deltas.png")]:
        d = project / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(b"\x89PNG")
    groups = {f["name"]: f["group"] for f in inventory.result_figures(str(project))}
    assert groups["comparison.png"] == "Model comparison"
    assert groups["brightness_drift.png"] == "Reflectivity check"
    assert groups["paired_deltas.png"] == "Experiment · reflectivity"
    assert all(f["blurb"] for f in inventory.result_figures(str(project)))


def test_a_project_with_no_sweep_reports_no_suites(project):
    assert inventory.ablations(str(project)) == []
    assert inventory.snapshot(str(project))["totals"]["ablation_runs_done"] == 0


def test_ablate_and_reflect_are_in_the_catalog():
    for cid in ("train-ablate", "train-reflect"):
        assert cid in spec.COMMANDS_BY_ID, f"{cid} missing from the dashboard catalog"
    ablate = spec.COMMANDS_BY_ID["train-ablate"]
    assert ablate.long_running, "a 100-training sweep is not an instant command"
    suite = next(p for p in ablate.params if p.name == "suite")
    from rocklabel.train.ablate import SUITES
    assert set(suite.choices) == set(SUITES), "the suite picker drifted from the real suites"


def test_ablate_form_builds_the_argv_the_cli_expects():
    argv = spec.build_argv(spec.COMMANDS_BY_ID["train-ablate"],
                           {"suite": "reflectivity", "arms": "pointnet-geom, pointnet-refl",
                            "report_only": True})
    assert argv[:2] == ["rocklabel-train", "ablate"]
    i = argv.index("--arms")
    assert argv[i + 1:i + 3] == ["pointnet-geom", "pointnet-refl"]
    assert "--report-only" in argv
    # It must parse for real, not just look right.
    from rocklabel.train.cli import build_parser
    build_parser().parse_args(argv[1:])


def test_the_patience_default_shown_matches_the_training_default():
    """It drifted once already: the form offered 6 long after the real default
    moved to 10, so every sweep launched from the dashboard stopped early."""
    from rocklabel.train import TRAIN_DEFAULTS

    for cid in ("train-train", "train-compare", "train-ablate"):
        p = next((p for p in spec.COMMANDS_BY_ID[cid].params if p.name == "patience"), None)
        if p is not None:
            assert p.default == TRAIN_DEFAULTS["patience"], cid


# --------------------------------------------------------------------------- #
# wired-link repair suggestion
# --------------------------------------------------------------------------- #
def _netfix_cfg():
    from rocklabel.live.config import AppConfig

    return AppConfig()


def _fake_iface(**over):
    iface = {"name": "eth9", "up": True, "carrier": True, "operstate": "up",
             "nm_state": "unmanaged", "nm_managed": False,
             "addresses": ["10.11.10.5/24", "10.11.11.8/24", "10.11.10.1/24"]}
    iface.update(over)
    return [iface]


def test_netfix_script_is_the_recipe_that_actually_revives_the_link(monkeypatch):
    """Order matters: unmanage, flush, then add — an add before the flush is
    what produces "File exists" half-states."""
    from rocklabel.dashboard import netfix

    monkeypatch.setattr(netfix, "wired_interfaces",
                        lambda: _fake_iface(nm_managed=True, addresses=[]))
    d = netfix.diagnose(_netfix_cfg(), streaming=False)
    assert d["suggested"] and d["iface"] == "eth9"
    cmds = [c["cmd"] for c in d["commands"]]
    assert cmds == [
        "sudo nmcli device set eth9 managed no",
        "sudo ip addr flush dev eth9",
        "sudo ip addr add 10.11.10.5/24 dev eth9",
        "sudo ip addr add 10.11.11.8/24 dev eth9",
        "sudo ip addr add 10.11.10.1/24 dev eth9",
        "sudo ip link set dev eth9 up",
    ]
    # Every command carries its reason into the copyable script.
    assert all(c["why"] for c in d["commands"])
    assert d["script"].count("#") == len(cmds)


def test_netfix_stays_quiet_when_the_interface_is_already_correct(monkeypatch):
    from rocklabel.dashboard import netfix

    monkeypatch.setattr(netfix, "wired_interfaces", _fake_iface)
    assert netfix.diagnose(_netfix_cfg(), streaming=False)["suggested"] is False


def test_netfix_blames_the_cable_not_the_config_when_carrier_is_down(monkeypatch):
    """`ip addr add` cannot fix an unplugged port, so it must not be offered."""
    from rocklabel.dashboard import netfix

    monkeypatch.setattr(netfix, "wired_interfaces", lambda: _fake_iface(carrier=False))
    d = netfix.diagnose(_netfix_cfg(), streaming=False)
    assert d["link_down"] is True and d["suggested"] is False
    assert any("carrier" in p for p in d["problems"])


def test_netfix_never_interrupts_a_streaming_sensor(monkeypatch):
    from rocklabel.dashboard import netfix

    monkeypatch.setattr(netfix, "wired_interfaces",
                        lambda: _fake_iface(nm_managed=True, addresses=[]))
    assert netfix.diagnose(_netfix_cfg(), streaming=True)["suggested"] is False


def test_netfix_picks_the_port_that_already_carries_a_sensor_address(monkeypatch):
    from rocklabel.dashboard import netfix

    other = dict(_fake_iface()[0], name="eth0", addresses=["192.168.1.20/24"])
    mine = dict(_fake_iface()[0], name="eth9", nm_managed=True,
                addresses=["10.11.10.5/24"])
    monkeypatch.setattr(netfix, "wired_interfaces", lambda: [other, mine])
    assert netfix.diagnose(_netfix_cfg(), streaming=False)["iface"] == "eth9"


def test_sensor_endpoint_carries_the_repair_suggestion(client):
    body = client.get("/api/sensor").get_json()
    assert {"state", "ping", "listen", "interfaces", "network_fix"} <= set(body)
    fix = body["network_fix"]
    assert set(fix) >= {"supported", "suggested", "detail"}
    if fix.get("suggested"):
        assert fix["script"] and fix["commands"]


def test_the_hidden_attribute_actually_hides():
    """`el.hidden = true` is how the page closes the drawer and drops badges.

    The browser's own `[hidden] { display: none }` loses to any author rule that
    sets `display` (`.drawer` is a flex column, `.nav-badge` an inline-flex), so
    without this override the close button silently does nothing. The node DOM
    harness has no CSS engine and cannot catch it.
    """
    from pathlib import Path

    import rocklabel.dashboard as dash

    css = (Path(dash.__file__).parent / "static" / "app.css").read_text()
    assert "[hidden] { display: none !important; }" in css


# --------------------------------------------------------------------------- #
# what is training right now
# --------------------------------------------------------------------------- #
def _live_fold(root, experiment, arm, fold, epochs, finished=False, age_s=0.0):
    """A fold directory in whatever state training would have left it in."""
    import time

    d = root / "training" / "experiments" / experiment / arm / f"loro_{fold}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(
        {"model": "pointnet", "test_run": fold, "epochs": 30}))
    (d / "best.pt").write_bytes(b"weights")
    hist = d / "history.csv"
    hist.write_text("epoch,train_loss,val_loss,val_pr_auc\n"
                    + "".join(f"{e},0.5,0.4,{0.50 + e / 100}\n" for e in range(epochs)))
    if finished:
        (d / "test_metrics.json").write_text(json.dumps(
            {"test_run": fold, "pr_auc": 0.82, "f1": 0.7}))
    if age_s:
        old = time.time() - age_s
        os.utime(hist, (old, old))
    return d


def test_training_view_reports_the_fold_in_flight_with_its_curve(project):
    """Everything the panel needs is already on disk — nothing was added to
    the training loop for it, which is what makes it work for a sweep started
    from a terminal."""
    _live_fold(project, "reflectivity", "pointnet-geom", "run1", 12, finished=True)
    _live_fold(project, "reflectivity", "pointnet-geom", "run2", 4)

    now = inventory.training_activity(str(project))
    assert [t["experiment"] for t in now] == ["reflectivity"]
    t = now[0]
    assert t["counts"]["done"] == 1 and t["counts"]["running"] == 1
    live = t["in_flight"][0]
    assert live["fold"] == "run2"
    assert live["epochs_done"] == 4 and live["epochs_planned"] == 30
    assert live["best_val_pr_auc"] == pytest.approx(0.53)
    assert [p["epoch"] for p in live["curve"]] == [0, 1, 2, 3]


def test_training_view_counts_folds_the_sweep_has_not_started_yet(project):
    """Half an hour into an overnight sweep, the folds with no folder yet are
    the bulk of the work — reading disk alone would call the sweep finished."""
    from rocklabel.train.ablate import SUITES

    _live_fold(project, "reflectivity", "pointnet-geom", "run1", 3)
    t = inventory.training_activity(str(project))[0]
    # The cache holds run1 and run2, so the matrix is arms x 2.
    assert t["folds_total"] == len(SUITES["reflectivity"]["arms"]) * 2
    assert t["counts"]["pending"] == t["folds_total"] - 1


def test_a_fold_that_stopped_writing_reads_as_stalled_not_running(project):
    _live_fold(project, "reflectivity", "pointnet-geom", "run1", 5,
               age_s=inventory.LIVE_WINDOW_S + 60)
    t = inventory.training_activity(str(project))[0]
    assert t["counts"]["stalled"] == 1 and t["counts"]["running"] == 0
    assert t["in_flight"] == []


def test_a_finished_experiment_drops_off_the_training_view(project):
    """The panel is about the present; a finished sweep belongs in the reports."""
    for fold in ("run1", "run2"):
        _live_fold(project, "seedstudy", "geom", fold, 9, finished=True)
    assert [t["experiment"] for t in inventory.training_activity(str(project))] == []


def test_snapshot_carries_the_training_view(project):
    _live_fold(project, "reflectivity", "pointnet-geom", "run2", 2)
    snap = inventory.snapshot(str(project))
    assert snap["training_now"][0]["experiment"] == "reflectivity"


# --------------------------------------------------------------------------- #
# the model picker
# --------------------------------------------------------------------------- #
def test_superseded_runs_are_marked_archived_rather_than_hidden(project):
    stale = (project / "training" / "experiments" / "stray" / "cls-base"
             / "loro_run1.superseded-20260815T104225")
    stale.mkdir(parents=True)
    (stale / "best.pt").write_bytes(b"old weights")

    cks = inventory.checkpoints(str(project))
    archived = [c for c in cks if c["archived"]]
    assert len(archived) == 1, "an archived run is still on disk and still listed"
    assert archived[0]["group"].endswith("· archived")
    # ...but it can never be the shortcut the browser pre-selects.
    assert archived[0]["best_of_experiment"] is False
    # Archives sort below everything live.
    assert cks[-1]["archived"] is True


def test_checkpoints_sort_best_first_inside_their_group(project):
    for fold, pr in (("run1", 0.40), ("run2", 0.90), ("run3", 0.65)):
        _ablate_fold(project, "stray", "cls-base", fold, pr)
    arm = [c for c in inventory.checkpoints(str(project))
           if c["arm"] == "cls-base"]
    assert [c["fold"] for c in arm] == ["run2", "run3", "run1"]
    assert arm[0]["best_of_experiment"] is True


def test_checkpoint_picker_shows_lance_score_without_replacing_volleyball_score(project):
    one = _ablate_fold(project, "stray", "cls-base", "run1", 0.90)
    two = _ablate_fold(project, "stray", "cls-base", "run2", 0.40)
    results = []
    for directory, ap in ((one, 0.35), (two, 0.75)):
        checkpoint = directory / "best.pt"
        st = checkpoint.stat()
        results.append({"checkpoint": str(checkpoint.relative_to(project)),
                        "checkpoint_size": st.st_size,
                        "checkpoint_mtime_ns": st.st_mtime_ns,
                        "pr_auc": ap, "task": "classify", "training_uses_lance": False})
    report = project / "training" / "reports" / "lance-checkpoints" / "results.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"results": results}))

    arm = [c for c in inventory.checkpoints(str(project)) if c["arm"] == "cls-base"]
    assert [c["fold"] for c in arm] == ["run2", "run1"]
    assert arm[0]["lance_pr_auc"] == 0.75
    assert arm[0]["pr_auc"] == 0.40
    assert "Lance candidate PR-AUC 0.750" in arm[0]["name"]
    assert "volleyball PR-AUC 0.400" in arm[0]["name"]


def test_a_checkpoint_names_the_recording_it_never_saw(project):
    _ablate_fold(project, "stray", "cls-stray", "run2", 0.77)
    ck = next(c for c in inventory.checkpoints(str(project)) if c["fold"] == "run2")
    assert "run2" in ck["name"] and "0.77" in ck["name"]
    assert ck["experiment"] == "stray" and ck["arm"] == "cls-stray"


# --------------------------------------------------------------------------- #
# generation profiles in the catalog
# --------------------------------------------------------------------------- #
def test_generate_offers_every_profile_with_its_explanation():
    from rocklabel.profiles import DEFAULT_PROFILE, PROFILES

    p = next(x for x in spec.COMMANDS_BY_ID["generate"].params if x.name == "profile")
    assert p.choices == list(PROFILES) and p.default == DEFAULT_PROFILE
    for name in PROFILES:
        assert PROFILES[name].title in p.help, f"{name} is offered with no explanation"


def test_the_gpu_cap_is_offered_on_every_command_that_trains():
    for cid in ("train-train", "train-compare", "train-ablate"):
        cmd = spec.COMMANDS_BY_ID[cid]
        assert any(p.arg == "--gpu-fraction" for p in cmd.params), \
            f"{cid} can be run beside another sweep and needs the cap"


def test_the_catalog_quotes_the_real_default_paths():
    """Path defaults come from the modules that own them, never retyped."""
    from rocklabel.train.ablate import DEFAULT_ROOT
    from rocklabel.train.cli import DEFAULT_CACHE

    cache = next(p for p in spec.COMMANDS_BY_ID["train-matched"].params
                 if p.name == "cache_dir")
    assert cache.default == DEFAULT_CACHE
    root = next(p for p in spec.COMMANDS_BY_ID["train-ablate"].params
                if p.name == "ablate_root")
    assert root.default == DEFAULT_ROOT


def test_the_profile_list_reaches_the_browser(project):
    names = [p["name"] for p in inventory.snapshot(str(project))["profiles"]]
    assert "full-sweep" in names and "raw-burst" in names


def test_the_segmenter_level_controls_reach_the_cli_as_three_numbers():
    """The form takes one text box per level setting and the CLI wants three
    separate values, so the two have to agree on the split."""
    from rocklabel.train.cli import build_parser

    argv = spec.build_argv(spec.COMMANDS_BY_ID["train-ablate"],
                           {"suite": "segdense", "seg_npoints": "1024, 256, 64",
                            "seg_radii": "0.1, 0.3, 0.8"})
    args = build_parser().parse_args(argv[1:])
    assert args.seg_npoints == [1024, 256, 64]
    assert args.seg_radii == [0.1, 0.3, 0.8]


def test_every_ablation_suite_names_the_cache_the_form_describes():
    """The suite picker's help promises each question trains on its own cache;
    that only holds if every suite declares one."""
    from rocklabel.train.ablate import SUITES

    suite = next(p for p in spec.COMMANDS_BY_ID["train-ablate"].params
                 if p.name == "suite")
    for name, declared in SUITES.items():
        assert declared["cache"] in suite.help, name


# --------------------------------------------------------------------------- #
# the run catalog: what each trained setting is, and whether to still show it
# --------------------------------------------------------------------------- #
def test_every_catalogued_status_is_one_the_picker_understands():
    """A typo in a status would silently make a setting visible again, which
    is the exact clutter the catalog exists to remove."""
    from rocklabel.train import catalog

    known = {"deploy", "active", "reference"} | set(catalog.HIDDEN) | set(catalog.NEVER_LISTED)
    for key, (title, state, note) in catalog.CATALOG.items():
        assert state in known, f"{key} has unknown status {state!r}"
        assert title and not title.startswith(key.split("/")[0] + " ·"), \
            f"{key} still reads as its directory name"
    assert not set(catalog.HIDDEN) & set(catalog.NEVER_LISTED)


def test_an_uncatalogued_setting_still_works():
    """A sweep started tomorrow must appear without anyone editing a table."""
    from rocklabel.train import catalog

    title, state, note = catalog.entry("brand-new", "arm-1")
    assert state == "active" and note == "" and title == "brand-new · arm-1"


def test_the_deployment_model_is_the_shortcut_not_the_top_score(project):
    """Ranking purely on score is what recommended a segmenter that finds 7
    rocks in 54: PR-AUC is rank-based and cannot see a model whose confidences
    have collapsed. A catalogued deployment model wins the star outright."""
    d = project / "training" / "experiments" / "deploy" / "cls-stray" / "trainall"
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"weights")
    (d / "config.json").write_text(json.dumps({"model": "pointnet", "test_run": ""}))

    ck = next(c for c in inventory.checkpoints(str(project))
              if c["experiment"] == "deploy")
    assert ck["status"] == "deploy"
    assert ck["best_of_experiment"] is True, "unscored, but still the one to offer"
    # A deployment fit holds nothing out, so the label must not claim it did.
    assert "held out" not in ck["name"] and "trained on everything" in ck["name"]


def test_lance_replay_form_builds_the_command_the_cli_accepts():
    """The replay card sends every model as one --checkpoint (nargs="+") and
    leaves the recording out when blank, so the CLI's competition-run default
    applies."""
    from rocklabel.cli import build_parser

    argv = spec.build_argv(spec.COMMANDS_BY_ID["lance-replay"],
                           {"checkpoint": "/a/final.pt, /b/final.pt", "rate": 2.0,
                            "open_foxglove": True, "recording": ""})
    assert argv[:2] == ["rocklabel", "lance-replay"]
    i = argv.index("--checkpoint")
    assert argv[i + 1:i + 3] == ["/a/final.pt", "/b/final.pt"]
    args = build_parser().parse_args(argv[1:])
    assert args.checkpoint == ["/a/final.pt", "/b/final.pt"]
    assert args.rate == 2.0 and args.open_foxglove
    assert args.recording.endswith("lance_raw_data_2026_05_20-12_50_53_0.mcap")


def test_map_model_picker_lists_models_trained_outside_the_project(project, tmp_path):
    """The sim campaign trains map models in lanceDataSim/simdata, not under
    training/experiments; the pickers must offer them, by absolute path."""
    own = project / "training" / "experiments" / "mapnet-v1" / "mine"
    own.mkdir(parents=True)
    (own / "final.pt").write_bytes(b"w")
    sim = tmp_path / "elsewhere" / "simdata" / "experiments"
    run = sim / "mapnet" / "final-sim"
    run.mkdir(parents=True)
    (run / "final.pt").write_bytes(b"w")
    (run / "log.csv").write_text("epoch,LANCE_cov@200\n0,0.71\n")

    models = inventory.map_models(str(project), extra_dirs=[str(sim)])
    by_name = {m["name"]: m for m in models}
    assert by_name["mine"]["path"] == os.path.join(
        "training", "experiments", "mapnet-v1", "mine", "final.pt")
    assert by_name["final-sim"]["path"] == str(run / "final.pt")
    assert by_name["final-sim"]["group"] == "sim: mapnet"
    assert "0.71" in by_name["final-sim"]["note"]
    # A missing extra folder is skipped, not an error.
    assert inventory.map_models(str(project), extra_dirs=[str(tmp_path / "nope")])


def test_lance_replay_refuses_a_recording_without_robot_topics(tmp_path):
    from rocklabel.lancereplay.cli import check_recording

    assert "no such recording" in check_recording(str(tmp_path / "missing.mcap"))
    bad = tmp_path / "junk.mcap"
    bad.write_bytes(b"not an mcap")
    assert "not a readable .mcap" in check_recording(str(bad))


def test_lance_replay_average_box_reaches_the_cli():
    from rocklabel.cli import build_parser

    argv = spec.build_argv(spec.COMMANDS_BY_ID["lance-replay"],
                           {"checkpoint": "/a/final.pt, /b/final.pt", "average": True})
    args = build_parser().parse_args(argv[1:])
    assert args.average and args.checkpoint == ["/a/final.pt", "/b/final.pt"]


def test_lance_replay_refuses_more_models_than_foxglove_shows(tmp_path, monkeypatch, capsys):
    """Five models cannot go side by side (the layout has m1..m4); averaging
    them into one is fine."""
    from rocklabel.cli import build_parser
    from rocklabel.lancereplay import cli as lr

    monkeypatch.setattr(lr, "check_recording", lambda p: None)
    monkeypatch.setattr(lr, "check_checkpoint", lambda p: None)
    execs = []
    monkeypatch.setattr(lr.os, "execv", lambda prog, argv: execs.append(argv))
    monkeypatch.setattr("rocklabel.lancereplay.layout.ensure_layout",
                        lambda ros_ws=None: "layout.json")
    five = [str(tmp_path / f"m{i}" / "final.pt") for i in range(5)]
    args = build_parser().parse_args(["lance-replay", "--checkpoint", *five])
    assert lr.run(args) == 1 and not execs
    assert "up to 4" in capsys.readouterr().err
    args = build_parser().parse_args(["lance-replay", "--checkpoint", *five, "--average"])
    lr.run(args)
    assert execs and "--average" in execs[0]
    assert execs[0][2].endswith(".mcap"), "the recording goes first, before the model list"


def test_lance_replay_rejects_an_unreadable_checkpoint(tmp_path):
    from rocklabel.lancereplay.cli import check_checkpoint

    bad = tmp_path / "final.pt"
    bad.write_bytes(b"not a checkpoint")
    assert "not a readable checkpoint" in check_checkpoint(str(bad))


def _leaves(node):
    if isinstance(node, str):
        yield node
    else:
        yield from _leaves(node["first"])
        yield from _leaves(node["second"])


def test_foxglove_layout_puts_the_rock_model_tab_first_in_the_lance_layout(tmp_path):
    from rocklabel.lancereplay import layout

    lance = {"configById": {
        "Tab!top": {"activeTabIdx": 2, "tabs": [{"title": "DASHBOARD", "layout": "Plot!a"}]},
        "Plot!a": {"paths": []}}, "globalVariables": {"g": 1}, "userNodes": {},
        "playbackConfig": {"speed": 1}, "layout": "Tab!top"}
    src = tmp_path / "src" / "foxglove_layout.json"
    src.parent.mkdir()
    src.write_text(json.dumps(lance))
    out = tmp_path / "out.json"
    layout.ensure_layout(str(tmp_path), out=str(out))
    d = json.loads(out.read_text())
    cfg = d["configById"]
    top = cfg[d["layout"]]
    assert [t["title"] for t in top["tabs"]] == ["ROCK MODEL", "DASHBOARD"]
    assert top["activeTabIdx"] == 0 and d["globalVariables"] == {"g": 1}
    sub = cfg[top["tabs"][0]["layout"]]
    assert [t["title"] for t in sub["tabs"]] == ["Replay", "Compare", "Overlay", "Stats"]
    for tab in sub["tabs"]:
        panels = list(_leaves(tab["layout"]))
        assert all(p in cfg for p in panels), tab["title"]
        kinds = {p.split("!")[0] for p in panels}
        assert {"Parameters", "CallService", "DiagnosticSummary"} <= kinds, tab["title"]
    # The Compare grid shows m1..m4, each from its own topics, cameras in step.
    compare = [cfg[p] for p in _leaves(sub["tabs"][1]["layout"]) if p.startswith("3D!")]
    assert len(compare) == 4 and all(c["scene"]["syncCamera"] for c in compare)
    for i, c in enumerate(compare, 1):
        assert c["topics"][f"/rock_model/m{i}/cells"]["colorField"] == "prob"
    speeds = [cfg[p]["requestPayload"] for p in cfg if p.startswith("CallService!")
              and cfg[p]["serviceName"] == "/rosbag2_player/set_rate"]
    assert any('"rate": 2.0' in s for s in speeds)


def test_foxglove_layout_stands_alone_without_the_lance_layout(tmp_path):
    from rocklabel.lancereplay import layout

    d = layout.build(None)
    root = d["configById"][d["layout"]]
    assert [t["title"] for t in root["tabs"]] == ["Replay", "Compare", "Overlay", "Stats"]
    assert layout.lance_layout_path(str(tmp_path)) is None


def test_lance_replay_script_parses():
    from rocklabel.lancereplay.cli import RUN_SH

    assert subprocess.run(["bash", "-n", RUN_SH]).returncode == 0
