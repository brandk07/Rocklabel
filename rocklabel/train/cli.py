"""`rocklabel-train`: cache, train, compare, plot, export, and view.

Kept separate from the base `rocklabel` CLI so the core tool never imports
torch. Typical session:

    rocklabel-train cache                 # pool every full-sweep dataset, verify
    rocklabel-train compare               # both models x every LORO fold + figures
    rocklabel-train view datasets/full-sweep/volleyball \\
        --checkpoint training/experiments/compare/pointnet2_loro_VolleyBallTest4.reslam/best.pt
    rocklabel-train export training/experiments/compare/pointnet2_loro_VolleyBallTest4.reslam/best.pt
"""

from __future__ import annotations

import argparse
import json
import os

from ..dataset.neighborhoods import FEATURES
from ..profiles import DEFAULT_PROFILE
from .models_meta import BEV_CHANNELS, MODELS, model_task
from . import TRAIN_DEFAULTS
from .ablate import (DEFAULT_REPORT_ROOT as REPORT_ROOT, DEFAULT_ROOT as ABLATE_ROOT,
                     SUITES)
from .matched import AGGREGATIONS, DEFAULT_RADIUS_M
from .phantom_modes import PHANTOM_MODES
from .data import default_datasets, run_dir_name, run_suffix

DEFAULT_ROOT = "training"

#: ``--test-run all``: hold nothing out and fit every recording in the cache.
#: A cache run can never be called this - run ids are recording stems - so the
#: sentinel cannot collide with a real fold.
TRAIN_ALL = "all"

#: Where `cache` writes and every training command reads. One cache per
#: generation profile, because a cache built from full-sweep frames and one
#: built from raw bursts hold populations that must never be pooled.
DEFAULT_CACHE = os.path.join(DEFAULT_ROOT, "caches", DEFAULT_PROFILE)

#: `compare`/`train` keep flat ``<model>_loro_<run>`` directories, so they get
#: an experiment folder of their own rather than being scattered.
DEFAULT_RUNS_ROOT = os.path.join(ABLATE_ROOT, "compare")

#: Training settings the ablation sweep passes through to every arm. An arm's
#: own overrides win over these - the arm's overrides are the thing under test.
ABLATE_PASSTHROUGH = ("epochs", "batch", "lr", "weight_decay", "patience",
                      "save_every_epoch",
                      "val_frac", "gap_frames", "gap_seconds", "augment",
                      "aug_intensity_gain", "aug_intensity_shift", "aug_thin_min",
                      "aug_ground_tilt", "aug_stray_frac", "aug_stray_reach",
                      "aug_phantom_frac", "aug_phantom_extent", "aug_phantom_mode",
                      "bev_cell", "bev_grid", "bev_width", "bev_depth",
                      "bev_channels", "pos_weight_cap",
                      "seg_npoints", "seg_radii", "seg_height_ref",
                      "dropout", "tnet", "seed", "device")


def _settings_match(run_dir: str, cfg: dict) -> bool:
    """True when run_dir was produced by exactly the settings we are asking for.

    ``compare`` skips folds that already carry a test_metrics.json, and that
    check used to run *before* anything compared configs — so a fold left over
    from an earlier dataset name or an earlier hyperparameter was kept silently
    and reported as part of the new sweep. (It happened: a PointNet fold-1 run
    held out ``ConforterTest1`` and survived the rename.) Checking here means a
    stale directory is retrained rather than trusted.
    """
    path = os.path.join(run_dir, "config.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        old = json.load(f)
    old.setdefault("features", list(FEATURES))  # predates the channel setting
    for key in ("seg_npoints", "seg_radii"):     # predates the level geometry
        old.setdefault(key, TRAIN_DEFAULTS[key])
    # Predates the height reference. A segmentation run from before it existed
    # was trained base-relative, so it must compare as "base" and be retrained
    # when the sweep now asks for "floor". A classifier run is unaffected by
    # either setting, so it takes today's default and keeps matching - otherwise
    # adding this would have invalidated every classifier fold already on disk.
    seg = model_task(old["model"]) == "segment" if old.get("model") else False
    old.setdefault("seg_height_ref", "base" if seg else TRAIN_DEFAULTS["seg_height_ref"])
    old.setdefault("seg_coord_ref", "scene")
    old.setdefault("aug_ground_tilt", 0.0 if seg else TRAIN_DEFAULTS["aug_ground_tilt"])
    # The stray-return jitter defaults to off, which is exactly what a run made
    # before it existed did, so filling it in keeps every checkpoint on disk
    # matching instead of marking them all stale.
    old.setdefault("aug_stray_frac", TRAIN_DEFAULTS["aug_stray_frac"])
    old.setdefault("aug_stray_reach", TRAIN_DEFAULTS["aug_stray_reach"])
    old.setdefault("aug_phantom_frac", TRAIN_DEFAULTS["aug_phantom_frac"])
    old.setdefault("aug_phantom_extent", TRAIN_DEFAULTS["aug_phantom_extent"])
    old.setdefault("aug_phantom_mode", TRAIN_DEFAULTS["aug_phantom_mode"])
    # Runs predating the BEV CNN carry none of its settings; filling the
    # defaults in keeps them resumable rather than reading as a settings change.
    for key in ("bev_cell", "bev_grid", "bev_width", "bev_depth",
                "bev_channels", "bev_density_norm", "pos_weight_cap"):
        old.setdefault(key, TRAIN_DEFAULTS[key])
    return old == cfg


def _archive_stale(run_dir: str) -> str:
    """Move a run directory aside so a retrain can use its name.

    Renamed rather than deleted: the old checkpoints are the only record of
    what the previous settings scored, and ``train_fold`` refuses to write into
    a directory whose config disagrees with it — which is the guard working, not
    something to override.
    """
    import time

    dest = f"{run_dir}.superseded-{time.strftime('%Y%m%dT%H%M%S')}"
    os.rename(run_dir, dest)
    return dest


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cache-dir", default=DEFAULT_CACHE,
                   help=f"pooled cache to train from (default: {DEFAULT_CACHE}). "
                        "There is one per generation profile; pointing this at "
                        "the wrong one trains on differently-cut frames.")
    p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT,
                   help=f"where 'train' and 'compare' write their fold "
                        f"directories (default: {DEFAULT_RUNS_ROOT})")
    p.add_argument("--results-dir", default=None,
                   help=f"default: {REPORT_ROOT}/compare, tagged with the input "
                        "channels when they are not the full set, so one "
                        "channel selection's figures never overwrite another's")


def _add_gpu_arg(p: argparse.ArgumentParser) -> None:
    """Cap this process's VRAM share, for two sweeps sharing one card."""
    p.add_argument("--gpu-fraction", type=float, default=None, metavar="FRAC",
                   help="most of the graphics card's memory this run may ever "
                        "take, as a fraction (0.45 = 45%%). With two sweeps on "
                        "one card the one that asks for memory second is the "
                        "one that crashes, which is usually not the one at "
                        "fault; capping means an overreaching run fails on its "
                        "own account and never knocks over a sweep already "
                        "going. Leave empty for no cap.")


def _features_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--features", nargs="+", default=None, choices=list(FEATURES),
                   metavar="CHANNEL",
                   help="channels of the stored sample tensor to feed the model "
                        f"(default: all of {' '.join(FEATURES)}). Drop 'intensity' "
                        "to train on shape alone - reflectivity is the channel "
                        "least likely to transfer between arenas. Selection is a "
                        "model setting, so no dataset regeneration is needed; a "
                        "non-default selection is tagged into the run directory "
                        "name so it sits beside the runs it is compared against. "
                        "pointnet2 needs dx dy dz (it groups by position).")


def _suite_cache(args) -> str:
    """The cache a suite command should read.

    Every suite names the generation profile it is defined against, and each
    profile has its own cache, so leaving --cache-dir alone picks the right one
    instead of silently training a new suite on the old suite's frames. An
    explicit --cache-dir always wins; it is checked against the suite either way.
    """
    from .ablate import default_cache_dir as suite_cache_dir

    chosen = args.cache_dir
    if chosen == DEFAULT_CACHE:                    # left at the module default
        chosen = suite_cache_dir(args.suite)
        if chosen != DEFAULT_CACHE:
            print(f"suite {args.suite!r} trains on {chosen} (its own cache)")
    return chosen


def _results_dir(args) -> str:
    """Explicit --results-dir wins; otherwise tag the default by channel set."""
    if args.results_dir:
        return args.results_dir
    return os.path.join(REPORT_ROOT, "compare") + run_suffix(args.features)


def _add_train_args(p: argparse.ArgumentParser) -> None:
    # Every value here defaults to None so TRAIN_DEFAULTS stays the only place
    # a default is written down; default_config drops the Nones. Hardcoding
    # them a second time here is how --patience silently stayed at 6.
    def opt(flag, **kw):
        d = TRAIN_DEFAULTS[flag.lstrip("-").replace("-", "_")]
        kw["help"] = f"{kw.get('help', '').rstrip()} (default: {d})".lstrip()
        p.add_argument(flag, default=None, **kw)

    _features_arg(p)
    opt("--epochs", type=int)
    opt("--batch", type=int)
    opt("--lr", type=float)
    opt("--weight-decay", type=float)
    opt("--patience", type=int,
        help="stop after this many epochs with no val PR-AUC gain; keep it "
             "long enough that the cosine LR schedule can finish annealing")
    p.add_argument("--save-every-epoch", action="store_true", default=None,
                   help="keep every epoch's weights under <run>/epochs/, not "
                        "only the one the validation score picked. For asking "
                        "whether that score picks the right epoch: it cannot "
                        "be asked afterwards, because the others are gone "
                        "(default: off)")
    opt("--val-frac", type=float)
    opt("--gap-frames", type=int,
        help="minimum kept frames dropped between the train and val blocks")
    opt("--gap-seconds", type=float,
        help="wall-clock buffer between the train and val blocks; overrides "
             "--gap-frames when it implies a wider gap")
    opt("--aug-intensity-gain", type=float,
        help="half-width of the per-sample reflectivity gain jitter (0 = off)")
    opt("--aug-intensity-shift", type=float,
        help="half-width of the per-sample reflectivity offset jitter (0 = off)")
    opt("--aug-thin-min", type=float,
        help="smallest fraction of a neighborhood's real points kept by the "
             "density augmentation (1.0 = off)")
    opt("--seg-npoints", type=int, nargs=3, metavar=("N1", "N2", "N3"),
        help="segmentation only: how many centroids each of the three "
             "downsampling levels keeps, coarsest last. The default throws "
             "three quarters of the frame away at the first level")
    opt("--seg-height-ref", choices=("base", "floor"),
        help="segmentation only: what height zero means. 'floor' subtracts the "
             "frame's own ground first, so how high the robot base rides above "
             "the floor stops mattering; 'base' is the pre-2026-08 behavior and "
             "collapses to near-zero confidence on a recording whose base sits "
             "even 30 cm off where training's did")
    opt("--bev-cell", type=float,
        help="BEV CNN only: the size of one grid cell in metres. 0.10 matches "
             "the stored BEV rasters and puts a 44 cm rock across about four "
             "cells")
    opt("--bev-grid", type=int,
        help="BEV CNN only: how many cells across the (square) grid is. It has "
             "to hold a whole frame after the random heading rotation, and the "
             "furthest point from a frame's centre anywhere in the cache is "
             "6.90 m, so 144 cells at 0.10 m (+/-7.2 m) clips nothing. Must "
             "divide by 2^depth")
    opt("--bev-width", type=int,
        help="BEV CNN only: channels in the network's first level; each level "
             "below doubles it. 32 is ~1.9 million weights, 16 is ~0.5 million")
    opt("--bev-depth", type=int,
        help="BEV CNN only: how many times the network halves the grid before "
             "building it back up")
    opt("--bev-channels", nargs="+", metavar="NAME",
        help="BEV CNN only: which per-cell measurements the network reads, by "
             f"name (default all of: {', '.join(BEV_CHANNELS)}). Dropping "
             "'occupied' and 'count' removes the density pair, which is the "
             "one thing a grid can see that a point model cannot")
    opt("--seg-coord-ref", choices=("scene", "frame", "local"),
        help="segmentation only: 'scene' feeds absolute scene xyz to every "
             "grouping layer; 'frame' recenters each frame but keeps position "
             "within it; 'local' feeds only centroid-relative geometry")
    opt("--aug-ground-tilt", type=float,
        help="segmentation only: half-width of the random ground tilt, in "
             "metres of rise per metre of ground (0 = off). Training's floor "
             "was flat and level in every recording; this is what stops the "
             "model assuming an unlevelled bin cannot happen")
    opt("--aug-stray-frac", type=float, metavar="F",
        help="fraction of each frame turned into stray returns that sit on no "
             "surface, pushed along their own line of sight (0 = off). Every "
             "training recording was made over flat ground the sensor struck "
             "steeply, so almost nothing in them is a bad return; a competition "
             "arena seen at a grazing angle is full of them. Measured on the "
             "lance bag, 1-2%% of returns inside 1.5 m and 5-7%% further out land "
             "over 25 cm off the real surface, so 0.05 is a realistic setting")
    opt("--aug-phantom-frac", type=float, metavar="F",
        help="classifier only: fraction of training samples replaced outright by "
             "a synthetic phantom clump labelled clear - a loose 3D scatter of "
             "sparse returns with no surface beneath it. That is what the "
             "competition arena's bad returns present to a 0.5 m candidate ball, "
             "and no ball in the training recordings is one: referenced to its "
             "own lowest point the median training ball spans under 0.12 m "
             "vertically. Reach for it when a model fires on mid-air clutter. "
             "0 = off")
    opt("--aug-phantom-mode", choices=PHANTOM_MODES,
        help="how the synthetic phantom negatives are drawn. 'legacy' replaces "
             "any sample, so 8%% of the rock examples are spent on them too. "
             "'clear-only' keeps the same sparse clump but never replaces a "
             "rock, and raises its own draw probability so the number of "
             "phantoms per batch is unchanged - reach for it when you want the "
             "clutter negative without paying for it in positive exposure. "
             "'matched' is the older research variant: it also preserves "
             "positives, but changes the clump's shape and point count and "
             "under-doses, so it answers a different question")
    opt("--aug-phantom-extent", type=float, metavar="M",
        help="vertical extent (m) of a synthetic phantom clump, drawn 0.5-1.5x "
             "this. Default 0.54 is what a phantom-centred ball measured on the "
             "competition arena")
    opt("--aug-stray-reach", type=float, metavar="M",
        help="how far a stray is thrown, in metres. Heavy-tailed: the median "
             "lands at about a third of this and a few go several times "
             "further, matching the per-beam range wander measured on a parked "
             "robot (default 1.0)")
    opt("--pos-weight-cap", type=float, metavar="W",
        help="ceiling on how much one rock example outweighs one clear one in "
             "the loss. Unset keeps the raw class imbalance, which is about 94 "
             "for a per-point model and about 4.3 for the sliding-window "
             "classifier - a 22x difference that comes only from the generator "
             "discarding 95%% of clear candidates for one format and none for "
             "the other. A weight that big buys recall by pushing the decision "
             "boundary until nearly everything reads as rock, and is the "
             "standing suspect for per-point models that rank rocks correctly "
             "on a new arena while their confidence collapses to near zero")
    opt("--seg-radii", type=float, nargs=3, metavar=("R1", "R2", "R3"),
        help="segmentation only: how wide a ball (metres) each level pools "
             "over, finest first. The default's finest scale is 0.25 m, which "
             "is the size of a whole rock - smaller values let the first level "
             "see a rock's surface rather than the rock as one blob")
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--tnet", action="store_true",
                   help="enable PointNet input+feature T-Nets (data is already "
                        "canonicalized, so default off)")
    p.add_argument("--no-augment", dest="augment", action="store_false")
    p.add_argument("--seed", type=int, default=None,
                   help=f"(default: {TRAIN_DEFAULTS['seed']})")
    p.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    p.add_argument("--fresh", action="store_true", help="ignore an existing last.pt")


def _train_cfg(args, model: str, train_runs: list[str], test_run: str) -> dict:
    from .engine import default_config
    return default_config(
        model=model, features=args.features, tnet=args.tnet,
        dropout=args.dropout, cache_dir=args.cache_dir,
        train_runs=train_runs, test_run=test_run, val_frac=args.val_frac,
        gap_frames=args.gap_frames, gap_seconds=args.gap_seconds,
        epochs=args.epochs, batch=args.batch, lr=args.lr,
        weight_decay=args.weight_decay, patience=args.patience, augment=args.augment,
        save_every_epoch=args.save_every_epoch,
        seg_height_ref=args.seg_height_ref, seg_coord_ref=args.seg_coord_ref,
        aug_ground_tilt=args.aug_ground_tilt,
        aug_stray_frac=args.aug_stray_frac,
        aug_stray_reach=args.aug_stray_reach,
        aug_phantom_frac=args.aug_phantom_frac,
        aug_phantom_extent=args.aug_phantom_extent,
        aug_phantom_mode=args.aug_phantom_mode,
        aug_intensity_gain=args.aug_intensity_gain,
        aug_intensity_shift=args.aug_intensity_shift,
        aug_thin_min=args.aug_thin_min,
        seg_npoints=args.seg_npoints, seg_radii=args.seg_radii,
        seed=args.seed, device=args.device,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rocklabel-train",
        description="PointNet / PointNet++ rock classifiers on format-A datasets. "
                    "Evaluation is leave-one-run-out by design: random sample "
                    "splits would leak near-duplicate neighborhoods.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("cache", help="pool dataset runs into a flat .npy cache "
                                     "(validates config hashes and manifest counts)")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="dataset directories to pool (default: every dataset "
                        f"under datasets/{DEFAULT_PROFILE}/)")
    _add_common(p)

    p = sub.add_parser("train", help="train one model on one leave-one-run-out fold")
    p.add_argument("--model", choices=sorted(MODELS), required=True,
                   help="; ".join(f"{k} = {v[1]}" for k, v in MODELS.items()))
    p.add_argument("--test-run", required=True,
                   help="run held out for testing, or 'all' to hold nothing "
                        "out and fit every recording in the cache. 'all' is a "
                        "deployment fit, not an experiment: there is no "
                        "unseen run left to score it on, so it writes "
                        "val_metrics.json rather than test_metrics.json and "
                        "cannot appear in any leave-one-run-out table.")
    p.add_argument("--val-runs", nargs="+", default=None, metavar="RUN",
                   help="validate on these whole recordings instead of the tail "
                        "block of every training run. They are left out of "
                        "training entirely and pick the epoch and the stored "
                        "threshold. Needed when a model reads long scan history: "
                        "a tail block cannot be separated from its training "
                        "frames by that much time in a 45-second recording")
    _add_common(p)
    _add_train_args(p)
    _add_gpu_arg(p)

    p = sub.add_parser("compare", help="train both models on every LORO fold, "
                                       "then render all comparison figures")
    p.add_argument("--models", nargs="+", default=["pointnet", "pointnet2"],
                   choices=sorted(MODELS), metavar="MODEL",
                   help="models to train/report on; " +
                        "; ".join(f"{k} = {v[1]}" for k, v in MODELS.items()))
    _add_common(p)
    _add_train_args(p)
    _add_gpu_arg(p)

    p = sub.add_parser("ablate", help="controlled A/B sweep: train every arm of a "
                                      "suite on every fold, then report paired "
                                      "per-fold differences")
    p.add_argument("--suite", default="reflectivity", choices=sorted(SUITES),
                   help="which set of arms to run; " +
                        "; ".join(f"{k} = {v['title']}" for k, v in SUITES.items()))
    p.add_argument("--arms", nargs="+", default=None, metavar="ARM",
                   help="run only these arms of the suite (default: all of them, "
                        "in the order they are declared - which is priority "
                        "order, so stopping early still leaves the headline "
                        "comparison finished)")
    p.add_argument("--folds", nargs="+", default=None, metavar="RUN",
                   help="train only the leave-one-run-out folds that hold these "
                        "runs out (default: every fold in the cache). Use it "
                        "when the suite repeats one setting under several seeds: "
                        "eleven folds x three seeds mostly measures which "
                        "recording was held out, which is the biggest effect in "
                        "this data and never the one being tested. The paired "
                        "report still pairs, over the folds that ran. Pass "
                        f"{TRAIN_ALL!r} on its own to hold nothing out and fit "
                        "every recording in the cache - which is what you want "
                        "when the real held-out test is a different arena, not "
                        "another recording of this one.")
    p.add_argument("--ablate-root", default=ABLATE_ROOT,
                   help=f"where each arm's runs live (default: {ABLATE_ROOT}). "
                        "One directory per arm, which is what lets two arms "
                        "differing only in an augmentation setting coexist.")
    p.add_argument("--report-only", action="store_true",
                   help="skip training; rebuild the tables and figures from "
                        "whatever folds have already finished")
    _add_common(p)
    _add_train_args(p)
    _add_gpu_arg(p)

    p = sub.add_parser("matched", help="score a segmenter and a sliding-window "
                                       "classifier on one shared set of candidate "
                                       "centers, so their numbers can be compared")
    p.add_argument("--suite", default="fullsweep", choices=sorted(SUITES),
                   help="which sweep's arms to read; only suites holding both a "
                        "segmentation arm and a classifier arm have anything to "
                        "compare")
    p.add_argument("--ablate-root", default=ABLATE_ROOT,
                   help=f"where the sweep's runs live (default: {ABLATE_ROOT})")
    p.add_argument("--cache-dir", default=DEFAULT_CACHE)
    p.add_argument("--out", default=None,
                   help=f"output dir (default: {REPORT_ROOT}/<suite>/matched)")
    p.add_argument("--radius", type=float, default=DEFAULT_RADIUS_M,
                   help="how far from a candidate center a segmented point may sit "
                        f"and still describe it (default: {DEFAULT_RADIUS_M} m)")
    p.add_argument("--aggregation", default="max", choices=list(AGGREGATIONS),
                   help="how the per-point probabilities near a center become one "
                        "number for it (default: max)")

    p = sub.add_parser("reflect", help="measure what the reflectivity channel "
                                       "actually carries, straight off the cache "
                                       "(no training)")
    p.add_argument("--cache-dir", default=DEFAULT_CACHE)
    p.add_argument("--out", default=os.path.join(REPORT_ROOT, "reflect"),
                   help="directory for the figures and tables "
                        f"(default: {REPORT_ROOT}/reflect)")

    p = sub.add_parser(
        "lancebench",
        help="score every checkpoint on disk against the labelled competition "
             "cache - the arena, not another volleyball recording")
    # Defined once, in the module that implements it. Two copies of a flag list
    # is how --patience silently stayed at 6 for a whole sweep.
    from .lance_benchmark import add_arguments as _lancebench_args
    _lancebench_args(p)

    p = sub.add_parser(
        "nhcampaign",
        help="neighborhood-size x scan-history screen: 24 PointNet arms trained on "
             "Volleyball, judged on the Lance recording (plan, preflight, prepare, "
             "smoke, train, evaluate, alignment, summarize)")
    from .neighborhood_campaign import add_arguments as _nh_args
    _nh_args(p)

    p = sub.add_parser(
        "mapeval",
        help="replay a whole recording and grade the prediction map it builds "
             "(per-rock coverage, false ground, acquisition timing), optionally "
             "with the free-space cleanup layer running alongside as a control")
    p.add_argument("--checkpoint", required=True, help="path to a best.pt")
    p.add_argument("--recording", required=True,
                   help="the .mcap to replay, start to finish")
    p.add_argument("--labels", required=True,
                   help="label JSON for that recording - the rocks are the "
                        "denominator every coverage number is measured against")
    p.add_argument("--frames-dir", default=os.path.join(DEFAULT_ROOT, "caches",
                                                        "mapeval"),
                   help="where the replayed geometry and the per-checkpoint "
                        "scores are cached (default: "
                        f"{os.path.join(DEFAULT_ROOT, 'caches', 'mapeval')}). "
                        "Both stages are skipped when they are already there, "
                        "so sweeping the cleanup settings costs neither a "
                        "decode nor a forward pass")
    p.add_argument("--out", required=True,
                   help="directory for summary.md, per-rock.csv, timeline.csv "
                        "and the two accumulated maps")
    p.add_argument("--stride", type=int, default=10,
                   help="score every Nth merged window (default: 10, which on "
                        "this sensor is one pass every half second - about the "
                        "rig's own scoring interval)")
    p.add_argument("--window-s", type=float, default=0.05,
                   help="seconds of scans merged into one frame before "
                        "inference (default: 0.05, one full sensor rotation)")
    p.add_argument("--threshold", type=float, default=None,
                   help="decision threshold (default: the checkpoint's own "
                        "stored one). A threshold tuned on the map being "
                        "graded is an oracle diagnostic, not an operating point")
    p.add_argument("--device", default=None)
    p.add_argument("--rebuild", action="store_true",
                   help="ignore the cached geometry and scores and replay from "
                        "the recording again")
    p.add_argument("--frontier-only", action="store_true",
                   help="re-read the finished maps already saved in --out at "
                        "every threshold and rewrite threshold-frontier.csv and "
                        "the false-area budgets, without replaying or "
                        "rescoring. For reports written before the September "
                        "2026 fix, whose budget coverage credited only rock 1")
    g = p.add_argument_group(
        "free-space cleanup",
        "An optional second map, accumulated from the identical scores in the "
        "same pass, in which a persistent positive can be retracted once beams "
        "have passed through it and returned from beyond. See "
        "rocklabel/live/evidence.py.")
    g.add_argument("--clean", action="store_true",
                   help="build the cleaned map alongside the control")
    g.add_argument("--free-windows", type=float, default=None, metavar="N",
                   help="windows of 'a beam went through here and came back "
                        "from further away' needed to retract, counted from no "
                        "evidence either way (default: 3). A voxel in the map "
                        "always has returns in it, so the real cost is this "
                        "plus what those returns already banked")
    g.add_argument("--hit-windows", type=float, default=None, metavar="N",
                   help="what one window that saw a return in the voxel banks "
                        "in its favour (default: 2). Above 1, a fresh return "
                        "restores a voxel faster than it was lost")
    g.add_argument("--max-windows-either-way", type=float, default=None,
                   metavar="N",
                   help="ceiling on accumulated evidence in either direction, "
                        "so a long stare can neither make a voxel "
                        "unretractable nor an absence unrecoverable (default: 4)")
    g.add_argument("--min-separation-m", type=float, default=None, metavar="M",
                   help="how far above the fitted local surface a voxel must "
                        "stand before it is even a candidate for retraction, on "
                        "top of that surface's own residual (default: 0.20). A "
                        "rock here is 0.10-0.15 m tall; clearing rock tops is "
                        "the failure this guards against, so start high")
    g.add_argument("--cell-m", type=float, default=None, metavar="M",
                   help="ground-cell size of the local surface model "
                        "(default: 0.10)")
    g.add_argument("--support-windows", type=int, default=None, metavar="N",
                   help="distinct windows a voxel needs before its returns may "
                        "define the ground (default: 2) - what stops one bad "
                        "sweep becoming the floor")
    g.add_argument("--surface-radius-cells", type=int, default=None, metavar="N",
                   help="half-width in cells of the neighbourhood the ground "
                        "plane is fitted over (default: 3, a 70 cm square)")
    g.add_argument("--surface-min-cells", type=int, default=None, metavar="N",
                   help="cells that must contribute before a fitted plane is "
                        "trusted (default: 8); below it the ground there stays "
                        "unknown and nothing above it is ever called detached")
    g.add_argument("--surface-max-residual-m", type=float, default=None, metavar="M",
                   help="largest RMS residual a fitted plane may have and still "
                        "count as a surface (default: 0.08)")
    g.add_argument("--pose-sigma-m", type=float, default=None, metavar="M",
                   help="slack added to a voxel's angular footprint for SLAM "
                        "pose error (default: 0.03). The sensor's own movement "
                        "within a window is measured and added on top")
    g.add_argument("--endpoint-margin-m", type=float, default=None, metavar="M",
                   help="how much further than the voxel a beam must reach "
                        "before it counts as having passed through rather than "
                        "landed on it (default: 0.12)")
    g.add_argument("--no-require-detached", dest="require_detached",
                   action="store_false", default=None,
                   help="let free-space evidence retract a voxel on its own, "
                        "without it also having to stand clear of a surface. "
                        "Clears more; this is the arm that says what the "
                        "detachment gate is worth")

    # The map model: rocks segmented on the accumulated map, not on one sweep.
    p = sub.add_parser(
        "mapnet-cloud",
        help="decode a recording once into the stacked point cloud the map model "
             "trains and grades on")
    from .mapnet.clouds import add_arguments as _mn_cloud_args
    _mn_cloud_args(p)
    p = sub.add_parser(
        "mapnet-train",
        help="train the map model (a U-Net over the accumulated height map) and "
             "grade it on the arena every epoch")
    from .mapnet.train import add_arguments as _mn_train_args
    _mn_train_args(p)
    p = sub.add_parser(
        "mapnet-eval",
        help="grade map-model checkpoints on the whole arena recording, as mapeval "
             "grades the per-ball models, with pictures and a timeline")
    from .mapnet.evaluate import add_arguments as _mn_eval_args
    _mn_eval_args(p)
    p = sub.add_parser(
        "mapnet-view",
        help="draw where a map model thinks the rocks are on any stacked recording, "
             "labelled or not")
    from .mapnet.view import add_arguments as _mn_view_args
    _mn_view_args(p)
    p = sub.add_parser(
        "mapnet-stitch",
        help="one cross-validated arena map from the two spatial-fold models, "
             "graded on every rock")
    from .mapnet.stitch import add_arguments as _mn_stitch_args
    _mn_stitch_args(p)

    # The robot's height test, saved as a pickable "model" (nothing is trained).
    p = sub.add_parser(
        "geometric-model",
        help="write a geometric traversability model file (the robot's height "
             "test, optionally with memory) that live comparison and mapeval "
             "can run like a network")
    from .geometric_model import add_arguments as _geo_args
    _geo_args(p)

    p = sub.add_parser("report", help="regenerate figures/tables from existing runs")
    p.add_argument("--models", nargs="+", default=["pointnet", "pointnet2"],
                   choices=sorted(MODELS), metavar="MODEL",
                   help="models to train/report on; " +
                        "; ".join(f"{k} = {v[1]}" for k, v in MODELS.items()))
    _add_common(p)
    _features_arg(p)  # names which channel selection's runs to report on

    p = sub.add_parser("export", help="export a checkpoint to TorchScript + ONNX + metadata")
    p.add_argument("checkpoint", help="path to a best.pt")
    p.add_argument("--out", default=None,
                   help="output dir (default: training/exported/<run name>)")

    p = sub.add_parser("replay", help="3D viewer: run the model live on any .mcap "
                                      "recording (no labels or dataset needed)")
    p.add_argument("mcap", help="path to the .mcap recording (either format)")
    p.add_argument("--checkpoint", required=True, help="path to a best.pt")
    p.add_argument("--config", default=None,
                   help="YAML config for the topics section (default: built-ins; "
                        "neighborhood geometry always comes from the checkpoint)")
    p.add_argument("--stride", type=int, default=None,
                   help="keep every Nth frame (default: the training config's)")
    p.add_argument("--window-s", type=float, default=None,
                   help="merge scans into time-window frames first (for native "
                        "lidarrig recordings; default: the training config's)")
    p.add_argument("--z-min", type=float, default=None,
                   help="score only points with z >= sensor z + this (m) - skip "
                        "the floor-band, e.g. sensor 1 m up: --z-min -1.5 --z-max -0.5")
    p.add_argument("--z-max", type=float, default=None,
                   help="score only points with z <= sensor z + this (m)")
    p.add_argument("--max-range", type=float, default=None,
                   help="score only points within this horizontal distance of the "
                        "sensor (m) - big speedup on wall/ceiling-heavy recordings")
    p.add_argument("--device", default=None)
    p.add_argument("--dump", default=None,
                   help="write frame/centers/probs to this .npz and exit (no window)")

    p = sub.add_parser(
        "visual-audit",
        help="deployment comparison on distinct labelled rocks: accumulate both "
             "models, measure complete-rock coverage, and render disagreements")
    p.add_argument("recording", help="labelled .mcap recording to replay")
    p.add_argument("--labels", required=True, help="rock labels JSON for the recording")
    p.add_argument("--model-a", required=True, help="first checkpoint (best.pt)")
    p.add_argument("--model-b", required=True, help="second checkpoint (best.pt)")
    p.add_argument("--out", default=os.path.join(REPORT_ROOT, "visual-audit"),
                   help=f"report directory (default: {REPORT_ROOT}/visual-audit)")
    p.add_argument("--config", default=None,
                   help="YAML config for recording topics (default: built-ins)")
    p.add_argument("--floor-band", type=float, nargs=2, default=(-0.10, 0.60),
                   metavar=("LOW", "HIGH"),
                   help="operational z band relative to measured floor; this is not "
                        "silently narrowed to make a model look better "
                        "(default: -0.10 0.60 m)")
    p.add_argument("--max-range", type=float, default=8.0,
                   help="horizontal range around the sensor (default: 8 m)")
    p.add_argument("--stride", type=int, default=None,
                   help="score every Nth window (default: checkpoint training stride)")
    p.add_argument("--window-s", type=float, default=None,
                   help="input scan window (default: checkpoint training window)")
    p.add_argument("--accum-seconds", type=float, default=5.0,
                   help="duration of each independently accumulated map (default: 5)")
    p.add_argument("--candidates-per-rock", type=int, default=3,
                   help="visibility-rich intervals retained per physical rock (default: 3)")
    p.add_argument("--min-visible-points", type=int, default=15,
                   help="real returns required before a rock is auditable (default: 15)")
    p.add_argument("--min-coverage", type=float, default=0.25,
                   help="fraction of occupied rock cells required for a complete "
                        "detection (default: 0.25)")
    p.add_argument("--material-gap", type=float, default=0.20,
                   help="median per-rock coverage difference that rejects a parity "
                        "claim (default: 0.20, or 20 percentage points)")
    p.add_argument("--cell", type=float, default=0.10,
                   help="shared ground-cell size in metres (default: 0.10)")
    p.add_argument("--max-cases", type=int, default=12,
                   help="maximum disagreement montages, one per rock (default: 12)")
    p.add_argument("--start", type=float, default=None,
                   help="first recording-relative second to inspect")
    p.add_argument("--end", type=float, default=None,
                   help="last recording-relative second to inspect")
    p.add_argument("--batch", type=int, default=512,
                   help="classifier inference batch size (default: 512)")
    p.add_argument("--device", default=None, help="cuda / cpu (default: auto)")

    p = sub.add_parser("view", help="3D viewer: replay a run colored by model confidence")
    p.add_argument("dataset_dir", help="dataset directory (e.g. datasets/myroomdataset2)")
    p.add_argument("--checkpoint", required=True, help="path to a best.pt")
    p.add_argument("--run", default=None, help="run_id if the dataset has several")
    p.add_argument("--frame", type=int, default=None)
    p.add_argument("--device", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Before anything imports torch and allocates: set_per_process_memory_fraction
    # only binds allocations made after it.
    if getattr(args, "gpu_fraction", None):
        from .gpu import cap_gpu
        cap_gpu(args.gpu_fraction)

    if args.command == "cache":
        from .data import build_cache
        build_cache(args.datasets or default_datasets(), args.cache_dir)
        return 0

    if args.command == "train":
        from .data import load_cache_meta
        from .engine import train_fold
        runs = sorted(load_cache_meta(args.cache_dir)["runs"])
        val_runs = list(args.val_runs or [])
        unknown = [r for r in val_runs if r not in runs]
        if unknown:
            raise SystemExit(f"validation run(s) {unknown} not in cache; available: {runs}")
        runs = [r for r in runs if r not in val_runs]
        if args.test_run == TRAIN_ALL:
            cfg = _train_cfg(args, args.model, runs, "")
            fold_name = "trainall"
        else:
            if args.test_run not in runs:
                raise SystemExit(f"test run {args.test_run!r} not in cache; "
                                 f"available: {runs} (or {TRAIN_ALL!r})")
            cfg = _train_cfg(args, args.model, [r for r in runs if r != args.test_run],
                             args.test_run)
            fold_name = f"loro_{args.test_run}"
        if val_runs:
            cfg["val_runs"] = val_runs
            fold_name += "_val-" + "-".join(r.split(".")[0] for r in val_runs)
        run_dir = os.path.join(args.runs_root,
                               run_dir_name(args.model, fold_name, args.features))
        train_fold(cfg, run_dir, resume=not args.fresh)
        return 0

    if args.command == "compare":
        from .data import load_cache_meta, loro_folds
        from .engine import train_fold
        from .plots import render_all
        runs = sorted(load_cache_meta(args.cache_dir)["runs"])
        folds = loro_folds(runs)
        for model in args.models:
            for fold in folds:
                run_dir = os.path.join(
                    args.runs_root, run_dir_name(model, fold["name"], args.features))
                cfg = _train_cfg(args, model, fold["train"], fold["test"])
                if os.path.isdir(run_dir) and not _settings_match(run_dir, cfg):
                    dest = _archive_stale(run_dir)
                    print(f"{run_dir} holds a run with different settings -> "
                          f"moved to {os.path.basename(dest)}, retraining")
                elif os.path.exists(os.path.join(run_dir, "test_metrics.json")) and not args.fresh:
                    print(f"skip {run_dir} (already evaluated)")
                    continue
                train_fold(cfg, run_dir, resume=not args.fresh)
        render_all(args.runs_root, _results_dir(args), args.models,
                   [f["name"] for f in folds], features=args.features)
        return 0

    if args.command == "ablate":
        from .ablate import run_suite
        from .ablate_report import render_ablation
        if not args.report_only:
            extra = {k: getattr(args, k) for k in ABLATE_PASSTHROUGH}
            run_suite(args.suite, _suite_cache(args), args.ablate_root, args.arms,
                      extra, fresh=args.fresh, only_folds=args.folds)
        out = args.results_dir or os.path.join(REPORT_ROOT, args.suite)
        render_ablation(args.ablate_root, args.suite, out)
        return 0

    if args.command == "lancebench":
        from .lance_benchmark import run as run_lancebench
        run_lancebench(args)
        return 0

    if args.command == "nhcampaign":
        from .neighborhood_campaign import run as run_nhcampaign
        return run_nhcampaign(args)

    if args.command == "mapnet-cloud":
        from .mapnet.clouds import run as _run
        return _run(args)
    if args.command == "mapnet-train":
        from .mapnet.train import run as _run
        return _run(args)
    if args.command == "mapnet-eval":
        from .mapnet.evaluate import run as _run
        return _run(args)
    if args.command == "mapnet-view":
        from .mapnet.view import run as _run
        return _run(args)
    if args.command == "mapnet-stitch":
        from .mapnet.stitch import run as _run
        return _run(args)

    if args.command == "geometric-model":
        from .geometric_model import run as _run
        return _run(args)

    if args.command == "mapeval":
        from .map_eval import (build_geometry, build_scores, check_geometry_cache,
                               check_scores_cache, evaluate,
                               evidence_settings_from_args)
        geo_dir = os.path.join(args.frames_dir, "geometry")
        if args.frontier_only:
            from .map_eval import refresh_frontier
            budgets = refresh_frontier(args.out, geo_dir, args.labels)
            for name, rows in budgets.items():
                for b, row in rows.items():
                    if row:
                        print(f"{name:8s} <= {b:>4s} footprint false cells: "
                              f"coverage {row['macro_coverage']:.4f}  "
                              f"worst rock {row['worst_rock_coverage']:.4f}")
            print(f"rewrote {os.path.join(args.out, 'threshold-frontier.csv')}")
            return 0
        # A cache is reused only when it was built from these sources under
        # these settings and is complete. "The folder exists" is not that: it
        # is how a stride change silently graded the wrong frames.
        ok, why = check_geometry_cache(geo_dir, args.recording, args.labels,
                                       args.stride, args.window_s)
        if args.rebuild or not ok:
            if os.path.exists(geo_dir) and not args.rebuild:
                print(f"rebuilding geometry: {why}")
            build_geometry(args.recording, args.labels, geo_dir,
                           stride=args.stride, window_s=args.window_s)
        else:
            print(f"reusing cached geometry in {geo_dir}")
        # One score cache per checkpoint, named by its own bytes: two
        # checkpoints with the same file name in different run directories must
        # never share one.
        from .map_eval import _sha256
        tag = _sha256(args.checkpoint)[:12]
        score_dir = os.path.join(args.frames_dir, "scores", tag)
        ok, why = check_scores_cache(score_dir, geo_dir, args.checkpoint)
        if args.rebuild or not ok:
            if os.path.exists(score_dir) and not args.rebuild:
                print(f"rescoring: {why}")
            build_scores(geo_dir, args.checkpoint, score_dir, device=args.device)
        else:
            print(f"reusing cached scores in {score_dir}")
        result = evaluate(geo_dir, score_dir, args.out,
                          evidence_settings_from_args(args),
                          threshold=args.threshold)
        for name, row in result["maps"].items():
            print(f"{name:8s} false cells (3D) {row['false_cells_3d']:6d}  "
                  f"macro coverage {row['macro_coverage']:.4f}  "
                  f"worst rock {row['worst_rock_coverage']:.4f}  "
                  f"retracted {row['retracted_voxels']}")
        print(f"wrote {os.path.join(args.out, 'summary.md')}")
        return 0

    if args.command == "matched":
        from .matched import render_matched
        out = args.out or os.path.join(REPORT_ROOT, args.suite, "matched")
        render_matched(_suite_cache(args), args.ablate_root, args.suite, out,
                       radius=args.radius, aggregation=args.aggregation)
        return 0

    if args.command == "reflect":
        from .reflect import render_reflectivity
        render_reflectivity(args.cache_dir, args.out)
        return 0

    if args.command == "report":
        from .data import load_cache_meta, loro_folds
        from .plots import render_all
        runs = sorted(load_cache_meta(args.cache_dir)["runs"])
        render_all(args.runs_root, _results_dir(args), args.models,
                   [f["name"] for f in loro_folds(runs)], features=args.features)
        return 0

    if args.command == "export":
        from .export import export_model
        out = args.out or os.path.join(
            DEFAULT_ROOT, "exported", os.path.basename(os.path.dirname(args.checkpoint)))
        export_model(args.checkpoint, out)
        return 0

    if args.command == "view":
        from .confview import run_confview
        run_confview(args.dataset_dir, args.run, args.checkpoint,
                     device=args.device, frame=args.frame)
        return 0

    if args.command == "replay":
        from ..config import load_config
        from .mcapview import run_mcap_replay
        run_mcap_replay(args.mcap, args.checkpoint, load_config(args.config),
                        device=args.device, stride=args.stride,
                        window_s=args.window_s, dump=args.dump,
                        z_min=args.z_min, z_max=args.z_max,
                        max_range=args.max_range)
        return 0

    if args.command == "visual-audit":
        from .visual_audit import run_visual_audit
        run_visual_audit(
            args.recording, args.labels, args.model_a, args.model_b, args.out,
            config_path=args.config, floor_band=tuple(args.floor_band),
            max_range=args.max_range, stride=args.stride, window_s=args.window_s,
            accum_seconds=args.accum_seconds,
            candidates_per_rock=args.candidates_per_rock,
            min_visible_points=args.min_visible_points,
            min_coverage=args.min_coverage, material_gap=args.material_gap,
            max_cases=args.max_cases,
            cell_m=args.cell, start_s=args.start, end_s=args.end,
            device=args.device, batch=args.batch)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
