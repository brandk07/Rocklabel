"""Declarative catalog of every rocklabel command the dashboard can run.

One :class:`Command` per CLI subcommand, each carrying the prose the dashboard
shows ("what is this / when do I reach for it") and a :class:`Param` per flag so
the run form can be generated instead of hand-written. :func:`build_argv` turns
a dict of form values back into the exact argv the CLI expects, which is also
what the UI previews — so the command you see is the command that runs.

Keeping this a data structure (rather than HTML in a template) means adding a
flag to the CLI is a one-line addition here, and the form, the help popover,
the validation, and the command preview all update together.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Both are torch-free by construction (see rocklabel/train/__init__.py), which
# is what lets the dashboard quote the real training defaults and the real list
# of ablation suites instead of copies that go stale.
from ..profiles import DEFAULT_PROFILE, PROFILES
from ..train import TRAIN_DEFAULTS
from ..train.ablate import (DEFAULT_REPORT_ROOT as REPORT_ROOT,
                            DEFAULT_ROOT as EXPERIMENTS_ROOT,
                            SUITES as ABLATION_SUITES)
from ..train.cli import DEFAULT_CACHE, DEFAULT_RUNS_ROOT
from ..train.models_meta import BEV_CHANNELS
from ..train.models_meta import MODELS as ARCHITECTURES
from ..train.phantom_modes import PHANTOM_MODES

# Quoted, not copied: the Solve-poses form offers the solver's real defaults, so
# a knob retuned in rocklabel/slam/config.py moves the form with it. The module
# is plain dataclass fields with no heavy imports, which keeps spec.py torch-free.
from ..slam.config import AltSlamConfig as _SlamConfig
from ..recording.fixpath import DEFAULT_BLEND_S as _FIXPATH_BLEND
from ..recording.fixpath import DEFAULT_SCALE_M as _FIXPATH_SCALE
from ..recording.trackslam import DEFAULT_STRIDE as _TRACKSLAM_STRIDE
from ..recording.nearview import DEFAULT_ALWAYS_KEEP_M as _NEARVIEW_KEEP
from ..recording.nearview import DEFAULT_CELL_M as _NEARVIEW_CELL
from ..recording.nearview import DEFAULT_SLACK_M as _NEARVIEW_SLACK
from ..recording.selfhits import DEFAULT_RADIUS as _SELFHIT_RADIUS

_SLAM_DEFAULTS = _SlamConfig()

# The geometric model's real defaults (a torch-free dataclass).
from ..geometry.traversability import GeometricSettings as _GeoSettings  # noqa: E402
from ..geometry.traversability import SOURCES as _GEO_SOURCES  # noqa: E402

_GEO = _GeoSettings()

#: Early-stop patience, read from the training defaults rather than repeated.
#: It was repeated once, and the form went on offering 6 for months after the
#: real default moved to 10.
TRAIN_PATIENCE = TRAIN_DEFAULTS["patience"]

#: Pipeline stages, in workflow order. Drives the Overview flow diagram and the
#: grouping of the command list.
STAGES = [
    {"id": "capture", "title": "Capture", "blurb": "Get LiDAR data onto disk."},
    {"id": "triage", "title": "Triage", "blurb": "Understand and clean a recording."},
    {"id": "slam", "title": "Solve poses", "blurb": "Work out where the sensor was, "
                                                    "scan by scan."},
    {"id": "label", "title": "Label", "blurb": "Mark where the rocks and craters are."},
    {"id": "dataset", "title": "Dataset", "blurb": "Turn labels into training data."},
    {"id": "train", "title": "Train", "blurb": "Fit and evaluate the classifiers."},
    {"id": "deploy", "title": "Deploy", "blurb": "Run a trained model on real data."},
]


@dataclass
class Param:
    """One CLI argument, rendered as one form control.

    ``arg`` is the flag spelling (``--z-min``); ``None`` means positional.
    ``source`` names an inventory list the UI turns into a picker dropdown.
    """

    name: str
    kind: str                      # path|dir|outpath|outdir|enum|multi|int|float|bool|text
    label: str
    help: str = ""
    arg: str | None = None         # None => positional
    default: object = None
    choices: list[str] = field(default_factory=list)
    source: str | None = None      # recordings|labels|datasets|checkpoints|configs|runs
    min: float | None = None
    max: float | None = None
    step: float | None = None
    required: bool = False
    placeholder: str = ""
    advanced: bool = False         # tucked under "Advanced" in the form
    repeat: bool = False           # repeatable flag (comma-split in the UI)
    #: What separates the values of a repeatable field in the UI. Defaults to a
    #: comma; a value that *contains* commas (a --box is six of them) sets this
    #: to ";" so the parts survive the split.
    sep: str = ","
    #: With repeat: emit one flag followed by every value (argparse nargs="+")
    #: instead of repeating the flag per value.
    nargs: bool = False
    unit: str = ""


@dataclass
class Preset:
    """A named bundle of parameter values — the settings that actually work."""

    name: str
    help: str
    values: dict


@dataclass
class Command:
    id: str
    bin: str                       # "rocklabel" | "rocklabel-train"
    sub: str
    title: str
    tagline: str                   # one line, shown on the card
    stage: str
    what: str                      # the "what does this do" paragraph
    why: str                       # when you reach for it
    notes: list[str] = field(default_factory=list)
    params: list[Param] = field(default_factory=list)
    presets: list[Preset] = field(default_factory=list)
    gui: bool = False              # opens an Open3D window
    #: Serves the live browser control panel (`--web-ui`). The dashboard adds
    #: that flag itself for these commands and embeds the result — you are
    #: already in a browser, so the docked Open3D panel is the wrong surface
    #: here and the 3D window is better off giving the scene the whole screen.
    panel: bool = False
    long_running: bool = False     # progress-bar style job, not instant
    icon: str = "▸"
    #: How prominently the UI shows this command. Presentational only.
    #: "core" = the handful of commands run on nearly every pass (record,
    #: label, generate, cache, train, live) — these are the cards the Pipeline
    #: view leads with; "pipeline" = the rest of the main loop, folded into
    #: the Pipeline view's "More functions" list; "tool" = specialists, which
    #: live in that same list and in the Tools view.
    tier: str = "pipeline"

    @property
    def cli(self) -> str:
        return f"{self.bin} {self.sub}"


# --------------------------------------------------------------------------- #
# Shared parameter builders
# --------------------------------------------------------------------------- #
def _recording(required: bool = True, name: str = "mcap") -> Param:
    return Param(
        name, "path", "Recording", source="recordings", required=required,
        help="The .mcap file to work on. Both formats are auto-detected: native "
             "lidarrig recordings (/lidar/frames, poses embedded) and ROS 2 bags "
             "(PointCloud2 + /tf).",
    )


def _labels(required: bool = False) -> Param:
    return Param(
        "labels", "path", "Label file", arg="--labels", source="labels",
        required=required,
        help="Label JSON written by 'label'. Leave empty to use the default "
             "labels/<recording>.labels.json.",
    )


def _config(advanced: bool = True) -> Param:
    return Param(
        "config", "path", "Config file", arg="--config", source="configs",
        advanced=advanced,
        help="Offline rocklabel YAML (topics, crop box, sample geometry). Only "
             "ROS 2 bags need the topics: section — native recordings carry "
             "their own poses. Any change here forces a fresh dataset directory.",
    )


def _level_params() -> list[Param]:
    """Undo a sensor mount tilt baked into a recording.

    Shared by `label`, `driftcheck` and `generate` because all three must be
    given the *same* answer: rock centers are stored in world coordinates, so
    labelling levelled and generating unlevelled misplaces every one of them.
    The CLI refuses that combination outright, but the form is where a user
    would otherwise never think to look twice.
    """
    return [
        Param("level", "enum", "Undo mount tilt", arg="--level",
              choices=["", "auto", "off", "ground", "manual"],
              help="A sensor bolted on at an angle tilts every point in the "
                   "recording: the floor climbs steadily as you pan, the z-clip "
                   "range spans tens of metres, and a z clip cuts a diagonal "
                   "wedge instead of a horizontal slab. 'auto' is the default "
                   "and normally the right answer — it measures the angle from "
                   "the sensor's own path and the floor, and leaves a recording "
                   "that was already levelled at capture time untouched. "
                   "'ground' insists on a floor fit and fails loudly if it "
                   "cannot get one; 'manual' uses the roll/pitch below; 'off' "
                   "keeps the recording exactly as captured. Leave empty for "
                   "the config's setting. Pass the SAME choice to Label and "
                   "Generate — labels are world coordinates, and a mismatch is "
                   "refused rather than silently misplacing every rock."),
        Param("mount_roll", "float", "Mount roll", arg="--mount-roll", unit="°",
              min=-90.0, max=90.0, step=0.5, advanced=True,
              help="Known mount roll, in the same convention the live rig's IMU "
                   "and Label's own levelling readout report. Setting this "
                   "implies --level manual."),
        Param("mount_pitch", "float", "Mount pitch", arg="--mount-pitch", unit="°",
              min=-90.0, max=90.0, step=0.5, advanced=True,
              help="Known mount pitch (a sensor tipped nose-up by 40° is +40). "
                   "Use this when the ground fit picks the wrong plane, or to "
                   "reproduce an earlier session's angle exactly. Setting this "
                   "implies --level manual."),
    ]


def _profile() -> Param:
    """Which named way of cutting frames a dataset is built with.

    The single biggest lever on a dataset, and until now it lived in four
    look-alike YAML files at the repo root that nobody could tell apart. The
    descriptions ride along so the form says what each one does and when it is
    the wrong choice.
    """
    return Param(
        "profile", "enum", "How to cut frames", arg="--profile",
        choices=list(PROFILES), default=DEFAULT_PROFILE, required=True,
        help="  ".join(
            f"• {p.title}: {p.what} {p.when}" for p in PROFILES.values()),
    )


def _gpu_fraction() -> Param:
    return Param(
        "gpu_fraction", "float", "Cap GPU memory share", arg="--gpu-fraction",
        min=0.05, max=1.0, step=0.05, advanced=True,
        help="Most of the graphics card's memory this job may ever take, as a "
             "fraction — 0.45 means 45%. Only worth setting when something else "
             "is already training on the same card: whichever job asks for "
             "memory second is the one that crashes, and that is usually not "
             "the one at fault. Capping the new job means it fails on its own "
             "account instead of knocking over a sweep that has been going for "
             "hours. Leave empty for no cap.",
    )


def _seg_geometry() -> list[Param]:
    """The whole-frame segmenter's three levels, which used to be unreachable.

    Only the per-point segmenter reads these; the two sliding-window
    classifiers ignore them. Left blank they keep the geometry every
    segmentation run so far was trained with.
    """
    return [
        Param("seg_npoints", "text", "Segmenter level sizes", arg="--seg-npoints",
              repeat=True, nargs=True, advanced=True, placeholder="1024, 256, 64",
              help="Segmenter only. How many points each of the three "
                   "zoom-out levels keeps, biggest first. Blank means the "
                   "built-in 512 128 32, which throws away three quarters of "
                   "a frame at the very first level. Three numbers, "
                   "descending, comma separated."),
        Param("seg_radii", "text", "Segmenter level widths (m)", arg="--seg-radii",
              repeat=True, nargs=True, advanced=True, placeholder="0.1, 0.3, 0.8",
              help="Segmenter only. How wide a ball, in metres, each level "
                   "looks at — finest first. Blank means the built-in 0.25 0.6 "
                   "1.4. The labelled rocks measure 21-68 cm across (mean "
                   "44 cm), so a 0.25 m radius is a half-metre ball that "
                   "swallows a whole rock; smaller values "
                   "let the first level see the surface of a rock rather than "
                   "the rock as one blob. Three numbers, ascending, comma separated."),
        Param("seg_height_ref", "enum", "Segmenter height reference",
              arg="--seg-height-ref", choices=["floor", "base"],
              default=TRAIN_DEFAULTS["seg_height_ref"], advanced=True,
              help="Segmenter only. What counts as height zero for every point. "
                   "\"floor\" measures from the ground the frame itself shows, so "
                   "it stops mattering how high the robot rides above the floor — "
                   "leave it here. \"base\" measures from the robot instead, which "
                   "is what every segmenter before August 2026 was trained with "
                   "and why they read an empty arena on the competition "
                   "recording: the robot sat 0.87-0.97 m above the floor in all "
                   "twelve volleyball recordings and about 0.37 m above it at "
                   "the competition, and a gap that size takes the model's best "
                   "confidence anywhere to 0.003. Pick \"base\" only to "
                   "reproduce an old run."),
    ]


def _bev_geometry() -> list[Param]:
    """The BEV CNN's grid and network size.

    Only the grid model reads these; the point-based models ignore them. The
    defaults are what the 'bev' sweep was defined against, so leaving them
    alone reproduces it.
    """
    return [
        Param("bev_cell", "float", "Grid cell size (m)", arg="--bev-cell",
              default=TRAIN_DEFAULTS["bev_cell"], min=0.02, max=0.5, step=0.01,
              advanced=True,
              help="BEV CNN only. How much ground one cell of the picture "
                   "covers. 0.10 m matches the stored BEV rasters and puts a "
                   "44 cm rock across about four cells. Smaller sees finer "
                   "detail and costs the square of the change in speed."),
        Param("bev_grid", "int", "Grid size (cells)", arg="--bev-grid",
              default=TRAIN_DEFAULTS["bev_grid"], min=32, max=512, advanced=True,
              help="BEV CNN only. How many cells across the square grid is. It "
                   "has to hold a whole frame after training's random heading "
                   "rotation: the furthest point from a frame's centre "
                   "anywhere in the cache is 6.90 m, so 144 cells of 0.10 m "
                   "(reaching 7.2 m either way) clips nothing, while a grid "
                   "sized to the 8x8 m crop box would cut a rotated corner "
                   "off. Must divide evenly by 2 as many times as there are "
                   "levels."),
        Param("bev_width", "int", "Network width", arg="--bev-width",
              default=TRAIN_DEFAULTS["bev_width"], min=8, max=128, advanced=True,
              help="BEV CNN only. How many channels the first level of the "
                   "network carries; each level below doubles it. 32 is about "
                   "1.9 million weights, 16 about half a million. With rock "
                   "only 1.2% of labelled cells, wider is not obviously "
                   "better."),
        Param("bev_depth", "int", "Network levels", arg="--bev-depth",
              default=TRAIN_DEFAULTS["bev_depth"], min=1, max=5, advanced=True,
              help="BEV CNN only. How many times the network halves the grid "
                   "before building it back up. More levels means each cell's "
                   "answer is informed by more of the scene around it."),
        Param("bev_channels", "multi", "Cell measurements", arg="--bev-channels",
              repeat=True, nargs=True, choices=list(BEV_CHANNELS),
              default=list(BEV_CHANNELS), advanced=True,
              help="BEV CNN only. Which measurements of each cell the network "
                   "reads. \"occupied\" and \"count\" are the density pair — "
                   "whether anything came back from this patch of ground, and "
                   "how much. They are the one thing a grid can see that a "
                   "point model cannot, because the point tensor is padded by "
                   "repeating real points and the true count is only used to "
                   "mask them off. A stray return that hit nothing lands in a "
                   "cell of its own with a count of one. Untick both to test "
                   "whether that is really what the grid wins on. The two "
                   "intensity rows are ignored unless reflectivity is also "
                   "ticked as an input channel."),
    ]


def _cache_dir(advanced: bool = True) -> Param:
    return Param(
        "cache_dir", "dir", "Cache folder", arg="--cache-dir",
        default=DEFAULT_CACHE, source="caches", advanced=advanced,
        help="The pooled cache to train from. There is one per way of cutting "
             f"frames (default: {DEFAULT_CACHE}). Pointing this at the wrong "
             "one trains on frames built a different way, and the score will "
             "not compare to anything.",
    )


def _device() -> Param:
    return Param(
        "device", "enum", "Torch device", arg="--device", choices=["", "cuda", "cpu"],
        advanced=True,
        help="Leave on auto unless you want to force CPU (e.g. the GPU is busy "
             "with a training run).",
    )


#: Every architecture the trainer accepts, in the CLI's own sorted order.
#: Quoted from the registry rather than retyped so a fourth model shows up
#: here automatically.
ARCHITECTURE_CHOICES = sorted(ARCHITECTURES)

#: The two sliding-window classifiers. Deliberately separate from the full
#: list: Compare and Report exist to put raw scores side by side, and those are
#: only comparable between models graded on the same candidate spots. The
#: segmenter is graded per point and gets its fair comparison from
#: 'Segmenter vs classifier' instead.
CLASSIFIER_CHOICES = [m for m in ARCHITECTURE_CHOICES
                      if ARCHITECTURES[m][0] == "classify"]

# Back-compat alias used by older call sites.
MODEL_CHOICES = CLASSIFIER_CHOICES


def _models(help: str) -> Param:
    """Which architectures a sweep or report covers.

    A checkbox pair rather than free text: the vocabulary is closed, and a
    typo here costs a whole training sweep before anything complaints.
    Deliberately the two sliding-window classifiers only — see
    :data:`CLASSIFIER_CHOICES` for why the segmenter stays out of these forms.
    """
    return Param(
        "models", "multi", "Models", arg="--models", repeat=True, nargs=True,
        choices=CLASSIFIER_CHOICES, default=list(CLASSIFIER_CHOICES), help=help,
    )


def _features() -> Param:
    """Which channels of the stored sample tensor reach the model.

    Shared by both training commands. The vocabulary comes from
    :data:`rocklabel.dataset.neighborhoods.FEATURES` so the form can never drift from
    what the generator actually writes.
    """
    from ..dataset.neighborhoods import FEATURES

    return Param(
        "features", "multi", "Input channels", arg="--features", repeat=True,
        nargs=True, choices=list(FEATURES), default=list(FEATURES),
        help="The per-point values fed to the network. dx/dy are horizontal "
             "offsets from the sample center, dz is height above the "
             "neighborhood's lowest point, intensity is LiDAR reflectivity. "
             "Untick intensity to train on shape alone — reflectivity is the "
             "channel least likely to survive a change of surface, and a model "
             "that leans on it learns your test surface rather than what a rock "
             "is. Selection happens inside the model, so no dataset needs "
             "regenerating and any two selections stay directly comparable on "
             "the same cache. PointNet++ groups points by position and so needs "
             "dx, dy and dz; PointNet takes any subset.",
    )


#: The three live-rig region flags, shared by every command that scores points.
def _region_params(advanced: bool = False) -> list[Param]:
    return [
        Param("z_min", "float", "Region z min", arg="--z-min", unit="m",
              min=-5.0, max=2.0, step=0.1, advanced=advanced,
              help="Lower edge of the band kept around the sensor, in meters "
                   "relative to the sensor. The handheld rig sits ~1 m above the "
                   "floor, so -1.5 puts the floor comfortably inside the band."),
        Param("z_max", "float", "Region z max", arg="--z-max", unit="m",
              min=-3.0, max=4.0, step=0.1, advanced=advanced,
              help="Upper edge of the band. Keeping this below the sensor "
                   "(-0.5) throws away walls and ceiling before they ever reach "
                   "the model — the single biggest speedup available."),
        Param("max_range", "float", "Max range", arg="--max-range", unit="m",
              min=0.0, max=30.0, step=0.5, advanced=advanced,
              help="Horizontal radius around the sensor to keep. 0 disables it. "
                   "8 m covers a room; larger values pull in far walls that cost "
                   "time and teach the model nothing."),
    ]


def _floating_params(advanced: bool = False) -> list[Param]:
    """Phantom-point filter, shared by the record and live/replay cards."""
    return [
        Param("max_height_above_ground", "float", "Max height above ground",
              arg="--max-height-above-ground", unit="m",
              min=0.1, max=5.0, step=0.1, advanced=advanced,
              help="Throws away a point sitting more than this far above the "
                   "ground directly beneath it. The sensor's shallowest beam "
                   "rings skim the floor several metres out and every so often "
                   "report a distance shorter than the real one, which drops "
                   "that return into mid-air; stacked over a run they build the "
                   "fog of floating specks over the arena. Measured on the "
                   "competition recording the 0.5 m default clears 86% of them "
                   "and does not lose a single labelled rock return (the tallest "
                   "rock in any recording stands 0.44 m off its own base). It "
                   "also strips walls and other tall structure out of the "
                   "accumulated view — raise it, or untick it below, if you want "
                   "that scenery back."),
        Param("floating_cell", "float", "Ground-estimate column",
              arg="--floating-cell", unit="m",
              min=0.2, max=5.0, step=0.1, advanced=advanced,
              help="Width of the square column used to work out where the "
                   "ground is under each point. Wider still finds the ground "
                   "beside a big obstacle; narrower follows steep terrain more "
                   "closely but has fewer points to judge from. 1 m is the "
                   "measured sweet spot."),
        Param("keep_floating", "bool", "Keep floating points",
              arg="--keep-floating", advanced=advanced,
              help="Turns the phantom-point filter off entirely and keeps every "
                   "return no matter how high it hangs. Use it to see the raw "
                   "problem, or when you actually want walls and ceiling in the "
                   "accumulated cloud."),
    ]


_HANDHELD = Preset(
    "Floor-anchored rock band",
    "Keep 10 cm below through 60 cm above the measured floor. This works "
    "whether the sensor is handheld or mounted on the robot. Right for the "
    "sliding-window classifiers (PointNet, PointNet++), which look at one "
    "half-metre ball at a time and do not care how tall the band is.",
    {"floor_band": "-0.10, 0.60", "max_range": 8.0},
)

_SEG_SLAB = Preset(
    "Thin slab (segmenter)",
    "Keep 5 cm below through 25 cm above the measured floor. The per-point "
    "segmenter reads the whole band in one go, and it has only ever been "
    "trained on the arena recordings, whose frames hold about 20 cm of "
    "anything. Measured on the competition recording, the wider band above "
    "hands it 0.70 m of structure and it finds nothing at all; this one gets "
    "it back to hundreds of detections a pass. Use it whenever the model name "
    "ends in _seg.",
    {"floor_band": "-0.05, 0.25", "max_range": 8.0},
)


# --------------------------------------------------------------------------- #
# The catalog
# --------------------------------------------------------------------------- #
COMMANDS: list[Command] = [
    # ---------------------------------------------------------------- capture
    Command(
        id="record", bin="rocklabel", sub="record", stage="capture", gui=True,
        tier="core",
        panel=True,
        icon="●",
        title="Record",
        tagline="Capture the live sensor straight to an .mcap.",
        what="Runs the full live rig — UDP ingest from the SICK multiScan, IMU "
             "de-rotation, scan-to-map SLAM, 2.5D Kalman surface — and starts "
             "writing to disk immediately. The 3D window opens so you can watch "
             "what you are capturing.",
        why="The front of the pipeline for your own runs. Everything downstream "
            "(label, generate, train, replay) reads the native format it writes, "
            "so no conversion step is ever needed.",
        notes=[
            "Recording starts the moment the window opens. S stops it and "
            "finalizes the file; pressing S again begins a NEW recording — if "
            "you named the output explicitly, give each press a fresh name or "
            "the take is overwritten. There is no pause.",
            "Use 'Live view' instead if you want to look before you commit to "
            "writing a file.",
            "--headless works over SSH: no window, prints throughput once a second.",
        ],
        params=[
            Param("out_pos", "outpath", "Output file", placeholder="recordings/myrun.mcap",
                  help="Where to write. A bare name ('myrun') lands in "
                       "recordings/ as myrun.mcap. Leave empty and the rig "
                       "auto-names it recordings/lidar_<timestamp>.mcap."),
            Param("source", "enum", "Source", arg="--source", choices=["sim", "udp"],
                  default="udp",
                  help="'udp' is the real SICK multiScan; 'sim' generates synthetic "
                       "terrain so you can exercise the pipeline with no hardware. "
                       "The command line itself falls back to 'sim' when this flag "
                       "is omitted — this form pre-selects 'udp' because the real "
                       "sensor is what Record is for."),
            Param("model", "path", "Live model", arg="--model", source="checkpoints",
                  help="Optional. Score the live cloud with a trained checkpoint "
                       "while recording, so you can see predictions on the rocks "
                       "as you capture them."),
            *_region_params(),
            Param("floor_band", "text", "Floor band (m)", arg="--floor-band",
                  repeat=True, nargs=True, placeholder="-0.05, 0.6",
                  help="Crop band measured from the DETECTED FLOOR instead of "
                       "the sensor: two numbers, metres below and above ground — "
                       "'-0.05, 0.6' keeps 5 cm below to 60 cm above the floor. "
                       "It does not care how high you hold the rig, so it beats "
                       "the z band whenever the sensor height wanders during a "
                       "take. Needs levelling, which is on by default."),
            *_floating_params(),
            Param("sensor_ip", "text", "Sensor IP", arg="--sensor-ip", advanced=True,
                  placeholder="10.11.10.3",
                  help="Only if the sensor is not at the configured default."),
            Param("udp_port", "int", "UDP port", arg="--udp-port", advanced=True,
                  min=1, max=65535,
                  help="Port the sensor streams Compact data to. sick_scan_xd "
                       "defaults to 2115."),
            Param("cell_size", "float", "Surface cell size", arg="--cell-size", unit="m",
                  min=0.01, max=0.5, step=0.01, advanced=True,
                  help="Edge length of one heightmap cell. Smaller = finer surface, "
                       "more memory."),
            Param("no_slam", "bool", "Disable SLAM", arg="--no-slam", advanced=True,
                  help="Turn off scan-to-map odometry. Only correct if the sensor "
                       "never moves — otherwise the map smears."),
            Param("no_imu", "bool", "Disable IMU", arg="--no-imu", advanced=True,
                  help="Skip IMU de-rotation."),
            Param("yaw_only", "bool", "Yaw-only IMU", arg="--yaw-only", advanced=True,
                  help="Apply only the yaw component of the IMU rotation."),
            Param("headless", "bool", "Headless", arg="--headless", advanced=True,
                  help="No 3D window — prints stats instead. For SSH sessions."),
            Param("duration", "float", "Duration", arg="--duration", unit="s",
                  min=0, step=10, advanced=True,
                  help="Headless only: stop after this many seconds. 0 = until "
                       "you stop the job."),
        ],
        presets=[_HANDHELD, _SEG_SLAB],
    ),
    Command(
        id="live", bin="rocklabel", sub="live", stage="deploy", gui=True,
        tier="core",
        panel=True,
        icon="◉",
        title="Live view",
        tagline="Watch the sensor — or replay a file — with optional live predictions.",
        what="The same live pipeline as Record, minus the auto-recording. Point it "
             "at the sensor to look around, or at an .mcap with --play to replay a "
             "recording through the identical pipeline with a transport bar. With "
             "--model it scores the freshest scan continuously and colors points by "
             "rock probability.",
        why="This is where a trained model actually gets used, and the fastest way "
            "to sanity-check a checkpoint against reality before you trust it.",
        notes=[
            "Each pass scores the newest raw scan, not the accumulated map — the "
            "models are trained on single ~20 ms scans, and feeding them the "
            "ever-densifying fused map made predictions decay over time.",
            "Scored centers merge into a persistent per-voxel prediction map, so "
            "coverage builds up as you sweep the room.",
            "The Model card's Display dropdown has three views: raw confidence, "
            "detections at the threshold, and rock outlines — which groups the "
            "detections into clumps and draws a polygon around each one, "
            "ignoring clumps too small to be a rock. Link distance and the "
            "minimum clump size are live knobs in the panel, on the 3D window "
            "and in the browser alike.",
            "When watching the live sensor, S starts a recording at any moment "
            "(it does nothing while a replay is running). V cycles height → "
            "reflectivity → stretched reflectivity → model coloring, the last "
            "only when a checkpoint is loaded.",
        ],
        params=[
            Param("play", "path", "Replay a recording", arg="--play", source="recordings",
                  help="Replay this file instead of reading the sensor. Gives you "
                       "play/pause and a seek bar."),
            Param("speed", "float", "Playback speed", arg="--speed", unit="x",
                  default=1.0, min=0.0, max=8.0, step=0.05,
                  help="Replay only: how fast the file plays, as a multiple of "
                       "real time. 1 is real time, 2 is twice as fast, 0.25 is "
                       "quarter-speed slow motion, and 0 means no pacing at "
                       "all — run as fast as the machine can fuse the frames. "
                       "Nothing is skipped or repeated at any speed. You can "
                       "also change it mid-run from the Speed dropdown in the "
                       "replay transport bar of the live control panel."),
            Param("source", "enum", "Source", arg="--source", choices=["sim", "udp"],
                  default="udp",
                  help="Ignored when replaying. 'udp' is the real sensor; 'sim' is "
                       "synthetic terrain for testing with no hardware. The command "
                       "line itself falls back to 'sim' when this flag is omitted — "
                       "this form pre-selects 'udp' because the real sensor is what "
                       "Live view is for."),
            Param("model", "path", "Model checkpoint", arg="--model", source="checkpoints",
                  help="A best.pt from training. Adds the 'model' color mode and "
                       "the whole Model panel in the viewer."),
            Param("compare_model", "path", "Compare against", arg="--compare-model",
                  source="checkpoints",
                  help="Optional SECOND checkpoint. Opens a second window on the "
                       "same scene scored by this model, so you can watch two "
                       "checkpoints disagree about the same rock in real time. "
                       "Both windows share one set of settings — region, "
                       "threshold, display mode, rock outlines — so the model is "
                       "the only thing that differs between them. With 'Browser "
                       "control panel' on you can also open, close and re-pick "
                       "both models while it is running. Pick one of the "
                       "'Geometric traversability' entries here to put the "
                       "robot's own traversability cost (with or without "
                       "memory) beside a network."),
            *_region_params(),
            Param("floor_band", "text", "Floor band (m)", arg="--floor-band",
                  repeat=True, nargs=True, placeholder="-0.05, 0.6",
                  help="Crop band measured from the DETECTED FLOOR instead of "
                       "the sensor: two numbers, metres below and above ground. "
                       "It does not care how high you hold the rig, so it beats "
                       "the z band whenever the sensor height wanders. Needs "
                       "levelling, which is on by default."),
            *_floating_params(),
            Param("map_mode", "enum", "Accumulated cloud", arg="--map-mode",
                  choices=["robot", "frames", "carve"], default="robot",
                  help="What the cloud on screen is, and what the models score. "
                       "'robot' is the robot's own map, as cardinal-perception "
                       "builds it on Lance: one point per 2 cm, returns added "
                       "within 2.5 m of the sensor, and any point a later beam "
                       "passes through deleted - so phantom returns, dust and "
                       "moved soil are carved away and the surface comes out "
                       "smooth. 'frames' is the old view: the most recent scans "
                       "as they came, phantoms and all, until they age out. "
                       "'carve' is the experimental cautious carving map below."),
            Param("score_from", "enum", "Models score", arg="--score-from",
                  choices=["map", "scans"], default="map",
                  help="'map' feeds every model the robot's map the viewer "
                       "shows (needs 'Accumulated cloud' = robot; otherwise it "
                       "falls back to scans), so nothing the beams carved away "
                       "reaches a model. 'scans' feeds the freshest raw scans, "
                       "which is what the networks were trained on. Switchable "
                       "while running from the browser panel ('Score from')."),
            Param("carve", "bool", "Ray carving (experimental)", arg="--carve",
                  advanced=True,
                  help="Changes what the accumulated cloud *is*. Normally it "
                       "keeps the last N frames and drops the oldest, so a "
                       "phantom fades out only once it ages off the end. With "
                       "this on it keeps one map of the whole space. Repeated "
                       "credible free-space observations can retract a voxel; "
                       "nearby returns support it. Every observation keeps its "
                       "source viewpoint even when computation is batched. Keep "
                       "this opt-in until the labelled Lance per-rock audit "
                       "passes. The viewer's 'Accum frames' knob has no effect."),
            Param("carve_voxel", "float", "Carving resolution", arg="--carve-voxel",
                  unit="m", min=0.01, max=0.5, step=0.01, advanced=True,
                  help="Map cell size for ray carving. Finer keeps more detail "
                       "and costs more time on every fold. 0.05 m is the default "
                       "and what the measurements above used."),
            Param("carve_interval", "float", "Carving interval", arg="--carve-interval",
                  unit="s", min=0.05, max=5.0, step=0.05, advanced=True,
                  help="How often pooled scans are folded into the carved map. "
                       "The sensor sends about 225 telegrams a second and carving "
                       "is scheduled in batches. Each telegram retains its own "
                       "viewpoint and evidence group. Raise it if the display "
                       "stutters; lower it for a map that reacts faster."),
            Param("carve_evidence_group", "float", "Carve evidence group",
                  arg="--carve-evidence-group", unit="s", min=0.01, max=1.0,
                  step=0.01, advanced=True,
                  help="Time span counted as one independent evidence vote. "
                       "Separate from scheduling so fold latency cannot silently "
                       "change support/removal thresholds."),
            Param("carve_assumed_pose_uncertainty", "float",
                  "Assumed pose uncertainty",
                  arg="--carve-assumed-pose-uncertainty", unit="m", min=0.0,
                  max=1.0, step=0.005, advanced=True,
                  help="Fallback only when the source has no measured pose "
                       "uncertainty. Leave blank to disable destructive carving "
                       "for unknown-quality poses. Zero treats replay poses as "
                       "exact and should be an explicit experiment choice."),
            Param("carve_confirm_observations", "int", "Carve confirmations",
                  arg="--carve-confirm-observations", min=1, max=20, advanced=True,
                  help="Independent supporting observations needed to confirm a voxel."),
            Param("carve_tentative_contradictions", "int", "Tentative contradictions",
                  arg="--carve-tentative-contradictions", min=1, max=20, advanced=True,
                  help="Independent free-space observations needed to remove a tentative voxel."),
            Param("carve_confirmed_contradictions", "int", "Confirmed contradictions",
                  arg="--carve-confirmed-contradictions", min=1, max=20, advanced=True,
                  help="Independent free-space observations needed to remove confirmed geometry."),
            Param("color_mode", "enum", "Initial coloring", arg="--color-mode",
                  choices=["", "height", "reflectivity", "reflectivity_stretch",
                           "model"],
                  help="What points are colored by on open. 'reflectivity' is the "
                       "sensor's calibrated full scale, so colors compare across "
                       "frames; 'reflectivity_stretch' spreads each frame's own "
                       "brightness range across the ramp — the best rock/ground "
                       "contrast indoors. 'model' needs a checkpoint. V cycles "
                       "through all of them at runtime."),
            Param("score_interval", "float", "Scoring interval", arg="--score-interval",
                  unit="s", min=0.1, max=5.0, step=0.1, advanced=True,
                  help="Seconds between scoring passes. A pass costs 9-20 ms on "
                       "the RTX 2000, so 0.5 leaves the GPU almost idle."),
            Param("clear_looked_through", "bool",
                  "Forget predictions the beams go through",
                  arg="--clear-looked-through",
                  help="Remembered detections are only ever replaced by scoring "
                       "that exact spot again, so a false one hanging in mid-air "
                       "stays on the map for the rest of the run — seeing the "
                       "floor underneath it later does not touch it. With this "
                       "on, a remembered detection is taken back once later "
                       "beams have passed straight through where it sits and "
                       "come back from further away. It never changes what the "
                       "model says this pass, and it leaves alone anything "
                       "nothing has looked through. Measured on the competition "
                       "recording it is safe but small: a few percent of the "
                       "wrongly-claimed ground, never the weakest rock, and at "
                       "most a few percent of one rock's cells, because "
                       "most of the false detections there sit on the ground "
                       "rather than above it. Also a tick-box in the viewer and "
                       "in the browser panel, so you can turn it on mid-run. "
                       "Map evaluation is the card that measures it."),
            Param("clear_separation", "float", "Clearing: height above the ground",
                  arg="--clear-separation", unit="m", min=0.05, max=1.0,
                  step=0.01, default=0.20, advanced=True,
                  help="How far above the local ground a detection has to stand "
                       "before clearing will consider it at all. The rocks "
                       "measured here are 0.10-0.15 m tall, so below about 0.15 "
                       "this starts taking the tops off real ones."),
            Param("clear_free_windows", "float", "Clearing: contradictions needed",
                  arg="--clear-free-windows", min=1.0, max=10.0, step=1.0,
                  default=3.0, advanced=True,
                  help="How many separate sweeps have to send a beam through a "
                       "spot and get something back from beyond it before the "
                       "detection there is dropped. A fresh return puts "
                       "evidence back, so an obstacle coming into view again is "
                       "restored rather than lost."),
            *_level_params(),
            _device(),
            Param("record", "outpath", "Record from launch", arg="--record", advanced=True,
                  placeholder="recordings/myrun.mcap",
                  help="Also start recording immediately, as if you had pressed S."),
            Param("sensor_ip", "text", "Sensor IP", arg="--sensor-ip", advanced=True),
            Param("udp_port", "int", "UDP port", arg="--udp-port", advanced=True,
                  min=1, max=65535),
            Param("no_slam", "bool", "Disable SLAM", arg="--no-slam", advanced=True,
                  help="Only correct if the sensor never moves."),
            Param("no_crop", "bool", "Disable crop", arg="--no-crop", advanced=True,
                  help="Keep every point that arrives, including walls and ceiling."),
            Param("headless", "bool", "Headless", arg="--headless", advanced=True),
            Param("duration", "float", "Duration", arg="--duration", unit="s",
                  min=0, step=10, advanced=True,
                  help="Headless only: stop after this many seconds. 0 = until "
                       "you stop the job."),
        ],
        presets=[_HANDHELD, _SEG_SLAB],
    ),
    Command(
        id="lance-replay", bin="rocklabel", sub="lance-replay", stage="deploy",
        tier="core",
        icon="🛰",
        title="Replay through Lance",
        tagline="Replay a robot recording through Lance's own mapping, with up to "
                "four map models scoring the map it builds. Watch and steer it in "
                "Foxglove.",
        what="Plays the recording's raw lidar and IMU into cardinal-perception — "
             "the robot's real localisation and mapping code, run fresh from the "
             "Lance ROS workspace with the team's lance2_perception replay "
             "preset — and runs a map model on the map it builds, about once a "
             "second, as the map grows. Nothing the robot recorded on the day "
             "(its poses or its saved map) is used. The robot's map and the "
             "model's rock calls are published as ROS topics and shown in "
             "Foxglove.",
        why="To see what a map model would do on the robot: on the map Lance "
            "itself builds, at the rate it builds it, rather than on rocklabel's "
            "own accumulation (which is what Live view and the arena grading "
            "use).",
        notes=[
            "Only robot recordings work: a ROS 2 bag with /multiscan/lidar_scan "
            "and /multiscan/imu. Today that is the competition run. The "
            "volleyball recordings are lidarrig files with no robot topics, and "
            "the job refuses them with that reason.",
            "Only single-output map models (the mapnet runs) load. The "
            "three-kind rock/crater/trench model and the per-point classifiers "
            "are refused up front.",
            "Foxglove, once: Layouts → Import from file → "
            "rocklabel/lancereplay/foxglove-layout.json. It is the Lance team's "
            "layout with a ROCK MODEL tab in front, and it works for any models "
            "you pick here, so you import it again only when this file says the "
            "layout was rebuilt.",
            "Each run: tick 'Open Foxglove', or connect to ws://localhost:8766 "
            "by hand. ROCK MODEL has four tabs: Replay (height and model 1's "
            "confidence side by side), Compare (models 1-4 in a grid, cameras "
            "moving together), Overlay (every model's rock outlines on one map, "
            "in its own colour: m1 orange, m2 cyan, m3 lime, m4 magenta) and "
            "Stats.",
            "Every tab has the controls down the left: pause/resume and speed "
            "buttons, Model settings (threshold, outline settings, pause the "
            "model, scoring interval; changes apply at once) and readouts "
            "(position in the recording, real speed, rocks per model). In any "
            "3D view, the panel's settings switch each layer on and off and "
            "change what the points are coloured by: 'prob' for confidence, "
            "'height' for height above the floor.",
            "The robot's map is tilted about 2-2.6° (Lance runs with gravity "
            "alignment off), so each map is levelled with a ground-plane fit "
            "before scoring. While the robot sits parked at the start, the map "
            "is too small to measure, so the first readings are unlevelled.",
            "Lance's map keeps one point per 2 cm voxel, added within 2.5 m of "
            "the robot, so it is far sparser per cell than the raw returns the "
            "map models were trained on. These scores are not graded against "
            "the arena labels yet.",
            "Stop ends the whole ROS replay. Change the models by stopping and "
            "running again. Rewinding is not offered: Lance's map only grows, "
            "so a rewound replay would score a map from the future.",
        ],
        params=[
            Param("recording", "path", "Robot recording", source="recordings",
                  help="A ROS 2 bag from the robot. Leave empty for the "
                       "competition run (recordings/archive/misc/"
                       "lance_raw_data_2026_05_20-12_50_53_0.mcap)."),
            Param("checkpoint", "path", "Map model(s)", arg="--checkpoint",
                  source="map_models", repeat=True, nargs=True,
                  help="One map-model final.pt, or up to four to compare side by "
                       "side (m1, m2, ... in the order picked). The 'sim:' groups "
                       "are the models trained in lanceDataSim/simdata. Leave "
                       "empty for the hand-over model, final-deploy-vb+arena+sim67."),
            Param("average", "bool", "Average them into one", arg="--average",
                  help="Score the picked models as one averaged model (m1) instead "
                       "of comparing them."),
            Param("rate", "float", "Playback speed", arg="--rate", unit="x",
                  default=1.0, min=0.1, max=4.0, step=0.25,
                  help="A multiple of real time. Perception keeps up at 1-2x; "
                       "the competition run is 35 minutes long."),
            Param("threshold", "float", "Threshold", arg="--threshold", default=0.5,
                  min=0, max=1, step=0.05,
                  help="Starting threshold for detections and rock outlines. "
                       "Change it live in Foxglove's Model settings panel."),
            Param("open_foxglove", "bool", "Open Foxglove", arg="--open-foxglove",
                  help="Open the Foxglove app connected to this replay once it "
                       "is up."),
            Param("tta", "bool", "Average rotations", arg="--tta",
                  help="Also score the map rotated and mirrored, and average. "
                       "Eight times the model work per scoring."),
            Param("period", "float", "Score every", arg="--period", unit="s",
                  default=1.0, min=0.2, max=30, advanced=True,
                  help="Wall-clock seconds between model scorings. Also live "
                       "in Foxglove's Model settings."),
            Param("paused", "bool", "Start paused", arg="--paused", advanced=True,
                  help="Load everything but hold playback; press Pause / resume "
                       "in Foxglove to start."),
            Param("robot", "enum", "Robot", arg="--robot", choices=["lance2", "lance1"],
                  default="lance2", advanced=True,
                  help="Which robot's perception settings and body to use. The "
                       "competition run was Lance 2."),
            Param("port", "int", "Foxglove port", arg="--port", default=8766,
                  min=1024, max=65535, advanced=True,
                  help="The dashboard itself is on 8765. Two replays at once "
                       "need different ports."),
            Param("ros_ws", "dir", "Lance ROS workspace", arg="--ros-ws", advanced=True,
                  placeholder="~/Documents/lanceDataSim",
                  help="The built workspace holding cardinal-perception and the "
                       "lance launch files."),
        ],
        long_running=True,
    ),
    # ---------------------------------------------------------------- triage
    Command(
        id="inspect", bin="rocklabel", sub="inspect", stage="triage", tier="tool",
        icon="🔍",
        title="Inspect",
        tagline="Print topics, fields, TF frames and time span of a recording.",
        what="Reads a recording's index and first messages and prints everything "
             "you need to configure the rest of the pipeline: every topic with "
             "message counts and schemas, each PointCloud2 topic's frame and "
             "fields, whether intensity is present, the TF tree, and the time span.",
        why="Always the first thing to run on a recording you did not make "
            "yourself. For a ROS 2 bag its output is what you copy into "
            "config.yaml; for a native recording it confirms poses and "
            "reflectivity survived.",
        notes=[
            "Read-only and fast — it never decodes the whole file.",
            "For native lidarrig recordings it also dumps the rig config that was "
            "embedded at record time.",
        ],
        params=[_recording(), _config(advanced=False)],
    ),
    Command(
        id="trim", bin="rocklabel", sub="trim", stage="triage", tier="tool",
        icon="✂",
        title="Trim",
        tagline="Shrink a huge recording, cut a time window, or salvage a broken one.",
        what="Copies only the LiDAR and TF topics — plus any extra topic you name "
             "— into a new, properly indexed .mcap, optionally keeping just a time "
             "window. Because it reads sequentially it also recovers truncated "
             "files that no other tool will open.",
        why="Competition bags carry cameras and telemetry and reach tens of GB "
            "when only the LiDAR topic matters. Trim typically takes an order of "
            "magnitude off. It is also the fix for a recorder killed mid-write "
            "('no summary section' / RecordLengthLimitExceeded).",
        notes=[
            "--start-s / --end-s are seconds from the start of the recording, so "
            "'skip the first two minutes' is --start-s 120.",
            "TF topics are exempt from the time window, so pose lookups still "
            "work at its edges.",
            "Label against the trimmed file and keep using it downstream — labels "
            "are tied to the recording they were made on.",
        ],
        params=[
            _recording(),
            Param("out", "outpath", "Output file", arg="--out", required=True,
                  placeholder="recordings/run.lidar.mcap",
                  help="The new .mcap to write. Never the same path as the input."),
            Param("start_s", "float", "Start at", arg="--start-s", unit="s", min=0, step=1,
                  help="Drop everything before this many seconds into the recording."),
            Param("end_s", "float", "End at", arg="--end-s", unit="s", min=0, step=1,
                  help="Drop everything after this many seconds into the recording."),
            Param("topic", "text", "Extra topics", arg="--topic", repeat=True, advanced=True,
                  placeholder="/imu/data, /odom",
                  help="Comma-separated extra topics to keep. LiDAR and TF are "
                       "always kept."),
            Param("all_topics", "bool", "Keep every topic", arg="--all-topics", advanced=True,
                  help="Trim by time only, keeping all topics. Use when you are "
                       "salvaging a broken file rather than shrinking a fat one."),
            _config(),
        ],
        long_running=True,
    ),
    Command(
        id="selfhits", bin="rocklabel", sub="selfhits", stage="triage", tier="tool",
        icon="🤖",
        title="Remove robot self-hits",
        tagline="Delete the points the LiDAR sees of the robot carrying it.",
        what="On a competition run the sensor is bolted to the robot, so part of "
             "every sweep lands on the machine itself. Those returns sit at a "
             "fixed spot relative to the sensor, but once each sweep is placed "
             "into the world they smear into a long trail following wherever the "
             "robot drove. This writes a new recording with them gone, copying "
             "everything else through untouched.",
        why="Reach for it on the raw competition recordings, where the robot's "
            "own body sits on top of the terrain you are trying to look at and "
            "label. The original file is never modified - you get a clean copy "
            "to work from.",
        notes=[
            "Start with 'Just measure' ticked. It reports how far the robot's own "
            "structure actually reaches and tells you the radius to use, instead "
            "of you having to guess.",
            "The radius works because the sensor is mounted above the ground: real "
            "terrain physically cannot come closer than the mount height, so "
            "anything inside the sphere can only be the robot.",
            "Expect a big number - on the Lunabotics runs about 40% of all points "
            "are the robot, because it fills a large part of the sensor's view.",
            "Only points are removed. Every topic, message, timestamp and pose is "
            "copied through, so the cleaned file drops straight into labelling and "
            "dataset generation.",
        ],
        params=[
            _recording(),
            Param("out", "outpath", "Output file", arg="--out",
                  placeholder="recordings/run.clean.mcap",
                  help="The new .mcap to write. Never the same path as the input. "
                       "Not needed when you are only measuring or doing a dry run."),
            Param("radius", "float", "Robot radius", arg="--radius", unit="m",
                  default=_SELFHIT_RADIUS, min=0.0, max=5.0, step=0.05,
                  help="Throw away every point closer than this to the sensor. "
                       "Anything within it is the machine the sensor is bolted "
                       "to, because real ground is at least a mount height away."),
            Param("handheld", "bool", "Carried by hand", arg="--handheld",
                  help="Tick this for a recording made by walking around "
                       "holding the sensor. The person holding it shows up as "
                       "a tall smeared blob that follows the path. This also "
                       "removes everything from the sensor back 1.6 m and "
                       "0.8 m to either side, which is where they stand. On "
                       "the 2026-11-14 volleyball recordings that was 17-40% "
                       "of all points. Leave it off for the robot, where the "
                       "ground behind the sensor is real."),
            Param("measure", "bool", "Just measure", arg="--measure",
                  help="Write nothing. Reports how far the robot's own structure "
                       "reaches and what radius to use. Run this first."),
            Param("dry_run", "bool", "Dry run", arg="--dry-run",
                  help="Write nothing, but report exactly how many points the "
                       "current radius would remove."),
            Param("box", "text", "Extra boxes", arg="--box", repeat=True,
                  sep=";", advanced=True,
                  placeholder="0.5,1.0,-0.3,0.3,-0.2,0.2",
                  help="Also remove points inside a box in sensor coordinates, "
                       "given as x0,x1,y0,y1,z0,z1 in meters. For a part that "
                       "sticks out past the radius, like a mast or a raised "
                       "blade. Separate several boxes with a semicolon."),
            _config(),
        ],
        long_running=True,
    ),
    Command(
        id="fixpath", bin="rocklabel", sub="fixpath", stage="triage", tier="tool",
        icon="🧭",
        title="Fix robot path",
        tagline="Rebuild a jumpy onboard path from the IMU and track encoders.",
        what="The Lance robot's own position estimate on the volleyball runs "
             "jumps 10-40 cm at a time and slides sideways, which a tracked "
             "robot cannot do, so every scan lands slightly in the wrong place "
             "and small rocks smear into nothing. This writes a new recording "
             "whose path takes quick turns from the IMU and quick moves from "
             "the track encoders, and only lets the onboard estimate pull it "
             "back slowly. Everything except the robot's pose is copied "
             "through untouched.",
        why="Mostly superseded by 'Re-solve robot path', which measured far "
            "better on the Oct 3 volleyball runs. This one still pulls its "
            "heading back to the robot's own every couple of seconds, and on "
            "open sand that heading is the broken part: here it made the "
            "ground layer thicker on runs 1, 2 and 4. Kept for comparison. "
            "Needs the IMU and both track encoder topics in the recording.",
        notes=[
            "Order matters: Remove self-hits, then Fix robot path, then Keep "
            "closest views - that last step places points using the path, so "
            "it has to see the fixed one.",
            "Height, roll and pitch stay as the robot recorded them: it really "
            "does rock over the sand, and smoothing that made things worse.",
            "Re-solving the path with 'Solve poses' made these runs worse; this "
            "is the one that helped.",
            "Track counters that reset mid-run are detected and skipped.",
        ],
        params=[
            _recording(),
            Param("out", "outpath", "Output file", arg="--out",
                  placeholder="recordings/run.fixpath.mcap",
                  help="The new .mcap to write. Never the same path as the input. "
                       "Not needed for a dry run."),
            Param("blend", "float", "Blend time", arg="--blend", unit="s",
                  default=_FIXPATH_BLEND, min=0.25, max=30.0, step=0.25,
                  help="How slowly the onboard estimate pulls the rebuilt path "
                       "back. 2 s measured best; much longer lets encoder "
                       "slip build up, much shorter brings the jumps back."),
            Param("dry_run", "bool", "Dry run", arg="--dry-run",
                  help="Write nothing, but report how much the path changes."),
            Param("scale", "float", "Metres per encoder count", arg="--scale", unit="m",
                  default=_FIXPATH_SCALE, min=0.0001, max=0.05, step=0.0005,
                  advanced=True,
                  help="Track travel per encoder count. Only roughly known; the "
                       "slow correction absorbs the error."),
            _config(),
        ],
        long_running=True,
    ),
    Command(
        id="trackslam", bin="rocklabel", sub="trackslam", stage="triage", tier="tool",
        icon="🛰",
        title="Re-solve robot path",
        tagline="Fit the scans together, guided by the IMU and tracks.",
        what="On open sand the robot's own position estimate falls apart: on "
             "the Oct 3 volleyball runs it claims 45% of its motion is "
             "sideways, speeds up to 2 m/s and nearly 300 m of driving in a "
             "three-minute run, so every rock smears. The arena does not have "
             "this problem because its walls give the robot something to hold "
             "on to. This re-solves the path by fitting each scan onto the "
             "map built so far, using the IMU for which way the robot faces "
             "and the track encoders for how far it moved - the two things "
             "the sand cannot tell the scans. Only the robot's pose changes; "
             "everything else is copied through.",
        why="Reach for it on any robot recording from open ground where rocks "
            "look smeared or doubled. Measured on Oct 3 volleyball runs 2, 4, "
            "9 and 12, the thickest 10% of the ground layer out to 8 m went "
            "from 34-51 cm to 4 cm, and the rocks came out as compact bumps; "
            "run 1 tied. It takes about 40% of the recording's length to run. "
            "Needs the IMU and both track encoder topics.",
        notes=[
            "Order matters: Remove self-hits, then Re-solve robot path, then "
            "Keep closest views - that last step places points using the path.",
            "Labels made on the old path do not line up with the new one; "
            "label the re-solved recording.",
            "Use this instead of 'Fix robot path', not as well as it.",
            "The summary prints the ground-layer thickness before and after - "
            "if it did not drop, keep the original.",
        ],
        params=[
            _recording(),
            Param("out", "outpath", "Output file", arg="--out",
                  placeholder="recordings/run.trackslam.mcap",
                  help="The new .mcap to write. Never the same path as the input. "
                       "Not needed for a dry run."),
            Param("dry_run", "bool", "Dry run", arg="--dry-run",
                  help="Solve and print the before/after numbers, but write nothing."),
            Param("stride", "int", "Use every Nth scan", arg="--stride",
                  default=_TRACKSLAM_STRIDE, min=1, max=10, step=1, advanced=True,
                  help="The robot scans about 20 times a second; 2 keeps 10 a "
                       "second, which is plenty. 1 is slower and slightly sharper."),
            Param("scale", "float", "Metres per encoder count", arg="--scale", unit="m",
                  default=_FIXPATH_SCALE, min=0.0001, max=0.05, step=0.0005,
                  advanced=True,
                  help="Track travel per encoder count. Only roughly known; the "
                       "scans correct what they can see."),
            Param("lock_heading", "bool", "Hold heading to the IMU", arg="--lock-heading",
                  help="Take which way the robot faces from the IMU alone and let "
                       "the scans fix only position and tilt. Reach for it when a "
                       "run shows the net, people or rocks in two places - that is "
                       "the scans turning the robot the wrong way while there was "
                       "little upright in view. On Oct 3 run 5 it cut the area "
                       "taken by upright objects by 42%; on run 4 it made it 23% "
                       "worse and on run 7 it tied, so it is off by default. Try "
                       "it on a bad run and keep whichever looks sharper."),
            _config(),
        ],
        long_running=True,
    ),
    Command(
        id="nearview", bin="rocklabel", sub="nearview", stage="triage", tier="tool",
        icon="🔭",
        title="Keep closest views",
        tagline="Remove the raised streaks that far-away returns smear across the arena.",
        what="A LiDAR return gets less accurate the further it travels: far out the "
             "beam skims the ground at a shallow angle, and a degree of robot tilt "
             "lifts the point well off the floor. Fused over a run these pile up "
             "into long raised streaks, while the same patch seen up close reads "
             "flat. This writes a new recording that keeps, for each small patch "
             "of ground, only the views taken from close to it.",
        why="Reach for it after removing self-hits, when the arena is covered in "
            "raised streaks that look like rocks but are not. On the Lance "
            "volleyball runs it removes about 80% of the false raised points "
            "while keeping 99% of the floor covered. The original file is never "
            "modified.",
        notes=[
            "Everything closer than 'Always keep' stays. Further out, a point "
            "stays only if the robot never saw its patch from much closer, so "
            "the far edges it never drove to keep their only views.",
            "A flat range cut does not work for this: cutting at 3 m on the "
            "Lance runs blanks a third of the floor.",
            "Real rocks seen up close keep their close-up returns, so nothing "
            "you would label disappears.",
            "Only points are removed. Every topic, message, timestamp and pose "
            "is copied through. Handles ROS 2 bags only.",
        ],
        params=[
            _recording(),
            Param("out", "outpath", "Output file", arg="--out",
                  placeholder="recordings/run.nearview.mcap",
                  help="The new .mcap to write. Never the same path as the input. "
                       "Not needed for a dry run."),
            Param("always_keep", "float", "Always keep", arg="--always-keep", unit="m",
                  default=_NEARVIEW_KEEP, min=0.0, max=20.0, step=0.5,
                  help="Returns closer than this to the sensor are always kept. "
                       "Lower it for a cleaner arena, raise it to keep more of the "
                       "far edges."),
            Param("slack", "float", "Slack", arg="--slack", unit="m",
                  default=_NEARVIEW_SLACK, min=0.0, max=10.0, step=0.25,
                  help="Further out, keep a return only if it is within this much "
                       "of the closest the robot ever saw that patch from."),
            Param("dry_run", "bool", "Dry run", arg="--dry-run",
                  help="Write nothing, but report how many points would be removed."),
            Param("cell", "float", "Patch size", arg="--cell", unit="m",
                  default=_NEARVIEW_CELL, min=0.05, max=2.0, step=0.05, advanced=True,
                  help="Size of one patch of ground the closest view is tracked for."),
            _config(),
        ],
        long_running=True,
    ),
    # ---------------------------------------------------------------- slam
    Command(
        id="slam", bin="rocklabel", sub="slam", stage="slam",
        icon="⌖",
        title="Solve poses",
        tagline="Work out a better sensor path and write a re-solved recording.",
        what="Reads a recording, works out where the sensor really was scan by "
             "scan, and writes a NEW recording with the same points, the same "
             "reflectivity and the same IMU samples — only the pose attached to "
             "each batch changes. The original file is never touched. A "
             "recording read out of a 'raw' folder is written to the 'reslam' "
             "folder beside it.",
        why="The sensor's own live tracker is confidently wrong on a flat sand "
            "court: a plane tells you your height and nothing about where you "
            "are along it, so the whole scan slides sideways while the tracker "
            "still reports 99% of points matched. This solver aims with the far "
            "scenery (fence, tree line), lets the alignment correct tilt instead "
            "of trusting the IMU, and makes several passes over the recording. "
            "On the volleyball runs it takes the sand surface from about 33 mm "
            "thick to about 18 mm — which matters because the rocks are only "
            "5-10 cm proud of the sand.",
        notes=[
            "Everything downstream reads the output with no changes: label, "
            "generate, train and replay just see a better-aligned world.",
            "Labels are stored in world coordinates, so a recording you re-solve "
            "with DIFFERENT settings needs its labels checked. Re-running with "
            "the same settings reproduces the same trajectory exactly, and "
            "existing labels stay valid.",
            "About 110 s per 40 s recording at the default 3 passes. Far too "
            "slow to run live, which is why it runs from a file.",
            "Tick 'Score only' to try settings without writing anything — it "
            "prints the surface thickness before and after.",
            "The parser also takes --output to name a single result file, but it "
            "is only valid with exactly one input — batch jobs here always use "
            "the suffix/folder scheme, so the form leaves it out on purpose.",
            "Measured and rejected, so do not reach for them: 0.05 s windows "
            "(diverges badly), voxels above 0.20 m, more than about 2 extra "
            "passes, and locking tilt to the IMU (2x worse on a hand-swept rig).",
        ],
        params=[
            Param("inputs", "path", "Recordings", source="recordings", required=True,
                  repeat=True,
                  help="The recording(s) to re-solve. Comma-separate several to "
                       "do a batch — each is solved and written independently."),
            Param("out_dir", "outdir", "Output folder", arg="--out-dir",
                  placeholder="recordings/volleyball/reslam",
                  help="Where to write. Leave empty and a recording from a 'raw' "
                       "folder lands in the 'reslam' folder beside it; anything "
                       "else lands next to its input."),
            Param("score_only", "bool", "Score only", arg="--score-only",
                  help="Solve and print the quality numbers but write no file. "
                       "The cheap way to try a setting before committing to it."),
            Param("force", "bool", "Overwrite existing", arg="--force",
                  help="Replace an output file that already exists. Without this "
                       "an existing output is left alone and reported."),
            Param("passes", "int", "Solver passes", arg="--passes", min=1, max=6,
                  default=_SLAM_DEFAULTS.passes,
                  help="Pass 1 walks the recording forwards, so its earliest "
                       "poses are its worst and get baked in. Every later pass "
                       "rebuilds the map from the finished path and re-aligns "
                       "everything against it. 1 is about 3x faster and nearly "
                       "as good; past 3 the gain is not measurable."),
            Param("window", "float", "Seconds per window", arg="--window", unit="s",
                  min=0.05, max=0.5, step=0.05, default=_SLAM_DEFAULTS.window_sec,
                  advanced=True,
                  help="How much of the recording is pooled into one pose "
                       "solution. 0.10 and 0.20 both work. 0.05 DIVERGES on this "
                       "data — too few points per window to align with."),
            Param("range_max", "float", "Furthest points used", arg="--range-max",
                  unit="m", min=5.0, max=60.0, step=1.0,
                  default=_SLAM_DEFAULTS.reg_range_max, advanced=True,
                  help="Points past this distance take no part in alignment. "
                       "Everything within 12 m of a sand court is sand, and sand "
                       "cannot tell you where you are along it — the fence and "
                       "tree line at 15-25 m are what pin down sliding "
                       "sideways. Lower it only if the distant scenery is itself "
                       "moving (traffic, a crowd)."),
            Param("voxel", "float", "Map voxel size", arg="--voxel", unit="m",
                  min=0.05, max=0.5, step=0.05, default=_SLAM_DEFAULTS.voxel_size,
                  advanced=True,
                  help="Cell size of the map used for alignment. Bigger is "
                       "consistently worse here. This does not limit rock detail "
                       "— the written point cloud is never voxelized."),
            Param("iterations", "int", "Alignment iterations", arg="--iterations",
                  min=1, max=100, default=_SLAM_DEFAULTS.iterations, advanced=True,
                  help="How many times each window is nudged towards the map. "
                       "Offline there is time to spare, so this sits well above "
                       "what a live tracker could afford."),
            Param("degeneracy", "float", "Flat-ground guard", arg="--degeneracy",
                  min=0.0, max=0.5, step=0.01,
                  default=_SLAM_DEFAULTS.degeneracy_threshold, advanced=True,
                  help="Directions the visible geometry does not actually pin "
                       "down are left alone rather than solved for from noise. "
                       "This is the setting that stops flat sand letting the "
                       "pose slide. 0 turns the guard off entirely."),
            Param("robust_sigma", "float", "Outlier scale", arg="--robust-sigma",
                  unit="m", min=0.01, max=1.0, step=0.01,
                  default=_SLAM_DEFAULTS.robust_sigma, advanced=True,
                  help="Points disagreeing with the map by more than roughly "
                       "this are treated as outliers and stop pulling, so "
                       "somebody walking through the shot cannot drag the "
                       "answer."),
            Param("lock_tilt", "bool", "Trust the IMU for tilt", arg="--lock-tilt",
                  advanced=True,
                  help="Only let the alignment correct heading, taking roll and "
                       "pitch from the IMU. Right for a tripod or mast. WRONG "
                       "for a hand-swept sensor: swinging it accelerates it, and "
                       "an accelerometer cannot tell that from gravity — it "
                       "costs about 2x on the volleyball recordings."),
            Param("suffix", "text", "Output name suffix", arg="--suffix",
                  default=".reslam", advanced=True,
                  help="Added to the recording's name for the output, so "
                       "Run1.mcap becomes Run1.reslam.mcap. The rest of the "
                       "project expects '.reslam'."),
            Param("quiet", "bool", "No progress bar", arg="--quiet", advanced=True),
            Param("ros2_stride", "int", "Bag scan stride", arg="--ros2-stride",
                  default=4, min=1, max=50, advanced=True,
                  help="ROS 2 competition bags only: solve using every Nth "
                       "scan. Those run half an hour at ~19 Hz, which is far "
                       "denser than the solver needs and more than fits in "
                       "memory at once. Ignored for native rig recordings."),
        ],
        long_running=True,
    ),
    # ---------------------------------------------------------------- label
    Command(
        id="label", bin="rocklabel", sub="label", stage="label", gui=True,
        tier="core",
        icon="◆",
        title="Label",
        tagline="Fuse every scan into one cloud and mark the rocks and craters by hand.",
        what="Accumulates all scans into a single voxel-fused world-frame cloud "
             "and opens the labeling app. Two buttons at the top of the panel "
             "(or keys 1 and 2) say whether the next shape is a rock (drawn "
             "red) or a crater (drawn blue). Shapes: spheres (Shift+click, "
             "rocks only), boxes (drag a footprint, then set the dimensions), "
             "and lasso outlines (click an outline; heights are set for you - "
             "a rock from its base up, a crater from its rim down to just under "
             "its floor). Points inside the active shape light up cyan.",
        why="The one manual step in the pipeline. Because everything is labeled "
            "once in the world frame and then projected into every frame, a few "
            "minutes here produces tens of thousands of training samples.",
        notes=[
            "Labels auto-save on every change to labels/<recording>.labels.json — "
            "there is no way to lose work by forgetting to save.",
            "Craters are saved in their own list in the label file, apart from "
            "the rocks, so nothing that trains or grades the rock models can "
            "ever pick one up as a rock. Drew one as the wrong kind? Select it "
            "and press K (or 'Change kind') instead of redrawing it.",
            "Next to Save are two tick-boxes: 'Every rock in this recording is "
            "outlined' and 'Every crater in this recording is outlined'. Tick "
            "one only when it is true. Training will use them to decide what a "
            "recording may teach: if the craters were never outlined, they must "
            "not teach a crater model that those hollows are flat ground. Files "
            "made before this start as rocks ticked, craters unticked.",
            "Finding craters: switch to Crater and the Find section's hide "
            "slider measures depth below the ground around each point instead "
            "of height above it. At 4-6 cm only the hollows are left on screen, "
            "and G flies to each one that is not labelled yet. Lasso round the "
            "rim to label it.",
            "Can't see the rocks at all? Use the hide slider in the Find "
            "section, not the z clip. Relief is how far each point stands above "
            "the ground directly beneath it, so it ignores whatever the floor "
            "is doing — sag, slope, ruts, footprints. Press C to colour by it, "
            "then drag the hide slider up to about 8-10 cm: the sand vanishes and "
            "only things standing proud of the ground are left on screen. That "
            "works on outdoor ground, where the z clip does not, because a "
            "single flat z plane cannot follow a floor that is not flat.",
            "To hunt for rocks, drag 'Hide spots seen by fewer than N scans' "
            "(Find section) to about 3 - stray returns land somewhere new "
            "every scan, rocks come back in the same place - then press G to fly "
            "to each blob that is left. Draw the arena first (A) so G skips "
            "everything outside the court.",
            "R turns the camera 15 degrees around whatever is in the middle of "
            "the screen (Shift+R the other way). The green dot on a post is "
            "where the robot started.",
            "On flat indoor floors the z clip is still the quickest thing: drag "
            "z-max down near floor level and the rocks pop out as everything "
            "above them disappears.",
            "The z clip is also the run's training height band. Dragging it only "
            "hides points — nothing is deleted, and it stays as responsive as it "
            "always was — but wherever you leave it is written to the label file "
            "on save, and Generate then builds training data from that slab of "
            "height only. It is the vertical partner of the arena ring: the "
            "arena bounds the floor plan, the z clip bounds the height. Use it "
            "to throw away everything above the sensor — ceiling, lights, the "
            "person holding the rig — which otherwise trains as clear ground. "
            "The panel shows the saved band live, and a 'Reset to full height' "
            "button clears the limit.",
            "Switch to reflectivity coloring to find retroreflective markers "
            "instantly. Its ramp sliders are under Display, Advanced.",
            "Press T (or 'Top-down view' in the Camera section, closed by "
            "default) to look "
            "straight down at the middle of the screen before drawing a box or "
            "lasso: footprints drawn at a slant come out skewed. Drags pan "
            "instead of tilting, the wheel zooms, and T again returns to the "
            "3D view you had.",
            "Cloud looks like a tilted ramp and the z-clip range spans tens of "
            "metres? The sensor's mount angle is baked into the recording. Set "
            "'Undo mount tilt' to ground, and give Generate the same setting.",
            "--dump-accumulated writes the fused cloud to a PLY and exits without "
            "a window, which is the SSH-friendly way to check fusion.",
        ],
        params=[
            _recording(),
            _labels(),
            Param("stride", "int", "Scan stride", arg="--stride", min=1, max=50,
                  help="Accumulate every Nth scan. 1 uses everything (densest, "
                       "slowest to open); raise it on very long recordings."),
            Param("min_hits", "int", "Drop voxels seen fewer than N times",
                  arg="--min-hits", min=1, max=200, default=1,
                  help="Throws away every fused voxel that fewer than N scans "
                       "ever hit. Ground and rocks come back in the same voxel "
                       "every time the sensor looks at them; a stray return "
                       "lands somewhere new each scan and claims a voxel of its "
                       "own. Because the display draws one dot per voxel, a "
                       "couple of percent of bad returns can be a third of what "
                       "you see — on the lance arena 30%% of voxels were hit "
                       "exactly once out of 10,102 scans, and those sat a median "
                       "of 2.3 m up in mid-air. Reach for this when the cloud "
                       "looks like fog or the ground looks too thick to label. "
                       "1 keeps everything; 3-10 is a good range on a long "
                       "recording. Rocks do lose some surface too, so lower it "
                       "if small rocks start vanishing. Note this only cleans "
                       "the cloud you label on — Generate still builds training "
                       "frames from every scan."),
            Param("carve", "bool", "Ray carving (experimental)", arg="--carve",
                  advanced=True,
                  help="Builds the cloud with a map that can delete as well as "
                       "add. A voxel is removed only after repeated later "
                       "observations put it in visible free space; nearer returns "
                       "cannot carve occluded geometry and matching endpoints add "
                       "support. Keep this opt-in until the labelled Lance "
                       "per-rock visual audit passes. Pair it with 'Dump fused "
                       "cloud to PLY' for side-by-side inspection."),
            Param("carve_assumed_pose_uncertainty", "float",
                  "Assumed pose uncertainty",
                  arg="--carve-assumed-pose-uncertainty", unit="m", min=0.0,
                  max=1.0, step=0.005, advanced=True,
                  help="Recordings do not currently carry measured pose "
                       "uncertainty. Leave blank to collect support without "
                       "destructive carving. Zero treats the replay poses as "
                       "exact and must be an explicit experiment choice."),
            Param("robot_map", "bool", "Robot's map (lance-ws)", arg="--robot-map",
                  help="Builds the cloud the way the robot's own mapper "
                       "(cardinal-perception in lance-ws) does: one point per "
                       "2 cm, and any point a later beam passes near is "
                       "deleted, which is what clears stray returns. Two things "
                       "differ from the robot so you can label on it: returns "
                       "are taken out to 'Robot map range' below instead of "
                       "the robot's 2.5 m, and nothing is forgotten for being "
                       "far from the robot, so the whole drive is there. Rocks "
                       "the mapper erased are still missing. Positions come "
                       "from the recording, so on volleyball runs pick a "
                       "trackslam file: the onboard path smears on open sand. "
                       "'Drop voxels seen fewer than N times' does nothing "
                       "here. Not with ray carving."),
            Param("robot_map_range", "float", "Robot map range",
                  arg="--robot-map-range", unit="m", min=0.5, max=30.0, step=0.5,
                  default=8.0,
                  help="Only used with 'Robot's map'. Returns further than this "
                       "from the sensor never enter the map, and beams only "
                       "delete points out to it. 8 m fills in the whole area "
                       "around the path. The robot itself uses 2.5 m - set that "
                       "to see only what it would have mapped. Longer takes "
                       "longer to build and the far points are sparser and "
                       "noisier."),
            Param("z_min", "float", "Initial z min", arg="--z-min", unit="m", step=0.1,
                  help="Starting lower clip plane in odom meters. The clip is "
                       "also the saved training height band, so this seeds that "
                       "band too — but you normally set it by eye in the window "
                       "instead. Leave empty to reopen on whatever band the run "
                       "was last saved with."),
            Param("z_max", "float", "Initial z max", arg="--z-max", unit="m", step=0.1,
                  help="Starting upper clip plane. Dropping this near floor level "
                       "is how you find rocks fast — and, because the clip is the "
                       "saved height band, it is also how you stop the ceiling, "
                       "the lights and your own head from training as clear "
                       "ground. Leave empty to reopen on the run's saved band."),
            *_level_params(),
            _config(),
            Param("dump_accumulated", "outpath", "Dump fused cloud to PLY",
                  arg="--dump-accumulated", advanced=True, placeholder="cloud.ply",
                  help="Write the fused cloud and exit without opening a window."),
            Param("fallback_viewer", "bool", "Legacy viewer", arg="--fallback-viewer",
                  advanced=True,
                  help="The old pick-then-terminal viewer. Only if the GUI misbehaves."),
        ],
    ),
    Command(
        id="driftcheck", bin="rocklabel", sub="driftcheck", stage="label",
        tier="tool", gui=True,
        icon="⊕",
        title="Drift check",
        tagline="Overlay the start and end of a run around one rock to catch odometry drift.",
        what="Accumulates only the first 10% (blue) and last 10% (orange) of "
             "scans, crops both to a box around the rock you name — at least "
             "1 m across, widened for big rocks so they keep context — and "
             "overlays them.",
        why="Label-once-project-everywhere breaks silently if odometry drifts — "
            "you get a dataset where the labels no longer sit on the rocks and no "
            "error tells you. Check at least one rock per run before generating.",
        notes=[
            "Same rock surface in both colors: odometry held, the run is good.",
            "Rock doubled or smeared between the colors: do not trust this run's "
            "labels. Trim to the part that held, or re-record.",
        ],
        params=[
            _recording(),
            _labels(required=True),
            Param("rock_id", "int", "Rock id", arg="--rock-id", required=True, min=1,
                  help="Which labeled rock to inspect. Ids are listed in the label "
                       "file and in the Labels table."),
            Param("report_only", "bool", "Numbers only", arg="--report-only",
                  help="Skip the 3D window and just print how far apart the "
                       "early and late surfaces sit, in millimetres. Under "
                       "about 20 mm is sensor noise and the labels are fine; "
                       "anything approaching a rock radius (150-260 mm) means "
                       "the label no longer sits on the rock. Use this to check "
                       "a whole run's labels quickly, or after re-solving a "
                       "trajectory."),
            *_level_params(),
            _config(),
        ],
    ),
    # ---------------------------------------------------------------- dataset
    Command(
        id="generate", bin="rocklabel", sub="generate", stage="dataset",
        tier="core",
        icon="⚙",
        title="Generate dataset",
        tagline="Turn a labeled recording into training data in all three dataset formats.",
        what="Non-interactive. Replays the recording, transforms it to the odom "
             "frame, crops a robot-centered box, projects the labels into each "
             "frame, and writes all three outputs: point-neighborhood samples "
             "(format A — what the sliding-window classifiers train on), BEV "
             "rasters (format B), and whole-frame segmentation frames (format C "
             "— what the segmenter trains on). With the default profile a frame "
             "is one merged sensor rotation, and every Nth of those frames is kept.",
        why="The bridge from 'a labeled recording' to 'something a model can "
            "train on'. Several recordings accumulate into one dataset directory "
            "as long as they share an identical config.",
        notes=[
            "'How to cut frames' is the setting that matters most here, and "
            "'Full sweep' is the right answer unless you are reproducing an old "
            "result. It merges each whole sensor rotation into one frame — "
            "about 1,250 points instead of 110 — and measurably beat the old "
            "way on every model and nearly every recording.",
            "A dataset built one way cannot be added to with another — that is "
            "refused outright, because pooling them would mix populations whose "
            "scores mean different things. Pick a different output folder.",
            "A loud warning at the end about zero rock samples means label/frame "
            "misalignment — go run Drift check.",
            "'Undo mount tilt' must match what Label used. With 'ground' the fit "
            "is not re-run: the label file's own angle is replayed, so the two "
            "frames match exactly. A mismatch is an error, not a warning.",
            "The height band comes from the label file, not from here. Wherever "
            "you left the z clip in Label is the slab of height this trains on, "
            "and it replaces the crop box's up/down limits entirely (the "
            "forward/back/left/right limits still apply). The run's first lines "
            "print which band was used, so check there if the output looks thin. "
            "No band in the label file means the crop box's crop_up_m/"
            "crop_down_m are the only vertical bound, as before — and those are "
            "measured from the sensor, so crop_up_m lets in everything overhead.",
        ],
        params=[
            _recording(),
            _profile(),
            Param("out", "outdir", "Dataset directory", arg="--out",
                  source="datasets", placeholder="datasets/<profile>/<recording>",
                  help="Where to write. Leave empty and it goes to "
                       "datasets/<profile>/<recording name>, which is what puts "
                       "the way the frames were cut into the path itself. An "
                       "existing directory is appended to, as long as it was "
                       "built the same way."),
            _labels(),
            *_level_params(),
            _config(advanced=False),
            Param("sweep_cache", "dir", "Decoded sweeps", arg="--sweep-cache",
                  advanced=True,
                  placeholder="training/caches/neighborhood-history-v1/_sweeps/<run>",
                  help="Read the recording's already-decoded sweeps from this "
                       "folder instead of decoding it again. Only a config that "
                       "sets generator.preprocessing_version: 2 (the "
                       "scan-history / adaptive-radius builder) reads it, and it "
                       "is refused if the folder was built from a different "
                       "recording, label file or levelling. The Neighborhood x "
                       "history campaign writes these; you rarely need to fill "
                       "this in by hand."),
        ],
        long_running=True,
    ),
    Command(
        id="preview", bin="rocklabel", sub="preview", stage="dataset",
        tier="tool", gui=True,
        icon="▦",
        title="Preview dataset",
        tagline="Browse the frames that were actually written, reconstructed from the npz files.",
        what="An interactive frame browser over a generated dataset, rebuilt from "
             "the written npz files rather than the mcap — so what you see is "
             "literally what a training job loads. Transport bar with prev/next, "
             "play/pause, an fps slider and a seek bar.",
        why="The check between generating and training. Rock cells and yellow "
            "sample dots should sit inside the red label wireframes; if they do "
            "not, something is misaligned and training on it would be wasted time.",
        notes=[
            "Gray = occupied BEV cells, red = labeled rock, olive = the ignore "
            "shell, cyan/yellow dots = format-A sample centers (clear/rock), red "
            "wireframes = the original labels.",
            "The Combine frames dropdown accumulates trailing data — set it to "
            "'Entire run' for a whole-dataset overview. Essential for native "
            "datasets generated without frame_window_s, where one frame is one "
            "sparse 4 ms batch.",
        ],
        params=[
            Param("out_pos", "dir", "Dataset", source="datasets", required=True,
                  help="A directory written by Generate."),
            Param("run", "text", "Run id", arg="--run",
                  help="Only needed if the dataset holds several runs."),
            Param("frame", "int", "Start frame", arg="--frame", min=0,
                  help="Open at a specific frame index instead of the first."),
            Param("list", "bool", "List frames and exit", arg="--list", advanced=True,
                  help="Print the available frame indices instead of opening a window."),
        ],
    ),
    Command(
        id="coverage", bin="rocklabel", sub="coverage", stage="dataset",
        icon="◎",
        title="Rock coverage check",
        tagline="Does the dataset actually contain every rock you labelled, and how far out?",
        what="Reads a generated dataset and the labels it was built from, then "
             "reports, per recording: how many of the labelled rocks produced "
             "any training samples at all, how far from the sensor those "
             "samples sit, and which labels are close enough together that "
             "their samples cannot be told apart. Prints a table in seconds — "
             "no model, no GPU.",
        why="Two things go wrong silently here, and the dataset looks perfectly "
            "healthy while they do. A correctly labelled rock can be too "
            "sparse in every single frame to clear the 20-neighbour floor, so "
            "it contributes nothing and nothing says so — twelve of the "
            "sixty-three volleyball rocks did that on the old raw-burst "
            "datasets. And the effective range can be far shorter than the "
            "crop box: those same datasets cropped to 6 m but put 88% of their "
            "rock samples inside 2 m, so the model was never shown a rock at "
            "distance. Run this after every Generate.",
        notes=[
            "Rocks reported as producing no samples are labelled and invisible. "
            "The usual fix is a denser generation profile, not a new label.",
            "Range is measured from the sensor's own position in the frame the "
            "sample came from, not from the world origin — the rig walks.",
            "Labels sitting closer together than their own radii are flagged: "
            "the per-rock counts split one pile between them, so a low count "
            "on one of a touching pair does not mean that rock was missed.",
        ],
        params=[
            Param("dataset_dir", "dir", "Dataset", source="datasets", required=True,
                  help="A directory written by Generate."),
            Param("labels_dir", "dir", "Labels folder", arg="--labels-dir",
                  advanced=True,
                  help="Only needed if the label files have moved since the "
                       "dataset was generated — the manifest records where they "
                       "were, and that is used first."),
            Param("as_json", "outpath", "Also write JSON to", arg="--json",
                  advanced=True,
                  help="Writes the full per-rock sample counts to a file, which "
                       "the printed table summarizes."),
        ],
    ),
    # ---------------------------------------------------------------- train
    Command(
        id="train-cache", bin="rocklabel-train", sub="cache", stage="train",
        tier="core",
        icon="▤",
        title="Build cache",
        tagline="Pool dataset runs into a flat .npy cache for training.",
        what="Reads the named dataset directories, validates that their config "
             "fingerprints and manifest counts agree, and writes one flat .npy "
             f"cache under {DEFAULT_CACHE}/.",
        why="Training reads the cache, not the datasets. This step is also the "
            "guard rail: it refuses to pool datasets generated with different "
            "configs, which is exactly the mistake that would silently poison a "
            "training run.",
        notes=[
            "Re-run it whenever you generate a new dataset you want to train on.",
            "One cache per way of cutting frames. Pooling datasets built two "
            "different ways is refused, and the error names both.",
        ],
        params=[
            Param("datasets", "text", "Datasets", arg="--datasets", repeat=True,
                  nargs=True, source="datasets",
                  help="Comma-separated dataset directories. Leave empty to pool "
                       f"every dataset under datasets/{DEFAULT_PROFILE}/."),
            Param("cache_dir", "outdir", "Cache folder", arg="--cache-dir",
                  default=DEFAULT_CACHE, advanced=True,
                  help="Where to write the pooled cache. Keep one folder per "
                       "way of cutting frames."),
        ],
        long_running=True,
    ),
    Command(
        id="train-train", bin="rocklabel-train", sub="train", stage="train",
        tier="core",
        icon="◈",
        title="Train one fold",
        tagline="Fit one model on one leave-one-run-out fold.",
        what="Trains one model on one fold — either of the two sliding-window "
             "classifiers or the whole-frame per-point segmenter — holding out "
             "one whole run for testing and using contiguous tail frame blocks "
             "for early stopping. Writes config.json, history.csv, "
             "last.pt/best.pt, test_metrics.json and predictions.npz into "
             f"{DEFAULT_RUNS_ROOT}/<model>_loro_<run>/.",
        why="The quick loop: one fold to see whether a change helps, before "
            "spending the time on the full comparison.",
        notes=[
            "Evaluation is leave-one-run-out on purpose. Candidate centers sit on "
            "a 5 cm grid inside 50 cm neighborhoods and consecutive frames barely "
            "move, so a random sample split leaks near-duplicates and produces "
            "meaningless scores.",
            "Runs resume from last.pt unless you tick Fresh.",
            "A non-default Input channels selection is tagged into the run "
            "directory name (pointnet_loro_run3_dx-dy-dz), so training the same "
            "fold with and without reflectivity gives you two runs to compare "
            "rather than a collision on one directory.",
            "Class imbalance (~19% rock overall, but anywhere from ~5% to ~31% "
            "in a single run) is handled with class-weighted BCE — read PR-AUC "
            "and F1, never bare accuracy, and never compare raw PR-AUC across "
            "runs whose rock share differs.",
        ],
        params=[
            Param("model", "enum", "Architecture", arg="--model",
                  choices=ARCHITECTURE_CHOICES, default="pointnet", required=True,
                  help="PointNet is smaller and faster; PointNet++ masks padded "
                       "points out of FPS and ball queries entirely; "
                       "pointnet2_seg is the whole-frame segmenter — it labels "
                       "every point in one pass and reads the cache's "
                       "segmentation arrays (every cache except the old "
                       "raw-burst one has them). Its score is per point, so "
                       "compare it to the classifiers only through 'Segmenter "
                       "vs classifier'."),
            Param("test_run", "text", "Held-out run", arg="--test-run", required=True,
                  source="cache_runs",
                  help="The run kept out of training and used as the test set. "
                       "Must be a run present in the cache — or the word 'all', "
                       "which holds nothing out and fits every recording. Use "
                       "'all' only to build a model you intend to run: it has "
                       "no honest score, because there is no unseen recording "
                       "left to score it on, so it reports validation numbers "
                       "off the tail of its own training data instead."),
            Param("val_runs", "text", "Validation recordings", arg="--val-runs",
                  repeat=True, nargs=True, advanced=True, source="cache_runs",
                  placeholder="VolleyBallTest4.reslam, VolleyBallTest6.reslam",
                  help="Validate on these whole recordings instead of the last "
                       "15% of every training recording. They are left out of "
                       "training entirely and choose the epoch that is kept and "
                       "the stored threshold. Leave empty for the usual "
                       "tail-block validation. Reach for it when a model reads "
                       "long scan history: a tail block cannot be kept 30 s "
                       "away from its own training frames in a 45 s recording. "
                       "The run folder name gains _val-<recordings>."),
            _features(),
            Param("epochs", "int", "Epochs", arg="--epochs", default=30, min=1, max=500),
            Param("batch", "int", "Batch size", arg="--batch", default=256, min=8, max=4096),
            Param("lr", "float", "Learning rate", arg="--lr", default=0.001,
                  min=0.00001, max=0.1, step=0.0001),
            Param("patience", "int", "Early-stop patience", arg="--patience",
                  default=TRAIN_PATIENCE, min=1, max=100,
                  help="Epochs without validation improvement before stopping. "
                       "Keep it long enough for the learning-rate schedule to "
                       "finish annealing, or the fold stops before it ever sees "
                       "its fine-tuning phase."),
            Param("save_every_epoch", "bool", "Keep every epoch's weights",
                  arg="--save-every-epoch", default=False, advanced=True,
                  help="Write an inference-ready checkpoint after every epoch "
                       "into <run>/epochs/, instead of keeping only the one "
                       "the validation score picked. Costs a few megabytes an "
                       "epoch. Turn it on when the question is whether that "
                       "score picks the right epoch at all - it cannot be "
                       "asked afterwards, because the others are gone. Score "
                       "the results with the competition scoreboard's "
                       "\u2018which checkpoint files\u2019 field set to "
                       "epochs/epoch-*.pt."),
            Param("weight_decay", "float", "Weight decay", arg="--weight-decay",
                  default=0.0001, advanced=True, step=0.0001),
            Param("val_frac", "float", "Validation fraction", arg="--val-frac",
                  default=0.15, min=0.01, max=0.5, step=0.01, advanced=True),
            Param("gap_frames", "int", "Gap frames", arg="--gap-frames", default=25,
                  min=0, advanced=True,
                  help="MINIMUM frames dropped between the train and validation "
                       "blocks so near-duplicate neighborhoods cannot straddle "
                       "the split. A seconds-sized buffer (Gap seconds, below) "
                       "widens this whenever the wall-clock gap is bigger, which "
                       "at the defaults it always is."),
            Param("gap_seconds", "float", "Gap seconds",
                  arg="--gap-seconds", default=TRAIN_DEFAULTS["gap_seconds"],
                  min=0.0, step=0.5, advanced=True,
                  help="Wall-clock no-man's-land between the train and "
                       "validation blocks, in seconds. At ~20 kept frames per "
                       "second this usually sets the real gap, and Gap frames "
                       "is only the floor."),
            Param("dropout", "float", "Dropout", arg="--dropout", min=0.0, max=0.9,
                  step=0.05, advanced=True),
            Param("tnet", "bool", "Enable T-Nets", arg="--tnet", advanced=True,
                  help="PointNet input + feature transforms. Off by default "
                       "because the data is already canonicalized."),
            Param("aug_intensity_gain", "float", "Augment: brightness gain jitter",
                  arg="--aug-intensity-gain",
                  default=TRAIN_DEFAULTS["aug_intensity_gain"], min=0.0, max=2.0,
                  step=0.05, advanced=True,
                  help="How hard training randomly rescales each neighborhood's "
                       "brightness spread, so the model cannot memorize exact "
                       "reflectivity values. Only bites when the intensity "
                       "channel is ticked."),
            Param("aug_intensity_shift", "float", "Augment: brightness offset jitter",
                  arg="--aug-intensity-shift",
                  default=TRAIN_DEFAULTS["aug_intensity_shift"], min=0.0, max=1.0,
                  step=0.05, advanced=True,
                  help="Random whole-neighborhood brightness nudge, on top of "
                       "the gain jitter — simulates the sensor's exposure-style "
                       "drift between runs. Only bites with the intensity "
                       "channel ticked."),
            Param("aug_thin_min", "float", "Augment: thinning floor",
                  arg="--aug-thin-min",
                  default=TRAIN_DEFAULTS["aug_thin_min"], min=0.1, max=1.0,
                  step=0.05, advanced=True,
                  help="Training randomly drops points to mimic sparser scans; "
                       "this is the fraction of points always kept. 0.5 means a "
                       "neighborhood never loses more than half its points."),
            Param("aug_stray_frac", "float", "Augment: stray returns",
                  arg="--aug-stray-frac", step=0.01,
                  default=TRAIN_DEFAULTS["aug_stray_frac"], min=0.0, max=0.3,
                  help="Fraction of each training frame turned into returns "
                       "that sit on no surface, pushed along their own line of "
                       "sight. Every recording these models learned from was "
                       "made over flat ground the sensor struck steeply, so "
                       "almost every return landed where it should and nothing "
                       "ever taught them a return can simply be wrong. A "
                       "competition arena is 7 m across with the sensor half a "
                       "metre up, so most of it is seen at a grazing angle and "
                       "is full of them. Measured on the lance recording, "
                       "1-2%% of returns inside 1.5 m and 5-7%% further out land "
                       "more than 25 cm off the real surface, so 0.05 is a "
                       "realistic setting. 0 turns it off, which is what every "
                       "existing checkpoint was trained with."),
            Param("aug_phantom_frac", "float", "Augment: phantom clumps",
                  arg="--aug-phantom-frac", step=0.01,
                  default=TRAIN_DEFAULTS["aug_phantom_frac"], min=0.0, max=0.5,
                  help="Sliding-window classifier only. Fraction of training "
                       "samples swapped out for a fake 'phantom clump' marked "
                       "as clear: a loose 3D scatter of a few returns with no "
                       "surface underneath. This is aimed at a different miss "
                       "than the stray-returns setting above. That one nudges a "
                       "few points of an otherwise normal ball; this one builds "
                       "the whole ball, because on the competition arena the "
                       "bad returns clump together hard enough that the "
                       "candidate finder centres a ball on them and asks the "
                       "model whether it is a rock. Inside that ball the clump "
                       "is not obviously wrong - measured, it stands 0.54 m "
                       "tall against a real rock's 0.46 m - and the one thing "
                       "that would give it away, having 7 times fewer returns, "
                       "is thrown away when every ball is cut to 256 points. "
                       "Meanwhile every ball in the eleven training recordings "
                       "is a nearly flat patch under 12 cm tall, so nothing has "
                       "ever shown the model a tall loose scatter and told it "
                       "that is not a rock. 0.08 is the measured starting "
                       "point; 0 turns it off."),
            Param("aug_phantom_mode", "enum", "Augment: who phantom clumps replace",
                  arg="--aug-phantom-mode", advanced=True,
                  choices=list(PHANTOM_MODES),
                  default=TRAIN_DEFAULTS["aug_phantom_mode"],
                  help="Which training samples a fake phantom clump is allowed "
                       "to take the place of. 'legacy' takes any of them, which "
                       "means the 8%% above is also 8%% of the rock examples "
                       "thrown away every batch — nobody chose that, it fell out "
                       "of how the augmentation was written. 'clear-only' keeps "
                       "every rock example and raises its own draw rate so the "
                       "number of phantoms per batch is unchanged; reach for it "
                       "when you want the clutter negative without paying for it "
                       "in rock examples. 'matched' is an older research variant "
                       "that also keeps the positives but changes the clump's "
                       "shape and point count too, so it answers a different "
                       "question and is kept for comparing against the runs "
                       "already on disk. Only does anything when the phantom "
                       "setting above is above 0."),
            Param("aug_phantom_extent", "float", "Augment: phantom clump height",
                  arg="--aug-phantom-extent", unit="m", advanced=True,
                  step=0.05, default=TRAIN_DEFAULTS["aug_phantom_extent"],
                  min=0.1, max=2.0,
                  help="How tall a fake phantom clump is, varied half to one "
                       "and a half times this each time. The default matches "
                       "what a real clump measured on the competition arena. "
                       "Only does anything when the setting above is above 0."),
            Param("pos_weight_cap", "float", "Loss: rock-vs-clear weight cap",
                  arg="--pos-weight-cap", advanced=True, min=1.0, max=200.0,
                  step=1.0, default=TRAIN_DEFAULTS["pos_weight_cap"],
                  placeholder="uncapped",
                  help="How much one rock example is allowed to outweigh one "
                       "clear one while training. Left blank the model uses the "
                       "raw imbalance in the data, which is about 94 for a "
                       "model that labels every point and about 4.3 for the "
                       "sliding-window classifier - and that 22x gap exists "
                       "only because the dataset builder throws away 95% of the "
                       "clear spots for one format and none for the other. A "
                       "weight that large buys recall by pushing the model "
                       "until almost everything looks like rock, which is the "
                       "leading suspect for why per-point models put rocks in "
                       "the right order on a new arena but give everything "
                       "near-zero confidence, so nothing lights up on screen. "
                       "Try 10 if a model ranks well but looks blank."),
            Param("aug_stray_reach", "float", "Augment: stray reach",
                  arg="--aug-stray-reach", unit="m", step=0.1,
                  default=TRAIN_DEFAULTS["aug_stray_reach"], min=0.1, max=5.0,
                  advanced=True,
                  help="How far a stray return is thrown. Heavy-tailed, so the "
                       "median lands at about a third of this and a few go "
                       "several times further - which is how the real ones "
                       "behave: a beam skimming the ground reads short or long "
                       "by anything from centimetres to metres. Only matters "
                       "when the stray fraction is above 0."),
            Param("aug_ground_tilt", "float", "Augment: ground tilt",
                  arg="--aug-ground-tilt",
                  default=TRAIN_DEFAULTS["aug_ground_tilt"], min=0.0, max=0.15,
                  step=0.005, advanced=True,
                  help="Segmenter only. Training tips the whole floor at a "
                       "random angle by up to this much rise per metre, so the "
                       "model cannot assume a level arena. 0.03 is about 24 cm "
                       "of rise across the 8 m crop. The floor was flat in "
                       "every recording we trained on, and a lumpy regolith bin "
                       "is what breaks that assumption — on the old model, "
                       "±20 cm of unevenness cost a third of its confidence on "
                       "real rocks. 0 turns it off."),
            Param("no_augment", "bool", "Disable augmentation", arg="--no-augment",
                  advanced=True,
                  help="Turn off every augmentation knob above."),
            *_seg_geometry(),
            *_bev_geometry(),
            Param("seed", "int", "Seed", arg="--seed", default=42, advanced=True),
            _cache_dir(),
            _device(),
            _gpu_fraction(),
            Param("fresh", "bool", "Fresh start", arg="--fresh", advanced=True,
                  help="Ignore an existing last.pt and train from scratch."),
        ],
        long_running=True,
    ),
    Command(
        id="train-compare", bin="rocklabel-train", sub="compare", stage="train",
        tier="tool",
        icon="⊞",
        title="Compare models",
        tagline="Train both architectures on every fold, then render all figures.",
        what="Loops both sliding-window classifiers over every leave-one-run-out "
             "fold, skipping folds that already have test_metrics.json, then "
             f"renders the full figure set into {REPORT_ROOT}/compare/ — "
             "comparison bars, per-fold ROC/PR curves, confusion matrices, "
             "threshold sweeps and summary.json. A non-default channel selection "
             "adds a suffix to that folder (compare_dx-dy-dz), so selections "
             "never overwrite each other's reports.",
        why="The real evaluation. One command produces every number and figure "
            "you would put in front of the team. For 'does this change actually "
            "help' questions, an Ablation sweep is the stronger tool — this one "
            "is for establishing the two-architecture baseline.",
        notes=[
            "This is the long one — it is a full training sweep, not a report.",
            "Already-evaluated folds are skipped, so re-running after adding a "
            "run only trains what is missing (unless you tick Fresh).",
        ],
        params=[
            _models("Which architectures to sweep. Both is the point of the "
                    "command — untick one only to finish a half-done sweep. "
                    "Deliberately no segmenter here: raw scores are only "
                    "comparable between models graded on the same candidate "
                    "spots, and the segmenter gets its fair comparison from "
                    "'Segmenter vs classifier'."),
            _features(),
            Param("epochs", "int", "Epochs", arg="--epochs", default=30, min=1, max=500),
            Param("batch", "int", "Batch size", arg="--batch", default=256, min=8, max=4096),
            Param("lr", "float", "Learning rate", arg="--lr", default=0.001, step=0.0001),
            Param("patience", "int", "Early-stop patience", arg="--patience",
                  default=TRAIN_PATIENCE, min=1),
            *_seg_geometry(),
            *_bev_geometry(),
            Param("weight_decay", "float", "Weight decay", arg="--weight-decay",
                  default=TRAIN_DEFAULTS["weight_decay"], step=0.0001, advanced=True),
            Param("val_frac", "float", "Validation fraction", arg="--val-frac",
                  default=TRAIN_DEFAULTS["val_frac"], min=0.01, max=0.5, step=0.01,
                  advanced=True),
            Param("dropout", "float", "Dropout", arg="--dropout", min=0.0, max=0.9,
                  step=0.05, advanced=True),
            Param("tnet", "bool", "Enable T-Nets", arg="--tnet", advanced=True),
            Param("no_augment", "bool", "Disable augmentation", arg="--no-augment",
                  advanced=True,
                  help="Also see the three augmentation knobs on 'Train one "
                       "fold' — the parser accepts them here too; they are kept "
                       "off this form to keep it readable."),
            Param("seed", "int", "Seed", arg="--seed",
                  default=TRAIN_DEFAULTS["seed"], advanced=True),
            _cache_dir(),
            _device(),
            _gpu_fraction(),
            Param("fresh", "bool", "Retrain everything", arg="--fresh", advanced=True,
                  help="Ignore existing results and redo every fold from scratch."),
        ],
        long_running=True,
    ),
    Command(
        id="train-ablate", bin="rocklabel-train", sub="ablate", stage="train",
        icon="⚖",
        title="Ablation sweep",
        tagline="Settle whether one thing — a channel, a model — actually changes the score.",
        what="Trains a whole set of settings on every leave-one-run-out fold, then "
             "compares them fold by fold rather than as two averages. The built-in "
             "'reflectivity' set covers PointNet and PointNet++ with and without the "
             "reflectivity channel, a run with the reflectivity augmentation switched "
             "off, a reflectivity-only model, and repeats of two settings under "
             "different random seeds. Those repeats are the point of the whole thing: "
             "they show how far apart two runs of the *same* setting land, which is "
             "the only way to know whether a difference between two *different* "
             "settings means anything.",
        why="Reach for this instead of eyeballing two Compare runs. Which recording "
            "gets held out swings the score far more than any channel does, so an "
            "unpaired comparison cannot see an effect this small. The report gives "
            "you a per-fold difference, a win/loss count and a significance test.",
        notes=[
            "One training per setting per held-out run — 121 for 'reflectivity', "
            "110 for 'fullsweep', 48 for 'segdense' — so this is the longest job "
            "in the tool whichever question you pick. Finished folds are skipped, "
            "so a stopped sweep picks up where it left off.",
            f"Every setting gets its own folder under {EXPERIMENTS_ROOT}/<question>/, so two "
            "settings that differ only in, say, an augmentation value never "
            "collide on one folder. Compare's flat <model>_<fold> names would; "
            "it moves an older different-settings run aside rather than share.",
            "Tick 'Report only' to rebuild the tables and figures from whatever "
            "has already finished — safe to do while the sweep is still running.",
        ],
        params=[
            Param("suite", "enum", "Question to settle", arg="--suite",
                  choices=sorted(ABLATION_SUITES), default="reflectivity",
                  help="Which set of settings to run. "
                       + " ".join(f"'{k}': {v['title']} (trains on the "
                                  f"{v['cache']} cache)."
                                  for k, v in ABLATION_SUITES.items())
                       + " Leave the Cache folder blank and each question picks "
                         "its own cache — the settings inside one question are "
                         "only comparable if every one of them saw the same "
                         "frames."),
            Param("arms", "text", "Only these settings", arg="--arms", repeat=True,
                  nargs=True, advanced=True,
                  placeholder="pointnet-geom, pointnet-refl",
                  help="Run only the named settings instead of the whole set. "
                       "Leave empty for all of them, which is the normal case. "
                       "Useful for finishing a sweep that was stopped partway."),
            Param("folds", "text", "Only these held-out runs", arg="--folds",
                  repeat=True, nargs=True, advanced=True,
                  placeholder="VolleyBallTest4.reslam",
                  source="cache_runs",
                  help="Train only the folds that hold these recordings out, "
                       "instead of every fold in the cache. Leave empty for all "
                       "of them, which is the normal case. Reach for it when the "
                       "question repeats one setting under several random seeds: "
                       "eleven folds times three seeds mostly measures which "
                       "recording was held out, which is the biggest effect in "
                       "this data and never the one being asked about. The "
                       "'clutter' question is built this way and is meant to be "
                       "run on one fold."),
            Param("report_only", "bool", "Report only (no training)",
                  arg="--report-only",
                  help="Skip straight to the figures and tables, built from the "
                       "folds already on disk. Costs seconds and touches nothing."),
            Param("epochs", "int", "Epochs", arg="--epochs", default=30, min=1, max=500,
                  advanced=True),
            Param("batch", "int", "Batch size", arg="--batch", default=256, min=8,
                  max=4096, advanced=True),
            Param("patience", "int", "Early-stop patience", arg="--patience",
                  default=TRAIN_PATIENCE, min=1, advanced=True,
                  help="Stop a fold after this many epochs with no validation "
                       "gain. Keep it long enough for the learning-rate schedule "
                       "to finish, or no fold ever sees its fine-tuning phase."),
            Param("save_every_epoch", "bool", "Keep every epoch's weights",
                  arg="--save-every-epoch", default=False, advanced=True,
                  help="Write an inference-ready checkpoint after every epoch "
                       "into <run>/epochs/, instead of keeping only the one "
                       "the validation score picked. Costs a few megabytes an "
                       "epoch. Turn it on when the question is whether that "
                       "score picks the right epoch at all - it cannot be "
                       "asked afterwards, because the others are gone. Score "
                       "the results with the competition scoreboard's "
                       "\u2018which checkpoint files\u2019 field set to "
                       "epochs/epoch-*.pt."),
            *_seg_geometry(),
            *_bev_geometry(),
            # The rest of the shared training hyperparameters: every one of
            # these passes through to each arm unless the arm's own definition
            # overrides it, which is why they sit behind Advanced.
            Param("lr", "float", "Learning rate", arg="--lr",
                  default=TRAIN_DEFAULTS["lr"], step=0.0001, advanced=True,
                  help="Applies to every arm unless the arm's own definition "
                       "sets one — arm settings win over form values."),
            Param("weight_decay", "float", "Weight decay", arg="--weight-decay",
                  default=TRAIN_DEFAULTS["weight_decay"], step=0.0001, advanced=True),
            Param("val_frac", "float", "Validation fraction", arg="--val-frac",
                  default=TRAIN_DEFAULTS["val_frac"], min=0.01, max=0.5,
                  step=0.01, advanced=True),
            Param("dropout", "float", "Dropout", arg="--dropout", min=0.0,
                  max=0.9, step=0.05, advanced=True),
            Param("tnet", "bool", "Enable T-Nets", arg="--tnet", advanced=True),
            Param("no_augment", "bool", "Disable augmentation", arg="--no-augment",
                  advanced=True),
            Param("seed", "int", "Seed", arg="--seed",
                  default=TRAIN_DEFAULTS["seed"], advanced=True),
            Param("ablate_root", "outdir", "Runs folder", arg="--ablate-root",
                  default=EXPERIMENTS_ROOT, advanced=True,
                  help="Where each setting's trained folds are written, as "
                       "<this folder>/<question>/<setting>/<held-out run>/."),
            _cache_dir(),
            _device(),
            _gpu_fraction(),
            Param("fresh", "bool", "Retrain everything", arg="--fresh", advanced=True,
                  help="Ignore finished folds and redo the whole matrix."),
        ],
        long_running=True,
    ),
    Command(
        id="train-matched", bin="rocklabel-train", sub="matched", stage="train",
        tier="tool",
        icon="⇔",
        title="Segmenter vs classifier",
        tagline="Compare a per-point model against a sliding-window one, fairly.",
        what="Takes a finished sweep that trained both kinds of model and re-scores "
             "them on one shared set of candidate spots. The sliding-window model "
             "already gives each spot a score. The per-point model is asked for one "
             "by taking the strongest rock score it gave to any point sitting within "
             "a few centimetres of that spot. Both then get graded on the same spots "
             "with the same right answers, and you get a per-run table, a win/loss "
             "count and a significance test.",
        why="Because the two kinds of model are normally graded on different things "
            "and their scores cannot be read off one table. A sliding-window model "
            "is graded on candidate spots, about a fifth of which are rock; a "
            "per-point model is graded on individual points, only about one in a "
            "hundred of which are rock. The main score used everywhere in this tool "
            "moves with that proportion, so the per-point model looks far worse than "
            "it is. This puts them on equal footing.",
        notes=[
            "Needs a sweep that has both kinds of model in it - the 'fullsweep' "
            "set does. Runs in seconds and trains nothing, so it is safe to run "
            "while a sweep is still going.",
            "Point --cache-dir at the same cache the sweep was trained on; the "
            "point positions are read from it.",
        ],
        params=[
            Param("suite", "enum", "Which sweep", arg="--suite",
                  choices=sorted(ABLATION_SUITES), default="fullsweep",
                  help="Only a set holding both a per-point model and a "
                       "sliding-window model has anything to compare."),
            Param("cache_dir", "dir", "Cache folder", arg="--cache-dir",
                  default=DEFAULT_CACHE, source="caches",
                  help="The cache the sweep was trained on."),
            Param("ablate_root", "dir", "Runs folder", arg="--ablate-root",
                  default=EXPERIMENTS_ROOT,
                  help="Where that sweep's trained folds live."),
            Param("out", "outdir", "Output directory", arg="--out",
                  help="Where the table and figures land. Defaults to "
                       f"{REPORT_ROOT}/<sweep>/matched."),
            Param("radius", "float", "Match radius", arg="--radius", default=0.15,
                  min=0.01, max=1.0, step=0.01, unit="m", advanced=True,
                  help="How far from a candidate spot a scored point may sit and "
                       "still count as describing it. Candidate spots are the "
                       "centre of a 5 cm cell, so their own points are within about "
                       "4 cm; the default keeps those and the immediate surround."),
            Param("aggregation", "enum", "Combine nearby points by", arg="--aggregation",
                  choices=["max", "mean", "nearest"], default="max", advanced=True,
                  help="How the scores of the points near a spot become one number. "
                       "'max' asks whether the model thinks anything there is rock, "
                       "which is the question the label actually poses."),
        ],
    ),
    Command(
        id="train-reflect", bin="rocklabel-train", sub="reflect", stage="train",
        tier="tool",
        icon="✸",
        title="Reflectivity check",
        tagline="Measure what the brightness channel carries — in seconds, without training.",
        what="Goes at the cached samples directly and scores each labeled "
             "neighborhood several ways: plain average brightness, its spread, the "
             "brightness of the middle versus the outer ring, the brightness of the "
             "tall points versus the low ones, and how well brightness tracks "
             "height. Each is rated on how well it alone tells a rock from clear "
             "ground, run by run, against the same measurements made on height as a "
             "reference. It also reports how far the overall brightness level drifts "
             "between recordings, which decides whether any fixed brightness "
             "threshold could ever transfer.",
        why="Run this before spending hours on an ablation sweep. If the channel is "
            "empty at this level, no model is going to find something in it, and "
            "you have the answer in under a minute instead of overnight.",
        notes=[
            "Needs a built cache (Build cache), nothing else. No GPU, no model.",
            f"Writes {REPORT_ROOT}/reflect/ — four figures plus summary.md.",
        ],
        params=[
            Param("out", "outdir", "Output directory", arg="--out",
                  default=f"{REPORT_ROOT}/reflect",
                  help="Where the figures and tables land."),
            _cache_dir(),
        ],
    ),
    Command(
        id="train-report", bin="rocklabel-train", sub="report", stage="train",
        tier="tool",
        icon="▥",
        title="Regenerate report",
        tagline="Rebuild every figure and table from existing runs — no retraining.",
        what=f"Re-renders {REPORT_ROOT}/compare/ from whatever is already in "
             f"{DEFAULT_RUNS_ROOT}/: comparison figure, ROC/PR curves, confusion "
             "matrices, threshold sweeps, summary.json and summary.md.",
        why="Cheap and safe. Reach for it after deleting a bad fold, or whenever "
            "the figures look stale.",
        params=[
            _models("Which architectures to report on. Every ticked model needs "
                    "a finished run for every fold, or the render fails."),
        ],
    ),
    Command(
        id="train-export", bin="rocklabel-train", sub="export", stage="deploy",
        icon="⇪",
        title="Export checkpoint",
        tagline="Freeze a checkpoint to TorchScript + ONNX with its full preprocessing contract.",
        what="Writes TorchScript and ONNX next to a metadata.json that pins the "
             "entire preprocessing contract — channel semantics, neighborhood "
             "radius, voxel size, config hash, decision threshold — plus a "
             "standalone infer_example.py that needs only torch.",
        why="What you hand to the robot's perception stack. The metadata is the "
            "point: without it the numbers a model was trained on cannot be "
            "reproduced at inference time.",
        params=[
            Param("checkpoint", "path", "Checkpoint", source="checkpoints", required=True,
                  help="A best.pt from a training run."),
            Param("out", "outdir", "Output directory", arg="--out",
                  placeholder="training/exported/<run name>",
                  help="Leave empty for training/exported/<run name>."),
        ],
    ),
    Command(
        id="train-lancebench", bin="rocklabel-train", sub="lancebench",
        stage="train", tier="tool",
        icon="◎",
        title="Competition scoreboard",
        tagline="Score every checkpoint on disk against the arena, not another "
                "volleyball recording.",
        what="Walks every trained checkpoint under the experiments folder and "
             "scores it on the labelled competition recording, in each model's "
             "own units — a candidate ball for a sliding-window classifier, a "
             "point for a per-point one. Results accumulate in one file, and a "
             "checkpoint is only rescored when its file changed or when it "
             "failed last time, so re-running after a sweep costs only the new "
             "ones.",
        why="Because the score every sweep reports is a held-out *volleyball* "
            "recording, and it does not predict the arena. Across fifteen "
            "checkpoints the two rankings agree at 0.28 out of 1, and the "
            "checkpoint that did best on the arena was one of the worse ones "
            "on volleyball. This is the number to pick a model by — bearing in "
            "mind that the arena recording has now been used for selection "
            "many times over, so it is development data and a fresh recording "
            "is what would finally settle anything.",
        notes=[
            "It ranks candidates. It says nothing about the map the robot "
            "actually drives on — Map evaluation is for that, and the two do "
            "not always agree.",
            "Its vertical crop is the labeller's, not the operational band, so "
            "its numbers and Map evaluation's are different contracts and are "
            "not interchangeable.",
            "The ablation report reads this file, so running it after a sweep "
            "puts the arena column beside the volleyball one.",
        ],
        params=[
            Param("experiments", "dir", "Checkpoints folder", arg="--experiments",
                  default=EXPERIMENTS_ROOT,
                  help="Searched recursively for best.pt files."),
            Param("cache", "dir", "Arena cache", arg="--cache", source="caches",
                  default=os.path.join("training", "caches", "lance-arena"),
                  help="The labelled competition cache to score against. It "
                       "must hold exactly one recording."),
            Param("out", "outpath", "Results file", arg="--out",
                  default=os.path.join(REPORT_ROOT, "lance-checkpoints",
                                       "results.json"),
                  help="Scores accumulate here across runs."),
            Param("pattern", "text", "Which checkpoint files", arg="--pattern",
                  default="best.pt", advanced=True,
                  help="The file name to look for, as a glob. Leave it at "
                       "best.pt for ordinary runs. Set it to epochs/epoch-*.pt "
                       "to score every epoch of a run trained with \u2018keep "
                       "every epoch\u2019s weights\u2019 - and point the "
                       "results file somewhere of its own, or ninety snapshots "
                       "of one run will bury the scoreboard."),
            _device(),
            Param("limit", "int", "Only the first N", arg="--limit", min=0,
                  advanced=True,
                  help="A smoke check, never a result. 0 scores everything."),
        ],
        long_running=True,
    ),
    Command(
        id="train-nhcampaign", bin="rocklabel-train", sub="nhcampaign", stage="train",
        icon="◎",
        title="Neighborhood x history campaign",
        tagline="Screen 24 ball sizes and scan histories: train on Volleyball, judge on Lance.",
        what="Runs the neighborhood-history-v1 screen from "
             "handoff/05-pointnet-neighborhood-history.md. Twenty-four PointNet "
             "settings: six ways of sizing a candidate's ball (fixed 0.20, 0.30, "
             "0.50 or 0.75 m, or adaptive between 0.20 m and 0.50/0.75 m aiming "
             "for 256 real points) crossed with four scan histories (the current "
             "sweep only, or older sweeps up to 4, 8 or 30 seconds back). Every "
             "setting trains on nine Volleyball recordings, picks its epoch and "
             "threshold on VolleyBallTest4 and 6, and is graded on the whole Lance "
             "recording plus visual audits against the deployed model and against "
             "the fresh fixed-0.50 m single-sweep fit. Run the steps in order: "
             "plan, preflight, prepare, smoke, train, evaluate, summarize.",
        why="To find out whether a smaller or adaptive ball, or points from "
            "earlier sweeps, helps the classifier on the arena. Each step picks "
            "up where it left off, so a stopped campaign can simply be started "
            "again. Lance steers this campaign, so treat its numbers as "
            "development results, not a final test.",
        notes=[
            "Results land in training/reports/neighborhood-history-v1/: "
            "comparison.csv (one row per setting and seed), per-rock.csv, "
            "results.md and, for each setting, a map evaluation and audit folders. "
            "Datasets go to datasets/neighborhood-history-v1/<setting>, caches to "
            "training/caches/neighborhood-history-v1/<setting>, checkpoints to "
            "training/experiments/neighborhood-history-v1/<setting>/seed-<seed>.",
            "A single Volleyball sweep puts a median of 63 points in a 0.5 m ball, "
            "so the adaptive settings aiming for 256 points often sit at their "
            "maximum radius: over all eleven recordings, 99% of the time for "
            "0.20-0.50 m without history (effectively the fixed 0.50 m setting), "
            "but only 43-89% for 0.20-0.75 m, and less once history adds points.",
            "Feature follow-ups are named <setting>+qz (the model is also told how "
            "high its candidate sits) and <setting>+age (it is told how many "
            "seconds old each point is). They reuse that setting's dataset and "
            "are graded against it as well as against the baseline. They exist "
            "for fixed-r075__h5-8s and fixed-r050__h5-30s, the two settings that "
            "led the three-seed confirmation.",
            "'status' prints which jobs are done, running or failed, with the log "
            "file of each failure.",
            "Training runs one fit at a time on the GPU; about 3-8 minutes each. "
            "Evaluation decodes the 35-minute Lance recording for every "
            "history setting and is the slow step.",
        ],
        params=[
            Param("phase", "enum", "Step", arg="--phase", required=True,
                  choices=["plan", "preflight", "prepare", "smoke", "train",
                           "evaluate", "alignment", "latency", "summarize", "status"],
                  default="plan",
                  help="plan prints every job, config and output path without "
                       "running anything. preflight checks and hashes every input. "
                       "prepare decodes each recording once and builds every "
                       "setting's dataset and cache. smoke runs one recording "
                       "through all 24 settings, two 2-epoch fits and a short "
                       "Lance replay. train fits every setting for the chosen "
                       "seed. evaluate grades the trained ones on Lance. alignment "
                       "measures whether stacking sweeps thickens or doubles the "
                       "floor. latency times each shortlisted checkpoint's scoring "
                       "pass on its own, and refuses to start while anything else "
                       "is using the GPU. summarize writes the comparison tables."),
            Param("arms", "text", "Only these settings", arg="--arms", repeat=True,
                  nargs=True, advanced=True,
                  placeholder="fixed-r050__h1, fixed-r050__h5-30s",
                  help="Limit prepare, train or evaluate to the named settings. "
                       "Leave empty for all 24, which run baseline-first. The "
                       "feature follow-ups (for example fixed-r075__h5-8s+age) only "
                       "run when named here."),
            Param("seed", "int", "Seed", arg="--seed", default=42, min=0, max=100000,
                  help="Training and evaluation seed. 42 is the screen; 43 and 44 "
                       "are the confirmation repeats for the baseline and the "
                       "shortlist."),
            Param("workers", "int", "Parallel jobs", arg="--workers", default=6,
                  min=1, max=16, advanced=True,
                  help="How many prepare or evaluate jobs run at once. Training "
                       "always runs one fit at a time."),
            Param("force", "bool", "Redo finished jobs", arg="--force", advanced=True,
                  help="Rerun jobs whose status already says done."),
            Param("no_stratify", "bool", "Skip Lance strata", arg="--no-stratify",
                  advanced=True,
                  help="Summarize without the per-candidate breakdown by range, "
                       "support, history stage and robot movement (faster)."),
        ],
        long_running=True,
    ),
    Command(
        id="train-mapeval", bin="rocklabel-train", sub="mapeval", stage="deploy",
        icon="🗺",
        title="Map evaluation",
        tagline="Replay a whole recording and grade the map it builds — and, "
                "optionally, clear the mid-air leftovers.",
        what="Plays a labelled recording start to finish through the real live "
             "pipeline — the operational floor band, 8 m range, the model's own "
             "input preparation, newest answer per 5 cm cell — and grades the map "
             "that comes out of it rather than the model's raw score. You get, per "
             "physical rock, how much of it ended up covered and how long after "
             "the robot first saw it; and for the arena as a whole, how much "
             "ground was wrongly claimed and for how many seconds.\n\n"
             "Tick 'Clear looked-through predictions' and it builds a second map "
             "beside the first, from the same scores in the same pass, in which a "
             "detection can be taken back once later beams have gone straight "
             "through where it sits and come back from further away. Both maps "
             "appear side by side in the report, sharing every input and every "
             "denominator.",
        why="Because the leaderboard score and the thing the robot drives on are "
            "not the same measurement. Predictions pile up per 5 cm cell and are "
            "only ever replaced by scoring that exact cell again, so a false "
            "detection hanging in mid-air stays there for the rest of the run — "
            "seeing the ground underneath it later does not touch it. On the "
            "competition recording 2,077 of 2,162 wrongly claimed cells had not "
            "been refreshed in over a minute. No ranking score can see that, "
            "because ranking never asks what the map looks like an hour in.",
        notes=[
            "The first run on a recording replays and scores it, which takes a "
            "few minutes; both results are cached, so changing the clearing "
            "settings afterwards costs seconds and never re-reads the recording "
            "or re-runs the model. Point a second checkpoint at the same frames "
            "folder and only its scores are computed.",
            "Clearing never touches what the model says this pass — it only ever "
            "removes things from the remembered map, and only where beams have "
            "actually contradicted them. Space nothing has looked through stays "
            "put, whatever its age or height.",
            "Start with the separation at 0.20 m and work down. A rock here is "
            "0.10-0.15 m tall, so this is the number standing between the "
            "cleanup and deleting the tops of real rocks — the report's per-rock "
            "table is where that shows up.",
        ],
        params=[
            Param("checkpoint", "path", "Checkpoint", arg="--checkpoint",
                  source="checkpoints", required=True,
                  help="The model whose map is being graded. A 'Geometric "
                       "traversability' entry grades the robot's traversability "
                       "cost (with or without memory) the same way; it replays "
                       "the whole recording through the robot's carving map, so "
                       "its first run takes about 15 minutes."),
            Param("recording", "path", "Recording", arg="--recording",
                  source="recordings", required=True,
                  help="The .mcap to replay, start to finish. Both formats are "
                       "auto-detected."),
            Param("labels", "path", "Labels", arg="--labels", source="labels",
                  required=True,
                  help="The rocks in this recording. They are the denominator "
                       "every coverage number is measured against, so this has "
                       "to be the label file for this exact recording."),
            Param("out", "outdir", "Output directory", arg="--out", required=True,
                  placeholder=f"{REPORT_ROOT}/map-evidence/<name>",
                  help="Where summary.md, per-rock.csv, timeline.csv and the two "
                       "accumulated maps land."),
            Param("clean", "bool", "Clear looked-through predictions",
                  arg="--clean",
                  help="Build the cleaned map alongside the untouched one. "
                       "Without this you get the control alone, which is the "
                       "honest baseline for what the model does today."),
            Param("min_separation_m", "float", "Clearing: height above the ground",
                  arg="--min-separation-m", unit="m", min=0.0, max=1.0, step=0.01,
                  default=0.20,
                  help="How far above the fitted local ground a detection has to "
                       "stand before clearing will even consider it, on top of "
                       "how rough that ground measured. Being high up is never "
                       "on its own a reason to delete anything — a rock's top is "
                       "also above its neighbours — it only makes a detection "
                       "eligible, and beams still have to contradict it. The "
                       "rocks here are 0.10-0.15 m tall."),
            Param("free_windows", "float", "Clearing: contradictions needed",
                  arg="--free-windows", min=1.0, max=20.0, step=1.0, default=3.0,
                  help="How many separate sweeps have to send a beam through a "
                       "spot and get something back from beyond it before the "
                       "detection there is taken back, counting from no evidence "
                       "either way. A detection always has returns behind it, so "
                       "the real cost is this plus whatever those banked — see "
                       "the two settings below."),
            Param("hit_windows", "float", "Clearing: what a fresh return buys back",
                  arg="--hit-windows", min=0.0, max=10.0, step=0.5, default=2.0,
                  advanced=True,
                  help="What one sweep that sees something there again banks in "
                       "its favour. Above 1, appearing is cheaper than "
                       "disappearing, which is the asymmetry you want: a real "
                       "obstacle coming back into view is restored immediately, "
                       "while removing one takes sustained evidence."),
            Param("max_windows_either_way", "float", "Clearing: evidence ceiling",
                  arg="--max-windows-either-way", min=1.0, max=20.0, step=1.0,
                  default=4.0, advanced=True,
                  help="Cap on how much evidence a spot can bank in either "
                       "direction, so a long stare can neither make a detection "
                       "impossible to remove nor an empty spot impossible to "
                       "fill in again."),
            Param("no_require_detached", "bool",
                  "Clearing: drop the above-the-ground restriction",
                  arg="--no-require-detached", advanced=True,
                  help="Normally only detections standing clear of an "
                       "established surface can be cleared at all. Tick this and "
                       "beam evidence may remove anything on its own, which "
                       "clears more and is how you find out what the restriction "
                       "is worth. It is the riskier setting: the restriction is "
                       "what keeps the tops of real rocks out of reach."),
            Param("cell_m", "float", "Clearing: ground cell size", arg="--cell-m",
                  unit="m", min=0.05, max=0.5, step=0.05, default=0.10,
                  advanced=True,
                  help="How finely the local ground model is built."),
            Param("support_windows", "int", "Clearing: sweeps before ground counts",
                  arg="--support-windows", min=1, max=10, default=2, advanced=True,
                  help="How many separate sweeps have to see a return before it "
                       "is allowed to help define where the ground is. This is "
                       "what stops one bad sweep becoming the floor."),
            Param("surface_radius_cells", "int", "Clearing: ground fit radius",
                  arg="--surface-radius-cells", min=1, max=10, default=3,
                  advanced=True, unit="cells",
                  help="How wide a patch the ground is fitted over, in cells. 3 "
                       "is a 70 cm square — wide enough to follow a slope, and "
                       "wider than any rock, so a rock cannot define the ground "
                       "it is sitting on."),
            Param("surface_min_cells", "int", "Clearing: cells the fit needs",
                  arg="--surface-min-cells", min=1, max=100, default=8,
                  advanced=True,
                  help="How many cells must contribute before a fitted ground "
                       "patch is believed. Below it the ground there stays "
                       "unknown and nothing above it is ever cleared."),
            Param("surface_max_residual_m", "float", "Clearing: roughest ground accepted",
                  arg="--surface-max-residual-m", unit="m", min=0.0, max=0.5,
                  step=0.01, default=0.08, advanced=True,
                  help="How far off flat a fitted patch may be and still count "
                       "as ground. Rougher than this and there is no saying what "
                       "is detached from what, so nothing there is cleared."),
            Param("pose_sigma_m", "float", "Clearing: pose slack",
                  arg="--pose-sigma-m", unit="m", min=0.0, max=0.5, step=0.01,
                  default=0.03, advanced=True,
                  help="How much the sensor's own position might be wrong by. "
                       "It does NOT widen the target - a beam still has to "
                       "enter the actual cell to count for anything. It sets "
                       "how much of a window's worth a crossing is worth: a "
                       "beam that goes straight through counts nearly in full, "
                       "one that clips an edge counts for very little, and "
                       "raising this lowers both. So more slack only ever "
                       "makes clearing slower, never more willing. The "
                       "sensor's movement inside one sweep is measured on top "
                       "of this rather than guessed at."),
            Param("endpoint_margin_m", "float", "Clearing: beam overshoot needed",
                  arg="--endpoint-margin-m", unit="m", min=0.0, max=1.0,
                  step=0.01, default=0.12, advanced=True,
                  help="How much further than the spot a beam has to reach "
                       "before it counts as having gone through rather than "
                       "landed on it."),
            Param("stride", "int", "Score every Nth sweep", arg="--stride",
                  min=1, max=200, default=10, advanced=True,
                  help="10 is one scoring pass every half second on this sensor, "
                       "about what the rig itself manages. Lower it and you get "
                       "a finer timeline for more replay time."),
            Param("window_s", "float", "Frame window", arg="--window-s", unit="s",
                  min=0.0, max=2.0, step=0.05, default=0.05, advanced=True,
                  help="Seconds of scans merged into one frame before the model "
                       "sees it. 0.05 is one full rotation of this sensor."),
            Param("threshold", "float", "Decision threshold", arg="--threshold",
                  min=0.0, max=1.0, step=0.01, advanced=True,
                  placeholder="the checkpoint's own",
                  help="Leave empty for the checkpoint's own tuned threshold. A "
                       "threshold picked by looking at the map being graded is a "
                       "diagnostic, not an operating point."),
            Param("frames_dir", "outdir", "Frames cache", arg="--frames-dir",
                  default="training/caches/mapeval", advanced=True,
                  help="Where the replayed geometry and the per-checkpoint "
                       "scores are kept so later runs skip both."),
            _device(),
            Param("rebuild", "bool", "Replay from the recording again",
                  arg="--rebuild", advanced=True,
                  help="Ignore the caches and decode and score the recording "
                       "from scratch."),
            Param("frontier_only", "bool", "Only re-read the saved maps at every threshold",
                  arg="--frontier-only", advanced=True,
                  help="Rewrite the equal-false-area table (threshold-frontier.csv "
                       "and the budgets) from the maps already saved in the output "
                       "folder, in seconds, without replaying or rescoring. Use it "
                       "on reports written before 21 September 2026: until then "
                       "that table credited 3D coverage only to rock number 1, so "
                       "every 'coverage at N false cells' figure was far too low. "
                       "The stored-threshold numbers were never affected."),
        ],
        long_running=True,
    ),
    Command(
        id="train-mapnet-cloud", bin="rocklabel-train", sub="mapnet-cloud", stage="dataset",
        icon="☁",
        title="Map model: stack a recording",
        tagline="Decode a recording once into the stacked point cloud the map model uses.",
        what="Replays a recording start to finish and keeps every return inside "
             "the rig's operational band (10 cm below to 60 cm above the measured "
             "floor, within 8 m of the robot), with the time it was measured. With "
             "a label file, the levelling is pinned to the one the labels were "
             "drawn in, exactly as Map evaluation does, and the file remembers "
             "which labels go with it.",
        why="The map model trains and grades on the accumulated map rather than "
            "on one sweep, and decoding a recording is the slow part. Do it once "
            "per recording; training cuts time prefixes and crops out of the "
            "result.",
        notes=[
            "Write clouds to training/caches/mapnet-v1/clouds/<name>.npz. "
            "Training refers to them by <name>: the volleyball runs are VB2 to "
            "VB13 and the competition recording is LANCE.",
            "About a second per volleyball recording and 45 seconds for the "
            "35-minute competition recording.",
        ],
        params=[
            Param("recording", "path", "Recording", arg="--recording",
                  source="recordings", required=True),
            Param("labels", "path", "Labels", arg="--labels", source="labels",
                  help="Pins the levelling to the label file's and is stored with "
                       "the cloud. Leave empty for an unlabelled recording."),
            Param("out", "outpath", "Output cloud", arg="--out", required=True,
                  placeholder="training/caches/mapnet-v1/clouds/NAME.npz"),
            Param("floor_z", "float", "Floor height", arg="--floor-z", unit="m",
                  advanced=True,
                  help="Only for a recording levelling cannot measure a floor in. "
                       "Empty: estimated from the returns near the robot."),
        ],
        long_running=True,
    ),
    Command(
        id="train-mapnet-train", bin="rocklabel-train", sub="mapnet-train", stage="train",
        icon="▦",
        title="Map model: train",
        tagline="Train the map model: find rocks on the accumulated map, not on one sweep.",
        what="Trains a small U-Net that looks at the accumulated map as a picture: "
             "a 2.5 cm grid holding, per cell, how high its returns sit above a "
             "local ground estimate, how they are spread with height, how many "
             "there are, and how bright. Training crops are cut from the map as "
             "it stood at a random moment of a random recording, then rotated, "
             "stretched, laid over synthetic mounds and craters, thinned and, "
             "optionally, given real rocks transplanted from elsewhere. Every "
             "epoch is graded on the competition map with the same frontier "
             "Map evaluation uses.",
        why="Every earlier model classifies a ball cut from the newest sweep, and "
            "that is where its false ground comes from: the rough, dug-over side "
            "of the arena, the crater and the wall bases look bumpy in one sweep "
            "and smooth in the map. Stacked over a run, every labelled rock is a "
            "crisp 15-30 cm bump.",
        notes=[
            "Two ways to use it. Volleyball only (the default) is the fair "
            "comparison with every earlier model. With 'Arena rock group' it "
            "also trains on six of the arena's twelve rocks and the ground "
            "nearest them, and is graded on the other six's ground only - "
            "that measures what arena labels are worth. Stitch the two groups "
            "into one arena map with 'Map model: stitch folds'.",
            "About 25 seconds an epoch on the RTX 3060 Ti; the default 40 epochs "
            "take about 20 minutes. Crops are built on the graphics card.",
            "The run folder holds log.csv (every epoch's arena numbers), one "
            "checkpoint per epoch and final.pt. The saved weights are a slow "
            "running average of training, which moves far less from epoch to "
            "epoch than the raw weights do.",
        ],
        params=[
            Param("out", "outdir", "Run folder", arg="--out", required=True,
                  placeholder="training/experiments/mapnet-v1/NAME"),
            Param("train", "text", "Training clouds", arg="--train", repeat=True, nargs=True,
                  placeholder="VB2, VB3, VB5, ...",
                  help="Cloud names to train on. Empty: every volleyball run except "
                       "VB4 and VB6, which are graded every epoch instead."),
            Param("val", "text", "Volleyball clouds to grade", arg="--val", repeat=True,
                  nargs=True, advanced=True, placeholder="VB4, VB6"),
            Param("lance_fold", "enum", "Arena rock group", arg="--lance-fold",
                  choices=["A", "B"],
                  help="Also train on this group of the arena's rocks (A: 5, 8, 9, "
                       "10, 11, 12; B: 1, 3, 4, 6, 7, 13) and the ground nearest "
                       "them. The model is then graded on the other group's ground "
                       "only. Leave empty for volleyball only."),
            Param("lance_holdout", "enum", "Four-way: hold out group", arg="--lance-holdout",
                  choices=["g1", "g2", "g3", "g4"], advanced=True,
                  help="The four-way split instead: train on every arena rock except "
                       "this group (g1: 9, 10, 11; g2: 1, 3, 4, 13; g3: 5, 8, 12; "
                       "g4: 6, 7) and grade on its ground only. Closer to what a model "
                       "trained on a fully labelled arena would do."),
            Param("lance_all", "bool", "Deployment fit: train on the whole arena",
                  arg="--lance-all", advanced=True,
                  help="Also train on every arena rock. This is the model to deploy; "
                       "its arena numbers are in-sample and measure nothing."),
            Param("lance_weight", "float", "Arena share of crops", arg="--lance-weight",
                  default=0.3, min=0.05, max=0.95, step=0.05, advanced=True),
            Param("wall_clear_m", "float", "Walls count as clear ground", unit="m",
                  arg="--wall-clear-m", default=0.0, min=0, max=2, advanced=True,
                  help="Label this band outside the arena outline as clear, so the "
                       "arena walls are learned as not-rock. 0 leaves it unlabelled. "
                       "Measured on the arena hold-outs it made things worse (the "
                       "rock against the east wall, and tall rocks generally, got "
                       "harder), so leave it at 0 and mask walls with the arena "
                       "outline instead."),
            Param("features", "enum", "Input channels", arg="--features",
                  choices=["profile", "base"], default="profile",
                  help="profile adds, per cell, the share of returns in each 2.5 cm "
                       "slice above the local ground. It was far ahead of base on "
                       "the arena from the first epochs."),
            Param("aug", "text", "Augmentation overrides (JSON)", arg="--aug",
                  advanced=True, placeholder='{"paste_p": 0.5}',
                  help="Overrides for the augmentation settings. paste_p is the "
                       "chance a crop gets one to three real rocks transplanted "
                       "onto it from other recordings."),
            Param("epochs", "int", "Epochs", arg="--epochs", default=40, min=1, max=400),
            Param("samples", "int", "Crops per epoch", arg="--samples", default=2000,
                  min=16, advanced=True),
            Param("batch", "int", "Batch", arg="--batch", default=16, min=1, advanced=True),
            Param("arch", "enum", "Network width", arg="--arch",
                  choices=["unet16", "unet32", "unet48", "unet64"], default="unet32",
                  advanced=True),
            Param("size", "int", "Crop side (cells)", arg="--size", default=192, min=64,
                  max=512, advanced=True, help="In 2.5 cm cells: 192 is 4.8 m."),
            Param("lr", "float", "Learning rate", arg="--lr", default=2e-3, advanced=True),
            Param("wd", "float", "Weight decay", arg="--wd", default=1e-2, advanced=True),
            Param("pos_weight", "float", "Rock weight", arg="--pos-weight", default=3.0,
                  min=1, advanced=True),
            Param("dice", "float", "Overlap loss weight", arg="--dice", default=0.5,
                  min=0, advanced=True),
            Param("ema", "float", "Weight average decay", arg="--ema", default=0.998,
                  min=0, max=0.9999, advanced=True,
                  help="0 saves the raw weights instead of the running average."),
            Param("seed", "int", "Seed", arg="--seed", default=42, min=0),
            Param("init", "path", "Start from", arg="--init", source="map_models",
                  advanced=True),
            Param("drop_channels", "text", "Zero these channels", arg="--drop-channels",
                  repeat=True, nargs=True, advanced=True,
                  help="An ablation: the named input channels are zeroed."),
            Param("tta", "bool", "Grade with rotations", arg="--tta", advanced=True),
            Param("no_lance_eval", "bool", "Skip arena grading", arg="--no-lance-eval",
                  advanced=True),
            Param("cpu_data", "bool", "Build crops on the CPU", arg="--cpu-data",
                  advanced=True, help="The slower reference implementation."),
            Param("workers", "int", "CPU crop workers", arg="--workers", default=10,
                  min=1, advanced=True),
        ],
        long_running=True,
    ),
    Command(
        id="train-geometric-model", bin="rocklabel-train", sub="geometric-model",
        stage="deploy", icon="⛰",
        title="Geometric model: make one",
        tagline="Save the robot's height test, with or without memory, as a model "
                "you can pick anywhere a checkpoint is picked.",
        what="Writes training/experiments/geometric/NAME/best.pt. It holds no "
             "network, just the settings of the robot's traversability test and "
             "of a memory on top. The test gives every 10 cm cell the robot's "
             "own cost: obstacle where the ground rises 15 cm within 30 cm, a "
             "buffer within 35 cm of one, and a slope-and-roughness cost "
             "elsewhere. The memory averages each cell's recent looks, "
             "forgetting with a half-life. Pick the file in Live view (either "
             "comparison window) or Map evaluation and it runs like any model.",
        why="To see whether geometry plus memory is good enough, side by side "
            "with a network on the same replayed run. On the KSC 2026 recording "
            "the robot's own output, averaged over time, found the rocks about as "
            "well as the map network; any single update did not.",
        notes=[
            "Four are already made: 'robot' (the port, no memory - the robot "
            "as it runs today), 'robot-memory' (the port, 60 s memory), and "
            "'robot-recorded' / 'robot-recorded-memory' (what the robot "
            "actually published, without and with the same memory).",
            "Its output is the robot's cost squeezed into 0 to 1, not a network "
            "confidence: drivable ground 0 to 0.5 (higher = steeper or rougher), "
            "the buffer round an obstacle 0.5 to 0.85, obstacle 1. Above 0.85 "
            "only the robot's own obstacles pass. In a live comparison one "
            "threshold slider drives both windows.",
            "The map it reads is the robot's: one point per 2 cm, added within "
            "2.5 m of the sensor, deleted when a later beam passes through it. "
            "Settings are the ones the robot printed at KSC 2026.",
        ],
        params=[
            Param("name", "text", "Name", arg="--name", required=True,
                  placeholder="robot-memory-30s",
                  help="Folder under training/experiments/geometric/. An existing "
                       "one is replaced - it is only settings."),
            Param("source", "enum", "Looks come from", arg="--source",
                  choices=list(_GEO_SOURCES), default=_GEO.source,
                  help="'computed' runs the robot's height test, ported, on the "
                       "replayed scans - works on any recording. 'recorded' "
                       "computes nothing: it plays back what the robot itself "
                       "published on its traversability topic while the "
                       "recording was made, in step with the replay. Only "
                       "recordings whose full robot bag sits beside them have it "
                       "(the KSC 2026 arena run does)."),
            Param("memory_half_life", "float", "Memory half-life", arg="--memory-half-life",
                  unit="s", min=0, step=5, default=_GEO.memory_half_life_s,
                  help="How long until a look counts half as much as a new one. "
                       "0 turns memory off: each cell is just its newest look, "
                       "which is what the robot does today. Longer smooths out "
                       "noise but is slower to notice ground the robot has dug."),
            Param("threshold", "float", "Threshold", arg="--threshold", min=0, max=1,
                  step=0.05, default=_GEO.threshold,
                  help="Output that counts as an obstacle. Above 0.85 only the "
                       "robot's own obstacles pass (0.9 is the default); 0.5 "
                       "also takes the buffer round them. With memory it is the "
                       "average over recent looks, so 0.9 means most recent "
                       "looks called the cell an obstacle."),
            Param("prior_clear_looks", "float", "Starting clear looks",
                  arg="--prior-clear-looks", min=0, step=0.5,
                  default=_GEO.prior_clear_looks, advanced=True,
                  help="Imaginary fully clear looks every cell starts with, so a single "
                       "stray look never makes a cell certain. Higher needs more "
                       "agreement before a cell is called."),
            Param("min_rise", "float", "Rise that blocks", arg="--min-rise", unit="m",
                  min=0.02, max=1, step=0.01, default=_GEO.min_grad_diff_m, advanced=True,
                  help="Height rise within the search radius that makes an "
                       "obstacle. The robot uses 0.15."),
            Param("search_radius", "float", "Search radius", arg="--search-radius",
                  unit="m", min=0.1, max=1, step=0.05,
                  default=_GEO.grad_search_radius_m, advanced=True,
                  help="Distance the rise is measured over. The robot uses 0.30."),
            Param("min_cell_points", "int", "Points per cell", arg="--min-cell-points",
                  min=1, max=50, default=_GEO.min_cell_points, advanced=True,
                  help="Map points a 10 cm cell needs to count as seen."),
            Param("chunk_range", "float", "Chunk half-width", arg="--chunk-range",
                  unit="m", min=1, max=10, step=0.5, default=_GEO.chunk_range_m,
                  advanced=True,
                  help="Each update covers a square this far either side of the "
                       "robot. The robot ran 4 m at KSC 2026."),
            Param("map_range", "float", "Map range", arg="--map-range", unit="m",
                  min=0.5, max=10, step=0.5, default=_GEO.map_range_m, advanced=True,
                  help="Returns further than this from the sensor never enter "
                       "the map, and beams only delete points out to it. The "
                       "robot used 2.5 m at KSC 2026; longer fills the chunk "
                       "sooner but with sparser, noisier far returns."),
            Param("map_voxel", "float", "Map voxel", arg="--map-voxel", unit="m",
                  min=0.005, max=0.1, step=0.005, default=_GEO.map_voxel_m, advanced=True,
                  help="The map holds one point per voxel of this size, like the "
                       "robot's 2 cm map."),
            Param("root", "dir", "Experiments folder", arg="--root",
                  default=EXPERIMENTS_ROOT, advanced=True),
        ],
    ),
    Command(
        id="train-mapnet-eval", bin="rocklabel-train", sub="mapnet-eval", stage="deploy",
        icon="🗺",
        title="Map model: grade on the arena",
        tagline="Grade map-model checkpoints on the competition map, beside every earlier model.",
        what="Builds the whole competition recording's map, runs the checkpoint "
             "(or several, averaged) over it and grades the result exactly as Map "
             "evaluation grades the per-ball models: rock coverage at every "
             "amount of wrongly-claimed ground, per-rock tables and pictures. The "
             "earlier models' saved maps are re-graded on the same ground in the "
             "same file, so every comparison shares its rocks and denominators.",
        why="To read a map-model result on the terms every other result in this "
            "project is quoted on. A checkpoint trained on one arena rock group "
            "is graded on the other group's ground automatically.",
        notes=[
            "'Grade over time' also runs the model on the map as it stood every "
            "N seconds, using only returns already measured, which is what the "
            "robot would have had on screen.",
            "Results: summary.json, grade.json, threshold-frontier.csv, "
            "map-*.png and map-control.npz in the output folder.",
        ],
        params=[
            Param("checkpoints", "path", "Checkpoint(s)", source="map_models",
                  required=True, repeat=True,
                  help="Several are averaged into one ensemble."),
            Param("out", "outdir", "Output folder", arg="--out", required=True,
                  placeholder="training/reports/mapnet-v1/NAME"),
            Param("tta", "bool", "Average rotations", arg="--tta",
                  help="Also read the map rotated and mirrored, and average."),
            Param("timeline", "float", "Grade over time every", arg="--timeline",
                  unit="s", min=0, advanced=True),
            Param("threshold", "float", "Threshold", arg="--threshold", default=0.5,
                  min=0, max=1, advanced=True),
            Param("fold", "enum", "Treat as trained on group", arg="--fold",
                  choices=["A", "B"], advanced=True,
                  help="Grade only the other group's ground. Defaults to the "
                       "checkpoint's own training setting."),
        ],
        long_running=True,
    ),
    Command(
        id="train-mapnet-view", bin="rocklabel-train", sub="mapnet-view", stage="deploy",
        icon="◉",
        title="Map model: look at a recording",
        tagline="Draw where a map model thinks the rocks are, on any stacked recording.",
        what="Builds the whole map of a stacked recording (from 'Map model: stack a "
             "recording'), runs the checkpoint over it and draws two panels: the "
             "height above the local ground, and the same map with every cell the "
             "model calls rock painted over it, plus the robot's path. Labels are "
             "optional; with them the rock outlines are drawn too.",
        why="How a fresh recording - a new arena, a practice run - gets checked "
            "before anyone has labelled it.",
        notes=[
            "The probabilities are written next to the picture as an .npz.",
            "A recording without brightness (the 12 and 14 May arena runs) works; "
            "the model was trained with brightness missing some of the time.",
        ],
        params=[
            Param("cloud", "path", "Stacked recording", source="map_clouds", required=True),
            Param("checkpoint", "path", "Checkpoint(s)", arg="--checkpoint",
                  source="map_models", required=True, repeat=True, nargs=True),
            Param("out", "outpath", "Picture", arg="--out", required=True,
                  placeholder="training/reports/mapnet-v1/view/NAME.png"),
            Param("threshold", "float", "Threshold", arg="--threshold", default=0.5,
                  min=0, max=1),
            Param("labels", "path", "Labels", arg="--labels", source="labels",
                  advanced=True),
        ],
        long_running=True,
    ),
    Command(
        id="train-mapnet-stitch", bin="rocklabel-train", sub="mapnet-stitch", stage="deploy",
        icon="⧉",
        title="Map model: stitch folds",
        tagline="One cross-validated arena map from the two arena-rock-group models.",
        what="Every cell of the arena takes its probability from the model that "
             "never saw a label on that ground: group A's ground from the model "
             "trained on group B, and the reverse. The stitched map is graded on "
             "all twelve rocks like any other full-arena map.",
        why="It turns the two half-arena results into one number that sits "
            "directly beside the full-arena figures of every earlier model.",
        notes=[
            "It is still one arena and one session, so it says what arena labels "
            "are worth on the same arena - not on a new one.",
        ],
        params=[
            Param("a", "path", "Trained on group A", arg="--a", source="map_models",
                  repeat=True, nargs=True,
                  help="Two-way split: the model(s) trained on rock group A."),
            Param("b", "path", "Trained on group B", arg="--b", source="map_models",
                  repeat=True, nargs=True),
            *[Param(g, "path", f"Held out {g}", arg=f"--{g}", source="map_models",
                    repeat=True, nargs=True, advanced=True,
                    help="Four-way split: give all four instead of A and B.")
              for g in ("g1", "g2", "g3", "g4")],
            Param("out", "outdir", "Output folder", arg="--out", required=True,
                  placeholder="training/reports/mapnet-v1/stitched"),
            Param("tta", "bool", "Average rotations", arg="--tta"),
            Param("threshold", "float", "Threshold", arg="--threshold", default=0.5,
                  min=0, max=1, advanced=True),
            Param("timeline", "float", "Grade over time every", arg="--timeline",
                  unit="s", min=0, advanced=True,
                  help="Also grade the stitched map as it stood every N seconds."),
        ],
        long_running=True,
    ),
    Command(
        id="train-replay", bin="rocklabel-train", sub="replay", stage="deploy",
        tier="tool", gui=True,
        icon="▶",
        title="Model replay",
        tagline="Run a checkpoint over any recording — no labels or dataset needed.",
        what="Rebuilds neighborhoods on the fly with the exact geometry stored in "
             "the checkpoint, scores every candidate center, and browses the run "
             "with confidence coloring and a live threshold slider. Works on "
             "either mcap format, labeled or not.",
        why="The honest test of a checkpoint: a recording it has never seen, with "
            "no dataset preparation in between. This is how myroom5 was checked "
            "as a true holdout.",
        notes=[
            "The region flags are a big speedup on wall- and ceiling-heavy "
            "recordings — the same z band you use live.",
            "Works with a per-point segmenter as well: it scores whole frames "
            "and colors every point instead of one center per ball. Give it "
            "the same thin z band you would use live, or it sees far more "
            "vertical structure than it was trained on and finds nothing.",
            "--dump writes frames, centers and probabilities to an .npz and exits "
            "without a window.",
        ],
        params=[
            _recording(),
            Param("checkpoint", "path", "Checkpoint", arg="--checkpoint",
                  source="checkpoints", required=True),
            *_region_params(),
            Param("stride", "int", "Frame stride", arg="--stride", min=1, advanced=True,
                  help="Keep every Nth frame. Defaults to the training config's."),
            Param("window_s", "float", "Frame window", arg="--window-s", unit="s",
                  min=0, max=2, step=0.05, advanced=True,
                  help="Merge scans into time-window frames first, for native "
                       "recordings. Defaults to the training config's."),
            _config(),
            _device(),
            Param("dump", "outpath", "Dump to npz", arg="--dump", advanced=True,
                  placeholder="probs.npz",
                  help="Write frame/centers/probs and exit without a window."),
        ],
    ),
    Command(
        id="train-view", bin="rocklabel-train", sub="view", stage="train",
        tier="tool", gui=True,
        icon="◫",
        title="Confidence view",
        tagline="Replay a generated dataset colored by model confidence, against ground truth.",
        what="Steps through a dataset run with the model's confidence painted on, "
             "next to the labels it was scored against — so false positives and "
             "false negatives are visible as geometry, not just as a number.",
        why="When a fold's F1 is disappointing, this shows you *which* rocks it "
            "misses and whether the misses share a shape.",
        notes=[
            "Sliding-window classifiers only. This view shows one confidence "
            "per sample center, which is not what a per-point segmenter "
            "produces — pick a _seg checkpoint and it says so and sends you to "
            "Model replay, which does handle them.",
        ],
        params=[
            Param("dataset_dir", "dir", "Dataset", source="datasets", required=True),
            Param("checkpoint", "path", "Checkpoint", arg="--checkpoint",
                  source="checkpoints", required=True),
            Param("run", "text", "Run id", arg="--run",
                  help="Only needed if the dataset holds several runs."),
            Param("frame", "int", "Start frame", arg="--frame", min=0),
            _device(),
        ],
    ),
]

COMMANDS_BY_ID = {c.id: c for c in COMMANDS}


# --------------------------------------------------------------------------- #
# argv construction
# --------------------------------------------------------------------------- #
def _is_blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


#: Port the live control panel binds by default (rocklabel.live.webui). Kept
#: here as a literal so the preview does not have to import the live stack —
#: test_panel_port_matches_the_cli guards the two against drifting apart.
PANEL_DEFAULT_PORT = 8770


def build_argv(cmd: Command, values: dict, panel_port: int | None = None) -> list[str]:
    """Turn form values into the argv the CLI expects.

    Positionals keep their catalog order and come first (matching every
    rocklabel subparser); flags follow. Blank values are simply omitted, which
    is what makes "leave empty for the default" work end to end.

    For a :attr:`Command.panel` command this also appends ``--web-ui
    --no-browser``: launched from the dashboard you are already in a browser,
    so the controls belong on this page and the Open3D window is better off
    giving the scene its whole screen. ``--no-browser`` because the dashboard
    embeds the panel itself rather than letting the child open a stray tab.

    ``panel_port`` names the port the job will be given; it is only spelled out
    when it differs from the CLI's own default, so the drawer's preview matches
    what actually runs in the ordinary case of one live job at a time.
    """
    argv = [cmd.bin, cmd.sub]
    positional: list[str] = []
    flags: list[str] = []

    for p in cmd.params:
        raw = values.get(p.name)
        if p.kind == "bool":
            if raw:
                flags.append(p.arg)
            continue
        if _is_blank(raw):
            if p.required:
                raise ValueError(f"{p.label} is required")
            continue
        if p.repeat:
            parts = [s.strip() for s in str(raw).split(p.sep) if s.strip()]
            if p.arg is None:
                positional.extend(parts)
            elif p.nargs:
                # nargs="+" style: one flag, many values
                flags.append(p.arg)
                flags.extend(parts)
            else:
                for part in parts:  # repeatable flag: --topic A --topic B
                    flags.extend([p.arg, part])
            continue
        text = str(raw).strip()
        if p.arg is None:
            positional.append(text)
        else:
            flags.extend([p.arg, text])

    argv.extend(positional)
    argv.extend(flags)
    if cmd.panel:
        argv.append("--web-ui")
        if panel_port is not None and panel_port != PANEL_DEFAULT_PORT:
            argv.extend(["--web-port", str(panel_port)])
        argv.append("--no-browser")
    return argv


def quote_argv(argv: list[str]) -> str:
    """Shell-ish rendering for the command preview."""
    import shlex

    return " ".join(shlex.quote(a) for a in argv)


def to_json() -> dict:
    """Serialize the catalog for the browser."""
    from dataclasses import asdict

    return {
        "stages": STAGES,
        "commands": [asdict(c) | {"cli": c.cli} for c in COMMANDS],
    }
