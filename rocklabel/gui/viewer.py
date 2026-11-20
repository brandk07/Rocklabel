"""All Open3D code lives in this module (see §9.4: keep everything else headless).

Entry points:
  run_labeler_gui       modern labeling app: side panel, buttons, sliders,
                        rock list, turbo/inferno colormaps
  run_labeler_fallback  VisualizerWithVertexSelection + terminal prompts
  FrameBrowserApp       interactive dataset-preview browser with a transport
                        bar (prev/next/play/slider) used by `rocklabel preview`
  show_driftcheck       overlay early/late accumulations around one rock
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field

from types import SimpleNamespace

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from scipy.spatial import cKDTree

from .camera import CAMERA_HELP, CAMERA_HINT, PivotCamera
from ..dataset.labeling import inside_arena, points_in_polygon_xy, points_in_rock
from ..labels import KINDS, SUNKEN_KINDS, sync_bounds, translate_rock
from ..labels import _LIST_OF as LIST_OF
# Pure-NumPy scale helpers, shared with the live viewer so one slider position
# means the same thing there and here (both work in fraction of full scale).
from ..live.colormap import clamp_range, move_range_end, percentile_range
from ..geometry.candidates import find_candidates
from ..geometry.relief import depth_below_ground, relief_above_ground

RADIUS_STEP = 0.02
NUDGE_STEP = 0.02
ZCLIP_STEP = 0.05
HIGHLIGHT_COLOR = [0.10, 1.00, 0.85]
PREVIEW_COLOR = [0.30, 0.85, 1.00]
WIRE_SELECTED = [1.00, 0.85, 0.10]
WIRE_NORMAL = [0.95, 0.20, 0.15]
#: Craters are blue, so a crater outline can never be read as a rock (red).
WIRE_CRATER = [0.25, 0.55, 1.00]
#: Trenches are purple: not a rock (red), not a crater (blue).
WIRE_TRENCH = [0.75, 0.40, 1.00]
#: Panel tint for each kind's switch button while it is the active kind.
KIND_TINT = {"rock": gui.Color(0.62, 0.16, 0.12), "crater": gui.Color(0.14, 0.33, 0.72),
             "trench": gui.Color(0.45, 0.20, 0.68)}
KIND_TEXT = {"rock": gui.Color(1.00, 0.45, 0.38), "crater": gui.Color(0.45, 0.70, 1.00),
             "trench": gui.Color(0.80, 0.55, 1.00)}
KIND_COLOR_NAME = {"rock": "red", "crater": "blue", "trench": "purple"}
#: Slack outside a crater lasso's automatic heights, so the rim and floor
#: points the outline was drawn around are inside the prism, not on its skin.
CRATER_MARGIN_M = 0.03
CANDIDATE_COLOR = [1.00, 0.30, 0.95]   # the blob G last flew to
START_COLOR = [0.20, 1.00, 0.30, 1.0]   # robot's position when recording began
#: How far one press of R turns the camera around the middle of the screen.
ROTATE_STEP_DEG = 15.0
#: Field of view in the top-down view (T), and the normal one it returns to.
#: Narrow on purpose: with the camera backed off to keep the same patch on
#: screen, a rock's top sits almost exactly over its base wherever it is on
#: screen (at 60 deg a 15 cm rock 2 m off centre leans ~6 cm; at 15 deg ~1 cm).
TOP_DOWN_FOV_DEG = 15.0
NORMAL_FOV_DEG = 60.0
#: Arena boundary: green, so it never reads as a rock outline (red/yellow).
ARENA_COLOR = [0.25, 0.90, 0.45]
#: In-progress arena outline: the same green, lighter, so the ring being
#: clicked reads as "this is the arena" and not as another rock lasso (cyan).
ARENA_PREVIEW_COLOR = [0.60, 1.00, 0.70]
#: The arena ring is also drawn as a short fence this tall (metres, or 5% of
#: the cloud's z extent if that is more). A ring lying flat on the floor is
#: invisible from above - it disappears into the floor points it sits in.
ARENA_FENCE_M = 0.35
#: Points outside the arena keep their shape but lose their color: luminance
#: is remapped into this gray band, so "out" reads at a glance from any angle
#: while the geometry stays legible enough to aim the next click at.
OUTSIDE_GRAY = (0.24, 0.34)  # (darkest, span)
#: Editing tools, in the order of the panel's tool buttons.
TOOLS = ("navigate", "box", "lasso", "arena")
TOOL_CAPTIONS = {"navigate": "Navigate", "box": "Box", "lasso": "Lasso", "arena": "Arena"}

BG_COLOR = [0.055, 0.06, 0.075, 1.0]
ACCENT = gui.Color(0.30, 0.65, 1.00)
DIM = gui.Color(0.62, 0.64, 0.70)
OK_GREEN = gui.Color(0.35, 0.85, 0.45)
WARN = gui.Color(1.00, 0.75, 0.25)


# -- colormaps ---------------------------------------------------------------

def _turbo(t: np.ndarray) -> np.ndarray:
    """Google's Turbo colormap (polynomial approximation), t in [0, 1]."""
    t = np.clip(t, 0.0, 1.0)
    r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
    g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
    b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


_INFERNO_STOPS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
_INFERNO_COLORS = np.array([
    [0.0015, 0.0005, 0.0139],
    [0.2582, 0.0386, 0.4065],
    [0.5783, 0.1480, 0.4044],
    [0.8650, 0.3168, 0.2261],
    [0.9876, 0.6453, 0.0399],
    [0.9884, 0.9984, 0.6449],
])


def _inferno(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return np.stack(
        [np.interp(t, _INFERNO_STOPS, _INFERNO_COLORS[:, c]) for c in range(3)], axis=-1
    )


def colorize(values: np.ndarray, cmap: str = "turbo",
             pct: tuple[float, float] = (2.0, 98.0)) -> np.ndarray:
    """Map scalars to RGB with robust percentile normalization."""
    if len(values) == 0:
        return np.empty((0, 3))
    lo, hi = np.percentile(values, list(pct))
    t = np.clip((values - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return _inferno(t) if cmap == "inferno" else _turbo(t)


def height_colors(z: np.ndarray) -> np.ndarray:
    return colorize(z, "turbo")


def relief_colors(relief: np.ndarray, high_m: float = 0.25) -> np.ndarray:
    """Colour by height above the local ground, on a fixed 0..``high_m`` scale.

    Fixed on purpose. A percentile ramp re-normalizes every time the visible
    set changes, so a rock is bright until you clip away the sand and then it
    is not — the one thing you must not have while deciding what is a rock.
    Here 10 cm is the same colour whatever else is on screen, and anything at
    or above ``high_m`` saturates rather than compressing the rest.
    """
    t = np.clip(np.asarray(relief, dtype=np.float64) / max(high_m, 1e-3), 0.0, 1.0)
    return _turbo(t)


def reflectivity_colors(inten: np.ndarray,
                        limits: tuple[float, float] | None = None) -> np.ndarray:
    """Reflectivity (RSSI) coloring over an explicit ``(low, high)`` window.

    ``limits`` are absolute, in the same units the offline path normalizes
    intensity to (fraction of the sensor's full scale, see
    :func:`rocklabel.recording.mcap_io.intensity_scale_for_peak`), and both ends clamp
    hard: a return at or above ``high`` takes the top color rather than being
    squeezed into the ramp with everything else. That is the difference that
    matters on arena data, where every return lands in a narrow band and any
    scale covering the whole of it paints the floor and the rocks the same
    color. ``None`` falls back to the frame's own 5-95 percentile window,
    which is the same idea fitted automatically — convenient, but it moves
    whenever the visible points change.
    """
    if len(inten) and float(inten.max()) <= 0.0:
        return np.full((len(inten), 3), 0.35)  # no RSSI data: flat gray
    if limits is None:
        return colorize(inten, "inferno", pct=(5.0, 95.0))
    lo, hi = clamp_range(*limits)
    t = (np.asarray(inten, dtype=np.float64) - lo) / (hi - lo)
    return _inferno(np.clip(t, 0.0, 1.0))


# -- small helpers -----------------------------------------------------------

def _ensure_app() -> gui.Application:
    # Open3D's Filament renderer needs X11 window handles, but its windowing
    # layer picks the native Wayland backend when XDG_SESSION_TYPE=wayland,
    # which segfaults in XSendEvent during create_window. Claim an x11
    # session so it falls back to XWayland.
    if sys.platform.startswith("linux") and os.environ.get("XDG_SESSION_TYPE") == "wayland":
        os.environ["XDG_SESSION_TYPE"] = "x11"
    app = gui.Application.instance
    app.initialize()
    return app


def _sphere_mesh(center: np.ndarray, radius: float) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=float(radius), resolution=24)
    mesh.compute_vertex_normals()
    mesh.translate(np.asarray(center, float))
    return mesh


def _point_cloud(xyz: np.ndarray, rgb: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(xyz, np.float64)))
    rgb = np.asarray(rgb, np.float64)
    if rgb.ndim == 1:
        pcd.paint_uniform_color(rgb)
    else:
        pcd.colors = o3d.utility.Vector3dVector(rgb)
    return pcd


def _unlit_material(point_size: float = 3.0) -> rendering.MaterialRecord:
    mat = rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = float(point_size)
    return mat


def _line_material(width: float = 2.0) -> rendering.MaterialRecord:
    mat = rendering.MaterialRecord()
    mat.shader = "unlitLine"
    mat.line_width = float(width)
    return mat


def _box_lineset(lo: np.ndarray, hi: np.ndarray) -> o3d.geometry.LineSet:
    hi = np.maximum(np.asarray(hi, float), np.asarray(lo, float) + 1e-4)
    aabb = o3d.geometry.AxisAlignedBoundingBox(np.asarray(lo, float), hi)
    return o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(aabb)


def _prism_lineset(verts_xy: np.ndarray, z0: float, z1: float) -> o3d.geometry.LineSet:
    """Wireframe of a polygon extruded from z0 to z1."""
    v = np.asarray(verts_xy, float)
    n = len(v)
    pts = np.vstack([np.c_[v, np.full(n, float(z0))], np.c_[v, np.full(n, float(z1))]])
    ring = [[i, (i + 1) % n] for i in range(n)]
    lines = ring + [[a + n, b + n] for a, b in ring] + [[i, i + n] for i in range(n)]
    return o3d.geometry.LineSet(o3d.utility.Vector3dVector(pts),
                                o3d.utility.Vector2iVector(np.asarray(lines, np.int32)))


def _polyline_lineset(pts: np.ndarray, close: bool) -> o3d.geometry.LineSet:
    pts = np.asarray(pts, float)
    lines = [[i, i + 1] for i in range(len(pts) - 1)]
    if close and len(pts) >= 3:
        lines.append([len(pts) - 1, 0])
    return o3d.geometry.LineSet(o3d.utility.Vector3dVector(pts),
                                o3d.utility.Vector2iVector(np.asarray(lines, np.int32)))


def _setup_scene(scene_widget: gui.SceneWidget) -> None:
    scene_widget.scene.set_background(BG_COLOR)
    scene_widget.scene.show_skybox(False)
    scene_widget.scene.set_lighting(
        rendering.Open3DScene.LightingProfile.MED_SHADOWS, (0.577, -0.577, -0.577)
    )


def _header(panel: gui.Vert, em: float, title: str, subtitle: str) -> None:
    t = gui.Label(title)
    t.text_color = ACCENT
    panel.add_child(t)
    s = gui.Label(subtitle)
    s.text_color = DIM
    panel.add_child(s)


def _help_block(text: str) -> gui.Widget:
    lbl = gui.Label(text)
    lbl.text_color = DIM
    return lbl


# ===========================================================================
# Labeler
# ===========================================================================

HELP_TEXT = CAMERA_HELP + """
  Shift+click      place a sphere rock (any tool; rocks only)
  Ctrl+click       select the nearest label
kind  (keys 1 / 2 / 3 or the buttons at the top)
  1  rock          everything placed from now on is a rock (red)
  2  crater        ...or a crater (blue). Craters are saved in their own
                   list, so nothing that trains on rocks ever sees one
  3  trench        ...or a trench (purple). Works exactly like a crater,
                   saved in a third list of its own
  K                step the selected label rock -> crater -> trench -> rock
tools  (keys N / B / L / A or the button row)
  N  navigate      plain drags move the camera
  B  box           drag the footprint on the ground, release, then
                   set width/depth/height
  L  lasso         click the outline point by point; Enter or
                   double-click closes it, Esc cancels. A rock gets
                   base = lowest click, top = top of the points inside;
                   a crater gets top = its rim, base = under its floor
  A  arena         same clicking, but the ring becomes the competition
                   boundary: a green fence, everything outside drawn
                   gray (from the 3rd click on). Nothing outside it
                   becomes a training sample. Shift+A removes it
  points inside the active shape light up in cyan
finding  (the Find section follows the kind)
  hide slider  rock: hide points less than N cm above the ground
               beneath them; 8-10 cm makes the sand vanish.
               crater: hide points less than N cm below the ground
               around them; 4-6 cm leaves only the hollows
  G            fly to the next blob still on screen, biggest first,
               skipping ones already labelled (Shift+G goes back)
keys
  C          cycle color: height / relief / reflectivity. Relief is
             height above the ground beneath (depth below the ground
             around, on Crater), so slopes and sag do not hide things
  + / -      grow/shrink selected (radius, box, or lasso top)
  arrows     nudge selected in x/y      PgUp/PgDn  nudge in z
  X / Del    delete selected            F  fly to selected
  R          turn 15 deg around the middle of the screen (Shift+R back)
  T          top-down view (drags pan, wheel zooms); T again goes back
  green dot  where the robot was when the recording started
z clip     the Display section's z min/max hides points while you
           drag, but where you leave it is saved as the run's training
           height band ("Reset to full height" = no limit)
complete   tick "every rock / crater is outlined" only when it is true:
           training uses it to decide what a recording may teach
  S          save      Q/Esc  quit (auto-saves)
fly mode: WASD + drag to look; panel keys are disabled while flying"""


def _count_text(labelset) -> str:
    """"12 rocks · 3 craters" for the status line and the terminal."""
    parts = []
    for kind in KINDS:
        n = labelset.count(kind)
        parts.append(f"{n} {kind if n == 1 else LIST_OF[kind]}")
    return " · ".join(parts)


def _label_row(r) -> str:
    """One Labels-list row: kind first, so a crater never reads as a rock."""
    tag = f"{r.kind.upper():6s} #{r.id}"
    if r.shape == "box":
        return f"{tag}  box  {r.size[0]:.2f} × {r.size[1]:.2f} × {r.size[2]:.2f} m"
    if r.shape == "polygon":
        return f"{tag}  lasso  {len(r.vertices)} pts  h={r.z_range[1] - r.z_range[0]:.2f} m"
    return (f"{tag}  sphere  r={r.radius:.2f} m  "
            f"({r.center[0]:.2f}, {r.center[1]:.2f}, {r.center[2]:.2f})")


def _fov_ratio(fov_deg: float) -> float:
    """How much further back a camera with ``fov_deg`` must sit to show what
    the normal 60 deg view shows."""
    return (np.tan(np.radians(NORMAL_FOV_DEG / 2.0))
            / np.tan(np.radians(fov_deg / 2.0)))


class _LabelerApp(PivotCamera):
    """Interactive rock and crater labeling window (open3d.visualization.gui)."""

    def __init__(self, xyz, inten, labelset, save_path, cfg, z_min, z_max,
                 counts=None, start_pose=None):
        self.xyz = xyz
        #: 4x4 robot pose at the first scan, for the start marker (None = none).
        self.start_pose = None if start_pose is None else np.asarray(start_pose, float)
        self.inten = inten
        #: How many scans hit each voxel. The sharpest terrain-vs-stray signal
        #: there is: a rock comes back in the same voxel every time the sensor
        #: looks at it, a grazing-angle stray lands somewhere new each scan.
        self.counts = (np.asarray(counts) if counts is not None
                       else np.ones(len(xyz), np.int64))
        #: Hide voxels hit by fewer scans than this. 1 shows everything.
        self.min_hits = 1
        #: Blobs G cycles through; rebuilt whenever what is on screen changes.
        self._candidates: list | None = None
        self._cand_i = -1
        self.labelset = labelset
        self.save_path = save_path
        self.default_radius = cfg["labeler"]["default_rock_radius_m"]
        self.color_mode = "height"
        self.point_size = 2.5
        #: Reflectivity color window, (low, high) fractions of full scale, hard
        #: clamped at both ends. Seeded from the cloud's own 5-95 percentile —
        #: the window the old fixed stretch used — so the first look is the
        #: familiar one, and from there the sliders move it without the colors
        #: shifting under you every time the z clip changes.
        self.refl_range = percentile_range(inten, (5.0, 95.0), full_scale=1.0) \
            or (0.0, 1.0)
        #: Height of every point above the ground *beneath it* (see
        #: :mod:`rocklabel.geometry.relief`). Computed once here rather than lazily
        #: because everything below — the colour ramp, the clip, the status
        #: line — wants it, and on a few million points it costs a fraction
        #: of a second.
        self.relief = relief_above_ground(xyz)
        #: Top of the relief colour ramp, metres. A rock is a rock at 25 cm.
        self.relief_high = 0.25
        #: Hide anything standing less than this above the local ground. 0
        #: shows everything; raising it is what makes the sand go away.
        self.relief_min = 0.0
        #: What the next label becomes: "rock" or "crater". The Find section,
        #: the relief colours and every new shape follow it.
        self.kind = "rock"
        #: Depth of every point below the ground around it - the crater
        #: version of ``relief``. Computed the first time Crater is picked,
        #: so a rock-only session never pays for it.
        self.depth: np.ndarray | None = None
        #: On Crater, hide anything lying less than this below the ground
        #: around it. The crater twin of ``relief_min``, kept separately so
        #: flipping the kind back and forth does not lose either setting.
        self.depth_min = 0.0
        zlo, zhi = float(xyz[:, 2].min()), float(xyz[:, 2].max())
        self.z_bounds = (zlo, zhi)
        # The clip is both the view filter and the saved training height band,
        # so reopening a labeled run has to come back up on the band it was
        # left at - otherwise the first save would quietly widen it back to the
        # whole cloud. Explicit --z-min/--z-max still win over the saved band.
        saved = labelset.z_band
        self.z_min = float(z_min) if z_min is not None else (
            saved[0] if saved is not None else zlo)
        self.z_max = float(z_max) if z_max is not None else (
            saved[1] if saved is not None else zhi)
        self.selected_id: int | None = None
        self._tree: cKDTree | None = None
        self._status_flash = ""

        # tools / interaction state
        self.tool = "navigate"                 # navigate | box | lasso
        self._box_height = max(0.30, 2.0 * self.default_radius)
        self._box_active = False               # a box drag is in progress
        self._box_anchor: np.ndarray | None = None
        self._box_corner: np.ndarray | None = None
        self._lasso: list[np.ndarray] = []
        self._lasso_gen = 0                    # invalidates in-flight vertex picks
        self._shaded_arena: np.ndarray | None = None   # polygon the cloud is grayed by
        self._inside_count: int | None = None          # visible points inside it
        self._highlight_rock = None            # shape whose points glow cyan
        self._shift_down = False               # KeyEvent has no modifier state
        #: (eye, target, up, fov) of the 3D view T left; None = not top-down.
        self._top_down: tuple | None = None
        self._pan_grab: np.ndarray | None = None  # ground point a pan drags

        app = _ensure_app()
        self.window = app.create_window("rocklabel - labeler", 1500, 940)
        em = self.window.theme.font_size

        self.scene = gui.SceneWidget()
        self.scene.scene = rendering.Open3DScene(self.window.renderer)
        _setup_scene(self.scene)
        # The box/lasso tools own the mouse, so _on_mouse drives the shared
        # camera helpers itself instead of letting it install its own handler.
        self.install_camera(self.scene, self.window, handle_mouse=False)
        self.scene.set_on_mouse(self._on_mouse)
        self.scene.set_on_key(self._on_key)

        self.cloud_mat = _unlit_material(self.point_size)
        self.sphere_mat = rendering.MaterialRecord()
        self.sphere_mat.shader = "defaultLitTransparency"
        self.sphere_mat.base_color = [0.95, 0.20, 0.15, 0.45]
        self.selected_mat = rendering.MaterialRecord()
        self.selected_mat.shader = "defaultLitTransparency"
        self.selected_mat.base_color = [1.0, 0.85, 0.1, 0.60]
        self.crater_mat = rendering.MaterialRecord()
        self.crater_mat.shader = "defaultLitTransparency"
        self.crater_mat.base_color = WIRE_CRATER + [0.45]
        self.trench_mat = rendering.MaterialRecord()
        self.trench_mat.shader = "defaultLitTransparency"
        self.trench_mat.base_color = WIRE_TRENCH + [0.45]

        self._build_panel(em)
        self.window.add_child(self.scene)
        self.window.add_child(self.panel)
        self.window.set_on_layout(self._on_layout)

        self._rebuild_cloud(first=True)   # also draws the arena and grays outside it
        self._draw_start()
        for rock in self.labelset.all_labels():
            self._draw_rock(rock)
        self._refresh_rock_list()
        self._update_status()

    # -- panel construction -------------------------------------------------

    def _build_panel(self, em: float) -> None:
        # Scrollable: the panel outgrows short windows. What every label needs
        # (kind, tool, Find) sits at the top; the rarely touched sections
        # (Camera, Display, Shortcuts) start closed.
        self.panel = gui.ScrollableVert(
            0.5 * em, gui.Margins(0.8 * em, 0.8 * em, 0.8 * em, 0.8 * em))
        _header(self.panel, em, "ROCK & CRATER LABELER",
                f"{self.labelset.run_id or 'unnamed run'} · 1/2/3 kind · N/B/L/A tool")

        # --- kind switch ---
        # Two toggle buttons rather than a dropdown: which kind the next shape
        # becomes is the one setting that silently ruins labels if it is
        # wrong, so it has to be visible and tinted at a glance.
        kind_row = gui.Horiz(0.4 * em)
        self.kind_btns: dict[str, gui.Button] = {}
        for i, kind in enumerate(KINDS):
            btn = gui.Button(f"{kind.capitalize()} ({i + 1})")
            btn.toggleable = True
            btn.horizontal_padding_em = 1.2
            btn.set_on_clicked(lambda k=kind: self._set_kind(k))
            kind_row.add_child(btn)
            self.kind_btns[kind] = btn
        self.panel.add_child(kind_row)
        self.kind_label = gui.Label("")
        self.panel.add_child(self.kind_label)

        # --- tool row ---
        tool_row = gui.Horiz(0.25 * em)
        self.tool_btns: dict[str, gui.Button] = {}
        for tool in TOOLS:
            btn = gui.Button(f"{TOOL_CAPTIONS[tool]} ({tool[0].upper()})")
            btn.toggleable = True
            btn.horizontal_padding_em = 0.4
            btn.set_on_clicked(lambda t=tool: self._set_tool(t))
            tool_row.add_child(btn)
            self.tool_btns[tool] = btn
        self.panel.add_child(tool_row)
        self.tool_hint = gui.Label("Shift+click places a sphere rock")
        self.tool_hint.text_color = DIM
        self.panel.add_child(self.tool_hint)
        self.arena_label = gui.Label("")
        self.panel.add_child(self.arena_label)

        # --- find section ---
        find = gui.CollapsableVert("Find", 0.35 * em, gui.Margins(em, 0, 0, 0))
        find.set_is_open(True)
        # The stray-return filter. Ground and rocks are hit in the same voxel
        # scan after scan; a far grazing return almost never is, so on the
        # Lance runs half of all voxels are hit exactly once and nearly none
        # of them are rock. Live, unlike --min-hits, so you can watch it work.
        find.add_child(gui.Label("Hide spots seen by fewer than N scans"))
        self.min_hits_slider = gui.Slider(gui.Slider.INT)
        self.min_hits_slider.set_limits(1, 30)
        self.min_hits_slider.int_value = self.min_hits
        self.min_hits_slider.set_on_value_changed(self._on_min_hits)
        find.add_child(self.min_hits_slider)
        self.min_hits_label = gui.Label("")
        self.min_hits_label.text_color = DIM
        find.add_child(self.min_hits_label)
        self._refresh_min_hits_label()
        # The relief clip. It is what unblocks labelling on a textured floor:
        # dial it up and the sand, ruts and footprints drop out, leaving only
        # what stands proud of the ground - or, on Crater, only what lies
        # below it. Independent of the colour mode on purpose.
        self.relief_min_caption = gui.Label("")
        find.add_child(self.relief_min_caption)
        self.relief_min_slider = gui.Slider(gui.Slider.DOUBLE)
        self.relief_min_slider.set_limits(0.0, 40.0)
        self.relief_min_slider.double_value = self.relief_min * 100.0
        self.relief_min_slider.set_on_value_changed(self._on_relief_min)
        find.add_child(self.relief_min_slider)
        self.relief_label = gui.Label("")
        self.relief_label.text_color = DIM
        find.add_child(self.relief_label)
        cand_row = gui.Horiz(0.5 * em)
        prev_btn = gui.Button("< Prev")
        prev_btn.set_on_clicked(lambda: self._next_candidate(-1))
        cand_row.add_child(prev_btn)
        self.next_cand_btn = gui.Button("Next rock candidate (G) >")
        self.next_cand_btn.set_on_clicked(lambda: self._next_candidate(1))
        cand_row.add_child(self.next_cand_btn)
        find.add_child(cand_row)
        self.cand_label = gui.Label("G flies to each blob left on screen")
        self.cand_label.text_color = DIM
        find.add_child(self.cand_label)
        self.panel.add_child(find)

        # --- labels section (both kinds in one list) ---
        self.rocks_section = gui.CollapsableVert("Labels", 0.35 * em, gui.Margins(em, 0, 0, 0))
        self.rocks_section.set_is_open(True)
        self.rock_list = gui.ListView()
        self.rock_list.set_max_visible_items(8)
        self.rock_list.set_on_selection_changed(self._on_list_select)
        self.rocks_section.add_child(self.rock_list)

        # per-shape editors; visibility follows the selected rock's shape
        self.sphere_edit = gui.Vert(0.25 * em)
        self.sphere_edit.add_child(gui.Label("Radius of selected (m)"))
        self.radius_slider = gui.Slider(gui.Slider.DOUBLE)
        self.radius_slider.set_limits(0.03, 1.0)
        self.radius_slider.double_value = self.default_radius
        self.radius_slider.set_on_value_changed(self._on_radius)
        self.sphere_edit.add_child(self.radius_slider)
        self.rocks_section.add_child(self.sphere_edit)

        self.box_edit = gui.Vert(0.25 * em)
        self.box_sliders = []
        for axis, caption in enumerate(("Width X (m)", "Depth Y (m)", "Height Z (m)")):
            self.box_edit.add_child(gui.Label(caption))
            s = gui.Slider(gui.Slider.DOUBLE)
            s.set_limits(0.03, 4.0)
            s.set_on_value_changed(lambda v, a=axis: self._on_box_size(a, v))
            self.box_edit.add_child(s)
            self.box_sliders.append(s)
        self.rocks_section.add_child(self.box_edit)

        zlo, zhi = self.z_bounds
        zpad = max((zhi - zlo) * 0.05, 0.2)
        self.poly_edit = gui.Vert(0.25 * em)
        self.poly_edit.add_child(gui.Label("Lasso base z (m)"))
        self.poly_z0_slider = gui.Slider(gui.Slider.DOUBLE)
        self.poly_z0_slider.set_limits(zlo - zpad, zhi + zpad)
        self.poly_z0_slider.set_on_value_changed(lambda v: self._on_poly_z(0, v))
        self.poly_edit.add_child(self.poly_z0_slider)
        self.poly_edit.add_child(gui.Label("Lasso top z (m)"))
        self.poly_z1_slider = gui.Slider(gui.Slider.DOUBLE)
        self.poly_z1_slider.set_limits(zlo - zpad, zhi + zpad)
        self.poly_z1_slider.set_on_value_changed(lambda v: self._on_poly_z(1, v))
        self.poly_edit.add_child(self.poly_z1_slider)
        self.rocks_section.add_child(self.poly_edit)
        self.box_edit.visible = False
        self.poly_edit.visible = False

        btns = gui.Horiz(0.5 * em)
        focus_btn = gui.Button("Focus")
        focus_btn.set_on_clicked(self._focus_selected)
        btns.add_child(focus_btn)
        kind_btn = gui.Button("Change kind (K)")
        kind_btn.set_on_clicked(self._flip_selected_kind)
        btns.add_child(kind_btn)
        del_btn = gui.Button("Delete")
        del_btn.set_on_clicked(self._delete_selected)
        btns.add_child(del_btn)
        self.rocks_section.add_child(btns)
        self.panel.add_child(self.rocks_section)

        # --- camera section ---
        cam = gui.CollapsableVert("Camera", 0.35 * em, gui.Margins(em, 0, 0, 0))
        cam.set_is_open(False)
        cam.add_child(self.make_nav_combo())
        self.top_down_btn = gui.Button("Top-down view (T)")
        self.top_down_btn.set_on_clicked(self._toggle_top_down)
        cam.add_child(self.top_down_btn)
        hint = gui.Label(CAMERA_HINT + ";\nF flies to selection; R / Shift+R turn 15°")
        hint.text_color = DIM
        cam.add_child(hint)
        self.panel.add_child(cam)

        # --- display section ---
        disp = gui.CollapsableVert("Display", 0.35 * em, gui.Margins(em, 0, 0, 0))
        disp.set_is_open(False)

        row = gui.Horiz(0.5 * em)
        row.add_child(gui.Label("Color by"))
        self.color_combo = gui.Combobox()
        self.color_combo.add_item("Height")
        self.color_combo.add_item("Relief (above / below ground)")
        self.color_combo.add_item("Reflectivity")
        self.color_combo.set_on_selection_changed(self._on_color_combo)
        row.add_child(self.color_combo)
        disp.add_child(row)

        disp.add_child(gui.Label("Relief color ramp top (cm)"))
        self.relief_high_slider = gui.Slider(gui.Slider.DOUBLE)
        self.relief_high_slider.set_limits(5.0, 80.0)
        self.relief_high_slider.double_value = self.relief_high * 100.0
        self.relief_high_slider.set_on_value_changed(self._on_relief_high)
        disp.add_child(self.relief_high_slider)

        disp.add_child(gui.Label("Point size"))
        self.size_slider = gui.Slider(gui.Slider.DOUBLE)
        self.size_slider.set_limits(1.0, 8.0)
        self.size_slider.double_value = self.point_size
        self.size_slider.set_on_value_changed(self._on_point_size)
        disp.add_child(self.size_slider)

        zlo, zhi = self.z_bounds
        pad = max((zhi - zlo) * 0.02, 0.01)
        disp.add_child(gui.Label("Z clip · min / max (m)  —  ALSO THE TRAINING BAND"))
        self.zmin_slider = gui.Slider(gui.Slider.DOUBLE)
        self.zmin_slider.set_limits(zlo - pad, zhi + pad)
        self.zmin_slider.double_value = self.z_min
        self.zmin_slider.set_on_value_changed(self._on_zmin)
        disp.add_child(self.zmin_slider)
        self.zmax_slider = gui.Slider(gui.Slider.DOUBLE)
        self.zmax_slider.set_limits(zlo - pad, zhi + pad)
        self.zmax_slider.double_value = self.z_max
        self.zmax_slider.set_on_value_changed(self._on_zmax)
        disp.add_child(self.zmax_slider)
        # The clip has two jobs: hide points while you work, and record the
        # height slab Generate is allowed to build training data from. Dragging
        # it stays a pure view change - nothing is written until a save - but
        # where it is *left* is what gets saved, so it has to say so on screen.
        self.zband_label = gui.Label("")
        disp.add_child(self.zband_label)
        zband_reset = gui.Button("Reset to full height (no training limit)")
        zband_reset.set_on_clicked(self._reset_z_clip)
        disp.add_child(zband_reset)
        self._refresh_zband_label()

        toggles = gui.Horiz(0.8 * em)
        self.grid_check = gui.Checkbox("Grid")
        self.grid_check.set_on_checked(self._on_grid)
        toggles.add_child(self.grid_check)
        self.axes_check = gui.Checkbox("Axes")
        self.axes_check.set_on_checked(self._on_axes)
        toggles.add_child(self.axes_check)
        disp.add_child(toggles)

        # Reflectivity ramp window, tucked away: brightness was measured to be
        # no help in telling rocks from sand, so it does not get panel space
        # by default. Absolute and hard-clamped, so returns past either end
        # saturate instead of compressing everything else into one color.
        adv = gui.CollapsableVert("Advanced: reflectivity ramp", 0.25 * em,
                                  gui.Margins(em, 0, 0, 0))
        adv.set_is_open(False)
        adv.add_child(gui.Label("Reflectivity ramp · min / max"))
        self.refl_lo_slider = gui.Slider(gui.Slider.DOUBLE)
        self.refl_lo_slider.set_limits(0.0, 1.0)
        self.refl_lo_slider.double_value = self.refl_range[0]
        self.refl_lo_slider.set_on_value_changed(self._on_refl_lo)
        adv.add_child(self.refl_lo_slider)
        self.refl_hi_slider = gui.Slider(gui.Slider.DOUBLE)
        self.refl_hi_slider.set_limits(0.0, 1.0)
        self.refl_hi_slider.double_value = self.refl_range[1]
        self.refl_hi_slider.set_on_value_changed(self._on_refl_hi)
        adv.add_child(self.refl_hi_slider)
        self.refl_label = gui.Label("")
        self.refl_label.text_color = DIM
        adv.add_child(self.refl_label)
        refl_fit = gui.Button("Auto-fit ramp to visible points")
        refl_fit.set_on_clicked(self._autofit_refl)
        adv.add_child(refl_fit)
        self._refresh_refl_label()
        disp.add_child(adv)
        self.panel.add_child(disp)

        # --- shortcuts ---
        help_section = gui.CollapsableVert("Shortcuts", 0.35 * em, gui.Margins(em, 0, 0, 0))
        help_section.set_is_open(False)
        help_section.add_child(_help_block(HELP_TEXT))
        self.panel.add_child(help_section)

        self.panel.add_stretch()
        # Completeness: whether every rock / crater in the recording has been
        # outlined. Training reads these to decide which outputs a recording
        # may supervise, so an unticked box means "unknown", not "none here".
        self.complete_checks: dict[str, gui.Checkbox] = {}
        for kind in KINDS:
            check = gui.Checkbox(f"Every {kind} in this recording is outlined")
            check.checked = self.labelset.is_complete(kind)
            check.set_on_checked(lambda on, k=kind: self._on_complete(k, on))
            self.panel.add_child(check)
            self.complete_checks[kind] = check
        save_btn = gui.Button("Save labels")
        save_btn.set_on_clicked(self._save_clicked)
        self.panel.add_child(save_btn)
        self.status = gui.Label("")
        self.status.text_color = DIM
        self.panel.add_child(self.status)
        self._sync_kind_widgets()
        self._sync_tool_buttons()

    def _on_layout(self, ctx) -> None:
        rect = self.window.content_rect
        panel_w = min(int(20 * ctx.theme.font_size), rect.width // 3)
        self.scene.frame = gui.Rect(rect.x, rect.y, rect.width - panel_w, rect.height)
        self.panel.frame = gui.Rect(rect.get_right() - panel_w, rect.y, panel_w, rect.height)

    # -- rendering ----------------------------------------------------------

    def _visible_mask(self) -> np.ndarray:
        keep = (self.xyz[:, 2] >= self.z_min) & (self.xyz[:, 2] <= self.z_max)
        # The relief clip follows the kind: on Rock it hides what is not
        # standing proud of the ground, on Crater what is not sunk below it.
        if self.kind in SUNKEN_KINDS:
            if self.depth_min > 0.0:
                keep &= self._depth() >= self.depth_min
        elif self.relief_min > 0.0:
            keep &= self.relief >= self.relief_min
        if self.min_hits > 1:
            keep &= self.counts >= self.min_hits
        return keep

    def _rebuild_cloud(self, first: bool = False) -> None:
        mask = self._visible_mask()
        pts = self.xyz[mask]
        if len(pts) == 0:  # never blank the screen entirely
            pts = self.xyz[:1]
            mask = np.zeros(len(self.xyz), bool)
            mask[0] = True
        self._tree = cKDTree(pts)
        self._visible_pts = pts
        self._candidates = None          # what is on screen changed
        self._remove("candidate")
        if self.color_mode == "height":
            colors = height_colors(pts[:, 2])
        elif self.color_mode == "relief":
            colors = relief_colors(self._find_values()[mask], self.relief_high)
        else:
            colors = reflectivity_colors(self.inten[mask], self.refl_range)
        colors = self._gray_outside_arena(pts, colors)
        pcd = _point_cloud(pts, colors)
        if self.scene.scene.has_geometry("cloud"):
            self.scene.scene.remove_geometry("cloud")
        self.cloud_mat.point_size = self.point_size
        self.scene.scene.add_geometry("cloud", pcd, self.cloud_mat)
        self._refresh_highlight()
        self._draw_arena()      # the ring sits on the floor of what is visible
        self._refresh_arena_label()
        if first:
            bbox = pcd.get_axis_aligned_bounding_box()
            self.scene.setup_camera(60.0, bbox, bbox.get_center())

    def _draw_start(self) -> None:
        """A green dot on a short post where the robot began, so a run can be
        oriented at a glance. Not part of the cloud: no filter hides it."""
        if self.start_pose is None:
            return
        base = self.start_pose[:3, 3]
        dot = _sphere_mesh(base + [0.0, 0.0, 0.10], 0.10)
        dot.compute_vertex_normals()
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.base_color = START_COLOR
        self.scene.scene.add_geometry("start", dot, mat)
        post = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector([base, base + [0.0, 0.0, 0.6]]),
            o3d.utility.Vector2iVector([[0, 1]]))
        post.paint_uniform_color(START_COLOR[:3])
        self.scene.scene.add_geometry("start_post", post, _line_material(3.0))

    def _remove(self, name: str) -> None:
        if self.scene.scene.has_geometry(name):
            self.scene.scene.remove_geometry(name)

    def _draw_rock(self, rock) -> None:
        self._candidates = None   # a new or moved label can cover a candidate
        self._erase_rock(rock.id)
        selected = rock.id == self.selected_id
        mat = (self.selected_mat if selected
               else {"crater": self.crater_mat,
                     "trench": self.trench_mat}.get(rock.kind, self.sphere_mat))
        wire_color = (WIRE_SELECTED if selected
                      else {"crater": WIRE_CRATER,
                            "trench": WIRE_TRENCH}.get(rock.kind, WIRE_NORMAL))
        name, wname = f"rock_{rock.id}", f"rockw_{rock.id}"
        if rock.shape == "box":
            size = np.maximum(np.asarray(rock.size, float), 1e-3)
            lo = np.asarray(rock.center, float) - size / 2.0
            mesh = o3d.geometry.TriangleMesh.create_box(*size)
            mesh.compute_vertex_normals()
            mesh.translate(lo)
            self.scene.scene.add_geometry(name, mesh, mat)
            wire = _box_lineset(lo, lo + size)
            wire.paint_uniform_color(wire_color)
            self.scene.scene.add_geometry(wname, wire, _line_material(2.5))
        elif rock.shape == "polygon":
            wire = _prism_lineset(rock.vertices, *rock.z_range)
            wire.paint_uniform_color(wire_color)
            self.scene.scene.add_geometry(wname, wire, _line_material(2.5))
        else:
            self.scene.scene.add_geometry(name, _sphere_mesh(rock.center, rock.radius), mat)

    def _erase_rock(self, rock_id: int) -> None:
        self._remove(f"rock_{rock_id}")
        self._remove(f"rockw_{rock_id}")

    # -- arena boundary -------------------------------------------------------

    def _shading_arena(self) -> np.ndarray | None:
        """The xy polygon the cloud is currently grayed against, or None.

        An arena outline still being clicked wins over the committed one: the
        whole point of shading live is to show what the ring you are drawing
        right now would keep, before you commit to it.
        """
        if self.tool == "arena" and len(self._lasso) >= 3:
            return np.stack(self._lasso)[:, :2]
        return self.labelset.arena

    def _gray_outside_arena(self, pts: np.ndarray, colors: np.ndarray) -> np.ndarray:
        """Desaturate everything outside the arena footprint.

        Outside points keep a luminance ramp rather than going one flat gray:
        flat gray erases the floor/furniture relief you need to see to aim the
        next outline click, and the ramp is unsaturated enough that no gray
        point can be mistaken for a turbo/inferno one.
        """
        arena = self._shading_arena()
        self._shaded_arena = arena
        self._inside_count = None
        if arena is None or len(pts) == 0:
            return colors
        inside = inside_arena(pts, arena)
        self._inside_count = int(inside.sum())
        if inside.all():
            return colors
        colors = np.array(colors, float, copy=True)
        lum = colors[~inside] @ np.array([0.299, 0.587, 0.114])
        floor, span = OUTSIDE_GRAY
        colors[~inside] = (floor + span * lum)[:, None]
        return colors

    def _refresh_arena_shading(self) -> None:
        """Recolor the cloud, but only when the polygon it is shaded against
        actually changed - this runs on every outline click and every tool
        switch, and rebuilding a million-point cloud for nothing is felt."""
        want = self._shading_arena()
        have = self._shaded_arena
        if want is have:
            return
        if (want is not None and have is not None and want.shape == have.shape
                and np.array_equal(want, have)):
            return
        self._rebuild_cloud()

    def _draw_arena(self) -> None:
        """(Re)draw the arena boundary as a short fence standing on the floor.

        A ring lying flat at floor level is what the boundary used to be, and
        it was invisible: seen from above it is buried in the very floor points
        it sits among. Extruding it upward gives it something to occlude.
        """
        self._remove("_arena")
        arena = self.labelset.arena
        if arena is None:
            self.window.post_redraw()
            return
        z = (float(np.percentile(self._visible_pts[:, 2], 1.0))
             if len(self._visible_pts) else 0.0)
        top = z + max(ARENA_FENCE_M, 0.05 * (self.z_bounds[1] - self.z_bounds[0]))
        fence = _prism_lineset(np.asarray(arena, float), z, top)
        fence.paint_uniform_color(ARENA_COLOR)
        self.scene.scene.add_geometry("_arena", fence, _line_material(3.0))
        self.window.post_redraw()

    def _refresh_arena_label(self) -> None:
        """Panel readout: the arena has no entry in the rock list, so without
        this there is nothing on screen that says whether one is set."""
        label = getattr(self, "arena_label", None)
        if label is None:
            return
        # Report the polygon the colors actually came from, which during an
        # outline is the unsaved draft, not the committed arena underneath it.
        shading = self._shaded_arena
        drafting = shading is not None and shading is not self.labelset.arena
        if shading is None:
            label.text = "Arena: none - every point is eligible"
            label.text_color = WARN
        else:
            label.text = (f"Arena{' (drafting)' if drafting else ''}: "
                          f"{len(shading)} vertices")
            if self._inside_count is not None:
                label.text += (f"\n{self._inside_count:,} of "
                               f"{len(self._visible_pts):,} visible pts inside")
            label.text_color = ACCENT if drafting else OK_GREEN
        self.window.set_needs_layout()

    def _clear_arena(self) -> None:
        if self.labelset.arena is None:
            self._update_status("no arena to clear")
            return
        self.labelset.clear_arena()
        self._save()
        self._rebuild_cloud()   # redraws the (now absent) fence and un-grays
        self._update_status("arena cleared - every candidate center is eligible again")

    def _refresh_rock_list(self) -> None:
        """Fill the Labels list: every label of both kinds, in the order made."""
        self.rock_list.set_items([_label_row(r) for r in self.labelset.all_labels()])
        ids = [r.id for r in self.labelset.all_labels()]
        if self.selected_id in ids:
            self.rock_list.selected_index = ids.index(self.selected_id)

    def _update_status(self, flash: str = "") -> None:
        parts = [_count_text(self.labelset),
                 f"next: {self.kind.upper()}", f"color: {self.color_mode}"]
        band = self._z_band()
        parts.append("band: full height" if band is None
                     else f"band: z {band[0]:.2f}..{band[1]:.2f} m")
        if flash:
            parts.append(flash)
        self.status.text = "  ·  ".join(parts) + f"\n{self.save_path}"
        self.window.set_needs_layout()
        self.window.post_redraw()

    # -- widget callbacks ---------------------------------------------------

    _COLOR_MODES = ("height", "relief", "reflectivity")

    def _on_color_combo(self, _text, index) -> None:
        self.color_mode = self._COLOR_MODES[index]
        self._rebuild_cloud()
        self._update_status()

    def _on_refl_lo(self, value) -> None:
        self._set_refl_range(*move_range_end(self.refl_range, "lo", value))

    def _on_refl_hi(self, value) -> None:
        self._set_refl_range(*move_range_end(self.refl_range, "hi", value))

    def _set_refl_range(self, lo, hi) -> None:
        """Move the reflectivity window and redraw (no-op if unchanged)."""
        window = clamp_range(lo, hi)
        if window == self.refl_range:
            return
        self.refl_range = window
        self._sync_refl_sliders()
        if self.color_mode != "height":
            self._rebuild_cloud()
        self.window.post_redraw()

    def _autofit_refl(self) -> None:
        """Fit the window to the currently visible points' 5-95 percentile.

        Visible, not the whole cloud: once the z clip is down to the floor
        band, the ceiling's returns are no longer competing for the ramp.
        """
        mask = self._visible_mask()
        window = percentile_range(self.inten[mask], (5.0, 95.0), full_scale=1.0)
        if window is None:
            self._update_status("no reflectivity data to fit a ramp to")
            return
        self._set_refl_range(*window)
        if self.color_mode == "height":
            self._update_status("ramp fitted - press C to color by reflectivity")

    def _sync_refl_sliders(self) -> None:
        self.refl_lo_slider.double_value = self.refl_range[0]
        self.refl_hi_slider.double_value = self.refl_range[1]
        self._refresh_refl_label()

    def _refresh_refl_label(self) -> None:
        lo, hi = self.refl_range
        self.refl_label.text = (f"{lo:.3f} – {hi:.3f} of full scale · "
                                "outside saturates")

    def _on_point_size(self, value) -> None:
        self.point_size = float(value)
        self.cloud_mat.point_size = self.point_size
        self.scene.scene.modify_geometry_material("cloud", self.cloud_mat)
        if self.scene.scene.has_geometry("highlight"):
            self.scene.scene.modify_geometry_material(
                "highlight", _unlit_material(self.point_size + 2.5))
        self.window.post_redraw()

    def _on_relief_min(self, value) -> None:
        # One slider, two settings: it edits whichever the active kind uses.
        if self.kind in SUNKEN_KINDS:
            self.depth_min = max(0.0, float(value)) / 100.0
        else:
            self.relief_min = max(0.0, float(value)) / 100.0
        self._refresh_relief_label()
        self._rebuild_cloud()

    def _on_relief_high(self, value) -> None:
        self.relief_high = max(0.05, float(value)) / 100.0
        self._refresh_relief_label()
        if self.color_mode == "relief":
            self._rebuild_cloud()
        self.window.post_redraw()

    def _refresh_relief_label(self) -> None:
        crater = self.kind in SUNKEN_KINDS
        values = self._find_values()
        cut = self.depth_min if crater else self.relief_min
        self.relief_min_caption.text = (
            "Hide points less than N cm below the ground around them" if crater
            else "Hide points less than N cm above the ground beneath them")
        if cut > 0.0:
            share = 100.0 * int(np.count_nonzero(values >= cut)) / max(len(values), 1)
            where = "below the ground around them" if crater else "above the ground"
            shown = f"showing the {share:.0f}% of points {cut * 100:.0f} cm+ {where}"
        else:
            shown = "showing every point"
        self.relief_label.text = f"{shown}\nrelief colors top out at {self.relief_high * 100:.0f} cm"

    def _on_min_hits(self, value) -> None:
        self.min_hits = max(1, int(value))
        self._refresh_min_hits_label()
        self._rebuild_cloud()
        self.window.post_redraw()

    def _refresh_min_hits_label(self) -> None:
        if self.min_hits <= 1:
            self.min_hits_label.text = "showing every spot, however rarely seen"
            return
        hidden = int(np.count_nonzero(self.counts < self.min_hits))
        share = 100.0 * hidden / max(len(self.counts), 1)
        self.min_hits_label.text = (f"hiding the {share:.0f}% of spots seen by fewer "
                                    f"than {self.min_hits} scans")

    def _current_candidates(self) -> list:
        """Blobs of what is on screen now, inside the arena if there is one,
        minus the ones a label already covers."""
        if self._candidates is None:
            mask = self._visible_mask()
            arena = self.labelset.arena
            if arena is not None:
                mask &= inside_arena(self.xyz, arena)
            # On Crater the blobs are hollows, sized by how deep they go;
            # skip ones a label of the active kind already covers.
            found = find_candidates(self.xyz[mask], self._find_values()[mask])
            self._candidates = [
                c for c in found
                if not any(points_in_rock(c.center[None], r, grow_m=0.05)[0]
                           for r in self.labelset.labels_of(self.kind))]
            self._cand_i = -1
        return self._candidates

    def _next_candidate(self, step: int) -> None:
        cands = self._current_candidates()
        if not cands:
            self.cand_label.text = ("nothing left to visit - lower the hide "
                                    "slider or the scan count")
            self._update_status(f"no {self.kind} candidates")
            return
        self._cand_i = (self._cand_i + step) % len(cands)
        c = cands[self._cand_i]
        self._remove("candidate")
        box = _box_lineset(c.lo - 0.05, c.hi + 0.05)
        box.paint_uniform_color(CANDIDATE_COLOR)
        self.scene.scene.add_geometry("candidate", box, _line_material(3.0))
        size = float(np.max(c.hi - c.lo))
        self._fly_to(c.center, max(size / 2.0, 0.15))
        text = (f"{self.kind} candidate {self._cand_i + 1} of {len(cands)} · "
                f"{size * 100:.0f} cm across · {c.peak_relief_m * 100:.0f} cm "
                f"{'deep' if self.kind in SUNKEN_KINDS else 'tall'}")
        how = ("lasso (L) round its rim to label it" if self.kind in SUNKEN_KINDS
               else "Shift+click it to label it")
        self.cand_label.text = text + "\n" + how
        self._update_status(text)

    def _on_zmin(self, value) -> None:
        self.z_min = min(float(value), self.z_max)
        self._rebuild_cloud()
        self._refresh_zband_label()

    def _on_zmax(self, value) -> None:
        self.z_max = max(float(value), self.z_min)
        self._rebuild_cloud()
        self._refresh_zband_label()

    def _reset_z_clip(self) -> None:
        """Put the clip back to the full cloud, which is also how you say
        "no height limit" to the generator."""
        self.z_min, self.z_max = self.z_bounds
        self.zmin_slider.double_value = self.z_min
        self.zmax_slider.double_value = self.z_max
        self._rebuild_cloud()
        self._refresh_zband_label()
        self._save()
        self._update_status("height limit cleared")

    def _z_band(self) -> tuple[float, float] | None:
        """The clip as a training height band, or None when it is not cutting
        anything. A clip left at the cloud's own extent is not a decision, so
        it saves as "no limit" and the run behaves exactly as it did before
        bands existed."""
        zlo, zhi = self.z_bounds
        eps = 1e-6
        if self.z_min <= zlo + eps and self.z_max >= zhi - eps:
            return None
        return (self.z_min, self.z_max)

    def _refresh_zband_label(self) -> None:
        label = getattr(self, "zband_label", None)
        if label is None:
            return
        band = self._z_band()
        if band is None:
            label.text = ("Saved band: none — every height trains.\n"
                          "Drag either slider to limit it.")
            label.text_color = WARN
        else:
            lo, hi = band
            label.text = (f"Saved band: z {lo:.2f} to {hi:.2f} m ({hi - lo:.2f} m tall).\n"
                          f"Generate will train on this slab only.")
            label.text_color = OK_GREEN
        # No relayout: both branches are two lines, and this runs during panel
        # construction before the window has ever laid out.

    def _on_grid(self, checked) -> None:
        # The GroundPlane enum moved between Open3D versions; find it wherever
        # this build put it.
        ground = (getattr(rendering.Scene, "GroundPlane", None)
                  or getattr(rendering.Open3DScene, "GroundPlane", None))
        if ground is None:
            self._update_status("grid not supported by this Open3D build")
            return
        self.scene.scene.show_ground_plane(checked, ground.XY)
        self.window.post_redraw()

    def _set_tool(self, tool: str) -> None:
        # "arena" borrows the lasso's whole click-to-outline flow and only
        # differs in what the closed polygon becomes, so its in-progress
        # outline survives switching between the two.
        if tool not in ("lasso", "arena"):
            self._cancel_lasso(quiet=True)
        self._box_active = False
        self._clear_preview()
        self.tool = tool
        self._sync_tool_buttons()
        hints = {
            "navigate": "Shift+click places a sphere rock",
            "box": "drag the footprint on the ground,\nrelease, then set the sliders",
            "lasso": "click outline points; Enter or\ndouble-click closes, Esc cancels",
            "arena": "click outline points; Enter or\ndouble-click closes, Esc cancels.\n"
                     "points outside go gray from the\n3rd point on. Shift+A clears it",
        }
        self.tool_hint.text = hints[tool]
        # Switching between the two outline tools keeps the in-progress ring
        # (see above) but changes what it means, so the shading follows.
        self._update_lasso_preview()
        self._refresh_arena_shading()
        self._update_status(f"tool: {tool}")

    def _sync_tool_buttons(self) -> None:
        # A toggleable button flips itself when clicked, including the one
        # already on; set all four from the state so exactly one is pressed.
        for tool, btn in self.tool_btns.items():
            btn.is_on = tool == self.tool

    # -- label kind -----------------------------------------------------------

    def _depth(self) -> np.ndarray:
        """Depth below the surrounding ground, computed on first use."""
        if self.depth is None:
            self.depth = depth_below_ground(self.xyz)
        return self.depth

    def _find_values(self) -> np.ndarray:
        """What the Find slider and relief colours measure for this kind:
        height above the ground for rocks, depth below it for craters."""
        return self._depth() if self.kind in SUNKEN_KINDS else self.relief

    def _set_kind(self, kind: str) -> None:
        """Make ``kind`` what the next label becomes, and point Find at it."""
        if kind not in KINDS:
            return
        changed = kind != self.kind
        self.kind = kind
        self._sync_kind_widgets()
        if changed:
            # Rebuild only when the picture depends on the kind; otherwise
            # just forget the candidate blobs, which were the other kind's.
            if (self.relief_min > 0.0 or self.depth_min > 0.0
                    or self.color_mode == "relief"):
                self._rebuild_cloud()
            else:
                self._candidates = None
                self._remove("candidate")
        tip = (" - lasso (L) round the rim; G finds hollows" if kind in SUNKEN_KINDS
               else "")
        self._update_status(f"labelling {LIST_OF[kind]}{tip}")

    def _sync_kind_widgets(self) -> None:
        """Bring every kind-dependent widget in line with ``self.kind``."""
        for kind, btn in self.kind_btns.items():
            btn.is_on = kind == self.kind
            # Only the active kind is tinted, so it reads from across the room.
            btn.background_color = (KIND_TINT[kind] if kind == self.kind
                                    else gui.Color(0.22, 0.23, 0.26))
        self.kind_label.text = (f"Next label: {self.kind.upper()} "
                                f"({KIND_COLOR_NAME[self.kind]})")
        self.kind_label.text_color = KIND_TEXT[self.kind]
        cut = self.depth_min if self.kind in SUNKEN_KINDS else self.relief_min
        self.relief_min_slider.double_value = cut * 100.0
        self.next_cand_btn.text = f"Next {self.kind} candidate (G) >"
        self._refresh_relief_label()

    def _flip_selected_kind(self) -> None:
        """Turn the selected rock into a crater or back, keeping its shape."""
        rock = self._selected_rock()
        if rock is None:
            self._update_status("select a label first (Ctrl+click or the list)")
            return
        new = KINDS[(KINDS.index(rock.kind) + 1) % len(KINDS)]
        self.labelset.set_kind(rock.id, new)
        self._after_edit(rock)
        self._update_status(f"#{rock.id} is now a {new}")

    def _on_complete(self, kind: str, checked: bool) -> None:
        self.labelset.set_complete(kind, checked)
        self._save()
        self._update_status(f"every {kind} outlined: {'yes' if checked else 'no'}")

    def _camera_status(self, text: str) -> None:
        self._update_status(text)

    # -- top-down view --------------------------------------------------------

    def _toggle_top_down(self) -> None:
        if self._top_down is not None:
            self._leave_top_down()
            return
        frame = self.scene.frame
        self._pick_depth(frame.width // 2, frame.height // 2, self._enter_top_down)

    def _camera_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(eye, forward, up)`` of the current camera, in world coordinates."""
        view = np.asarray(self.scene.scene.camera.get_view_matrix(), float)
        rot = view[:3, :3]
        return -rot.T @ view[:3, 3], -rot[2], rot[1]

    def _set_fov(self, fov_deg: float, distance: float) -> None:
        cam = self.scene.scene.camera
        frame = self.scene.frame
        far = max(float(cam.get_far()), 4.0 * distance)
        cam.set_projection(fov_deg, frame.width / max(frame.height, 1),
                           float(cam.get_near()), far,
                           rendering.Camera.FovType.Vertical)

    def _enter_top_down(self, pos) -> None:
        """Look straight down at ``pos`` (what is in the middle of the screen).

        The far side of the current view ends up at the top of the screen, so
        the map does not jump round, and the camera backs off to keep the
        same patch of ground in view through the narrower lens."""
        eye, forward, up = self._camera_pose()
        fov = float(self.scene.scene.camera.get_field_of_view())
        if pos is None:   # nothing drawn mid-screen: aim at the ground plane
            frame = self.scene.frame
            pos = self._ray_hit_z(frame.width // 2, frame.height // 2, self._ground_z())
            if pos is None or np.dot(pos - eye, forward) <= 0:
                pos = eye + 5.0 * forward
        target = np.asarray(pos, float)
        heading = forward[:2] if np.hypot(*forward[:2]) > 1e-3 else up[:2]
        n = np.hypot(*heading)
        heading = heading / n if n > 1e-9 else np.array([0.0, 1.0])
        distance = (max(np.linalg.norm(eye - target), 0.5)
                    * np.tan(np.radians(fov / 2.0)) / np.tan(np.radians(TOP_DOWN_FOV_DEG / 2.0)))
        self._top_down = (eye, target, up, fov)
        self.scene.look_at(target, target + [0.0, 0.0, distance],
                           [heading[0], heading[1], 0.0])
        self._set_fov(TOP_DOWN_FOV_DEG, distance)
        self._set_pivot(target, quiet=True)
        self.top_down_btn.text = "Back to 3D view (T)"
        self._update_status("top-down view: drag pans, wheel zooms, T goes back")
        self.window.post_redraw()

    def _leave_top_down(self) -> None:
        """Back to the 3D view T left, moved over wherever the panning ended."""
        eye, target, up, fov = self._top_down
        self._top_down = None
        self._pan_grab = None
        now, _forward, _up = self._camera_pose()
        shift = np.array([now[0] - target[0], now[1] - target[1], 0.0])
        self.scene.look_at(target + shift, eye + shift, up)
        self._set_fov(fov, float(np.linalg.norm(eye - target)))
        self._set_pivot(target + shift, quiet=True)
        self.top_down_btn.text = "Top-down view (T)"
        self._update_status("3D view")
        self.window.post_redraw()

    def _pan_to(self, x: int, y: int) -> None:
        """Slide the top-down camera so the grabbed ground point is under (x, y)."""
        p = self._ray_hit_z(x, y, float(self._pan_grab[2]))
        if p is None:
            return
        eye, _forward, up = self._camera_pose()
        shift = np.array([self._pan_grab[0] - p[0], self._pan_grab[1] - p[1], 0.0])
        eye = eye + shift
        centre = np.array([eye[0], eye[1], self._pan_grab[2]])
        self.scene.look_at(centre, eye, up)
        self._set_pivot(centre, quiet=True)

    def _on_axes(self, checked) -> None:
        self.scene.scene.show_axes(checked)
        self.window.post_redraw()

    def _on_list_select(self, *_args) -> None:
        i = self.rock_list.selected_index
        labels = self.labelset.all_labels()
        if 0 <= i < len(labels):
            self._set_selected(labels[i].id)
            self._update_status()

    def _selected_rock(self):
        return self.labelset.get(self.selected_id) if self.selected_id else None

    def _after_edit(self, rock) -> None:
        self._draw_rock(rock)
        self._save()
        self._refresh_rock_list()
        self._set_highlight(rock)

    def _on_radius(self, value) -> None:
        rock = self._selected_rock()
        if rock is None or rock.shape != "sphere":
            return
        rock.radius = float(value)
        self._after_edit(rock)

    def _on_box_size(self, axis: int, value) -> None:
        rock = self._selected_rock()
        if rock is None or rock.shape != "box":
            return
        size = np.asarray(rock.size, float).copy()
        if axis == 2:  # height grows upward from the base, not from the center
            base = rock.center[2] - size[2] / 2.0
            size[2] = float(value)
            rock.center = np.array([rock.center[0], rock.center[1], base + size[2] / 2.0])
        else:
            size[axis] = float(value)
        rock.size = size
        sync_bounds(rock)
        self._after_edit(rock)

    def _on_poly_z(self, which: int, value) -> None:
        rock = self._selected_rock()
        if rock is None or rock.shape != "polygon":
            return
        z0, z1 = rock.z_range
        if which == 0:
            z0 = min(float(value), z1 - 0.01)
        else:
            z1 = max(float(value), z0 + 0.01)
        rock.z_range = (z0, z1)
        sync_bounds(rock)
        self._after_edit(rock)

    def _sync_edit_widgets(self) -> None:
        rock = self._selected_rock()
        shape = rock.shape if rock is not None else None
        self.sphere_edit.visible = shape in (None, "sphere")
        self.box_edit.visible = shape == "box"
        self.poly_edit.visible = shape == "polygon"
        if shape == "sphere":
            self.radius_slider.double_value = rock.radius
        elif shape == "box":
            for s, v in zip(self.box_sliders, np.asarray(rock.size, float)):
                s.double_value = float(v)
        elif shape == "polygon":
            self.poly_z0_slider.double_value = rock.z_range[0]
            self.poly_z1_slider.double_value = rock.z_range[1]
        self.window.set_needs_layout()

    def _focus_selected(self) -> None:
        rock = self._selected_rock()
        if rock is None:
            return
        self._fly_to(np.asarray(rock.center, float), rock.radius)

    def _fly_to(self, c: np.ndarray, radius: float) -> None:
        # Keep the current viewing direction; just move closer and re-aim so
        # the jump doesn't disorient. The target becomes the orbit pivot.
        view = np.asarray(self.scene.scene.camera.get_view_matrix(), float)
        rot = view[:3, :3]
        eye_now = -rot.T @ view[:3, 3]
        direction = c - eye_now
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            direction, norm = np.array([1.0, 1.0, -0.75]), np.linalg.norm([1.0, 1.0, -0.75])
        distance = max(6.0 * radius, 1.5)
        if self._top_down is not None:
            # Stay straight down, backed off so the rock fills the same share
            # of the narrower view; world z as "up" is undefined looking down.
            distance *= _fov_ratio(TOP_DOWN_FOV_DEG)
            self.scene.look_at(c, c + [0.0, 0.0, distance], rot[1])
            self._set_pivot(c, quiet=True)
            self.window.post_redraw()
            return
        eye = c - direction / norm * distance
        self.scene.look_at(c, eye, [0.0, 0.0, 1.0])
        self._set_pivot(c, quiet=True)
        self.window.post_redraw()

    def _delete_selected(self) -> None:
        if self.selected_id is None:
            return
        self._erase_rock(self.selected_id)
        self.labelset.remove(self.selected_id)
        self.selected_id = None
        self._set_highlight(None)
        self._sync_edit_widgets()
        self._save()
        self._refresh_rock_list()
        self._update_status("deleted")

    def _save_clicked(self) -> None:
        self._save()
        self._update_status("saved")

    # -- interaction --------------------------------------------------------

    def _save(self) -> None:
        # Stamp the clip on the way out rather than on every drag: moving the
        # sliders stays a free, reversible view change, and what lands in the
        # file is wherever they were left when the save fired (every edit, S,
        # and the auto-save on quit).
        band = self._z_band()
        if band is None:
            self.labelset.clear_z_band()
        else:
            self.labelset.set_z_band(*band)
        self.labelset.save(self.save_path)

    # -- picking helpers ----------------------------------------------------
    # (_pick_depth / _set_pivot live in PivotCamera, shared with the browsers)

    def _ray_hit_z(self, x: int, y: int, z0: float) -> np.ndarray | None:
        """Where the ray through pixel (x, y) crosses the horizontal plane z=z0."""
        cam = self.scene.scene.camera
        w, h = self.scene.frame.width, self.scene.frame.height
        a = np.asarray(cam.unproject(x, y, 0.1, w, h), float)
        b = np.asarray(cam.unproject(x, y, 0.9, w, h), float)
        d = b - a
        if abs(d[2]) < 1e-9:
            return None
        return a + (z0 - a[2]) / d[2] * d

    def _ground_z(self) -> float:
        return float(np.median(self._visible_pts[:, 2]))

    # -- live highlight -------------------------------------------------------

    def _set_highlight(self, rock_like) -> None:
        """Paint the visible points inside ``rock_like`` cyan (None clears)."""
        self._highlight_rock = rock_like
        self._refresh_highlight()
        self.window.post_redraw()

    def _refresh_highlight(self) -> None:
        self._remove("highlight")
        if self._highlight_rock is None:
            return
        mask = points_in_rock(self._visible_pts, self._highlight_rock)
        if mask.any():
            pcd = _point_cloud(self._visible_pts[mask], HIGHLIGHT_COLOR)
            self.scene.scene.add_geometry("highlight", pcd,
                                          _unlit_material(self.point_size + 2.5))

    def _clear_preview(self) -> None:
        self._remove("_preview")
        self.window.post_redraw()

    # -- box tool -------------------------------------------------------------

    def _box_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        a, c = self._box_anchor, self._box_corner
        if self.kind in SUNKEN_KINDS:
            # A crater hangs down from where the drag started (its rim).
            top = a[2] + CRATER_MARGIN_M
            lo = np.array([min(a[0], c[0]), min(a[1], c[1]), top - self._box_height])
            hi = np.array([max(a[0], c[0]), max(a[1], c[1]), top])
            return lo, hi
        lo = np.array([min(a[0], c[0]), min(a[1], c[1]), a[2] - 0.02])
        hi = np.array([max(a[0], c[0]), max(a[1], c[1]), a[2] - 0.02 + self._box_height])
        return lo, hi

    def _update_box_preview(self) -> None:
        lo, hi = self._box_bounds()
        wire = _box_lineset(lo, hi)
        wire.paint_uniform_color(PREVIEW_COLOR)
        self._remove("_preview")
        self.scene.scene.add_geometry("_preview", wire, _line_material(3.0))
        center, size = (lo + hi) / 2.0, hi - lo
        self._set_highlight(SimpleNamespace(shape="box", center=center, size=size,
                                            radius=float(np.linalg.norm(size)) / 2.0))
        self._update_status(f"box {size[0]:.2f} × {size[1]:.2f} m")

    def _finish_box(self) -> None:
        self._box_active = False
        self._clear_preview()
        if self._box_anchor is None or self._box_corner is None:
            return
        lo, hi = self._box_bounds()
        self._box_anchor = self._box_corner = None
        if (hi[0] - lo[0]) < 0.03 or (hi[1] - lo[1]) < 0.03:
            self._set_highlight(None)
            self._update_status("box too small - drag the footprint out first")
            return
        if self.kind in SUNKEN_KINDS:
            # Same floor fit as the crater lasso, over the box's footprint.
            footprint = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
            lo[2], hi[2] = self._crater_heights(footprint, np.array([hi[2] - CRATER_MARGIN_M]))
        rock = self.labelset.add_box((lo + hi) / 2.0, hi - lo, kind=self.kind)
        self._save()
        self._set_selected(rock.id)
        self._refresh_rock_list()
        self._update_status(f"placed {self.kind} box #{rock.id} - set height with the slider")

    # -- lasso tool -----------------------------------------------------------

    def _update_lasso_preview(self) -> None:
        self._remove("_preview")
        arena = self.tool == "arena"
        if len(self._lasso) >= 2:
            line = _polyline_lineset(np.stack(self._lasso), close=len(self._lasso) >= 3)
            line.paint_uniform_color(ARENA_PREVIEW_COLOR if arena else PREVIEW_COLOR)
            self.scene.scene.add_geometry("_preview", line, _line_material(3.0))
        if arena:
            # From the third vertex on the ring encloses something, so shade
            # the cloud by it: what stays colored is what this arena keeps.
            self._refresh_arena_shading()
        self.window.post_redraw()

    def _finish_lasso(self) -> None:
        noun = "arena" if self.tool == "arena" else "lasso"
        if len(self._lasso) < 3:
            self._update_status(f"{noun} needs at least 3 points")
            return
        pts = np.stack(self._lasso)
        self._lasso = []
        self._lasso_gen += 1
        self._clear_preview()
        if self.tool == "arena":
            self.labelset.set_arena(pts[:, :2])
            self._save()
            # The in-progress ring was already shading the cloud and the
            # committed one is the same polygon, so this only ever redraws the
            # fence and the panel readout - the gray does not flicker.
            self._rebuild_cloud()
            self._update_status(f"arena set ({len(pts)} vertices) - grayed points "
                                "outside it will not become training samples")
            return
        if self.kind in SUNKEN_KINDS:
            base, top = self._crater_heights(pts[:, :2], pts[:, 2])
            rock = self.labelset.add_polygon(pts[:, :2], base, top, kind=self.kind)
            self._save()
            self._set_selected(rock.id)
            self._refresh_rock_list()
            self._update_status(f"placed {self.kind} #{rock.id} ({(top - base) * 100:.0f} cm "
                                "rim to floor) - adjust base/top z sliders")
            return
        base = float(pts[:, 2].min()) - 0.03
        # Default the top to hug whatever points the outline actually contains.
        probe = SimpleNamespace(shape="polygon", vertices=pts[:, :2],
                                z_range=(base, base + 2.5))
        inside = points_in_rock(self._visible_pts, probe)
        if inside.any():
            top = float(np.percentile(self._visible_pts[inside, 2], 98.0)) + 0.03
            top = max(top, base + 0.05)
        else:
            top = base + self._box_height
        rock = self.labelset.add_polygon(pts[:, :2], base, top)
        self._save()
        self._set_selected(rock.id)
        self._refresh_rock_list()
        self._update_status(f"placed rock lasso #{rock.id} - adjust base/top z sliders")

    def _crater_heights(self, verts_xy: np.ndarray, clicked_z: np.ndarray) -> tuple[float, float]:
        """Default ``(base, top)`` for a crater outline: the mirror of a rock's.

        A rock stands on its lowest outline point and reaches up to the top
        of what is inside. A crater is the other way up: its top is the rim
        and its base is the floor. The rim is the higher of the clicked points
        and the ground around the crater (each point's height plus its depth
        below that ground) - the second matters when the depth slider has
        hidden the rim and the clicks landed partway down the slope. The floor
        is a low percentile of the points inside, not the minimum, so one
        stray return under the ground does not stretch the label down.

        Uses every point inside the z clip, not just what is on screen, so
        the hide sliders cannot cut the floor or the rim off the label.
        """
        verts_xy = np.asarray(verts_xy, float)
        rim = float(np.percentile(np.asarray(clicked_z, float), 90.0))
        clip = (self.xyz[:, 2] >= self.z_min) & (self.xyz[:, 2] <= self.z_max)
        idx = np.flatnonzero(clip)
        idx = idx[points_in_polygon_xy(self.xyz[idx, :2], verts_xy)]
        if len(idx):
            z = self.xyz[idx, 2].astype(float)
            ground = z + self._depth()[idx]
            rim = max(rim, float(np.median(ground)))
            below = z[z <= rim + CRATER_MARGIN_M]
            floor = float(np.percentile(below if len(below) else z, 2.0))
            base = floor - CRATER_MARGIN_M
        else:
            base = rim - self._box_height
        top = rim + CRATER_MARGIN_M
        return min(base, top - 0.05), top

    def _cancel_lasso(self, quiet: bool = False) -> None:
        had = bool(self._lasso)
        self._lasso = []
        self._lasso_gen += 1
        self._clear_preview()
        self._refresh_arena_shading()   # back to whatever arena is committed
        if had and not quiet:
            self._update_status(
                f"{'arena' if self.tool == 'arena' else 'lasso'} cancelled")

    # -- mouse dispatch -------------------------------------------------------

    def _on_mouse(self, event):
        Type = gui.MouseEvent.Type
        Result = gui.Widget.EventCallbackResult
        x, y = self._scene_xy(event)

        if event.type == Type.BUTTON_DOWN:
            place = event.is_modifier_down(gui.KeyModifier.SHIFT)
            select = event.is_modifier_down(gui.KeyModifier.CTRL)
            if place or select:
                self._pick_depth(x, y, lambda p: self._handle_pick(p, place))
                return Result.CONSUMED
            if not event.is_button_down(gui.MouseButton.LEFT):
                return Result.IGNORED  # right/middle drags always navigate

            if self._double_click(x, y):
                # The first click of the pair already dropped a vertex, so a
                # lone vertex is not an outline being closed - it is a pivot
                # double-click made with the lasso tool armed.
                if self.tool in ("lasso", "arena") and len(self._lasso) > 1:
                    self._finish_lasso()
                else:
                    self._cancel_lasso(quiet=True)
                    self._recenter_pivot(x, y)
                return Result.CONSUMED

            if self.tool == "box":
                self._box_anchor = self._box_corner = None
                self._box_active = True

                def got_anchor(p, x=x, y=y):
                    if not self._box_active:
                        return
                    if p is None:
                        p = self._ray_hit_z(x, y, self._ground_z())
                    if p is None:
                        self._box_active = False
                        return
                    self._box_anchor = np.asarray(p, float)
                    self._box_corner = self._box_anchor.copy()
                    self._update_box_preview()

                self._pick_depth(x, y, got_anchor)
                return Result.CONSUMED

            if self.tool in ("lasso", "arena"):
                def got_vertex(p, x=x, y=y, gen=self._lasso_gen, noun=self.tool):
                    if gen != self._lasso_gen:
                        return  # the lasso was closed/cancelled while this pick ran
                    if p is None:
                        z = float(self._lasso[-1][2]) if self._lasso else self._ground_z()
                        p = self._ray_hit_z(x, y, z)
                    if p is None:
                        return
                    self._lasso.append(np.asarray(p, float))
                    self._update_lasso_preview()
                    self._update_status(
                        f"{noun}: {len(self._lasso)} points - Enter or double-click closes")

                self._pick_depth(x, y, got_vertex)
                return Result.CONSUMED

            if self._top_down is not None and self.tool == "navigate":
                # Looking straight down, a plain drag pans: orbiting would
                # tip the view off vertical, which is what T is there to stop.
                self._pan_grab = self._ray_hit_z(x, y, float(self._top_down[1][2]))
                return Result.CONSUMED if self._pan_grab is not None else Result.IGNORED
            return Result.IGNORED

        if event.type == Type.DRAG and self._pan_grab is not None:
            self._pan_to(x, y)
            return Result.CONSUMED

        if event.type == Type.BUTTON_UP and self._pan_grab is not None:
            self._pan_grab = None
            return Result.CONSUMED

        if event.type == Type.DRAG and self._box_active:
            if self._box_anchor is not None:
                p = self._ray_hit_z(x, y, float(self._box_anchor[2]))
                if p is not None:
                    self._box_corner = p
                    self._update_box_preview()
            return Result.CONSUMED

        if event.type == Type.BUTTON_UP and self._box_active:
            self._finish_box()
            return Result.CONSUMED

        return Result.IGNORED

    def _snap(self, pos: np.ndarray) -> np.ndarray:
        """Snap a picked position to the nearest visible cloud point."""
        _d, i = self._tree.query(np.asarray(pos, float))
        return self._visible_pts[i].astype(float)

    #: The labeler keeps a KD-tree of the visible cloud anyway, so its orbit
    #: pivot lands exactly on a point rather than on the depth buffer's guess.
    _snap_pivot = _snap

    #: How far from the click (in screen pixels) the fallback pivot search
    #: will reach for a point when the depth pick found nothing.
    NEAREST_PIVOT_PX = 60

    def _nearest_on_screen(self, x: int, y: int) -> np.ndarray | None:
        """The visible point drawn closest to pixel (x, y), front-most on a tie."""
        pts = self._visible_pts
        if len(pts) == 0:
            return None
        cam = self.scene.scene.camera
        w, h = self.scene.frame.width, self.scene.frame.height
        mvp = (np.asarray(cam.get_projection_matrix(), float)
               @ np.asarray(cam.get_view_matrix(), float))
        clip = pts @ mvp[:3, :3].T + mvp[:3, 3]
        cw = pts @ mvp[3, :3] + mvp[3, 3]
        front = cw > 1e-6                     # behind the camera projects mirrored
        if not front.any():
            return None
        idx = np.flatnonzero(front)
        ndc = clip[idx] / cw[idx, None]
        px = (ndc[:, 0] + 1.0) * 0.5 * w
        py = (1.0 - ndc[:, 1]) * 0.5 * h
        dist = np.hypot(px - x, py - y)
        best = float(dist.min())
        if best > self.NEAREST_PIVOT_PX:
            return None
        # Points a couple of pixels apart on screen can be metres apart in
        # depth; of the ones right under the cursor, take the one in front.
        near = np.flatnonzero(dist <= best + 2.0)
        return pts[idx[near[np.argmin(ndc[near, 2])]]].astype(float)

    def _handle_pick(self, pos: np.ndarray | None, place: bool) -> None:
        if pos is None:
            self._update_status("nothing under the cursor")
            return
        snapped = self._snap(pos)
        if place:
            # A sphere is a poor crater shape (it bulges above the rim and
            # misses the floor's footprint), so Shift+click stays rock-only.
            if self.kind in SUNKEN_KINDS:
                self._update_status(f"spheres are rocks only - outline a {self.kind} "
                                    "with the lasso (L)")
                return
            rock = self.labelset.add(snapped, self.default_radius)
            self._save()
            self._set_selected(rock.id)
            self._refresh_rock_list()
            self._update_status(f"placed rock #{rock.id}")
        else:
            labels = self.labelset.all_labels()
            if not labels:
                return
            centers = np.stack([np.asarray(r.center, float) for r in labels])
            j = int(np.argmin(np.linalg.norm(centers - snapped, axis=1)))
            self._set_selected(labels[j].id)
            self._refresh_rock_list()
            self._update_status()

    def _set_selected(self, rock_id: int | None) -> None:
        old = self.selected_id
        self.selected_id = rock_id
        for rid in (old, rock_id):
            rock = self.labelset.get(rid) if rid else None
            if rock is not None:
                self._draw_rock(rock)
        self._sync_edit_widgets()
        self._set_highlight(self._selected_rock())

    def _mutate_selected(self, d_size: float = 0.0, d_center=(0, 0, 0)) -> None:
        rock = self._selected_rock()
        if rock is None:
            return
        if d_size:
            if rock.shape == "box":
                base = rock.center[2] - rock.size[2] / 2.0
                rock.size = np.maximum(np.asarray(rock.size, float) + d_size, RADIUS_STEP)
                rock.center = np.array([rock.center[0], rock.center[1],
                                        base + rock.size[2] / 2.0])
                sync_bounds(rock)
            elif rock.shape == "polygon":
                z0, z1 = rock.z_range
                rock.z_range = (z0, max(z1 + d_size, z0 + 0.01))
                sync_bounds(rock)
            else:
                rock.radius = max(rock.radius + d_size, RADIUS_STEP)
        if any(d_center):
            translate_rock(rock, d_center)
        self._sync_edit_widgets()
        self._after_edit(rock)
        self._update_status()

    def _on_key(self, event):
        k = event.key
        # Unlike MouseEvent, KeyEvent carries no modifier state, so Shift has
        # to be tracked from its own press/release events.
        if k in (gui.KeyName.LEFT_SHIFT, gui.KeyName.RIGHT_SHIFT):
            self._shift_down = event.type == gui.KeyEvent.Type.DOWN
            return gui.Widget.EventCallbackResult.IGNORED
        if event.type != gui.KeyEvent.Type.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        # WASD etc. belong to the fly controller; only Esc leaves fly mode.
        flying = self.camera_key_result(event)
        if flying is not None:
            return flying
        if k == gui.KeyName.ENTER:
            if self.tool in ("lasso", "arena") and self._lasso:
                self._finish_lasso()
        elif k == gui.KeyName.ONE:
            self._set_kind("rock")
        elif k == gui.KeyName.TWO:
            self._set_kind("crater")
        elif k == gui.KeyName.THREE:
            self._set_kind("trench")
        elif k == gui.KeyName.K:
            self._flip_selected_kind()
        elif k == gui.KeyName.N:
            self._set_tool("navigate")
        elif k == gui.KeyName.B:
            self._set_tool("box")
        elif k == gui.KeyName.L:
            self._set_tool("lasso")
        elif k == gui.KeyName.A:
            # Shift+A clears rather than redraws: replacing an arena is the
            # common case, removing one is not, so removal takes the modifier.
            if self._shift_down:
                self._clear_arena()
            else:
                self._set_tool("arena")
        elif k == gui.KeyName.C:
            nxt = (self._COLOR_MODES.index(self.color_mode) + 1) % len(self._COLOR_MODES)
            self.color_mode = self._COLOR_MODES[nxt]
            self.color_combo.selected_index = nxt
            self._rebuild_cloud()
            self._update_status()
        elif k == gui.KeyName.EQUALS:  # '+' is Shift+'=' on US layouts
            self._mutate_selected(d_size=RADIUS_STEP)
        elif k == gui.KeyName.MINUS:
            self._mutate_selected(d_size=-RADIUS_STEP)
        elif k == gui.KeyName.LEFT:
            self._mutate_selected(d_center=(-NUDGE_STEP, 0, 0))
        elif k == gui.KeyName.RIGHT:
            self._mutate_selected(d_center=(NUDGE_STEP, 0, 0))
        elif k == gui.KeyName.UP:
            self._mutate_selected(d_center=(0, NUDGE_STEP, 0))
        elif k == gui.KeyName.DOWN:
            self._mutate_selected(d_center=(0, -NUDGE_STEP, 0))
        elif k == gui.KeyName.PAGE_UP:
            self._mutate_selected(d_center=(0, 0, NUDGE_STEP))
        elif k == gui.KeyName.PAGE_DOWN:
            self._mutate_selected(d_center=(0, 0, -NUDGE_STEP))
        elif k in (gui.KeyName.X, gui.KeyName.DELETE):
            self._delete_selected()
        elif k == gui.KeyName.F:
            self._focus_selected()
        elif k == gui.KeyName.R:
            self.rotate_view(-ROTATE_STEP_DEG if self._shift_down else ROTATE_STEP_DEG)
            return gui.Widget.EventCallbackResult.HANDLED
        elif k == gui.KeyName.T:
            self._toggle_top_down()
            return gui.Widget.EventCallbackResult.HANDLED
        elif k == gui.KeyName.G:
            self._next_candidate(-1 if self._shift_down else 1)
            return gui.Widget.EventCallbackResult.HANDLED
        elif k == gui.KeyName.S:
            self._save_clicked()
        elif k == gui.KeyName.ESCAPE and (self._lasso or self._box_active):
            self._box_active = False
            self._box_anchor = self._box_corner = None
            self._cancel_lasso()
            self._clear_preview()
        elif k in (gui.KeyName.Q, gui.KeyName.ESCAPE):
            self._save()
            self.window.close()
            return gui.Widget.EventCallbackResult.HANDLED
        else:
            return gui.Widget.EventCallbackResult.IGNORED
        self._update_status()
        return gui.Widget.EventCallbackResult.HANDLED

    def run(self) -> None:
        gui.Application.instance.run()


def run_labeler_gui(xyz, inten, labelset, save_path, cfg, z_min=None, z_max=None,
                    counts=None, start_pose=None) -> None:
    print("\n" + HELP_TEXT + "\n")
    try:
        app = _LabelerApp(xyz, inten, labelset, save_path, cfg, z_min, z_max, counts,
                          start_pose)
    except Exception as e:  # e.g. no display / GL context
        print(f"GUI viewer failed to start ({e}); falling back to legacy picking viewer.")
        run_labeler_fallback(xyz, inten, labelset, save_path, cfg)
        return
    app.run()
    if labelset.written_elsewhere(save_path) and not labelset.saved_here:
        # A second window on the same recording saved while this one sat
        # untouched. Saving now would replace its labels with this stale copy.
        print(f"left {save_path} alone: another window saved it after this one "
              "opened, and nothing was changed here")
        return
    labelset.save(save_path)
    print(f"saved {_count_text(labelset)} to {save_path}")


# ===========================================================================
# Dataset frame browser (rocklabel preview)
# ===========================================================================

@dataclass
class FrameView:
    """Everything the browser needs to draw one dataset frame."""

    index: int                       # the frame's on-disk index (frame_XXXXXX)
    time_s: float
    point_sets: list = field(default_factory=list)   # [(name, xyz [N,3], rgb [N,3] or (3,), size)]
    spheres: list = field(default_factory=list)      # [(center, radius)]
    pose: np.ndarray | None = None                   # 4x4 robot pose (drawn as triad)
    stats_lines: list = field(default_factory=list)  # shown in the side panel


BROWSER_HELP = CAMERA_HELP + """
keys  (click the 3D view first so it has focus)
  Left / Right   previous / next frame
  space          play / pause
  Home / End     first / last frame
  R              reset view
  Q / Esc        quit
fly mode: WASD + drag to look; Esc returns to orbit"""


class FrameBrowserApp(PivotCamera):
    """Skip through generated dataset frames with a transport bar.

    ``loader(i, window_idx)`` returns a :class:`FrameView` for frame position
    ``i`` with the accumulation window ``window_labels[window_idx]`` applied;
    frames are loaded lazily as you scrub, so startup is instant even for
    long runs.
    """

    def __init__(self, loader, n_frames: int, title: str = "rocklabel - preview",
                 start: int = 0, legend_lines: list[tuple[str, tuple]] | None = None,
                 fps: float = 5.0, window_labels: list[str] | None = None,
                 window_default: int = 0, extras_builder=None):
        self.loader = loader
        self.n_frames = int(n_frames)
        self.pos = int(np.clip(start, 0, self.n_frames - 1))
        self.playing = False
        self.fps = float(fps)
        self.point_size = 5.0
        self.window_labels = window_labels or ["Current frame"]
        self.window_idx = int(np.clip(window_default, 0, len(self.window_labels) - 1))
        self._last_advance = 0.0
        self._camera_ready = False
        self._geom_names: list[str] = []
        self._bbox = None

        app = _ensure_app()
        self.window = app.create_window(title, 1500, 940)
        em = self.window.theme.font_size

        self.scene = gui.SceneWidget()
        self.scene.scene = rendering.Open3DScene(self.window.renderer)
        _setup_scene(self.scene)
        self.install_camera(self.scene, self.window)
        self.scene.set_on_key(self._on_key)

        # --- side panel ---
        self.panel = gui.Vert(0.5 * em, gui.Margins(0.8 * em, 0.8 * em, 0.8 * em, 0.8 * em))
        _header(self.panel, em, "DATASET PREVIEW", "what was written to disk, frame by frame")

        stats_section = gui.CollapsableVert("Frame", 0.35 * em, gui.Margins(em, 0, 0, 0))
        stats_section.set_is_open(True)
        self.stats_label = gui.Label("")
        stats_section.add_child(self.stats_label)
        self.panel.add_child(stats_section)

        combine = gui.CollapsableVert("Combine frames", 0.35 * em, gui.Margins(em, 0, 0, 0))
        combine.set_is_open(True)
        hint = gui.Label("accumulate trailing data\ninto the view:")
        hint.text_color = DIM
        combine.add_child(hint)
        self.window_combo = gui.Combobox()
        for label in self.window_labels:
            self.window_combo.add_item(label)
        self.window_combo.selected_index = self.window_idx
        self.window_combo.set_on_selection_changed(self._on_window_combo)
        combine.add_child(self.window_combo)
        self.panel.add_child(combine)

        if legend_lines:
            legend = gui.CollapsableVert("Legend", 0.35 * em, gui.Margins(em, 0, 0, 0))
            legend.set_is_open(True)
            for text, rgb in legend_lines:
                lbl = gui.Label("[#] " + text)
                lbl.text_color = gui.Color(*rgb)
                legend.add_child(lbl)
            self.panel.add_child(legend)

        # Callers (e.g. the confidence viewer) can inject extra panel sections
        # here; call app.refresh() from their callbacks to recolor the frame.
        if extras_builder is not None:
            extras_builder(self, self.panel, em)

        view = gui.CollapsableVert("View", 0.35 * em, gui.Margins(em, 0, 0, 0))
        view.set_is_open(True)
        view.add_child(self.make_nav_combo())
        cam_hint = gui.Label(CAMERA_HINT)
        cam_hint.text_color = DIM
        view.add_child(cam_hint)
        view.add_child(gui.Label("Point size"))
        size_slider = gui.Slider(gui.Slider.DOUBLE)
        size_slider.set_limits(1.0, 12.0)
        size_slider.double_value = self.point_size
        size_slider.set_on_value_changed(self._on_point_size)
        view.add_child(size_slider)
        view.add_child(gui.Label("Playback speed (frames/s)"))
        fps_slider = gui.Slider(gui.Slider.DOUBLE)
        fps_slider.set_limits(1.0, 30.0)
        fps_slider.double_value = self.fps
        fps_slider.set_on_value_changed(self._on_fps)
        view.add_child(fps_slider)
        reset_btn = gui.Button("Reset view")
        reset_btn.set_on_clicked(self._reset_view)
        view.add_child(reset_btn)
        self.panel.add_child(view)

        help_section = gui.CollapsableVert("Shortcuts", 0.35 * em, gui.Margins(em, 0, 0, 0))
        help_section.set_is_open(False)
        help_section.add_child(_help_block(BROWSER_HELP))
        self.panel.add_child(help_section)
        self.panel.add_stretch()

        # --- transport bar ---
        self.transport = gui.Horiz(0.5 * em, gui.Margins(0.8 * em, 0.4 * em, 0.8 * em, 0.4 * em))

        def tbutton(text, cb, tooltip=""):
            b = gui.Button(text)
            b.horizontal_padding_em = 0.8
            b.vertical_padding_em = 0.2
            if tooltip:
                b.tooltip = tooltip
            b.set_on_clicked(cb)
            self.transport.add_child(b)
            return b

        tbutton("|<", lambda: self._go(0), "first frame (Home)")
        tbutton("<", lambda: self._go(self.pos - 1), "previous frame (Left)")
        self.play_btn = tbutton("Play", self._toggle_play, "play / pause (space)")
        tbutton(">", lambda: self._go(self.pos + 1), "next frame (Right)")
        tbutton(">|", lambda: self._go(self.n_frames - 1), "last frame (End)")

        self.slider = gui.Slider(gui.Slider.INT)
        self.slider.set_limits(0, max(self.n_frames - 1, 1))
        self.slider.int_value = self.pos
        self.slider.set_on_value_changed(self._on_slider)
        self.transport.add_child(self.slider)
        self.frame_label = gui.Label("")
        self.frame_label.text_color = DIM
        self.transport.add_child(self.frame_label)

        self.window.add_child(self.scene)
        self.window.add_child(self.panel)
        self.window.add_child(self.transport)
        self.window.set_on_layout(self._on_layout)
        self.window.set_on_tick_event(self._on_tick)

        self._show_frame(self.pos)

    # -- layout -------------------------------------------------------------

    def _on_layout(self, ctx) -> None:
        rect = self.window.content_rect
        em = ctx.theme.font_size
        panel_w = min(int(19 * em), rect.width // 3)
        bar_h = int(2.6 * em)
        self.scene.frame = gui.Rect(rect.x, rect.y, rect.width - panel_w, rect.height - bar_h)
        self.panel.frame = gui.Rect(rect.get_right() - panel_w, rect.y, panel_w, rect.height - bar_h)
        self.transport.frame = gui.Rect(rect.x, rect.get_bottom() - bar_h, rect.width, bar_h)

    # -- frame display ------------------------------------------------------

    def _show_frame(self, i: int) -> None:
        i = int(np.clip(i, 0, self.n_frames - 1))
        self.pos = i
        view: FrameView = self.loader(i, self.window_idx)

        for name in self._geom_names:
            if self.scene.scene.has_geometry(name):
                self.scene.scene.remove_geometry(name)
        self._geom_names.clear()

        combined_min, combined_max = None, None
        for name, xyz, rgb, size in view.point_sets:
            if len(xyz) == 0:
                continue
            pcd = _point_cloud(xyz, rgb)
            self.scene.scene.add_geometry(name, pcd, _unlit_material(size * self.point_size / 5.0))
            self._geom_names.append(name)
            lo, hi = np.min(xyz, axis=0), np.max(xyz, axis=0)
            combined_min = lo if combined_min is None else np.minimum(combined_min, lo)
            combined_max = hi if combined_max is None else np.maximum(combined_max, hi)

        for j, (center, radius) in enumerate(view.spheres):
            wire = o3d.geometry.LineSet.create_from_triangle_mesh(_sphere_mesh(center, radius))
            wire.paint_uniform_color([0.95, 0.20, 0.15])
            name = f"sphere_{j}"
            self.scene.scene.add_geometry(name, wire, _line_material())
            self._geom_names.append(name)

        if view.pose is not None:
            triad = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
            triad.transform(np.asarray(view.pose, np.float64))
            mat = rendering.MaterialRecord()
            mat.shader = "defaultLit"
            self.scene.scene.add_geometry("pose", triad, mat)
            self._geom_names.append("pose")

        if combined_min is not None:
            # Track the current content's bounds so "Reset view" fits what's
            # on screen; only aim the camera automatically on the first frame.
            self._bbox = o3d.geometry.AxisAlignedBoundingBox(combined_min.astype(float),
                                                             combined_max.astype(float))
            if not self._camera_ready:
                self.scene.setup_camera(60.0, self._bbox, self._bbox.get_center())
                self._camera_ready = True

        self.slider.int_value = self.pos
        self.frame_label.text = f"frame {view.index:06d}  ·  {self.pos + 1}/{self.n_frames}"
        self.stats_label.text = "\n".join(
            [f"frame {view.index:06d}  ({self.pos + 1} of {self.n_frames})",
             f"t = {view.time_s:.3f} s"] + list(view.stats_lines)
        )
        self.window.set_needs_layout()
        self.window.post_redraw()

    def refresh(self) -> None:
        """Redraw the current frame (for extras whose state affects colors)."""
        self._show_frame(self.pos)

    def _go(self, i: int) -> None:
        self.playing = False
        self._sync_play_btn()
        self._show_frame(i)

    def _toggle_play(self) -> None:
        if self.pos >= self.n_frames - 1:
            self.pos = -1  # play from the top when at the end
        self.playing = not self.playing
        self._last_advance = time.monotonic()
        self._sync_play_btn()

    def _sync_play_btn(self) -> None:
        self.play_btn.text = "Pause" if self.playing else "Play"
        self.window.set_needs_layout()
        self.window.post_redraw()

    def _on_tick(self) -> bool:
        if not self.playing:
            return False
        now = time.monotonic()
        if now - self._last_advance < 1.0 / max(self.fps, 1e-3):
            return False
        self._last_advance = now
        if self.pos + 1 >= self.n_frames:
            self.playing = False
            self._sync_play_btn()
            return True
        self._show_frame(self.pos + 1)
        return True

    # -- callbacks ----------------------------------------------------------

    def _on_slider(self, value) -> None:
        self.playing = False
        self._sync_play_btn()
        self._show_frame(int(value))

    def _on_window_combo(self, _text, index) -> None:
        self.window_idx = int(index)
        self._show_frame(self.pos)

    def _on_point_size(self, value) -> None:
        self.point_size = float(value)
        self._show_frame(self.pos)

    def _on_fps(self, value) -> None:
        self.fps = float(value)

    def _reset_view(self) -> None:
        if self._bbox is not None:
            self.scene.setup_camera(60.0, self._bbox, self._bbox.get_center())
            self.window.post_redraw()

    def _on_key(self, event):
        if event.type != gui.KeyEvent.Type.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        # WASD etc. belong to the fly controller; only Esc leaves fly mode.
        flying = self.camera_key_result(event)
        if flying is not None:
            return flying
        k = event.key
        if k == gui.KeyName.LEFT:
            self._go(self.pos - 1)
        elif k == gui.KeyName.RIGHT:
            self._go(self.pos + 1)
        elif k == gui.KeyName.SPACE:
            self._toggle_play()
        elif k == gui.KeyName.HOME:
            self._go(0)
        elif k == gui.KeyName.END:
            self._go(self.n_frames - 1)
        elif k == gui.KeyName.R:
            self._reset_view()
        elif k in (gui.KeyName.Q, gui.KeyName.ESCAPE):
            self.window.close()
            return gui.Widget.EventCallbackResult.HANDLED
        else:
            return gui.Widget.EventCallbackResult.IGNORED
        return gui.Widget.EventCallbackResult.HANDLED

    def run(self) -> None:
        gui.Application.instance.run()


# -- legacy fallback ---------------------------------------------------------

_FALLBACK_HELP = """\
Fallback labeling loop:
  1. A window opens. Shift+click points on rocks (shift+click again to unpick).
  2. Close the window (q). Every picked point becomes a new sphere label.
  3. Edit at the terminal prompt:
       list                     show all labels
       del <id>                 delete a label
       radius <id> <meters>     set a label's radius
       move <id> <dx> <dy> <dz> nudge a label center (meters)
       pick                     reopen the window to pick more points
       done                     save and exit"""


def run_labeler_fallback(xyz, inten, labelset, save_path, cfg) -> None:
    print("\n" + _FALLBACK_HELP + "\n")
    default_radius = cfg["labeler"]["default_rock_radius_m"]

    def pick_round():
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
        pcd.colors = o3d.utility.Vector3dVector(height_colors(xyz[:, 2]))
        vis = o3d.visualization.VisualizerWithVertexSelection()
        vis.create_window("rocklabel fallback - shift+click rocks, then close window")
        vis.add_geometry(pcd)
        vis.run()
        picked = vis.get_picked_points()
        vis.destroy_window()
        for p in picked:
            rock = labelset.add(np.asarray(p.coord, float), default_radius)
            print(f"added rock #{rock.id} at {np.round(rock.center, 3).tolist()}")
        labelset.save(save_path)

    pick_round()
    while True:
        try:
            line = input("rocklabel> ").strip()
        except EOFError:
            break
        if not line:
            continue
        cmd, *rest = line.split()
        try:
            if cmd == "list":
                for r in labelset.all_labels():
                    print(f"  #{r.id}  {r.kind}  center {np.round(r.center, 3).tolist()}  "
                          f"radius {r.radius:.2f}")
            elif cmd == "del":
                labelset.remove(int(rest[0]))
            elif cmd == "radius":
                labelset.get(int(rest[0])).radius = float(rest[1])
            elif cmd == "move":
                rock = labelset.get(int(rest[0]))
                rock.center = rock.center + np.asarray([float(v) for v in rest[1:4]])
            elif cmd == "pick":
                pick_round()
            elif cmd in ("done", "quit", "q"):
                break
            else:
                print(_FALLBACK_HELP)
                continue
            labelset.save(save_path)
        except (IndexError, ValueError, AttributeError):
            print(f"bad command: {line!r}")
    labelset.save(save_path)
    print(f"saved {_count_text(labelset)} to {save_path}")


# -- shared simple renderer (driftcheck) -------------------------------------

def show_point_sets(sets, spheres=(), pose=None, window="rocklabel", point_size=5.0) -> None:
    """Render [(xyz, rgb-or-color), ...] plus label-sphere wireframes on a dark
    background with fat points. rgb may be one color (3,) or per-point [N, 3]."""
    geoms = []
    for xyz, rgb in sets:
        geoms.append(_point_cloud(xyz, rgb))
    for center, radius in spheres:
        wire = o3d.geometry.LineSet.create_from_triangle_mesh(_sphere_mesh(center, radius))
        wire.paint_uniform_color([0.9, 0.1, 0.1])
        geoms.append(wire)
    if pose is not None:
        triad = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
        triad.transform(np.asarray(pose, np.float64))
        geoms.append(triad)

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window)
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.background_color = np.array(BG_COLOR[:3])
    opt.point_size = float(point_size)
    vis.run()
    vis.destroy_window()


# -- driftcheck --------------------------------------------------------------

def show_driftcheck(early_xyz, late_xyz, center, radius) -> None:
    show_point_sets(
        [(early_xyz, [0.2, 0.45, 1.0]),   # blue = early
         (late_xyz, [1.0, 0.55, 0.1])],   # orange = late
        spheres=[(center, radius)],
        window="rocklabel driftcheck (blue=early 10%, orange=late 10%)",
        point_size=6.0,
    )
