"""Re-create what the robot's sensors would have seen during a saved Gazebo run.

Gazebo does the driving, digging and ground deformation and saves the result
(robot path, ground snapshots every 3 s, rocks). This script rebuilds that
world in Isaac Sim with a much finer ground (see detail.py), then moves the
robot along the saved path and records:

  lidar     SICK multiScan136 with its real beam pattern, at the real mount
  camera    colour camera just above the lidar, same downward tilt
  overview  a fixed camera in a corner of the arena, like the livestream

The lidar file it writes has the same layout as the run's own ``raw.npz``, so
fuse.py and the training code read it without changes.

Run with the Isaac Sim Python, not the system one:
    cd ~/isaacsim-trial
    OMNI_KIT_ACCEPT_EULA=YES ./env/bin/python \
        ~/Documents/lanceDataSim/simdata/isaac/replay.py RUN_DIR [options]
Add --gui to open a window on the scene and fly around instead of recording.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SIM_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MESHES = os.path.join(SIM_ROOT, "install/csm_sim/share/csm_sim/assets/gz/worlds/meshes")
ROBOT_SDF = os.path.join(SIM_ROOT, "src/csm-sim/assets/gz/lance2/model.sdf")
#: lidar_link in base_link, from lance2/model.sdf (x y z roll pitch yaw).
LIDAR_IN_BASE = (0.5156, 0.0, 0.5691, math.pi, 0.349066, 0.0)
#: Camera: on top of the lidar at its front edge (the robot model's lidar and
#: bracket top out at z = 0.657), upright, tilted down the same 20 degrees.
CAMERA_IN_BASE = (0.575, 0.0, 0.69)
CAMERA_PITCH = 0.349066

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run")
ap.add_argument("--out", default=None, help="default RUN/isaac")
ap.add_argument("--t0", type=float, default=0.0, help="start, seconds into the run")
ap.add_argument("--t1", type=float, default=None, help="end, seconds into the run")
ap.add_argument("--cam-hz", type=float, default=5.0, help="colour pictures saved per second")
ap.add_argument("--still-every", type=float, default=20.0, help="seconds between full-detail stills")
ap.add_argument("--res", default="1280x720")
ap.add_argument("--hfov", type=float, default=90.0, help="camera width of view, degrees")
ap.add_argument("--no-robot", action="store_true", help="leave the robot body out")
ap.add_argument("--no-overview", action="store_true")
ap.add_argument("--no-lidar", action="store_true")
ap.add_argument("--no-camera", action="store_true", help="lidar only: much faster")
ap.add_argument("--plain", action="store_true", help="Gazebo's smooth ground, no added detail")
ap.add_argument("--overview-eye", default=None, help="x,y,z of the fixed camera")
ap.add_argument("--overview-target", default=None, help="x,y,z it looks at")
ap.add_argument("--rocks", default="gazebo", choices=["gazebo", "angular"],
                help="gazebo: the run's own rounded rocks. angular: sharp-edged rocks of the same size in the same place")
ap.add_argument("--shots", action="store_true", help="after the replay, take close-ups of every rock, crater, trench and pile")
ap.add_argument("--aa", type=int, default=None, help="renderer anti-aliasing mode (testing)")
ap.add_argument("--gui", action="store_true", help="open a window at --t0 and stay there")
ap.add_argument("--bare", action="store_true", help="no Gazebo arena walls or divider rocks (for a real-ground twin, whose walls are in its height map)")
ap.add_argument("--up", type=int, default=5, help="ground mesh cells per height-map cell (1 for a real-ground twin)")
args = ap.parse_args()
W, H = (int(v) for v in args.res.lower().split("x"))

# --------------------------------------------------------------------------- #
# the saved run
# --------------------------------------------------------------------------- #
RUN = os.path.abspath(args.run)
OUT = args.out or os.path.join(RUN, "isaac")
info = json.load(open(os.path.join(RUN, "run.json")))
ENV = info["env"] if os.path.isdir(info["env"]) else glob.glob(os.path.join(RUN, "env", "*"))[0]
meta = json.load(open(os.path.join(ENV, "terrain.json")))
hf = meta["heightfield"]
raw = np.load(os.path.join(RUN, "raw.npz"))
pose_t, pose = raw["pose_t"], raw["pose"]
z0 = np.fromfile(os.path.join(ENV, hf["file"]), np.float32).reshape(hf["ny"], hf["nx"])
dumps = sorted(glob.glob(os.path.join(RUN, "dump", "z_*.f32")), key=lambda p: int(os.path.basename(p)[2:-4]))
dump_t = np.array([int(os.path.basename(p)[2:-4]) / 1000.0 for p in dumps]) - info.get("t_start", 0.0)
T1 = float(pose_t[-1]) if args.t1 is None else args.t1


def ground_at(t):
    k = int(np.searchsorted(dump_t, t, side="right")) - 1
    if k < 0:
        return -1, z0
    return k, np.fromfile(dumps[k], np.float32).reshape(hf["ny"], hf["nx"])


def pose_at(t):
    k = int(np.clip(np.searchsorted(pose_t, t), 1, len(pose_t) - 1))
    a = float(np.clip((t - pose_t[k - 1]) / max(pose_t[k] - pose_t[k - 1], 1e-9), 0, 1))
    q0, q1 = pose[k - 1, 3:], pose[k, 3:]
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = q0 * (1 - a) + q1 * a
    return pose[k - 1, :3] * (1 - a) + pose[k, :3] * a, q / np.linalg.norm(q)


def rpy_matrix(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


from detail import SOIL_RGB, Ground  # noqa: E402

print("[replay] building fine ground", flush=True)
ground = Ground(meta, z0, info["seed"], up=args.up, amount=0.0 if args.plain else 1.0)

# --------------------------------------------------------------------------- #
# Isaac Sim
# --------------------------------------------------------------------------- #
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": not args.gui, "renderer": "RaytracedLighting", "width": W, "height": H,
                     "enable_motion_bvh": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import trimesh  # noqa: E402
from omni.replicator.core import Writer  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt  # noqa: E402

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")


def grain_normal_map(path, size=1024, seed=3):
    """A small repeating picture of fine grain that the renderer uses to roughen the
    soil's shading below what the 5 mm mesh can show."""
    from PIL import Image
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    h = sum(a * ndimage.gaussian_filter(rng.standard_normal((size, size)), s, mode="wrap") / (1.0 / (2 * s * math.sqrt(math.pi)))
            for s, a in ((1.2, 0.8), (2.5, 1.0), (6.0, 0.9)))
    gy, gx = np.gradient(h)
    k = 0.22 / math.sqrt(float((gx * gx + gy * gy).mean()))
    n = np.stack([-gx * k, -gy * k, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Image.fromarray(((n * 0.5 + 0.5) * 255).round().astype(np.uint8)).save(path)
    return path


def matte(name, roughness, normal_map=None):
    """A dull material that takes its colour from each mesh's own vertex colours."""
    mat = UsdShade.Material.Define(stage, f"/World/looks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/looks/{name}/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(stage, f"/World/looks/{name}/colour")
    rd.CreateIdAttr("UsdPrimvarReader_float3")
    rd.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    rd.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.3, 0.3, 0.3))
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rd.ConnectableAPI(), "result")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if normal_map:
        st = UsdShade.Shader.Define(stage, f"/World/looks/{name}/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        tx = UsdShade.Shader.Define(stage, f"/World/looks/{name}/grain")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(normal_map)
        tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        tx.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


os.makedirs(os.path.join(OUT, "textures"), exist_ok=True)
GRAIN_TILE_M = 0.40
MAT_SOIL = matte("soil", 0.95, None if args.plain else grain_normal_map(os.path.join(OUT, "textures", "grain_normal.png")))
MAT_ROCK, MAT_HARD = matte("rock", 0.85), matte("hard", 0.6)
if args.aa is not None:
    import carb
    carb.settings.get_settings().set("/rtx/post/aa/op", args.aa)


def add_mesh(path, verts, faces, colours, normals=None, material=None, label=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreateSubdivisionSchemeAttr("none")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, np.float32)))
    faces = np.ascontiguousarray(faces, np.int32)
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
    if normals is not None:
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    colours = np.asarray(colours, np.float32)
    if colours.ndim == 1:
        m.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(*[float(c) for c in colours])]))
    else:
        m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colours)))
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
    if label:
        try:
            rep.functional.modify.semantics(m.GetPrim(), {"class": label}, mode="add")
        except Exception as e:  # labels are a nicety; never lose the scene over them
            print("[replay] label failed:", repr(e), flush=True)
    return m


def load_parts(path, fallback_rgb):
    """Every mesh in a model file, in the file's own frame, with linear vertex colours."""
    out = []
    scene = trimesh.load(path, force="scene")
    for g in scene.dump(concatenate=False):
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        col = np.asarray(fallback_rgb, np.float32)
        try:
            vc = np.asarray(g.visual.to_color().vertex_colors)[:, :3].astype(np.float32) / 255.0
            if len(vc) == len(g.vertices) and vc.std() + abs(vc.mean() - 1.0) > 0.02 and vc.mean() > 0.02:
                col = vc ** 2.2
        except Exception:
            pass
        out.append((np.asarray(g.vertices), np.asarray(g.faces), np.asarray(g.vertex_normals), col))
    return out


# ---- ground ---------------------------------------------------------------- #
gx, gy = np.meshgrid(ground.x, ground.y)
ny, nx = ground.shape
idx = np.arange(ny * nx, dtype=np.int32).reshape(ny, nx)
v00, v10, v01, v11 = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
ground_faces = np.concatenate([np.stack([v00, v10, v11], 1), np.stack([v00, v11, v01], 1)])
ground_mesh = None
ground_state = {"k": None}


def set_ground(t):
    """Put the ground mesh in its state at run time ``t``. Returns True if it changed."""
    global ground_mesh
    k, z_now = ground_at(t)
    if ground_state["k"] == k:
        return False
    ground_state["k"] = k
    if not args.plain:
        ground.drive(pose_t, pose, t)
    z, rgb = ground.at(z_now)
    dzy, dzx = np.gradient(z, ground.res)
    n = np.stack([-dzx, -dzy, np.ones_like(z)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    pts = np.stack([gx, gy, z], -1).reshape(-1, 3)
    if ground_mesh is None:
        ground_mesh = add_mesh("/World/ground", pts, ground_faces, rgb.reshape(-1, 3), n.reshape(-1, 3), MAT_SOIL, "ground")
        st = np.stack([gx, gy], -1).reshape(-1, 2) / GRAIN_TILE_M
        UsdGeom.PrimvarsAPI(ground_mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st, np.float32)))
    else:
        ground_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, np.float32)))
        ground_mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n.reshape(-1, 3), np.float32)))
        ground_mesh.GetDisplayColorPrimvar().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(rgb.reshape(-1, 3), np.float32)))
    return True


set_ground(args.t0)
print("[replay] ground mesh", ground.shape, "cells of", ground.res, "m", flush=True)

# ---- rocks ------------------------------------------------------------------ #
rock_rng = np.random.default_rng(info["seed"] + 5)


def rough_rock(mesh):
    """Gazebo's rock, split into finer triangles with a few mm of surface texture."""
    m = mesh.subdivide().subdivide()
    v, nrm = np.asarray(m.vertices), np.asarray(m.vertex_normals)
    bump, shade = np.zeros(len(v)), np.zeros(len(v))
    for scale, amp in ((35.0, 1.0), (80.0, 0.6), (190.0, 0.35)):
        for _ in range(4):
            d = rock_rng.normal(0, 1, 3)
            d /= np.linalg.norm(d)
            wave = np.sin(v @ d * scale + rock_rng.uniform(0, 6.28))
            bump += amp * wave
            shade += amp * np.sin(v @ d * scale * 1.7 + rock_rng.uniform(0, 6.28))
    v2 = v + nrm * (bump / 4.0 * 0.0022)[:, None]
    m2 = trimesh.Trimesh(v2, m.faces, process=False)
    grey = SOIL_RGB * 0.86 * rock_rng.uniform(0.85, 1.12)   # real rocks are close to the soil's colour
    col = grey[None, :] * (1 + 0.10 * shade / 4.0 + 0.05 * rock_rng.standard_normal(len(v)))[:, None]
    return v2, np.asarray(m2.faces), np.asarray(m2.vertex_normals), np.clip(col, 0.02, 1.0)


def angular_rock(mesh):
    """A sharp-edged rock that fits inside Gazebo's rounded one: flat faces cut
    between a handful of its surface points, then a little surface texture."""
    v0 = np.asarray(mesh.vertices)
    for _ in range(20):
        pick = v0[rock_rng.choice(len(v0), int(rock_rng.integers(9, 15)), replace=False)]
        hull = trimesh.convex.convex_hull(pick)
        if hull.volume > 0.35 * mesh.convex_hull.volume:
            break
    m = hull.subdivide().subdivide().subdivide().subdivide()
    trimesh.smoothing.filter_laplacian(m, lamb=0.5, iterations=4)     # knock the razor edges off
    v, nrm = np.asarray(m.vertices), np.asarray(m.vertex_normals)
    bump = np.zeros(len(v))
    for scale, amp in ((22.0, 2.2), (60.0, 1.0), (150.0, 0.45)):
        for _ in range(4):
            d = rock_rng.normal(0, 1, 3)
            bump += amp * np.sin(v @ (d / np.linalg.norm(d)) * scale + rock_rng.uniform(0, 6.28))
    v2 = v + nrm * (bump / 4.0 * 0.0022)[:, None]
    grey = SOIL_RGB * 0.86 * rock_rng.uniform(0.85, 1.12)
    col = grey[None, :] * (1 + 0.06 * bump / 4.0 + 0.05 * rock_rng.standard_normal(len(v)))[:, None]
    return v2, np.asarray(m.faces), None, np.clip(col, 0.02, 1.0)


os.makedirs(os.path.join(OUT, "rocks"), exist_ok=True)
for i, r in enumerate(meta.get("rocks", [])):
    m = trimesh.load(os.path.join(ENV, r["mesh"]), force="mesh")
    v, f, nrm, col = angular_rock(m) if args.rocks == "angular" else rough_rock(m)
    trimesh.Trimesh(v, f, process=False).export(os.path.join(OUT, "rocks", f"rock_{i:02d}.obj"))  # for labels later
    c, s = math.cos(r["yaw"]), math.sin(r["yaw"])
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    add_mesh(f"/World/rocks/rock_{i:02d}", v @ Rz.T + np.array([r["x"], r["y"], r["z"]]), f, col,
             None if nrm is None else nrm @ Rz.T, MAT_ROCK, "rock")

for i, (v, f, nrm, col) in enumerate([] if args.bare else load_parts(os.path.join(MESHES, "rocks/rock-divider.dae"), (0.22, 0.21, 0.20))):
    shade = 1 + 0.08 * np.sin(v @ np.array([31.0, 47.0, 23.0]))
    add_mesh(f"/World/rocks/divider_{i}", v, f, (SOIL_RGB * 0.84)[None, :] * shade[:, None], nrm, MAT_ROCK, "rock")

# ---- arena walls and the room around them ----------------------------------- #
for name, rgb in (() if args.bare else (("ksc/artemis-arena.dae", (0.36, 0.36, 0.34)), ("ksc/artemis-arena-env.dae", (0.10, 0.10, 0.11)))):
    for i, (v, f, nrm, col) in enumerate(load_parts(os.path.join(MESHES, name), rgb)):
        add_mesh(f"/World/arena/{os.path.basename(name)[:-4].replace('-', '_')}_{i:02d}", v, f, col, nrm, MAT_HARD, "wall")

# ---- lights: a few big soft panels overhead plus a little light from everywhere
dome = UsdLux.DomeLight.Define(stage, "/World/lights/dome")
dome.CreateIntensityAttr(900.0)
dome.CreateColorAttr(Gf.Vec3f(0.92, 0.95, 1.0))
for i, (lx, ly) in enumerate(((-0.2, 3.3), (1.0, 0.1), (5.8, 2.3), (3.4, 4.6))):
    lt = UsdLux.RectLight.Define(stage, f"/World/lights/panel_{i}")
    lt.CreateWidthAttr(1.8)
    lt.CreateHeightAttr(1.8)
    lt.CreateIntensityAttr(14000.0)
    lt.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
    UsdGeom.Xformable(lt.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(lx, ly, 3.4))

# ---- the robot: one frame that everything on it rides on --------------------- #
rig = UsdGeom.Xform.Define(stage, "/World/rig")
rig_t = rig.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
rig_q = rig.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
rig_t.Set(Gf.Vec3d(0, 0, 0))
rig_q.Set(Gf.Quatd(1, 0, 0, 0))


def set_rig(t):
    p, q = pose_at(t)
    rig_t.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
    rig_q.Set(Gf.Quatd(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
    return p, q


def six(text):
    v = [float(s) for s in (text or "0 0 0 0 0 0").split()]
    return v + [0.0] * (6 - len(v))


if not args.no_robot:
    try:
        model = ET.parse(ROBOT_SDF).getroot().find("model")
        n_parts, body = 0, []
        lidar_at = np.array(LIDAR_IN_BASE[:3])
        for link in model.findall("link"):
            lp = six(link.findtext("pose"))
            Rl, tl = rpy_matrix(*lp[3:]), np.array(lp[:3])
            for vis in link.findall("visual"):
                uri = vis.findtext("geometry/mesh/uri")
                if not uri or not uri.endswith(".dae"):
                    continue
                vp = six(vis.findtext("pose"))
                Rv, tv = Rl @ rpy_matrix(*vp[3:]), Rl @ np.array(vp[:3]) + tl
                for v, f, nrm, col in load_parts(os.path.join(os.path.dirname(ROBOT_SDF), uri), (0.25, 0.25, 0.27)):
                    v = v @ Rv.T + tv
                    # The model includes the lidar itself. The simulated lidar sits inside
                    # it, so that piece is cut out or every beam would hit its own housing.
                    f = f[np.linalg.norm(v[f].mean(1) - lidar_at, axis=1) > 0.09]
                    if len(f) == 0:
                        continue
                    if col.ndim == 1:
                        col = np.repeat(col[None, :], len(v), 0)
                    body.append((v, f, nrm @ Rv.T, col))
                    n_parts += 1
        off = np.cumsum([0] + [len(b[0]) for b in body])
        add_mesh("/World/rig/body", np.concatenate([b[0] for b in body]),
                 np.concatenate([b[1] + o for b, o in zip(body, off)]), np.concatenate([b[3] for b in body]),
                 np.concatenate([b[2] for b in body]), MAT_HARD, "robot")
        print("[replay] robot parts:", n_parts, flush=True)
    except Exception as e:
        print("[replay] robot body skipped:", repr(e), flush=True)

# ---- lidar ------------------------------------------------------------------ #
scans = []          # (timeline seconds, xyz in the lidar's own frame in mm, brightness)
lidar_sensor = None
if not args.no_lidar and not args.gui:
    from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data

    Rm = rpy_matrix(*LIDAR_IN_BASE[3:])
    qm = Gf.Matrix3d(*[float(x) for x in Rm.T.reshape(-1)]).ExtractRotation().GetQuat()
    lidar = Lidar.create(path="/World/rig/multiscan", config="SICK_multiScan100",
                         variant={"Product": "multiScan136", "Profile": "Profile01_20Hz_0p125deg"},
                         aux_output_level="BASIC", accumulate_outputs=True,
                         positions=[list(LIDAR_IN_BASE[:3])], orientations=[[qm.GetReal(), *qm.GetImaginary()]])
    for c in stage.GetPrimAtPath("/World/rig/multiscan").GetAllChildren():
        if c.GetTypeName() == "OmniLidar":
            # Without this the built-in SICK model returns nothing (Isaac Sim 6.2).
            c.GetAttribute("omni:sensor:Core:minReflectance").Set(0.0)
        elif c.GetName() == "Case":
            c.SetActive(False)  # its housing model would block the camera
    lidar_sensor = LidarSensor(lidar, annotators=[])

    class ScanWriter(Writer):
        def __init__(self):
            self.data_structure = "renderProduct"
            self.annotators = [rep.annotators.get("GenericModelOutput")]

        def write(self, data):
            for _rp, d in data.get("renderProducts", {}).items():
                buf = d.get("GenericModelOutput")
                if isinstance(buf, dict):
                    buf = buf.get("data")
                g = parse_generic_model_output_data(buf)
                n = int(g.numElements)
                if n <= 0:
                    continue
                az, el = np.radians(np.array(g.x[:n], np.float64)), np.radians(np.array(g.y[:n], np.float64))
                rg = np.array(g.z[:n], np.float64)
                xyz = np.stack([rg * np.cos(el) * np.cos(az), rg * np.cos(el) * np.sin(az), rg * np.sin(el)], 1)
                scans.append((int(g.timestampNs) * 1e-9, np.clip(np.round(xyz * 1000.0), -32767, 32767).astype(np.int16),
                              np.array(g.scalar[:n], np.float32)))

    rep.WriterRegistry.register(ScanWriter)
    lidar_sensor.attach_writer("ScanWriter")

# ---- cameras ---------------------------------------------------------------- #
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402


def look(forward, up=(0.0, 0.0, 1.0)):
    """Orientation (w x y z) for a camera looking along ``forward``."""
    f = np.asarray(forward, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    Rc = np.stack([r, u, -f], axis=1)
    q = Gf.Matrix3d(*[float(x) for x in Rc.T.reshape(-1)]).ExtractRotation().GetQuat()
    return [q.GetReal(), *q.GetImaginary()]


def make_camera(path, position, forward, hfov_deg, annotators, up=(0.0, 0.0, 1.0)):
    quat = [1.0, 0.0, 0.0, 0.0] if forward is None else look(forward, up)
    cam = RtxCamera(path, positions=[list(position)], orientations=[quat])
    aperture = 20.0
    cam.camera.set_focal_lengths(aperture / (2 * math.tan(math.radians(hfov_deg) / 2)))
    cam.camera.set_apertures(horizontal_apertures=aperture, vertical_apertures=aperture * H / W)
    cam.camera.set_clipping_ranges(0.03, 60.0)
    return CameraSensor(cam, resolution=(H, W), annotators=annotators)


robot_cam = overview_cam = None
if not args.gui and not args.no_camera:
    robot_cam = make_camera("/World/rig/camera", CAMERA_IN_BASE,
                            (math.cos(CAMERA_PITCH), 0.0, -math.sin(CAMERA_PITCH)), args.hfov,
                            ["rgb", "distance_to_camera", "normals", "semantic_segmentation"],
                            up=(math.sin(CAMERA_PITCH), 0.0, math.cos(CAMERA_PITCH)))
    if not args.no_overview and not args.no_camera:
        b = meta["bounds"]
        eye = np.array([float(x) for x in args.overview_eye.split(",")]) if args.overview_eye else np.array([b[0] + 0.15, b[3] - 0.15, 2.5])
        tgt = np.array([float(x) for x in args.overview_target.split(",")]) if args.overview_target else np.array([b[2] * 0.56, b[3] * 0.40, 0.0])
        overview_cam = make_camera("/World/overview", eye, tgt - eye, 96.0, ["rgb"])

shot_cam = None
if args.shots and not args.gui:
    shot_rig = UsdGeom.Xform.Define(stage, "/World/shotrig")
    shot_t = shot_rig.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    shot_q = shot_rig.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    shot_t.Set(Gf.Vec3d(0, 0, 0))     # must be at the origin while its camera is created
    shot_q.Set(Gf.Quatd(1, 0, 0, 0))
    shot_cam = make_camera("/World/shotrig/cam", (0.0, 0.0, 0.0), None, 62.0, ["rgb"])
    shot_t.Set(Gf.Vec3d(3.4, 2.5, 2.2))

set_rig(args.t0)
app_utils.play(commit=True)
timeline = omni.timeline.get_timeline_interface()
try:
    timeline.set_end_time(1.0e6)     # never wrap round in the middle of a run
    timeline.set_looping(False)
except Exception as e:
    print("[replay] timeline setup:", repr(e), flush=True)

if args.gui:
    print("[replay] window is open on the scene at t =", args.t0, "- close it to quit", flush=True)
    while app.is_running():
        app.update()
    app.close()
    sys.exit(0)

# --------------------------------------------------------------------------- #
# replay
# --------------------------------------------------------------------------- #
from PIL import Image  # noqa: E402

for sub in ("cam", "overview", "stills"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)


def grab(sensor, name):
    data, _ = sensor.get_data(name)
    return None if data is None else data.numpy()


def save_rgb(sensor, path):
    rgb = grab(sensor, "rgb")
    if rgb is None or rgb.size == 0 or rgb[..., :3].max() == 0:
        return False
    Image.fromarray(np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)).save(path, quality=92)
    return True


# Let the renderer warm up (shaders, first lighting) before the clock starts.
for _ in range(90):
    app.update()
scans.clear()

# 60 steps a second, three per lidar scan. Do not change this: at other step
# sizes (tried 20 a second, 2026-12-12) the lidar's scan times no longer match
# the clock and points land tens of centimetres off.
DT = 1.0 / 60.0
tl0 = timeline.get_current_time()
cam_step = max(int(round(60.0 / args.cam_hz)), 1)
n_frames = int((T1 - args.t0) / DT)
frames_log, stills_log, next_still = [], [], args.t0
wall0, peak_vram, clock_warned = time.time(), 0, False
print(f"[replay] {n_frames} frames, t {args.t0:.1f} to {T1:.1f} s", flush=True)
for i in range(n_frames):
    t = args.t0 + (timeline.get_current_time() - tl0)
    if abs(t - (args.t0 + i * DT)) > 0.05 and not clock_warned:
        clock_warned = True
        print(f"[replay] WARNING clock drift at frame {i}: timeline says {t:.3f}, expected {args.t0 + i * DT:.3f}", flush=True)
    set_ground(t)
    set_rig(t)
    app.update()
    if robot_cam is not None and i % cam_step == 0:
        name = f"{int(round(t * 1000)):07d}.jpg"
        ok = save_rgb(robot_cam, os.path.join(OUT, "cam", name))
        if overview_cam is not None:
            save_rgb(overview_cam, os.path.join(OUT, "overview", name))
        if ok:
            frames_log.append({"t": round(t, 4), "file": name})
    if robot_cam is not None and t >= next_still:
        next_still += args.still_every
        tag = f"{int(round(t * 1000)):07d}"
        rgb, dep = grab(robot_cam, "rgb"), grab(robot_cam, "distance_to_camera")
        nrm = grab(robot_cam, "normals")
        seg_data, seg_info = robot_cam.get_data("semantic_segmentation")
        seg = None if seg_data is None else seg_data.numpy()
        try:
            seg_names = json.dumps((seg_info or {}).get("idToLabels", {}))
        except Exception:
            seg_names = "{}"
        if rgb is not None and dep is not None and rgb[..., :3].max() > 0:
            Image.fromarray(np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)).save(os.path.join(OUT, "stills", tag + "_rgb.png"))
            p, q = pose_at(t)
            np.savez_compressed(os.path.join(OUT, "stills", tag + ".npz"), depth=np.asarray(dep, np.float32),
                                normals=None if nrm is None else np.asarray(nrm[..., :3], np.float16),
                                seg=None if seg is None else np.asarray(seg), seg_labels=seg_names, base_pos=p, base_quat_xyzw=q, t=t)
            stills_log.append({"t": round(t, 4), "tag": tag})
        else:
            next_still = t + 0.2      # picture not ready yet; try again shortly
    if i % 600 == 599:
        try:
            import subprocess
            used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout.split()[0])
            peak_vram = max(peak_vram, used)
        except Exception:
            used = -1
        print(f"[replay] t={t:6.1f}s  frame {i + 1}/{n_frames}  scans {len(scans)}  wall {time.time() - wall0:5.0f}s  gpu {used} MB", flush=True)

for _ in range(6):
    app.update()

# ---- close-ups of everything in the arena, on the ground as the run left it --- #
shots_log = []
if shot_cam is not None:
    os.makedirs(os.path.join(OUT, "shots"), exist_ok=True)
    b = meta["bounds"]
    mid = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    def toward_middle(xy, dist):
        d = mid - np.asarray(xy)
        return np.asarray(xy) + d / (np.linalg.norm(d) + 1e-9) * dist

    plan = [("arena_from_start", (0.35, 0.35, 1.55), (4.0, 2.9, 0.0)),
            ("arena_low", (0.6, 4.4, 0.55), (4.5, 2.0, 0.0)),
            ("divider_rocks", (2.25, 1.0, 0.55), (3.44, 1.1, 0.05))]
    for i, r in enumerate(meta.get("rocks", [])):
        e = toward_middle((r["x"], r["y"]), 0.85)
        plan.append((f"rock_{i:02d}", (e[0], e[1], 0.42), (r["x"], r["y"], r["z"] + r["height"] / 2)))
        plan.append((f"rock_{i:02d}_close", (*toward_middle((r["x"], r["y"]), 0.45), 0.22), (r["x"], r["y"], r["z"] + r["height"] / 2)))
    for i, c in enumerate(meta.get("craters", [])):
        e = toward_middle((c["x"], c["y"]), 1.15)
        plan.append((f"crater_{i:02d}", (e[0], e[1], 0.70), (c["x"], c["y"], -c["depth"] / 2)))
    n_dig = n_dump = 0
    for ev in info.get("events", []):
        if ev["what"] == "dig":
            c = np.array(ev["from"]) + 0.5 * ev["length"] * np.array([math.cos(ev["yaw"]), math.sin(ev["yaw"])])
            side = np.array([-math.sin(ev["yaw"]), math.cos(ev["yaw"])])
            side = side if np.dot(side, mid - c) > 0 else -side
            e = c + side * 1.05 + 0.35 * np.array([math.cos(ev["yaw"]), math.sin(ev["yaw"])])
            plan.append((f"trench_{n_dig:02d}", (e[0], e[1], 0.85), (c[0], c[1], -0.05)))
            along = np.array([math.cos(ev["yaw"]), math.sin(ev["yaw"])])
            e2 = c - along * (0.5 * ev["length"] + 0.55)
            plan.append((f"trench_{n_dig:02d}_along", (e2[0], e2[1], 0.45), (c[0], c[1], -0.06)))
            n_dig += 1
        elif ev["what"] == "dump":
            e = toward_middle(ev["at"], 1.7)
            plan.append((f"pile_{n_dump:02d}", (e[0], e[1], 0.95), (ev["at"][0], ev["at"][1], 0.05)))
            n_dump += 1
    for name, eye, target in plan:
        shot_t.Set(Gf.Vec3d(*[float(x) for x in eye]))
        w, x, y, z = look(np.asarray(target, float) - np.asarray(eye, float))
        shot_q.Set(Gf.Quatd(float(w), float(x), float(y), float(z)))
        for _ in range(50):
            app.update()
        if save_rgb(shot_cam, os.path.join(OUT, "shots", name + ".jpg")):
            shots_log.append({"name": name, "eye": [float(x) for x in eye], "target": [float(x) for x in target]})
    print("[replay] close-ups:", len(shots_log), flush=True)

# ---- write the lidar in the run's own raw.npz layout -------------------------- #
scans = [s for s in scans if s[0] - tl0 + args.t0 <= T1 + 1e-6]   # drop what was scanned during the close-ups
if scans:
    st = np.array([s[0] for s in scans]) - tl0 + args.t0
    ptr = np.concatenate([[0], np.cumsum([len(s[1]) for s in scans])]).astype(np.int64)
    pts = np.concatenate([s[1] for s in scans])
    keep = (pose_t >= args.t0 - 1.0) & (pose_t <= T1 + 1.0)
    np.savez_compressed(os.path.join(OUT, "raw.npz"), scan_t=st, scan_ptr=ptr,
                        pts_mm=pts,
                        intensity=np.concatenate([s[2] for s in scans]).astype(np.float32),
                        pose_t=pose_t[keep], pose=pose[keep])
summary = {"run": RUN, "t0": args.t0, "t1": T1, "frames": n_frames, "scans": len(scans),
           "points_per_scan": float(np.mean([len(s[1]) for s in scans])) if scans else 0,
           "camera": {"width": W, "height": H, "hfov_deg": args.hfov, "in_base_xyz": CAMERA_IN_BASE, "pitch_down_rad": CAMERA_PITCH},
           "lidar_in_base": LIDAR_IN_BASE, "cam_frames": frames_log, "stills": stills_log, "shots": shots_log, "rocks": args.rocks,
           "wall_s": round(time.time() - wall0, 1), "peak_gpu_mb": peak_vram, "plain": args.plain}
json.dump(summary, open(os.path.join(OUT, "replay.json"), "w"), indent=1)
print("[replay] DONE", json.dumps({k: v for k, v in summary.items() if k not in ("cam_frames", "stills")}), flush=True)
app.close()
sys.exit(0)
