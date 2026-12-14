"""Does Isaac Sim 6.2 fit on an 8 GB graphics card for our use?

Builds a small arena-sized patch of bumpy ground with a few lumpy rocks, puts a
SICK multiScan136 lidar and a colour camera at the robot's lidar mount, runs a
few seconds, and writes what the sensors saw plus how much graphics memory was
used at each stage.

Run (the NVIDIA licence must already be accepted in the environment):
    OMNI_KIT_ACCEPT_EULA=YES ./env/bin/python trial.py [--no-camera] [--res 1280x720]

Outputs go to ./out/ : rgb.png, normals.png, depth.npy, seg.npy, lidar.npz, report.json
"""

import argparse
import json
import os
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--no-camera", action="store_true")
parser.add_argument("--no-lidar", action="store_true")
parser.add_argument("--res", default="1280x720")
parser.add_argument("--frames", type=int, default=120)
parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
args = parser.parse_args()
W, H = (int(v) for v in args.res.split("x"))
os.makedirs(args.out, exist_ok=True)

report = {"stages": [], "errors": []}
T0 = time.time()


def vram_mb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().split(",")
        return int(out[0]), int(out[1])
    except Exception:
        return -1, -1


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return -1


def stage(name):
    used, total = vram_mb()
    row = {"stage": name, "t_s": round(time.time() - T0, 1), "vram_used_mb": used, "vram_total_mb": total, "ram_mb": rss_mb()}
    report["stages"].append(row)
    print("[trial]", json.dumps(row), flush=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)


stage("before_start")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({
    "headless": True,
    "renderer": "RaytracedLighting",
    "width": W,
    "height": H,
    "enable_motion_bvh": True,  # the RTX lidar needs this to produce scans
    # Keep graphics memory down: smaller texture budget, no extra viewport work.
    "extra_args": [
        "--/rtx-transient/resourcemanager/texturestreaming/memoryBudget=0.3",
        "--/rtx/translucency/enabled=false",
        "--/rtx/reflections/enabled=false",
        "--/rtx/indirectDiffuse/enabled=false",
    ],
})
stage("app_started")

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt  # noqa: E402

stage_ = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage_, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage_, 1.0)
UsdGeom.Xform.Define(stage_, "/World")

rng = np.random.default_rng(7)


def add_label(prim, label):
    try:
        import omni.replicator.core as rep
        rep.functional.modify.semantics(prim, {"class": label}, mode="add")
    except Exception as e:  # labels are a nice-to-have for this trial
        report["errors"].append(f"label {label}: {e!r}")


def gray_material(path, rgb, rough):
    mat = UsdShade.Material.Define(stage_, path)
    sh = UsdShade.Shader.Define(stage_, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


# ---- ground: arena-sized (6.88 x 5.0 m) bumpy height grid at 2.5 cm ----
CELL = 0.025
nx, ny = int(6.88 / CELL) + 1, int(5.0 / CELL) + 1
xs, ys = np.arange(nx) * CELL, np.arange(ny) * CELL
X, Y = np.meshgrid(xs, ys, indexing="ij")
Z = np.zeros_like(X)
for wavelength, amp in ((2.5, 0.05), (0.9, 0.03), (0.3, 0.012), (0.08, 0.004)):
    for _ in range(4):
        a = rng.uniform(0, 2 * np.pi)
        Z += amp / 4 * np.sin(2 * np.pi * (X * np.cos(a) + Y * np.sin(a)) / wavelength + rng.uniform(0, 6.28))
# one lopsided pit (crater) and one straight trench
Z -= 0.20 * np.exp(-(((X - 3.6) / 0.35) ** 2 + ((Y - 3.2) / 0.25) ** 2))
Z -= 0.09 * ((np.abs(Y - 1.2) < 0.13) & (X > 1.0) & (X < 2.4))

pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
idx = np.arange(nx * ny).reshape(nx, ny)
quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1).reshape(-1, 4)
ground = UsdGeom.Mesh.Define(stage_, "/World/ground")
ground.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
ground.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, dtype=np.int32)))
ground.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.reshape(-1).astype(np.int32)))
ground.CreateSubdivisionSchemeAttr("none")
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(gray_material("/World/mat_soil", (0.23, 0.22, 0.21), 0.95))
add_label(ground.GetPrim(), "ground")


# ---- rocks: lumpy spheres, partly sunk into the ground ----
def lumpy_rock(path, centre, radius):
    n_lat, n_lon = 24, 36
    lat = np.linspace(0, np.pi, n_lat)
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    d = np.stack([np.sin(LA) * np.cos(LO), np.sin(LA) * np.sin(LO), np.cos(LA)], axis=-1)
    r = np.ones(LA.shape)
    for _ in range(10):
        k = rng.normal(size=3)
        k /= np.linalg.norm(k)
        r += rng.uniform(0.04, 0.16) * np.cos(rng.uniform(1.5, 4.0) * (d @ k) + rng.uniform(0, 6.28))
    p = d * (r * radius)[..., None] * np.array([1.0, rng.uniform(0.7, 1.0), rng.uniform(0.55, 0.8)]) + np.array(centre)
    vid = np.arange(n_lat * n_lon).reshape(n_lat, n_lon)
    q = np.stack([vid[:-1, :], np.roll(vid[:-1, :], -1, axis=1), np.roll(vid[1:, :], -1, axis=1), vid[1:, :]], axis=-1).reshape(-1, 4)
    m = UsdGeom.Mesh.Define(stage_, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.reshape(-1, 3).astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(q), 4, dtype=np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(q.reshape(-1).astype(np.int32)))
    m.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(rock_mat)
    add_label(m.GetPrim(), "rock")


rock_mat = gray_material("/World/mat_rock", (0.30, 0.29, 0.28), 0.8)
for i, (x, y, r) in enumerate([(2.6, 2.3, 0.18), (3.3, 1.4, 0.20), (4.4, 2.9, 0.16), (2.9, 3.6, 0.17), (5.2, 1.9, 0.19)]):
    lumpy_rock(f"/World/rock_{i}", (x, y, 0.04), r)

# ---- lights: dim overall light plus one strong angled light, like the arena lamps ----
dome = UsdLux.DomeLight.Define(stage_, "/World/dome")
dome.CreateIntensityAttr(250.0)
key = UsdLux.DistantLight.Define(stage_, "/World/key")
key.CreateIntensityAttr(2500.0)
key.CreateAngleAttr(2.0)
UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(55.0, 0.0, 30.0))
stage("scene_built")

# Robot pose: sitting in the start corner, looking down the arena (+x).
# Lidar mount from lance/config/actions/tf.json: 0.5156 m forward, 0.5691 m up,
# upside-down and tilted 20 degrees. For the trial the sensors sit upright and
# level at that height; the exact mount is a later detail.
SENSOR_POS = (0.9 + 0.5156, 2.4, 0.5691 + 0.10)

lidar_frames = []
# Real mount: upside-down (roll 180 deg) and nose-down 20 deg, as on the robot.
import math as _m
_c20, _s20 = _m.cos(0.349 / 2), _m.sin(0.349 / 2)
LIDAR_WXYZ = [0.0, _c20, 0.0, -_s20]
import omni.usd as _ou
stage_ref = _ou.get_context().get_stage()
cam_sensor = None

try:
    import omni.replicator.core as rep

    if not args.no_lidar:
        from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data
        from omni.replicator.core import Writer

        lidar = Lidar.create(
            path="/World/multiscan",
            config="SICK_multiScan100",
            variant={"Product": "multiScan136", "Profile": "Profile01_20Hz_0p125deg"},
            aux_output_level="BASIC",
            accumulate_outputs=True,
            positions=[list(SENSOR_POS)],
            orientations=[LIDAR_WXYZ],
        )
        # The built-in SICK model returns nothing until its "minimum reflectance"
        # cut-off is zeroed (found by trial and error on Isaac Sim 6.2). Its
        # housing model is hidden so it does not block the camera above it.
        _lp = stage_ref.GetPrimAtPath("/World/multiscan")
        for _c in _lp.GetAllChildren():
            if _c.GetTypeName() == "OmniLidar":
                _c.GetAttribute("omni:sensor:Core:minReflectance").Set(0.0)
            elif _c.GetName() == "Case":
                _c.SetActive(False)
        lidar_sensor = LidarSensor(lidar, annotators=[])

        class TrialLidarWriter(Writer):
            def __init__(self):
                self.data_structure = "renderProduct"
                self.annotators = [rep.annotators.get("GenericModelOutput")]

            def write(self, data):
                report["lidar_write_calls"] = report.get("lidar_write_calls", 0) + 1
                if "renderProducts" not in data:
                    report["lidar_write_keys"] = sorted(str(k) for k in data.keys())[:12]
                    return
                for _rp, rp_data in data["renderProducts"].items():
                    report["lidar_rp_keys"] = sorted(str(k) for k in rp_data.keys())[:12]
                    raw = rp_data.get("GenericModelOutput")
                    if isinstance(raw, dict):
                        raw = raw.get("data")
                    if "lidar_raw" not in report:
                        report["lidar_raw"] = f"{type(raw).__name__} shape={getattr(raw,'shape',None)} dtype={getattr(raw,'dtype',None)}"
                    try:
                        gmo = parse_generic_model_output_data(raw)
                        report["lidar_last_gmo"] = {k: str(getattr(gmo, k, None)) for k in ("magicNumber", "numElements", "frameId", "timestampNs", "elementsCoordsType", "modality", "outputType")}
                    except Exception as e:
                        report["errors"].append(f"gmo parse: {e!r}")
                        return
                    n = int(gmo.numElements)
                    if n > 0:
                        lidar_frames.append({
                            "coords": str(getattr(gmo, "elementsCoordsType", "?")),
                            "x": np.array(gmo.x[:n], dtype=np.float32),
                            "y": np.array(gmo.y[:n], dtype=np.float32),
                            "z": np.array(gmo.z[:n], dtype=np.float32),
                            "scalar": np.array(gmo.scalar[:n], dtype=np.float32),
                        })

        rep.WriterRegistry.register(TrialLidarWriter)
        lidar_sensor.attach_writer("TrialLidarWriter")
        stage("lidar_created")
except Exception as e:
    report["errors"].append(f"lidar setup: {e!r}")
    print("[trial] lidar setup failed:", repr(e), flush=True)

try:
    if not args.no_camera:
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

        # USD cameras look down their own -Z with +Y up. This turns that into
        # "look along world +x, 20 degrees down, world z up".
        import math

        pitch = math.radians(20.0)
        fwd = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
        up = np.array([math.sin(pitch), 0.0, math.cos(pitch)])
        right = np.cross(fwd, up)
        Rm = np.stack([right, up, -fwd], axis=1)  # columns = camera x, y, z in world
        m = Gf.Matrix3d(*[float(v) for v in Rm.T.reshape(-1)])
        q = m.ExtractRotation().GetQuat()
        wxyz = [q.GetReal(), *q.GetImaginary()]

        cam = RtxCamera("/World/camera", positions=[[SENSOR_POS[0], SENSOR_POS[1], SENSOR_POS[2] + 0.06]], orientations=[wxyz])
        cam.camera.set_focal_lengths(12.0)
        cam.camera.set_apertures(horizontal_apertures=36.0, vertical_apertures=20.25)
        cam.camera.set_clipping_ranges(0.05, 50.0)
        cam_sensor = CameraSensor(cam, resolution=(H, W), annotators=["rgb", "distance_to_camera", "normals", "semantic_segmentation"])
        stage("camera_created")
except Exception as e:
    report["errors"].append(f"camera setup: {e!r}")
    print("[trial] camera setup failed:", repr(e), flush=True)

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402

app_utils.play(commit=True)
stage("playing")

frame_times = []
peak = 0
for i in range(args.frames):
    t = time.time()
    app.update()
    frame_times.append(time.time() - t)
    if i % 20 == 19:
        used, _ = vram_mb()
        peak = max(peak, used)
        stage(f"frame_{i + 1}")

report["peak_vram_mb"] = peak
report["median_frame_s"] = float(np.median(frame_times[20:])) if len(frame_times) > 20 else None
report["lidar_scans"] = len(lidar_frames)

try:
    if lidar_frames:
        last = lidar_frames[-1]
        report["lidar_points_last_scan"] = int(len(last["x"]))
        report["lidar_coords"] = last["coords"]
        # spherical (azimuth deg, elevation deg, range m) -> sensor xyz -> world xyz
        az, el, rg = np.radians(last["x"]), np.radians(last["y"]), last["z"]
        ps = np.stack([rg * np.cos(el) * np.cos(az), rg * np.cos(el) * np.sin(az), rg * np.sin(el)], axis=1)
        w, qx, qy, qz = LIDAR_WXYZ
        Rw = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * w), 2 * (qx * qz + qy * w)],
                       [2 * (qx * qy + qz * w), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * w)],
                       [2 * (qx * qz - qy * w), 2 * (qy * qz + qx * w), 1 - 2 * (qx * qx + qy * qy)]])
        pw = ps @ Rw.T + np.array(SENSOR_POS)
        report["lidar_world_z_range"] = [float(pw[:, 2].min()), float(pw[:, 2].max())]
        report["lidar_range_m"] = [float(rg.min()), float(rg.max())]
        report["lidar_intensity_range"] = [float(last["scalar"].min()), float(last["scalar"].max())]
        np.savez_compressed(os.path.join(args.out, "lidar.npz"), world_xyz=pw.astype(np.float32), intensity=last["scalar"],
                            azimuth_deg=last["x"], elevation_deg=last["y"], range_m=last["z"])
        all_n = [len(f["x"]) for f in lidar_frames]
        report["lidar_points_per_scan_minmax"] = [int(min(all_n)), int(max(all_n))]
except Exception as e:
    report["errors"].append(f"lidar save: {e!r}")

try:
    if cam_sensor is not None:
        from PIL import Image

        def grab(name):
            data, _info = cam_sensor.get_data(name)
            return None if data is None else data.numpy()

        rgb = grab("rgb")
        if rgb is not None:
            Image.fromarray(rgb[..., :3].astype(np.uint8)).save(os.path.join(args.out, "rgb.png"))
            report["rgb_mean"] = float(rgb[..., :3].mean())
        nrm = grab("normals")
        if nrm is not None:
            Image.fromarray(((nrm[..., :3] * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)).save(os.path.join(args.out, "normals.png"))
        dep = grab("distance_to_camera")
        if dep is not None:
            np.save(os.path.join(args.out, "depth.npy"), dep)
        seg = grab("semantic_segmentation")
        if seg is not None:
            np.save(os.path.join(args.out, "seg.npy"), seg)
            report["seg_ids"] = [int(v) for v in np.unique(seg)[:20]]
except Exception as e:
    report["errors"].append(f"camera save: {e!r}")

stage("done")
print("[trial] REPORT", json.dumps({k: v for k, v in report.items() if k != "stages"}), flush=True)
app.close()
sys.exit(0)
