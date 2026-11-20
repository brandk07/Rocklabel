"""`fixpath`: rebuilding a jumpy onboard robot path from the IMU and encoders."""

import numpy as np
import pytest
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from mcap_ros2.writer import Writer
from scipy.spatial.transform import Rotation

import make_synthetic_mcap as synth
from rocklabel.config import load_config
from rocklabel.recording.fixpath import (
    PathInputs,
    _parse_tf,
    _patch_tf,
    blend_path,
    clean_counter,
    run_fixpath,
    sideways_share,
)
from rocklabel.recording.mcap_io import read_info
from rocklabel.recording.selfhits import SelfHitError

IMU_MSGDEF = f"""std_msgs/Header header
geometry_msgs/Quaternion orientation
float64[9] orientation_covariance
geometry_msgs/Vector3 angular_velocity
float64[9] angular_velocity_covariance
geometry_msgs/Vector3 linear_acceleration
float64[9] linear_acceleration_covariance
{synth._SEP}
{synth._HEADER_DEF}
{synth._SEP}
{synth._TIME_DEF}
{synth._SEP}
MSG: geometry_msgs/Quaternion
float64 x
float64 y
float64 z
float64 w
{synth._SEP}
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z"""

TRACK_MSGDEF = f"""std_msgs/Header header
float64 position
float64 velocity
{synth._SEP}
{synth._HEADER_DEF}
{synth._SEP}
{synth._TIME_DEF}"""

SCALE = 0.003           # metres per count used to fake the encoders


def _stamp(t):
    sec = int(t)
    return {"sec": sec, "nanosec": int(round((t - sec) * 1e9))}


def _jumpy_drive(n=400, hz=20.0, seed=0):
    """A robot driving straight along +x at 0.3 m/s, its onboard pose jittered
    sideways (what the Oct 3 runs look like), plus clean IMU and encoders."""
    rng = np.random.default_rng(seed)
    t = synth.T0_S + np.arange(n) / hz
    true_x = 0.3 * (t - t[0])
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3] = true_x + rng.normal(0, 0.05, n)
    T[:, 1, 3] = rng.normal(0, 0.15, n)                   # sideways jumps
    counts = true_x / SCALE
    return t, true_x, T, counts


# ------------------------------------------------------------------ pieces
def test_counter_resets_are_not_motion():
    t = np.arange(10) * 0.05
    pos = np.array([0, 5, 10, 15, -28000, -27995, -27990, -27985, -27980, -27975], float)
    out = clean_counter(np.c_[t, pos])
    assert np.allclose(np.diff(out[:, 1]), 5.0 * (np.diff(pos) != -28015))
    assert out[-1, 1] == pytest.approx(40.0)


def test_blend_removes_sideways_jumps_and_keeps_the_distance():
    t, true_x, T, counts = _jumpy_drive()
    inp = PathInputs(t, (t * 1e9).astype(np.int64), T, imu_t=t, imu_yaw=np.zeros(len(t)),
                     left=np.c_[t, counts], right=np.c_[t, counts])
    new = blend_path(inp, scale_m=SCALE, blend_s=2.0)
    assert sideways_share(t, T) > 0.3                  # the input is a mess...
    assert sideways_share(t, new) < 0.1                # ...the output drives forward
    assert np.std(new[:, 1, 3]) < 0.3 * np.std(T[:, 1, 3])
    assert np.abs(new[:, 0, 3] - true_x).max() < 0.1
    # height, roll and pitch are the onboard ones, untouched
    assert np.allclose(new[:, 2, 3], T[:, 2, 3])


def test_blend_needs_both_encoders():
    t, _x, T, counts = _jumpy_drive(n=20)
    inp = PathInputs(t, (t * 1e9).astype(np.int64), T, left=np.c_[t, counts])
    with pytest.raises(SelfHitError, match="encoder"):
        blend_path(inp)


# ------------------------------------------------------------- whole files
@pytest.fixture
def robot_recording(tmp_path):
    """Synthetic scene + jumpy onboard /tf + IMU + both track encoders."""
    path = tmp_path / "robot.mcap"
    t, _x, T, counts = _jumpy_drive(n=120, hz=20.0)
    rng = np.random.default_rng(1)
    with open(path, "wb") as f:
        w = Writer(f)
        tf = w.register_msgdef("tf2_msgs/msg/TFMessage", synth.TFMESSAGE_MSGDEF)
        pc = w.register_msgdef("sensor_msgs/msg/PointCloud2", synth.POINTCLOUD2_MSGDEF)
        imu = w.register_msgdef("sensor_msgs/msg/Imu", IMU_MSGDEF)
        trk = w.register_msgdef("phoenix_ros_driver/msg/TalonInfo", TRACK_MSGDEF)
        ns = int(t[0] * 1e9)
        w.write_message("/tf_static", tf, synth.make_tf_msg(
            "base_link", "lidar_link", t[0], synth.LIDAR_TRANSLATION, synth.LIDAR_QUAT_XYZW),
            log_time=ns, publish_time=ns)
        q_lidar = Rotation.identity() * Rotation.from_quat(synth.LIDAR_QUAT_XYZW)
        for i, ti in enumerate(t):
            ns = int(ti * 1e9)
            w.write_message("/tf", tf, synth.make_tf_msg(
                "odom", "base_link", ti, T[i, :3, 3], [0, 0, 0, 1]), log_time=ns, publish_time=ns)
            qx, qy, qz, qw = q_lidar.as_quat()
            w.write_message("/multiscan/imu", imu, {
                "header": {"stamp": _stamp(ti), "frame_id": "lidar_link"},
                "orientation": {"x": qx, "y": qy, "z": qz, "w": qw},
                "orientation_covariance": [0.0] * 9,
                "angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                "angular_velocity_covariance": [0.0] * 9,
                "linear_acceleration": {"x": 0.0, "y": 0.0, "z": 9.8},
                "linear_acceleration_covariance": [0.0] * 9}, log_time=ns, publish_time=ns)
            for topic in ("/lance/track_left/info", "/lance/track_right/info"):
                w.write_message(topic, trk, {"header": {"stamp": _stamp(ti), "frame_id": ""},
                                             "position": float(counts[i]), "velocity": 0.0},
                                log_time=ns, publish_time=ns)
            if i % 2 == 0 and 0 < i < len(t) - 1:
                world, inten = synth.sample_scene(rng, T[i, 0, 3])
                T_ol = T[i] @ synth.T_base_lidar()
                inv = np.linalg.inv(T_ol)
                w.write_message("/multiscan/lidar_scan", pc, synth.make_pointcloud2_msg(
                    world @ inv[:3, :3].T + inv[:3, 3], inten, ti),
                    log_time=ns, publish_time=ns)
        w.finish()
    return str(path), t, T


def _poses(path):
    out = []
    with open(path, "rb") as fh:
        for _s, _c, _m, msg in make_reader(fh, decoder_factories=[DecoderFactory()]).\
                iter_decoded_messages(topics=["/tf"]):
            tr = msg.transforms[0].transform.translation
            out.append([tr.x, tr.y, tr.z])
    return np.array(out)


def test_run_fixpath_rewrites_only_the_robot_pose(robot_recording, tmp_path):
    src, t, T = robot_recording
    out = str(tmp_path / "fixed.mcap")
    run_fixpath(src, out, load_config(None), scale_m=SCALE)

    before, after = read_info(src), read_info(out)
    assert after.topics.keys() == before.topics.keys()
    for topic in before.topics:
        assert after.message_count(topic) == before.message_count(topic)

    old, new = _poses(src), _poses(out)
    assert len(old) == len(new) == len(T)
    assert np.std(new[:, 1]) < 0.3 * np.std(old[:, 1])   # jumps gone
    assert np.allclose(new[:, 2], old[:, 2])              # height kept

    # every message that is not /tf is byte-identical
    def payloads(path):
        with open(path, "rb") as fh:
            return [(c.topic, m.data) for _s, c, m in make_reader(fh).iter_messages()
                    if c.topic != "/tf"]
    assert payloads(src) == payloads(out)


def test_patch_round_trips_through_a_real_decoder(robot_recording):
    src, _t, _T = robot_recording
    with open(src, "rb") as fh:
        _s, _c, m = next(make_reader(fh).iter_messages(topics=["/tf"]))
    (entry,) = _parse_tf(m.data)
    assert (entry.parent, entry.child) == ("odom", "base_link")
    want = np.eye(4)
    want[:3, :3] = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    want[:3, 3] = [1.0, 2.0, 3.0]
    patched = _patch_tf(m.data, entry, want)
    from rocklabel.recording.fixpath import _parse_tf as again
    assert again(patched)[0].stamp_ns == entry.stamp_ns
    import struct
    vals = struct.unpack_from("<7d", patched, entry.offset)
    assert np.allclose(vals[:3], [1, 2, 3])
    assert np.allclose(Rotation.from_quat(vals[3:]).as_matrix(), want[:3, :3])


def test_run_fixpath_never_touches_the_input(robot_recording, tmp_path):
    src, _t, _T = robot_recording
    before = open(src, "rb").read()
    run_fixpath(src, str(tmp_path / "out.mcap"), load_config(None))
    assert open(src, "rb").read() == before


def test_run_fixpath_refuses_to_overwrite_the_input(robot_recording):
    src, _t, _T = robot_recording
    with pytest.raises(SelfHitError, match="must differ"):
        run_fixpath(src, src, load_config(None))


def test_fixpath_output_still_generates_a_dataset(robot_recording, tmp_path):
    from rocklabel.dataset.generate import run_generate

    src, _t, _T = robot_recording
    out = str(tmp_path / "fixed.mcap")
    labels = str(tmp_path / "fixed.labels.json")
    synth.write_matching_labels(labels, mcap_name="fixed.mcap")
    cfg = load_config(None)
    run_fixpath(src, out, cfg)
    entry = run_generate(out, labels, str(tmp_path / "ds"), cfg)
    assert entry["frames_kept"] > 0
