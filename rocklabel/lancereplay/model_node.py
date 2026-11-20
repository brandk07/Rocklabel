"""ROS node: run the map model(s) on cardinal-perception's live map.

Subscribes to ``/cardinal_perception/map_cloud`` (the whole KFC map, odom
frame), hands the newest map to ``model_worker.py`` (rocklabel venv, torch) at
most every ``period`` seconds, and publishes what each model says. Every model
is a *slot* (m1 .. m4) with its own topics, so Foxglove can show them side by
side:

  /rock_model/mN/cells     PointCloud2  every scored 2.5 cm cell at its surface
                                        height; fields ``prob`` (colour by it
                                        for confidence) and ``height`` (above
                                        the floor, levelled - colour by it for
                                        height)
  /rock_model/mN/rocks     PointCloud2  cells at or above ``threshold``
  /rock_model/mN/outlines  MarkerArray  rock outlines (the live view's code),
                                        their mean confidence, and the model's
                                        name above the robot
  /rock_model/mN/grid      OccupancyGrid  prob x 100, -1 where unobserved
  /rock_model/mN/summary   Float32MultiArray  [rocks, detections, max prob, ms]
  /rock_model/stats        DiagnosticArray    readouts for every slot + replay

Settings are ROS parameters on this node, so Foxglove's Parameters panel edits
them live: ``threshold``, ``period``, ``scoring`` (pause the model, keep the
replay going), ``outlines`` and the ``outline_*`` knobs. A display setting
re-reads the last scoring at once instead of waiting for the next map.

Runs under the ROS Python (rclpy), never the venv; started by ``run.sh``.
Nothing in the rocklabel package imports this module.
"""

from __future__ import annotations

import argparse
import array
import os
import subprocess
import sys
import threading
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import ColorRGBA, Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pipe_io import recv, send  # noqa: E402

DEFAULT_PY = os.path.join(HERE, "..", "..", ".venv", "bin", "python")
DEFAULT_CKPT = os.path.expanduser(
    "~/Documents/lanceDataSim/simdata/experiments/mapnet/final-deploy-vb+arena+sim67/final.pt")
MAX_SLOTS = 4
#: Outline colour per slot - the same in every Foxglove panel, so an overlay of
#: all models reads at a glance (orange, cyan, lime, magenta).
SLOT_RGB = [(1.0, 0.45, 0.0), (0.1, 0.8, 1.0), (0.55, 1.0, 0.2), (1.0, 0.3, 0.9)]

FIELDS = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
          for i, n in enumerate(("x", "y", "z", "prob", "height"))]

#: name: (default, description). The live view's outline defaults, except
#: min_points: these cells are 2.5 cm where the live view's are 5 cm, so the
#: same smallest rock is four times as many cells. Numbers are all floats so a
#: panel that sends 24 or 24.0 is accepted either way.
PARAMS = {
    "threshold": (0.5, "cells at or above this are detections (rocks topic, outlines)"),
    "period": (1.0, "seconds between model scorings (wall time)"),
    "scoring": (True, "run the model; off freezes the predictions, the replay goes on"),
    "outlines": (True, "group detections into rock outlines"),
    "outline_link_m": (0.15, "detections closer than this join one rock"),
    "outline_core_points": (4.0, "neighbours a detection needs to seed a rock"),
    "outline_min_points": (24.0, "smallest rock, in 2.5 cm cells (24 = 150 cm2)"),
    "outline_max_diameter_m": (0.8, "wider clumps are not rocks (0 = no limit)"),
    "outline_max_height_m": (0.5, "taller clumps are not rocks (0 = no limit)"),
    "outline_min_mean_prob": (0.0, "weaker clumps on average are dropped"),
    "outline_contour_m": (0.2, "longest edge the outline may span; larger = rounder"),
}
BOOL_PARAMS = ("scoring", "outlines")


def slot_name(spec: str) -> str:
    """A checkpoint's experiment folder is its name; averaged ones join with +."""
    names = []
    for p in spec.split(","):
        d = os.path.basename(os.path.dirname(p))
        names.append(d if os.path.basename(p) in ("final.pt", "best.pt", "model.pt")
                     else f"{d}/{os.path.basename(p)}")
    return " + ".join(names)


def fmt_time(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


class RockModelNode(Node):
    def __init__(self, args):
        super().__init__("rock_model",
                         parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.args = args
        self.slots = args.slot[:MAX_SLOTS]
        self.names = [slot_name(s) for s in self.slots]
        for name, (default, desc) in PARAMS.items():
            override = getattr(args, name, None)
            value = default if override is None else type(default)(override)
            self.declare_parameter(name, value, ParameterDescriptor(
                description=desc, dynamic_typing=name not in BOOL_PARAMS))
        self.add_on_set_parameters_callback(self._on_params)
        self.add_post_set_parameters_callback(self._after_params)

        cmd = [args.python, os.path.join(HERE, "model_worker.py"), *self.slots]
        if args.tta:
            cmd.append("--tta")
        self.worker = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.pubs = []
        for i in range(len(self.slots)):
            ns = f"/rock_model/m{i + 1}"
            self.pubs.append({
                "cells": self.create_publisher(PointCloud2, f"{ns}/cells", latched),
                "rocks": self.create_publisher(PointCloud2, f"{ns}/rocks", latched),
                "outlines": self.create_publisher(MarkerArray, f"{ns}/outlines", latched),
                "grid": self.create_publisher(OccupancyGrid, f"{ns}/grid", latched),
                "summary": self.create_publisher(Float32MultiArray, f"{ns}/summary", 10),
            })
        self.pub_stats = self.create_publisher(DiagnosticArray, "/rock_model/stats", 10)

        self._latest = None
        self._dirty = False          # a display setting changed: re-read the last scoring
        self._cv = threading.Condition()
        self.status = {"scorings": 0, "last": None, "maps": 0}
        self._clock_samples: list[tuple[float, float]] = []
        self.create_subscription(PointCloud2, args.map_topic, self._on_map,
                                 qos_profile_sensor_data)
        # Readouts tick on wall time: on sim time they would stop when paused.
        self.create_timer(1.0, self._publish_stats, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        for i, n in enumerate(self.names):
            self.get_logger().info(f"m{i + 1}: {n}")
        if len(args.slot) > MAX_SLOTS:
            self.get_logger().warning(f"only the first {MAX_SLOTS} models are shown")

    # -- parameters ---------------------------------------------------------
    def p(self, name):
        return self.get_parameter(name).value

    def _on_params(self, params) -> SetParametersResult:
        for prm in params:
            if prm.name not in PARAMS or prm.name in BOOL_PARAMS:
                continue
            v = prm.value
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                return SetParametersResult(successful=False,
                                           reason=f"{prm.name} must be a number >= 0")
            if prm.name == "threshold" and v > 1:
                return SetParametersResult(successful=False, reason="threshold is 0..1")
            if prm.name == "period" and v < 0.1:
                return SetParametersResult(successful=False, reason="period >= 0.1 s")
        return SetParametersResult(successful=True)

    def _after_params(self, params) -> None:
        if any(p.name in PARAMS and p.name not in ("period", "scoring") for p in params):
            with self._cv:
                self._dirty = True
                self._cv.notify()

    def _options(self) -> np.ndarray:
        return np.array([self.p("threshold"), self.p("outline_link_m"),
                         self.p("outline_core_points"), self.p("outline_min_points"),
                         self.p("outline_max_diameter_m"), self.p("outline_max_height_m"),
                         self.p("outline_min_mean_prob"), self.p("outline_contour_m"),
                         float(self.p("outlines"))], np.float64)

    # -- scoring ------------------------------------------------------------
    def _on_map(self, msg: PointCloud2) -> None:
        now = time.monotonic()
        sim = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._clock_samples = [s for s in self._clock_samples if now - s[0] < 10] + [(now, sim)]
        with self._cv:
            self.status["maps"] += 1
            self._latest = msg
            self._cv.notify()

    def _loop(self) -> None:
        last_score = 0.0
        header = None
        while rclpy.ok():
            due = False
            with self._cv:
                while rclpy.ok():
                    due = (self._latest is not None and self.p("scoring")
                           and time.monotonic() - last_score >= self.p("period"))
                    if due or (self._dirty and header is not None):
                        break
                    self._cv.wait(0.1)
                if not rclpy.ok():
                    return
                msg = None
                if due:
                    msg, self._latest = self._latest, None
                self._dirty = False
            if msg is not None:
                xyz = pc2.read_points_numpy(msg, field_names=("x", "y", "z")).astype(np.float32)
                if len(xyz) < 100:
                    continue
                header = msg.header
                last_score = time.monotonic()
            else:
                xyz = np.zeros((0, 3), np.float32)   # same map, new display settings
            try:
                reply = self._ask(xyz)
            except (EOFError, BrokenPipeError, ValueError):
                if rclpy.ok():
                    self.get_logger().error("model worker exited; see its messages above")
                return
            self._publish(header, *reply, rescored=msg is not None)

    def _ask(self, xyz):
        w = self.worker
        send(w.stdin, xyz)
        send(w.stdin, self._options())
        w.stdin.flush()
        head = recv(w.stdout)
        slot_ms = recv(w.stdout)
        valid = recv(w.stdout)
        q90 = recv(w.stdout)
        per = []
        for _ in range(int(head[8])):
            prob = recv(w.stdout).astype(np.float32)
            rest = [recv(w.stdout) for _ in range(4)]
            per.append((prob, *rest))
        return head, slot_ms, valid, q90, per

    # -- publishing ---------------------------------------------------------
    def _publish(self, header, head, slot_ms, valid, q90, per, rescored) -> None:
        x0, y0, cell, floor = head[:4]
        tilt = head[6:8]
        thr = self.p("threshold")
        rows, cols = np.nonzero(valid)
        xs = x0 + (cols + 0.5) * cell
        ys = y0 + (rows + 0.5) * cell
        z = q90[rows, cols]
        height = z - (xs * tilt[0] + ys * tilt[1]) - floor
        summaries = []
        for i, (prob, rings, lens, info, ostat) in enumerate(per):
            pub = self.pubs[i]
            p = prob[rows, cols]
            pts = np.c_[xs, ys, z, p, height].astype(np.float32)
            pub["cells"].publish(pc2.create_cloud(header, FIELDS, pts))
            det = p >= thr
            pub["rocks"].publish(pc2.create_cloud(header, FIELDS, pts[det]))
            pub["outlines"].publish(self._markers(i, header, rings, lens, info))
            pub["grid"].publish(self._grid(header, head, prob, valid))
            s = [float(len(lens)), float(det.sum()), float(p.max()) if len(p) else 0.0,
                 float(slot_ms[i])]
            pub["summary"].publish(Float32MultiArray(data=s))
            summaries.append((s, ostat))
        self.status["last"] = (head, summaries, float(len(rows)))
        if rescored:
            self.status["scorings"] += 1
            n = self.status["scorings"]
            if n % 10 == 1:
                self.get_logger().info(
                    f"scoring {n}: map {int(head[5])} pts -> {len(rows)} cells; rocks "
                    + ", ".join(f"m{i + 1} {int(s[0])}" for i, (s, _) in enumerate(summaries))
                    + f"; {head[4]:.0f} ms; floor {floor:+.3f} m")

    def _markers(self, i, header, rings, lens, info) -> MarkerArray:
        r, g, b = SLOT_RGB[i % len(SLOT_RGB)]
        out = MarkerArray()
        clear = Marker(action=Marker.DELETEALL)
        clear.header = header
        out.markers.append(clear)
        start = 0
        for k, n in enumerate(lens):
            ring = rings[start:start + int(n)]
            start += int(n)
            cx, cy, cz, pm, area, ztop = (float(v) for v in info[k])
            zz = ztop + 0.02
            m = Marker(ns="outline", id=k, type=Marker.LINE_STRIP, action=Marker.ADD)
            m.header = header
            m.pose.orientation.w = 1.0
            m.scale.x = 0.015
            m.color = ColorRGBA(r=r, g=g, b=b, a=1.0)
            m.points = [Point(x=float(x), y=float(y), z=zz) for x, y in ring]
            m.points.append(m.points[0])
            out.markers.append(m)
            t = Marker(ns="confidence", id=k, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            t.header = header
            t.pose.position = Point(x=cx, y=cy, z=zz + 0.08)
            t.pose.orientation.w = 1.0
            t.scale.z = 0.07
            t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.9)
            t.text = f"{pm:.2f}"
            out.markers.append(t)
        name = Marker(ns="name", id=0, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        name.header.frame_id = "base_link"
        name.header.stamp = header.stamp
        name.pose.position.z = 1.4 + 0.18 * i   # stacked when all models share a view
        name.pose.orientation.w = 1.0
        name.scale.z = 0.12
        name.color = ColorRGBA(r=r, g=g, b=b, a=1.0)
        name.text = f"m{i + 1}: {self.names[i]}"
        out.markers.append(name)
        return out

    @staticmethod
    def _grid(header, head, prob, valid) -> OccupancyGrid:
        x0, y0, cell, floor = head[:4]
        g = OccupancyGrid()
        g.header = header
        g.info.map_load_time = header.stamp
        g.info.resolution = float(cell)
        g.info.height, g.info.width = (int(v) for v in prob.shape)
        g.info.origin.position.x = float(x0)
        g.info.origin.position.y = float(y0)
        g.info.origin.position.z = float(floor)
        g.info.origin.orientation.w = 1.0
        occ = np.where(valid, np.clip(np.round(prob * 100), 0, 100), -1).astype(np.int8)
        g.data = array.array("b", occ.tobytes())
        return g

    def _publish_stats(self) -> None:
        msg = DiagnosticArray()
        msg.header.stamp = self.get_clock().now().to_msg()

        def kv(k, v):
            return KeyValue(key=k, value=str(v))

        # Replay: where in the recording, and how fast it is really going.
        rep = DiagnosticStatus(name="rock_model: replay", hardware_id="replay")
        sim = self.get_clock().now().nanoseconds * 1e-9
        speed = "-"
        if len(self._clock_samples) >= 2:
            (w0, s0), (w1, s1) = self._clock_samples[0], self._clock_samples[-1]
            if w1 - w0 > 1:
                speed = f"{(s1 - s0) / (w1 - w0):.2f}x"
        if self.args.bag_start and sim > 0:
            pos = sim - self.args.bag_start
            length = self.args.bag_end - self.args.bag_start
            rep.message = f"{fmt_time(pos)} / {fmt_time(length)}"
            rep.values.append(kv("position", rep.message))
            rep.values.append(kv("progress", f"{100 * pos / max(length, 1e-9):.0f}%"))
        rep.values += [kv("measured speed (last 10 s)", speed),
                       kv("maps received", self.status["maps"]),
                       kv("model scorings", self.status["scorings"]),
                       kv("scoring", "on" if self.p("scoring") else "PAUSED"),
                       kv("threshold", f"{self.p('threshold'):.2f}")]
        if not self.p("scoring"):
            rep.level = DiagnosticStatus.WARN
        msg.status.append(rep)
        last = self.status["last"]
        if last is not None:
            head, summaries, cells = last
            mp = DiagnosticStatus(name="rock_model: map", hardware_id="map",
                                  message=f"{int(head[5]):,} points")
            mp.values += [kv("map points", f"{int(head[5]):,}"),
                          kv("scored cells", f"{int(cells):,}"),
                          kv("floor z", f"{head[3]:+.3f} m"),
                          kv("tilt x/y", f"{np.degrees(np.arctan(head[6])):+.1f} / "
                                         f"{np.degrees(np.arctan(head[7])):+.1f} deg"),
                          kv("last pass", f"{head[4]:.0f} ms")]
            msg.status.append(mp)
            for i, (s, ostat) in enumerate(summaries):
                st = DiagnosticStatus(name=f"rock_model: m{i + 1}", hardware_id=f"m{i + 1}",
                                      message=f"{int(s[0])} rocks - {self.names[i]}")
                st.values += [kv("model", self.names[i]), kv("rocks", int(s[0])),
                              kv("detections", f"{int(s[1]):,}"),
                              kv("dropped as noise",
                                 f"{int(ostat[1]):,} in {int(ostat[2])} clumps"),
                              kv("max prob", f"{s[2]:.2f}"),
                              kv("model time", f"{s[3]:.0f} ms")]
                msg.status.append(st)
        self.pub_stats.publish(msg)

    def close(self) -> None:
        try:
            self.worker.stdin.close()
            self.worker.wait(timeout=3)
        except Exception:
            self.worker.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--slot", action="append", default=None, metavar="CKPT[,CKPT...]",
                    help="one model shown on its own (m1, m2, ...); comma-joined "
                         "checkpoints are averaged into one. Repeat to compare.")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--period", type=float, default=None,
                    help="seconds between scorings (wall time)")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--python", default=DEFAULT_PY, help="Python with torch for the worker")
    ap.add_argument("--map-topic", default="/cardinal_perception/map_cloud")
    ap.add_argument("--bag-start", type=float, default=0.0, help="recording start, seconds")
    ap.add_argument("--bag-end", type=float, default=0.0, help="recording end, seconds")
    args, ros_args = ap.parse_known_args()
    args.slot = args.slot or [DEFAULT_CKPT]
    rclpy.init(args=ros_args)
    node = RockModelNode(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # A signal shuts the context down under spin(); anything else is real.
        if rclpy.ok():
            raise
    finally:
        node.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
