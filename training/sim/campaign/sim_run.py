#!/usr/bin/env python3
"""One simulated run: random arena -> Gazebo -> scripted robot -> raw recording.

    source ~/Documents/lanceDataSim/install/setup.bash
    python3 sim_run.py --seed 7 --scenario drive --duration 150           # headless
    python3 sim_run.py --seed 7 --scenario mine  --duration 240 --gui     # watch it

Scenarios
  drive  the robot wanders the arena between random points; terrain untouched
         except for its track marks.
  mine   the robot drives to the excavation zone, lowers the trencher and digs
         a trench, carries the soil to the berm zone and dumps it, then wanders
         so the lidar sees the trench and the pile from several sides. Repeats
         while time allows.

Writes <out>/<scenario>-s<seed>/:
  env/...          the generated arena (terrain.json, heightfield.f32, world.sdf)
  dump/z_*.f32     the ground surface every few seconds (changes while mining)
  raw.npz          every lidar scan (lidar frame, mm) and the true robot pose
  run.json         arena settings, events (dig / dump times), outcome

Uses only numpy and ROS, so it runs under the system Python.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# arena settings, sampled per run
# --------------------------------------------------------------------------- #
def sample_overrides(rng: np.random.Generator, dump_dir: str, dump_period: float) -> dict:
    """Generator settings for one arena.

    Ranges are set from the real scans, widened so no single site is copied:
      rocks    court 11-29 cm wide / 7-18 cm tall; competition 27-66 cm wide /
               15-60 cm tall. Each arena draws a window inside 12-70 cm.
      craters  court 45-59 cm wide, 11-13 cm deep; competition 68 cm, ~13 cm.
               (Sam's defaults were 30-50 cm wide and 10-30 cm deep.)
      ground   court clear-ground roughness 1.1-1.4 cm; the competition arena
               rolls by +-5 to 10 cm over half a metre to a metre, far more
               than Sam's default surface, so the larger bumps are turned up.
    """
    r_lo = float(rng.uniform(0.12, 0.45))
    r_hi = r_lo + float(rng.uniform(0.08, 0.25))
    aspect = float(rng.uniform(0.45, 1.0))
    h_lo = float(np.clip(aspect * r_lo * 0.8, 0.06, 0.45))
    h_hi = float(np.clip(aspect * r_hi * 1.1, h_lo + 0.03, 0.60))
    c_lo = float(rng.uniform(0.35, 0.55))
    c_hi = min(c_lo + float(rng.uniform(0.05, 0.25)), 0.80)
    d_lo = float(rng.uniform(0.06, 0.12))
    d_hi = d_lo + float(rng.uniform(0.03, 0.10))
    n = lambda lo, hi: [int(k := rng.integers(lo, hi + 1)), int(k)]  # noqa: E731
    return {
        "surface": {
            "amplitude": float(rng.uniform(0.03, 0.09)),
            "wavelength": float(rng.uniform(0.8, 2.5)),
            "persistence": float(rng.uniform(0.45, 0.8)),
            "roughness_amplitude": float(rng.uniform(0.002, 0.012)),
            "roughness_wavelength": float(rng.uniform(0.06, 0.25)),
        },
        "loose_patches": {"count": int(rng.integers(2, 7)),
                          "zones": ["excavation", "obstacle"],
                          "radius": [0.3, 0.8], "depth": [0.04, 0.15]},
        "craters": {"diameter": [c_lo, c_hi], "depth": [d_lo, d_hi],
                    "rim_height": [0.05, 0.35], "rim_width": float(rng.uniform(0.2, 0.45))},
        "rocks": {"diameter": [r_lo, r_hi], "height": [h_lo, h_hi],
                  "embed": [0.05, 0.45], "lumpiness": float(rng.uniform(0.05, 0.25))},
        "obstacles": {"obstacle": {"craters": n(1, 4), "rocks": n(1, 5)},
                      "excavation": {"craters": n(0, 1), "rocks": n(0, 2)}},
        "spread": {"max_empty_ratio": 1.0, "min_obstacles": 3},
        "traversal": {"min_reachable_fraction": 0.85, "max_attempts": 400},
        # Tiles that cast shadows crash the Gazebo window when they are swapped
        # (known issue in csm-sim's notes); the lidar does not use shadows.
        "terrain_cast_shadows": False,
        "deformation": {"state_dump": {"period": dump_period, "dir": dump_dir}},
    }


def make_arena(seed: int, out_dir: str, dump_period: float, rough_level=None, crowd=False):
    """``rough_level``: None = Sam's smooth surface; 0-1 = add worked-over
    ground (see rough.py); "random" = draw a level per arena."""
    from csm_sim.terrain import ROBOT_FOOTPRINTS, generate_terrain
    import rough
    rng = np.random.default_rng(seed)
    last = None
    if crowd:
        import crowd as crowd_mod
        if int(crowd) >= 4:
            # Fourth variant: the second variant's rocks (their size matches the
            # real ones), plus rocks against walls and tall flat-topped boxes.
            crowd_mod.install(p_cluster=0.6, p_block=0.25, companions=3, p_wall=0.4,
                              p_crate=0.6)
            crowd_mod.install_craters()
        elif int(crowd) >= 3:
            # Third variant: as the second, with rocks sized like the real ones
            # (wide and low) and sometimes a rock against a wall.
            crowd_mod.install(p_cluster=0.5, p_block=0.2, companions=2, reshape=True,
                              p_wall=0.4)
            crowd_mod.install_craters()
        elif int(crowd) >= 2:
            # Second arena variant: bigger clusters, more blocks, irregular craters.
            crowd_mod.install(p_cluster=0.6, p_block=0.25, companions=3)
            crowd_mod.install_craters()
        else:
            crowd_mod.install()
    for attempt in range(25):
        ov = sample_overrides(rng, os.path.join(out_dir, "dump"), dump_period)
        if crowd:
            # More rocks, and (crowd.py) clusters and blocks, as in the real arena.
            k = int(rng.integers(2, 7))
            ov["obstacles"]["obstacle"]["rocks"] = [k, k]
            ov["crowd"] = int(crowd)
            if int(crowd) >= 2:
                # The real crater is about 70 cm to 1 m across.
                lo = float(rng.uniform(0.35, 0.7))
                ov["craters"]["diameter"] = [lo, min(lo + float(rng.uniform(0.05, 0.3)), 1.0)]
        if rough_level is not None:
            level = (float(rng.uniform(0.25, 1.0)) if rough_level == "random"
                     else float(rng.uniform(1.0, 1.6)) if rough_level == "random-high"
                     else float(rng.uniform(0.25, 1.6)) if rough_level == "random-wide"
                     else float(rough_level))
            rough.install(level)
            ov["rough_level"] = level
            # Mounds are steep but low: the robot climbs them, so do not let the
            # generator's slope limit wall them off.
            ov["traversal"]["max_slope_deg"] = 89.0
        try:
            res = generate_terrain("ksc", ROBOT_FOOTPRINTS["lance2"], overrides=ov,
                                   seed=seed * 100 + attempt,
                                   output_root=os.path.join(out_dir, "env"),
                                   reuse=False, keep=1000, log=lambda *_a: None)
            if crowd and int(crowd) >= 2:
                env = os.path.dirname(res.world_path)
                n = len(json.load(open(os.path.join(env, "terrain.json")))["craters"])
                json.dump(crowd_mod.CRATER_OUTLINES[-n:] if n else [],
                          open(os.path.join(env, "crater_outlines.json"), "w"))
            if rough_level is not None:
                env = os.path.dirname(res.world_path)
                json.dump(rough.FEATURES, open(os.path.join(env, "features.json"), "w"))
                # The tall mounds must leave a way from the start to the berm
                # and most of the arena, or the robot cannot do its job.
                meta = json.load(open(os.path.join(env, "terrain.json")))
                meta["features"] = list(rough.FEATURES)
                plan = Planner(meta)
                plan.flood(res.spawn[0], res.spawn[1])
                b = meta["zones"]["berm"]
                near_berm = ((plan.X > b[0]) & (plan.X < b[2]) & (plan.Y > b[3] + 0.5)
                             & (plan.Y < b[3] + 1.3) & plan.reach & plan.roomy)
                if not near_berm.any() or plan.reach.sum() < 0.7 * (~plan.blocked).sum() \
                        or not plan.reach[plan.cell(res.spawn[0], res.spawn[1])]:
                    last = "tall mounds block the way to the berm"
                    shutil.rmtree(env, ignore_errors=True)
                    continue
            return res, ov
        except Exception as e:  # too crowded to route through: draw again
            last = e
    raise RuntimeError(f"no valid arena for seed {seed}: {last}")


# --------------------------------------------------------------------------- #
# planning on the known arena
# --------------------------------------------------------------------------- #
class Planner:
    RES = 0.05

    def __init__(self, meta: dict, inflate: float = 0.47, roomy: float = 0.78):
        """``inflate`` = how close the robot centre may pass an obstacle (its
        half width plus a margin). ``roomy`` = how far it must be to turn on
        the spot (its corners swing 0.69 m out); routes prefer roomy ground and
        every place the robot stops to turn is chosen from it."""
        b = meta["bounds"]
        self.x0, self.y0 = b[0], b[1]
        self.nx = int(round((b[2] - b[0]) / self.RES))
        self.ny = int(round((b[3] - b[1]) / self.RES))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.RES
        ys = self.y0 + (np.arange(self.ny) + 0.5) * self.RES
        X, Y = np.meshgrid(xs, ys)
        clear = np.minimum.reduce([X - b[0], b[2] - X, Y - b[1], b[3] - Y])
        for r in meta.get("fixed_obstacles", []):
            dx = np.maximum(np.maximum(r[0] - X, X - r[2]), 0.0)
            dy = np.maximum(np.maximum(r[1] - Y, Y - r[3]), 0.0)
            clear = np.minimum(clear, np.hypot(dx, dy) - 0.12)
        for r in meta["rocks"]:
            clear = np.minimum(clear, np.hypot(X - r["x"], Y - r["y"]) - r["radius"])
        for c in meta["craters"]:
            clear = np.minimum(clear, np.hypot(X - c["x"], Y - c["y"]) - c["diameter"] / 2 + 0.1)
        for f in meta.get("features", []):
            if f["kind"] in ("mound", "ridge") and f["height"] > 0.055:
                rad = min(f["radius"], 0.35) - 0.15
                clear = np.minimum(clear, np.hypot(X - f["x"], Y - f["y"]) - rad)
        self.X, self.Y, self.clear = X, Y, clear
        self.inflate, self.roomy_m = inflate, roomy
        self.reach = np.zeros_like(clear, bool)
        self.soft = np.zeros_like(clear, bool)
        self._update()

    def _update(self):
        self.blocked = self.clear < self.inflate
        self.roomy = (self.clear >= self.roomy_m) & ~self.soft
        self.cost = 1.0 + 6.0 * np.clip((self.roomy_m - self.clear)
                                        / (self.roomy_m - self.inflate), 0.0, 1.0) \
            + 12.0 * self.soft

    def add_soft(self, x, y, radius):
        """Ground to stay off unless there is no other way (a trench: fine to
        cross square-on, bad to drive along or turn on)."""
        self.soft |= np.hypot(self.X - x, self.Y - y) < radius
        self._update()

    def add_obstacle(self, x, y, radius, robot_xy=None):
        """Something the robot made (a dump pile, a trench): keep off it from
        now on, and work out again what can still be reached."""
        self.clear = np.minimum(self.clear, np.hypot(self.X - x, self.Y - y) - radius)
        self._update()
        if robot_xy is not None:
            self.reach = np.zeros_like(self.blocked)
            self.flood(*robot_xy)

    def cell(self, x, y):
        return (int(np.clip((y - self.y0) / self.RES, 0, self.ny - 1)),
                int(np.clip((x - self.x0) / self.RES, 0, self.nx - 1)))

    def nearest_free(self, x, y, roomy=False):
        ok = self.reach if self.reach.any() else ~self.blocked
        if roomy and (ok & self.roomy).any():
            ok = ok & self.roomy
        d = np.where(ok, np.hypot(self.X - x, self.Y - y), np.inf)
        j, i = np.unravel_index(np.argmin(d), d.shape)
        return int(j), int(i)

    def _fill(self, start):
        seen = np.zeros_like(self.blocked)
        stack = [start]
        seen[start] = True
        while stack:
            j, i = stack.pop()
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = j + dj, i + di
                if 0 <= a < self.ny and 0 <= b < self.nx and not seen[a, b] \
                        and not self.blocked[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        return seen

    def flood(self, x, y):
        """Reachable ground = the largest connected open area. (Starting from
        the robot alone can pick a small pocket when it stands somewhere it
        would not plan to be, such as just behind its own trench.)"""
        left, best = ~self.blocked, np.zeros_like(self.blocked)
        d = np.hypot(self.X - x, self.Y - y)
        while left.any() and best.sum() < left.sum():
            j, i = np.unravel_index(np.argmin(np.where(left, d, np.inf)), d.shape)
            part = self._fill((int(j), int(i)))
            if part.sum() > best.sum():
                best = part
            left &= ~part
        self.reach = best

    def free_at(self, x, y):
        j, i = self.cell(x, y)
        return bool(self.reach[j, i])

    def random_goal(self, rng, rect=None):
        jj, ii = np.nonzero(self.reach & self.roomy)
        if not len(jj):
            jj, ii = np.nonzero(self.reach)
        if rect is not None:
            x, y = self.X[jj, ii], self.Y[jj, ii]
            ok = (x > rect[0]) & (x < rect[2]) & (y > rect[1]) & (y < rect[3])
            if ok.any():
                jj, ii = jj[ok], ii[ok]
        k = rng.integers(len(jj))
        return float(self.X[jj[k], ii[k]]), float(self.Y[jj[k], ii[k]])

    def path(self, x, y, gx, gy):
        s, g = self.nearest_free(x, y), self.nearest_free(gx, gy, roomy=True)
        dist, prev, pq = {s: 0.0}, {}, [(0.0, 0.0, s)]
        while pq:
            _f, d, u = heapq.heappop(pq)
            if u == g:
                break
            if d > dist.get(u, np.inf):
                continue
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                v = (u[0] + dj, u[1] + di)
                if not (0 <= v[0] < self.ny and 0 <= v[1] < self.nx) or self.blocked[v]:
                    continue
                nd = d + math.hypot(dj, di) * self.cost[v]
                if nd < dist.get(v, np.inf):
                    dist[v], prev[v] = nd, u
                    h = math.hypot(v[0] - g[0], v[1] - g[1])
                    heapq.heappush(pq, (nd + h, nd, v))
        if g not in prev and g != s:
            return [(float(self.X[g]), float(self.Y[g]))]
        pts, u = [], g
        while u != s:
            pts.append((float(self.X[u]), float(self.Y[u])))
            u = prev[u]
        return pts[::-1] or [(gx, gy)]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# --------------------------------------------------------------------------- #
# the robot script + recorder
# --------------------------------------------------------------------------- #
def run_robot(meta, scenario, duration, seed, out_dir, log, viz=False):
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState, PointCloud2
    from std_msgs.msg import Float64
    from tf2_msgs.msg import TFMessage

    rng = np.random.default_rng(seed + 1000)
    plan = Planner(meta)
    rclpy.init()
    node = Node("simdata_driver")
    st = {"pose": None, "t": None, "hopper": 0.0, "dug": 0.0, "dumped": 0.0}
    scan_t, scan_n, pts, pose_t, poses = [], [], [], [], []

    def on_tf(msg):
        for tr in msg.transforms:
            if tr.child_frame_id == "gz_base_link":
                t = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
                p, q = tr.transform.translation, tr.transform.rotation
                st["pose"], st["t"] = (p.x, p.y, p.z, q.x, q.y, q.z, q.w), t
                pose_t.append(t)
                poses.append(st["pose"])

    def on_scan(msg):
        if st["t"] is None:
            return
        off = {f.name: f.offset for f in msg.fields}
        raw = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
        xyz = np.stack([raw[:, off[k]:off[k] + 4].copy().view(np.float32)[:, 0]
                        for k in ("x", "y", "z")], 1)
        r = np.linalg.norm(xyz, axis=1)
        xyz = xyz[np.isfinite(r) & (r > 0.15) & (r < 8.0)]
        scan_t.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        scan_n.append(len(xyz))
        pts.append(np.round(xyz * 1000).astype(np.int16))
        if viz:
            try:
                viz_add(xyz)
            except Exception as e:      # the live view must never break a recording
                log("live map skipped:", repr(e))

    def on_joint(msg):
        if "hopper_joint" in msg.name:
            st["hopper"] = msg.position[msg.name.index("hopper_joint")]

    node.create_subscription(TFMessage, "/tf", on_tf, 200)
    node.create_subscription(PointCloud2, "/gz_lidar_points", on_scan, qos_profile_sensor_data)
    node.create_subscription(JointState, "/joint_states", on_joint, 10)
    node.create_subscription(Float64, "/gz_trencher_dug_volume",
                             lambda m: st.__setitem__("dug", m.data), 10)
    node.create_subscription(Float64, "/gz_hopper_dumped_mass",
                             lambda m: st.__setitem__("dumped", m.data), 10)
    if viz:
        # Live picture for Foxglove: the ground as the lidar has seen it so far,
        # one point per 3 cm cell at the latest height measured there.
        from sensor_msgs.msg import PointField
        import fuse_const as fc
        R_bl, t_bl = fc.rot(*fc.LIDAR_IN_BASE[3:]), np.array(fc.LIDAR_IN_BASE[:3])
        gx0, gy0, gres, gw, gh = -1.0, -1.0, 0.03, 300, 234
        grid = np.full((gh, gw), np.nan, np.float32)
        pub_map = node.create_publisher(PointCloud2, "/sim/lidar_map", 2)

        def viz_add(xyz):
            pb = xyz.astype(np.float64) @ R_bl.T + t_bl
            own = np.ones(len(pb), bool)
            for a, (lo, hi) in enumerate(fc.SELF_BOX):
                own &= (pb[:, a] > lo) & (pb[:, a] < hi)
            pb = pb[~own & (np.hypot(pb[:, 0], pb[:, 1]) <= 3.5)]
            pw = pb @ fc.quat_R(st["pose"][3:]).T + np.array(st["pose"][:3])
            i = ((pw[:, 0] - gx0) / gres).astype(int)
            j = ((pw[:, 1] - gy0) / gres).astype(int)
            ok = (i >= 0) & (i < gw) & (j >= 0) & (j < gh) & (pw[:, 2] < 0.8)
            grid[j[ok], i[ok]] = pw[ok, 2]

        def viz_publish():
            j, i = np.nonzero(np.isfinite(grid))
            if not len(j) or st["t"] is None:
                return
            p = np.stack([gx0 + (i + 0.5) * gres, gy0 + (j + 0.5) * gres, grid[j, i]], 1)
            m = PointCloud2()
            m.header.frame_id = "gz_map"
            m.header.stamp.sec = int(st["t"])
            m.header.stamp.nanosec = int((st["t"] % 1) * 1e9)
            m.height, m.width, m.point_step = 1, len(p), 12
            m.row_step, m.is_dense, m.is_bigendian = 12 * len(p), True, False
            m.fields = [PointField(name=n, offset=4 * k, datatype=7, count=1)
                        for k, n in enumerate("xyz")]
            m.data = p.astype(np.float32).tobytes()
            pub_map.publish(m)

        node.create_timer(1.0, viz_publish)
    pub_cmd = node.create_publisher(Twist, "/cmd_vel", 10)
    pub_hop = node.create_publisher(Float64, "/dump_cmd_vel", 10)
    pub_tr = node.create_publisher(Float64, "/trencher_vel", 10)
    pub_belt = node.create_publisher(Float64, "/hopper_belt_vel", 10)

    def spin(dt=0.05):
        end = time.monotonic() + dt
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=max(end - time.monotonic(), 0.001))

    def xyyaw():
        x, y, _z, qx, qy, qz, qw = st["pose"]
        return x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))

    def cmd(v=0.0, w=0.0, hop=None, trench=0.0, belt=0.0):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        pub_cmd.publish(m)
        if hop is not None:
            pub_hop.publish(Float64(data=float(hop)))
        pub_tr.publish(Float64(data=float(trench)))
        pub_belt.publish(Float64(data=float(belt)))

    t_wait = time.monotonic()
    while st["pose"] is None or not scan_t:
        spin(0.1)
        if time.monotonic() - t_wait > 90:
            raise RuntimeError("no pose or lidar from the simulator after 90 s")
    t_start = st["t"]
    now = lambda: st["t"] - t_start  # noqa: E731
    events = []
    plan.flood(*xyyaw()[:2])
    log(f"robot up at {xyyaw()[0]:.2f}, {xyyaw()[1]:.2f}; "
        f"{int(plan.reach.sum())} reachable cells")

    def hold(seconds, **kw):
        end = now() + seconds
        while now() < end and now() < duration:
            cmd(**kw)
            spin()

    def turn_to(yaw, **kw):
        t_end = now() + 15
        while now() < t_end and now() < duration:
            e = wrap(yaw - xyyaw()[2])
            if abs(e) < 0.08:
                break
            cmd(w=float(np.clip(2.0 * e, -0.9, 0.9)), **kw)
            spin()

    def drive_to(gx, gy, speed, reverse=False, tol=0.12, timeout=90.0, **kw):
        x, y, _ = xyyaw()
        path = plan.path(x, y, gx, gy)
        if math.hypot(path[-1][0] - gx, path[-1][1] - gy) > 0.6:
            return False                      # nowhere near the goal is reachable
        gx, gy = path[-1]
        t_end, k = now() + timeout, 0
        mark_t, mark_xy, mark_yaw = now(), (x, y), xyyaw()[2]
        while now() < t_end and now() < duration:
            x, y, yaw = xyyaw()
            if math.hypot(gx - x, gy - y) < tol:
                return True
            while k < len(path) - 1 and math.hypot(path[k][0] - x, path[k][1] - y) < 0.35:
                k += 1
            head = yaw + math.pi if reverse else yaw
            e = wrap(math.atan2(path[k][1] - y, path[k][0] - x) - head)
            if abs(e) > 0.9:
                v, w = 0.0, math.copysign(0.8, e)
            else:
                v, w = speed * math.cos(e), float(np.clip(1.8 * e, -1.0, 1.0))
            cmd(v=-v if reverse else v, w=w, **kw)
            spin()
            if now() - mark_t > 6.0:
                if math.hypot(x - mark_xy[0], y - mark_xy[1]) < 0.05 \
                        and abs(wrap(yaw - mark_yaw)) < 0.3:
                    events.append({"t": now(), "what": "stuck", "x": x, "y": y})
                    log(f"  stuck at {x:.2f}, {y:.2f}; backing off")
                    hold(2.0, v=0.25 if reverse else -0.25, **kw)
                    hold(1.0, w=float(rng.choice([-0.8, 0.8])), **kw)
                    return False
                mark_t, mark_xy, mark_yaw = now(), (x, y), yaw
        return False

    def wander(until):
        while now() < min(until, duration):
            gx, gy = plan.random_goal(rng)
            drive_to(gx, gy, float(rng.uniform(0.15, 0.45)), reverse=rng.random() < 0.25)
            if rng.random() < 0.3:
                hold(float(rng.uniform(0.5, 2.0)))

    def dig_site():
        z = meta["zones"]["excavation"]
        rx, ry, _ = xyyaw()
        found = []
        for _ in range(400):
            x, y = plan.random_goal(rng, z)
            yaw = float(rng.uniform(-math.pi, math.pi))
            length = float(rng.uniform(0.6, 1.3))
            ok = all(plan.free_at(x + s * math.cos(yaw), y + s * math.sin(yaw))
                     for s in np.arange(-0.8, length + 0.3, 0.1))
            ok &= x + length * math.cos(yaw) < z[2] and not (x < 2.0 and y < 2.0)
            if ok:
                found.append((math.hypot(x - rx, y - ry), x, y, yaw, length))
                if len(found) >= 6:
                    break
        return min(found)[1:] if found else None

    def mine_cycle():
        site = dig_site()
        if site is None:
            return wander(now() + 20)
        x, y, yaw, length = site
        log(f"t={now():.0f}s  driving to dig site at {x:.2f}, {y:.2f}")
        for _try in range(3):
            if drive_to(x, y, 0.3):
                break
        else:
            return
        turn_to(yaw)
        log(f"t={now():.0f}s  lowering trencher, digging {length:.1f} m")
        t_dig0, p0 = now(), xyyaw()
        t_end = now() + 4.0
        while now() < t_end and st["hopper"] < 0.165:
            cmd(hop=0.4, trench=80.0)
            spin()
        end = now() + length / 0.05
        while now() < end and now() < duration:
            e = wrap(yaw - xyyaw()[2])
            cmd(v=0.05, w=float(np.clip(1.5 * e, -0.3, 0.3)), hop=0.1, trench=80.0, belt=10.0)
            spin()
        hold(1.0, trench=80.0, hop=0.0)
        t_end = now() + 4.0
        while now() < t_end and st["hopper"] > -0.165:
            cmd(hop=-0.4)
            spin()
        cmd(hop=0.0)
        # Back straight out along the trench (tracks either side of it) until
        # the whole robot is behind where the trench starts, then turn.
        end = now() + 25.0
        while now() < end and now() < duration:
            cx, cy, cyaw = xyyaw()
            along = (cx - p0[0]) * math.cos(yaw) + (cy - p0[1]) * math.sin(yaw)
            if along < -0.7:
                break
            cmd(v=-0.2, w=float(np.clip(1.5 * wrap(yaw - cyaw), -0.3, 0.3)))
            spin()
        # A track that drops into a trench is stuck: keep off it where possible.
        for d in np.arange(0.35, length + 0.75, 0.15):
            plan.add_soft(p0[0] + d * math.cos(yaw), p0[1] + d * math.sin(yaw), 0.55)
        events.append({"t0": t_dig0, "t1": now(), "what": "dig", "from": p0[:2],
                       "yaw": yaw, "length": length, "dug_l": st["dug"]})
        log(f"t={now():.0f}s  trencher raised; {st['dug']:.1f} L dug so far; driving to berm")
        b = meta["zones"]["berm"]
        # Stop just north of the berm, somewhere with room to turn.
        band = ((plan.X > b[0]) & (plan.X < b[2]) & (plan.Y > b[3] + 0.5)
                & (plan.Y < b[3] + 1.3) & plan.reach)
        pick = band & plan.roomy if (band & plan.roomy).any() else band
        if not pick.any():
            log(f"t={now():.0f}s  no way to the berm; keeping the load")
            return wander(now() + 20)
        jj, ii = np.nonzero(pick)
        k = int(rng.integers(len(jj)))
        bx, by = float(plan.X[jj[k], ii[k]]), float(plan.Y[jj[k], ii[k]])
        if any(drive_to(bx, by, 0.35, tol=0.2) for _try in range(4)):
            turn_to(math.pi / 2)
            log(f"t={now():.0f}s  backing up to the berm and dumping")
            hold(3.0, v=-0.15)
            t0 = now()
            hold(8.0, belt=45.0)
            events.append({"t0": t0, "t1": now(), "what": "dump", "at": xyyaw()[:2],
                           "dumped_kg": st["dumped"]})
            log(f"t={now():.0f}s  dumped; {st['dumped']:.1f} kg on the berm so far")
            hold(2.0, v=0.2)
            px, py, pyaw = xyyaw()      # the pile is behind the robot: keep off it
            plan.add_obstacle(px - 1.0 * math.cos(pyaw), py - 1.0 * math.sin(pyaw), 0.3,
                              robot_xy=(px, py))
        wander(now() + float(rng.uniform(25, 45)))

    try:
        if scenario == "drive":
            wander(duration)
        else:
            while now() < duration - 30:
                mine_cycle()
            wander(duration)
        hold(0.5)
    finally:
        cmd(hop=0.0)
        n = np.array(scan_n, np.int64)
        np.savez_compressed(
            os.path.join(out_dir, "raw.npz"),
            scan_t=np.array(scan_t) - t_start, scan_ptr=np.r_[0, np.cumsum(n)],
            pts_mm=np.concatenate(pts) if pts else np.zeros((0, 3), np.int16),
            pose_t=np.array(pose_t) - t_start, pose=np.array(poses, np.float64))
        node.destroy_node()
        rclpy.shutdown()
    return {"events": events, "scans": len(scan_t), "sim_seconds": now(),
            "dug_l": st["dug"], "dumped_kg": st["dumped"], "t_start": t_start}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--scenario", choices=("drive", "mine"), default="drive")
    ap.add_argument("--duration", type=float, default=150.0, help="simulated seconds")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--gui", action="store_true", help="open the Gazebo window")
    ap.add_argument("--dump-period", type=float, default=3.0)
    ap.add_argument("--foxglove", action="store_true",
                    help="serve the live topics to Foxglove on ws://localhost:8766")
    ap.add_argument("--port", type=int, default=8766, help="Foxglove port")
    ap.add_argument("--rough", default=None,
                    help="worked-over ground: a level from 0 to 1, or 'random'")
    ap.add_argument("--crowd", type=int, nargs="?", const=1, default=0,
                    help="more rocks, some in touching clusters, some blocky (crowd.py); "
                         "2 = bigger clusters, more blocks and irregular rimless craters; "
                         "3 = as 2 with wider, lower rocks and rocks by walls; "
                         "4 = as 2 with rocks by walls and tall flat-topped boxes")
    ap.add_argument("--domain", type=int, default=77,
                    help="ROS domain and Gazebo partition, so two runs do not mix")
    a = ap.parse_args()
    os.environ["ROS_DOMAIN_ID"] = str(a.domain)
    os.environ["GZ_PARTITION"] = f"simdata{a.domain}"

    from ament_index_python.packages import get_package_share_directory
    out_dir = os.path.join(os.path.abspath(a.out), f"{a.scenario}-s{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    log = lambda *m: print(*m, flush=True)  # noqa: E731
    level = None if a.rough is None else (a.rough if a.rough.startswith("random")
                                          else float(a.rough))
    res, overrides = make_arena(a.seed, out_dir, a.dump_period, level, a.crowd)
    meta = json.load(open(os.path.join(os.path.dirname(res.world_path), "terrain.json")))
    world = open(res.world_path).read()      # no shadows anywhere: same crash, belt and braces
    open(res.world_path, "w").write(world.replace("<cast_shadows>true</cast_shadows>",
                                                  "<cast_shadows>false</cast_shadows>"))
    fpath = os.path.join(os.path.dirname(res.world_path), "features.json")
    meta["features"] = json.load(open(fpath)) if os.path.exists(fpath) else []
    kinds = [f["kind"] for f in meta["features"]]
    log(f"arena: {len(meta['rocks'])} rocks, {len(meta['craters'])} craters"
        + (f", rough level {overrides['rough_level']:.2f}: "
           + ", ".join(f"{kinds.count(k)} {k}s" for k in ("mound", "ridge", "rut", "scrape"))
           + f", {kinds.count('clods')} clod patches" if kinds else "")
        + f" -> {res.world_path}")

    share = get_package_share_directory("csm_sim")
    gz_assets = os.path.join(share, "assets", "gz")
    sx, sy, sz, syaw = res.spawn
    logf = open(os.path.join(out_dir, "sim.log"), "w")
    procs = []

    def start(cmd):
        procs.append(subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                      start_new_session=True))

    start(["gz", "sim", "-r", "-s", "-v", "2", res.world_path])
    start(["ros2", "run", "ros_gz_sim", "create", "-file",
           os.path.join(gz_assets, "lance2", "model.sdf"),
           "-x", str(sx), "-y", str(sy), "-z", str(sz), "-Y", str(syaw)])
    start(["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-p",
           f"config_file:={os.path.join(gz_assets, 'ros_gz_bridge_config.yaml')}"])
    if a.gui:
        start(["gz", "sim", "-g"])
    if a.foxglove:
        import fuse_const
        x, y, z, rr, pp, yy = fuse_const.LIDAR_IN_BASE
        start(["ros2", "run", "tf2_ros", "static_transform_publisher", "--x", str(x), "--y", str(y),
               "--z", str(z), "--roll", str(rr), "--pitch", str(pp), "--yaw", str(yy),
               "--frame-id", "gz_base_link", "--child-frame-id", "lidar_link"])
        start(["ros2", "run", "foxglove_bridge", "foxglove_bridge", "--ros-args",
               "-p", f"port:={a.port}", "-p", "use_sim_time:=true"])
    outcome, code = {}, 0
    try:
        outcome = run_robot(meta, a.scenario, a.duration, a.seed, out_dir, log,
                            viz=a.foxglove)
        log(f"done: {outcome['scans']} scans over {outcome['sim_seconds']:.0f} s")
    except Exception as e:
        outcome, code = {"error": repr(e)}, 1
        log("FAILED:", repr(e))
    finally:
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        time.sleep(3)
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        json.dump({"seed": a.seed, "scenario": a.scenario, "duration": a.duration,
                   "env": os.path.dirname(res.world_path), "overrides": overrides,
                   **outcome}, open(os.path.join(out_dir, "run.json"), "w"), indent=1)
    return code


if __name__ == "__main__":
    sys.exit(main())
