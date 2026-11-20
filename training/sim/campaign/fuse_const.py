"""Shared constants and small helpers (numpy only, so the driver can import them)."""
import numpy as np

#: lidar_link in base_link, from lance2/model.sdf (x y z roll pitch yaw).
LIDAR_IN_BASE = (0.5156, 0.0, 0.5691, 3.14159, 0.349066, 0.0)
#: Returns inside this box round the robot (base frame) are the robot itself.
SELF_BOX = ((-0.80, 1.15), (-0.50, 0.50), (-0.30, 0.95))


def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
