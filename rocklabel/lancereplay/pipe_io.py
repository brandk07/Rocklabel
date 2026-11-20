"""Send numpy arrays over a pipe: one text line (dtype and shape), then the raw bytes.

Shared by ``model_node.py`` (ROS Python) and ``model_worker.py`` (rocklabel venv).
"""

from __future__ import annotations

import numpy as np


def send(fp, a: np.ndarray) -> None:
    a = np.ascontiguousarray(a)
    shape = ",".join(str(int(s)) for s in a.shape)
    fp.write(f"{a.dtype.str} {shape}\n".encode())
    fp.write(a.tobytes())


def recv(fp) -> np.ndarray:
    line = fp.readline()
    if not line:
        raise EOFError
    dt, shape = line.decode().split(" ")
    shape = tuple(int(s) for s in shape.strip().split(",") if s)
    dtype = np.dtype(dt)
    n = int(np.prod(shape)) * dtype.itemsize
    buf = bytearray()
    while len(buf) < n:
        chunk = fp.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return np.frombuffer(bytes(buf), dtype).reshape(shape)
