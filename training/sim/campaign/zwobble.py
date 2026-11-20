"""How much does a recording's height wobble over time?

    python zwobble.py KSC2|LANCE|path/to/cloud.npz

For every scan: the median of (return height - the finished map's median
height in that 5 cm cell), over flat-ground cells. A perfect pose gives 0 for
every scan; pose drift up and down shows as a slow wander, a misplaced scan
as a spike. Prints the spread, how long the wander lasts, and the jumps, and
saves the series to experiments/look/zwobble-<name>.npy for the simulator's
noise settings.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
p = {"LANCE": os.path.expanduser("~/Documents/Rocklabel/rocklabel/training/caches/mapnet-v1/clouds/LANCE.npz")}.get(
    name, name if name.endswith(".npz") else f"{HERE}/data-real/{name}.npz")
z = np.load(p)
xyz, scan, st, floor = z["xyz"][::2], z["scan"][::2], z["scan_t"], float(z["floor_z"])
ok = np.abs(xyz[:, 2] - floor) < 0.25
xyz, scan = xyz[ok], scan[ok]
c = 0.05
ix = np.floor((xyz[:, 0] - xyz[:, 0].min()) / c).astype(np.int64); iy = np.floor((xyz[:, 1] - xyz[:, 1].min()) / c).astype(np.int64)
key = iy * (ix.max() + 1) + ix
o = np.lexsort((xyz[:, 2], key)); ks = key[o]
start = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1]; cnt = np.diff(np.r_[start, len(ks)])
med = xyz[o[start + cnt // 2], 2]
q10 = xyz[o[start + cnt // 10], 2]; q90 = xyz[o[start + (cnt * 9) // 10], 2]
flat = (cnt >= 40) & (q90 - q10 < 0.08)                 # well seen, no rock in it
inv = np.empty(len(ks), np.int64); inv[o] = np.repeat(np.arange(len(start)), cnt)
res = xyz[:, 2] - med[inv]
use = flat[inv]
res, sc = res[use], scan[use]
o2 = np.lexsort((res, sc)); s2 = sc[o2]
st2 = np.r_[0, np.flatnonzero(s2[1:] != s2[:-1]) + 1]; c2 = np.diff(np.r_[st2, len(s2)])
per = np.full(len(st), np.nan); good = c2 >= 100
per[s2[st2][good]] = res[o2[st2 + c2 // 2]][good]
v = per[np.isfinite(per)]; tt = st[np.isfinite(per)]
print(f"{name}: {len(v)} scans measured")
print(f"  height offset of a scan against the finished map: spread (std) {v.std()*100:.1f} cm, 5-95% {np.percentile(v,5)*100:+.1f} .. {np.percentile(v,95)*100:+.1f} cm, worst {np.abs(v).max()*100:.1f} cm")
sm = np.convolve(v, np.ones(200) / 200, "same")       # 10 s running mean
print(f"  slow part (10 s average): spread {sm.std()*100:.1f} cm;  fast part (scan to scan): spread {(v - sm).std()*100:.1f} cm")
d = np.abs(np.diff(v))
print(f"  scans that step more than 2 cm from the one before: {(d > 0.02).mean()*100:.2f}%  (more than 5 cm: {(d > 0.05).mean()*100:.2f}%)")
for lag_s in (1, 5, 20, 60):
    k = int(lag_s / 0.05); a, b = v[:-k] - v.mean(), v[k:] - v.mean()
    print(f"  likeness of the offset {lag_s:>2d} s apart (1 = same): {float((a*b).mean()/v.var()):.2f}")
# Tilt of each scan against the finished map: fit  offset = a*dx + b*dy + c  over the
# scan's flat-ground returns (dx, dy = position relative to the robot). A pose whose roll
# or pitch is off by 1 degree lifts ground 1 m away by 1.7 cm and ground 4 m away by 7 cm.
B = z["bases"]
dxy = (xyz[use][:, :2] - B[sc][:, :2]).astype(np.float64)
near = (np.abs(dxy) < 5).all(1)
dx, dy, r, k = dxy[near, 0], dxy[near, 1], res[near].astype(np.float64), sc[near]
n = len(st)
S = lambda w: np.bincount(k, w, n)
A = np.stack([np.stack([S(dx*dx), S(dx*dy), S(dx)], -1), np.stack([S(dx*dy), S(dy*dy), S(dy)], -1),
              np.stack([S(dx), S(dy), S(np.ones_like(dx))], -1)], -2)
rhs = np.stack([S(dx*r), S(dy*r), S(r)], -1)
okk = (S(np.ones_like(dx)) >= 300) & (np.linalg.det(A) > 1e-3)
sol = np.linalg.solve(A[okk] + 1e-9 * np.eye(3), rhs[okk][..., None])[..., 0]
tilt = np.degrees(np.arctan(np.hypot(sol[:, 0], sol[:, 1]))); tk = st[okk]
print(f"  tilt of a scan against the finished map ({len(tilt)} scans): median {np.median(tilt):.2f} deg, 90% under {np.percentile(tilt,90):.2f}, 99% under {np.percentile(tilt,99):.2f}, worst {tilt.max():.2f} deg")
print(f"  share of scans tilted more than 1 deg: {(tilt>1).mean()*100:.1f}%   more than 2 deg: {(tilt>2).mean()*100:.1f}%")
big = tk[tilt > 1.5]
if len(big):
    secs = np.unique(np.floor(big / 5) * 5).astype(int)
    print(f"  5-second stretches holding a scan tilted over 1.5 deg: {len(secs)} of {int(st[-1] // 5)}; first ones at {secs[:30].tolist()} s")
# How long does a tilt error last? Runs of consecutive measured scans over 1 degree.
hi = np.r_[False, tilt > 1.0, False]; edges = np.flatnonzero(hi[1:] != hi[:-1]); runs = edges[1::2] - edges[::2]
if len(runs):
    print(f"  stretches of scans tilted over 1 deg: {len(runs)}; length median {np.median(runs)*0.05:.2f} s, longest {runs.max()*0.05:.1f} s; "
          f"share of tilted scans that sit in a stretch of 0.5 s or more: {runs[runs >= 10].sum() / runs.sum() * 100:.0f}%")
np.save(f"{HERE}/experiments/look/ztilt-{os.path.basename(name).replace('.npz','')}.npy", np.c_[tk, tilt, sol])
os.makedirs(f"{HERE}/experiments/look", exist_ok=True)
np.save(f"{HERE}/experiments/look/zwobble-{os.path.basename(name).replace('.npz','')}.npy", np.c_[tt, v])
