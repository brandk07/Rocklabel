"""Turn a finished replay (see replay.py) into pictures and one page to look at.

    ~/isaacsim-trial/env/bin/python gallery.py RUN_DIR

Writes RUN_DIR/isaac/gallery/index.html. Open it in a browser; it needs no
server. Everything on the page is made from files already on disk:

  RUN_DIR/raw.npz            Gazebo's own lidar and the robot path
  RUN_DIR/isaac/             what replay.py recorded (lidar, pictures, stills)
  RUN_DIR/isaac-angular/     optional second set of close-ups, sharp-edged rocks
  data-real/KSC2.npz         the real competition run, for comparison
"""

from __future__ import annotations

import glob
import html
import json
import math
import os
import shutil
import sys

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "..", "data-real", "KSC2.npz")
SHOTS_DIR = os.path.expanduser("~/Pictures/Screenshots")
REAL_SHOTS = ["Screenshot From 2026-12-12 13-00-08.png", "Screenshot From 2026-12-12 12-59-55.png"]
LIDAR_IN_BASE = (0.5156, 0.0, 0.5691, math.pi, 0.349066, 0.0)
SELF_BOX = ((-0.80, 1.15), (-0.50, 0.50), (-0.30, 0.95))
TURBO = (colormaps["turbo"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
BG = (17, 18, 20)


def font(size, bold=False):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), size)
    except OSError:
        return ImageFont.load_default()


def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


R_BL, T_BL = rot(*LIDAR_IN_BASE[3:]), np.array(LIDAR_IN_BASE[:3])


class Lidar:
    """A raw.npz: scans in the lidar's frame plus the robot path."""

    def __init__(self, path):
        z = np.load(path)
        self.scan_t, self.ptr, self.pts = z["scan_t"], z["scan_ptr"], z["pts_mm"]
        self.pose_t, self.pose = z["pose_t"], z["pose"]
        self.intensity = z["intensity"] if "intensity" in z.files else None

    def base(self, i, drop_self=True):
        """Scan ``i`` in the robot's frame (x forward, y left, z up)."""
        p = self.pts[self.ptr[i]:self.ptr[i + 1]].astype(np.float64) / 1000.0
        pb = p @ R_BL.T + T_BL
        if drop_self:
            own = np.ones(len(pb), bool)
            for a, (lo, hi) in enumerate(SELF_BOX):
                own &= (pb[:, a] > lo) & (pb[:, a] < hi)
            pb = pb[~own]
        return pb

    def world(self, i, max_range=None):
        pb = self.base(i)
        if max_range:
            pb = pb[np.hypot(pb[:, 0], pb[:, 1]) <= max_range]
        k = int(np.clip(np.searchsorted(self.pose_t, self.scan_t[i]), 0, len(self.pose_t) - 1))
        return pb @ quat_R(self.pose[k, 3:]).T + self.pose[k, :3]

    def nearest(self, t):
        return int(np.clip(np.searchsorted(self.scan_t, t), 0, len(self.scan_t) - 1))


def draw_scan(pb, size=(480, 480), span=5.2, title="", sub="", zlim=(-0.22, 0.30)):
    """One scan seen from above, robot at the bottom centre looking up the picture."""
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = BG
    scale = h / span
    u = (w / 2 - pb[:, 1] * scale).astype(int)
    v = (h - 30 - pb[:, 0] * scale).astype(int)
    c = TURBO[np.clip((pb[:, 2] - zlim[0]) / (zlim[1] - zlim[0]) * 255, 0, 255).astype(int)]
    for du in (0, 1):
        for dv in (0, 1):
            ok = (u + du >= 0) & (u + du < w) & (v + dv >= 0) & (v + dv < h)
            img[v[ok] + dv, u[ok] + du] = c[ok]
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    rx, ry = w / 2, h - 30
    d.polygon([(rx - 0.36 * scale, ry + 0.49 * scale), (rx + 0.36 * scale, ry + 0.49 * scale),
               (rx + 0.36 * scale, ry - 0.59 * scale), (rx - 0.36 * scale, ry - 0.59 * scale)], outline=(120, 124, 130))
    for m in (1, 2, 3, 4):
        d.arc([rx - m * scale, ry - m * scale, rx + m * scale, ry + m * scale], 180, 360, fill=(48, 50, 55))
        d.text((rx + m * scale + 3, ry - 12), f"{m} m", fill=(110, 114, 120), font=font(11))
    if title:
        d.text((10, 8), title, fill=(236, 238, 240), font=font(15, True))
    if sub:
        d.text((10, 29), sub, fill=(160, 165, 172), font=font(12))
    return im


def height_map(xyz, x0, y0, nx, ny, cell=0.025):
    """Mean height per cell and hit count, from points in a flat frame."""
    i = ((xyz[:, 0] - x0) / cell).astype(np.int64)
    j = ((xyz[:, 1] - y0) / cell).astype(np.int64)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    flat = j[ok] * nx + i[ok]
    n = np.bincount(flat, minlength=nx * ny).astype(np.float64)
    s = np.bincount(flat, weights=xyz[ok, 2], minlength=nx * ny)
    z = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return z.reshape(ny, nx), n.reshape(ny, nx)


def shade_map(z, n, cell=0.025, zlim=(-0.22, 0.30), min_hits=2):
    """Colour by height, shaded so bumps and holes read as shapes."""
    seen = n >= min_hits
    zf = np.where(seen, z, np.nanmedian(z[seen]) if seen.any() else 0.0)
    gy, gx = np.gradient(zf, cell)
    lit = np.clip((gx * 0.5 - gy * 0.5 + 1.0) / np.sqrt(gx * gx + gy * gy + 1.0) / 1.0, 0.25, 1.35)
    rgb = TURBO[np.clip((zf - zlim[0]) / (zlim[1] - zlim[0]) * 255, 0, 255).astype(int)].astype(np.float32)
    rgb = np.clip(rgb * lit[:, :, None], 0, 255).astype(np.uint8)
    rgb[~seen] = BG
    return Image.fromarray(rgb[::-1])


def titled(im, title, sub=""):
    im = im.convert("RGB")
    out = Image.new("RGB", (im.width, im.height + 46), BG)
    out.paste(im, (0, 46))
    d = ImageDraw.Draw(out)
    d.text((8, 5), title, fill=(236, 238, 240), font=font(16, True))
    if sub:
        d.text((8, 26), sub, fill=(160, 165, 172), font=font(12))
    return out


def side_by_side(ims, gap=10):
    h = max(i.height for i in ims)
    ims = [i if i.height == h else i.resize((int(i.width * h / i.height), h), Image.LANCZOS) for i in ims]
    out = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), h), BG)
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width + gap
    return out


def main(run):
    run = os.path.abspath(run)
    iso = os.path.join(run, "isaac")
    out = os.path.join(iso, "gallery")
    for sub in ("", "lidar", "img"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    rj = json.load(open(os.path.join(iso, "replay.json")))
    info = json.load(open(os.path.join(run, "run.json")))
    meta = json.load(open(os.path.join(glob.glob(os.path.join(run, "env", "*"))[0], "terrain.json")))
    gz, isa = Lidar(os.path.join(run, "raw.npz")), Lidar(os.path.join(iso, "raw.npz"))
    facts = {"scans": len(isa.scan_t), "isaac_pts": float(np.diff(isa.ptr).mean()), "gazebo_pts": float(np.diff(gz.ptr).mean()),
             "wall_min": rj["wall_s"] / 60.0, "gpu_mb": rj.get("peak_gpu_mb", 0), "run_s": rj["t1"] - rj["t0"],
             "rocks": len(meta.get("rocks", [])), "craters": len(meta.get("craters", [])),
             "digs": sum(e["what"] == "dig" for e in info.get("events", []))}

    try:      # typical graphics memory over the run, read from the replay's own progress lines
        import re
        used = [int(m) for m in re.findall(r"gpu (\d+) MB", open(os.path.join(iso, "replay.log")).read())]
        if used:
            facts["gpu_mb"] = float(np.median(used))
    except OSError:
        pass

    # ---- lidar frame for every saved camera picture: Isaac on the left, Gazebo on the right
    frames = rj["cam_frames"]
    for fr in frames:
        dst = os.path.join(out, "lidar", fr["file"])
        if os.path.exists(dst):
            continue
        a = draw_scan(isa.base(isa.nearest(fr["t"])), title="Isaac Sim lidar", sub="real SICK beam pattern")
        b = draw_scan(gz.base(gz.nearest(fr["t"])), title="Gazebo lidar", sub="even grid of beams")
        side_by_side([a, b], gap=4).save(dst, quality=86)
    print("lidar frames", len(frames), flush=True)

    # ---- one scan: real robot, Isaac, Gazebo -------------------------------------
    t_pick = None
    for ev in info.get("events", []):
        if ev["what"] == "dump":
            t_pick = ev["t0"] - 14.0      # driving across the obstacle zone, features ahead
            break
    t_pick = 45.0 if t_pick is None else t_pick
    facts["t_pick"] = t_pick
    panels = []
    crop = lambda pb: pb[(pb[:, 2] > -0.35) & (pb[:, 2] < 0.60)]  # noqa: E731  the band the real file was saved with
    real_note = ""
    if os.path.exists(REAL):
        rz = np.load(REAL, allow_pickle=True)
        scan_of, xyz = rz["scan"], rz["xyz"]
        starts = np.searchsorted(scan_of, np.arange(len(rz["scan_t"]) + 1))
        k = int(len(rz["scan_t"]) * 0.30)
        counts = np.diff(starts)
        k = int(k + np.argmax(counts[k:k + 400]))
        p = xyz[starts[k]:starts[k + 1]].astype(np.float64)
        base, org = rz["bases"][k].astype(np.float64), rz["origins"][k].astype(np.float64)
        hd = (org - base)[:2]
        hd /= np.linalg.norm(hd)
        rel = p - base
        pb = np.stack([rel[:, 0] * hd[0] + rel[:, 1] * hd[1], -rel[:, 0] * hd[1] + rel[:, 1] * hd[0], rel[:, 2]], 1)
        pb[:, 2] -= np.median(pb[:, 2])
        panels.append(draw_scan(pb, size=(560, 560), title="Real robot, competition run 2",
                                sub=f"{len(pb)} points (robot's own body removed)"))
        facts["real_pts"] = float(np.median(counts))
        real_note = "real"
    for name, src, sub in (("Isaac Sim", isa, "SICK multiScan136 model"), ("Gazebo", gz, "even grid, 360 x 14 beams")):
        pb = crop(src.base(src.nearest(t_pick)))
        pb = pb.copy()
        pb[:, 2] -= np.median(pb[:, 2])
        panels.append(draw_scan(pb, size=(560, 560), title=f"{name}, same instant of the sim run", sub=f"{len(pb)} points near the ground - {sub}"))
    side_by_side(panels).save(os.path.join(out, "img", "one_scan.jpg"), quality=90)

    # ---- everything the lidar saw over the run, laid flat -------------------------
    hf = meta["heightfield"]
    x0, y0, nx, ny = hf["x0"], hf["y0"], hf["nx"], hf["ny"]
    maps = []
    for name, src in (("Isaac Sim lidar", isa), ("Gazebo lidar", gz)):
        pts = np.concatenate([src.world(i, 3.5) for i in range(0, len(src.scan_t), 2)])
        pts = pts[(pts[:, 2] > -0.5) & (pts[:, 2] < 0.6)]
        z, n = height_map(pts, x0, y0, nx, ny)
        im = shade_map(z, n).resize((nx * 3, ny * 3), Image.NEAREST)
        maps.append(titled(im, f"{name}: the whole sim run", "returns within 3.5 m of the robot, 2.5 cm cells"))
        facts[f"{name.split()[0].lower()}_map_cells"] = int((n >= 2).sum())
    side_by_side(maps).save(os.path.join(out, "img", "map_sim.jpg"), quality=90)
    if real_note:
        b = rz["bases"]
        d = np.linalg.norm(xyz[::3, :2] - b[scan_of[::3], :2], axis=1)
        pts = xyz[::3][d <= 3.5].astype(np.float64)
        ang = -math.atan2(*(np.array(json.load(open(REAL.replace(".npz", ".arena.json")))["vertices"][1])
                            - np.array(json.load(open(REAL.replace(".npz", ".arena.json")))["vertices"][0]))[::-1])
        c, s = math.cos(ang), math.sin(ang)
        pts = np.stack([pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c, pts[:, 2] - float(rz["floor_z"])], 1)
        lo = np.percentile(pts[:, :2], 0.5, axis=0)
        hi = np.percentile(pts[:, :2], 99.5, axis=0)
        rnx, rny = int((hi[0] - lo[0]) / 0.025) + 1, int((hi[1] - lo[1]) / 0.025) + 1
        z, n = height_map(pts, lo[0], lo[1], rnx, rny)
        im = shade_map(z, n, min_hits=3)
        if im.height > im.width:
            im = im.transpose(Image.ROTATE_90)      # lay it long-side across, like the sim maps
        im = im.resize((im.width * 3, im.height * 3), Image.NEAREST)
        titled(im, "Real lidar: competition run 2, whole run", "same drawing, same colours - what the sim map should look like").save(
            os.path.join(out, "img", "map_real.jpg"), quality=90)

    # ---- camera stills: colour, surface direction, distance, labels -----------------
    stills = []
    borrowed = None       # label numbering from the second pass, if this one did not save its own
    for f2 in sorted(glob.glob(os.path.join(run, "isaac-angular", "stills", "*.npz"))):
        z2 = np.load(f2, allow_pickle=True)
        if "seg_labels" in z2.files and len(str(z2["seg_labels"])) > 4:
            borrowed = str(z2["seg_labels"])
            break
    for st in rj["stills"]:
        z = np.load(os.path.join(iso, "stills", st["tag"] + ".npz"), allow_pickle=True)
        rgb = Image.open(os.path.join(iso, "stills", st["tag"] + "_rgb.png")).convert("RGB")
        dep = np.asarray(z["depth"], np.float32).squeeze()
        dep = np.where(np.isfinite(dep), dep, 0)
        dimg = Image.fromarray(TURBO[np.clip((1 - np.clip(dep, 0.3, 7.0) / 7.0) * 255, 0, 255).astype(int)])
        tiles = [titled(rgb, "Colour", f"t = {st['t']:.0f} s"), titled(dimg, "Distance", "red = near, blue = far (0.3 to 7 m)")]
        if z["normals"].dtype != object:
            nrm = np.asarray(z["normals"], np.float32)
            tiles.append(titled(Image.fromarray(((nrm * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)), "Surface direction",
                                "which way each bit of surface faces"))
        if z["seg"].dtype != object:
            seg = np.asarray(z["seg"]).squeeze()
            pal = np.array([[30, 30, 34], [70, 70, 76], [176, 160, 132], [222, 76, 60], [86, 150, 214], [150, 150, 158], [240, 200, 80]], np.uint8)
            note = "one colour per kind of thing: ground, rock, wall, robot"
            said = str(z["seg_labels"]) if "seg_labels" in z.files else borrowed
            if said:                            # which number is which kind of thing
                kinds = {"ground": (176, 160, 132), "rock": (222, 76, 60), "wall": (86, 150, 214), "robot": (240, 200, 80)}
                names = json.loads(said)
                pal = np.full((max(int(k) for k in names) + 1 if names else 1, 3), 34, np.uint8)
                for k, v in names.items():
                    pal[int(k)] = kinds.get(str(v.get("class", "")) if isinstance(v, dict) else str(v), (34, 34, 38))
                note = "sand = ground, red = rock, blue = wall, yellow = robot"
            tiles.append(titled(Image.fromarray(pal[np.clip(seg, 0, len(pal) - 1)]), "Labels", note))
        tiles = [t.resize((640, int(t.height * 640 / t.width)), Image.LANCZOS) for t in tiles]
        sheet = Image.new("RGB", (1290, tiles[0].height * 2 + 10), BG)
        for k, t in enumerate(tiles[:4]):
            sheet.paste(t, ((k % 2) * 650, (k // 2) * (tiles[0].height + 10)))
        name = f"still_{st['tag']}.jpg"
        sheet.save(os.path.join(out, "img", name), quality=88)
        stills.append((st["t"], name))

    # ---- start and end of the run from the corner camera; real arena for reference ----
    ov = sorted(os.listdir(os.path.join(iso, "overview")))
    pair = [titled(Image.open(os.path.join(iso, "overview", ov[2])), "Start of the run"),
            titled(Image.open(os.path.join(iso, "overview", ov[-1])), "End of the run", "trenches dug, piles dumped, tracks everywhere it drove")]
    side_by_side(pair).save(os.path.join(out, "img", "before_after.jpg"), quality=90)
    real_imgs = []
    for k, f in enumerate(REAL_SHOTS):
        p = os.path.join(SHOTS_DIR, f)
        if os.path.exists(p):
            im = Image.open(p).convert("RGB")
            im = im.crop((0, 0, im.width, int(im.height * 0.79)))      # cut the sponsor banner
            im.thumbnail((1280, 1280))
            im.save(os.path.join(out, "img", f"real_{k}.jpg"), quality=88)
            real_imgs.append(f"real_{k}.jpg")
    mid = ov[int(len(ov) * 0.62)]
    shutil.copy(os.path.join(iso, "overview", mid), os.path.join(out, "img", "sim_overview.jpg"))

    # ---- close-ups ------------------------------------------------------------------
    shots = {}
    for tag, folder in (("gazebo", iso), ("angular", os.path.join(run, "isaac-angular"))):
        for f in sorted(glob.glob(os.path.join(folder, "shots", "*.jpg"))):
            name = f"shot_{tag}_{os.path.basename(f)}"
            shutil.copy(f, os.path.join(out, "img", name))
            shots.setdefault(tag, {})[os.path.basename(f)[:-4]] = name

    json.dump(facts, open(os.path.join(out, "facts.json"), "w"), indent=1)
    write_page(out, run, frames, stills, shots, real_imgs, facts, bool(real_note))
    print("page:", os.path.join(out, "index.html"), flush=True)
    print(json.dumps(facts), flush=True)


def write_page(out, run, frames, stills, shots, real_imgs, f, has_real):
    e = html.escape
    names = [fr["file"] for fr in frames]
    times = [fr["t"] for fr in frames]

    def fig(src, cap):
        return f'<figure><a href="img/{e(src)}"><img loading="lazy" src="img/{e(src)}" alt=""></a><figcaption>{cap}</figcaption></figure>'

    def grid(items, cls="g2"):
        return f'<div class="{cls}">' + "".join(items) + "</div>"

    gz_shots, an_shots = shots.get("gazebo", {}), shots.get("angular", {})
    # trenches and piles are the same in both passes; the second pass frames them better
    later = {k: v for k, v in an_shots.items() if k.startswith(("trench_", "pile_"))}
    if later:
        gz_shots = {k: v for k, v in gz_shots.items() if not k.startswith(("trench_", "pile_"))} | later
    rocks = [fig(v, "Rock as Gazebo makes it: a rounded lump.") for k, v in gz_shots.items() if k.startswith("rock_") and k.endswith("_close")]
    rocks += [fig(v, "Same rock, same place and size, redrawn with flat faces and edges.") for k, v in an_shots.items() if k.startswith("rock_") and k.endswith("_close")]
    wide_rocks = [fig(v, "Sharp-edged version from further back.") for k, v in an_shots.items() if k.startswith("rock_") and not k.endswith("_close")]
    wide_rocks += [fig(gz_shots[k], "The row of rocks that divides the arena (from the Gazebo arena model).") for k in gz_shots if k == "divider_rocks"]
    craters = [fig(v, "Crater: a round bowl with a raised rim.") for k, v in gz_shots.items() if k.startswith("crater_")]
    trenches = [fig(v, "Trench the robot dug during the run. Loose soil is rougher and a little darker.") for k, v in gz_shots.items() if k.startswith("trench_")]
    piles = [fig(v, "Pile dumped at the berm, robot parked beside it.") for k, v in gz_shots.items() if k.startswith("pile_")][-1:]
    arena = [fig(gz_shots[k], c) for k, c in (("arena_from_start", "From the start corner at head height, end of the run."),
                                                ("arena_low", "From near the ground. Marks and lumps stand out at a low angle.")) if k in gz_shots]
    real_block = ""
    if real_imgs:
        real_block = grid([fig(real_imgs[0], "Real arena, from the 2026 competition livestream."),
                           fig("sim_overview.jpg", "Simulated arena, fixed camera in the corner.")])
    still_block = "".join(fig(n, f"What the robot's camera gives at t = {t:.0f} s.") for t, n in stills[1::3][:3])
    real_pts = f"{f['real_pts']:.0f}" if "real_pts" in f else "?"

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sim arena preview</title>
<style>
:root {{ --bg:#111214; --panel:#1a1c1f; --line:#2b2e33; --ink:#e9ebee; --dim:#a2a8b1; --accent:#e0a458; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:1320px; margin:0 auto; padding:28px 20px 80px; }}
h1 {{ font-size:28px; margin:0 0 6px; letter-spacing:-0.01em; text-wrap:balance; }}
h2 {{ font-size:20px; margin:52px 0 6px; padding-top:18px; border-top:1px solid var(--line); }}
p {{ margin:6px 0 14px; max-width:78ch; color:var(--dim); }}
p b, li b {{ color:var(--ink); font-weight:600; }}
ul {{ color:var(--dim); max-width:78ch; padding-left:20px; margin:6px 0 14px; }}
.facts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin:18px 0 4px; }}
.fact {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px 12px; }}
.fact b {{ display:block; font-size:22px; font-variant-numeric:tabular-nums; }}
.fact span {{ color:var(--dim); font-size:13px; }}
figure {{ margin:0; background:var(--panel); border:1px solid var(--line); border-radius:8px; overflow:hidden; }}
figure img {{ display:block; width:100%; height:auto; }}
figcaption {{ padding:8px 12px; color:var(--dim); font-size:14px; }}
.g2 {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin:12px 0; }}
.g3 {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:12px 0; }}
.g1 {{ display:grid; gap:12px; margin:12px 0; }}
.player {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px; margin:12px 0; }}
.views {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }}
.views img {{ width:100%; display:block; border-radius:4px; background:#000; aspect-ratio:16/9; object-fit:contain; }}
.views .wide {{ grid-column:1 / -1; aspect-ratio:964/480; }}
.views div {{ position:relative; }}
.views span {{ position:absolute; left:8px; top:6px; font-size:12px; background:#000a; padding:2px 7px; border-radius:4px; }}
.bar {{ display:flex; gap:12px; align-items:center; margin-top:12px; flex-wrap:wrap; }}
.bar input[type=range] {{ flex:1 1 320px; accent-color:var(--accent); }}
button, select {{ background:#262a2f; color:var(--ink); border:1px solid var(--line); border-radius:6px; padding:7px 14px; font:inherit; cursor:pointer; }}
button:hover {{ background:#30353b; }}
#clock {{ font-variant-numeric:tabular-nums; color:var(--dim); min-width:9ch; }}
.note {{ border-left:3px solid var(--accent); padding:2px 0 2px 14px; margin:14px 0; }}
@media (max-width:760px) {{ .g2,.g3,.views {{ grid-template-columns:1fr; }} h1 {{ font-size:23px; }} }}
</style></head><body><main>
<h1>What the new sim looks like</h1>
<p>One saved Gazebo run ({e(os.path.basename(run))}, {f['run_s']:.0f} seconds: drive, dig twice, dump twice) replayed through
Isaac Sim. Gazebo did the driving, digging and ground changes. Isaac Sim redrew the world in finer detail and recorded
the lidar and a camera from the robot's point of view.</p>
<div class="facts">
<div class="fact"><b>{f['scans']:,}</b><span>lidar scans recorded (20 a second)</span></div>
<div class="fact"><b>{f['isaac_pts']:,.0f}</b><span>points per Isaac scan (Gazebo: {f['gazebo_pts']:,.0f})</span></div>
<div class="fact"><b>{len(frames):,}</b><span>camera pictures (5 a second)</span></div>
<div class="fact"><b>{f['wall_min']:.0f} min</b><span>to replay {f['run_s'] / 60:.0f} min of driving on the laptop</span></div>
<div class="fact"><b>{f['gpu_mb'] / 1024:.1f} GB</b><span>graphics memory in use, of 8 GB</span></div>
</div>

<h2>Play the run</h2>
<p>Drag the slider or press play. Top left is the robot's camera, top right a fixed camera in the corner. Below is one lidar
scan seen from above with the robot at the bottom: Isaac Sim's on the left, Gazebo's own from the same instant on the right.
Colour is height.</p>
<div class="player">
 <div class="views">
  <div><img id="cam" alt=""><span>robot camera</span></div>
  <div><img id="ovw" alt=""><span>corner camera</span></div>
  <div class="wide"><img id="lid" alt="" style="aspect-ratio:964/480"></div>
 </div>
 <div class="bar">
  <button id="play">Play</button>
  <input id="seek" type="range" min="0" max="{len(names) - 1}" value="0" aria-label="time in the run">
  <span id="clock"></span>
  <select id="speed" aria-label="speed"><option value="1">1x</option><option value="2">2x</option><option value="4" selected>4x</option><option value="8">8x</option></select>
 </div>
</div>

<h2>The arena</h2>
<p>The ground starts from Gazebo's heights and is redrawn on a 5 mm grid. On top of it the replay adds what the real arena
has and Gazebo's ground does not: old track marks, boot prints, patches of cracked crust, small clods, and this robot's own
track marks as it drives. Soil colour was sampled from the livestream.</p>
{real_block}
{grid(arena)}
{fig("before_after.jpg", "Same corner camera, first and last moment of the run.")}

<h2>Rocks, craters, trenches</h2>
<p>These shapes come straight from the Gazebo run, so the labels Gazebo already writes still line up.
<b>Rocks are the weak spot:</b> Gazebo makes rounded lumps, the real ones are flat-sided slabs. The replay can redraw each
rock with flat faces at the same place and size without re-running Gazebo; both versions are below.</p>
{grid(rocks)}
{grid(wide_rocks)}
{grid(craters)}
{grid(trenches + piles)}

<h2>What the camera gives you</h2>
<p>The camera sits on top of the lidar at its front edge, tilted down the same 20 degrees, 1280 x 720 with a 90 degree wide
view (a placeholder until a real camera is picked). Besides the colour picture, every frame can also carry the true
distance, the true surface direction and a true label for each pixel. The surface-direction picture is exactly the
training target a "predict surface direction from the camera" network would need.</p>
<div class="g1">{still_block}</div>

<h2>What the lidar gives you</h2>
<p>One scan each, seen from above, robot at the bottom looking up the page. Isaac Sim uses the SICK multiScan136's actual
beam layout: a few dense rings and several sparse ones, like the real scan. Gazebo's lidar is an even grid.
A real scan has about {real_pts} points left after the robot's own body is removed.</p>
{fig("one_scan.jpg", "Left to right: the real robot at the 2026 competition, Isaac Sim, Gazebo. The real and sim scenes are different places; compare the ring pattern, not the objects.") if has_real else fig("one_scan.jpg", "Isaac Sim and Gazebo, same instant.")}
<p>All scans of the run laid flat into one map, coloured by height. This is the picture the map network reads.</p>
{fig("map_sim.jpg", "Same run, same robot path. Left built from Isaac Sim's lidar, right from Gazebo's.")}
{fig("map_real.jpg", "The real competition run drawn the same way.") if has_real else ""}

<h2>Not done yet</h2>
<ul>
<li><b>No model has been trained on this.</b> These are pictures of one run. Whether it beats the earlier rock networks is the next test.</li>
<li><b>Lidar brightness is not trustworthy.</b> The built-in SICK model only returns points with its brightness cut-off turned off.</li>
<li><b>Lidar noise is not matched</b> to the real sensor yet, and the scan does not smear when the robot moves.</li>
<li><b>The camera is a guess.</b> Lens, resolution and colour response will change once a real camera is chosen.</li>
<li><b>The robot is plain grey</b> and the hopper and digger do not move in the pictures.</li>
<li><b>Craters are still tidy bowls.</b> That shape is made on the Gazebo side.</li>
</ul>
</main>
<script>
const names = {json.dumps(names)}, times = {json.dumps(times)};
const cam = document.getElementById('cam'), ovw = document.getElementById('ovw'), lid = document.getElementById('lid');
const seek = document.getElementById('seek'), clock = document.getElementById('clock'), play = document.getElementById('play'), speed = document.getElementById('speed');
let timer = null;
function show(i) {{
  i = Math.max(0, Math.min(names.length - 1, i)); seek.value = i;
  cam.src = '../cam/' + names[i]; ovw.src = '../overview/' + names[i]; lid.src = 'lidar/' + names[i];
  clock.textContent = times[i].toFixed(1) + ' s';
  for (let k = 1; k <= 4; k++) if (i + k < names.length) {{ new Image().src = '../cam/' + names[i + k]; new Image().src = '../overview/' + names[i + k]; new Image().src = 'lidar/' + names[i + k]; }}
}}
function stop() {{ clearInterval(timer); timer = null; play.textContent = 'Play'; }}
function start() {{
  stop(); play.textContent = 'Pause';
  timer = setInterval(() => {{ const i = +seek.value + 1; if (i >= names.length) return stop(); show(i); }}, 200 / +speed.value);
}}
play.onclick = () => timer ? stop() : start();
speed.onchange = () => {{ if (timer) start(); }};
seek.oninput = () => show(+seek.value);
show(Math.floor(names.length * 0.2));
</script></body></html>
"""
    open(os.path.join(out, "index.html"), "w").write(page)


if __name__ == "__main__":
    main(sys.argv[1])
