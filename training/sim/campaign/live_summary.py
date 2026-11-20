"""Table of every model graded live (experiments/live) with its finished-map score.

    python3 live_summary.py [name filter]
"""
import glob, json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
flt = sys.argv[1] if len(sys.argv) > 1 else ""
names = sorted({os.path.basename(p)[:-5] for p in glob.glob(H + "/experiments/live/*-full/*.json")})
def load(p):
    return json.load(open(p)) if os.path.exists(p) else None
def parked(r):
    """Mean delay of rocks in view from the first second (robot parked)."""
    d = [p["delay_s"] if p["delay_s"] is not None else 999 for p in r["per_rock"] if p["t_seen"] is not None and p["t_seen"] < 2 and str(p["rock"]) not in ("11", "12")]
    return sum(d) / len(d) if d else float("nan")
print(f"{'model':24s} | run 2 live: found  delay med/mean  parked-rock delay  false mean  cov end | run 1 live: found  delay med  false mean  cov end | run 2 finished map @500/@100  false@0.5 | run 1 finished map @500/@100  false@0.5")
for n in names:
    if flt not in n:
        continue
    k, l, f = load(f"{H}/experiments/live/KSC2-full/{n}.json"), load(f"{H}/experiments/live/LANCE-full/{n}.json"), load(f"{H}/experiments/real/KSC2/{n}.json")
    g = load(f"{H}/experiments/real/LANCE/{n}.json")
    if k is not None and k["rocks_found"] == 0:
        print(f"{n:24s} | marks nothing (training collapsed)")
        continue
    a = "-" * 60 if k is None else f"{k['rocks_found']:2d}/{k['rocks_seen']:<2d}  {k['median_delay_s']:5.1f}/{k['mean_delay_s']:5.1f}   {parked(k):7.1f} s        {k['false_mean']:5.1f}      {k['cov_end']:.2f}"
    b = "-" * 30 if l is None else f"{l['rocks_found']:2d}/{l['rocks_seen']:<2d}  {l['median_delay_s']:5.1f}      {l['false_mean']:5.1f}      {l['cov_end']:.2f}"
    c = "" if f is None else f"{f['cov@500']:.2f}/{f['cov@100']:.2f}   {f['false@0.5']}"
    d = "" if g is None else f"{g['cov@500']:.2f}/{g['cov@100']:.2f}   {g['false@0.5']}"
    print(f"{n:24s} |             {a} |             {b}   | {c:20s} | {d}")
