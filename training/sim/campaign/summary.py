"""Table of every map-model arm: rock coverage on the real competition arena.

    python3 summary.py [name filter]

Coverage = mean share of each of the 12 labelled rocks' surface the map claims,
when the threshold is set so that a given number of 10 cm cells of clear ground
are wrongly claimed (1000 / 500 / 200 / 100). "last" is the final epoch (the
one the project keeps); "last5" averages the final five epochs, which is the
steadier number to compare arms by.
"""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.expanduser("~/Documents/Rocklabel/rocklabel/training/experiments/mapnet-v1")
B = ("1000", "500", "200", "100")


def row(path):
    rows = list(csv.DictReader(open(path)))
    if not rows or "LANCE_cov@500" not in rows[-1]:
        return None
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else float("nan")  # noqa: E731
    last = rows[-1]
    tail = rows[-5:]
    return {"epochs": len(rows),
            "last": [f(last, f"LANCE_cov@{b}") for b in B],
            "last5": [sum(f(r, f"LANCE_cov@{b}") for r in tail) / len(tail) for b in B],
            "false": int(float(last["LANCE_false@0.5"])), "cov05": f(last, "LANCE_cov@0.5")}


def main():
    flt = sys.argv[1] if len(sys.argv) > 1 else ""
    out = []
    for name, label in (("v1-vb-plain-s42", "REAL volleyball only (Sept)"),
                        ("v3-vb-nobright-s42", "REAL volleyball only, no brightness (Sept)")):
        r = row(os.path.join(OLD, name, "log.csv"))
        if r:
            out.append((label, r))
    for p in sorted(glob.glob(os.path.join(HERE, "experiments", "mapnet", "*", "log.csv"))):
        name = os.path.basename(os.path.dirname(p))
        if name.startswith("_") or flt not in name:
            continue
        r = row(p)
        if r:
            out.append((name, r))
    print(f"{'arm':44s} ep  " + "  ".join(f"@{b:>4s}" for b in B) + "   | last5: "
          + "  ".join(f"@{b:>4s}" for b in B) + "  | false@0.5 cov@0.5")
    for name, r in out:
        print(f"{name:44s} {r['epochs']:2d}  " + "  ".join(f"{v:5.2f}" for v in r["last"])
              + "   |        " + "  ".join(f"{v:5.2f}" for v in r["last5"])
              + f"  | {r['false']:6d}   {r['cov05']:.2f}")
    print("\nREAL arena labels, cross-validated (Sept, 3 seeds):  @1000 0.68  @500 0.64  "
          "@200 0.60  @100 0.58")
    json.dump({n: r for n, r in out}, open(os.path.join(HERE, "experiments", "mapnet",
                                                        "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
