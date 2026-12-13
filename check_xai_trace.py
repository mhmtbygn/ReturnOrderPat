"""Audit the 'Alpha | FL | FR < OL' row from the route-level CSV files alone.

Reads xai_routes_FL_alpha.csv and xai_pair_comparisons_FR_OL.csv, recomputes D+, D-,
H+, H- and R* without any package code, and compares them with the original
sensor_order_example.csv row (score 0.311..., support 172).  Exit code 1 on mismatch.
"""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--original", type=Path, default=Path("results"))
    args = ap.parse_args()
    routes = [r for r in rows(args.results/"xai_routes_FL_alpha.csv") if r["category"] == "complete_nonempty"]
    routes.sort(key=lambda r: int(r["start_sample"]))
    ok = True
    # raw-index consistency: symbol t covers samples [4t, 4t+3]; routes are disjoint and ordered
    for r in routes:
        ok &= int(r["start_sample"]) == 4*int(r["start_symbol"]) and int(r["end_sample"]) == 4*int(r["end_symbol"])+3
    dep = [r["departure_region"] for r in routes]
    arr = [r["arrival_region"] for r in routes]
    def D(marks):
        return sum((a == "FR" and b == "OL") - (a == "OL" and b == "FR") for a, b in combinations(marks, 2))
    dp, dm = D(dep), D(arr)
    hp, hm = dep.count("FR")*dep.count("OL"), arr.count("FR")*arr.count("OL")
    score = ((dp/hp if hp else 0) + (dm/hm if hm else 0))/2
    comps = rows(args.results/"xai_pair_comparisons_FR_OL.csv")
    dp_c = sum(int(c["sign"]) for c in comps if c["projection"] == "departure")
    dm_c = sum(int(c["sign"]) for c in comps if c["projection"] == "arrival")
    n_c = (sum(c["projection"] == "departure" for c in comps), sum(c["projection"] == "arrival" for c in comps))
    ref = [r for r in rows(args.original/"sensor_order_example.csv") if r["first"] == "FR" and r["second"] == "OL"][0]
    checks = {
        "D+ from routes == D+ from comparisons": dp == dp_c,
        "D- from routes == D- from comparisons": dm == dm_c,
        "H+ == number of departure comparisons": hp == n_c[0],
        "H- == number of arrival comparisons": hm == n_c[1],
        "support == original 172": hp + hm == float(ref["support"]) == 172,
        "R* == original score": abs(score - float(ref["score"])) < 1e-12,
        "R* rounds to 0.311": round(score, 3) == 0.311,
        "raw sample indices consistent": bool(ok),
    }
    print(f"routes={len(routes)} D+={dp} D-={dm} H+={hp} H-={hm} support={hp+hm} R*={score:.6f} "
          f"(original {float(ref['score']):.6f}, support {ref['support']})")
    for name, passed in checks.items():
        print(("PASS " if passed else "FAIL ") + name)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
