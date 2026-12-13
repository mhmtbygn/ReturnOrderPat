#!/usr/bin/env python3
"""Compares the result files of two executions value by value, excluding wall-clock columns.
Usage: python3 -I engine/compare_engine.py RUN1_DIR RUN2_DIR OUT.csv"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

a, b, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TIME = ("seconds",)
rows = []


def jdiff(x, y):
    if isinstance(x, dict):
        return max([jdiff(x[k], y.get(k)) for k in x] or [0.0])
    if isinstance(x, list):
        return max([jdiff(u, v) for u, v in zip(x, y)] or [0.0])
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return abs(float(x) - float(y))
    return 0.0 if x == y else float("nan")


for f in sorted(b.iterdir()):
    g = a / f.name
    if not g.exists() or f.suffix not in (".csv", ".npz", ".json") or f.name.startswith(("bench", "reproducibility", "check_props")):
        continue
    if f.suffix == ".csv":
        x, y = pd.read_csv(g, keep_default_na=False), pd.read_csv(f, keep_default_na=False)
        cols = [c for c in x.columns if not (c in TIME or c.endswith("_s"))]
        same = x.shape == y.shape and all(x[c].astype(str).equals(y[c].astype(str)) for c in cols)
        md = 0.0
        if not same and x.shape == y.shape:
            for c in cols:
                u, v = pd.to_numeric(x[c], errors="coerce"), pd.to_numeric(y[c], errors="coerce")
                if u.notna().any():
                    md = max(md, float(np.nanmax(np.abs(u - v))))
        rows.append(dict(file=f.name, rows=len(x), columns=len(cols), identical="yes" if same else "no", max_abs_difference=md))
    elif f.suffix == ".npz":
        x, y = np.load(g, allow_pickle=False), np.load(f, allow_pickle=False)
        same = sorted(x.files) == sorted(y.files) and all(np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind in "fc") for k in x.files)
        rows.append(dict(file=f.name, rows=sum(x[k].shape[0] if x[k].ndim else 1 for k in x.files), columns=len(x.files), identical="yes" if same else "no", max_abs_difference=0.0))
    else:
        x, y = json.loads(g.read_text()), json.loads(f.read_text())
        rows.append(dict(file=f.name, rows=len(x) if hasattr(x, "__len__") else 1, columns=1, identical="yes" if x == y else "no", max_abs_difference=jdiff(x, y)))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "rows", "columns", "identical", "max_abs_difference"]); w.writeheader(); w.writerows(rows)
print(sum(r["identical"] == "yes" for r in rows), "of", len(rows), "identical")
for r in rows:
    if r["identical"] != "yes":
        print("DIFF", r)
