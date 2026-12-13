#!/usr/bin/env python3
"""Cuts non-overlapping 5-s and 15-s windows from the continuous STEW and MAT recordings (128 Hz) for the
archived baseline extractors, whose sampling-rate rules require 640 (biomarkerpat) and 1,920 (BioTWavePat) samples.
Writes .cache_r4/win_{DS}_{L}s.mat (X: windows x samples x channels) and results_ext/windows_{DS}_{L}s.csv."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import public_eeg as pe  # noqa: E402

for ds in ("STEW", "MAT"):
    rec = pe.recordings(ds)
    for L in (5, 15):
        n = L * pe.FS; X, rows = [], []
        for (s, l), x in sorted(rec.items()):
            for k in range(len(x) // n):
                X.append(x[k * n:(k + 1) * n]); rows.append(dict(subject=s, label=l, window=k))
        savemat(ROOT / ".cache_r4" / f"win_{ds}_{L}s.mat", {"X": np.stack(X)}, do_compression=False)
        with open(ROOT / "results_ext" / f"windows_{ds}_{L}s.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(ds, L, len(X))
