#!/usr/bin/env python3
"""ReturnOrderPat, power and log-covariance features on the exported 5-s and 15-s windows (same windows as the
archived baselines). Writes results_ext/wfeat_{DS}_{L}s.npz."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import public_eeg as pe  # noqa: E402

for ds in ("STEW", "MAT"):
    for L in (5, 15):
        X = loadmat(ROOT / ".cache_r4" / f"win_{ds}_{L}s.mat")["X"]
        meta = pd.read_csv(ROOT / "results_ext" / f"windows_{ds}_{L}s.csv")
        R, H, PW, LC = [], [], [], []
        for x in X:
            W, p = pe.words(x, pe.ATLAS[ds], 4)
            r, h = [], []
            for w in W:
                sc, su, _ = pe.OP.features(w, pe.K)
                r.extend(sc[a, i, j] for a, i, j in pe.CELLS); h.extend(su[a, i, j] for a, i, j in pe.CELLS)
            R.append(r); H.append(h); PW.append(p); LC.append(pe.logcov(x))
        np.savez_compressed(ROOT / "results_ext" / f"wfeat_{ds}_{L}s.npz", R=np.array(R), H=np.array(H), power=np.array(PW),
                            logcov=np.array(LC), label=meta.label.values, subject=meta.subject.values, index=meta.window.values)
        print(ds, L, X.shape)
