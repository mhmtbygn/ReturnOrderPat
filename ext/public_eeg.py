#!/usr/bin/env python3
"""Independent validation of ReturnOrderPat on STEW and MAT (specification: ext/PUBLIC_EEG_SPEC.md).
Stages: load | tests | lengths | cells | features.  Usage: python3 -I ext/public_eeg.py [stage ...]
Data folders: STEW_DATA, MAT_DATA (environment); outputs in results_ext/."""
import csv
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "engine"))
import core  # noqa: E402
from returnorder import BANDS, ReturnOrder  # noqa: E402

OUT = ROOT / "results_ext"; OUT.mkdir(exist_ok=True)
CACHE = ROOT / ".cache_r4"; CACHE.mkdir(exist_ok=True)
FS = 128
K = 6
CELLS = [(a, i, j) for a in range(K) for i in range(K) for j in range(i + 1, K) if a not in (i, j)]
ATLAS = {"STEW": ((0, 1, 2, 3), (10, 11, 12, 13), (4,), (9,), (5, 6), (7, 8)),
         "MAT": ((0, 2, 4), (1, 3, 5), (6, 10), (7, 11), (12, 14), (13, 15))}
DATA = {"STEW": Path(os.environ.get("STEW_DATA", "STEW")),
        "MAT": Path(os.environ.get("MAT_DATA", "MAT"))}
OP = ReturnOrder(ROOT / ".build")


def load(ds):
    """Returns segs (n, 512, C) at 128 Hz, label, subject, index; cached as npz."""
    c = CACHE / f"{ds}.npz"
    if c.exists():
        z = np.load(c)
        return z["X"], z["label"], z["subject"], z["index"]
    rows = []
    for f in os.listdir(DATA[ds]):
        m = re.fullmatch(r"(\d+)_(\d+)_(\d+)\.mat", f)
        if m:
            rows.append((int(m.group(2)), int(m.group(1)), int(m.group(3)), f))
    rows.sort()
    X, lab, sub, idx = [], [], [], []
    for s, l, k, f in rows:
        x = np.asarray(loadmat(DATA[ds] / f)["data"], float)
        if ds == "MAT":
            x = resample_poly(x[:19], 32, 125, axis=1)
        X.append(x.T); lab.append(l); sub.append(s); idx.append(k)
    X = np.stack(X).astype(np.float64)
    np.savez(c, X=X, label=np.array(lab), subject=np.array(sub), index=np.array(idx))
    return X, np.array(lab), np.array(sub), np.array(idx)


def recordings(ds):
    X, lab, sub, idx = load(ds)
    rec = {}
    for s in np.unique(sub):
        for l in np.unique(lab[sub == s]):
            m = np.flatnonzero((sub == s) & (lab == l))
            m = m[np.argsort(idx[m])]
            rec[(int(s), int(l))] = np.concatenate(X[m], axis=0)
    return rec


def words(x, atlas, hop=4):
    x = x - x.mean(axis=0)
    freq = np.fft.rfftfreq(len(x), 1 / FS)
    sp = np.fft.rfft(x, axis=0)
    W, P = [], []
    n = len(x) // hop * hop
    for lo, hi in BANDS:
        band = np.fft.irfft(sp * ((freq >= lo) & (freq < hi))[:, None], n=len(x), axis=0)[:n]
        blocks = np.square(band).reshape(-1, hop, x.shape[1]).mean(axis=1)
        e = np.column_stack([blocks[:, list(c)].mean(axis=1) for c in atlas])
        W.append(np.argmax(e, axis=1).astype(np.uint8)); P.append(np.log(blocks.mean(axis=0) + 1e-12))
    return W, np.concatenate(P)


def logcov(x):
    cov = np.cov(x, rowvar=False)
    floor = max(np.trace(cov) * 1e-6 / len(cov), 1e-12)
    v, V = np.linalg.eigh(cov)
    return ((V * np.log(np.maximum(v, floor))) @ V.T)[np.triu_indices(len(cov))]


def test_word(w, seed):
    a = core.test_anchor(w, K)
    dep, arr = core.route_marks(w, a)
    if len(dep) < 2:
        return dict(anchor=a, routes=len(dep), p_all=1.0, p_adj=1.0, p_comb=1.0, p_joint=1.0, degenerate=True)
    r = core.full_test(dep, arr, K, 199, seed)
    return dict(anchor=a, routes=len(dep), p_all=r["p_all"], p_adj=r["p_adj"], p_comb=r["p_comb"], p_joint=r["p_joint"], degenerate=r["degenerate"])


def write(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def stage_tests():
    rows = []
    for ds in ("STEW", "MAT"):
        X, lab, sub, idx = load(ds)
        t0 = time.time()
        for n in range(len(X)):
            for hop in (2, 4, 8):
                w = words(X[n], ATLAS[ds], hop)[0][2]
                rows.append(dict(dataset=ds, subject=int(sub[n]), label=int(lab[n]), segment=int(idx[n]), hop=hop,
                                 **test_word(w, 20261212 + n)))
        print(ds, "tests", f"{time.time() - t0:.0f}s", flush=True)
    write("segment_tests.csv", rows)


def stage_lengths():
    rows = []
    for ds in ("STEW", "MAT"):
        rec = recordings(ds)
        for L in (1, 5, 10, 15, 30, 60):
            n = L * FS
            for (s, l), x in rec.items():
                for k in range(len(x) // n):
                    w = words(x[k * n:(k + 1) * n], ATLAS[ds], 4)[0][2]
                    rows.append(dict(dataset=ds, subject=s, label=l, seconds=L, window=k,
                                     **test_word(w, 20261212 + 1000 * s + 100 * l + k)))
        print(ds, "lengths done", flush=True)
    write("length_tests.csv", rows)


def stage_features():
    for ds in ("STEW", "MAT"):
        X, lab, sub, idx = load(ds)
        R, H, PW, LC = [], [], [], []
        for n in range(len(X)):
            W, p = words(X[n], ATLAS[ds], 4)
            r, h = [], []
            for w in W:
                sc, su, _ = OP.features(w, K)
                r.extend(sc[a, i, j] for a, i, j in CELLS); h.extend(su[a, i, j] for a, i, j in CELLS)
            R.append(r); H.append(h); PW.append(p); LC.append(logcov(X[n]))
        np.savez_compressed(OUT / f"features_{ds}.npz", R=np.array(R), H=np.array(H), power=np.array(PW), logcov=np.array(LC),
                            label=lab, subject=sub, index=idx)
        print(ds, "features", flush=True)


if __name__ == "__main__":
    stages = sys.argv[1:] or ["load", "tests", "lengths", "features"]
    for st in stages:
        if st == "load":
            for ds in ("STEW", "MAT"):
                X, lab, sub, idx = load(ds); print(ds, X.shape, np.bincount(lab), len(np.unique(sub)))
        else:
            globals()["stage_" + st]()
