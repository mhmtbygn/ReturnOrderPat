#!/usr/bin/env python3
"""DualReturnPat, LagReturnPat and LocalReturnPat (V4 Section 9.1) with the row-symmetric omnibus calibration.
For mark words (e+, e-) and a pair (i, j):
  all-pairs counts D, lag-h counts J^(h) (h = 1, 2, 4), local adjacent counts in the first and last floor(m/2) routes.
  Dual components: odd A+ + A-, even A+ - A-.  Local components: odd L + R, even L - R.
Calibration: B = 199 joint route permutations; every coordinate is centred and scaled by its mean and variance over
all B+1 rows (row-symmetric), squared and summed over a component set; upper-rank Monte Carlo p-value.
Stages: check (reversal parity on random words) | power (multi-mark scenarios) | eeg (STEW, MAT, artifact archive).
Writes results_ext/ext_parity.csv, ext_power.csv, ext_power_summary.csv, ext_eeg.csv."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "engine")); sys.path.insert(0, str(ROOT / "ext"))
import core  # noqa: E402

OUT = ROOT / "results_ext"
B = 199
LAGS = (1, 2, 4)


def counts(e, K, lag=None, lo=0, hi=None):
    """Antisymmetric counts per unordered pair for rows of mark words e (R x m): all-pairs if lag is None."""
    e = e[:, lo:hi]
    P = core.pairs(K)
    out = np.zeros((e.shape[0], len(P)))
    oh = np.stack([(e == s) for s in range(K)], 0).astype(np.int64)          # K x R x m
    if lag is None:
        cum = np.cumsum(oh, axis=2) - oh                                       # number of earlier symbols s
        for q, (i, j) in enumerate(P):
            out[:, q] = (oh[j] * cum[i]).sum(1) - (oh[i] * cum[j]).sum(1)
    else:
        for q, (i, j) in enumerate(P):
            out[:, q] = (oh[i][:, :-lag] * oh[j][:, lag:]).sum(1) - (oh[j][:, :-lag] * oh[i][:, lag:]).sum(1)
    return out


def coords(dep, arr, K):
    """Rows x coordinates for every component, keyed by component name."""
    m = dep.shape[1]; h = m // 2
    C = {}
    Dp, Dm = counts(dep, K), counts(arr, K)
    C["dual_all_odd"], C["dual_all_even"] = Dp + Dm, Dp - Dm
    for lag in LAGS:
        if m > lag:
            Jp, Jm = counts(dep, K, lag), counts(arr, K, lag)
        else:
            Jp = Jm = np.zeros_like(Dp)
        C[f"lag{lag}_odd"], C[f"lag{lag}_even"] = Jp + Jm, Jp - Jm
    if h >= 2:
        Lc = counts(dep, K, 1, 0, h) + counts(arr, K, 1, 0, h)
        Rc = counts(dep, K, 1, m - h, m) + counts(arr, K, 1, m - h, m)
    else:
        Lc = Rc = np.zeros_like(Dp)
    C["local_odd"], C["local_even"] = Lc + Rc, Lc - Rc
    return C


SETS = {"paired_all": ["dual_all_odd"], "paired_adj": ["lag1_odd"],
        "dual_all": ["dual_all_odd", "dual_all_even"], "dual_adj": ["lag1_odd", "lag1_even"],
        "lag2": ["lag2_odd"], "lag4": ["lag4_odd"], "lag_set": ["lag1_odd", "lag2_odd", "lag4_odd"],
        "local": ["local_odd", "local_even"],
        "omnibus": ["dual_all_odd", "dual_all_even", "lag1_odd", "lag1_even", "lag2_odd", "lag4_odd", "local_odd", "local_even"]}


def row_symmetric(Xs):
    T = np.zeros(Xs[0].shape[0])
    for X in Xs:
        mu, sd = X.mean(0), X.std(0)
        ok = sd > 1e-12
        T += (((X[:, ok] - mu[ok]) / sd[ok]) ** 2).sum(1)
    return T


def test_all(dep, arr, K, seed):
    rng = np.random.default_rng(seed)
    m = len(dep)
    perm = np.vstack([np.arange(m)] + [rng.permutation(m) for _ in range(B)])
    C = coords(dep[perm], arr[perm], K)
    res = {}
    for name, comp in SETS.items():
        T = row_symmetric([C[c] for c in comp])
        res["p_" + name] = float((1 + np.sum(T[1:] >= T[0] - 1e-9)) / (B + 1))
    return res


def stage_check():
    rng = np.random.default_rng(20261217); rows = []
    for m in (3, 4, 5, 20, 41):
        for t in range(200):
            dep = rng.integers(0, 4, m); arr = rng.integers(0, 4, m)
            C0 = coords(dep[None], arr[None], 4)
            C1 = coords(arr[::-1][None].copy(), dep[::-1][None].copy(), 4)     # raw reversal: (e+, e-) -> (rev e-, rev e+)
            for k in C0:
                odd = k.endswith("odd")
                ok = np.allclose(C1[k], -C0[k]) if odd else np.allclose(C1[k], C0[k])
                if k.startswith("local"):                                       # local halves swap under reversal
                    ok = np.allclose(C1[k], -C0[k]) if odd else np.allclose(C1[k], C0[k])
                rows.append(dict(m=m, trial=t, component=k, parity="odd" if odd else "even", passed=bool(ok)))
    df = pd.DataFrame(rows); df.to_csv(OUT / "ext_parity.csv", index=False)
    print(df.groupby(["component"]).passed.mean())


def stage_power(n_traj=200, m=160, k=4):
    import multimark as mm
    rows = []
    for scen in mm.SCENARIOS:
        rng = np.random.default_rng([20261218, mm.SCENARIOS.index(scen)])
        for tr in range(n_traj):
            dep, arr = mm.generate(rng, scen, m, k)
            dep = np.asarray(dep); arr = np.asarray(arr)
            rows.append(dict(scenario=scen, trial=tr, **test_all(dep, arr, k, int(rng.integers(2 ** 63)))))
        print(scen, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "ext_power.csv", index=False)
    summ = []
    for scen, d in df.groupby("scenario", sort=False):
        r = dict(scenario=scen, n=len(d))
        for c in d.columns:
            if c.startswith("p_"):
                kk = int((d[c] <= 0.05).sum()); r["rej_" + c[2:]] = kk / len(d)
                lo, hi = core.wilson(kk, len(d)); r["lo_" + c[2:]], r["hi_" + c[2:]] = lo, hi
        summ.append(r)
    pd.DataFrame(summ).to_csv(OUT / "ext_power_summary.csv", index=False)
    print(pd.DataFrame(summ)[["scenario"] + [c for c in summ[0] if c.startswith("rej_")]].round(3).to_string())


def stage_eeg():
    import public_eeg as pe
    rows = []
    for ds in ("STEW", "MAT"):
        X, lab, sub, idx = pe.load(ds)
        for n in range(len(X)):
            w = pe.words(X[n], pe.ATLAS[ds], 4)[0][2]
            a = core.test_anchor(w, 6); dep, arr = core.route_marks(w, a)
            if len(dep) < 4:
                continue
            rows.append(dict(dataset=ds, subject=int(sub[n]), label=int(lab[n]), segment=int(idx[n]), routes=len(dep),
                             **test_all(dep.astype(int), arr.astype(int), 6, 20261219 + n)))
        print(ds, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "ext_eeg.csv", index=False)
    print(df.groupby("dataset")[[c for c in df.columns if c.startswith("p_")]].apply(lambda d: (d <= 0.05).mean()).round(3).T)


if __name__ == "__main__":
    for st in sys.argv[1:] or ["check", "power", "eeg"]:
        globals()["stage_" + st]()
