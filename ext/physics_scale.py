#!/usr/bin/env python3
"""Larger exclusion and kinetic Ising systems across sizes, observation scales, drives and temperatures.
ASEP: L in {6,12,24,48}, N = L/3, p in {0.5,0.65,0.8,0.95}; observation = occupancy of the first w in {2,3} sites,
sampled every s in {1,4} sweeps (sweep = N attempts); 1,200 samples, 200 trajectories per cell.
Ising: L in {8,16,24,32}; T in {2.0, 2.27, 2.35, 2.5, 2.6, 3.0, 3.2}; signs of the two half-lattice magnetizations,
sampled every s in {1,4} sweeps; 1,000 samples after 5,000 burn-in sweeps; 200 trajectories per cell; T < 2.269
starts all up. Writes results_ext/scale_{asep,ising}_{trials,summary}.csv.  Usage: python3 -I ext/physics_scale.py [asep|ising]"""
import csv
import ctypes as ct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "engine"))
import baselines  # noqa: E402
import core  # noqa: E402

OUT = HERE.parent / "results_ext"
LIB = ct.CDLL(str(HERE / "physics_large.so"))
u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"); f8 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
LIB.asep_window.argtypes = [ct.c_int, ct.c_int, ct.c_double, ct.c_long, ct.c_long, ct.c_int, ct.c_uint64, u8, ct.POINTER(ct.c_long)]
LIB.ising_glauber4.argtypes = [ct.c_int, ct.c_double, ct.c_long, ct.c_long, ct.c_int, ct.c_int, ct.c_uint64, f8]
SEED = 20261215
B = 199


def test(word, K, seed):
    a = core.test_anchor(word, K)
    dep, arr = core.route_marks(word, a)
    if len(dep) < 2:
        return dict(routes=len(dep), p_all=np.nan, p_adj=np.nan, p_comb=np.nan, p_joint=np.nan, persistence=np.nan, persistence_null=np.nan)
    r = core.full_test(dep, arr, K, B, seed)
    cnt = np.bincount(dep, minlength=K); m = len(dep)
    return dict(routes=m, p_all=r["p_all"], p_adj=r["p_adj"], p_comb=r["p_comb"], p_joint=r["p_joint"],
                persistence=float(np.mean(dep[1:] == dep[:-1])), persistence_null=float((cnt * (cnt - 1)).sum() / (m * (m - 1))))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(rows, keys, means):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    res = []
    for key, rr in out.items():
        d = dict(zip(keys, key)); d["n"] = len(rr)
        for m in means:
            v = np.array([x[m] for x in rr], float); d["mean_" + m] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        for t in ("p_all", "p_adj", "p_comb", "p_joint"):
            v = np.array([x[t] for x in rr], float); ok = np.isfinite(v); k = int(np.sum(v[ok] <= 0.05)); n = int(ok.sum())
            d["rej_" + t[2:]] = k / n if n else np.nan; d["lo_" + t[2:]], d["hi_" + t[2:]] = wilson(k, n)
        d["tested"] = int(np.isfinite(np.array([x["p_comb"] for x in rr], float)).sum())
        res.append(d)
    return res


def write(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def asep(n_traj=200, T=1200):
    rows = []
    for L in (6, 12, 24, 48):
        N = L // 3
        for p in (0.5, 0.65, 0.8, 0.95):
            j = (2 * p - 1) * (L - N) / (L - 1)
            sigma = j * np.log(p / (1 - p)) if p != 0.5 else 0.0
            for w in (2, 3):
                for s in (1, 4):
                    rng = np.random.default_rng([SEED, 1, L, int(p * 100), w, s])
                    for tr in range(n_traj):
                        out = np.empty(T, np.uint8); net = ct.c_long(0)
                        LIB.asep_window(L, N, p, T, s * N, w, int(rng.integers(2 ** 63)), out, ct.byref(net))
                        K = 2 ** w
                        r = test(out, K, int(rng.integers(2 ** 63)))
                        rows.append(dict(L=L, p=p, window=w, every_sweeps=s, trial=tr, j_exact=j, sigma_exact=sigma,
                                         j_obs=net.value / (T * s * N), kl2=baselines.kl_forward_backward(out, K, 2), **r))
            print("asep", L, p, flush=True)
    write("scale_asep_trials.csv", rows)
    write("scale_asep_summary.csv", summarize(rows, ["L", "p", "window", "every_sweeps"], ["j_exact", "sigma_exact", "j_obs", "kl2", "routes", "persistence", "persistence_null"]))


def ising(n_traj=200, T=1000):
    rows = []
    for L in (8, 16, 24, 32):
        for temp in (2.0, 2.27, 2.35, 2.5, 2.6, 3.0, 3.2):
            for s in (1, 4):
                rng = np.random.default_rng([SEED, 2, L, int(temp * 100), s])
                for tr in range(n_traj):
                    out = np.empty(2 * T)
                    LIB.ising_glauber4(L, 1.0 / temp, 5000, T, s, int(temp < 2.269), int(rng.integers(2 ** 63)), out)
                    ab = out.reshape(T, 2); word = ((ab[:, 0] < 0) * 2 + (ab[:, 1] < 0)).astype(np.uint8)
                    mag = ab.sum(1) / (L * L)
                    r = test(word, 4, int(rng.integers(2 ** 63)))
                    rows.append(dict(L=L, temperature=temp, every_sweeps=s, trial=tr, abs_m=float(np.abs(mag).mean()),
                                     tau_int=baselines.tau_int(mag), kl2=baselines.kl_forward_backward(word, 4, 2), sigma_exact=0.0, **r))
                print("ising", L, temp, s, flush=True)
    write("scale_ising_trials.csv", rows)
    write("scale_ising_summary.csv", summarize(rows, ["L", "temperature", "every_sweeps"], ["abs_m", "tau_int", "kl2", "routes", "persistence", "persistence_null"]))


if __name__ == "__main__":
    for st in sys.argv[1:] or ["asep", "ising"]:
        globals()[st]()
