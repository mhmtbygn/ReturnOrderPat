"""Statistical-physics systems: driven exclusion process (ASEP/SSEP), 2D kinetic Ising model (equilibrium,
temperature sweep across T_c) and a driven Brownian particle in a tilted periodic potential.
Return-order tests use uniform route permutations (order-1 ensemble).  Ground truth: exact current and
entropy production (ASEP), zero entropy production (Ising, detailed balance), F<v>/T (Brownian).
Usage: python3 -I engine/physics_sims.py -> results_engine/physics_*.csv"""
import csv
import ctypes as ct
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core
import baselines

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results_engine"
ROOT = 20261214
B = 199


def plib():
    so = HERE / ".build" / "physics.so"
    src = HERE / "physics.c"
    so.parent.mkdir(exist_ok=True)
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-std=c99", "-shared", "-fPIC", str(src), "-o", str(so), "-lm"], check=True)
    L = ct.CDLL(str(so))
    u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    u32 = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
    f8 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    L.asep_ring.argtypes = [ct.c_int, u8, ct.c_double, ct.c_long, ct.c_uint64, u32, ct.POINTER(ct.c_long)]
    L.ising_glauber.argtypes = [ct.c_int, ct.c_double, ct.c_long, ct.c_long, ct.c_int, ct.c_uint64, f8]
    L.brownian_tilted.argtypes = [ct.c_double] * 3 + [ct.c_double, ct.c_long, ct.c_long, ct.c_int, ct.c_uint64, f8]
    for f in (L.asep_ring, L.ising_glauber, L.brownian_tilted):
        f.restype = None
    return L


TESTS = ["p_all", "p_adj", "p_comb", "p_joint", "p_npc", "p_dep", "p_arr"]


def ro_test(word, K, a, seed):
    dep, arr = core.route_marks(word, a)
    if len(dep) < 2:
        return None
    r = core.full_test(dep, arr, K, B, seed)
    return r


def summarize(trials, keys, extra):
    out = []
    groups = sorted({tuple(t[k] for k in keys) for t in trials}, key=str)
    for g in groups:
        sel = [t for t in trials if tuple(t[k] for k in keys) == g]
        row = dict(zip(keys, g)); row["n"] = len(sel)
        for e in extra:
            v = np.array([t[e] for t in sel], float)
            row["mean_" + e] = float(np.nanmean(v))
        for k in TESTS + [c for c in sel[0] if c.startswith("pb_")]:
            v = [t[k] for t in sel if t[k] is not None and not np.isnan(t[k])]
            rej = sum(x <= 0.05 for x in v)
            lo, hi = core.wilson(rej, len(v))
            row["rej_" + k[2:]] = rej / max(len(v), 1); row["lo_" + k[2:]] = lo; row["hi_" + k[2:]] = hi
        out.append(row)
    return out


def write(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def asep(L, n_traj=400, T=1200):
    from itertools import combinations
    configs = [c for c in combinations(range(6), 2)]
    index = {sum(1 << i for i in c): k for k, c in enumerate(configs)}
    coarse_states = sorted({tuple(sum(1 for i in c if i // 2 == b) for b in range(3)) for c in configs})
    cindex = {s: k for k, s in enumerate(coarse_states)}
    full_anchor = index[(1 << 0) | (1 << 2)]
    coarse_anchor = cindex[(1, 1, 0)]
    trials = []
    for p in (0.5, 0.8, 0.95):
        rng = np.random.default_rng([ROOT, 1, int(p * 100)])
        j_exact = 0.8 * (2 * p - 1)
        sigma = j_exact * np.log(p / (1 - p)) if 0 < p < 1 and p != 0.5 else 0.0
        for tr in range(n_traj):
            c0 = configs[rng.integers(len(configs))]
            occ = np.zeros(6, np.uint8); occ[list(c0)] = 1
            out = np.empty(T, np.uint32); net = ct.c_long(0)
            L.asep_ring(6, occ, p, T, int(rng.integers(2 ** 63)), out, ct.byref(net))
            full = np.array([index[int(x)] for x in out], np.uint8)
            coarse = np.array([cindex[tuple(bin(int(x) >> (2 * b) & 3).count("1") for b in range(3))] for x in out], np.uint8)
            for enc, word, K, a in (("full", full, 15, full_anchor), ("coarse", coarse, 6, coarse_anchor)):
                r = ro_test(word, K, a, int(rng.integers(2 ** 63)))
                kl = baselines.kl_forward_backward(word, K, 2)
                row = dict(p=p, encoding=enc, trial=tr, j_exact=j_exact, sigma_exact=sigma, j_obs=net.value / T,
                           kl2=kl, routes=r["m"] if r else 0)
                row.update({k: (r[k] if r else np.nan) for k in TESTS})
                trials.append(row)
    write("physics_asep_trials.csv", trials)
    write("physics_asep_summary.csv", summarize(trials, ["p", "encoding"], ["j_exact", "sigma_exact", "j_obs", "kl2", "routes"]))


def ising(L, n_traj=200, T=1000):
    trials = []
    for temp in (1.6, 2.0, 2.27, 2.6, 3.2):
        rng = np.random.default_rng([ROOT, 2, int(temp * 100)])
        for tr in range(n_traj):
            out = np.empty(2 * T)
            L.ising_glauber(12, 1.0 / temp, 3000, T, 1, int(rng.integers(2 ** 63)), out)
            ab = out.reshape(T, 2)
            word = ((ab[:, 0] < 0) * 2 + (ab[:, 1] < 0)).astype(np.uint8)
            K = 4
            a = core.test_anchor(word, K)
            r = ro_test(word, K, a, int(rng.integers(2 ** 63)))
            dep, _ = core.route_marks(word, a)
            persist = float(np.mean(dep[1:] == dep[:-1])) if len(dep) > 1 else np.nan
            cnt = np.bincount(dep, minlength=K); mm = len(dep)
            pmean = float((cnt * (cnt - 1)).sum() / (mm * (mm - 1))) if mm > 1 else np.nan
            mag = ab.sum(1) / 144.0
            row = dict(temperature=temp, trial=tr, abs_m=float(np.abs(mag).mean()), routes=r["m"] if r else 0,
                       persistence=persist, persistence_null=pmean, kl2=baselines.kl_forward_backward(word, K, 2),
                       sigma_exact=0.0, tau_int=baselines.tau_int(mag))
            row.update({k: (r[k] if r else np.nan) for k in TESTS})
            pz, ph = baselines.continuous_irreversibility_tests(mag, 99, rng)
            row["pb_ordinal"] = pz; row["pb_hvg"] = ph
            trials.append(row)
    write("physics_ising_trials.csv", trials)
    write("physics_ising_summary.csv", summarize(trials, ["temperature"], ["abs_m", "routes", "persistence", "persistence_null", "kl2", "tau_int"]))


def brownian(L, n_traj=200, T=1200):
    trials = []
    V0, temp, dt, every = 1.0, 1.0, 1e-3, 50
    for F in (0.0, 2.0, 4.0, 6.0, 8.0):
        rng = np.random.default_rng([ROOT, 3, int(F * 10)])
        for tr in range(n_traj):
            x = np.empty(T)
            L.brownian_tilted(V0, F, temp, dt, 5000, T, every, int(rng.integers(2 ** 63)), x)
            v = (x[-1] - x[0]) / ((T - 1) * every * dt)
            word = np.floor(4 * (x - np.floor(x))).astype(np.uint8)
            K = 4
            a = core.test_anchor(word, K)
            r = ro_test(word, K, a, int(rng.integers(2 ** 63)))
            row = dict(force=F, trial=tr, velocity=v, sigma_rate=F * v / temp, routes=r["m"] if r else 0,
                       kl2=baselines.kl_forward_backward(word, K, 2), sym_flux=baselines.cycle_flux(word, K))
            row.update({k: (r[k] if r else np.nan) for k in TESTS})
            pz, ph = baselines.continuous_irreversibility_tests(np.sin(2 * np.pi * x), 99, rng)
            row["pb_ordinal"] = pz; row["pb_hvg"] = ph
            trials.append(row)
    write("physics_brownian_trials.csv", trials)
    write("physics_brownian_summary.csv", summarize(trials, ["force"], ["velocity", "sigma_rate", "routes", "kl2", "sym_flux"]))


if __name__ == "__main__":
    L = plib()
    t0 = time.time()
    asep(L); print("asep", time.time() - t0, flush=True)
    ising(L); print("ising", time.time() - t0, flush=True)
    brownian(L); print("brownian", time.time() - t0, flush=True)
