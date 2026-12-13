"""Computational complexity: measured times and memory for the operators and tests.
Hardware is recorded in results_engine/bench_hardware.json.  Writes results_engine/bench_*.csv."""
import csv
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
from returnorder import ReturnOrder

OUT = Path(__file__).resolve().parents[1] / "results_engine"
op = ReturnOrder(Path(__file__).resolve().parent / ".build")
rng = np.random.default_rng(20261220)


def tensor_direct(w, K):
    """Direct call of the C core (the Python wrapper caps n at 16,384 for EEG use)."""
    arrays = tuple(np.zeros((K, K, K)) for _ in range(3))
    op.lib.rop_features(np.ascontiguousarray(w, np.uint8), len(w), K, *arrays)
    return arrays


def tmin(f, rep=3):
    best = np.inf
    for _ in range(rep):
        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    return best


def naive_tensor(word, K):
    """Direct pairwise enumeration of D for every anchor (quadratic in the number of routes)."""
    out = np.zeros((K, K, K))
    for a in range(K):
        dep, arr = core.route_marks(word, a)
        for e in (dep, arr):
            m = len(e)
            for u in range(m):
                for v in range(u + 1, m):
                    out[a, e[u], e[v]] += 1
    return out


rows = []
for K in (4, 6, 12):
    for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
        w = rng.integers(K, size=n).astype(np.uint8)
        a = core.test_anchor(w, K)
        dep, arr = core.route_marks(w, a)
        row = dict(K=K, n=n, routes=len(dep))
        row["tensor_C_s"] = tmin(lambda: tensor_direct(w, K), 3 if n < 10 ** 6 else 1)
        row["route_extract_numpy_s"] = tmin(lambda: core.route_marks(w, a), 3 if n < 10 ** 6 else 1)
        row["test_B199_s"] = tmin(lambda: core.route_perm(dep, arr, K, 199, 1), 1)
        row["joint_cov_s"] = tmin(lambda: core.moment_blocks(dep, arr, K), 1)
        row["naive_python_s"] = tmin(lambda: naive_tensor(w, K), 1) if n <= 10 ** 3 or (n <= 10 ** 4 and K >= 6) else np.nan
        row["tensor_memory_bytes"] = 3 * K ** 3 * 8
        rows.append(row)
        print(row, flush=True)
row_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
with open(OUT / "bench_scaling.csv", "w", newline="") as fh:
    w_ = csv.DictWriter(fh, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)

# permutations and scales
prow = []
w = rng.integers(6, size=10 ** 4).astype(np.uint8)
dep, arr = core.route_marks(w, core.test_anchor(w, 6))
for B in (99, 199, 999, 9999):
    prow.append(dict(item="permutations", value=B, seconds=tmin(lambda: core.route_perm(dep, arr, 6, B, 1), 1)))
for P in (1, 5, 10, 20):
    prow.append(dict(item="joint_dimension_pairs", value=P, seconds=tmin(lambda: np.linalg.eigh(np.eye(2 * P) + 0.1), 5)))
with open(OUT / "bench_misc.csv", "w", newline="") as fh:
    w_ = csv.DictWriter(fh, fieldnames=list(prow[0])); w_.writeheader(); w_.writerows(prow)

# Octave implementation of the operator (matlab/returnorderpat.m) for comparison
oct = []
mdir = Path(__file__).resolve().parents[1] / "matlab"
for n in (10 ** 3, 10 ** 4, 10 ** 5):
    code = (f"addpath('{mdir}'); rand('seed',1); w = floor(rand(1,{n})*6)+1; tic; [R,H,L]=returnorderpat(w,6); t=toc; "
            f"printf('%.6f\\n', t);")
    try:
        r = subprocess.run(["octave", "--no-gui", "--quiet", "--eval", code], capture_output=True, text=True, timeout=900)
        val = float(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        val = np.nan
    oct.append(dict(n=n, octave_tensor_s=val))
with open(OUT / "bench_octave.csv", "w", newline="") as fh:
    w_ = csv.DictWriter(fh, fieldnames=list(oct[0])); w_.writeheader(); w_.writerows(oct)
cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
(OUT / "bench_hardware.json").write_text(json.dumps(dict(platform=platform.platform(), python=platform.python_version(),
    numpy=np.__version__, cpu=[l for l in cpu.splitlines() if l.startswith(("Model name", "CPU(s)", "Thread"))],
    max_rss_kb=row_rss, octave=subprocess.run(["octave", "--version"], capture_output=True, text=True).stdout.splitlines()[0]), indent=1))
print(oct)
