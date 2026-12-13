"""Exhaustive verification of Theorems 1, 2 (route permutation) and A (order-r context blocks), engine checks.
Writes results_engine/theory_enumeration.csv and results_engine/theory_orderr.csv."""
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core
import theory

OUT = Path(__file__).resolve().parents[1] / "results_engine"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261211)


def direct_counts(dep, arr, K):
    """D+ + D- and J+ + J- per pair for a given route order, by brute force."""
    pr = core.pairs(K)
    XD, XJ = [], []
    for i, j in pr:
        d = 0; jj = 0
        for e in (dep, arr):
            m = len(e)
            for u in range(m):
                for v in range(u + 1, m):
                    d += (e[u] == i and e[v] == j) - (e[u] == j and e[v] == i)
            for u in range(m - 1):
                jj += (e[u] == i and e[u + 1] == j) - (e[u] == j and e[u + 1] == i)
        XD.append(d); XJ.append(jj)
    return np.array(XD + XJ, float)


rows = []
for m in range(2, 8):
    for rep in range(12):
        K = int(rng.integers(3, 5))
        dep = rng.integers(K, size=m).astype(np.uint8)
        arr = np.where(rng.random(m) < 0.5, dep, rng.integers(K, size=m)).astype(np.uint8)
        X = np.array([direct_counts(dep[list(p)].tolist(), arr[list(p)].tolist(), K) for p in itertools.permutations(range(m))])
        Sig, _ = core.moment_blocks(dep, arr, K)
        emp = np.cov(X.T, bias=True)
        rows.append(dict(m=m, K=K, rep=rep, orders=len(X), max_mean_abs=float(np.abs(X.mean(0)).max()),
                         max_cov_err=float(np.abs(emp - Sig).max()), rank=core.pinv_rank(Sig)[1],
                         n_coords=Sig.shape[0], min_eig=float(np.linalg.eigvalsh(Sig).min())))
        # engine: observed row equals the direct computation
        Dp, Dm, Jp, Jm = core.route_perm(dep, arr, K, 3, 1)
        assert np.allclose(np.hstack([Dp[0] + Dm[0], Jp[0] + Jm[0]]), X[0])
with open(OUT / "theory_enumeration.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("Theorems 1-2: max |mean| %.1e, max |cov err| %.1e over %d sets, %d orders" % (
    max(r["max_mean_abs"] for r in rows), max(r["max_cov_err"] for r in rows), len(rows), sum(r["orders"] for r in rows)))

# engine uniformity: 6 distinct routes, 200,000 permutations, chi-square over 720 orders
dep = np.arange(6, dtype=np.uint8); arr = dep.copy()
Dp, Dm, Jp, Jm = core.route_perm(dep, arr, 6, 200000, 77)
key = np.hstack([Dp[1:], Jp[1:]])
_, cnt = np.unique(key, axis=0, return_counts=True)
e = 200000 / 720
chi = float(((cnt - e) ** 2 / e).sum())
print("engine uniformity: %d distinct orders, chi2 %.1f on %d df" % (len(cnt), chi, len(cnt) - 1))

# Theorem A: order r = 1, 2, 3, exhaustive over distinct block orders
rowsA = []
alph = 4
tested = 0
while tested < 240:
    r = [1, 2, 3][tested % 3]
    n = int(rng.integers(10, 22))
    w = rng.choice(alph, size=n, p=[0.5, 0.2, 0.15, 0.15]).tolist()
    a = 0
    pre, units, suf, tau = theory.decompose(w, a, r)
    if len(tau) < 3 or len(tau) - 1 > 7:
        continue
    blocks = [tuple(w[tau[k] + 1:tau[k + 1] + 1]) for k in range(len(tau) - 1)]
    P_, S_ = tuple(w[:tau[0] + 1]), tuple(w[tau[-1] + 1:])
    words = {P_ + sum(p, ()) + S_ for p in itertools.permutations(blocks)}
    for i, j in [(1, 2), (1, 3), (2, 3)]:
        f = theory.kernel(i, j)
        vals = []
        for x in words:
            x = list(x)
            pr2, un2, sf2, _ = theory.decompose(x, a, r)
            seq = pr2 + [q for u in un2 for q in u] + sf2
            D = sum(f(u, v) for s, u in enumerate(seq) for v in seq[s + 1:])
            J = sum(f(u, v) for u, v in zip(seq[:-1], seq[1:]))
            vals.append((D, J))
        vals = np.array(vals, float)
        pw = theory.path_weights(pre, units, suf, f)
        mD, vD = theory.moments_D(pw)
        mJ, vJ = theory.moments_J(pw)
        cDJ = theory.cov_DJ(pw, pw)
        emp = np.cov(vals.T, bias=True) if len(vals) > 1 else np.zeros((2, 2))
        rowsA.append(dict(order=r, n=n, units=len(blocks), route_units=pw["M"], distinct_words=len(words), pair=f"{i}{j}",
                          err_meanD=abs(vals[:, 0].mean() - mD), err_varD=abs(emp[0, 0] - vD),
                          err_meanJ=abs(vals[:, 1].mean() - mJ), err_varJ=abs(emp[1, 1] - vJ),
                          err_covDJ=abs(emp[0, 1] - cDJ), offsetD=mD, offsetJ=mJ))
    tested += 1
with open(OUT / "theory_orderr.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rowsA[0])); wr.writeheader(); wr.writerows(rowsA)
errs = {k: max(r[k] for r in rowsA) for k in ("err_meanD", "err_varD", "err_meanJ", "err_varJ", "err_covDJ")}
print("Theorem A over", len(rowsA), "cases (orders 1-3):", {k: "%.1e" % v for k, v in errs.items()})
print("nonzero J offsets:", sum(abs(r["offsetJ"]) > 1e-12 for r in rowsA), "nonzero D offsets:", sum(abs(r["offsetD"]) > 1e-12 for r in rowsA))
