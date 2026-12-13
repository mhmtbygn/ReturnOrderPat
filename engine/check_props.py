#!/usr/bin/env python3
"""Exact checks of statements in the Mathematical Supplement that are not covered by check_theory.py / theory2.py:
(1) DET identity against direct diagonal-line counting on 400 random words, and DET constancy on order-1 ensembles;
(2) Hajek projection moments Var(L), Cov(D,L), Var(D-L) by enumerating all orders for small m;
(3) support-aware score: boundedness, antisymmetry, reversal oddness, one-route robustness bound 2/(n_i+1).
Writes results_engine/check_props.csv.  Usage: python3 -I engine/check_props.py"""
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402

OUT = HERE.parent / "results_engine" / "check_props.csv"
rng = np.random.default_rng(20261211)
rows = []


def det_direct(x, ell):
    n = len(x)
    R = (x[:, None] == x[None, :]) & ~np.eye(n, dtype=bool)
    tot = R.sum()
    on = 0
    for off in range(1, n):
        for d in (np.diagonal(R, off), np.diagonal(R, -off)):
            run = 0
            for v in list(d) + [False]:
                if v:
                    run += 1
                else:
                    if run >= ell:
                        on += run
                    run = 0
    return on / tot if tot else 0.0


def Nq(x, q):
    from collections import Counter
    c = Counter(tuple(x[i:i + q]) for i in range(len(x) - q + 1))
    return sum(v * (v - 1) for v in c.values())


def det_identity(x, ell):
    n1 = Nq(x, 1)
    return (ell * Nq(x, ell) - (ell - 1) * Nq(x, ell + 1)) / n1 if n1 else 0.0


# (1) DET identity
err = 0.0
for t in range(400):
    n = int(rng.integers(20, 120)); K = int(rng.integers(2, 6))
    x = rng.integers(0, K, n)
    for ell in (2, 3, 4):
        err = max(err, abs(det_direct(x, ell) - det_identity(x, ell)))
rows.append(dict(check="DET identity vs direct line count (400 words, l=2,3,4)", value=err, passed=err < 1e-12))

# DET(l) constant on order-r block ensembles when l <= r (here r = 2, l = 2), and not in general for l > r
def blocks_r(x, r):
    a = int(np.bincount(x, minlength=x.max() + 1).argmax())
    ends = [t for t in range(r - 1, len(x)) if all(x[t - i] == a for i in range(r))]
    if len(ends) < 3:
        return None
    pre = x[:ends[0] + 1]; suf = x[ends[-1] + 1:]
    return pre, [x[ends[k] + 1:ends[k + 1] + 1] for k in range(len(ends) - 1)], suf


def spread(r, ell, words=100):
    out, used = 0.0, 0
    for t in range(words * 5):
        x = rng.choice(3, 120, p=[0.5, 0.25, 0.25]).astype(np.uint8)
        b = blocks_r(x, r)
        if b is None:
            continue
        pre, blocks, suf = b
        vals = [det_identity(np.concatenate([pre] + [blocks[p] for p in rng.permutation(len(blocks))] + [suf]), ell) for _ in range(20)]
        out = max(out, max(vals) - min(vals)); used += 1
        if used == words:
            break
    return out


sp = spread(2, 2)
rows.append(dict(check="DET(l=2) spread over order-2 block permutations (100 words x 20)", value=sp, passed=sp < 1e-12))
sp1 = spread(1, 2)
rows.append(dict(check="DET(l=2) spread over order-1 block permutations (expected > 0: l > r)", value=sp1, passed=sp1 > 0))

# (2) projection moments
worst = 0.0
for t in range(30):
    m = int(rng.integers(4, 8))
    A = rng.normal(size=(m, m)); f = A - A.T
    s = f.sum(1); S = sum(f[u, v] ** 2 for u in range(m) for v in range(u + 1, m)); Q = float((s ** 2).sum())
    a = lambda p: (m + 1 - 2 * p) / (m - 1)
    Ds, Ls = [], []
    for perm in itertools.permutations(range(m)):
        pos = np.empty(m, int); pos[list(perm)] = np.arange(1, m + 1)
        D = sum(f[u, v] * np.sign(pos[v] - pos[u]) for u in range(m) for v in range(u + 1, m))
        L = sum(s[u] * a(pos[u]) for u in range(m))
        Ds.append(D); Ls.append(L)
    Ds, Ls = np.array(Ds), np.array(Ls)
    vL = Q * m * (m + 1) / (3 * (m - 1) ** 2); cDL = Q * (m + 1) / (3 * (m - 1)); vR = S / 3 - (m - 3) * Q / (3 * (m - 1) ** 2)
    e = max(abs(Ls.var() - vL), abs(np.mean(Ds * Ls) - cDL), abs((Ds - Ls).var() - vR), abs(Ds.var() - (S + Q) / 3))
    worst = max(worst, e / max(1.0, (S + Q) / 3))
rows.append(dict(check="Projection moments Var(L), Cov(D,L), Var(D-L), Var(D) (30 kernels, m=4..7, all orders)", value=worst, passed=worst < 1e-10))


# (3) support-aware score
def single_ratio(e, i, j):
    n = len(e); D = 0
    ci = cj = 0
    for v in e:
        if v == j:
            D += ci
            cj += 1
        elif v == i:
            D -= cj
            ci += 1
    H = ci * cj
    return (D / H if H else 0.0), ci, cj


rb_ok, rb_worst = True, 0.0
for t in range(2000):
    m = int(rng.integers(2, 40)); e = list(rng.integers(0, 4, m))
    r0, ni, nj = single_ratio(e, 0, 1)
    if ni == 0 or nj == 0:
        continue
    pos = int(rng.integers(0, m + 1)); e2 = e[:pos] + [0] + e[pos:]
    r1, _, _ = single_ratio(e2, 0, 1)
    bound = 2 / (ni + 1)
    rb_worst = max(rb_worst, abs(r1 - r0) / bound)
    rb_ok &= abs(r1 - r0) <= bound + 1e-12
rows.append(dict(check="One inserted route moves D/H by at most 2/(n_i+1) (2000 words); max ratio to bound", value=rb_worst, passed=rb_ok))

odd_ok, bnd_ok, anti_ok = True, True, True
for t in range(500):
    n = int(rng.integers(30, 200)); x = rng.integers(0, 5, n).astype(np.uint8)
    for lam in (4.0, 16.0, 64.0):
        for wf in (lambda H: H / (H + lam), lambda H: 1 - np.exp(-H / lam)):
            def sa(word):
                dep, arr = core.route_marks(word, 0)
                out = np.zeros((5, 5))
                for i in range(1, 5):
                    for j in range(1, 5):
                        if i == j:
                            continue
                        rp, a1, b1 = single_ratio(list(dep), i, j)
                        rm, a2, b2 = single_ratio(list(arr), i, j)
                        H = a1 * b1 + a2 * b2
                        out[i, j] = wf(H) * 0.5 * (rp + rm)
                return out
            s1 = sa(x); s2 = sa(x[::-1].copy())
            odd_ok &= np.allclose(s1, -s2)
            bnd_ok &= bool(np.all(np.abs(s1) <= 1 + 1e-12))
            anti_ok &= np.allclose(s1, -s1.T)
    if t >= 99:
        break
rows.append(dict(check="SA score bounded by 1 (100 words x 3 lambda x 2 weights)", value=float(bnd_ok), passed=bnd_ok))
rows.append(dict(check="SA score antisymmetric", value=float(anti_ok), passed=anti_ok))
rows.append(dict(check="SA score odd under raw time reversal", value=float(odd_ok), passed=odd_ok))

with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["check", "value", "passed"]); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
