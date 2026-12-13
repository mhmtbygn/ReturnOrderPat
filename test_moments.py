"""Exhaustive and randomized checks of the analytic route-permutation moments.

Run:  python test_moments.py            (unit tests)
      python test_moments.py --eeg-results results   (adds the EEG null-mean subset check)
"""
import os
import argparse
import csv
from itertools import permutations, product
import math
from pathlib import Path
import sys
import unittest

import numpy as np

from returnorder import ReturnOrder, histogram
from returnorder_moments import (ReturnOrderExt, block_moments, cut_positions, extract_routes,
                                 order1_closed_form, pair_kernels, pair_moments, route_blocks,
                                 tall_null_mean, test_anchor, zscore_matrices)

HERE = Path(__file__).resolve().parent
EEG_RESULTS = None


# ---------------- independent brute-force helpers (no use of module code) ----------------
def brute_marks(word, a):
    word = [int(s) for s in word]
    cuts = [t for t, s in enumerate(word) if s == a]
    dep, arr = [], []
    for l, r in zip(cuts[:-1], cuts[1:]):
        if r-l > 1:
            dep.append(word[l+1]); arr.append(word[r-1])
    return dep, arr


def brute_D(marks, i, j):
    marks = [int(s) for s in marks]
    return sum(int(u == i and v == j)-int(u == j and v == i)
               for p, u in enumerate(marks) for v in marks[p+1:])


def brute_blocks(word, a, order):
    word = [int(s) for s in word]
    if order == 1:
        cuts = [t for t, s in enumerate(word) if s == a]
    else:
        cuts = [t for t in range(1, len(word)) if word[t] == a and word[t-1] == a]
    if len(cuts) < 2:
        return list(word), [], []
    prefix = list(word[:cuts[0]+1])
    blocks = [tuple(word[l+1:r+1]) for l, r in zip(cuts[:-1], cuts[1:])]
    suffix = list(word[cuts[-1]+1:])
    return prefix, blocks, suffix


def enumerate_D(word, a, order, pairs):
    """All labelled block permutations -> array (n_perm, 2*len(pairs)) of (D+, D-)."""
    prefix, blocks, suffix = brute_blocks(word, a, order)
    perms = list(permutations(range(len(blocks)))) if blocks else [()]
    out = []
    for perm in perms:
        w = prefix + [s for p in perm for s in blocks[p]] + suffix if blocks else list(word)
        dep, arr = brute_marks(w, a)
        row = []
        for i, j in pairs:
            row += [brute_D(dep, i, j), brute_D(arr, i, j)]
        out.append(row)
    return np.asarray(out, dtype=float), blocks


def perm_sign_tensor(m):
    """eps[pi, u, v] = +1 if u precedes v under permutation pi (positions = perm)."""
    perms = np.array(list(permutations(range(m))))
    pos = np.argsort(perms, axis=1)          # position of route u
    return np.sign(pos[:, None, :] - pos[:, :, None]).astype(float)  # +1 if pos[v] > pos[u]


def random_antisymmetric(rng, m):
    a = rng.integers(-3, 4, size=(m, m)).astype(float)
    return np.triu(a, 1) - np.triu(a, 1).T


def letters(s):
    return np.fromiter((ord(c)-65 for c in s), dtype=int)


class MomentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = ReturnOrder(HERE/".build")
        cls.ext = ReturnOrderExt(HERE/".build")

    # 1. identity for arbitrary antisymmetric kernels, all labelled permutations, m <= 8
    def test_identity_random_kernels_exhaustive(self):
        rng = np.random.default_rng(101)
        for m in range(2, 9):
            eps = perm_sign_tensor(m)
            upper = np.triu(np.ones((m, m)), 1)
            for _ in range(3 if m < 8 else 1):
                f, g = random_antisymmetric(rng, m), random_antisymmetric(rng, m)
                Df = (eps*f*upper).sum(axis=(1, 2)); Dg = (eps*g*upper).sum(axis=(1, 2))
                obs, mean, cov = block_moments(np.stack([f, g]), np.arange(m), m)
                self.assertAlmostEqual(Df.mean(), 0, places=10)
                self.assertAlmostEqual(mean[0], 0)
                exact = np.cov(np.stack([Df, Dg]), bias=True)
                sf, sg = f.sum(1), g.sum(1)
                formula = ((f*g*upper).sum() + sf @ sg)/3
                np.testing.assert_allclose(exact[0, 1], formula, atol=1e-9)
                np.testing.assert_allclose(cov, exact, atol=1e-9)

    # 2. the three index-pair cases separately
    def test_pair_case_expectations(self):
        m = 5
        eps = perm_sign_tensor(m)
        same, shared_same, shared_cross, disjoint = set(), set(), set(), set()
        for u, v, w, z in product(range(m), repeat=4):
            if u >= v or w >= z:
                continue
            e = float(np.mean(eps[:, u, v]*eps[:, w, z]))
            common = {u, v} & {w, z}
            if (u, v) == (w, z):
                same.add(round(e, 12))
            elif not common:
                disjoint.add(round(e, 12))
            elif u == w or v == z:
                shared_same.add(round(e, 12))
            else:
                shared_cross.add(round(e, 12))
        self.assertEqual(same, {1.0})
        self.assertEqual(disjoint, {0.0})
        self.assertEqual(shared_same, {round(1/3, 12)})
        self.assertEqual(shared_cross, {round(-1/3, 12)})

    # 3. mark kernels on labelled routes, every pair, enumerated permutations of route order
    def test_mark_kernels_exhaustive(self):
        rng = np.random.default_rng(202)
        k = 4
        pairs = [(i, j) for i in range(k) for j in range(i+1, k)]
        for m in range(1, 9):
            for _ in range(4 if m < 8 else 1):
                dep, arr = rng.integers(k, size=m), rng.integers(k, size=m)
                vals = []
                for perm in permutations(range(m)):
                    d, a = dep[list(perm)], arr[list(perm)]
                    vals.append([x for i, j in pairs for x in (brute_D(list(d), i, j), brute_D(list(a), i, j))])
                vals = np.asarray(vals, dtype=float)
                exact_cov = np.cov(vals.T, bias=True)
                kern = pair_kernels(dep, arr, pairs, k)
                obs, mean, cov = block_moments(kern, np.arange(m), m)
                np.testing.assert_allclose(vals.mean(0), 0, atol=1e-12)
                np.testing.assert_allclose(cov, exact_cov, atol=1e-9)
                vp, vm, cv = order1_closed_form(dep, arr, k)
                for p, (i, j) in enumerate(pairs):
                    self.assertAlmostEqual(vp[i, j], exact_cov[2*p, 2*p])
                    self.assertAlmostEqual(vm[i, j], exact_cov[2*p+1, 2*p+1])
                    self.assertAlmostEqual(cv[i, j], exact_cov[2*p, 2*p+1])
                    # explicit single-mark law for each projection
                    ni, nj = np.sum(dep == i), np.sum(dep == j)
                    self.assertAlmostEqual(exact_cov[2*p, 2*p], ni*nj*(ni+nj+1)/3)

    # 4. identical marks on distinct routes; uniform over distinct orders = labelled uniform
    def test_identical_marks_and_distinct_orders(self):
        k = 3
        dep = np.array([1, 1, 2, 2, 1, 2]); arr = np.array([1, 2, 2, 1, 1, 2])
        pairs = [(1, 2)]
        lab = [(brute_D(list(dep[list(p)]), 1, 2), brute_D(list(arr[list(p)]), 1, 2))
               for p in permutations(range(6))]
        distinct = {tuple(zip(dep[list(p)], arr[list(p)])) for p in permutations(range(6))}
        dis = [(brute_D([d for d, _ in s], 1, 2), brute_D([a for _, a in s], 1, 2)) for s in distinct]
        lab, dis = np.asarray(lab, float), np.asarray(dis, float)
        np.testing.assert_allclose(lab.mean(0), dis.mean(0), atol=1e-12)
        np.testing.assert_allclose(np.cov(lab.T, bias=True), np.cov(dis.T, bias=True), atol=1e-12)
        _, _, cov = block_moments(pair_kernels(dep, arr, pairs, k), np.arange(6), 6)
        np.testing.assert_allclose(cov, np.cov(lab.T, bias=True), atol=1e-9)
        # route types repeat: (1,1) twice, (2,2) twice
        self.assertLess(len(distinct), math.factorial(6))

    # 5. low support and the single-mark special case
    def test_low_support_and_single_mark(self):
        k = 3
        r = pair_moments(letters("ABACA"), 0, 1, k)
        row = [x for x in r if (x["i"], x["j"]) == (1, 2)][0]
        self.assertEqual((row["H_plus"], row["H_minus"]), (1, 1))
        self.assertAlmostEqual(row["Var_plus"], 1); self.assertAlmostEqual(row["Var_minus"], 1)
        self.assertAlmostEqual(row["Cov_plus_minus"], 1); self.assertAlmostEqual(row["Var_D"], 4)
        self.assertAlmostEqual(row["Z"], 1.0)
        rng = np.random.default_rng(5)
        for _ in range(50):
            marks = rng.integers(1, 4, size=rng.integers(2, 30))
            word = np.concatenate([[0]] + [[s, 0] for s in marks])
            for row in pair_moments(word, 0, 1, 4):
                ni, nj = np.sum(marks == row["i"]), np.sum(marks == row["j"])
                v = ni*nj*(ni+nj+1)/3
                self.assertAlmostEqual(row["Var_plus"], v)
                self.assertAlmostEqual(row["Cov_plus_minus"], v)
                self.assertAlmostEqual(row["Var_D"], 4*v)

    # 6. zero support and zero variance are flagged, never silently zero
    def test_zero_support_and_zero_variance(self):
        rows = pair_moments(letters("ABABABA"), 0, 1, 3)
        row = [x for x in rows if (x["i"], x["j"]) == (1, 2)][0]
        self.assertEqual(row["status"], "zero_support"); self.assertTrue(np.isnan(row["Z"]))
        # one route with departure B and arrival C: H+ = H- = 0
        row = [x for x in pair_moments(letters("ABCA"), 0, 1, 3) if (x["i"], x["j"]) == (1, 2)][0]
        self.assertEqual(row["status"], "zero_support")
        # supported pair inside a single order-2 block: support > 0, variance 0
        w = letters("AABACAA")
        row = [x for x in pair_moments(w, 0, 2, 3) if (x["i"], x["j"]) == (1, 2)][0]
        self.assertGreater(row["support"], 0)
        self.assertEqual(row["status"], "zero_variance"); self.assertTrue(np.isnan(row["Z"]))
        self.assertEqual(row["E_D"], row["D"])
        c, wgt = zscore_matrices(w, 0, 2, 3)
        self.assertEqual(wgt[1, 2], 0)

    # 7. order-1 and order-2 block formulas against enumeration of all block orders of raw words
    def test_raw_word_block_enumeration(self):
        rng = np.random.default_rng(303)
        k = 4
        pairs = [(i, j) for i in range(1, k) for j in range(i+1, k)]
        checked = {1: 0, 2: 0}
        nonzero_mean = 0
        tries = 0
        while min(checked.values()) < 60 and tries < 20000:
            tries += 1
            n = int(rng.integers(6, 22))
            word = list(rng.choice(k, size=n, p=[.5, .2, .15, .15]))
            a = test_anchor(word, k)
            if a != 0:
                continue
            for order in (1, 2):
                _, blocks, _ = brute_blocks(word, 0, order)
                if not 2 <= len(blocks) <= 7 or checked[order] >= 60:
                    continue
                vals, _ = enumerate_D(word, 0, order, pairs)
                rows = pair_moments(np.asarray(word), 0, order, k, pairs)
                for p, r in enumerate(rows):
                    dsum = vals[:, 2*p] + vals[:, 2*p+1]
                    self.assertAlmostEqual(r["E_plus"], vals[:, 2*p].mean(), places=9)
                    self.assertAlmostEqual(r["E_minus"], vals[:, 2*p+1].mean(), places=9)
                    self.assertAlmostEqual(r["Var_plus"], vals[:, 2*p].var(), places=9)
                    self.assertAlmostEqual(r["Var_minus"], vals[:, 2*p+1].var(), places=9)
                    self.assertAlmostEqual(r["Cov_plus_minus"],
                                           np.mean((vals[:, 2*p]-vals[:, 2*p].mean())*(vals[:, 2*p+1]-vals[:, 2*p+1].mean())), places=9)
                    self.assertAlmostEqual(r["E_D"], dsum.mean(), places=9)
                    self.assertAlmostEqual(r["Var_D"], dsum.var(), places=9)
                    self.assertAlmostEqual(r["D"], vals[0, 2*p]+vals[0, 2*p+1], places=9)
                    if order == 2 and abs(r["E_D"]) > 0:
                        nonzero_mean += 1
                # analytic E[T_all] equals the exact mean over all block orders
                tm, tobs = tall_null_mean(np.asarray(word), 0, order, k)
                exact_t = []
                prefix, blocks, suffix = brute_blocks(word, 0, order)
                for perm in permutations(range(len(blocks))):
                    w = np.asarray(prefix + [s for q in perm for s in blocks[q]] + suffix)
                    exact_t.append(self.ext.stat(w, 0, k)[0])
                self.assertAlmostEqual(tm, np.mean(exact_t), places=9)
                self.assertAlmostEqual(tobs, self.ext.stat(np.asarray(word), 0, k)[0], places=9)
                checked[order] += 1
        self.assertEqual(checked, {1: 60, 2: 60})
        self.assertGreater(nonzero_mean, 0)   # order 2 means are not always zero

    # 8. time reversal swaps departure and arrival and negates D
    def test_reversal_law(self):
        rng = np.random.default_rng(404)
        for _ in range(300):
            k = int(rng.integers(3, 7))
            w = rng.integers(k, size=int(rng.integers(5, 120)))
            for a in range(k):
                f, b = extract_routes(w, a), extract_routes(w[::-1], a)
                np.testing.assert_array_equal(b["departure"], f["arrival"][::-1])
                np.testing.assert_array_equal(b["arrival"], f["departure"][::-1])
                n = len(w)
                np.testing.assert_array_equal(b["start"], (n-1-f["end"])[::-1])
                rf = {(r["i"], r["j"]): r for r in pair_moments(w, a, 1, k)}
                rb = {(r["i"], r["j"]): r for r in pair_moments(w[::-1], a, 1, k)}
                for key in rf:
                    self.assertEqual(rb[key]["D_plus"], -rf[key]["D_minus"])
                    self.assertEqual(rb[key]["D_minus"], -rf[key]["D_plus"])
                    self.assertAlmostEqual(rb[key]["Var_plus"], rf[key]["Var_minus"])
                    self.assertAlmostEqual(rb[key]["Var_D"], rf[key]["Var_D"])
                    if rf[key]["status"] == "ok":
                        self.assertAlmostEqual(rb[key]["Z"], -rf[key]["Z"])
            s, h, l = self.op.features(w, k)
            sb, hb, lb = self.op.features(w[::-1], k)
            np.testing.assert_array_equal(s, -sb); np.testing.assert_array_equal(h, hb)

    # 9. Proposition 2 construction for q = 1..12 (and the q+1 extension)
    def test_proposition2_construction(self):
        for q in range(1, 13):
            a = "A"*q
            x, y = letters(a+"B"+a+"C"+a), letters(a+"C"+a+"B"+a)
            self.assertEqual(len(x), len(y))
            np.testing.assert_array_equal(x[:q], y[:q]); np.testing.assert_array_equal(x[-q:], y[-q:])
            for j in range(1, q+2):
                hx = sorted(tuple(x[t:t+j]) for t in range(len(x)-j+1))
                hy = sorted(tuple(y[t:t+j]) for t in range(len(y)-j+1))
                self.assertEqual(hx, hy, (q, j))
            j = q+2
            self.assertNotEqual(sorted(tuple(x[t:t+j]) for t in range(len(x)-j+1)),
                                sorted(tuple(y[t:t+j]) for t in range(len(y)-j+1)))
            self.assertEqual(self.op.features(x, 3)[0][0, 1, 2], 1)
            self.assertEqual(self.op.features(y, 3)[0][0, 1, 2], -1)
            rx = [r for r in pair_moments(x, 0, 1, 3) if (r["i"], r["j"]) == (1, 2)][0]
            self.assertEqual(rx["R_star"], 1.0); self.assertEqual(rx["status"], "ok")

    # 10. analytic E[T_all] against long Monte Carlo runs of the compiled test
    def test_tall_mean_against_compiled_mc(self):
        rng = np.random.default_rng(505)
        zs = []
        for _ in range(40):
            w = rng.integers(5, size=120)
            a = test_anchor(w, 5)
            for order in (1, 2):
                stats, blocks = self.ext.test(w, a, order, 20000, int(rng.integers(2**63)), 5)
                tm, tobs = tall_null_mean(w, a, order, 5)
                self.assertAlmostEqual(tobs, stats[0, 0], places=9)
                if stats[0, 3] > 0:
                    zs.append((stats[0, 2]-tm)/np.sqrt(stats[0, 3]/20000))
        zs = np.asarray(zs)
        self.assertLess(np.max(np.abs(zs)), 4.5)
        self.assertLess(abs(zs.mean()), 0.6)

    # 11. compiled extension reproduces rop_test and the T_Z statistic
    def test_extension_consistency(self):
        rng = np.random.default_rng(606)
        for _ in range(100):
            k = 5
            w = rng.integers(k, size=150)
            a = test_anchor(w, k)
            for order in (1, 2):
                seed = int(rng.integers(2**63))
                s, _, b = self.op.test(w, order, 99, seed, k=k)
                c, wt = zscore_matrices(w, a, order, k)
                out = self.ext.test_full(w, a, order, 99, seed, k, c, wt)
                np.testing.assert_array_equal(out[:8], s.ravel())
                z = [r["Z"] for r in pair_moments(w, a, order, k) if r["status"] == "ok"]
                self.assertAlmostEqual(out[9], float(np.sum(np.square(z))), places=8)
            r = extract_routes(w, a)
            dobs, ge = self.ext.pair_perm(r["departure"], r["arrival"], k, 50, 3)
            for row in pair_moments(w, a, 1, k):
                self.assertEqual(dobs[row["i"], row["j"]], row["D"])
                self.assertGreaterEqual(ge[row["i"], row["j"]], 0)

    # 12. cut/block bookkeeping: every complete route inside one block or a fixed piece
    def test_routes_in_blocks(self):
        rng = np.random.default_rng(707)
        for _ in range(500):
            w = rng.choice(4, size=int(rng.integers(2, 200)), p=[.55, .15, .15, .15])
            for order in (1, 2):
                r = extract_routes(w, 0)
                block, nb = route_blocks(r, cut_positions(w, 0, order))
                self.assertEqual(len(block), r["m"])
                if order == 1:
                    self.assertTrue(np.all((block >= 0) | (nb < 1)))
            # categories cover the word exactly once together with the anchor visits
            r = extract_routes(w, 0)
            covered = np.zeros(len(w), int)
            covered[r["visits"]] += 1
            for s, e in zip(r["start"], r["end"]):
                covered[s:e+1] += 1
            for piece in (r["prefix"], r["suffix"]):
                if piece is not None:
                    covered[piece[0]:piece[1]+1] += 1
            np.testing.assert_array_equal(covered, 1)


class EEGNullMeanSubset(unittest.TestCase):
    """Analytic E[T_all] vs the Monte Carlo null_mean_all of the first 60 segments."""

    def test_eeg_subset(self):
        if EEG_RESULTS is None:
            self.skipTest("--eeg-results not given")
        from scipy.io import loadmat
        from returnorder import BAND_NAMES, encode_eeg, K
        rows = list(csv.DictReader(open(Path(EEG_RESULTS)/"eeg_null_tests.csv")))[:600]
        z = []
        cache = {}
        for r in rows:
            if r["file"] not in cache:
                x = loadmat(Path(DATASET)/r["file"], variable_names=["data"])["data"].T
                cache[r["file"]] = encode_eeg(x)[0]
            word = cache[r["file"]][BAND_NAMES.index(r["band"])]
            a = test_anchor(word, K)
            tm, tobs = tall_null_mean(word, a, int(r["condition_order"]), K)
            self.assertAlmostEqual(tobs, float(r["all_pairs"]), places=9)
            v = float(r["null_variance_all"])
            if v > 0:
                z.append((float(r["null_mean_all"])-tm)/np.sqrt(v/199))
        z = np.asarray(z)
        self.assertLess(abs(z.mean()), 0.3)
        self.assertLess(np.abs(z).max(), 5.0)


DATASET = None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eeg-results", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path(os.environ.get("RETURNORDER_DATA", "dataset")))
    args = parser.parse_args()
    EEG_RESULTS, DATASET = args.eeg_results, args.dataset
    suite = unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(MomentTests))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(EEGNullMeanSubset))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
