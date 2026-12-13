"""Direct, exhaustive, and archive-wide checks for the compiled operator."""
import argparse
from itertools import product, permutations
from pathlib import Path
import unittest

import numpy as np
from scipy.io import loadmat

from returnorder import ReturnOrder, brain_collective, encode_eeg, histogram


def brute_marks(word, anchor):
    cuts = np.flatnonzero(word == anchor)
    return ([word[l+1] for l, r in zip(cuts[:-1], cuts[1:]) if r-l > 1],
            [word[r-1] for l, r in zip(cuts[:-1], cuts[1:]) if r-l > 1])


def brute_operator(word, k):
    score = np.zeros((k, k, k))
    support = np.zeros_like(score)
    lag = np.zeros_like(score)
    for a in range(k):
        for marks in brute_marks(word, a):
            m = len(marks)
            for i, j in product(range(k), repeat=2):
                if i == j:
                    continue
                preceding = sum(u == i and v == j for p, u in enumerate(marks) for v in marks[p+1:])
                following = sum(u == j and v == i for p, u in enumerate(marks) for v in marks[p+1:])
                count = marks.count(i)*marks.count(j)
                if count:
                    score[a, i, j] += (preceding-following)/(2*count)
                    support[a, i, j] += count
                if m > 1:
                    pairs = list(zip(marks[:-1], marks[1:]))
                    lag[a, i, j] += (pairs.count((i, j))-pairs.count((j, i)))/(2*(m-1))
    return score, support, lag


def letters(word):
    return np.fromiter((ord(c)-65 for c in word), dtype=int)


class ReturnOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.operator = ReturnOrder(Path(__file__).parent/".build")

    def test_short_words_against_pair_enumeration(self):
        for length in range(1, 8):
            for w in product(range(3), repeat=length):
                w = np.asarray(w)
                for compiled, reference in zip(self.operator.features(w, 3), brute_operator(w, 3)):
                    np.testing.assert_allclose(compiled, reference, atol=1e-14)

    def test_certificates_at_arbitrary_motif_order(self):
        for width in range(1, 11):
            a = "A"*width
            x, y = letters(a+"B"+a+"C"+a), letters(a+"C"+a+"B"+a)
            # Count observed motifs sparsely, including orders whose full cube is large.
            for order in range(1, width+1):
                hx = sorted(tuple(x[i:i+order]) for i in range(len(x)-order+1))
                hy = sorted(tuple(y[i:i+order]) for i in range(len(y)-order+1))
                self.assertEqual(hx, hy)
            self.assertEqual(self.operator.features(x, 3)[0][0, 1, 2], 1)
            self.assertEqual(self.operator.features(y, 3)[0][0, 1, 2], -1)
        words = [letters("A"+"A".join(m)+"A") for m in ("BBCBCC", "BCCBBC")]
        for order in (1, 2, 3):
            np.testing.assert_array_equal(histogram(words[0], order, 3), histogram(words[1], order, 3))
        for word, value in zip(words, (7/9, 1/9)):
            self.assertAlmostEqual(self.operator.features(word, 3)[0][0, 1, 2], value)

    def test_reversal_and_relabelling(self):
        rng = np.random.default_rng(510)
        for _ in range(100):
            x, p = rng.integers(6, size=120), rng.permutation(6)
            orig, support, lag = self.operator.features(x)
            backwards, reversed_support, reversed_lag = self.operator.features(x[::-1])
            self.assertLessEqual(abs(orig).max(), 1.0)
            np.testing.assert_array_equal(orig, -orig.transpose(0, 2, 1))
            np.testing.assert_array_equal(orig, -backwards)
            np.testing.assert_array_equal(lag, -reversed_lag)
            np.testing.assert_array_equal(support, reversed_support)
            transformed = self.operator.features(p[x])[0]
            np.testing.assert_array_equal(orig, transformed[np.ix_(p, p, p)])

    def test_surrogates_keep_counts_and_boundaries(self):
        rng = np.random.default_rng(14)
        for _ in range(160):
            x = rng.integers(4, size=160)
            for order in (1, 2):
                for seed in (0, 8, 17):
                    y = self.operator.surrogate(x, 0, order, seed, 4)
                    np.testing.assert_array_equal(x[:order], y[:order])
                    np.testing.assert_array_equal(x[-order:], y[-order:])
                    for width in range(1, order+2):
                        np.testing.assert_array_equal(histogram(x, width, 4), histogram(y, width, 4))

    def test_exact_orbit_and_null_moment(self):
        x = letters("AABAACAADAABAA")
        start = np.flatnonzero((x[1:] == 0) & (x[:-1] == 0)) + 1
        blocks = [tuple(x[l+1:r+1]) for l, r in zip(start[:-1], start[1:])]
        expected = {tuple(x[:start[0]+1])+sum(p, ())+tuple(x[start[-1]+1:])
                    for p in permutations(blocks)}
        got = {tuple(self.operator.surrogate(x, 0, 2, seed, 4)) for seed in range(500)}
        self.assertEqual(got, expected)
        w = set(permutations([1, 1, 2, 2, 2]))
        d = [sum((i == 1 and j == 2)-(i == 2 and j == 1)
                 for p, i in enumerate(perm) for j in perm[p+1:]) for perm in w]
        self.assertEqual(np.mean(d), 0)
        self.assertEqual(np.var(d), 2*3*(2+3+1)/3)

    def test_degenerate_path(self):
        x = np.zeros(160, dtype=int)
        for order in (1, 2):
            summary, anchor, _ = self.operator.test(x, order, 199, 42)
            self.assertEqual(anchor, 0)
            np.testing.assert_array_equal(summary[:, 1], [1, 1])

    def test_brain_collective_port(self):
        x = np.random.default_rng(9).normal(size=(37, 14))
        features = []
        for t in range(len(x)-5):
            w = x[t:t+6].copy()
            w -= w.mean(axis=0)
            cov = w.T @ w/6
            v = np.diag(cov)
            ind = v/(v+v.mean()+1e-12)
            off = np.abs(cov) - np.diag(v)
            sum_all = off.sum()
            columns = []
            for i in range(14):
                row = off[i]
                total = row.sum()
                p = row/(total+1e-12)
                integ = total/(sum_all+1e-12)
                entropy = -sum(p*np.log(p+1e-12))/(np.log(13+1e-12)+1e-12)
                prod = ind[i]*integ*(1-entropy)
                columns.append((ind[i], integ, entropy, prod/(1+prod+1e-12)))
            features.append(np.argsort(-np.array(columns), axis=0, kind="stable"))
        expected = np.concatenate([histogram(col.ravel(), 2, 14)/(col.size-1)
                                   for col in np.asarray(features).transpose(2, 0, 1)])
        np.testing.assert_allclose(brain_collective(x), expected, atol=1e-14)


def audit_reversal(dataset):
    for path in sorted(dataset.glob("*.mat")):
        x = loadmat(path, variable_names=["data"])["data"].T
        forward, power = encode_eeg(x)
        backward, reversed_power = encode_eeg(x[::-1])
        np.testing.assert_array_equal(forward, backward[:, ::-1], err_msg=path.name)
        np.testing.assert_allclose(power, reversed_power, atol=1e-12)
    print("Verified exact symbolic time reversal for all supplied EEG segments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ReturnOrderTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.dataset:
        audit_reversal(args.dataset)
