"""Tests for the extension helpers (motif statistic and Euler-walk shuffle)."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import unittest

import numpy as np
from scipy.stats import chisquare

from returnorder import ReturnOrder, histogram
from returnorder_moments import ReturnOrderExt, test_anchor
from returnorder_extended import MotifTest, euler_shuffle

HERE = Path(__file__).resolve().parent


class ExtendedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mt, cls.ext, cls.op = MotifTest(HERE/".build"), ReturnOrderExt(HERE/".build"), ReturnOrder(HERE/".build")

    def test_same_permutation_stream_as_rop_test(self):
        rng = np.random.default_rng(3)
        for _ in range(100):
            w = rng.integers(5, size=150); a = test_anchor(w, 5)
            for order in (1, 2):
                seed = int(rng.integers(2**63))
                r = self.mt(w, a, order, 99, seed, 5)
                s, b = self.ext.test(w, a, order, 99, seed, 5)
                self.assertEqual((r["p_all"], r["p_adj"], r["blocks"]), (s[0, 1], s[1, 1], b))

    def test_chi2_with_one_draw(self):
        rng = np.random.default_rng(4)
        for _ in range(100):
            w = rng.integers(4, size=80); a = test_anchor(w, 4)
            for order in (1, 2):
                seed = int(rng.integers(2**63))
                y = self.op.surrogate(w, a, order, seed, 4)     # first draw of the stream
                r = self.mt(w, a, order, 1, seed, 4, lengths=(4,))
                h0, h1 = histogram(w, 4, 4).astype(float), histogram(y, 4, 4).astype(float)
                mu = (h0 + h1)/2
                pos = mu > 0
                chi0 = np.sum((h0[pos]-mu[pos])**2/mu[pos]); chi1 = np.sum((h1[pos]-mu[pos])**2/mu[pos])
                self.assertAlmostEqual(r["chi2_4"], chi0, places=9)
                self.assertEqual(r["p_4gram"], (1 + (chi1 >= chi0))/2)
                self.assertEqual(r["cells_4"], int(pos.sum()))

    def test_euler_shuffle_uniform_and_valid(self):
        rng = np.random.default_rng(5)
        for w in ([0, 1, 0, 2, 1, 0, 2, 0, 1], [0, 0, 1, 2, 0, 1, 1, 0, 2, 0], [2, 0, 1, 0, 0, 1, 2, 2, 0]):
            bg = Counter(zip(w[:-1], w[1:]))
            valid = {p for p in permutations(w) if p[0] == w[0] and Counter(zip(p[:-1], p[1:])) == bg}
            c = Counter(tuple(int(s) for s in euler_shuffle(w, rng)) for _ in range(20000))
            self.assertTrue(set(c) <= valid)
            self.assertEqual(set(c), valid)
            self.assertGreater(chisquare([c.get(x, 0) for x in sorted(valid)]).pvalue, 1e-4)
        for _ in range(200):
            w = rng.integers(4, size=int(rng.integers(2, 200)))
            y = euler_shuffle(w, rng)
            self.assertEqual(y[0], w[0]); self.assertEqual(y[-1], w[-1])
            np.testing.assert_array_equal(histogram(w, 2, 4), histogram(y, 2, 4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
