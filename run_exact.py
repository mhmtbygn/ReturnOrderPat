"""Exact conditional p-values by enumerating every distinct block order, compared with
the compiled Monte Carlo p-values (B = 199 and B = 9,999) on the same words.

For each word and order the exact upper-tail probability P(T >= T_obs) is computed
over all distinct block orders (uniform over labelled orders gives each distinct order
the same weight).  The Monte Carlo p-value is (1 + #{T_b >= T_obs})/(B + 1) from
returnorder.c (rop_test).  Its expectation given the exact p is (1 + B p)/(B + 1) and its
binomial standard error is sqrt(B p (1 - p))/(B + 1).
"""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from eeg_common import SEED, write_csv
from returnorder_moments import ReturnOrderExt, cut_positions, test_anchor

EXACT_SEED = SEED + 200
HAND = ("ABABACABACACA", "ABACACABABACA", "AABAACAADAABAA", "AABAABAACAACAA",
        "ABACABACADABA", "AABCAADBAABCAADBAA")


def letters(s):
    return np.fromiter((ord(c)-65 for c in s), dtype=np.int64)


def blocks_of(word, a, order):
    where = cut_positions(word, a, order)
    if len(where) < 2:
        return None
    prefix = tuple(word[:where[0]+1]); suffix = tuple(word[where[-1]+1:])
    blocks = [tuple(word[l+1:r+1]) for l, r in zip(where[:-1], where[1:])]
    return prefix, blocks, suffix


def family(rng, n_random):
    words = [letters(s) for s in HAND]
    tries = 0
    while len(words) < len(HAND) + n_random:
        tries += 1
        w = rng.choice(4, size=int(rng.integers(16, 30)), p=[.5, .2, .15, .15])
        if test_anchor(w, 4) != 0:
            continue
        ok = True
        for order in (1, 2):
            b = blocks_of(w, 0, order)
            # 3-8 permutable blocks, at least three distinct blocks carrying marks
            if b is None or not 3 <= len(b[1]) <= 8 or len({x for x in b[1] if len(x) > 1}) < 3:
                ok = False
        if ok:
            words.append(w)
    return words


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    ap.add_argument("--random-words", type=int, default=14)
    ap.add_argument("--repeats", type=int, default=200)
    args = ap.parse_args()
    ext = ReturnOrderExt(args.build)
    rng = np.random.default_rng(EXACT_SEED)
    words = family(rng, args.random_words)
    k = 4
    rows, rep_rows = [], []
    for w_id, word in enumerate(words):
        a = test_anchor(word, k)
        for order in (1, 2):
            parts = blocks_of(word, a, order)
            if parts is None:      # fewer than two cuts: no permutable blocks at this order
                continue
            prefix, blocks, suffix = parts
            distinct = sorted(set(permutations(blocks)))
            labelled = int(np.prod(np.arange(1, len(blocks)+1)))
            T = np.array([ext.stat(np.array(prefix + sum(p, ()) + suffix), a, k) for p in distinct])
            obs = ext.stat(word, a, k)
            p_exact = (T >= obs[None, :]).mean(axis=0)
            # exact law of the Bonferroni-combined p is not needed; report component tails
            base = dict(word_id=w_id, word="".join("ABCD"[s] for s in word), length=len(word),
                        order=order, anchor="ABCD"[a], blocks=len(blocks),
                        distinct_blocks=len(set(blocks)), labelled_orders=labelled,
                        distinct_orders=len(distinct), T_all=obs[0], T_adj=obs[1],
                        exact_p_all=p_exact[0], exact_p_adj=p_exact[1],
                        exact_mean_T_all=T[:, 0].mean(), exact_var_T_all=T[:, 0].var())
            for B in (199, 9999):
                seed = int(rng.integers(0, 2**63))
                stats, nb = ext.test(word, a, order, B, seed, k)
                for s, name in ((0, "all"), (1, "adj")):
                    p = p_exact[s]
                    expect = (1 + B*p)/(B+1)
                    se = np.sqrt(B*p*(1-p))/(B+1)
                    base.update({f"mc{B}_seed": seed, f"mc{B}_p_{name}": stats[s, 1],
                                 f"mc{B}_expected_p_{name}": expect, f"mc{B}_se_{name}": se,
                                 f"mc{B}_z_{name}": (stats[s, 1]-expect)/se if se > 0 else np.nan,
                                 f"mc{B}_diff_{name}": stats[s, 1]-p})
            rows.append(base)
            # repeated B = 199 runs: calibration of the Monte Carlo p-value around the exact one
            for r in range(args.repeats):
                seed = int(rng.integers(0, 2**63))
                stats, _ = ext.test(word, a, order, 199, seed, k)
                rep_rows.append(dict(word_id=w_id, order=order, repeat=r, seed=seed,
                                     p_all=stats[0, 1], p_adj=stats[1, 1]))
    write_csv(args.output/"exact_pvalues.csv", rows)
    write_csv(args.output/"exact_mc_repeats.csv", rep_rows)
    summary = []
    for row in rows:
        reps = [r for r in rep_rows if r["word_id"] == row["word_id"] and r["order"] == row["order"]]
        for name in ("all", "adj"):
            mc = np.array([r[f"p_{name}"] for r in reps])
            summary.append(dict(word_id=row["word_id"], order=row["order"], statistic=name,
                                exact_p=row[f"exact_p_{name}"], expected_mc_p=row[f"mc199_expected_p_{name}"],
                                repeats=len(mc), mean_mc_p=mc.mean(), sd_mc_p=mc.std(ddof=1),
                                binomial_se=row[f"mc199_se_{name}"],
                                z_mean=(mc.mean()-row[f"mc199_expected_p_{name}"])/(row[f"mc199_se_{name}"]/np.sqrt(len(mc)))
                                if row[f"mc199_se_{name}"] > 0 else np.nan))
    write_csv(args.output/"exact_mc_summary.csv", summary)
    z = np.array([r[f"mc{B}_z_{n}"] for r in rows for B in (199, 9999) for n in ("all", "adj")])
    z = z[np.isfinite(z)]
    meta = dict(words=len(words), tests=len(rows), seed=EXACT_SEED, repeats=args.repeats,
                max_abs_z_single_runs=float(np.abs(z).max()), mean_z_single_runs=float(z.mean()),
                frac_abs_z_gt_2=float(np.mean(np.abs(z) > 2)),
                max_abs_diff_B9999=float(max(abs(r[f"mc9999_diff_{n}"]) for r in rows for n in ("all", "adj"))),
                max_abs_diff_B199=float(max(abs(r[f"mc199_diff_{n}"]) for r in rows for n in ("all", "adj"))),
                max_blocks=int(max(r["blocks"] for r in rows)),
                tests_with_repeated_blocks=int(sum(r["distinct_blocks"] < r["blocks"] for r in rows)))
    (args.output/"exact_pvalues_summary.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
