"""Comparator: local-motif statistics under the SAME block
ensembles, and the return-order statistics under the full first-order transition class.

(a) Stochastic return process, main family, delta in {0, 0.2, 0.4}, n in {160, 640}, orders 1
    and 2, 1,000 trajectories each.  The words and the per-test seeds are replayed from
    run_power.py (default_rng([7612126, condition, length])); the replay is checked against
    power_trials.csv (p_all and p_adjacent must match exactly).  For each test, the 4-gram and
    5-gram histograms of the observed word and of the B = 199 block permutations (the same
    permutations that rop_test draws for that seed) are compared with their mean over the
    B + 1 words: chi2 = sum_c (h_c - mu_c)^2 / mu_c, p = (1 + #{chi2_b >= chi2_obs})/(B + 1).
    Motif test: min(1, 2 min(p_4gram, p_5gram)).
(b) EEG alpha, hop 4, all 2,498 segments, orders 1 and 2, seeds from eeg_null_tests.csv.
(c) Full first-order class: T_all and T_adj recomputed on B = 199 uniform samples of all words
    with the same first symbol and the same directed bigram counts (Euler-walk shuffle,
    returnorder_extended.euler_shuffle), same anchor; main family, delta in {0, 0.2, 0.4},
    n in {160, 640}, seeds default_rng([7612726, condition, length]).
"""
import argparse
from pathlib import Path

import numpy as np

from eeg_common import SEED, load_signals, read_csv, wilson, write_csv
from returnorder import BAND_NAMES, K, encode_eeg
from returnorder_moments import ReturnOrderExt, test_anchor
from returnorder_extended import MotifTest, euler_shuffle
import run_power as rp

EULER_SEED = SEED + 700
DELTA_INDEX = (0, 2, 3)          # CONDITIONS indices for delta = 0, 0.2, 0.4 (main family)
LENGTH_INDEX = (0, 2)            # LENGTHS indices for n = 160, 640


def replay(di, ni, sims):
    """Yield (trial, word, seed_order1, seed_order2) exactly as run_power.stochastic_return."""
    cond = rp.CONDITIONS[di]
    chain = rp.stationary_float(cond)
    rng = np.random.default_rng([rp.POWER_SEED, di, ni])
    n = rp.LENGTHS[ni]
    for trial in range(sims):
        word = rp.simulate_word(rng, n, chain)
        seeds = [int(rng.integers(0, 2**63)) for _ in (1, 2)]
        yield trial, word, seeds


def rate_rows(rows, keys, tests):
    out = []
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    for key, sel in groups.items():
        n = len(sel)
        base = dict(zip(keys, key))
        for name, col in tests:
            k = sum(r[col] <= .05 for r in sel)
            lo, hi = wilson(k, n)
            out.append(dict(**base, test=name, n_sim=n, rejected=k, rate=k/n, mc_se=np.sqrt(k/n*(1-k/n)/n),
                            wilson_low=lo, wilson_high=hi, only_return=np.nan, only_motif=np.nan, neither=np.nan))
        rr = np.array([r["p_return"] <= .05 for r in sel]); rm = np.array([r["p_motif"] <= .05 for r in sel])
        out.append(dict(**base, test="overlap_return_vs_motif", n_sim=n, rejected=int((rr & rm).sum()),
                        rate=np.nan, mc_se=np.nan, wilson_low=np.nan, wilson_high=np.nan,
                        only_return=int((rr & ~rm).sum()), only_motif=int((~rr & rm).sum()),
                        neither=int((~rr & ~rm).sum())))
    return out


TESTS = (("return_combined", "p_return"), ("return_all_pairs", "p_all"), ("return_adjacent", "p_adj"),
         ("motif_4gram", "p_4gram"), ("motif_5gram", "p_5gram"), ("motif_combined", "p_motif"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    ap.add_argument("--draws", type=int, default=199)
    ap.add_argument("--simulations", type=int, default=1000)
    args = ap.parse_args()
    mt, ext = MotifTest(args.build), ReturnOrderExt(args.build)
    ref = {}
    for r in read_csv(args.original/"power_trials.csv"):
        if r["process"] == "main":
            ref[(float(r["delta"]), int(r["n"]), int(r["order"]), int(r["trial"]))] = (float(r["p_all"]), float(r["p_adjacent"]))
    syn, euler = [], []
    for di in DELTA_INDEX:
        delta = float(rp.CONDITIONS[di][2])
        for ni in LENGTH_INDEX:
            n = rp.LENGTHS[ni]
            erng = np.random.default_rng([EULER_SEED, di, ni])
            for trial, word, seeds in replay(di, ni, args.simulations):
                a = test_anchor(word, 4)
                for order, seed in zip((1, 2), seeds):
                    r = mt(word, a, order, args.draws, seed, 4)
                    if (r["p_all"], r["p_adj"]) != ref[(delta, n, order, trial)]:
                        raise AssertionError(f"replay mismatch delta={delta} n={n} order={order} trial={trial}")
                    syn.append(dict(delta=delta, n=n, order=order, trial=trial, seed=seed, blocks=r["blocks"],
                                    p_all=r["p_all"], p_adj=r["p_adj"], p_return=min(1.0, 2*min(r["p_all"], r["p_adj"])),
                                    chi2_4=r["chi2_4"], p_4gram=r["p_4gram"], cells_4=r["cells_4"],
                                    chi2_5=r["chi2_5"], p_5gram=r["p_5gram"], cells_5=r["cells_5"],
                                    p_motif=min(1.0, 2*min(r["p_4gram"], r["p_5gram"]))))
                # (c) full first-order class
                obs = ext.stat(word, a, 4)
                ge = np.zeros(2)
                for _ in range(args.draws):
                    ge += ext.stat(euler_shuffle(word, erng), a, 4) >= obs
                pe = (1 + ge)/(args.draws + 1)
                block = syn[-2]
                euler.append(dict(delta=delta, n=n, trial=trial, T_all=obs[0], T_adj=obs[1],
                                  p_all_euler=pe[0], p_adj_euler=pe[1], p_euler=min(1.0, 2*pe.min()),
                                  p_all_block=block["p_all"], p_adj_block=block["p_adj"], p_block=block["p_return"]))
            print(f"delta={delta} n={n} done", flush=True)
    write_csv(args.output/"motif_comparator_trials.csv", syn)
    write_csv(args.output/"motif_comparator_summary.csv", rate_rows(syn, ("delta", "n", "order"), TESTS))
    write_csv(args.output/"euler_class_trials.csv", euler)
    esum = []
    for delta in sorted({r["delta"] for r in euler}):
        for n in sorted({r["n"] for r in euler}):
            sel = [r for r in euler if r["delta"] == delta and r["n"] == n]
            for name, col in (("euler_combined", "p_euler"), ("euler_all_pairs", "p_all_euler"),
                              ("euler_adjacent", "p_adj_euler"), ("block_order1_combined", "p_block"),
                              ("block_order1_all_pairs", "p_all_block"), ("block_order1_adjacent", "p_adj_block")):
                k = sum(r[col] <= .05 for r in sel)
                lo, hi = wilson(k, len(sel))
                esum.append(dict(delta=delta, n=n, test=name, n_sim=len(sel), rejected=k, rate=k/len(sel),
                                 wilson_low=lo, wilson_high=hi))
            re_ = np.array([r["p_euler"] <= .05 for r in sel]); rb = np.array([r["p_block"] <= .05 for r in sel])
            esum.append(dict(delta=delta, n=n, test="overlap_euler_vs_block", n_sim=len(sel), rejected=int((re_ & rb).sum()),
                             rate=np.nan, wilson_low=np.nan, wilson_high=np.nan))
    write_csv(args.output/"euler_class_summary.csv", esum)

    # (b) EEG alpha hop 4
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    tests = {(r["file"], int(r["condition_order"])): r for r in read_csv(args.original/"eeg_null_tests.csv")
             if r["band"] == "alpha"}
    eeg = []
    for idx, name in enumerate(names):
        word = encode_eeg(signals[idx])[0][BAND_NAMES.index("alpha")]
        a = test_anchor(word, K)
        for order in (1, 2):
            t = tests[(name, order)]
            r = mt(word, a, order, args.draws, int(t["seed"]), K)
            if r["p_all"] != float(t["p_all"]) or r["p_adj"] != float(t["p_adjacent"]):
                raise AssertionError(f"EEG replay mismatch {name} {order}")
            eeg.append(dict(file=name, label=int(labels[idx]), order=order, seed=int(t["seed"]), blocks=r["blocks"],
                            p_all=r["p_all"], p_adj=r["p_adj"], p_return=float(t["p"]),
                            chi2_4=r["chi2_4"], p_4gram=r["p_4gram"], cells_4=r["cells_4"],
                            chi2_5=r["chi2_5"], p_5gram=r["p_5gram"], cells_5=r["cells_5"],
                            p_motif=min(1.0, 2*min(r["p_4gram"], r["p_5gram"])),
                            subset="clean" if labels[idx] == 0 else "artifact"))
    write_csv(args.output/"motif_comparator_eeg.csv", eeg)
    for r in eeg:
        r["all"] = "all"
    summ = rate_rows(eeg, ("all", "order"), TESTS) + rate_rows(eeg, ("subset", "order"), TESTS)
    for r in summ:
        r["subset"] = r.pop("all", r.get("subset"))
    write_csv(args.output/"motif_comparator_eeg_summary.csv",
              [{"subset": r["subset"], **{k: v for k, v in r.items() if k != "subset"}} for r in summ],
              fieldnames=["subset", "order", "test", "n_sim", "rejected", "rate", "mc_se", "wilson_low", "wilson_high",
                          "only_return", "only_motif", "neither"])


if __name__ == "__main__":
    main()
