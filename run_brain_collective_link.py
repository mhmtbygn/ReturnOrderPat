"""Link to an original method code: ReturnOrder applied to the real pre-histogram symbol
sequence of the archived Brain Collective extractor (brain_collective_pat.m, ported in
returnorder.brain_collective).

For one record (the predefined illustration record), the four rank streams that
brain_collective() passes to histogram() are rebuilt (argsort of the per-window channel
scores, row-major), the concatenated normalized bigram histograms are checked to equal
brain_collective(x) exactly, and the ReturnOrder tensor and the order-1/order-2 tests
(B = 199, seeds from default_rng(SEED + 600)) are computed on each stream (alphabet:
14 channels).  This module uses the Brain Collective extractor only; BioTWavePat, DRLobish, CodonPat
and MotifMiner are run separately from ext/baselines/.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from eeg_common import SEED, load_signals, read_csv, write_csv
from returnorder import CHANNELS, ReturnOrder, brain_collective, histogram
from returnorder_moments import extract_routes, pair_moments, test_anchor

LINK_SEED = SEED + 600
STREAMS = ("independence", "integration", "chaos", "collective")


def brain_collective_streams(x):
    """Same arithmetic as returnorder.brain_collective, returning the rank streams."""
    eps = 1e-12
    windows = np.lib.stride_tricks.sliding_window_view(x, 6, axis=0)
    centered = windows - windows.mean(axis=-1, keepdims=True)
    cov = centered @ centered.transpose(0, 2, 1) / 6
    variance = np.diagonal(cov, axis1=1, axis2=2)
    ind_raw = variance / (variance.mean(axis=1, keepdims=True) + eps)
    ind = ind_raw / (1 + ind_raw)
    abs_cov = np.abs(cov)
    np.einsum("nii->ni", abs_cov)[:] = 0
    row_sum = abs_cov.sum(axis=2)
    integ = row_sum / (row_sum.sum(axis=1, keepdims=True) + eps)
    p = abs_cov / (row_sum[:, :, None] + eps)
    chaos = -(p * np.log(p + eps)).sum(axis=2) / (np.log(x.shape[1]-1 + eps) + eps)
    prod = ind * integ * (1-chaos)
    collective = prod / (1+prod+eps)
    return [np.argsort(-m, axis=1, kind="stable").ravel() for m in (ind, integ, chaos, collective)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    ap.add_argument("--draws", type=int, default=199)
    args = ap.parse_args()
    op = ReturnOrder(args.build)
    record = read_csv(args.original/"sensor_order_example.csv")[0]["file"]
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    x = signals[names.index(record)]
    streams = brain_collective_streams(x)
    k = x.shape[1]
    rebuilt = np.concatenate([histogram(s, 2, k)/(len(s)-1) for s in streams])
    identical = bool(np.array_equal(rebuilt, brain_collective(x)))
    if not identical:
        raise AssertionError("rank streams do not reproduce brain_collective(x)")
    rng = np.random.default_rng(LINK_SEED)
    summary, cells = [], []
    for name, s in zip(STREAMS, streams):
        a = test_anchor(s, k)
        r = extract_routes(s, a)
        row = dict(file=record, stream=name, symbols=len(s), alphabet=k, anchor=CHANNELS[a],
                   anchor_rule="most frequent symbol, lowest label on ties",
                   symbol_counts_equal=bool(len(set(np.bincount(s, minlength=k))) == 1),
                   complete_routes=r["m"], empty_routes=len(r["empty"]))
        for order in (1, 2):
            seed = int(rng.integers(0, 2**63))
            stats, anchor, blocks = op.test(s, order, args.draws, seed, k=k)
            row.update({f"order{order}_seed": seed, f"order{order}_blocks": blocks,
                        f"order{order}_T_all": stats[0, 0], f"order{order}_T_adj": stats[1, 0],
                        f"order{order}_p_all": stats[0, 1], f"order{order}_p_adj": stats[1, 1],
                        f"order{order}_p": min(1.0, 2*stats[:, 1].min())})
        summary.append(row)
        score, support, lag = op.features(s, k=k)
        for pm in pair_moments(s, a, 1, k):
            cells.append(dict(stream=name, anchor=CHANNELS[a], first=CHANNELS[pm["i"]], second=CHANNELS[pm["j"]],
                              support=pm["support"], R_star=score[a, pm["i"], pm["j"]], L=lag[a, pm["i"], pm["j"]],
                              D=pm["D"], Var_D=pm["Var_D"], Z=pm["Z"], status=pm["status"]))
    write_csv(args.output/"brain_collective_link.csv", summary)
    write_csv(args.output/"brain_collective_link_cells.csv", cells)
    meta = dict(record=record, histogram_reproduced_exactly=identical, seed=LINK_SEED, draws=args.draws,
                available_original_extractors=["brain_collective_pat.m (ported: returnorder.brain_collective)",
                                               "ana_2.m (pyramid_pat/NCA/kNN driver; pyramid_pat itself absent)"],
                not_available=["BioTWavePat", "DRLobish", "CodonPat", "MotifMiner"])
    (args.output/"brain_collective_link_meta.json").write_text(json.dumps(meta, indent=2)+"\n")
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
