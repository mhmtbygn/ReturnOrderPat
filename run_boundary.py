"""Boundary control: circular FFT band projection vs predefined reflection padding.

1. Exact symbolic time reversal is checked for both encoders on all segments, all five
   bands and hops 2, 4, 8 (word of reversed EEG == reversed word).
2. Symbol agreement between the two encoders (fraction of identical symbols).
3. Alpha order-1 and order-2 conditional tests (B = 199) on the reflection words at
   hops 2, 4, 8 with seeds drawn from numpy default_rng(SEED + 300) in the fixed order
   file -> hop -> order; rejection overlap with the circular results of the original runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from eeg_common import SEED, load_signals, read_csv, write_csv
from returnorder import BAND_NAMES, K, ReturnOrder, encode_eeg
from returnorder_boundary import PAD, encode_eeg_reflect

BOUNDARY_SEED = SEED + 300
HOPS = (2, 4, 8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    ap.add_argument("--draws", type=int, default=199)
    args = ap.parse_args()
    op = ReturnOrder(args.build)
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    hop4 = {(r["file"], int(r["condition_order"])): float(r["p"])
            for r in read_csv(args.original/"eeg_null_tests.csv") if r["band"] == "alpha"}
    other = {(r["file"], int(r["hop"]), int(r["order"])): float(r["p"])
             for r in read_csv(args.original/"alpha_hop_tests.csv")}
    rng = np.random.default_rng(BOUNDARY_SEED)
    rev_fail = {"circular": [], "reflect": []}
    agree_rows, test_rows = [], []
    for idx, name in enumerate(names):
        x = signals[idx]
        for hop in HOPS:
            circ, _ = encode_eeg(x, hop)
            refl, _ = encode_eeg_reflect(x, hop)
            if not np.array_equal(circ, encode_eeg(x[::-1], hop)[0][:, ::-1]):
                rev_fail["circular"].append((name, hop))
            if not np.array_equal(refl, encode_eeg_reflect(x[::-1], hop)[0][:, ::-1]):
                rev_fail["reflect"].append((name, hop))
            for b, band in enumerate(BAND_NAMES):
                same = circ[b] == refl[b]
                edge = max(1, 128//hop)   # symbols within 1 s of either end
                agree_rows.append(dict(file=name, label=int(labels[idx]), hop=hop, band=band,
                                       symbols=len(same), agreement=float(same.mean()),
                                       agreement_edges=float(np.r_[same[:edge], same[-edge:]].mean()),
                                       agreement_interior=float(same[edge:-edge].mean())))
            word = refl[2]
            for order in (1, 2):
                seed = int(rng.integers(0, 2**63))
                stats, anchor, blocks = op.test(word, order, args.draws, seed)
                p = min(1.0, 2*stats[:, 1].min())
                p_circ = hop4[(name, order)] if hop == 4 else other[(name, hop, order)]
                test_rows.append(dict(file=name, label=int(labels[idx]), hop=hop, order=order,
                                      anchor_reflect=int(anchor), anchor_circular=int(np.argmax(np.bincount(circ[2], minlength=K))),
                                      p_reflect=p, p_all_reflect=stats[0, 1], p_adj_reflect=stats[1, 1],
                                      blocks_reflect=blocks, seed=seed, p_circular=p_circ,
                                      reject_reflect=int(p <= .05), reject_circular=int(p_circ <= .05),
                                      variable_reflect=bool(stats[:, 3].max() > 1e-12)))
    write_csv(args.output/"boundary_agreement.csv", agree_rows)
    write_csv(args.output/"boundary_tests.csv", test_rows)
    summ = []
    for hop in HOPS:
        for order in (1, 2):
            for subset in ("all", "clean", "artifact"):
                rows = [r for r in test_rows if r["hop"] == hop and r["order"] == order and
                        (subset == "all" or (r["label"] == 0) == (subset == "clean"))]
                rr = np.array([r["reject_reflect"] for r in rows], bool)
                rc = np.array([r["reject_circular"] for r in rows], bool)
                summ.append(dict(hop=hop, order=order, subset=subset, n=len(rows),
                                 rejected_reflect=int(rr.sum()), rejected_circular=int(rc.sum()),
                                 both=int((rr & rc).sum()), only_reflect=int((rr & ~rc).sum()),
                                 only_circular=int((~rr & rc).sum()), neither=int((~rr & ~rc).sum()),
                                 same_anchor=int(sum(r["anchor_reflect"] == r["anchor_circular"] for r in rows)),
                                 variable_reflect=int(sum(r["variable_reflect"] for r in rows))))
    write_csv(args.output/"boundary_summary.csv", summ)
    agree = []
    for hop in HOPS:
        for band in BAND_NAMES:
            rows = [r for r in agree_rows if r["hop"] == hop and r["band"] == band]
            v = np.array([r["agreement"] for r in rows])
            agree.append(dict(hop=hop, band=band, n=len(rows), mean_agreement=v.mean(),
                              median_agreement=np.median(v), min_agreement=v.min(),
                              identical_words=int(np.sum(v == 1)),
                              mean_agreement_edges=np.mean([r["agreement_edges"] for r in rows]),
                              mean_agreement_interior=np.mean([r["agreement_interior"] for r in rows])))
    write_csv(args.output/"boundary_agreement_summary.csv", agree)
    meta = dict(pad_samples=PAD, pad_mode="numpy.pad reflect (whole-sample symmetric)",
                padded_length=640+2*PAD, frequency_resolution_hz=128/(640+2*PAD),
                seed=BOUNDARY_SEED, draws=args.draws,
                reversal_checks_per_encoder=len(names)*len(HOPS),
                reversal_failures_circular=len(rev_fail["circular"]),
                reversal_failures_reflect=len(rev_fail["reflect"]),
                failures=rev_fail)
    (args.output/"boundary_meta.json").write_text(json.dumps(meta, indent=2)+"\n")
    for r in summ:
        if r["subset"] == "all":
            print(r)


if __name__ == "__main__":
    main()
