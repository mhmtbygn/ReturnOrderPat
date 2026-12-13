"""EEG sampling-scale study: which word properties move with the rejection rate.

Re-uses the per-segment p-values of the original runs (no new randomization):
  hop 4: eeg_null_tests.csv (run_experiments.py), hops 2 and 8: alpha_hop_tests.csv
  (run_sensitivity.py).  Rejection means combined p <= 0.05, as in the paper.
Computes descriptors of every alpha word at hops 2, 4, 8 and of every band at hop 4.
All associations are descriptive (segments are not independent participants).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from eeg_common import load_signals, read_csv, write_csv
from returnorder import BAND_NAMES, K, REGIONS, encode_eeg
from returnorder_moments import cut_positions, extract_routes, tall_null_mean, test_anchor

HOPS = (2, 4, 8)
FS = 128
DESCRIPTORS = ("anchor_occupancy", "repeat_rate", "routes", "empty_routes", "blocks_order1",
               "blocks_order2", "support_total", "support_median", "supported_pairs",
               "mean_route_length", "distinct_symbols")


def describe(word, k=K):
    a = test_anchor(word, k)
    occ = np.bincount(word, minlength=k)/len(word)
    r = extract_routes(word, a)
    dep, arr = r["departure"], r["arrival"]
    supports = []
    for i in range(k):
        for j in range(i+1, k):
            if a in (i, j):
                continue
            supports.append(int(np.sum(dep == i)*np.sum(dep == j) + np.sum(arr == i)*np.sum(arr == j)))
    supports = np.array(supports)
    c1, c2 = cut_positions(word, a, 1), cut_positions(word, a, 2)
    d = dict(anchor=REGIONS[a], anchor_occupancy=occ[a], repeat_rate=float(np.mean(word[1:] == word[:-1])),
             routes=r["m"], empty_routes=len(r["empty"]),
             prefix_length=0 if r["prefix"] is None else r["prefix"][1]-r["prefix"][0]+1,
             suffix_length=0 if r["suffix"] is None else r["suffix"][1]-r["suffix"][0]+1,
             blocks_order1=max(len(c1)-1, 0), blocks_order2=max(len(c2)-1, 0),
             support_total=int(supports.sum()), support_median=float(np.median(supports)),
             supported_pairs=int(np.sum(supports > 0)),
             mean_route_length=float(np.mean(r["end"]-r["start"]+1)) if r["m"] else 0.0,
             distinct_symbols=int(np.sum(occ > 0)))
    for s, name in enumerate(REGIONS):
        d[f"occupancy_{name}"] = occ[s]
    return d, a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    args = ap.parse_args()
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    hop4 = {(r["file"], r["band"], int(r["condition_order"])): r
            for r in read_csv(args.original/"eeg_null_tests.csv")}
    other = {(r["file"], int(r["hop"]), int(r["order"])): r
             for r in read_csv(args.original/"alpha_hop_tests.csv")}
    seg_rows, band_rows = [], []
    for idx, name in enumerate(names):
        x = signals[idx]
        for hop in HOPS:
            words = encode_eeg(x, hop)[0]
            bands = range(len(BAND_NAMES)) if hop == 4 else (2,)
            for b in bands:
                word = words[b]
                d, a = describe(word)
                base = dict(file=name, label=int(labels[idx]), clean=int(labels[idx] == 0),
                            band=BAND_NAMES[b], hop=hop, block_ms=1000*hop/FS, symbols=len(word))
                for order in (1, 2):
                    if hop == 4:
                        ref = hop4[(name, BAND_NAMES[b], order)]
                        if int(ref["blocks"]) != d[f"blocks_order{order}"] or ref["anchor"] != d["anchor"]:
                            raise ValueError(f"block/anchor mismatch {name} {BAND_NAMES[b]} {order}")
                        base[f"p_order{order}"] = float(ref["p"])
                        base[f"p_all_order{order}"] = float(ref["p_all"])
                        base[f"p_adj_order{order}"] = float(ref["p_adjacent"])
                    else:
                        ref = other[(name, hop, order)]
                        base[f"p_order{order}"] = float(ref["p"])
                        base[f"p_all_order{order}"] = np.nan
                        base[f"p_adj_order{order}"] = np.nan
                    base[f"reject_order{order}"] = int(base[f"p_order{order}"] <= .05)
                    m, t = tall_null_mean(word, a, order, K)
                    base[f"T_all_order{order}"] = t
                    base[f"analytic_E_T_all_order{order}"] = m
                row = {**base, **d}
                if BAND_NAMES[b] == "alpha":
                    seg_rows.append(row)
                if hop == 4:
                    band_rows.append(row)
    write_csv(args.output/"eeg_scale_segments.csv", seg_rows)
    write_csv(args.output/"eeg_band_descriptors.csv", band_rows)

    # contingency of the two conditional tests
    cont = []
    for hop in HOPS:
        for subset, sel in (("all", lambda r: True), ("clean", lambda r: r["clean"] == 1),
                            ("artifact", lambda r: r["clean"] == 0)):
            rows = [r for r in seg_rows if r["hop"] == hop and sel(r)]
            r1 = np.array([r["reject_order1"] for r in rows], bool)
            r2 = np.array([r["reject_order2"] for r in rows], bool)
            cont.append(dict(hop=hop, block_ms=1000*hop/FS, subset=subset, n=len(rows),
                             rejected_order1=int(r1.sum()), rejected_order2=int(r2.sum()),
                             both=int(np.sum(r1 & r2)), only_order1=int(np.sum(r1 & ~r2)),
                             only_order2=int(np.sum(~r1 & r2)), neither=int(np.sum(~r1 & ~r2))))
    write_csv(args.output/"eeg_scale_contingency.csv", cont)

    # per-scale descriptor summaries
    summ = []
    for hop in HOPS:
        for subset, sel in (("all", lambda r: True), ("clean", lambda r: r["clean"] == 1),
                            ("artifact", lambda r: r["clean"] == 0)):
            rows = [r for r in seg_rows if r["hop"] == hop and sel(r)]
            d = dict(hop=hop, block_ms=1000*hop/FS, subset=subset, n=len(rows),
                     reject_rate_order1=np.mean([r["reject_order1"] for r in rows]),
                     reject_rate_order2=np.mean([r["reject_order2"] for r in rows]))
            for key in DESCRIPTORS + tuple(f"occupancy_{n}" for n in REGIONS):
                v = np.array([r[key] for r in rows], dtype=float)
                d[f"{key}_mean"] = v.mean(); d[f"{key}_median"] = np.median(v)
                d[f"{key}_q25"] = np.quantile(v, .25); d[f"{key}_q75"] = np.quantile(v, .75)
            for reg in REGIONS:
                d[f"anchor_is_{reg}"] = sum(r["anchor"] == reg for r in rows)
            d["degenerate_order1"] = sum(r["blocks_order1"] < 2 for r in rows)
            d["degenerate_order2"] = sum(r["blocks_order2"] < 2 for r in rows)
            summ.append(d)
    write_csv(args.output/"eeg_scale_summary.csv", summ)

    # descriptive rank associations within each scale
    assoc = []
    for hop in HOPS:
        rows = [r for r in seg_rows if r["hop"] == hop]
        for order in (1, 2):
            rej = np.array([r[f"reject_order{order}"] for r in rows])
            p = np.array([r[f"p_order{order}"] for r in rows])
            for key in DESCRIPTORS:
                v = np.array([r[key] for r in rows], dtype=float)
                rho_r = spearmanr(v, rej).statistic if v.std() > 0 else np.nan
                rho_p = spearmanr(v, p).statistic if v.std() > 0 else np.nan
                assoc.append(dict(hop=hop, order=order, descriptor=key, n=len(rows),
                                  spearman_with_rejection=rho_r, spearman_with_p=rho_p,
                                  median_if_rejected=np.median(v[rej == 1]) if rej.any() else np.nan,
                                  median_if_not_rejected=np.median(v[rej == 0])))
    write_csv(args.output/"eeg_scale_association.csv", assoc)

    # five bands at hop 4
    bsum = []
    for band in BAND_NAMES:
        rows = [r for r in band_rows if r["band"] == band]
        d = dict(band=band, hop=4, n=len(rows),
                 rejected_order1=sum(r["reject_order1"] for r in rows),
                 rejected_order2=sum(r["reject_order2"] for r in rows),
                 both=sum(r["reject_order1"] and r["reject_order2"] for r in rows))
        for key in DESCRIPTORS + tuple(f"occupancy_{n}" for n in REGIONS):
            v = np.array([r[key] for r in rows], dtype=float)
            d[f"{key}_mean"] = v.mean(); d[f"{key}_median"] = np.median(v)
        for reg in REGIONS:
            d[f"anchor_is_{reg}"] = sum(r["anchor"] == reg for r in rows)
        bsum.append(d)
    write_csv(args.output/"eeg_band_descriptor_summary.csv", bsum)
    for c in cont:
        print(c)


if __name__ == "__main__":
    main()
