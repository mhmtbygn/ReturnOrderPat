"""EEG summaries. No new randomization.

D1  eeg_statistic_split.csv: for every alpha rejection (combined p <= .05), whether it is
    driven by the all-pairs component only (p_all <= .025, p_adj > .025), the adjacent
    component only, or both; for circular words at hops 2, 4, 8 (hops 2 and 8: the original
    tests are re-run with the seeds stored in alpha_hop_tests.csv to recover p_all and p_adj,
    and the combined p is checked against the file), for the reflection words, and for the
    Fourier surrogate (own and fixed anchor).
    eeg_persistence.csv / eeg_persistence_summary.csv: fraction of consecutive complete routes
    with equal departure mark, observed vs its exact order-1 permutation mean
    sum_x n_x (n_x - 1) / (m (m - 1)).
    eeg_alpha_circulation.csv: mean signed adjacent circulation L_a(i,j)+L_a(j,k)+L_a(k,i) over
    anchor-centred triples (i<j<k), alpha hop 4, by anchor and triple.
D4  eeg_order2_offset.csv: order-2 ensembles that vary vs are degenerate, and the order-2
    offsets E_D = C_f != 0 for supported pairs (alpha hops 2, 4, 8; all bands at hop 4).
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from eeg_common import load_signals, read_csv, write_csv
from returnorder import BAND_NAMES, K, REGIONS, ReturnOrder, encode_eeg
from returnorder_moments import extract_routes, pair_moments, test_anchor

SUBSETS = (("all", lambda lab: True), ("clean", lambda lab: lab == 0), ("artifact", lambda lab: lab > 0))


def split_row(source, hop, order, subset, rows):
    rej = [r for r in rows if r["p"] <= .05]
    a = [r["p_all"] <= .025 for r in rej]; j = [r["p_adj"] <= .025 for r in rej]
    return dict(source=source, hop=hop, order=order, subset=subset, n=len(rows), rejected=len(rej),
                all_pairs_only=sum(x and not y for x, y in zip(a, j)),
                adjacent_only=sum(y and not x for x, y in zip(a, j)),
                both_components=sum(x and y for x, y in zip(a, j)),
                all_pairs_component_total=sum(r["p_all"] <= .025 for r in rows),
                adjacent_component_total=sum(r["p_adj"] <= .025 for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    args = ap.parse_args()
    op = ReturnOrder(args.build)
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    lab = dict(zip(names, labels.tolist()))
    hop4 = {(r["file"], r["band"], int(r["condition_order"])): r for r in read_csv(args.original/"eeg_null_tests.csv")}
    other = {(r["file"], int(r["hop"]), int(r["order"])): r for r in read_csv(args.original/"alpha_hop_tests.csv")}
    tests = {}          # (hop, order) -> list of dicts
    persist, circ, offsets = [], [], []
    for idx, name in enumerate(names):
        x = signals[idx]
        for hop in (2, 4, 8):
            words = encode_eeg(x, hop)[0]
            word = words[2]
            a = test_anchor(word, K)
            for order in (1, 2):
                if hop == 4:
                    ref = hop4[(name, "alpha", order)]
                    p, pa, pj = float(ref["p"]), float(ref["p_all"]), float(ref["p_adjacent"])
                    variable = max(float(ref["null_variance_all"]), float(ref["null_variance_adjacent"])) > 1e-12
                else:
                    ref = other[(name, hop, order)]
                    stats, anchor, blocks = op.test(word, order, 199, int(ref["seed"]))
                    p, pa, pj = min(1.0, 2*stats[:, 1].min()), stats[0, 1], stats[1, 1]
                    if p != float(ref["p"]):
                        raise AssertionError(f"re-run mismatch {name} hop {hop} order {order}")
                    variable = ref["variable"] == "True"
                tests.setdefault((hop, order), []).append(dict(file=name, label=lab[name], p=p, p_all=pa, p_adj=pj,
                                                               variable=variable))
            # persistence of departure marks
            r = extract_routes(word, a)
            dep = r["departure"]; m = r["m"]
            if m >= 2:
                obs = float(np.mean(dep[1:] == dep[:-1]))
                cnt = np.bincount(dep, minlength=K)
                exp = float(np.sum(cnt*(cnt-1))/(m*(m-1)))
            else:
                obs = exp = np.nan
            persist.append(dict(file=name, label=lab[name], hop=hop, anchor=REGIONS[a], routes=m,
                                equal_consecutive_departure=obs, permutation_mean=exp,
                                reject_order1=int(tests[(hop, 1)][-1]["p"] <= .05),
                                all_pairs_component_order1=int(tests[(hop, 1)][-1]["p_all"] <= .025)))
            # order-2 offsets (alpha at every hop; all bands at hop 4)
            bands = range(len(BAND_NAMES)) if hop == 4 else (2,)
            for b in bands:
                wb = words[b]
                ab = test_anchor(wb, K)
                rows = pair_moments(wb, ab, 2, K)
                sup = [q for q in rows if q["support"] > 0]
                nz = [q for q in sup if abs(q["E_D"]) > 1e-9]
                if hop == 4:
                    ref = hop4[(name, BAND_NAMES[b], 2)]
                    var2 = max(float(ref["null_variance_all"]), float(ref["null_variance_adjacent"])) > 1e-12
                else:
                    var2 = other[(name, hop, 2)]["variable"] == "True"
                offsets.append(dict(file=name, label=lab[name], hop=hop, band=BAND_NAMES[b], blocks=rows[0]["blocks"],
                                    order2_variable_mc=int(var2), supported_pairs=len(sup), nonzero_offset_pairs=len(nz),
                                    zero_variance_pairs=sum(q["status"] == "zero_variance" for q in sup)))
            if hop == 4:
                _, _, lag = op.features(word)
                others = [s for s in range(K) if s != a]
                for i, j, k in combinations(others, 3):
                    circ.append(dict(file=name, label=lab[name], anchor=REGIONS[a],
                                     triple=f"{REGIONS[i]}-{REGIONS[j]}-{REGIONS[k]}",
                                     circulation=lag[a, i, j] + lag[a, j, k] + lag[a, k, i]))
    # D1 split
    split = []
    for (hop, order), rows in sorted(tests.items()):
        for sname, sel in SUBSETS:
            split.append(split_row("circular", hop, order, sname, [r for r in rows if sel(r["label"])]))
    btests = read_csv(args.original/"boundary_tests.csv")
    for hop in (2, 4, 8):
        for order in (1, 2):
            rows = [dict(label=int(r["label"]), p=float(r["p_reflect"]), p_all=float(r["p_all_reflect"]),
                         p_adj=float(r["p_adj_reflect"])) for r in btests if int(r["hop"]) == hop and int(r["order"]) == order]
            for sname, sel in SUBSETS:
                split.append(split_row("reflect", hop, order, sname, [r for r in rows if sel(r["label"])]))
    ftests = read_csv(args.original/"fourier_surrogate_tests.csv")
    for tag in ("own", "fixed"):
        rows = [dict(label=int(r["label"]), p=float(r[f"p_{tag}"]), p_all=float(r[f"p_all_{tag}"]),
                     p_adj=float(r[f"p_adj_{tag}"])) for r in ftests]
        for sname, sel in SUBSETS:
            split.append(split_row(f"fourier_{tag}_anchor", 4, 0, sname, [r for r in rows if sel(r["label"])]))
    write_csv(args.output/"eeg_statistic_split.csv", split)
    # persistence
    write_csv(args.output/"eeg_persistence.csv", persist)
    psum = []
    for hop in (2, 4, 8):
        for group, sel in (("all", lambda r: True), ("rejected_order1", lambda r: r["reject_order1"] == 1),
                           ("all_pairs_component_order1", lambda r: r["all_pairs_component_order1"] == 1),
                           ("not_rejected_order1", lambda r: r["reject_order1"] == 0)):
            rows = [r for r in persist if r["hop"] == hop and sel(r) and np.isfinite(r["equal_consecutive_departure"])]
            o = np.array([r["equal_consecutive_departure"] for r in rows]); e = np.array([r["permutation_mean"] for r in rows])
            psum.append(dict(hop=hop, group=group, n=len(rows), mean_observed=o.mean(), mean_permutation_mean=e.mean(),
                             mean_difference=(o-e).mean(), sd_difference=(o-e).std(ddof=1),
                             frac_observed_above_mean=np.mean(o > e), frac_observed_below_mean=np.mean(o < e)))
    write_csv(args.output/"eeg_persistence_summary.csv", psum)
    # circulation
    csum = []
    keys = sorted({(r["anchor"], r["triple"]) for r in circ})
    for anc, tri in keys:
        v = np.array([r["circulation"] for r in circ if r["anchor"] == anc and r["triple"] == tri])
        se = v.std(ddof=1)/np.sqrt(len(v)) if len(v) > 1 else np.nan
        csum.append(dict(anchor=anc, triple=tri, n_segments=len(v), mean_circulation=v.mean(),
                         sd=v.std(ddof=1) if len(v) > 1 else np.nan, se=se,
                         mean_over_se=v.mean()/se if se and np.isfinite(se) and se > 0 else np.nan,
                         mean_abs_circulation=np.abs(v).mean()))
    allv = np.array([r["circulation"] for r in circ])
    csum.append(dict(anchor="all", triple="all (label-ordered)", n_segments=len(allv), mean_circulation=allv.mean(),
                     sd=allv.std(ddof=1), se=allv.std(ddof=1)/np.sqrt(len(allv)),
                     mean_over_se=allv.mean()/(allv.std(ddof=1)/np.sqrt(len(allv))), mean_abs_circulation=np.abs(allv).mean()))
    write_csv(args.output/"eeg_alpha_circulation.csv", csum)
    # D4 offsets
    osum = []
    for hop in (2, 4, 8):
        bands = BAND_NAMES if hop == 4 else ("alpha",)
        for band in bands + (("all_bands",) if hop == 4 else ()):
            rows = [r for r in offsets if r["hop"] == hop and (band == "all_bands" or r["band"] == band)]
            osum.append(dict(hop=hop, band=band, order2_tests=len(rows),
                             variable_mc=sum(r["order2_variable_mc"] for r in rows),
                             degenerate_mc=sum(1-r["order2_variable_mc"] for r in rows),
                             blocks_lt_2=sum(r["blocks"] < 2 for r in rows),
                             tests_with_supported_pair=sum(r["supported_pairs"] > 0 for r in rows),
                             tests_with_nonzero_offset=sum(r["nonzero_offset_pairs"] > 0 for r in rows),
                             supported_pairs=sum(r["supported_pairs"] for r in rows),
                             nonzero_offset_pairs=sum(r["nonzero_offset_pairs"] for r in rows),
                             zero_variance_pairs=sum(r["zero_variance_pairs"] for r in rows)))
    write_csv(args.output/"eeg_order2_offset.csv", osum)
    for s in split:
        if s["subset"] == "all":
            print(s)
    for o in osum:
        print(o)


if __name__ == "__main__":
    main()
