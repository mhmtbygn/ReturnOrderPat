"""Traceable explanation for the predefined illustration record.

The record is the one named in the original sensor_order_example.csv (first clean
alpha segment in filename order whose test-anchor tensor has a pair support >= 25).
Outputs
  xai_cells.csv        every band x anchor x pair cell (i < j, both != anchor): positive and
                       negative pair counts of the departure and arrival projections, H+, H-,
                       support, R*, L, analytic order-1 moments and Z, per-pair conditional
                       permutation p for |D+ + D-| (two-sided, B = 9,999), Holm and BH within
                       anchor, and a categorical status.
  xai_routes_FL_alpha.csv   every piece of the alpha word for anchor FL with raw sample indices
                       (symbol t covers samples [4t, 4t + 3]); complete non-empty routes carry
                       their departure and arrival marks.
  xai_pair_comparisons_FR_OL.csv  every route pair (u before v) contributing to D+ or D- of
                       the pair (FR, OL), with the sign of the comparison.
Per-pair permutation seeds: SEED + 500 + 10*band_index + anchor.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from eeg_common import SEED, load_signals, read_csv, write_csv
from returnorder import BAND_NAMES, K, REGIONS, encode_eeg
from returnorder_moments import ReturnOrderExt, extract_routes, pair_moments, route_table

XAI_SEED = SEED + 500
HOP = 4


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(p)-rank)*p[idx]))
        adj[idx] = running
    return adj


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty_like(p)
    running = 1.0
    for rank in range(n-1, -1, -1):
        idx = order[rank]
        running = min(running, p[idx]*n/(rank+1))
        adj[idx] = min(running, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    ap.add_argument("--draws", type=int, default=9999)
    args = ap.parse_args()
    ext = ReturnOrderExt(args.build)
    example = read_csv(args.original/"sensor_order_example.csv")
    record = example[0]["file"]
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    x = signals[names.index(record)]
    words = encode_eeg(x, HOP)[0]
    cells = []
    for b, band in enumerate(BAND_NAMES):
        word = words[b]
        score, support, lag = ext.features(word, K)
        for a in range(K):
            r = extract_routes(word, a)
            seed = XAI_SEED + 10*b + a
            dobs, ge = ext.pair_perm(r["departure"], r["arrival"], K, args.draws, seed)
            rows = pair_moments(word, a, 1, K)
            for row in rows:
                i, j = row["i"], row["j"]
                if row["status"] == "zero_support":
                    status, p = "zero_support", np.nan
                else:
                    p = (1 + ge[i, j])/(args.draws + 1)
                    status = "supported_zero_score" if score[a, i, j] == 0 else "supported_nonzero"
                assert dobs[i, j] == row["D"] and support[a, i, j] == row["support"]
                assert abs(score[a, i, j] - row["R_star"]) < 1e-12
                cells.append(dict(file=record, band=band, hop=HOP, anchor=REGIONS[a], first=REGIONS[i],
                                  second=REGIONS[j], routes=r["m"],
                                  D_plus_positive=int(row["D_plus_pos"]), D_plus_negative=int(row["D_plus_neg"]),
                                  D_minus_positive=int(row["D_minus_pos"]), D_minus_negative=int(row["D_minus_neg"]),
                                  D_plus=row["D_plus"], D_minus=row["D_minus"],
                                  H_plus=row["H_plus"], H_minus=row["H_minus"], support=row["support"],
                                  R_star=score[a, i, j], L=lag[a, i, j],
                                  E_D=row["E_D"], Var_D=row["Var_D"], Z=row["Z"], z_status=row["status"],
                                  R_null_sd=row["R_null_sd"], perm_draws=args.draws, perm_seed=seed,
                                  p_perm=p, status=status))
    # multiplicity adjustment within each band x anchor over supported cells
    for b in BAND_NAMES:
        for a in REGIONS:
            sel = [c for c in cells if c["band"] == b and c["anchor"] == a and np.isfinite(c["p_perm"])]
            if sel:
                ph, pb = holm([c["p_perm"] for c in sel]), bh([c["p_perm"] for c in sel])
                for c, h, q in zip(sel, ph, pb):
                    c["p_holm"], c["p_bh"], c["n_tests_in_anchor"] = h, q, len(sel)
            for c in cells:
                if c["band"] == b and c["anchor"] == a and not np.isfinite(c["p_perm"]):
                    c["p_holm"] = c["p_bh"] = np.nan
                    c["n_tests_in_anchor"] = len(sel)
    write_csv(args.output/"xai_cells.csv", cells)

    # route-level trace for the alpha FL anchor
    alpha = words[BAND_NAMES.index("alpha")]
    fl = REGIONS.index("FL")
    pieces = route_table(alpha, fl, hop=HOP)
    for p in pieces:
        p["departure_region"] = REGIONS[p["departure"]] if p["departure"] >= 0 else ""
        p["arrival_region"] = REGIONS[p["arrival"]] if p["arrival"] >= 0 else ""
        p["symbols"] = "".join(REGIONS[s][0] + REGIONS[s][1] + " " for s in alpha[p["start_symbol"]:p["end_symbol"]+1]).strip() \
            if p["length"] > 0 else ""
    write_csv(args.output/"xai_routes_FL_alpha.csv", pieces)
    r = extract_routes(alpha, fl)
    i, j = REGIONS.index("FR"), REGIONS.index("OL")
    comps = []
    for kind, marks in (("departure", r["departure"]), ("arrival", r["arrival"])):
        for u in range(r["m"]):
            for v in range(u+1, r["m"]):
                pair = (marks[u], marks[v])
                if pair in ((i, j), (j, i)):
                    comps.append(dict(projection=kind, route_u=u, route_v=v,
                                      start_sample_u=int(r["start"][u])*HOP, end_sample_u=(int(r["end"][u])+1)*HOP-1,
                                      start_sample_v=int(r["start"][v])*HOP, end_sample_v=(int(r["end"][v])+1)*HOP-1,
                                      mark_u=REGIONS[marks[u]], mark_v=REGIONS[marks[v]],
                                      sign=1 if pair == (i, j) else -1))
    write_csv(args.output/"xai_pair_comparisons_FR_OL.csv", comps)
    target = [c for c in cells if c["band"] == "alpha" and c["anchor"] == "FL" and c["first"] == "FR"
              and c["second"] == "OL"][0]
    meta = dict(record=record, band="alpha", hop=HOP, anchor="FL", pair=["FR", "OL"],
                R_star=target["R_star"], support=target["support"], Z=target["Z"],
                p_perm=target["p_perm"], p_holm=target["p_holm"], p_bh=target["p_bh"],
                routes=r["m"], comparisons=len(comps), draws=args.draws,
                p_rule="two-sided route-order permutation of the complete FL routes (order-1 conditional "
                       "ensemble restricted to route order); p = (1 + #{|D_b| >= |D_obs|})/(B + 1); Holm and "
                       "Benjamini-Hochberg within each band x anchor over cells with nonzero support",
                status_counts={s: sum(c["status"] == s for c in cells)
                               for s in ("zero_support", "supported_zero_score", "supported_nonzero")})
    (args.output/"xai_trace_meta.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
