"""Analytic permutation moments on the EEG words (hop 4, all bands, both orders).

Outputs
  null_mean_check.csv          one row per original test row: analytic E[T_all] vs the
                               Monte Carlo null_mean_all of eeg_null_tests.csv
  null_mean_check_summary.csv  distribution of standardized discrepancies by band/order
  eeg_pair_moments_alpha.csv   per segment x order x pair (test anchor): D+, D-, H+, H-,
                               analytic E, Var, Cov, Z, R*, null SD of R*, status
No random numbers are drawn.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from eeg_common import load_signals, read_csv, write_csv
from returnorder import BAND_NAMES, K, REGIONS, encode_eeg
from returnorder_moments import pair_moments, tall_null_mean, test_anchor


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"),
                    help="folder with the original eeg_null_tests.csv")
    ap.add_argument("--output", type=Path, default=Path("results"))
    args = ap.parse_args()
    t0 = time.time()
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    index = {n: i for i, n in enumerate(names)}
    tests = read_csv(args.original/"eeg_null_tests.csv")
    words = {}
    rows, pair_rows = [], []
    for r in tests:
        i = index[r["file"]]
        if i not in words:
            words[i] = encode_eeg(signals[i])[0]
        b = BAND_NAMES.index(r["band"])
        word = words[i][b]
        order = int(r["condition_order"])
        a = test_anchor(word, K)
        if REGIONS[a] != r["anchor"]:
            raise ValueError("anchor mismatch")
        mean, observed = tall_null_mean(word, a, order, K)
        mc_mean, mc_var = float(r["null_mean_all"]), float(r["null_variance_all"])
        se = np.sqrt(mc_var/199) if mc_var > 0 else 0.0
        rows.append(dict(file=r["file"], label=r["label"], band=r["band"], condition_order=order,
                         anchor=r["anchor"], blocks=r["blocks"],
                         T_all_observed=float(r["all_pairs"]), T_all_recomputed=observed,
                         analytic_null_mean=mean, mc_null_mean=mc_mean, mc_null_variance=mc_var,
                         mc_se=se, difference=mc_mean-mean,
                         z_discrepancy=(mc_mean-mean)/se if se > 0 else np.nan))
        if abs(observed - float(r["all_pairs"])) > 1e-9:
            raise ValueError(f"T_all mismatch for {r['file']} {r['band']}")
        if r["band"] == "alpha":
            for p in pair_moments(word, a, order, K):
                pair_rows.append(dict(file=r["file"], label=r["label"], order=order,
                                      anchor=REGIONS[a], first=REGIONS[p["i"]], second=REGIONS[p["j"]],
                                      routes=p["routes"], blocks=p["blocks"],
                                      D_plus=p["D_plus"], D_minus=p["D_minus"], H_plus=p["H_plus"],
                                      H_minus=p["H_minus"], support=p["support"],
                                      E_D=p["E_D"], Var_D=p["Var_D"], Var_plus=p["Var_plus"],
                                      Var_minus=p["Var_minus"], Cov_plus_minus=p["Cov_plus_minus"],
                                      Z=p["Z"], status=p["status"], R_star=p["R_star"],
                                      R_null_mean=p["R_null_mean"], R_null_sd=p["R_null_sd"]))
    write_csv(args.output/"null_mean_check.csv", rows)
    write_csv(args.output/"eeg_pair_moments_alpha.csv", pair_rows)
    summary = []
    for band in ("all",) + BAND_NAMES:
        for order in (1, 2):
            sel = [r for r in rows if (band == "all" or r["band"] == band) and r["condition_order"] == order]
            z = np.array([r["z_discrepancy"] for r in sel if np.isfinite(r["z_discrepancy"])])
            degenerate = [r for r in sel if not np.isfinite(r["z_discrepancy"])]
            summary.append(dict(band=band, order=order, n_tests=len(sel), n_variable=len(z),
                                n_degenerate=len(degenerate),
                                degenerate_max_abs_difference=max([abs(r["difference"]) for r in degenerate], default=0.0),
                                z_mean=z.mean(), z_sd=z.std(ddof=1), z_median=np.median(z),
                                z_q025=np.quantile(z, .025), z_q975=np.quantile(z, .975),
                                z_min=z.min(), z_max=z.max(),
                                frac_abs_z_gt_1_96=np.mean(np.abs(z) > 1.959963984540054),
                                frac_abs_z_gt_3=np.mean(np.abs(z) > 3),
                                median_abs_relative_difference=np.median(
                                    [abs(r["difference"])/r["analytic_null_mean"] for r in sel
                                     if r["analytic_null_mean"] > 0])))
    write_csv(args.output/"null_mean_check_summary.csv", summary)
    status = {}
    for r in pair_rows:
        key = f'order{r["order"]}_{r["status"]}'
        status[key] = status.get(key, 0) + 1
    (args.output/"eeg_pair_moments_alpha_status.json").write_text(json.dumps(status, indent=2, sort_keys=True)+"\n")
    print(f"null-mean check done in {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main()
