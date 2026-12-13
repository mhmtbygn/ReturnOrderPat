"""Classifier diagnostic: are the 5-NN hubs of the return-only
feature spaces the segments whose return features are (almost) all zero?

Same folds, preprocessing (run_experiments.fold_features) and 5-NN as the benchmark.
Per return-only model and held-out group: hubs = the top 1% of training points by
k-occurrence among the test queries' 5 nearest neighbours (ties broken by index, as a
stable sort); zero fraction = share of exactly-zero raw values in the model's block;
zero-support fraction = share of the 300 return cells with support 0.  No new classifier.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.neighbors import KNeighborsClassifier

from eeg_common import load_signals, write_csv
from returnorder import ReturnOrder
from run_classifier_ablation import build_features
from run_experiments import fold_features


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    args = ap.parse_args()
    op = ReturnOrder(args.build)
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    features, _ = build_features(signals, op)
    zero_support = (features["Return support"] == 0).mean(axis=1)    # log1p(support) == 0
    rows = []
    for model in ("Returns", "Adjacent returns", "Return Z"):
        zero_frac = (features[model] == 0).mean(axis=1)
        for g in np.unique(groups[labels > 0]):
            train = (groups > 0) & (groups != g)
            test = groups == g
            fit, hold = fold_features(features, (model,), train, test)
            knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean", algorithm="brute").fit(fit, labels[train])
            _, nbr = knn.kneighbors(hold, n_neighbors=5)
            occ = np.bincount(nbr.ravel(), minlength=len(fit))
            h = max(1, len(fit)//100)
            hub = np.zeros(len(fit), bool)
            hub[np.argsort(-occ, kind="stable")[:h]] = True
            tz, ts = zero_frac[train], zero_support[train]
            norm = np.linalg.norm(fit, axis=1)
            tl, tg = labels[train], groups[train]
            rows.append(dict(model=model, held_out_group=int(g), n_train=int(train.sum()), n_hubs=h,
                             hub_share_of_neighbour_slots=float(occ[hub].sum()/occ.sum()),
                             hub_mean_zero_fraction=float(tz[hub].mean()), nonhub_mean_zero_fraction=float(tz[~hub].mean()),
                             hub_min_zero_fraction=float(tz[hub].min()),
                             hub_mean_zero_support_fraction=float(ts[hub].mean()),
                             nonhub_mean_zero_support_fraction=float(ts[~hub].mean()),
                             spearman_koccurrence_zero_fraction=float(spearmanr(occ, tz).statistic),
                             spearman_koccurrence_zero_support=float(spearmanr(occ, ts).statistic),
                             hub_mean_scaled_norm=float(norm[hub].mean()), nonhub_median_scaled_norm=float(np.median(norm[~hub])),
                             hub_label_counts=json.dumps({int(k): int(v) for k, v in sorted(Counter(tl[hub]).items())}),
                             hub_filename_group_counts=json.dumps({int(k): int(v) for k, v in sorted(Counter(tg[hub]).items())}),
                             predicted_classes=json.dumps({int(k): int(v) for k, v in
                                                           sorted(Counter(knn.predict(hold)).items())})))
    write_csv(args.output/"classifier_hub_zero.csv", rows)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
