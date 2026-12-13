"""Secondary classification analysis: reproduction, constant-class diagnostics and the
single predefined ablation (raw R* vs analytic-variance-standardized Z).

The specification is ABLATION_SPEC.md (written before the first run).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import skew
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

from eeg_common import SEED, load_signals, read_csv, write_csv
from returnorder import (BAND_NAMES, K, ReturnOrder, brain_collective, encode_eeg, histogram,
                         log_covariance)
from returnorder_moments import pair_moments
from run_experiments import INDEX, R_PAIRS, fold_features, metrics

HERE = Path(__file__).resolve().parent


def build_features(signals, op):
    """Same feature code as run_experiments.analyze_eeg (tests omitted) + the Z block."""
    keys = ("Band power", "Log covariance", "Brain Collective", "Transitions", "Triplets",
            "Returns", "Adjacent returns", "Return support")
    feats = {k: [] for k in keys + ("Return Z",)}
    zero_support = []
    for x in signals:
        words, power = encode_eeg(x)
        feats["Band power"].append(power)
        feats["Log covariance"].append(log_covariance(x))
        feats["Brain Collective"].append(brain_collective(x))
        row = {k: [] for k in ("Transitions", "Triplets", "Returns", "Adjacent returns", "Return support", "Return Z")}
        zs = 0
        for word in words:
            row["Transitions"].extend(histogram(word, 2) / (len(word)-1))
            row["Triplets"].extend(histogram(word, 3) / (len(word)-2))
            score, support, adjacent = op.features(word)
            row["Adjacent returns"].extend(adjacent[INDEX])
            row["Returns"].extend(score[INDEX])
            row["Return support"].extend(np.log1p(support[INDEX]))
            zs += int(np.sum(support[INDEX] == 0))
            zmap = {}
            for a in range(K):
                for r in pair_moments(word, a, 1, K):
                    zmap[(a, r["i"], r["j"])] = r["Z"] if r["status"] == "ok" else 0.0
            row["Return Z"].extend(zmap[c] for c in R_PAIRS)
        for k, v in row.items():
            feats[k].append(v)
        zero_support.append(zs/(len(words)*len(R_PAIRS)))
    return {k: np.asarray(v, dtype=float) for k, v in feats.items()}, np.asarray(zero_support)


def evaluate(features, specs, group, labels, files):
    group_ids = np.unique(group[labels > 0])
    class_ids = np.arange(1, 8)
    boot = np.random.default_rng(SEED+1).integers(len(group_ids), size=(2000, len(group_ids)))
    rows, preds, diag, f1 = [], [], [], {}
    for name, keys in specs:
        confusion = []
        for g in group_ids:
            train = (group > 0) & (group != g)
            test = group == g
            fit, holdout = fold_features(features, keys, train, test)
            model = KNeighborsClassifier(n_neighbors=5, metric="euclidean", algorithm="brute")
            pred = model.fit(fit, labels[train]).predict(holdout)
            confusion.append(confusion_matrix(labels[test], pred, labels=class_ids))
            preds.extend(dict(model=name, file=f, group=int(g), actual=int(a), predicted=int(p))
                         for f, a, p in zip(files[test], labels[test], pred))
            # diagnostics
            dist, nbr = model.kneighbors(holdout, n_neighbors=5)
            far = cdist(holdout, fit).max(axis=1)
            occ = np.bincount(nbr.ravel(), minlength=len(fit))
            top = np.sort(occ)[::-1][:max(1, len(fit)//100)]
            nbr_labels = labels[train][nbr]
            raw = np.concatenate([features[k][train] for k in keys], axis=1)
            var = raw.var(axis=0)
            diag.append(dict(model=name, held_out_group=int(g), n_test=int(test.sum()), n_train=int(train.sum()),
                             columns_total=raw.shape[1], columns_kept=fit.shape[1],
                             train_var_median=np.median(var), train_var_frac_below_1e_12=np.mean(var <= 1e-12),
                             predicted_class_counts=json.dumps({int(c): int(np.sum(pred == c)) for c in class_ids}),
                             distinct_predicted_classes=int(len(np.unique(pred))),
                             neighbour_label_counts=json.dumps({int(c): int(np.sum(nbr_labels == c)) for c in class_ids}),
                             mean_nearest_over_farthest=float(np.mean(dist[:, 0]/np.maximum(far, 1e-300))),
                             median_nearest_distance=float(np.median(dist[:, 0])),
                             k_occurrence_max=int(occ.max()), k_occurrence_skewness=float(skew(occ)),
                             top1pct_share_of_neighbour_slots=float(top.sum()/occ.sum()),
                             train_points_never_neighbour=float(np.mean(occ == 0))))
        confusion = np.array(confusion)
        perf = metrics(confusion.sum(axis=0))
        draws = np.array([metrics(c) for c in confusion[boot].sum(axis=1)])
        f1[name] = draws[:, 2]
        lo, hi = np.quantile(draws[:, 2], [.025, .975])
        rows.append(dict(model=name, dimensions=sum(features[k].shape[1] for k in keys),
                         accuracy=perf[0], balanced_accuracy=perf[1], macro_f1=perf[2],
                         f1_cluster_percentile_low=lo, f1_cluster_percentile_high=hi,
                         predicted_classes_pooled=json.dumps(confusion.sum(axis=0).sum(axis=0).tolist())))
    return rows, preds, diag, f1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    args = ap.parse_args()
    spec = HERE/"ABLATION_SPEC.md"
    if not spec.exists():
        raise SystemExit("ABLATION_SPEC.md must exist before the ablation is run")
    op = ReturnOrder(args.build)
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    features, zero_support = build_features(signals, op)
    files = np.array(names)
    original_specs = [(k, (k,)) for k in ("Band power", "Log covariance", "Brain Collective", "Transitions",
                                          "Triplets", "Returns", "Adjacent returns", "Return support")]
    base = ("Transitions", "Triplets", "Return support")
    original_specs += [("Local + support", base), ("Local + support + return", base+("Returns", "Adjacent returns")),
                       ("Power + covariance", ("Band power", "Log covariance")),
                       ("Power + covariance + return", ("Band power", "Log covariance", "Returns", "Adjacent returns"))]
    ablation_specs = [("Return Z", ("Return Z",)),
                      ("Power + covariance + return Z", ("Band power", "Log covariance", "Return Z", "Adjacent returns"))]
    rows, preds, diag, f1 = evaluate(features, original_specs + ablation_specs, groups, labels, files)
    reference = {r["model"]: r for r in read_csv(args.original/"group_classifier.csv")}
    repro = []
    for r in rows:
        if r["model"] in reference:
            ref = reference[r["model"]]
            repro.append(dict(model=r["model"], original_macro_f1=float(ref["macro_f1"]), rerun_macro_f1=r["macro_f1"],
                              abs_difference=abs(float(ref["macro_f1"]) - r["macro_f1"]),
                              original_accuracy=float(ref["accuracy"]), rerun_accuracy=r["accuracy"],
                              identical=bool(float(ref["macro_f1"]) == r["macro_f1"] and float(ref["accuracy"]) == r["accuracy"])))
    contrasts = []
    perf = {r["model"]: r["macro_f1"] for r in rows}
    for before, after, role in (("Power + covariance + return", "Power + covariance + return Z", "primary"),
                                ("Returns", "Return Z", "secondary"),
                                ("Power + covariance", "Power + covariance + return", "original"),
                                ("Power + covariance", "Power + covariance + return Z", "context")):
        d = f1[after] - f1[before]
        lo, hi = np.quantile(d, [.025, .975])
        contrasts.append(dict(role=role, reference=before, compared=after, delta_f1=perf[after]-perf[before],
                              lower=lo, upper=hi))
    write_csv(args.output/"classifier_ablation.csv", rows)
    write_csv(args.output/"classifier_ablation_contrasts.csv", contrasts)
    write_csv(args.output/"classifier_ablation_predictions.csv", preds)
    write_csv(args.output/"classifier_diagnostics.csv", diag)
    write_csv(args.output/"classifier_reproduction.csv", repro)
    art = labels > 0
    meta = dict(spec_sha256=hashlib.sha256(spec.read_bytes()).hexdigest(),
                zero_support_fraction_mean_artifact=float(zero_support[art].mean()),
                zero_support_fraction_median_artifact=float(np.median(zero_support[art])),
                return_z_undefined_set_to_zero_fraction=float(np.mean(features["Return Z"][art] == 0)),
                returns_exact_zero_fraction=float(np.mean(features["Returns"][art] == 0)),
                adjacent_exact_zero_fraction=float(np.mean(features["Adjacent returns"][art] == 0)),
                headline_reproduced={m: next(r for r in repro if r["model"] == m)["identical"]
                                     for m in ("Power + covariance", "Power + covariance + return")})
    (args.output/"classifier_ablation_meta.json").write_text(json.dumps(meta, indent=2)+"\n")
    for r in rows:
        print(f'{r["model"]:35s} acc={100*r["accuracy"]:.2f} macroF1={100*r["macro_f1"]:.2f}')
    for c in contrasts:
        print(c)


if __name__ == "__main__":
    main()
