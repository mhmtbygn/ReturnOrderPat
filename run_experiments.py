"""Run the full ReturnOrderPat experiment from the extracted archive."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.io import loadmat
import sklearn
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

from returnorder import (BAND_NAMES, REGIONS, K, ReturnOrder, brain_collective,
                         encode_eeg, histogram, log_covariance)

CLASSES = ("Clean", "Limb tremor", "Noise", "Body movement", "Eye blink",
           "Swallowing", "Vertical eye movement", "Speaking")
SEED = 7612026
R_PAIRS = [(a, i, j) for a in range(K) for i in range(K)
           for j in range(i+1, K) if a not in (i, j)]
INDEX = tuple(np.array(v) for v in zip(*R_PAIRS))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def get_files(path):
    paths = sorted(path.glob("*.mat"))
    counts = Counter(int(f.stem.split("_")[0]) for f in paths)
    if sorted(counts.items()) != list(enumerate([1249, 181, 179, 178, 178, 180, 181, 172])):
        raise ValueError(f"Unexpected dataset inventory: {counts}")
    return paths


def cross_file_overlap(signals, names):
    # An exact shared suffix/prefix of 16+ samples must hit a waveform prefix.
    prefixes = {}
    for i, signal in enumerate(signals):
        first = signal[0, :2]
        prefixes.setdefault(tuple(first), []).append(i)
    keys = np.asarray(list(prefixes))
    dtype = np.dtype([("ch1", "f8"), ("ch2", "f8")])
    keys = keys.copy().view(dtype).ravel()
    duplicates = []
    for i, signal in enumerate(signals):
        candidate = np.ascontiguousarray(signal[:-15, :2]).view(dtype).ravel()
        for start in np.flatnonzero(np.isin(candidate, keys)):
            for j in prefixes[tuple(signal[start, :2])]:
                if i != j and np.array_equal(signal[start:], signals[j][:len(signal)-start]):
                    duplicates.append((names[i], names[j], int(len(signal)-start)))
    return duplicates


def analyze_eeg(paths, operator, draws, out):
    rng = np.random.default_rng(SEED)
    signals, null_rows, data_rows = [], [], []
    features = {key: [] for key in ("Band power", "Log covariance", "Brain Collective",
                                   "Transitions", "Triplets", "Returns", "Adjacent returns", "Return support")}
    examples = []
    for index, path in enumerate(paths):
        parts = path.stem.split("_")
        y, g = map(int, parts[:2])
        x = np.ascontiguousarray(loadmat(path, variable_names=["data"])["data"].T)
        if x.shape != (640, 14) or not np.isfinite(x).all():
            raise ValueError(f"Unexpected data in {path.name}")
        signals.append(x)
        data_rows.append(dict(file=path.name, label=y, label_name=CLASSES[y], filename_group=g,
                              signal_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
        words, power = encode_eeg(x)
        features["Band power"].append(power)
        features["Log covariance"].append(log_covariance(x))
        features["Brain Collective"].append(brain_collective(x))
        row = dict(Transitions=[], Triplets=[], Returns=[],
                   **{"Return support": [], "Adjacent returns": []})
        for band, word in zip(BAND_NAMES, words):
            row["Transitions"].extend(histogram(word, 2) / (len(word)-1))
            row["Triplets"].extend(histogram(word, 3) / (len(word)-2))
            score, support, adjacent = operator.features(word)
            row["Adjacent returns"].extend(adjacent[INDEX])
            row["Returns"].extend(score[INDEX])
            row["Return support"].extend(np.log1p(support[INDEX]))
            if band == "alpha" and y == 0:
                anchor = int(np.argmax(np.bincount(word, minlength=K)))
                examples.append((index, anchor, score[anchor], support[anchor]))
            for order in (1, 2):
                seed = int(rng.integers(0, 2**63))
                stats, anchor, blocks = operator.test(word, order, draws, seed)
                null_rows.append(dict(file=path.name, label=y, filename_group=g, band=band,
                                      condition_order=order, anchor=REGIONS[anchor],
                                      p=min(1.0, 2*stats[:, 1].min()), p_all=stats[0, 1], p_adjacent=stats[1, 1],
                                      all_pairs=stats[0, 0], adjacent=stats[1, 0],
                                      null_mean_all=stats[0, 2], null_mean_adjacent=stats[1, 2],
                                      null_variance_all=stats[0, 3], null_variance_adjacent=stats[1, 3],
                                      blocks=blocks,
                                      seed=seed))
        for key, value in row.items():
            features[key].append(value)
        if (index+1) % 250 == 0:
            print(f"Processed {index+1}/{len(paths)} EEG segments", flush=True)
    hashes = [r["signal_sha256"] for r in data_rows]
    overlap = cross_file_overlap(signals, [p.name for p in paths])
    audit = dict(segments=len(paths), full_duplicates=len(hashes)-len(set(hashes)),
                 exact_overlaps_min_samples=16, exact_cross_file_overlaps=len(overlap),
                 overlap_pairs=overlap,
                 clean_filename_groups=sorted({r["filename_group"] for r in data_rows if r["label"] == 0}),
                 artifact_filename_groups=sorted({r["filename_group"] for r in data_rows if r["label"] != 0}),
                 python=platform.python_version(), numpy=np.__version__,
                 scipy=scipy.__version__, sklearn=sklearn.__version__, draws=draws, seed=SEED)
    (out/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    write_csv(out/"inventory.csv", data_rows)
    write_csv(out/"eeg_null_tests.csv", null_rows)
    summary = []
    for band in BAND_NAMES:
        for order in (1, 2):
            for label in [-1, *range(len(CLASSES))]:
                selection = [r for r in null_rows if r["band"] == band and r["condition_order"] == order
                             and (label == -1 or r["label"] == label)]
                p = np.array([r["p"] for r in selection])
                diff = np.array([r["all_pairs"]-r["null_mean_all"] for r in selection])
                summary.append(dict(band=band, order=order, label=label, n=len(p),
                                    variable_null=sum(max(r["null_variance_all"], r["null_variance_adjacent"]) > 1e-12
                                                      for r in selection),
                                    rejected=int((p <= .05).sum()), fraction=(p <= .05).mean(),
                                    all_pairs_rejected=sum(r["p_all"] <= .025 for r in selection),
                                    adjacent_rejected=sum(r["p_adjacent"] <= .025 for r in selection),
                                    median_p=np.median(p), median_excess=np.median(diff)))
    write_csv(out/"eeg_null_summary.csv", summary)
    # Predefined illustration: first clean alpha segment with sizable pair support.
    example = next(e for e in examples if e[3].max() >= 25)
    idx, anchor, score, support = example
    output = [dict(file=paths[idx].name, band="alpha", anchor=REGIONS[anchor],
                   first=REGIONS[i], second=REGIONS[j], score=score[i, j], support=support[i, j])
              for i in range(K) for j in range(i+1, K) if anchor not in (i, j)]
    write_csv(out/"sensor_order_example.csv", output)
    return {key: np.asarray(value) for key, value in features.items()}, data_rows, audit


def fold_features(features, keys, train, test):
    tr, te = [], []
    for key in keys:
        reference = features[key][train]
        mean = reference.mean(axis=0)
        scale = reference.std(axis=0)
        valid = scale > 1e-12
        block_scale = np.sqrt(max(valid.sum(), 1))
        tr.append(np.clip((reference[:, valid]-mean[valid])/scale[valid], -5, 5)/block_scale)
        te.append(np.clip((features[key][test][:, valid]-mean[valid])/scale[valid], -5, 5)/block_scale)
    return np.concatenate(tr, axis=1), np.concatenate(te, axis=1)


def metrics(matrix):
    correct = matrix.diagonal()
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    balanced = np.divide(correct, support, out=np.zeros(len(correct)), where=support > 0).mean()
    denom = support + predicted
    macro = np.divide(2*correct, denom, out=np.zeros(len(correct)), where=denom > 0).mean()
    return correct.sum()/matrix.sum(), balanced, macro


def evaluate_classifier(features, data, audit, out):
    if audit["full_duplicates"] or audit["exact_cross_file_overlaps"]:
        raise ValueError("Exact duplicate or overlapping signals require resolving split groups.")
    group = np.array([r["filename_group"] for r in data])
    labels = np.array([r["label"] for r in data])
    group_ids = np.unique(group[labels > 0])
    class_ids = np.arange(1, len(CLASSES))
    base = ("Transitions", "Triplets", "Return support")
    specs = [(k, (k,)) for k in features] + [
        ("Local + support", base),
        ("Local + support + return", base+("Returns", "Adjacent returns")),
        ("Power + covariance", ("Band power", "Log covariance")),
        ("Power + covariance + return", ("Band power", "Log covariance", "Returns", "Adjacent returns"))
    ]
    boot = np.random.default_rng(SEED+1).integers(len(group_ids), size=(2000, len(group_ids)))
    rows, pred_rows, confs, bootstrap_f1 = [], [], {}, {}
    for name, keys in specs:
        confusion = []
        for g in group_ids:
            train = (group > 0) & (group != g)
            test = group == g
            if not np.all(labels[test] > 0):
                raise ValueError("Clean labels must be excluded from group evaluation.")
            fit, holdout = fold_features(features, keys, train, test)
            model = KNeighborsClassifier(n_neighbors=5, metric="euclidean", algorithm="brute")
            pred = model.fit(fit, labels[train]).predict(holdout)
            confusion.append(confusion_matrix(labels[test], pred, labels=class_ids))
            pred_rows.extend(dict(model=name, file=row["file"], group=int(g),
                                  actual=int(row["label"]), predicted=int(guess))
                             for row, guess in zip(np.array(data, dtype=object)[test], pred))
        confusion = np.array(confusion)
        confs[name] = confusion.sum(axis=0).tolist()
        performance = metrics(confusion.sum(axis=0))
        draws = np.array([metrics(c) for c in confusion[boot].sum(axis=1)])
        bootstrap_f1[name] = draws[:, 2]
        lo, hi = np.quantile(draws[:, 2], [.025, .975])
        rows.append(dict(model=name, dimensions=sum(features[k].shape[1] for k in keys),
                         accuracy=performance[0], balanced_accuracy=performance[1], macro_f1=performance[2],
                         f1_cluster_percentile_low=lo, f1_cluster_percentile_high=hi))
    contrasts = []
    for before, after in (("Local + support", "Local + support + return"),
                          ("Power + covariance", "Power + covariance + return")):
        diff = bootstrap_f1[after] - bootstrap_f1[before]
        perf = {r["model"]: r["macro_f1"] for r in rows}
        lo, hi = np.quantile(diff, [.025, .975])
        contrasts.append(dict(reference=before, added=after, delta_f1=perf[after]-perf[before],
                              lower=lo, upper=hi))
    write_csv(out/"group_classifier.csv", rows)
    write_csv(out/"classifier_contrasts.csv", contrasts)
    write_csv(out/"group_predictions.csv", pred_rows)
    (out/"confusion_matrices.json").write_text(json.dumps(confs, indent=2)+"\n")


def simulate(operator, draws, n_runs, out):
    rng = np.random.default_rng(SEED+2)
    rows = []
    cases = ("IID uniform", "Reversible Markov-1", "Driven Markov-1",
             "Lag-2 Markov", "Ordered returns", "Reversible ordered mixture")
    for case in cases:
        for trial in range(n_runs):
            k = 4
            word = rng.integers(k, size=160)
            if case in cases[1:3]:
                p = [0.55, 0.18, 0.09, 0.18] if case == cases[1] else [0.55, 0.34, 0.04, 0.07]
                word = (word[0] + np.cumsum(rng.choice(k, len(word), p=p))) % k
            elif case == cases[3]:
                for t in range(2, len(word)):
                    if rng.random() < .8:
                        word[t] = word[t-2]
            elif case in cases[4:]:
                # Fixed orbit with a uniformly random phase. AA delimiters make
                # the driven order invisible to the cyclic trigram histogram.
                cycle = np.array([0, 0, 1, 0, 0, 2, 0, 0, 3])
                direction = -1 if case == cases[5] and rng.integers(2) else 1
                word = cycle[(direction*np.arange(len(word))+rng.integers(len(cycle))) % len(cycle)]
            _, _, lag = operator.features(word, k=k)
            circulation = lag[0, 1, 2]+lag[0, 2, 3]+lag[0, 3, 1]
            for order in (1, 2):
                stats, _, _ = operator.test(word, order, draws, int(rng.integers(0, 2**63)), k=k)
                rows.append(dict(case=case, trial=trial, order=order, p=min(1.0, 2*stats[:, 1].min()),
                                 p_all=stats[0, 1], p_adjacent=stats[1, 1],
                                 circulation=circulation, variable=bool(stats[:, 3].max() > 1e-12)))
    write_csv(out/"synthetic_tests.csv", rows)
    summary = []
    for case in cases:
        for order in (1, 2):
            selection = [r for r in rows if r["case"] == case and r["order"] == order]
            count = sum(r["p"] <= .05 for r in selection)
            summary.append(dict(case=case, order=order, n=n_runs, rejected=count, fraction=count/n_runs,
                                variable_null=sum(r["variable"] for r in selection),
                                mean_circulation=np.mean([r["circulation"] for r in selection])))
    write_csv(out/"synthetic_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Folder containing extracted MAT files")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--build", type=Path, default=Path(".build"))
    parser.add_argument("--draws", type=int, default=199)
    parser.add_argument("--simulations", type=int, default=1000)
    args = parser.parse_args()
    if args.draws < 1 or args.simulations < 1:
        parser.error("draws and simulations must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    operator = ReturnOrder(args.build)
    simulate(operator, args.draws, args.simulations, args.output)
    features, data, audit = analyze_eeg(get_files(args.dataset), operator, args.draws, args.output)
    evaluate_classifier(features, data, audit, args.output)
    print(f"Completed. Tables and per-segment outputs are in {args.output}", flush=True)


if __name__ == "__main__":
    main()
