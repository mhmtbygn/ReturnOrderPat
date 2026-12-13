#!/usr/bin/env python3
"""Subject-wise nested LOSO classification on STEW and MAT (specification: ext/PUBLIC_EEG_SPEC.md, analysis 4).
Outer: leave one participant out. Inner: 5-fold GroupKFold over the training participants selects k (kNN) and C (LR).
Scaler and models are fitted on training participants only; no feature selection.
Writes results_ext/class_{predictions,results,contrasts}.csv.  Usage: python3 -I ext/class_public.py"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_ext"
GRID = {"kNN": [1, 5, 9, 15], "LR": [0.01, 0.1, 1.0]}


def model(name, h=None):
    if name == "kNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=h, algorithm="brute"))
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=h, max_iter=2000))
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale"))
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def score(m, X):
    if hasattr(m, "decision_function"):
        return m.decision_function(X)
    return m.predict_proba(X)[:, 1]


def fold(X, y, g, test_subject, name):
    tr, te = g != test_subject, g == test_subject
    h = None
    if name in GRID:
        best = -1
        gk = GroupKFold(n_splits=5)
        for cand in GRID[name]:
            acc = []
            for a, b in gk.split(X[tr], y[tr], g[tr]):
                m = model(name, cand).fit(X[tr][a], y[tr][a])
                acc.append(balanced_accuracy_score(y[tr][b], m.predict(X[tr][b])))
            if np.mean(acc) > best + 1e-12:          # ties keep the first (smallest) candidate
                best, h = np.mean(acc), cand
    m = model(name, h).fit(X[tr], y[tr])
    return np.flatnonzero(te), m.predict(X[te]), score(m, X[te]), h


def feature_sets(z):
    R, H = z["R"], z["H"]
    SA = R * H / (H + 16.0)
    PC = np.hstack([z["power"], z["logcov"]])
    return {"PC": PC, "RO": R, "SA": SA, "PC+RO": np.hstack([PC, R]), "PC+SA": np.hstack([PC, SA])}


def boot_ci(vals, rng, B=2000):
    vals = np.asarray(vals, float)
    bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(B)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    pred_rows, res_rows, con_rows = [], [], []
    for ds in ("STEW", "MAT"):
        z = np.load(OUT / f"features_{ds}.npz")
        y, g = z["label"], z["subject"]
        subs = np.unique(g)
        per = {}
        for fs_name, X in feature_sets(z).items():
            for name in ("kNN", "SVM", "LDA", "LR"):
                t0 = time.time()
                out = Parallel(n_jobs=2)(delayed(fold)(X, y, g, s, name) for s in subs)
                yp = np.empty(len(y), int); sc = np.empty(len(y))
                hs = []
                for idx, p, s_, h in out:
                    yp[idx] = p; sc[idx] = s_; hs.append(h)
                # participant-level accuracy
                if ds == "STEW":
                    subj_acc = np.array([np.mean(yp[g == s] == y[g == s]) for s in subs])
                    subj_correct = subj_acc
                else:
                    vote = np.array([int(np.mean(yp[g == s]) >= 0.5) for s in subs])
                    truth = np.array([y[g == s][0] for s in subs])
                    subj_correct = (vote == truth).astype(float)
                rng = np.random.default_rng(20261213)
                bacc = balanced_accuracy_score(y, yp)
                # participant bootstrap of segment balanced accuracy
                bs = []
                for _ in range(2000):
                    pick = rng.choice(subs, len(subs))
                    idx = np.concatenate([np.flatnonzero(g == s) for s in pick])
                    if len(np.unique(y[idx])) == 2:
                        bs.append(balanced_accuracy_score(y[idx], yp[idx]))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                auc = roc_auc_score(y, sc)
                row = dict(dataset=ds, features=fs_name, classifier=name, segments=len(y), participants=len(subs),
                           accuracy=float(np.mean(yp == y)), balanced_accuracy=float(bacc), bacc_low=float(lo), bacc_high=float(hi),
                           auroc=float(auc), participant_accuracy=float(np.mean(subj_correct)),
                           hyperparameters=";".join(str(h) for h in hs) if name in GRID else "fixed",
                           seconds=round(time.time() - t0, 1))
                if ds == "MAT":
                    truth = np.array([y[g == s][0] for s in subs])
                    row["participant_balanced_accuracy"] = float(balanced_accuracy_score(truth, (subj_correct == 1) * truth + (subj_correct == 0) * (1 - truth)))
                else:
                    row["participant_balanced_accuracy"] = float("nan")
                res_rows.append(row)
                per[(fs_name, name)] = (yp, sc)
                for i in range(len(y)):
                    pred_rows.append(dict(dataset=ds, features=fs_name, classifier=name, subject=int(g[i]), segment=int(z["index"][i]),
                                          label=int(y[i]), predicted=int(yp[i]), score=float(sc[i])))
                print(ds, fs_name, name, f"bacc {bacc:.4f} auc {auc:.3f} ({row['seconds']}s)", flush=True)
        # paired participant-bootstrap contrasts against PC
        for name in ("kNN", "SVM", "LDA", "LR"):
            for fs_name in ("RO", "SA", "PC+RO", "PC+SA"):
                a, b = per[(fs_name, name)][0], per[("PC", name)][0]
                rng = np.random.default_rng(20261213)
                d0 = balanced_accuracy_score(y, a) - balanced_accuracy_score(y, b)
                bs = []
                for _ in range(2000):
                    pick = rng.choice(subs, len(subs))
                    idx = np.concatenate([np.flatnonzero(g == s) for s in pick])
                    if len(np.unique(y[idx])) == 2:
                        bs.append(balanced_accuracy_score(y[idx], a[idx]) - balanced_accuracy_score(y[idx], b[idx]))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                con_rows.append(dict(dataset=ds, classifier=name, model=fs_name, reference="PC", delta_bacc=float(d0), low=float(lo), high=float(hi)))
    for fname, rows in (("class_results.csv", res_rows), ("class_contrasts.csv", con_rows), ("class_predictions.csv", pred_rows)):
        with open(OUT / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
