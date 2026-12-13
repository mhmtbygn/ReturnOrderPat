#!/usr/bin/env python3
"""Null distribution of the weighted MAT RO classifiers: the identical procedure of audit/audit_classifiers.py
(participant-weighted fit, inner StratifiedGroupKFold(3) over training participants, C in {0.1, 1},
participant-level threshold selection, LOSO) applied after permuting the participant labels (10 low / 26 high kept).
Usage: python3 -I audit/null_weighted.py KIND START STOP  -> audit/results/null_KIND_START.csv
KIND is balanced_LR or balanced_SVM; the paper uses START=0, STOP=24 (permutation k uses numpy default_rng([20261212, k]))."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as ba
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
R = ROOT.parent / "results_ext"
kind, start, stop = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def fit(X, y, g, C):
    w = np.array([1 / np.sum(g == s) for s in g]); w = w / np.array([w[y == c].sum() for c in y]); w = w / w.mean()
    est = LogisticRegression(C=C, max_iter=1000, solver="liblinear") if kind == "balanced_LR" else SVC(C=C, gamma="scale")
    sc = StandardScaler().fit(X, sample_weight=w); est.fit(sc.transform(X), y, sample_weight=w); return sc, est


def predict(m, X):
    return m[1].decision_function(m[0].transform(X))


def run(X, y, g):
    subj = []
    for s in np.unique(g):
        tr = g != s; te = ~tr; a, b, c = X[tr], y[tr], g[tr]; best = (-np.inf, None, None)
        for C in [.1, 1.]:
            oof = np.empty(len(b)); sp = StratifiedGroupKFold(3, shuffle=True, random_state=173)
            for i, j in sp.split(a, b, c):
                oof[j] = predict(fit(a[i], b[i], c[i], C), a[j])
            sv = pd.DataFrame({"g": c, "y": b, "score": oof}).groupby("g").agg({"y": "first", "score": "mean"})
            for t in np.unique(np.r_[0, np.quantile(sv.score, np.linspace(0, 1, 11))]):
                v = ba(sv.y, sv.score >= t)
                if v > best[0] + 1e-12:
                    best = (v, C, float(t))
        _, C, t = best
        subj.append((y[te][0], np.mean(predict(fit(a, b, c, C), X[te]) - t)))
    yt = np.array([u for u, _ in subj]); sc = np.array([v for _, v in subj])
    return ba(yt, sc >= 0)


z = np.load(R / "features_MAT.npz"); y0, g = z["label"], z["subject"]; X = z["R"]
subs = np.unique(g); lab = np.array([y0[g == s][0] for s in subs])
rows = []
for k in range(start, stop):
    rng = np.random.default_rng([20261212, k])
    perm = rng.permutation(lab); m = dict(zip(subs, perm)); y = np.array([m[s] for s in g])
    rows.append(dict(kind=kind, perm=k, participant_bacc=run(X, y, g))); print(kind, k, rows[-1]["participant_bacc"], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results" / f"null_{kind}_{start}.csv", index=False)
