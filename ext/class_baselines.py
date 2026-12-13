#!/usr/bin/env python3
"""Nested LOSO comparison of ReturnOrderPat with the archived original extractors on matched windows
(specification addendum 5). Writes results_ext/baseline_results.csv and baseline_contrasts.csv."""
import csv
import glob
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from class_public import fold  # noqa: E402

OUT = ROOT / "results_ext"
import os  # noqa: E402
SKIP_SUB = os.environ.get("SKIP_SUB") == "1"
PART = os.environ.get("PART", "all")
BASE = ROOT / "ext" / "baselines"
CACHE = ROOT / ".cache_r4" / "baseline_preds"; CACHE.mkdir(parents=True, exist_ok=True)


def chunks(ds, method, L):
    fs = sorted(glob.glob(str(BASE / f"feat_{ds}_{method}_{L}s" / "chunk_*.mat")))
    return np.vstack([loadmat(f)["F"] for f in fs]) if fs else None


def sets(ds, L, sub=None):
    z = np.load(OUT / f"wfeat_{ds}_{L}s.npz")
    idx = np.arange(len(z["label"])) if sub is None else np.arange(0, len(z["label"]), sub)
    R, H = z["R"][idx], z["H"][idx]
    PC = np.hstack([z["power"], z["logcov"]])[idx]; SA = R * H / (H + 16.0)
    out = {"PC": PC, "RO": R, "SA": SA, "PC+RO": np.hstack([PC, R])}
    if L == 5:
        names = ("biomarkerpat",) if sub is None else ("biomarkerpat", "CodonPat")
    else:
        names = ("BioTWavePat",)
    for m in names:
        if m == "CodonPat":
            fs = sorted(glob.glob(str(BASE / f"feat_{ds}_CodonPat_{L}s_s{sub}" / "chunk_*.mat")))
            F = np.vstack([loadmat(f)["F"] for f in fs]) if fs else None
            I = np.concatenate([loadmat(f)["I"].ravel() for f in fs]) - 1 if fs else None
            if F is None or len(F) != len(idx) or not np.array_equal(I, idx):
                raise SystemExit(f"missing or incomplete CodonPat features: {ds}")
        else:
            F = chunks(ds, m, L)
            if F is None or len(F) != len(z["label"]):
                raise SystemExit(f"missing or incomplete features: {ds} {m} {L}s")
            F = F[idx]
        F = np.nan_to_num(F)
        out[m] = F; out[m + "+RO"] = np.hstack([F, R])
    return out, z["label"][idx], z["subject"][idx]


def boot(y, g, a, b, rng):
    subs = np.unique(g); bs = []
    for _ in range(2000):
        pick = rng.choice(subs, len(subs)); idx = np.concatenate([np.flatnonzero(g == s) for s in pick])
        if len(np.unique(y[idx])) == 2:
            bs.append(balanced_accuracy_score(y[idx], a[idx]) - (balanced_accuracy_score(y[idx], b[idx]) if b is not None else 0))
    return np.percentile(bs, [2.5, 97.5])


res, con = [], []
for ds in ("STEW", "MAT"):
    for L, sub in [x for x in ((5, None), (15, None), (5, 3)) if x[1] is None or not SKIP_SUB] if PART != "sub" else ((5, 3),):
        S, y, g = sets(ds, L, sub)
        tag = f"{L}" if sub is None else f"{L}sub{sub}"
        pred = {}
        for name, X in S.items():
            for clf in ("kNN", "SVM", "LDA"):
                if clf == "LDA" and X.shape[1] > 2000:
                    continue                                   # addendum 3: LDA only up to 2,000 dimensions
                t0 = time.time()
                ck = CACHE / f"{ds}_{tag}_{name.replace('+', 'p')}_{clf}.npz"
                if ck.exists():
                    z_ = np.load(ck); yp, sc = z_["yp"], z_["sc"]
                    lo, hi = boot(y, g, yp, None, np.random.default_rng(20261213))
                    res.append(dict(dataset=ds, window_s=tag, features=name, dimension=X.shape[1], classifier=clf, windows=len(y),
                                    balanced_accuracy=balanced_accuracy_score(y, yp), low=lo, high=hi, auroc=roc_auc_score(y, sc), seconds=float(z_["sec"])))
                    pred[(name, clf)] = yp
                    continue
                out = Parallel(n_jobs=2)(delayed(fold)(X, y, g, s, clf) for s in np.unique(g))
                yp = np.empty(len(y), int); sc = np.empty(len(y))
                for idx, p, s_, h in out:
                    yp[idx] = p; sc[idx] = s_
                lo, hi = boot(y, g, yp, None, np.random.default_rng(20261213))
                res.append(dict(dataset=ds, window_s=tag, features=name, dimension=X.shape[1], classifier=clf, windows=len(y),
                                balanced_accuracy=balanced_accuracy_score(y, yp), low=lo, high=hi, auroc=roc_auc_score(y, sc),
                                seconds=round(time.time() - t0, 1)))
                pred[(name, clf)] = yp
                np.savez(ck, yp=yp, sc=sc, sec=res[-1]["seconds"])
                print(ds, tag, name, clf, f"{res[-1]['balanced_accuracy']:.4f}", flush=True)
        for clf in ("kNN", "SVM", "LDA"):
            for a, b in [(m, "RO") for m in S if m not in ("RO",)] + [(m + "+RO", m) for m in S if m in ("biomarkerpat", "CodonPat", "BioTWavePat", "PC")] + [(m, "PC") for m in S if m in ("biomarkerpat", "CodonPat", "BioTWavePat")]:
                if (a, clf) in pred and (b, clf) in pred:
                    lo, hi = boot(y, g, pred[(a, clf)], pred[(b, clf)], np.random.default_rng(20261213))
                    con.append(dict(dataset=ds, window_s=tag, classifier=clf, model=a, reference=b,
                                    delta=balanced_accuracy_score(y, pred[(a, clf)]) - balanced_accuracy_score(y, pred[(b, clf)]), low=lo, high=hi))
suffix = {"all": "", "sub": "_sub"}[PART] if not SKIP_SUB else "_full"
for fname, rows in ((f"baseline_results{suffix}.csv", res), (f"baseline_contrasts{suffix}.csv", con)):
    with open(OUT / fname, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
