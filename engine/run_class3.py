"""Secondary classification study on the 1,249 artifact segments, leave-one-filename-group-out (7 folds).
Every transform, reliability weight, feature selection and inner model choice is fitted on the training
groups of each fold.  Outputs results_engine/class_*.csv."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import skew
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, matthews_corrcoef
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core

OUT = Path(__file__).resolve().parents[1] / "results_engine"
F = np.load(OUT / "features_engine.npz", allow_pickle=True)
lab_all, grp_all = F["label"], F["group"]
ART = lab_all > 0
y, g = lab_all[ART], grp_all[ART]
GROUPS = np.unique(g)
CLASSES = np.arange(1, 8)
SEED = 20261219


def rel(H, kind, lam):
    if kind == "ratio":
        return H / (H + lam)
    if kind == "exp":
        return 1 - np.exp(-H / lam)
    if kind == "none":
        return (H > 0).astype(float)
    raise ValueError(kind)


def block(name):
    A = lambda k: F[k][ART]
    if name == "power": return A("power")
    if name == "logcov": return A("logcov")
    if name == "R": return A("R4")
    if name == "L": return A("L4")
    if name == "Z": return np.nan_to_num(A("Z4"))
    if name == "bc": return A("bc")
    if name.startswith("SA"):                         # SA<lam>[<kind>][_h]
        parts = name.split("_")
        lam = float(parts[0][2:].rstrip("re")) if parts[0][2:].rstrip("re") else 16.0
        kind = "exp" if parts[0].endswith("e") else "ratio"
        hop = parts[1] if len(parts) > 1 else "4"
        return rel(A("H" + hop), kind, lam) * A("R" + hop)
    raise ValueError(name)


SETS = {"PC": ["power", "logcov"], "RO": ["R", "L"], "SA16": ["SA16", "L"], "Z": ["Z", "L"],
        "PC+RO": ["power", "logcov", "R", "L"], "PC+SA16": ["power", "logcov", "SA16", "L"],
        "PC+MS": ["power", "logcov", "SA16_2", "SA16", "SA16_8"], "BC": ["bc"], "BC+RO": ["bc", "R", "L"], "BC+SA16": ["bc", "SA16", "L"],
        "SA4": ["SA4", "L"], "SA64": ["SA64", "L"], "SA16e": ["SA16e", "L"]}


def fold_matrix(names, tr, te):
    """Original preprocessing: z-score on training rows, drop constant columns, clip to [-5,5], divide by sqrt(block dim)."""
    A, Bm = [], []
    for nm in names:
        X = block(nm)
        mu, sd = X[tr].mean(0), X[tr].std(0)
        ok = sd > 1e-12
        sc = np.sqrt(max(ok.sum(), 1))
        A.append(np.clip((X[tr][:, ok] - mu[ok]) / sd[ok], -5, 5) / sc)
        Bm.append(np.clip((X[te][:, ok] - mu[ok]) / sd[ok], -5, 5) / sc)
    return np.hstack(A), np.hstack(Bm)


# ---------------------------------------------------------------- classifiers
def knn(Xtr, ytr, Xte, k=5, metric="euclidean", weights="uniform"):
    return KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights, algorithm="brute").fit(Xtr, ytr).predict(Xte)


CONFIGS = [(k, m, w) for k in range(1, 11) for m in ("euclidean", "cityblock", "cosine") for w in ("uniform", "distance")]


def knn_from_dist(D, ytr, k, weights):
    idx = np.argsort(D, 1, kind="stable")[:, :k]
    out = []
    for r, ii in enumerate(idx):
        if weights == "uniform":
            v = np.bincount(ytr[ii], minlength=8)
        else:
            v = np.bincount(ytr[ii], weights=1 / np.maximum(D[r, ii], 1e-12), minlength=8)
        out.append(int(np.argmax(v)))
    return np.array(out)


def imv(preds, order, qmax):
    """Iterative majority voting over the top-q outcomes (q = 3..qmax); returns dict q -> predictions."""
    res = {}
    for q in range(3, qmax + 1):
        votes = np.stack([preds[o] for o in order[:q]], 1)
        res[q] = np.array([np.bincount(v, minlength=8).argmax() for v in votes])
    return res


def tknn_type(Xtr, ytr, gtr, Xte):
    """kNN ensemble with iterative majority voting, in the style of the authors' tkNN; configurations and the
    number of voted outcomes are chosen by inner leave-one-group-out accuracy on the training groups only."""
    dist_full = {m: cdist(Xtr, Xtr, metric=m) for m in ("euclidean", "cityblock", "cosine")}
    inner = {c: np.zeros(len(ytr), int) for c in range(len(CONFIGS))}
    for h in np.unique(gtr):
        a, b = gtr != h, gtr == h
        for c, (k, m, w) in enumerate(CONFIGS):
            inner[c][b] = knn_from_dist(dist_full[m][np.ix_(b, a)], ytr[a], k, w)
    acc = np.array([np.mean(inner[c] == ytr) for c in range(len(CONFIGS))])
    order = np.argsort(-acc, kind="stable")
    vq = imv(inner, order, 15)
    best_q = max(vq, key=lambda q: (np.mean(vq[q] == ytr), -q))
    dte = {m: cdist(Xte, Xtr, metric=m) for m in ("euclidean", "cityblock", "cosine")}
    outs = {c: knn_from_dist(dte[CONFIGS[c][1]], ytr, CONFIGS[c][0], CONFIGS[c][2]) for c in order[:best_q]}
    return imv(outs, order, best_q)[best_q]


def classify(name, Xtr, ytr, gtr, Xte):
    if name == "kNN": return knn(Xtr, ytr, Xte)
    if name == "tkNN-type": return tknn_type(Xtr, ytr, gtr, Xte)
    if name == "SVM": return SVC(C=1.0, kernel="rbf", gamma="scale").fit(Xtr, ytr).predict(Xte)
    if name == "LDA": return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, ytr).predict(Xte)
    if name == "LR": return LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, ytr).predict(Xte)
    raise ValueError(name)


# ---------------------------------------------------------------- feature selection (fitted on training rows)
def minmax(Xtr, Xte):
    lo, hi = Xtr.min(0), Xtr.max(0)
    sc = np.where(hi - lo > 1e-12, hi - lo, 1)
    return (Xtr - lo) / sc, np.clip((Xte - lo) / sc, 0, 1)


def nca_weights(X, y_, iters=150, batch=16, lam=None, seed=0):
    """Feature-weighting NCA (Yang et al., 2012): maximize the leave-one-out probability of correct
    classification under p_ij proportional to exp(-sum_r w_r^2 |x_ir - x_jr|) minus lam * ||w||^2, Adam steps."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    lam = 1.0 / n if lam is None else lam
    w = np.ones(d)
    m1 = np.zeros(d); m2 = np.zeros(d)
    for t in range(1, iters + 1):
        I = rng.choice(n, size=min(batch, n), replace=False)
        term = np.zeros(d)
        for i in I:
            A = np.abs(X - X[i])                                 # n x d
            Dw = (A * (w ** 2)).sum(1)                         # plain reduction: no BLAS, bit-stable
            Dw[i] = np.inf
            Dw -= Dw.min()
            P = np.exp(-Dw); P /= P.sum()
            Y = (y_ == y_[i]).astype(float)
            pi = (P * Y).sum()
            term += ((P * pi - P * Y)[:, None] * A).sum(0)
        grad = 2 * w * (term / len(I) - lam)                     # gradient of the objective (ascent)
        m1 = 0.9 * m1 + 0.1 * grad; m2 = 0.999 * m2 + 0.001 * grad ** 2
        w += 0.05 * (m1 / (1 - 0.9 ** t)) / (np.sqrt(m2 / (1 - 0.999 ** t)) + 1e-8)
    return w ** 2


def relieff(X, y_, k=10, m=300, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W = np.zeros(d)
    prior = {c: np.mean(y_ == c) for c in np.unique(y_)}
    for i in rng.choice(n, size=min(m, n), replace=False):
        D = np.abs(X - X[i]).sum(1); D[i] = np.inf
        for c in prior:
            idx = np.flatnonzero(y_ == c)
            nn = idx[np.argsort(D[idx])[:k]]
            diff = np.abs(X[nn] - X[i]).mean(0)
            if c == y_[i]:
                W -= diff
            else:
                W += prior[c] / (1 - prior[y_[i]]) * diff
    return W / min(m, n)


def mrmr(X, y_, k=100, seed=0):
    rel_ = mutual_info_classif(X, y_, random_state=seed)
    C = np.abs(np.corrcoef(X.T)); C = np.nan_to_num(C)
    sel = [int(np.argmax(rel_))]
    while len(sel) < min(k, X.shape[1]):
        red = C[:, sel].mean(1)
        sc = rel_ - red; sc[sel] = -np.inf
        sel.append(int(np.argmax(sc)))
    return np.array(sel)


def inner_loss(Xtr, ytr, gtr, cols):
    err = 0
    for h in np.unique(gtr):
        a, b = gtr != h, gtr == h
        p = knn(Xtr[a][:, cols], ytr[a], Xtr[b][:, cols], k=1, metric="cityblock")
        err += np.sum(p != ytr[b])
    return err / len(ytr)


NCA_CACHE = {}


def rank_desc(score, decimals=10):
    """Deterministic descending order: scores rounded to 10 decimals, ties broken by the lower feature index."""
    s = np.round(np.asarray(score, float), decimals)
    return np.lexsort((np.arange(len(s)), -s))


def select(method, Xtr, ytr, gtr):
    Mtr, _ = minmax(Xtr, Xtr)
    d = Xtr.shape[1]
    if method == "none":
        return np.arange(d)
    if method == "chi2":
        return rank_desc(np.nan_to_num(chi2(Mtr, ytr)[0]))[:min(100, d)]
    if method == "ReliefF":
        return rank_desc(relieff(Mtr, ytr))[:min(100, d)]
    if method == "mRMR":
        return mrmr(Mtr, ytr)
    key = (Xtr.shape, float(Xtr.sum()))
    if key not in NCA_CACHE:
        NCA_CACHE[key] = nca_weights(Mtr, ytr)
    w = NCA_CACHE[key]
    order = rank_desc(w)
    if method == "NCA":
        return order[:min(100, d)]
    if method == "INCA":
        counts = list(range(10, min(300, d) + 1, 10))
    elif method == "CWINCA":
        cw = np.cumsum(w[order]) / w.sum()
        start = int(np.searchsorted(cw, 0.25)) + 1; stop = int(np.searchsorted(cw, 0.999)) + 1
        counts = sorted(set(np.linspace(max(start, 2), max(stop, start + 1), 25).astype(int).tolist()))
    else:
        raise ValueError(method)
    losses = [inner_loss(Mtr, ytr, gtr, order[:c]) for c in counts]
    return order[:counts[int(np.argmin(losses))]]


# ---------------------------------------------------------------- metrics
def metrics(cm):
    correct = cm.diagonal(); sup = cm.sum(1); pred = cm.sum(0)
    ba = np.divide(correct, sup, out=np.zeros(len(correct)), where=sup > 0).mean()
    den = sup + pred
    f1 = np.divide(2 * correct, den, out=np.zeros(len(correct)), where=den > 0).mean()
    return correct.sum() / cm.sum(), ba, f1


def mcc_from_cm(cm):
    t = cm.sum(1); p = cm.sum(0); c = cm.trace(); s = cm.sum()
    num = c * s - (t * p).sum(); den = np.sqrt((s ** 2 - (p ** 2).sum()) * (s ** 2 - (t ** 2).sum()))
    return num / den if den > 0 else 0.0


BOOT = np.random.default_rng(SEED).integers(len(GROUPS), size=(2000, len(GROUPS)))


def evaluate(set_name, clf, fs="none", hub=False):
    cms, preds = [], np.zeros(len(y), int)
    hubrow = []
    t0 = time.time()
    for h in GROUPS:
        tr, te = g != h, g == h
        Xtr, Xte = fold_matrix(SETS[set_name], tr, te)
        cols = select(fs, Xtr, y[tr], g[tr]) if fs != "none" else np.arange(Xtr.shape[1])
        p = classify(clf, Xtr[:, cols], y[tr], g[tr], Xte[:, cols])
        preds[te] = p
        cms.append(confusion_matrix(y[te], p, labels=CLASSES))
        if hub:
            hubrow.append(hubness(Xtr[:, cols], Xte[:, cols]))
    cms = np.array(cms)
    acc, ba, f1 = metrics(cms.sum(0))
    bo = np.array([metrics(c)[2] for c in cms[BOOT].sum(1)])
    row = dict(features=set_name, classifier=clf, selection=fs, accuracy=acc, balanced_accuracy=ba, macro_f1=f1,
               mcc=mcc_from_cm(cms.sum(0)), f1_low=float(np.quantile(bo, .025)), f1_high=float(np.quantile(bo, .975)),
               predicted_classes=int(len(np.unique(preds))), seconds=time.time() - t0)
    if hub:
        for k in hubrow[0]:
            row[k] = float(np.mean([r[k] for r in hubrow]))
    return row, cms, bo


def hubness(Xtr, Xte, k=5):
    D = cdist(Xte, Xtr)
    nn = np.argsort(D, 1)[:, :k]
    occ = np.bincount(nn.ravel(), minlength=len(Xtr))
    top = np.sort(occ)[::-1][:max(1, len(Xtr) // 100)].sum() / occ.sum()
    ev = np.linalg.eigvalsh(np.cov(Xtr.T)) if Xtr.shape[1] > 1 else np.array([1.0])
    ev = np.clip(ev, 0, None)
    return dict(k_occurrence_skewness=float(skew(occ)), hub_share_top1=float(top), never_neighbour=float(np.mean(occ == 0)),
                near_far_ratio=float(np.mean(D.min(1) / D.max(1))), effective_dimension=float(ev.sum() ** 2 / (ev ** 2).sum()))


# ---------------------------------------------------------------- support-aware kNN
def sa_distance(Ra, Ha, Rb, Hb, lam, metric):
    wa, wb = rel(Ha, "ratio", lam), rel(Hb, "ratio", lam)
    Dm = np.zeros((len(Ra), len(Rb)))
    for i in range(len(Ra)):
        w = np.minimum(wa[i], wb)                       # common support only
        sw = w.sum(1)
        if metric == "euclidean":
            d = np.sqrt((w * (Ra[i] - Rb) ** 2).sum(1) / np.maximum(sw, 1e-12))
        elif metric == "manhattan":
            d = (w * np.abs(Ra[i] - Rb)).sum(1) / np.maximum(sw, 1e-12)
        else:
            num = (w * Ra[i] * Rb).sum(1)
            den = np.sqrt((w * Ra[i] ** 2).sum(1) * (w * Rb ** 2).sum(1))
            d = 1 - np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        d[sw <= 1e-12] = np.inf                         # no common support: never a neighbour (predefined)
        Dm[i] = d
    return Dm


def evaluate_sa(lam, metric):
    R, H = F["R4"][ART], F["H4"][ART]
    cms = []; hub = []
    preds = np.zeros(len(y), int)
    for h in GROUPS:
        tr, te = g != h, g == h
        D = sa_distance(R[te], H[te], R[tr], H[tr], lam, metric)
        Dfin = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan)) * 10)
        p = knn_from_dist(Dfin, y[tr], 5, "uniform")
        preds[te] = p
        cms.append(confusion_matrix(y[te], p, labels=CLASSES))
        nn = np.argsort(Dfin, 1)[:, :5]
        occ = np.bincount(nn.ravel(), minlength=tr.sum())
        hub.append(dict(k_occurrence_skewness=float(skew(occ)), hub_share_top1=float(np.sort(occ)[::-1][:max(1, tr.sum() // 100)].sum() / occ.sum()),
                        never_neighbour=float(np.mean(occ == 0)), near_far_ratio=float(np.mean(Dfin.min(1) / Dfin.max(1)))))
    cms = np.array(cms)
    acc, ba, f1 = metrics(cms.sum(0))
    bo = np.array([metrics(c)[2] for c in cms[BOOT].sum(1)])
    row = dict(features=f"SA-R lambda={lam:g}", classifier=f"kNN support-aware {metric}", selection="none", accuracy=acc,
               balanced_accuracy=ba, macro_f1=f1, mcc=mcc_from_cm(cms.sum(0)), f1_low=float(np.quantile(bo, .025)),
               f1_high=float(np.quantile(bo, .975)), predicted_classes=int(len(np.unique(preds))), seconds=0.0)
    for k in hub[0]:
        row[k] = float(np.mean([r[k] for r in hub]))
    row["effective_dimension"] = np.nan
    return row, cms, bo


def main():
    rows, boots, cmsd = [], {}, {}
    plan = [(s, c, "none", True) for s in ("PC", "RO", "SA16", "Z", "PC+RO", "PC+SA16", "PC+MS", "BC", "BC+RO", "BC+SA16", "SA4", "SA64", "SA16e")
            for c in ("kNN",)]
    plan += [(s, c, "none", False) for s in ("PC", "RO", "SA16", "PC+RO", "PC+SA16", "PC+MS", "BC", "BC+RO", "BC+SA16")
             for c in ("tkNN-type", "SVM", "LDA", "LR")]
    plan += [(s, c, fs, False) for s in ("RO", "PC+SA16") for c in ("kNN", "SVM") for fs in ("chi2", "ReliefF", "mRMR", "NCA", "INCA", "CWINCA")]
    t0 = time.time()
    for s, c, fs, hub in plan:
        row, cms, bo = evaluate(s, c, fs, hub)
        key = f"{s}|{c}|{fs}"
        rows.append(row); boots[key] = bo; cmsd[key] = cms.sum(0).tolist()
        print(f"{key}: F1 {row['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    for lam in (4.0, 16.0, 64.0):
        for metric in ("euclidean", "manhattan", "cosine"):
            row, cms, bo = evaluate_sa(lam, metric)
            key = f"{row['features']}|{row['classifier']}|none"
            rows.append(row); boots[key] = bo; cmsd[key] = cms.sum(0).tolist()
            print(f"{key}: F1 {row['macro_f1']:.4f}", flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(OUT / "class_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) + [k for k in keys if k not in rows[0]]); w.writeheader(); w.writerows(rows)
    (OUT / "class_confusion.json").write_text(json.dumps(cmsd, indent=1))
    ref = {c: boots[f"PC|{c}|none"] for c in ("kNN", "tkNN-type", "SVM", "LDA", "LR")}
    con = []
    for k, bo in boots.items():
        s, c, fs = k.split("|")
        base = ref.get(c if c in ref else "kNN")
        d = bo - base
        r0 = next(r for r in rows if f"{r['features']}|{r['classifier']}|{r['selection']}" == k)
        rb = next(r for r in rows if r["features"] == "PC" and r["classifier"] == (c if c in ref else "kNN") and r["selection"] == "none")
        con.append(dict(model=k, reference=f"PC|{c if c in ref else 'kNN'}|none", delta_f1=r0["macro_f1"] - rb["macro_f1"],
                        low=float(np.quantile(d, .025)), high=float(np.quantile(d, .975))))
    with open(OUT / "class_contrasts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(con[0])); w.writeheader(); w.writerows(con)


if __name__ == "__main__":
    main()
