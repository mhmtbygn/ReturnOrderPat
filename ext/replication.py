#!/usr/bin/env python3
"""Cross-participant replication certificate (specification analysis 3) and participant-level class comparison of
rejection rates (analysis 1). Reads results_ext/features_*.npz, segment_tests.csv and the artifact archive features.
Writes results_ext/replication_cells.csv, replication_summary.csv, participant_rates.csv."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_ext"
K = 6
CELLS = [(a, i, j) for a in range(K) for i in range(K) for j in range(i + 1, K) if a not in (i, j)]
REG = ("FL", "FR", "TL", "TR", "OL", "OR")
ALPHA = slice(2 * len(CELLS), 3 * len(CELLS))
rng = np.random.default_rng(20261214)


def signflip(v, draws=20000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 3:
        return np.nan, len(v)
    obs = abs(v.mean())
    s = rng.choice([-1.0, 1.0], size=(draws, len(v)))
    return float((1 + np.sum(np.abs((s * v).mean(1)) >= obs - 1e-12)) / (draws + 1)), len(v)


def holm(p):
    p = np.where(np.isfinite(p), p, 1.0); o = np.argsort(p); out = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); out[i] = min(1.0, run)
    return out


def subject_means(R, H, g, mask):
    subs = np.unique(g[mask]); M = np.full((len(subs), len(CELLS)), np.nan)
    for k, s in enumerate(subs):
        m = mask & (g == s)
        r, h = R[m], H[m]
        with np.errstate(invalid="ignore"):
            M[k] = np.where((h > 0).sum(0) > 0, np.nansum(np.where(h > 0, r, 0), 0) / (h > 0).sum(0), np.nan)
    return subs, M


rows = []
means = {}
for ds in ("STEW", "MAT"):
    z = np.load(OUT / f"features_{ds}.npz")
    R, H, y, g = z["R"][:, ALPHA], z["H"][:, ALPHA], z["label"], z["subject"]
    for lab in (0, 1):
        subs, M = subject_means(R, H, g, y == lab)
        means[(ds, lab)] = np.nanmean(M, 0)
        ps = [signflip(M[:, c]) for c in range(len(CELLS))]
        ph = holm(np.array([p for p, _ in ps]))
        for c, (a, i, j) in enumerate(CELLS):
            rows.append(dict(dataset=ds, contrast=f"label {lab}", anchor=REG[a], first=REG[i], second=REG[j],
                             participants=ps[c][1], mean_rstar=float(np.nanmean(M[:, c])),
                             positive_fraction=float(np.nanmean(M[:, c] > 0)), p_signflip=ps[c][0], p_holm=float(ph[c])))
    if ds == "STEW":
        s0, M0 = subject_means(R, H, g, y == 0); s1, M1 = subject_means(R, H, g, y == 1)
        assert np.array_equal(s0, s1)
        D = M1 - M0
        ps = [signflip(D[:, c]) for c in range(len(CELLS))]; ph = holm(np.array([p for p, _ in ps]))
        for c, (a, i, j) in enumerate(CELLS):
            rows.append(dict(dataset=ds, contrast="high - low (paired)", anchor=REG[a], first=REG[i], second=REG[j],
                             participants=ps[c][1], mean_rstar=float(np.nanmean(D[:, c])),
                             positive_fraction=float(np.nanmean(D[:, c] > 0)), p_signflip=ps[c][0], p_holm=float(ph[c])))
# artifact archive, clean segments, same cells (exploratory cross-dataset comparison)
fa = np.load(ROOT / "results_engine" / "features_engine.npz")
Ra, Ha, la = fa["R4"][:, ALPHA], fa["H4"][:, ALPHA], fa["label"]
with np.errstate(invalid="ignore"):
    art = np.nansum(np.where(Ha[la == 0] > 0, Ra[la == 0], 0), 0) / (Ha[la == 0] > 0).sum(0)
with open(OUT / "replication_cells.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
df = pd.DataFrame(rows)
summ = []
for (ds, ct), d in df.groupby(["dataset", "contrast"], sort=False):
    summ.append(dict(dataset=ds, contrast=ct, cells=len(d), holm_significant=int((d.p_holm <= 0.05).sum()),
                     uncorrected_significant=int((d.p_signflip <= 0.05).sum())))
pairs = [("STEW", 0, "MAT", 1), ("STEW", 0, "STEW", 1), ("MAT", 0, "MAT", 1)]
for a_ds, a_l, b_ds, b_l in pairs:
    u, v = means[(a_ds, a_l)], means[(b_ds, b_l)]
    ok = np.isfinite(u) & np.isfinite(v) & (u != 0) & (v != 0)
    summ.append(dict(dataset=f"{a_ds} {a_l} vs {b_ds} {b_l}", contrast="sign agreement of cell means", cells=int(ok.sum()),
                     holm_significant=int((np.sign(u[ok]) == np.sign(v[ok])).sum()), uncorrected_significant=float(np.corrcoef(u[ok], v[ok])[0, 1])))
for ds, l in (("STEW", 0), ("MAT", 1)):
    u = means[(ds, l)]; ok = np.isfinite(u) & np.isfinite(art) & (u != 0) & (art != 0)
    summ.append(dict(dataset=f"artifact clean vs {ds} {l}", contrast="sign agreement of cell means", cells=int(ok.sum()),
                     holm_significant=int((np.sign(u[ok]) == np.sign(art[ok])).sum()), uncorrected_significant=float(np.corrcoef(u[ok], art[ok])[0, 1])))
pd.DataFrame(summ).rename(columns={"holm_significant": "holm_significant_or_agreeing", "uncorrected_significant": "uncorrected_or_correlation"}).to_csv(OUT / "replication_summary.csv", index=False)
# participant-level rejection rates and class comparison
t = pd.read_csv(OUT / "segment_tests.csv"); t["rej"] = t.p_comb <= 0.05
pr = t.groupby(["dataset", "hop", "subject", "label"]).rej.mean().reset_index()
pr.to_csv(OUT / "participant_rates.csv", index=False)
out = []
for (ds, hop), d in pr.groupby(["dataset", "hop"]):
    if ds == "STEW":
        p = d.pivot(index="subject", columns="label", values="rej"); diff = (p[1] - p[0]).values
        pv, n = signflip(diff); out.append(dict(dataset=ds, hop=hop, test="paired sign-flip, high - low", effect=float(diff.mean()), p=pv, participants=n))
    else:
        x, lab = d.rej.values, d.label.values; obs = x[lab == 1].mean() - x[lab == 0].mean()
        null = [(lambda pl: x[pl == 1].mean() - x[pl == 0].mean())(rng.permutation(lab)) for _ in range(20000)]
        pv = (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / 20001
        out.append(dict(dataset=ds, hop=hop, test="label permutation, high - low", effect=float(obs), p=float(pv), participants=len(x)))
pd.DataFrame(out).to_csv(OUT / "participant_class_tests.csv", index=False)
print(pd.DataFrame(summ).to_string()); print(pd.DataFrame(out).to_string())
