#!/usr/bin/env python3
"""Relation certificates for every segment whose combined order-1 test rejects at the reference scale (alpha, h = 4).
For the supported pair with the largest |Z| at the test anchor:
  statistical    two-sided permutation p (9,999 route permutations) and Holm over the anchor's supported pairs
  support        H = H+ + H-, weight w = H/(H+16)
  reversal       R* recomputed from the time-reversed raw EEG; certificate passes if it equals -R* exactly
  perturbation   share of leave-one-route-out words that keep the sign; share of 20 noisy copies (white noise at 20 dB
                 SNR per channel, added to the raw EEG) that keep the sign
  counterfactual smallest number of routes whose deletion makes the paired count X_D change sign or vanish (greedy by
                 contribution; an upper bound on the exact minimum)
  replication    (STEW, MAT) Holm-adjusted sign-flip p of the same cell across participants and agreement of the
                 participant-level sign with the segment sign
Writes results_ext/certificates.csv and certificates_summary.csv."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "engine")); sys.path.insert(0, str(ROOT / "ext"))
import core  # noqa: E402
import public_eeg as pe  # noqa: E402

OUT = ROOT / "results_ext"
K = 6
REG = ("FL", "FR", "TL", "TR", "OL", "OR")
PAIRS = core.pairs(K)


def pair_counts(e, i, j):
    """D and H of a single mark word for the ordered pair (i, j)."""
    D = ci = cj = 0
    for v in e:
        if v == j:
            D += ci; cj += 1
        elif v == i:
            D -= cj; ci += 1
    return D, ci * cj


def rstar(dep, arr, i, j):
    d1, h1 = pair_counts(dep, i, j); d2, h2 = pair_counts(arr, i, j)
    return 0.5 * ((d1 / h1 if h1 else 0.0) + (d2 / h2 if h2 else 0.0)), d1 + d2, h1 + h2


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p, kind="stable"); out = np.empty_like(p); run = 0.0
    for r, k in enumerate(o):
        run = max(run, (len(p) - r) * p[k]); out[k] = min(1.0, run)
    return out


def word_of(x, ds):
    return pe.words(x, pe.ATLAS[ds], 4)[0][2]


def certify(x, ds, seed, rng):
    w = word_of(x, ds)
    a = core.test_anchor(w, K)
    dep, arr = core.route_marks(w, a)
    if len(dep) < 2:
        return None
    Dp, Dm, _, _ = core.route_perm(dep, arr, K, 9999, seed)
    X = Dp + Dm
    Sig = core.moment_blocks(dep, arr, K, components=("D",))[0]
    var = np.diag(Sig)[:len(PAIRS)]
    cand = [q for q, (i, j) in enumerate(PAIRS) if a not in (i, j) and var[q] > 1e-12]
    if not cand:
        return None
    pv = np.array([(1 + np.sum(np.abs(X[1:, q]) >= abs(X[0, q]) - 1e-9)) / len(X) for q in cand])
    z = np.array([X[0, q] / np.sqrt(var[q]) for q in cand])
    k = int(np.argmax(np.abs(z))); q = cand[k]; i, j = PAIRS[q]
    r0, xd, H = rstar(dep, arr, i, j)
    s0 = np.sign(xd)
    # reversal certificate from the reversed raw EEG
    wr = word_of(x[::-1].copy(), ds)
    dr, ar = core.route_marks(wr, a)
    rr, _, _ = rstar(dr, ar, i, j)
    # leave-one-route-out
    keep = [np.sign(rstar(np.delete(dep, u), np.delete(arr, u), i, j)[1]) == s0 for u in range(len(dep))]
    # noise perturbation at 20 dB SNR
    sd = x.std(0) / 10.0
    noisy = []
    for _ in range(20):
        wn = word_of(x + rng.standard_normal(x.shape) * sd, ds)
        dn, an_ = core.route_marks(wn, a)
        noisy.append(np.sign(rstar(dn, an_, i, j)[1]) == s0 if len(dn) else False)
    # greedy counterfactual: delete routes with the largest contribution in the direction of the sign
    d_, a_ = dep.copy(), arr.copy(); steps = 0
    while len(d_) and np.sign(rstar(d_, a_, i, j)[1]) == s0 and s0 != 0:
        contrib = [s0 * (rstar(d_, a_, i, j)[1] - rstar(np.delete(d_, u), np.delete(a_, u), i, j)[1]) for u in range(len(d_))]
        u = int(np.argmax(contrib)); d_ = np.delete(d_, u); a_ = np.delete(a_, u); steps += 1
    return dict(anchor=REG[a], first=REG[i], second=REG[j], routes=len(dep), support=H, weight=H / (H + 16.0), rstar=r0,
                z=float(z[k]), p_perm=float(pv[k]), p_holm=float(holm(pv)[k]), tested_pairs=len(cand),
                reversal_rstar=rr, reversal_exact=bool(abs(rr + r0) < 1e-12), loo_keep=float(np.mean(keep)),
                noise_keep=float(np.mean(noisy)), counterfactual_routes=steps, counterfactual_share=steps / len(dep))


def main():
    rows = []
    rng = np.random.default_rng(20261216)
    seg = pd.read_csv(OUT / "segment_tests.csv")
    rep = pd.read_csv(OUT / "replication_cells.csv")
    for ds in ("STEW", "MAT"):
        X, lab, sub, idx = pe.load(ds)
        rej = seg[(seg.dataset == ds) & (seg.hop == 4) & (seg.p_comb <= 0.05)]
        key = {(s, l, k): n for n, (s, l, k) in enumerate(zip(sub, lab, idx))}
        for r in rej.itertuples():
            n = key[(r.subject, r.label, r.segment)]
            c = certify(X[n], ds, 20261216 + n, rng)
            if c is None:
                continue
            rp = rep[(rep.dataset == ds) & (rep.contrast == f"label {r.label}") & (rep.anchor == c["anchor"]) & (rep.first == c["first"]) & (rep.second == c["second"])]
            c.update(dataset=ds, subject=int(r.subject), label=int(r.label), segment=int(r.segment),
                     replication_p_holm=float(rp.p_holm.iloc[0]) if len(rp) else np.nan,
                     replication_same_sign=bool(np.sign(rp.mean_rstar.iloc[0]) == np.sign(c["rstar"])) if len(rp) else np.nan)
            rows.append(c)
        print(ds, len(rows), flush=True)
    # artifact archive (no participant identifiers: no replication certificate)
    import eeg3
    sig, names, lab, grp = eeg3.signals_and_meta()
    ms = pd.read_csv(ROOT / "results_engine" / "ms_tests.csv")
    rej = ms[(ms.family == "scale") & (ms.hop == 4) & (ms.offset == 0) & (ms.method == "circular") & (ms["rule"] == "dominant") & (ms.p_comb <= 0.05)]
    for r in rej.itertuples():
        n = names.index(r.file)
        c = certify(np.asarray(sig[n], float), "STEW", 20261216 + 100000 + n, rng)   # archive uses the Emotiv atlas
        if c is None:
            continue
        c.update(dataset="Artifact", subject=-1, label=int(lab[n]), segment=n, replication_p_holm=np.nan, replication_same_sign=np.nan)
        rows.append(c)
    print("Artifact", len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "certificates.csv", index=False)
    summ = []
    for ds, d in df.groupby("dataset", sort=False):
        stat = d.p_holm <= 0.05; sup = d.weight >= 0.5; rev = d.reversal_exact
        pert = (d.loo_keep >= 0.9) & (d.noise_keep >= 0.8); cf = d.counterfactual_routes >= 3
        allc = stat & sup & rev & pert & cf
        row = dict(dataset=ds, relations=len(d), statistical=float(stat.mean()), support=float(sup.mean()), reversal=float(rev.mean()),
                   perturbation=float(pert.mean()), counterfactual=float(cf.mean()), all_within_segment=float(allc.mean()),
                   median_loo_keep=float(d.loo_keep.median()), median_noise_keep=float(d.noise_keep.median()),
                   median_counterfactual_routes=float(d.counterfactual_routes.median()))
        if ds != "Artifact":
            repl = d.replication_p_holm <= 0.05
            row["replication"] = float(repl.mean()); row["all_with_replication"] = float((allc & repl).mean())
        else:
            row["replication"] = np.nan; row["all_with_replication"] = np.nan
        summ.append(row)
    pd.DataFrame(summ).to_csv(OUT / "certificates_summary.csv", index=False)
    print(pd.DataFrame(summ).to_string())


if __name__ == "__main__":
    main()
