"""Multichannel Fourier-transform surrogate test (alpha band, 4-sample blocks).

For each segment, S = 99 surrogates are drawn.  Each surrogate multiplies the rfft of
all 14 channels by the same random phase exp(i phi_f) at every frequency bin
f = 1, ..., N/2 - 1 (phi_f ~ U[0, 2 pi)); the DC and Nyquist bins are left unchanged and
real.  This keeps every channel's periodogram and the full cross-periodogram matrix
X_a(f) conj(X_b(f)) (hence all circular auto- and cross-correlations).  Preservation is
checked numerically for each surrogate and the worst errors are saved.  The surrogate
is symbolized with the unchanged encoder (encode_eeg, alpha, hop 4), and T_all and T_adj
are computed (a) at the surrogate word's own test anchor and (b) at the observed word's
anchor.  p = (1 + #{T_s >= T_obs})/(S + 1) per statistic, combined as
min(1, 2 min(p_all, p_adj)), exactly as in the route-permutation test.

Null hypothesis of this test: the segment is one circular realization of a stationary
linear Gaussian multichannel process whose cross-spectrum equals the observed
cross-periodogram.  It is a different null from the complete-route permutation test,
which conditions on the observed symbol word, and its results are reported separately.
Seeds: numpy default_rng([SEED + 400, segment_index]).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from eeg_common import SEED, load_signals, read_csv, write_csv
from returnorder import K, REGIONS, encode_eeg
from returnorder_moments import ReturnOrderExt, test_anchor

SURROGATE_SEED = SEED + 400
ASSUMPTIONS = (
    "Null model: each 5-s segment is treated as one circular realization of a stationary, "
    "linear, Gaussian 14-channel process with cross-spectral matrix fixed at the observed "
    "cross-periodogram. Applying one random phase per frequency to all channels keeps every "
    "channel's periodogram and every cross-periodogram (therefore the circular auto- and "
    "cross-correlation functions) and randomizes everything else, including nonlinear and "
    "non-stationary structure and the alignment of the segment ends. DC and Nyquist bins are "
    "kept real and unchanged. The test therefore asks whether the observed return order is "
    "unusual among signals with the same second-order (linear) structure; rejection can arise "
    "from any departure from that null (non-Gaussianity, non-stationarity, edge discontinuity "
    "under circular wrapping), not only from ordered returns. It is reported separately from "
    "the complete-route permutation test, which conditions on the observed symbol word and "
    "its transition (order 1) or trigram (order 2) counts.")


def surrogate(X, rng, n):
    phases = rng.uniform(0, 2*np.pi, size=X.shape[0])
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    return np.fft.irfft(X*np.exp(1j*phases)[:, None], n=n, axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--original", type=Path, default=Path("results"))
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    ap.add_argument("--surrogates", type=int, default=99)
    ap.add_argument("--limit", type=int, default=None, help="first N segments only (smoke test)")
    args = ap.parse_args()
    ext = ReturnOrderExt(args.build)
    names, labels, groups, signals = load_signals(args.dataset, args.original/"inventory.csv")
    if args.limit:
        names, labels = names[:args.limit], labels[:args.limit]
    perm = {(r["file"], int(r["condition_order"])): float(r["p"])
            for r in read_csv(args.original/"eeg_null_tests.csv") if r["band"] == "alpha"}
    rows = []
    S = args.surrogates
    for idx, name in enumerate(names):
        x = signals[idx]
        n = len(x)
        rng = np.random.default_rng([SURROGATE_SEED, idx])
        X = np.fft.rfft(x, axis=0)
        P = np.abs(X)**2
        C = np.einsum("fa,fb->fab", X, X.conj())
        cscale = np.abs(C).max()
        word = encode_eeg(x)[0][2]
        a = test_anchor(word, K)
        t_obs = ext.stat(word, a, K)
        t_own, t_fix = np.zeros((S, 2)), np.zeros((S, 2))
        err_p_abs = err_p_rel = err_c_abs = err_c_rel = 0.0
        same_anchor = 0
        for s in range(S):
            xs = surrogate(X, rng, n)
            Xs = np.fft.rfft(xs, axis=0)
            dp = np.abs(np.abs(Xs)**2 - P)
            err_p_abs = max(err_p_abs, dp.max())
            err_p_rel = max(err_p_rel, (dp/np.maximum(P, P.max()*1e-300)).max() if P.max() > 0 else 0)
            dc = np.abs(np.einsum("fa,fb->fab", Xs, Xs.conj()) - C)
            err_c_abs = max(err_c_abs, dc.max())
            err_c_rel = max(err_c_rel, dc.max()/cscale)
            ws = encode_eeg(xs)[0][2]
            a_s = test_anchor(ws, K)
            same_anchor += a_s == a
            t_own[s] = ext.stat(ws, a_s, K)
            t_fix[s] = ext.stat(ws, a, K)
        row = dict(file=name, label=int(labels[idx]), anchor=REGIONS[a],
                   T_all=t_obs[0], T_adj=t_obs[1], surrogates=S, surrogates_same_anchor=same_anchor)
        for tag, T in (("own", t_own), ("fixed", t_fix)):
            p = (1 + (T >= t_obs[None, :]).sum(axis=0))/(S + 1)
            row.update({f"p_all_{tag}": p[0], f"p_adj_{tag}": p[1], f"p_{tag}": min(1.0, 2*p.min()),
                        f"null_mean_T_all_{tag}": T[:, 0].mean(), f"null_mean_T_adj_{tag}": T[:, 1].mean()})
        row.update(max_abs_err_power=err_p_abs, max_rel_err_power=err_p_rel,
                   max_abs_err_cross=err_c_abs, max_rel_err_cross=err_c_rel,
                   p_perm_order1=perm[(name, 1)], p_perm_order2=perm[(name, 2)])
        rows.append(row)
        if (idx+1) % 250 == 0:
            print(f"{idx+1}/{len(names)}", flush=True)
    write_csv(args.output/"fourier_surrogate_tests.csv", rows)
    summ = []
    for subset in ("all", "clean", "artifact"):
        sel = [r for r in rows if subset == "all" or (r["label"] == 0) == (subset == "clean")]
        for tag in ("own", "fixed"):
            rf = np.array([r[f"p_{tag}"] <= .05 for r in sel], dtype=bool)
            d = dict(subset=subset, anchor_rule=tag, n=len(sel), rejected=int(rf.sum()),
                     fraction=rf.mean() if len(rf) else np.nan,
                     all_pairs_rejected=int(sum(r[f"p_all_{tag}"] <= .025 for r in sel)),
                     adjacent_rejected=int(sum(r[f"p_adj_{tag}"] <= .025 for r in sel)))
            for order in (1, 2):
                rp = np.array([r[f"p_perm_order{order}"] <= .05 for r in sel], dtype=bool)
                d.update({f"perm_order{order}_rejected": int(rp.sum()),
                          f"both_with_order{order}": int((rf & rp).sum()),
                          f"only_surrogate_vs_order{order}": int((rf & ~rp).sum()),
                          f"only_order{order}": int((~rf & rp).sum()),
                          f"neither_vs_order{order}": int((~rf & ~rp).sum())})
            summ.append(d)
    write_csv(args.output/"fourier_surrogate_summary.csv", summ)
    meta = dict(surrogates=S, seed_scheme=f"numpy default_rng([{SURROGATE_SEED}, segment_index])",
                band="alpha", hop=4, assumptions=ASSUMPTIONS,
                max_abs_err_power=max(r["max_abs_err_power"] for r in rows),
                max_rel_err_power=max(r["max_rel_err_power"] for r in rows),
                max_abs_err_cross=max(r["max_abs_err_cross"] for r in rows),
                max_rel_err_cross=max(r["max_rel_err_cross"] for r in rows),
                note_rel_err_power="relative to each bin's own power, bins with zero power use a tiny floor")
    (args.output/"fourier_surrogate_meta.json").write_text(json.dumps(meta, indent=2)+"\n")
    for d in summ:
        print(d)


if __name__ == "__main__":
    main()
