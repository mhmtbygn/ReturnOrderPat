"""Feature blocks for the EEG archive (circular mask, h = 4 unless stated): return-order score R*,
support H, adjacent score L, analytic Z (order-1, per anchor), multiscale blocks (h = 2, 8),
Brain Collective histograms and Brain Collective rank-stream tests under a window-preserving ensemble.
Writes results_engine/features_engine.npz and results_engine/bc_stream_tests.csv."""
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
import eeg3
from returnorder import ReturnOrder, brain_collective, encode_eeg, log_covariance

OUT = Path(__file__).resolve().parents[1] / "results_engine"
K = 6
CELLS = [(a, i, j) for a in range(K) for i in range(K) for j in range(i + 1, K) if a not in (i, j)]
PIDX = {p: k for k, p in enumerate(core.pairs(K))}


def zcells(word):
    z = np.full(len(CELLS), np.nan)
    for an in range(K):
        dep, arr = core.route_marks(word, an)
        if len(dep) < 2:
            continue
        Sig = core.moment_blocks(dep, arr, K)[0]
        P = len(PIDX)
        Dp, Dm, _, _ = core.route_perm(dep, arr, K, 0, 0)
        v = np.diag(Sig)[:P]; x = (Dp + Dm)[0]
        for q, (a, i, j) in enumerate(CELLS):
            if a == an and v[PIDX[(i, j)]] > 1e-12:
                z[q] = x[PIDX[(i, j)]] / np.sqrt(v[PIDX[(i, j)]])
    return z


def bc_streams(x):
    """Rank streams of brain_collective before histogram pooling (copied from returnorder.brain_collective)."""
    eps = 1e-12
    windows = np.lib.stride_tricks.sliding_window_view(x, 6, axis=0)
    centered = windows - windows.mean(axis=-1, keepdims=True)
    cov = centered @ centered.transpose(0, 2, 1) / 6
    variance = np.diagonal(cov, axis1=1, axis2=2)
    ind_raw = variance / (variance.mean(axis=1, keepdims=True) + eps)
    ind = ind_raw / (1 + ind_raw)
    abs_cov = np.abs(cov)
    np.einsum("nii->ni", abs_cov)[:] = 0
    row_sum = abs_cov.sum(axis=2)
    integ = row_sum / (row_sum.sum(axis=1, keepdims=True) + eps)
    p = abs_cov / (row_sum[:, :, None] + eps)
    chaos = -(p * np.log(p + eps)).sum(axis=2) / (np.log(x.shape[1] - 1 + eps) + eps)
    prod = ind * integ * (1 - chaos)
    collective = prod / (1 + prod + eps)
    return [np.argsort(-m, axis=1, kind="stable") for m in (ind, integ, chaos, collective)]


def stream_stats(rows_mat, a=0):
    w = rows_mat.ravel().astype(np.uint8)
    dep, arr = core.route_marks(w, a)
    Dp, Dm, Jp, Jm = core.route_perm(dep, arr, 14, 0, 0)
    st = core.stats_from_rows(Dp, Dm, Jp, Jm, dep, arr, 14)
    return st["all"][0], st["adj"][0], dep, arr


def main():
    sig, names, lab, grp = eeg3.signals_and_meta()
    op = ReturnOrder(Path(__file__).resolve().parent / ".build")
    feats = {k: [] for k in ("R4", "H4", "L4", "Z4", "R2", "H2", "R8", "H8", "power", "logcov", "bc")}
    bc_rows = []
    t0 = time.time()
    for s, x in enumerate(sig):
        words4, power = encode_eeg(x, 4)
        feats["power"].append(power); feats["logcov"].append(log_covariance(x)); feats["bc"].append(brain_collective(x))
        for hop, (kR, kH) in ((4, ("R4", "H4")), (2, ("R2", "H2")), (8, ("R8", "H8"))):
            words = words4 if hop == 4 else encode_eeg(x, hop)[0]
            R, H, Lf, Z = [], [], [], []
            for w in words:
                sc, su, lag = op.features(w, K)
                R.extend(sc[a, i, j] for a, i, j in CELLS); H.extend(su[a, i, j] for a, i, j in CELLS)
                if hop == 4:
                    Lf.extend(lag[a, i, j] for a, i, j in CELLS); Z.extend(zcells(w))
            feats[kR].append(R); feats[kH].append(H)
            if hop == 4:
                feats["L4"].append(Lf); feats["Z4"].append(Z)
        # Brain Collective rank streams: window-preserving ensemble vs unrestricted route permutation
        rng = np.random.default_rng([20261216, s])
        for k, rm in enumerate(bc_streams(x)):
            ta, tj, dep, arr = stream_stats(rm)
            ga = gj = 0
            for b in range(99):
                ta_b, tj_b, _, _ = stream_stats(rm[rng.permutation(len(rm))])
                ga += ta_b >= ta - 1e-12; gj += tj_b >= tj - 1e-12
            pa_w, pj_w = (1 + ga) / 100, (1 + gj) / 100
            rr = core.route_perm(dep, arr, 14, 99, int(rng.integers(2 ** 63)))
            st = core.stats_from_rows(*rr, dep, arr, 14)
            pa_r, pj_r = core.upper_p(st["all"]), core.upper_p(st["adj"])
            bc_rows.append(dict(file=names[s], label=int(lab[s]), group=int(grp[s]), stream=["independence", "integration", "chaos", "collective"][k],
                                routes=len(dep), p_window=min(1, 2 * min(pa_w, pj_w)), p_window_all=pa_w, p_window_adj=pj_w,
                                p_route=min(1, 2 * min(pa_r, pj_r)), p_route_all=pa_r, p_route_adj=pj_r))
        if (s + 1) % 250 == 0:
            print(s + 1, f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / "features_engine.npz", label=lab, group=grp, names=np.array(names),
                        **{k: np.asarray(v, float) for k, v in feats.items()})
    with open(OUT / "bc_stream_tests.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(bc_rows[0])); w.writeheader(); w.writerows(bc_rows)


if __name__ == "__main__":
    main()
