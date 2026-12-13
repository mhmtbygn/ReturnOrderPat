"""Literature statistics on the EEG alpha words (h = 4), calibrated by the same order-1 block permutations
of the raw word as the return-order test (identical null), plus continuous irreversibility tests
(ordinal patterns, horizontal visibility graph) of the FL-region alpha signal against phase-randomized
surrogates (a different, linear-Gaussian time-reversible null).  Also applied to the stochastic return
process (main family) for a power comparison.  Writes results_engine/baselines_*.csv."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baselines as bl
import core
import eeg3
from returnorder import ReturnOrder, encode_eeg

OUT = Path(__file__).resolve().parents[1] / "results_engine"
B = 199
K = 6


def ngram_chi(words, n, K):
    codes = [np.bincount((np.lib.stride_tricks.sliding_window_view(w, n) @ (K ** np.arange(n - 1, -1, -1))), minlength=K ** n) for w in words]
    H = np.array(codes, float)
    mu = H.mean(0)
    ok = mu > 0
    return (((H[:, ok] - mu[ok]) ** 2) / mu[ok]).sum(1)


def symbolic_battery(words, a, K):
    """Every statistic for every word (row 0 observed).  Upper-tail p-values against rows 1..B."""
    out = {k: [] for k in ("kl2", "flux", "kl3", "lr12", "det2", "det3", "persist", "runs", "mw", "cusum", "T_all", "T_adj")}
    for w in words:
        out["kl2"].append(bl.kl_fast(w, K, 2)); out["flux"].append(bl.cycle_flux(w, K))
        out["kl3"].append(bl.kl_fast(w, K, 3)); out["lr12"].append(bl.lr_fast(w, K))
        out["det2"].append(bl.det_fast(w, K, 2)); out["det3"].append(bl.det_fast(w, K, 3))
        dep, arr = core.route_marks(w, a)
        rs = bl.route_statistics(dep, K)
        for k in ("persist", "runs", "mw", "cusum"):
            out[k].append(rs[k])
        Dp, Dm, Jp, Jm = core.route_perm(dep, arr, K, 0, 0)
        st = core.stats_from_rows(Dp, Dm, Jp, Jm, dep, arr, K)
        out["T_all"].append(st["all"][0]); out["T_adj"].append(st["adj"][0])
    out["ngram4"] = ngram_chi(words, 4, K)
    res = {}
    for k, v in out.items():
        v = np.asarray(v, float)
        res["p_" + k] = core.upper_p(v)
        res["const_" + k] = bool(np.ptp(v) < 1e-12)
    res["p_comb"] = min(1.0, 2 * min(res["p_T_all"], res["p_T_adj"]))
    return res


def surrogates(op, w, seed):
    a = core.test_anchor(w, K)
    words = [w] + [op.surrogate(w, a, 1, seed + b, K) for b in range(1, B + 1)]
    return words, a


def main():
    sig, names, lab, grp = eeg3.signals_and_meta()
    op = ReturnOrder(Path(__file__).resolve().parent / ".build")
    rows = []
    rng = np.random.default_rng(20261217)
    for s, x in enumerate(sig):
        w = encode_eeg(x, 4)[0][2]
        words, a = surrogates(op, w, int(rng.integers(2 ** 40)))
        r = symbolic_battery(words, a, K)
        y = eeg3.band_project(x, 2, "circular")[:, [0, 1, 2, 3]].mean(1)
        pz, ph = bl.continuous_irreversibility_tests(y, 99, rng)
        r.update(file=names[s], label=int(lab[s]), group=int(grp[s]), p_ordinal=pz, p_hvg=ph, pe3=bl.permutation_entropy(y))
        rows.append(r)
        if (s + 1) % 250 == 0:
            print(s + 1, flush=True)
    with open(OUT / "baselines_eeg.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    # stochastic return process, main family, order-1 ensemble on the raw words
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_power as rp
    prow = []
    for delta, ci in ((0.0, 0), (0.2, 2), (0.4, 3)):
        chain = rp.stationary_float(rp.CONDITIONS[ci])
        for n in (160, 640):
            rng2 = np.random.default_rng([20261218, ci, n])
            for tr in range(300):
                word = rp.simulate_word(rng2, n, chain).astype(np.uint8)
                a = core.test_anchor(word, 4)
                seed = int(rng2.integers(2 ** 40))
                words = [word] + [op.surrogate(word, a, 1, seed + b, 4) for b in range(1, B + 1)]
                r = symbolic_battery(words, a, 4)
                r.update(delta=delta, n=n, trial=tr)
                prow.append(r)
    with open(OUT / "baselines_synthetic.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(prow[0])); wr.writeheader(); wr.writerows(prow)


if __name__ == "__main__":
    main()
