"""MS-ReturnOrderPat on the 2,498-segment archive (alpha band).  Predefined conditions:
 C1 block lengths 2-64 samples x start offsets {0, h/2}, circular mask, dominant region;
 C2 reflection / Butterworth / FIR band projection at h = 2, 4, 8 (offset 0, dominant);
 C3 relative-energy symbols at h = 2, 4, 8 (circular, offset 0).
For every condition and segment: order-1 route-permutation test at the test anchor (B = 199),
and for every anchor-pair cell the score R*, support and analytic Z.  Outputs results_engine/ms_tests.csv
and results_engine/ms_cells.npz."""
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
import eeg3
from returnorder import ReturnOrder

OUT = Path(__file__).resolve().parents[1] / "results_engine"
K = 6
B = 199
CELLS = [(a, i, j) for a in range(K) for i in range(K) for j in range(i + 1, K) if a not in (i, j)]


def conditions():
    c = []
    for h in (2, 4, 8, 16, 32, 64):
        for off in sorted({0, h // 2}):
            c.append(dict(hop=h, offset=off, method="circular", rule="dominant", family="scale"))
    for m in ("reflect", "butterworth", "fir"):
        for h in (2, 4, 8):
            c.append(dict(hop=h, offset=0, method=m, rule="dominant", family="filter"))
    for h in (2, 4, 8):
        c.append(dict(hop=h, offset=0, method="circular", rule="relative", family="symbol"))
    return c


def cell_z(word, a):
    dep, arr = core.route_marks(word, a)
    if len(dep) < 2:
        return np.full(len(core.pairs(K)), np.nan)
    Sig = core.moment_blocks(dep, arr, K)[0]
    P = len(core.pairs(K))
    Dp, Dm, _, _ = core.route_perm(dep, arr, K, 0, 0)
    v = np.diag(Sig)[:P]
    x = (Dp + Dm)[0]
    return np.where(v > 1e-12, x / np.sqrt(np.where(v > 1e-12, v, 1)), np.nan)


def main():
    sig, names, lab, grp = eeg3.signals_and_meta()
    op = ReturnOrder(Path(__file__).resolve().parent / ".build")
    conds = conditions()
    pr = core.pairs(K)
    pidx = {p: k for k, p in enumerate(pr)}
    rows = []
    score = np.full((len(conds), len(sig), len(CELLS)), np.nan, np.float32)
    supp = np.zeros((len(conds), len(sig), len(CELLS)), np.float32)
    zz = np.full((len(conds), len(sig), len(CELLS)), np.nan, np.float32)
    t0 = time.time()
    for s, x in enumerate(sig):
        cache = {}
        for c_i, c in enumerate(conds):
            key = c["method"]
            if key not in cache:
                cache[key] = eeg3.band_project(x, 2, key)
            w = eeg3.symbolize(cache[key], c["hop"], c["offset"], c["rule"])
            a = core.test_anchor(w, K)
            dep, arr = core.route_marks(w, a)
            seed = int(np.random.default_rng([20261215, c_i, s]).integers(2 ** 63))
            if len(dep) >= 2:
                rr = core.route_perm(dep, arr, K, B, seed)
                st = core.stats_from_rows(*rr, dep, arr, K)
                pa, pj = core.upper_p(st["all"]), core.upper_p(st["adj"])
                var = bool(np.ptp(st["all"]) > 1e-12 or np.ptp(st["adj"]) > 1e-12)
            else:
                pa = pj = 1.0; var = False
            sc, su, _ = op.features(w, K)
            zs = {an: cell_z(w, an) for an in range(K)}
            for q, (an, i, j) in enumerate(CELLS):
                score[c_i, s, q] = sc[an, i, j]; supp[c_i, s, q] = su[an, i, j]; zz[c_i, s, q] = zs[an][pidx[(i, j)]]
            rows.append(dict(cond=c_i, family=c["family"], hop=c["hop"], offset=c["offset"], method=c["method"], rule=c["rule"],
                             file=names[s], label=int(lab[s]), group=int(grp[s]), n_symbols=len(w), anchor=a, routes=len(dep),
                             p_all=pa, p_adj=pj, p_comb=min(1.0, 2 * min(pa, pj)), variable=var,
                             repeat=float(np.mean(w[1:] == w[:-1])), seed=seed))
        if (s + 1) % 250 == 0:
            print(s + 1, f"{time.time() - t0:.0f}s", flush=True)
    with open(OUT / "ms_tests.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    np.savez_compressed(OUT / "ms_cells.npz", score=score, support=supp, z=zz, cells=np.array(CELLS),
                        conds=np.array([f'{c["family"]}|{c["hop"]}|{c["offset"]}|{c["method"]}|{c["rule"]}' for c in conds]))


if __name__ == "__main__":
    main()
