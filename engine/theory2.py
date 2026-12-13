"""Theorems B-F: tensor covariance rank, degenerate kernels and normal limits, Cantelli bounds,
multi-mark separation, minimum detectable effect.  Writes CSVs to results_engine/."""
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core

OUT = Path(__file__).resolve().parents[1] / "results_engine"
rng = np.random.default_rng(20261212)


def write(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# ---------------- Theorem B: rank of the all-pairs covariance equals the rank of the kernel map
rowsB = []
for rep in range(400):
    K = int(rng.integers(3, 7)); m = int(rng.integers(2, 40))
    dep = rng.integers(K, size=m).astype(np.uint8)
    mode = rep % 4
    if mode == 0:
        arr = dep.copy()
    elif mode == 1:
        arr = rng.integers(K, size=m).astype(np.uint8)
    elif mode == 2:                                   # swapped pairs: (i,j) and (j,i) routes only
        arr = np.where(rng.random(m) < 0.5, (dep + 1) % K, dep).astype(np.uint8)
        dep2 = arr.copy(); arr = dep.copy(); dep = dep2
    else:
        arr = ((dep + rng.integers(0, 2, size=m)) % K).astype(np.uint8)
    Sig, _ = core.moment_blocks(dep, arr, K)
    P = len(core.pairs(K))
    SD = Sig[:P, :P]
    _, F = core.type_kernels(dep, arr, K)[1:]
    types, N, _ = core.type_kernels(dep, arr, K)
    # kernel matrix over ordered route-type pairs weighted by multiplicity
    Kmat = F.reshape(P, -1)[:, (N[:, None] * N[None, :]).ravel() > 0]
    Hp, Hm = core.supports(dep, arr, K)
    rowsB.append(dict(rep=rep, K=K, m=m, mode=["single", "indep", "swap", "shift"][mode],
                      supported_pairs=int(((Hp + Hm) > 0).sum()), rank_cov=core.pinv_rank(SD)[1],
                      rank_kernel=int(np.linalg.matrix_rank(Kmat)) if Kmat.size else 0,
                      zero_var_supported=int((((Hp + Hm) > 0) & (np.diag(SD) < 1e-12)).sum()),
                      rank_joint=core.pinv_rank(Sig)[1]))
write("theoryB_rank.csv", rowsB)
print("Theorem B: rank(cov) == rank(kernel) in", sum(r["rank_cov"] == r["rank_kernel"] for r in rowsB), "of", len(rowsB),
      "; sets with a supported zero-variance pair:", sum(r["zero_var_supported"] > 0 for r in rowsB))

# ---------------- Theorem C: normal limit for non-degenerate kernels, failure for degenerate (cyclic) kernels
rowsC = []
for m in (30, 90, 300, 900):
    for kind in ("pair_nondegenerate", "cyclic_degenerate", "cyclic_unbalanced"):
        if kind == "pair_nondegenerate":
            dep = np.repeat([0, 1], [m // 2, m - m // 2]).astype(np.uint8); K = 2
            wts = {(0, 1): 1.0}
        else:
            if kind == "cyclic_degenerate":
                c = [m // 3, m // 3, m - 2 * (m // 3)]
            else:
                c = [m // 2, m // 4, m - m // 2 - m // 4]
            dep = np.repeat([0, 1, 2], c).astype(np.uint8); K = 3
            wts = {(0, 1): 1.0, (1, 2): 1.0, (0, 2): -1.0}     # B<C, C<D, D<B: a cyclic precedence score
        Dp, _, _, _ = core.route_perm(dep, dep, K, 20000, 1000 + m)
        pr = core.pairs(K)
        coef = np.array([wts.get(p, 0.0) for p in pr])
        Dc = Dp[1:] @ coef
        # exact variance from Theorem 1 with the combined kernel
        types = np.arange(K); N = np.bincount(dep, minlength=K).astype(float)
        f = np.zeros((K, K))
        for (i, j), c_ in wts.items():
            f[i, j] += c_; f[j, i] -= c_
        S = 0.5 * (f ** 2 * np.outer(N, N)).sum(); s = f @ N
        var = (S + (s ** 2 * N).sum()) / 3.0
        z = Dc / math.sqrt(var)
        rowsC.append(dict(m=m, kernel=kind, exact_var=var, proj_share=(s ** 2 * N).sum() / 3.0 / var,
                          emp_var=float(Dc.var()), skew=float(stats.skew(z)), excess_kurtosis=float(stats.kurtosis(z)),
                          ks_normal=float(stats.kstest(z, "norm").statistic), tail_2_5=float(np.mean(z > 1.959963984540054))))
write("theoryC_asymptotics.csv", rowsC)
for r in rowsC:
    if r["m"] in (30, 900):
        print("Theorem C", r["kernel"], r["m"], "proj share %.3f KS %.3f kurt %.2f" % (r["proj_share"], r["ks_normal"], r["excess_kurtosis"]))

# chi-square calibration of T_all is not universal: compare upper quantile with chi-square on the rank
rowsC2 = []
for m, K in ((20, 3), (80, 3), (80, 6), (300, 6)):
    dep = rng.integers(K, size=m).astype(np.uint8)
    arr = rng.integers(K, size=m).astype(np.uint8)
    rows_ = core.route_perm(dep, arr, K, 20000, 55 + m)
    Sig = core.moment_blocks(dep, arr, K)[0]
    st = core.stats_from_rows(*rows_, dep, arr, K, Sig=Sig)
    r = st["_rank"]
    q95 = float(np.quantile(st["joint"][1:], 0.95))
    rowsC2.append(dict(m=m, K=K, rank=r, joint_q95=q95, chi2_q95=float(stats.chi2.ppf(0.95, r)),
                       joint_mean=float(st["joint"][1:].mean()), all_q95_over_mean=float(np.quantile(st["all"][1:], .95) / st["all"][1:].mean())))
write("theoryC_chisq.csv", rowsC2)

# ---------------- Theorem D: Cantelli bound with the exact variance vs empirical tail
rowsD = []
for m, K in ((20, 3), (60, 4), (200, 6)):
    dep = rng.integers(K, size=m).astype(np.uint8); arr = rng.integers(K, size=m).astype(np.uint8)
    Dp, Dm, Jp, Jm = core.route_perm(dep, arr, K, 50000, 9 + m)
    Sig = core.moment_blocks(dep, arr, K)[0]
    P = len(core.pairs(K))
    X = (Dp + Dm)[1:]
    for p in range(min(P, 3)):
        v = Sig[p, p]
        if v <= 0:
            continue
        for k in (1.5, 2.0, 3.0):
            t = k * math.sqrt(v)
            rowsD.append(dict(m=m, K=K, pair=p, k_sd=k, empirical_upper=float(np.mean(X[:, p] >= t)),
                              cantelli=1.0 / (1.0 + k * k), empirical_two_sided=float(np.mean(np.abs(X[:, p]) >= t)),
                              chebyshev=min(1.0, 1.0 / (k * k))))
write("theoryD_bounds.csv", rowsD)
print("Theorem D: max ratio empirical/Cantelli %.3f (must be <= 1)" % max(r["empirical_upper"] / r["cantelli"] for r in rowsD))

# ---------------- Theorem E: multi-mark separation for every q and every reordering of k routes
def hist(w, j):
    return sorted(tuple(w[s:s + j]) for s in range(len(w) - j + 1))


rowsE = []
alphabet = "BCDEFG"
for q in range(1, 9):
    for k in (2, 3, 4):
        for L in (1, 2, 3):
            routes_ = ["".join(rng.choice(list(alphabet), size=L)) for _ in range(k)]
            words = []
            for perm in itertools.permutations(range(k)):
                w = "A" * q + ("A" * q).join(routes_[i] for i in perm) + "A" * q
                words.append((perm, w))
            ok = all(hist(w, j) == hist(words[0][1], j) for _, w in words for j in range(1, q + 2))
            ends = all(w[:q] == words[0][1][:q] and w[-q:] == words[0][1][-q:] for _, w in words)
            sym = {c: i for i, c in enumerate("A" + alphabet)}
            Rvals = set()
            for _, w in words:
                x = np.array([sym[c] for c in w], np.uint8)
                dep, arr = core.route_marks(x, 0)
                Dp, Dm, _, _ = core.route_perm(dep, arr, 7, 0, 0)
                Rvals.add(tuple(np.round(Dp[0] + Dm[0], 6)))
            rowsE.append(dict(q=q, routes=k, route_len=L, reorderings=len(words), hist_equal_up_to_q_plus_1=ok,
                              end_contexts_equal=ends, distinct_order_vectors=len(Rvals)))
write("theoryE_separation.csv", rowsE)
print("Theorem E: histograms equal in", sum(r["hist_equal_up_to_q_plus_1"] for r in rowsE), "of", len(rowsE),
      "; cases with >1 distinct order vector:", sum(r["distinct_order_vectors"] > 1 for r in rowsE))

# ---------------- Theorem F: minimum detectable effect for the adjacent statistic (normal approximation)
# single-mark circulant chain on 3 marks with forward-backward difference delta and uniform marks:
# E[J_ij]/(m-1) = (P_ij - P_ji)/3 = delta/3 for each forward pair; null Var(J_ij) from Theorem 2.
rowsF = []
for m in (20, 40, 80, 120, 160, 240, 320, 480, 640):
    dep = np.repeat([0, 1, 2], [m // 3, m // 3, m - 2 * (m // 3)]).astype(np.uint8)
    SigJ = core.moment_blocks(dep, dep, 3)[0][3:, 3:]
    w, V = np.linalg.eigh(SigJ); w = np.clip(w, 0, None); L_ = V * np.sqrt(w)
    g0 = rng.standard_normal((60000, 3)) @ L_.T
    t0 = (g0 ** 2).sum(1)
    for delta in (0.1, 0.2, 0.4, 0.6):
        mu = 2.0 * (m - 1) * delta / 3.0 * np.array([1.0, -1.0, 1.0])     # pairs (B,C), (B,D), (C,D)
        t1 = ((g0 + mu) ** 2).sum(1)
        row = dict(routes=m, delta=delta, null_sd_XJ=float(np.sqrt(SigJ[0, 0])), mean_shift=float(mu[0]))
        for a in (0.025, 0.05):
            row[f"approx_power_adj_{a}"] = float(np.mean(t1 >= np.quantile(t0, 1 - a)))
        row["mde80_single_pair_a025"] = float((stats.norm.ppf(0.9875) + stats.norm.ppf(0.8)) * np.sqrt(SigJ[0, 0]) * 3.0 / (2.0 * (m - 1)))
        rowsF.append(row)
write("theoryF_mde.csv", rowsF)
print("Theorem F rows", len(rowsF))
