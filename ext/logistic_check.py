#!/usr/bin/env python3
"""Independent numerical check of the logistic limit (V4 Theorem 6) and of its general degenerate extension.
Prediction (Mathematical Supplement, Section M4b): for K equally frequent types (n = m/K each) and an antisymmetric
type kernel Phi with Phi 1 = 0, D_f / n converges to 2 sum_k lambda_k A_k, where +-i lambda_k are the nonzero
eigenvalues of Phi and A_k are independent Levy areas of planar Brownian bridges; its characteristic function is
prod_k (lambda_k t) / sinh(lambda_k t). For the balanced cycle B<C<D<B, lambda = sqrt(3) and Z_m = 3 D_f / m has the
unit-variance logistic law.  Writes results_ext/logistic_check.csv."""
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parents[1] / "results_ext"
rng = np.random.default_rng(20261220)


def sample_D(phi, n, draws, chunk=500):
    K = len(phi); m = K * n
    types = np.repeat(np.arange(K), n)
    out = []
    for c0 in range(0, draws, chunk):
        c = min(chunk, draws - c0)
        order = np.argsort(rng.random((c, m)), axis=1)
        seq = types[order]                                   # c x m type sequence in time order
        oh = np.stack([seq == a for a in range(K)], 0).astype(np.int32)
        before = np.cumsum(oh, 2) - oh                       # number of earlier routes of type a
        D = np.zeros(c)
        for a in range(K):
            for b in range(K):
                if phi[a, b] != 0:
                    D += phi[a, b] * (oh[b] * before[a]).sum(1)      # phi(a,b) for each a-before-b pair
        out.append(D)
    return np.concatenate(out)


def cf_pred(lams, t):
    v = np.ones_like(t)
    for l in lams:
        v *= np.where(t == 0, 1.0, (l * t) / np.sinh(l * t))
    return v


cyc = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]], float)
# a 4-type degenerate kernel with two different skew blocks: Phi = Q diag(l1 J, l2 J) Q^T restricted to 1-perp
Qb = np.linalg.qr(np.column_stack([np.ones(4), rng.normal(size=(4, 3))]))[0]
basis = Qb[:, 1:]                                           # orthonormal basis of the plane orthogonal to 1 (3-dim)
J = np.array([[0, 1], [-1, 0]])
Phi4 = basis[:, :2] @ (1.5 * J) @ basis[:, :2].T            # one block in a 2-plane of 1-perp
Phi4 += 0.5 * (np.outer(basis[:, 2], basis[:, 0]) - np.outer(basis[:, 0], basis[:, 2]))
Qc = np.linalg.qr(np.column_stack([np.ones(5), rng.normal(size=(5, 4))]))[0][:, 1:]   # 4-dim plane orthogonal to 1
Phi5 = Qc[:, :2] @ (1.5 * J) @ Qc[:, :2].T + Qc[:, 2:] @ (0.7 * J) @ Qc[:, 2:].T          # two skew blocks, 1.5 and 0.7
rows = []
for name, phi in (("cyclic3", cyc), ("degenerate4", Phi4), ("degenerate5_two_blocks", Phi5)):
    ev = np.linalg.eigvals(phi); lams = sorted({round(abs(x.imag), 10) for x in ev if abs(x.imag) > 1e-9})
    for n in (100, 300, 900, 2700):
        D = sample_D(phi, n, 10000)
        Z = D / n
        t = np.array([0.25, 0.5, 1.0, 1.5])
        emp = np.array([np.mean(np.cos(tt * Z)) for tt in t])
        pred = cf_pred(lams, t)
        row = dict(kernel=name, types=len(phi), n_per_type=n, routes=len(phi) * n, draws=len(Z), lambdas=";".join(f"{l:.6f}" for l in lams),
                   mean=float(Z.mean()), var=float(Z.var()), var_pred=float(sum((2 * l) ** 2 / 12 for l in lams)),
                   excess_kurtosis=float(stats.kurtosis(Z)), cf_max_abs_err=float(np.max(np.abs(emp - pred))))
        if name == "cyclic3":
            row["ks_logistic"] = float(stats.kstest(Z, "logistic", args=(0, np.sqrt(3) / np.pi)).statistic)
            row["ks_normal"] = float(stats.kstest(Z, "norm").statistic)
        rows.append(row); print(row, flush=True)
import pandas as pd  # noqa: E402
pd.DataFrame(rows).to_csv(OUT / "logistic_check.csv", index=False)
