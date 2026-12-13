"""Comparison statistics from the literature, implemented for symbolic words and continuous series."""
import math
from collections import Counter

import numpy as np


def ngram_counts(word, n):
    w = np.asarray(word)
    return Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))


def kl_forward_backward(word, K, n=2):
    """Plug-in Kullback-Leibler divergence between n-gram probabilities and those of the reversed n-grams
    (forward-backward estimator of entropy production per n-gram; pairs with zero counts are skipped)."""
    c = ngram_counts(word, n)
    tot = sum(c.values())
    d = 0.0
    for w, k in c.items():
        r = c.get(w[::-1], 0)
        if r > 0:
            d += k / tot * math.log(k / r)
    return d


def cycle_flux(word, K):
    c = ngram_counts(word, 2)
    n = sum(c.values())
    return sum(abs(c.get((x, y), 0) - c.get((y, x), 0)) for x in range(K) for y in range(x + 1, K)) / max(n, 1)


def markov_lr(word, K):
    """G^2 statistic of order 2 against order 1 (depends on trigram counts)."""
    c3, c2 = ngram_counts(word, 3), ngram_counts(word, 2)
    w = np.asarray(word)
    c1 = Counter(w[1:-1].tolist())
    first = Counter(tuple(w[i:i + 2]) for i in range(len(w) - 2))
    second = Counter(tuple(w[i + 1:i + 3]) for i in range(len(w) - 2))
    g = 0.0
    for (x, y, z), n in c3.items():
        g += n * math.log(n * c1[y] / (first[(x, y)] * second[(y, z)]))
    return 2 * g


def symbolic_det(word, lmin=3):
    """Determinism of the symbolic recurrence plot (exact matches, main diagonal excluded)."""
    w = np.asarray(word)
    n = len(w)
    R = (w[:, None] == w[None, :])
    np.fill_diagonal(R, False)
    tot = R.sum()
    if tot == 0:
        return 0.0
    inline = 0
    for k in range(1, n):
        d = np.diagonal(R, k).astype(np.int8)
        if not d.any():
            continue
        e = np.diff(np.concatenate([[0], d, [0]]))
        starts, ends = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
        lens = ends - starts
        inline += lens[lens >= lmin].sum()
    return 2.0 * inline / tot


def route_statistics(dep, K):
    """Mark persistence, runs, Mann-Whitney/Cliff for the most supported pair, CUSUM on departure marks."""
    m = len(dep)
    out = {}
    if m < 2:
        return dict(persist=0.0, runs=0.0, mw=0.0, cusum=0.0)
    out["persist"] = float(np.mean(dep[1:] == dep[:-1]))
    out["runs"] = -float(1 + np.sum(dep[1:] != dep[:-1]))
    cnt = np.bincount(dep, minlength=K)
    top = np.argsort(-cnt)[:2]
    i, j = int(top[0]), int(top[1])
    mi = dep == i; mj = dep == j
    pre_i = np.cumsum(mi)
    d = float(np.sum(pre_i[mj]) * 2 - cnt[i] * cnt[j]) if cnt[i] and cnt[j] else 0.0   # i-before-j minus j-before-i
    out["mw"] = abs(d) / math.sqrt(max(cnt[i] * cnt[j] * (cnt[i] + cnt[j] + 1) / 3.0, 1e-12))
    cs = 0.0
    t = np.arange(1, m + 1)
    for k in np.flatnonzero(cnt):
        c = np.cumsum(dep == k) - t * cnt[k] / m
        cs = max(cs, float(np.abs(c).max() / math.sqrt(cnt[k])))
    out["cusum"] = cs
    return out


def tau_int(x, maxlag=200):
    x = np.asarray(x, float) - np.mean(x)
    v = x.var()
    if v == 0:
        return np.nan
    tau = 0.5
    for k in range(1, min(maxlag, len(x) // 2)):
        r = np.dot(x[:-k], x[k:]) / ((len(x) - k) * v)
        if r <= 0:
            break
        tau += r
    return tau


def ordinal_irreversibility(x, d=3):
    """L1 distance between ordinal-pattern probabilities of x and of its time reversal."""
    x = np.asarray(x, float)
    win = np.lib.stride_tricks.sliding_window_view(x, d)
    pat = np.argsort(win, axis=1, kind="stable")
    code = (pat * (d ** np.arange(d - 1, -1, -1))).sum(1)
    xr = x[::-1]
    winr = np.lib.stride_tricks.sliding_window_view(xr, d)
    coder = (np.argsort(winr, axis=1, kind="stable") * (d ** np.arange(d - 1, -1, -1))).sum(1)
    n = d ** d
    p = np.bincount(code, minlength=n) / len(code)
    q = np.bincount(coder, minlength=n) / len(coder)
    return float(np.abs(p - q).sum())


def permutation_entropy(x, d=3):
    x = np.asarray(x, float)
    win = np.lib.stride_tricks.sliding_window_view(x, d)
    code = (np.argsort(win, axis=1, kind="stable") * (d ** np.arange(d - 1, -1, -1))).sum(1)
    p = np.bincount(code) / len(code)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(d)))


def hvg_irreversibility(x):
    """Kullback-Leibler divergence between out- and in-degree distributions of the directed horizontal
    visibility graph (Lacasa et al. 2012)."""
    x = np.asarray(x, float)
    n = len(x)
    kin = np.zeros(n, int); kout = np.zeros(n, int)
    stack = []
    for t in range(n):
        while stack and x[stack[-1]] < x[t]:
            s = stack.pop(); kout[s] += 1; kin[t] += 1
        if stack:
            kout[stack[-1]] += 1; kin[t] += 1
            if x[stack[-1]] == x[t]:
                stack.pop()
        stack.append(t)
    mx = max(kin.max(), kout.max()) + 1
    po = np.bincount(kout, minlength=mx) / n
    pi = np.bincount(kin, minlength=mx) / n
    ok = (po > 0) & (pi > 0)
    return float((po[ok] * np.log(po[ok] / pi[ok])).sum())


def phase_surrogate(x, rng):
    x = np.asarray(x, float)
    X = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, len(X))
    ph[0] = 0
    if len(x) % 2 == 0:
        ph[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * (np.angle(X) + ph)), n=len(x)) + x.mean()


def continuous_irreversibility_tests(x, S, rng):
    o, h = ordinal_irreversibility(x), hvg_irreversibility(x)
    so, sh = [], []
    for _ in range(S):
        y = phase_surrogate(x, rng)
        so.append(ordinal_irreversibility(y)); sh.append(hvg_irreversibility(y))
    return (1 + sum(v >= o for v in so)) / (S + 1), (1 + sum(v >= h for v in sh)) / (S + 1)


# ---------------- fast versions based on q-gram codes (identical values, used inside permutation loops)
def qcounts(w, q, K):
    w = np.asarray(w, np.int64)
    if len(w) < q:
        return np.zeros(K ** q)
    return np.bincount(np.lib.stride_tricks.sliding_window_view(w, q) @ (K ** np.arange(q - 1, -1, -1)), minlength=K ** q).astype(float)


def kl_fast(w, K, q):
    c = qcounts(w, q, K).reshape((K,) * q)
    r = np.transpose(c, tuple(range(q - 1, -1, -1)))
    ok = (c > 0) & (r > 0)
    return float((c[ok] / c.sum() * np.log(c[ok] / r[ok])).sum())


def lr_fast(w, K):
    c3 = qcounts(w, 3, K).reshape(K, K, K)
    a = c3.sum(2); b = c3.sum(0); mid = c3.sum((0, 2))
    ok = c3 > 0
    num = c3 * mid[None, :, None]
    den = a[:, :, None] * b[None, :, :]
    return float(2 * (c3[ok] * np.log(num[ok] / den[ok])).sum())


def det_fast(w, K, lmin):
    """Symbolic RQA determinism from q-gram counts: DET(l) = [l N_l - (l-1) N_{l+1}] / N_1,
    with N_q = sum_w C_q(w)(C_q(w)-1) the number of ordered matching q-window pairs (i != j)."""
    N = {q: float((qcounts(w, q, K) * (qcounts(w, q, K) - 1)).sum()) for q in (1, lmin, lmin + 1)}
    return (lmin * N[lmin] - (lmin - 1) * N[lmin + 1]) / N[1] if N[1] > 0 else 0.0
