"""ReturnOrderPat core: routes, route-level permutation engine, analytic moments and test statistics."""
import ctypes as ct
import os
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        so = HERE / ".build" / "routeperm.so"
        src = HERE / "routeperm.c"
        so.parent.mkdir(exist_ok=True)
        if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
            subprocess.run([os.environ.get("CC", "cc"), "-O3", "-std=c99", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
        _LIB = ct.CDLL(str(so))
        u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        f8 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        _LIB.route_perm.argtypes = [u8, u8, ct.c_size_t, ct.c_int, ct.c_uint, ct.c_uint64, f8]
        _LIB.route_perm.restype = None
    return _LIB


def pairs(K):
    return [(i, j) for i in range(K) for j in range(i + 1, K)]


# ---------------------------------------------------------------- routes
def routes(word, a):
    """Complete non-empty routes of anchor a: list of (start, end) symbol indices (inclusive)."""
    pos = np.flatnonzero(np.asarray(word) == a)
    return [(l + 1, r - 1) for l, r in zip(pos[:-1], pos[1:]) if r - l > 1]


def route_marks(word, a):
    w = np.asarray(word)
    rr = routes(w, a)
    dep = np.array([w[s] for s, _ in rr], dtype=np.uint8)
    arr = np.array([w[e] for _, e in rr], dtype=np.uint8)
    return dep, arr


def test_anchor(word, K):
    return int(np.argmax(np.bincount(np.asarray(word), minlength=K)))


# ---------------------------------------------------------------- permutation engine
def route_perm(dep, arr, K, B, seed):
    dep = np.ascontiguousarray(dep, dtype=np.uint8)
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    P = K * (K - 1) // 2
    out = np.empty((B + 1, 4 * P))
    lib().route_perm(dep, arr, len(dep), K, B, np.uint64(seed), out)
    return out[:, :P], out[:, P:2 * P], out[:, 2 * P:3 * P], out[:, 3 * P:]


def supports(dep, arr, K):
    n_p = np.bincount(dep, minlength=K).astype(float)
    n_m = np.bincount(arr, minlength=K).astype(float)
    pr = pairs(K)
    Hp = np.array([n_p[i] * n_p[j] for i, j in pr])
    Hm = np.array([n_m[i] * n_m[j] for i, j in pr])
    return Hp, Hm


# ---------------------------------------------------------------- analytic moments (order-1 route permutation)
def type_kernels(dep, arr, K):
    """Route types, their counts and the type-level antisymmetric kernels for D+ + D- of every pair.
    Returns types (T,2), N (T,), F (P,T,T) with F[p,t,s] = f+_p(t,s) + f-_p(t,s)."""
    t = np.stack([dep, arr], 1)
    types, N = np.unique(t, axis=0, return_counts=True)
    pr = pairs(K)
    F = np.zeros((len(pr), len(types), len(types)))
    d, a = types[:, 0], types[:, 1]
    for p, (i, j) in enumerate(pr):
        fp = (d[:, None] == i) & (d[None, :] == j)
        fm = (d[:, None] == j) & (d[None, :] == i)
        gp = (a[:, None] == i) & (a[None, :] == j)
        gm = (a[:, None] == j) & (a[None, :] == i)
        F[p] = fp.astype(float) - fm + gp - gm
    return types, N.astype(float), F


def moment_blocks(dep, arr, K, components=("D", "J")):
    """Exact null covariance of X = [D+ + D- per pair, J+ + J- per pair] under uniform route permutation
    (Theorems 1 and 2).  S_pq = sum_{u<v} f_p f_q, Q_pq = sum_u s_p(u) s_q(u)."""
    m = len(dep)
    types, N, F = type_kernels(dep, arr, K)
    P = F.shape[0]
    if m < 2:
        return np.zeros((2 * P, 2 * P)), m
    W = N[:, None] * N[None, :]                       # number of ordered route pairs per type pair
    S = 0.5 * np.einsum("pts,qts,ts->pq", F, F, W)    # f(t,t)=0, so same-type pairs add nothing
    s = np.einsum("pts,s->pt", F, N)                  # net score of one route of type t
    Q = np.einsum("pt,qt,t->pq", s, s, N)
    covD = (S + Q) / 3.0
    covJ = 2.0 * ((m + 1) * S - Q) / (m * (m - 1))
    covDJ = 2.0 * S / m
    Sig = np.block([[covD, covDJ], [covDJ.T, covJ]])
    return Sig, m


def pinv_rank(Sig, rel=1e-10):
    w, V = np.linalg.eigh((Sig + Sig.T) / 2)
    keep = w > rel * max(1.0, w.max() if len(w) else 1.0)
    Vk = V[:, keep]
    return (Vk / w[keep]) @ Vk.T, int(keep.sum())


# ---------------------------------------------------------------- statistics on permutation rows
def stats_from_rows(Dp, Dm, Jp, Jm, dep, arr, K, Sig=None, which=None):
    """Returns dict name -> array (B+1,) of statistics; row 0 is the observed order."""
    m = len(dep)
    Hp, Hm = supports(dep, arr, K)
    H = Hp + Hm
    XD, XJ = Dp + Dm, Jp + Jm
    out = {}
    sH = H > 0
    out["all"] = (XD[:, sH] ** 2 / (2 * H[sH])).sum(1) if sH.any() else np.zeros(len(XD))
    out["adj"] = (XJ ** 2).sum(1) / (2 * (m - 1)) if m > 1 else np.zeros(len(XD))
    sp, sm_ = Hp > 0, Hm > 0
    out["dep_all"] = (Dp[:, sp] ** 2 / Hp[sp]).sum(1) if sp.any() else np.zeros(len(XD))
    out["arr_all"] = (Dm[:, sm_] ** 2 / Hm[sm_]).sum(1) if sm_.any() else np.zeros(len(XD))
    out["dep_adj"] = (Jp ** 2).sum(1) / max(m - 1, 1)
    out["arr_adj"] = (Jm ** 2).sum(1) / max(m - 1, 1)
    if Sig is not None:
        X = np.hstack([XD, XJ])
        Pinv, r = pinv_rank(Sig)
        out["joint"] = np.einsum("bi,ij,bj->b", X, Pinv, X)
        out["_rank"] = r
        d = np.diag(Sig)
        ok = d > 1e-12
        out["maxz"] = (np.abs(X[:, ok]) / np.sqrt(d[ok])).max(1) if ok.any() else np.zeros(len(X))
        tr = np.trace(Sig)
        lam = 0.1 * tr / max(r, 1) if tr > 0 else 1.0
        Rinv = np.linalg.inv(Sig + lam * np.eye(len(Sig)))
        out["ridge"] = np.einsum("bi,ij,bj->b", X, Rinv, X)
    return out


def upper_p(stat):
    """Monte Carlo p-value of row 0 against all rows (rows 1..B are permutations)."""
    return (1.0 + np.sum(stat[1:] >= stat[0] - 1e-12)) / len(stat)


def rank_p_all_rows(stat):
    """p-value of every row against the whole permutation distribution (for NPC)."""
    order = np.sort(stat)
    n = len(stat)
    return (n - np.searchsorted(order, stat - 1e-12, side="left")) / n


def combined_tests(st):
    """Bonferroni combination, Fisher NPC and adaptive weighting, all calibrated on the same rows."""
    res = {}
    pa, pj = upper_p(st["all"]), upper_p(st["adj"])
    res["p_all"], res["p_adj"] = pa, pj
    res["p_comb"] = min(1.0, 2 * min(pa, pj))
    qa, qj = rank_p_all_rows(st["all"]), rank_p_all_rows(st["adj"])
    fisher = -2 * (np.log(qa) + np.log(qj))
    res["p_npc"] = upper_p(fisher)
    # adaptive weights recomputed on every row from that row's own standardized components; the scale is the
    # mean over all B+1 rows (row-symmetric), so the statistic is exchangeable across rows under the null
    za = st["all"] / max(st["all"].mean(), 1e-12)
    zj = st["adj"] / max(st["adj"].mean(), 1e-12)
    w = za / np.maximum(za + zj, 1e-12)
    res["p_adapt"] = upper_p(w * za + (1 - w) * zj)
    for k in ("dep_all", "arr_all", "dep_adj", "arr_adj", "joint", "maxz", "ridge"):
        if k in st:
            res["p_" + k] = upper_p(st[k])
    res["p_dep"] = min(1.0, 2 * min(res["p_dep_all"], res["p_dep_adj"]))
    res["p_arr"] = min(1.0, 2 * min(res["p_arr_all"], res["p_arr_adj"]))
    if "_rank" in st:
        res["rank"] = st["_rank"]
    return res


def full_test(dep, arr, K, B, seed, joint=True):
    rows = route_perm(dep, arr, K, B, seed)
    Sig = moment_blocks(dep, arr, K)[0] if joint else None
    st = stats_from_rows(*rows, dep, arr, K, Sig=Sig)
    r = combined_tests(st)
    r["m"] = len(dep)
    r["degenerate"] = bool(np.ptp(st["all"]) < 1e-12 and np.ptp(st["adj"]) < 1e-12)
    return r


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h
