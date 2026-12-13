"""Route extraction and analytic permutation moments for ReturnOrderPat.

Definitions (anchor a, word x_0..x_{n-1}, visit times t_1 < ... < t_r of a):

* complete route u: the symbols strictly between consecutive visits t_u, t_{u+1};
  it is non-empty when t_{u+1} - t_u > 1 and empty otherwise.
* departure mark e+_u = x[t_u + 1], arrival mark e-_u = x[t_{u+1} - 1].
* incomplete pieces: x[0 : t_1] (prefix, before the first visit) and
  x[t_r + 1 :] (suffix, after the last visit).  They carry no marks.

Kernels.  For a mark pair (i, j) and labelled routes u, v,
  f+(u, v) = 1{e+_u = i, e+_v = j} - 1{e+_u = j, e+_v = i},
  f-(u, v) = 1{e-_u = i, e-_v = j} - 1{e-_u = j, e-_v = i},
both antisymmetric.  D+_ij = sum over time-ordered pairs u before v of f+(u, v);
D-_ij likewise; D_ij = D+_ij + D-_ij uses f = f+ + f-.

Permutation moments.  Blocks are the units the conditional test permutes
(order 1: excursions between consecutive anchor visits, order 2: segments
between consecutive ends of the context aa).  Every complete route lies in one
block or in a fixed prefix/suffix piece.  With F(k, l) = sum_{u in k, v in l} f(u, v)
and eps_kl = +1 when block k precedes block l,
  D_f = C_f + sum_{k<l} F(k, l) eps_kl,
where C_f collects pairs with a fixed relative order (same block, or a
prefix/suffix route).  Under a uniformly random block order
  E[D_f] = C_f,
  Cov(D_f, D_g) = (1/3) [ sum_{k<l} F_f(k,l) F_g(k,l) + sum_k S_f(k) S_g(k) ],
  S_f(k) = sum_l F_f(k, l).
At order 1 each block holds at most one route and C_f = 0, which gives the
route-level identity Cov(D_f, D_g) = (1/3)[sum_{u<v} f g + sum_u s_f(u) s_g(u)].
"""
import ctypes as ct
import os
from pathlib import Path
import subprocess

import numpy as np

ZERO_VARIANCE_TOL = 1e-9


# --------------------------------------------------------------------------
# Compiled extension (includes the unmodified returnorder.c)
# --------------------------------------------------------------------------
class ReturnOrderExt:
    def __init__(self, build_dir=".build"):
        here = Path(__file__).resolve().parent
        source = here/"returnorder_ext.c"
        core = here/"returnorder.c"
        build_dir = Path(build_dir).resolve()
        build_dir.mkdir(parents=True, exist_ok=True)
        binary = build_dir/"returnorder_ext.so"
        newest = max(source.stat().st_mtime, core.stat().st_mtime)
        if not binary.exists() or binary.stat().st_mtime < newest:
            subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-O3", "-shared", "-fPIC",
                            "-I", str(here), str(source), "-o", str(binary), "-lm"], check=True)
        self.lib = ct.CDLL(str(binary))
        word = np.ctypeslib.ndpointer(np.uint8, ndim=1, flags="C_CONTIGUOUS")
        array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        L = self.lib
        L.rox_stat.argtypes = [word, ct.c_size_t, ct.c_uint, ct.c_uint, array]
        L.rox_test_full.argtypes = [word, ct.c_size_t, ct.c_uint, ct.c_uint, ct.c_int, ct.c_uint,
                                    ct.c_uint64, array, array, array]
        L.rox_pair_perm.argtypes = [word, word, ct.c_size_t, ct.c_uint, ct.c_uint, ct.c_uint64,
                                    array, array]
        L.rop_test.argtypes = [word, ct.c_size_t, ct.c_uint, ct.c_uint, ct.c_int, ct.c_uint,
                               ct.c_uint64, array]
        L.rop_features.argtypes = [word, ct.c_size_t, ct.c_uint, array, array, array]
        for name in ("rox_stat", "rox_test_full", "rox_pair_perm", "rop_test", "rop_features"):
            getattr(L, name).restype = None

    @staticmethod
    def _word(word, k):
        word = np.asarray(word)
        if (word.ndim != 1 or not 1 <= len(word) <= 16384 or not 2 <= k <= 32
                or np.any(word < 0) or np.any(word >= k)):
            raise ValueError("Expected 1-16384 integer symbols in [0, k), with 2 <= k <= 32.")
        return np.ascontiguousarray(word, dtype=np.uint8)

    def stat(self, word, anchor, k):
        """Observed (T_all, T_adj) for an explicit anchor."""
        w = self._word(word, k)
        out = np.zeros(2)
        self.lib.rox_stat(w, len(w), k, int(anchor), out)
        return out

    def features(self, word, k):
        w = self._word(word, k)
        arrays = tuple(np.zeros((k, k, k)) for _ in range(3))
        self.lib.rop_features(w, len(w), k, *arrays)
        return arrays

    def test(self, word, anchor, order, draws, seed, k):
        """rop_test with an explicit anchor: (2x4 stats, blocks)."""
        w = self._word(word, k)
        out = np.empty(9)
        self.lib.rop_test(w, len(w), k, int(anchor), order, draws, seed, out)
        return out[:8].reshape(2, 4), int(out[8])

    def test_full(self, word, anchor, order, draws, seed, k, center, weight):
        """Same permutation stream as rop_test plus the T_Z statistic."""
        w = self._word(word, k)
        out = np.empty(13)
        c = np.ascontiguousarray(center, dtype=np.float64).reshape(k*k)
        wt = np.ascontiguousarray(weight, dtype=np.float64).reshape(k*k)
        self.lib.rox_test_full(w, len(w), k, int(anchor), order, draws, seed, c, wt, out)
        return out

    def pair_perm(self, dep, arr, k, draws, seed):
        dep = np.ascontiguousarray(dep, dtype=np.uint8)
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        dobs, ge = np.zeros(k*k), np.zeros(k*k)
        self.lib.rox_pair_perm(dep, arr, len(dep), k, draws, seed, dobs, ge)
        return dobs.reshape(k, k), ge.reshape(k, k)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
def test_anchor(word, k):
    """Most frequent symbol, lowest label on ties (as in ReturnOrder.test)."""
    return int(np.argmax(np.bincount(np.asarray(word), minlength=k)))


def extract_routes(word, anchor):
    """Explicit route categories with raw symbol indices (inclusive ends)."""
    word = np.asarray(word)
    visits = np.flatnonzero(word == anchor)
    out = dict(anchor=int(anchor), n=len(word), visits=visits,
               start=[], end=[], departure=[], arrival=[], empty=[],
               prefix=None, suffix=None, no_visit=len(visits) == 0)
    if len(visits) == 0:
        out["prefix"] = (0, len(word)-1)
    else:
        if visits[0] > 0:
            out["prefix"] = (0, int(visits[0])-1)
        if visits[-1] < len(word)-1:
            out["suffix"] = (int(visits[-1])+1, len(word)-1)
        for l, r in zip(visits[:-1], visits[1:]):
            if r-l > 1:
                out["start"].append(int(l)+1)
                out["end"].append(int(r)-1)
                out["departure"].append(int(word[l+1]))
                out["arrival"].append(int(word[r-1]))
            else:
                out["empty"].append((int(l), int(r)))
    for key in ("start", "end", "departure", "arrival"):
        out[key] = np.asarray(out[key], dtype=int)
    out["m"] = len(out["start"])
    return out


def route_table(word, anchor, hop=None):
    """One row per piece: complete non-empty, complete empty, prefix, suffix."""
    r = extract_routes(word, anchor)
    rows = []
    def span(a, b):
        d = dict(indices_refer_to="piece symbols", start_symbol=a, end_symbol=b, length=b-a+1)
        if hop:
            d.update(start_sample=a*hop, end_sample=(b+1)*hop-1)
        return d
    if r["prefix"] is not None:
        rows.append(dict(category="incomplete_prefix" if not r["no_visit"] else "no_anchor_visit",
                         route=-1, departure=-1, arrival=-1, **span(*r["prefix"])))
    for u in range(r["m"]):
        rows.append(dict(category="complete_nonempty", route=u, departure=int(r["departure"][u]),
                         arrival=int(r["arrival"][u]), **span(int(r["start"][u]), int(r["end"][u]))))
    for l, rr in r["empty"]:
        d = dict(category="complete_empty", route=-1, departure=-1, arrival=-1,
                 indices_refer_to="bounding anchor visits", start_symbol=l, end_symbol=rr, length=0)
        if hop:
            d.update(start_sample=l*hop, end_sample=(rr+1)*hop-1)
        rows.append(d)
    if r["suffix"] is not None:
        rows.append(dict(category="incomplete_suffix", route=-1, departure=-1, arrival=-1,
                         **span(*r["suffix"])))
    rows.sort(key=lambda d: d["start_symbol"])
    return rows


def cut_positions(word, anchor, order):
    """Cut positions used by returnorder.c (end of each occurrence of a^order)."""
    word = np.asarray(word)
    hit = word == anchor
    if order == 1:
        return np.flatnonzero(hit)
    if order == 2:
        return np.flatnonzero(hit[1:] & hit[:-1]) + 1
    raise ValueError("order must be 1 or 2")


def route_blocks(routes, where):
    """Permutable block index of each complete route (-1: fixed prefix/suffix piece).

    Block j (0-based) is x[where[j]+1 : where[j+1]+1].  Raises if a route straddles
    a cut, which cannot happen for routes of the context symbol."""
    nb = max(len(where)-1, 0)
    block = np.full(routes["m"], -1, dtype=int)
    if nb < 1:
        return block, nb
    for u, (s, e) in enumerate(zip(routes["start"], routes["end"])):
        if s <= where[0] or s > where[-1]:
            if not (e <= where[0] or s > where[-1]):
                raise AssertionError("route crosses the fixed boundary")
            continue
        j = int(np.searchsorted(where, s) - 1)
        if not (where[j] < s and e <= where[j+1]):
            raise AssertionError("route crosses a block cut")
        block[u] = j
    return block, nb


# --------------------------------------------------------------------------
# Kernels and moments
# --------------------------------------------------------------------------
def pair_kernels(dep, arr, pairs, k):
    """Stacked kernels (2*len(pairs), m, m): f+ then f- for each pair."""
    D = np.eye(k)[np.asarray(dep, dtype=int)] if len(dep) else np.zeros((0, k))
    A = np.eye(k)[np.asarray(arr, dtype=int)] if len(arr) else np.zeros((0, k))
    out = []
    for i, j in pairs:
        out.append(np.outer(D[:, i], D[:, j]) - np.outer(D[:, j], D[:, i]))
        out.append(np.outer(A[:, i], A[:, j]) - np.outer(A[:, j], A[:, i]))
    m = len(dep)
    return np.asarray(out).reshape(2*len(pairs), m, m)


def block_moments(kernels, block, nblocks):
    """Observed value, permutation mean and covariance matrix of D_f for stacked kernels.

    kernels: (r, m, m) antisymmetric in the last two axes, routes in time order.
    block: (m,) permutable block index or -1 for a fixed piece."""
    kernels = np.asarray(kernels, dtype=float)
    r, m, _ = kernels.shape
    upper = np.triu(np.ones((m, m), dtype=bool), 1)
    observed = (kernels*upper).sum(axis=(1, 2))
    b = np.asarray(block)
    if nblocks >= 2 and m:
        movable = (b[:, None] >= 0) & (b[None, :] >= 0) & (b[:, None] != b[None, :])
    else:
        movable = np.zeros((m, m), dtype=bool)
    mean = (kernels*(upper & ~movable)).sum(axis=(1, 2))
    cov = np.zeros((r, r))
    if nblocks >= 2 and m:
        B = np.zeros((m, nblocks))
        sel = b >= 0
        B[np.flatnonzero(sel), b[sel]] = 1.0
        F = np.matmul(np.matmul(B.T, kernels), B)          # (r, nb, nb)
        S = F.sum(axis=2)
        Ff = F.reshape(r, -1)
        cov = (0.5*(Ff @ Ff.T) + S @ S.T)/3.0
    return observed, mean, cov


def order1_closed_form(dep, arr, k):
    """Order-1 moments from the route-type count matrix N[x, y] = #{u: e+_u=x, e-_u=y}.

    Returns arrays (k, k) for Var(D+), Var(D-), Cov(D+, D-) (upper triangle used)."""
    N = np.zeros((k, k))
    np.add.at(N, (np.asarray(dep, dtype=int), np.asarray(arr, dtype=int)), 1)
    npl, nmi = N.sum(axis=1), N.sum(axis=0)
    vp = np.zeros((k, k)); vm = np.zeros((k, k)); cv = np.zeros((k, k))
    for i in range(k):
        for j in range(i+1, k):
            vp[i, j] = npl[i]*npl[j]*(npl[i]+npl[j]+1)/3
            vm[i, j] = nmi[i]*nmi[j]*(nmi[i]+nmi[j]+1)/3
            cv[i, j] = (N[i, i]*N[j, j] - N[i, j]*N[j, i]
                        + npl[j]*nmi[j]*N[i, i] - npl[j]*nmi[i]*N[i, j]
                        - npl[i]*nmi[j]*N[j, i] + npl[i]*nmi[i]*N[j, j])/3
    return vp, vm, cv


def pair_moments(word, anchor, order, k, pairs=None):
    """Per-pair observed counts, analytic permutation moments and Z scores.

    One dict per pair (i < j, both != anchor).  Z is NaN when the support is zero
    or the permutation variance of D_ij is zero; 'status' records why."""
    word = np.asarray(word)
    routes = extract_routes(word, anchor)
    where = cut_positions(word, anchor, order)
    block, nb = route_blocks(routes, where)
    if pairs is None:
        pairs = [(i, j) for i in range(k) for j in range(i+1, k) if anchor not in (i, j)]
    dep, arr = routes["departure"], routes["arrival"]
    kern = pair_kernels(dep, arr, pairs, k)
    obs, mean, cov = block_moments(kern, block, nb) if routes["m"] else (
        np.zeros(2*len(pairs)), np.zeros(2*len(pairs)), np.zeros((2*len(pairs),)*2))
    rows = []
    for p, (i, j) in enumerate(pairs):
        a, b = 2*p, 2*p+1
        npl_i, npl_j = int(np.sum(dep == i)), int(np.sum(dep == j))
        nmi_i, nmi_j = int(np.sum(arr == i)), int(np.sum(arr == j))
        hp, hm = npl_i*npl_j, nmi_i*nmi_j
        dp, dm = obs[a], obs[b]
        var_d = cov[a, a] + cov[b, b] + 2*cov[a, b]
        e_d = mean[a] + mean[b]
        support = hp + hm
        if support == 0:
            status, z = "zero_support", np.nan
        elif var_d <= ZERO_VARIANCE_TOL:
            status, z = "zero_variance", np.nan
        else:
            status, z = "ok", (dp + dm - e_d)/np.sqrt(var_d)
        # R* = (D+/H+ + D-/H-)/2 with zero-support terms set to 0 (linear in D+, D-)
        cp = 1/(2*hp) if hp else 0.0
        cm = 1/(2*hm) if hm else 0.0
        r_obs = cp*dp + cm*dm
        r_mean = cp*mean[a] + cm*mean[b]
        r_var = cp*cp*cov[a, a] + cm*cm*cov[b, b] + 2*cp*cm*cov[a, b]
        rows.append(dict(anchor=int(anchor), i=int(i), j=int(j), order=order,
                         routes=routes["m"], blocks=nb,
                         n_dep_i=npl_i, n_dep_j=npl_j, n_arr_i=nmi_i, n_arr_j=nmi_j,
                         D_plus=dp, D_minus=dm, H_plus=hp, H_minus=hm, support=support,
                         D_plus_pos=(hp+dp)/2, D_plus_neg=(hp-dp)/2,
                         D_minus_pos=(hm+dm)/2, D_minus_neg=(hm-dm)/2,
                         E_plus=mean[a], E_minus=mean[b], Var_plus=cov[a, a], Var_minus=cov[b, b],
                         Cov_plus_minus=cov[a, b], D=dp+dm, E_D=e_d, Var_D=var_d,
                         SD_D=np.sqrt(max(var_d, 0.0)), Z=z, status=status,
                         R_star=r_obs, R_null_mean=r_mean, R_null_sd=np.sqrt(max(r_var, 0.0))))
    return rows


def tall_null_mean(word, anchor, order, k):
    """Analytic E[T_all] under the block permutation of the given order.

    T_all = sum_{i<j, H>0} (D+_ij + D-_ij)^2 / (2 (H+_ij + H-_ij)); all symbol pairs
    are included, as in returnorder.c (pairs with the anchor have zero support)."""
    pairs = [(i, j) for i in range(k) for j in range(i+1, k)]
    rows = pair_moments(word, anchor, order, k, pairs)
    total, observed = 0.0, 0.0
    for r in rows:
        if r["support"] > 0:
            total += (r["Var_D"] + r["E_D"]**2)/(2*r["support"])
            observed += r["D"]**2/(2*r["support"])
    return total, observed


def zscore_matrices(word, anchor, order, k):
    """center/weight matrices (k*k) for the T_Z statistic: weight = 1/Var_D, 0 if undefined."""
    center, weight = np.zeros((k, k)), np.zeros((k, k))
    for r in pair_moments(word, anchor, order, k):
        if r["status"] == "ok":
            center[r["i"], r["j"]] = r["E_D"]
            weight[r["i"], r["j"]] = 1.0/r["Var_D"]
    return center, weight
