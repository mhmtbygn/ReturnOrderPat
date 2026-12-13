"""Exact conditional moments for order-r context-block permutations (Theorem A) and helpers.

Units are the blocks between consecutive occurrences of the context a^r.  Only units that contain at
least one complete a-route change the mark words, and a uniform permutation of all units induces a
uniform permutation of these M route-bearing units.  For an antisymmetric route kernel f:
  D_f = C_D + sum_{k<l} F(k,l) eps_kl,
  J_f = C_J + h0(sigma_1) + sum_t h(sigma_t, sigma_{t+1}) + h1(sigma_M),
with h(k,l) = f(last route of k, first route of l), h0(k) = f(last prefix route, first route of k),
h1(k) = f(last route of k, first suffix route).  Moments follow from the edge probabilities of a uniform
random path P -> sigma_1 -> ... -> sigma_M -> S (Theorem A).
"""
import numpy as np


def cuts(word, a, r):
    w = np.asarray(word)
    return [t for t in range(r - 1, len(w)) if all(w[t - s] == a for s in range(r))]


def decompose(word, a, r):
    """Returns prefix routes, list of unit route lists, suffix routes and the cut list.
    A route is (start, end, dep, arr) in raw indices."""
    w = np.asarray(word)
    tau = cuts(w, a, r)
    pos = np.flatnonzero(w == a)
    allr = [(l + 1, rr - 1, int(w[l + 1]), int(w[rr - 1])) for l, rr in zip(pos[:-1], pos[1:]) if rr - l > 1]
    if len(tau) < 2:
        return allr, [], [], tau
    pre = [q for q in allr if q[1] < tau[0]]
    suf = [q for q in allr if q[0] > tau[-1]]
    units = []
    for k in range(len(tau) - 1):
        units.append([q for q in allr if tau[k] < q[0] and q[1] < tau[k + 1]])
    return pre, units, suf, tau


def kernel(i, j):
    """Paired-mark kernel for D+ + D- (or J+ + J-) of pair (i,j) on routes (dep, arr)."""
    def f(u, v):
        return ((u[2] == i and v[2] == j) - (u[2] == j and v[2] == i)
                + (u[3] == i and v[3] == j) - (u[3] == j and v[3] == i))
    return f


def path_weights(pre, units, suf, f):
    R = [u for u in units if u]
    M = len(R)
    W = np.zeros((M, M))
    h0, h1 = np.zeros(M), np.zeros(M)
    for k in range(M):
        for l in range(M):
            if k != l:
                W[k, l] = f(R[k][-1], R[l][0])
        if pre:
            h0[k] = f(pre[-1], R[k][0])
        if suf:
            h1[k] = f(R[k][-1], suf[0])
    cJ = sum(f(a, b) for a, b in zip(pre[:-1], pre[1:])) + sum(f(a, b) for a, b in zip(suf[:-1], suf[1:]))
    cJ += sum(sum(f(a, b) for a, b in zip(u[:-1], u[1:])) for u in R)
    if M == 0 and pre and suf:
        cJ += f(pre[-1], suf[0])
    F = np.zeros((M, M))
    for k in range(M):
        for l in range(M):
            if k != l:
                F[k, l] = sum(f(u, v) for u in R[k] for v in R[l])
    within = sum(f(u, v) for unit in R for x, u in enumerate(unit) for v in unit[x + 1:])
    fixed = sum(f(u, v) for x, u in enumerate(pre) for v in pre[x + 1:]) + sum(f(u, v) for x, u in enumerate(suf) for v in suf[x + 1:])
    fixed += sum(f(u, v) for u in pre for unit in R for v in unit) + sum(f(u, v) for unit in R for u in unit for v in suf)
    fixed += sum(f(u, v) for u in pre for v in suf)
    return dict(M=M, W=W, h0=h0, h1=h1, cJ=cJ, F=F, cD=within + fixed)


def edge_list(pw):
    """All directed edges of the random path with their weights: ('P',k), (k,l), (k,'S')."""
    M = pw["M"]
    E = [(("P", k), pw["h0"][k]) for k in range(M)]
    E += [((k, l), pw["W"][k, l]) for k in range(M) for l in range(M) if k != l]
    E += [((k, "S"), pw["h1"][k]) for k in range(M)]
    return E


def moments_J(pwf, pwg=None):
    """Exact mean of J_f and Cov(J_f, J_g) under uniform permutation of route-bearing units."""
    pwg = pwg or pwf
    M = pwf["M"]
    if M == 0:
        return pwf["cJ"], 0.0
    ef = dict(edge_list(pwf))
    eg = dict(edge_list(pwg))
    mean_f = pwf["cJ"] + sum(ef.values()) / M
    mean_g = pwg["cJ"] + sum(eg.values()) / M
    if M == 1:
        # the only path is P -> 1 -> S
        return mean_f, 0.0
    keys = list(ef)
    second = sum(ef[e] * eg[e] for e in keys) / M
    tot = sum(ef.values()) * sum(eg.values()) - sum(ef[e] * eg[e] for e in keys)
    # subtract inconsistent ordered pairs: same tail, same head, 2-cycles, P->k with k->S
    bad = 0.0
    tails, heads = {}, {}
    for (x, y) in keys:
        tails.setdefault(x, []).append((x, y))
        heads.setdefault(y, []).append((x, y))
    for grp in list(tails.values()) + list(heads.values()):
        sf = sum(ef[e] for e in grp); sg = sum(eg[e] for e in grp)
        bad += sf * sg - sum(ef[e] * eg[e] for e in grp)
    for (x, y) in keys:
        if x != "P" and y != "S":
            bad += ef[(x, y)] * eg[(y, x)]
    for k in range(M):
        bad += ef[("P", k)] * eg[(k, "S")] + ef[(k, "S")] * eg[("P", k)]
    second += (tot - bad) / (M * (M - 1))
    return mean_f, second - (sum(ef.values()) / M) * (sum(eg.values()) / M)


def moments_D(pwf, pwg=None):
    pwg = pwg or pwf
    M = pwf["M"]
    F, G = pwf["F"], pwg["F"]
    iu = np.triu_indices(M, 1)
    S = (F[iu] * G[iu]).sum()
    Q = (F.sum(1) * G.sum(1)).sum()
    return pwf["cD"], (S + Q) / 3.0


def cov_DJ(pwD, pwJ):
    M = pwD["M"]
    if M < 2:
        return 0.0
    F, W, h0, h1 = pwD["F"], pwJ["W"], pwJ["h0"], pwJ["h1"]
    tot = 0.0
    for k in range(M):
        for l in range(k + 1, M):
            tot += F[k, l] * (W[k, l] - W[l, k] + h0[k] - h0[l] - h1[k] + h1[l])
    return tot / M
