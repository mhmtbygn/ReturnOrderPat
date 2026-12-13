"""Calibration and power of the conditional return-order tests.

Part (i)  replays the six original scenarios of run_experiments.simulate() with the
          identical random stream, checks that every p-value matches the original
          synthetic_tests.csv, and adds route counts, degeneracy and Wilson intervals.
Part (ii) a stationary stochastic return process (documented in power_process.json):
          marks B, C, D (symbols 1, 2, 3) follow a circulant chain with self-transition
          s, forward p (B->C->D->B) and backward b.  Main family: s = 1/3 and p + b = 2/3
          fixed, delta = p - b in {0, 0.1, 0.2, 0.4, 0.6}; delta = 0 is the iid uniform
          mark sequence (exchangeable and reversible: an exact null for the route
          permutation).  Extra control: s = 2/5, p = b = 3/10 (reversible but persistent,
          hence not exchangeable).  After each mark comes a run of A (symbol 0) of length
          q + G, q = 2, G ~ Geometric(rho) on {0, 1, ...} with P(G = g) = (1-rho) rho^g,
          rho = 1/2.  The initial state is drawn from the exact stationary law of the
          augmented chain (mark, run phase), so the symbolic process is stationary.
          The exact stationary 1-, 2-, 3- and 4-gram laws are computed in rational
          arithmetic for every delta.
"""
import argparse
from fractions import Fraction as Fr
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from eeg_common import SEED, read_csv, wilson, write_csv
from returnorder import ReturnOrder
from returnorder_moments import ReturnOrderExt, extract_routes, test_anchor, zscore_matrices
import run_experiments

POWER_SEED = SEED + 100
CONDITIONS = tuple(("main", Fr(1, 3), d) for d in (Fr(0), Fr(1, 10), Fr(1, 5), Fr(2, 5), Fr(3, 5))) + \
    (("persistent_reversible", Fr(2, 5), Fr(0)),)   # (process, s, delta); b > 0 everywhere
LENGTHS = (160, 320, 640)
RHO = Fr(1, 2)
Q = 2
PHASES = ("M",) + tuple(f"A{r}" for r in range(1, Q+1)) + ("Ax",)


# ------------------------------------------------------------------ exact chain
def mark_matrix(cond):
    _, SELF, delta = cond
    PB = 1 - SELF
    p, b = (PB+delta)/2, (PB-delta)/2
    P = [[Fr(0)]*3 for _ in range(3)]
    for m in range(3):
        P[m][m] = SELF
        P[m][(m+1) % 3] = p
        P[m][(m-1) % 3] = b
    return P


def augmented_chain(cond):
    """States (mark m, phase); emission 1+m in phase M, 0 otherwise."""
    P = mark_matrix(cond)
    states = [(m, ph) for m in range(3) for ph in PHASES]
    idx = {s: n for n, s in enumerate(states)}
    T = [[Fr(0)]*len(states) for _ in states]
    for m in range(3):
        T[idx[(m, "M")]][idx[(m, "A1")]] = Fr(1)
        for r in range(1, Q):
            T[idx[(m, f"A{r}")]][idx[(m, f"A{r+1}")]] = Fr(1)
        for src in (f"A{Q}", "Ax"):
            T[idx[(m, src)]][idx[(m, "Ax")]] += RHO
            for m2 in range(3):
                T[idx[(m, src)]][idx[(m2, "M")]] += (1-RHO)*P[m][m2]
    emit = [1+m if ph == "M" else 0 for m, ph in states]
    return states, T, emit


def stationary(T):
    """Exact stationary vector of a finite irreducible chain (Fraction Gauss-Jordan)."""
    n = len(T)
    A = [[T[j][i] - (1 if i == j else 0) for j in range(n)] for i in range(n)]
    A[-1] = [Fr(1)]*n
    b = [Fr(0)]*(n-1) + [Fr(1)]
    M = [row[:] + [bb] for row, bb in zip(A, b)]
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [v/pv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f*y for x, y in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def ngram_law(cond, length):
    states, T, emit = augmented_chain(cond)
    pi = stationary(T)
    n = len(states)
    law = {}
    # forward recursion over state paths, accumulating emitted words
    frontier = {}
    for s in range(n):
        if pi[s] != 0:
            frontier.setdefault((emit[s],), {})[s] = pi[s]
    for _ in range(length-1):
        nxt = {}
        for w, d in frontier.items():
            for s, v in d.items():
                for s2 in range(n):
                    if T[s][s2] != 0:
                        key = w + (emit[s2],)
                        nxt.setdefault(key, {})
                        nxt[key][s2] = nxt[key].get(s2, 0) + v*T[s][s2]
        frontier = nxt
    for w, d in frontier.items():
        law[w] = sum(d.values())
    return law, pi, states


def exact_checks():
    out = dict(rho=str(RHO), q=Q, conditions=[[c[0], str(c[1]), str(c[2])] for c in CONDITIONS],
               ngram_equal_across_conditions={}, max_abs_difference={})
    laws = {}
    for L in (1, 2, 3, 4):
        laws[L] = [ngram_law(c, L)[0] for c in CONDITIONS]
        keys = set().union(*laws[L])
        equal = all(law.get(k, 0) == laws[L][0].get(k, 0) for law in laws[L] for k in keys)
        diff = max(abs(law.get(k, 0) - laws[L][0].get(k, 0)) for law in laws[L] for k in keys)
        out["ngram_equal_across_conditions"][str(L)] = equal
        out["max_abs_difference"][str(L)] = str(diff)
        for law in laws[L]:
            if abs(sum(law.values()) - 1) != 0:
                raise AssertionError("n-gram law does not sum to one")
    law, pi, states = ngram_law(CONDITIONS[0], 1)
    out["stationary_law"] = {f"{m}{ph}": str(v) for (m, ph), v in zip(states, pi)}
    out["unigram"] = {str(k[0]): str(v) for k, v in sorted(law.items())}
    # expected symbols per mark and route counts
    out["mean_symbols_per_mark"] = str(1 + Q + RHO/(1-RHO))
    return out, laws


# ------------------------------------------------------------------ simulation
def stationary_float(cond):
    states, T, emit = augmented_chain(cond)
    pi = stationary(T)
    return states, np.array([[float(v) for v in row] for row in T]), np.array(emit), np.array([float(v) for v in pi])


def simulate_word(rng, n, chain):
    states, T, emit, pi = chain
    cum = np.cumsum(T, axis=1)
    s = int(rng.choice(len(states), p=pi))
    out = np.empty(n, dtype=np.int64)
    u = rng.random(n)
    for t in range(n):
        if t:
            s = int(np.searchsorted(cum[s], u[t], side="right"))
            s = min(s, len(states)-1)
        out[t] = emit[s]
    return out


def thermodynamics(cond):
    """Exact entropy production of the mark chain, computed from the transition matrix.

    sigma_mark = (1/2) sum_{x != y} (pi_x P_xy - pi_y P_yx) ln(pi_x P_xy / (pi_y P_yx))
    per mark-to-mark transition; checked against (p - b) ln(p / b)."""
    P = mark_matrix(cond)
    _, SELF, delta = cond
    PB = 1 - SELF
    pi = stationary(P)
    if any(v != Fr(1, 3) for v in pi):
        raise AssertionError("mark chain is not uniform")
    sigma = 0.0
    for x in range(3):
        for y in range(3):
            if x != y:
                fx, fy = pi[x]*P[x][y], pi[y]*P[y][x]
                if fx > 0 and fy > 0:
                    sigma += 0.5*float(fx - fy)*np.log(float(fx)/float(fy))
                elif fx != fy:
                    sigma = np.inf
    p, b = (PB+delta)/2, (PB-delta)/2
    closed = float(p-b)*np.log(float(p)/float(b)) if b > 0 else np.inf
    if np.isfinite(closed) and abs(sigma - closed) > 1e-12:
        raise AssertionError("entropy production algebra mismatch")
    current = pi[0]*P[0][1] - pi[1]*P[1][0]            # per edge, per mark transition
    circ = sum(pi[x]*P[x][(x+1) % 3] - pi[(x+1) % 3]*P[(x+1) % 3][x] for x in range(3))
    spacing = 1 + Q + RHO/(1-RHO)                       # raw symbols per mark
    return dict(p=float(p), b=float(b), sigma_mark=sigma, sigma_mark_closed_form=closed,
                cycle_affinity=3*np.log(float(p)/float(b)) if b > 0 else np.inf,
                cycle_current_per_edge=float(current), mean_symbols_per_mark=float(spacing),
                sigma_per_symbol=sigma/float(spacing),
                expected_circulation_per_adjacent_route_pair=float(circ))


def circulation(lag):
    return lag[0, 1, 2] + lag[0, 2, 3] + lag[0, 3, 1]


def summarize(trials, keys, tests):
    rows = []
    groups = {}
    for t in trials:
        groups.setdefault(tuple(t[k] for k in keys), []).append(t)
    for key, sel in groups.items():
        n = len(sel)
        routes = np.array([t["routes"] for t in sel])
        circ = np.array([t["circulation"] for t in sel])
        for name, column, level in tests:
            k = int(sum(t[column] <= level for t in sel))
            lo, hi = wilson(k, n)
            rate = k/n
            rows.append(dict(**dict(zip(keys, key)), test=name, threshold=level, n_sim=n, rejected=k,
                             rate=rate, mc_se=np.sqrt(rate*(1-rate)/n), wilson_low=lo, wilson_high=hi,
                             mean_routes=routes.mean(), median_routes=np.median(routes),
                             mean_blocks=np.mean([t["blocks"] for t in sel]),
                             frac_degenerate_mc=np.mean([t["degenerate_mc"] for t in sel]),
                             frac_degenerate_analytic=np.mean([t["degenerate_analytic"] for t in sel]),
                             frac_anchor_not_A=np.mean([t["anchor"] != 0 for t in sel]),
                             mean_circulation=circ.mean(), sd_circulation=circ.std(ddof=1)))
    return rows


TESTS = (("combined_bonferroni", "p", .05), ("all_pairs_component", "p_all", .025),
         ("all_pairs_alone", "p_all", .05), ("adjacent_component", "p_adjacent", .025),
         ("adjacent_alone", "p_adjacent", .05), ("analytic_Z_sum_sq", "p_Z", .05))


def run_test(ext, word, k, order, draws, seed):
    a = test_anchor(word, k)
    center, weight = zscore_matrices(word, a, order, k)
    out = ext.test_full(word, a, order, draws, seed, k, center, weight)
    return a, out, bool(weight.max() == 0)


def original_scenarios(op, ext, draws, n_runs, out_dir, original):
    """Replay run_experiments.simulate() and extend it."""
    run_experiments.simulate(op, draws, n_runs, out_dir)   # the original code path
    same = {}
    for name in ("synthetic_tests.csv", "synthetic_summary.csv"):
        same[name] = (out_dir/name).read_bytes() == (original/name).read_bytes()
    reference = read_csv(out_dir/"synthetic_tests.csv")
    rng = np.random.default_rng(SEED+2)            # identical stream to simulate()
    cases = ("IID uniform", "Reversible Markov-1", "Driven Markov-1",
             "Lag-2 Markov", "Ordered returns", "Reversible ordered mixture")
    trials, pos = [], 0
    for case in cases:
        for trial in range(n_runs):
            k = 4
            word = rng.integers(k, size=160)
            if case in cases[1:3]:
                p = [0.55, 0.18, 0.09, 0.18] if case == cases[1] else [0.55, 0.34, 0.04, 0.07]
                word = (word[0] + np.cumsum(rng.choice(k, len(word), p=p))) % k
            elif case == cases[3]:
                for t in range(2, len(word)):
                    if rng.random() < .8:
                        word[t] = word[t-2]
            elif case in cases[4:]:
                cycle = np.array([0, 0, 1, 0, 0, 2, 0, 0, 3])
                direction = -1 if case == cases[5] and rng.integers(2) else 1
                word = cycle[(direction*np.arange(len(word))+rng.integers(len(cycle))) % len(cycle)]
            _, _, lag = op.features(word, k=k)
            for order in (1, 2):
                seed = int(rng.integers(0, 2**63))
                a, out, deg_an = run_test(ext, word, k, order, draws, seed)
                ref = reference[pos]; pos += 1
                p = min(1.0, 2*min(out[1], out[5]))
                if (ref["case"], int(ref["trial"]), int(ref["order"])) != (case, trial, order) or \
                        float(ref["p"]) != p or float(ref["p_all"]) != out[1] or float(ref["p_adjacent"]) != out[5]:
                    raise AssertionError(f"replay mismatch at {case} {trial} {order}")
                trials.append(dict(case=case, trial=trial, order=order, seed=seed, anchor=a,
                                   routes=extract_routes(word, a)["m"], blocks=int(out[8]),
                                   p=p, p_all=out[1], p_adjacent=out[5], p_Z=out[10],
                                   T_all=out[0], T_adj=out[4], T_Z=out[9],
                                   degenerate_mc=bool(max(out[3], out[7]) <= 1e-12),
                                   degenerate_analytic=deg_an, circulation=circulation(lag)))
    return trials, same


def stochastic_return(ext, op, draws, n_sims, log):
    trials = []
    empirical = []
    for di, cond in enumerate(CONDITIONS):
        process, s_self, delta = cond
        chain = stationary_float(cond)
        for ni, n in enumerate(LENGTHS):
            rng = np.random.default_rng([POWER_SEED, di, ni])
            counts = {L: {} for L in (1, 2, 3)}
            t0 = time.time()
            for trial in range(n_sims):
                word = simulate_word(rng, n, chain)
                for L in (1, 2, 3):
                    ids = np.lib.stride_tricks.sliding_window_view(word, L) @ (4 ** np.arange(L-1, -1, -1))
                    for key, c in zip(*np.unique(ids, return_counts=True)):
                        counts[L][int(key)] = counts[L].get(int(key), 0) + int(c)
                _, _, lag = op.features(word, k=4)
                circ = circulation(lag)
                for order in (1, 2):
                    seed = int(rng.integers(0, 2**63))
                    a, out, deg_an = run_test(ext, word, 4, order, draws, seed)
                    trials.append(dict(process=process, self_transition=float(s_self), delta=float(delta), n=n, order=order, trial=trial, seed=seed,
                                       anchor=a, routes=extract_routes(word, a)["m"], blocks=int(out[8]),
                                       p=min(1.0, 2*min(out[1], out[5])), p_all=out[1],
                                       p_adjacent=out[5], p_Z=out[10], T_all=out[0], T_adj=out[4],
                                       T_Z=out[9], degenerate_mc=bool(max(out[3], out[7]) <= 1e-12),
                                       degenerate_analytic=deg_an, circulation=circ))
            for L in (1, 2, 3):
                total = sum(counts[L].values())
                for key, c in sorted(counts[L].items()):
                    word = tuple(int(v) for v in np.base_repr(key, 4).zfill(L))
                    empirical.append(dict(process=process, delta=float(delta), n=n, L=L, ngram="".join("ABCD"[s] for s in word),
                                          count=c, windows=total, frequency=c/total))
            log(f"{process} delta={float(delta):.2f} n={n}: {time.time()-t0:.1f} s")
    return trials, empirical


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument("--original", type=Path, default=Path("v0_original/results"))
    ap.add_argument("--build", type=Path, default=Path(".build"))
    ap.add_argument("--draws", type=int, default=199)
    ap.add_argument("--simulations", type=int, default=1000)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    op, ext = ReturnOrder(args.build), ReturnOrderExt(args.build)
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    exact, laws = exact_checks()
    sub = args.output/"power_original_scenarios"
    sub.mkdir(exist_ok=True)
    trials0, same = original_scenarios(op, ext, args.draws, args.simulations, sub, args.original)
    log(f"original scenarios replayed; byte-identical: {same}")
    write_csv(args.output/"power_original_scenarios_trials.csv", trials0)
    write_csv(args.output/"power_original_scenarios_summary.csv",
              summarize(trials0, ("case", "order"), TESTS))
    trials, empirical = stochastic_return(ext, op, args.draws, args.simulations, log)
    write_csv(args.output/"power_trials.csv", trials)
    thermo = {(c[0], float(c[2])): thermodynamics(c) for c in CONDITIONS}
    summary = summarize(trials, ("process", "self_transition", "delta", "n", "order"), TESTS)
    for row in summary:
        row.update(thermo[(row["process"], row["delta"])])
    write_csv(args.output/"power_summary.csv", summary)
    write_csv(args.output/"power_thermodynamics.csv",
              [dict(process=c[0], self_transition=float(c[1]), delta=float(c[2]), **thermo[(c[0], float(c[2]))])
               for c in CONDITIONS])
    # empirical vs exact stationary n-gram frequencies
    exact_rows = []
    for L in (1, 2, 3):
        for di, (process, _, delta) in enumerate(CONDITIONS):
            law = laws[L][di]
            for n in LENGTHS:
                emp = {r["ngram"]: r["frequency"] for r in empirical
                       if r["process"] == process and r["delta"] == float(delta) and r["n"] == n and r["L"] == L}
                keys = set(emp) | {"".join("ABCD"[s] for s in k) for k in law}
                diffs = [abs(emp.get(k, 0) - float(law.get(tuple("ABCD".index(c) for c in k), 0))) for k in keys]
                windows = next(r["windows"] for r in empirical if r["process"] == process and r["delta"] == float(delta) and r["n"] == n and r["L"] == L)
                exact_rows.append(dict(process=process, delta=float(delta), n=n, L=L, windows=windows,
                                       n_ngrams_exact_positive=sum(v > 0 for v in law.values()),
                                       n_ngrams_observed=len(emp),
                                       max_abs_freq_minus_exact=max(diffs),
                                       total_variation=0.5*sum(diffs)))
    write_csv(args.output/"power_ngram_empirical.csv", empirical)
    write_csv(args.output/"power_ngram_check.csv", exact_rows)
    exact["exact_ngram_laws"] = {str(L): {"".join("ABCD"[s] for s in k): str(v)
                                          for k, v in sorted(laws[L][0].items())} for L in (1, 2, 3)}
    exact["exact_4gram_law_by_condition"] = {f"{c[0]}|s={c[1]}|delta={c[2]}": {"".join("ABCD"[s] for s in k): str(v)
                                                  for k, v in sorted(laws[4][di].items()) if v}
                                         for di, c in enumerate(CONDITIONS)}
    exact["thermodynamics"] = {f"{k[0]}|delta={k[1]}": v for k, v in thermo.items()}
    exact.update(lengths=list(LENGTHS), simulations=args.simulations, draws=args.draws,
                 seed_scheme=f"numpy default_rng([{POWER_SEED}, condition_index, length_index]); "
                             "per-test seeds drawn from that stream; original scenarios use "
                             f"default_rng({SEED+2}) as in run_experiments.simulate",
                 original_scenarios_byte_identical=same,
                 order_conditioning={"1": "cuts at every anchor visit; blocks are single excursions "
                                          "(complete route + closing anchor); preserves the initial symbol, "
                                          "the multiset of excursions and all bigram counts",
                                     "2": "cuts at the end of each AA; blocks run between consecutive AA "
                                          "ends and can hold several A-routes; preserves the first two "
                                          "symbols, the multiset of blocks and all trigram counts"})
    (args.output/"power_process.json").write_text(json.dumps(exact, indent=2)+"\n")
    log(f"done in {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main()
