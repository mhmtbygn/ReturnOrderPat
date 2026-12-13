"""Multi-mark stochastic return generator and the grid experiment comparing return-order statistics
(paired-mark all-pairs, adjacent, Bonferroni, joint pseudo-inverse, ridge whitening, max-|Z|, Fisher NPC,
adaptive weighting) with departure-only and arrival-only statistics, all on the same route permutations.
Usage: python3 -I engine/multimark.py [n_traj] -> results_engine/multimark_trials.csv, multimark_summary.csv"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core

OUT = Path(__file__).resolve().parents[1] / "results_engine"
ROOT_SEED = 20261213
B = 199


def chain(rng, m, k, s, p, b, start=None):
    x = np.empty(m, int)
    x[0] = rng.integers(k) if start is None else start
    u = rng.random(m)
    for t in range(1, m):
        if u[t] < s:
            x[t] = x[t - 1]
        elif u[t] < s + p:
            x[t] = (x[t - 1] + 1) % k
        else:
            x[t] = (x[t - 1] - 1) % k
    return x


def arrivals(rng, dep, k, rho=0.5):
    u = rng.random(len(dep))
    shift = np.where(u < rho, 0, np.where(u < rho + (1 - rho) / 2, 1, -1))
    return (dep + shift) % k


def main_pb(delta, s=1 / 3):
    return (1 - s + delta) / 2, (1 - s - delta) / 2


SCENARIOS = ["null", "current_0.2", "current_0.4", "persistence", "trend", "rare", "corrupted",
             "regime_reversal", "departure_only", "arrival_only", "lag2", "singular"]


def generate(rng, scen, m, k):
    if scen == "null":
        d = rng.integers(k, size=m); a = arrivals(rng, d, k)
    elif scen.startswith("current"):
        p, b = main_pb(float(scen.split("_")[1])); d = chain(rng, m, k, 1 / 3, p, b); a = arrivals(rng, d, k)
    elif scen == "persistence":
        d = chain(rng, m, k, 0.6, 0.2, 0.2); a = arrivals(rng, d, k)
    elif scen == "trend":
        w1 = np.arange(k, 0, -1.0); w2 = w1[::-1]
        d = np.concatenate([rng.choice(k, m // 2, p=w1 / w1.sum()), rng.choice(k, m - m // 2, p=w2 / w2.sum())])
        a = arrivals(rng, d, k)
    elif scen == "rare":
        p, b = main_pb(0.4); d = chain(rng, m, k, 1 / 3, p, b)
        d = np.where((d == 0) & (rng.random(m) < 0.8), 1, d); a = arrivals(rng, d, k)
    elif scen == "corrupted":
        p, b = main_pb(0.4); m0 = int(round(m / 0.8))
        d = chain(rng, m0, k, 1 / 3, p, b); a = arrivals(rng, d, k)
        bad = rng.random(m0) < 0.3
        d = np.where(bad, rng.integers(k, size=m0), d); a = np.where(bad, rng.integers(k, size=m0), a)
        keep = np.sort(rng.choice(m0, size=m, replace=False)); d, a = d[keep], a[keep]
    elif scen == "regime_reversal":
        p, b = main_pb(0.4)
        d1 = chain(rng, m // 2, k, 1 / 3, p, b); d2 = chain(rng, m - m // 2, k, 1 / 3, b, p, start=(d1[-1] - 1) % k)
        d = np.concatenate([d1, d2]); a = arrivals(rng, d, k)
    elif scen == "departure_only":
        p, b = main_pb(0.4); d = chain(rng, m, k, 1 / 3, p, b); a = rng.integers(k, size=m)
    elif scen == "arrival_only":
        p, b = main_pb(0.4); a = chain(rng, m, k, 1 / 3, p, b); d = rng.integers(k, size=m)
    elif scen == "lag2":
        p, b = main_pb(0.4)
        c1 = chain(rng, (m + 1) // 2, k, 1 / 3, p, b); c2 = chain(rng, m // 2, k, 1 / 3, p, b)
        d = np.empty(m, int); d[0::2] = c1; d[1::2] = c2; a = arrivals(rng, d, k)
    elif scen == "singular":
        i, j = 0, 1 % k
        d = np.where(np.arange(m) < m // 2, i, j); a = np.where(np.arange(m) < m // 2, j, i)
    else:
        raise ValueError(scen)
    return (np.asarray(d) + 1).astype(np.uint8), (np.asarray(a) + 1).astype(np.uint8)   # 0 is the anchor


TESTS = ["p_all", "p_adj", "p_comb", "p_joint", "p_ridge", "p_maxz", "p_npc", "p_adapt", "p_dep", "p_arr"]


def run(n_traj):
    trials = []
    t0 = time.time()
    for kmarks in (3, 4, 6, 8, 12):
        K = kmarks + 1
        for m in (40, 160):
            for si, scen in enumerate(SCENARIOS):
                rng = np.random.default_rng([ROOT_SEED, kmarks, m, si])
                for tr in range(n_traj):
                    dep, arr = generate(rng, scen, m, kmarks)
                    seed = int(rng.integers(2 ** 63))
                    tt = time.perf_counter()
                    r = core.full_test(dep, arr, K, B, seed)
                    row = dict(alphabet=kmarks, routes=m, scenario=scen, trial=tr, seed=seed, rank=r.get("rank", 0),
                               degenerate=r["degenerate"], unequal=float(np.mean(dep != arr)), seconds=time.perf_counter() - tt)
                    row.update({k: r[k] for k in TESTS})
                    trials.append(row)
        print(f"alphabet {kmarks} done, {time.time() - t0:.0f}s", flush=True)
    with open(OUT / "multimark_trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trials[0])); w.writeheader(); w.writerows(trials)
    summ = []
    for kmarks in (3, 4, 6, 8, 12):
        for m in (40, 160):
            for scen in SCENARIOS:
                sel = [t for t in trials if t["alphabet"] == kmarks and t["routes"] == m and t["scenario"] == scen]
                row = dict(alphabet=kmarks, routes=m, scenario=scen, n=len(sel),
                           mean_rank=float(np.mean([t["rank"] for t in sel])),
                           degenerate=float(np.mean([t["degenerate"] for t in sel])))
                for k in TESTS:
                    rej = sum(t[k] <= 0.05 for t in sel)
                    lo, hi = core.wilson(rej, len(sel))
                    row[k.replace("p_", "rej_")] = rej / len(sel)
                    row[k.replace("p_", "lo_")] = lo
                    row[k.replace("p_", "hi_")] = hi
                summ.append(row)
    with open(OUT / "multimark_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
