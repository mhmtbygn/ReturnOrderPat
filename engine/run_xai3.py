"""Traceable explanations: eight predefined example types, each the first clean segment in file-name order
(alpha band, circular mask, h = 4) that meets the rule.  Writes results_engine/xai_examples.csv,
results_engine/xai_example_routes.csv and results_engine/xai_examples.json."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
import eeg3

OUT = Path(__file__).resolve().parents[1] / "results_engine"
K, HOP, BPAIR = 6, 4, 9999
REG = ("FL", "FR", "TL", "TR", "OL", "OR")
Z = np.load(OUT / "ms_cells.npz")
CELLS = [tuple(c) for c in Z["cells"]]
conds = list(Z["conds"])
c4 = conds.index("scale|4|0|circular|dominant")
cat = np.load(OUT / "ms_category_codes.npy")
NAMES = {0: "unsupported", 1: "preprocessing-sensitive", 2: "scale-dependent", 3: "insignificant", 4: "stable directional"}
scale_set = [conds.index(f"scale|{h}|0|circular|dominant") for h in (2, 4, 8, 16)]
pre_set = [c4, conds.index("filter|4|0|reflect|dominant"), conds.index("filter|4|0|butterworth|dominant"),
           conds.index("filter|4|0|fir|dominant"), conds.index("symbol|4|0|circular|relative"), conds.index("scale|4|2|circular|dominant")]
sig, names, lab, grp = eeg3.signals_and_meta()
tests = {}
with open(OUT / "ms_tests.csv") as fh:
    for r in csv.DictReader(fh):
        if int(r["cond"]) == c4:
            tests[r["file"]] = r


def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def bh(p):
    o = np.argsort(p)[::-1]; m = len(p); adj = np.empty(m); run = 1.0
    for r, i in enumerate(o):
        run = min(run, p[i] * m / (m - r)); adj[i] = run
    return adj


def cell_detail(s, q, word=None, seed=1):
    a, i, j = CELLS[q]
    w = eeg3.encode(sig[s], hop=HOP) if word is None else word
    rr = core.routes(w, a)
    dep, arr = core.route_marks(w, a)
    pr = core.pairs(K); p_ij = pr.index((i, j))
    Hp, Hm = core.supports(dep, arr, K)
    out = dict(file=names[s], label=int(lab[s]), band="alpha", anchor=REG[a], first=REG[i], second=REG[j],
               routes=len(dep), support=float(Hp[p_ij] + Hm[p_ij]))
    if len(dep) >= 2:
        Dp, Dm, _, _ = core.route_perm(dep, arr, K, BPAIR, seed)
        X = Dp + Dm
        Sig = core.moment_blocks(dep, arr, K)[0]
        var = np.diag(Sig)[:len(pr)]
        P = np.array([(1 + np.sum(np.abs(X[1:, k]) >= abs(X[0, k]) - 1e-12)) / (BPAIR + 1) if var[k] > 1e-12 else 1.0 for k in range(len(pr))])
        supp = (Hp + Hm) > 0
        idx = [k for k in range(len(pr)) if supp[k] and a not in pr[k] and var[k] > 1e-12]
        ph = np.full(len(pr), np.nan); pb = np.full(len(pr), np.nan)
        if idx:
            ph[idx] = holm(P[idx]); pb[idx] = bh(P[idx])
        out.update(D_plus=float(Dp[0, p_ij]), D_minus=float(Dm[0, p_ij]), score=0.5 * ((Dp[0, p_ij] / Hp[p_ij] if Hp[p_ij] else 0) + (Dm[0, p_ij] / Hm[p_ij] if Hm[p_ij] else 0)),
                   expectation=0.0, variance=float(var[p_ij]), z=float(X[0, p_ij] / np.sqrt(var[p_ij])) if var[p_ij] > 1e-12 else np.nan,
                   p_perm=float(P[p_ij]), p_holm=float(ph[p_ij]), p_bh=float(pb[p_ij]), tested_pairs=len(idx))
        e = np.array([[w[st], w[en]] for st, en in rr])
        cnt = lambda col, x, y: sum(1 for u in range(len(e)) for v in range(u + 1, len(e)) if e[u, col] == x and e[v, col] == y)
        out.update(dep_pos=cnt(0, i, j), dep_neg=cnt(0, j, i), arr_pos=cnt(1, i, j), arr_neg=cnt(1, j, i))
    sup_sc = Z["support"][scale_set, s, q] > 0
    sgn_sc = np.sign(Z["score"][scale_set, s, q])[sup_sc]
    sup_pre = Z["support"][pre_set, s, q] > 0
    sgn_pre = np.sign(Z["score"][pre_set, s, q])[sup_pre]
    out.update(category=NAMES[int(cat[s, q])], scale_support=int(sup_sc.sum()), scale_sign_consistency=float(abs(sgn_sc.sum()) / max(len(sgn_sc), 1)),
               preprocessing_support=int(sup_pre.sum()), preprocessing_sign_consistency=float(abs(sgn_pre.sum()) / max(len(sgn_pre), 1)),
               reliability=float(out["support"] / (out["support"] + 16.0)))
    routes_rows = [dict(file=names[s], anchor=REG[a], route=k + 1, start_symbol=st, end_symbol=en, start_sample=st * HOP,
                        end_sample=(en + 1) * HOP - 1, departure=REG[w[st]], arrival=REG[w[en]]) for k, (st, en) in enumerate(rr)]
    return out, routes_rows


def first(rule):
    for s in range(len(sig)):
        if lab[s] != 0:
            continue
        for q in range(len(CELLS)):
            if rule(s, q):
                return s, q
    return None


examples, routes = [], []
sup4, sc4 = Z["support"][c4], Z["score"][c4]
zvar = Z["z"][c4]
picked = {}
# 1 significant and stable: stable directional with Holm-adjusted p <= 0.05 (checked lazily in order)
for s in range(len(sig)):
    if lab[s] != 0 or s in picked.values():
        continue
    done = False
    for q in np.flatnonzero(cat[s] == 4):
        d, rr = cell_detail(s, q)
        if d.get("p_holm", 1) <= 0.05:
            d["type"] = "significant and stable"; examples.append(d); routes += rr; picked["sig"] = (s, q); done = True; break
    if done:
        break
rules = [("insignificant", lambda s, q: cat[s, q] == 3 and sup4[s, q] >= 25),
         ("preprocessing-sensitive", lambda s, q: cat[s, q] == 1 and sup4[s, q] >= 25),
         ("unsupported", lambda s, q: sup4[s, q] == 0),
         ("supported zero-valued", lambda s, q: sup4[s, q] > 0 and sc4[s, q] == 0 and np.isfinite(zvar[s, q])),
         ("supported zero-variance", lambda s, q: sup4[s, q] > 0 and not np.isfinite(zvar[s, q]))]
for name, rule in rules:
    hit = first(rule)
    if hit:
        d, rr = cell_detail(*hit); d["type"] = name; examples.append(d); routes += rr; picked[name] = hit
# 7 raw time reversal of example 1
if "sig" in picked:
    s, q = picked["sig"]
    wr = eeg3.encode(sig[s][::-1], hop=HOP)
    assert np.array_equal(wr, eeg3.encode(sig[s], hop=HOP)[::-1])
    d, rr = cell_detail(s, q, word=wr, seed=2); d["type"] = "raw time reversal of the first example"; d["file"] += " (reversed)"
    for r_ in rr: r_["file"] = d["file"]
    examples.append(d); routes += rr
# 8 reversible persistence without circulation
for s in range(len(sig)):
    t = tests[names[s]]
    if lab[s] == 0 and float(t["p_comb"]) <= .05 and float(t["p_all"]) <= .025 and float(t["p_adj"]) > .025:
        w = eeg3.encode(sig[s], hop=HOP); a = int(t["anchor"])
        dep, arr = core.route_marks(w, a)
        cnt = np.bincount(dep, minlength=K); m = len(dep)
        pers = float(np.mean(dep[1:] == dep[:-1])); pnull = float((cnt * (cnt - 1)).sum() / (m * (m - 1)))
        if pers > pnull:
            from returnorder import ReturnOrder
            lag = ReturnOrder(Path(__file__).resolve().parent / ".build").features(w, K)[2][a]
            others = [x for x in range(K) if x != a]
            circ = [lag[i, j] + lag[j, k] + lag[k, i] for i, j, k in __import__("itertools").combinations(others, 3)]
            examples.append(dict(type="reversible persistence without circulation", file=names[s], label=0, band="alpha", anchor=REG[a],
                                 routes=m, p_perm=float(t["p_comb"]), persistence=pers, persistence_null=pnull,
                                 max_abs_circulation=float(np.max(np.abs(circ))), mean_circulation=float(np.mean(circ))))
            break
keys = sorted({k for e in examples for k in e})
with open(OUT / "xai_examples.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["type"] + [k for k in keys if k != "type"]); w.writeheader(); w.writerows(examples)
with open(OUT / "xai_example_routes.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(routes[0])); w.writeheader(); w.writerows(routes)
(OUT / "xai_examples.json").write_text(json.dumps(examples, indent=1, default=float))
for e in examples:
    print(e["type"], e["file"], e.get("anchor"), e.get("first"), e.get("second"), e.get("support"), e.get("score"), e.get("z"), e.get("p_holm"), e.get("category"))
