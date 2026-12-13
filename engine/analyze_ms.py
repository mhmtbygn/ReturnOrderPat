"""Cross-scale stability of the alpha return order (MS-ReturnOrderPat).  Reads ms_tests.csv and ms_cells.npz.
Category rules were fixed before the analysis:
  unsupported            support > 0 in fewer than half of the conditions
  preprocessing-sensitive at h = 4, sign consistency < 0.6 over the four band projections and two symbol rules
  scale-dependent        sign consistency < 0.6 over h = 2, 4, 8, 16 (circular, offset 0)
  insignificant          median |Z| < 1.96 over supported conditions
  stable directional     none of the above
Writes ms_condition_summary.csv, ms_pairwise.csv, ms_categories.csv, ms_holm.csv."""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core

OUT = Path(__file__).resolve().parents[1] / "results_engine"


def read(name):
    with open(OUT / name) as fh:
        return list(csv.DictReader(fh))


def write(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


T = read("ms_tests.csv")
Z = np.load(OUT / "ms_cells.npz")
conds = list(Z["conds"])
C = len(conds)
S = Z["score"].shape[1]
lab = np.zeros(S, int)
by = {}
for r in T:
    by.setdefault(int(r["cond"]), []).append(r)
for r in by[0]:
    pass
files = [r["file"] for r in by[0]]
lab = np.array([int(r["label"]) for r in by[0]])
P = {c: np.array([float(r["p_comb"]) for r in by[c]]) for c in range(C)}
PA = {c: np.array([float(r["p_all"]) for r in by[c]]) for c in range(C)}
PJ = {c: np.array([float(r["p_adj"]) for r in by[c]]) for c in range(C)}

rows = []
for c in range(C):
    fam, hop, off, meth, rule = conds[c].split("|")
    R = by[c]
    rej = P[c] <= .05
    lo, hi = core.wilson(int(rej.sum()), S)
    rows.append(dict(cond=c, family=fam, hop=int(hop), offset=int(off), method=meth, rule=rule,
                     n_symbols=int(R[0]["n_symbols"]), median_routes=float(np.median([int(r["routes"]) for r in R])),
                     frac_variable=float(np.mean([r["variable"] == "True" for r in R])), rejected=int(rej.sum()), rate=float(rej.mean()),
                     wilson_low=lo, wilson_high=hi, all_component=int(((PA[c] <= .025) & rej).sum()), adj_component=int(((PJ[c] <= .025) & rej).sum()),
                     clean_rate=float(rej[lab == 0].mean()), artifact_rate=float(rej[lab > 0].mean()),
                     median_repeat=float(np.median([float(r["repeat"]) for r in R])),
                     median_support=float(np.nanmedian(np.where(Z["support"][c] > 0, Z["support"][c], np.nan)))))
write("ms_condition_summary.csv", rows)

sc, su, zz = Z["score"], Z["support"], Z["z"]
pairs = []
for c1, c2 in itertools.combinations(range(C), 2):
    r1, r2 = P[c1] <= .05, P[c2] <= .05
    inter, union = (r1 & r2).sum(), (r1 | r2).sum()
    both = (su[c1] > 0) & (su[c2] > 0)
    signs = np.sign(sc[c1][both]) == np.sign(sc[c2][both])
    rho = []
    for s in range(0, S, 5):
        m = both[s]
        if m.sum() >= 5 and np.ptp(sc[c1][s][m]) > 0 and np.ptp(sc[c2][s][m]) > 0:
            rho.append(stats.spearmanr(sc[c1][s][m], sc[c2][s][m]).statistic)
    po = (r1 == r2).mean(); pe = r1.mean() * r2.mean() + (1 - r1.mean()) * (1 - r2.mean())
    pairs.append(dict(c1=c1, c2=c2, cond1=conds[c1], cond2=conds[c2], jaccard=inter / union if union else np.nan,
                      kappa=(po - pe) / (1 - pe) if pe < 1 else np.nan, sign_agreement=float(signs.mean()) if signs.size else np.nan,
                      median_spearman=float(np.median(rho)) if rho else np.nan, spearman_segments=len(rho)))
write("ms_pairwise.csv", pairs)

idx = {k: i for i, k in enumerate(conds)}
scale_set = [idx[f"scale|{h}|0|circular|dominant"] for h in (2, 4, 8, 16)]
pre_set = [idx["scale|4|0|circular|dominant"], idx["filter|4|0|reflect|dominant"], idx["filter|4|0|butterworth|dominant"],
           idx["filter|4|0|fir|dominant"], idx["symbol|4|0|circular|relative"], idx["scale|4|2|circular|dominant"]]


def consistency(cs):
    sgn = np.sign(sc[cs]) * (su[cs] > 0)
    n = (su[cs] > 0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(sgn.sum(0)) / n, n


supp_frac = (su > 0).mean(0)
cons_pre, n_pre = consistency(pre_set)
cons_sc, n_sc = consistency(scale_set)
absz = np.where(su > 0, np.abs(zz), np.nan)
with np.errstate(all="ignore"):
    medz = np.nanmedian(absz, 0)
cat = np.full(supp_frac.shape, "stable directional", dtype=object)
cat[np.isnan(medz) | (medz < 1.96)] = "insignificant"
cat[(n_sc >= 3) & (cons_sc < 0.6)] = "scale-dependent"
cat[(n_pre >= 3) & (cons_pre < 0.6)] = "preprocessing-sensitive"
cat[supp_frac < 0.5] = "unsupported"
crow = []
for name in ("unsupported", "preprocessing-sensitive", "scale-dependent", "insignificant", "stable directional"):
    m = cat == name
    crow.append(dict(category=name, cells=int(m.sum()), fraction=float(m.mean()),
                     clean_fraction=float(m[lab == 0].mean()), artifact_fraction=float(m[lab > 0].mean()),
                     segments_with_any=int(m.any(1).sum())))
write("ms_categories.csv", crow)
np.save(OUT / "ms_category_codes.npy", np.vectorize({"unsupported": 0, "preprocessing-sensitive": 1, "scale-dependent": 2,
                                                       "insignificant": 3, "stable directional": 4}.get)(cat).astype(np.int8))

# Holm across the prespecified scales h = 2, 4, 8 (circular, offset 0, dominant)
hs = [idx[f"scale|{h}|0|circular|dominant"] for h in (2, 4, 8)]
pm = np.stack([P[c] for c in hs], 1)
order = np.sort(pm, 1)
holm = (order[:, 0] <= .05 / 3) | ((order[:, 0] <= .05 / 3) & (order[:, 1] <= .05 / 2))
hrow = [dict(rule="Holm over h=2,4,8 (any rejection)", rejected=int(holm.sum()), rate=float(holm.mean()))]
for h, c in zip((2, 4, 8), hs):
    hrow.append(dict(rule=f"single scale h={h}", rejected=int((P[c] <= .05).sum()), rate=float((P[c] <= .05).mean())))
hrow.append(dict(rule="all three scales reject at 0.05", rejected=int((pm <= .05).all(1).sum()), rate=float((pm <= .05).all(1).mean())))
write("ms_holm.csv", hrow)
print(open(OUT / "ms_categories.csv").read()); print(open(OUT / "ms_holm.csv").read())
