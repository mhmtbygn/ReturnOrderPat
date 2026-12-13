#!/usr/bin/env python3
"""Adds the extension (ext) numbers to paper/numbers.json and NUMBER_TRACE.csv. Every value is read from a
result file. Usage: python3 -I ext/make_numbers_ext.py"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R4, R3 = ROOT / "results_ext", ROOT / "results_engine"
PAPER = ROOT.parent / "paper"
N = json.loads((PAPER / "numbers.json").read_text())
trace = list(csv.DictReader(open(PAPER / "NUMBER_TRACE.csv")))
fields = list(trace[0].keys())


def put(k, v, src, what):
    N[k] = v
    trace.append({fields[0]: k, fields[1]: v, fields[2]: src, fields[3]: what} if len(fields) >= 4 else {fields[0]: k, fields[1]: v})


def pc(x, d=1):
    return f"{100 * x:.{d}f}"


def f(x, d=2):
    return f"{x:,.{d}f}" if x >= 0 else f"−{abs(x):,.{d}f}"


# ---- adaptive replay
a = pd.read_csv(R3 / "adaptive_scale_comparison" / "multimark_trials.csv", keep_default_na=False, na_values=[""])
b = pd.read_csv(R3 / "multimark_trials.csv", keep_default_na=False, na_values=[""])
put("adChanged", f"{int((a.p_adapt != b.p_adapt).sum()):,}", "results_engine/adaptive_scale_comparison vs multimark_trials.csv", "changed adaptive p")
put("adGained", str(int(((b.p_adapt <= .05) & (a.p_adapt > .05)).sum())), "same", "gained")
put("adLost", str(int(((a.p_adapt <= .05) & (b.p_adapt > .05)).sum())), "same", "lost")
nl = b[b.scenario == "null"].groupby(["alphabet", "routes"]).p_adapt.apply(lambda v: (v <= .05).mean())
put("adNullLo", pc(nl.min(), 2), "multimark_trials.csv", "min null adaptive"); put("adNullHi", pc(nl.max(), 2), "same", "max")
put("adNullPool", pc((b[b.scenario == "null"].p_adapt <= .05).mean(), 3), "same", "pooled null")

# ---- extensions
e = pd.read_csv(R4 / "ext_power_summary.csv", keep_default_na=False, na_values=[""]).set_index("scenario")
for scen, tag in (("null", "Null"), ("regime_reversal", "Rev"), ("lag2", "Lag"), ("singular", "Sing"), ("current_0.2", "Cur")):
    for st in ("paired_all", "paired_adj", "dual_all", "lag2", "local", "omnibus", "lag_set"):
        put(f"ex{tag}{st.replace('_', '')}", pc(e.loc[scen, "rej_" + st]), "ext_power_summary.csv", f"{scen} {st}")
par = pd.read_csv(R4 / "ext_parity.csv")
put("exParity", f"{int(par.passed.sum()):,}", "ext_parity.csv", "parity checks passed"); put("exParityN", f"{len(par):,}", "same", "checks")
ee = pd.read_csv(R4 / "ext_eeg.csv")
for ds in ("STEW", "MAT"):
    d = ee[ee.dataset == ds]
    for st in ("paired_all", "paired_adj", "dual_all", "lag2", "local", "omnibus"):
        put(f"ee{ds}{st.replace('_', '')}", pc((d["p_" + st] <= .05).mean()), "ext_eeg.csv", f"{ds} {st}")
    put(f"ee{ds}n", f"{len(d):,}", "ext_eeg.csv", "segments with >= 4 routes")

# ---- logistic check
lg = pd.read_csv(R4 / "logistic_check.csv")
c = lg[(lg.kernel == "cyclic3")].sort_values("routes").iloc[-1]
put("lgRoutes", f"{int(c.routes):,}", "logistic_check.csv", "largest cyclic"); put("lgKurt", f(c.excess_kurtosis, 3), "same", "kurtosis")
put("lgVar", f(c["var"], 3), "same", "variance"); put("lgKSl", f(c.ks_logistic, 4), "same", "KS logistic"); put("lgKSn", f(c.ks_normal, 4), "same", "KS normal")
put("lgCF", f(lg[lg.kernel == "cyclic3"].cf_max_abs_err.max(), 3), "same", "max cf error cyclic")
t = lg[lg.kernel == "degenerate5_two_blocks"].sort_values("routes").iloc[-1]
put("lgTwoVar", f(t["var"], 3), "same", "two-block var"); put("lgTwoPred", f(t.var_pred, 3), "same", "pred var"); put("lgTwoCF", f(t.cf_max_abs_err, 4), "same", "cf err")
put("lgTwoRoutes", f"{int(t.routes):,}", "same", "routes")

# ---- ASEP scale
s = pd.read_csv(R4 / "scale_asep_summary.csv")
put("asLmax", str(int(s.L.max())), "scale_asep_summary.csv", "largest ring")
put("asRejLo", pc(s.rej_comb.min()), "same", "min combined rejection"); put("asRejHi", pc(s.rej_comb.max()), "same", "max")
put("asSigMax", f(s.mean_sigma_exact.max(), 2), "same", "max sigma")
tr = pd.read_csv(R4 / "scale_asep_trials.csv")
g = tr.groupby(["L", "p"]).apply(lambda d: abs(d.j_obs.mean() - d.j_exact.iloc[0]), include_groups=False)
put("asJerr", f(g.max(), 4), "scale_asep_trials.csv", "max |mean j_obs - j_exact|")
k2 = s[(s.window == 2) & (s.every_sweeps == 1)]
put("asKLlo", f(k2.mean_kl2.min(), 3), "scale_asep_summary.csv", "min KL w2 s1"); put("asKLhi", f(k2.mean_kl2.max(), 3), "same", "max")
put("asTraj", f"{int(s.n.sum()):,}", "same", "trajectories")
# ---- Ising scale
i = pd.read_csv(R4 / "scale_ising_summary.csv")
for L in (8, 16, 24, 32):
    r = i[(i.L == L) & (i.temperature == 2.5) & (i.every_sweeps == 1)].iloc[0]
    put(f"is25L{L}", pc(r.rej_comb), "scale_ising_summary.csv", f"T=2.5 L={L} s=1")
    r4 = i[(i.L == L) & (i.temperature == 2.5) & (i.every_sweeps == 4)].iloc[0]
    put(f"is25L{L}s4", pc(r4.rej_comb), "same", f"T=2.5 L={L} s=4")
r = i[(i.L == 32) & (i.temperature == 2.27) & (i.every_sweeps == 1)].iloc[0]
put("isTcTested32", str(int(r.tested)), "same", "testable at Tc L=32"); put("isTcRej32", pc(r.rej_comb), "same", "rej")
r = i[(i.temperature == 3.2) & (i.every_sweeps == 1)]
put("is32Lo", pc(r.rej_comb.min()), "same", "T=3.2 min"); put("is32Hi", pc(r.rej_comb.max()), "same", "T=3.2 max")
put("isTraj", f"{int(i.n.sum()):,}", "same", "trajectories")
it = pd.read_csv(R4 / "scale_ising_trials.csv"); rng = np.random.default_rng(20261221)
for sw in (1, 4):
    d = it[(it.temperature == 2.27) & (it.every_sweeps == sw)]; Ls = np.array(sorted(d.L.unique()))
    fit = lambda dd: -np.polyfit(np.log(Ls), np.log([dd[dd.L == L].abs_m.mean() for L in Ls]), 1)[0]
    bs = [fit(pd.concat([gg.sample(len(gg), replace=True, random_state=int(rng.integers(1e9))) for _, gg in d.groupby("L")])) for _ in range(2000)]
    put(f"isBN{sw}", f(fit(d), 3), "scale_ising_trials.csv", f"beta/nu every {sw}")
    put(f"isBN{sw}lo", f(np.percentile(bs, 2.5), 3), "same", "lo"); put(f"isBN{sw}hi", f(np.percentile(bs, 97.5), 3), "same", "hi")

# ---- public EEG
seg = pd.read_csv(R4 / "segment_tests.csv")
for ds in ("STEW", "MAT"):
    for h in (2, 4, 8):
        d = seg[(seg.dataset == ds) & (seg.hop == h)]
        put(f"pe{ds}h{h}", pc((d.p_comb <= .05).mean()), "segment_tests.csv", f"{ds} h={h}")
    d = seg[(seg.dataset == ds) & (seg.hop == 4)]
    put(f"pe{ds}deg", pc(d.degenerate.mean()), "same", "degenerate h4"); put(f"pe{ds}n", f"{len(d):,}", "same", "segments")
    put(f"pe{ds}routes", f"{d.routes.median():.0f}", "same", "median routes h4")
ln = pd.read_csv(R4 / "length_tests.csv")
for ds in ("STEW", "MAT"):
    for L in (1, 5, 10, 15, 30, 60):
        d = ln[(ln.dataset == ds) & (ln.seconds == L)]
        put(f"len{ds}{L}", pc((d.p_comb <= .05).mean()), "length_tests.csv", f"{ds} {L}s"); put(f"len{ds}{L}n", f"{len(d):,}", "same", "windows")
        put(f"len{ds}{L}deg", pc(d.degenerate.mean()), "same", "degenerate")
pct = pd.read_csv(R4 / "participant_class_tests.csv")
for r in pct.itertuples():
    put(f"pc{r.dataset}h{r.hop}p", f(r.p, 2), "participant_class_tests.csv", "class difference p")
rs = pd.read_csv(R4 / "replication_summary.csv")
for r in rs.itertuples():
    if r.contrast.startswith("label") or "paired" in r.contrast:
        key = f"rep{r.dataset}{r.contrast.replace(' ', '').replace('-', 'm').replace('(', '').replace(')', '')}"
        put(key + "holm", str(int(r.holm_significant_or_agreeing)), "replication_summary.csv", "Holm significant cells")
        put(key + "raw", str(int(float(r.uncorrected_or_correlation))), "same", "uncorrected cells")
ag = rs[rs.contrast == "sign agreement of cell means"]
put("repAgreeLo", str(int(ag.holm_significant_or_agreeing.min())), "same", "min agreeing cells"); put("repAgreeHi", str(int(ag.holm_significant_or_agreeing.max())), "same", "max")
put("repCorrAbs", f(ag.uncorrected_or_correlation.abs().max(), 3), "same", "max |r| of cell means")
cs = pd.read_csv(R4 / "certificates_summary.csv").set_index("dataset")
for ds in cs.index:
    put(f"ce{ds}n", f"{int(cs.loc[ds, 'relations']):,}", "certificates_summary.csv", "relations")
    for col in ("statistical", "support", "reversal", "perturbation", "counterfactual", "all_within_segment", "replication"):
        if pd.notna(cs.loc[ds, col]):
            put(f"ce{ds}{col.replace('_', '')}", pc(cs.loc[ds, col]), "same", col)
cr = pd.read_csv(R4 / "class_results.csv")
for r in cr.itertuples():
    put(f"lo{r.dataset}{r.features.replace('+', 'p')}{r.classifier}", pc(r.balanced_accuracy, 2), "class_results.csv", "balanced accuracy")
    put(f"lo{r.dataset}{r.features.replace('+', 'p')}{r.classifier}auc", f(r.auroc, 3), "same", "AUROC")
    put(f"lo{r.dataset}{r.features.replace('+', 'p')}{r.classifier}lo", pc(r.bacc_low, 2), "same", "low"); put(f"lo{r.dataset}{r.features.replace('+', 'p')}{r.classifier}hi", pc(r.bacc_high, 2), "same", "high")
cc = pd.read_csv(R4 / "class_contrasts.csv")
for r in cc.itertuples():
    k = f"lc{r.dataset}{r.model.replace('+', 'p')}{r.classifier}"
    put(k, f(100 * r.delta_bacc, 2), "class_contrasts.csv", "delta"); put(k + "lo", f(100 * r.low, 2), "same", "lo"); put(k + "hi", f(100 * r.high, 2), "same", "hi")
bl = R4 / "baseline_results.csv"
if bl.exists():
    br = pd.read_csv(bl)
    for r in br.itertuples():
        k = f"bl{r.dataset}{r.window_s}{r.features.replace('+', 'p')}{r.classifier}"
        put(k, pc(r.balanced_accuracy, 2), "baseline_results.csv", "balanced accuracy"); put(k + "lo", pc(r.low, 2), "same", "lo"); put(k + "hi", pc(r.high, 2), "same", "hi")
    bc = pd.read_csv(R4 / "baseline_contrasts.csv")
    for r in bc.itertuples():
        k = f"bd{r.dataset}{r.window_s}{r.model.replace('+', 'p')}vs{r.reference.replace('+', 'p')}{r.classifier}"
        put(k, f(100 * r.delta, 2), "baseline_contrasts.csv", "delta"); put(k + "lo", f(100 * r.low, 2), "same", "lo"); put(k + "hi", f(100 * r.high, 2), "same", "hi")
for ds in ("STEW", "MAT"):
    for L in (5, 15):
        w = pd.read_csv(R4 / f"windows_{ds}_{L}s.csv"); put(f"win{ds}{L}", f"{len(w):,}", f"windows_{ds}_{L}s.csv", "windows")
(PAPER / "numbers.json").write_text(json.dumps(N, indent=0, ensure_ascii=False))
with open(PAPER / "NUMBER_TRACE.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(trace)
print(len(N), "numbers")
