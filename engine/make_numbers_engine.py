"""Collects every number quoted in the manuscript from the result files.
Writes paper/numbers.json (key -> formatted value) and paper/NUMBER_TRACE.csv (key, value, file, selector)."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R3, R1 = ROOT / "results_engine", ROOT / "results"
OUT = ROOT.parent / "paper"
OUT.mkdir(exist_ok=True)
N, TR = {}, []


def rows(name, d=R3):
    with open(d / name) as fh:
        return list(csv.DictReader(fh))


def pick(t, **kw):
    out = [r for r in t if all(str(r[k]) == str(v) for k, v in kw.items())]
    assert len(out) == 1, (kw, len(out))
    return out[0]


def put(key, value, src, sel):
    N[key] = value
    TR.append(dict(key=key, value=value, source=src, selector=sel))


pct = lambda x, d=2: f"{100 * float(x):.{d}f}"
num = lambda x, d=3: f"{float(x):.{d}f}"
cnt = lambda x: f"{int(round(float(x))):,}"


def sci(x, d=1):
    m, e = f"{float(x):.{d}e}".split("e")
    return f"{m} \\times 10^{{{int(e)}}}"


# theory
T1 = rows("theory_enumeration.csv")
put("thmSets", cnt(len(T1)), "theory_enumeration.csv", "rows")
put("thmOrders", cnt(sum(int(r["orders"]) for r in T1)), "theory_enumeration.csv", "sum orders")
put("thmCovErr", sci(max(float(r["max_cov_err"]) for r in T1)), "theory_enumeration.csv", "max max_cov_err")
TA = rows("theory_orderr.csv")
put("thmACases", cnt(len(TA)), "theory_orderr.csv", "rows")
put("thmAErr", sci(max(max(float(r[k]) for k in ("err_meanD", "err_varD", "err_meanJ", "err_varJ", "err_covDJ")) for r in TA)), "theory_orderr.csv", "max error")
put("thmAJoff", cnt(sum(abs(float(r["offsetJ"])) > 1e-12 for r in TA)), "theory_orderr.csv", "nonzero offsetJ")
TB = rows("theoryB_rank.csv")
put("thmBSets", cnt(len(TB)), "theoryB_rank.csv", "rows")
put("thmBEq", cnt(sum(r["rank_cov"] == r["rank_kernel"] for r in TB)), "theoryB_rank.csv", "rank_cov==rank_kernel")
TC = rows("theoryC_asymptotics.csv")
for kind, key in (("pair_nondegenerate", "Pair"), ("cyclic_degenerate", "Cyc"), ("cyclic_unbalanced", "Unb")):
    for m in ("30", "900"):
        r = pick(TC, m=m, kernel=kind)
        put(f"thmC{key}Kurt{m}", num(r["excess_kurtosis"], 2), "theoryC_asymptotics.csv", f"m={m},kernel={kind},excess_kurtosis")
        put(f"thmC{key}KS{m}", num(r["ks_normal"], 3), "theoryC_asymptotics.csv", f"m={m},kernel={kind},ks_normal")
        put(f"thmC{key}Proj{m}", num(r["proj_share"], 3), "theoryC_asymptotics.csv", f"m={m},kernel={kind},proj_share")
TC2 = rows("theoryC_chisq.csv")
r = pick(TC2, m="80", K="6")
put("thmCq95", num(r["joint_q95"], 1), "theoryC_chisq.csv", "m=80,K=6,joint_q95"); put("thmCchi95", num(r["chi2_q95"], 1), "theoryC_chisq.csv", "chi2_q95"); put("thmCrank", r["rank"], "theoryC_chisq.csv", "rank")
TD = rows("theoryD_bounds.csv")
put("thmDratio", num(max(float(r["empirical_upper"]) / float(r["cantelli"]) for r in TD), 3), "theoryD_bounds.csv", "max empirical/cantelli")
TE = rows("theoryE_separation.csv")
put("thmECases", cnt(len(TE)), "theoryE_separation.csv", "rows"); put("thmEEq", cnt(sum(r["hist_equal_up_to_q_plus_1"] == "True" for r in TE)), "theoryE_separation.csv", "equal")
put("thmEDistinct", cnt(sum(int(r["distinct_order_vectors"]) > 1 for r in TE)), "theoryE_separation.csv", "distinct>1")
FV = rows("theoryF_vs_simulation.csv")
put("thmFmaxdiff", pct(max(abs(float(r["simulated"]) - float(r["gaussian_approx"])) for r in FV)), "theoryF_vs_simulation.csv", "max |sim-approx|")
for d in ("0.1", "0.2"):
    r = pick(FV, n_symbols="640", delta=d)
    put(f"thmFsim{d[-1]}", pct(r["simulated"], 1), "theoryF_vs_simulation.csv", f"n=640,delta={d},simulated")
    put(f"thmFapp{d[-1]}", pct(r["gaussian_approx"], 1), "theoryF_vs_simulation.csv", f"n=640,delta={d},gaussian_approx")

# multimark
MM = rows("multimark_summary.csv")
def mm(k, m, s, t):
    r = pick(MM, alphabet=k, routes=m, scenario=s); return r[f"rej_{t}"]
for k in ("4", "12"):
    for s, sk in (("null", "Null"), ("current_0.2", "CurB"), ("current_0.4", "CurC"), ("persistence", "Per"), ("trend", "Tr"), ("regime_reversal", "Reg"),
                  ("departure_only", "Dep"), ("lag2", "Lag"), ("singular", "Sing"), ("corrupted", "Cor"), ("rare", "Rare")):
        for t in ("all", "adj", "comb", "joint", "ridge", "maxz", "npc", "adapt", "dep", "arr"):
            put(f"mm{k}{sk}{t}", pct(mm(k, "160", s, t), 1), "multimark_summary.csv", f"alphabet={k},routes=160,scenario={s},rej_{t}")
nulls = [float(r[f"rej_{t}"]) for r in MM if r["scenario"] == "null" for t in ("all", "adj", "comb", "joint", "ridge", "maxz", "npc", "adapt", "dep", "arr")]
put("mmNullLo", pct(min(nulls), 1), "multimark_summary.csv", "min null rate"); put("mmNullHi", pct(max(nulls), 1), "multimark_summary.csv", "max null rate")
put("mmTrials", cnt(sum(int(r["n"]) for r in MM)), "multimark_summary.csv", "sum n")
put("mmCells", cnt(len(MM)), "multimark_summary.csv", "rows")
for k in ("4", "12"):
    put(f"mm{k}rank", num(pick(MM, alphabet=k, routes="160", scenario="null")["mean_rank"], 1), "multimark_summary.csv", f"alphabet={k},null,mean_rank")
trials = rows("multimark_trials.csv")
put("mmSec", num(np.mean([float(t["seconds"]) for t in trials]) * 1000, 1), "multimark_trials.csv", "mean seconds per test (ms)")

# physics
A = rows("physics_asep_summary.csv")
for p in ("0.5", "0.8", "0.95"):
    for enc in ("full", "coarse"):
        r = pick(A, p=p, encoding=enc); tag = p.replace("0.", "") + enc[0]
        put(f"asComb{tag}", pct(r["rej_comb"], 1), "physics_asep_summary.csv", f"p={p},{enc},rej_comb")
        put(f"asAll{tag}", pct(r["rej_all"], 1), "physics_asep_summary.csv", f"p={p},{enc},rej_all")
        put(f"asJoint{tag}", pct(r["rej_joint"], 1), "physics_asep_summary.csv", f"p={p},{enc},rej_joint")
        put(f"asKL{tag}", num(r["mean_kl2"], 3), "physics_asep_summary.csv", f"p={p},{enc},mean_kl2")
        put(f"asSig{tag}", num(r["mean_sigma_exact"], 3), "physics_asep_summary.csv", f"p={p},{enc},mean_sigma_exact")
        put(f"asJ{tag}", num(r["mean_j_obs"], 3), "physics_asep_summary.csv", f"p={p},{enc},mean_j_obs")
        put(f"asRoutes{tag}", num(r["mean_routes"], 1), "physics_asep_summary.csv", f"p={p},{enc},mean_routes")
I = rows("physics_ising_summary.csv")
for T in ("1.6", "2.0", "2.27", "2.6", "3.2"):
    r = pick(I, temperature=T); tag = T.replace(".", "")
    for k in ("all", "adj", "comb", "_ordinal", "_hvg"):
        put(f"is{k.strip('_')}{tag}", pct(r[f"rej_{k}"], 1), "physics_ising_summary.csv", f"T={T},rej_{k}")
    for k in ("routes", "persistence", "persistence_null", "tau_int", "abs_m"):
        put(f"is{k.replace('_', '')}{tag}", num(r[f"mean_{k}"], 3 if k != "routes" else 1), "physics_ising_summary.csv", f"T={T},mean_{k}")
Bw = rows("physics_brownian_summary.csv")
for F in ("0.0", "2.0", "4.0", "6.0", "8.0"):
    r = pick(Bw, force=F); tag = F[0]
    for k in ("comb", "all", "adj", "_ordinal", "_hvg"):
        put(f"bw{k.strip('_')}{tag}", pct(r[f"rej_{k}"], 1), "physics_brownian_summary.csv", f"F={F},rej_{k}")
    for k in ("velocity", "sigma_rate", "kl2", "sym_flux", "routes"):
        put(f"bw{k.replace('_', '')}{tag}", num(r[f"mean_{k}"], 3 if k != "routes" else 1), "physics_brownian_summary.csv", f"F={F},mean_{k}")

# EEG multiscale
CS = rows("ms_condition_summary.csv")
for r in CS:
    tag = f"{r['family'][:2]}{r['hop']}o{r['offset']}{r['method'][:3]}{r['rule'][:3]}"
    put(f"ms{tag}rate", pct(r["rate"]), "ms_condition_summary.csv", f"cond={r['cond']},rate")
    put(f"ms{tag}n", cnt(r["rejected"]), "ms_condition_summary.csv", f"cond={r['cond']},rejected")
    put(f"ms{tag}routes", num(r["median_routes"], 1), "ms_condition_summary.csv", f"cond={r['cond']},median_routes")
    put(f"ms{tag}allc", cnt(r["all_component"]), "ms_condition_summary.csv", f"cond={r['cond']},all_component")
    put(f"ms{tag}adjc", cnt(r["adj_component"]), "ms_condition_summary.csv", f"cond={r['cond']},adj_component")
    put(f"ms{tag}var", pct(r["frac_variable"], 1), "ms_condition_summary.csv", f"cond={r['cond']},frac_variable")
CAT = rows("ms_categories.csv")
for r in CAT:
    k = r["category"].split()[0].split("-")[0]
    put(f"cat{k}", pct(r["fraction"]), "ms_categories.csv", f"{r['category']},fraction")
    put(f"cat{k}seg", cnt(r["segments_with_any"]), "ms_categories.csv", f"{r['category']},segments_with_any")
put("catCells", cnt(sum(int(r["cells"]) for r in CAT)), "ms_categories.csv", "sum cells")
H = rows("ms_holm.csv")
put("holmN", cnt(H[0]["rejected"]), "ms_holm.csv", "Holm rejected"); put("holmRate", pct(H[0]["rate"]), "ms_holm.csv", "Holm rate")
put("all3N", cnt(H[-1]["rejected"]), "ms_holm.csv", "all three")
PW = rows("ms_pairwise.csv")
def pw(c1, c2, col):
    r = [x for x in PW if {x["cond1"], x["cond2"]} == {c1, c2}][0]; return r[col]
c = lambda h, o=0, m="circular", rl="dominant", f="scale": f"{f}|{h}|{o}|{m}|{rl}"
put("jac24", num(pw(c(2), c(4), "jaccard")), "ms_pairwise.csv", "h2 vs h4 jaccard")
put("jac48", num(pw(c(4), c(8), "jaccard")), "ms_pairwise.csv", "h4 vs h8 jaccard")
put("jacOff4", num(pw(c(4), c(4, 2), "jaccard")), "ms_pairwise.csv", "h4 offset 0 vs 2")
put("jacFir4", num(pw(c(4), c(4, 0, "fir", f="filter"), "jaccard")), "ms_pairwise.csv", "h4 circular vs fir")
put("jacRel4", num(pw(c(4), c(4, 0, "circular", "relative", "symbol"), "jaccard")), "ms_pairwise.csv", "h4 dominant vs relative")
put("spm24", num(pw(c(2), c(4), "median_spearman")), "ms_pairwise.csv", "h2 vs h4 median spearman")
put("sgn24", num(pw(c(2), c(4), "sign_agreement")), "ms_pairwise.csv", "h2 vs h4 sign agreement")
put("sgnFir4", num(pw(c(4), c(4, 0, "fir", f="filter"), "sign_agreement")), "ms_pairwise.csv", "h4 vs fir sign agreement")

# EEG baselines (same ensemble)
BE = rows("baselines_eeg.csv")
for k in ("kl2", "flux", "kl3", "lr12", "det2", "det3", "persist", "runs", "mw", "cusum", "T_all", "T_adj", "ngram4", "comb", "ordinal", "hvg"):
    v = [float(r["p_" + k]) for r in BE]
    put(f"be{k.replace('_', '')}", pct(np.mean(np.array(v) <= .05)), "baselines_eeg.csv", f"mean(p_{k}<=.05)")
    put(f"be{k.replace('_', '')}n", cnt(np.sum(np.array(v) <= .05)), "baselines_eeg.csv", f"sum(p_{k}<=.05)")
BS = rows("baselines_synthetic.csv")
for d in ("0.0", "0.2", "0.4"):
    for n in ("160", "640"):
        sel = [r for r in BS if r["delta"] == d and r["n"] == n]
        for k in ("lr12", "ngram4", "det2", "det3", "kl3", "persist", "mw", "cusum", "T_all", "T_adj", "comb"):
            put(f"bs{k.replace('_', '')}{d[-1]}{n}", pct(np.mean([float(r['p_' + k]) <= .05 for r in sel]), 1), "baselines_synthetic.csv", f"delta={d},n={n},p_{k}")

# Brain Collective streams
BC = rows("bc_stream_tests.csv")
for s in ("independence", "integration", "chaos", "collective"):
    x = [r for r in BC if r["stream"] == s]
    put(f"bcW{s[:3]}", pct(np.mean([float(r["p_window"]) <= .05 for r in x]), 1), "bc_stream_tests.csv", f"{s} window")
    put(f"bcR{s[:3]}", pct(np.mean([float(r["p_route"]) <= .05 for r in x]), 1), "bc_stream_tests.csv", f"{s} route")

# classification
CR = rows("class_results.csv")
def cr(f, c, s="none"):
    return pick(CR, features=f, classifier=c, selection=s)
for f in ("PC", "RO", "SA16", "PC+RO", "PC+SA16", "PC+MS", "BC", "BC+RO"):
    for cl in ("kNN", "tkNN-type", "SVM", "LDA", "LR"):
        try:
            r = cr(f, cl)
        except AssertionError:
            continue
        tag = f.replace("+", "p") + cl.replace("-type", "").replace("-", "")
        put(f"cl{tag}", pct(r["macro_f1"]), "class_results.csv", f"{f},{cl},macro_f1")
        put(f"cl{tag}lo", pct(r["f1_low"]), "class_results.csv", f"{f},{cl},f1_low"); put(f"cl{tag}hi", pct(r["f1_high"]), "class_results.csv", f"{f},{cl},f1_high")
        put(f"cl{tag}mcc", num(r["mcc"]), "class_results.csv", f"{f},{cl},mcc")
for f in ("RO", "SA16", "PC", "PC+RO"):
    r = cr(f, "kNN")
    tag = f.replace("+", "p")
    for k in ("k_occurrence_skewness", "hub_share_top1", "never_neighbour", "near_far_ratio", "effective_dimension"):
        put(f"hub{tag}{k.split('_')[0]}{k.split('_')[1][:3]}", num(r[k], 3), "class_results.csv", f"{f},kNN,{k}")
sa = [r for r in CR if r["classifier"].startswith("kNN support-aware")]
put("saF1lo", pct(min(float(r["macro_f1"]) for r in sa)), "class_results.csv", "SA-kNN min F1"); put("saF1hi", pct(max(float(r["macro_f1"]) for r in sa)), "class_results.csv", "SA-kNN max F1")
put("saSklo", num(min(float(r["k_occurrence_skewness"]) for r in sa), 2), "class_results.csv", "SA-kNN min skew"); put("saSkhi", num(max(float(r["k_occurrence_skewness"]) for r in sa), 2), "class_results.csv", "SA-kNN max skew")
put("saHublo", num(min(float(r["hub_share_top1"]) for r in sa), 3), "class_results.csv", "SA-kNN min hub share"); put("saHubhi", num(max(float(r["hub_share_top1"]) for r in sa), 3), "class_results.csv", "SA-kNN max hub share")
put("saNFlo", num(min(float(r["near_far_ratio"]) for r in sa), 3), "class_results.csv", "SA min near/far"); put("saNFhi", num(max(float(r["near_far_ratio"]) for r in sa), 3), "class_results.csv", "SA max near/far")
for fs in ("chi2", "ReliefF", "mRMR", "NCA", "INCA", "CWINCA"):
    for cl in ("kNN", "SVM"):
        for f in ("RO", "PC+SA16"):
            r = cr(f, cl, fs)
            put(f"fs{f.replace('+', 'p')}{cl}{fs}", pct(r["macro_f1"]), "class_results.csv", f"{f},{cl},{fs},macro_f1")
CC = rows("class_contrasts.csv")
for key in ("PC+RO|SVM|none", "PC+SA16|SVM|none", "PC+RO|kNN|none", "PC+SA16|kNN|none", "PC+MS|kNN|none", "PC+SA16|kNN|INCA", "PC+SA16|SVM|NCA", "PC+RO|LR|none"):
    r = pick(CC, model=key); tag = key.replace("+", "p").replace("|", "").replace("none", "")
    put(f"ct{tag}", num(100 * float(r["delta_f1"]), 2), "class_contrasts.csv", f"{key},delta_f1 (points)")
    put(f"ct{tag}lo", num(100 * float(r["low"]), 2), "class_contrasts.csv", f"{key},low"); put(f"ct{tag}hi", num(100 * float(r["high"]), 2), "class_contrasts.csv", f"{key},high")

# XAI
X = json.loads((R3 / "xai_examples.json").read_text())
e = X[0]
put("xFile", e["file"].replace("_", "\\_"), "xai_examples.json", "example 1 file")
for k in ("anchor", "first", "second"):
    put("x" + k, e[k], "xai_examples.json", f"example 1 {k}")
for k, d in (("support", 0), ("score", 3), ("z", 2), ("p_perm", 4), ("p_holm", 3), ("p_bh", 3), ("variance", 1), ("routes", 0), ("scale_sign_consistency", 2), ("preprocessing_sign_consistency", 2), ("reliability", 3), ("dep_pos", 0), ("dep_neg", 0), ("arr_pos", 0), ("arr_neg", 0)):
    put("x" + k.replace("_", ""), num(e[k], d) if d else cnt(e[k]), "xai_examples.json", f"example 1 {k}")
rv = X[6]
put("xrevscore", num(rv["score"], 3), "xai_examples.json", "reversed score"); put("xrevz", num(rv["z"], 2), "xai_examples.json", "reversed z")
pp = X[7]
put("xpersFile", pp["file"].replace("_", "\\_"), "xai_examples.json", "persistence file")
put("xpers", num(pp["persistence"], 3), "xai_examples.json", "persistence"); put("xpersnull", num(pp["persistence_null"], 3), "xai_examples.json", "persistence_null")
put("xpersCirc", num(pp["max_abs_circulation"], 3), "xai_examples.json", "max_abs_circulation")

# complexity
BS_ = rows("bench_scaling.csv")
for K in ("4", "6", "12"):
    r = pick(BS_, K=K, n="1000000")
    put(f"bnT{K}", num(r["tensor_C_s"], 3), "bench_scaling.csv", f"K={K},n=1e6,tensor_C_s")
    put(f"bnTest{K}", num(r["test_B199_s"], 2), "bench_scaling.csv", f"K={K},n=1e6,test_B199_s")
    put(f"bnRoutes{K}", cnt(r["routes"]), "bench_scaling.csv", f"K={K},n=1e6,routes")
r = pick(BS_, K="6", n="10000"); put("bnNaive", num(r["naive_python_s"], 2), "bench_scaling.csv", "K=6,n=1e4,naive"); put("bnC1e4", sci(float(r["tensor_C_s"])), "bench_scaling.csv", "K=6,n=1e4,C")
O = rows("bench_octave.csv")
put("bnOct", num(pick(O, n="100000")["octave_tensor_s"], 2), "bench_octave.csv", "n=1e5 octave"); put("bnC1e5", num(pick(BS_, K="6", n="100000")["tensor_C_s"], 4), "bench_scaling.csv", "K=6,n=1e5,C")
M = rows("bench_misc.csv")
put("bnB9999", num(pick(M, item="permutations", value="9999")["seconds"], 2), "bench_misc.csv", "B=9999")
hw = json.loads((R3 / "bench_hardware.json").read_text())
put("hwCPU", hw["cpu"][1].split(":")[1].strip() if len(hw["cpu"]) > 1 else "", "bench_hardware.json", "cpu")

# original archive numbers retained
P1 = rows("power_summary.csv", R1)
r = pick(P1, process="main", delta="0.2", n="640", order="1", test="combined_bonferroni")
put("pwB640", pct(r["rate"]), "results/power_summary.csv", "main,0.2,640,order1,combined")
inv = rows("inventory.csv", R1)
put("nSeg", cnt(len(inv)), "results/inventory.csv", "rows")
MC = rows("motif_comparator_summary.csv", R1)
put("pwRet", pct(pick(MC, delta="0.2", n="640", order="2", test="return_combined")["rate"], 1), "results/motif_comparator_summary.csv", "0.2,640,order2,return_combined")
put("pwMot", pct(pick(MC, delta="0.2", n="640", order="2", test="motif_combined")["rate"], 1), "results/motif_comparator_summary.csv", "0.2,640,order2,motif_combined")
(OUT / "numbers.json").write_text(json.dumps(N, indent=0))
with open(OUT / "NUMBER_TRACE.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["key", "value", "source", "selector"]); w.writeheader(); w.writerows(TR)
print(len(N), "numbers")
