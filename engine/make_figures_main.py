"""Figures for the manuscript, drawn only from result files.  PDF (vector) and 600-dpi PNG."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
R3, R1 = ROOT / "results_engine", ROOT / "results"
FIG = ROOT / "figures_main"
FIG.mkdir(exist_ok=True)
NAVY, TEAL, ORANGE, MUTED, RED, GOLD = "#192e43", "#167a78", "#c46032", "#6c7582", "#a23b3b", "#b08a2e"
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 9, "axes.labelcolor": NAVY, "axes.edgecolor": "#8c969e",
                     "text.color": NAVY, "legend.frameon": False, "legend.fontsize": 7.5, "xtick.color": NAVY, "ytick.color": NAVY,
                     "pdf.fonttype": 42, "savefig.facecolor": "white", "mathtext.fontset": "stix"})


def read(name, d=R3):
    with open(d / name) as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def box(ax, x, y, s, fc, w=0.042, h=0.16, fs=8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.004", fc=fc, ec="none"))
    ax.text(x, y, s, ha="center", va="center", fontsize=fs)


def fig1_framework():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    word = "BACAADBAACDAB"
    col = {"A": "#e6eaee", "B": "#cfe9e5", "C": "#f5ddcf", "D": "#e3dcf0"}
    xs = np.linspace(0.08, 0.92, len(word))
    ax.text(0.0, 0.93, "a", weight="bold", fontsize=10)
    ax.text(0.04, 0.93, "Raw word, anchor A, complete routes with departure (+) and arrival (−) marks (± when they coincide)", fontsize=8.5)
    for x, c in zip(xs, word):
        box(ax, x, 0.80, c, col[c])
    pos = [i for i, c in enumerate(word) if c == "A"]
    for l, r in zip(pos[:-1], pos[1:]):
        if r - l > 1:
            x0, x1 = xs[l + 1], xs[r - 1]
            ax.annotate("", (x1 + 0.02, 0.69), (x0 - 0.02, 0.69), arrowprops=dict(arrowstyle="-", color=TEAL, lw=1.4))
            if x0 == x1:
                ax.text(x0, 0.63, "±", ha="center", color=NAVY, fontsize=9)
            else:
                ax.text(x0, 0.63, "+", ha="center", color=TEAL, fontsize=9); ax.text(x1, 0.63, "−", ha="center", color=ORANGE, fontsize=9)
    ax.text(xs[0], 0.63, "incomplete", ha="center", fontsize=6.5, color=MUTED)
    ax.text(xs[-1], 0.63, "incomplete", ha="center", fontsize=6.5, color=MUTED)
    ax.text(0.5 * (xs[3] + xs[4]), 0.63, "empty", ha="center", fontsize=6.5, color=MUTED)
    ax.text(0.0, 0.50, "b", weight="bold", fontsize=10)
    ax.text(0.04, 0.50, "Order-1 ensemble: complete blocks between anchor visits are permuted; transitions are kept", fontsize=8.5)
    blocks = ["CA", "A", "DBA", "A", "CDA"]
    x = 0.10
    for b in blocks:
        w = 0.035 * len(b) + 0.02
        ax.add_patch(FancyBboxPatch((x, 0.33), w, 0.1, boxstyle="round,pad=0.004", fc="#f2f4f6", ec=TEAL, lw=1))
        ax.text(x + w / 2, 0.38, b, ha="center", va="center", fontsize=8)
        x += w + 0.03
    ax.text(x + 0.005, 0.38, "uniform block order; prefix BA and suffix B fixed", fontsize=7.5, va="center")
    ax.text(0.0, 0.20, "c", weight="bold", fontsize=10)
    ax.text(0.04, 0.20, "Separation: equal 1- to (q+1)-gram histograms and end contexts, opposite return order", fontsize=8.5)
    ax.text(0.10, 0.07, r"$x=A^qBA^qCA^q$:  $R^*_A(B,C)=+1$", fontsize=9)
    ax.text(0.55, 0.07, r"$y=A^qCA^qBA^q$:  $R^*_A(B,C)=-1$", fontsize=9)
    save(fig, "fig1_framework")


def fig2_theory():
    C = read("theoryC_asymptotics.csv")
    Fv = read("theoryF_vs_simulation.csv")
    B = read("theoryB_rank.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), layout="constrained")
    a = axs[0]
    for kind, colr, lab in (("pair_nondegenerate", TEAL, "single pair"), ("cyclic_unbalanced", GOLD, "cyclic, unequal counts"), ("cyclic_degenerate", RED, "cyclic, equal counts")):
        rr = [r for r in C if r["kernel"] == kind]
        a.plot([int(r["m"]) for r in rr], [float(r["excess_kurtosis"]) for r in rr], "o-", color=colr, label=lab, ms=3.5)
    a.axhline(0, color=MUTED, ls="--", lw=.8)
    a.set(xscale="log", xlabel="Routes m", ylabel="Excess kurtosis of standardized D", title="a  Normal limit and degeneracy")
    a.legend(loc="center right")
    b = axs[1]
    for n, colr in (("160", TEAL), ("320", GOLD), ("640", ORANGE)):
        rr = [r for r in Fv if r["n_symbols"] == n]
        d = [float(r["delta"]) for r in rr]
        b.errorbar(d, [100 * float(r["simulated"]) for r in rr],
                   yerr=[[100 * (float(r["simulated"]) - float(r["wilson_low"])) for r in rr], [100 * (float(r["wilson_high"]) - float(r["simulated"])) for r in rr]],
                   fmt="o", color=colr, ms=3.5, capsize=2, label=f"{n} symbols")
        b.plot(d, [100 * float(r["gaussian_approx"]) for r in rr], "-", color=colr, lw=1)
    b.set(xlabel=r"Effect $\delta$", ylabel="Adjacent rejection (%)", title="b  Gaussian approximation vs simulation")
    b.legend(loc="lower right")
    c = axs[2]
    sp = np.array([int(r["supported_pairs"]) for r in B]); rk = np.array([int(r["rank_cov"]) for r in B]); rj = np.array([int(r["rank_joint"]) for r in B])
    c.scatter(sp, rk, s=8, color=TEAL, label="all-pairs block", alpha=.7)
    c.scatter(sp, rj, s=8, color=ORANGE, label="joint (all-pairs + adjacent)", alpha=.5, marker="x")
    mx = max(sp.max(), 1)
    c.plot([0, mx], [0, mx], "--", color=MUTED, lw=.8); c.plot([0, mx], [0, 2 * mx], ":", color=MUTED, lw=.8)
    c.set(xlabel="Supported mark pairs", ylabel="Covariance rank", title="c  Rank of the null covariance")
    c.legend(loc="upper left")
    save(fig, "fig2_theory")


def fig3_multimark():
    S = read("multimark_summary.csv")
    scen = ["null", "current_0.2", "current_0.4", "persistence", "trend", "rare", "corrupted", "regime_reversal", "departure_only", "arrival_only", "lag2", "singular"]
    lab = ["null", "current 0.2", "current 0.4", "persistence", "trend", "rare mark", "corrupted", "regime reversal", "departure only", "arrival only", "lag-2", "singular"]
    tests = ["all", "adj", "comb", "joint", "ridge", "maxz", "npc", "adapt", "dep", "arr"]
    tl = ["All", "Adj.", "Bonf.", "Joint", "Ridge", "Max-Z", "NPC", "Adapt.", "Dep.", "Arr."]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
    for ax, k in zip(axs, ("4", "12")):
        M = np.array([[100 * float(next(r for r in S if r["alphabet"] == k and r["routes"] == "160" and r["scenario"] == s)[f"rej_{t}"]) for t in tests] for s in scen])
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if M[i, j] > 60 else NAVY)
        ax.set_xticks(range(len(tests)), tl, rotation=60, fontsize=7); ax.set_yticks(range(len(scen)), lab, fontsize=7)
        ax.set_title(f"{'a' if k == '4' else 'b'}  {k} marks, 160 routes")
    fig.colorbar(im, ax=axs, shrink=.8, label="Rejection (%)")
    save(fig, "fig3_multimark")


def fig4_physics():
    A = read("physics_asep_summary.csv"); I = read("physics_ising_summary.csv"); Bw = read("physics_brownian_summary.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), layout="constrained")
    a = axs[0]
    for enc, mk in (("full", "o"), ("coarse", "s")):
        rr = sorted([r for r in A if r["encoding"] == enc], key=lambda r: float(r["p"]))
        sg = [float(r["mean_sigma_exact"]) for r in rr]
        a.errorbar(sg, [100 * float(r["rej_comb"]) for r in rr], yerr=[[100 * (float(r["rej_comb"]) - float(r["lo_comb"])) for r in rr], [100 * (float(r["hi_comb"]) - float(r["rej_comb"])) for r in rr]],
                   fmt=mk + "-", color=TEAL, ms=3.5, capsize=2, label=f"return order, {enc}")
    a2 = a.twinx(); a2.spines["right"].set_visible(True)
    for enc, mk in (("full", "o"), ("coarse", "s")):
        rr = sorted([r for r in A if r["encoding"] == enc], key=lambda r: float(r["p"]))
        a2.plot([float(r["mean_sigma_exact"]) for r in rr], [float(r["mean_kl2"]) for r in rr], mk + "--", color=ORANGE, ms=3.5)
    a2.plot([0, 2.2], [0, 2.2], ":", color=ORANGE, lw=.7); a2.set_ylabel("Bigram KL estimate (nats)", color=ORANGE)
    a.axhline(5, color=MUTED, ls=":", lw=.8)
    a.set(xlabel=r"Exact $\sigma$ (nats per attempt)", ylabel="Combined rejection (%)", title="a  Driven exclusion (ASEP)", ylim=(0, 30))
    a.legend(fontsize=6, loc="upper left")
    b = axs[1]
    rr = sorted(I, key=lambda r: float(r["temperature"]))
    T_ = [float(r["temperature"]) for r in rr]
    for k, colr, lab in (("all", TEAL, "all-pairs"), ("adj", ORANGE, "adjacent"), ("_ordinal", MUTED, "ordinal (phase surr.)")):
        b.plot(T_, [100 * float(r[f"rej_{k}"]) for r in rr], "o-", color=colr, ms=3.5, label=lab)
    b2 = b.twinx(); b2.plot(T_, [float(r["mean_persistence"]) - float(r["mean_persistence_null"]) if r["mean_persistence"] != "nan" else np.nan for r in rr], "s:", color=GOLD, ms=3)
    b2.set_ylabel("Persistence excess", color=GOLD); b2.spines["right"].set_visible(True)
    b.axvline(2.269, color=MUTED, ls="--", lw=.8); b.axhline(5, color=MUTED, ls=":", lw=.8)
    b.set(xlabel="Temperature T", ylabel="Rejection (%)", title=r"b  Kinetic Ising, $\sigma=0$"); b.legend(fontsize=6, loc="upper left")
    c = axs[2]
    rr = sorted(Bw, key=lambda r: float(r["force"]))
    sg = [float(r["mean_sigma_rate"]) for r in rr]
    for k, colr, lab in (("comb", TEAL, "return order"), ("_ordinal", MUTED, "ordinal"), ("_hvg", GOLD, "visibility graph")):
        c.plot(sg, [100 * float(r[f"rej_{k}"]) for r in rr], "o-", color=colr, ms=3.5, label=lab)
    c3 = c.twinx(); c3.plot(sg, [float(r["mean_kl2"]) for r in rr], "s--", color=ORANGE, ms=3); c3.set_ylabel("Bigram KL (nats)", color=ORANGE); c3.spines["right"].set_visible(True)
    c.axhline(5, color=MUTED, ls=":", lw=.8)
    c.set(xlabel=r"$\sigma = F\langle v\rangle/T$", ylabel="Rejection (%)", title="c  Driven Brownian particle"); c.legend(fontsize=6, loc="upper left")
    save(fig, "fig4_physics")


def fig5_multiscale():
    Cs = read("ms_condition_summary.csv"); Cat = read("ms_categories.csv"); Pw = read("ms_pairwise.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained", gridspec_kw=dict(width_ratios=[1.3, 1, 1.1]))
    a = axs[0]
    sc = [r for r in Cs if r["family"] == "scale" and int(r["offset"]) == 0]
    a.plot([int(r["hop"]) for r in sc], [100 * float(r["rate"]) for r in sc], "o-", color=NAVY, label="circular, dominant")
    for meth, colr in (("reflect", TEAL), ("butterworth", ORANGE), ("fir", GOLD)):
        rr = [r for r in Cs if r["method"] == meth]
        a.plot([int(r["hop"]) for r in rr], [100 * float(r["rate"]) for r in rr], "s--", color=colr, ms=3, label=meth)
    rr = [r for r in Cs if r["rule"] == "relative"]
    a.plot([int(r["hop"]) for r in rr], [100 * float(r["rate"]) for r in rr], "^:", color=RED, ms=3, label="relative energy")
    a.axhline(5, color=MUTED, ls=":", lw=.8)
    a.set(xscale="log", xlabel="Block length (samples)", ylabel="Alpha rejection (%)", title="a  Scale and preprocessing")
    a.set_xticks([2, 4, 8, 16, 32, 64], [2, 4, 8, 16, 32, 64]); a.legend(fontsize=6)
    b = axs[1]
    names = [r["category"] for r in Cat]; vals = [100 * float(r["fraction"]) for r in Cat]
    b.barh(range(len(names)), vals, color=[MUTED, ORANGE, GOLD, "#9fb4c2", TEAL])
    for i, v in enumerate(vals):
        b.text(v + 1, i, f"{v:.2f}%", va="center", fontsize=7)
    b.set_yticks(range(len(names)), [n.replace("preprocessing-", "preproc.-") for n in names], fontsize=7)
    b.set(xlabel="Anchor-pair cells (%)", title="b  Cross-scale categories", xlim=(0, 62))
    c = axs[2]
    keys = ["scale|2|0|circular|dominant", "scale|4|0|circular|dominant", "scale|8|0|circular|dominant", "scale|4|2|circular|dominant",
            "filter|4|0|reflect|dominant", "filter|4|0|butterworth|dominant", "filter|4|0|fir|dominant", "symbol|4|0|circular|relative"]
    lab = ["h2", "h4", "h8", "h4 off.", "refl.", "Butt.", "FIR", "rel."]
    M = np.eye(len(keys))
    for r in Pw:
        if r["cond1"] in keys and r["cond2"] in keys:
            i, j = keys.index(r["cond1"]), keys.index(r["cond2"]); M[i, j] = M[j, i] = float(r["jaccard"])
    im = c.imshow(M, cmap="Blues", vmin=0, vmax=1)
    c.set_xticks(range(len(keys)), lab, rotation=60, fontsize=6.5); c.set_yticks(range(len(keys)), lab, fontsize=6.5)
    for i in range(len(keys)):
        for j in range(len(keys)):
            c.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if M[i, j] > .6 else NAVY)
    c.set_title("c  Jaccard of rejection sets")
    save(fig, "fig5_multiscale")


def fig6_support():
    Rr = read("class_results.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), layout="constrained")
    a = axs[0]
    sel = [r for r in Rr if r["classifier"].startswith("kNN") and r["selection"] == "none" and r.get("k_occurrence_skewness") not in (None, "", "nan")]
    names = [r["features"] + (" (" + r["classifier"].replace("kNN support-aware ", "SA-") + ")" if "support" in r["classifier"] else "") for r in sel]
    sk = [float(r["k_occurrence_skewness"]) for r in sel]
    order = np.argsort(sk)
    a.barh(range(len(sel)), [sk[i] for i in order], color=[TEAL if "SA-" in names[i] and "lambda" in names[i] else NAVY for i in order])
    a.set_yticks(range(len(sel)), [names[i] for i in order], fontsize=5.5)
    a.set(xlabel=r"Skewness of 5-occurrence $N_5$", title="a  Hubness of the neighbour graph")
    b = axs[1]
    pick = [r for r in Rr if r["selection"] == "none" and r["classifier"] in ("kNN", "SVM", "LR", "LDA", "tkNN-type") and r["features"] in ("PC", "PC+RO", "PC+SA16", "PC+MS")]
    clfs = ["kNN", "tkNN-type", "SVM", "LDA", "LR"]; fs = ["PC", "PC+RO", "PC+SA16", "PC+MS"]
    for k, f in enumerate(fs):
        for j, c_ in enumerate(clfs):
            r = next((x for x in pick if x["features"] == f and x["classifier"] == c_), None)
            if r is None:
                continue
            v, lo, hi = 100 * float(r["macro_f1"]), 100 * float(r["f1_low"]), 100 * float(r["f1_high"])
            b.errorbar(j + (k - 1.5) * 0.18, v, yerr=[[v - lo], [hi - v]], fmt="o", ms=3, capsize=1.5, color=[NAVY, ORANGE, TEAL, GOLD][k], label=f if j == 0 else None)
    b.set_xticks(range(len(clfs)), clfs, fontsize=7); b.set(ylabel="Macro-F1 (%)", title="b  Grouped classification (7 groups)")
    b.legend(fontsize=5.5, ncols=4, loc="upper left"); b.set_ylim(28, 68)
    save(fig, "fig6_support")


def fig7_xai():
    E = json.loads((R3 / "xai_examples.json").read_text())
    Rt = read("xai_example_routes.csv")
    ex = E[0]
    rr = [r for r in Rt if r["file"] == ex["file"] and r["anchor"] == ex["anchor"]]
    # keep only the forward example: the first block of route numbers (route 1 restarts a new example)
    cut = next((k for k in range(1, len(rr)) if int(rr[k]["route"]) == 1), len(rr))
    rr = rr[:cut]
    assert len(rr) == int(ex["routes"]), (len(rr), ex["routes"])
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.4), layout="constrained", gridspec_kw=dict(height_ratios=[1, 1.6]))
    a = axs[0]
    for k, r in enumerate(rr):
        s0, s1 = int(r["start_sample"]), int(r["end_sample"])
        a.add_patch(plt.Rectangle((s0, 0.1), s1 - s0 + 1, 0.8, color="#e8eef2"))
        for mark, x_, colr in ((r["departure"], s0, TEAL), (r["arrival"], s1, ORANGE)):
            if mark == ex["first"]:
                a.plot([x_, x_], [0.1, 0.9], color=TEAL if colr == TEAL else "#7cc3bd", lw=1.1)
            elif mark == ex["second"]:
                a.plot([x_, x_], [0.1, 0.9], color=ORANGE if colr == ORANGE else "#e9b08f", lw=1.1)
    a.set(xlim=(0, 640), ylim=(0, 1.15), yticks=[], xlabel="Raw sample index (128 Hz)",
          title=f"(a) {ex['file']}, alpha, anchor {ex['anchor']}: {len(rr)} complete routes (grey); lines mark {ex['first']} (teal) and {ex['second']} (orange); dark = departure, light = arrival")
    b = axs[1]
    b.set_axis_off()
    cols = ["type", "anchor", "first", "second", "support", "score", "z", "p_holm", "category"]
    head = ["Example", "Anchor", "i", "j", "Support", "R*", "Z", "Holm p", "Category"]
    cells = []
    for e in E:
        row = []
        for c in cols:
            v = e.get(c, "")
            if isinstance(v, float):
                v = "–" if np.isnan(v) else (f"{v:.3f}" if c in ("score", "z", "p_holm") else f"{v:.0f}")
            row.append(str(v)[:48].replace("-", "\u2212") if c in ("score", "z") else str(v)[:48])
        cells.append(row)
    t = b.table(cellText=cells, colLabels=head, loc="center", cellLoc="center", colWidths=[.3, .07, .05, .05, .08, .08, .08, .08, .19])
    t.auto_set_font_size(False); t.set_fontsize(6.5); t.scale(1, 1.25)
    b.set_title("(b) Eight predefined explanation types (first clean segment meeting each rule)")
    save(fig, "fig7_xai")


def fig8_complexity():
    S = read("bench_scaling.csv"); O = read("bench_octave.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), layout="constrained")
    a = axs[0]
    for K, colr in (("4", TEAL), ("6", NAVY), ("12", ORANGE)):
        rr = [r for r in S if r["K"] == K]
        n = [int(r["n"]) for r in rr]
        a.plot(n, [float(r["tensor_C_s"]) for r in rr], "o-", color=colr, ms=3, label=f"C tensor, K={K}")
        a.plot(n, [float(r["test_B199_s"]) for r in rr], "s--", color=colr, ms=3, label=f"test B=199, K={K}")
        nv = [(int(r["n"]), float(r["naive_python_s"])) for r in rr if r["naive_python_s"] not in ("nan", "")]
        if nv:
            a.plot(*zip(*nv), "x:", color=colr, ms=4)
    a.plot([int(r["n"]) for r in O], [float(r["octave_tensor_s"]) for r in O], "d-", color=GOLD, ms=3, label="Octave tensor, K=6")
    a.set(xscale="log", yscale="log", xlabel="Trajectory length n", ylabel="Seconds", title="a  Measured run time")
    a.legend(fontsize=5.5, ncols=2)
    b = axs[1]
    M = read("bench_misc.csv")
    rr = [r for r in M if r["item"] == "permutations"]
    b.plot([int(r["value"]) for r in rr], [float(r["seconds"]) for r in rr], "o-", color=NAVY)
    b.set(xscale="log", yscale="log", xlabel="Permutations B", ylabel="Seconds (n = 10,000, K = 6)", title="b  Cost of the permutation test")
    save(fig, "fig8_complexity")


if __name__ == "__main__":
    for f in (fig1_framework, fig2_theory, fig3_multimark, fig4_physics, fig5_multiscale, fig6_support, fig7_xai, fig8_complexity):
        try:
            f(); print("ok", f.__name__)
        except Exception as e:
            print("FAILED", f.__name__, repr(e))
