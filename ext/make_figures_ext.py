#!/usr/bin/env python3
"""Extension figures drawn only from results_ext / results_engine files (PDF and 600-dpi PNG in figures_main/).
fig5_scale, fig6_eeg, fig7_cert, fig8_class.  Usage: python3 -I ext/make_figures_ext.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
import make_figures_main as mf  # noqa: E402  (style, colours, save)
plt = mf.plt
R4, R3 = ROOT / "results_ext", ROOT / "results_engine"
C = [mf.NAVY, mf.TEAL, mf.ORANGE, mf.GOLD, mf.RED, mf.MUTED]


def wil(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig5():
    a = pd.read_csv(R4 / "scale_asep_summary.csv"); i = pd.read_csv(R4 / "scale_ising_summary.csv")
    it = pd.read_csv(R4 / "scale_ising_trials.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(width_ratios=[1.2, 1.2, 0.8]))
    for k, L in enumerate((6, 12, 24, 48)):
        d = a[(a.L == L) & (a.window == 3) & (a.every_sweeps == 1)].sort_values("p")
        x = d.mean_sigma_exact.values + 0.02 * (k - 1.5)
        ax[0].errorbar(x, 100 * d.rej_comb, yerr=[100 * (d.rej_comb - d.lo_comb), 100 * (d.hi_comb - d.rej_comb)], fmt="o-", ms=3, lw=1, capsize=1.5, color=C[k], label=f"L = {L}")
    ax[0].axhline(5, ls="--", lw=0.7, color=mf.MUTED); ax[0].set_xlabel("Exact entropy production (nats per attempt)"); ax[0].set_ylabel("Combined rejection (%)")
    ax[0].set_ylim(0, 20); ax[0].legend(ncol=2, loc="upper right"); ax[0].set_title("a  Exclusion rings, 3-site window", loc="left")
    for k, L in enumerate((8, 16, 24, 32)):
        for s, ls in ((1, "-"), (4, ":")):
            d = i[(i.L == L) & (i.every_sweeps == s) & (i.temperature > 2.1)].sort_values("temperature")
            ax[1].plot(d.temperature, 100 * d.rej_comb, ls, marker="o", ms=2.5, lw=1, color=C[k], label=f"L = {L}" if s == 1 else None)
    ax[1].axvline(2.269, ls="--", lw=0.7, color=mf.MUTED); ax[1].axhline(5, ls="--", lw=0.7, color=mf.MUTED)
    ax[1].set_xlabel("Temperature (J/k$_B$)"); ax[1].set_ylabel("Combined rejection (%)"); ax[1].legend(loc="upper right")
    ax[1].set_title("b  Kinetic Ising (solid: 1, dotted: 4 sweeps)", loc="left")
    d = it[(it.temperature == 2.27) & (it.every_sweeps == 4)]
    Ls = np.array(sorted(d.L.unique())); m = np.array([d[d.L == L].abs_m.mean() for L in Ls]); se = np.array([d[d.L == L].abs_m.std() / np.sqrt((d.L == L).sum()) for L in Ls])
    ax[2].errorbar(Ls, m, yerr=1.96 * se, fmt="o", color=mf.NAVY, ms=3, capsize=2)
    ax[2].plot(Ls, m[0] * (Ls / Ls[0]) ** (-1 / 8), "--", color=mf.ORANGE, lw=1, label="slope $-1/8$")
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xticks(Ls); ax[2].set_xticklabels([str(x) for x in Ls]); ax[2].minorticks_off()
    yt = [0.65, 0.70, 0.75]; ax[2].set_yticks(yt); ax[2].set_yticklabels([f"{v:.2f}" for v in yt])
    ax[2].set_xlabel("Lattice side L"); ax[2].set_ylabel(r"$\langle|m|\rangle$ at T = 2.27"); ax[2].legend(); ax[2].set_title("c  Magnetization", loc="left")
    fig.tight_layout(); mf.save(fig, "fig5_scale")


def fig6():
    s = pd.read_csv(R4 / "segment_tests.csv"); ln = pd.read_csv(R4 / "length_tests.csv"); ms = pd.read_csv(R3 / "ms_tests.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    arch = ms[(ms.family == "scale") & (ms.offset == 0) & (ms.method == "circular") & (ms["rule"] == "dominant") & ms.hop.isin([2, 4, 8])]
    for k, (name, d, col) in enumerate((("Artifact archive", arch.assign(rej=arch.p_comb <= .05), "hop"), ("STEW", s[s.dataset == "STEW"].assign(rej=lambda x: x.p_comb <= .05), "hop"),
                                         ("MAT", s[s.dataset == "MAT"].assign(rej=lambda x: x.p_comb <= .05), "hop"))):
        g = d.groupby(col).rej.agg(["sum", "count"]).reset_index()
        lo, hi = zip(*[wil(a_, b_) for a_, b_ in zip(g["sum"], g["count"])])
        r = g["sum"] / g["count"]
        ax[0].errorbar(g[col] * (1 + 0.04 * (k - 1)), 100 * r, yerr=[100 * (r - np.array(lo)), 100 * (np.array(hi) - r)], fmt="o-", ms=3, lw=1, capsize=2, color=C[k], label=name)
    ax[0].set_xscale("log", base=2); ax[0].set_xticks([2, 4, 8]); ax[0].set_xticklabels(["2 (15.6 ms)", "4 (31.3 ms)", "8 (62.5 ms)"])
    ax[0].axhline(5, ls="--", lw=0.7, color=mf.MUTED); ax[0].set_xlabel("Block length (samples)"); ax[0].set_ylabel("Alpha-band rejection (%)"); ax[0].legend(); ax[0].set_title("a  Scale dependence in three archives", loc="left")
    ax2 = ax[1].twinx()
    for k, ds in enumerate(("STEW", "MAT")):
        d = ln[ln.dataset == ds].assign(rej=lambda x: x.p_comb <= .05)
        g = d.groupby("seconds").agg(k=("rej", "sum"), n=("rej", "count"), deg=("degenerate", "mean")).reset_index()
        lo, hi = zip(*[wil(a_, b_) for a_, b_ in zip(g.k, g.n)]); r = g.k / g.n
        ax[1].errorbar(g.seconds, 100 * r, yerr=[100 * (r - np.array(lo)), 100 * (np.array(hi) - r)], fmt="o-", ms=3, lw=1, capsize=2, color=C[k + 1], label=f"{ds} rejection")
        ax2.plot(g.seconds, 100 * g.deg, "s:", ms=2.5, lw=0.8, color=C[k + 1], alpha=0.7, label=f"{ds} degenerate")
    ax[1].set_xscale("log"); ax[1].set_xticks([1, 5, 10, 15, 30, 60]); ax[1].set_xticklabels(["1", "5", "10", "15", "30", "60"]); ax[1].minorticks_off()
    ax[1].set_xlabel("Recording length (s)"); ax[1].set_ylabel("Rejection (%)"); ax2.set_ylabel("Degenerate ensembles (%)", color=mf.MUTED)
    ax2.spines["right"].set_visible(True); h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="upper center", fontsize=6.5); ax[1].set_title("b  Recording length (alpha, h = 4)", loc="left")
    fig.tight_layout(); mf.save(fig, "fig6_eeg")


def fig7():
    cs = pd.read_csv(R4 / "certificates_summary.csv"); rc = pd.read_csv(R4 / "replication_cells.csv")
    ce = pd.read_csv(R4 / "certificates.csv")
    # four-check certificate (statistical, support, reversal, perturbation); greedy depth shown separately
    ce["four"] = (ce.p_holm <= 0.05) & (ce.weight >= 0.5) & ce.reversal_exact & (ce.loo_keep >= 0.9) & (ce.noise_keep >= 0.8)
    four = ce.groupby("dataset").four.mean()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    cols = ["statistical", "support", "reversal", "perturbation", "all_four", "counterfactual", "replication"]
    lab = ["Statis-\ntical", "Support", "Reversal", "Pertur-\nbation", "All four\nchecks", "Greedy\ndepth \u2265 3", "Replica-\ntion"]
    w = 0.26
    for k, ds in enumerate(("STEW", "MAT", "Artifact")):
        r = cs[cs.dataset == ds].iloc[0].copy(); r["all_four"] = four[ds]
        vals = [100 * r[c] if pd.notna(r[c]) else np.nan for c in cols]
        ax[0].bar(np.arange(len(cols)) + (k - 1) * w, vals, w, color=C[k], label=f"{ds} (n = {int(r.relations)})")
        v = vals[-1]
        ax[0].text(len(cols) - 1 + (k - 1) * w, 2, "n/a" if np.isnan(v) else f"{v:.0f}", ha="center", va="bottom", fontsize=6, color=C[k], rotation=90)
    ax[0].set_xticks(range(len(cols))); ax[0].set_xticklabels(lab, fontsize=6.5); ax[0].set_ylabel("Relations passing (%)"); ax[0].set_ylim(0, 122); ax[0].set_yticks([0, 20, 40, 60, 80, 100])
    ax[0].legend(fontsize=6, ncol=3, loc="upper left", frameon=False, handlelength=1, columnspacing=0.8)
    ax[0].set_title("a  Certificates of the strongest relation", loc="left")
    names = {"label 0": "code 0", "label 1": "code 1", "high - low (paired)": "code 1 \u2212 code 0 (paired)"}
    for k, (ds, ct) in enumerate((("STEW", "label 0"), ("STEW", "label 1"), ("STEW", "high - low (paired)"), ("MAT", "label 0"), ("MAT", "label 1"))):
        d = rc[(rc.dataset == ds) & (rc.contrast == ct)]
        p = np.sort(d.p_signflip.values)
        ax[1].plot(np.arange(1, len(p) + 1), -np.log10(p), ".", ms=3, color=C[k], label=f"{ds} {names[ct]}")
    ax[1].axhline(-np.log10(0.05 / 60), ls="--", lw=0.7, color=mf.RED); ax[1].set_xlabel("Cell rank"); ax[1].set_ylabel(r"$-\log_{10}$ sign-flip p")
    ax[1].legend(fontsize=6); ax[1].set_title("b  Cross-participant replication", loc="left")
    fig.tight_layout(); mf.save(fig, "fig7_cert")


def fig8():
    cr = pd.read_csv(R4 / "class_results.csv")
    bl = R4 / "baseline_results.csv"
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
    sets = ["PC", "RO", "SA", "PC+RO", "PC+SA"]; clfs = ["kNN", "SVM", "LDA", "LR"]
    x0 = 0
    for ds in ("STEW", "MAT"):
        for k, fs in enumerate(sets):
            d = cr[(cr.dataset == ds) & (cr.features == fs)].set_index("classifier").loc[clfs]
            xs = x0 + k + np.linspace(-0.3, 0.3, len(clfs))
            for j, c in enumerate(clfs):
                ax[0].errorbar(xs[j], 100 * d.loc[c, "balanced_accuracy"], yerr=[[100 * (d.loc[c, "balanced_accuracy"] - d.loc[c, "bacc_low"])], [100 * (d.loc[c, "bacc_high"] - d.loc[c, "balanced_accuracy"])]],
                               fmt="o", ms=2.5, capsize=1.2, lw=0.8, color=C[j], label=c if (ds == "STEW" and k == 0) else None)
        ax[0].text(x0 + 2, 105, ds, ha="center", fontsize=8, weight="bold")
        x0 += len(sets) + 1
    ax[0].set_xticks([k for k in range(len(sets))] + [len(sets) + 1 + k for k in range(len(sets))]); ax[0].set_xticklabels(sets * 2, rotation=45, fontsize=6.5)
    ax[0].axhline(50, ls="--", lw=0.7, color=mf.MUTED); ax[0].set_ylim(25, 112); ax[0].set_ylabel("Balanced accuracy (%)"); ax[0].legend(ncol=4, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    ax[0].set_title("a  Subject-wise nested LOSO", loc="left")
    if bl.exists():
        b = pd.read_csv(bl); b = b[b.classifier == "SVM"]
        b["window_s"] = b.window_s.astype(str)
        rows = [(ds, L, fs) for ds in ("STEW", "MAT") for L, fss in (("5", ["PC", "RO", "biomarkerpat"]), ("5sub3", ["RO", "CodonPat"]), ("15", ["RO", "BioTWavePat"])) for fs in fss]
        for k, (ds, L, fs) in enumerate(rows):
            r = b[(b.dataset == ds) & (b.window_s == L) & (b.features == fs)].iloc[0]
            col = mf.TEAL if fs == "RO" else (mf.NAVY if fs == "PC" else mf.ORANGE)
            ax[1].errorbar(k, 100 * r.balanced_accuracy, yerr=[[100 * (r.balanced_accuracy - r.low)], [100 * (r.high - r.balanced_accuracy)]], fmt="o", ms=3, capsize=1.5, color=col)
        ax[1].set_xticks(range(len(rows))); ax[1].set_xticklabels([f"{ds} {fs} ({L.replace('sub3', ' s, 1/3')}{'' if 'sub' in L else ' s'})" for ds, L, fs in rows], rotation=60, ha="right", fontsize=6)
        ax[1].axhline(50, ls="--", lw=0.7, color=mf.MUTED); ax[1].set_ylabel("Balanced accuracy (%), SVM")
    else:
        ax[1].text(0.5, 0.5, "baseline results pending", ha="center", transform=ax[1].transAxes)
    ax[1].set_title("b  Original extractors, matched windows", loc="left")
    fig.tight_layout(); mf.save(fig, "fig8_class")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["fig5", "fig6", "fig7", "fig8"]:
        globals()[f]()
