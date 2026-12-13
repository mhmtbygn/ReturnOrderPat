"""Figures for the additional analyses (vector PDF + 600-dpi PNG), read from saved CSV/JSON.

fig5_power        rejection vs effect delta (three lengths; combined, adjacent, all-pairs)
                  with Wilson 95% intervals, entropy-production axis, and power vs sigma.
fig6_eeg_scale    alpha rejection by block length and the word properties that co-move.
fig7_xai_trace    route timeline of the FL anchor in the illustration record with raw
                  sample indices and the FR/OL marks behind R*_FL(FR, OL).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
NAVY, TEAL, ORANGE, MUTED = "#192e43", "#167a78", "#c46032", "#6c7582"
LENGTH_COLORS = {160: "#9cc9c6", 320: "#3f9c97", 640: "#0e5452"}
REGION_COLORS = {"FL": "#c46032", "FR": "#167a78", "TL": "#8e6bb0", "TR": "#d4a72c", "OL": "#2f5d9e", "OR": "#9ca7af"}


def serif_family():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"):
        if name in names:
            return name
    return "serif"


plt.rcParams.update({"font.family": serif_family(), "mathtext.fontset": "stix", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 8.5,
                     "axes.labelcolor": NAVY, "axes.edgecolor": "#9ca7af", "text.color": NAVY,
                     "legend.frameon": False, "xtick.color": NAVY, "ytick.color": NAVY, "pdf.fonttype": 42})


def read(results, name):
    with (results/name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, figures, name):
    fig.savefig(figures/f"{name}.pdf", bbox_inches="tight", pad_inches=.06)
    fig.savefig(figures/f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def power(results, figures):
    rows = read(results, "power_summary.csv")
    main = [r for r in rows if r["process"] == "main"]
    ctrl = [r for r in rows if r["process"] == "persistent_reversible"]
    deltas = sorted({float(r["delta"]) for r in main})
    sigma = {float(r["delta"]): float(r["sigma_mark"]) for r in main}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.35), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.05]))
    tests = (("combined_bonferroni", "a   Combined test"), ("adjacent_alone", "b   Adjacent pairs"),
             ("all_pairs_alone", "c   All pairs"))
    for ax, (test, title) in zip(axes, tests):
        for n, color in LENGTH_COLORS.items():
            for order, style in ((1, "-"), (2, "--")):
                sel = sorted((r for r in main if r["test"] == test and int(r["n"]) == n and int(r["order"]) == order),
                             key=lambda r: float(r["delta"]))
                x = np.array([float(r["delta"]) for r in sel])
                y = np.array([float(r["rate"]) for r in sel])
                lo = np.array([float(r["wilson_low"]) for r in sel]); hi = np.array([float(r["wilson_high"]) for r in sel])
                ax.plot(x, 100*y, style, color=color, lw=1.1 if order == 1 else .8,
                        label=f"n = {n}" if order == 1 else None)
                if order == 1:
                    ax.fill_between(x, 100*lo, 100*hi, color=color, alpha=.18, lw=0)
            c = [r for r in ctrl if r["test"] == test and int(r["n"]) == n and int(r["order"]) == 1]
            if c:
                ax.errorbar([-0.035], [100*float(c[0]["rate"])],
                            yerr=[[100*(float(c[0]["rate"])-float(c[0]["wilson_low"]))],
                                  [100*(float(c[0]["wilson_high"])-float(c[0]["rate"]))]],
                            fmt="o", mfc="white", color=color, ms=3, capsize=1.5, lw=.7)
        ax.axhline(5, color=MUTED, ls=":", lw=.8)
        ax.set(xlim=(-.07, max(deltas)+.03), ylim=(0, 104), xlabel=r"Effect $\delta = p - b$", title=title)
        sec = ax.secondary_xaxis("top")
        sec.set_xticks(deltas)
        sec.set_xticklabels([f"{sigma[d]:.2g}" for d in deltas], fontsize=6)
        sec.tick_params(length=2, pad=1)
        sec.set_xlabel(r"$\sigma_{\rm mark}$ (nats per mark step)", fontsize=6, labelpad=2)
    axes[0].set_ylabel("Rejection (%)")
    axes[0].legend(loc="upper left", fontsize=6.5, handlelength=1.4)
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], color=NAVY, ls="--", lw=.8), Line2D([], [], color=NAVY, marker="o", mfc="white", ls="", ms=3)]
    axes[1].legend(extra, ["Order 2 (dashed)", "Persistent reversible"], loc="lower right", fontsize=6, handlelength=1.4)
    ax = axes[3]
    for n, color in LENGTH_COLORS.items():
        sel = sorted((r for r in main if r["test"] == "combined_bonferroni" and int(r["n"]) == n and int(r["order"]) == 1),
                     key=lambda r: float(r["delta"]))
        x = [float(r["sigma_per_symbol"]) for r in sel]
        ax.plot(x, [100*float(r["rate"]) for r in sel], "-o", color=color, ms=2.5, lw=1.1)
    ax.axhline(5, color=MUTED, ls=":", lw=.8)
    ax.set(xlabel=r"$\sigma$ per raw symbol (nats)", ylim=(0, 104), title="d   Combined, order 1")
    save(fig, figures, "fig5_power")


def eeg_scale(results, figures):
    summ = [r for r in read(results, "eeg_scale_summary.csv") if r["subset"] == "all"]
    cont = [r for r in read(results, "eeg_scale_contingency.csv") if r["subset"] == "all"]
    hops = [int(r["hop"]) for r in summ]
    ms = [float(r["block_ms"]) for r in summ]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.2), layout="constrained")
    x = np.arange(len(hops))
    both = np.array([int(r["both"]) for r in cont]); o1 = np.array([int(r["only_order1"]) for r in cont])
    o2 = np.array([int(r["only_order2"]) for r in cont]); n = np.array([int(r["n"]) for r in cont])
    a.bar(x, 100*both/n, .55, color=NAVY, label="Both orders")
    a.bar(x, 100*o1/n, .55, bottom=100*both/n, color=TEAL, label="Order 1 only")
    a.bar(x, 100*o2/n, .55, bottom=100*(both+o1)/n, color=ORANGE, label="Order 2 only")
    a.axhline(5, color=MUTED, ls=":", lw=.8)
    a.set(xticks=x, xticklabels=[f"{h}\n{m:g} ms" for h, m in zip(hops, ms)], ylabel="Alpha segments rejected (%)",
          xlabel="Block length (samples)", title="a   Rejection by scale")
    a.legend(fontsize=6.5, loc="upper right")
    for key, color, label in (("routes", TEAL, "Complete routes"), ("support_median", ORANGE, "Median pair support")):
        med = [float(r[f"{key}_median"]) for r in summ]
        q1 = [float(r[f"{key}_q25"]) for r in summ]; q3 = [float(r[f"{key}_q75"]) for r in summ]
        b.errorbar(x, med, yerr=[np.subtract(med, q1), np.subtract(q3, med)], fmt="-o", color=color, ms=3,
                   capsize=2, lw=1, label=label)
    b.set(yscale="log", xticks=x, xticklabels=[str(h) for h in hops], xlabel="Block length (samples)",
          ylabel="Median (IQR)", title="b   Routes and support")
    b.legend(fontsize=6.5)
    for key, color, label in (("repeat_rate", NAVY, "Consecutive repeats"), ("anchor_occupancy", ORANGE, "Anchor occupancy")):
        c.plot(x, [float(r[f"{key}_mean"]) for r in summ], "-o", color=color, ms=3, lw=1, label=label)
    c.set(xticks=x, xticklabels=[str(h) for h in hops], ylim=(0, 1), xlabel="Block length (samples)",
          ylabel="Mean fraction", title="c   Word persistence")
    c.legend(fontsize=6.5, loc="lower right")
    save(fig, figures, "fig6_eeg_scale")


def xai_trace(results, figures):
    pieces = read(results, "xai_routes_FL_alpha.csv")
    meta = json.loads((results/"xai_trace_meta.json").read_text())
    comps = read(results, "xai_pair_comparisons_FR_OL.csv")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.2, 2.7), layout="constrained",
                                 gridspec_kw=dict(height_ratios=[1.25, 1]))
    routes = [p for p in pieces if p["category"] == "complete_nonempty"]
    for p in pieces:
        s, e = int(p["start_sample"]), int(p["end_sample"])
        if p["category"] == "complete_nonempty":
            ax.add_patch(plt.Rectangle((s, .15), e-s+1, .7, facecolor="#e8edf0", edgecolor=MUTED, lw=.4))
            for pos, region, y in ((s, p["departure_region"], .72), (e-3, p["arrival_region"], .28)):
                hl = region in ("FR", "OL")
                ax.add_patch(plt.Rectangle((pos, y-.13), 4, .26, facecolor=REGION_COLORS[region],
                                           edgecolor=NAVY if hl else "none", lw=.6 if hl else 0,
                                           alpha=1 if hl else .35))
        elif p["category"].startswith("incomplete"):
            ax.add_patch(plt.Rectangle((s, .15), e-s+1, .7, facecolor="white", edgecolor=MUTED, lw=.4, hatch="////"))
    starts = sorted({int(p["start_sample"]) for p in routes} | {int(p["end_sample"]) for p in routes})
    ax.set(xlim=(0, 640), ylim=(0, 1), yticks=[.28, .72], yticklabels=["Arrival", "Departure"],
           xlabel="Raw sample index (128 Hz)",
           title=f"a   Alpha word of {meta['record']}: {meta['routes']} complete FL routes (hatched: incomplete end pieces)")
    ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=REGION_COLORS[k]) for k in REGION_COLORS if k != "FL"]
    ax.legend(handles, [k for k in REGION_COLORS if k != "FL"], ncols=1, fontsize=6.5, loc="center left",
              bbox_to_anchor=(1.005, .5), handlelength=.9, title="Mark", title_fontsize=6.5)
    # comparisons: each FR/OL mark pair as a signed arc count per route
    ylabels = {}
    for kind, y, color in (("departure", .7, TEAL), ("arrival", .3, ORANGE)):
        sel = [c for c in comps if c["projection"] == kind]
        pos = sum(int(c["sign"]) > 0 for c in sel); neg = len(sel) - pos
        mids = [(int(c["start_sample_u"]) + int(c["start_sample_v"]))/2 for c in sel]
        signs = [int(c["sign"]) for c in sel]
        bx.scatter(mids, np.full(len(mids), y) + .1*np.array(signs), s=4,
                   c=[TEAL if s > 0 else ORANGE for s in signs], alpha=.6, lw=0)
        ylabels[kind] = f"{kind.title()}\n{pos} (+) / {neg} (\u2212)"
    bx.set(xlim=(0, 640), ylim=(0, 1), yticks=[.3, .7], yticklabels=[ylabels["arrival"], ylabels["departure"]],
           xlabel="Midpoint of the compared route starts (sample)",
           title=(f"b   FR vs OL comparisons (+: FR first, \u2212: OL first): support {meta['support']}, $R^*_{{FL}}$(FR,OL) = {meta['R_star']:.3f}, "
                  f"Z = {meta['Z']:.2f}, permutation p = {meta['p_perm']:.3f}"))
    bx.spines["left"].set_visible(False)
    save(fig, figures, "fig7_xai_trace")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT/"results")
    ap.add_argument("--figures", type=Path, default=ROOT/"figures")
    args = ap.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    power(args.results, args.figures)
    eeg_scale(args.results, args.figures)
    xai_trace(args.results, args.figures)
    print(f"font: {plt.rcParams['font.family']}")


if __name__ == "__main__":
    main()
