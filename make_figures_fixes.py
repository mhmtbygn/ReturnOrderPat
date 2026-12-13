"""Regenerate Fig. 1 and Fig. 4 with two presentation fixes, same data as make_figures.py.

Fig. 1: header label R*_A(B,C) (with star, as in the text).
Fig. 4a: exact zeros printed as 0.00 (no "-0.00"); a sign is shown only for nonzero values.
Font: the Times-metric serif used by make_figures_base.py. make_figures.py itself is unchanged.
"""
import matplotlib.pyplot as plt
import numpy as np

import make_figures as mf
import make_figures_base as base   # sets the serif rcParams

NAVY, TEAL, ORANGE, MUTED = mf.NAVY, mf.TEAL, mf.ORANGE, mf.MUTED


def analytical():
    fig, ax = plt.subplots(figsize=(7.2, 1.65), layout="constrained")
    ax.set_axis_off()
    for y, markers, score in ((.67, "BBCBCC", "7/9"), (.28, "BCCBBC", "1/9")):
        ax.text(.015, y, "Word 1" if y > .5 else "Word 2", va="center", weight="bold", transform=ax.transAxes)
        chars = "A"+"A".join(markers)+"A"
        for i, char in enumerate(chars):
            px = .16+i*.049
            color = {"A": "#e8edf0", "B": "#d2ebe7", "C": "#f6dfd2"}[char]
            ax.text(px, y, char, ha="center", va="center", transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=.32", facecolor=color, edgecolor="none"))
        ax.text(.87, y, score, ha="center", va="center", fontsize=13, weight="bold", transform=ax.transAxes)
    ax.text(.45, .94, "Identical 1-, 2- and 3-gram histograms", ha="center", transform=ax.transAxes)
    ax.text(.87, .94, r"$R^{*}_{A}(B,C)$", ha="center", transform=ax.transAxes)
    mf.save(fig, "fig1_certificate")


def fmt(v):
    return "0.00" if v == 0 else f"{v:+.2f}"


def interpretation():
    example = mf.read("sensor_order_example.csv")
    contrasts = mf.read("classifier_contrasts.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw=dict(width_ratios=[1.13, 1]),
                               layout="constrained")
    names = ["FR", "TL", "TR", "OL", "OR"]
    matrix = np.full((5, 5), np.nan)
    for row in example:
        i, j = names.index(row["first"]), names.index(row["second"])
        if float(row["support"]):
            matrix[i, j] = float(row["score"])
            matrix[j, i] = -matrix[i, j] + 0.0      # + 0.0 turns -0.0 into 0.0
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#edf1f4")
    im = a.imshow(matrix, vmin=-1, vmax=1, cmap=cmap)
    for i, j in zip(*np.where(np.isfinite(matrix))):
        a.text(j, i, fmt(matrix[i, j]), ha="center", va="center", fontsize=7,
               color="white" if abs(matrix[i, j]) > .6 else NAVY)
    a.set(xticks=range(5), xticklabels=names, yticks=range(5), yticklabels=names,
          title="a   Alpha example, FL anchor")
    fig.colorbar(im, ax=a, label=r"$R^{*}_{\mathrm{FL}}$", shrink=.8)
    for i, (row, color) in enumerate(zip(contrasts, [TEAL, ORANGE])):
        d, lo, hi = [100*float(row[c]) for c in ("delta_f1", "lower", "upper")]
        b.errorbar(d, i, xerr=[[d-lo], [hi-d]], fmt="o", color=color, capsize=3)
    b.axvline(0, color=MUTED, linestyle="--", linewidth=.8)
    b.set(yticks=[0, 1], yticklabels=["Local + support", "Power + covariance"], ylim=(1.45, -.45),
          xlim=(-15, 2), xlabel="Macro-F1 change (percentage points)", title="b   Adding return-order features")
    b.tick_params(axis="y", labelsize=7, length=0)
    mf.save(fig, "fig4_interpretation")


if __name__ == "__main__":
    analytical()
    interpretation()
    print("font:", plt.rcParams["font.family"])
