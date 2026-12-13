"""Render vector and 600-dpi figures and tables directly from saved results."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS, FIGURES = ROOT/"results", ROOT/"figures"
FIGURES.mkdir(exist_ok=True)
NAVY, TEAL, ORANGE, MUTED = "#192e43", "#167a78", "#c46032", "#6c7582"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelcolor": NAVY,
                     "axes.edgecolor": "#9ca7af", "text.color": NAVY, "legend.frameon": False,
                     "xtick.color": NAVY, "ytick.color": NAVY, "pdf.fonttype": 42})


def read(name):
    with (RESULTS/name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(FIGURES/f"{name}.pdf", bbox_inches="tight", pad_inches=.06)
    fig.savefig(FIGURES/f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def analytical():
    fig, ax = plt.subplots(figsize=(7.2, 1.65), layout="constrained")
    ax.set_axis_off()
    for y, markers, score in ((.67, "BBCBCC", "7/9"), (.28, "BCCBBC", "1/9")):
        ax.text(.015,y,"Word 1" if y > .5 else "Word 2",va="center",weight="bold", transform=ax.transAxes)
        chars = "A"+"A".join(markers)+"A"
        for i, char in enumerate(chars):
            px = .16+i*.049
            color = {"A": "#e8edf0", "B": "#d2ebe7", "C": "#f6dfd2"}[char]
            ax.text(px,y,char,ha="center",va="center",transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=.32",facecolor=color,edgecolor="none"))
        ax.text(.87,y,score,ha="center",va="center",fontsize=13,weight="bold",transform=ax.transAxes)
    ax.text(.45,.94,"Identical 1-, 2- and 3-gram histograms",ha="center",transform=ax.transAxes)
    ax.text(.87,.94,r"$R_A(B,C)$",ha="center",transform=ax.transAxes)
    save(fig,"fig1_certificate")


def synthetic():
    summary = read("synthetic_summary.csv")
    names = list(dict.fromkeys(r["case"] for r in summary))
    short = ["IID", "Reversible\nMarkov-1", "Driven\nMarkov-1", "Lag-2\nMarkov",
             "Ordered\ncycle", "Reversible\nmixture"]
    fig, (a,b) = plt.subplots(1,2,figsize=(7.2,2.15),gridspec_kw=dict(width_ratios=[2.45,1]),layout="constrained")
    x = np.arange(len(names))
    for order, offset, color in ((1,-.18,TEAL),(2,.18,ORANGE)):
        y = [float(z["fraction"])*100 for z in summary if int(z["order"]) == order]
        a.bar(x+offset,y,width=.34,color=color,label=f"Order {order}")
    a.axhline(5, color=MUTED, linestyle="--", linewidth=.8)
    a.set(xticks=x,xticklabels=short,ylim=(0,112),ylabel="Rejection (%)",
          title="a   Conditional tests")
    a.tick_params(axis="x",labelsize=7)
    a.legend(loc="upper left",ncols=2,fontsize=8)
    value = [float(r["mean_circulation"]) for r in summary if r["order"]=="1"][-2:]
    b.bar([0,1],value,color=[TEAL,MUTED],width=.52)
    b.axhline(0,color=NAVY,linewidth=.7)
    b.set(xticks=[0,1],xticklabels=["Ordered\ncycle","Reversible\nmixture"],ylim=(-1.1,1.12),
          ylabel="Mean signed circulation",title="b   Time direction")
    b.tick_params(axis="x",labelsize=7)
    save(fig,"fig2_synthetic")


def eeg():
    rows = read("eeg_null_summary.csv")
    fig,(a,b) = plt.subplots(1,2,figsize=(7.2,2.2),layout="constrained")
    names = list(dict.fromkeys(r["band"].title() for r in rows))
    x = np.arange(len(names))
    for order, d, color in ((1,-.17,TEAL),(2,.17,ORANGE)):
        v = [float(r["fraction"])*100 for r in rows if r["order"] == str(order) and r["label"]=="-1"]
        a.bar(x+d,v,.32,color=color,label=f"Order {order}")
    a.axhline(5,color=MUTED,linestyle="--",linewidth=.8)
    a.set(xticks=x,xticklabels=names,ylim=(0,17),ylabel="Segments with $p \\leq 0.05$ (%)",
          title="a   All 2,498 segments")
    a.legend(loc="upper right",fontsize=8)
    p_rows = [r for r in read("eeg_null_tests.csv") if r["band"]=="alpha"]
    for order,color in ((1,TEAL),(2,ORANGE)):
        probs=np.sort([float(r["p"]) for r in p_rows if r["condition_order"]==str(order)])
        b.step(probs,np.arange(1,len(probs)+1)/len(probs),where="post",color=color,label=f"Order {order}")
    b.plot([0,1],[0,1],"--",color=MUTED,linewidth=.8,label="Uniform reference")
    b.set(xlim=(0,1),ylim=(0,1.015),xlabel="Alpha conditional $p$",ylabel="Empirical cumulative fraction",
          title="b   Alpha test distributions")
    b.legend(loc="lower right",fontsize=7)
    save(fig,"fig3_eeg")


def interpretation():
    example = read("sensor_order_example.csv")
    contrasts = read("classifier_contrasts.csv")
    fig,(a,b) = plt.subplots(1,2,figsize=(7.2,2.55),gridspec_kw=dict(width_ratios=[1.13,1]),
                             layout="constrained")
    names = ["FR","TL","TR","OL","OR"]
    matrix = np.full((5,5),np.nan)
    for row in example:
        i,j = names.index(row["first"]),names.index(row["second"])
        if float(row["support"]):
            matrix[i,j] = float(row["score"])
            matrix[j,i] = -matrix[i,j]
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#edf1f4")
    im = a.imshow(matrix,vmin=-1,vmax=1,cmap=cmap)
    for i,j in zip(*np.where(np.isfinite(matrix))):
        a.text(j,i,f"{matrix[i,j]:+.2f}",ha="center",va="center",fontsize=7,
               color="white" if abs(matrix[i,j])>.6 else NAVY)
    a.set(xticks=range(5),xticklabels=names,yticks=range(5),yticklabels=names,
          title="a   Alpha example, FL anchor")
    fig.colorbar(im,ax=a,label=r"$R^{*}_{\mathrm{FL}}$",shrink=.8)
    for i,(row,color) in enumerate(zip(contrasts,[TEAL,ORANGE])):
        d, lo, hi = [100*float(row[c]) for c in ("delta_f1","lower","upper")]
        b.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt="o",color=color,capsize=3)
    b.axvline(0,color=MUTED,linestyle="--",linewidth=.8)
    b.set(yticks=[0,1],yticklabels=["Local + support","Power + covariance"],ylim=(1.45,-.45),
          xlim=(-15,2),xlabel="Macro-F1 change (percentage points)",title="b   Adding return-order features")
    b.tick_params(axis="y",labelsize=7,length=0)
    save(fig,"fig4_interpretation")


def make_tables():
    summary = read("synthetic_summary.csv")
    rows = []
    for name in dict.fromkeys(r["case"] for r in summary):
        a,b = [r for r in summary if r["case"]==name]
        rows.append(f'{name} & {a["rejected"]} & {b["rejected"]} & {b["variable_null"]} \\\\')
    (RESULTS/"table_synthetic.tex").write_text("\n".join(rows)+"\n"+r"\bottomrule"+"\n")
    summary = [r for r in read("eeg_null_summary.csv") if r["label"]=="-1"]
    rows = []
    for name in dict.fromkeys(r["band"] for r in summary):
        a,b = [r for r in summary if r["band"]==name]
        rows.append(f'{name.title()} & {a["rejected"]} & {100*float(a["fraction"]):.2f} & '
                    f'{b["rejected"]} & {100*float(b["fraction"]):.2f} \\\\')
    (RESULTS/"table_eeg.tex").write_text("\n".join(rows)+"\n"+r"\bottomrule"+"\n")
    rows = []
    for r in read("group_classifier.csv"):
        name = r["model"]
        lo,hi = [100*float(r[k]) for k in ("f1_cluster_percentile_low","f1_cluster_percentile_high")]
        values = " & ".join(f'{100*float(r[k]):.2f}'
                            for k in ("accuracy","balanced_accuracy","macro_f1"))
        rows.append(f'{name} & {r["dimensions"]} & {values} & {lo:.2f}--{hi:.2f} \\\\')
    (RESULTS/"table_classifier.tex").write_text("\n".join(rows)+"\n"+r"\bottomrule"+"\n")


if __name__ == "__main__":
    analytical()
    synthetic()
    eeg()
    interpretation()
    make_tables()
