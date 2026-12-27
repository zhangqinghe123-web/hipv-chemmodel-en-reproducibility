# -*- coding: utf-8 -*-
"""Two-panel PRCC figure for the two thresholds R1 and R2 only.

Reads PRCC_table.csv (written by hipv_prcc.py) and draws the partial rank
correlation coefficients of R1 and R2 with respect to the 12 kinetic
parameters.  Output: figPRCC_R1R2.png
"""
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "PRCC_table.csv")
OUT = os.path.join(HERE, "figPRCC_R1R2.png")

KIN = ["r", "K", "c", "h", "e1", "m", "alpha", "mu", "s1", "s2", "b", "k"]
LAB = {
    "r": r"$r$", "K": r"$K$", "c": r"$c$", "h": r"$h$", "e1": r"$e_1$",
    "m": r"$m$", "alpha": r"$\alpha$", "mu": r"$\mu$", "s1": r"$\delta_1$",
    "s2": r"$\delta_2$", "b": r"$b$", "k": r"$k$",
}
COL_POS = "#c0392b"
COL_NEG = "#2c6fbb"


def read_table():
    tab = {"R1": {}, "R2": {}}
    with open(CSV, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["output"] in tab:
                tab[row["output"]][row["parameter"]] = (
                    float(row["prcc"]), row["stars"])
    return tab


def panel(ax, data, title, sub):
    names = KIN
    vals = np.array([data[n][0] for n in names])
    stars = [data[n][1] for n in names]
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=[COL_POS if v > 0 else COL_NEG for v in vals],
            height=0.66, edgecolor="none")
    ax.axvline(0.0, color="#333333", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([LAB[n] for n in names], fontsize=12.5)
    ax.set_xlim(-1.05, 1.46)
    ax.set_ylim(-0.7, len(names) - 0.3)
    for yy, v, s in zip(y, vals, stars):
        txt = "%+.2f%s" % (v, (" " + s) if s else "")
        ax.text(v + 0.04 if v >= 0 else 0.05, yy, txt, fontsize=10.4,
                ha="left", va="center", color="#333333")
    ax.set_title(title + "\n" + sub, fontsize=12.8, pad=6)
    ax.tick_params(axis="x", labelsize=11.0, length=3.0)
    ax.tick_params(axis="y", length=3.0)
    ax.set_xlabel("PRCC", fontsize=12.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    tab = read_table()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.0))
    panel(axes[0], tab["R1"], r"$R_1=K/[(1+hK)\,\delta_1]$",
          r"all $N=2000$ samples")
    panel(axes[1], tab["R2"], r"$R_2=(m+\alpha u_{1,1})/\delta_2$",
          r"all $N=2000$ samples ($R_1>1$ in all)")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.155,
                        wspace=0.28)
    fig.suptitle("Partial rank correlation coefficients of the thresholds "
                 "(LHS, $\\pm$50% of the reference set)", fontsize=12.0,
                 y=0.975)
    fig.text(0.5, 0.018, "significance:  * $p<0.05$    ** $p<0.01$"
             "    *** $p<0.001$", ha="center", fontsize=11.0, color="#333333")
    fig.savefig(OUT, dpi=300, facecolor="white", bbox_inches="tight",
                pad_inches=0.06)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
