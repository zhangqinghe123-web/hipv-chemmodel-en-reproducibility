# -*- coding: utf-8 -*-
"""ROC curve of the simulated risk field Pi(Feb) against the occurrence
records of T. urticae, and the distribution of Pi on documented vs
undocumented cells.

Input : AU_risk_maps/au_risk_fields.npz
Output: figAU_roc.png
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 13.0,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 0.9,
})

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "AU_risk_maps", "au_risk_fields.npz"))
lon, lat, land, cnt, Pi = z["lon"], z["lat"], z["land"], z["cnt"], z["Pi2"]

obs = (cnt > 0) & land
score = np.where(land, Pi, 0.0)


def roc_curve(s, y):
    o = np.argsort(-s)
    ys = y[o]
    tps = np.cumsum(ys)
    fps = np.cumsum(1 - ys)
    tpr = np.concatenate(([0.0], tps / ys.sum()))
    fpr = np.concatenate(([0.0], fps / (1 - ys).sum()))
    return fpr, tpr


def auc(fpr, tpr):
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") \
        else float(np.trapz(tpr, fpr))


s = score[land]
y = obs[land].astype(int)
fpr, tpr = roc_curve(s, y)
A = auc(fpr, tpr)

# static baseline: the habitat suitability q(x) itself, which is the carrying
# capacity fed to the model (in-sample, since q was fitted to these records)
q = z["q"]
sq = np.where(land, q, 0.0)[land]
fprq, tprq = roc_curve(sq, y)
Aq = auc(fprq, tprq)
print("AUC(q) = %.4f" % Aq)
npos, nneg = int(y.sum()), int((1 - y).sum())
pred = (s >= 0.5)
tp = int((pred & (y == 1)).sum())
tpr_op = tp / npos
fpr_op = (pred.sum() - tp) / nneg
prec_op = tp / max(pred.sum(), 1)
print("AUC=%.4f  npos=%d nneg=%d  operating point: TPR=%.3f FPR=%.4f "
      "precision=%.3f" % (A, npos, nneg, tpr_op, fpr_op, prec_op))

fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3))
fig.subplots_adjust(left=0.085, right=0.985, top=0.895, bottom=0.175,
                    wspace=0.30)

ax = axes[0]
ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="0.55", label="chance")
ax.plot(fprq, tprq, color="#e08a1e", lw=1.9, ls="-.",
        label="$q(x)$ (in-sample): AUC %.3f" % Aq)
ax.plot(fpr, tpr, color="#1a5276", lw=2.2,
        label="$\\Pi(\\mathrm{Feb},x)$: AUC %.3f" % A)
ax.plot([fpr_op], [tpr_op], "o", ms=7.0, mfc="#c0392b", mec="white",
        mew=0.9, zorder=5)
ax.annotate("$\\Pi\\geq0.5$:  TPR %.2f, FPR %.3f" % (tpr_op, fpr_op),
            xy=(fpr_op, tpr_op), xytext=(0.24, 0.44), fontsize=10.5,
            arrowprops=dict(arrowstyle="->", lw=0.9, color="0.3"))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate")
ax.set_title("(a) ROC of $\\Pi(\\mathrm{Feb},x)$ and of $q(x)$", pad=5,
             fontsize=12.5)
ax.legend(loc="lower right", fontsize=9.4, framealpha=0.95,
          handlelength=1.9, borderpad=0.4)
ax.grid(alpha=0.25, lw=0.4)
ax.tick_params(labelsize=11.0, length=3.0)

ax = axes[1]
bins = np.linspace(0, 1, 26)
ax.hist(s[y == 1], bins=bins, color="#c0392b", alpha=0.65,
        label="cells with a record ($n=%d$)" % npos, weights=None,
        density=True)
ax.hist(s[y == 0], bins=bins, histtype="step", color="#1a5276", lw=1.8,
        density=True, label="cells without records ($n=%d$)" % nneg)
ax.set_yscale("log")
ax.set_xlim(0, 1)
ax.set_xlabel("$\\Pi(\\mathrm{Feb},x)$")
ax.set_ylabel("relative frequency")
ax.set_title("(b) distribution of the risk field", pad=5, fontsize=12.5)
ax.legend(fontsize=10.0, framealpha=0.95)
ax.grid(alpha=0.25, lw=0.4)
ax.tick_params(labelsize=11.0, length=3.0)

out = os.path.join(HERE, "figAU_roc.png")
fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
print("saved", out)
