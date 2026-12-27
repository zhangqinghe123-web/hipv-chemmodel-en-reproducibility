# -*- coding: utf-8 -*-
"""Linear analysis at E*: dispersion relation, critical attraction coefficient
and the small-taxis admissibility set.

Parameters: reference set (hn.BASE) with d3 = 0.60 and chi = 0.5, i.e. the
set used in the threshold runs of Section 5.2 (third branch, R1 = 12.50,
R2 = 1.57).  Panel (c) also marks the reference point (chi,xi) = (0.9, 2.0).

Output: figLinThr.png
"""
import importlib.util
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hn = load("hipv_numerics")
plt.rcParams.update({
    "axes.grid": False,
    "font.size": 11.8,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.9,
})

p = dict(hn.BASE)              # d3 = 0.60
E = hn.est(p)

CHI_RUN = 0.5
XI_RUN = 0.5
CHI_REF, XI_REF = 0.9, 2.0

xc_run, s_run = hn.xi_crit(p, CHI_RUN, E)
print("xi_c(chi=0.5) = %.4f at s=%.4f" % (xc_run, s_run))

fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.9))
fig.subplots_adjust(left=0.072, right=0.988, top=0.88, bottom=0.19, wspace=0.30)

# ---------------------------------------------------------- (a) xi_c(chi)
ax = axes[0]
chis = np.linspace(0.0, 3.0, 31)
xcs = np.array([hn.xi_crit(p, c, E)[0] for c in chis])
ax.plot(chis, xcs, "-", color="#c0392b", lw=1.8)
ax.plot([CHI_RUN], [xc_run], "o", ms=5.0, color="#c0392b", zorder=5)
ax.annotate(r"$\chi=0.5,\ \xi_c=%.2f$" % xc_run, xy=(CHI_RUN, xc_run),
            xytext=(1.15, 4.92), fontsize=10.6,
            arrowprops=dict(arrowstyle="->", lw=0.8, color="0.3"))
ax.set_xlabel(r"$\chi$   (herbivore repulsion)")
ax.set_ylabel(r"$\xi_c$   (critical attraction)")
ax.set_title(r"(a) $\xi_c(\chi)$ of Proposition 2.11", pad=4)
ax.set_xlim(0, 3)
ax.set_ylim(xcs.min() - 0.25, xcs.max() + 0.25)

# ---------------------------------------------------------- (b) sigma(s)
ax = axes[1]
s = np.concatenate(([0.0], np.geomspace(1e-4, 9.0, 600)))
cols = ["#2c6fbb", "#18a558", "0.25", "#e67e22", "#c0392b"]
for ratio, col in zip((0.6, 0.9, 1.0, 1.2, 1.5), cols):
    sg = hn.sigma(s, p, CHI_RUN, ratio * xc_run, E)
    ax.plot(s, sg, color=col, lw=1.45,
            label=r"$\xi=%.1f\,\xi_c$" % ratio)
ax.axhline(0.0, ls="--", lw=0.9, color="0.35")
ax.axvline(s_run, ls=":", lw=0.9, color="0.45")
ax.set_xlim(0.0, 9.0)
ax.set_ylim(-0.55, 0.55)
ax.set_xlabel(r"$s=|\kappa|^2$   (squared wavenumber)")
ax.set_ylabel(r"$\sigma(s)$")
ax.set_title(r"(b) dispersion relation, $\chi=0.5$", pad=4)
ax.legend(loc="upper left", framealpha=0.95, fontsize=7.2,
          title=r"$s^*=%.2f$" % s_run, title_fontsize=7.0)

# -------------------------------------------- (c) (chi, xi) plane, log-log
ax = axes[2]
A = E["u1"] / (2.0 * p["c"] * p["d1"])
B = p["c"] * p["e1"] * E["u2"] / (2.0 * p["alpha"] * p["d2"])
rho = min(p["r"] / p["K"], p["c"], p["c"] * p["e1"] * p["mu"] / p["alpha"])
Pmax = 0.80 * 1.30                 # max of the initial datum P(x,0)
C = rho * p["d3"] / (8.0 * p["k"] * max(Pmax ** 2, E["u1"] ** 2, p["b"] ** 2))
chi_max, xi_max = np.sqrt(C / A), np.sqrt(C / B)
print("ellipse (21): chi_max=%.4f xi_max=%.4f ; ratio at (0.5,0.5) = %.2f"
      % (chi_max, xi_max, (A + B) * 0.25 / C))

cl = np.geomspace(0.05, 3.0, 60)
xc_cl = np.array([hn.xi_crit(p, c, E)[0] for c in cl])
ax.fill_between(cl, xc_cl, 30.0, color="#f5b7b1", alpha=0.55, lw=0,
                zorder=1)
ax.plot(cl, xc_cl, color="#c0392b", lw=1.5, zorder=3)
th = np.linspace(0, 2 * np.pi, 400)
ax.fill(chi_max * np.cos(th), xi_max * np.sin(th), color="#5dade2",
        alpha=0.65, lw=0, zorder=4)
ax.plot(chi_max * np.cos(th), xi_max * np.sin(th), color="#1a5276", lw=0.9,
        zorder=5)

pts = [(CHI_REF, XI_REF, "reference\n$(0.9,\\,2.0)$", "#1a5276", (0.055, 1.55)),
       (CHI_RUN, XI_RUN, "Fig. 1\n$(0.5,\\,0.5)$", "#7b241c", (0.055, 0.42)),
       (CHI_RUN, 1.5 * xc_run, "Fig. 3\n$(0.5,\\,7.55)$", "#7b241c", (0.055, 4.7))]
for cx, cy, lab, col, (tx, ty) in pts:
    ax.plot([cx], [cy], "o", ms=4.5, color=col, zorder=6)
    ax.annotate(lab, xy=(cx, cy), xytext=(tx, ty), fontsize=9.6, color=col,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=col))
ax.text(0.055, 13.5, "linearly unstable\nfor $\\xi>\\xi_c(\\chi)$",
        fontsize=9.4, color="#922b21")
ax.text(0.0155, 0.038, "admissible\nset (21)", fontsize=9.4, color="#1a5276",
        linespacing=1.1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.01, 4.0)
ax.set_ylim(0.01, 30.0)
ax.set_xlabel(r"$\chi$   (herbivore repulsion)")
ax.set_ylabel(r"$\xi$   (predator attraction)")
ax.set_title(r"(c) $(21)$ and the unstable region", pad=4)

out = os.path.join(HERE, "figLinThr.png")
fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight",
            pad_inches=0.05)
plt.close(fig)
print("saved", out)
