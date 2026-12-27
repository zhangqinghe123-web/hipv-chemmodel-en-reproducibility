# -*- coding: utf-8 -*-
"""Figure 1: one-dimensional spatiotemporal threshold dynamics of the
three branches of Corollary 4.2, drawn in the style of Fig. 7.2 of the
wheat-stripe-rust manuscript (3D surfaces over (t,x), Parula colours).

Rows: three branches (R1<1 -> E_P; R1>1, R2<1 -> E_1; R1>1, R2>1 -> E_*).
Columns: P(x,t), u1(x,t), u2(x,t).
"""
import importlib.util
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.fft import dct, idct

HERE = os.path.dirname(os.path.abspath(__file__))

def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

hn = load("hipv_numerics")
BASE = dict(hn.BASE)

PARULA_COLORS = [
    "#352A87", "#2457D2", "#0D75DC", "#069CCF", "#2DB7A3",
    "#70BE80", "#B8BD63", "#F4C438", "#F9FB0E"
]
PARULA = LinearSegmentedColormap.from_list("parula", PARULA_COLORS, N=256)

L = 5.0 * np.pi
N = 120
DT = 0.05
TEND = 140.0
NTS = 240
CHI, XI = 0.5, 0.5


def taxis1d(u, v, coef, dx):
    wx = coef * (v[1:] - v[:-1]) / dx
    F = np.zeros(u.size + 1)
    F[1:-1] = np.where(wx < 0.0, wx * u[:-1], wx * u[1:])
    return (F[1:] - F[:-1]) / dx


def run1d(p, T=TEND, n=N, nt=NTS, dt=DT):
    dx = L / float(n)
    kk = np.arange(n)
    mu = (2.0 - 2.0 * np.cos(np.pi * kk / n)) / dx ** 2
    x = np.arange(n) * dx
    P = 0.80 * (1.0 + 0.30 * np.cos(2.0 * x))
    u1 = 0.30 * (1.0 + 0.30 * np.cos(2.0 * x))
    u2 = 0.12 * (1.0 + 0.20 * np.cos(2.0 * x))
    v = hn.gp(P, p["h"]) * u1 + p["b"] * u2

    nsteps = int(round(T / dt))
    want = set(np.unique(np.round(np.linspace(0, nsteps, nt)).astype(int)))
    tt, HP, H1, H2 = [], [], [], []
    for k in range(nsteps + 1):
        if k in want:
            tt.append(k * dt)
            HP.append(P.copy())
            H1.append(u1.copy())
            H2.append(u2.copy())
        if k == nsteps:
            break
        gP = hn.gp(P, p["h"])
        N1 = taxis1d(u1, v, CHI, dx) + u1 * (gP - p["s1"] - u1 - p["e1"] * u2)
        N2 = taxis1d(u2, v, -XI, dx) + u2 * (p["m"] + p["alpha"] * u1
                                             - p["mu"] * u2 - p["s2"])
        NP = p["r"] * P * (1.0 - P / p["K"]) - p["c"] * gP * u1
        N3 = p["k"] * gP * u1 + p["k"] * p["b"] * u2 - p["k"] * v
        for arr, d, NL in ((P, p["dP"], NP), (u1, p["d1"], N1),
                           (u2, p["d2"], N2), (v, p["d3"], N3)):
            hh = dct(arr, type=2, norm="ortho")
            hh = np.exp(-d * mu * dt) * (hh + dt * dct(NL, type=2, norm="ortho"))
            arr[:] = idct(hh, type=2, norm="ortho")
        np.maximum(P, 0.0, out=P)
        np.maximum(u1, 0.0, out=u1)
        np.maximum(u2, 0.0, out=u2)
    return (x, np.array(tt), np.array(HP).T, np.array(H1).T, np.array(H2).T)


def make_cases():
    out = []
    for tag, d1, d2 in [("A", 1.30, 0.30), ("B", 0.50, 0.30), ("C", 0.08, 0.12)]:
        p = dict(BASE, s1=d1, s2=d2)
        R1 = hn.R1(p)
        if R1 > 1.0:
            E1 = hn.E_predator_free(p)
            R2 = hn.R2(p, E1)
        else:
            E1, R2 = None, np.nan
        if R1 > 1.0 and R2 > 1.0:
            E = hn.est(p)
            key = r"$E_*$"
        elif R1 > 1.0:
            E = E1
            key = r"$E_1$"
        else:
            E = hn.E_plant_only(p)
            key = r"$E_P$"
        out.append(dict(tag=tag, p=p, R1=R1, R2=R2, E=E, key=key))
    return out


def plot_surfaces(cases, data, out_path):
    fig = plt.figure(figsize=(11.8, 10.6), facecolor="white")
    comps = [(2, r"$P(x,t)$"), (3, r"$u_1(x,t)$"), (4, r"$u_2(x,t)$")]
    tags = list("abcdefghi")
    row_axes = []
    for r, case in enumerate(cases):
        x, t, HP, H1, H2 = data[case["tag"]]
        T_grid, X_grid = np.meshgrid(t, x)
        for c, (k, zlab) in enumerate(comps):
            Z = (HP, None, HP, H1, H2)[k]
            ax = fig.add_subplot(3, 3, r * 3 + c + 1, projection="3d")
            ax.set_facecolor("white")
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.pane.fill = False
                axis.pane.set_edgecolor("#D9D9D9")
                axis._axinfo["grid"]["color"] = "#E2E2E2"
                axis._axinfo["grid"]["linewidth"] = 0.45
            vmax = max(data[cc["tag"]][k].max() for cc in cases)
            ax.plot_surface(
                T_grid, X_grid, Z, cmap=PARULA, vmin=0.0, vmax=vmax,
                rstride=2, cstride=2, linewidth=0, antialiased=True, shade=False
            )
            ax.view_init(elev=25, azim=-128)
            ax.zaxis._axinfo["juggled"] = (1, 2, 0)
            ax.set_xlim(0, TEND)
            ax.set_ylim(0, L)
            ax.set_zlim(0.0, max(vmax * 1.08, 1e-6))
            ax.set_xlabel(r"$t$", fontsize=9.5, labelpad=-2)
            ax.set_ylabel(r"$x$", fontsize=9.5, labelpad=-2)
            ax.set_zlabel(zlab, fontsize=9.5, labelpad=2)
            ax.tick_params(labelsize=8.0, pad=1)
            ax.text2D(0.50, -0.115, "(%s)" % tags[r * 3 + c],
                      transform=ax.transAxes, ha="center", va="top", fontsize=10.5)
        # branch label at the left of each row
        ax0 = fig.axes[-3]
        lab = (r"$R_1=%.2f<1$" % case["R1"])
        if not np.isnan(case["R2"]):
            lab = (r"$R_1=%.2f,\ R_2=%.2f$" % (case["R1"], case["R2"]))
        row_axes.append((ax0, lab + "\n" + case["key"]))
    fig.subplots_adjust(left=0.13, right=0.985, top=0.985, bottom=0.035,
                        wspace=0.16, hspace=0.30)
    for ax0, lab in row_axes:
        pos = ax0.get_position()
        fig.text(pos.x0 - 0.050, 0.5 * (pos.y0 + pos.y1), lab,
                 rotation=90, va="center", ha="center", fontsize=10.5,
                 linespacing=1.35)
    fig.savefig(out_path, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("saved", out_path)


def main():
    cases = make_cases()
    data = {}
    for case in cases:
        x, t, HP, H1, H2 = run1d(case["p"])
        data[case["tag"]] = (x, t, HP, H1, H2)
        E = case["E"]
        eP = np.abs(HP[:, -1] - E["P"]).max()
        e1 = np.abs(H1[:, -1] - E["u1"]).max()
        e2 = np.abs(H2[:, -1] - E["u2"]).max()
        print("%s R1=%.3f R2=%s  err=(%.2e,%.2e,%.2e)" % (
            case["tag"], case["R1"],
            "nan" if np.isnan(case["R2"]) else "%.3f" % case["R2"], eP, e1, e2))
    plot_surfaces(cases, data, os.path.join(HERE, "figThr_3D_xt.png"))


if __name__ == "__main__":
    main()

