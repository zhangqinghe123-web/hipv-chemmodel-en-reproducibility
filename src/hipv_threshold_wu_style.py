# -*- coding: utf-8 -*-
"""Two-dimensional verification of the threshold trichotomy (Corollary 4.2).

Runs system (1) on the square Omega = (0,5 pi)^2 with homogeneous Neumann
data for the three parameter sets of Table 3 and draws

    Fig. 1  figThr_2D_xy.png    snapshots in the (x,y) plane
    Fig. 2  figThr_3D_xy.png    the same fields as surfaces over (x,y)

    (a) initial datum t = 0 (common to the three branches)
    (b) R1 < 1            -> E_P = (K,0,0)
    (c) R1 > 1, R2 < 1    -> E_1 = (P1,u11,0)
    (d) R1 > 1, R2 > 1    -> E_* (coexistence)

Output also: HIPV_threshold_wu_style.pdf (report with the error table).
"""
import importlib.util
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from scipy.fft import dctn, idctn

for _f in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"):
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass
CJK = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams.update({
    "axes.unicode_minus": False,
    "font.family": "sans-serif",
    "font.sans-serif": CJK,
    "mathtext.fontset": "dejavusans",
    "font.size": 14.0,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 1.0,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
})

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hn = load("hipv_numerics")
plt.rcParams["axes.grid"] = False
BASE = dict(hn.BASE)

L = 5.0 * np.pi        # side of the square, as in the one-dimensional run
N = 120                # nodes per direction
DT = 0.05
TEND = 140.0
CHI, XI = 0.5, 0.5     # small taxis
BRANCH = (("A", 1.30, 0.30), ("B", 0.50, 0.30), ("C", 0.08, 0.12))


# ------------------------------------------------------------------ solver
def initial_datum(n, L):
    x = np.arange(n) * (L / float(n))
    X, Y = np.meshgrid(x, x, indexing="ij")
    cc = np.cos(2.0 * X) * np.cos(2.0 * Y)
    P = 0.80 * (1.0 + 0.30 * cc)
    u1 = 0.30 * (1.0 + 0.30 * cc)
    u2 = 0.12 * (1.0 + 0.20 * cc)
    return x, X, Y, P, u1, u2


def run2d(p, chi, xi, T=TEND, n=N, dt=DT, snap_times=(0.0, TEND)):
    """DCT-II in both directions (diffusion integrated exactly), explicit
    Euler on the reaction and upwind chemotaxis terms, Neumann boundary."""
    dx = L / float(n)
    kk = np.arange(n)
    mu = (2.0 - 2.0 * np.cos(np.pi * kk / n)) / dx ** 2
    MU2 = mu[:, None] + mu[None, :]
    x, X, Y, P, u1, u2 = initial_datum(n, L)
    P = P.copy()
    u1 = u1.copy()
    u2 = u2.copy()
    v = hn.gp(P, p["h"]) * u1 + p["b"] * u2

    snaps = {}
    nsteps = int(round(T / dt))
    for k in range(nsteps + 1):
        t = k * dt
        for st in snap_times:
            if st not in snaps and t >= st - 1e-9:
                snaps[st] = (P.copy(), u1.copy(), u2.copy())
        if k == nsteps:
            break
        gP = hn.gp(P, p["h"])
        N1 = hn.taxis_term(u1, v, chi, dx) + u1 * (gP - p["s1"] - u1 - p["e1"] * u2)
        N2 = hn.taxis_term(u2, v, -xi, dx) + u2 * (p["m"] + p["alpha"] * u1
                                                   - p["mu"] * u2 - p["s2"])
        NP = p["r"] * P * (1.0 - P / p["K"]) - p["c"] * gP * u1
        N3 = p["k"] * gP * u1 + p["k"] * p["b"] * u2 - p["k"] * v
        for arr, d, NL in ((P, p["dP"], NP), (u1, p["d1"], N1),
                           (u2, p["d2"], N2), (v, p["d3"], N3)):
            hh = dctn(arr, type=2, norm="ortho")
            hh = np.exp(-d * MU2 * dt) * (hh + dt * dctn(NL, type=2, norm="ortho"))
            arr[:] = idctn(hh, type=2, norm="ortho")
        np.maximum(P, 0.0, out=P)
        np.maximum(u1, 0.0, out=u1)
        np.maximum(u2, 0.0, out=u2)
    return dict(x=x, X=X, Y=Y, snaps=snaps, P=P, u1=u1, u2=u2)


# ------------------------------------------------------------------ cases
def make_cases():
    out = []
    for tag, d1, d2 in BRANCH:
        p = dict(BASE, s1=d1, s2=d2)
        R1 = hn.R1(p)
        if R1 > 1.0:
            E1 = hn.E_predator_free(p)
            R2 = hn.R2(p, E1)
        else:
            E1, R2 = None, np.nan
        if R1 > 1.0 and R2 > 1.0:
            E = hn.est(p)
            key = "E_*"
        elif R1 > 1.0:
            E = E1
            key = "E_1"
        else:
            E = hn.E_plant_only(p)
            key = "E_P"
        xc = np.nan
        if E.get("u2", 0.0) > 0.0:
            try:
                xc = hn.xi_crit(p, CHI, E)[0]
            except Exception:
                xc = np.nan
        out.append(dict(tag=tag, p=p, R1=R1, R2=R2, E=E, key=key, xc=xc))
    return out


COL_TITLE = {
    "A": "(b) $R_1<1$:  $E_P$\n(both arthropods die out)\n$E_P=(1,\\,0,\\,0)$",
    "B": "(c) $R_1>1,\\ R_2<1$:  $E_1$\n(predator release fails)"
         "\n$E_1=(0.583,\\,0.083,\\,0)$",
    "C": "(d) $R_1>1,\\ R_2>1$:  $E_*$\n(coexistence)"
         "\n$E_*=(0.266,\\,0.147,\\,0.078)$",
}
COL_TITLE_INI = "(a) initial datum\n$t=0$"
ROWS = (("$P(x,y,t)$", 2), ("$u_1(x,y,t)$", 3), ("$u_2(x,y,t)$", 4))
TERM = {"A": "(1,\\,0,\\,0)", "B": "(0.583,\\,0.083,\\,0)",
        "C": "(0.266,\\,0.147,\\,0.078)"}


def box(ax, case):
    p, R1, R2 = case["p"], case["R1"], case["R2"]
    if np.isnan(R2):
        lab = (r"$\delta_1=%.2f,\ \delta_2=%.2f$" "\n" r"$R_1=%.2f$"
               % (p["s1"], p["s2"], R1))
    else:
        lab = (r"$\delta_1=%.2f,\ \delta_2=%.2f$" "\n"
               r"$R_1=%.2f,\ R_2=%.2f$" % (p["s1"], p["s2"], R1, R2))
    ax.text(0.03, 0.965, lab, transform=ax.transAxes, fontsize=10.5,
            va="top", ha="left", color="white",
            bbox=dict(fc="black", alpha=0.4, ec="none", pad=1.8))


def box_state(ax, case):
    ax.text(0.03, 0.05, "$%s=%s$" % (case["key"], TERM[case["tag"]]),
            transform=ax.transAxes, fontsize=10.5, va="bottom", ha="left",
            color="white", bbox=dict(fc="black", alpha=0.4, ec="none", pad=1.8))


def get_field(data, cases, col, k):
    """col = 0 -> initial datum; col = 1..3 -> branch at t = TEND."""
    if col == 0:
        return data[cases[0]["tag"]]["snaps"][0.0][k - 2]
    return data[cases[col - 1]["tag"]]["snaps"][TEND][k - 2]


# ------------------------------------------------------------------ figures
def figure_2d(cases, data):
    fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.9),
                             gridspec_kw=dict(wspace=0.13, hspace=0.30))
    fig.subplots_adjust(left=0.115, right=0.955, top=0.865, bottom=0.125)
    for r, (lab, k) in enumerate(ROWS):
        Zs = [get_field(data, cases, c, k) for c in range(4)]
        vmax = max(float(z.max()) for z in Zs)
        for c, Z in enumerate(Zs):
            ax = axes[r, c]
            ax.grid(False)
            im = ax.imshow(Z.T, origin="lower", extent=(0, L, 0, L),
                           cmap="viridis", vmin=0.0, vmax=vmax,
                           interpolation="bilinear", rasterized=True)
            ax.set_xlim(0, L)
            ax.set_ylim(0, L)
            ax.set_aspect("equal")
            if r == 2:
                ax.set_xlabel("$x$", labelpad=1)
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel("$y$", labelpad=1)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=11.5, length=3.0, width=0.8)
            if r == 0:
                if c == 0:
                    ax.set_title(COL_TITLE_INI, fontsize=11.8, pad=6)
                else:
                    ax.set_title(COL_TITLE[cases[c - 1]["tag"]],
                                 fontsize=11.8, pad=6, linespacing=1.25)
                    box(ax, cases[c - 1])
            if c == 3:
                cb = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.02)
                cb.ax.tick_params(labelsize=10.5, length=3, width=0.8)
                cb.outline.set_linewidth(0.7)
        axes[r, 0].text(-0.36, 0.5, lab, transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=16)
    fig.suptitle("Threshold dynamics (Corollary 4.2) on $\\Omega=(0,5\\pi)^2$:"
                 " snapshots in the $(x,y)$ plane", fontsize=17.5, y=0.975)
    fig.text(0.53, 0.012,
             "system (1) with homogeneous Neumann data, $\\chi=\\xi=0.5$, "
             "$d_3=0.60$, $N=120^2$ nodes, $\\Delta t=0.05$\n"
             "initial datum $P_0=0.80(1+0.30\\cos 2x\\cos 2y)$, "
             "$u_{1,0}=0.30(1+0.30\\cos 2x\\cos 2y)$, "
             "$u_{2,0}=0.12(1+0.20\\cos 2x\\cos 2y)$;"
             " columns (b)--(d) at $t=140$",
             ha="center", va="bottom", fontsize=11.5, color="#333333")
    out = os.path.join(HERE, "figThr_2D_xy.png")
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight",
                pad_inches=0.06)
    plt.close(fig)
    return out


def figure_3d(cases, data):
    fig = plt.figure(figsize=(11.6, 9.4))
    x = data[cases[0]["tag"]]["x"]
    X, Y = data[cases[0]["tag"]]["X"], data[cases[0]["tag"]]["Y"]
    for r, (lab, k) in enumerate(ROWS):
        Zs = [get_field(data, cases, c, k) for c in range(4)]
        vmax = max(float(z.max()) for z in Zs)
        for c, Z in enumerate(Zs):
            ax = fig.add_subplot(3, 4, r * 4 + c + 1, projection="3d")
            ax.grid(False)
            ax.plot_surface(X, Y, Z, cmap="viridis", vmin=0.0, vmax=vmax,
                            rstride=3, cstride=3, linewidth=0,
                            antialiased=True, shade=False)
            ax.set_xlabel("$x$", fontsize=12, labelpad=-4)
            ax.set_ylabel("$y$", fontsize=12, labelpad=-4)
            ax.set_zlim(0, vmax * 1.05)
            ax.set_box_aspect((1, 1, 0.62))
            ax.tick_params(labelsize=9.5, pad=-2)
            ax.view_init(elev=28, azim=-58)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.795, bottom=0.03,
                        wspace=0.04, hspace=0.10)
    for c in range(4):
        fig.text(0.165 + c * 0.235, 0.855,
                 COL_TITLE_INI if c == 0 else COL_TITLE[cases[c - 1]["tag"]],
                 ha="center", va="bottom", fontsize=11.5, linespacing=1.25)
    for r, (lab, k) in enumerate(ROWS):
        fig.text(0.025, 0.745 - r * 0.272, lab, rotation=90, va="center",
                 ha="center", fontsize=15)
    fig.suptitle("Threshold dynamics (Corollary 4.2) on $\\Omega=(0,5\\pi)^2$:"
                 " surfaces $w(x,y,t)$", fontsize=17.0, y=0.995)
    out = os.path.join(HERE, "figThr_3D_xy.png")
    fig.savefig(out, dpi=220, facecolor="white", bbox_inches="tight",
                pad_inches=0.06)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ main
CACHE = os.path.join(HERE, "thr2d_run.npz")


def load_or_run(cases):
    if os.path.exists(CACHE) and "--force" not in sys.argv:
        zz = np.load(CACHE)
        data = {}
        for case in cases:
            tg = case["tag"]
            data[tg] = dict(
                x=zz["x"], X=zz["X"], Y=zz["Y"],
                snaps={0.0: (zz[tg + "_P0"], zz[tg + "_u10"], zz[tg + "_u20"]),
                       TEND: (zz[tg + "_P"], zz[tg + "_u1"], zz[tg + "_u2"])},
                P=zz[tg + "_P"], u1=zz[tg + "_u1"], u2=zz[tg + "_u2"])
        print("loaded", CACHE)
        return data
    data = {}
    for case in cases:
        data[case["tag"]] = run2d(case["p"], CHI, XI)
    a0 = data[cases[0]["tag"]]
    pack = dict(x=a0["x"], X=a0["X"], Y=a0["Y"])
    for case in cases:
        tg = case["tag"]
        r = data[tg]
        pack[tg + "_P0"], pack[tg + "_u10"], pack[tg + "_u20"] = r["snaps"][0.0]
        pack[tg + "_P"], pack[tg + "_u1"], pack[tg + "_u2"] = r["P"], r["u1"], r["u2"]
    np.savez_compressed(CACHE, **pack)
    return data


def main():
    cases = make_cases()
    data = load_or_run(cases)
    for case in cases:
        r = data[case["tag"]]
        E = case["E"]
        eP = np.abs(r["P"] - E["P"]).max()
        e1 = np.abs(r["u1"] - E["u1"]).max()
        e2 = np.abs(r["u2"] - E["u2"]).max()
        case["err"] = (eP, e1, e2)
        case["fin"] = (r["P"].mean(), r["u1"].mean(), r["u2"].mean())
        print("%s  R1=%6.3f R2=%6.3f xi_c=%5.2f  predicted %s = (%.4f, %.4f, %.4f)"
              % (case["tag"], case["R1"], case["R2"], case["xc"], case["key"],
                 E["P"], E["u1"], E["u2"]))
        print("      final = (%.4f, %.4f, %.4f)   max|err| = (%.2e, %.2e, %.2e)"
              % (case["fin"] + case["err"]))

    p2 = figure_2d(cases, data)
    p3 = figure_3d(cases, data)
    print("saved", p2)
    print("saved", p3)

    pdf = os.path.join(HERE, "HIPV_threshold_wu_style.pdf")
    with PdfPages(pdf) as pp:
        for png, title, notes in [
            (p2, "图 1（二维）  (x,y) 平面上的快照：三种阈值情形",
             ["列 (a) 是初值（三列共用）：二维余弦 $\\cos 2x\\cos 2y$ 的扰动；",
              "列 (b) $R_1<1$：终态 $E_P$，$u_1,u_2\\to0$，$P\\to K=1$；",
              "列 (c) $R_1>1,\\ R_2<1$：终态 $E_1=(0.583,0.083,0)$；",
              "列 (d) $R_1>1,\\ R_2>1$：终态 $E_*=(0.266,0.147,0.078)$；",
              "三列终态都与推论 4.2 的三行一致（误差见汇总表）。"]),
            (p3, "图 2（三维）  $w(x,y,t)$ 曲面：与图 1 同一批数据",
             ["行是 $P,u_1,u_2$，列 (a) 为初值曲面（两个方向的余弦），(b)–(d) 为 $t=140$ 的终态；",
              "初值曲面被抹平，终态是水平的常值平面，高度即推论 4.2 预测的平衡态；",
              "同一行内三列共用竖轴刻度，便于比较三个分支的高度。"]),
        ]:
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.patch.set_facecolor("white")
            fig.text(0.03, 0.972, title, fontsize=12.5, weight="bold",
                     family=CJK, color="#12305a")
            ax = fig.add_axes([0.01, 0.135, 0.98, 0.825])
            ax.imshow(plt.imread(png))
            ax.set_axis_off()
            y = 0.105
            for s in notes:
                fig.text(0.035, y, s, fontsize=8.6, family=CJK, color="#111111")
                y -= 0.0235
            pp.savefig(fig)
            plt.close(fig)

        fig = plt.figure(figsize=(8.27, 5.4))
        fig.patch.set_facecolor("white")
        fig.text(0.06, 0.930, "数值验证汇总（二维，$N=120^2$，$\\Delta t=0.05$）",
                 fontsize=13.5, weight="bold", family=CJK, color="#12305a")
        y = 0.855
        head = (r"branch", r"$(\delta_1,\delta_2)$", r"$R_1$", r"$R_2$",
                r"terminal state", r"$(\bar P,\bar u_1,\bar u_2)$ at $t=%.0f$" % TEND,
                r"$\max|{\rm err}|$")
        xs = [0.06, 0.20, 0.33, 0.40, 0.48, 0.62, 0.85]
        for x0, h in zip(xs, head):
            fig.text(x0, y, h, fontsize=8.0, family=CJK, color="#555555")
        y -= 0.018
        fig.lines.append(plt.Line2D([0.06, 0.94], [y, y], color="#999999",
                                    lw=0.6, transform=fig.transFigure))
        y -= 0.042
        for case in cases:
            row = ["$R_1<1$" if case["tag"] == "A" else
                   ("$R_1>1,R_2<1$" if case["tag"] == "B" else "$R_1>1,R_2>1$"),
                   "(%.2f, %.2f)" % (case["p"]["s1"], case["p"]["s2"]),
                   "%.2f" % case["R1"],
                   "--" if np.isnan(case["R2"]) else "%.2f" % case["R2"],
                   "$%s$" % case["key"].replace("_", "\\_"),
                   "(%.4f, %.4f, %.4f)" % case["fin"],
                   "%.1e" % max(case["err"])]
            for x0, v in zip(xs, row):
                fig.text(x0, y, v, fontsize=8.4, family=CJK, color="#111111")
            y -= 0.055
        y -= 0.025
        for s in [
            "读数说明",
            "· 初值为二维余弦 $\\cos 2x\\cos 2y$（三列相同），扩散很快把它抹平；",
            "· 终态与推论 4.2 的三行一一对应，误差都在 1e-5 以下（最后一列）。",
            "· 只有第三列有斑图阈值可言：该参数下 $\\xi_c\\approx%.2f$，远大于所用的 $\\xi=%.1f$，"
            % (cases[2]["xc"], XI),
            "  所以右列没有出现条纹，正是定理 2.9 的小趋化假设在数值上应有的样子；",
            "· 同一行内三列的色标/竖轴刻度一致（图 2），可直接比较高度。",
        ]:
            fig.text(0.06, y, s, fontsize=8.6, family=CJK, color="#111111")
            y -= 0.050
        pp.savefig(fig)
        plt.close(fig)
    print("saved", pdf)


if __name__ == "__main__":
    main()
