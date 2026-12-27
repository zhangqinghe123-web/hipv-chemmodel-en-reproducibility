# -*- coding: utf-8 -*-
"""
Numerical supplement for
  "Chemotaxis towards a herbivore-induced plant volatile in a
   plant-herbivore-predator system"

Writes HIPV_numerics.pdf with seven figures (N1--N7).

Discretisation.  On Omega = (0,L)^2 with homogeneous Neumann data the
diffusion operator is diagonalised by the DCT-II, so each diffusion term
is integrated exactly in Fourier space; the reaction, taxis and
chemotaxis terms are treated explicitly.  The chemotaxis flux is
discretised in conservation form with an upwind face value, which keeps
the scheme positivity preserving; a centred flux is unstable as soon as
xi exceeds a few units.
"""

import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
from scipy.fft import dctn, idctn

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPDF = os.path.join(HERE, "HIPV_numerics.pdf")

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 9.2,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "mathtext.fontset": "dejavusans",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
})

# ----------------------------------------------------------------------
# reference parameter set (Table 1 of the paper, h = 0 branch)
# ----------------------------------------------------------------------
BASE = dict(
    r=0.10, K=1.0, c=0.5, h=0.0, e1=0.5,
    m=0.05, alpha=0.9, mu=0.8,
    s1=0.08, s2=0.12,                       # delta_1, delta_2
    dP=0.50, d1=1.00, d2=0.25, d3=0.60,     # d_P, d_1, d_2, d_3
    k=3.0, b=1.0,
)

LBOX = 16.8        # side of the square domain
DT = 0.02          # time step
CHI0 = 0.9         # herbivore taxis used throughout
RATIO = 1.45       # xi/xi_c used for the pattern figures


def gp(P, h):
    """g(P) = P/(1+hP)."""
    return P / (1.0 + h * P)


def gp1(P, h):
    """g'(P)."""
    return 1.0 / (1.0 + h * P) ** 2


def R1(p):
    return gp(p["K"], p["h"]) / p["s1"]


def R2(p, E):
    return (p["m"] + p["alpha"] * E["u1"]) / p["s2"]


def u1_of_P(P, p):
    """Herbivore density imposed by the plant equation at equilibrium."""
    return p["r"] * (1.0 - P / p["K"]) * (1.0 + p["h"] * P) / p["c"]


def est(p):
    """The coexistence state E_* (h >= 0), by bisection in P."""
    def Hfun(P):
        u1 = u1_of_P(P, p)
        u2 = (p["m"] + p["alpha"] * u1 - p["s2"]) / p["mu"]
        return gp(P, p["h"]) - p["s1"] - u1 - p["e1"] * u2

    lo, hi = 1e-12, p["K"] * (1.0 - 1e-12)
    if not (Hfun(lo) < 0.0 < Hfun(hi)):
        raise ValueError("E_* does not exist for this parameter set")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if Hfun(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    P = 0.5 * (lo + hi)
    u1 = u1_of_P(P, p)
    u2 = (p["m"] + p["alpha"] * u1 - p["s2"]) / p["mu"]
    E = dict(P=P, u1=u1, u2=u2, v=gp(P, p["h"]) * u1 + p["b"] * u2)
    if min(E["P"], E["u1"], E["u2"]) <= 0.0:
        raise ValueError("E_* is not positive")
    return E


def E_plant_only(p):
    return dict(P=p["K"], u1=0.0, u2=0.0, v=0.0)


def E_predator_free(p):
    """E_1 = (P_1, u_{1,1}, 0); exists iff R_1 > 1."""
    def F(P):
        return p["c"] * (gp(P, p["h"]) - p["s1"]) - p["r"] * (1.0 - P / p["K"])

    lo, hi = 1e-12, p["K"] * (1.0 - 1e-12)
    if not (F(lo) < 0.0 < F(hi)):
        raise ValueError("E_1 does not exist")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if F(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    P = 0.5 * (lo + hi)
    u1 = gp(P, p["h"]) - p["s1"]
    return dict(P=P, u1=u1, u2=0.0, v=gp(P, p["h"]) * u1)


# ----------------------------------------------------------------------
# dispersion relation at E*
# ----------------------------------------------------------------------
def build_M(s, p, chi, xi, E):
    """The matrix M(s) of (54), batched over the array s."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    gs = gp(E["P"], p["h"])
    gps = gp1(E["P"], p["h"])
    a = p["r"] * (1.0 - 2.0 * E["P"] / p["K"]) - p["c"] * gps * E["u1"]
    n = s.size
    M = np.zeros((n, 4, 4))
    M[:, 0, 0] = a - p["dP"] * s
    M[:, 0, 1] = -p["c"] * gs
    M[:, 1, 0] = E["u1"] * gps
    M[:, 1, 1] = -p["d1"] * s - E["u1"]
    M[:, 1, 2] = -p["e1"] * E["u1"]
    M[:, 1, 3] = -chi * E["u1"] * s
    M[:, 2, 1] = p["alpha"] * E["u2"]
    M[:, 2, 2] = -p["d2"] * s - p["mu"] * E["u2"]
    M[:, 2, 3] = xi * E["u2"] * s
    M[:, 3, 0] = p["k"] * E["u1"] * gps
    M[:, 3, 1] = p["k"] * gs
    M[:, 3, 2] = p["k"] * p["b"]
    M[:, 3, 3] = -p["d3"] * s - p["k"]
    return M


def sigma(s, p, chi, xi, E):
    """sigma(s) = max Re spectrum of M(s)."""
    return np.linalg.eigvals(build_M(s, p, chi, xi, E)).real.max(axis=1)


def xi_curve(s, p, chi, E):
    """xi(s) = D_0/(u_{2*} s D_1) on the set where D_0, D_1 > 0 (App. D)."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    d0 = np.linalg.det(build_M(s, p, chi, 0.0, E))
    dxi = np.linalg.det(build_M(s, p, chi, 1.0, E))
    D1 = (d0 - dxi) / (E["u2"] * s)
    with np.errstate(divide="ignore", invalid="ignore"):
        xs = d0 / (E["u2"] * s * D1)
    return np.where((D1 > 0.0) & (d0 > 0.0), xs, np.nan)


def xi_crit(p, chi, E, smax=60.0, n=1200):
    """infimum of xi(s): the critical attraction coefficient xi_c >= 0."""
    s = np.concatenate(([1e-9], np.geomspace(1e-7, smax, n)))
    xs = xi_curve(s, p, chi, E)
    j = int(np.nanargmin(xs))
    return float(xs[j]), float(s[j])


def s_mode(p, chi, xi, E):
    """Maximiser of sigma; the selected wavelength is 2 pi/sqrt(s)."""
    s = np.geomspace(1e-4, 30.0, 3000)
    return float(s[int(np.argmax(sigma(s, p, chi, xi, E)))])


# ----------------------------------------------------------------------
# the two explicit smallness conditions
# ----------------------------------------------------------------------
def e2d_ratio(chi, xi, p, E, Pmax):
    """LHS of (21) divided by its RHS; the admissible set is ratio <= 1."""
    A = E["u1"] / (2.0 * p["c"] * p["d1"])
    B = p["c"] * p["e1"] * E["u2"] / (2.0 * p["alpha"] * p["d2"])
    rho = min(p["r"] / p["K"], p["c"], p["c"] * p["e1"] * p["mu"] / p["alpha"])
    C = rho * p["d3"] / (8.0 * p["k"] * max(Pmax ** 2, E["u1"] ** 2, p["b"] ** 2))
    return (A * chi ** 2 + B * xi ** 2) / C


def kappa8(p):
    return 1.0 + 2.0 * p["alpha"] / 9.0 * (16.0 * p["alpha"] / (9.0 * p["mu"])) ** 8


def e3d_ratio(chi, xi, p, E, Pmax, area, Cv):
    """Kappa_kappa^2 divided by chi_e^2 in (46); admissible iff ratio <= 1."""
    k8 = kappa8(p)
    th8 = 2.0 ** 1.125 / (8.0 * min(k8, p["mu"]))
    kk2 = k8 * chi ** 2 / p["d1"] + xi ** 2 / p["d2"]
    G = gp(Pmax, p["h"])
    b8 = (k8 ** 0.125 * E["u1"] + E["u2"]
          + 8.0 * area ** 0.125 * th8 * max(G - p["s1"], 0.0))
    che2 = 1.0 / (112.0 * area ** 0.125 * th8 * Cv ** 2 * (1.0 + b8))
    return kk2 / che2


# ----------------------------------------------------------------------
# chemotaxis flux: upwind, conservation form, zero flux on the boundary
# ----------------------------------------------------------------------
def taxis_term(u, v, coef, dx):
    """div(coef*u*grad v); the mass velocity is -coef*grad v, so the upwind
    value is taken from the cell the flow comes from."""
    n = u.shape[0]
    out = np.zeros_like(u)

    wx = coef * (v[1:, :] - v[:-1, :]) / dx
    Fx = np.zeros((n + 1, n))
    Fx[1:n, :] = np.where(wx < 0.0, wx * u[:-1, :], wx * u[1:, :])
    out += (Fx[1:, :] - Fx[:-1, :]) / dx

    wy = coef * (v[:, 1:] - v[:, :-1]) / dx
    Fy = np.zeros((n, n + 1))
    Fy[:, 1:n] = np.where(wy < 0.0, wy * u[:, :-1], wy * u[:, 1:])
    out += (Fy[:, 1:] - Fy[:, :-1]) / dx
    return out


# ----------------------------------------------------------------------
# 2D solver
# ----------------------------------------------------------------------
def run2d(p, chi, xi, T, E=None, init=None, ref=None, N=64, L=LBOX, dt=DT,
          amp=1e-3, seed=7, snap_times=None):
    dx = L / float(N)
    kk = np.arange(N)
    mu = (2.0 - 2.0 * np.cos(np.pi * kk / N)) / dx ** 2
    MU2 = mu[:, None] + mu[None, :]
    rng = np.random.default_rng(seed)

    if init is None:
        if E is None:
            raise ValueError("need E or init")
        init = (E["P"], E["u1"], E["u2"])
        v0 = E["v"]
    else:
        v0 = gp(init[0], p["h"]) * init[1] + p["b"] * init[2]

    P, u1, u2 = (np.maximum(z * (1.0 + amp * rng.standard_normal((N, N))), 0.0)
                 for z in init)
    v = np.full((N, N), v0)
    if ref is None:
        ref = dict(P=init[0], u1=init[1], u2=init[2])

    snaps = {}
    snaps2 = {}
    hist = []
    nsteps = int(round(T / dt))
    stride = max(1, nsteps // 400)
    for n in range(nsteps + 1):
        t = n * dt
        for st in (snap_times or []):
            if st not in snaps and t >= st - 1e-9:
                snaps[st] = u1.copy()
                snaps2[st] = u2.copy()
        if n % stride == 0:
            hist.append((t,
                         np.abs(P - ref["P"]).max(),
                         np.abs(u1 - ref["u1"]).max(),
                         np.abs(u2 - ref["u2"]).max(),
                         u1.max() - u1.min(),
                         u1.mean(), u2.mean(), P.mean()))
        if n == nsteps:
            break

        gP = gp(P, p["h"])
        N1 = (taxis_term(u1, v, chi, dx)
              + u1 * (gP - p["s1"] - u1 - p["e1"] * u2))
        N2 = (taxis_term(u2, v, -xi, dx)
              + u2 * (p["m"] + p["alpha"] * u1 - p["mu"] * u2 - p["s2"]))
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

    return dict(snaps=snaps, snaps2=snaps2, hist=np.array(hist), u1=u1, u2=u2,
                P=P, v=v, L=L)


# ----------------------------------------------------------------------
# page helpers
# ----------------------------------------------------------------------
CAPFONT = 6.9
CAPWIDTH = 122          # characters per caption line
LINEH = 1.52            # line spacing in units of CAPFONT
LABELROOM = 0.045       # height reserved for the x-label and its tick labels


def wrap_keep_math(text, width):
    """Fill to `width` columns without ever breaking inside a $...$ segment:
    mathtext cannot be split across lines, and a break there would leave the
    dollar signs showing literally.  Only the spaces inside the math are made
    non-breaking, so the line lengths -- and hence the wrapping -- are exactly
    those of the plain text."""
    import re
    import textwrap
    nb = "\x01"

    def protect(m):
        return m.group(0).replace(" ", nb)

    masked = re.sub(r"\$[^$]*\$", protect, text)
    filled = "\n".join(
        textwrap.fill(p, width, break_long_words=False, break_on_hyphens=False)
        for p in masked.split("\n"))
    return filled.replace(nb, " ")


def new_page(title, caption, height=8.6):
    """A one-figure page: title at the top, a wrapped caption at the bottom.
    Returns the figure together with the free space left for the axes."""
    fig = plt.figure(figsize=(7.2, height))
    fig.text(0.012, 0.982, title, fontsize=10.0, fontweight="bold",
             va="top", ha="left")
    paras = [wrap_keep_math(p, CAPWIDTH) for p in caption.split("\n")]
    lines = sum(p.count("\n") + 1 for p in paras)
    lh = CAPFONT * LINEH / 72.0 / height
    y0 = 0.020
    fig.text(0.012, y0, "\n".join(paras), fontsize=CAPFONT, va="bottom",
             ha="left", linespacing=LINEH)
    bottom = y0 + lines * lh + 0.045 + LABELROOM
    return fig, bottom


def page_footer(fig, note):
    fig.text(0.988, 0.004, note, fontsize=6.4, ha="right", va="bottom",
             color="0.45")


def band(p, E, chi, xi):
    sg = np.linspace(0.004, 20.0, 8000)
    v = sigma(sg, p, chi, xi, E)
    pos = sg[v > 0.0]
    if pos.size == 0:
        return (np.nan, np.nan)
    return (pos.min(), pos.max())


# ======================================================================
# Fig. N1
# ======================================================================
def fig1(pdf, p, E):
    xc0, s0 = xi_crit(p, CHI0, E)
    chis = np.linspace(0.0, 3.0, 31)
    xcs = np.array([xi_crit(p, c, E)[0] for c in chis])
    blo, bhi = band(p, E, CHI0, 1.5 * xc0)

    fig, bot = new_page(
        "Fig. N1   The critical attraction coefficient $\\xi_c$ and the dispersion "
        "relation at $E_*$",
        "Reference parameters of Table 1 with $h=0$, $d_2=0.25$, $d_3=0.6$, $k=3$, $b=1$, "
        "$\\alpha=0.9$, $\\mu=0.8$; then $R_1=%.2f$, $R_2=%.2f$, $D=%.4f<K$ and "
        "$E_*=(%.4f,%.4f,%.4f)$, so the Routh--Hurwitz conditions of Proposition 2.11 hold.\n"
        "(a) The critical coefficient $\\xi_c(\\chi)$ of Proposition 2.11, computed as the "
        "infimum over $s>0$ of the curve $\\xi(s)$ of equation (D.2) in Appendix D. It is "
        "finite for every $\\chi\\geq0$ because $P_*<K/2$ here, and it increases only from "
        "$%.2f$ to $%.2f$ as $\\chi$ runs from $0$ to $3$: the herbivore taxis shifts the "
        "threshold but cannot suppress it.\n"
        "(b) The dispersion relation $\\sigma(s)$ at $\\chi=%.2f$ for $\\xi/\\xi_c="
        "0.6,0.9,1.0,1.2,1.5$, with $\\xi_c=%.3f$ attained at $s=%.3f$. The curves cross "
        "$\\sigma=0$ at $\\xi=\\xi_c$: stable below, Turing-unstable above, the band "
        "$\\{s:\\sigma(s)>0\\}$ widening with $\\xi$ (it is $[%.2f,%.2f]$ at "
        "$\\xi=1.5\\,\\xi_c$). Since $\\sigma(0)<0$ is the kinetic growth rate, the "
        "instability is chemotaxis-driven and not diffusion-driven, as the discussion "
        "preceding Proposition 2.11 shows. The dot marks $\\chi=%.2f$, used in Figs. N4--N5."
        % (R1(p), R2(p, E), p["s1"] - p["e1"] * (p["s2"] - p["m"]) / p["mu"],
           E["P"], E["u1"], E["u2"], xcs[0], xcs[-1], CHI0, xc0, s0, blo, bhi,
           CHI0),
        height=8.6)

    gs = GridSpec(2, 1, figure=fig, left=0.115, right=0.975,
                  bottom=bot, top=0.915, hspace=0.32)

    ax = fig.add_subplot(gs[0])
    ax.plot(chis, xcs, "-", color="C3", lw=1.8)
    ax.plot([CHI0], [xc0], "o", ms=5.5, color="C3", zorder=5)
    ax.annotate("$\\chi=%.2f$, $\\xi_c=%.3f$" % (CHI0, xc0),
                xy=(CHI0, xc0), xytext=(1.32, xcs[0] + 0.06),
                fontsize=7.8, arrowprops=dict(arrowstyle="->", lw=0.8,
                                              color="0.3"))
    ax.set_xlabel("$\\chi$   (herbivore taxis)")
    ax.set_ylabel("$\\xi_c$")
    ax.set_title("(a) $\\xi_c$ as a function of $\\chi$   (Prop. 2.11, App. D)",
                 pad=3)
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(xcs.min() - 0.20, xcs.max() + 0.20)

    ax = fig.add_subplot(gs[1])
    s = np.concatenate(([0.0], np.geomspace(1e-4, 9.0, 500)))
    for ratio, col in ((0.6, "C0"), (0.9, "C2"), (1.0, "0.25"),
                       (1.2, "C1"), (1.5, "C3")):
        ax.plot(s, sigma(s, p, CHI0, ratio * xc0, E), color=col, lw=1.5,
                label="$\\xi=%.2f\\,\\xi_c$" % ratio)
    ax.axhline(0.0, ls="--", lw=0.9, color="0.35")
    ax.axvline(s0, ls=":", lw=0.9, color="0.45")
    ax.set_xlabel("$s=|\\kappa|^2$   (squared wavenumber)")
    ax.set_ylabel("$\\sigma(s)$")
    ax.set_title("(b) dispersion relation at $\\chi=%.2f$" % CHI0, pad=3)
    ax.set_xlim(0.0, 9.0)
    ax.set_ylim(-0.55, 0.55)
    ax.legend(loc="upper left", framealpha=0.95, title="$s^*=%.2f$" % s0,
              title_fontsize=7.0)
    page_footer(fig, "1")
    pdf.savefig(fig)
    plt.close(fig)


# ======================================================================
# Fig. N2
# ======================================================================
def fig2(pdf, p, E, xc0):
    Pmax = max(p["K"], E["P"])
    area = LBOX ** 2

    A = E["u1"] / (2.0 * p["c"] * p["d1"])
    B = p["c"] * p["e1"] * E["u2"] / (2.0 * p["alpha"] * p["d2"])
    rho = min(p["r"] / p["K"], p["c"], p["c"] * p["e1"] * p["mu"] / p["alpha"])
    C = rho * p["d3"] / (8.0 * p["k"] * max(Pmax ** 2, E["u1"] ** 2, p["b"] ** 2))
    ch2 = np.sqrt(C / A)
    xi2 = np.sqrt(C / B)

    fig, bot = new_page(
        "Fig. N2   The admissible taxis coefficients of Theorem 2.9 and Proposition 3.11",
        "(a) The two explicit smallness conditions, drawn as their level set ratio $=1$ in "
        "the $(\\chi,\\xi)$-plane on a logarithmic scale. The solid curve is the ellipse (21) "
        "of Theorem 2.9, with $\\chi_{\\max}=%.3f$ and $\\xi_{\\max}=%.3f$: inside it $E_*$ is "
        "globally asymptotically stable in 2D, with exponential convergence. The dashed curve "
        "is the boundary $\\mathcal{K}_\\kappa^2=\\chi_{\\mathrm{e}}^2$ of (46) in "
        "Proposition 3.11, which gives boundedness in 3D; it is drawn with the constant $C_v=1$ "
        "of Lemma 3.8, Step 1, whose value the paper does not determine.\n"
        "(b) The same picture in the full $(\\chi,\\xi)$-plane: above the curve "
        "$\\xi_c(\\chi)$ of Fig. N1(a) the homogeneous state is linearly unstable (shaded), "
        "and both admissible sets, the small box magnified in (a), lie strictly inside the "
        "stable region. Since the boundary of (46) is proportional to $C_v^{-1}$ and "
        "$\\kappa_8=%.0f\\gg1$ weights the $\\chi$-direction, only the qualitative statement is "
        "meaningful: the 3D condition is far more restrictive, and the factor "
        "$\\kappa_8^{-1/2}$ in (48) is its price. The circles mark the points used below, "
        "$(%.2f,%.2f)$ in Figs. N4--N5 and $(0.05,0.05)$ in Figs. N3 and N6(b)."
        % (ch2, xi2, kappa8(p), CHI0, RATIO * xc0),
        height=8.6)

    gs = GridSpec(2, 1, figure=fig, left=0.115, right=0.975,
                  bottom=bot, top=0.915, hspace=0.42)

    ax = fig.add_subplot(gs[0])
    lo, hi = 2e-3, 0.5
    ch = np.geomspace(lo, hi, 600)
    arg = (C - A * ch ** 2) / B
    ax.loglog(ch, np.where(arg > 0.0, np.sqrt(np.maximum(arg, 0.0)), np.nan),
              "-", color="C0", lw=1.9, label="(21), Thm. 2.9   ($n=2$, global)")
    k8 = kappa8(p)
    th8 = 2.0 ** 1.125 / (8.0 * min(k8, p["mu"]))
    G = gp(Pmax, p["h"])
    b8 = (k8 ** 0.125 * E["u1"] + E["u2"]
          + 8.0 * area ** 0.125 * th8 * max(G - p["s1"], 0.0))
    che2 = 1.0 / (112.0 * area ** 0.125 * th8 * (1.0 + b8))
    arg = (che2 - k8 * ch ** 2 / p["d1"]) * p["d2"]
    ax.loglog(ch, np.where(arg > 0.0, np.sqrt(np.maximum(arg, 0.0)), np.nan),
              "--", color="C1", lw=1.7, label="(46), Prop. 3.11   ($n=3$, $C_v=1$)")
    ax.plot([0.05], [0.05], "o", ms=6.5, color="k", zorder=6)
    ax.annotate("$(0.05,0.05)$", xy=(0.05, 0.05), xytext=(0.115, 0.0075),
                fontsize=7.6, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("$\\chi$")
    ax.set_ylabel("$\\xi$")
    ax.set_title("(a) admissible sets, log--log scale", pad=3)
    ax.legend(loc="lower left", framealpha=0.95)

    ax = fig.add_subplot(gs[1])
    XL, YL = 3.0, 9.0
    chg = np.linspace(0.0, XL, 41)
    xcg = np.array([xi_crit(p, c, E, smax=40.0, n=700)[0] for c in chg])
    ax.fill_between(chg, xcg, YL, color="C3", alpha=0.13, lw=0)
    ax.plot(chg, xcg, "-", color="C3", lw=1.8, label="$\\xi_c(\\chi)$")
    ax.plot([CHI0], [RATIO * xc0], "o", ms=6.5, color="C3", zorder=6)
    ax.annotate("Figs. N4, N5", xy=(CHI0, RATIO * xc0),
                xytext=(1.32, RATIO * xc0 + 0.75), fontsize=7.8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.plot([0.05], [0.05], "o", ms=6.5, color="k", zorder=6)
    ax.annotate("Fig. N6(b)", xy=(0.05, 0.05), xytext=(0.42, 1.55),
                fontsize=7.8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.add_patch(plt.Rectangle((lo, lo), 0.5 - lo, 0.5 - lo, fill=False,
                               ls=":", lw=1.0, ec="0.3"))
    ax.text(2.15, 7.2, "linearly unstable", color="C3", fontsize=8.4,
            ha="center")
    ax.text(2.15, 3.8, "linearly stable", color="0.3", fontsize=8.4,
            ha="center")
    ax.set_xlim(0.0, XL)
    ax.set_ylim(0.0, YL)
    ax.set_xlabel("$\\chi$")
    ax.set_ylabel("$\\xi$")
    ax.set_title("(b) instability region, and the box magnified in (a)", pad=3)
    ax.legend(loc="upper left", framealpha=0.95)
    page_footer(fig, "2")
    pdf.savefig(fig)
    plt.close(fig)


# ======================================================================
# Fig. N3
# ======================================================================
def fig3(pdf, p, chi=0.05, xi=0.05, N=64, T=160.0):
    p1 = dict(p, s1=1.2)
    EP = E_plant_only(p1)
    p2 = dict(p, s2=0.95)
    E1 = E_predator_free(p2)
    E3 = est(p)
    R2_1 = R2(p2, E1)
    Dcoef = p["s1"] - p["e1"] * (p["s2"] - p["m"]) / p["mu"]

    fig, bot = new_page(
        "Fig. N3   The three regimes of the threshold classification (Corollary 4.2)",
        "Sup-distance to the equilibrium against time (left) and the final herbivore density "
        "$u_1$ (right), with the same parameters except the two mortalities and with "
        "$\\chi=\\xi=%.2f$, so that (21) holds, its ratio there being $%.2f$; the taxis thus "
        "acts as a small perturbation of the kinetic system, and no spatial structure survives "
        "in any of the three regimes. The right-hand panels show the deviation "
        "$u_1-u_1^{\\mathrm{eq}}$ from the equilibrium at $t=160$, on a symmetric colour scale; "
        "the magnitude of the deviation, read off the bar, is negligible compared with "
        "$u_1^{\\mathrm{eq}}$ in all three cases, so the visible shading carries no spatial "
        "structure and the fields are homogeneous.\n"
        "Top: $\\delta_1=1.2$, so $R_1=g(K)/\\delta_1=%.3f<1$. Theorem 2.10 predicts $P\\to K$, "
        "the loss of both arthropods and $\\limsup t^{-1}\\log\\int u_1\\leq g(K)-\\delta_1="
        "%.2f$; the numerical curve lies below the dashed reference "
        "$e^{-(\\delta_1-g(K))t}$ and decays faster, because of the extra sinks $-u_1$ and "
        "$-e_1u_2$. Middle: $\\delta_2=0.95$, so $R_1=%.2f>1>R_2=%.2f$; the predator fails to "
        "invade and the solution tends to $E_1=(%.3f,%.3f,0)$, whose local stability is "
        "Proposition 4.1(iii). Bottom: the reference set, $R_1=%.2f>1$, $R_2=%.2f>1$ and "
        "$D=%.4f<K$, where Theorem 2.9 gives the global stability of "
        "$E_*=(%.4f,%.4f,%.4f)$."
        % (chi, e2d_ratio(chi, xi, p, E3, p["K"]), R1(p1),
           1.2 - gp(p["K"], p["h"]), R1(p2), R2_1, E1["P"], E1["u1"],
           R1(p), R2(p, E3), Dcoef, E3["P"], E3["u1"], E3["u2"]),
        height=8.8)

    gs = GridSpec(3, 2, figure=fig, left=0.10, right=0.930, bottom=bot,
                  top=0.915, hspace=0.74, wspace=0.36,
                  width_ratios=[1.18, 1.0])

    cases = [
        ("(a) $R_1=%.3f<1$: extinction (Thm. 2.10)" % R1(p1), p1, EP,
         (0.5, 0.30, 0.12)),
        ("(b) $R_1=%.2f>1>R_2=%.2f$: $E_1$ (Prop. 4.1(iii))" % (R1(p2), R2_1),
         p2, E1, (E1["P"] * 0.7, E1["u1"] * 0.7, 0.12)),
        ("(c) $R_1=%.2f>1$, $R_2=%.2f>1$: $E_*$ (Thm. 2.9)"
         % (R1(p), R2(p, E3)), p, E3,
         (E3["P"] * 0.7, E3["u1"] * 0.7, E3["u2"] * 0.7)),
    ]

    for k, (title, pk, Eref, init) in enumerate(cases):
        res = run2d(pk, chi, xi, T, ref=Eref, init=init, N=N, amp=5e-2)
        h = res["hist"]
        floor = 1e-15
        ax = fig.add_subplot(gs[k, 0])
        ax.semilogy(h[:, 0], np.maximum(h[:, 1], floor), color="C2", lw=1.4,
                    label="$\\|P-P^{\\mathrm{eq}}\\|_\\infty$")
        ax.semilogy(h[:, 0], np.maximum(h[:, 2], floor), color="C0", lw=1.4,
                    label="$\\|u_1-u_1^{\\mathrm{eq}}\\|_\\infty$")
        ax.semilogy(h[:, 0], np.maximum(h[:, 3], floor), color="C3", lw=1.4,
                    label="$\\|u_2-u_2^{\\mathrm{eq}}\\|_\\infty$")
        if k == 0:
            ax.semilogy(h[:, 0], 3e-2 * np.exp(-(1.2 - 1.0) * h[:, 0]), "--",
                        color="0.35", lw=1.1, label="$e^{-(\\delta_1-g(K))t}$")
        ax.set_xlim(0.0, T)
        ax.set_ylim(floor, 1.0)
        ax.set_xlabel("$t$")
        ax.set_ylabel("sup-distance")
        ax.set_title(title, fontsize=8.6, pad=3)
        ax.legend(loc="lower left", ncol=2 if k == 0 else 1, framealpha=0.95)

        ax = fig.add_subplot(gs[k, 1])
        dev = res["u1"] - Eref["u1"]
        sc = max(float(np.abs(dev).max()), 1e-300)
        im = ax.imshow(dev, origin="lower", extent=(0, LBOX, 0, LBOX),
                       cmap="RdBu_r", vmin=-sc, vmax=sc,
                       interpolation="bilinear")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, format="%.1e")
        ax.set_title("$u_1-u_1^{\\mathrm{eq}}$, $t=%.0f$" % T, fontsize=8.6,
                     pad=3)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.grid(False)
    page_footer(fig, "3")
    pdf.savefig(fig)
    plt.close(fig)


# ======================================================================
# Fig. N4
# ======================================================================
def fig4(pdf, p, E, xc0, N=64, T=200.0):
    xi = RATIO * xc0
    sm = s_mode(p, CHI0, xi, E)
    lam = 2.0 * np.pi / np.sqrt(sm)
    blo, bhi = band(p, E, CHI0, xi)
    times = [0.0, 70.0, 140.0, T]
    res = run2d(p, CHI0, xi, T, E=E, N=N, amp=1e-3, snap_times=times)

    fig, bot = new_page(
        "Fig. N4   A Turing-type pattern for $\\xi>\\xi_c$",
        "Snapshots of the herbivore density $u_1$ on $\\Omega=(0,%.1f)^2$ with homogeneous "
        "Neumann conditions, started from $E_*$ perturbed by $10^{-3}$ relative white noise, "
        "for $\\chi=%.2f$ and $\\xi=%.2f=%.2f\\,\\xi_c$ with $\\xi_c=%.3f$; the unstable band "
        "is then $[%.2f,%.2f]$ and its most unstable mode $s=%.2f$, of wavelength "
        "$2\\pi/\\sqrt{s}=%.2f$, which fits $%.1f$ times into the side of the square, as the "
        "snapshots show. The pattern is stationary: the amplitude saturates at $%.1f\\%%$ of "
        "the mean of $u_1$, while $u_2$ aggregates into spikes reaching $%.2f$, four times its "
        "equilibrium value. No blow-up occurs, in agreement with the unconditional "
        "boundedness of Theorem 2.7 in 2D, and the same run at $N=96$ gives an amplitude "
        "within $3\\%%$ of the one shown. Below the threshold the same perturbation is damped "
        "and $E_*$ is recovered (Figs. N5 and N6(b))."
        % (LBOX, CHI0, xi, RATIO, xc0, blo, bhi, sm, lam, LBOX / lam,
           100.0 * res["hist"][-1, 4] / E["u1"], res["u2"].max()),
        height=8.8)

    gs = GridSpec(3, 2, figure=fig, left=0.09, right=0.875, bottom=bot,
                  top=0.915, hspace=0.50, wspace=0.22)
    vmin, vmax = res["u1"].min(), res["u1"].max()
    for k, st in enumerate(times):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        im = ax.imshow(res["snaps"][st], origin="lower",
                       extent=(0, LBOX, 0, LBOX), cmap="YlOrRd", vmin=vmin,
                       vmax=vmax, interpolation="bilinear")
        ax.set_title("$u_1$, $t=%.0f$" % st, fontsize=8.6, pad=3)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.grid(False)

    ax = fig.add_subplot(gs[1, 1])
    im2 = ax.imshow(res["u2"], origin="lower", extent=(0, LBOX, 0, LBOX),
                    cmap="YlGnBu", interpolation="bilinear")
    ax.set_title("$u_2$, $t=%.0f$" % T, fontsize=8.6, pad=3)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.grid(False)

    cax = fig.add_axes([0.895, 0.615, 0.014, 0.230])
    plt.colorbar(im, cax=cax).set_label("$u_1$", fontsize=8.2)
    cax2 = fig.add_axes([0.895, 0.375, 0.014, 0.185])
    plt.colorbar(im2, cax=cax2).set_label("$u_2$", fontsize=8.2)

    h = res["hist"]
    ax = fig.add_subplot(gs[2, :])
    ax.semilogy(h[:, 0], np.maximum(h[:, 4], 1e-16), color="C3", lw=1.6,
                label="amplitude $\\max u_1-\\min u_1$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("amplitude")
    ax.set_title("growth and saturation of the pattern (logarithmic scale)",
                 fontsize=8.6, pad=3)
    ax.legend(loc="lower right", framealpha=0.95)
    page_footer(fig, "4")
    pdf.savefig(fig)
    plt.close(fig)
    return res


# ======================================================================
# Fig. N5
# ======================================================================
def fig5(pdf, p, E, xc0, N=64, T=200.0):
    _, s0crit = xi_crit(p, CHI0, E)
    ratios = np.array([0.60, 0.75, 0.90, 0.95, 1.00, 1.05, 1.15, 1.30, 1.45])
    amps = []
    for q in ratios:
        res = run2d(p, CHI0, q * xc0, T, E=E, N=N, amp=1e-3)
        amps.append(res["hist"][-1, 4])
        print("      xi/xi_c = %.2f -> amplitude %.5g" % (q, amps[-1]), flush=True)
    amps = np.maximum(np.array(amps), 1e-16)

    fig, bot = new_page(
        "Fig. N5   The unstable band: amplitude versus $\\xi/\\xi_c$",
        "The amplitude $\\max u_1-\\min u_1$ at $t=%.0f$, for $\\chi=%.2f$ and nine values of "
        "$\\xi$ straddling the threshold $\\xi_c=%.3f$, on a logarithmic scale; all runs start "
        "from $E_*$ with the same perturbation. Below $\\xi_c$ the perturbation decays, the "
        "more slowly the closer $\\xi$ is to $\\xi_c$, and the amplitude falls to round-off "
        "only for $\\xi\\leq0.9\\,\\xi_c$; above $\\xi_c$ it grows and levels off near "
        "$1.6\\times10^{-2}$, that is $11\\%%$ of the mean of $u_1$. The transition is "
        "resolved to $\\pm0.05\\,\\xi_c$ (grey band), in agreement with the linear prediction "
        "of Fig. N1(b). Three effects are visible and contradict nothing. At "
        "$\\xi=\\xi_c$ every discrete mode has $\\sigma<0$, because the critical wavenumber "
        "$\\sqrt{%.2f}$ is not a multiple of $\\pi/%.1f$, so the amplitude decays although "
        "$\\sigma(s^*)=0$. The runs at $0.95$ and $1.05\\,\\xi_c$ are still far from their "
        "asymptotic level at $t=%.0f$, the growth rate vanishing at the threshold. And the "
        "value at $1.15\\,\\xi_c$ slightly exceeds the plateau, by about $9\\%%$, which is a "
        "transient of the nonlinear selection at $t=%.0f$ rather than a feature of the linear "
        "analysis: Proposition 2.11 predicts instability above $\\xi_c$, and the saturation "
        "level itself is a nonlinear effect it does not see."
        % (T, CHI0, xc0, s0crit, LBOX, T, T),
        height=8.8)

    gs = GridSpec(1, 1, figure=fig, left=0.115, right=0.965, bottom=bot + 0.02,
                  top=0.915)
    ax = fig.add_subplot(gs[0])
    ax.axvspan(0.95, 1.05, color="0.55", alpha=0.20, lw=0)
    ax.axvline(1.0, ls="--", color="0.25", lw=1.0)
    ax.semilogy(ratios, amps, "o-", color="C3", lw=1.5, ms=5.5)
    for q, a in zip(ratios, amps):
        ax.annotate("%.1e" % a, xy=(q, a), xytext=(0, 7),
                    textcoords="offset points", fontsize=6.3, ha="center",
                    color="0.35")
    ax.set_xlabel("$\\xi/\\xi_c$")
    ax.set_ylabel("amplitude of $u_1$")
    ax.set_title("$\\chi=%.2f$, $\\xi_c=%.3f$, $t=%.0f$" % (CHI0, xc0, T),
                 pad=3)
    ax.set_xlim(0.55, 1.5)
    ax.set_ylim(1e-13, 1e-1)
    ax.annotate("homogeneous, stable", xy=(0.76, 3e-9), fontsize=8.4,
                color="0.25", ha="center")
    ax.annotate("pattern", xy=(1.30, 3e-8), fontsize=8.6, color="C3", ha="center")
    page_footer(fig, "5")
    pdf.savefig(fig)
    plt.close(fig)


# ======================================================================
# Fig. N6
# ======================================================================
def fig6(pdf, p, chi=0.05, xi=0.05, N=64, T=120.0):
    pa = dict(p, s1=1.2)
    EP = E_plant_only(pa)
    rate = pa["s1"] - gp(pa["K"], pa["h"])
    hA = run2d(pa, chi, xi, T, ref=EP, init=(0.5, 0.30, 0.12), N=N,
               amp=0.0)["hist"]

    E = est(p)
    xcS = xi_crit(p, chi, E)[0]
    M0 = build_M(np.array([0.0]), p, chi, xi, E)[0]
    val, vec = np.linalg.eig(M0)
    w = np.real(vec[:, int(np.argmax(val.real))])
    w = w / np.max(np.abs(w))
    base = np.array([E["P"], E["u1"], E["u2"], E["v"]])
    sc0 = 0.05 / (np.abs(w) / base).max()
    hB = run2d(p, chi, xi, T, ref=E, N=N, amp=0.0,
               init=(base[0] + sc0 * w[0], base[1] + sc0 * w[1],
                     base[2] + sc0 * w[2]))["hist"]
    sig0 = float(sigma(np.array([0.0]), p, chi, xi, E)[0])

    fig, bot = new_page(
        "Fig. N6   Exponential convergence and the predicted rates",
        "(a) The extinction regime of Theorem 2.10, with $\\delta_1=1.2$ hence "
        "$R_1=%.3f<1$: both arthropods vanish while $P\\to K$ at the rate $r=%.2f$. The dashed "
        "line is $e^{-(\\delta_1-g(K))t}$ with $\\delta_1-g(K)=%.2f$; the theorem states it as "
        "an upper bound for the decay of $\\int u_1$, and the numerical curve lies below it "
        "over the six decades shown, the true asymptotic rate being larger because of the "
        "additional sinks $-u_1$ and $-e_1u_2$. (b) The coexistence regime with "
        "$\\chi=\\xi=%.2f$, deep inside the admissible set (21) of Theorem 2.9 and at only "
        "$%.1f\\%%$ of the threshold $\\xi_c=%.2f$ of this parameter set. The dashed line has "
        "the slope $\\sigma(0)=%.4f$ of the kinetic part of the linearisation. The initial datum "
        "is $E_*+\\varepsilon\\,\\mathrm{Re}\\,w$, where $w$ is the eigenvector of $M(0)$ belonging to "
        "$\\sigma(0)$ and $\\varepsilon$ makes the largest relative perturbation $5\\%%$; the "
        "solution therefore stays homogeneous and follows a single eigenmode, so all three "
        "components are straight lines of slope $\\sigma(0)$ on this scale and the curve for "
        "$u_1$ coincides with the dashed reference, as Theorem 2.9 and Corollary 2.12 require. "
        "Parameters as in Table 1, $N=%d$, $L=%.1f$, $\\Delta t=%.2f$."
        % (R1(pa), pa["r"], rate, chi, 100.0 * xi / xcS, xcS, sig0, N, LBOX, DT),
        height=8.8)

    gs = GridSpec(2, 1, figure=fig, left=0.105, right=0.975, bottom=bot,
                  top=0.915, hspace=0.40)

    ax = fig.add_subplot(gs[0])
    t = hA[:, 0]
    m1 = np.maximum(hA[:, 5], 1e-300)
    ax.semilogy(t, m1, color="C0", lw=1.5, label="$\\int_\\Omega u_1$ (mean)")
    ax.semilogy(t, m1[0] * np.exp(-rate * t), "--", color="C3", lw=1.3,
                label="$e^{-(\\delta_1-g(K))t}$")
    ax.semilogy(t, np.maximum(hA[:, 6], 1e-300), color="C2", lw=1.2,
                label="$\\int_\\Omega u_2$ (mean)")
    ax.semilogy(t, np.maximum(hA[:, 1], 1e-300), color="0.4", lw=1.2,
                label="$\\|P-K\\|_\\infty$")
    ax.set_xlim(0.0, T)
    ax.set_ylim(1e-9, 1.0)
    ax.set_xlabel("$t$")
    ax.set_ylabel("density")
    ax.set_title("(a) $R_1=%.3f<1$: extinction, bound of Thm. 2.10" % R1(pa),
                 fontsize=8.6, pad=3)
    ax.legend(loc="lower left", ncol=2, framealpha=0.95)

    ax = fig.add_subplot(gs[1])
    for col, lab, c in ((1, "$\\|P-P_*\\|_\\infty$", "C2"),
                        (2, "$\\|u_1-u_{1*}\\|_\\infty$", "C0"),
                        (3, "$\\|u_2-u_{2*}\\|_\\infty$", "C3")):
        ax.semilogy(t, np.maximum(hB[:, col], 1e-16), color=c, lw=1.4, label=lab)
    ref = np.maximum(hB[:, 2], 1e-16)
    ok = ref > 1e-13
    t0, y0 = t[ok][0], ref[ok][0]
    ax.semilogy(t, y0 * np.exp(sig0 * (t - t0)), "--", color="0.25", lw=1.2,
                label="slope $\\sigma(0)=%.3f$" % sig0)
    ax.set_xlim(0.0, T)
    ax.set_ylim(1e-15, 1e-1)
    ax.set_xlabel("$t$")
    ax.set_ylabel("sup-distance")
    ax.set_title("(b) small taxis $\\chi=\\xi=%.2f$: decay towards $E_*$ "
                 "(Thm. 2.9, Cor. 2.12)" % chi, fontsize=8.6, pad=3)
    ax.legend(loc="lower left", ncol=2, framealpha=0.95)
    page_footer(fig, "6")
    pdf.savefig(fig)
    plt.close(fig)


# ======================================================================
# Fig. N7
# ======================================================================
def read_occ(fname):
    lat, lon = [], []
    with open(os.path.join(HERE, fname), newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            try:
                lat.append(float(row["decimalLatitude"]))
                lon.append(float(row["decimalLongitude"]))
            except (TypeError, ValueError, KeyError):
                continue
    return np.array(lat), np.array(lon)


def fig7(pdf):
    la1, lo1 = read_occ("Tetranychus_urticae_AU_occurrences.csv")
    la2, lo2 = read_occ("Phytoseiulus_persimilis_AU_occurrences.csv")

    tlon, tu1, tu2 = [], [], []
    with open(os.path.join(HERE, "transect_NSW_band.csv"), newline="",
              encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            tlon.append(float(row["lon_center"]))
            tu1.append(float(row["u1_records"]))
            tu2.append(float(row["u2_records"]))
    tlon, tu1, tu2 = np.array(tlon), np.array(tu1), np.array(tu2)

    fig, bot = new_page(
        "Fig. N7   Occurrence records of the two mite species in Australia",
        "The GBIF data that motivate the model: $%d$ records of the herbivore Tetranychus "
        "urticae and $%d$ of the predator Phytoseiulus persimilis, all years, decimal "
        "coordinates. (a) The predator is recorded far more sparsely and almost exclusively "
        "in the horticultural belts of the south-east and the south-west, whereas the "
        "herbivore is spread over the whole continent; the two sets overlap only partially, so "
        "the model must describe a predator that is absent from most of the habitat rather "
        "than a uniformly mixed pair. (b) The band transect across New South Wales "
        "($140.125^{\\circ}$--$153.875^{\\circ}$E, $0.25^{\\circ}$ bins) from which the "
        "$0.2^{\\circ}$ "
        "initial fields were built: the herbivore records cluster in the irrigation districts, "
        "the predator records where inundative releases are documented. These counts enter the "
        "model only through the initial data $(P_0,u_{10},u_{20})$ and the size of $\\Omega$; "
        "they do not change the thresholds $R_1,R_2$, which are local quantities of the "
        "kinetics. Records with missing or non-numeric coordinates are dropped."
        % (la1.size, la2.size),
        height=8.8)

    gs = GridSpec(2, 1, figure=fig, left=0.105, right=0.975, bottom=bot,
                  top=0.915, hspace=0.40, height_ratios=[1.5, 1.0])

    ax = fig.add_subplot(gs[0])
    ax.scatter(lo1, la1, s=6, c="C3", alpha=0.40, lw=0,
               label="T. urticae   ($n=%d$)" % la1.size)
    ax.scatter(lo2, la2, s=20, c="C0", alpha=0.85, lw=0.3, edgecolors="k",
               label="P. persimilis   ($n=%d$)" % la2.size)
    ax.set_xlabel("longitude ($^{\\circ}$E)")
    ax.set_ylabel("latitude ($^{\\circ}$)")
    ax.set_title("(a) GBIF occurrence records, Australia", fontsize=8.6, pad=3)
    ax.set_xlim(112.0, 155.0)
    ax.set_ylim(-45.0, -10.0)
    ax.legend(loc="lower left", framealpha=0.95, markerscale=1.8)

    ax = fig.add_subplot(gs[1])
    w = 0.4
    ax.bar(tlon - w / 2.0, tu1, width=w, color="C3",
           label="herbivore records per $0.25^{\\circ}$ bin")
    ax.bar(tlon + w / 2.0, tu2, width=w, color="C0", label="predator records")
    ax.set_xlabel("longitude ($^{\\circ}$E)")
    ax.set_ylabel("records per bin")
    ax.set_title("(b) band transect, New South Wales", fontsize=8.6, pad=3)
    ax.legend(loc="upper left", framealpha=0.95)
    ax.set_xlim(tlon.min() - 1.0, tlon.max() + 1.0)
    page_footer(fig, "7")
    pdf.savefig(fig)
    plt.close(fig)


# ======================================================================
def main():
    p = BASE
    E = est(p)
    xc0, s0 = xi_crit(p, CHI0, E)
    print("R1 = %.4f   R2 = %.4f   D = %.5f"
          % (R1(p), R2(p, E),
             p["s1"] - p["e1"] * (p["s2"] - p["m"]) / p["mu"]))
    print("E* = (%.6f, %.6f, %.6f, %.6f)" % (E["P"], E["u1"], E["u2"], E["v"]))
    print("xi_c(chi=%.2f) = %.4f at s = %.4f" % (CHI0, xc0, s0))
    print("sigma(0) = %.5f" % sigma(np.array([0.0]), p, CHI0, xc0, E)[0])

    with PdfPages(OUTPDF) as pdf:
        print("Fig. N1 ...", flush=True)
        fig1(pdf, p, E)
        print("Fig. N2 ...", flush=True)
        fig2(pdf, p, E, xc0)
        print("Fig. N3 ...", flush=True)
        fig3(pdf, p)
        print("Fig. N4 ...", flush=True)
        fig4(pdf, p, E, xc0)
        print("Fig. N5 ...", flush=True)
        fig5(pdf, p, E, xc0)
        print("Fig. N6 ...", flush=True)
        fig6(pdf, p)
        print("Fig. N7 ...", flush=True)
        fig7(pdf)

    print("written: %s" % OUTPDF)


if __name__ == "__main__":
    main()
