# -*- coding: utf-8 -*-
"""Plant-volatile / spider-mite / predatory-mite chemotaxis model  (analysis)

Dimensional model:

    P_t  = d_P Lap P + rho P (1 - P) - kappa P u1
    u1_t = d1 Lap u1 + chi div(u1 grad v) + mu1 u1 (P - u1 - e1 u2)
    u2_t = d2 Lap u2 - xi  div(u2 grad v) + mu2 u2 (1 + e2 u1 - u2)
    v_t  = d3 Lap v + alpha P u1 + beta u2 - gamma v

Dimensionless (time 1/mu1, length sqrt(d1/mu1), v scaled by alpha/gamma):

    P_t  = D_P Lap P + r P(1-P) - c P u1
    u1_t = Lap u1 + chi div(u1 grad v) + u1 (P - u1 - e1 u2)
    u2_t = D2 Lap u2 - xi div(u2 grad v) + m u2 (1 + e2 u1 - u2)
    v_t  = D3 Lap v + k (P u1 + b u2 - v)
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _f in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
F = ["Microsoft YaHei", "DejaVu Sans", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = F

PAR = dict(r=0.10, c=0.24, K=1.00, h=0.50, e1=0.50, e2=0.50, m=0.80,
           b=0.20, k=8.0, D_P=0.0, D2=1.0, D3=10.0,
           chi=10.0, xi=10.0)          # note: "v" = signal S, "xi" = theta


def feeding(p, P):
    """Holling-II supply  g(P) = P/(1+hP)  and  g'(P) = 1/(1+hP)^2."""
    d = 1.0 + p["h"] * P
    return P / d, 1.0 / d ** 2


def equilibria(p):
    """Coexistence state.  q := P*/(1+hP*) solves a cubic on (e1, 1/h)."""
    r, c, e1, e2, K, h = p["r"], p["c"], p["e1"], p["e2"], p["K"], p["h"]
    G = 1.0 + e1 * e2
    mu = c * K / G
    if h == 0.0:                                   # linear limit: explicit
        q = (r * K + mu * e1) / (r + mu)
    else:
        co = [-mu * h ** 2,
              mu * (2.0 * h + e1 * h ** 2),
              -(r * (K * h + 1.0) + mu * (1.0 + 2.0 * h * e1)),
              r * K + mu * e1]
        roots = np.roots(co)
        cand = [z.real for z in roots
                if abs(z.imag) < 1e-9 and e1 < z.real < 1.0 / h]
        if not cand:
            raise ValueError("no coexistence for h=%.3f" % h)
        q = min(cand, key=lambda z: abs(z - e1))
    P = q / (1.0 - h * q)
    u1 = (q - e1) / G
    u2 = 1.0 + e2 * u1
    v = q * u1 + p["b"] * u2
    return dict(P=P, u1=u1, u2=u2, v=v, q=q, G=G)


def J3(p, E):
    r, c, e1, e2, m, K = p["r"], p["c"], p["e1"], p["e2"], p["m"], p["K"]
    P, u1, u2 = E["P"], E["u1"], E["u2"]
    g, gp = feeding(p, P)
    return np.array([[r * (1 - 2 * P / K) - c * gp * u1, -c * g, 0.0],
                     [u1 * gp, -u1, -e1 * u1],
                     [0.0, m * e2 * u2, -m * u2]])


def rh_coeffs(p, E):
    """lam^3 + A1 lam^2 + B1 lam + C1 (characteristic polynomial of J3)."""
    co = np.poly(J3(p, E))
    return co[1], co[2], co[3]


def M4(p, E, s):
    r, c, e1, e2, m, K = p["r"], p["c"], p["e1"], p["e2"], p["m"], p["K"]
    k, b, chi, xi = p["k"], p["b"], p["chi"], p["xi"]
    D_P, D2, D3 = p["D_P"], p["D2"], p["D3"]
    P, u1, u2 = E["P"], E["u1"], E["u2"]
    g, gp = feeding(p, P)
    return np.array([
        [r * (1 - 2 * P / K) - c * gp * u1 - D_P * s, -c * g, 0.0, 0.0],
        [u1 * gp, -u1 - s, -e1 * u1, -chi * u1 * s],
        [0.0, m * e2 * u2, -m * u2 - D2 * s, xi * u2 * s],
        [k * u1 * gp, k * g, k * b, -k - D3 * s]])


def sigma(p, E, s):
    return float(np.max(np.linalg.eigvals(M4(p, E, s)).real))


def sigma_full(p, E, smax=40.0, n=1200):
    g = np.linspace(1e-6, smax, n)
    return max(sigma(p, E, s) for s in g)


def reduced_threshold(p, E):
    D2, D3, k, m, u2 = p["D2"], p["D3"], p["k"], p["m"], E["u2"]
    base = D2 / u2 + m * D3 / k
    disc = 2.0 * np.sqrt(D2 * D3 * m / (k * u2))
    return base + disc, base, disc


def bisect_threshold(p, E, key, lo, hi, tol=2e-3):
    f = lambda v: sigma_full({**p, key: v}, E)
    if f(lo) > 0:
        return lo
    if f(hi) < 0:
        return np.nan
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def lap2(f, dx):
    g = np.zeros_like(f)
    g[1:-1, 1:-1] = ((f[1:-1, 2:] - 2 * f[1:-1, 1:-1] + f[1:-1, :-2])
                     + (f[2:, 1:-1] - 2 * f[1:-1, 1:-1] + f[:-2, 1:-1])) / dx ** 2
    g[0, :] = g[1, :]; g[-1, :] = g[-2, :]
    g[:, 0] = g[:, 1]; g[:, -1] = g[:, -2]
    return g


def divc2(w, v, s, dx):
    g = np.zeros_like(w)
    wfx = 0.5 * (w[:, :-1] + w[:, 1:])
    wfy = 0.5 * (w[:-1, :] + w[1:, :])
    Fx = s * wfx * (v[:, 1:] - v[:, :-1]) / dx
    g[:, :-1] += Fx / dx; g[:, 1:] -= Fx / dx
    Fy = s * wfy * (v[1:, :] - v[:-1, :]) / dx
    g[:-1, :] += Fy / dx; g[1:, :] -= Fy / dx
    g[0, :] = g[1, :]; g[-1, :] = g[-2, :]
    g[:, 0] = g[:, 1]; g[:, -1] = g[:, -2]
    return g


def simulate(p, E, N=64, dx=0.28, dt=5e-4, T=60.0, amp=0.02, seed=3):
    """Explicit FD run started from E* + small random perturbation."""
    rng = np.random.default_rng(seed)
    P = E["P"] * (1 + amp * rng.standard_normal((N, N)))
    u1 = E["u1"] * (1 + amp * rng.standard_normal((N, N)))
    u2 = E["u2"] * (1 + amp * rng.standard_normal((N, N)))
    v = E["v"] * np.ones((N, N))
    P = np.clip(P, 1e-6, None); u1 = np.clip(u1, 1e-8, None); u2 = np.clip(u2, 1e-8, None)
    snaps = {}
    t = 0.0
    nsteps = int(round(T / dt))
    marks = [0.0, T / 2, T]
    K, h = p["K"], p["h"]
    for n in range(nsteps + 1):
        if t >= marks[0] - 1e-12 and marks:
            snaps[marks.pop(0)] = u2.copy()
        feed = P / (1.0 + h * P)
        P = P + dt * (p["D_P"] * lap2(P, dx) + p["r"] * P * (1 - P / K)
                      - p["c"] * feed * u1)
        u1 = u1 + dt * (lap2(u1, dx) + p["chi"] * divc2(u1, v, 1.0, dx)
                        + u1 * (feed - u1 - p["e1"] * u2))
        u2 = u2 + dt * (p["D2"] * lap2(u2, dx) - p["xi"] * divc2(u2, v, 1.0, dx)
                        + p["m"] * u2 * (1 + p["e2"] * u1 - u2))
        v = v + dt * (p["D3"] * lap2(v, dx)
                      + p["k"] * (feed * u1 + p["b"] * u2 - v))
        P = np.clip(P, 1e-8, None); u1 = np.clip(u1, 1e-9, None)
        u2 = np.clip(u2, 1e-9, None); v = np.clip(v, 0.0, None)
        t += dt
    return snaps, dict(P=P, u1=u1, u2=u2, v=v), t


def main():
    p = dict(PAR)
    E = equilibria(p)
    print("=" * 80)
    print("model: P_t  = D_P Lap P + rP(1-P/K) - c*P*u1/(1+hP)")
    print("       u1_t = ... + u1*(P/(1+hP) - u1 - e1*u2)")
    print("K=%.2f  h=%.2f  (half-saturation of the supply at P=%.3f)"
          % (p["K"], p["h"], 1.0 / p["h"]))
    print("E* : P*=%.4f u1*=%.4f u2*=%.4f v*=%.4f  (q=%.4f)" %
          (E["P"], E["u1"], E["u2"], E["v"], E["q"]))
    print("coexistence requires e1 < K/(1+hK) = %.4f :  e1=%.2f -> %s"
          % (p["K"] / (1 + p["h"] * p["K"]), p["e1"],
             "ok" if p["e1"] < p["K"] / (1 + p["h"] * p["K"]) else "FAIL"))

    ev = np.linalg.eigvals(J3(p, E))
    print("\n[uniform] eigenvalues of 3x3 skeleton:",
          np.round(np.sort_complex(ev), 5))
    A_, B_, C_ = rh_coeffs(p, E)
    print("[uniform] Routh-Hurwitz A=%.4f B=%.4f C=%.4f | AB-C=%+.5f -> %s"
          % (A_, B_, C_, A_ * B_ - C_,
             "STABLE" if (A_ * B_ - C_) > 0 and C_ > 0 else "UNSTABLE"))

    thr, base, disc = reduced_threshold(p, E)
    print("\n[reduced 2x2] threshold b*xi > %.4f   (base %.4f + 2sqrt(...) %.4f)"
          % (thr, base, disc))
    print("               current b*xi = %.4f  -> %s"
          % (p["b"] * p["xi"], "满足" if p["b"] * p["xi"] > thr else "不满足"))

    xi_c = bisect_threshold(p, E, "xi", 1.0, 400.0)
    print("\n[full 4x4] xi_c = %.2f  (b*xi_c = %.3f);  at xi=%.0f, max_s sigma=%+.4f"
          % (xi_c, p["b"] * xi_c, p["xi"], sigma_full(p, E)))
    if np.isfinite(xi_c):
        g = np.linspace(1e-4, 40, 4000)
        sg = np.array([sigma({**p, "xi": xi_c * 1.05}, E, s) for s in g])
        i = int(np.argmax(sg))
        L0 = np.sqrt(0.02 / 0.25)      # sqrt(d1/mu1), in grid cells
        print("    just above: s*=%.3f sigma=%+.4f wavelength=%.2f dimless = %.2f deg"
              % (g[i], sg[i], 2 * np.pi / np.sqrt(g[i]),
                 2 * np.pi / np.sqrt(g[i]) * L0 * 0.5))

    p2 = {**p, "xi": 1.10 * xi_c} if np.isfinite(xi_c) else {**p, "xi": 30.0}
    print("\n[chi]  at xi=%.1f" % p2["xi"])
    for chi in [0, 2, 5, 10, 20, 40, 80]:
        print("   chi=%5.1f  max_s sigma=%+0.4f"
              % (chi, sigma_full({**p2, "chi": chi}, E)))
    print("\n[b]  at xi=%.1f" % p2["xi"])
    for bb in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        print("   b=%.2f  b*xi=%6.3f  max_s sigma=%+0.4f"
              % (bb, bb * p2["xi"], sigma_full({**p2, "b": bb}, E)))

    print("\n[check] sigma(s=0) must be independent of b, xi (v slaved):")
    for bb, xv in [(0.0, 0.0), (0.2, 10.0), (0.5, 60.0)]:
        print("   b=%.2f xi=%5.1f -> sigma(0)=%+.5f"
              % (bb, xv, sigma({**p, "b": bb, "xi": xv}, E, 0.0)))
    print("   (equals max Re of the 3x3 skeleton = %+.5f)" % ev.real.max())

    # PDE maps are produced separately by model_1d2d_maps.py
    xref = xi_c if np.isfinite(xi_c) else 30.0

    np.savez(os.path.join(HERE, "model_analysis.npz"),
             Estar=np.array([E["P"], E["u1"], E["u2"], E["v"]]),
             rh=np.array([A_, B_, C_, A_ * B_ - C_]),
             thr_reduced=np.array([thr, base, disc]),
             xi_c=np.array([xi_c]))

    # ------------------------------------------------------------- figure
    fig = plt.figure(figsize=(10.8, 7.0))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 3, left=0.062, right=0.972, top=0.845, bottom=0.105,
                          wspace=0.34, hspace=0.46)
    g = np.linspace(1e-3, 12, 2500)
    xref = xi_c if np.isfinite(xi_c) else 30.0

    ax = fig.add_subplot(gs[0, 0:2])
    for col, rr in zip(plt.cm.viridis(np.linspace(0.05, 0.9, 6)),
                       [0.3, 0.6, 0.9, 1.0, 1.2, 1.6]):
        sg = np.array([sigma({**p, "xi": rr * xref}, E, s) for s in g])
        ax.plot(g, sg, color=col, lw=1.9, label=r"$\theta$=%.1f (%.1f$\theta_c$)"
                % (rr * xref, rr))
    ax.axhline(0, color="#333333", lw=0.9)
    sg = np.array([sigma({**p, "xi": xref * 1.2}, E, s) for s in g])
    pos = g[sg > 0]
    if pos.size:
        ax.axvspan(pos.min(), pos.max(), color="#f5b7b1", alpha=0.35)
        ax.annotate("不稳定带", xy=(0.5 * (pos.min() + pos.max()), 0.02),
                    fontsize=8, color="#7d1a1a", ha="center", va="bottom")
    ax.set_xlabel("波数平方 $s=|k|^2$（无量纲）", fontsize=8.8)
    ax.set_ylabel(r"最大实部 $\sigma(s)$", fontsize=8.8)
    ax.set_title("(a) 色散关系：$\\theta$ 越过阈值才出现有限波数不稳定带", fontsize=9.8, weight="bold")
    ax.legend(fontsize=7.2, frameon=False, ncol=3, loc="lower right")
    ax.grid(alpha=0.3, lw=0.5); ax.tick_params(labelsize=7.4)
    ax.set_xlim(0, 12); ax.set_ylim(-0.30, 0.60)

    ax = fig.add_subplot(gs[0, 2])
    xis = np.linspace(0.2, 2.2, 22) * xref
    vals = [sigma_full({**p, "xi": x}, E, smax=30, n=500) for x in xis]
    ax.plot(xis, vals, "o-", ms=3.0, lw=1.5, color="#b03a2e")
    ax.axhline(0, color="#333333", lw=0.9)
    ax.axvline(xref, color="#1f618d", ls="--", lw=1.2, label=r"$\theta_c$=%.0f" % xref)
    ax.legend(fontsize=7.4, frameon=False)
    ax.set_xlabel(r"$\theta$", fontsize=8.6); ax.set_ylabel(r"$\max_s\sigma$", fontsize=8.6)
    ax.set_title("(b) 失稳阈值", fontsize=9.6, weight="bold")
    ax.grid(alpha=0.3, lw=0.5); ax.tick_params(labelsize=7.4)

    ax = fig.add_subplot(gs[1, 0:2])
    BB, YY = np.meshgrid(np.linspace(0, 0.45, 50), np.linspace(0.25, 2.2, 50))
    ZZ = np.zeros_like(BB)
    for i in range(BB.shape[0]):
        for j in range(BB.shape[1]):
            ZZ[i, j] = sigma_full({**p, "b": BB[i, j], "xi": YY[i, j] * xref},
                                  E, smax=25, n=300)
    ZZp = np.clip(ZZ, -0.10, 1.20)
    cs = ax.contourf(BB, YY, ZZp, levels=np.linspace(-0.10, 1.20, 15), cmap="RdYlBu_r",
                     extend="max")
    ax.contour(BB, YY, ZZ, levels=[0.0], colors="k", linewidths=1.5)
    ax.set_xlabel("$b=\\beta/\\alpha$", fontsize=8.6)
    ax.set_ylabel(r"$\theta/\theta_c$", fontsize=8.6)
    ax.set_title("(c) $(b,\\theta)$ 稳定域：需两者同时充分大", fontsize=9.4, weight="bold")
    cb = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6.8)

    ax = fig.add_subplot(gs[1, 2])
    chis = [0, 2, 5, 10, 20, 40, 80]
    vals = [sigma_full({**p2, "chi": x}, E, smax=30, n=600) for x in chis]
    ax.plot(chis, vals, "s-", ms=4, lw=1.6, color="#7d3c98")
    ax.axhline(0, color="#333333", lw=0.9)
    ax.set_xlabel(r"$\psi$（叶螨避让强度）", fontsize=8.6)
    ax.set_ylabel(r"$\max_s\sigma$", fontsize=8.6)
    ax.set_title("(d) $\\psi$ 的影响", fontsize=9.4, weight="bold")
    ax.grid(alpha=0.3, lw=0.5); ax.tick_params(labelsize=7.4)

    fig.text(0.5, 0.960,
             "新模型（植物—叶螨—捕食螨 四组分趋化系统）：线性稳定性与趋化驱动失稳",
             fontsize=12.5, weight="bold", family=F, color="#1a2b45", ha="center", va="top")
    fig.text(0.5, 0.922,
             "$P_t=d_P\\Delta P+\\rho P(1-P/K_P)-\\kappa Pu_1/(1+hP)$ ;  "
             "$u_{1t}=d_1\\Delta u_1+\\psi\\nabla\\!\\cdot(u_1\\nabla S)+\\mu_1u_1\\left(\\frac{P}{1+hP}-u_1-e_1u_2\\right)$ ;  "
             "$u_{2t}=d_2\\Delta u_2-\\theta\\nabla\\!\\cdot(u_2\\nabla S)+\\mu_2u_2(1+e_2u_1-u_2)$ ;  "
             "$S_t=d_3\\Delta S+\\alpha Pu_1/(1+hP)+\\beta u_2-\\gamma S$",
             fontsize=6.4, family=F, color="#333333", ha="center", va="top")
    fig.text(0.5, 0.034,
             "结构关键：$\\partial(u_1$式$)/\\partial S=\\partial(u_2$式$)/\\partial S=0$，"
             "故 $S$ 只能经趋化项反馈——由 $\\beta$ 引起的不稳定必然是空间性的（有限波数带）。",
             fontsize=7.6, family=F, color="#7d1a1a", ha="center")
    out = os.path.join(HERE, "figModel_chemotaxis_analysis.png")
    fig.savefig(out, dpi=195, facecolor="white")
    plt.close(fig)
    print("\nfigure ->", out)


if __name__ == "__main__":
    main()
