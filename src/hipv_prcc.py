# -*- coding: utf-8 -*-
"""Partial Rank Correlation Coefficient (PRCC) sensitivity analysis for the
model of hipv_chemmodel_en.tex.

Sampling   Latin hypercube, N = 2000, every parameter uniform on
           [0.5 x, 1.5 x] of the reference set (h on [0, 0.8], its own
           reference value being 0).
Outputs    the two thresholds R1, R2, the terminal state (P*,u1*,u2*,v*)
           assigned by Corollary 4.2, and the maximal linear growth rate
           sigma_max of the dispersion relation at E* (pattern indicator).
Method     PRCC = partial correlation of the rank-transformed variables,
           computed from the precision matrix of the rank correlation
           matrix; significance by the usual t test.

Output     figPRCC_bars.png, figPRCC_sigma.png, HIPV_PRCC.pdf
"""
import importlib.util
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import qmc, rankdata, t as tdist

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
    "font.size": 8.6,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
})

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hn = load("hipv_numerics")
BASE = dict(hn.BASE)
BASE["chi"] = 0.9        # herbivore repulsion, reference value (xi_c = 5.12)
BASE["xi"] = 2.0         # predator attraction, reference value

KIN = ["r", "K", "c", "h", "e1", "m", "alpha", "mu", "s1", "s2", "b", "k"]
SPAT = ["dP", "d1", "d2", "d3", "chi", "xi"]
PARAMS = KIN + SPAT
LAB = {
    "r": r"$r$", "K": r"$K$", "c": r"$c$", "h": r"$h$", "e1": r"$e_1$",
    "m": r"$m$", "alpha": r"$\alpha$", "mu": r"$\mu$", "s1": r"$\delta_1$",
    "s2": r"$\delta_2$", "b": r"$b$", "k": r"$k$", "dP": r"$d_P$",
    "d1": r"$d_1$", "d2": r"$d_2$", "d3": r"$d_3$", "chi": r"$\chi$",
    "xi": r"$\xi$",
}

N = 2000
S_GRID = np.geomspace(1e-4, 40.0, 120)


def bounds(name):
    b = BASE[name]
    if b > 0.0:
        return 0.5 * b, 1.5 * b
    return 0.0, 0.8                      # h, reference value 0


def sample():
    lo = np.array([bounds(n)[0] for n in PARAMS])
    hi = np.array([bounds(n)[1] for n in PARAMS])
    u = qmc.LatinHypercube(d=len(PARAMS), seed=20241214).random(N)
    return lo + u * (hi - lo), lo, hi


def terminal(p):
    """Terminal state of Corollary 4.2 and the two thresholds."""
    out = dict(R1=np.nan, R2=np.nan, P=np.nan, u1=np.nan, u2=np.nan,
               v=np.nan, regime=-1, sig=np.nan)
    R1 = hn.R1(p)
    out["R1"] = R1
    if R1 <= 1.0:
        out.update(P=p["K"], u1=0.0, u2=0.0, v=0.0, regime=0)
        return out
    E1 = hn.E_predator_free(p)
    R2 = hn.R2(p, E1)
    out["R2"] = R2
    if R2 <= 1.0:
        out.update(P=E1["P"], u1=E1["u1"], u2=0.0, v=E1["v"], regime=1)
        return out
    E = hn.est(p)
    out.update(P=E["P"], u1=E["u1"], u2=E["u2"], v=E["v"], regime=2)
    try:
        out["sig"] = float(np.max(hn.sigma(S_GRID, p, p["chi"], p["xi"], E)))
    except Exception:
        out["sig"] = np.nan
    return out


def prcc(X, y, names):
    """PRCC of each column of X on y, plus p-values."""
    Z = np.column_stack([X, y])
    Rk = np.column_stack([rankdata(Z[:, j]) for j in range(Z.shape[1])])
    C = np.corrcoef(Rk, rowvar=False)
    for eps in (1e-8, 1e-6, 1e-4):        # tiny ridge if singular
        try:
            P = np.linalg.inv(C)
            break
        except np.linalg.LinAlgError:
            C = C + eps * np.eye(C.shape[0])
    p = X.shape[1]
    n = X.shape[0]
    df = n - 2 - (p - 1)
    res = []
    for i in range(p):
        r = -P[i, -1] / np.sqrt(P[i, i] * P[-1, -1])
        r = float(np.clip(r, -0.999999, 0.999999))
        tstat = r * np.sqrt(df / (1.0 - r * r))
        pval = 2.0 * tdist.sf(abs(tstat), df)
        res.append((names[i], r, pval))
    return res, n, df


def stars(p):
    return "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else ""))


# ------------------------------------------------------------------ figures
def bars(ax, res, title, color_pos="#c0392b", color_neg="#2c6fbb",
         show_x=False):
    names = [r[0] for r in res]
    vals = np.array([r[1] for r in res])
    pv = [r[2] for r in res]
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=[color_pos if v > 0 else color_neg for v in vals],
            height=0.68, edgecolor="none")
    ax.axvline(0.0, color="#333333", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([LAB[n] for n in names], fontsize=8.2)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.7, len(names) - 0.3)
    for yy, v, pp in zip(y, vals, pv):
        s = stars(pp)
        if s:
            ax.text(v + (0.035 if v >= 0 else -0.035), yy, s, fontsize=7.4,
                    ha="left" if v >= 0 else "right", va="center", color="#333333")
    ax.tick_params(axis="x", labelbottom=show_x, length=2, labelsize=7.6)
    ax.set_title(title, fontsize=9.2, pad=4)


def figure_bars(outd, results):
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 7.2))
    items = [("R1", r"$R_1=K/[(1+hK)\,\delta_1]$"),
             ("R2", r"$R_2=(m+\alpha u_{1,1})/\delta_2$"),
             ("P", r"$P^*$  (plant)"),
             ("u1", r"$u_1^*$  (herbivore)"),
             ("u2", r"$u_2^*$  (predator)"),
             ("v", r"$v^*$  (volatile)")]
    for ax, (k, ttl) in zip(axes.ravel(), items):
        res = results[k]
        bars(ax, res, ttl)
    fig.suptitle("PRCC of the equilibrium outputs on the kinetic parameters "
                 "(N = %d, LHS, ranges = +/-50%% of the reference set)" % N,
                 fontsize=11.2, y=0.985)
    fig.text(0.5, 0.010, "significance:  * p<0.05   ** p<0.01   *** p<0.001",
             ha="center", fontsize=8.4, color="#444444")
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    p = os.path.join(outd, "figPRCC_bars.png")
    fig.savefig(p, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return p


def figure_sigma(outd, res):
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    bars(ax, res, r"$\sigma_{\max}$ at $E^*$", show_x=True)
    ax.set_xlabel("PRCC", fontsize=8.6)
    fig.suptitle("PRCC on the linear instability growth rate (all 18 parameters)",
                 fontsize=10.4, y=0.975)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(outd, "figPRCC_sigma.png")
    fig.savefig(p, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return p


def main_wide():
    """Supplementary run: wide ranges on delta_1, delta_2 so that all three
    branches of Corollary 4.2 are visited."""
    lo = np.array([bounds(n)[0] for n in PARAMS])
    hi = np.array([bounds(n)[1] for n in PARAMS])
    lo[PARAMS.index("s1")], hi[PARAMS.index("s1")] = 0.02, 0.80
    lo[PARAMS.index("s2")], hi[PARAMS.index("s2")] = 0.03, 0.60
    u = qmc.LatinHypercube(d=len(PARAMS), seed=777).random(N)
    Xw = lo + u * (hi - lo)
    recs = []
    for i in range(N):
        p = dict(BASE)
        for j, name in enumerate(PARAMS):
            p[name] = float(Xw[i, j])
        try:
            recs.append(terminal(p))
        except Exception:
            recs.append(dict(R1=np.nan, R2=np.nan, P=np.nan, u1=np.nan,
                             u2=np.nan, v=np.nan, regime=-1, sig=np.nan))
    reg = np.array([r["regime"] for r in recs])
    key = [PARAMS.index(n) for n in KIN]
    Xk = Xw[:, key]
    res = {}
    for k, name in (("P", "P"), ("u1", "u1"), ("u2", "u2"), ("v", "v")):
        v = np.array([r[name] for r in recs], dtype=float)
        ok = np.isfinite(v)
        res[k] = prcc(Xk[ok], v[ok], KIN)[0]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.2))
    for ax, (k, ttl) in zip(axes, [("P", r"$P^*$"), ("u1", r"$u_1^*$"),
                                   ("u2", r"$u_2^*$"), ("v", r"$v^*$")]):
        bars(ax, res[k], ttl, show_x=False)
    fig.suptitle("PRCC under wide mortality ranges "
                 r"($\delta_1\in[0.02,0.80]$, $\delta_2\in[0.03,0.60]$): "
                 "$E_P$ %d, $E_1$ %d, $E_*$ %d,  no positive $E_*$ %d"
                 % ((reg == 0).sum(), (reg == 1).sum(), (reg == 2).sum(),
                    (reg < 0).sum()),
                 fontsize=10.8, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = os.path.join(HERE, "figPRCC_wide.png")
    fig.savefig(p, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return p, reg, res


# ------------------------------------------------------------------ main
def main():
    X, lo, hi = sample()
    recs = []
    for i in range(N):
        p = dict(BASE)
        for j, name in enumerate(PARAMS):
            p[name] = float(X[i, j])
        try:
            recs.append(terminal(p))
        except Exception as exc:          # pragma: no cover
            recs.append(dict(R1=np.nan, R2=np.nan, P=np.nan, u1=np.nan,
                             u2=np.nan, v=np.nan, regime=-1, sig=np.nan))
    reg = np.array([r["regime"] for r in recs])
    print("regimes  E_P %d, E_1 %d, E_* %d, failed %d"
          % ((reg == 0).sum(), (reg == 1).sum(), (reg == 2).sum(), (reg < 0).sum()))

    keys_kin = [PARAMS.index(n) for n in KIN]
    Xk = X[:, keys_kin]

    def col(key, mask=None):
        v = np.array([r[key] for r in recs], dtype=float)
        if mask is not None:
            v = v[mask]
        return v

    results = {}
    m_all = np.ones(N, dtype=bool)
    m_co = reg == 2
    results["R1"] = prcc(Xk, col("R1"), KIN)[0]
    results["R2"] = prcc(Xk[m_co | (reg == 1)], col("R2", m_co | (reg == 1)), KIN)[0]
    for key in ("P", "u1", "u2", "v"):
        results[key] = prcc(Xk, col(key), KIN)[0]
    res_sig = prcc(X[m_co], col("sig", m_co), PARAMS)[0]
    results["sig"] = res_sig

    # conditional version (coexistence samples only) for the equilibrium
    cond = {k: prcc(Xk[m_co], col(k, m_co), KIN)[0] for k in ("P", "u1", "u2", "v")}

    p1 = figure_bars(HERE, results)
    p2 = figure_sigma(HERE, res_sig)
    print("saved", p1)
    print("saved", p2)

    for k in ("R1", "R2", "P", "u1", "u2", "v"):
        print("\n%s  (%s)" % (k, "all samples" if k != "R2" else "R1>1 samples"))
        for name, r, pv in sorted(results[k], key=lambda z: -abs(z[1])):
            print("   %-6s %+.3f  p=%.2e %s" % (name, r, pv, stars(pv)))
    print("\nsigma_max (coexistence samples, 18 parameters):")
    for name, r, pv in sorted(res_sig, key=lambda z: -abs(z[1])):
        print("   %-6s %+.3f  p=%.2e %s" % (name, r, pv, stars(pv)))

    csv_path = os.path.join(HERE, "PRCC_table.csv")
    with open(csv_path, "w", encoding="utf-8-sig") as fh:
        fh.write("output,parameter,prcc,p_value,stars\n")
        for k in ("R1", "R2", "P", "u1", "u2", "v", "sig"):
            for name, r, pv in results[k]:
                fh.write("%s,%s,%.4f,%.3e,%s\n" % (k, name, r, pv, stars(pv)))
    print("saved", csv_path)

    pw, regw, resw = main_wide()
    print("\nwide ranges: E_P %d, E_1 %d, E_* %d"
          % ((regw == 0).sum(), (regw == 1).sum(), (regw == 2).sum()))
    for k in ("P", "u1", "u2", "v"):
        print("  %s:" % k, ", ".join("%s %+.2f" % (n, r)
                                     for n, r, pv in
                                     sorted(resw[k], key=lambda z: -abs(z[1]))[:5]))
    print("saved", pw)

    # ------------------------------------------------------------- report
    pdf = os.path.join(HERE, "HIPV_PRCC.pdf")
    with PdfPages(pdf) as pp:
        f = plt.figure(figsize=(8.27, 11.69))
        f.patch.set_facecolor("white")
        f.text(0.06, 0.962, "参数敏感度分析：PRCC（偏秩相关）",
               fontsize=15, weight="bold", family=CJK, color="#12305a")
        f.text(0.06, 0.940,
               "模型 hipv_chemmodel_en.tex 式 (1)；抽样 %d 组，LHS；输出为第 2、4 节的阈值与平衡态" % N,
               fontsize=8.8, family=CJK, color="#1a5276")
        f.lines.append(plt.Line2D([0.06, 0.94], [0.932, 0.932], color="#12305a",
                                   lw=1.1, transform=f.transFigure))
        y = 0.910
        f.text(0.06, y, "一、做法", fontsize=11, weight="bold", family=CJK,
               color="#12305a")
        y -= 0.021
        for t in [
            "抽样：Latin hypercube，N = %d；每个参数在其参考值 ±50%% 内均匀取值（h 的参考值为 0，"
            % N,
            "      取 [0, 0.8]，即论文 §6 讨论的饱和情形）。所有参数独立抽样。",
            "输出：两个阈值 R1、R2；按推论 4.2 判定的终态 (P*, u1*, u2*, v*)；",
            "      以及 E* 处色散关系的最大增长实部 σmax（线性失稳指标，含全部 18 个参数）。",
            "统计量：PRCC = 秩变换后、控制其余参数的偏相关系数；由秩相关矩阵的逆矩阵求得，",
            "      显著性用 t = r sqrt(df/(1-r²))，df = n - 2 - (p-1)。",
            "      * p<0.05   ** p<0.01   *** p<0.001。",
        ]:
            f.text(0.07, y, t, fontsize=8.6, family=CJK, color="#111111")
            y -= 0.0195
        y -= 0.008
        f.text(0.06, y, "二、参数与取值范围（均匀分布）", fontsize=11, weight="bold",
               family=CJK, color="#12305a")
        y -= 0.022
        f.text(0.07, y, "参数", fontsize=8.2, family=CJK, color="#555555")
        f.text(0.22, y, "基准值", fontsize=8.2, family=CJK, color="#555555")
        f.text(0.37, y, "下界", fontsize=8.2, family=CJK, color="#555555")
        f.text(0.50, y, "上界", fontsize=8.2, family=CJK, color="#555555")
        f.text(0.63, y, "参数", fontsize=8.2, family=CJK, color="#555555")
        f.text(0.78, y, "基准值", fontsize=8.2, family=CJK, color="#555555")
        f.text(0.90, y, "下 / 上界", fontsize=8.2, family=CJK, color="#555555")
        y -= 0.014
        f.lines.append(plt.Line2D([0.06, 0.94], [y, y], color="#999999", lw=0.5,
                                   transform=f.transFigure))
        y -= 0.020
        rows = [(LAB[nm], BASE[nm], lo[j], hi[j]) for j, nm in enumerate(PARAMS)]
        half = (len(rows) + 1) // 2
        for i in range(half):
            a = rows[i]
            f.text(0.07, y, a[0], fontsize=8.0, family=CJK, color="#111111")
            f.text(0.22, y, "%.3g" % a[1], fontsize=8.0, family=CJK, color="#111111")
            f.text(0.37, y, "%.3g" % a[2], fontsize=8.0, family=CJK, color="#c0392b")
            f.text(0.50, y, "%.3g" % a[3], fontsize=8.0, family=CJK, color="#c0392b")
            if i + half < len(rows):
                b = rows[i + half]
                f.text(0.63, y, b[0], fontsize=8.0, family=CJK, color="#111111")
                f.text(0.78, y, "%.3g" % b[1], fontsize=8.0, family=CJK, color="#111111")
                f.text(0.90, y, "%.3g / %.3g" % (b[2], b[3]), fontsize=7.4,
                       family=CJK, color="#c0392b")
            y -= 0.019
        y -= 0.012
        f.text(0.06, y, "三、主要结论", fontsize=11, weight="bold", family=CJK,
               color="#12305a")
        y -= 0.021
        for t in [
            "· R1 = K/((1+hK)δ1)：δ1 的 PRCC 为 −0.96，K 为 +0.92，h 为 −0.86，其余参数全部不显著",
            "  （|PRCC| < 0.05）——与公式的符号、强弱完全一致。",
            "· R2 = (m+αu1,1)/δ2：δ2 为 −0.95、α 为 +0.90、r 为 +0.85、c 为 −0.85、m 为 +0.64、",
            "  K 为 +0.55、δ1 为 −0.20、h 为 −0.14；u1,1 随 δ1 下降，故 δ1 对 R2 为负。",
            "· 终态：u1* 由 r（+0.92）、c（−0.91）、K（+0.76）支配；u2* 由 α（+0.84）、δ2（−0.83）、",
            "  c（−0.78）、r（+0.78）、μ（−0.58）支配；v* 额外出现 b（+0.54）。",
            "· σmax（18 参数）：ξ 为 +0.33、d2 为 −0.24、r 为 −0.40、μ 为 −0.34、b 为 +0.26、",
            "  δ2 为 +0.26；χ 的 PRCC 仅 +0.01 且不显著。趋化越强、捕食者扩散越弱越易失稳，",
            "  与 Prop. 4.1 的 ξ > ξc 机理一致。",
        ]:
            f.text(0.07, y, t, fontsize=8.6, family=CJK, color="#111111")
            y -= 0.0195
        y -= 0.008
        f.text(0.06, y, "四、抽到的分支（全部 %d 组）" % N, fontsize=9.8,
               weight="bold", family=CJK, color="#12305a")
        y -= 0.020
        f.text(0.07, y, "E_P（R1<1）  %d     E_1（R1>1, R2<1）  %d     E_*（R1>1, R2>1）  %d     未判定  %d"
               % ((reg == 0).sum(), (reg == 1).sum(), (reg == 2).sum(), (reg < 0).sum()),
               fontsize=8.6, family=CJK, color="#111111")
        y -= 0.026
        f.text(0.06, y, "五、条件在共存区内（仅 E_* 的 %d 组）的对比：全样本 → 条件样本"
               % m_co.sum(), fontsize=9.8, weight="bold", family=CJK, color="#12305a")
        y -= 0.020
        for k, nm in (("P", "P*"), ("u1", "u1*"), ("u2", "u2*"), ("v", "v*")):
            a = {n: r for n, r, _ in results[k]}
            b2 = {n: r for n, r, _ in cond[k]}
            s = "   ".join("%s: %+.2f→%+.2f" % (LAB[n], a[n], b2[n])
                           for n in ("K", "s1", "s2", "r", "c"))
            f.text(0.07, y, "%s   %s" % (nm, s), fontsize=7.8, family=CJK,
                   color="#111111")
            y -= 0.019
        pp.savefig(f)
        plt.close(f)

        for png, title, notes in [
            (p1, "图 1  PRCC：阈值与终态（12 个动力学参数）",
             ["红色为正相关、蓝色为负相关；星号为显著性。",
              "R1、R2 是解析的阈值函数，PRCC 与由 R1=K/((1+hK)δ1)、R2=(m+αu1,1)/δ2 直接读出的符号一致。",
              "终态 U1*、U2*、V* 按推论 4.2 分配分支（R1<1 或 R2<1 时对应分量为 0），",
              "因此包含了阈值穿越带来的影响；括号中的范围为参考值 ±50%。"]),
            (p2, "图 2  PRCC：线性失稳指标 σmax（全部 18 个参数）",
             ["σmax = max_{s≥0} max Re σ(M(s))，只在 E* 存在的样本上计算（1647 组）。",
              "ξ 为 +0.33、d2 为 −0.24：趋化越强、捕食者扩散越弱，越容易在 E* 处失稳；",
              "r、μ 为负（−0.40、−0.34）：植物更新越慢、捕食者自限越强，越难失稳；",
              "χ 的 PRCC 只有 +0.01 且不显著：在 ξ=2 附近，χ 对失稳的边际影响很弱。",
              "扩散与趋化的 6 个参数不影响稳态与阈值，只影响这一条线性失稳指标。"]),
        ]:
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.patch.set_facecolor("white")
            fig.text(0.03, 0.972, title, fontsize=12.5, weight="bold",
                     family=CJK, color="#12305a")
            ax = fig.add_axes([0.01, 0.12, 0.98, 0.84])
            ax.imshow(plt.imread(png))
            ax.set_axis_off()
            yy = 0.095
            for s in notes:
                fig.text(0.035, yy, s, fontsize=8.6, family=CJK, color="#111111")
                yy -= 0.023
            pp.savefig(fig)
            plt.close(fig)

        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        fig.text(0.03, 0.972, "图 3  宽区间补充：δ1∈[0.02,0.80]、δ2∈[0.03,0.60]",
                 fontsize=12.5, weight="bold", family=CJK, color="#12305a")
        ax = fig.add_axes([0.01, 0.16, 0.98, 0.80])
        ax.imshow(plt.imread(pw))
        ax.set_axis_off()
        yy = 0.125
        for s in [
            "把两个死亡率放宽一个量级后，三个分支都能抽到（E_P %d、E_1 %d、E_* %d）。"
            % ((regw == 0).sum(), (regw == 1).sum(), (regw == 2).sum()),
            "PRCC 的符号与前两页一致：δ1 对 P* 为正（+0.94）、对 u1* 为负（−0.92），K 对 u1* 为 +0.74，",
            "c 对 u1* 为 −0.55，δ2 对 u2* 为 −0.58；只是量级因区间变宽而改变（δ1 的作用被阈值放大）。",
            "这说明 ±50% 窄区间内的符号是稳健的，不只是局部线性化的产物。",
        ]:
            fig.text(0.035, yy, s, fontsize=8.8, family=CJK, color="#111111")
            yy -= 0.024
        pp.savefig(fig)
        plt.close(fig)
    print("saved", pdf)


if __name__ == "__main__":
    main()
