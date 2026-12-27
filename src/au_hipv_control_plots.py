# -*- coding: utf-8 -*-
"""Figures for the Australian control scenarios (reads AU_control/ caches)."""
import csv
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "ar", os.path.join(HERE, "au_hipv_risk_maps.py"))
ar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ar)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update({
    "axes.unicode_minus": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
    "font.size": 12.5,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
})

OUT = os.path.join(HERE, "AU_control")
CMAP_BLUE = LinearSegmentedColormap.from_list(
    "dblue", ["#C6DBEF", "#9ECAE1", "#6BAED6", "#2171B5", "#08519C", "#08306B"])
DVMAX = 0.35
SHORT = {"M1": "Host resistance", "M2": "Predator release", "M3": "Sanitation",
         "E1": "M1t + M3", "E2": "M1t + M2 + M3", "E3": "M1 + M2 + M3"}

geo = json.load(open(os.path.join(HERE, "_geo", "au_geo.json"), encoding="utf-8"))
d = ar.load_fields(geo)
z = np.load(os.path.join(OUT, "au_control_fields.npz"))
base = z["base"]
run = {k: z[k] for k in ("A1", "M1", "M1t", "M2", "M3", "E1", "E2", "E3")}
mask_B2, mask_CROP, SEED = z["mask_B2"], z["mask_CROP"], z["SEED"]
W_HA, land = z["W_HA"], z["land"]
lon, lat = d["lon"], d["lat"]

rows = []
with open(os.path.join(OUT, "control_scenarios.csv"), encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        rows.append(dict(code=r["code"], name=r["strategy"], cells=int(r["cells"]),
                         area=float(r["area_1e4km2"]) * 1e4,
                         red=float(r["reduction_pct"]),
                         ben=float(r["averted_pct"]), cost=float(r["cost_pct"]),
                         net=float(r["net_pct"]), bcr=float(r["bcr"])))

BASE_HI = (base >= 0.5) & land
land_obj = ar.Land(geo)
SL = land_obj.state_lines(geo)

XC, YC = ar.albers(np.repeat(lon[None, :], lat.size, 0),
                   np.repeat(lat[:, None], lon.size, 1))
_rng = np.random.default_rng(7)
JX = XC + _rng.uniform(-0.5, 0.5, XC.shape) * ar.JITTER_KM
JY = YC + _rng.uniform(-0.5, 0.5, YC.shape) * ar.JITTER_KM
U_DRAW = np.random.default_rng(42).random(XC.shape)


def dots(ax, mask, color, size=2.1, zorder=4):
    jj, ii = np.where(mask & land)
    if jj.size:
        ax.scatter(JX[jj, ii], JY[jj, ii], s=size, c=color, edgecolors="none",
                   linewidths=0, zorder=zorder, rasterized=True)


def base_axes(fig, rect):
    ax = ar.map_axes(fig, rect, land_obj)
    ax.add_collection(LineCollection(SL, colors="#333333", linewidths=0.28, zorder=3))
    land_obj.outline(ax, lw=0.9)
    return ax


def figure_single(codes, fname):
    fig = plt.figure(figsize=(10.8, 7.8))
    sc = None
    for k, code in enumerate(codes):
        P = run[code]
        st = [x for x in rows if x["code"] == code][0]
        ax = base_axes(fig, [0.005 + k * 0.307, 0.575, 0.292, 0.375])
        dots(ax, P >= 0.5, "#D73027")
        ax.set_title("(%s) %s\n%d cells, $-%.1f\\%%$"
                     % ("abc"[k], SHORT[code], st["cells"], st["red"]),
                     fontsize=11.2, pad=3, linespacing=1.15)

        ax = base_axes(fig, [0.005 + k * 0.307, 0.090, 0.292, 0.375])
        cleared = BASE_HI & (P < 0.5)
        kept = BASE_HI & (P >= 0.5)
        dots(ax, kept & (U_DRAW < 0.72), "#7F7F7F", size=1.9, zorder=5)
        jj, ii = np.where(cleared & (U_DRAW < 0.78))
        if jj.size:
            dv = np.clip(base[jj, ii] - P[jj, ii], 0.0, DVMAX)
            order = np.argsort(dv)
            jj, ii, dv = jj[order], ii[order], dv[order]
            sc = ax.scatter(JX[jj, ii], JY[jj, ii], c=dv, cmap=CMAP_BLUE,
                            vmin=0.0, vmax=DVMAX, s=2.4, edgecolors="none",
                            linewidths=0, zorder=6, rasterized=True)
        ax.set_title("(%s) %d cleared\n%d remain"
                     % ("def"[k], int(cleared.sum()), int(kept.sum())),
                     fontsize=11.2, pad=3, linespacing=1.15)
    cax = fig.add_axes([0.945, 0.100, 0.012, 0.355])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_ticks([0.0, 0.1, 0.2, 0.3])
    cb.set_label("$\\Delta\\Pi=\\Pi_{base}-\\Pi_{ctrl}$", fontsize=12.5)
    cb.ax.tick_params(labelsize=10.5, length=3.5, width=0.8)
    h = [Line2D([], [], marker="o", ls="", ms=7.0, mfc="#D73027", mec="none"),
         Line2D([], [], marker="o", ls="", ms=7.0, mfc="#7F7F7F", mec="none"),
         Line2D([], [], marker="o", ls="", ms=7.0, mfc="#4292C6", mec="none")]
    fig.legend(h, ["residual high-risk ($\\Pi_{ctrl}\\geq0.5$)",
                   "high-risk before and after control",
                   "eliminated ($\\Pi_{base}\\geq0.5$, $\\Pi_{ctrl}<0.5$)"],
               loc="lower center", bbox_to_anchor=(0.47, 0.002), frameon=False,
               fontsize=10.2, ncol=3, handletextpad=0.3, columnspacing=1.0)
    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)
    return path


def figure_optimal(codes, fname):
    fig = plt.figure(figsize=(10.8, 7.8))
    for k, code in enumerate(codes):
        P = run[code]
        st = [x for x in rows if x["code"] == code][0]
        ax = base_axes(fig, [0.005 + k * 0.307, 0.590, 0.292, 0.360])
        cleared = BASE_HI & (P < 0.5)
        kept = BASE_HI & (P >= 0.5)
        dots(ax, cleared, "#4292C6", size=1.9, zorder=4)
        dots(ax, kept, "#D73027", size=2.0, zorder=5)
        ax.set_title("(%s) %s\n%d cells, $-%.1f\\%%$"
                     % ("abc"[k], code, st["cells"], st["red"]),
                     fontsize=11.2, pad=3, linespacing=1.15)

    ax = fig.add_axes([0.065, 0.105, 0.395, 0.360])
    labs = [x["code"] for x in rows[1:]]
    vals = [x["net"] for x in rows[1:]]
    cols = ["#2E7D32" if v > 0 else "#C62828" for v in vals]
    ax.bar(range(len(vals)), vals, color=cols, width=0.68)
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labs, fontsize=11.5)
    ax.set_ylabel("relative net benefit  (% of $L_{base}$)", fontsize=12.0)
    ax.set_title("(d) relative net economic benefit", fontsize=12.5, pad=5)
    for i, v in enumerate(vals):
        ax.text(i, v + (1.6 if v >= 0 else -3.9), "%+.1f" % v, ha="center",
                fontsize=10.0, color="#222222")
    ax.set_ylim(min(min(vals), 0) * 1.30 - 2.0, max(vals) * 1.24 + 4.0)
    ax.tick_params(labelsize=11.0, length=3.5, width=0.8)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(1.0)

    ax2 = fig.add_axes([0.575, 0.105, 0.395, 0.360])
    pts = [(x["cost"], x["ben"], x["code"]) for x in rows[1:]]
    ax2.scatter([p[0] for p in pts], [p[1] for p in pts], s=46, c="#4292C6",
                edgecolors="#08306B", linewidths=0.8, zorder=3)
    for cx, ry, cd in pts:
        near = [p[1] for p in pts
                if abs(p[0] - cx) < 4.0 and 0.0 < abs(p[1] - ry) < 6.0]
        dx, dy = (9, -15) if (near and ry < max(near)) else (6, 7)
        ax2.annotate(cd, (cx, ry), textcoords="offset points", xytext=(dx, dy),
                     fontsize=11.0, color="#12305a")
    env = sorted(pts, key=lambda p: p[0])
    fx, fy, cy = [0.0], [0.0], 0.0
    for px, py, _ in env:
        if py > cy:
            fx.append(px)
            fy.append(cy)
            cy = py
            fx.append(px)
            fy.append(py)
    ax2.plot(fx, fy, ls="--", lw=1.0, color="#555555", zorder=2)
    xm = max(p[0] for p in pts) * 1.12
    ax2.plot([0, xm], [0, xm], ls=":", lw=1.0, color="#B0413E", zorder=1)
    best = max(rows[1:], key=lambda x: x["net"])
    ax2.scatter([best["cost"]], [best["ben"]], s=210, marker="*",
                c="#FFC300", edgecolors="#7f5f00", linewidths=0.8, zorder=5)
    ax2.set_xlabel("relative control cost  (% of $L_{base}$)", fontsize=12.0)
    ax2.set_ylabel("averted loss  (% of $L_{base}$)", fontsize=12.0)
    ax2.set_title("(e) cost-effectiveness frontier", fontsize=12.5, pad=5)
    ax2.tick_params(labelsize=11.0, length=3.5, width=0.8)
    ax2.set_xlim(-1.5, xm)
    ax2.set_ylim(-8.0, 70.0)
    ax2.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right", "left", "bottom"):
        ax2.spines[s].set_visible(True)
        ax2.spines[s].set_linewidth(1.0)

    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)
    return path


print("saved", figure_single(["M1", "M2", "M3"], "figCTRL_1_single.png"))
print("saved", figure_optimal(["E1", "E2", "E3"], "figCTRL_2_optimal.png"))
