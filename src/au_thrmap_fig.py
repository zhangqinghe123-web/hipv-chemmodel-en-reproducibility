# -*- coding: utf-8 -*-
"""Maps of the two thresholds over the Australian grid.

(a) R1(x) = q(x)/delta_1: the cells with R1 > 1, and the boundary of the
    February high-risk belt Pi >= 0.5 for comparison.
(b) R2(x) = (m + alpha u_{1,1}(x))/delta_2 on the cells with R1 > 1.

Input : AU_risk_maps/au_risk_fields.npz, _geo/au_geo.json
Output: figAU_R1R2.png
"""
import importlib.util
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator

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

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 0.9,
})

z = np.load(os.path.join(HERE, "AU_risk_maps", "au_risk_fields.npz"))
lon, lat, land, q, cnt, Pi2 = z["lon"], z["lat"], z["land"], z["q"], z["cnt"], z["Pi2"]
geo = json.load(open(os.path.join(HERE, "_geo", "au_geo.json"), encoding="utf-8"))
land_obj = ar.Land(geo)
SL = land_obj.state_lines(geo)

D1, D2 = 0.08, 0.12
R, C, M, ALPHA = 0.10, 0.5, 0.05, 0.9
R1 = q / D1
P1 = (R + C * D1) / (C + R / np.maximum(q, 1e-9))
u11 = np.maximum(P1 - D1, 0.0)
R2 = np.where(land & (R1 > 1.0), (M + ALPHA * u11) / D2, np.nan)
mask1 = land & (R1 > 1.0)
print("R1>1: %d cells;  R2 range on R1>1: %.3f .. %.3f" %
      (mask1.sum(), np.nanmin(R2), np.nanmax(R2)))
m35 = land & (q >= 0.35)
print("q>=0.35: R2 range %.3f .. %.3f" % (R2[m35].min(), R2[m35].max()))

# ---- smooth field of R2 for display (masked outside R1 > 1)
F = np.where(land & (R1 > 1.0), R2, np.nan)
Ff = np.where(np.isfinite(F), F, np.nanmean(F[land]))
Ff = gaussian_filter(Ff, sigma=0.9)
interp = RegularGridInterpolator((lat, lon), Ff, bounds_error=False,
                                 fill_value=None)
Z2 = interp(np.column_stack([land_obj.LAT.ravel(), land_obj.LON.ravel()]))
Z2 = Z2.reshape(land_obj.mask.shape).astype(np.float32)
Z2[~land_obj.mask] = np.nan

# smooth Pi2 for the contour
Pif = gaussian_filter(np.where(land, Pi2, 0.0), sigma=0.9)
interpP = RegularGridInterpolator((lat, lon), Pif, bounds_error=False,
                                  fill_value=None)
ZP = interpP(np.column_stack([land_obj.LAT.ravel(), land_obj.LON.ravel()]))
ZP = ZP.reshape(land_obj.mask.shape).astype(np.float32)
ZP[~land_obj.mask] = np.nan

XX, YY = np.meshgrid(land_obj.xc, land_obj.yc)

CMAP_R2 = LinearSegmentedColormap.from_list(
    "r2", ["#2c6fbb", "#9ecae1", "#f7f7b6", "#fdd49e", "#c0392b"], N=256)

fig = plt.figure(figsize=(10.4, 4.8))
rects = [[0.005, 0.055, 0.455, 0.84], [0.515, 0.055, 0.455, 0.84]]

# ------------------------------------------------------------ (a) R1
ax = ar.map_axes(fig, rects[0], land_obj)
sc = land_obj.field(ax, np.where(land, R1, 0.0), lon, lat, ar.CMAP_Q,
                    0.0, 13.0, sigma=0.9)
ax.add_collection(LineCollection(SL, colors="#333333", linewidths=0.26,
                                 zorder=3))
# contour R1 = 1 : interpolate R1 onto the plate
F1 = gaussian_filter(np.where(land, R1, 0.0), sigma=0.9)
i1 = RegularGridInterpolator((lat, lon), F1, bounds_error=False,
                             fill_value=None)
Z1 = i1(np.column_stack([land_obj.LAT.ravel(), land_obj.LON.ravel()]))
Z1 = Z1.reshape(land_obj.mask.shape).astype(np.float32)
Z1[~land_obj.mask] = np.nan
c1 = ax.contour(XX, YY, Z1, levels=[1.0], colors="#08306b", linewidths=1.15,
                zorder=5)
c2 = ax.contour(XX, YY, ZP, levels=[0.5], colors="#c0392b", linewidths=1.1,
                zorder=6)
land_obj.outline(ax, lw=0.9)
ax.set_title("(a) $R_1(x)=q(x)/\\delta_1$:  7148 cells with $R_1>1$",
             fontsize=12.0, pad=3)
cax = fig.add_axes([0.468, 0.06, 0.009, 0.78])
cb = fig.colorbar(sc, cax=cax)
cb.set_label("$R_1$", fontsize=12.5)
cb.ax.tick_params(labelsize=11.0, length=3.5, width=0.9)

# ------------------------------------------------------------ (b) R2
ax = ar.map_axes(fig, rects[1], land_obj)
im = ax.imshow(Z2, extent=land_obj.extent, origin="lower", cmap=CMAP_R2,
               vmin=0.4, vmax=1.6, interpolation="bilinear", zorder=1)
im.set_clip_path(land_obj.path, ax.transData)
ax.add_collection(LineCollection(SL, colors="#333333", linewidths=0.26,
                                 zorder=3))
c3 = ax.contour(XX, YY, ZP, levels=[0.5], colors="#000000", linewidths=1.0,
                zorder=6)
land_obj.outline(ax, lw=0.9)
ax.set_title("(b) $R_2(x)=(m+\\alpha u_{1,1})/\\delta_2$ on $\\{R_1>1\\}$",
             fontsize=12.0, pad=3)
cax = fig.add_axes([0.978, 0.06, 0.009, 0.78])
cb = fig.colorbar(im, cax=cax)
cb.set_label("$R_2$", fontsize=12.5)
cb.set_ticks([0.4, 0.7, 1.0, 1.3, 1.6])
cb.ax.tick_params(labelsize=11.0, length=3.5, width=0.9)

out = os.path.join(HERE, "figAU_R1R2.png")
fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight",
            pad_inches=0.02)
plt.close(fig)
print("saved", out)
