# -*- coding: utf-8 -*-
"""Australian analogue of Figs. 7.6-7.8 of the wheat-stripe-rust paper.

    figAU_1_habitat_suitability.png   relative habitat suitability q(x)
    figAU_2_obs_season.png            q(x) + cumulative observed occurrence (2 x 3)
    figAU_3_sim_season.png            simulated detection probability Pi(t,x) (2 x 3)

Rendering follows the reference paper exactly: the fields are drawn on a 2.5 km
Albers equal-area plate, clipped to a Natural Earth 1:10m coastline, with the
state borders underneath, so no computational grid is visible.

    * computational grid : 0.25 deg (the resolution of the reference paper)
    * drawing grid       : 2.5 km Albers (EPSG:3577-like, GRS80)

Data (all in HIPV_data):
    Tetranychus_urticae_AU_occurrences.csv     1858 records
    Phytoseiulus_persimilis_AU_occurrences.csv  232 records
    vegetation_ndvi_au.npz                     NDVI, 0.5 deg
    host_crop_density_au.npz                   host-crop density, 0.5 deg
    _geo/au_geo.json                           Natural Earth 1:10m geometry
"""
import csv
import io
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

for _f in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"):
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass
plt.rcParams.update({
    "axes.unicode_minus": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
    "font.size": 14.0,
    "axes.titlesize": 15.0,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
})

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "AU_risk_maps")
os.makedirs(OUT, exist_ok=True)

NATIVE = 0.25          # computational grid, degrees
RES_KM = 2.5           # drawing grid, km
SMOOTH = 0.9           # Gaussian pre-smoothing on the computational grid, cells
JITTER_KM = 20.0       # scatter jitter inside a cell (Fig. 7.8 display convention)
PI_SHOW = 0.29         # Fig. 7.8 only marks cells above this detection probability

# ------------------------------------------------------------- projection
_A = 6378137.0
_F = 1 / 298.257222101
_E2 = _F * (2 - _F)
_E = np.sqrt(_E2)
_P0, _P1, _P2 = np.radians([0.0, -18.0, -36.0])     # lat_0, lat_1, lat_2
_L0 = np.radians(132.0)


def _m(phi):
    s = np.sin(phi)
    return np.cos(phi) / np.sqrt(1 - _E2 * s * s)


def _q(phi):
    s = np.sin(phi)
    return (1 - _E2) * (s / (1 - _E2 * s * s)
                        - np.log((1 - _E * s) / (1 + _E * s)) / (2 * _E))


_Q0, _Q1, _Q2 = _q(_P0), _q(_P1), _q(_P2)
_N = (_m(_P1) ** 2 - _m(_P2) ** 2) / (_Q2 - _Q1)
_C = _m(_P1) ** 2 + _N * _Q1
_RHO0 = _A * np.sqrt(_C - _N * _Q0) / _N


def albers(lon, lat):
    """lon/lat in degrees -> Australian Albers equal-area, km."""
    lon, lat = np.radians(lon), np.radians(lat)
    rho = _A * np.sqrt(np.maximum(_C - _N * _q(lat), 0.0)) / _N
    th = _N * (lon - _L0)
    return rho * np.sin(th) / 1000.0, (_RHO0 - rho * np.cos(th)) / 1000.0


def albers_inv(x, y):
    """Australian Albers (km) -> lon/lat in degrees."""
    x = np.asarray(x, dtype=float) * 1000.0
    y = np.asarray(y, dtype=float) * 1000.0
    q = (_C - (x * x + (_RHO0 - y) ** 2) * _N ** 2 / _A ** 2) / _N
    th = np.arctan2(x, _RHO0 - y)
    th = np.where(_N < 0, th - np.pi, th)
    th = (th + np.pi) % (2 * np.pi) - np.pi
    phi = np.arcsin(np.clip(q / 2.0, -1.0, 1.0))
    for _ in range(30):
        s, c = np.sin(phi), np.cos(phi)
        d = 1 - _E2 * s * s
        qq = (1 - _E2) * (s / d - np.log((1 - _E * s) / (1 + _E * s)) / (2 * _E))
        phi = phi + d * d / (2 * c * (1 - _E2)) * (q - qq)
    return np.degrees(_L0 + th / _N), np.degrees(phi)


# ------------------------------------------------------------- land plate
class Land(object):
    """2.5 km Albers plate built from the Natural Earth 1:10m coastline."""

    def __init__(self, geo, res=RES_KM, pad=30.0):
        from affine import Affine
        from rasterio.features import rasterize
        from shapely.geometry import Polygon

        self.rings_ll = [np.asarray(geo[k], dtype=float) for k in ("mainland", "tasmania")]
        self.rings_km = [np.column_stack(albers(r[:, 0], r[:, 1])) for r in self.rings_ll]
        pts = np.vstack(self.rings_km)
        self.pad = pad
        self.res = res
        self.x0 = np.floor((pts[:, 0].min() - pad) / res) * res
        self.y0 = np.floor((pts[:, 1].min() - pad) / res) * res
        self.ni = int(np.ceil((pts[:, 0].max() + pad - self.x0) / res))
        self.nj = int(np.ceil((pts[:, 1].max() + pad - self.y0) / res))
        trans = Affine(res, 0, self.x0, 0, -res, self.y0 + self.nj * res)
        polys = [Polygon(r) for r in self.rings_km]
        m = rasterize([(p, 1) for p in polys], out_shape=(self.nj, self.ni),
                      transform=trans, fill=0, dtype="uint8")
        self.mask = m[::-1].astype(bool)          # row 0 = southernmost
        self.xc = self.x0 + (np.arange(self.ni) + 0.5) * res
        self.yc = self.y0 + (np.arange(self.nj) + 0.5) * res
        self.extent = (self.x0, self.x0 + self.ni * res,
                       self.y0, self.y0 + self.nj * res)

        # lon/lat of every plate node (needed to sample the 0.25 deg fields)
        X, Y = np.meshgrid(self.xc, self.yc)
        self.LON, self.LAT = albers_inv(X, Y)
        self.LON = self.LON.astype(np.float32)
        self.LAT = self.LAT.astype(np.float32)

        # clip path = the same rings that are drawn, so field and outline register
        verts, codes = [], []
        for r in self.rings_km:
            verts.append(r)
            c = np.full(len(r), Path.LINETO, dtype=np.uint8)
            c[0] = Path.MOVETO
            codes.append(c)
        verts = [np.vstack(verts)]
        codes = [np.concatenate(codes)]
        self.path = Path(np.vstack([v for v in verts]),
                         np.concatenate([c for c in codes]))

    def outline(self, ax, lw=1.25, color="black"):
        for r in self.rings_km:
            ax.plot(r[:, 0], r[:, 1], color=color, lw=lw, zorder=6,
                    solid_capstyle="round", solid_joinstyle="round")

    def field(self, ax, A, lon, lat, cmap, vmin=0.0, vmax=1.0, sigma=SMOOTH,
              interp="bilinear"):
        """Smooth + bilinear-resample a coarse lon/lat field onto the plate."""
        filled = A.astype(float)
        bad = ~np.isfinite(filled)
        if bad.any():
            ind = ndimage.distance_transform_edt(bad, return_distances=False,
                                                 return_indices=True)
            filled = filled[tuple(ind)]
        if sigma > 0:
            filled = ndimage.gaussian_filter(filled, sigma=sigma)
        f = RegularGridInterpolator((lat, lon), filled, bounds_error=False,
                                    fill_value=None)
        Z = f(np.column_stack([self.LAT.ravel(), self.LON.ravel()]))
        Z = Z.reshape(self.mask.shape).astype(np.float32)
        Z[~self.mask] = np.nan
        im = ax.imshow(Z, extent=self.extent, origin="lower", cmap=cmap,
                       vmin=vmin, vmax=vmax, interpolation=interp, zorder=1)
        im.set_clip_path(self.path, ax.transData)
        return im

    def state_lines(self, geo):
        """State borders, dropping the maritime borders that fall in the sea."""
        out = []
        for a in geo["state_lines"]:
            a = np.asarray(a, dtype=float)
            x, y = albers(a[:, 0], a[:, 1])
            ii = np.floor((x - self.x0) / self.res).astype(int)
            jj = np.floor((y - self.y0) / self.res).astype(int)
            ok = (ii >= 0) & (ii < self.ni) & (jj >= 0) & (jj < self.nj)
            if not ok.any():
                continue
            on = np.zeros(ok.sum(), dtype=bool)
            on[ok] = self.mask[jj[ok], ii[ok]]
            if on.mean() > 0.89:
                out.append(np.column_stack([x, y]))
        return out


# ------------------------------------------------------------- data
def fill_nan(a):
    out = np.array(a, dtype=float)
    bad = ~np.isfinite(out)
    if bad.any():
        ind = ndimage.distance_transform_edt(bad, return_distances=False,
                                             return_indices=True)
        out = out[tuple(ind)]
    return out


def mask_lonlat(lon, lat, rings):
    from affine import Affine
    from rasterio.features import rasterize
    from shapely.geometry import Polygon

    res = lon[1] - lon[0]
    trans = Affine(res, 0, lon[0] - res / 2, 0, -res, lat[-1] + 0.5 * (lat[1] - lat[0]))
    polys = [Polygon(r) for r in rings]
    m = rasterize([(p, 1) for p in polys], out_shape=(lat.size, lon.size),
                  transform=trans, fill=0, dtype="uint8")
    return m[::-1].astype(bool)


def read_events(fname):
    out = []
    with io.open(os.path.join(HERE, fname), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            try:
                la = float(r["decimalLatitude"])
                lo = float(r["decimalLongitude"])
            except (TypeError, ValueError, KeyError):
                continue
            try:
                mo = int(float(r["month"]))
            except (TypeError, ValueError):
                mo = None
            out.append((la, lo, mo))
    return out


def load_fields(geo):
    global _GRID_CTX
    z = np.load(os.path.join(HERE, "grid_meta_AU.npz"))
    lon0, lat0 = z["lon_centers"], z["lat_centers"]
    dl = lon0[1] - lon0[0]
    dp = lat0[1] - lat0[0]
    lon = lon0[0] + 0.5 * dl * np.arange(2 * lon0.size - 1)
    lat = lat0[0] + 0.5 * dp * np.arange(2 * lat0.size - 1)

    V = np.load(os.path.join(HERE, "vegetation_ndvi_au.npz"))["V"]
    dens = np.load(os.path.join(HERE, "host_crop_density_au.npz"))["dens"]

    YY, XX = np.meshgrid(lat, lon, indexing="ij")
    pts = np.column_stack([YY.ravel(), XX.ravel()])

    def up(A):
        f = RegularGridInterpolator((lat0, lon0), fill_nan(A), bounds_error=False,
                                    fill_value=None)
        return f(pts).reshape(YY.shape)

    land = mask_lonlat(lon, lat, [np.asarray(geo[k]) for k in ("mainland", "tasmania")])
    V = np.where(land, up(V), np.nan)
    dens = np.where(land, up(dens), 0.0)
    _GRID_CTX.clear()
    _GRID_CTX.update(lon=lon, lat=lat, land=land)
    _DIFF_CACHE.clear()
    return dict(lon=lon, lat=lat, V=V, dens=dens, land=land)


def grid_records(d, pts):
    """Record -> (row, col, count) on the computational grid, land only."""
    lon, lat = d["lon"], d["lat"]
    cnt = np.zeros(d["land"].shape, dtype=int)
    keep = []
    for la, lo, mo in pts:
        i = int(np.abs(lon - lo).argmin())
        j = int(np.abs(lat - la).argmin())
        if d["land"][j, i]:
            cnt[j, i] += 1
            keep.append((la, lo, mo))
    return cnt, keep


# ------------------------------------------------------------- logistic fit
def logistic_fit(X, y, w, lam=0.05, iters=80):
    n, k = X.shape
    beta = np.zeros(k)
    R = lam * np.eye(k)
    R[0, 0] = 0.0
    for _ in range(iters):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        W = w * p * (1.0 - p)
        g = X.T @ (w * (y - p)) - R @ beta
        H = (X * W[:, None]).T @ X + R
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def build_suitability(d, cnt):
    land = d["land"]
    ndvi = np.where(land, d["V"], np.nan)
    dens = np.log1p(np.where(land, d["dens"], 0.0))
    lat = np.repeat(d["lat"][:, None], d["lon"].size, axis=1)

    pres = (cnt > 0) & land
    wgt = np.minimum(cnt, 5.0)

    mu_nd, sd_nd = np.nanmean(ndvi[land]), np.nanstd(ndvi[land])
    mu_h, sd_h = dens[land].mean(), dens[land].std() + 1e-12

    def feats(m):
        z1 = (ndvi[m] - mu_nd) / sd_nd
        z2 = (dens[m] - mu_h) / sd_h
        z3 = (np.abs(lat[m]) - 26.0) / 8.0
        return np.column_stack([np.ones(z1.size), z1, z2, z3, z1 * z1])

    Xp, wp = feats(pres), wgt[pres]
    wp = wp / wp.sum()
    absm = land & ~pres
    Xa, wa = feats(absm), np.full(int(absm.sum()), 1.0 / absm.sum())
    beta = logistic_fit(np.vstack([Xp, Xa]),
                        np.concatenate([np.ones(Xp.shape[0]), np.zeros(Xa.shape[0])]),
                        np.concatenate([wp, wa]))
    q = np.full(land.shape, np.nan)
    q[land] = 1.0 / (1.0 + np.exp(-np.clip(feats(land) @ beta, -30, 30)))
    q = q / np.nanmax(q)
    return q, beta


# ------------------------------------------------------------- model
BASE = dict(r=0.10, K=1.0, c=0.5, h=0.0, e1=0.5,
            m=0.05, alpha=0.9, mu=0.8, s1=0.08, s2=0.12,
            dP=0.50, d1=1.00, d2=0.25, d3=1.00, k=3.0, b=1.0,
            chi=0.90, xi=2.00)

DAY_PER_UNIT = 30.0
SCALE = (0.5 / NATIVE) ** 2          # keep the physical diffusivities of the 0.5 deg run
DT = 0.02 / SCALE


def gp(P, h):
    return P / (1.0 + h * P)


_GRID_CTX = {}
_DIFF_CACHE = {}
KERNEL_B_KM = 25.0
KERNEL_RCUT = 4.0


def _sym_scale(W, tol=1e-14, itmax=400):
    """Symmetric Sinkhorn scaling S = diag(g) W diag(g) with unit row sums."""
    g = 1.0 / np.sqrt(np.maximum(np.asarray(W.sum(1)).ravel(), 1e-300))
    for _ in range(itmax):
        D = diags(g)
        S = (D @ W @ D).tocsr()
        rs = np.asarray(S.sum(1)).ravel()
        if np.max(np.abs(rs - 1.0)) <= tol:
            break
        g = g / np.sqrt(rs)
    return S


def _build_diffusion_kernel(land):
    """Truncated exponential kernel on the discrete land-cell network.

    Following the wheat-site formulation, the exponential jump kernel
    exp(-d/b) is truncated at Rcut*b, symmetrically scaled to unit row sums,
    and its jump rate is fixed by matching the second moment to the same
    physical diffusivity as the five-point operator on the 0.25 degree grid.
    """
    key = (land.shape, int(land.sum()))
    if key in _DIFF_CACHE:
        return _DIFF_CACHE[key]
    if not _GRID_CTX:
        raise RuntimeError("load_fields must be called before lap_masked")
    lon, lat = _GRID_CTX["lon"], _GRID_CTX["lat"]
    lon2d, lat2d = np.meshgrid(lon, lat)
    XM, YM = albers(lon2d, lat2d)
    coords = np.column_stack([XM[land], YM[land]])
    n = coords.shape[0]

    tree = cKDTree(coords)
    nb = tree.query_ball_point(coords, KERNEL_RCUT * KERNEL_B_KM,
                               return_sorted=True)
    row = np.repeat(np.arange(n), [len(v) for v in nb])
    col = np.concatenate(nb)
    d = np.hypot(coords[row, 0] - coords[col, 0],
                 coords[row, 1] - coords[col, 1])
    w = np.exp(-d / KERNEL_B_KM)
    W = csr_matrix((w, (row, col)), shape=(n, n))
    K = _sym_scale((W + W.T) * 0.5)
    co = K.tocoo()
    dd = np.hypot(coords[co.row, 0] - coords[co.col, 0],
                  coords[co.row, 1] - coords[co.col, 1])
    m2 = float(np.sum(co.data * dd ** 2)) / max(n, 1)
    out_d = np.asarray(K.sum(1)).ravel()

    cell_km2 = (NATIVE * 111.32) * (NATIVE * 111.32 * np.cos(np.radians(lat2d)))
    h_km = float(np.sqrt(np.mean(cell_km2[land])))
    scale = 4.0 * h_km ** 2 / m2 if m2 > 0 else 0.0
    _DIFF_CACHE[key] = (K, out_d, scale)
    return _DIFF_CACHE[key]


def lap_masked(f, land, dx=1.0):
    K, out_d, scale = _build_diffusion_kernel(land)
    flat = f[land]
    out = np.zeros_like(f)
    out[land] = scale * (K @ flat - out_d * flat) / dx ** 2
    return out


def taxis_masked(u, v, coef, land, dx=1.0):
    ny, nx = u.shape
    out = np.zeros_like(u)
    dvx = (v[:, 1:] - v[:, :-1]) / dx
    ok = land[:, 1:] & land[:, :-1]
    wx = coef * dvx
    Fx = np.zeros((ny, nx + 1))
    Fx[:, 1:nx] = np.where(ok, np.where(wx < 0.0, wx * u[:, :-1], wx * u[:, 1:]), 0.0)
    out += (Fx[:, 1:] - Fx[:, :-1]) / dx
    dvy = (v[1:, :] - v[:-1, :]) / dx
    ok = land[1:, :] & land[:-1, :]
    wy = coef * dvy
    Fy = np.zeros((ny + 1, nx))
    Fy[1:ny, :] = np.where(ok, np.where(wy < 0.0, wy * u[:-1, :], wy * u[1:, :]), 0.0)
    out += (Fy[1:, :] - Fy[:-1, :]) / dx
    return np.where(land, out, 0.0)


def simulate_season(d, q, cnt2, p=None, days=180.0, seed_q=0.35, seed_frac=0.01,
                    snap_days=None):
    p = dict(BASE if p is None else p)
    land = d["land"]
    K = np.where(land, np.maximum(q, 0.0), 1.0)
    P = np.where(land, 0.6 * K, 0.0)
    u1 = np.where(land & (K >= seed_q), seed_frac * K, 0.0)
    u2 = np.where(land & (cnt2 > 0), 0.02 * K, 0.0)
    v = np.where(land, gp(P, p["h"]) * u1 + p["b"] * u2, 0.0)

    kmax = SCALE
    nt = int(round(days / DAY_PER_UNIT / DT))
    snaps, peak = {}, np.zeros_like(P)
    for n in range(nt + 1):
        t_day = n * DT * DAY_PER_UNIT
        for sd in (snap_days or []):
            if sd not in snaps and t_day >= sd - 1e-9:
                snaps[sd] = peak.copy()
        if n == nt:
            break
        gP = gp(P, p["h"])
        N1 = (p["chi"] * taxis_masked(u1, v, 1.0, land)
              + u1 * (gP - p["s1"] - u1 - p["e1"] * u2))
        N2 = (-p["xi"] * taxis_masked(u2, v, 1.0, land)
              + u2 * (p["m"] + p["alpha"] * u1 - p["mu"] * u2 - p["s2"]))
        NP = p["r"] * P * (1.0 - P / np.where(K > 0, K, 1.0)) - p["c"] * gP * u1
        N3 = p["k"] * gP * u1 + p["k"] * p["b"] * u2 - p["k"] * v

        P = np.maximum(P + DT * (kmax * p["dP"] * lap_masked(P, land) + NP), 0.0)
        u1 = np.maximum(u1 + DT * (kmax * p["d1"] * lap_masked(u1, land) + N1), 0.0)
        u2 = np.maximum(u2 + DT * (kmax * p["d2"] * lap_masked(u2, land) + N2), 0.0)
        v = np.maximum(v + DT * (kmax * p["d3"] * lap_masked(v, land) + N3), 0.0)
        for a in (P, u1, u2, v):
            np.copyto(a, np.where(land, a, 0.0))
        peak = np.maximum(peak, u1)

    return dict(peak=peak, snaps=snaps, u1=u1, u2=u2, P=P, v=v, land=land)


def detection_prob(peak, u1ref=0.146857, p_detect=0.05, h_scale=150.0):
    return 1.0 - (1.0 - p_detect) ** np.maximum(h_scale * peak / u1ref, 0.0)


def coarsen(A, f=2):
    """Max-pool a fine grid onto the 0.5 deg grid of the reference paper."""
    ny, nx = (A.shape[0] // f) * f, (A.shape[1] // f) * f
    return A[:ny, :nx].reshape(ny // f, f, nx // f, f).max(axis=(1, 3))


def auc_of(score, obs, land):
    o = obs[land].astype(int)
    s = score[land]
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, s.size + 1)
    n1, n0 = int(o.sum()), int((1 - o).sum())
    return (ranks[o == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


# ------------------------------------------------------------- plotting
CMAP_Q = LinearSegmentedColormap.from_list(
    "suitability", [(0.00, "#F6DCC9"), (0.18, "#EFC3A4"), (0.34, "#E4BE8B"),
                    (0.50, "#DCD07E"), (0.64, "#B4D96E"), (0.80, "#5FB451"),
                    (1.00, "#0B6E2C")], N=256)
CMAP_PI = LinearSegmentedColormap.from_list(
    "detection", [(0.00, "#FFF7F3"), (0.20, "#FDD0C0"), (0.42, "#FC9272"),
                  (0.66, "#EF3B2C"), (0.85, "#B3121F"), (1.00, "#67000D")], N=256)

MONTH_LABEL = {9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb"}
SEASON_MONTHS = [9, 10, 11, 12, 1, 2]


def map_axes(fig, rect, land):
    ax = fig.add_axes(rect)
    ax.set_xlim(land.extent[0], land.extent[1])
    ax.set_ylim(land.extent[2], land.extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    return ax


def colorbar(fig, rect, sc, label, ticks):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(sc, cax=cax)
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=13, length=4, width=0.9)
    cb.outline.set_linewidth(0.9)
    cb.set_label(label, fontsize=14.0)
    return cb


# ------------------------------------------------------------- figures
def figure_resolution_compare(land, d, q, sl):
    """The same region drawn the old way (0.5 deg cells, mask-contour coastline)
    and the new way (smoothed field on a 2.5 km plate)."""
    n2 = coarsen(np.isfinite(q).astype(float), 2)
    s2 = coarsen(np.nan_to_num(q), 2)
    q5 = np.where(n2 > 0, s2 / np.maximum(n2, 1e-9), np.nan)
    m5 = n2 > 0
    lon5 = d["lon"][0::2][: q5.shape[1]] + 0.125
    lat5 = d["lat"][0::2][: q5.shape[0]] + 0.125

    # nearest coarse cell for every plate node
    dl5 = 2.0 * (d["lon"][1] - d["lon"][0])
    dp5 = 2.0 * (d["lat"][1] - d["lat"][0])
    ii = np.clip(np.rint((land.LON - lon5[0]) / dl5).astype(int), 0, q5.shape[1] - 1)
    jj = np.clip(np.rint((land.LAT - lat5[0]) / dp5).astype(int), 0, q5.shape[0] - 1)
    mc = m5[jj, ii]
    Zc = np.where(mc, q5[jj, ii], np.nan).astype(np.float32)

    _X, _Y = albers(np.array([145.0, 151.0, 145.0, 151.0]),
                    np.array([-35.0, -35.0, -29.5, -29.5]))
    x0 = (float(_X.min()), float(_X.max()))
    y0 = (float(_Y.min()), float(_Y.max()))
    fig = plt.figure(figsize=(11.2, 4.9))
    ax = fig.add_axes([0.004, 0.02, 0.487, 0.84])
    ax.set_xlim(x0[0], x0[1])
    ax.set_ylim(y0[0], y0[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.imshow(Zc, extent=land.extent, origin="lower", cmap=CMAP_Q, vmin=0, vmax=1,
              interpolation="nearest", zorder=1)
    si = (land.xc >= x0[0] - 5) & (land.xc <= x0[1] + 5)
    sj = (land.yc >= y0[0] - 5) & (land.yc <= y0[1] + 5)
    ax.contour(land.xc[si], land.yc[sj], mc[np.ix_(sj, si)].astype(float),
               levels=[0.5], colors="black", linewidths=1.1, zorder=6)
    ax.set_title("(a) old: one colour per 0.5$^\\circ$ cell, coastline = 0.5$^\\circ$ mask contour",
                 fontsize=14.0, pad=3)

    ax = fig.add_axes([0.508, 0.02, 0.487, 0.84])
    ax.set_xlim(x0[0], x0[1])
    ax.set_ylim(y0[0], y0[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    land.field(ax, q, d["lon"], d["lat"], CMAP_Q)
    ax.add_collection(LineCollection(sl, colors="#222222", linewidths=0.35, zorder=3))
    land.outline(ax, lw=1.1)
    ax.set_title("(b) new: 0.25$^\\circ$ field smoothed onto a 2.5 km plate, "
                 "Natural Earth 1:10m coastline", fontsize=14.0, pad=3)

    path = os.path.join(OUT, "figAU_0_resolution_compare.png")
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def figure_q(land, d, q, sl, ncell):
    fig = plt.figure(figsize=(7.4, 6.0))
    ax = map_axes(fig, [0.005, 0.005, 0.80, 0.99], land)
    sc = land.field(ax, q, d["lon"], d["lat"], CMAP_Q)
    ax.add_collection(LineCollection(sl, colors="#222222", linewidths=0.28, zorder=3))
    land.outline(ax)
    colorbar(fig, [0.845, 0.20, 0.017, 0.62], sc, "relative habitat suitability  $q(x)$",
             [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    path = os.path.join(OUT, "figAU_1_habitat_suitability.png")
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


def figure_obs(land, d, q, sl, ev, cells):
    fig = plt.figure(figsize=(10.8, 8.4))
    seen = np.zeros(d["land"].shape, dtype=bool)
    kx, ky = albers(np.array([e[1] for e in ev]), np.array([e[0] for e in ev]))
    sc = None
    for k, mo in enumerate(SEASON_MONTHS):
        r, c = divmod(k, 3)
        ax = map_axes(fig, [0.005 + c * 0.310, 0.505 - r * 0.492, 0.298, 0.482], land)
        sc = land.field(ax, q, d["lon"], d["lat"], CMAP_Q)
        ax.add_collection(LineCollection(sl, colors="#333333", linewidths=0.26, zorder=3))
        land.outline(ax, lw=0.95)
        order = SEASON_MONTHS[:k + 1]
        for i, (la, lo, m) in enumerate(ev):
            if m in order:
                j = int(np.abs(d["lat"] - la).argmin())
                ii = int(np.abs(d["lon"] - lo).argmin())
                if d["land"][j, ii]:
                    seen[j, ii] = True
        jj, ii = np.where(seen)
        if jj.size:
            x, y = albers(d["lon"][ii], d["lat"][jj])
            ax.scatter(x, y, s=9, c="#0022AA", edgecolors="#001155",
                       linewidths=0.18, zorder=4)
        ax.set_title("Through %s\n1930\u20132024 pooled, $n=%d$"
                     % (MONTH_LABEL[mo], seed_count(seen)),
                     fontsize=14.0, pad=3, linespacing=1.1)
    colorbar(fig, [0.938, 0.09, 0.012, 0.845], sc, "habitat suitability  $q$",
             [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    path = os.path.join(OUT, "figAU_2_obs_season.png")
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def seed_count(seen):
    return int(seen.sum())


def figure_sim(land, d, q, sl, sim, p):
    """Fig. 7.8 style: one small marker per cell, jittered inside the cell and
    thinned exactly as in the reference script (keep prob. 0.66*Pi^0.55, cap 0.62)."""
    fig = plt.figure(figsize=(10.8, 8.5))
    Pi = {}
    for k, mo in enumerate(SEASON_MONTHS):
        day = min(int((k + 1) * 30.0), 180)
        Pi[mo] = detection_prob(sim["snaps"].get(day, sim["peak"]))

    XC, YC = albers(d["lon"][None, :], d["lat"][:, None])
    rng = np.random.default_rng(7)
    jx = XC + rng.uniform(-0.5, 0.5, XC.shape) * JITTER_KM
    jy = YC + rng.uniform(-0.5, 0.5, XC.shape) * JITTER_KM
    u_draw = np.random.default_rng(42).random(XC.shape)

    sc = None
    for k, mo in enumerate(SEASON_MONTHS):
        r, c = divmod(k, 3)
        ax = map_axes(fig, [0.005 + c * 0.310, 0.505 - r * 0.492, 0.298, 0.482], land)
        ax.add_collection(LineCollection(sl, colors="#222222", linewidths=0.30, zorder=3))
        land.outline(ax, lw=0.95)
        v = np.where(d["land"], Pi[mo], 0.0)
        keep = d["land"] & (v >= PI_SHOW) & (
            u_draw < np.clip(0.66 * v ** 0.55, 0.0, 0.62))
        idx = np.where(keep)
        if idx[0].size:
            order = np.argsort(v[idx])
            jj, ii = idx[0][order], idx[1][order]
            sc = ax.scatter(jx[jj, ii], jy[jj, ii], c=v[jj, ii], cmap=CMAP_PI,
                            vmin=0.0, vmax=1.0, s=2.2, edgecolors="none",
                            linewidths=0, zorder=4)
        hi = int((Pi[mo] >= 0.5)[d["land"]].sum())
        ax.set_title("Day %d (end of %s)\n%d high-risk cells"
                     % (30 * (k + 1), MONTH_LABEL[mo], hi),
                     fontsize=14.0, pad=3, linespacing=1.1)
    colorbar(fig, [0.938, 0.09, 0.012, 0.845], sc,
             "detection probability  $\\Pi(t,x)$", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    path = os.path.join(OUT, "figAU_3_sim_season.png")
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path, Pi


def figure_sim_field(land, d, q, sl, sim, p):
    """The same Pi(t,x) drawn as a continuous field (model output, no display convention)."""
    fig = plt.figure(figsize=(10.8, 8.5))
    Pi = {}
    for k, mo in enumerate(SEASON_MONTHS):
        day = min(int((k + 1) * 30.0), 180)
        Pi[mo] = detection_prob(sim["snaps"].get(day, sim["peak"]))
    sc = None
    for k, mo in enumerate(SEASON_MONTHS):
        r, c = divmod(k, 3)
        ax = map_axes(fig, [0.005 + c * 0.310, 0.505 - r * 0.492, 0.298, 0.482], land)
        sc = land.field(ax, np.where(d["land"], Pi[mo], 0.0), d["lon"], d["lat"],
                        CMAP_PI, vmin=0.0, vmax=1.0)
        ax.add_collection(LineCollection(sl, colors="#333333", linewidths=0.26, zorder=3))
        land.outline(ax, lw=0.95)
        hi = int((Pi[mo] >= 0.5)[d["land"]].sum())
        ax.set_title("Day %d (end of %s)\n%d high-risk cells"
                     % (30 * (k + 1), MONTH_LABEL[mo], hi),
                     fontsize=14.0, pad=3, linespacing=1.1)
    colorbar(fig, [0.938, 0.09, 0.012, 0.845], sc,
             "detection probability  $\\Pi(t,x)$", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    path = os.path.join(OUT, "figAU_3b_sim_season_field.png")
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path, Pi


# ------------------------------------------------------------- main
def main():
    geo = json.load(open(os.path.join(HERE, "_geo", "au_geo.json"), encoding="utf-8"))
    land = Land(geo)
    print("plate %d x %d at %.1f km, land nodes %d"
          % (land.nj, land.ni, land.res, land.mask.sum()))
    sl = land.state_lines(geo)

    d = load_fields(geo)
    print("computational grid %.2f deg: %d x %d, land cells %d"
          % (NATIVE, d["lat"].size, d["lon"].size, d["land"].sum()))

    ev = read_events("Tetranychus_urticae_AU_occurrences.csv")
    evp = read_events("Phytoseiulus_persimilis_AU_occurrences.csv")
    cnt, ev = grid_records(d, ev)
    cnt2, evp = grid_records(d, evp)
    print("records on land: u1 %d in %d cells, u2 %d in %d cells"
          % (cnt.sum(), (cnt > 0).sum(), cnt2.sum(), (cnt2 > 0).sum()))

    q, beta = build_suitability(d, cnt)
    print("logistic beta:", np.round(beta, 4))
    print("q on land: min %.4f  median %.4f  max %.4f"
          % (np.nanmin(q), np.nanmedian(q), np.nanmax(q)))
    print("cells with R1 = q/delta_1 > 1: %d"
          % int(((q > BASE["s1"]) & d["land"]).sum()))

    print("saved", figure_q(land, d, q, sl, int(d["land"].sum())))
    print("saved", figure_resolution_compare(land, d, q, sl))
    print("saved", figure_obs(land, d, q, sl, ev, cnt))

    snap_days = [int((k + 1) * 30.0) for k in range(len(SEASON_MONTHS))]
    sim = simulate_season(d, q, cnt2, snap_days=snap_days)
    print("u1 max %.4f  u2 max %.4f  P range [%.3f, %.3f]"
          % (sim["u1"].max(), sim["u2"].max(),
             sim["P"][d["land"]].min(), sim["P"].max()))
    p3, Pi = figure_sim(land, d, q, sl, sim, BASE)
    print("saved", p3)
    print("saved", figure_sim_field(land, d, q, sl, sim, BASE)[0])

    obs = (cnt > 0) & d["land"]
    pred = (Pi[2] >= 0.5) & d["land"]
    inter = int((obs & pred).sum())
    print("\nagreement, February Pi >= 0.5 vs records:")
    print("  observed %d, predicted %d, overlap %d, IoU %.3f, recall %.3f, precision %.3f"
          % (obs.sum(), pred.sum(), inter, inter / max((obs | pred).sum(), 1),
             inter / max(obs.sum(), 1), inter / max(pred.sum(), 1)))
    print("  AUC %.3f    high-risk cells over the season: %s"
          % (auc_of(Pi[2], obs, d["land"]),
             [int((Pi[m] >= 0.5)[d["land"]].sum()) for m in SEASON_MONTHS]))

    # the same comparison after coarse-graining to the 0.5 deg grid of the reference paper
    Pi5 = coarsen(Pi[2], 2)
    obs5 = coarsen(obs.astype(float), 2) > 0
    land5 = coarsen(d["land"].astype(float), 2) > 0
    pred5 = (Pi5 >= 0.5) & land5
    io = int((obs5 & pred5).sum())
    print("at 0.5 deg (paper-comparable): observed %d, predicted %d, overlap %d, "
          "IoU %.3f, recall %.3f, precision %.3f, AUC %.3f"
          % (int((obs5 & land5).sum()), int(pred5.sum()), io,
             io / max((obs5 | pred5).sum(), 1), io / max((obs5 & land5).sum(), 1),
             io / max(pred5.sum(), 1), auc_of(Pi5, obs5, land5)))

    np.savez_compressed(os.path.join(OUT, "au_risk_fields.npz"),
                        lon=d["lon"], lat=d["lat"], land=d["land"], q=q,
                        cnt=cnt, cnt2=cnt2, extent=np.array(land.extent),
                        **{("Pi%d" % m): Pi[m] for m in SEASON_MONTHS})


if __name__ == "__main__":
    main()
