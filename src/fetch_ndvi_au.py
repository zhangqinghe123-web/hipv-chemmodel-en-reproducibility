# -*- coding: utf-8 -*-
"""Build a real vegetation-density map of Australia from MODIS MOD13Q1/MYD13Q1
NDVI (250 m, 16-day composites) served by the Microsoft Planetary Computer STAC API,
and aggregate it onto the 0.5-degree analysis grid used by the PDE runs.

Outputs
-------
vegetation_ndvi_au.npz : V (annual-max NDVI), lon, lat, n_obs
vegetation_ndvi_au.csv : lon, lat, ndvi_max, n_pixels
fig13_vegetation_density.png
"""
import io
import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import rasterio
from rasterio.env import Env

for _f in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href="
COLL = "modis-13Q1-061"
UA = {"User-Agent": "CVPDE-HIPV-report/1.0 (academic use) python-urllib"}
R_EARTH = 6371007.181
F = ["Microsoft YaHei", "DejaVu Sans", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
ssl._create_default_https_context = ssl._create_unverified_context

WINDOWS = [
    "2021-01-01T00:00:00Z/2021-02-28T23:59:59Z",
    "2021-09-01T00:00:00Z/2021-10-31T23:59:59Z",
]


def jget(url, tries=6, pause=6.0):
    for k in range(tries):
        try:
            return json.loads(urllib.request.urlopen(
                urllib.request.Request(url, headers=UA), timeout=120).read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and k < tries - 1:
                time.sleep(pause * (k + 1))
                continue
            raise
    raise RuntimeError("give up")


def search(interval):
    q = {"collections": [COLL], "bbox": [112, -45, 156, -8],
         "datetime": interval, "limit": 400}
    req = urllib.request.Request(STAC + "/search", data=json.dumps(q).encode(),
                                 headers={**UA, "Content-Type": "application/json"})
    for k in range(5):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=180).read().decode())["features"]
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and k < 4:
                time.sleep(8 * (k + 1))
                continue
            raise
    return []


def tile_of(item_id):
    for token in item_id.split("."):
        if len(token) == 6 and token[0] == "h" and token[3] == "v":
            return token
    return item_id


def container_of(href):
    p = urllib.parse.urlsplit(href)
    return p.scheme + "://" + p.netloc + "/" + p.path.strip("/").split("/")[0]


def main():
    meta = np.load(os.path.join(HERE, "grid_meta_AU.npz"), allow_pickle=True)
    lonc, latc = meta["lon_centers"], meta["lat_centers"]
    nrow, ncol = len(latc), len(lonc)
    lon0, lon1 = lonc.min() - 0.25, lonc.max() + 0.25
    lat_lo, lat_hi = latc.min() - 0.25, latc.max() + 0.25
    lat_desc = latc[0] > latc[-1]

    hrefs = {}
    for win in WINDOWS:
        feats = search(win)
        seen = {}
        for f in feats:
            seen.setdefault(tile_of(f["id"]), f["assets"]["250m_16_days_NDVI"]["href"])
        print("window %s -> %d items, %d tiles" % (win[:10], len(feats), len(seen)))
        for t, h in seen.items():
            hrefs.setdefault(t, []).append(h)
        time.sleep(2.0)

    print("tiles:", len(hrefs))
    V = np.zeros((nrow, ncol), dtype=float)
    N = np.zeros((nrow, ncol), dtype=int)
    sas = {}
    env = Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4",
              GDAL_HTTP_RETRY_DELAY="3", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")

    def signed(href, force=False):
        key = container_of(href)
        if not force and key in sas:
            return href + "?" + sas[key]
        d = jget(SIGN + urllib.parse.quote(href, safe=""))
        tok = d["href"].split("?", 1)[1]
        sas[key] = tok
        time.sleep(1.2)
        return href + "?" + tok

    for tile, hs in sorted(hrefs.items()):
        for href in hs:
            t0 = time.time()
            for attempt in range(3):
                try:
                    url = signed(href, force=(attempt > 0))
                    with env, rasterio.open(url) as ds:
                        dn = ds.read(1, out_shape=(300, 300),
                                     resampling=rasterio.enums.Resampling.average)
                        tr = ds.transform * rasterio.Affine.scale(ds.width / dn.shape[1],
                                                                  ds.height / dn.shape[0])
                    break
                except Exception as e:
                    if attempt == 2:
                        print("  skip %s : %s" % (tile, repr(e)[:70]))
                        dn = None
                    else:
                        sas.pop(container_of(href), None)
                        time.sleep(4.0)
            if dn is None:
                continue
            h, w = dn.shape
            yy, xx = np.mgrid[0:h, 0:w]
            X = tr.c + tr.a * (xx + 0.5) + tr.b * (yy + 0.5)
            Y = tr.f + tr.e * (yy + 0.5) + tr.d * (xx + 0.5)
            phi = Y / R_EARTH
            lon = np.degrees(X / (R_EARTH * np.cos(phi)))
            lat = np.degrees(phi)
            ndvi = dn.astype(float) * 1e-4
            ok = (dn >= -2000) & (dn <= 10000)
            ok &= (lon >= lon0) & (lon <= lon1) & (lat >= lat_lo) & (lat <= lat_hi)
            if ok.sum() == 0:
                print("  %s  (outside box)  %.1fs" % (tile, time.time() - t0))
                continue
            ci = np.floor((lon[ok] - lon0) / 0.5).astype(int)
            ri = np.floor((lat[ok] - lat_lo) / 0.5).astype(int)
            if lat_desc:
                ri = (nrow - 1) - ri
            g = (ci >= 0) & (ci < ncol) & (ri >= 0) & (ri < nrow)
            np.maximum.at(V, (ri[g], ci[g]), ndvi[ok][g])
            np.add.at(N, (ri[g], ci[g]), 1)
            print("  %s  px=%6d  %.1fs" % (tile, int(ok.sum()), time.time() - t0))

    V[N == 0] = np.nan
    print("cells with data:", int((N > 0).sum()), "/", nrow * ncol)
    np.savez(os.path.join(HERE, "vegetation_ndvi_au.npz"),
             V=V, lon=lonc, lat=latc, n_obs=N)
    with io.open(os.path.join(HERE, "vegetation_ndvi_au.csv"), "w",
                 encoding="utf-8", newline="\n") as fh:
        fh.write("lon,lat,ndvi_max,n_pixels\n")
        for i in range(nrow):
            for j in range(ncol):
                if np.isfinite(V[i, j]):
                    fh.write("%.2f,%.2f,%.4f,%d\n" % (lonc[j], latc[i], V[i, j], N[i, j]))
    print("saved npz + csv")

    # ------------------------------------------------ figure 13
    fig = plt.figure(figsize=(9.4, 4.7))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 2, left=0.055, right=0.985, top=0.76, bottom=0.14, wspace=0.22)
    LO, LA = np.meshgrid(lonc, latc)
    ax = fig.add_subplot(gs[0, 0])
    m = ax.pcolormesh(LO, LA, V, cmap="YlGn", vmin=0, vmax=0.9, shading="nearest")
    ax.set_title("(a) MODIS NDVI 年内最大合成（真实遥感）", fontsize=9.8, weight="bold", family=F)
    ax.set_xlabel("Longitude (°E)", fontsize=8.4); ax.set_ylabel("Latitude (°N)", fontsize=8.4)
    ax.tick_params(labelsize=7.4)
    cb = fig.colorbar(m, ax=ax, fraction=0.041, pad=0.02); cb.ax.tick_params(labelsize=7)
    cb.set_label("NDVI", fontsize=8)

    A = np.clip((V - 0.15) / 0.45, 0, 1)
    ax = fig.add_subplot(gs[0, 1])
    m2 = ax.pcolormesh(LO, LA, np.ma.masked_invalid(A), cmap="viridis", vmin=0, vmax=1,
                       shading="nearest")
    ax.set_title("(b) 寄主可利用度 A = clip[(V − 0.15)/0.45, 0, 1]", fontsize=9.8, weight="bold", family=F)
    ax.set_xlabel("Longitude (°E)", fontsize=8.4); ax.set_ylabel("Latitude (°N)", fontsize=8.4)
    ax.tick_params(labelsize=7.4)
    cb = fig.colorbar(m2, ax=ax, fraction=0.041, pad=0.02); cb.ax.tick_params(labelsize=7)
    cb.set_label("A", fontsize=8)

    fig.text(0.5, 0.965, "图 13  澳大利亚植被密度实测图（MODIS MOD13Q1 250 m NDVI → 0.5° 网格）",
             fontsize=12.5, weight="bold", family=F, color="#1a2b45", ha="center", va="top")
    fig.text(0.5, 0.935, "Fig. 13  Measured vegetation density of Australia (MODIS NDVI), aggregated to the 0.5° model grid",
             fontsize=8.2, family=F, color="#666666", ha="center", va="top")
    fig.text(0.5, 0.035,
             "数据：NASA MODIS MOD13Q1 / MYD13Q1 v061（250 m，16 天合成），经 Microsoft Planetary Computer STAC API 获取；"
             "取 2021 年 1–2 月与 9–10 月两个时窗的年内最大 NDVI。",
             fontsize=7.8, family=F, color="#555555", ha="center")
    fig.savefig(os.path.join(HERE, "fig13_vegetation_density.png"), dpi=200, facecolor="white")
    plt.close(fig)
    print("fig13 ok")


if __name__ == "__main__":
    main()
