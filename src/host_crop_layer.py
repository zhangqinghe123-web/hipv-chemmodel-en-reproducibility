# -*- coding: utf-8 -*-
"""Host-crop area density for Tetranychus urticae in Australia.

Source: ABARES / ACLUMP "Catchment Scale Land Use of Australia - Commodities
(September 2017)"  (vectorpackageclumc0917.zip, CC BY 4.0), distributed via
data.gov.au.  Each polygon carries Area_ha and a commodity description.

The polygons are aggregated onto the 0.5-degree model grid by the centre of
their bounding box (host-crop polygons are 10^1-10^3 ha, i.e. far smaller than
a 0.5 deg cell ~ 2.7e5 ha, so the assignment error is negligible).

Outputs: host_crop_density_au.npz / .csv
"""
import io
import os
import collections

import numpy as np
import shapefile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "clumc_data")
SHP = os.path.join(DATA, "Commodities_2017.shp")
ZIP_URL = ("https://data.gov.au/data/dataset/20df136e-f375-4c2a-b093-db1b40833f14/resource/"
           "d96de336-3847-4db2-bc29-95f2ca5e663f/download/vectorpackageclumc0917.zip")


def ensure_data():
    """Download and unpack the CLUM-C vector package on first use."""
    if os.path.exists(SHP):
        return
    import ssl
    import urllib.request
    import zipfile_deflate64 as zf
    os.makedirs(DATA, exist_ok=True)
    tmp = os.path.join(DATA, "_clumc.zip")
    ssl._create_default_https_context = ssl._create_unverified_context
    print("downloading CLUM-C (63 MB) ...")
    req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "research python-urllib"})
    with urllib.request.urlopen(req, timeout=900) as r, open(tmp, "wb") as f:
        f.write(r.read())
    with zf.ZipFile(tmp) as z:
        for nm in z.namelist():
            if nm.endswith("/"):
                continue
            base = os.path.basename(nm)
            if base.lower().endswith((".json", ".sbn", ".sbx", ".xml")):
                continue
            with z.open(nm) as src, open(os.path.join(DATA, base), "wb") as dst:
                dst.write(src.read())
    os.remove(tmp)
    print("unpacked to", DATA)

# --- Tetranychus urticae host classes present in the CLUM-C commodity table ---
VEG = {"vegetables", "beans", "carrots", "tomatoes", "melons", "watermelons",
       "pumpkins", "asparagus", "okra", "peas", "onions", "strawberries",
       "cauliflowers", "chicory", "field beans", "sweet corn", "capsicum",
       "cucumbers", "lettuce", "celery", "broccoli", "cabbages", "herbs",
       "potatoes"}
FRUIT = {"oranges", "mandarins", "lemons", "limes", "grapefruit", "apples",
         "pears", "nashi pears", "peaches", "nectarines", "plums", "apricots",
         "cherries", "grapes", "grapes wine", "grapes table", "grapes dried",
         "blueberries", "persimmons", "pomegranate", "kiwifruit",
         "passionfruit", "pluots", "custard apples"}
ORN = {"flowers and foliage", "roses", "tulips", "christmas trees", "turf"}
HORT = VEG | FRUIT | ORN
FIELD = {"cotton"}          # 大田寄主，单独统计


def main():
    ensure_data()
    meta = np.load(os.path.join(HERE, "grid_meta_AU.npz"), allow_pickle=True)
    lonc, latc = meta["lon_centers"], meta["lat_centers"]
    nrow, ncol = len(latc), len(lonc)
    lon0, lon1 = lonc.min() - 0.25, lonc.max() + 0.25
    lat_lo, lat_hi = latc.min() - 0.25, latc.max() + 0.25
    lat_desc = latc[0] > latc[-1]

    H = np.zeros((nrow, ncol))
    Hf = np.zeros((nrow, ncol))       # field crops (cotton)
    Np = np.zeros((nrow, ncol), dtype=int)
    tot = collections.Counter()
    matched = collections.Counter()

    r = shapefile.Reader(SHP)
    for sr in r.iterShapeRecords():
        d = sr.record.as_dict()
        desc = str(d.get("Commod_dsc") or "").strip().lower()
        ha = float(d.get("Area_ha") or 0.0)
        if ha <= 0:
            continue
        if desc in HORT:
            tgt = H
        elif desc in FIELD:
            tgt = Hf
        else:
            continue
        matched[desc] += 1
        tot[desc] += ha
        bb = sr.shape.bbox
        cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        if not (lon0 <= cx <= lon1 and lat_lo <= cy <= lat_hi):
            continue
        ci = int((cx - lon0) // 0.5)
        ri = int((cy - lat_lo) // 0.5)
        if lat_desc:
            ri = (nrow - 1) - ri
        if 0 <= ri < nrow and 0 <= ci < ncol:
            tgt[ri, ci] += ha
            Np[ri, ci] += 1

    cell_km2 = (0.5 * 111.32) * (0.5 * 111.32 * np.cos(np.deg2rad(latc)))[:, None] * np.ones((1, ncol))
    dens = H / cell_km2

    print("matched commodity classes: %d" % len(tot))
    for k, v in sorted(tot.items(), key=lambda x: -x[1])[:22]:
        print("   %-22s n=%5d  %10.0f ha" % (k, matched[k], v))
    print("\nhorticultural host total : %10.0f ha  (%.0f km2)"
          % (H.sum(), H.sum() / 100.0))
    print("field host (cotton) total: %10.0f ha" % Hf.sum())
    print("cells with host crops   : %d / %d" % (int((H > 0).sum()), nrow * ncol))
    print("max cell density        : %.1f ha/km2" % dens.max())

    np.savez(os.path.join(HERE, "host_crop_density_au.npz"),
             H=H, H_field=Hf, dens=dens, cell_km2=cell_km2,
             lon=lonc, lat=latc, npoly=Np)
    with io.open(os.path.join(HERE, "host_crop_density_au.csv"), "w",
                 encoding="utf-8", newline="\n") as fh:
        fh.write("lon,lat,host_ha,cotton_ha,cell_km2,density_ha_per_km2,n_polygons\n")
        for i in range(nrow):
            for j in range(ncol):
                if H[i, j] > 0 or Hf[i, j] > 0:
                    fh.write("%.2f,%.2f,%.1f,%.1f,%.0f,%.3f,%d\n"
                             % (lonc[j], latc[i], H[i, j], Hf[i, j], cell_km2[i, j],
                                dens[i, j], Np[i, j]))
    print("saved npz + csv")


if __name__ == "__main__":
    main()
