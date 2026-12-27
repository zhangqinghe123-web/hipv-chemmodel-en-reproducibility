# -*- coding: utf-8 -*-
"""Split the ABARES CLUM-C host polygons into commodity groups.

Groups carry the ABS 2022-23 national gross value so that damage can later be
converted into dollars (group-uniform value density assumption).

Outputs: host_crop_groups.npz
"""
import os
import collections

import numpy as np

import host_crop_layer as HCL

HERE = os.path.dirname(os.path.abspath(__file__))

GROUPS = {
    "veg": ({"vegetables", "beans", "carrots", "tomatoes", "melons", "watermelons",
             "pumpkins", "asparagus", "okra", "peas", "onions", "cauliflowers",
             "chicory", "field beans", "potatoes"}, 5.8e9),
    "fruit": ({"oranges", "mandarins", "lemons", "limes", "grapefruit", "apples",
               "pears", "nashi pears", "peaches", "nectarines", "plums", "apricots",
               "cherries", "blueberries", "persimmons", "pomegranate", "kiwifruit",
               "passionfruit", "pluots", "custard apples", "grapes table",
               "grapes dried", "grapes", "strawberries"}, 6.3e9),
    "wine": ({"grapes wine"}, 0.983e9),
    "orn": ({"flowers and foliage", "roses", "tulips", "christmas trees", "turf"}, 3.4e9),
    "cotton": ({"cotton"}, 0.0),
}
LABEL = {"veg": "蔬菜/瓜果类", "fruit": "水果（含鲜食/制干葡萄）",
         "wine": "酿酒葡萄", "orn": "花卉·苗圃·草坪", "cotton": "棉花（未计产值）"}


def main():
    HCL.ensure_data()
    meta = np.load(os.path.join(HERE, "grid_meta_AU.npz"), allow_pickle=True)
    lonc, latc = meta["lon_centers"], meta["lat_centers"]
    nrow, ncol = len(latc), len(lonc)
    lon0, lon1 = lonc.min() - 0.25, lonc.max() + 0.25
    lat_lo, lat_hi = latc.min() - 0.25, latc.max() + 0.25
    lat_desc = latc[0] > latc[-1]

    H = {g: np.zeros((nrow, ncol)) for g in GROUPS}
    tot = collections.Counter()

    import shapefile
    r = shapefile.Reader(HCL.SHP)
    for sr in r.iterShapeRecords():
        d = sr.record.as_dict()
        desc = str(d.get("Commod_dsc") or "").strip().lower()
        ha = float(d.get("Area_ha") or 0.0)
        if ha <= 0 or not desc:
            continue
        g = None
        for key, (names, _v) in GROUPS.items():
            if desc in names:
                g = key
                break
        if g is None:
            continue
        tot[(g, desc)] += ha
        bb = sr.shape.bbox
        cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        if not (lon0 <= cx <= lon1 and lat_lo <= cy <= lat_hi):
            continue
        ci = int((cx - lon0) // 0.5)
        ri = int((cy - lat_lo) // 0.5)
        if lat_desc:
            ri = (nrow - 1) - ri
        if 0 <= ri < nrow and 0 <= ci < ncol:
            H[g][ri, ci] += ha

    for g in GROUPS:
        a = sum(v for (gg, _d), v in tot.items() if gg == g)
        print("%-7s area %9.0f ha | %d commodities | value %.1f bn"
              % (g, a, sum(1 for (gg, _d) in tot if gg == g), GROUPS[g][1] / 1e9))

    np.savez(os.path.join(HERE, "host_crop_groups.npz"),
             lon=lonc, lat=latc,
             **{("H_" + g): H[g] for g in GROUPS},
             **{("V_" + g): np.array(GROUPS[g][1]) for g in GROUPS})
    print("saved host_crop_groups.npz")


if __name__ == "__main__":
    main()
