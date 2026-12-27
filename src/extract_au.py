# -*- coding: utf-8 -*-
"""Reduce the Natural Earth 1:10m GeoJSON downloads to a small Australia-only file.

Output:  au_geo.json   {"mainland":[[lon,lat],...], "tasmania":[...],
                        "state_lines":[[[lon,lat],...], ...]}
The 34 MB of raw downloads are removed afterwards.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BBOX = (110.0, 156.0, -45.0, -9.0)          # lon0, lon1, lat0, lat1


def in_box(a):
    return (a[:, 0].min() >= BBOX[0] and a[:, 0].max() <= BBOX[1]
            and a[:, 1].min() >= BBOX[2] and a[:, 1].max() <= BBOX[3])


def main():
    cpath = os.path.join(HERE, "ne_10m_admin_0_countries.geojson")
    lpath = os.path.join(HERE, "ne_10m_admin_1_states_provinces_lines.geojson")

    data = json.load(open(cpath, encoding="utf-8"))
    feat = next(f for f in data["features"]
                if f["properties"].get("ADM0_A3") == "AUS")
    g = feat["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    keep = []
    for poly in polys:
        ring = np.asarray(poly[0])
        if in_box(ring):
            keep.append(ring)
    keep.sort(key=lambda r: -len(r))
    mainland, tasmania = keep[0], keep[1]
    print("mainland %d pts, tasmania %d pts, islands kept %d"
          % (len(mainland), len(tasmania), len(keep)))
    assert mainland[:, 1].min() < -38.0 and tasmania[:, 1].max() < -40.0

    lines = json.load(open(lpath, encoding="utf-8"))
    out_lines = []
    for f in lines["features"]:
        if f["properties"].get("ADM0_A3") != "AUS":
            continue
        g = f["geometry"]
        parts = (g["coordinates"] if g["type"] == "MultiLineString"
                 else [g["coordinates"]])
        for part in parts:
            a = np.asarray(part)
            if in_box(a) and len(a) > 1:
                out_lines.append(a)
    print("state lines: %d parts, %d vertices"
          % (len(out_lines), sum(len(a) for a in out_lines)))

    r5 = lambda a: np.round(a, 5).tolist()
    out = dict(mainland=r5(mainland), tasmania=r5(tasmania),
               state_lines=[r5(a) for a in out_lines])
    op = os.path.join(HERE, "au_geo.json")
    json.dump(out, open(op, "w", encoding="utf-8"))
    print("wrote %s (%.1f kB)" % (op, os.path.getsize(op) / 1024.0))


if __name__ == "__main__":
    main()
