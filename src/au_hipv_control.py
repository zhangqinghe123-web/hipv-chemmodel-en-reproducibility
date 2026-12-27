# -*- coding: utf-8 -*-
"""Section 5: spatial simulation of control scenarios and optimal cost-benefit
analysis for the Australian two-spotted spider mite risk field.

Three biological measures, selected from the PRCC ranking:

    M1  host-plant resistance        K = q  ->  0.75 q         (R1 down)
    M2  natural-enemy based control  inundative release of u2 in the host-crop
                                     belt, delta_2 -> 0.5 delta_2
    M3  sanitation of the bridge     initial herbivore load u1(x,0) -> 0.5 u1(x,0)

plus a synthetic acaricide (delta_1 -> 1.3 delta_1, code A1) used only as a
chemical benchmark.  Eight strategies:

    A1  blanket acaricide            all land cells
    M1  blanket host resistance      all land cells
    M1t targeted host resistance     within 100 km of the mite records, q >= 0.55
    M2  predator augmentation        host-crop cells + delta_2 halved
    M3  reservoir sanitation         all cells where the mite can establish
    E1  M1t + M3
    E2  M1t + M2 + M3
    E3  M1 + M2 + M3  (blanket)

Outputs (AU_control/):
    figCTRL_1_single.png      M1, M2, M3 : residual cells and change vs baseline
    figCTRL_2_optimal.png     E1, E2, E3 + net-benefit bars + Pareto frontier
    control_scenarios.csv
    au_control_fields.npz
"""
import importlib.util
import json
import os

import numpy as np
from scipy.spatial import cKDTree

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

OUT = os.path.join(HERE, "AU_control")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------- unit costs
C_PEST = 1.0 / 6.0        # acaricide spray                ~16.7 %
C_HOST = 1.0 / 21.0       # resistant cultivar premium      ~4.8 %
C_SANI = 2.0 / 35.0       # bridge-host sanitation          ~5.7 %
C_REL = 1.0 / 10.0        # augmentative predator release   ~10.0 %

# ------------------------------------------------------- levers
S1_PEST = 1.30            # acaricide:  delta_1 x 1.3
K_HOST = 0.75             # resistance: K x 0.75
SEED_SANI = 0.50          # sanitation: u1(x,0) x 0.5
S2_CONS = 0.50            # predator conservation: delta_2 x 0.5
REL_LEVEL = 0.30          # release: u2(x,0) = 0.3 K
BUF_B2 = 100.0            # km, buffer around the occurrence records

# ------------------------------------------------------- data
geo = json.load(open(os.path.join(HERE, "_geo", "au_geo.json"), encoding="utf-8"))
d = ar.load_fields(geo)
_z = np.load(os.path.join(HERE, "AU_risk_maps", "au_risk_fields.npz"))
q, cnt, cnt2 = _z["q"], _z["cnt"], _z["cnt2"]
land = d["land"]
lon, lat = d["lon"], d["lat"]

lat2 = np.repeat(lat[:, None], lon.size, axis=1)
CELL_KM2 = (ar.NATIVE * 111.32) * (ar.NATIVE * 111.32 * np.cos(np.radians(lat2)))
W_HA = np.where(land, d["dens"] * CELL_KM2, 0.0)
W_ALL = float(W_HA.sum())

XM, YM = ar.albers(np.repeat(lon[None, :], lat.size, 0),
                   np.repeat(lat[:, None], lon.size, 1))
_pts = np.column_stack([XM.ravel(), YM.ravel()])


def buffer_mask(sel, km):
    idx = np.where(sel.ravel() & land.ravel())[0]
    if idx.size == 0:
        return np.zeros(q.shape, bool)
    dd, _ = cKDTree(_pts[idx]).query(_pts, k=1)
    return (dd.reshape(q.shape) <= km) & land


# ------------------------------------------------------- simulator
P0 = dict(ar.BASE)
GP, DT, SCALE = ar.gp, ar.DT, ar.SCALE
SEED = land & (q >= 0.35)
SNAP_DAYS = [30, 60, 90, 120, 150, 180]


def simulate(s1_mult=None, k_mult=None, c_mult=None, s2_mult=None,
             seed_mult=None, release=None, days=180.0):
    p = dict(P0)
    if c_mult is not None:
        p["c"] = p["c"] * c_mult
    if s2_mult is not None:
        p["s2"] = p["s2"] * s2_mult
    K = np.where(land, np.maximum(q, 0.0), 1.0)
    if k_mult is not None:
        K = np.where(land, K * k_mult, 1.0)
    s1 = np.full(q.shape, p["s1"])
    if s1_mult is not None:
        s1 = s1 * s1_mult
    P = np.where(land, 0.6 * K, 0.0)
    sf = np.full(q.shape, 0.01)
    if seed_mult is not None:
        sf = sf * seed_mult
    u1 = np.where(SEED, sf * K, 0.0)
    u2 = np.where(land & (cnt2 > 0), 0.02 * K, 0.0)
    if release is not None:
        u2 = np.where(release, np.maximum(u2, REL_LEVEL * K), u2)
    v = np.where(land, GP(P, p["h"]) * u1 + p["b"] * u2, 0.0)

    nt = int(round(days / ar.DAY_PER_UNIT / DT))
    peak = np.zeros_like(P)
    snaps = {}
    for n in range(nt + 1):
        t_day = n * DT * ar.DAY_PER_UNIT
        for sd in SNAP_DAYS:
            if sd <= days and sd not in snaps and t_day >= sd - 1e-9:
                snaps[sd] = ar.detection_prob(peak.copy())
        if n == nt:
            break
        gP = GP(P, p["h"])
        N1 = (p["chi"] * ar.taxis_masked(u1, v, 1.0, land)
              + u1 * (gP - s1 - u1 - p["e1"] * u2))
        N2 = (-p["xi"] * ar.taxis_masked(u2, v, 1.0, land)
              + u2 * (p["m"] + p["alpha"] * u1 - p["mu"] * u2 - p["s2"]))
        NP = p["r"] * P * (1.0 - P / np.where(K > 0, K, 1.0)) - p["c"] * gP * u1
        N3 = p["k"] * gP * u1 + p["k"] * p["b"] * u2 - p["k"] * v
        P = np.maximum(P + DT * (SCALE * p["dP"] * ar.lap_masked(P, land) + NP), 0.0)
        u1 = np.maximum(u1 + DT * (SCALE * p["d1"] * ar.lap_masked(u1, land) + N1), 0.0)
        u2 = np.maximum(u2 + DT * (SCALE * p["d2"] * ar.lap_masked(u2, land) + N2), 0.0)
        v = np.maximum(v + DT * (SCALE * p["d3"] * ar.lap_masked(v, land) + N3), 0.0)
        for a in (P, u1, u2, v):
            np.copyto(a, np.where(land, a, 0.0))
        peak = np.maximum(peak, u1)
    return dict(Pi=snaps, PiF=ar.detection_prob(peak), u1=u1, u2=u2, P=P, K=K)


def area_km2(Pi, thr=0.5):
    return float((CELL_KM2 * ((Pi >= thr) & land)).sum())


# ------------------------------------------------------- masks
allm = land.copy()
mask_B2 = buffer_mask((cnt > 0) & land, BUF_B2) & (q >= 0.55) & land
mask_CROP = (d["dens"] > 0) & land

print("baseline ...")
base = simulate()

print("A1 ...")
run = {}
run["A1"] = simulate(s1_mult=np.where(allm, S1_PEST, 1.0))
print("M1 ...")
run["M1"] = simulate(k_mult=np.where(allm, K_HOST, 1.0))
print("M1t ...")
run["M1t"] = simulate(k_mult=np.where(mask_B2, K_HOST, 1.0))
print("M2 ...")
run["M2"] = simulate(s2_mult=S2_CONS, release=mask_CROP)
print("M3 ...")
run["M3"] = simulate(seed_mult=np.where(SEED, SEED_SANI, 1.0))
print("E1 ...")
run["E1"] = simulate(k_mult=np.where(mask_B2, K_HOST, 1.0),
                     seed_mult=np.where(SEED, SEED_SANI, 1.0))
print("E2 ...")
run["E2"] = simulate(k_mult=np.where(mask_B2, K_HOST, 1.0),
                     seed_mult=np.where(SEED, SEED_SANI, 1.0),
                     s2_mult=S2_CONS, release=mask_CROP)
print("E3 ...")
run["E3"] = simulate(k_mult=np.where(allm, K_HOST, 1.0),
                     seed_mult=np.where(SEED, SEED_SANI, 1.0),
                     s2_mult=S2_CONS, release=mask_CROP)

# ------------------------------------------------------- economics
L_BASE = float((base["PiF"] * W_HA).sum())
base_area = area_km2(base["PiF"])

LEVER_COST = {"A": C_PEST, "R": C_HOST, "S": C_SANI, "B": C_REL}
SPEC = [
    ("A1", "Blanket acaricide (benchmark)", {"A": allm}),
    ("M1", "Blanket host resistance", {"R": allm}),
    ("M1t", "Targeted host resistance", {"R": mask_B2}),
    ("M2", "Predator release + conservation", {"B": mask_CROP}),
    ("M3", "Reservoir sanitation", {"S": SEED}),
    ("E1", "M1t + M3", {"R": mask_B2, "S": SEED}),
    ("E2", "M1t + M2 + M3", {"R": mask_B2, "S": SEED, "B": mask_CROP}),
    ("E3", "M1 + M2 + M3 (blanket)", {"R": allm, "S": SEED, "B": mask_CROP}),
]


def cost_pct(levers, scale=None):
    scale = scale or {}
    tot = 0.0
    for key, mask in levers.items():
        tot += LEVER_COST[key] * scale.get(key, 1.0) * W_HA[mask].sum()
    return 100.0 * tot / L_BASE


rows = [dict(code="Base", name="Uncontrolled baseline", area=base_area, red=0.0,
             ben=0.0, cost=0.0, net=0.0, bcr=float("nan"),
             cells=int(((base["PiF"] >= 0.5) & land).sum()))]
for code, name, lev in SPEC:
    r = run[code]
    A = area_km2(r["PiF"])
    red = 100.0 * (base_area - A) / base_area
    ben = 100.0 * float((np.maximum(base["PiF"] - r["PiF"], 0.0) * W_HA).sum()) / L_BASE
    cost = cost_pct(lev)
    rows.append(dict(code=code, name=name, area=A, red=red, ben=ben, cost=cost,
                     net=ben - cost, bcr=ben / cost if cost > 0 else float("nan"),
                     cells=int(((r["PiF"] >= 0.5) & land).sum())))

print("\n%-5s %-30s %8s %8s %8s %8s %8s %6s" % (
    "code", "strategy", "area", "red%", "B%", "C%", "Net%", "BCR"))
for x in rows:
    print("%-5s %-30s %8.2f %8.1f %8.1f %8.1f %+8.1f %6.2f"
          % (x["code"], x["name"], x["area"] / 1e4, x["red"], x["ben"], x["cost"],
             x["net"], x["bcr"]))

print("\nmasks: M1t %.1f%% of cells / %.1f%% of host area;  M2 %.1f%% / %.1f%%;"
      "  M3 %.1f%% / %.1f%%   (land cells %d)"
      % (100.0 * mask_B2.sum() / land.sum(), 100.0 * W_HA[mask_B2].sum() / W_ALL,
         100.0 * mask_CROP.sum() / land.sum(), 100.0 * W_HA[mask_CROP].sum() / W_ALL,
         100.0 * SEED.sum() / land.sum(), 100.0 * W_HA[SEED].sum() / W_ALL, land.sum()))
print("u2 max: base %.4f  M2 %.4f  E2 %.4f"
      % (base["u2"].max(), run["M2"]["u2"].max(), run["E2"]["u2"].max()))
print("L_base = %.0f ha ; host-crop area %.0f ha ; baseline %.2f x10^4 km2"
      % (L_BASE, W_ALL, base_area / 1e4))

# robustness of the ranking to the unit costs
print("\nrobustness: best strategies under a change of the unit costs")
for key in "ARSB":
    for fac in (0.5, 1.5):
        nets = [(x["ben"] - cost_pct(lev, {key: fac}), x["code"])
                for x, (c0, n0, lev) in zip(rows[1:], SPEC)]
        nets.sort(reverse=True)
        print("  c_%s x%.1f: %s" % (key, fac,
              ", ".join("%s %+.1f" % (c, v) for v, c in nets[:3])))
for fac in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    nets = [(x["ben"] - cost_pct(lev, {k: fac for k in "ARSB"}), x["code"])
            for x, (c0, n0, lev) in zip(rows[1:], SPEC)]
    nets.sort(reverse=True)
    print("  all x%.1f: %s" % (fac, ", ".join("%s %+.1f" % (c, v) for v, c in nets[:3])))

with open(os.path.join(OUT, "control_scenarios.csv"), "w", encoding="utf-8-sig") as fh:
    fh.write("code,strategy,cells,area_1e4km2,reduction_pct,averted_pct,cost_pct,"
             "net_pct,bcr\n")
    for x in rows:
        fh.write("%s,%s,%d,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f\n"
                 % (x["code"], x["name"], x["cells"], x["area"] / 1e4, x["red"],
                    x["ben"], x["cost"], x["net"], x["bcr"]))

np.savez_compressed(os.path.join(OUT, "au_control_fields.npz"),
                    base=base["PiF"], **{k: run[k]["PiF"] for k in run},
                    mask_B2=mask_B2, mask_CROP=mask_CROP, SEED=SEED,
                    W_HA=W_HA, land=land)

