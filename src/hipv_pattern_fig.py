# -*- coding: utf-8 -*-
"""A Turing-type pattern beyond the threshold xi_c.

2D run of system (1) on (0,L)^2 with Neumann data, started at E* perturbed by
relative white noise; parameters of the third branch of Section 5.2
(delta_1 = 0.08, delta_2 = 0.12, d3 = 0.60), chi = 0.5 and xi = 1.5 xi_c.

Output: figPattern.png, pattern_stats.txt
"""
import colorsys
import importlib.util
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# Colour ramp of the reference figure: dark blue -> blue -> cyan -> green ->
# yellow (MATLAB parula type), sampled from the published colourbar.
REF_STOPS = [
    (0.2706, 0.2157, 0.6565), (0.2735, 0.2086, 0.8309), (0.2646, 0.2546, 0.8675),
    (0.2717, 0.2897, 0.8928), (0.2754, 0.3350, 0.9239), (0.2777, 0.3712, 0.9489),
    (0.2761, 0.4078, 0.9724), (0.2447, 0.4488, 0.9712), (0.2242, 0.4943, 0.9510),
    (0.1879, 0.5492, 0.9184), (0.1618, 0.5961, 0.8890), (0.1522, 0.6294, 0.8736),
    (0.1388, 0.6409, 0.8461), (0.0922, 0.6670, 0.8372), (0.0613, 0.6972, 0.7941),
    (0.0602, 0.7249, 0.7340), (0.1140, 0.7477, 0.6957), (0.2056, 0.7592, 0.6516),
    (0.2466, 0.7799, 0.5977), (0.3226, 0.7914, 0.5227), (0.4129, 0.7859, 0.4527),
    (0.4893, 0.7826, 0.4044), (0.6172, 0.7750, 0.2950), (0.7036, 0.7711, 0.2507),
    (0.7928, 0.7533, 0.2033), (0.8666, 0.7426, 0.1962), (0.9189, 0.7443, 0.2086),
    (0.9643, 0.7554, 0.2201), (0.9704, 0.8012, 0.2441), (0.9598, 0.8502, 0.2343),
    (0.9463, 0.8980, 0.1856), (0.9388, 0.9294, 0.1710),
]
CMAP = LinearSegmentedColormap.from_list("ref_ramp", REF_STOPS, N=256)

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hn = load("hipv_numerics")
plt.rcParams.update({
    "axes.grid": False,
    "font.size": 12.0,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.9,
})

p = dict(hn.BASE)
E = hn.est(p)
CHI = 0.5
xc, _ = hn.xi_crit(p, CHI, E)
XI = 1.5 * xc
sm = hn.s_mode(p, CHI, XI, E)
lam = 2.0 * np.pi / np.sqrt(sm)
sgrid = np.concatenate(([0.0], np.geomspace(1e-4, 9.0, 600)))
sg = hn.sigma(sgrid, p, CHI, XI, E)
pos = sgrid[sg > 0]
print("xi_c=%.4f  xi=%.4f  band=[%.4f, %.4f]  s*=%.4f  lambda=%.3f  L/lambda=%.2f"
      % (xc, XI, pos.min(), pos.max(), sm, lam, hn.LBOX / lam), flush=True)

times = [40.0, 90.0, 140.0, 200.0]
npz = os.path.join(HERE, "pattern_run.npz")
if os.path.exists(npz) and "--force" not in __import__("sys").argv:
    zz = np.load(npz)
    D1 = {t: zz["d1_%d" % t] for t in times}
    D2 = {t: zz["d2_%d" % t] for t in times}
    print("loaded", npz)
else:
    res = hn.run2d(p, CHI, XI, 200.0, E=E, N=64, amp=1e-3, snap_times=times)
    h = res["hist"]
    amp_end = float(h[-1, 4])
    print("u1_max-u1_min at T: %.4f (u1*=%.4f, %.1f%% of the mean)" %
          (amp_end, E["u1"], 100.0 * amp_end / E["u1"]), flush=True)
    print("u2 max = %.4f (%.1f x u2*)   P range [%.4f, %.4f]" %
          (res["u2"].max(), res["u2"].max() / E["u2"], res["P"].min(),
           res["P"].max()), flush=True)
    print("min over all fields: P %.2e  u1 %.2e  u2 %.2e  v %.2e" %
          (res["P"].min(), res["u1"].min(), res["u2"].min(), res["v"].min()),
          flush=True)
    with open(os.path.join(HERE, "pattern_stats.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("chi=%g xi=%.4f xi_c=%.4f band=[%.4f,%.4f] s*=%.4f lambda=%.3f\n"
                 % (CHI, XI, xc, pos.min(), pos.max(), sm, lam))
        fh.write("amplitude(T)=%.4f  u2max=%.4f  Pmin=%.4f  Pmax=%.4f\n"
                 % (amp_end, res["u2"].max(), res["P"].min(), res["P"].max()))
    D1 = {t: 100.0 * (res["snaps"][t] - E["u1"]) / E["u1"] for t in times}
    D2 = {t: 100.0 * (res["snaps2"][t] - E["u2"]) / E["u2"] for t in times}
    np.savez_compressed(
        npz,
        **{("d1_%d" % t): D1[t] for t in times},
        **{("d2_%d" % t): D2[t] for t in times},
        u1star=E["u1"], u2star=E["u2"], L=hn.LBOX, times=np.array(times))

v1 = max(float(np.abs(D1[t]).max()) for t in times)
v2 = max(float(np.abs(D2[t]).max()) for t in times)
print("max |dev| u1 = %.1f%%, u2 = %.1f%%" % (v1, v2), flush=True)

v2_show = min(v2, 400.0)

fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.3))
fig.subplots_adjust(left=0.058, right=0.930, top=0.865, bottom=0.095,
                    hspace=0.28, wspace=0.18)
for row, (D, lab, vv, ext) in enumerate(
        ((D1, "(a) $\\dfrac{u_1-u_{1*}}{u_{1*}}$  (%)", v1, "neither"),
         (D2, "(b) $\\dfrac{u_2-u_{2*}}{u_{2*}}$  (%)", v2_show, "both"))):
    for col, t in enumerate(times):
        ax = axes[row, col]
        im = ax.imshow(D[t], origin="lower", extent=(0, hn.LBOX, 0, hn.LBOX),
                       cmap=CMAP, vmin=-vv, vmax=vv,
                       interpolation="bilinear")
        ax.set_title("$t=%.0f$" % t, fontsize=12.5, pad=3)
        if row == 1:
            ax.set_xlabel("$x$", labelpad=1)
        if col == 0:
            ax.set_ylabel("$y$", labelpad=1)
        ax.tick_params(labelsize=11.0, length=3.0)
        ax.grid(False)
    cax = fig.add_axes([0.942, 0.535 - row * 0.45, 0.014, 0.30])
    cb = fig.colorbar(im, cax=cax, extend=ext)
    cb.set_label(lab, fontsize=12.0)
    cb.ax.tick_params(labelsize=11.0, length=3.0)
    cb.outline.set_linewidth(0.6)
out = os.path.join(HERE, "figPattern.png")
fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight",
            pad_inches=0.04)
plt.close(fig)
print("saved", out, flush=True)
