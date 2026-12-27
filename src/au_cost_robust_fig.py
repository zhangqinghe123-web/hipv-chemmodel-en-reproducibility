# -*- coding: utf-8 -*-
"""Robustness of the net-benefit ranking to a uniform rescaling of the four
unit costs.  Reads AU_control/control_scenarios.csv.

Output: figCTRL_robust.png
"""
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "AU_control", "control_scenarios.csv")

rows = []
with open(CSV, encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        rows.append(dict(code=r["code"], ben=float(r["averted_pct"]),
                         cost=float(r["cost_pct"])))

rows = [r for r in rows if r["code"] != "Base"]
COL = {"A1": "#7f8c8d", "M1": "#1a5276", "M1t": "#5dade2", "M2": "#8e44ad",
       "M3": "#117a65", "E1": "#c0392b", "E2": "#e67e22", "E3": "#f1c40f"}
LS = {"E1": "-", "E3": "-", "E2": "-"}

fig, ax = plt.subplots(figsize=(7.2, 3.9))
fs = np.linspace(0.4, 2.2, 200)
for r in rows:
    code = r["code"]
    net = r["ben"] - fs * r["cost"]
    lw = 1.9 if code in ("E1", "M3", "M1") else 1.25
    ax.plot(fs, net, color=COL.get(code, "k"), lw=lw, ls=LS.get(code, "-"),
            label=code, zorder=4 if code == "E1" else 3)

ax.axhline(0.0, color="#333333", lw=0.9)
ax.axvline(1.0, color="0.55", ls=":", lw=0.9)
ax.text(1.02, 46.0, "unit costs of Table 5", fontsize=7.0, color="0.35")
ax.set_xlim(0.4, 2.2)
ax.set_ylim(-70, 52)
ax.set_xlabel("common scaling factor $f$ of the four unit costs")
ax.set_ylabel("relative net benefit  (% of $L_{base}$)")
ax.set_title("Robustness of the ranking to the unit costs", fontsize=9.2,
             pad=4)
ax.grid(alpha=0.25, lw=0.4)
ax.tick_params(labelsize=7.8, length=2.5)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
          fontsize=7.8, title="strategy", title_fontsize=7.8,
          handlelength=1.6, borderaxespad=0.0)

out = os.path.join(HERE, "figCTRL_robust.png")
fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight",
            pad_inches=0.04)
plt.close(fig)

# summary to stdout: zero crossing of each strategy and best strategy at f=1
for r in rows:
    f0 = r["ben"] / r["cost"]
    print("%-4s ben=%5.1f cost=%5.1f  break-even f=%.2f" % (r["code"],
          r["ben"], r["cost"], f0))
print("saved", out)
