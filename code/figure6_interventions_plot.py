"""Fig. 6: new leaks avoided per year by each intervention (vector version used in the revised paper).

Data: fig6_unc.json, written by figure6_interventions.py (run it first, from
code/; 1,000 paired link-probability draws, seed 20260905). That script reproduces the values in the paper (e.g. managerial bundle 45,283,
5th-95th percentile 33,807-65,402; 999 of 1,000 draws favour the managerial bundle).

The 5th-95th percentile range is drawn over each bar. Writes Figure_6.pdf,
Figure_6.eps and Figure_6.png (600 dpi) to figures/.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

r = json.load(open("fig6_unc.json"))
order = ["8", "7", "5", "3", "6", "4", "2"]
labels = {
    "8": "Managerial bundle:\nillegal connections + third-party\ninterference + maintenance",
    "7": "Technical bundle:\ncathodic protection + maintenance\n+ pipe replacement",
    "5": "Maintenance regularized",
    "3": "Illegal connections curbed",
    "6": "Aged pipe replaced",
    "4": "Third-party interference controlled",
    "2": "Cathodic protection restored",
}
draws = {k: np.array([d[k] for d in r["draws"]]) for k in order}

MAINS, RISERS, RANGE = "#c8d3df", "#4a4a4a", "#c0392b"
fig, ax = plt.subplots(figsize=(10.0, 5.52))
y = np.arange(len(order))[::-1]
for yi, k in zip(y, order):
    m, rs = (max(v, 0.0) / 1e3 for v in r["base"][k])
    total = m + rs
    ax.barh(yi, m, height=0.42, color=MAINS, edgecolor="black", lw=0.8, zorder=2)
    ax.barh(yi, rs, left=m, height=0.42, color=RISERS, edgecolor="black", lw=0.8, zorder=2)
    lo, hi = np.percentile(draws[k], [5, 95]) / 1e3
    # full 5th-95th percentile range, drawn above the bar so both ends are visible
    ax.plot([lo, hi], [yi, yi], color="white", lw=4.2, solid_capstyle="butt", zorder=3)
    ax.plot([lo, hi], [yi, yi], color=RANGE, lw=2.0, solid_capstyle="butt", zorder=4)
    for x in (lo, hi):
        ax.plot([x, x], [yi - 0.13, yi + 0.13], color=RANGE, lw=2.0, zorder=4)
    ax.text(hi + 1.0, yi, f"{total:.1f}", va="center", fontsize=11)

ax.set_yticks(y)
ax.set_yticklabels([labels[k] for k in order])
ax.set_xlim(0, 70)
ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_xlabel("New leaks avoided per year, TGTD network (thousands)")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(handles=[Patch(facecolor=MAINS, edgecolor="black", label="Mains"),
                   Patch(facecolor=RISERS, edgecolor="black", label="Risers"),
                   plt.Line2D([0], [0], color=RANGE, lw=2.0,
                              label="5th–95th percentile")],
          loc="lower right", frameon=False, fontsize=10.5)

fig.tight_layout()
os.makedirs("figures", exist_ok=True)
for ext in ("pdf", "eps"):
    fig.savefig(f"figures/Figure_6.{ext}")
fig.savefig("figures/Figure_6.png", dpi=600)
for k in order:
    lo, hi = np.percentile(draws[k], [5, 95])
    print(k, round(sum(r["base"][k])), round(lo), round(hi))
