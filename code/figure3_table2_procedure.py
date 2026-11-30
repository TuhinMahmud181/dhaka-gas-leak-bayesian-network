#!/usr/bin/env python3
"""Fig. 3: how the link probabilities and leak terms of Table 2 were obtained.

Left column: the four steps. Right column: one link (Cathodic Protection ->
External Corrosion) followed through the same steps. Same style as Fig. 1.
Writes Figure_3.pdf, Figure_3.eps (vector) and Figure_3.png (600 dpi).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Same palette and weights as Fig. 1
GREY = ("#eef2f7", "#8fa4bd")
YELLOW = ("#fdf0d5", "#c9a227")
LIGHT = ("#f4f4f4", "#9a9a9a")
LINE = "#555555"
FONT_PT = 7.5
LW_BOX = 0.65
LW_ARROW = 0.6

# Canvas in pixel units at 500 dpi (same scale as Fig. 1)
W, H = 2600, 2050
fig = plt.figure(figsize=(W / 500, H / 500))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
PITCH = 65  # px between text lines, as in Fig. 1


def box(x0, y0, x1, y1, lines, colours, align="center"):
    fc, ec = colours
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=18",
                                fc=fc, ec=ec, lw=LW_BOX))
    gap = 25 if align == "left" and len(lines) > 1 else 0  # space under step title
    yc = (y0 + y1) / 2 - (PITCH * (len(lines) - 1) + gap) / 2
    xt = (x0 + x1) / 2 if align == "center" else x0 + 45
    for k, t in enumerate(lines):
        ax.text(xt, yc + k * PITCH + (gap if k > 0 else 0), t, ha=align,
                va="center_baseline", fontsize=FONT_PT, color="black")


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                 arrowstyle="-|>,head_length=6.5,head_width=2.3",
                                 color=LINE, lw=LW_ARROW, shrinkA=0, shrinkB=0,
                                 mutation_scale=1))


def dotted(x0, y, x1):
    ax.plot([x0, x1], [y, y], color=LINE, lw=LW_ARROW, ls=(0, (1, 2.5)))


# Column headings
ax.text(700, 75, "Step", ha="center", va="center_baseline", fontsize=FONT_PT + 0.5)
ax.text(2045, 45, "Example: Cathodic Protection", ha="center",
        va="center_baseline", fontsize=FONT_PT + 0.5)
ax.text(2045, 110, "→ External Corrosion", ha="center",
        va="center_baseline", fontsize=FONT_PT + 0.5)

steps = [
    ["1. Authors' values",
     "Adverse: set from the mechanism",
     "Intermediate: 1/4–2/5 of adverse; favourable: 0"],
    ["2. Expert median (17 links)",
     "Replaces the adverse value;",
     "intermediate rescaled in proportion"],
    ["3. Anchoring (hazards, Riser Leak)",
     "$c$ \u2192 $1-(1-c)^{\\alpha}$;",
     "α matches the node to its anchor"],
    ["4. Leak terms λ",
     "Set by the authors (0.005–0.02)",
     ""],
]
examples = [
    ["Absent 0.45", "Partial 0.15"],
    ["Absent 0.35", "Partial 0.117"],
    ["α = 0.314", "Absent 0.126, Partial 0.038"],
    ["λ = 0.01"],
]

LX0, LX1 = 30, 1370      # step column
RX0, RX1 = 1590, 2500    # example column
top, h_step, gap = 190, 310, 95
h_ex = 230
for k, (s, e) in enumerate(zip(steps, examples)):
    y0 = top + k * (h_step + gap)
    y1 = y0 + h_step
    lines = [t for t in s if t]
    box(LX0, y0, LX1, y1, lines, GREY, align="left")
    ey0 = y0 + (h_step - h_ex) / 2
    box(RX0, ey0, RX1, ey0 + h_ex, e, YELLOW)
    dotted(LX1 + 15, (y0 + y1) / 2, RX0 - 15)
    yn = y1 + gap
    arrow(700, y1, 700, yn)
    arrow(2045, ey0 + h_ex, 2045, yn if k == 3 else yn + (h_step - h_ex) / 2)

# Result box
yr0 = top + 4 * (h_step + gap)
box(LX0, yr0, RX1, yr0 + 160,
    ["Conditional probability tables (leaky noisy-OR)"], LIGHT)

for ext, kw in (("pdf", {}), ("eps", {}), ("png", {"dpi": 600})):
    fig.savefig(os.path.join(OUT, f"Figure_3.{ext}"), facecolor="white", **kw)
print("wrote Figure_3.pdf, Figure_3.eps, Figure_3.png to", OUT)
