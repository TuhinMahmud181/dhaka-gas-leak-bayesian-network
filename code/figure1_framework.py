#!/usr/bin/env python3
"""Fig. 1: framework of the study.

Solid arrows show the model flow; dashed arrows show analyses of the model
and its results. Writes Figure_1.pdf, Figure_1.eps (vector) and
Figure_1.png (600 dpi) to the output folder given as the first argument.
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
    "pdf.fonttype": 42,  # embed TrueType fonts so text stays editable
    "ps.fonttype": 42,
})

# Canvas in pixel units of the original 500-dpi figure (3309 x 1212 px)
W, H = 3309, 1212
DPI_REF = 500
fig = plt.figure(figsize=(W / DPI_REF, H / DPI_REF))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

GREY = ("#eef2f7", "#8fa4bd")
YELLOW = ("#fdf0d5", "#c9a227")
RED = ("#f6d5d5", "#a83232")
LINE = "#555555"
FONT_PT = 7.5
LW_BOX = 0.65   # pt
LW_ARROW = 0.6  # pt


def box(x0, y0, x1, y1, text, colours):
    fc, ec = colours
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle="round,pad=0,rounding_size=18",
        fc=fc, ec=ec, lw=LW_BOX, joinstyle="round"))
    lines = text.split("\n")
    pitch = 65  # px between lines, as in the original figure
    yc = (y0 + y1) / 2 - pitch * (len(lines) - 1) / 2
    for k, t in enumerate(lines):
        ax.text((x0 + x1) / 2, yc + k * pitch, t, ha="center",
                va="center_baseline", fontsize=FONT_PT, color="black")


def line(points, dashed=False, head=True):
    """Draw a polyline; the last segment ends in an arrowhead."""
    ls = (0, (4.5, 3)) if dashed else "solid"
    for (xa, ya), (xb, yb) in zip(points[:-2], points[1:-1]):
        ax.plot([xa, xb], [ya, yb], color=LINE, lw=LW_ARROW, ls=ls,
                solid_capstyle="butt", dash_capstyle="butt")
    (xa, ya), (xb, yb) = points[-2], points[-1]
    # shaft (solid or dashed) up to the base of the head, then a solid head
    L = ((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5
    ux, uy = (xb - xa) / L, (yb - ya) / L
    HEAD = 45  # px, = 6.5 pt
    xh, yh = xb - ux * HEAD, yb - uy * HEAD
    ax.plot([xa, xh], [ya, yh], color=LINE, lw=LW_ARROW, ls=ls,
            solid_capstyle="butt", dash_capstyle="butt")
    ax.add_patch(FancyArrowPatch(
        (xh - ux, yh - uy), (xb, yb),
        arrowstyle="-|>,head_length=6.5,head_width=2.3",
        color=LINE, lw=LW_ARROW, ls="solid", shrinkA=0, shrinkB=0,
        mutation_scale=1))


# Boxes (pixel coordinates measured from the original figure)
box(28, 28, 682, 278, "Documented network\ncondition (TGTD,\npress, literature)", GREY)
box(28, 422, 682, 672, "Expert questionnaire\n(7 judgements)", GREY)
box(874, 28, 1568, 672, "Bayesian network\n12 background factors\n5 mains hazards\nleaky noisy-OR CPTs", YELLOW)
box(1760, 28, 2414, 278, "Pipeline Leak\nP(new leak in 1 year)", RED)
box(1760, 422, 2414, 672, "Riser Leak\nP(riser leaking)", RED)
box(2626, 28, 3280, 672, "New leaks per year\nmains + risers\n(TGTD network)", GREY)
box(894, 933, 1548, 1184, "Uncertainty, sensitivity,\ndiagnosis, robustness", GREY)
box(1760, 933, 2414, 1184, "Comparison with\nTGTD field records", GREY)
box(2626, 933, 3280, 1184, "Interventions as\nleaks avoided per year", GREY)

# Model flow (solid)
y_top, y_bot = 153, 546
line([(682, y_top), (874, y_top)])
line([(682, y_bot), (874, y_bot)])
line([(1568, y_top), (1760, y_top)])
line([(1568, y_bot), (1760, y_bot)])
line([(2414, y_top), (2626, y_top)])
line([(2414, y_bot), (2626, y_bot)])

# Analyses (dashed)
line([(1221, 672), (1221, 933)], dashed=True)
line([(2953, 672), (2953, 933)], dashed=True)
line([(2953, 832), (2087, 832), (2087, 933)], dashed=True)

for ext, kw in (("pdf", {}), ("eps", {}), ("png", {"dpi": 600})):
    fig.savefig(os.path.join(OUT, f"Figure_1.{ext}"), facecolor="white", **kw)
print("wrote Figure_1.pdf, Figure_1.eps, Figure_1.png to", OUT)
