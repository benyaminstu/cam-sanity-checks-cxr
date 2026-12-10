"""
Recreates the study-pipeline flowchart and saves it as a 300-dpi PNG.

Usage:
    python make_pipeline_figure.py            # -> pipeline_figure.png
    python make_pipeline_figure.py out.png    # custom output path
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------- settings
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "pipeline_figure.png"
OUT_DPI = 300

# The layout is defined on a 1575 x 850 "pixel" canvas (figure at 100 dpi);
# saving at 300 dpi scales everything up uniformly (-> 4725 x 2550 px).
W, H = 1575, 850
BASE_DPI = 100

LIGHT = "#f2f2f2"   # regular boxes
DARK = "#e6e6e6"    # central XAI box
EDGE = "black"
FONT_SIZE = 17.6
LINE_SPACING = 1.25
BOX_LW = 1.6
ARROW_LW = 2.0
CORNER = 14

plt.rcParams["font.family"] = "DejaVu Sans"

fig = plt.figure(figsize=(W / BASE_DPI, H / BASE_DPI), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)          # y grows downward, like image coordinates
ax.axis("off")


# ---------------------------------------------------------------- helpers
def box(x0, y0, x1, y1, text, fc=LIGHT):
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle=f"round,pad=0,rounding_size={CORNER}",
        facecolor=fc, edgecolor=EDGE, linewidth=BOX_LW, zorder=1))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text,
            ha="center", va="center", fontsize=FONT_SIZE,
            linespacing=LINE_SPACING, zorder=2)


def arrow(start, end):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>,head_length=0.8,head_width=0.35",
                                color=EDGE, lw=ARROW_LW, mutation_scale=16,
                                shrinkA=0, shrinkB=0),
                zorder=3)


# ---------------------------------------------------------------- top row
TOP_Y0, TOP_Y1 = 14, 220
TOP_MID = (TOP_Y0 + TOP_Y1) / 2

box(14, TOP_Y0, 398, TOP_Y1,
    "RSNA Pneumonia Detection\nChallenge\n26,684 chest X-rays\n"
    "label 1 = lung opacity (boxes)")
box(468, TOP_Y0, 822, TOP_Y1,
    "Stratified split by\nthree-way class\ntrain 18,678\nval 4,003 | test 4,003")
box(892, TOP_Y0, 1214, TOP_Y1,
    "Three CNNs, one protocol\nResNet50 | DenseNet121\nEfficientNet-B0\n(class-weighted)")
box(1268, TOP_Y0, 1559, TOP_Y1,
    "Classification\nAUC, AP, sensitivity,\nspecificity by\nnegative group")

arrow((407, TOP_MID), (457, TOP_MID))
arrow((831, TOP_MID), (881, TOP_MID))
arrow((1223, TOP_MID), (1257, TOP_MID))

# ---------------------------------------------------------------- middle box
box(312, 352, 1260, 512,
    "XAI evaluation set: 300 test positives detected by all three models\n"
    "(faithfulness subset 100, sanity subset 40)",
    fc=DARK)

arrow((1050, 222), (980, 340))

# ---------------------------------------------------------------- bottom row
BOT_Y0, BOT_Y1 = 583, 773

box(14, BOT_Y0, 492, BOT_Y1,
    "Sanity check\nrandomized output head\n(Spearman, 95% CI)")
box(547, BOT_Y0, 1025, BOT_Y1,
    "Faithfulness\nInsertion \u2212 Deletion\nvs. Random / Center / Prior orderings")
box(1080, BOT_Y0, 1559, BOT_Y1,
    "Localization vs. radiologist boxes\nPointing Game, IoU, bbox-IoU, energy\n"
    "vs. Random / Center / Prior heatmaps")

arrow((592, 512), (260, 580))
arrow((786, 514), (786, 573))
arrow((980, 512), (1312, 580))

# ---------------------------------------------------------------- footnote

# ---------------------------------------------------------------- save
fig.savefig(OUT_PATH, dpi=OUT_DPI, facecolor="white")
plt.close(fig)
print(f"Saved {OUT_PATH} at {OUT_DPI} dpi")
