"""
export_roc_pr_300dpi.py
=======================
Re-draws the ROC / precision-recall figure of the three models (Fig. 3 of the paper, panels (a) and (b))
as PNG at 300 dpi. Nothing is trained or evaluated again: it only reads the saved test predictions
    outputs_rsna_train/<Model>_test_predictions.csv      (and <Model>_metrics.json for the AUC confidence interval)
and draws them exactly like plot_curves() of rsna_03_compare_models.py (same size, colours, axes), with one
change: the legend writes the model names as in the paper text ("EfficientNet-B0", not the code name
"EfficientNetB0"). The DeLong / bootstrap tests of rsna_03 are NOT run, so this takes seconds.

Usage (project folder, next to rsna_03_compare_models.py):
    python export_roc_pr_300dpi.py
    python export_roc_pr_300dpi.py --dpi 600
Output: figures_300dpi/fig_roc_pr_300dpi.png
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

import rsna_03_compare_models as r3

DISPLAY = {"ResNet50": "ResNet50", "DenseNet121": "DenseNet121", "EfficientNetB0": "EfficientNet-B0"}
COLORS = {"ResNet50": "#4e79a7", "DenseNet121": "#f28e2b", "EfficientNetB0": "#59a14f"}


def draw(y, probs, path, dpi):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for m in r3.MODELS:
        name = DISPLAY.get(m, m)
        auc = roc_auc_score(y, probs[m])
        ap = average_precision_score(y, probs[m])
        label_roc, label_pr = f"{name} (AUC {auc:.3f})", f"{name} (AP {ap:.3f})"
        jpath = os.path.join(r3.OUT_DIR, f"{m}_metrics.json")
        if os.path.exists(jpath):
            ci = json.load(open(jpath))["ci95_at_0.5"]["auc"]
            label_roc = f"{name} (AUC {auc:.3f}, 95% CI {ci[0]:.3f}-{ci[1]:.3f})"
        fpr, tpr, _ = roc_curve(y, probs[m])
        prec, rec, _ = precision_recall_curve(y, probs[m])
        ax[0].plot(fpr, tpr, color=COLORS[m], label=label_roc)
        ax[1].plot(rec, prec, color=COLORS[m], label=label_pr)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].axhline(y.mean(), color="k", ls="--", lw=0.8, label=f"prevalence {y.mean():.3f}")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("(a) ROC")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("(b) Precision-recall")
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "upper right", fontsize=8); a.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--dest", default="figures_300dpi")
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)

    y, probs = r3.load_predictions()
    dst = os.path.join(args.dest, f"fig_roc_pr_{args.dpi}dpi.png")
    draw(y, probs, dst, args.dpi)
    try:
        from PIL import Image
        w, h = Image.open(dst).size
        print(f"{dst}   {w} x {h} px at {args.dpi} dpi")
    except Exception:
        print(dst)


if __name__ == "__main__":
    main()
