"""
export_qualitative_300dpi.py
============================
Re-draws the three qualitative figures (one per network: 3 random test images x
[image + radiologist box | Grad-CAM | Grad-CAM++ | Score-CAM]) as PNG at 300 dpi
WITHOUT running anything again: no model is loaded, no heatmap is recomputed.

It reads only files that earlier steps already wrote:
    outputs_rsna_xai/xai_eval_set.csv, outputs_rsna_xai/<Model>_heatmaps.npz     (rsna_04)
    rsna_data/rsna_224.npy, rsna_data/rsna_index.csv and the RSNA label CSV      (rsna_01, for the boxes)

The picture itself is drawn by fig_qualitative() of rsna_05_xai_stats.py, i.e. the SAME code and the SAME
random images (seed 42); this script only sets the resolution and the output folder, and writes the network
name in the title as "EfficientNet-B0" (as in the paper) instead of the code name "EfficientNetB0".

Usage (project folder, next to rsna_05_xai_stats.py and rsna_common.py):
    python export_qualitative_300dpi.py
    python export_qualitative_300dpi.py --dpi 600 --models ResNet50        # other resolution / one model
Output: figures_300dpi/fig_qualitative_<Model>_300dpi.png
"""

import os
import argparse
import numpy as np
import pandas as pd

import rsna_05_xai_stats as r5


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs_rsna_xai", help="folder written by rsna_04_xai_eval.py")
    ap.add_argument("--dest", default="figures_300dpi", help="folder for the new PNG files")
    ap.add_argument("--models", nargs="+", default=r5.ARCHS, choices=r5.ARCHS)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42, help="keep 42 to get the same three images as before")
    ap.add_argument("--n-qual", type=int, default=3)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.dest, exist_ok=True)

    # rsna_05 saves with a fixed dpi; force the requested one (nothing else changes)
    orig_savefig = r5.plt.savefig

    def savefig_at_dpi(*a, **k):
        k["dpi"] = args.dpi
        return orig_savefig(*a, **k)

    r5.plt.savefig = savefig_at_dpi

    # the figure title shows the code name "EfficientNetB0"; write it as in the paper text ("EfficientNet-B0")
    from matplotlib.figure import Figure
    orig_suptitle = Figure.suptitle

    def suptitle_display_name(self, t, *a, **k):
        return orig_suptitle(self, str(t).replace("EfficientNetB0", "EfficientNet-B0"), *a, **k)

    Figure.suptitle = suptitle_display_name

    eval_df = pd.read_csv(os.path.join(args.out, "xai_eval_set.csv"))
    heatmaps = {}
    for model in args.models:
        z = np.load(os.path.join(args.out, f"{model}_heatmaps.npz"), allow_pickle=True)
        assert list(z["patientId"]) == eval_df["patientId"].tolist(), f"{model}: heatmap order differs from eval set"
        heatmaps[model] = {m: z[m] for m in r5.METHODS}
    masks, boxes224 = r5.load_ground_truth(eval_df)

    for model in args.models:
        p = r5.fig_qualitative(args, model, eval_df, heatmaps, masks, boxes224, args.dest)
        final = os.path.join(args.dest, f"fig_qualitative_{model}_{args.dpi}dpi.png")
        os.replace(p, final)
        try:
            from PIL import Image
            w, h = Image.open(final).size
            print(f"{final}   {w} x {h} px at {args.dpi} dpi")
        except Exception:
            print(final)


if __name__ == "__main__":
    main()
