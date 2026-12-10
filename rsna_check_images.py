"""
Quick visual check of the converted RSNA data (run after rsna_01_prepare_data.py).
Saves rsna_data/check_images.png: 6 pneumonia images WITH their ground-truth boxes
(yellow) and 6 negatives. Look for:
  - bones/ribs bright, lungs dark-ish (not inverted)
  - yellow boxes sitting over lung tissue, not shifted or cut off
"""
import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rsna_common as rc

SEED = 7


def main():
    index = rc.load_index()
    images = rc.load_images()
    boxes = rc.load_boxes()
    rng = np.random.RandomState(SEED)

    pos = index[index["label"] == 1]
    neg = index[index["label"] == 0]
    pos_s = pos.iloc[rng.choice(len(pos), 6, replace=False)]
    neg_s = neg.iloc[rng.choice(len(neg), 6, replace=False)]

    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    for ax, (_, r) in zip(axes.ravel(), list(pos_s.iterrows()) + list(neg_s.iterrows())):
        img = np.array(images[int(r["row"])])
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if r["label"] == 1:
            mask = rc.build_box_mask(boxes[r["patientId"]], (int(r["orig_h"]), int(r["orig_w"])))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, cnts, -1, (255, 255, 0), 2)
        ax.imshow(rgb)
        ax.set_title(f"{r['class3']}\n{r['patientId'][:8]}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    out = os.path.join(rc.WORK_DIR, "check_images.png")
    plt.savefig(out, dpi=110)
    plt.close()

    sample = np.array([images[int(index.iloc[int(i)]['row'])].mean() for i in rng.choice(len(index), min(500, len(index)), replace=False)])
    print(f"Saved {out}")
    print(f"Mean pixel value over a random sample of images: min {sample.min():.0f} | "
          f"median {np.median(sample):.0f} | max {sample.max():.0f}  (0-255 scale)")
    print(f"Images: {len(index)} | array shape {images.shape}")


if __name__ == "__main__":
    main()
