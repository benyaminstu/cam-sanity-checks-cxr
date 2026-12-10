"""
rsna_08_randomization_checks.py
===============================
Head-only model-randomization test of Grad-CAM and Grad-CAM++ repeated with several random heads.

Why: rsna_04 uses ONE random head per network (seed 42, 40 images), so the result could depend on the head that
happened to be drawn. Here the head-only test is repeated with several random heads, built exactly as in rsna_04
(xai_core.randomized_head_model), for Grad-CAM and Grad-CAM++ on
    - the 40-image sanity subset of rsna_04 (the first 40 rows of the evaluation set), and
    - all N images (default 300),
using the trained-model maps already stored by rsna_04 (<Model>_heatmaps.npz).
Seed 42 must reproduce the rsna_04 result on the 40 images (the script prints the check).
Score-CAM is not repeated (about 100x more expensive; it failed the test in every network anyway).

Usage (same folder as xai_core.py, rsna_common.py and rsna_07_cascading_gradcam.py):
    python rsna_08_randomization_checks.py
Writes into <out>/stats: randomization_seeds_report.txt, randomization_seeds.csv, randomization_seeds_per_image.csv
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf

import rsna_common as rc
import xai_core as xc
import rsna_07_cascading_gradcam as c7

ARCHS = c7.ARCHS
EXPLAIN = "PNEUMONIA"
PASS_BELOW = c7.SANITY_PASS_BELOW


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--train-dir", default="outputs_rsna_train")
    ap.add_argument("--out", default="outputs_rsna_xai")
    ap.add_argument("--n", type=int, default=300, help="images used (first N of the evaluation set)")
    ap.add_argument("--n-subset", type=int, default=40, help="the sanity subset of rsna_04")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3],
                    help="random-head seeds (42 = the seed used in rsna_04)")
    return ap.parse_args()


def load_model(name, args):
    cfg = json.load(open(os.path.join(args.train_dir, f"{name}_config.json")))
    xc.PREPROCESS_MODE = cfg["args"].get("preprocess", "standard")
    return tf.keras.models.load_model(os.path.join(args.train_dir, f"{name}_final.keras"))


def fmt_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    lo, hi = c7.boot_ci(x)
    return float(x.mean()), lo, hi, len(x)


# ----------------------------------------------------------------------------------------- random heads
def part_a(name, eval_df, images, args):
    model = load_model(name, args)
    sub = eval_df.iloc[:args.n].reset_index(drop=True)
    z = np.load(os.path.join(args.out, f"{name}_heatmaps.npz"), allow_pickle=True)
    assert list(z["patientId"][:len(sub)]) == sub["patientId"].tolist(), f"{name}: stored heatmaps do not match the evaluation set"
    trained = {"Grad-CAM": z["Grad-CAM"], "Grad-CAM++": z["Grad-CAM++"]}
    rows = []
    for seed in args.seeds:
        rand_model = xc.randomized_head_model(model, name, seed=seed)       # same construction as rsna_04
        r_logit = xc.build_logit_model(rand_model)
        r_grad = xc.get_grad_model(r_logit, name)
        for i in range(len(sub)):
            t = tf.cast(xc.preprocess_for_model(c7.raw01(images, sub.loc[i, "row"])[None].copy(), name), tf.float32)
            maps = {"Grad-CAM": xc.grad_cam(r_grad, t, EXPLAIN), "Grad-CAM++": xc.grad_cam_plus_plus(r_grad, t, EXPLAIN)}
            for m, hm in maps.items():
                pr, sp = c7.corr_pair(trained[m][i], hm)
                rows.append({"model": name, "seed": seed, "method": m, "i": i, "patientId": sub.loc[i, "patientId"],
                             "pearson": pr, "spearman": sp})
        print(f"  {name}: head seed {seed} done")
    return pd.DataFrame(rows)


def summarize_a(df, args, lines):
    lines += ["=" * 86,
              " head-only randomization repeated with several random heads (trained vs random head)",
              f" Spearman correlation, mean [95% bootstrap CI]; images: first {args.n_subset} (= sanity subset of rsna_04) and all {args.n}",
              f" random-head seeds: {args.seeds}  (42 = the seed used in rsna_04)",
              "=" * 86, ""]
    out = []
    for m in args.models:
        lines.append(f"  {m}")
        for meth in ["Grad-CAM", "Grad-CAM++"]:
            for label, lim in [(f"first {args.n_subset}", args.n_subset), (f"all {args.n}", args.n)]:
                means = []
                parts = []
                for s in args.seeds:
                    d = df[(df["model"] == m) & (df["method"] == meth) & (df["seed"] == s) & (df["i"] < lim)]
                    mean, lo, hi, nv = fmt_ci(d["spearman"])
                    means.append(mean)
                    parts.append(f"{s}: {mean:+.3f}")
                    out.append({"model": m, "method": meth, "images": label, "seed": s, "n_valid": nv,
                                "spearman_mean": round(mean, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
                lines.append(f"    {meth:11s} {label:9s} per seed -> " + " | ".join(parts) +
                             f"   range [{np.nanmin(means):+.3f}, {np.nanmax(means):+.3f}]")
        lines.append("")
    # reproduction check against rsna_04 (seed 42, first 40 images)
    if 42 in args.seeds:
        lines.append("  Check against rsna_04 (seed 42, first 40 images, Grad-CAM; paper: ResNet50 -0.037, DenseNet121 0.015, EfficientNet-B0 -0.135):")
        for m in args.models:
            d = df[(df["model"] == m) & (df["method"] == "Grad-CAM") & (df["seed"] == 42) & (df["i"] < args.n_subset)]
            lines.append(f"    {m:15s} {d['spearman'].mean():+.3f}")
        lines.append("")
    # one-sentence summary for the paper
    for meth in ["Grad-CAM", "Grad-CAM++"]:
        o = pd.DataFrame(out)
        o = o[(o["method"] == meth) & (o["images"] == f"first {args.n_subset}")]
        lines.append(f"  Across {len(args.seeds)} random heads ({args.n_subset} images), the per-head mean correlation of {meth} "
                     f"ranged from {o['spearman_mean'].min():+.3f} to {o['spearman_mean'].max():+.3f} "
                     f"(largest upper CI limit {o['ci_hi'].max():+.3f}; smallest lower CI limit {o['ci_lo'].min():+.3f}).")
    pd.DataFrame(out).to_csv(os.path.join(args.out, "stats", "randomization_seeds.csv"), index=False)
    df.to_csv(os.path.join(args.out, "stats", "randomization_seeds_per_image.csv"), index=False)


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.out, "stats"), exist_ok=True)
    eval_df = pd.read_csv(os.path.join(args.out, "xai_eval_set.csv"))
    images = rc.load_images()
    if "in_sanity" in eval_df.columns:
        assert eval_df["in_sanity"].iloc[:args.n_subset].all(), "the first rows are not the sanity-subset images"
    lines = []
    df = pd.concat([part_a(m, eval_df, images, args) for m in args.models], ignore_index=True)
    summarize_a(df, args, lines)
    text = "\n".join(lines)
    print("\n" + text)
    open(os.path.join(args.out, "stats", "randomization_seeds_report.txt"), "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
