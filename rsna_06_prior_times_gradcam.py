"""
rsna_06_prior_times_gradcam.py
==============================
Does a heatmap add information to the static prior?

Question
--------
The static Prior (mean box of the training positives) ignores the image. If a Grad-CAM map
carries image-specific information about the lesion, then combining the two should beat the
Prior alone: the map is restricted to where lesions usually are (Prior) and, within that region,
steered by the image (heatmap).

Method
------
For every model, method and evaluation image:
    product = Prior * heatmap           (both in [0, 1], upsampled to 224 x 224)
    product is min-max normalised again and scored with exactly the same localization
    code as in rsna_05_xai_stats.py (Pointing Game and mean IoU = the two primary endpoints).
The product is compared with the Prior ALONE on the same images:
    Pointing Game  -> exact McNemar test (both outcomes are binary)
    mean IoU       -> paired Wilcoxon signed-rank test
Bonferroni correction within each metric (3 models x 3 methods = 9 tests).
Also reported: how many images the product gains / loses relative to the Prior on the
Pointing Game, and the heatmap alone for reference.

Needs only files already written by rsna_04_xai_eval.py (no model, no GPU, runs in seconds):
    outputs_rsna_xai/<Model>_heatmaps.npz, train_box_prior.npy, xai_eval_set.csv
plus the RSNA ground truth used by rsna_05_xai_stats.py (same folder layout).

Usage (same folder as rsna_05_xai_stats.py and rsna_common.py):
    python rsna_06_prior_times_gradcam.py
Writes outputs_rsna_xai/stats/prior_times_heatmap_report.txt and prior_times_heatmap.csv
"""

import os
import argparse
import numpy as np
import pandas as pd

import rsna_05_xai_stats as s


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs_rsna_xai", help="folder written by rsna_04_xai_eval.py")
    ap.add_argument("--models", nargs="+", default=s.ARCHS, choices=s.ARCHS)
    return ap.parse_args()


def normalise(hm):
    lo, hi = float(hm.min()), float(hm.max())
    if hi - lo < 1e-8:
        return None                                    # degenerate (flat) map
    return (hm - lo) / (hi - lo)


def main():
    args = parse_args()
    outdir = os.path.join(args.out, "stats")
    os.makedirs(outdir, exist_ok=True)
    lines = []

    def say(t=""):
        print(t)
        lines.append(t)

    eval_df = pd.read_csv(os.path.join(args.out, "xai_eval_set.csv"))
    prior = np.load(os.path.join(args.out, "train_box_prior.npy"))
    prior_hm = (prior - prior.min()) / (prior.max() - prior.min() + 1e-12)
    masks, boxes224 = s.load_ground_truth(eval_df)
    n = len(eval_df)

    # Prior alone, per image
    prior_res = [s.loc_metrics(prior_hm, masks[i], boxes224[i]) for i in range(n)]
    prior_pg = np.array([r["pg"] for r in prior_res])
    prior_iou = np.array([r["iou_mean"] for r in prior_res])

    rows = []
    for model in args.models:
        z = np.load(os.path.join(args.out, f"{model}_heatmaps.npz"), allow_pickle=True)
        assert list(z["patientId"]) == eval_df["patientId"].tolist(), f"{model}: order differs from eval set"
        for method in s.METHODS:
            pg_m, iou_m, pg_p, iou_p, n_flat = [], [], [], [], 0
            for i in range(n):
                hm = s.upsample(z[method][i])
                alone = s.loc_metrics(hm, masks[i], boxes224[i])
                prod = None if hm is None else normalise(prior_hm * hm)
                if prod is None:
                    n_flat += 1
                comb = s.loc_metrics(prod, masks[i], boxes224[i])
                pg_m.append(alone["pg"]); iou_m.append(alone["iou_mean"])
                pg_p.append(comb["pg"]); iou_p.append(comb["iou_mean"])
            pg_m, iou_m, pg_p, iou_p = map(np.array, (pg_m, iou_m, pg_p, iou_p))
            for metric, prod_v, alone_v, prior_v in [("pg", pg_p, pg_m, prior_pg),
                                                     ("iou_mean", iou_p, iou_m, prior_iou)]:
                t = s.paired_test(prod_v, prior_v)
                lo, hi = s.boot_ci(prod_v - prior_v, seed=11)
                gained = int(((prod_v == 1) & (prior_v == 0)).sum()) if metric == "pg" else np.nan
                lost = int(((prod_v == 0) & (prior_v == 1)).sum()) if metric == "pg" else np.nan
                rows.append({"model": model, "method": method, "metric": metric, "n": t["n"],
                             "prior_alone": round(float(prior_v.mean()), 3),
                             "heatmap_alone": round(float(alone_v.mean()), 3),
                             "prior_times_heatmap": round(float(prod_v.mean()), 3),
                             "diff_vs_prior": round(t["mean_diff"], 3),
                             "diff_ci_lo": round(lo, 3), "diff_ci_hi": round(hi, 3),
                             "images_gained": gained, "images_lost": lost,
                             "test": t["test"], "p": t["p"], "n_flat_products": n_flat})
    df = s.adjust(pd.DataFrame(rows), ["metric"])
    df.to_csv(os.path.join(outdir, "prior_times_heatmap.csv"), index=False)

    say("=" * 78)
    say(" PRIOR x HEATMAP vs the Prior alone  (does the heatmap add information to the static prior?)")
    say(f" {n} evaluation images | product = Prior * heatmap, re-normalised | Bonferroni within metric (9 tests)")
    say("=" * 78)
    for metric, label in [("pg", "Pointing Game"), ("iou_mean", "IoU (mean, t=0.3-0.7)")]:
        say(f"\n  {label}")
        t = df[df["metric"] == metric]
        say(f"    Prior alone = {t['prior_alone'].iloc[0]:.3f}")
        for _, r in t.iterrows():
            extra = (f"  gained {int(r['images_gained'])} / lost {int(r['images_lost'])} images"
                     if metric == "pg" else "")
            say(f"    {r['model']:15s} {r['method']:11s} heatmap alone {r['heatmap_alone']:.3f} | "
                f"Prior x heatmap {r['prior_times_heatmap']:.3f} | diff vs Prior {r['diff_vs_prior']:+.3f} "
                f"[{r['diff_ci_lo']:+.3f}, {r['diff_ci_hi']:+.3f}]  p_Bonf={r['p_bonf']:.3g} {s.stars(r['p_bonf'])}"
                f" ({r['test']}){extra}")
    flat = int(df["n_flat_products"].max())
    if flat:
        say(f"\n  Note: up to {flat} products were flat and scored as 'no information' (as in rsna_05).")
    say("\n  Reading: a positive, significant difference means the heatmap steers the Prior to the lesion"
        "\n  better than the Prior alone, i.e. it contains image-specific information. No difference means"
        "\n  the heatmap adds nothing measurable beyond where lesions usually are.")
    with open(os.path.join(outdir, "prior_times_heatmap_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nwritten: {os.path.join(outdir, 'prior_times_heatmap_report.txt')}")


if __name__ == "__main__":
    main()
