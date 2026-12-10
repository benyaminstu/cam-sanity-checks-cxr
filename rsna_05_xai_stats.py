"""
=============================================================
 RSNA step 5 - XAI statistics, baselines and figures
 =============================================================
 Reads ONLY what rsna_04_xai_eval.py saved (no model is loaded, no TensorFlow needed;
 runs in under a minute):
     outputs_rsna_xai/xai_eval_set.csv
     outputs_rsna_xai/<Model>_heatmaps.npz   7x7 heatmaps of the 3 methods, 300 images
     outputs_rsna_xai/<Model>_fidelity.csv   Insertion / Deletion (probability space) + baselines
     outputs_rsna_xai/<Model>_sanity.csv     trained-vs-randomized-head correlations
     outputs_rsna_xai/train_box_prior.npy    training-set mean box (static baseline)
 plus the RSNA boxes (rsna_common.load_boxes) and the 224x224 image array.

 WHAT IT COMPUTES
 1. LOCALIZATION against the radiologists' boxes (pathology annotation, same domain as training)
      Pointing Game          highest-activation pixel falls inside a box
      IoU                    heatmap >= t vs union of boxes, t = 0.3..0.7 (mean over t is the headline)
      Energy-in-box          fraction of the heatmap mass inside the boxes (threshold-free)
      bbox-IoU               tightest box around the largest connected region (t=0.5) vs best GT box
    and the same metrics for IMAGE-INDEPENDENT baselines the heatmaps must beat:
      Random   random 7x7 map (10 draws per image averaged, same smoothness as a CAM)
      Center   fixed centred Gaussian (several widths; the strongest width is reported = conservative)
      Prior    mean box of the TRAINING positives (uses label information but ignores the image)
 2. FIDELITY  Insertion - Deletion per image vs Random / Center / Prior orderings.
 3. SANITY    Adebayo-style model-randomization check summary (pass = correlation CI upper bound < 0.5).
 4. STATISTICS  paired Wilcoxon (exact McNemar when both arrays are binary), rank-biserial effect size,
      Bonferroni and Holm adjustment within each (family, metric), bootstrap 95% CIs of the means:
        methods vs baselines | method vs method | model vs model (same images, so everything is paired)
 5. FIGURES  localization bars, fidelity bars, sanity boxplots, qualitative examples (random, not hand-picked).

 Usage (from the project folder, after rsna_04_xai_eval.py finished):
     python rsna_05_xai_stats.py
     python rsna_05_xai_stats.py --out outputs_rsna_xai --no-qualitative
 Outputs go to <out>/stats/ .
=============================================================
"""

import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import cv2
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rsna_common as rc

warnings.filterwarnings("ignore")

ARCHS = ["ResNet50", "DenseNet121", "EfficientNetB0"]
METHODS = ["Grad-CAM", "Grad-CAM++", "Score-CAM"]
BASELINES = ["Random", "Center", "Prior"]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
CENTER_SIGMAS = [0.15, 0.20, 0.25, 0.30, 0.40]        # fractions of the image size
N_RANDOM_DRAWS = 10
N_BOOT = 5000
SANITY_PASS_BELOW = 0.5                                # operational criterion, stated in the paper
SIZE = rc.IMG_SIZE
PRIMARY_LOC = ["pg", "iou_mean"]                       # primary localization endpoints
LOC_METRICS = ["pg", "iou_mean", "energy", "bbox_iou", "border"]
BORDER_FRAC = 0.125                                    # outer frame width as a fraction of the image side
BORDER_MASK = np.ones(SIZE, dtype=bool)
_b = int(round(BORDER_FRAC * SIZE[0]))
BORDER_MASK[_b:-_b, _b:-_b] = False
LOC_LABEL = {"pg": "Pointing Game", "iou_mean": "IoU (mean, t=0.3-0.7)", "energy": "Energy in box",
             "bbox_iou": "bbox-IoU (t=0.5)", "border": "Border energy (outer 12.5% frame; lower = better)", "iou_0.5": "IoU (t=0.5)"}


# ============================================================ helpers
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs_rsna_xai", help="folder written by rsna_04_xai_eval.py")
    ap.add_argument("--models", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-qual", type=int, default=3, help="number of randomly chosen qualitative examples")
    ap.add_argument("--no-qualitative", action="store_true")
    return ap.parse_args()


def boot_ci(x, seed=0, B=N_BOOT):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def is_binary(a):
    return set(np.unique(a)).issubset({0.0, 1.0})


def paired_test(a, b):
    """Returns dict(test, n, mean_a, mean_b, mean_diff, effect, p). a, b: aligned per-image arrays."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    d = a - b
    out = {"n": int(len(a)), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
           "mean_diff": float(d.mean())}
    if is_binary(a) and is_binary(b):
        n10 = int(((a == 1) & (b == 0)).sum())
        n01 = int(((a == 0) & (b == 1)).sum())
        p = stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if (n10 + n01) > 0 else 1.0
        out.update(test="McNemar exact", p=float(p),
                   effect=float((n10 - n01) / (n10 + n01)) if (n10 + n01) else 0.0)
    else:
        nz = d[d != 0]
        if len(nz) == 0:
            out.update(test="Wilcoxon", p=1.0, effect=0.0)
        else:
            r = stats.rankdata(np.abs(nz))
            wp, wm = r[nz > 0].sum(), r[nz < 0].sum()
            out.update(test="Wilcoxon", p=float(stats.wilcoxon(nz).pvalue), effect=float((wp - wm) / (wp + wm)))
    return out


def adjust(df, group_cols):
    """Bonferroni and Holm within each group."""
    df = df.copy()
    df["p_bonf"] = np.nan
    df["p_holm"] = np.nan
    for _, idx in df.groupby(group_cols).groups.items():
        p = df.loc[idx, "p"].to_numpy()
        m = len(p)
        df.loc[idx, "p_bonf"] = np.minimum(p * m, 1.0)
        order = np.argsort(p)
        holm = np.empty(m)
        running = 0.0
        for rank, j in enumerate(order):
            running = max(running, (m - rank) * p[j])
            holm[j] = min(running, 1.0)
        df.loc[idx, "p_holm"] = holm
    return df


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


# ============================================================ localization metrics
def upsample(hm7):
    hm = cv2.resize(np.asarray(hm7, dtype=np.float32), (SIZE[1], SIZE[0]), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(hm.min()), float(hm.max())
    if hi - lo < 1e-8:
        return None                                    # degenerate (flat) map
    return (hm - lo) / (hi - lo)


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def loc_metrics(hm, mask, boxes224):
    """hm: normalized 224x224 map in [0,1] or None (degenerate). mask: binary 224x224."""
    res = {}
    m = mask.astype(bool)
    if hm is None:                                     # flat map: no localization information
        res["pg"] = 0.0
        for t in THRESHOLDS:
            res[f"iou_{t}"] = 0.0
        res["iou_mean"] = 0.0
        res["energy"] = float(m.mean())                # chance-level
        res["bbox_iou"] = 0.0
        res["border"] = float(BORDER_MASK.mean())     # chance-level
        res["degenerate"] = 1
        return res
    res["degenerate"] = 0
    yx = np.unravel_index(int(np.argmax(hm)), hm.shape)
    res["pg"] = float(m[yx])
    ious = []
    for t in THRESHOLDS:
        b = hm >= t
        union = np.logical_or(b, m).sum()
        iou = float(np.logical_and(b, m).sum() / union) if union else 0.0
        res[f"iou_{t}"] = iou
        ious.append(iou)
    res["iou_mean"] = float(np.mean(ious))
    res["energy"] = float(hm[m].sum() / (hm.sum() + 1e-12))
    res["border"] = float(hm[BORDER_MASK].sum() / (hm.sum() + 1e-12))
    b = (hm >= 0.5).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1:
        res["bbox_iou"] = 0.0
    else:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x, y, w, h = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
        pred = (x, y, x + w, y + h)
        res["bbox_iou"] = float(max(box_iou(pred, g) for g in boxes224)) if boxes224 else 0.0
    return res


def gaussian_map(frac):
    yy, xx = np.mgrid[0:SIZE[0], 0:SIZE[1]]
    s = frac * SIZE[0]
    g = np.exp(-(((yy - (SIZE[0] - 1) / 2.0) ** 2 + (xx - (SIZE[1] - 1) / 2.0) ** 2) / (2 * s ** 2)))
    return g.astype(np.float32)


def load_ground_truth(eval_df):
    index = rc.load_index().set_index("patientId")
    boxes = rc.load_boxes()
    masks, boxes224 = [], []
    for pid in eval_df["patientId"]:
        h, w = int(index.loc[pid, "orig_h"]), int(index.loc[pid, "orig_w"])
        bx = boxes[pid]
        masks.append(rc.build_box_mask(bx, (h, w)))
        sx, sy = SIZE[1] / w, SIZE[0] / h
        boxes224.append([(x * sx, y * sy, (x + bw) * sx, (y + bh) * sy) for (x, y, bw, bh) in bx])
    return masks, boxes224


def compute_localization(args, eval_df, heatmaps, masks, boxes224, prior):
    rows = []
    n = len(eval_df)
    pids = eval_df["patientId"].tolist()
    # ---- model heatmaps
    for model in args.models:
        for method in METHODS:
            for i in range(n):
                r = loc_metrics(upsample(heatmaps[model][method][i]), masks[i], boxes224[i])
                r.update(model=model, method=method, patientId=pids[i])
                rows.append(r)
    # ---- image-independent baselines (model-free; stored with model "(all)")
    prior_hm = (prior - prior.min()) / (prior.max() - prior.min() + 1e-12)
    center_rows = {s: [] for s in CENTER_SIGMAS}
    for i in range(n):
        rows.append(dict(loc_metrics(prior_hm, masks[i], boxes224[i]), model="(all)", method="Prior", patientId=pids[i]))
        for s in CENTER_SIGMAS:
            g = gaussian_map(s)
            g = (g - g.min()) / (g.max() - g.min())
            center_rows[s].append(dict(loc_metrics(g, masks[i], boxes224[i]), patientId=pids[i], sigma=s))
        rng = np.random.RandomState(args.seed * 1000 + i)
        draws = [loc_metrics(upsample(rng.rand(7, 7)), masks[i], boxes224[i]) for _ in range(N_RANDOM_DRAWS)]
        avg = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
        avg.update(model="(all)", method="Random", patientId=pids[i])
        rows.append(avg)
    # strongest centre width = most conservative bar (chosen on the evaluation metric itself)
    sens = []
    for s in CENTER_SIGMAS:
        cdf = pd.DataFrame(center_rows[s])
        sens.append({"sigma_frac": s, **{k: round(float(cdf[k].mean()), 4) for k in ["pg", "iou_mean", "energy", "bbox_iou", "border"]}})
    sens = pd.DataFrame(sens)
    best_s = float(sens.loc[sens["iou_mean"].idxmax(), "sigma_frac"])
    for r in center_rows[best_s]:
        r = dict(r)
        r.pop("sigma")
        r.update(model="(all)", method="Center")
        rows.append(r)
    loc = pd.DataFrame(rows)
    return loc, sens, best_s


def prior_miss_analysis(args, loc):
    """Pointing Game on the images where the static prior's single best point MISSES every box.
    On those images the prior scores 0 by construction, so any hit must come from image-specific
    information. Random/Center are evaluated on the same images for reference."""
    prior_pg = loc[(loc["model"] == "(all)") & (loc["method"] == "Prior")].set_index("patientId")["pg"]
    miss = prior_pg.index[prior_pg == 0]
    hit = prior_pg.index[prior_pg == 1]
    rows = []
    for subset_name, ids in [("prior_misses", miss), ("prior_hits", hit)]:
        base = {b: loc[(loc["model"] == "(all)") & (loc["method"] == b)].set_index("patientId")["pg"].loc[ids]
                for b in ["Random", "Center"]}
        for model in args.models:
            for m in METHODS:
                v = loc[(loc["model"] == model) & (loc["method"] == m)].set_index("patientId")["pg"].loc[ids]
                lo, hi = boot_ci(v, seed=5)
                r = paired_test(v.to_numpy(), base["Random"].to_numpy())
                rc_ = paired_test(v.to_numpy(), base["Center"].to_numpy())
                rows.append({"subset": subset_name, "n_images": len(ids), "model": model, "method": m,
                             "pg": round(float(v.mean()), 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                             "random_pg": round(float(base["Random"].mean()), 3),
                             "center_pg": round(float(base["Center"].mean()), 3),
                             "diff_vs_random": round(r["mean_diff"], 3), "p_vs_random": r["p"], "test_vs_random": r["test"],
                             "diff_vs_center": round(rc_["mean_diff"], 3), "p_vs_center": rc_["p"], "test_vs_center": rc_["test"]})
    df = pd.DataFrame(rows)
    # two separate families (each = 2 subsets x 3 models x 3 methods = 18 tests), Bonferroni within each
    df["p_bonf_vs_random"] = np.minimum(df["p_vs_random"] * len(df), 1.0)
    df["p_bonf_vs_center"] = np.minimum(df["p_vs_center"] * len(df), 1.0)
    return df


# ============================================================ statistics
def localization_tests(args, loc):
    out = []
    metrics = LOC_METRICS + ["iou_0.5"]
    for met in metrics:
        for model in args.models:
            sub = loc[loc["model"] == model]
            piv = {m: sub[sub["method"] == m].set_index("patientId")[met] for m in METHODS}
            base = {b: loc[(loc["model"] == "(all)") & (loc["method"] == b)].set_index("patientId")[met] for b in BASELINES}
            for m in METHODS:
                for b in BASELINES:
                    ids = piv[m].index
                    r = paired_test(piv[m].loc[ids].to_numpy(), base[b].loc[ids].to_numpy())
                    out.append({"family": "localization: method vs baseline", "metric": met, "model": model,
                                "comparison": f"{m} vs {b}", **r})
            for i, a in enumerate(METHODS):
                for b in METHODS[i + 1:]:
                    r = paired_test(piv[a].to_numpy(), piv[b].loc[piv[a].index].to_numpy())
                    out.append({"family": "localization: method vs method", "metric": met, "model": model,
                                "comparison": f"{a} vs {b}", **r})
        for m in METHODS:                              # model vs model, same method, same images
            for i, a in enumerate(args.models):
                for b in args.models[i + 1:]:
                    sa = loc[(loc["model"] == a) & (loc["method"] == m)].set_index("patientId")[met]
                    sb = loc[(loc["model"] == b) & (loc["method"] == m)].set_index("patientId")[met]
                    r = paired_test(sa.to_numpy(), sb.loc[sa.index].to_numpy())
                    out.append({"family": "localization: model vs model", "metric": met, "model": f"{a} vs {b}",
                                "comparison": m, **r})
    df = pd.DataFrame(out)
    return adjust(df, ["family", "metric"])


def fidelity_tables(args):
    tests, summ, pid_sets = [], [], {}
    per = {}
    for model in args.models:
        d = pd.read_csv(os.path.join(args.out, f"{model}_fidelity.csv"))
        per[model] = d
        pid_sets[model] = d["patientId"].tolist()
        for k in METHODS + BASELINES:
            ins, de = d[f"{k}_ins"], d[f"{k}_del"]
            diff = ins - de
            lo, hi = boot_ci(diff, seed=1)
            summ.append({"model": model, "ordering": k, "n": len(d),
                         "insertion": round(float(ins.mean()), 4), "deletion": round(float(de.mean()), 4),
                         "ins_minus_del": round(float(diff.mean()), 4),
                         "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                         "p_blur_mean": round(float(d["p_blur"].mean()), 4),
                         "p_full_mean": round(float(d["p_full"].mean()), 4)})
        dd = {k: (d[f"{k}_ins"] - d[f"{k}_del"]).to_numpy() for k in METHODS + BASELINES}
        for m in METHODS:
            for b in BASELINES:
                tests.append({"family": "fidelity: method vs baseline", "metric": "ins_minus_del", "model": model,
                              "comparison": f"{m} vs {b}", **paired_test(dd[m], dd[b])})
        for i, a in enumerate(METHODS):
            for b in METHODS[i + 1:]:
                tests.append({"family": "fidelity: method vs method", "metric": "ins_minus_del", "model": model,
                              "comparison": f"{a} vs {b}", **paired_test(dd[a], dd[b])})
    for m in METHODS:
        for i, a in enumerate(args.models):
            for b in args.models[i + 1:]:
                da = per[a].set_index("patientId")
                db = per[b].set_index("patientId")
                ids = da.index.intersection(db.index)
                xa = (da.loc[ids, f"{m}_ins"] - da.loc[ids, f"{m}_del"]).to_numpy()
                xb = (db.loc[ids, f"{m}_ins"] - db.loc[ids, f"{m}_del"]).to_numpy()
                tests.append({"family": "fidelity: model vs model", "metric": "ins_minus_del", "model": f"{a} vs {b}",
                              "comparison": m, **paired_test(xa, xb)})
    return pd.DataFrame(summ), adjust(pd.DataFrame(tests), ["family", "metric"]), per


def sanity_table(args):
    rows, per = [], {}
    for model in args.models:
        d = pd.read_csv(os.path.join(args.out, f"{model}_sanity.csv"))
        per[model] = d
        for m in METHODS:
            sp, pr = d[f"{m}_spearman"], d[f"{m}_pearson"]
            lo, hi = boot_ci(sp, seed=2)
            rows.append({"model": model, "method": m, "n": int(sp.notna().sum()),
                         "pearson_mean": round(float(pr.mean()), 3), "spearman_mean": round(float(sp.mean()), 3),
                         "spearman_median": round(float(sp.median()), 3),
                         "spearman_ci_lo": round(lo, 3), "spearman_ci_hi": round(hi, 3),
                         "frac_spearman_gt_0.5": round(float((sp > SANITY_PASS_BELOW).mean()), 3),
                         "passes": bool(hi < SANITY_PASS_BELOW)})
    return pd.DataFrame(rows), per


def loc_summary(args, loc):
    rows = []
    for (model, method), g in loc.groupby(["model", "method"]):
        for met in LOC_METRICS + ["iou_0.3", "iou_0.5", "iou_0.7"]:
            lo, hi = boot_ci(g[met], seed=3)
            rows.append({"model": model, "method": method, "metric": met, "n": len(g),
                         "mean": round(float(g[met].mean()), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                         "n_degenerate_maps": int(g["degenerate"].sum())})
    return pd.DataFrame(rows)


# ============================================================ figures
STYLE = {"Grad-CAM": ("0.20", ""), "Grad-CAM++": ("0.50", ""), "Score-CAM": ("0.78", ""),
         "Random": ("white", "////"), "Center": ("white", "\\\\\\\\"), "Prior": ("white", "xxxx")}


def grouped_bars(ax, args, values, ylabel, title, ref=None):
    """values[(model, key)] = (mean, lo, hi); keys = METHODS + BASELINES."""
    keys = METHODS + BASELINES
    width = 0.8 / len(keys)
    for gi, model in enumerate(args.models):
        for ki, k in enumerate(keys):
            mean, lo, hi = values[(model, k)]
            x = gi + (ki - (len(keys) - 1) / 2) * width
            fc, hatch = STYLE[k]
            ax.bar(x, mean, width * 0.92, facecolor=fc, edgecolor="black", hatch=hatch, linewidth=0.8,
                   label=k if gi == 0 else None)
            ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], color="black", capsize=2.5, linewidth=0.9)
    ax.set_xticks(range(len(args.models)))
    ax.set_xticklabels(args.models)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    if ref is not None:
        ax.axhline(ref, color="black", linestyle=":", linewidth=0.9)
    ax.spines[["top", "right"]].set_visible(False)


def fig_localization(args, loc, outdir, chance_pg):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, met in zip(axes, ["pg", "iou_mean", "energy"]):
        vals = {}
        for model in args.models:
            for k in METHODS + BASELINES:
                g = loc[(loc["model"] == (model if k in METHODS else "(all)")) & (loc["method"] == k)]
                lo, hi = boot_ci(g[met], seed=3)
                vals[(model, k)] = (float(g[met].mean()), lo, hi)
        grouped_bars(ax, args, vals, LOC_LABEL[met], LOC_LABEL[met], ref=chance_pg if met == "pg" else None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9)
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    p = os.path.join(outdir, "fig_xai_localization.png")
    plt.savefig(p, dpi=300)
    plt.close()
    return p


def fig_fidelity(args, fid_per, outdir):
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    vals = {}
    for model in args.models:
        d = fid_per[model]
        for k in METHODS + BASELINES:
            diff = d[f"{k}_ins"] - d[f"{k}_del"]
            lo, hi = boot_ci(diff, seed=1)
            vals[(model, k)] = (float(diff.mean()), lo, hi)
    grouped_bars(ax, args, vals, "Insertion - Deletion (probability space)", "Faithfulness", ref=0.0)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    plt.tight_layout()
    p = os.path.join(outdir, "fig_xai_fidelity.png")
    plt.savefig(p, dpi=300)
    plt.close()
    return p


def fig_sanity(args, san_per, outdir):
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    pos, data, labels, fcs = [], [], [], []
    for gi, model in enumerate(args.models):
        for mi, m in enumerate(METHODS):
            pos.append(gi * 4 + mi)
            data.append(san_per[model][f"{m}_spearman"].dropna().to_numpy())
            fcs.append(STYLE[m][0])
        labels.append((gi * 4 + 1, model))
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black"))
    for patch, fc in zip(bp["boxes"], fcs):
        patch.set_facecolor(fc)
        patch.set_edgecolor("black")
    rng = np.random.RandomState(0)
    for p_, d_ in zip(pos, data):
        ax.scatter(p_ + rng.uniform(-0.18, 0.18, len(d_)), d_, s=6, color="black", alpha=0.45, zorder=3)
    ax.axhline(SANITY_PASS_BELOW, color="black", linestyle="--", linewidth=0.9)
    ax.axhline(0, color="black", linestyle=":", linewidth=0.8)
    ax.set_xticks([p for p, _ in labels])
    ax.set_xticklabels([n for _, n in labels])
    ax.set_ylabel("Spearman: trained vs random-head heatmap")
    ax.set_ylim(-0.8, 1.05)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=STYLE[m][0], edgecolor="black", label=m) for m in METHODS],
              frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    p = os.path.join(outdir, "fig_xai_sanity.png")
    plt.savefig(p, dpi=300)
    plt.close()
    return p


def fig_qualitative(args, model, eval_df, heatmaps, masks, boxes224, outdir):
    index = rc.load_index().set_index("patientId")
    images = rc.load_images()
    rng = np.random.RandomState(args.seed)
    pick = sorted(rng.choice(len(eval_df), size=min(args.n_qual, len(eval_df)), replace=False).tolist())
    fig, axes = plt.subplots(len(pick), 4, figsize=(11.2, 2.9 * len(pick)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(pick):
        pid = eval_df.loc[i, "patientId"]
        img = np.array(images[int(index.loc[pid, "row"])])
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            if c > 0:
                hm = upsample(heatmaps[model][METHODS[c - 1]][i])
                if hm is not None:
                    ax.imshow(hm, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            for (x0, y0, x1, y1) in boxes224[i]:
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white", linewidth=1.6))
            ax.axis("off")
            if r == 0:
                ax.set_title("Image + radiologist box" if c == 0 else METHODS[c - 1], fontsize=10)
        axes[r, 0].text(2, 218, pid[:8], color="white", fontsize=7)
    fig.suptitle(f"{model}: {len(pick)} test images drawn at random (seed {args.seed}), not hand-picked", fontsize=9)
    plt.tight_layout()
    p = os.path.join(outdir, f"fig_xai_qualitative_{model}.png")
    plt.savefig(p, dpi=250)
    plt.close()
    return p


# ============================================================ report
def fmt_table(df, cols, floatfmt="{:.3f}"):
    return df[cols].to_string(index=False, float_format=lambda v: floatfmt.format(v))


def main():
    args = parse_args()
    outdir = os.path.join(args.out, "stats")
    os.makedirs(outdir, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    eval_df = pd.read_csv(os.path.join(args.out, "xai_eval_set.csv"))
    heatmaps = {}
    for model in args.models:
        z = np.load(os.path.join(args.out, f"{model}_heatmaps.npz"), allow_pickle=True)
        assert list(z["patientId"]) == eval_df["patientId"].tolist(), f"{model}: heatmap order differs from eval set"
        heatmaps[model] = {m: z[m] for m in METHODS}
    prior = np.load(os.path.join(args.out, "train_box_prior.npy"))
    masks, boxes224 = load_ground_truth(eval_df)
    chance_pg = float(np.mean([m.mean() for m in masks]))

    say("=" * 78)
    say(f" EVALUATION SET: {len(eval_df)} test images with radiologist boxes | models: {', '.join(args.models)}")
    say(f" mean box area = {100 * chance_pg:.1f}% of the image  -> a random point hits a box with p = {chance_pg:.3f}")
    say(f" boxes per image: mean {np.mean([len(b) for b in boxes224]):.2f}")
    say("=" * 78)

    # ---------------- localization
    loc, sens, best_s = compute_localization(args, eval_df, heatmaps, masks, boxes224, prior)
    loc.to_csv(os.path.join(outdir, "xai_localization_per_image.csv"), index=False)
    sens.to_csv(os.path.join(outdir, "xai_center_baseline_sensitivity.csv"), index=False)
    lsum = loc_summary(args, loc)
    lsum.to_csv(os.path.join(outdir, "xai_localization_summary.csv"), index=False)
    ltests = localization_tests(args, loc)
    ltests.to_csv(os.path.join(outdir, "xai_localization_tests.csv"), index=False)

    say("\n--- LOCALIZATION vs radiologist boxes (mean [95% bootstrap CI]) ---")
    for met in PRIMARY_LOC + ["energy", "bbox_iou", "border"]:
        say(f"\n  {LOC_LABEL[met]}")
        for model in args.models + ["(all)"]:
            for method in (METHODS if model != "(all)" else BASELINES):
                r = lsum[(lsum["model"] == model) & (lsum["method"] == method) & (lsum["metric"] == met)].iloc[0]
                tag = f"{model:15s}" if model != "(all)" else "baseline       "
                deg = f"  [{int(r['n_degenerate_maps'])} flat maps]" if r["n_degenerate_maps"] else ""
                say(f"    {tag} {method:11s} {r['mean']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]{deg}")
    say(f"\n  Centre baseline: width chosen as the strongest on this data (sigma = {best_s:.2f} x image size) -> conservative.")
    say("  Centre-width sensitivity:\n" + sens.to_string(index=False))

    say("\n--- Localization: methods vs baselines (primary metrics; adjusted within family x metric) ---")
    for met in PRIMARY_LOC:
        t = ltests[(ltests["family"] == "localization: method vs baseline") & (ltests["metric"] == met)].copy()
        say(f"\n  {LOC_LABEL[met]}")
        for _, r in t.iterrows():
            say(f"    {r['model']:15s} {r['comparison']:22s} diff {r['mean_diff']:+.3f}  r={r['effect']:+.2f}  "
                f"p_Bonf={r['p_bonf']:.3g} {stars(r['p_bonf'])}  ({r['test']})")

    # ---------------- beyond-the-prior check
    pm = prior_miss_analysis(args, loc)
    pm.to_csv(os.path.join(outdir, "xai_pointing_game_prior_split.csv"), index=False)
    say("\n--- BEYOND THE PRIOR: Pointing Game split by whether the static prior's best point hits a box ---")
    for sub in ["prior_misses", "prior_hits"]:
        t = pm[pm["subset"] == sub]
        say(f"\n  {sub} (n={int(t['n_images'].iloc[0])}; the prior scores {'0' if sub == 'prior_misses' else '1'} here by definition;"
            f" Random {t['random_pg'].iloc[0]:.3f}, Center {t['center_pg'].iloc[0]:.3f})")
        for _, r in t.iterrows():
            say(f"    {r['model']:15s} {r['method']:11s} PG {r['pg']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]  "
                f"vs Random {r['diff_vs_random']:+.3f}  p_Bonf={r['p_bonf_vs_random']:.3g} {stars(r['p_bonf_vs_random'])} ({r['test_vs_random']})  |  "
                f"vs Center {r['diff_vs_center']:+.3f}  p_Bonf={r['p_bonf_vs_center']:.3g} {stars(r['p_bonf_vs_center'])} ({r['test_vs_center']})")

    # ---------------- fidelity
    fsum, ftests, fid_per = fidelity_tables(args)
    fsum.to_csv(os.path.join(outdir, "xai_fidelity_summary.csv"), index=False)
    ftests.to_csv(os.path.join(outdir, "xai_fidelity_tests.csv"), index=False)
    say("\n--- FIDELITY: Insertion - Deletion (probability space; mean [95% CI]) ---")
    for model in args.models:
        s = fsum[fsum["model"] == model]
        say(f"\n  {model}  (n={int(s['n'].iloc[0])}; p(blurred image)={s['p_blur_mean'].iloc[0]:.3f}, p(original)={s['p_full_mean'].iloc[0]:.3f})")
        for _, r in s.iterrows():
            say(f"    {r['ordering']:11s} ins {r['insertion']:.3f} | del {r['deletion']:.3f} | "
                f"I-D {r['ins_minus_del']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]")
        t = ftests[(ftests["model"] == model) & (ftests["family"] == "fidelity: method vs baseline")]
        for _, r in t.iterrows():
            say(f"      {r['comparison']:22s} diff {r['mean_diff']:+.3f}  r={r['effect']:+.2f}  p_Bonf={r['p_bonf']:.3g} {stars(r['p_bonf'])}")

    # ---------------- sanity
    ssum, san_per = sanity_table(args)
    ssum.to_csv(os.path.join(outdir, "xai_sanity_summary.csv"), index=False)
    say(f"\n--- SANITY (trained vs randomized head; pass = upper 95% CI of mean Spearman < {SANITY_PASS_BELOW}) ---")
    say(fmt_table(ssum, ["model", "method", "n", "spearman_mean", "spearman_ci_lo", "spearman_ci_hi",
                         "frac_spearman_gt_0.5", "passes"]))
    say("  Note: only the output head was re-initialized (not a cascading randomization) and the explained class is"
        " PNEUMONIA for both models.")

    # ---------------- ranking consistency summary
    say("\n--- Method ranking (method vs method, primary metrics, adjusted) ---")
    for fam, met_list in [("localization: method vs method", PRIMARY_LOC), ("fidelity: method vs method", ["ins_minus_del"])]:
        t = pd.concat([ltests, ftests])
        for met in met_list:
            tt = t[(t["family"] == fam) & (t["metric"] == met)]
            say(f"\n  {fam} | {LOC_LABEL.get(met, met)}")
            for _, r in tt.iterrows():
                say(f"    {r['model']:15s} {r['comparison']:24s} diff {r['mean_diff']:+.3f} r={r['effect']:+.2f} "
                    f"p_Bonf={r['p_bonf']:.3g} {stars(r['p_bonf'])}")
    say("\n--- Model vs model (same method, same images; primary metrics) ---")
    for fam, met_list in [("localization: model vs model", PRIMARY_LOC), ("fidelity: model vs model", ["ins_minus_del"])]:
        t = pd.concat([ltests, ftests])
        for met in met_list:
            tt = t[(t["family"] == fam) & (t["metric"] == met)]
            say(f"\n  {fam} | {LOC_LABEL.get(met, met)}")
            for _, r in tt.iterrows():
                say(f"    {r['comparison']:11s} {r['model']:28s} diff {r['mean_diff']:+.3f} r={r['effect']:+.2f} "
                    f"p_Bonf={r['p_bonf']:.3g} {stars(r['p_bonf'])}")

    # ---------------- figures
    figs = [fig_localization(args, loc, outdir, chance_pg), fig_fidelity(args, fid_per, outdir),
            fig_sanity(args, san_per, outdir)]
    if not args.no_qualitative:
        try:
            for model in args.models:
                figs.append(fig_qualitative(args, model, eval_df, heatmaps, masks, boxes224, outdir))
        except FileNotFoundError as e:
            say(f"\n(qualitative figure skipped: {e})")
    say("\nFigures:\n  " + "\n  ".join(figs))

    with open(os.path.join(outdir, "xai_stats_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    json.dump({"n_images": len(eval_df), "chance_pointing_game": chance_pg, "center_sigma_frac": best_s,
               "thresholds": THRESHOLDS, "n_random_draws": N_RANDOM_DRAWS, "n_boot": N_BOOT,
               "sanity_pass_below": SANITY_PASS_BELOW},
              open(os.path.join(outdir, "xai_stats_config.json"), "w"), indent=2)
    say(f"\nAll outputs in {outdir}/ (xai_stats_report.txt has everything above).")


if __name__ == "__main__":
    main()
