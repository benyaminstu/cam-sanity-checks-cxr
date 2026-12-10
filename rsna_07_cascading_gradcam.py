"""
rsna_07_cascading_gradcam.py
============================
Cascading model-randomization check for Grad-CAM (Adebayo et al. 2018; Arun et al. 2021).

Why only Grad-CAM
-----------------
Grad-CAM++ and Score-CAM already stay highly correlated with their original maps when only the
output head is replaced (the mildest stage, rsna_04), so deeper stages cannot rescue them.
The open question is the other direction: does Grad-CAM keep changing as more of the network
is randomized? Grad-CAM needs only one forward and one backward pass per image, so this is cheap.

What it does (per model)
------------------------
1. Computes the trained model's Grad-CAM (7x7, PNEUMONIA logit, exactly as in rsna_04) for the
   first N evaluation images and checks it against the maps stored by rsna_04.
2. Randomizes the SAME model progressively, from the top, and recomputes Grad-CAM after each stage:
       stage "head"  : head only (GAP -> BN -> Dense(256) -> Dropout -> Dense(1))
       stage "25%"   : head + the last 25% of the backbone's weight-bearing layers
       stage "50%"   : head + the last 50%
       stage "100%"  : head + the whole backbone (fully random network)
   Convolution/dense kernels are re-drawn from the layer's own initializer, biases set to zero,
   BatchNorm layers inside the randomized part are reset to identity (gamma=1, beta=0, mean=0, var=1).
3. Spearman (and Pearson) correlation between the trained and the randomized Grad-CAM (7x7 maps,
   as in rsna_04). Pairs in which either map is constant are NaN and excluded; their number is reported.
   Pass rule as in rsna_04: upper limit of the 95% bootstrap CI of the mean Spearman < 0.5.

Two correlations are reported for every stage, both from the SAME randomized network:
   - post-ReLU : the Grad-CAM map as shown to a reader (rectified, scaled to 0-1); undefined if the map is all zero
   - pre-ReLU  : the Grad-CAM map before the final rectification; always defined unless the map is constant
   plus diagnostics (share of images whose pre-ReLU map is non-positive everywhere = "ReLU blank", median feature
   activation, median absolute pooled gradient) that show whether a blank map comes from a dead network or only
   from the ReLU emptying a non-positive map.

Reproducibility: the random re-initialization uses explicitly seeded initializers (--seed), so the randomized
networks are identical from run to run; a printed weight checksum per stage lets you confirm that two runs agree.

Cost: N x (1 + stages) forward/backward passes per model (N = 40 -> a few minutes on CPU;
N = 300 -> well under an hour). No Score-CAM, no Insertion/Deletion.

Usage (same folder as xai_core.py and rsna_common.py):
    python rsna_07_cascading_gradcam.py                 # 40 images, 3 models
    python rsna_07_cascading_gradcam.py --n 300         # all evaluation images
Writes (in --out): <Model>_cascading.csv, stats/cascading_gradcam_summary.csv and stats/cascading_gradcam_report.txt
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats

import rsna_common as rc
import xai_core as xc

ARCHS = ["ResNet50", "DenseNet121", "EfficientNetB0"]
EXPLAIN = "PNEUMONIA"
SANITY_PASS_BELOW = 0.5
N_BOOT = 5000
L = tf.keras.layers
WEIGHTED = (L.Conv2D, L.DepthwiseConv2D, L.Dense, L.BatchNormalization)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--train-dir", default="outputs_rsna_train")
    ap.add_argument("--out", default="outputs_rsna_xai")
    ap.add_argument("--n", type=int, default=40, help="number of evaluation images (first N of the evaluation set)")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0],
                    help="share of the backbone's weight-bearing layers randomized in each stage (0 = head only)")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def raw01(images, row):
    g = np.array(images[int(row)], dtype=np.float32) / 255.0
    return np.repeat(g[..., None], 3, axis=-1)


def boot_ci(x, seed=2, B=N_BOOT):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    m = x[rng.randint(0, len(x), size=(B, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def corr_pair(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:             # constant map (e.g. all zero after ReLU)
        return float("nan"), float("nan")
    return float(np.corrcoef(a, b)[0, 1]), float(stats.spearmanr(a, b)[0])


_SEED_STREAM = {"rs": np.random.RandomState(0)}


def set_reinit_seed(seed):
    """Start a fresh, reproducible stream of per-layer initializer seeds."""
    _SEED_STREAM["rs"] = np.random.RandomState(seed)


def _seeded(init):
    """Copy of an initializer with an explicit seed from the stream (unseeded initializers keep a seed that is
    fixed when the model file is loaded, which makes a re-initialization differ from run to run)."""
    cfg = init.get_config()
    if "seed" in cfg:
        cfg["seed"] = int(_SEED_STREAM["rs"].randint(1, 10 ** 9))
        return type(init).from_config(cfg)
    return init


def reinit_layer(layer):
    """Re-draw the weights of one layer (in place), reproducibly (see set_reinit_seed)."""
    if isinstance(layer, L.BatchNormalization):
        if layer.gamma is not None:
            layer.gamma.assign(tf.ones_like(layer.gamma))
        if layer.beta is not None:
            layer.beta.assign(tf.zeros_like(layer.beta))
        layer.moving_mean.assign(tf.zeros_like(layer.moving_mean))
        layer.moving_variance.assign(tf.ones_like(layer.moving_variance))
    elif isinstance(layer, L.DepthwiseConv2D):
        dk = getattr(layer, "depthwise_kernel", None)      # Keras 2 name; Keras 3 calls it "kernel"
        if dk is None:
            dk = layer.kernel
        dk.assign(_seeded(layer.depthwise_initializer)(dk.shape))
        if layer.use_bias:
            layer.bias.assign(tf.zeros_like(layer.bias))
    elif isinstance(layer, (L.Conv2D, L.Dense)):
        layer.kernel.assign(_seeded(layer.kernel_initializer)(layer.kernel.shape))
        if layer.use_bias:
            layer.bias.assign(tf.zeros_like(layer.bias))


def split_layers(model, name):
    """(head_layers, backbone_layers): weight-bearing layers after / up to the CAM target layer."""
    target = model.get_layer(xc.TARGET_LAYERS[name])
    idx = model.layers.index(target)
    backbone = [l for l in model.layers[:idx + 1] if isinstance(l, WEIGHTED)]
    head = [l for l in model.layers[idx + 1:] if isinstance(l, WEIGHTED)]
    return head, backbone


def gradcam_both(grad_model, t):
    """Grad-CAM exactly as in xai_core.grad_cam, but also returns the map BEFORE the ReLU and diagnostics."""
    with tf.GradientTape() as tape:
        conv_out, logit = grad_model(t)
        score = xc.target_score(logit, EXPLAIN)
    grads = tape.gradient(score, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    raw = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis])
    cam = tf.nn.relu(raw)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    raw_np = raw.numpy()
    finite = np.isfinite(raw_np).all()
    diag = {"cam_max": float(raw_np.max()) if finite else float("nan"),
            "act_mean": float(tf.reduce_mean(conv_out).numpy()),
            "grad_absmean": float(tf.reduce_mean(tf.abs(pooled)).numpy())}
    return cam.numpy(), raw_np, diag


def gradcams(model, name, images, rows):
    """List of (post-ReLU map, pre-ReLU map, diagnostics), one per image."""
    logit_model = xc.build_logit_model(model)          # copies the CURRENT weights of the final Dense layer
    grad_model = xc.get_grad_model(logit_model, name)
    out = []
    for r in rows:
        t = tf.cast(xc.preprocess_for_model(raw01(images, r)[None].copy(), name), tf.float32)
        out.append(gradcam_both(grad_model, t))
    return out


def weight_signature(layers):
    """Checksum of the current weights of a list of layers (identical in two runs with the same --seed)."""
    tot = 0.0
    for l in layers:
        for w in l.get_weights():
            tot += float(np.abs(w).sum())
    return tot


def stage_label(frac):
    return "head only" if frac <= 0 else ("100% (fully random)" if frac >= 1 else f"head + last {int(round(100 * frac))}%")


def run_model(name, eval_df, images, args):
    cfg = json.load(open(os.path.join(args.train_dir, f"{name}_config.json")))
    xc.PREPROCESS_MODE = cfg["args"].get("preprocess", "standard")
    model = tf.keras.models.load_model(os.path.join(args.train_dir, f"{name}_final.keras"))
    sub = eval_df.iloc[:args.n].reset_index(drop=True)
    rows = sub["row"].tolist()
    head, backbone = split_layers(model, name)
    print(f"\n{name}: {len(sub)} images | head layers {len(head)} | backbone weight-bearing layers {len(backbone)}")

    trained = gradcams(model, name, images, rows)
    # consistency with the maps stored by rsna_04 (same model, same images)
    zp = os.path.join(args.out, f"{name}_heatmaps.npz")
    if os.path.exists(zp):
        z = np.load(zp, allow_pickle=True)
        pids = list(z["patientId"])
        stored = np.stack([z["Grad-CAM"][pids.index(p)] for p in sub["patientId"]])
        diff = float(np.abs(stored - np.stack([t[0] for t in trained])).max())
        print(f"  check against stored Grad-CAM maps: max |difference| = {diff:.2e}" + ("" if diff < 1e-3 else "   <-- CHECK"))

    out_rows, done = [], set()
    tf.keras.utils.set_random_seed(args.seed)
    set_reinit_seed(args.seed)
    for frac in args.fractions:
        k = 0 if frac <= 0 else int(round(frac * len(backbone)))
        to_randomize = head + (backbone[len(backbone) - k:] if k else [])
        for layer in to_randomize:                              # progressive: layers randomized earlier stay random
            if id(layer) not in done:
                reinit_layer(layer)
                done.add(id(layer))
        rand = gradcams(model, name, images, rows)
        sig = weight_signature(to_randomize)
        for i, (a, b) in enumerate(zip(trained, rand)):
            pr, sp = corr_pair(a[0], b[0])                       # post-ReLU (as shown to a reader)
            if np.isfinite(a[1]).all() and np.isfinite(b[1]).all():
                _, sp_raw = corr_pair(a[1], b[1])                # pre-ReLU
            else:
                sp_raw = float("nan")
            out_rows.append({"model": name, "stage": stage_label(frac), "frac_backbone": frac,
                             "patientId": sub.loc[i, "patientId"], "pearson": pr, "spearman": sp,
                             "spearman_prerelu": sp_raw,
                             "relu_blank": bool(np.isfinite(b[2]["cam_max"]) and b[2]["cam_max"] <= 0),
                             "act_mean": b[2]["act_mean"], "grad_absmean": b[2]["grad_absmean"],
                             "weight_signature": sig})
        print(f"  stage '{stage_label(frac)}': randomized {len(to_randomize)} layers | weight checksum {sig:.6f}")
    df = pd.DataFrame(out_rows)
    df.to_csv(os.path.join(args.out, f"{name}_cascading.csv"), index=False)
    return df


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.out, "stats"), exist_ok=True)
    eval_df = pd.read_csv(os.path.join(args.out, "xai_eval_set.csv"))
    images = rc.load_images()
    all_df = pd.concat([run_model(m, eval_df, images, args) for m in args.models], ignore_index=True)

    lines = ["=" * 90,
             " CASCADING RANDOMIZATION of Grad-CAM (trained vs progressively randomized network)",
             f" first {min(args.n, len(eval_df))} evaluation images | explained class PNEUMONIA | 7x7 maps | --seed {args.seed}",
             f" pass = upper 95% bootstrap CI of the mean Spearman < {SANITY_PASS_BELOW}",
             " post-ReLU = map as shown to a reader (undefined when the map is all zero); pre-ReLU = map before the final ReLU",
             " relu_blank = share of images whose pre-ReLU map is <= 0 everywhere (= post-ReLU map all zero)",
             "=" * 90, ""]
    summary = []
    for m in args.models:
        lines.append(f"  {m}")
        for frac in args.fractions:
            d = all_df[(all_df["model"] == m) & (all_df["frac_backbone"] == frac)]
            row = {"model": m, "stage": stage_label(frac), "relu_blank": round(float(d["relu_blank"].mean()), 3),
                   "act_mean_median": float(d["act_mean"].median()), "grad_absmean_median": float(d["grad_absmean"].median()),
                   "weight_signature": float(d["weight_signature"].iloc[0])}
            for tag, col in [("post", "spearman"), ("pre", "spearman_prerelu")]:
                sp = d[col]
                lo, hi = boot_ci(sp)
                n_valid = int(sp.notna().sum())
                row.update({f"{tag}_n_valid": n_valid, f"{tag}_n_undefined": int(sp.isna().sum()),
                            f"{tag}_spearman_mean": round(float(sp.mean()), 3), f"{tag}_ci_lo": round(lo, 3),
                            f"{tag}_ci_hi": round(hi, 3),
                            f"{tag}_frac_gt_0.5": round(float((sp.dropna() > SANITY_PASS_BELOW).mean()), 3) if n_valid else float("nan"),
                            f"{tag}_passes": bool(hi < SANITY_PASS_BELOW) if n_valid else None})
            summary.append(row)
            lines.append(f"    {row['stage']:22s} blank {row['relu_blank']:.2f} | act {row['act_mean_median']:.3g} | |grad| {row['grad_absmean_median']:.3g}")
            for tag, label in [("post", "post-ReLU"), ("pre", "pre-ReLU ")]:
                n_valid = row[f"{tag}_n_valid"]
                lines.append(f"        {label} n={n_valid:3d} (undefined {row[f'{tag}_n_undefined']:3d})  Spearman "
                             f"{row[f'{tag}_spearman_mean']:+.3f} [{row[f'{tag}_ci_lo']:+.3f}, {row[f'{tag}_ci_hi']:+.3f}]  "
                             f">0.5: {row[f'{tag}_frac_gt_0.5']:.3f}  "
                             f"{('PASS' if row[f'{tag}_passes'] else 'FAIL') if n_valid else 'n/a'}")
        lines.append("")
    lines.append("  Note: Grad-CAM only. Grad-CAM++ and Score-CAM were not rerun (already correlated 0.84-0.93 at the head-only stage).")
    pd.DataFrame(summary).to_csv(os.path.join(args.out, "stats", "cascading_gradcam_summary.csv"), index=False)
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(args.out, "stats", "cascading_gradcam_report.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
