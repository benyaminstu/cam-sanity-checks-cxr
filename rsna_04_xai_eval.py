"""
=============================================================
 RSNA step 4 - XAI evaluation on the in-domain models
 =============================================================
 DESIGN
 1. SAME images for every model: the test positives that ALL selected models detect
    at their own validation-Youden threshold. This makes cross-model and cross-method
    comparisons genuinely paired. (These are images every model finds, i.e.
    relatively "easy" positives - a limitation stated in the paper.)
 2. Explained class is always PNEUMONIA (the model's lung-opacity output) - the same
    class for trained and randomized models in the sanity check.
 3. Heatmaps (7x7, raw) are SAVED, so localization metrics, baselines, figures and
    statistics can be recomputed without redoing the expensive part.
 4. Insertion/Deletion use the explained-class PROBABILITY (bounded 0..1), and every
    heatmap is compared against THREE static/random orderings: random, centre-first and a
    training-set mean-box prior - "better than chance" is only one of the bars to clear.
 5. Sanity check (Adebayo et al. 2018): correlation between the heatmap of the trained
    model and of the same backbone with a FRESH untrained head.

 Outputs (outputs_rsna_xai/):
   xai_eval_set.csv                     the images used (+ which subset each belongs to)
   <Model>_heatmaps.npz                 7x7 heatmaps per method for every evaluation image
   <Model>_fidelity.csv                 per-image Insertion/Deletion (+ baselines)
   <Model>_sanity.csv                   per-image trained-vs-random-head correlations

 Usage:
   python rsna_04_xai_eval.py --smoke                 # pipeline test on the smoke models
   python rsna_04_xai_eval.py                         # full run (about 2-3 hours)
 Resumable: rerun the same command after any interruption.
=============================================================
"""

import os
import sys
import json
import time
import gc
import pickle
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from tqdm import tqdm

import rsna_common as rc
import xai_core as xc

ARCHS = ["ResNet50", "DenseNet121", "EfficientNetB0"]
METHODS = ["Grad-CAM", "Grad-CAM++", "Score-CAM"]
EXPLAIN = "PNEUMONIA"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--train-dir", default="outputs_rsna_train")
    ap.add_argument("--out", default="outputs_rsna_xai")
    ap.add_argument("--n-loc", type=int, default=300, help="images for heatmaps / localization")
    ap.add_argument("--n-fid", type=int, default=100, help="subset for Insertion/Deletion")
    ap.add_argument("--n-sanity", type=int, default=40, help="subset for the randomization sanity check")
    ap.add_argument("--steps", type=int, default=25, help="Insertion/Deletion steps")
    ap.add_argument("--score-cam-channels", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.train_dir = "outputs_rsna_smoke"
        args.out = "outputs_rsna_xai_smoke"
        args.n_loc, args.n_fid, args.n_sanity, args.steps, args.score_cam_channels = 6, 3, 2, 5, 8
    return args


# ---------------- tiny resumable-pickle helper ----------------
def load_ckpt(path, default):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return default


def save_ckpt(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def raw01(images, row):
    g = np.array(images[int(row)], dtype=np.float32) / 255.0
    return np.repeat(g[..., None], 3, axis=-1)


# ---------------- evaluation set ----------------
def select_eval_set(args, index):
    test_pos = index[(index["split"] == "test") & (index["label"] == 1)].reset_index(drop=True)
    print(f"{len(test_pos)} test positives")
    if args.smoke:
        sample = index[index["label"] == 1].head(args.n_loc).reset_index(drop=True)
        print(f"[smoke] using {len(sample)} positives without the detection filter")
    else:
        masks = {}
        for m in args.models:
            pred = pd.read_csv(os.path.join(args.train_dir, f"{m}_test_predictions.csv")).set_index("patientId")["prob"]
            thr = json.load(open(os.path.join(args.train_dir, f"{m}_metrics.json")))["threshold_val_youden"]
            masks[m] = pred.reindex(test_pos["patientId"]).to_numpy() >= thr
            print(f"  {m}: detects {int(masks[m].sum())}/{len(test_pos)} at its validation-Youden threshold {thr:.3f}")
        common = test_pos[np.logical_and.reduce(list(masks.values()))]
        print(f"detected by ALL {len(args.models)} models: {len(common)} images")
        n = min(args.n_loc, len(common))
        if n < args.n_loc:
            print(f"WARNING: only {n} images detected by every model (asked for {args.n_loc})")
        sample = common.sample(n=n, random_state=args.seed).reset_index(drop=True)
    sample["in_fid"] = np.arange(len(sample)) < args.n_fid
    sample["in_sanity"] = np.arange(len(sample)) < args.n_sanity
    return sample


# ---------------- per-model stages ----------------
def stage_heatmaps(name, eval_df, images, grad_model, feat_model, logit_model, args, out, ckpt_dir):
    ck = os.path.join(ckpt_dir, f"{name}_heatmaps.pkl")
    st = load_ckpt(ck, {"done": 0, "hm": {m: [] for m in METHODS}})
    if st["done"] >= len(eval_df):
        return {m: np.stack(st["hm"][m]) for m in METHODS}
    if st["done"]:
        print(f"  heatmaps: resuming at {st['done']}/{len(eval_df)}")
    for i in tqdm(range(st["done"], len(eval_df)), initial=st["done"], total=len(eval_df),
                  desc=f"  {name} heatmaps"):
        img = raw01(images, eval_df.loc[i, "row"])
        for attempt in range(3):
            try:
                t = tf.cast(xc.preprocess_for_model(img[None].copy(), name), tf.float32)
                st["hm"]["Grad-CAM"].append(xc.grad_cam(grad_model, t, EXPLAIN))
                st["hm"]["Grad-CAM++"].append(xc.grad_cam_plus_plus(grad_model, t, EXPLAIN))
                hm, _ = xc.score_cam(feat_model, logit_model, img, name, EXPLAIN,
                                     max_channels=args.score_cam_channels)
                st["hm"]["Score-CAM"].append(hm)
                break
            except tf.errors.AbortedError:
                print(f"  [retry {attempt + 1}/3] image {i}: low-RAM error, freeing memory")
                for m in METHODS:                        # keep the three lists aligned after a partial failure
                    del st["hm"][m][i:]
                gc.collect(); time.sleep(10)
                if attempt == 2:
                    raise
        st["done"] = i + 1
        if st["done"] % 10 == 0:
            save_ckpt(ck, st)
    save_ckpt(ck, st)
    return {m: np.stack(st["hm"][m]) for m in METHODS}


def stage_fidelity(name, eval_df, images, heatmaps, logit_model, args, out, ckpt_dir, prior):
    sub = eval_df[eval_df["in_fid"]].reset_index(drop=True)
    ck = os.path.join(ckpt_dir, f"{name}_fidelity.pkl")
    rows = load_ckpt(ck, [])
    if len(rows) >= len(sub):
        return pd.DataFrame(rows)
    if rows:
        print(f"  fidelity: resuming at {len(rows)}/{len(sub)}")
    center = xc.center_order()
    prior_ord = xc.heatmap_order(prior)
    for i in tqdm(range(len(rows), len(sub)), initial=len(rows), total=len(sub), desc=f"  {name} fidelity"):
        img = raw01(images, sub.loc[i, "row"])
        orders = {m: xc.heatmap_order(heatmaps[m][i]) for m in METHODS}
        orders["Random"] = np.random.RandomState(args.seed + i).permutation(img.shape[0] * img.shape[1])
        orders["Center"] = center
        orders["Prior"] = prior_ord
        for attempt in range(3):
            try:
                res = xc.fidelity_for_orders(logit_model, img, name, EXPLAIN, orders, n_steps=args.steps)
                break
            except tf.errors.AbortedError:
                print(f"  [retry {attempt + 1}/3] image {i}: low-RAM error, freeing memory")
                gc.collect(); time.sleep(10)
                if attempt == 2:
                    raise
        row = {"patientId": sub.loc[i, "patientId"], "p_blur": res["p_start"], "p_full": res["p_full"]}
        for k in list(orders):
            row[f"{k}_ins"], row[f"{k}_del"] = res[k]
        rows.append(row)
        if len(rows) % 5 == 0:
            save_ckpt(ck, rows)
    save_ckpt(ck, rows)
    return pd.DataFrame(rows)


def corr_pair(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan"), float("nan")
    return float(np.corrcoef(a, b)[0, 1]), float(stats.spearmanr(a, b)[0])


def stage_sanity(name, eval_df, images, heatmaps, model, args, out, ckpt_dir):
    sub = eval_df[eval_df["in_sanity"]].reset_index(drop=True)
    ck = os.path.join(ckpt_dir, f"{name}_sanity.pkl")
    rows = load_ckpt(ck, [])
    if len(rows) >= len(sub):
        return pd.DataFrame(rows)
    rand_model = xc.randomized_head_model(model, name, seed=args.seed)
    r_logit = xc.build_logit_model(rand_model)
    r_grad = xc.get_grad_model(r_logit, name)
    r_feat = xc.get_feat_model(r_logit, name)
    for i in tqdm(range(len(rows), len(sub)), initial=len(rows), total=len(sub), desc=f"  {name} sanity"):
        img = raw01(images, sub.loc[i, "row"])
        t = tf.cast(xc.preprocess_for_model(img[None].copy(), name), tf.float32)
        rand_maps = {"Grad-CAM": xc.grad_cam(r_grad, t, EXPLAIN),
                     "Grad-CAM++": xc.grad_cam_plus_plus(r_grad, t, EXPLAIN),
                     "Score-CAM": xc.score_cam(r_feat, r_logit, img, name, EXPLAIN,
                                               max_channels=args.score_cam_channels)[0]}
        row = {"patientId": sub.loc[i, "patientId"]}
        for m in METHODS:
            pr, sp = corr_pair(heatmaps[m][i], rand_maps[m])
            row[f"{m}_pearson"], row[f"{m}_spearman"] = pr, sp
        rows.append(row)
        if len(rows) % 5 == 0:
            save_ckpt(ck, rows)
    save_ckpt(ck, rows)
    return pd.DataFrame(rows)


def run_model(name, eval_df, images, args, prior):
    out, ckpt_dir = args.out, os.path.join(args.out, "checkpoints")
    t0 = time.time()
    cfg_path = os.path.join(args.train_dir, f"{name}_config.json")
    xc.PREPROCESS_MODE = json.load(open(cfg_path))["args"].get("preprocess", "standard")
    print(f"\n{'#' * 70}\n  {name}   (preprocess: {xc.PREPROCESS_MODE})\n{'#' * 70}")

    model = tf.keras.models.load_model(os.path.join(args.train_dir, f"{name}_final.keras"))
    logit_model = xc.build_logit_model(model)
    grad_model = xc.get_grad_model(logit_model, name)
    feat_model = xc.get_feat_model(logit_model, name)

    heatmaps = stage_heatmaps(name, eval_df, images, grad_model, feat_model, logit_model, args, out, ckpt_dir)
    np.savez_compressed(os.path.join(out, f"{name}_heatmaps.npz"),
                        patientId=eval_df["patientId"].to_numpy(), **{m: heatmaps[m] for m in METHODS})

    fid = stage_fidelity(name, eval_df, images, heatmaps, logit_model, args, out, ckpt_dir, prior)
    fid.to_csv(os.path.join(out, f"{name}_fidelity.csv"), index=False)

    san = stage_sanity(name, eval_df, images, heatmaps, model, args, out, ckpt_dir)
    san.to_csv(os.path.join(out, f"{name}_sanity.csv"), index=False)

    print(f"\n  {name} quick look (full statistics come from the next script):")
    print("    sanity: mean Pearson(trained vs random head) -> "
          + " | ".join(f"{m} {san[f'{m}_pearson'].mean():+.3f}" for m in METHODS))
    print("    fidelity (probability space), mean Insertion / Deletion:")
    for k in METHODS + ["Random", "Center", "Prior"]:
        print(f"      {k:11s} ins {fid[f'{k}_ins'].mean():.3f} | del {fid[f'{k}_del'].mean():.3f}")
    print(f"  {name} done in {(time.time() - t0) / 60:.1f} min")
    del model, logit_model, grad_model, feat_model
    tf.keras.backend.clear_session()
    gc.collect()


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.out, "checkpoints"), exist_ok=True)
    print(f"TensorFlow {tf.__version__} | models {args.models} | out {args.out}")
    index = rc.load_index()
    images = rc.load_images()
    boxes = rc.load_boxes()

    set_path = os.path.join(args.out, "xai_eval_set.csv")
    if os.path.exists(set_path):                       # keep the SAME images across interrupted runs
        eval_df = pd.read_csv(set_path)
        print(f"using the existing evaluation set ({len(eval_df)} images) from {set_path}")
    else:
        eval_df = select_eval_set(args, index)
        eval_df.to_csv(set_path, index=False)
    prior = rc.train_box_prior(index, boxes)
    np.save(os.path.join(args.out, "train_box_prior.npy"), prior)

    for name in args.models:
        run_model(name, eval_df, images, args, prior)
    print("\nAll done. Next: rsna_05_xai_stats.py (localization metrics, baselines, statistics, figures).")


if __name__ == "__main__":
    main()
