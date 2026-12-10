"""
=============================================================
 RSNA step 2 - train + evaluate ResNet50 / DenseNet121 / EfficientNet-B0
 on the RSNA data (in-domain), one identical protocol for all three.
 =============================================================
 What is IDENTICAL across the three architectures:
   - data, split, augmentation, batch size (16), learning rates, epochs,
     early-stopping patience, class-weighted binary cross-entropy
   - BatchNormalization layers stay frozen during fine-tuning
   - fine-tuning unfreezes the last 30 layers (note that "30 layers" is a
     different fraction of each network - a limitation stated in the paper)
   - model selection and early stopping on the validation AUC (4,003 images)
 What necessarily differs: the input preprocessing, each architecture's own
 ImageNet preprocess_input - handled in one place (rsna_common.to_model_input).

 DenseNet121 and EfficientNet-B0 had their best validation AUC in the last
 epochs of phase 2; in the paper both were continued with --continue-phase2 12
 (see README).

 Usage:
     python rsna_02_train.py --smoke                  # 2-3 min pipeline test (no pretrained weights)
     python rsna_02_train.py --pilot --models ResNet50  # ~20-40 min real-weights check on 15% of train
     python rsna_02_train.py                          # full run, all three models (roughly 10-14 hours for the three models on CPU)
     python rsna_02_train.py --models EfficientNetB0 --eval-only   # recompute metrics from a saved model
 Interrupted? Run the same command again: finished phases are skipped and an
 interrupted phase resumes from its last completed epoch.
=============================================================
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, roc_curve
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

import rsna_common as rc

ARCHS = ["ResNet50", "DenseNet121", "EfficientNetB0"]
NEG_GROUPS = ["Normal", "No Lung Opacity / Not Normal"]


# ─────────────────────────────────────────────
# arguments
# ─────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs1", type=int, default=8, help="phase 1 (head only) max epochs")
    ap.add_argument("--epochs2", type=int, default=10, help="phase 2 (fine-tune) max epochs")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--pilot", action="store_true", help="15%% of train, 3+2 epochs, real weights")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets, 1+1 epochs, NO pretrained weights")
    ap.add_argument("--preprocess", choices=["standard", "legacy"], default="standard",
                    help="standard = each architecture's own ImageNet preprocessing (default); "
                         "legacy = ResNet50/DenseNet121 just /255 (not used in the paper)")
    ap.add_argument("--continue-phase2", type=int, default=0, metavar="N",
                    help="for models whose phase 2 hit the epoch cap: load the finished model and "
                         "continue fine-tuning up to N more epochs (early stopping on val_auc still applies)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.smoke:
        args.out = args.out or "outputs_rsna_smoke"
        args.batch, args.epochs1, args.epochs2 = 4, 1, 1
    elif args.pilot:
        args.out = args.out or "outputs_rsna_pilot"
        args.train_fraction, args.epochs1, args.epochs2 = 0.15, 3, 2
    else:
        args.out = args.out or "outputs_rsna_train"
    return args


# ─────────────────────────────────────────────
# data
# ─────────────────────────────────────────────
def stratified_subsample(df, n=None, frac=None, seed=0):
    """Subsample keeping the class3 proportions (and at least a few per class)."""
    if frac is not None and frac >= 1.0 and n is None:
        return df
    parts = []
    for _, g in df.groupby("class3"):
        k = int(round(len(g) * frac)) if n is None else max(2, int(round(n * len(g) / len(df))))
        parts.append(g.sample(n=min(max(k, 2), len(g)), random_state=seed))
    return pd.concat(parts).sort_values("row").reset_index(drop=True)


def make_augmenter(seed):
    """Flip, rotation 15 deg, shift 10%, zoom 10%, reflect fill."""
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomRotation(15 / 360.0, fill_mode="reflect", seed=seed),
        layers.RandomTranslation(0.10, 0.10, fill_mode="reflect", seed=seed),
        layers.RandomZoom(0.10, fill_mode="reflect", seed=seed),
    ])


def scale_for_model(x, model_name, mode="standard"):
    """x: float32 tensor in 0..255. Must stay identical to rsna_common.to_model_input
    and xai_core.preprocess_for_model (checked by a test)."""
    if mode == "legacy":
        if model_name == "EfficientNetB0":
            return tf.keras.applications.efficientnet.preprocess_input(x)
        return x / 255.0
    if model_name == "ResNet50":
        return tf.keras.applications.resnet50.preprocess_input(x)
    if model_name == "DenseNet121":
        return tf.keras.applications.densenet.preprocess_input(x)
    return tf.keras.applications.efficientnet.preprocess_input(x)


def make_dataset(images, df, model_name, batch, training, class_weight=None, seed=0, labels=True,
                 preprocess="standard"):
    rows = df["row"].to_numpy()
    y_all = df["label"].to_numpy().astype(np.float32)
    idx = np.arange(len(df))
    ds = tf.data.Dataset.from_tensor_slices(idx)
    if training:
        ds = ds.shuffle(len(idx), seed=seed, reshuffle_each_iteration=True)

    def _fetch(i):
        return np.array(images[rows[int(i)]], dtype=np.uint8)

    def _load(i):
        img = tf.numpy_function(_fetch, [i], tf.uint8)
        img.set_shape(rc.IMG_SIZE)
        img = tf.cast(img, tf.float32)
        img = tf.stack([img, img, img], axis=-1)                    # gray -> 3 channels, 0..255
        y = tf.reshape(tf.gather(y_all, i), (1,))
        return img, y

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    aug = make_augmenter(seed) if training else None

    def _finish(x, y):
        if aug is not None:
            x = aug(x, training=True)
        x = scale_for_model(x, model_name, preprocess)
        if not labels:
            return x
        if class_weight is not None and training:
            w = tf.where(y[:, 0] > 0.5, class_weight[1], class_weight[0])
            return x, y, tf.cast(w, tf.float32)
        return x, y

    return ds.map(_finish, num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)


# ─────────────────────────────────────────────
# model
# ─────────────────────────────────────────────
def build_model(name, pretrained, img_size=rc.IMG_SIZE):
    """Identical head for every backbone. The backbone is built on a SHARED input
    tensor so it stays flat (xai_core relies on model.get_layer(<target layer>))."""
    inp = layers.Input(shape=(*img_size, 3))
    w = "imagenet" if pretrained else None
    if name == "ResNet50":
        base = tf.keras.applications.ResNet50(weights=w, include_top=False, input_tensor=inp)
    elif name == "DenseNet121":
        base = tf.keras.applications.DenseNet121(weights=w, include_top=False, input_tensor=inp)
    else:
        base = tf.keras.applications.EfficientNetB0(weights=w, include_top=False, input_tensor=inp)
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inp, out, name=name)


def prepare_finetune(model, n_layers=30):
    """Unfreeze the last `n_layers` layers EXPLICITLY (layer by layer) and keep every
    BatchNormalization layer frozen. We do not rely on `model.trainable = True`
    propagating to sub-layers: in Keras 3 it does not (the backbone stayed frozen),
    in Keras 2.15 it does - explicit flags behave the same in both."""
    model.trainable = True
    for layer in model.layers[:-n_layers]:
        layer.trainable = False
    n_bn = 0
    for layer in model.layers[-n_layers:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False          # BN frozen in fine-tuning - same rule for ALL models
            n_bn += 1
        else:
            layer.trainable = True
    n_params = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    n_layers_tr = sum(1 for l in model.layers if l.trainable and l.weights)
    print(f"  fine-tuning: last {n_layers} layers unfrozen, {n_bn} BatchNorm layers kept frozen -> "
          f"{n_layers_tr} trainable weight-bearing layers, {n_params:,} trainable parameters")


def run_phase(model, train_ds, val_ds, epochs, lr, tag, name, args, out_dir):
    model.compile(optimizer=optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    cbs = [
        callbacks.ModelCheckpoint(os.path.join(out_dir, f"{name}_{tag}_best.weights.h5"),
                                  monitor="val_auc", mode="max", save_best_only=True,
                                  save_weights_only=True, verbose=0),
        callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=args.patience,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.2,
                                    patience=max(2, args.patience - 2), min_lr=1e-7, verbose=1),
    ]
    try:   # epoch-level resume after a crash
        cbs.append(callbacks.BackupAndRestore(os.path.join(out_dir, f"{name}_{tag}_backup")))
    except Exception:
        pass
    t0 = time.time()
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=cbs, verbose=1)
    best_ep = int(np.argmax(h.history["val_auc"]))
    print(f"  {tag} finished in {(time.time() - t0) / 60:.1f} min "
          f"({len(h.history['loss'])} epochs, best val_auc {max(h.history['val_auc']):.4f} at epoch {best_ep + 1})")
    # Always continue from the BEST-val_auc weights (Keras 2.15 only restores them when early stopping
    # triggers, not when the epoch cap ends training).
    best_path = os.path.join(out_dir, f"{name}_{tag}_best.weights.h5")
    if os.path.exists(best_path):
        model.load_weights(best_path)
        print(f"  loaded best-val_auc weights (epoch {best_ep + 1}) for the next step")
    return h.history


# ─────────────────────────────────────────────
# evaluation
# ─────────────────────────────────────────────
def cm_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else float("nan")
    return {"acc": (tp + tn) / len(y), "sens": sens, "spec": spec, "prec": prec, "f1": f1,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def bootstrap_ci(y, p, thr, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    out = {"auc": [], "acc": [], "sens": [], "spec": []}
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out["auc"].append(roc_auc_score(y[i], p[i]))
        m = cm_metrics(y[i], p[i], thr)
        out["acc"].append(m["acc"]); out["sens"].append(m["sens"]); out["spec"].append(m["spec"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def predict(model, images, df, name, batch, preprocess="standard"):
    ds = make_dataset(images, df, name, batch, training=False, labels=False, preprocess=preprocess)
    return model.predict(ds, verbose=0).ravel()


def evaluate(model, images, val_df, test_df, name, args, out_dir):
    p_val = predict(model, images, val_df, name, args.batch, args.preprocess)
    p_test = predict(model, images, test_df, name, args.batch, args.preprocess)
    y_val, y_test = val_df["label"].to_numpy(), test_df["label"].to_numpy()

    thr_val = youden_threshold(y_val, p_val)          # chosen on VALIDATION only
    res = {"model": name, "n_test": int(len(y_test)), "n_val": int(len(y_val)),
           "test_prevalence": float(y_test.mean()),
           "auc": float(roc_auc_score(y_test, p_test)),
           "ap": float(average_precision_score(y_test, p_test)),
           "threshold_val_youden": thr_val,
           "at_0.5": cm_metrics(y_test, p_test, 0.5),
           "at_val_youden": cm_metrics(y_test, p_test, thr_val),
           "ci95_at_0.5": bootstrap_ci(y_test, p_test, 0.5),
           "val_auc": float(roc_auc_score(y_val, p_val))}

    spec_groups = {}
    for g in NEG_GROUPS:
        m = (test_df["class3"] == g).to_numpy()
        if m.sum():
            spec_groups[g] = {"n": int(m.sum()),
                              "specificity_at_0.5": float((p_test[m] < 0.5).mean())}
    res["specificity_by_negative_group"] = spec_groups

    pd.DataFrame({"patientId": test_df["patientId"], "label": y_test,
                  "class3": test_df["class3"], "prob": p_test}
                 ).to_csv(os.path.join(out_dir, f"{name}_test_predictions.csv"), index=False)
    pd.DataFrame({"patientId": val_df["patientId"], "label": y_val,
                  "class3": val_df["class3"], "prob": p_val}
                 ).to_csv(os.path.join(out_dir, f"{name}_val_predictions.csv"), index=False)
    with open(os.path.join(out_dir, f"{name}_metrics.json"), "w") as f:
        json.dump(res, f, indent=2)

    # plots
    fig, ax = plt.subplots(figsize=(4.6, 4))
    cm = confusion_matrix(y_test, (p_test >= 0.5).astype(int), labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, int(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(rc.CLASS_NAMES)
    ax.set_yticks([0, 1]); ax.set_yticklabels(rc.CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{name} - RSNA test (thr 0.5)")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"{name}_confusion.png"), dpi=150); plt.close()

    fpr, tpr, _ = roc_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot(fpr, tpr, label=f"AUC = {res['auc']:.3f}"); ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(f"{name} - RSNA test ROC"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"{name}_roc.png"), dpi=150); plt.close()
    return res


def plot_history(h1, h2, name, out_dir):
    if not h1:
        return
    h2 = h2 or {k: [] for k in h1}
    acc = h1["accuracy"] + h2.get("accuracy", [])
    vacc = h1["val_accuracy"] + h2.get("val_accuracy", [])
    loss = h1["loss"] + h2.get("loss", [])
    vloss = h1["val_loss"] + h2.get("val_loss", [])
    split = len(h1["loss"]) - 0.5
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(acc, label="Train"); ax[0].plot(vacc, label="Val")
    ax[1].plot(loss, label="Train"); ax[1].plot(vloss, label="Val")
    for a, t in zip(ax, ["Accuracy", "Loss"]):
        a.axvline(split, color="gray", ls="--", label="Fine-tune start")
        a.set_title(f"{name} - {t}"); a.set_xlabel("epoch"); a.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"{name}_history.png"), dpi=150); plt.close()


def write_summary(out_dir):
    rows = []
    for n in ARCHS:
        p = os.path.join(out_dir, f"{n}_metrics.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        a, ci = r["at_0.5"], r["ci95_at_0.5"]
        sg = r["specificity_by_negative_group"]
        rows.append({
            "Model": n, "N_test": r["n_test"],
            "AUC": round(r["auc"], 4), "AUC 95% CI": f"{ci['auc'][0]:.3f}-{ci['auc'][1]:.3f}",
            "AP": round(r["ap"], 4),
            "Accuracy@0.5": round(a["acc"], 4), "Sensitivity@0.5": round(a["sens"], 4),
            "Specificity@0.5": round(a["spec"], 4), "F1@0.5": round(a["f1"], 4),
            "Spec (Normal)": round(sg.get("Normal", {}).get("specificity_at_0.5", float("nan")), 4),
            "Spec (Not Normal)": round(sg.get("No Lung Opacity / Not Normal", {}).get("specificity_at_0.5", float("nan")), 4),
            "Sens@valYouden": round(r["at_val_youden"]["sens"], 4),
            "Spec@valYouden": round(r["at_val_youden"]["spec"], 4),
        })
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out_dir, "rsna_classification_summary.csv"), index=False)
        print("\n" + "=" * 100 + "\n  RSNA TEST-SET SUMMARY\n" + "=" * 100)
        print(df.to_string(index=False))


def continue_phase2(name, images, train_df, val_df, class_weight, args, out_dir, final_path):
    """Continue fine-tuning a finished model (same loss, class weights, augmentation, BN frozen,
    early stopping on val_auc). Keeps a backup of the model and metrics before continuation."""
    import shutil
    marker = os.path.join(out_dir, f"{name}_continued.json")
    model = tf.keras.models.load_model(final_path)
    if os.path.exists(marker):
        print(f"  already continued ({marker}) -> using the existing final model")
        return model
    backup = os.path.join(out_dir, f"{name}_final_before_continue.keras")
    if not os.path.exists(backup):
        shutil.copy(final_path, backup)
    old_metrics = os.path.join(out_dir, f"{name}_metrics.json")
    keep_metrics = os.path.join(out_dir, f"{name}_metrics_before_continue.json")
    if os.path.exists(old_metrics) and not os.path.exists(keep_metrics):
        shutil.copy(old_metrics, keep_metrics)

    train_ds = make_dataset(images, train_df, name, args.batch, True, class_weight, args.seed,
                            preprocess=args.preprocess)
    val_ds = make_dataset(images, val_df, name, args.batch, False, preprocess=args.preprocess)
    print(f"  CONTINUING phase 2 for up to {args.continue_phase2} more epochs")
    prepare_finetune(model)
    h = run_phase(model, train_ds, val_ds, args.continue_phase2, args.lr / 10, "phase2b", name, args, out_dir)
    model.save(final_path)
    with open(marker, "w") as f:
        json.dump({"epochs_run": len(h["loss"]), "val_auc_per_epoch": [float(v) for v in h["val_auc"]],
                   "best_val_auc": float(max(h["val_auc"]))}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(h["accuracy"], label="Train"); ax[0].plot(h["val_accuracy"], label="Val")
    ax[1].plot(h["loss"], label="Train"); ax[1].plot(h["val_loss"], label="Val")
    for a, ttl in zip(ax, ["Accuracy", "Loss"]):
        a.set_title(f"{name} - {ttl} (continued phase 2)"); a.set_xlabel("epoch"); a.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"{name}_history_continued.png"), dpi=150); plt.close()
    return model


# ─────────────────────────────────────────────
# main
# ─────────────────────────────────────────────
def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    print(f"TensorFlow {tf.__version__} | output dir: {args.out} | mode: "
          f"{'SMOKE' if args.smoke else 'PILOT' if args.pilot else 'FULL'} | preprocess: {args.preprocess}")

    index = rc.load_index()
    images = rc.load_images()

    train_df = index[index["split"] == "train"]
    val_df = index[index["split"] == "val"]
    test_df = index[index["split"] == "test"]
    if args.smoke:
        train_df = stratified_subsample(train_df, n=32, seed=args.seed)
        val_df = stratified_subsample(val_df, n=16, seed=args.seed)
        test_df = stratified_subsample(test_df, n=16, seed=args.seed)
    else:
        if args.train_fraction < 1.0:
            train_df = stratified_subsample(train_df, frac=args.train_fraction, seed=args.seed)
    train_df, val_df, test_df = [d.reset_index(drop=True) for d in (train_df, val_df, test_df)]
    print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | "
          f"train prevalence {train_df['label'].mean():.3f}")

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_df["label"].to_numpy())
    class_weight = {0: float(cw[0]), 1: float(cw[1])}
    print(f"class weights: {class_weight}")

    for name in args.models:
        print("\n" + "#" * 78 + f"\n  {name}\n" + "#" * 78)
        tf.keras.utils.set_random_seed(args.seed)
        final_path = os.path.join(args.out, f"{name}_final.keras")
        phase1_path = os.path.join(args.out, f"{name}_phase1_done.keras")
        h1 = h2 = None
        t_start = time.time()

        if args.continue_phase2 > 0 and os.path.exists(final_path) and not args.eval_only:
            model = continue_phase2(name, images, train_df, val_df, class_weight, args, args.out, final_path)
        elif args.eval_only or os.path.exists(final_path):
            print(f"  loading {final_path}")
            model = tf.keras.models.load_model(final_path)
        else:
            train_ds = make_dataset(images, train_df, name, args.batch, True, class_weight, args.seed,
                                    preprocess=args.preprocess)
            val_ds = make_dataset(images, val_df, name, args.batch, False, preprocess=args.preprocess)
            model = build_model(name, pretrained=not args.smoke)

            if os.path.exists(phase1_path):
                print(f"  phase 1 already done -> loading {phase1_path}")
                model = tf.keras.models.load_model(phase1_path)
            else:
                print("  PHASE 1: classification head only (backbone frozen)")
                h1 = run_phase(model, train_ds, val_ds, args.epochs1, args.lr, "phase1", name, args, args.out)
                model.save(phase1_path)

            print("  PHASE 2: fine-tuning")
            prepare_finetune(model)
            h2 = run_phase(model, train_ds, val_ds, args.epochs2, args.lr / 10, "phase2", name, args, args.out)
            model.save(final_path)
            print(f"  saved {final_path}")
            plot_history(h1, h2, name, args.out)

        res = evaluate(model, images, val_df, test_df, name, args, args.out)
        a = res["at_0.5"]
        print(f"\n  {name}: test AUC {res['auc']:.4f} | acc {a['acc']:.4f} | sens {a['sens']:.4f} | "
              f"spec {a['spec']:.4f} | spec(Normal) "
              f"{res['specificity_by_negative_group'].get('Normal', {}).get('specificity_at_0.5', float('nan')):.3f}")

        with open(os.path.join(args.out, f"{name}_config.json"), "w") as f:
            json.dump({"args": vars(args), "tf_version": tf.__version__,
                       "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
                       "class_weight": class_weight,
                       "train_minutes": round((time.time() - t_start) / 60, 1)}, f, indent=2)
        tf.keras.backend.clear_session()

    write_summary(args.out)


if __name__ == "__main__":
    main()
