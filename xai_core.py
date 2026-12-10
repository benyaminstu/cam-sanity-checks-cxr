"""
=============================================================
 xai_core.py - shared implementation of the three CAM methods
 =============================================================
 Every script imports the heatmaps, the Insertion/Deletion curves and the
 randomized output head from here, so all analyses use one implementation.

 Target layer: the network's final post-activation 7x7 feature map
     ResNet50:       conv5_block3_out   (7x7x2048, after the residual add + ReLU)
     DenseNet121:    relu               (7x7x1024, after the final BN + ReLU)
     EfficientNetB0: top_activation     (7x7x1280, after the final BN + Swish)

 Gradients are taken with respect to the pre-sigmoid LOGIT, not the sigmoid
 probability (which saturates for confident predictions). For the explained
 class PNEUMONIA the score is +logit, for NORMAL it is -logit. The RSNA scripts
 always explain PNEUMONIA.

 Grad-CAM        Selvaraju et al. 2017: channel weights = mean gradient.
 Grad-CAM++      Chattopadhay et al. 2018: standard closed-form alpha weights,
                 computed on the logit gradients.
 Score-CAM       Wang et al. 2020: (a) deterministic selection of the top-k
                 channels by maximum activation, (b) each masked image scored
                 relative to an all-black baseline image, (c) softmax over the
                 selected channels' scores as weights.

 Insertion / Deletion (Petsiuk et al. 2018): curves are computed from the
 heatmap passed in, in the probability of the explained class, and can be
 compared with any other pixel ordering (random, centre-first, prior).

 randomized_head_model(): the same backbone with a freshly initialized output
 head, for the model-randomization sanity check (Adebayo et al. 2018).
=============================================================
"""

import gc
import os
import numpy as np
import tensorflow as tf
import cv2

IMG_SIZE = (224, 224)

# Number of images pushed through the model per call. Calling the model once
# per image (~100 Score-CAM calls + ~200 Insertion/Deletion calls per heatmap)
# leaks memory in eager mode over a multi-hour run and can crash oneDNN with
# "could not create a memory object". Batching cuts the number of calls ~30x;
# results are mathematically identical (inference mode: no dropout, BatchNorm
# uses moving statistics).
# Peak RAM grows ~150 MB per image in the batch for ResNet50 (measured), so the
# default is deliberately conservative. Raise it on machines with lots of RAM, e.g.
#   export XAI_BATCH=16          (Linux/macOS)
#   $env:XAI_BATCH = 16          (Windows PowerShell)
BATCH_SIZE = int(os.environ.get("XAI_BATCH", 8))

_trapz = getattr(np, "trapezoid", None) or np.trapz


def _run_logits(logit_model, batch_np, batch_size=BATCH_SIZE):
    """batch_np: (N,H,W,3) already-preprocessed array -> (N,) logits, run in chunks."""
    outs = []
    for s in range(0, len(batch_np), batch_size):
        chunk = tf.constant(batch_np[s:s + batch_size], dtype=tf.float32)
        outs.append(logit_model(chunk, training=False).numpy()[:, 0])
    return np.concatenate(outs) if outs else np.zeros(0, dtype=np.float32)


def _score_frames(logit_model, frame_iter, model_name, explain_class, batch_size=BATCH_SIZE):
    """Consumes an iterator of raw [0,1] frames (H,W,3), batches them through
    the model, returns the explained-class score per frame (in order)."""
    scores, buf = [], []

    def flush():
        if not buf:
            return
        arr = preprocess_for_model(np.stack(buf).astype(np.float32), model_name)
        logits = _run_logits(logit_model, np.asarray(arr), batch_size)
        scores.extend((logits if explain_class == "PNEUMONIA" else -logits).tolist())
        buf.clear()

    for frame in frame_iter:
        buf.append(frame)
        if len(buf) >= batch_size:
            flush()
    flush()
    return np.array(scores)

TARGET_LAYERS = {
    "ResNet50":       "conv5_block3_out",
    "DenseNet121":    "relu",
    "EfficientNetB0": "top_activation",
}

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]  # index 0 / 1


# ─────────────────────────────────────────────
# Preprocessing (must match rsna_common.to_model_input)
# ─────────────────────────────────────────────
# "standard": each architecture's own ImageNet preprocessing (the models of the paper)
# "legacy"  : ResNet50/DenseNet121 inputs simply divided by 255 (optional; not used in the paper)
# The RSNA scripts read the mode from <Model>_config.json and set xc.PREPROCESS_MODE themselves
# (or set the environment variable XAI_PREPROCESS=standard).
PREPROCESS_MODE = os.environ.get("XAI_PREPROCESS", "legacy")


def preprocess_for_model(raw_img_01, model_name):
    """raw_img_01: float32 [0,1] HxWx3 array (or batched). Returns the model's input."""
    if PREPROCESS_MODE == "standard":
        x = raw_img_01 * 255.0                      # new array - keras preprocess_input may work in place
        if model_name == "ResNet50":
            return tf.keras.applications.resnet50.preprocess_input(x)
        if model_name == "DenseNet121":
            return tf.keras.applications.densenet.preprocess_input(x)
        return tf.keras.applications.efficientnet.preprocess_input(x)
    if model_name == "EfficientNetB0":
        x = raw_img_01 * 255.0
        return tf.keras.applications.efficientnet.preprocess_input(x)
    return raw_img_01


# ─────────────────────────────────────────────
# Logit model (shares weights with the trained sigmoid head)
# ─────────────────────────────────────────────
def build_logit_model(model):
    """Given a trained model ending in Dense(1, activation='sigmoid'),
    build a parallel model ending in Dense(1, activation=None) with
    IDENTICAL weights, so gradients can be taken w.r.t. the logit."""
    last = model.layers[-1]
    assert isinstance(last, tf.keras.layers.Dense) and last.units == 1, (
        f"Expected final layer to be Dense(1, ...), got {last}")

    x = model.layers[-2].output  # input to the final Dense layer
    logit_layer = tf.keras.layers.Dense(1, activation=None, name="logit_head")
    logit_out = logit_layer(x)
    logit_model = tf.keras.Model(model.input, logit_out)
    logit_layer.set_weights(last.get_weights())
    return logit_model


def target_score(logit, explain_class):
    """logit: (batch, 1) tensor. explain_class: 'PNEUMONIA' or 'NORMAL'.
    Returns the scalar score Grad-CAM/Grad-CAM++ should maximize."""
    if explain_class == "PNEUMONIA":
        return logit[:, 0]
    return -logit[:, 0]


def predicted_class(sigmoid_model, img_tensor):
    """Use the ORIGINAL sigmoid model to get the predicted class (this
    avoids needing to reconcile logit-model vs sigmoid-model numerics
    for the classification decision itself - only the CAM computation
    uses the logit model)."""
    prob = float(sigmoid_model(img_tensor, training=False).numpy()[0, 0])
    return "PNEUMONIA" if prob >= 0.5 else "NORMAL", prob


# ─────────────────────────────────────────────
# Target layer + feature extraction helpers
# ─────────────────────────────────────────────
def get_target_layer_name(model_name):
    return TARGET_LAYERS[model_name]


def get_grad_model(logit_model, model_name):
    """Two-output model: [target_layer activations, logit]."""
    target_name = TARGET_LAYERS[model_name]
    return tf.keras.Model(
        inputs=logit_model.input,
        outputs=[logit_model.get_layer(target_name).output, logit_model.output],
    )


def get_feat_model(logit_model, model_name):
    """Single-output model: just the target layer activations (for Score-CAM,
    which needs raw feature maps without computing gradients)."""
    target_name = TARGET_LAYERS[model_name]
    return tf.keras.Model(
        inputs=logit_model.input,
        outputs=logit_model.get_layer(target_name).output,
    )


# ─────────────────────────────────────────────
# Grad-CAM (on the logit of the explained class)
# ─────────────────────────────────────────────
def grad_cam(grad_model, img_tensor, explain_class):
    with tf.GradientTape() as tape:
        conv_out, logit = grad_model(img_tensor)
        score = target_score(logit, explain_class)
    grads = tape.gradient(score, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_out[0]
    cam = conv_out @ pooled[..., tf.newaxis]
    cam = tf.squeeze(cam)
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


# ─────────────────────────────────────────────
# Grad-CAM++ (standard closed form, on the logit)
# ─────────────────────────────────────────────
def grad_cam_plus_plus(grad_model, img_tensor, explain_class):
    with tf.GradientTape() as tape:
        conv_out, logit = grad_model(img_tensor)
        score = target_score(logit, explain_class)
    g = tape.gradient(score, conv_out)[0]      # (7,7,C) first-order grad
    A = conv_out[0]                            # (7,7,C) activations

    g2 = g ** 2
    g3 = g ** 3
    global_sum = tf.reduce_sum(A, axis=(0, 1), keepdims=True)  # (1,1,C)
    denom = 2.0 * g2 + global_sum * g3
    denom = tf.where(denom != 0.0, denom, tf.ones_like(denom))
    alpha = g2 / denom

    weights = tf.reduce_sum(alpha * tf.nn.relu(g), axis=(0, 1))  # (C,)
    cam = tf.nn.relu(tf.reduce_sum(A * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


# ─────────────────────────────────────────────
# Score-CAM (deterministic top-k, baseline-subtracted, softmax)
# ─────────────────────────────────────────────
def score_cam(feat_model, logit_model, raw_img_01, model_name, explain_class,
              max_channels=64):
    """raw_img_01: float32 [0,1] HxWx3, UNBATCHED."""
    img_tensor = tf.cast(preprocess_for_model(raw_img_01[np.newaxis], model_name), tf.float32)
    A = feat_model(img_tensor)[0].numpy()   # (7,7,C)
    H, W, C = A.shape

    # Deterministic channel budget: top-k by max activation (not random)
    max_per_channel = A.reshape(-1, C).max(axis=0)
    order = np.argsort(max_per_channel)[::-1]
    k = min(max_channels, C)
    idxs = order[:k]

    # Baseline score: an all-black (fully masked) image
    black = np.zeros_like(raw_img_01)
    black_in = np.asarray(preprocess_for_model(black[np.newaxis].astype(np.float32), model_name))
    base_logit = _run_logits(logit_model, black_in)[0]
    base_score = float(base_logit) if explain_class == "PNEUMONIA" else float(-base_logit)

    valid_idxs, masks = [], []
    for i in idxs:
        act = A[:, :, i]
        mn, mx = act.min(), act.max()
        if mx - mn < 1e-8:
            continue   # flat channel: carries no spatial information, so it is skipped
        masks.append(cv2.resize((act - mn) / (mx - mn), (IMG_SIZE[1], IMG_SIZE[0])))
        valid_idxs.append(i)

    if not valid_idxs:
        # Every inspected channel was flat: return an all-zero heatmap
        # (reported through n_valid = 0 in the diagnostics).
        return np.zeros((H, W), dtype=np.float32), {"n_valid": 0, "n_checked": k}

    def frames():
        for m in masks:
            yield raw_img_01 * m[:, :, np.newaxis]

    raw_scores = _score_frames(logit_model, frames(), model_name, explain_class)
    scores = raw_scores - base_score   # increase over baseline

    weights = np.exp(scores - scores.max())
    weights = weights / weights.sum()   # softmax over channels

    cam = np.zeros((H, W), dtype=np.float32)
    for w, i in zip(weights, valid_idxs):
        cam += w * A[:, :, i]
    cam = np.maximum(cam, 0)
    if cam.max() > 1e-8:
        cam = cam / cam.max()

    diag = {"n_valid": len(valid_idxs), "n_checked": k,
            "score_min": float(scores.min()), "score_max": float(scores.max())}
    return cam, diag


# ─────────────────────────────────────────────
# Convenience: compute all three heatmaps for one image/model
# ─────────────────────────────────────────────
def compute_all_heatmaps(model, model_name, raw_img_01, score_cam_channels=64):
    """Returns dict {method: heatmap}, plus predicted class/prob and
    Score-CAM diagnostics, for one unbatched [0,1] image."""
    img_tensor = tf.cast(preprocess_for_model(raw_img_01[np.newaxis], model_name), tf.float32)
    cls, prob = predicted_class(model, img_tensor)

    logit_model = build_logit_model(model)
    grad_model = get_grad_model(logit_model, model_name)
    feat_model = get_feat_model(logit_model, model_name)

    hm_gc = grad_cam(grad_model, img_tensor, cls)
    hm_gcpp = grad_cam_plus_plus(grad_model, img_tensor, cls)
    hm_sc, sc_diag = score_cam(feat_model, logit_model, raw_img_01, model_name, cls,
                                max_channels=score_cam_channels)

    return {
        "predicted_class": cls, "predicted_prob": prob,
        "Grad-CAM": hm_gc, "Grad-CAM++": hm_gcpp, "Score-CAM": hm_sc,
        "score_cam_diagnostics": sc_diag,
    }


# ─────────────────────────────────────────────
# Insertion / Deletion (from the heatmap passed in, compared with
#        other pixel orderings)
# ─────────────────────────────────────────────
GAUSSIAN_BLUR_KERNEL = (51, 51)   # blur used as the 'removed' state of a pixel
N_STEPS = 50                       # default number of reveal/removal steps (rsna_04 uses --steps 25)

# "prob" : score = probability of the EXPLAINED class (standard Petsiuk et al. definition; AUC is bounded
#          in [0,1] and has no unstable division) - DEFAULT
# "logit": explained-class logit divided by the full-image logit (optional). Unstable when the
#          full-image logit is close to 0 (borderline predictions), so it is not used.
SCORE_SPACE = "prob"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _full_score_norm(logit_model, raw_img_01, model_name, explain_class):
    full_in = np.asarray(preprocess_for_model(raw_img_01[np.newaxis].astype(np.float32), model_name))
    full_logit = float(_run_logits(logit_model, full_in)[0])
    full_score = full_logit if explain_class == "PNEUMONIA" else -full_logit
    # Guard against near-zero normalization denominator
    return full_score if abs(full_score) > 1e-3 else (1e-3 if full_score >= 0 else -1e-3)


def _finish_curve(raw_scores, logit_model, raw_img_01, model_name, explain_class, space):
    """raw_scores = explained-class logit per frame -> curve in the chosen score space."""
    if space == "prob":
        return _sigmoid(raw_scores)
    return raw_scores / _full_score_norm(logit_model, raw_img_01, model_name, explain_class)


def _step_curve(logit_model, raw_img_01, model_name, explain_class,
                 order_desc, replace_with, n_steps=N_STEPS, space=None):
    """Insertion-style curve: start from `replace_with` (blurred image) and reveal original
    pixels most-important-first. Returns n_steps+1 values."""
    space = space or SCORE_SPACE
    H, W = raw_img_01.shape[:2]
    total_px = H * W
    step_size = max(1, total_px // n_steps)

    def frames():
        canvas = replace_with.copy()
        flat_img = raw_img_01.reshape(total_px, -1)
        flat_canvas = canvas.reshape(total_px, -1)
        for step in range(n_steps + 1):
            n_reveal = min(step * step_size, total_px)
            idx = order_desc[:n_reveal]
            flat_canvas[idx] = flat_img[idx]
            yield flat_canvas.reshape(H, W, -1).copy()

    raw = _score_frames(logit_model, frames(), model_name, explain_class)
    return _finish_curve(raw, logit_model, raw_img_01, model_name, explain_class, space)


def _deletion_curve(logit_model, raw_img_01, blurred_img, model_name, explain_class,
                     order_desc, n_steps=N_STEPS, space=None):
    """Start from the ORIGINAL image and replace pixels with the BLURRED version,
    most-important-first. A faithful explanation makes the score fall quickly."""
    space = space or SCORE_SPACE
    H, W = raw_img_01.shape[:2]
    total_px = H * W
    step_size = max(1, total_px // n_steps)

    def frames():
        canvas = raw_img_01.copy()
        flat_canvas = canvas.reshape(total_px, -1)
        flat_blur = blurred_img.reshape(total_px, -1)
        for step in range(n_steps + 1):
            n_remove = min(step * step_size, total_px)
            idx = order_desc[:n_remove]
            flat_canvas[idx] = flat_blur[idx]
            yield flat_canvas.reshape(H, W, -1).copy()

    raw = _score_frames(logit_model, frames(), model_name, explain_class)
    return _finish_curve(raw, logit_model, raw_img_01, model_name, explain_class, space)


# ---------- pixel orderings (most important first) ----------
def heatmap_order(hm, size=IMG_SIZE):
    """Heatmap (any size) -> flat pixel indices of the 224x224 image, most important first."""
    flat = cv2.resize(np.asarray(hm, dtype=np.float32), (size[1], size[0])).flatten()
    return np.argsort(-flat, kind="stable")


def center_order(size=IMG_SIZE):
    """Static baseline: pixels closest to the image centre first."""
    yy, xx = np.mgrid[0:size[0], 0:size[1]]
    dist = np.sqrt((yy - (size[0] - 1) / 2.0) ** 2 + (xx - (size[1] - 1) / 2.0) ** 2)
    return np.argsort(dist.flatten(), kind="stable")


def fidelity_for_orders(logit_model, raw_img_01, model_name, explain_class, orders,
                         n_steps=N_STEPS, blur_kernel=GAUSSIAN_BLUR_KERNEL, space=None):
    """Insertion/Deletion AUC for several pixel orderings of ONE image (heatmaps and baselines alike).
    orders: dict name -> flat index array (most important first).
    Returns dict name -> (insertion_auc, deletion_auc) plus 'p_start' (all-blurred image) and
    'p_full' (original image), in the chosen score space."""
    blurred = cv2.GaussianBlur(raw_img_01, blur_kernel, 0)
    out, p_start, p_full = {}, None, None
    for name, order in orders.items():
        ins = _step_curve(logit_model, raw_img_01, model_name, explain_class, order,
                          blurred.copy(), n_steps, space)
        dele = _deletion_curve(logit_model, raw_img_01, blurred, model_name, explain_class,
                               order, n_steps, space)
        out[name] = (float(_trapz(ins, dx=1.0 / n_steps)), float(_trapz(dele, dx=1.0 / n_steps)))
        if p_start is None:
            p_start, p_full = float(ins[0]), float(dele[0])
    out["p_start"], out["p_full"] = p_start, p_full
    return out


def insertion_deletion(logit_model, raw_img_01, model_name, explain_class, heatmap,
                        n_steps=N_STEPS, blur_kernel=GAUSSIAN_BLUR_KERNEL, rng=None, space=None):
    """Single-heatmap convenience wrapper: one heatmap + a random-order baseline.
    The RSNA scripts use fidelity_for_orders directly."""
    H, W = raw_img_01.shape[:2]
    if rng is None:
        rng = np.random.RandomState(0)
    res = fidelity_for_orders(
        logit_model, raw_img_01, model_name, explain_class,
        {"map": heatmap_order(heatmap), "random": rng.permutation(H * W)},
        n_steps, blur_kernel, space)
    ins, dele = res["map"]
    r_ins, r_del = res["random"]
    return {
        "insertion_auc": ins, "deletion_auc": dele,
        "insertion_minus_deletion": ins - dele,
        "random_insertion_auc": r_ins, "random_deletion_auc": r_del,
        "beats_random_insertion": ins > r_ins,
        "beats_random_deletion": dele < r_del,
    }


# ---------- model-randomization sanity check ----------
def randomized_head_model(model, model_name, seed=0):
    """Same backbone (up to the CAM target layer, shared and untouched) with a FRESH, untrained
    classifier head (GAP -> BN -> Dense(256) -> Dropout -> Dense(1)). Used for the
    Adebayo et al. (2018) sanity check."""
    tf.keras.utils.set_random_seed(seed)
    feat = model.get_layer(TARGET_LAYERS[model_name]).output
    x = tf.keras.layers.GlobalAveragePooling2D()(feat)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs=model.input, outputs=out)
