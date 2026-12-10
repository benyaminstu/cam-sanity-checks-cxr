"""
=============================================================
 rsna_common.py - shared RSNA utilities (single source of truth)
 =============================================================
 Training, evaluation and the later XAI evaluation must read every image
 EXACTLY the same way. This module is the only place that defines how a
 DICOM becomes a 224x224 model input, so the preprocessing cannot differ
 between stages.

 Layout produced by rsna_01_prepare_data.py:
     rsna_data/rsna_224.npy    uint8  (N, 224, 224)   grayscale, row i <-> index row i
     rsna_data/rsna_index.csv  row, patientId, label, class3, split, orig_h, orig_w
=============================================================
"""

import os
import numpy as np
import pandas as pd
import cv2

# ---- paths (edit RSNA_ROOT if your folder is named differently) ----
RSNA_ROOT     = "rsna-pneumonia-detection-challenge"
IMG_DIR       = os.path.join(RSNA_ROOT, "stage_2_train_images")
LABELS_CSV    = os.path.join(RSNA_ROOT, "stage_2_train_labels.csv")
CLASSINFO_CSV = os.path.join(RSNA_ROOT, "stage_2_detailed_class_info.csv")

WORK_DIR   = "rsna_data"
NPY_PATH   = os.path.join(WORK_DIR, "rsna_224.npy")
INDEX_CSV  = os.path.join(WORK_DIR, "rsna_index.csv")

IMG_SIZE = (224, 224)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]          # label 0 / 1  (1 = lung opacity)


def read_dicom_224(path):
    """DICOM -> (uint8 array (224,224), (orig_h, orig_w)).
    - MONOCHROME1 images are inverted so every image is 'bone = bright'.
    - Per-image min-max scaling to 0..255 .
    - cv2.INTER_AREA for the 1024 -> 224 downscale."""
    import pydicom
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    orig_h, orig_w = arr.shape[:2]
    rng = arr.max() - arr.min()
    arr = (arr - arr.min()) / (rng + 1e-8) * 255.0
    small = cv2.resize(arr.astype(np.uint8), (IMG_SIZE[1], IMG_SIZE[0]),
                       interpolation=cv2.INTER_AREA)
    return small, (int(orig_h), int(orig_w))


def load_index():
    if not os.path.exists(INDEX_CSV):
        raise FileNotFoundError(f"{INDEX_CSV} not found - run rsna_01_prepare_data.py first.")
    return pd.read_csv(INDEX_CSV)


def load_images():
    """Memory-mapped (N,224,224) uint8 array (does not load everything into RAM)."""
    return np.load(NPY_PATH, mmap_mode="r")


def load_boxes():
    """patientId -> list of (x, y, w, h) in ORIGINAL pixel coordinates (positives only)."""
    df = pd.read_csv(LABELS_CSV)
    pos = df[df["Target"] == 1]
    return {pid: list(zip(g["x"], g["y"], g["width"], g["height"]))
            for pid, g in pos.groupby("patientId")}


def build_box_mask(boxes, orig_size, target_size=IMG_SIZE):
    """Rasterize boxes (original coordinates) to a binary mask at target_size."""
    orig_h, orig_w = orig_size
    mask = np.zeros(target_size, dtype=np.uint8)
    sx, sy = target_size[1] / orig_w, target_size[0] / orig_h
    for (x, y, w, h) in boxes:
        mask[int(y * sy):int((y + h) * sy), int(x * sx):int((x + w) * sx)] = 1
    return mask


def to_model_input(img_uint8_gray, model_name, mode="standard"):
    """uint8 (...,224,224) -> float32 (...,224,224,3) exactly as the model was trained.
    mode "standard": each architecture's OWN ImageNet preprocessing (what its pretrained
                     weights and frozen BatchNorm statistics expect)
         ResNet50      keras resnet50.preprocess_input  (RGB->BGR, mean subtraction, 0..255)
         DenseNet121   keras densenet.preprocess_input  (/255, ImageNet mean/std)
         EfficientNetB0 keras efficientnet.preprocess_input (raw 0..255)
    mode "legacy":   ResNet50/DenseNet121 inputs simply divided by 255 (optional; not used in the paper)."""
    import tensorflow as tf
    x = np.asarray(img_uint8_gray, dtype=np.float32)
    x = np.repeat(x[..., np.newaxis], 3, axis=-1)          # new array: preprocess_input may work in place
    if mode == "legacy":
        if model_name == "EfficientNetB0":
            return np.asarray(tf.keras.applications.efficientnet.preprocess_input(x))
        return x / 255.0
    fn = {"ResNet50": tf.keras.applications.resnet50.preprocess_input,
          "DenseNet121": tf.keras.applications.densenet.preprocess_input,
          "EfficientNetB0": tf.keras.applications.efficientnet.preprocess_input}[model_name]
    return np.asarray(fn(x))


def train_box_prior(index, boxes):
    """Static baseline heatmap: the average ground-truth box mask of the TRAINING-split positives
    (224x224, scaled to max 1). Uses no test information and ignores the image content."""
    pos = index[(index["split"] == "train") & (index["label"] == 1)]
    acc = np.zeros(IMG_SIZE, dtype=np.float64)
    for _, r in pos.iterrows():
        acc += build_box_mask(boxes[r["patientId"]], (int(r["orig_h"]), int(r["orig_w"])))
    return (acc / max(acc.max(), 1e-8)).astype(np.float32)
