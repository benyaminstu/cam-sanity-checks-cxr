"""
=============================================================
 RSNA step 1 - prepare the dataset for in-domain training/evaluation
 =============================================================
 Task definition (binary, matches the RSNA challenge's own Target):
     label 1 = "Lung Opacity"  (radiologist drew >=1 bounding box)
     label 0 = everything else = "Normal" + "No Lung Opacity / Not Normal"
 Keeping the "Not Normal" negatives is deliberate: they are abnormal chest
 X-rays WITHOUT pneumonia-type opacity, i.e. the realistic hard negatives.
 Specificity is later reported separately for the two negative groups.

 Split: stratified by the 3-way class, 70% / 15% / 15% (train / val / test),
 fixed seed. One image per patientId in this dataset, so the split is
 per-image = per-patientId. (Patient identity cannot be verified beyond the
 patientId itself, a limitation noted in the paper.)

 Output (rsna_data/): rsna_224.npy (uint8, N x 224 x 224) and rsna_index.csv.
 Runtime: roughly 15-25 minutes for 26,684 DICOMs (parallel).
=============================================================
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

import rsna_common as rc

SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.15


def _read_one(path):
    """Worker: returns (img224 or None, orig_h, orig_w). Never raises."""
    try:
        img, (h, w) = rc.read_dicom_224(path)
        return img, h, w
    except Exception:
        return None, 0, 0


def build_table():
    lab = pd.read_csv(rc.LABELS_CSV)
    per_patient = lab.groupby("patientId")["Target"].max().rename("label").reset_index()

    info = pd.read_csv(rc.CLASSINFO_CSV).drop_duplicates("patientId")
    info = info.rename(columns={"class": "class3"})[["patientId", "class3"]]
    df = per_patient.merge(info, on="patientId", how="left")

    if df["class3"].isna().any():
        print(f"WARNING: {int(df['class3'].isna().sum())} patients lack class info; "
              f"labelling them by Target only.")
        df["class3"] = df["class3"].fillna(df["label"].map({1: "Lung Opacity", 0: "Normal"}))

    # consistency check: Lung Opacity <=> label 1
    bad = df[(df["class3"] == "Lung Opacity") != (df["label"] == 1)]
    if len(bad):
        print(f"WARNING: {len(bad)} patients where class3 and Target disagree (kept Target).")
    return df.sort_values("patientId").reset_index(drop=True)


def add_split(df):
    idx = np.arange(len(df))
    trainval, test = train_test_split(idx, test_size=TEST_FRAC, random_state=SEED,
                                      stratify=df["class3"])
    rel_val = VAL_FRAC / (1 - TEST_FRAC)
    train, val = train_test_split(trainval, test_size=rel_val, random_state=SEED,
                                  stratify=df.loc[trainval, "class3"])
    split = np.empty(len(df), dtype=object)
    split[train], split[val], split[test] = "train", "val", "test"
    df["split"] = split
    return df


def main():
    os.makedirs(rc.WORK_DIR, exist_ok=True)
    df = add_split(build_table())
    n = len(df)
    print(f"{n} patients | prevalence of Lung Opacity: {df['label'].mean():.3f}")

    paths = [os.path.join(rc.IMG_DIR, f"{pid}.dcm") for pid in df["patientId"]]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print(f"ERROR: {len(missing)} DICOM files missing, e.g. {missing[0]}. "
              f"Check IMG_DIR in rsna_common.py.")
        sys.exit(1)

    arr = np.lib.format.open_memmap(rc.NPY_PATH, mode="w+", dtype=np.uint8,
                                    shape=(n, rc.IMG_SIZE[0], rc.IMG_SIZE[1]))
    orig_h = np.zeros(n, dtype=np.int32)
    orig_w = np.zeros(n, dtype=np.int32)
    ok = np.zeros(n, dtype=bool)

    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"Converting DICOMs with {workers} worker processes ...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (img, h, w) in enumerate(tqdm(ex.map(_read_one, paths, chunksize=32), total=n)):
            if img is not None:
                arr[i] = img
                orig_h[i], orig_w[i], ok[i] = h, w, True
    arr.flush()

    df["orig_h"], df["orig_w"], df["ok"] = orig_h, orig_w, ok
    n_bad = int((~ok).sum())
    if n_bad:
        print(f"WARNING: {n_bad} DICOMs could not be read; they are marked ok=False and "
              f"are EXCLUDED from all splits.")
        df = df[df["ok"]].copy()
    df.insert(0, "row", np.where(ok)[0] if n_bad else np.arange(n))
    df.drop(columns=["ok"]).to_csv(rc.INDEX_CSV, index=False)

    print("\n" + "=" * 60)
    print("  SPLIT SUMMARY")
    print("=" * 60)
    print(pd.crosstab(df["split"], df["class3"], margins=True).to_string())
    print("\nPrevalence of label 1 per split:")
    print(df.groupby("split")["label"].mean().round(4).to_string())
    print(f"\nSaved: {rc.NPY_PATH}  ({os.path.getsize(rc.NPY_PATH) / 1e9:.2f} GB)")
    print(f"Saved: {rc.INDEX_CSV}")
    print("Next: python rsna_02_train.py --smoke   (quick pipeline test)")


if __name__ == "__main__":
    main()
