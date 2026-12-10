"""
=============================================================
 RSNA step 3 - are the classifiers really different? (paired tests)
 =============================================================
 All three models were evaluated on the SAME 4,003 test images, so the
 comparison must be PAIRED. Overlapping confidence intervals of two separate
 AUCs are NOT a valid test for that.

 Tests (all on the saved test predictions, takes seconds):
   - DeLong test for the difference of two correlated AUCs (Sun & Xu 2014 fast version)
   - Paired bootstrap of the AUC difference (95% CI + two-sided p)
   - Paired bootstrap of the Average Precision difference
 Bonferroni correction over the 3 model pairs.

 Reads : outputs_rsna_train/<Model>_test_predictions.csv
 Writes: outputs_rsna_train/rsna_model_comparison.csv
=============================================================
"""

import os
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

OUT_DIR = "outputs_rsna_train"
MODELS = ["ResNet50", "DenseNet121", "EfficientNetB0"]
N_BOOT = 5000
SEED = 0


# ---------------- DeLong (fast, Sun & Xu 2014) ----------------
def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1)
        i = j
    out = np.empty(n)
    out[order] = t + 1
    return out


def delong_two_models(y, p1, p2):
    """Returns (auc1, auc2, z, two-sided p) for H0: AUC1 == AUC2 (paired)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")                  # positives first
    preds = np.vstack([p1, p2])[:, order]
    m = int(y.sum())
    n = len(y) - m
    pos, neg = preds[:, :m], preds[:, m:]
    k = preds.shape[0]
    tx, ty, tz = np.zeros((k, m)), np.zeros((k, n)), np.zeros((k, m + n))
    for r in range(k):
        tx[r], ty[r], tz[r] = _midrank(pos[r]), _midrank(neg[r]), _midrank(preds[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 1e-18:                                   # identical score vectors -> no difference to test
        return float(aucs[0]), float(aucs[1]), 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(z), float(2 * stats.norm.sf(abs(z)))


# ---------------- paired bootstrap ----------------
def paired_bootstrap(y, p1, p2, metric, n_boot=N_BOOT, seed=SEED):
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(metric(y[i], p1[i]) - metric(y[i], p2[i]))
    diffs = np.array(diffs)
    ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return float(diffs.mean()), ci, p


def load_predictions():
    dfs = {}
    for m in MODELS:
        path = os.path.join(OUT_DIR, f"{m}_test_predictions.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found - train {m} first.")
        dfs[m] = pd.read_csv(path).set_index("patientId")
    base = dfs[MODELS[0]]
    for m in MODELS[1:]:                                     # the paired design REQUIRES identical images/labels
        assert dfs[m].index.equals(base.index), f"{m}: patient order differs from {MODELS[0]}"
        assert (dfs[m]["label"].values == base["label"].values).all(), f"{m}: labels differ"
    return base["label"].to_numpy(), {m: dfs[m]["prob"].to_numpy() for m in MODELS}


def plot_curves(y, probs):
    """Figure for the paper: ROC (a) and precision-recall (b) of the three models on the same test set."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    colors = {"ResNet50": "#4e79a7", "DenseNet121": "#f28e2b", "EfficientNetB0": "#59a14f"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for m in MODELS:
        auc = roc_auc_score(y, probs[m])
        ap = average_precision_score(y, probs[m])
        label_roc, label_pr = f"{m} (AUC {auc:.3f})", f"{m} (AP {ap:.3f})"
        jpath = os.path.join(OUT_DIR, f"{m}_metrics.json")
        if os.path.exists(jpath):
            ci = json.load(open(jpath))["ci95_at_0.5"]["auc"]
            label_roc = f"{m} (AUC {auc:.3f}, 95% CI {ci[0]:.3f}-{ci[1]:.3f})"
        fpr, tpr, _ = roc_curve(y, probs[m])
        prec, rec, _ = precision_recall_curve(y, probs[m])
        ax[0].plot(fpr, tpr, color=colors[m], label=label_roc)
        ax[1].plot(rec, prec, color=colors[m], label=label_pr)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].axhline(y.mean(), color="k", ls="--", lw=0.8, label=f"prevalence {y.mean():.3f}")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("(a) ROC")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("(b) Precision-recall")
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "upper right", fontsize=8); a.grid(alpha=0.25)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "rsna_roc_pr_comparison.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {path}")


def main():
    y, probs = load_predictions()
    print(f"{len(y)} paired test images, prevalence {y.mean():.3f}\n")
    for m in MODELS:
        print(f"  {m:15s} AUC {roc_auc_score(y, probs[m]):.4f} | AP {average_precision_score(y, probs[m]):.4f}")

    pairs = list(itertools.combinations(MODELS, 2))
    rows = []
    for a, b in pairs:
        auc_a, auc_b, z, p_delong = delong_two_models(y, probs[a], probs[b])
        d_auc, ci_auc, p_boot = paired_bootstrap(y, probs[a], probs[b], roc_auc_score)
        d_ap, ci_ap, p_ap = paired_bootstrap(y, probs[a], probs[b], average_precision_score)
        rows.append({
            "Model A": a, "Model B": b,
            "AUC A": round(auc_a, 4), "AUC B": round(auc_b, 4),
            "AUC diff (A-B)": round(auc_a - auc_b, 4),
            "AUC diff 95% CI (bootstrap)": f"{ci_auc[0]:+.4f} to {ci_auc[1]:+.4f}",
            "p DeLong": p_delong, "p DeLong (Bonferroni)": min(1.0, p_delong * len(pairs)),
            "p bootstrap (AUC)": p_boot,
            "AP diff (A-B)": round(d_ap, 4),
            "AP diff 95% CI": f"{ci_ap[0]:+.4f} to {ci_ap[1]:+.4f}",
            "p bootstrap (AP)": p_ap,
        })
    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "rsna_model_comparison.csv")
    df.to_csv(out_csv, index=False)

    print("\n" + "=" * 100 + "\n  PAIRED COMPARISONS (same 4,003 test images)\n" + "=" * 100)
    for r in rows:
        sig = "SIGNIFICANT" if r["p DeLong (Bonferroni)"] < 0.05 else "not significant"
        print(f"\n  {r['Model A']} vs {r['Model B']}")
        print(f"    AUC {r['AUC A']:.4f} vs {r['AUC B']:.4f}  (diff {r['AUC diff (A-B)']:+.4f}, 95% CI {r['AUC diff 95% CI (bootstrap)']})")
        print(f"    DeLong p = {r['p DeLong']:.4g}  (Bonferroni x{len(pairs)}: {r['p DeLong (Bonferroni)']:.4g})  -> {sig}")
        print(f"    bootstrap p (AUC) = {r['p bootstrap (AUC)']:.4g}")
        print(f"    AP diff {r['AP diff (A-B)']:+.4f} (95% CI {r['AP diff 95% CI']}), bootstrap p = {r['p bootstrap (AP)']:.4g}")
    print(f"\nSaved -> {out_csv}")
    plot_curves(y, probs)


if __name__ == "__main__":
    main()
