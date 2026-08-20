"""
evaluate.py
-----------
Loads the trained best_model.pt and the held-out test split saved by
train.py, then computes the full evaluation suite -- at BOTH the default
0.50 threshold and the threshold tuned on the validation set (stored inside
the checkpoint's "config") -- so the two are never conflated.

The test set is used exactly once here, purely for reporting: no threshold
or model-selection decision is made using it.

Outputs:
    outputs/classification_report.txt   - default + tuned threshold report
    outputs/confusion_matrix.png
    outputs/roc_curve.png
    outputs/precision_recall_curve.png
    outputs/threshold_analysis.png      - precision/recall/F1/F2 vs threshold
                                           (computed on the VALIDATION set,
                                           reused here only for the plot;
                                           see NOTE below)

Usage:
    python evaluate.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from model import ChurnMLP, ChurnMLPImproved, Preprocessor, TARGET_COL, get_device
from metrics_utils import metrics_at_threshold, threshold_sweep

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def load_model(checkpoint, device):
    input_dim = checkpoint["input_dim"]
    arch = checkpoint.get("architecture", "ChurnMLP")
    cfg = checkpoint.get("config", {})
    if arch == "ChurnMLPImproved":
        hidden = tuple(cfg.get("hidden_layers", (64, 32)))
        dropout = cfg.get("dropout", 0.3)
        model = ChurnMLPImproved(input_dim, hidden_dims=hidden, dropout=dropout)
    else:
        model = ChurnMLP(input_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def full_report(y_true, y_pred, label):
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["No Churn", "Churn"])
    lines = [
        f"--- {label} ---",
        f"Accuracy  : {accuracy_score(y_true, y_pred):.4f}",
        f"Precision : {precision_score(y_true, y_pred, zero_division=0):.4f}",
        f"Recall    : {recall_score(y_true, y_pred, zero_division=0):.4f}",
        f"F1 Score  : {f1_score(y_true, y_pred, zero_division=0):.4f}",
        f"F2 Score  : {fbeta_score(y_true, y_pred, beta=2, zero_division=0):.4f}",
        "",
        "Confusion Matrix",
        "                 Predicted No   Predicted Yes",
        f"Actual No        {cm[0][0]:<14}{cm[0][1]:<14}",
        f"Actual Yes       {cm[1][0]:<14}{cm[1][1]:<14}",
        "",
        "Classification Report",
        report,
    ]
    return "\n".join(lines), cm


def main(args):
    device = get_device()
    print(f"Using device: {device}")

    # ---------------------- Load test data ---------------------- #
    test_data_path = Path(args.test_data)
    if not test_data_path.exists():
        raise FileNotFoundError(
            f"Could not find '{test_data_path}'. Run train.py first — it saves "
            "the held-out test split so evaluate.py always scores on the exact "
            "same data the model never trained on."
        )
    test_data = torch.load(test_data_path, weights_only=False)
    X_test, y_test = test_data["X_test"], test_data["y_test"]

    # ---------------------- Load best model ---------------------- #
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model = load_model(checkpoint, device)
    cfg = checkpoint.get("config", {})
    tuned_threshold = cfg.get("threshold", 0.5)
    print(f"Loaded model from '{args.model_path}' "
          f"(architecture={checkpoint.get('architecture', 'ChurnMLP')}, "
          f"best epoch={checkpoint.get('epoch', '?')}, "
          f"val_loss={checkpoint.get('val_loss', float('nan')):.4f})")
    print(f"Tuned decision threshold stored in checkpoint: {tuned_threshold:.2f}")

    # ---------------------- Predict on test set (ONCE) ---------------------- #
    with torch.no_grad():
        logits = model(X_test.to(device))
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
    y_true = y_test.numpy().flatten().astype(int)

    auc = roc_auc_score(y_true, probs)
    pr_auc = average_precision_score(y_true, probs)

    # ---------------------- Default vs tuned threshold ---------------------- #
    y_pred_default = (probs >= 0.5).astype(int)
    y_pred_tuned = (probs >= tuned_threshold).astype(int)

    report_default, cm_default = full_report(y_true, y_pred_default, "DEFAULT THRESHOLD = 0.50")
    report_tuned, cm_tuned = full_report(y_true, y_pred_tuned, f"TUNED THRESHOLD = {tuned_threshold:.2f} (selected on validation set)")

    header = [
        "=" * 70,
        "CUSTOMER CHURN — MLP — TEST SET EVALUATION",
        "=" * 70,
        f"Model checkpoint : {args.model_path}",
        f"Test set size    : {len(y_true)}",
        f"ROC-AUC          : {auc:.4f}",
        f"PR-AUC (Avg Prec): {pr_auc:.4f}",
        "",
        "NOTE: the tuned threshold below was selected on the VALIDATION set during",
        "training (see train.py). It is applied here to the test set for reporting",
        "only -- no test-set information was used to choose it.",
        "",
    ]
    full_text = "\n".join(header) + "\n" + report_default + "\n\n" + report_tuned
    print(full_text)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "classification_report.txt").write_text(full_text)
    print(f"\nSaved -> {OUTPUTS_DIR / 'classification_report.txt'}")

    # ---------------------- Confusion matrix plot (tuned threshold) ---------------------- #
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm_tuned, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No Churn", "Churn"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No Churn", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (threshold={tuned_threshold:.2f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_tuned[i, j]), ha="center", va="center",
                     color="white" if cm_tuned[i, j] > cm_tuned.max() / 2 else "black")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()
    print(f"Saved -> {OUTPUTS_DIR / 'confusion_matrix.png'}")

    # ---------------------- ROC curve ---------------------- #
    fpr, tpr, _ = roc_curve(y_true, probs)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Test Set")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "roc_curve.png", dpi=150)
    plt.close()
    print(f"Saved -> {OUTPUTS_DIR / 'roc_curve.png'}")

    # ---------------------- Precision-Recall curve ---------------------- #
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, probs)
    plt.figure(figsize=(6, 6))
    plt.plot(rec_curve, prec_curve, label=f"PR-AUC (Avg Prec) = {pr_auc:.4f}")
    baseline = y_true.mean()
    plt.axhline(baseline, linestyle="--", color="gray", label=f"No-skill baseline ({baseline:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve — Test Set")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "precision_recall_curve.png", dpi=150)
    plt.close()
    print(f"Saved -> {OUTPUTS_DIR / 'precision_recall_curve.png'}")

    # ---------------------- Threshold analysis plot (test-set probs, reporting only) ---------------------- #
    # NOTE: this plot visualizes the precision/recall/F1/F2 tradeoff using the
    # TEST set's own probabilities purely for a clean, apples-to-apples visual
    # alongside the other test-set plots above -- the *threshold value itself*
    # was already fixed beforehand from the validation sweep in train.py, so
    # nothing here feeds back into model or threshold selection.
    sweep = threshold_sweep(y_true, probs)
    plt.figure(figsize=(8, 5.5))
    plt.plot(sweep["threshold"], sweep["precision"], label="Precision")
    plt.plot(sweep["threshold"], sweep["recall"], label="Recall")
    plt.plot(sweep["threshold"], sweep["f1"], label="F1")
    plt.plot(sweep["threshold"], sweep["f2"], label="F2")
    plt.axvline(tuned_threshold, color="black", linestyle="--", alpha=0.7,
                label=f"Selected threshold ({tuned_threshold:.2f})")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Analysis — Churn Class")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "threshold_analysis.png", dpi=150)
    plt.close()
    print(f"Saved -> {OUTPUTS_DIR / 'threshold_analysis.png'}")

    # ---------------------- Final summary ---------------------- #
    print("\n" + "=" * 70)
    print("FINAL TEST-SET SUMMARY (tuned threshold)")
    print("=" * 70)
    m = metrics_at_threshold(y_true, probs, tuned_threshold)
    print(f"Threshold : {tuned_threshold:.2f}")
    print(f"Accuracy  : {m['accuracy']:.4f}")
    print(f"Precision : {m['precision']:.4f}")
    print(f"Recall    : {m['recall']:.4f}")
    print(f"F1        : {m['f1']:.4f}")
    print(f"F2        : {m['f2']:.4f}")
    print(f"ROC-AUC   : {auc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the trained Churn MLP on the test set.")
    parser.add_argument("--model_path", type=str, default=str(MODELS_DIR / "best_model.pt"))
    parser.add_argument("--test_data", type=str, default=str(MODELS_DIR / "test_data.pt"))
    args = parser.parse_args()
    main(args)
