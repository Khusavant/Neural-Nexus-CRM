"""
evaluate.py
-----------
Loads the trained best_model.pt and the held-out test split saved by
train.py, then computes the full evaluation suite:

    Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix,
    and a full sklearn classification_report.

The text report is written to outputs/classification_report.txt so it can be
reviewed without re-running training or opening a notebook.

Usage:
    python evaluate.py
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from model import ChurnMLP, get_device

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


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
    test_data = torch.load(test_data_path)
    X_test, y_test = test_data["X_test"], test_data["y_test"]

    # ---------------------- Load best model ---------------------- #
    checkpoint = torch.load(args.model_path, map_location=device)
    input_dim = checkpoint["input_dim"]

    model = ChurnMLP(input_dim).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded model from '{args.model_path}' "
          f"(trained to epoch {checkpoint.get('epoch', '?')}, "
          f"val_loss={checkpoint.get('val_loss', float('nan')):.4f})")

    # ---------------------- Predict on test set ---------------------- #
    with torch.no_grad():
        logits = model(X_test.to(device))
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
    y_true = y_test.numpy().flatten()
    y_pred = (probs >= 0.5).astype(int)

    # ---------------------- Metrics ---------------------- #
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, probs)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["No Churn", "Churn"])

    lines = []
    lines.append("=" * 60)
    lines.append("CUSTOMER CHURN — BASELINE MLP — TEST SET EVALUATION")
    lines.append("=" * 60)
    lines.append(f"Model checkpoint : {args.model_path}")
    lines.append(f"Test set size    : {len(y_true)}")
    lines.append("")
    lines.append(f"Accuracy  : {acc:.4f}")
    lines.append(f"Precision : {prec:.4f}")
    lines.append(f"Recall    : {rec:.4f}")
    lines.append(f"F1 Score  : {f1:.4f}")
    lines.append(f"ROC-AUC   : {auc:.4f}")
    lines.append("")
    lines.append("Confusion Matrix")
    lines.append("                 Predicted No   Predicted Yes")
    lines.append(f"Actual No        {cm[0][0]:<14}{cm[0][1]:<14}")
    lines.append(f"Actual Yes       {cm[1][0]:<14}{cm[1][1]:<14}")
    lines.append("")
    lines.append("Classification Report")
    lines.append(report)

    report_text = "\n".join(lines)
    print(report_text)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / "classification_report.txt"
    out_path.write_text(report_text)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the trained Churn MLP on the test set.")
    parser.add_argument("--model_path", type=str, default=str(MODELS_DIR / "best_model.pt"))
    parser.add_argument("--test_data", type=str, default=str(MODELS_DIR / "test_data.pt"))
    args = parser.parse_args()
    main(args)
