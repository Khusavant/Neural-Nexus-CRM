"""
predict.py
----------
Loads the trained model, the fitted preprocessor, and the tuned decision
threshold (stored inside best_model.pt's "config"), then scores new, raw
(unscaled, unencoded) customer records -- the same raw format as the
original CSV, minus the 'Churn' column.

Two separate, independently-configurable concepts are used:
  - classification threshold : the probability cutoff used to output a
                                CHURN / NO CHURN prediction. Tuned on the
                                validation set in train.py (maximizes F1)
                                and stored in the checkpoint. Overridable
                                with --threshold.
  - risk level                 : a business-facing banding of the raw
                                probability, independent of the
                                classification threshold, meant for
                                prioritizing retention outreach.
                                    < 0.30            -> Low
                                    0.30 - 0.60        -> Medium
                                    > 0.60             -> High

Usage:
    # Score every row in a CSV of new customers, print + optionally save results
    python predict.py --input new_customers.csv --output predictions.csv

    # Quickly sanity-check against a few rows sampled from the training CSV
    python predict.py --input ../Cleaned_dataset.csv --sample 5
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from model import ChurnMLP, ChurnMLPImproved, Preprocessor, TARGET_COL, get_device

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Business risk bands -- deliberately separate from the classification
# threshold below. Changing one should not silently change the other.
RISK_LOW_MAX = 0.30
RISK_HIGH_MIN = 0.60


def risk_level(prob: float) -> str:
    if prob < RISK_LOW_MAX:
        return "LOW"
    if prob > RISK_HIGH_MIN:
        return "HIGH"
    return "MEDIUM"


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


def main(args):
    device = get_device()

    # ---------------------- Load model + preprocessor ---------------------- #
    preprocessor = Preprocessor.load(args.preprocessor_path)

    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model = load_model(checkpoint, device)

    cfg = checkpoint.get("config", {})
    threshold = args.threshold if args.threshold is not None else cfg.get("threshold", 0.5)
    print(f"Classification threshold in use: {threshold:.2f} "
          f"({'overridden via --threshold' if args.threshold is not None else 'from checkpoint config'})")

    # ---------------------- Load new data ---------------------- #
    df = pd.read_csv(args.input)

    true_labels = None
    if TARGET_COL in df.columns:
        true_labels = df[TARGET_COL].copy()
        df_for_transform = df.copy()
    else:
        df_for_transform = df.copy()
        df_for_transform[TARGET_COL] = "No"  # placeholder, never used in transform()

    if args.sample:
        df_for_transform = df_for_transform.sample(n=args.sample, random_state=42).reset_index(drop=True)
        if true_labels is not None:
            true_labels = df_for_transform[TARGET_COL]

    X = preprocessor.transform(df_for_transform)
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)

    # ---------------------- Predict ---------------------- #
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
    preds = (probs >= threshold).astype(int)
    pred_labels = ["Yes" if p == 1 else "No" for p in preds]
    risk_labels = [risk_level(p) for p in probs]

    results = pd.DataFrame({
        "churn_probability": probs.round(4),
        "predicted_churn": pred_labels,
        "risk_level": risk_labels,
        "threshold_used": round(threshold, 4),
    })
    if true_labels is not None:
        results["actual_churn"] = true_labels.values

    print(results.to_string(index=False))

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"\nSaved predictions -> {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score new customer records for churn risk.")
    parser.add_argument("--input", type=str, required=True, help="CSV of raw customer records.")
    parser.add_argument("--output", type=str, default=None, help="Optional path to save predictions CSV.")
    parser.add_argument("--sample", type=int, default=None,
                         help="If set, randomly sample N rows from --input instead of scoring all of them.")
    parser.add_argument("--model_path", type=str, default=str(MODELS_DIR / "best_model.pt"))
    parser.add_argument("--preprocessor_path", type=str, default=str(MODELS_DIR / "preprocessor.pkl"))
    parser.add_argument("--threshold", type=float, default=None,
                         help="Override the classification threshold (default: tuned value from checkpoint).")
    args = parser.parse_args()
    main(args)
