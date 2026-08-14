"""
predict.py
----------
Loads the trained model and the fitted preprocessor, then scores new,
raw (unscaled, unencoded) customer records — the same raw format as the
original CSV, minus the 'Churn' column.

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

from model import ChurnMLP, Preprocessor, TARGET_COL, get_device

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"


def main(args):
    device = get_device()

    # ---------------------- Load model + preprocessor ---------------------- #
    preprocessor = Preprocessor.load(args.preprocessor_path)

    checkpoint = torch.load(args.model_path, map_location=device)
    model = ChurnMLP(checkpoint["input_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # ---------------------- Load new data ---------------------- #
    df = pd.read_csv(args.input)

    # If a Churn column is present (e.g. testing against known data), keep it
    # aside for comparison but don't feed it into the model.
    true_labels = None
    if TARGET_COL in df.columns:
        true_labels = df[TARGET_COL].copy()
        df_features = df.drop(columns=[TARGET_COL])
        # The preprocessor expects the same columns it was fit on (incl. target
        # for column-splitting bookkeeping), so re-attach a dummy target column.
        df_for_transform = df.copy()
    else:
        df_for_transform = df.copy()
        df_for_transform[TARGET_COL] = "No"  # placeholder, never used in transform()

    if args.sample:
        df_for_transform = df_for_transform.sample(n=args.sample, random_state=42).reset_index(drop=True)
        if true_labels is not None:
            true_labels = true_labels.loc[df_for_transform.index] if False else None
            # simplest: re-derive true labels from the sampled frame directly
            true_labels = df_for_transform[TARGET_COL]

    X = preprocessor.transform(df_for_transform)
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)

    # ---------------------- Predict ---------------------- #
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
    preds = (probs >= 0.5).astype(int)
    pred_labels = ["Yes" if p == 1 else "No" for p in preds]

    results = pd.DataFrame({
        "churn_probability": probs.round(4),
        "predicted_churn": pred_labels,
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
    args = parser.parse_args()
    main(args)
