"""
train.py
--------
Trains the baseline Customer Churn MLP end-to-end:

  1. Load the cleaned dataset.
  2. Verify it (shape, missing values, duplicates, class balance).
  3. Split into Train (70%) / Validation (15%) / Test (15%) - stratified.
  4. Fit preprocessing (one-hot encoding + StandardScaler) on TRAIN ONLY.
  5. Train the MLP with Adam + BCEWithLogitsLoss, tracking loss/accuracy per epoch.
  6. Save:
       - a checkpoint every few epochs -> models/checkpoints/
       - the best model (lowest validation loss) -> models/best_model.pt
       - the fitted preprocessor -> models/preprocessor.pkl
       - the held-out test split -> models/test_data.pt  (so evaluate.py scores
         on the exact same test set, with no risk of re-splitting differently)
       - loss_curve.png / accuracy_curve.png -> outputs/

Usage:
    python train.py --data_path ../Cleaned_dataset.csv --epochs 25
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display available when run as a script
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from model import ChurnMLP, Preprocessor, TARGET_COL, get_device

# --------------------------------------------------------------------------- #
# Paths (relative to this script's location, so it can be run from anywhere)
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RANDOM_SEED = 42


def verify_dataset(df: pd.DataFrame):
    print("=" * 60)
    print("DATASET VERIFICATION")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"Missing values: {int(df.isnull().sum().sum())}")
    n_dupes = int(df.duplicated().sum())
    print(f"Duplicate rows: {n_dupes}")
    if n_dupes > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  -> removed, new shape: {df.shape}")
    print(f"Target column: '{TARGET_COL}'  |  classes: {sorted(df[TARGET_COL].unique())}")
    churn_rate = (df[TARGET_COL].str.strip().str.lower() == "yes").mean()
    print(f"Churn rate: {churn_rate:.2%}")
    return df


def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            logits = model(features)
            loss = criterion(logits, labels)
            total_loss += loss.item() * features.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main(args):
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------- Load & verify ---------------------- #
    df = pd.read_csv(args.data_path)
    df = verify_dataset(df)

    # ---------------------- Preprocess ---------------------- #
    # NOTE: we split the RAW dataframe first, then fit the Preprocessor on the
    # training split only, to avoid leaking validation/test statistics into
    # the scaler (see README for a longer explanation).
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df[TARGET_COL], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df[TARGET_COL], random_state=RANDOM_SEED
    )
    print(f"\nSplit sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    preprocessor = Preprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    y_val = (val_df[TARGET_COL].astype(str).str.strip().str.lower() == "yes").astype(int)
    X_test = preprocessor.transform(test_df)
    y_test = (test_df[TARGET_COL].astype(str).str.strip().str.lower() == "yes").astype(int)

    preprocessor.save(MODELS_DIR / "preprocessor.pkl")
    print(f"Saved fitted preprocessor -> {MODELS_DIR / 'preprocessor.pkl'}")

    input_dim = X_train.shape[1]
    print(f"Input feature dimension (inferred): {input_dim}")

    # Save the test split so evaluate.py scores on the identical held-out set
    torch.save(
        {
            "X_test": torch.tensor(X_test, dtype=torch.float32),
            "y_test": torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1),
        },
        MODELS_DIR / "test_data.pt",
    )
    print(f"Saved held-out test split -> {MODELS_DIR / 'test_data.pt'}")

    # ---------------------- DataLoaders ---------------------- #
    def to_loader(X, y, shuffle):
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y.values if hasattr(y, "values") else y, dtype=torch.float32).unsqueeze(1)
        return DataLoader(TensorDataset(X_t, y_t), batch_size=args.batch_size, shuffle=shuffle)

    train_loader = to_loader(X_train, y_train, shuffle=True)
    val_loader = to_loader(X_val, y_val, shuffle=False)

    # ---------------------- Model / training setup ---------------------- #
    device = get_device()
    print(f"\nTraining on device: {device}")

    model = ChurnMLP(input_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_loss = float("inf")

    print("=" * 70)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, running_total = 0.0, 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * features.size(0)
            running_total += features.size(0)
        train_loss = running_loss / running_total

        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(f"Epoch [{epoch:2d}/{args.epochs}]  "
              f"Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}  |  Val Acc: {val_acc:.4f}")

        # Save a checkpoint every `checkpoint_every` epochs
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            ckpt_path = CHECKPOINTS_DIR / f"checkpoint_epoch_{epoch:02d}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "input_dim": input_dim,
                },
                ckpt_path,
            )
            print(f"  -> checkpoint saved: {ckpt_path.name}")

        # Track and save the best model (lowest validation loss so far)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "input_dim": input_dim,
                },
                MODELS_DIR / "best_model.pt",
            )

    print("=" * 70)
    print(f"Training complete. Best validation loss: {best_val_loss:.4f}")
    print(f"Best model saved -> {MODELS_DIR / 'best_model.pt'}")

    # ---------------------- Plots ---------------------- #
    epochs_range = range(1, args.epochs + 1)

    plt.figure(figsize=(7, 5))
    plt.plot(epochs_range, history["train_loss"], label="Training Loss", marker="o", markersize=3)
    plt.plot(epochs_range, history["val_loss"], label="Validation Loss", marker="o", markersize=3)
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (Binary Cross-Entropy)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "loss_curve.png", dpi=150)
    plt.close()
    print(f"Saved -> {OUTPUTS_DIR / 'loss_curve.png'}")

    plt.figure(figsize=(7, 5))
    plt.plot(epochs_range, history["val_accuracy"], label="Validation Accuracy",
              color="#55A868", marker="o", markersize=3)
    plt.title("Validation Accuracy over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "accuracy_curve.png", dpi=150)
    plt.close()
    print(f"Saved -> {OUTPUTS_DIR / 'accuracy_curve.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the baseline Churn MLP.")
    parser.add_argument("--data_path", type=str, default=str(PROJECT_ROOT / "Cleaned_dataset.csv"),
                         help="Path to the cleaned CSV dataset.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--checkpoint_every", type=int, default=5,
                         help="Save a checkpoint every N epochs.")
    args = parser.parse_args()
    main(args)
