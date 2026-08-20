"""
train.py
--------
Trains the Customer Churn MLP end-to-end.

  1. Load the cleaned dataset.
  2. Verify it (shape, missing values, duplicates, class balance).
  3. Split into Train (70%) / Validation (15%) / Test (15%) - stratified.
  4. Fit preprocessing (one-hot encoding + StandardScaler) on TRAIN ONLY.
  5. Train the MLP with Adam + BCEWithLogitsLoss (optionally class-weighted),
     with early stopping on validation loss.
  6. Tune the decision threshold on the VALIDATION set (never on test).
  7. Save:
       - a checkpoint every few epochs -> models/checkpoints/
       - the best model (lowest validation loss) -> models/best_model.pt
       - the fitted preprocessor -> models/preprocessor.pkl
       - the held-out test split -> models/test_data.pt
       - loss_curve.png / accuracy_curve.png -> outputs/

Usage:
    python train.py --data_path ../Cleaned_dataset.csv --epochs 40
    python train.py --no_improved_arch                 # use the original plain MLP
    python train.py --no_class_weighting                # plain BCE, no pos_weight
"""

import argparse
import copy
import random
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

from model import ChurnMLP, ChurnMLPImproved, Preprocessor, TARGET_COL, get_device
from config import Config
from metrics_utils import compute_pos_weight, threshold_sweep, best_threshold_by, metrics_at_threshold

# --------------------------------------------------------------------------- #
# Paths (relative to this script's location, so it can be run from anywhere)
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    """Returns (avg_loss, accuracy) for one full pass over `loader` in eval mode."""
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


def _collect_probs(model, loader, device):
    """Full pass over `loader` in eval mode, returning (y_true, probs) as flat arrays."""
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            probs = torch.sigmoid(model(features)).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy().flatten())
    return np.asarray(all_labels).astype(int), np.asarray(all_probs)


def build_model(config: Config, input_dim: int):
    if config.use_improved_arch:
        return ChurnMLPImproved(input_dim, hidden_dims=config.hidden_layers, dropout=config.dropout)
    return ChurnMLP(input_dim)


def train_model(model, train_loader, val_loader, config: Config, device,
                 checkpoints_dir: Path = None, verbose: bool = True):
    """
    Core training loop shared by train.py's __main__ and by the experiments
    notebook, so both use identical logic. Implements:
      - optional class-weighted BCEWithLogitsLoss (pos_weight from train labels)
      - early stopping on validation loss with configurable patience
      - best-checkpoint tracking (by validation loss), restored at the end
    Returns (model_with_best_weights_loaded, history_dict, best_epoch, best_val_loss).
    """
    model = model.to(device)

    pos_weight = None
    if config.use_class_weighting:
        # NOTE: pos_weight must come from train_loader's labels only (never val/test).
        all_train_labels = torch.cat([y for _, y in train_loader]).numpy().flatten()
        pos_weight_value = compute_pos_weight(all_train_labels)
        pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
        if verbose:
            print(f"Class weighting ON -> pos_weight = {pos_weight_value:.4f} "
                  f"(computed from train labels only)")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss, running_correct, running_total = 0.0, 0, 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * features.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            running_correct += (preds == labels).sum().item()
            running_total += features.size(0)
        train_loss = running_loss / running_total
        train_acc = running_correct / running_total

        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose:
            marker = "  <- best so far" if improved else ""
            print(f"Epoch [{epoch:3d}/{config.epochs}]  "
                  f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  |  "
                  f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}{marker}")

        if checkpoints_dir is not None and (epoch % 5 == 0 or epoch == config.epochs):
            checkpoints_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                },
                checkpoints_dir / f"epoch_{epoch:03d}.pt",
            )

        if epochs_without_improvement >= config.early_stopping_patience:
            if verbose:
                print(f"\nEarly stopping triggered at epoch {epoch} "
                      f"(no improvement in val_loss for {config.early_stopping_patience} epochs). "
                      f"Best epoch was {best_epoch} with val_loss={best_val_loss:.4f}.")
            break

    # Restore best-validation weights (never keep the final epoch if it wasn't the best).
    model.load_state_dict(best_state)

    # ---- Extra metadata for a self-describing checkpoint (Part 7) ----
    # Stashed inside `history` (not a new return value) so every existing caller
    # that unpacks `model, history, best_epoch, best_val_loss = train_model(...)`
    # keeps working unmodified.
    #
    # NOTE: optimizer_state_dict reflects the optimizer's state as of the LAST
    # epoch trained (not literally re-created at the best epoch's exact step,
    # which isn't tracked to avoid a deepcopy of Adam's momentum buffers on
    # every improving epoch). It's saved for "resume training" purposes, not
    # for exact reproducibility of the best epoch's optimizer step.
    history["best_optimizer_state_dict"] = copy.deepcopy(optimizer.state_dict())

    y_train_true, train_probs = _collect_probs(model, train_loader, device)
    y_val_true, val_probs = _collect_probs(model, val_loader, device)
    history["best_train_metrics"] = metrics_at_threshold(y_train_true, train_probs, 0.5)
    history["best_val_metrics"] = metrics_at_threshold(y_val_true, val_probs, 0.5)

    return model, history, best_epoch, best_val_loss


def main(args):
    config = Config(
        use_improved_arch=not args.no_improved_arch,
        dropout=args.dropout,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        weight_decay=args.weight_decay,
        use_class_weighting=not args.no_class_weighting,
        early_stopping_patience=args.patience,
        random_seed=args.seed,
    )
    set_seed(config.random_seed)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()

    # ---------------------- Reproducibility banner ---------------------- #
    print("=" * 60)
    print("RUN CONFIGURATION")
    print("=" * 60)
    print(f"Random seed          : {config.random_seed}")
    print(f"Device               : {device}")
    print(f"PyTorch version      : {torch.__version__}")
    print(f"Architecture         : {'ChurnMLPImproved (BN+Dropout)' if config.use_improved_arch else 'ChurnMLP (baseline)'}")
    print(f"Hidden layers        : {config.hidden_layers}")
    print(f"Dropout              : {config.dropout if config.use_improved_arch else 'n/a'}")
    print(f"Learning rate        : {config.learning_rate}")
    print(f"Batch size           : {config.batch_size}")
    print(f"Weight decay         : {config.weight_decay}")
    print(f"Max epochs           : {config.epochs}")
    print(f"Early stop patience  : {config.early_stopping_patience}")
    print(f"Class weighting      : {config.use_class_weighting}")

    # ---------------------- Load & verify ---------------------- #
    df = pd.read_csv(args.data_path)
    df = verify_dataset(df)

    # ---------------------- Preprocess ---------------------- #
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df[TARGET_COL], random_state=config.random_seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df[TARGET_COL], random_state=config.random_seed
    )
    print(f"\nTraining samples     : {len(train_df)}")
    print(f"Validation samples   : {len(val_df)}")
    print(f"Test samples         : {len(test_df)}")

    preprocessor = Preprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    y_val = (val_df[TARGET_COL].astype(str).str.strip().str.lower() == "yes").astype(int)
    X_test = preprocessor.transform(test_df)
    y_test = (test_df[TARGET_COL].astype(str).str.strip().str.lower() == "yes").astype(int)

    print(f"Positive class count : {int(y_train.sum())} (train)")
    print(f"Negative class count : {int((y_train == 0).sum())} (train)")

    preprocessor.save(MODELS_DIR / "preprocessor.pkl")
    print(f"\nSaved fitted preprocessor -> {MODELS_DIR / 'preprocessor.pkl'}")

    input_dim = X_train.shape[1]
    print(f"Input feature dimension (inferred): {input_dim}")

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
        return DataLoader(TensorDataset(X_t, y_t), batch_size=config.batch_size, shuffle=shuffle)

    train_loader = to_loader(X_train, y_train, shuffle=True)
    val_loader = to_loader(X_val, y_val, shuffle=False)

    # ---------------------- Train ---------------------- #
    print("\n" + "=" * 70)
    model = build_model(config, input_dim)
    model, history, best_epoch, best_val_loss = train_model(
        model, train_loader, val_loader, config, device,
        checkpoints_dir=CHECKPOINTS_DIR, verbose=True,
    )
    print("=" * 70)
    print(f"Training complete. Best epoch: {best_epoch}  |  Best validation loss: {best_val_loss:.4f}")

    # ---------------------- Threshold tuning on VALIDATION only ---------------------- #
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.tensor(X_val, dtype=torch.float32).to(device))).cpu().numpy().flatten()
    sweep = threshold_sweep(y_val.values, val_probs)
    best_f1_row = best_threshold_by(sweep, "f1")
    tuned_threshold = float(best_f1_row["threshold"])
    print(f"\nThreshold tuned on validation set (maximizing Churn F1): {tuned_threshold:.2f}  "
          f"(val F1={best_f1_row['f1']:.4f}, val Recall={best_f1_row['recall']:.4f})")
    config.threshold = tuned_threshold

    # ---------------------- Save best model with full metadata ---------------------- #
    torch.save(
        {
            "epoch": best_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": history.get("best_optimizer_state_dict"),
            "train_loss": history["train_loss"][best_epoch - 1],
            "val_loss": best_val_loss,
            "train_metrics": history.get("best_train_metrics"),
            "val_metrics": history.get("best_val_metrics"),
            "input_dim": input_dim,
            "config": config.to_dict(),
            "architecture": "ChurnMLPImproved" if config.use_improved_arch else "ChurnMLP",
            "random_seed": config.random_seed,
        },
        MODELS_DIR / "best_model.pt",
    )
    print(f"Best model saved -> {MODELS_DIR / 'best_model.pt'}")

    # ---------------------- Plots ---------------------- #
    epochs_ran = len(history["train_loss"])
    epochs_range = range(1, epochs_ran + 1)

    plt.figure(figsize=(7, 5))
    plt.plot(epochs_range, history["train_loss"], label="Training Loss", marker="o", markersize=3)
    plt.plot(epochs_range, history["val_loss"], label="Validation Loss", marker="o", markersize=3)
    plt.axvline(best_epoch, color="gray", linestyle="--", alpha=0.6, label=f"Best epoch ({best_epoch})")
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
    plt.plot(epochs_range, history["train_accuracy"], label="Training Accuracy", marker="o", markersize=3)
    plt.plot(epochs_range, history["val_accuracy"], label="Validation Accuracy",
              color="#55A868", marker="o", markersize=3)
    plt.axvline(best_epoch, color="gray", linestyle="--", alpha=0.6, label=f"Best epoch ({best_epoch})")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "accuracy_curve.png", dpi=150)
    plt.close()
    print(f"Saved -> {OUTPUTS_DIR / 'accuracy_curve.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Churn MLP.")
    parser.add_argument("--data_path", type=str, default=str(PROJECT_ROOT / "Cleaned_dataset.csv"),
                         help="Path to the cleaned CSV dataset.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience (epochs).")
    parser.add_argument("--no_improved_arch", action="store_true",
                         help="Use the original plain ChurnMLP instead of ChurnMLPImproved.")
    parser.add_argument("--no_class_weighting", action="store_true",
                         help="Disable pos_weight class balancing in the loss.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
