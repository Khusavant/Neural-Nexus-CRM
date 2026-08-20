"""
metrics_utils.py
-----------------
Shared, side-effect-free helper functions used by train.py, evaluate.py,
and notebooks/experiments.ipynb, so threshold tuning and pos_weight logic
is defined exactly once instead of drifting across three copies.

Nothing in this file touches the test set -- threshold tuning here is
always meant to be called with validation-set probabilities/labels.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
)


def compute_pos_weight(y_train):
    """
    pos_weight for nn.BCEWithLogitsLoss, computed from TRAINING labels only:

        pos_weight = (# negative) / (# positive)

    This up-weights the minority (Churn) class in the loss so the model is
    penalized more for missing a churner, directly targeting the low churn
    recall seen in the baseline. Must never be computed from val/test data,
    since that would leak class-balance information used for model fitting.
    """
    y_train = np.asarray(y_train)
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    if n_pos == 0:
        raise ValueError("No positive examples in training labels; cannot compute pos_weight.")
    return n_neg / n_pos


def metrics_at_threshold(y_true, probs, threshold):
    """Precision/recall/F1/F2/accuracy/specificity/balanced_accuracy for one threshold.

    F2 weights recall higher than precision. Specificity (true-negative rate) and
    balanced_accuracy = (recall + specificity) / 2 are included because plain
    `accuracy` is misleading on an imbalanced target like Churn -- a model that
    always predicts "No" still scores ~74% accuracy here without catching a
    single churner. Balanced accuracy makes that failure mode visible.
    """
    y_true = np.asarray(y_true)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "f2": fbeta_score(y_true, preds, beta=2, zero_division=0),
        "accuracy": accuracy_score(y_true, preds),
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy_score(y_true, preds),
    }


def threshold_sweep(y_true, probs, thresholds=None):
    """Returns a DataFrame of metrics_at_threshold() for a range of thresholds (default 0.10-0.90)."""
    if thresholds is None:
        thresholds = np.arange(0.10, 0.91, 0.01)
    rows = [metrics_at_threshold(y_true, probs, t) for t in thresholds]
    return pd.DataFrame(rows)


def best_threshold_by(sweep_df, metric="f1"):
    """Row of the sweep achieving the highest value of `metric` (e.g. 'f1' or 'f2')."""
    return sweep_df.loc[sweep_df[metric].idxmax()]


def threshold_for_recall_target(sweep_df, target_recall):
    """
    Among thresholds achieving at least `target_recall`, return the one with the
    highest threshold (i.e. best precision among those meeting the recall bar).
    Falls back to the closest achievable recall if the target is never reached.
    """
    meets_target = sweep_df[sweep_df["recall"] >= target_recall]
    if len(meets_target) > 0:
        return meets_target.loc[meets_target["threshold"].idxmax()]
    # target unreachable at any threshold in the sweep -> report closest available
    idx = (sweep_df["recall"] - target_recall).abs().idxmin()
    return sweep_df.loc[idx]


def summarize_recall_targets(sweep_df, targets=(0.80, 0.85, 0.90, 0.95)):
    """DataFrame with one row per recall target, using threshold_for_recall_target()."""
    rows = []
    for t in targets:
        row = threshold_for_recall_target(sweep_df, t).to_dict()
        row["recall_target"] = t
        rows.append(row)
    return pd.DataFrame(rows)[["recall_target", "threshold", "precision", "recall", "f1", "f2", "accuracy"]]
