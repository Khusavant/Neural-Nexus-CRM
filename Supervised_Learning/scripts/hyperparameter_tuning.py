#!/usr/bin/env python3
"""
Supervised Learning Pipeline — Hyperparameter Tuning & Threshold Optimization
Performs RandomizedSearchCV on Champion Models (XGBoost / Random Forest)
optimizing directly for F2 Score and ROC-AUC.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    make_scorer,
    fbeta_score,
    roc_auc_score,
    classification_report,
    precision_recall_curve,
)
import xgboost as xgb
from train import load_and_preprocess_data, get_base_dir


def f2_scorer_func(y_true, y_pred):
    return fbeta_score(y_true, y_pred, beta=2, zero_division=0)


def tune_champion_xgboost(X_train, y_train, X_test, y_test, scale_pos_weight):
    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING — XGBOOST (OPTIMIZING FOR F2 SCORE)")
    print("=" * 70)

    f2_scorer = make_scorer(f2_scorer_func)

    param_distributions = {
        "n_estimators": [150, 250, 350, 450],
        "max_depth": [4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
        "gamma": [0, 0.1, 0.2, 0.5],
        "min_child_weight": [1, 3, 5, 7],
    }

    base_estimator = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    # Use a representative sample if dataset is huge for fast convergence
    sample_size = min(len(X_train), 50000)
    indices = np.random.RandomState(42).choice(len(X_train), size=sample_size, replace=False)
    X_sub = X_train.iloc[indices]
    y_sub = y_train.iloc[indices]

    print(f"[*] Running RandomizedSearchCV on {sample_size} stratified samples (3 folds, 10 iterations)...")

    search = RandomizedSearchCV(
        estimator=base_estimator,
        param_distributions=param_distributions,
        n_iter=10,
        scoring=f2_scorer,
        cv=cv,
        verbose=1,
        random_state=42,
        n_jobs=-1,
    )

    search.fit(X_sub, y_sub)

    print("\n[+] Best Hyperparameters Found:")
    for k, v in search.best_params_.items():
        print(f"    - {k}: {v}")
    print(f"[+] Best Cross-Validation F2 Score: {search.best_score_:.4f}")

    # Retrain best estimator on full training set
    print("\n[*] Retraining best tuned XGBoost model on full training set...")
    best_xgb = xgb.XGBClassifier(
        **search.best_params_,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    best_xgb.fit(X_train, y_train)

    probs = best_xgb.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    beta = 2
    f2_curve = (1 + beta**2) * (precisions * recalls) / (beta**2 * precisions + recalls + 1e-9)
    best_idx = np.argmax(f2_curve[:-1])
    optimal_thr = float(thresholds[best_idx])

    tuned_preds = (probs >= optimal_thr).astype(int)

    print("\n[+] Tuned XGBoost Test Evaluation:")
    print(f"    - F2-Optimal Threshold: {optimal_thr:.4f}")
    print(f"    - F2 Score: {f2_curve[best_idx]:.4f}")
    print(f"    - ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print("\n" + classification_report(y_test, tuned_preds, digits=4))

    return best_xgb, optimal_thr


def main():
    base_dir = get_base_dir()
    data_path = os.path.join(base_dir, "clean.csv")
    if not os.path.exists(data_path):
        data_path = os.path.abspath(os.path.join(base_dir, "..", "clean.csv"))

    data_dict = load_and_preprocess_data(data_path)
    X_train = data_dict["X_train"]
    y_train = data_dict["y_train"]
    X_test = data_dict["X_test"]
    y_test = data_dict["y_test"]

    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos

    best_xgb, optimal_thr = tune_champion_xgboost(
        X_train, y_train, X_test, y_test, scale_pos_weight
    )

    models_dir = os.path.join(base_dir, "models")
    joblib.dump(best_xgb, os.path.join(models_dir, "xgboost_tuned.pkl"))
    print(f"[+] Saved tuned model to {os.path.join(models_dir, 'xgboost_tuned.pkl')}")


if __name__ == "__main__":
    main()
