#!/usr/bin/env python3
"""
Supervised Learning Pipeline — Model Training & Comparison
Dataset: clean.csv (300,000 records, 56 columns)
Models trained:
  1. Logistic Regression
  2. XGBoost Classifier
  3. Decision Tree Classifier
  4. Random Forest Classifier
  5. HistGradientBoosting Classifier
  6. Linear Support Vector Machine (LinearSVC)
  7. Gaussian Naive Bayes

Metrics evaluated:
  - Accuracy, Precision, Recall, F1 Score, F2 Score (beta=2), ROC-AUC
  - Training Time (s)
  - Inference Latency (ms per 1,000 samples & microseconds per sample)
"""

import os
import sys
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    precision_recall_curve,
)
import xgboost as xgb


def get_base_dir():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, ".."))


def load_and_preprocess_data(data_path):
    print(f"[*] Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"[+] Loaded dataset with shape: {df.shape}")

    # Fix any text columns that are numeric
    for c in df.columns:
        if df[c].dtype == "object" or str(df[c].dtype).startswith("str"):
            coerced = pd.to_numeric(df[c], errors="coerce")
            if coerced.notna().sum() / len(df) > 0.95 and c != "Churn":
                print(f"[!] Coercing numeric column stored as text: {c}")
                df[c] = coerced.fillna(coerced.median())

    # Map target variable
    if "Churn" not in df.columns:
        raise ValueError("Target column 'Churn' not found in dataset!")

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0, 1: 1, 0: 0})
    churn_rate = df["Churn"].mean()
    print(f"[+] Target 'Churn' distribution: {df['Churn'].value_counts().to_dict()} (Churn rate = {churn_rate:.2%})")

    # Encode categoricals with drop_first=True
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    if "Churn" in cat_cols:
        cat_cols.remove("Churn")
    num_cols = [c for c in df.columns if c not in cat_cols + ["Churn"]]

    print(f"[+] Categorical features ({len(cat_cols)}): {cat_cols}")
    print(f"[+] Numeric features ({len(num_cols)})")

    df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    X = df_enc.drop(columns=["Churn"])
    y = df_enc["Churn"]
    feature_columns = list(X.columns)
    print(f"[+] Encoded dataset shape: X = {X.shape}, y = {y.shape}")

    # Train / Test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"[+] Train shape: {X_train.shape} | Test shape: {X_test.shape}")

    # Feature scaler for linear / distance-sensitive models
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "feature_columns": feature_columns,
        "scaler": scaler,
    }


def benchmark_inference(model, X_sample, predict_fn, warmup=10, repetitions=50):
    """Measures precise inference latency per sample and batch throughput."""
    for _ in range(warmup):
        _ = predict_fn(model, X_sample[:100])

    start_time = time.perf_counter()
    for _ in range(repetitions):
        _ = predict_fn(model, X_sample)
    total_time = time.perf_counter() - start_time

    avg_time_per_batch = (total_time / repetitions) * 1000.0  # ms
    latency_per_sample_us = (avg_time_per_batch / len(X_sample)) * 1000.0  # microsecond
    throughput_samples_per_sec = len(X_sample) / (avg_time_per_batch / 1000.0)

    return {
        "latency_per_sample_us": latency_per_sample_us,
        "batch_inference_time_ms": avg_time_per_batch,
        "throughput_samples_per_sec": throughput_samples_per_sec,
    }


def train_and_evaluate_all(data_dict, base_dir):
    X_train = data_dict["X_train"]
    X_test = data_dict["X_test"]
    y_train = data_dict["y_train"]
    y_test = data_dict["y_test"]
    X_train_scaled = data_dict["X_train_scaled"]
    X_test_scaled = data_dict["X_test_scaled"]

    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos
    print(f"[+] Class imbalance scale_pos_weight: {scale_pos_weight:.4f}")

    models = {}
    test_probs = {}
    test_preds = {}
    train_times = {}
    latency_stats = {}

    model_configs = [
        {
            "name": "Logistic Regression",
            "file": "logistic_regression.pkl",
            "is_scaled": True,
            "builder": lambda: LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            ),
        },
        {
            "name": "XGBoost",
            "file": "xgboost.pkl",
            "is_scaled": False,
            "builder": lambda: xgb.XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
        },
        {
            "name": "Decision Tree",
            "file": "decision_tree.pkl",
            "is_scaled": False,
            "builder": lambda: DecisionTreeClassifier(
                max_depth=8, class_weight="balanced", random_state=42
            ),
        },
        {
            "name": "Random Forest",
            "file": "random_forest.pkl",
            "is_scaled": False,
            "builder": lambda: RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ),
        },
        {
            "name": "HistGradientBoosting",
            "file": "hist_gradient_boosting.pkl",
            "is_scaled": False,
            "builder": lambda: HistGradientBoostingClassifier(
                max_iter=300, random_state=42
            ),
        },
        {
            "name": "Linear SVM",
            "file": "linear_svm.pkl",
            "is_scaled": True,
            "builder": lambda: LinearSVC(
                class_weight="balanced", max_iter=2000, random_state=42
            ),
        },
        {
            "name": "Naive Bayes",
            "file": "naive_bayes.pkl",
            "is_scaled": True,
            "builder": lambda: GaussianNB(),
        },
    ]

    models_dir = os.path.join(base_dir, "models")
    outputs_dir = os.path.join(base_dir, "outputs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("STARTING TRAINING OF ALL 7 SUPERVISED LEARNING MODELS")
    print("=" * 70)

    rows = []

    for cfg in model_configs:
        name = cfg["name"]
        is_scaled = cfg["is_scaled"]
        print(f"\n---> Training: {name} (scaled input: {is_scaled}) ...")

        X_tr = X_train_scaled if is_scaled else X_train
        X_te = X_test_scaled if is_scaled else X_test

        t0 = time.time()
        clf = cfg["builder"]()
        clf.fit(X_tr, y_train)
        elapsed_train = time.time() - t0
        train_times[name] = elapsed_train
        models[name] = clf

        # Predict and Probabilities
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_te)[:, 1]
            predict_fn = lambda m, x: m.predict(x)
        elif hasattr(clf, "decision_function"):
            probs = clf.decision_function(X_te)
            predict_fn = lambda m, x: m.predict(x)
        else:
            probs = clf.predict(X_te)
            predict_fn = lambda m, x: m.predict(x)

        preds = clf.predict(X_te)
        test_probs[name] = probs
        test_preds[name] = preds

        # Latency benchmark
        sample_subset = X_te[:1000] if len(X_te) >= 1000 else X_te
        bench = benchmark_inference(clf, sample_subset, predict_fn)
        latency_stats[name] = bench

        # Metrics computation
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        f2 = fbeta_score(y_test, preds, beta=2, zero_division=0)
        try:
            auc = roc_auc_score(y_test, probs)
        except Exception:
            auc = float("nan")

        print(
            f"     [DONE] Train Time: {elapsed_train:.2f}s | "
            f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | "
            f"F1: {f1:.4f} | F2: {f2:.4f} | ROC-AUC: {auc:.4f} | "
            f"Latency: {bench['latency_per_sample_us']:.2f} µs/sample"
        )

        rows.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1 Score": round(f1, 4),
                "F2 Score": round(f2, 4),
                "ROC-AUC": round(auc, 4),
                "Train Time (s)": round(elapsed_train, 2),
                "Latency per sample (µs)": round(bench["latency_per_sample_us"], 2),
                "Throughput (samples/s)": round(bench["throughput_samples_per_sec"], 0),
            }
        )

        # Save individual model pickle
        save_path = os.path.join(models_dir, cfg["file"])
        joblib.dump(clf, save_path)
        print(f"     [+] Saved model artifact to {save_path}")

    # Build comparison DataFrame
    comparison_df = pd.DataFrame(rows).sort_values("F2 Score", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE COMPARISON SUMMARY (Sorted by F2 Score):")
    print("=" * 70)
    print(comparison_df.to_string(index=False))

    # Optimal threshold search for Champion model (XGBoost)
    champion_name = "XGBoost"
    xgb_clf = models[champion_name]
    xgb_probs = test_probs[champion_name]

    precisions, recalls, thresholds = precision_recall_curve(y_test, xgb_probs)
    beta = 2
    f2_curve = (1 + beta**2) * (precisions * recalls) / (beta**2 * precisions + recalls + 1e-9)
    best_idx = np.argmax(f2_curve[:-1])
    optimal_f2_threshold = float(thresholds[best_idx])
    best_f2_score = float(f2_curve[best_idx])
    best_prec = float(precisions[best_idx])
    best_rec = float(recalls[best_idx])

    print(f"\n[+] Champion Model: {champion_name}")
    print(
        f"[+] F2-Optimal Threshold: {optimal_f2_threshold:.4f} "
        f"-> F2: {best_f2_score:.4f} | Recall: {best_rec:.4f} | Precision: {best_prec:.4f}"
    )

    # Threshold analysis grid
    threshold_grid = [0.1, 0.2, 0.3, 0.4, 0.5, optimal_f2_threshold, 0.6, 0.7, 0.8]
    threshold_rows = []
    for thr in sorted(list(set(threshold_grid))):
        tuned_preds = (xgb_probs >= thr).astype(int)
        t_acc = accuracy_score(y_test, tuned_preds)
        t_prec = precision_score(y_test, tuned_preds, zero_division=0)
        t_rec = recall_score(y_test, tuned_preds, zero_division=0)
        t_f1 = f1_score(y_test, tuned_preds, zero_division=0)
        t_f2 = fbeta_score(y_test, tuned_preds, beta=2, zero_division=0)
        threshold_rows.append(
            {
                "Threshold": round(thr, 4),
                "Is_Optimal_F2": (thr == optimal_f2_threshold),
                "Accuracy": round(t_acc, 4),
                "Precision": round(t_prec, 4),
                "Recall": round(t_rec, 4),
                "F1 Score": round(t_f1, 4),
                "F2 Score": round(t_f2, 4),
            }
        )
    threshold_df = pd.DataFrame(threshold_rows)

    # Save Preprocessing & Model Artifacts
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    columns_path = os.path.join(models_dir, "model_columns.pkl")
    threshold_path = os.path.join(models_dir, "churn_threshold.pkl")
    final_model_path = os.path.join(models_dir, "final_model.pkl")
    bundle_path = os.path.join(models_dir, "test_evaluation_bundle.pkl")

    joblib.dump(data_dict["scaler"], scaler_path)
    joblib.dump(data_dict["feature_columns"], columns_path)
    joblib.dump(optimal_f2_threshold, threshold_path)
    joblib.dump(xgb_clf, final_model_path)

    # Save evaluation bundle for evaluate.py
    eval_bundle = {
        "models": models,
        "test_probs": test_probs,
        "test_preds": test_preds,
        "y_test": y_test,
        "optimal_f2_threshold": optimal_f2_threshold,
        "champion_name": champion_name,
        "feature_columns": data_dict["feature_columns"],
        "comparison_df": comparison_df,
    }
    joblib.dump(eval_bundle, bundle_path, compress=3)

    print(f"\n[+] Saved scaler to: {scaler_path}")
    print(f"[+] Saved feature columns to: {columns_path}")
    print(f"[+] Saved optimal threshold ({optimal_f2_threshold:.4f}) to: {threshold_path}")
    print(f"[+] Saved final model to: {final_model_path}")
    print(f"[+] Saved evaluation bundle to: {bundle_path}")

    # Export to Excel
    excel_path = os.path.join(outputs_dir, "model_comparison.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        comparison_df.to_excel(writer, sheet_name="Model_Comparison", index=False)
        threshold_df.to_excel(writer, sheet_name="Threshold_Analysis", index=False)

        # Multi-metric rankings
        ranking_df = pd.DataFrame(
            {
                "Rank": [1, 2, 3, 4, 5, 6, 7],
                "By F2 Score": comparison_df.sort_values("F2 Score", ascending=False)["Model"].values,
                "By ROC-AUC": comparison_df.sort_values("ROC-AUC", ascending=False)["Model"].values,
                "By F1 Score": comparison_df.sort_values("F1 Score", ascending=False)["Model"].values,
                "By Recall": comparison_df.sort_values("Recall", ascending=False)["Model"].values,
                "By Accuracy": comparison_df.sort_values("Accuracy", ascending=False)["Model"].values,
                "By Latency (Fastest)": comparison_df.sort_values("Latency per sample (µs)", ascending=True)["Model"].values,
            }
        )
        ranking_df.to_excel(writer, sheet_name="Metric_Rankings", index=False)

    print(f"[+] Exported model comparison workbook to: {excel_path}")
    return comparison_df


def main():
    base_dir = get_base_dir()
    data_path = os.path.join(base_dir, "clean.csv")
    if not os.path.exists(data_path):
        root_path = os.path.abspath(os.path.join(base_dir, "..", "clean.csv"))
        if os.path.exists(root_path):
            data_path = root_path
        else:
            raise FileNotFoundError(f"Cannot find clean.csv at {data_path} or {root_path}")

    data_dict = load_and_preprocess_data(data_path)
    train_and_evaluate_all(data_dict, base_dir)
    print("\n[✓] Supervised Learning Training Pipeline completed successfully!")


if __name__ == "__main__":
    main()
