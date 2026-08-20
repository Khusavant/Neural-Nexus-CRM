#!/usr/bin/env python3
"""
Supervised Learning Pipeline — Model Evaluation & Visualization
Generates:
  1. confusion_matrix.png: Multi-model confusion matrix grid (all 7 models + F2-tuned champion)
  2. roc_curve.png: Comparative ROC curves with AUC annotations
  3. feature_importance.png: Top 20 most predictive churn features
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    classification_report,
)


def get_base_dir():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, ".."))


def run_evaluation():
    base_dir = get_base_dir()
    models_dir = os.path.join(base_dir, "models")
    outputs_dir = os.path.join(base_dir, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    bundle_path = os.path.join(models_dir, "test_evaluation_bundle.pkl")
    if not os.path.exists(bundle_path):
        print(f"[!] Evaluation bundle not found at {bundle_path}. Please run train.py first.")
        sys.exit(1)

    print(f"[*] Loading evaluation bundle from: {bundle_path}")
    bundle = joblib.load(bundle_path)

    models = bundle["models"]
    test_probs = bundle["test_probs"]
    test_preds = bundle["test_preds"]
    y_test = bundle["y_test"]
    X_test = bundle.get("X_test", None)
    optimal_f2_threshold = bundle["optimal_f2_threshold"]
    champion_name = bundle["champion_name"]
    feature_columns = bundle["feature_columns"]
    comparison_df = bundle["comparison_df"]

    print("\n" + "=" * 70)
    print("RUNNING COMPREHENSIVE EVALUATION & VISUALIZATION GENERATION")
    print("=" * 70)

    # Set aesthetic style
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.titlesize": 16,
        }
    )

    # 1. Confusion Matrix Grid (2 x 4)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    model_names = list(models.keys())
    cm_colors = ["Blues", "Greens", "Purples", "Oranges", "Reds", "YlGnBu", "PuBuGn"]

    for idx, name in enumerate(model_names):
        ax = axes[idx]
        cm = confusion_matrix(y_test, test_preds[name])
        disp = ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"])
        disp.plot(ax=ax, cmap=cm_colors[idx % len(cm_colors)], colorbar=False, values_format="d")
        ax.set_title(f"{name}\n(Default Thr = 0.50)", fontweight="bold")
        ax.grid(False)

    # 8th panel: Champion Model with F2-Tuned Threshold
    ax_tuned = axes[7]
    champ_probs = test_probs[champion_name]
    champ_tuned_preds = (champ_probs >= optimal_f2_threshold).astype(int)
    cm_tuned = confusion_matrix(y_test, champ_tuned_preds)
    disp_tuned = ConfusionMatrixDisplay(cm_tuned, display_labels=["No Churn", "Churn"])
    disp_tuned.plot(ax=ax_tuned, cmap="coolwarm", colorbar=False, values_format="d")
    ax_tuned.set_title(
        f"[Champion] {champion_name} (F2-Tuned)\n(Optimal Thr = {optimal_f2_threshold:.2f})",
        fontweight="bold",
        color="#b30000",
    )
    ax_tuned.grid(False)

    plt.suptitle("Supervised Learning Models — Confusion Matrices Comparison (300k Dataset)", fontsize=18, y=1.02)
    plt.tight_layout()
    cm_output_path = os.path.join(outputs_dir, "confusion_matrix.png")
    plt.savefig(cm_output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved Confusion Matrix comparison to: {cm_output_path}")

    # 2. Comparative ROC Curve
    plt.figure(figsize=(9, 8))
    palette = sns.color_palette("tab10", len(model_names))

    for idx, name in enumerate(model_names):
        probs = test_probs[name]
        try:
            fpr, tpr, _ = roc_curve(y_test, probs)
            auc = roc_auc_score(y_test, probs)
            linewidth = 3.0 if name == champion_name else 1.8
            alpha = 1.0 if name == champion_name else 0.85
            label = f"[Champion] {name} (AUC = {auc:.4f})" if name == champion_name else f"{name} (AUC = {auc:.4f})"
            plt.plot(fpr, tpr, label=label, color=palette[idx], linewidth=linewidth, alpha=alpha)
        except Exception as e:
            print(f"[!] ROC curve computation skipped for {name}: {e}")

    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random Chance (AUC = 0.50)")
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=12)
    plt.title("Supervised Learning — Comparative ROC Curves (300k Records)", fontsize=15, fontweight="bold")
    plt.legend(loc="lower right", frameon=True, fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_output_path = os.path.join(outputs_dir, "roc_curve.png")
    plt.savefig(roc_output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved ROC Curve comparison to: {roc_output_path}")

    # 3. Feature Importance (XGBoost Champion)
    champion_model = models[champion_name]
    if hasattr(champion_model, "feature_importances_"):
        importances = pd.Series(
            champion_model.feature_importances_, index=feature_columns
        ).sort_values(ascending=False).head(20)

        plt.figure(figsize=(11, 7))
        bars = sns.barplot(
            x=importances.values,
            y=importances.index,
            palette="viridis",
            hue=importances.index,
            legend=False,
        )
        plt.title(
            f"Top 20 Feature Importances — {champion_name} Champion Model",
            fontsize=15,
            fontweight="bold",
        )
        plt.xlabel("Relative Importance Score (Gain)", fontsize=12)
        plt.ylabel("Engineered & Encoded Features", fontsize=12)
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        feat_output_path = os.path.join(outputs_dir, "feature_importance.png")
        plt.savefig(feat_output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[+] Saved Feature Importance chart to: {feat_output_path}")

    # Print Final Summary Report
    print("\n" + "=" * 70)
    print(f"CHAMPION MODEL DETAILED CLASSIFICATION REPORT ({champion_name})")
    print(f"F2-Optimal Threshold = {optimal_f2_threshold:.4f}")
    print("=" * 70)
    print(
        classification_report(
            y_test,
            champ_tuned_preds,
            target_names=["Retained (No Churn)", "Churned (Yes)"],
            digits=4,
        )
    )
    print("[✓] Evaluation and artifact visualizations completed successfully!")


if __name__ == "__main__":
    run_evaluation()
