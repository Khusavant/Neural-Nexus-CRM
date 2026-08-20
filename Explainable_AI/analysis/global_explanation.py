"""
global_explanation.py
----------------------
Answers: "Which features are most important across the customer population?"

Output:
    outputs/explanations/global_feature_importance_<model_key>.csv
    outputs/plots/shap_summary_beeswarm_<model_key>.png
    outputs/plots/shap_bar_importance_<model_key>.png
"""

import numpy as np
import pandas as pd

import config
from explainers.shap_explainer import compute_shap_values
from preprocessing.preprocessing import load_background_sample
from utils.helpers import normalize_shap_output, ensure_output_dirs
from visualization.plots import save_summary_beeswarm, save_bar_importance


def get_global_feature_importance(model_key: str, sample_size: int = None,
                                    save_outputs: bool = True) -> pd.DataFrame:
    """
    Computes SHAP values over a background sample and aggregates them into
    per-feature global importance.

    Returns a DataFrame with columns: feature, mean_abs_shap, mean_shap
    (sorted by mean_abs_shap descending) — importable directly by FastAPI.
    """
    ensure_output_dirs()
    sample_size = sample_size or config.BACKGROUND_SAMPLE_SIZE
    raw_sample = load_background_sample(n=sample_size)

    raw_result = compute_shap_values(model_key, raw_sample)
    norm = normalize_shap_output(model_key, raw_result)

    mean_abs_shap = np.abs(norm.values).mean(axis=0)
    mean_shap = norm.values.mean(axis=0)

    result = pd.DataFrame({
        "feature": norm.feature_names,
        "mean_abs_shap": mean_abs_shap,
        "mean_shap": mean_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    if save_outputs:
        csv_path = config.EXPLANATIONS_DIR / f"global_feature_importance_{model_key}.csv"
        result.to_csv(csv_path, index=False)

        save_summary_beeswarm(
            norm,
            config.PLOTS_DIR / f"shap_summary_beeswarm_{model_key}.png",
        )
        save_bar_importance(
            norm,
            config.PLOTS_DIR / f"shap_bar_importance_{model_key}.png",
        )

    return result
