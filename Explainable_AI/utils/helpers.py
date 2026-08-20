"""
helpers.py
----------
TreeExplainer and DeepExplainer return different shapes/types. Rather than
branching on model_key everywhere in analysis/*, normalize once here into a
single small container both callers can use identically.
"""

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

import config


@dataclass
class NormalizedShap:
    """
    values:        (n_samples, n_features) array of SHAP values
    data:          (n_samples, n_features) array of the (encoded) feature
                   values the SHAP values are attributed against
    base_values:   (n_samples,) array of expected-value baselines
    feature_names: list[str], length n_features
    """
    values: np.ndarray
    data: np.ndarray
    base_values: np.ndarray
    feature_names: List[str]


def ensure_output_dirs():
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    config.EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)


def _squeeze_last_singleton(arr: np.ndarray) -> np.ndarray:
    """DeepExplainer on a single-logit-output model can return shape
    (n, n_features, 1) — drop the trailing singleton dimension if present."""
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr


def normalize_shap_output(model_key: str, raw_result) -> NormalizedShap:
    model_key = model_key.lower()

    if model_key == "xgboost":
        shap_values, encoded_df, _explainer = raw_result
        # shap_values is a shap.Explanation (from explainer(df) call)
        values = np.asarray(shap_values.values)
        base = np.asarray(shap_values.base_values)
        if base.ndim == 0:
            base = np.full(values.shape[0], float(base))
        return NormalizedShap(
            values=values,
            data=encoded_df.to_numpy(),
            base_values=base,
            feature_names=list(encoded_df.columns),
        )

    if model_key == "mlp":
        shap_values, input_tensor, explainer, _explainer_type = raw_result
        values = _squeeze_last_singleton(shap_values)

        expected_value = getattr(explainer, "expected_value", 0.0)
        expected_value = np.ravel(np.asarray(expected_value))
        if expected_value.size == 0:
            expected_value = np.array([0.0])
        base = np.full(values.shape[0], float(expected_value[0]))

        from preprocessing.preprocessing import load_mlp_preprocessor
        feature_names = load_mlp_preprocessor().feature_names_

        return NormalizedShap(
            values=values,
            data=input_tensor.detach().cpu().numpy(),
            base_values=base,
            feature_names=list(feature_names),
        )

    raise ValueError(f"Unsupported model_key for normalize_shap_output: {model_key}")


def predict_probability(model_key: str, raw_df: pd.DataFrame) -> float:
    """Runs the real trained model's own predict_proba / sigmoid(logit) for
    a single raw customer row — used to report prediction + probability
    alongside the SHAP explanation."""
    model_key = model_key.lower()

    if model_key == "xgboost":
        from models.model_loader import load_xgboost_model
        from preprocessing.preprocessing import XGBoostFeatureSchema

        model = load_xgboost_model()
        schema = XGBoostFeatureSchema()
        encoded = schema.transform(raw_df)
        prob = model.predict_proba(encoded)[0, 1]
        return float(prob)

    if model_key == "mlp":
        import torch
        from models.model_loader import load_mlp_model
        from preprocessing.preprocessing import mlp_transform

        model = load_mlp_model()
        scaled = mlp_transform(raw_df)
        with torch.no_grad():
            logit = model(torch.tensor(scaled, dtype=torch.float32))
            prob = torch.sigmoid(logit).item()
        return float(prob)

    raise ValueError(f"Unsupported model_key for predict_probability: {model_key}")
