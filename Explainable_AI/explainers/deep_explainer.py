"""
deep_explainer.py
------------------
shap.DeepExplainer wrapper for the PyTorch MLP (best_model.pt), falling
back to shap.GradientExplainer only if DeepExplainer fails to build (e.g.
due to an unsupported layer combination in the installed SHAP/PyTorch
version pairing — BatchNorm + Dropout in ChurnMLPImproved can occasionally
trip DeepExplainer's op-overriding).
"""

import pandas as pd
import torch

import config
from models.model_loader import load_mlp_model
from preprocessing.preprocessing import mlp_transform, load_background_sample


def _background_tensor(n: int = None):
    bg_raw = load_background_sample(n=n)
    bg_scaled = mlp_transform(bg_raw)
    return torch.tensor(bg_scaled, dtype=torch.float32)


def build_explainer():
    import shap

    model = load_mlp_model()
    background = _background_tensor()

    try:
        explainer = shap.DeepExplainer(model, background)
        explainer_type = "DeepExplainer"
    except Exception as exc:  # pragma: no cover - environment-dependent
        explainer = shap.GradientExplainer(model, background)
        explainer_type = f"GradientExplainer (DeepExplainer fallback, reason: {exc})"
    return explainer, explainer_type


def compute_shap_values(raw_df: pd.DataFrame):
    """
    raw_df: raw customer rows (same schema as Cleaned_dataset.csv, no Churn).
    Returns (shap_values, input_tensor, explainer, explainer_type).
    """
    scaled = mlp_transform(raw_df)
    input_tensor = torch.tensor(scaled, dtype=torch.float32)

    explainer, explainer_type = build_explainer()
    shap_values = explainer.shap_values(input_tensor)
    return shap_values, input_tensor, explainer, explainer_type
