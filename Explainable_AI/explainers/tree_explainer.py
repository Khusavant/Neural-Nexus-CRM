"""
tree_explainer.py
------------------
shap.TreeExplainer wrapper for the XGBoost model.
"""

import pandas as pd

import config
from models.model_loader import load_xgboost_model
from preprocessing.preprocessing import XGBoostFeatureSchema


def build_explainer():
    """
    TreeExplainer doesn't need a background dataset (it uses the trees'
    own structure to compute exact Shapley values), but we pass the
    training-consistent feature_perturbation setting explicitly for clarity.
    """
    import shap

    model = load_xgboost_model()
    explainer = shap.TreeExplainer(model)
    return explainer


def compute_shap_values(raw_df: pd.DataFrame):
    """
    raw_df: raw customer rows (same schema as Cleaned_dataset.csv, no Churn).
    Returns (shap_values, encoded_df, explainer) where encoded_df is what the
    SHAP values are aligned against (columns == feature names).
    """
    schema = XGBoostFeatureSchema()
    encoded_df = schema.transform(raw_df)

    explainer = build_explainer()
    shap_values = explainer(encoded_df)
    return shap_values, encoded_df, explainer
