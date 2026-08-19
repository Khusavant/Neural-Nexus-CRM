"""
shap_explainer.py
------------------
Single entry point the rest of the app uses. Callers pass a model_key
("xgboost" or "mlp") and get SHAP values back — they never need to know
whether that meant TreeExplainer or DeepExplainer under the hood.

    Logistic Regression -> LinearExplainer   (not available yet, see linear_explainer.py)
    XGBoost             -> TreeExplainer
    PyTorch MLP         -> DeepExplainer (GradientExplainer fallback)
"""

import pandas as pd

from explainers import tree_explainer, deep_explainer, linear_explainer
from utils.exceptions import ModelNotSupportedError

_DISPATCH = {
    "xgboost": tree_explainer,
    "mlp": deep_explainer,
    "logistic": linear_explainer,
}


def compute_shap_values(model_key: str, raw_df: pd.DataFrame):
    """
    Routes to the correct explainer implementation for model_key and
    returns whatever that implementation returns (shapes/formats differ
    slightly between TreeExplainer and DeepExplainer output — analysis/
    global_explanation.py and local_explanation.py normalize them).
    """
    model_key = model_key.lower()
    module = _DISPATCH.get(model_key)
    if module is None:
        raise ModelNotSupportedError(model_key, reason=f"Supported models: {sorted(_DISPATCH)}")
    return module.compute_shap_values(raw_df)
