"""
local_explanation.py
---------------------
Answers: "Why did the model make this prediction for this particular
customer?"

Output:
    outputs/explanations/customer_<id>_local_explanation_<model_key>.json
    outputs/plots/customer_<id>_waterfall_<model_key>.png
"""

import json

import numpy as np
import pandas as pd

import config
from explainers.shap_explainer import compute_shap_values
from models.model_loader import get_model
from preprocessing.preprocessing import get_customer_row, mlp_transform, XGBoostFeatureSchema
from utils.helpers import normalize_shap_output, ensure_output_dirs, predict_probability
from visualization.plots import save_waterfall


def explain_prediction(model_key: str, customer: pd.DataFrame = None,
                        customer_index: int = None, top_k: int = 5,
                        save_outputs: bool = True) -> dict:
    """
    customer: a single-row raw DataFrame (same schema as Cleaned_dataset.csv,
              no Churn column). If omitted, customer_index pulls that row
              straight from the real dataset.

    Returns a JSON-serializable dict:
        {
          "customer_index": ...,
          "model": "xgboost" | "mlp",
          "prediction": 0 or 1,
          "probability": float,
          "base_value": float,
          "features": [
             {"feature": ..., "value": ..., "shap_value": ..., "direction": "increases_churn_risk" | "decreases_churn_risk"},
             ...
          ],
          "top_positive_drivers": [...],
          "top_negative_drivers": [...],
        }
    """
    ensure_output_dirs()

    if customer is None:
        if customer_index is None:
            raise ValueError("Provide either `customer` or `customer_index`.")
        customer = get_customer_row(customer_index)

    raw_result = compute_shap_values(model_key, customer)
    norm = normalize_shap_output(model_key, raw_result)

    row_values = norm.values[0]
    row_data = norm.data[0]
    base_value = float(np.ravel(norm.base_values)[0])

    probability = predict_probability(model_key, customer)
    prediction = int(probability >= 0.5)

    feature_rows = []
    for name, val, shap_val in zip(norm.feature_names, row_data, row_values):
        feature_rows.append({
            "feature": name,
            "value": float(val) if isinstance(val, (int, float, np.floating, np.integer)) else str(val),
            "shap_value": float(shap_val),
            "direction": "increases_churn_risk" if shap_val > 0 else "decreases_churn_risk",
        })

    ranked = sorted(feature_rows, key=lambda r: r["shap_value"], reverse=True)
    top_positive = [r for r in ranked if r["shap_value"] > 0][:top_k]
    top_negative = [r for r in ranked[::-1] if r["shap_value"] < 0][:top_k]

    result = {
        "customer_index": customer_index,
        "model": model_key,
        "prediction": prediction,
        "probability": round(probability, 4),
        "base_value": base_value,
        "features": feature_rows,
        "top_positive_drivers": top_positive,
        "top_negative_drivers": top_negative,
    }

    if save_outputs:
        cust_id = customer_index if customer_index is not None else "input"
        json_path = config.EXPLANATIONS_DIR / f"customer_{cust_id}_local_explanation_{model_key}.json"
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)

        save_waterfall(
            norm,
            config.PLOTS_DIR / f"customer_{cust_id}_waterfall_{model_key}.png",
            row_index=0,
        )

    return result
