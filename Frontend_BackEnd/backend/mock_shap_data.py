"""
mock_shap_data.py

Connects customer record data directly to real ML/DL model inference
from real_data_bridge.py across:
  - Deep Learning PyTorch model (best_model.pt)
  - Supervised XGBoost classifier (best_model.joblib)
  - Unsupervised K-Means clustering (kmeans.joblib)
  - Real SHAP feature explanations (shap.DeepExplainer / shap.TreeExplainer)
"""

import json
from real_data_bridge import (
    predict_churn,
    get_customer_segment,
    explain_prediction,
)


def get_full_customer_context(
    customer_id: str,
    churn_probability: float = None,
    risk_tier: str = None,
    segment_name: str = None,
    customer_features: dict = None,
    model_type: str = "supervised",
) -> dict:
    """
    Assembles real predictions, real segmentation, and real SHAP explanations
    directly from real trained model artifacts.
    Hardcoded default is model_type="supervised" (XGBoost) for fast, consistent demo performance.
    """
    if customer_features is None:
        from real_data_bridge import load_dataset
        df = load_dataset()
        # Use the first row from the real dataset as a feature template
        customer_features = df.drop(columns=["Churn"]).iloc[0].to_dict()
        customer_features["customer_id"] = customer_id

    model_key = "xgboost" if model_type == "supervised" else "mlp"

    # 1. Real Predictions (Supervised XGBoost as primary default)
    primary_pred = predict_churn(customer_features, model_type=model_type)

    # If DB stored values are passed, prioritize them for exact table/detail view alignment
    final_prob = churn_probability if churn_probability is not None else primary_pred["churn_probability"]
    final_risk = risk_tier if risk_tier is not None else primary_pred["risk_tier"]

    # Fetch secondary prediction for model comparison
    alt_model = "deep_learning" if model_type == "supervised" else "supervised"
    alt_pred = predict_churn(customer_features, model_type=alt_model)

    prediction = {
        "customer_id": customer_id,
        "churn_probability": final_prob,
        "risk_tier": final_risk,
        "model_used": model_type,
        "supervised_probability": final_prob if model_type == "supervised" else alt_pred["churn_probability"],
        "supervised_risk_tier": final_risk if model_type == "supervised" else alt_pred["risk_tier"],
        "deep_learning_probability": alt_pred["churn_probability"] if model_type == "supervised" else final_prob,
        "deep_learning_risk_tier": alt_pred["risk_tier"] if model_type == "supervised" else final_risk,
    }

    # 2. Real Customer Segment (Unsupervised K-Means Clustering)
    segment = get_customer_segment(customer_features)
    if segment_name:
        segment["name"] = segment_name

    # 3. Real SHAP Explanation matching EXACT same model_key
    real_factors = explain_prediction(customer_features, model_key=model_key, top_n=5)
    explanation = {
        "customer_id": customer_id,
        "top_factors": real_factors,
    }

    return {
        "prediction": prediction,
        "explanation": explanation,
        "segment": segment,
    }


if __name__ == "__main__":
    context = get_full_customer_context("CUST-00001")
    print(json.dumps(context, indent=2))


