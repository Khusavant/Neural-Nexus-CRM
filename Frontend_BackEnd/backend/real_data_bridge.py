"""
real_data_bridge.py

Bridges the FastAPI backend with real ML/DL model artifacts from:
  - Deep_Learning/models/best_model.pt + preprocessor.pkl (PyTorch ChurnMLP)
  - Unsupervised_Learning/models/kmeans.joblib + scaler.joblib + segment_labels.json (K-Means Clustering)
  - Supervised_Learning/models/best_model.joblib (XGBoost Classifier)

Provides unified real inference for churn prediction, customer segmentation,
and SHAP feature explanations.
"""

import json
import sys
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Ensure Deep_Learning/scripts and Explainable_AI are accessible
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent.parent
DEEP_LEARNING_SCRIPTS = PROJECT_ROOT / "Deep_Learning" / "scripts"
EXPLAINABLE_AI_DIR = PROJECT_ROOT / "Explainable_AI"

if str(DEEP_LEARNING_SCRIPTS) not in sys.path:
    sys.path.append(str(DEEP_LEARNING_SCRIPTS))
if str(EXPLAINABLE_AI_DIR) not in sys.path:
    sys.path.insert(0, str(EXPLAINABLE_AI_DIR))

# Model artifact paths
DEEP_MODELS_DIR = PROJECT_ROOT / "Deep_Learning" / "models"
UNSUPERVISED_MODELS_DIR = PROJECT_ROOT / "Unsupervised_Learning" / "models"
SUPERVISED_MODELS_DIR = PROJECT_ROOT / "Supervised_Learning" / "models"

PREPROCESSOR_PATH = DEEP_MODELS_DIR / "preprocessor.pkl"
PYTORCH_MODEL_PATH = DEEP_MODELS_DIR / "best_model.pt"

KMEANS_PATH = UNSUPERVISED_MODELS_DIR / "kmeans.pkl"
SCALER_PATH = UNSUPERVISED_MODELS_DIR / "scaler.pkl"
SEGMENT_LABELS_PATH = UNSUPERVISED_MODELS_DIR / "segment_labels.json"

XGBOOST_MODEL_PATH = SUPERVISED_MODELS_DIR / "xgboost.pkl"

# Cached model objects loaded lazily
_cached_preprocessor = None
_cached_pytorch_model = None
_cached_xgboost_model = None
_cached_kmeans = None
_cached_scaler = None
_cached_segment_labels = None


def _get_preprocessor_and_model():
    global _cached_preprocessor, _cached_pytorch_model
    if _cached_preprocessor is None or _cached_pytorch_model is None:
        import torch
        from model import ChurnMLP, ChurnMLPImproved, Preprocessor, TARGET_COL, get_device
        device = get_device()
        _cached_preprocessor = Preprocessor.load(PREPROCESSOR_PATH)
        checkpoint = torch.load(PYTORCH_MODEL_PATH, map_location=device, weights_only=False)
        input_dim = checkpoint["input_dim"]
        arch = checkpoint.get("architecture", "ChurnMLP")
        cfg = checkpoint.get("config", {})

        if arch == "ChurnMLPImproved":
            hidden = tuple(cfg.get("hidden_layers", (64, 32)))
            dropout = cfg.get("dropout", 0.3)
            model = ChurnMLPImproved(input_dim, hidden_dims=hidden, dropout=dropout)
        else:
            model = ChurnMLP(input_dim)

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        _cached_pytorch_model = model
    return _cached_preprocessor, _cached_pytorch_model


def _get_supervised_model():
    global _cached_xgboost_model
    if _cached_xgboost_model is None and XGBOOST_MODEL_PATH.exists():
        _cached_xgboost_model = joblib.load(XGBOOST_MODEL_PATH)
    return _cached_xgboost_model


DEFAULT_SEGMENT_LABELS = {
    "0": {"id": 0, "name": "High-Value Enterprise", "description": "High monthly spending, low complaints, power users with long tenure."},
    "1": {"id": 1, "name": "Budget-Conscious Standard", "description": "Moderate usage with price sensitivity and occasional payment delay."},
    "2": {"id": 2, "name": "At-Risk Escalator", "description": "Multiple billing complaints, late payments, and declining active usage days."},
    "3": {"id": 3, "name": "Digital First Innovator", "description": "High 5G data consumption, heavy mobile app activity, and self-service interactions."},
}


def _get_kmeans_artifacts():
    global _cached_kmeans, _cached_scaler, _cached_segment_labels
    if _cached_kmeans is None:
        _cached_kmeans = joblib.load(KMEANS_PATH)
    if _cached_scaler is None:
        _cached_scaler = joblib.load(SCALER_PATH)
    if _cached_segment_labels is None:
        if SEGMENT_LABELS_PATH.exists():
            with open(SEGMENT_LABELS_PATH, "r") as f:
                _cached_segment_labels = json.load(f)
        else:
            _cached_segment_labels = DEFAULT_SEGMENT_LABELS
    return _cached_kmeans, _cached_scaler, _cached_segment_labels


def _prepare_input_df(customer_features: dict, preprocessor) -> pd.DataFrame:
    df = pd.DataFrame([customer_features])
    df["Churn"] = "No"

    for col in getattr(preprocessor, "categorical_cols", []):
        if col not in df.columns:
            df[col] = "Unknown"
    for col in preprocessor.numeric_cols:
        if col not in df.columns:
            df[col] = 0
    return df


def predict_churn(customer_features: dict, model_type: str = "supervised") -> dict:
    """
    Predict churn probability and assign risk tier using either:
      - 'supervised' (XGBoost xgboost.pkl) — DEFAULT
      - 'deep_learning' (PyTorch ChurnMLP model)
    risk_tier: >= 0.7 high, >= 0.45 medium, else low.
    """
    if model_type == "supervised":
        xgb_model = _get_supervised_model()
        if xgb_model is not None:
            from preprocessing.preprocessing import XGBoostFeatureSchema
            schema = XGBoostFeatureSchema()
            raw_df = pd.DataFrame([customer_features])
            for col in schema.categorical_cols:
                if col not in raw_df.columns:
                    raw_df[col] = "Unknown"
            for col in schema.numeric_cols:
                if col not in raw_df.columns:
                    raw_df[col] = 0
            X_xgb = schema.transform(raw_df)
            probs = xgb_model.predict_proba(X_xgb)
            prob = float(probs[0][1])
        else:
            logger.warning("XGBoost model file not found, falling back to PyTorch Deep Learning model.")
            model_type = "deep_learning"

    if model_type != "supervised":
        import torch
        from model import get_device

        preprocessor, pytorch_model = _get_preprocessor_and_model()
        df = _prepare_input_df(customer_features, preprocessor)
        X = preprocessor.transform(df)
        device = get_device()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        with torch.no_grad():
            logits = pytorch_model(X_tensor)
            prob = float(torch.sigmoid(logits).cpu().numpy().flatten()[0])

    churn_probability = round(prob, 4)
    if churn_probability >= 0.7:
        risk_tier = "High"
    elif churn_probability >= 0.45:
        risk_tier = "Medium"
    else:
        risk_tier = "Low"


    return {
        "churn_probability": churn_probability,
        "risk_tier": risk_tier,
        "model_used": model_type,
    }


def get_customer_segment(customer_features: dict) -> dict:
    """
    Predict customer segment using K-Means model from Unsupervised_Learning.
    Looks up segment name and description from segment_labels.json or DEFAULT_SEGMENT_LABELS.
    """
    kmeans, scaler, segment_labels = _get_kmeans_artifacts()
    
    if hasattr(scaler, "feature_names_in_"):
        feat_names = list(scaler.feature_names_in_)
        df_raw = pd.DataFrame([customer_features])
        cat_cols_to_encode = [c for c in ["Gender", "IncomeGroup", "CityType"] if c in df_raw.columns]
        if cat_cols_to_encode:
            df_dummies = pd.get_dummies(df_raw, columns=cat_cols_to_encode)
        else:
            df_dummies = df_raw.copy()

        for col in feat_names:
            if col not in df_dummies.columns:
                df_dummies[col] = 0
        X_df = df_dummies[feat_names]
        X_scaled = scaler.transform(X_df)
    else:
        preprocessor, _ = _get_preprocessor_and_model()
        df = _prepare_input_df(customer_features, preprocessor)
        X_scaled = scaler.transform(preprocessor.transform(df))

    cluster_id = int(kmeans.predict(X_scaled)[0])
    str_cluster_id = str(cluster_id)

    if str_cluster_id in segment_labels:
        res = segment_labels[str_cluster_id].copy()
        if "id" not in res:
            res["id"] = cluster_id
        return res
    else:
        return {
            "id": cluster_id,
            "name": f"Segment {cluster_id}",
            "description": "Customer segment based on usage and behavioral metrics.",
        }

# Comprehensive feature business meanings lookup dictionary
BUSINESS_MEANINGS = {
    "MonthlyCharges": "monthly billing amount",
    "Tenure_Months": "customer tenure in months",
    "NumComplaints": "number of customer complaints",
    "LatePaymentsCount": "number of late payments",
    "CustomerSatisfactionScore": "customer satisfaction rating",
    "MonthlyCallMinutes": "monthly voice call minutes",
    "MonthlyDataUsageGB": "monthly data consumption (GB)",
    "OutstandingBalance": "unpaid outstanding account balance",
    "Age": "customer age",
    "Dependents": "number of dependents",
    "MonthlySMS": "monthly SMS messaging volume",
    "PeakHourUsagePct": "peak hour network usage ratio",
    "RoamingUsageMinutes": "roaming service usage minutes",
    "InternationalCallsCount": "international call frequency",
    "NightUsagePct": "nighttime usage percentage",
    "WeekendUsagePct": "weekend usage percentage",
    "AvgSessionDurationMin": "average session duration",
    "ActiveDaysPerMonth": "active days per month",
    "DiscountReceivedPct": "applied promotional discount percentage",
    "RechargeFrequency": "recharge frequency rate",
    "LastRechargeAmount": "recent recharge amount",
    "PaymentDelayDays": "payment delay duration in days",
    "BillingComplaintsCount": "number of billing disputes",
    "ComplaintResolutionTimeHrs": "complaint resolution time in hours",
    "SupportCallsCount": "support call frequency",
    "TicketEscalationsCount": "escalated support tickets count",
    "AvgSignalStrengthPct": "average network signal strength",
    "CallDropRatePct": "call drop rate percentage",
    "NetworkDowntimeHrs": "network downtime hours experienced",
    "AvgInternetSpeedMbps": "average internet speed (Mbps)",
    "CoverageRating": "network coverage satisfaction rating",
    "MobileAppSessionsPerMonth": "mobile app session activity",
    "WebsiteLoginFrequency": "website portal login activity",
    "RewardPoints": "accumulated reward points",
    "ReferralCount": "customer referral count",
    "MarketingEmailOpenRatePct": "marketing email open engagement",
}


def _format_business_meaning(feat_name: str, impact: float, val=None) -> str:
    """
    Format business meaning dynamically based on feature name, impact direction, and value.
    Fixes capitalization and prevents contradictory static descriptors (e.g. 'low satisfaction' when score is high).
    """
    is_risk = impact > 0

    if feat_name == "CustomerSatisfactionScore":
        if val is not None and val <= 2.0:
            return "low customer satisfaction rating"
        elif val is not None and val >= 4.0:
            return "high customer satisfaction rating"
        return "low customer satisfaction rating" if is_risk else "high customer satisfaction rating"

    if feat_name == "Tenure_Months":
        if val is not None:
            if val >= 24:
                return "long customer tenure"
            elif val < 12:
                return "short customer tenure in months"
        return "short customer tenure in months" if is_risk else "long customer tenure"


    if feat_name == "ContractType_Two Year":
        return "two-year contract commitment" if (val == 1.0 or val is True) else "lack of long-term contract commitment"

    if feat_name == "ContractType_One Year":
        return "one-year contract commitment" if (val == 1.0 or val is True) else "lack of annual contract commitment"

    if feat_name in BUSINESS_MEANINGS:
        return BUSINESS_MEANINGS[feat_name]

    # Clean fallback for One-Hot or unlisted feature names (consistent lower case)
    cleaned = feat_name.replace("_", " ").strip()
    return cleaned.lower()


def explain_prediction(customer_features: dict, model_key: str = "xgboost", top_n: int = 5) -> list:
    """
    Generate SHAP explanations for customer predictions using Rutvik's Explainable_AI module.
    Defaults to model_key="xgboost" (fast, deterministic TreeExplainer).
    """
    try:
        from analysis.local_explanation import explain_prediction as explain_shap_local
        from preprocessing.preprocessing import XGBoostFeatureSchema

        schema = XGBoostFeatureSchema()
        raw_df = pd.DataFrame([customer_features])
        for col in schema.categorical_cols:
            if col not in raw_df.columns:
                raw_df[col] = "Unknown"
        for col in schema.numeric_cols:
            if col not in raw_df.columns:
                raw_df[col] = 0

        res = explain_shap_local(model_key=model_key, customer=raw_df, top_k=top_n, save_outputs=False)

        drivers = res.get("top_positive_drivers", []) + res.get("top_negative_drivers", [])
        if not drivers:
            drivers = res.get("features", [])

        factors = []
        for item in drivers:
            feat_name = item["feature"]
            impact = item["shap_value"]
            val = item.get("value")
            b_meaning = _format_business_meaning(feat_name, impact, val)
            factors.append({
                "feature": feat_name,
                "impact": round(float(impact), 4),
                "business_meaning": b_meaning,
                "value": val,
                "direction": item.get("direction", "increases_churn_risk" if impact > 0 else "decreases_churn_risk")
            })

        # Sort by absolute impact magnitude and take top_n
        factors.sort(key=lambda x: abs(x["impact"]), reverse=True)
        return factors[:top_n]
    except Exception as exc:
        logger.error(
            "🚨 CRITICAL WARNING: Rutvik's Explainable_AI local explanation module failed (%s)! "
            "Falling back to DeepExplainer calculation.",
            exc,
            exc_info=True,
        )
        import torch
        import shap
        from model import get_device

        preprocessor, pytorch_model = _get_preprocessor_and_model()
        df = _prepare_input_df(customer_features, preprocessor)
        X = preprocessor.transform(df)

        device = get_device()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        bg_tensor = torch.zeros((5, X_tensor.shape[1]), dtype=torch.float32).to(device)
        try:
            explainer = shap.DeepExplainer(pytorch_model, bg_tensor)
            raw_shap = explainer.shap_values(X_tensor)
            shap_vals = np.array(raw_shap).squeeze()
        except Exception:
            explainer = shap.Explainer(pytorch_model, bg_tensor.cpu().numpy())
            raw_shap = explainer(X_tensor.cpu().numpy())
            shap_vals = np.array(raw_shap.values).squeeze()

        feature_names = preprocessor.dummy_columns
        factors = []
        for idx, impact in enumerate(shap_vals):
            feat_name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
            b_meaning = _format_business_meaning(feat_name, float(impact))
            factors.append({
                "feature": feat_name,
                "impact": round(float(impact), 4),
                "business_meaning": b_meaning,
            })
        factors.sort(key=lambda x: abs(x["impact"]), reverse=True)
        return factors[:top_n]



