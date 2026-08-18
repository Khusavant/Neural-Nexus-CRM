#!/usr/bin/env python3
"""
Supervised Learning Pipeline — Customer Churn Prediction Engine
Loads the champion model (final_model.pkl), feature schema (model_columns.pkl),
and F2-optimal decision threshold (churn_threshold.pkl) to make real-time
single-record or batch predictions with risk stratification and retention triggers.
"""

import os
import sys
import json
import argparse
import joblib
import numpy as np
import pandas as pd


def get_base_dir():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(current_dir, ".."))


class ChurnPredictor:
    def __init__(self, models_dir=None):
        if models_dir is None:
            models_dir = os.path.join(get_base_dir(), "models")

        self.model_path = os.path.join(models_dir, "final_model.pkl")
        self.cols_path = os.path.join(models_dir, "model_columns.pkl")
        self.scaler_path = os.path.join(models_dir, "scaler.pkl")
        self.thresh_path = os.path.join(models_dir, "churn_threshold.pkl")

        if not os.path.exists(self.model_path) or not os.path.exists(self.cols_path):
            raise FileNotFoundError(
                f"Model artifacts missing in {models_dir}. Please run train.py first."
            )

        self.model = joblib.load(self.model_path)
        self.columns = joblib.load(self.cols_path)
        self.scaler = joblib.load(self.scaler_path) if os.path.exists(self.scaler_path) else None
        self.threshold = (
            joblib.load(self.thresh_path) if os.path.exists(self.thresh_path) else 0.5
        )

        # Categorical columns that were one-hot encoded
        self.cat_cols = [
            "Gender", "MaritalStatus", "Occupation", "IncomeGroup", "Education",
            "Region", "CityType", "ContractType", "PlanType", "InternetType",
            "VoicePlan", "SMSPlan", "OTTSubscription", "InternationalCalling",
            "FamilyPlan", "PaymentMethod", "AutoPay", "LoyaltyProgramMember",
            "PromotionAcceptance"
        ]

    def _preprocess_input(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Encodes raw input dataframe to match training feature space exactly."""
        df = df_raw.copy()

        # Remove Churn or ID columns if present
        for col in ["Churn", "CustomerID", "customer_id", "id"]:
            if col in df.columns:
                df = df.drop(columns=[col])

        # Ensure all required categoricals exist
        for col in self.cat_cols:
            if col in df.columns:
                df[col] = df[col].astype(str)

        # One-hot encode with drop_first=True
        present_cats = [c for c in self.cat_cols if c in df.columns]
        df_enc = pd.get_dummies(df, columns=present_cats, drop_first=True)

        # Reindex to ensure identical feature ordering and fill missing dummy columns with 0
        df_aligned = df_enc.reindex(columns=self.columns, fill_value=0)
        return df_aligned

    def assign_risk_category(self, prob: float) -> tuple:
        """Assigns risk tier, color indicator, and retention strategy."""
        if prob >= 0.70:
            return (
                "Critical Risk",
                "High-touch VIP outreach, 20% loyalty retention discount, dedicated account manager.",
            )
        elif prob >= self.threshold:
            return (
                "High Risk",
                "Targeted promotional bundle, speed/data upgrade offer, priority customer care.",
            )
        elif prob >= 0.25:
            return (
                "Medium Risk",
                "Engagement push, proactive CSAT check-in, app loyalty reward reminder.",
            )
        else:
            return (
                "Low Risk (Healthy)",
                "Standard engagement, cross-sell/up-sell opportunities.",
            )

    def predict_single(self, customer_dict: dict) -> dict:
        """Scores a single customer record passed as a dictionary."""
        df_single = pd.DataFrame([customer_dict])
        df_processed = self._preprocess_input(df_single)

        if hasattr(self.model, "predict_proba"):
            churn_prob = float(self.model.predict_proba(df_processed)[0, 1])
        elif hasattr(self.model, "decision_function"):
            score = float(self.model.decision_function(df_processed)[0])
            churn_prob = float(1.0 / (1.0 + np.exp(-score)))
        else:
            churn_prob = float(self.model.predict(df_processed)[0])

        is_churn = bool(churn_prob >= self.threshold)
        risk_tier, action = self.assign_risk_category(churn_prob)

        return {
            "churn_probability": round(churn_prob, 4),
            "churn_probability_pct": f"{churn_prob * 100:.2f}%",
            "churn_prediction": 1 if is_churn else 0,
            "churn_prediction_label": "Will Churn" if is_churn else "Will Stay",
            "decision_threshold": round(self.threshold, 4),
            "risk_tier": risk_tier,
            "retention_strategy": action,
        }

    def predict_batch(self, df_batch: pd.DataFrame) -> pd.DataFrame:
        """Scores an entire batch DataFrame and attaches predictions."""
        df_processed = self._preprocess_input(df_batch)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(df_processed)[:, 1]
        elif hasattr(self.model, "decision_function"):
            scores = self.model.decision_function(df_processed)
            probs = 1.0 / (1.0 + np.exp(-scores))
        else:
            probs = self.model.predict(df_processed)

        preds = (probs >= self.threshold).astype(int)

        result_df = df_batch.copy()
        result_df["Churn_Probability"] = np.round(probs, 4)
        result_df["Churn_Prediction"] = preds
        result_df["Churn_Status"] = np.where(preds == 1, "Will Churn", "Will Stay")

        tiers, actions = [], []
        for p in probs:
            t, a = self.assign_risk_category(p)
            tiers.append(t)
            actions.append(a)

        result_df["Risk_Tier"] = tiers
        result_df["Recommended_Action"] = actions
        return result_df


def get_sample_customer():
    """Returns a realistic synthetic customer profile for testing."""
    return {
        "Gender": "Female",
        "Age": 45,
        "MaritalStatus": "Single",
        "Dependents": 0,
        "Occupation": "Salaried",
        "IncomeGroup": "Lower-Mid",
        "Education": "Bachelor",
        "Region": "North",
        "CityType": "Urban",
        "ContractType": "Month-to-Month",
        "PlanType": "Prepaid",
        "InternetType": "Fiber",
        "VoicePlan": "Yes",
        "SMSPlan": "No",
        "OTTSubscription": "No",
        "InternationalCalling": "No",
        "FamilyPlan": "No",
        "Tenure_Months": 3,
        "MonthlyCharges": 89.5,
        "MonthlyCallMinutes": 120,
        "MonthlySMS": 15,
        "MonthlyDataUsageGB": 35.0,
        "PeakHourUsagePct": 65.0,
        "RoamingUsageMinutes": 0,
        "InternationalCallsCount": 0,
        "NightUsagePct": 30.0,
        "WeekendUsagePct": 40.0,
        "AvgSessionDurationMin": 18.5,
        "ActiveDaysPerMonth": 22,
        "PaymentMethod": "Credit Card",
        "AutoPay": "No",
        "LatePaymentsCount": 2,
        "OutstandingBalance": 120.0,
        "DiscountReceivedPct": 5.0,
        "RechargeFrequency": 1,
        "LastRechargeAmount": 90.0,
        "PaymentDelayDays": 8,
        "BillingComplaintsCount": 2,
        "NumComplaints": 4,
        "ComplaintResolutionTimeHrs": 48.0,
        "CustomerSatisfactionScore": 2,
        "SupportCallsCount": 5,
        "TicketEscalationsCount": 2,
        "AvgSignalStrengthPct": 55.0,
        "CallDropRatePct": 6.8,
        "NetworkDowntimeHrs": 12.0,
        "AvgInternetSpeedMbps": 25.0,
        "CoverageRating": 2,
        "MobileAppSessionsPerMonth": 4,
        "WebsiteLoginFrequency": 2,
        "LoyaltyProgramMember": "No",
        "RewardPoints": 120,
        "ReferralCount": 0,
        "MarketingEmailOpenRatePct": 10.0,
        "PromotionAcceptance": "No",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Supervised Learning — Churn Prediction Inference Engine"
    )
    parser.add_argument("--csv", type=str, help="Path to input CSV file for batch inference")
    parser.add_argument("--out", type=str, help="Path to output CSV file for batch results")
    parser.add_argument("--json", type=str, help="JSON string of customer attributes")
    parser.add_argument("--sample", action="store_true", help="Run prediction on sample customer")

    args = parser.parse_args()
    predictor = ChurnPredictor()

    if args.csv:
        print(f"[*] Reading batch data from: {args.csv}")
        df_input = pd.read_csv(args.csv)
        results = predictor.predict_batch(df_input)
        out_path = args.out if args.out else "batch_churn_predictions.csv"
        results.to_csv(out_path, index=False)
        print(f"[+] Batch predictions successfully exported to: {out_path}")
        print(f"    Total customers scored: {len(results)}")
        print(f"    Predicted Churners: {(results['Churn_Prediction'] == 1).sum()} ({(results['Churn_Prediction'] == 1).mean():.2%})")

    elif args.json:
        customer_dict = json.loads(args.json)
        res = predictor.predict_single(customer_dict)
        print(json.dumps(res, indent=2))

    else:
        # Run demo sample customer
        print("\n" + "=" * 65)
        print("RUNNING DEMO PREDICTION ON SAMPLE HIGH-RISK CUSTOMER")
        print("=" * 65)
        sample_cust = get_sample_customer()
        res = predictor.predict_single(sample_cust)
        print(json.dumps(res, indent=2))
        print("=" * 65)


if __name__ == "__main__":
    main()
