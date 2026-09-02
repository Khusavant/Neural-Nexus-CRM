"""
seed.py

Populate crm.db with customer records extracted directly in strict 1-to-1 sequential order from
data/Cleaned_dataset.csv, evaluated through real Supervised Learning (XGBoost) and
Unsupervised Learning (K-Means) models using fast vectorized batch inference.
"""

import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure backend is in sys.path first
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent.parent
EXPLAINABLE_AI_DIR = PROJECT_ROOT / "Explainable_AI"

if str(BACKEND_DIR) not in sys.path:
    sys.path.append(str(BACKEND_DIR))

from database import Base, SessionLocal, engine
from db_models import Customer


# Now add EXPLAINABLE_AI_DIR for model bridge
if str(EXPLAINABLE_AI_DIR) not in sys.path:
    sys.path.insert(0, str(EXPLAINABLE_AI_DIR))

from real_data_bridge import _get_supervised_model, _get_kmeans_artifacts
from preprocessing.preprocessing import XGBoostFeatureSchema

FIRST_NAMES = [
    "Priya", "James", "Ananya", "Liam", "Fatima", "Arjun", "Sofia", "Rohan", "Mei", "David",
    "Kavya", "Lucas", "Aisha", "Tanaka", "Yemi", "Natasha", "Omar", "Divya", "Carlos", "Sarah",
    "Aarav", "Elena", "Marcus", "Zahra", "Vikram", "Chloe", "Mateo", "Siddharth", "Aaliyah", "Gabriel",
    "Nisha", "Ethan", "Zeynep", "Rahul", "Amara", "Tariq", "Jessica", "Aditya", "Freya", "Kenji",
    "Pooja", "Daniel", "Leila", "Suresh", "Hannah", "Diego", "Maya", "Alexander", "Zara", "Benjamin"
]

LAST_NAMES = [
    "Sharma", "Okafor", "Patel", "Chen", "Al-Rashid", "Nair", "Mendez", "Verma", "Lin", "Osei",
    "Krishnan", "Ferreira", "Ibrahim", "Hiroshi", "Adeyemi", "Ivanova", "Hassan", "Krishnamurthy", "Ruiz", "O'Brien",
    "Gupta", "Santos", "Kim", "Singh", "Johnson", "Wong", "Rodriguez", "Joshi", "Bello", "Silva",
    "Reddy", "Mueller", "Mehta", "Ali", "Dubois", "Kumar", "Fernandez", "Kapoor", "Takahashi", "Nowak",
    "Rao", "Gomez", "Kowalski", "Chowdhury", "Bernard", "Yilmaz", "Deshmukh", "Costa", "Venkatesh", "Taylor"
]

import gc

STATUSES = ["not_contacted", "email_sent", "call_scheduled", "resolved"]
STATUS_WEIGHTS = [0.60, 0.20, 0.10, 0.10]


def seed(num_records: int = 2000, chunk_size: int = 2000):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        existing_count = db.query(Customer).count()
        if existing_count == num_records:
            print(f"ℹ️ Database already contains exact {existing_count:,} records — skipping seed.")
            return

        if existing_count > 0:
            print(f"Resetting database to {num_records:,} demo records...")
            db.query(Customer).delete()
            db.commit()

        dataset_path = PROJECT_ROOT / "data" / "Cleaned_dataset.csv"
        print(f"Loading raw records in streaming chunks of {chunk_size:,} from {dataset_path}...")

        schema = XGBoostFeatureSchema()
        xgb_model = _get_supervised_model()
        kmeans, scaler, segment_labels = _get_kmeans_artifacts()
        feat_names_45 = list(scaler.feature_names_in_)

        random.seed(42)
        base_time = datetime.now(timezone.utc)
        global_counter = 0

        for df_chunk in pd.read_csv(dataset_path, chunksize=chunk_size):
            if num_records is not None and global_counter >= num_records:
                break

            if num_records is not None and (global_counter + len(df_chunk)) > num_records:
                df_chunk = df_chunk.head(num_records - global_counter)

            df_raw_features = df_chunk.drop(columns=["Churn"], errors="ignore")

            # Batch inference on 20k chunk
            X_xgb = schema.transform(df_raw_features)
            xgb_probs = xgb_model.predict_proba(X_xgb)[:, 1] if xgb_model is not None else np.zeros(len(df_raw_features))

            df_45 = pd.get_dummies(df_raw_features, columns=["Gender", "IncomeGroup", "CityType"])
            for col in feat_names_45:
                if col not in df_45.columns:
                    df_45[col] = 0
            df_45 = df_45[feat_names_45]
            X_kmeans = scaler.transform(df_45)
            cluster_ids = kmeans.predict(X_kmeans)

            customers = []
            for i in range(len(df_raw_features)):
                global_counter += 1
                cid = f"CUST-{global_counter:05d}"
                name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
                raw_dict = df_raw_features.iloc[i].to_dict()

                prob = round(float(xgb_probs[i]), 4)
                if prob >= 0.7:
                    risk_tier = "High"
                elif prob >= 0.45:
                    risk_tier = "Medium"
                else:
                    risk_tier = "Low"

                c_id = str(int(cluster_ids[i]))
                segment_info = segment_labels.get(c_id, {"name": f"Segment {c_id}"})
                segment_name = segment_info.get("name", f"Segment {c_id}")

                status = random.choices(STATUSES, weights=STATUS_WEIGHTS, k=1)[0]
                if status != "not_contacted":
                    days_ago = random.randint(1, 30)
                    contacted_at = (base_time - timedelta(days=days_ago)).isoformat()
                else:
                    contacted_at = None

                clean_feat = {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in raw_dict.items()}

                customers.append({
                    "customer_id": cid,
                    "name": name,
                    "risk_tier": risk_tier,
                    "churn_probability": prob,
                    "segment_name": segment_name,
                    "last_contacted_at": contacted_at,
                    "retention_status": status,
                    "features_json": json.dumps(clean_feat),
                })

            db.bulk_insert_mappings(Customer, customers)
            db.commit()
            print(f"  ✓ Processed and committed chunk ({global_counter:,} total records)...")

            del customers, df_chunk, df_raw_features, X_xgb, df_45, X_kmeans, cluster_ids
            gc.collect()

        total = db.query(Customer).count()
        high = db.query(Customer).filter(Customer.risk_tier == "High").count()
        medium = db.query(Customer).filter(Customer.risk_tier == "Medium").count()
        low = db.query(Customer).filter(Customer.risk_tier == "Low").count()

        print(f"✓ Successfully seeded {total:,} dataset customer records into crm.db!")
        print(f"  🔥 High Risk:   {high:,}")
        print(f"  ⚠️  Medium Risk: {medium:,}")
        print(f"  🟢 Low Risk:    {low:,}")
    finally:
        db.close()


if __name__ == "__main__":
    seed()
