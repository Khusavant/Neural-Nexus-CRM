"""
config.py
---------
Single place for every path the SHAP layer needs. Every path here points at
an artifact that ALREADY EXISTS in the project (verified by inspection) —
nothing is assumed or invented.

Layout assumed (relative to the repo root):

    Neural-nexus-customer-churn-platform/
    ├── data/
    │   └── Cleaned_dataset.csv              <- real training data (reused as SHAP background)
    ├── Deep_Learning/
    │   ├── scripts/model.py                 <- ChurnMLP / ChurnMLPImproved / Preprocessor (REUSED, not copied)
    │   └── models/
    │       ├── best_model.pt                <- the actual "mlp.pt" artifact (trained checkpoint)
    │       └── preprocessor.pkl             <- fitted Preprocessor for the MLP
    └── Explainable_AI/                      <- this module
        ├── xgboost.pkl                      <- uploaded XGBoost artifact (verified against Cleaned_dataset.csv)
        └── models/xgboost_feature_names.json

If your real repo places things elsewhere, change ONLY the constants below —
nothing downstream should need to know about file layout.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Root paths
# --------------------------------------------------------------------------- #
THIS_DIR = Path(__file__).resolve().parent          # .../Explainable_AI
PROJECT_ROOT = THIS_DIR.parent                       # .../Neural-nexus-customer-churn-platform

# --------------------------------------------------------------------------- #
# Existing artifacts (DO NOT retrain / regenerate these)
# --------------------------------------------------------------------------- #

# XGBoost — trained artifact you supplied directly. Verified: the 78 feature
# names embedded in this booster match pd.get_dummies(Cleaned_dataset.csv,
# drop_first=True) exactly.
XGBOOST_MODEL_PATH = THIS_DIR / "xgboost.pkl"

# Feature order for the XGBoost model. This is NOT a fitted artifact (the
# training notebook never saved one) — it is a deterministic re-derivation
# of pd.get_dummies(df, columns=cat_cols, drop_first=True) on the same
# dataset, cached once here and byte-verified against xgboost.pkl's own
# embedded feature names (78/78 match). See scripts/derive_xgb_features.py.
XGBOOST_FEATURE_NAMES_PATH = THIS_DIR / "models" / "xgboost_feature_names.json"

# MLP — the project's real "mlp.pt" equivalent. Full checkpoint dict:
# {"model_state_dict", "input_dim", "config", "architecture", ...}
MLP_MODEL_PATH = PROJECT_ROOT / "Deep_Learning" / "models" / "best_model.pt"

# Fitted preprocessor for the MLP (one-hot + StandardScaler), produced by
# Deep_Learning/scripts/train.py and reused as-is.
MLP_PREPROCESSOR_PATH = PROJECT_ROOT / "Deep_Learning" / "models" / "preprocessor.pkl"

# Held-out test tensors saved by train.py — handy for local-explanation demos.
MLP_TEST_DATA_PATH = PROJECT_ROOT / "Deep_Learning" / "models" / "test_data.pt"

# Architecture + Preprocessor class definitions — imported directly rather
# than duplicated, so the SHAP layer can never drift from what actually
# produced best_model.pt / preprocessor.pkl.
DEEP_LEARNING_SCRIPTS_DIR = PROJECT_ROOT / "Deep_Learning" / "scripts"

# Reference dataset — reused in place, never copied.
DATASET_PATH = PROJECT_ROOT / "data" / "Cleaned_dataset.csv"
TARGET_COL = "Churn"

# --------------------------------------------------------------------------- #
# Logistic Regression — NOT WIRED UP
# --------------------------------------------------------------------------- #
# No logistic.pkl exists anywhere in the project (confirmed: not on disk,
# not in git history). Per instruction, nothing is retrained or fabricated
# to fill this gap. The path below is left as a placeholder so that dropping
# a real artifact in later requires touching only this one line + enabling
# LinearExplainer in explainers/shap_explainer.py.
LOGISTIC_MODEL_PATH = None  # e.g. THIS_DIR / "logistic.pkl", once it exists

# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
OUTPUTS_DIR = THIS_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
EXPLANATIONS_DIR = OUTPUTS_DIR / "explanations"

# --------------------------------------------------------------------------- #
# SHAP background sample size (drawn live from DATASET_PATH, never cached
# to disk as a separate copy of the dataset)
# --------------------------------------------------------------------------- #
BACKGROUND_SAMPLE_SIZE = 100
RANDOM_SEED = 42
