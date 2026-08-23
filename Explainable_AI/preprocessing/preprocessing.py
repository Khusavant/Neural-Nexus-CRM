"""
preprocessing.py
-----------------
Reuses the EXACT training-time preprocessing for each model. Never fits a
new scaler/encoder at inference time.

MLP:
    Deep_Learning/scripts/model.py::Preprocessor is a fitted object saved to
    Deep_Learning/models/preprocessor.pkl. We load it and call .transform().
    No reimplementation — the real class is imported directly.

XGBoost:
    The training notebook (Supervised_Learning) never saved a fitted
    encoder — it called pd.get_dummies(df, columns=cat_cols, drop_first=True)
    inline. There is nothing to "load" for this step. What we CAN do safely
    is reproduce that exact call (same dataset, same drop_first=True) and
    reindex to the fitted model's own feature list, which we cached in
    models/xgboost_feature_names.json after verifying it matches the 78
    feature names embedded in xgboost.pkl byte-for-byte.

    This is reindex-to-known-columns, not fit_transform() on new data — the
    categories, their order, and which category is dropped all come from the
    cached list, not from whatever raw_df happens to contain.
"""

import json
import sys
from pathlib import Path

import pandas as pd

import config
from utils.exceptions import ModelArtifactNotFoundError, InvalidCustomerInputError


# --------------------------------------------------------------------------- #
# XGBoost-side encoding (deterministic reindex, no new fitting)
# --------------------------------------------------------------------------- #

class XGBoostFeatureSchema:
    """Loads the cached, verified feature list for the XGBoost model."""

    def __init__(self, schema_path: Path = config.XGBOOST_FEATURE_NAMES_PATH):
        if not schema_path.exists():
            raise ModelArtifactNotFoundError("XGBoost feature schema", schema_path)
        with open(schema_path) as f:
            schema = json.load(f)
        self.categorical_cols = schema["categorical_cols"]
        self.numeric_cols = schema["numeric_cols"]
        self.feature_names = schema["feature_names"]

    def transform(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        raw_df: one or more raw customer rows, same raw schema as
        data/Cleaned_dataset.csv (no 'Churn' column).

        Returns a DataFrame with exactly self.feature_names as columns, in
        that order — safe to hand to the XGBoost booster.
        """
        missing = set(self.categorical_cols + self.numeric_cols) - set(raw_df.columns)
        if missing:
            raise InvalidCustomerInputError(
                f"Customer record is missing required raw columns: {sorted(missing)}"
            )

        encoded_cat = pd.get_dummies(raw_df[self.categorical_cols], drop_first=False)
        numeric = raw_df[self.numeric_cols].copy()
        X = pd.concat([numeric, encoded_cat], axis=1)

        # Reindex to the fitted model's exact column set: any category not
        # seen in this batch gets a 0 column; any unexpected column is
        # dropped. This mirrors Deep_Learning's Preprocessor.transform().
        X = X.reindex(columns=self.feature_names, fill_value=0)
        return X


# --------------------------------------------------------------------------- #
# MLP-side encoding (load the real fitted Preprocessor, never refit)
# --------------------------------------------------------------------------- #

def _import_real_mlp_module():
    """
    Imports Deep_Learning/scripts/model.py directly so unpickling
    preprocessor.pkl / best_model.pt resolves to the REAL ChurnMLP /
    ChurnMLPImproved / Preprocessor classes that produced them, not a
    reimplementation that could silently drift.
    """
    scripts_dir = str(config.DEEP_LEARNING_SCRIPTS_DIR)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import model as dl_model  # Deep_Learning/scripts/model.py
    return dl_model


def load_mlp_preprocessor():
    """Loads the fitted Preprocessor used to train best_model.pt."""
    dl_model = _import_real_mlp_module()
    path = config.MLP_PREPROCESSOR_PATH
    if not path.exists():
        raise ModelArtifactNotFoundError("MLP preprocessor", path)
    return dl_model.Preprocessor.load(path)


def mlp_transform(raw_df: pd.DataFrame):
    """raw_df -> scaled numpy array, using the real fitted Preprocessor."""
    preprocessor = load_mlp_preprocessor()
    return preprocessor.transform(raw_df)


# --------------------------------------------------------------------------- #
# Shared reference/background data (reused in place, never duplicated)
# --------------------------------------------------------------------------- #

def load_dataset() -> pd.DataFrame:
    if not config.DATASET_PATH.exists():
        raise ModelArtifactNotFoundError("Reference dataset", config.DATASET_PATH)
    return pd.read_csv(config.DATASET_PATH)


def load_background_sample(n: int = None, seed: int = None) -> pd.DataFrame:
    """
    Draws a small background sample live from the existing dataset for SHAP's
    reference distribution. Sampled in memory only — never written to disk
    as a second copy of the dataset.
    """
    n = n or config.BACKGROUND_SAMPLE_SIZE
    seed = seed if seed is not None else config.RANDOM_SEED
    df = load_dataset()
    sample = df.drop(columns=[config.TARGET_COL]).sample(
        n=min(n, len(df)), random_state=seed
    )
    return sample.reset_index(drop=True)


def get_customer_row(customer_index: int) -> pd.DataFrame:
    """Fetches a single raw customer row (by row index) from the real dataset."""
    df = load_dataset()
    if customer_index < 0 or customer_index >= len(df):
        raise InvalidCustomerInputError(
            f"customer_index {customer_index} out of range (dataset has {len(df)} rows)"
        )
    row = df.drop(columns=[config.TARGET_COL]).iloc[[customer_index]].reset_index(drop=True)
    return row
