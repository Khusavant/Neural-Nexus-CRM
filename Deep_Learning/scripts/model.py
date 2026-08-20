"""
model.py
--------
Shared code for the Customer Churn Prediction project:

1. ChurnMLP        - the baseline PyTorch model architecture.
2. Preprocessing    - fitting / saving / loading the encoding + scaling pipeline,
                       so that train.py, evaluate.py, and predict.py all transform
                       raw customer data in EXACTLY the same way.

Keeping this logic in one shared module (instead of copy-pasting it into every
script) avoids train/serve skew: the biggest source of silent bugs in ML
projects is when the preprocessing used at inference time doesn't quite match
what was used at training time.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

TARGET_COL = "Churn"

# Columns that identify a record but must never be used as a predictive feature.
# Preprocessor drops these (if present) before splitting into categorical/numeric
# columns, so an ID column can't accidentally get one-hot-encoded into the model
# (which would both leak identity into training and blow up the feature count).
ID_COLS = ("CustomerID",)


class ChurnMLP(nn.Module):
    """
    A simple baseline Multi-Layer Perceptron for binary churn classification.

        Input(input_dim) -> Linear(64) -> ReLU -> Linear(32) -> ReLU -> Linear(1)

    The output is a single raw logit (no sigmoid applied here). Use
    torch.sigmoid(logits) to convert to a probability, or pair the raw
    logits directly with nn.BCEWithLogitsLoss during training.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)


class ChurnMLPImproved(nn.Module):
    """
    Regularized variant of ChurnMLP, added to address the overfitting seen in
    the baseline (training loss keeps falling while validation loss rises).

        Input(input_dim) -> Linear(h1) -> ReLU -> BatchNorm -> Dropout(p)
                          -> Linear(h2) -> ReLU -> BatchNorm -> Dropout(p)
                          -> Linear(1)

    Same overall shape and output convention as ChurnMLP (single raw logit,
    no sigmoid applied) so it's a drop-in replacement wherever ChurnMLP is
    used. hidden_dims and dropout are configurable via config.Config rather
    than hardcoded, so different capacities/dropout rates can be compared
    directly in notebooks/experiments.ipynb.
    """

    def __init__(self, input_dim: int, hidden_dims=(64, 32), dropout: float = 0.3):
        super().__init__()
        h1, h2 = hidden_dims
        self.network = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.BatchNorm1d(h1),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.BatchNorm1d(h2),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x):
        return self.network(x)


class Preprocessor:
    """
    Wraps the full feature-preparation pipeline:
      - splits raw columns into categorical vs numeric
      - one-hot encodes categorical columns
      - scales numeric + encoded columns with a StandardScaler fit on training data

    This object is fit once (in train.py) and then saved to disk so that
    evaluate.py and predict.py can load the *exact* same transformation instead
    of re-deriving it (which could silently drift, e.g. if a rare category is
    missing from a new batch of data).
    """

    def __init__(self):
        self.categorical_cols = None
        self.numeric_cols = None
        self.dummy_columns = None  # full set of one-hot column names seen at fit time
        self.scaler = None
        self.feature_names_ = None

    def fit_transform(self, df: pd.DataFrame):
        drop_cols = [c for c in (TARGET_COL, *ID_COLS) if c in df.columns]
        feature_df = df.drop(columns=drop_cols)
        self.categorical_cols = feature_df.select_dtypes(include="object").columns.tolist()
        self.numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()

        X_categorical = pd.get_dummies(df[self.categorical_cols], drop_first=True)
        X_numeric = df[self.numeric_cols].copy()
        X = pd.concat([X_numeric, X_categorical], axis=1)

        self.dummy_columns = X.columns.tolist()
        self.feature_names_ = X.columns.tolist()

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        y = (df[TARGET_COL].astype(str).str.strip().str.lower() == "yes").astype(int)
        return X_scaled, y

    def transform(self, df: pd.DataFrame):
        """Transform new raw data using the already-fitted encoding + scaler."""
        X_categorical = pd.get_dummies(df[self.categorical_cols], drop_first=True)
        X_numeric = df[self.numeric_cols].copy()
        X = pd.concat([X_numeric, X_categorical], axis=1)

        # Align columns to exactly what was seen during fit_transform:
        # - any category missing from this batch gets a 0 column
        # - any unexpected category is dropped
        X = X.reindex(columns=self.dummy_columns, fill_value=0)

        X_scaled = self.scaler.transform(X)
        return X_scaled

    def save(self, path):
        path = Path(path)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def get_device():
    """Automatically use GPU if available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
