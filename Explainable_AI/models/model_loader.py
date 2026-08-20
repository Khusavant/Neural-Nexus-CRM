"""
model_loader.py
----------------
Loads existing trained artifacts only. Never trains, never fits, never
writes a model file. Models are cached as process-wide singletons so
FastAPI doesn't reload them on every request.

Supported model keys: "xgboost", "mlp".
"logistic" is intentionally NOT here — no logistic.pkl exists in the
project (verified: absent from disk and from git history). Calling
get_model("logistic") raises ModelNotSupportedError rather than silently
returning nothing or fabricating a model.
"""

import pickle
import sys
from functools import lru_cache

import config
from utils.exceptions import ModelArtifactNotFoundError, ModelNotSupportedError


# --------------------------------------------------------------------------- #
# XGBoost
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def load_xgboost_model():
    """Loads the uploaded xgboost.pkl. Raises clearly if it isn't there."""
    path = config.XGBOOST_MODEL_PATH
    if not path.exists():
        raise ModelArtifactNotFoundError("XGBoost model", path)
    try:
        import joblib
        return joblib.load(path)
    except ImportError:
        with open(path, "rb") as f:
            return pickle.load(f)


# --------------------------------------------------------------------------- #
# MLP (PyTorch)
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def load_mlp_model():
    """
    Loads Deep_Learning/models/best_model.pt (the project's real "mlp.pt")
    and reconstructs the exact architecture recorded in the checkpoint
    ("ChurnMLP" or "ChurnMLPImproved"), matching Deep_Learning/scripts/
    predict.py::load_model() exactly so behaviour can't drift between the
    training project and this SHAP layer.
    """
    import torch

    path = config.MLP_MODEL_PATH
    if not path.exists():
        raise ModelArtifactNotFoundError("MLP model", path)

    scripts_dir = str(config.DEEP_LEARNING_SCRIPTS_DIR)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from model import ChurnMLP, ChurnMLPImproved, get_device

    device = get_device()
    checkpoint = torch.load(path, map_location=device, weights_only=False)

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
    return model


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #

_SUPPORTED = {"xgboost", "mlp"}


def get_model(model_key: str):
    model_key = model_key.lower()
    if model_key == "xgboost":
        return load_xgboost_model()
    if model_key == "mlp":
        return load_mlp_model()
    if model_key == "logistic":
        raise ModelNotSupportedError(
            "logistic",
            reason=(
                "No logistic.pkl exists in the project (verified absent from "
                "disk and git history). Set config.LOGISTIC_MODEL_PATH and "
                "add a branch here once a real trained artifact is provided."
            ),
        )
    raise ModelNotSupportedError(model_key, reason=f"Supported models: {sorted(_SUPPORTED)}")
