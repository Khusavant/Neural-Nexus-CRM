"""
exceptions.py
-------------
Explicit exception types so callers (and FastAPI error handlers) can tell
"model artifact missing" apart from "bad customer input" apart from
"SHAP couldn't build an explainer" at a glance.
"""


class ShapLayerError(Exception):
    """Base class for every error raised by the Explainable_AI module."""


class ModelArtifactNotFoundError(ShapLayerError):
    """Raised when a configured model/preprocessor path doesn't exist on disk."""

    def __init__(self, name: str, path):
        self.name = name
        self.path = path
        super().__init__(
            f"{name} artifact not found at '{path}'. This module never trains "
            f"or fabricates model files — point config.py at the real artifact."
        )


class ModelNotSupportedError(ShapLayerError):
    """Raised when a model key has no wired-up explainer yet (e.g. 'logistic')."""

    def __init__(self, model_key: str, reason: str = ""):
        self.model_key = model_key
        msg = f"No explainer is wired up for model '{model_key}'."
        if reason:
            msg += f" {reason}"
        super().__init__(msg)


class FeatureMismatchError(ShapLayerError):
    """Raised when a customer record can't be aligned to the model's expected features."""


class InvalidCustomerInputError(ShapLayerError):
    """Raised when a customer record is missing required raw columns or has bad values."""
