"""
linear_explainer.py
--------------------
Placeholder for shap.LinearExplainer against a Logistic Regression model.

NOT IMPLEMENTED: no logistic.pkl exists anywhere in the project (verified
absent from disk and git history), and this module does not train or
fabricate one. This file exists only so the integration point is obvious
once a real trained artifact is supplied.

To wire this up later:
  1. Save the fitted LogisticRegression from Supervised_Learning's notebook,
     e.g. joblib.dump(models["Logistic Regression"], "logistic.pkl").
  2. Set config.LOGISTIC_MODEL_PATH to that file.
  3. Add a "logistic" branch to models/model_loader.py::get_model().
  4. Implement build_explainer()/compute_shap_values() below, mirroring
     tree_explainer.py but using the SCALED features (Logistic Regression
     in the training notebook was fit on StandardScaler output, same as
     the MLP's preprocessing — reuse preprocessing.mlp_transform-style
     scaling, or the notebook's own scaler.pkl if one is exported).
"""

from utils.exceptions import ModelNotSupportedError


def build_explainer():
    raise ModelNotSupportedError(
        "logistic",
        reason="No logistic.pkl artifact exists yet. See module docstring for how to wire this up.",
    )


def compute_shap_values(raw_df):
    raise ModelNotSupportedError(
        "logistic",
        reason="No logistic.pkl artifact exists yet. See module docstring for how to wire this up.",
    )
