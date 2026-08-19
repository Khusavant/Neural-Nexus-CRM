"""
plots.py
--------
Thin wrappers around shap's built-in plotting functions. Takes a
utils.helpers.NormalizedShap so callers never need to know which explainer
produced it.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless — no display available server-side
import matplotlib.pyplot as plt

from utils.helpers import NormalizedShap


def _as_explanation(norm: NormalizedShap):
    """Wraps a NormalizedShap into a shap.Explanation for shap.plots.*."""
    import shap
    return shap.Explanation(
        values=norm.values,
        base_values=norm.base_values,
        data=norm.data,
        feature_names=norm.feature_names,
    )


def save_summary_beeswarm(norm: NormalizedShap, output_path: Path, max_display: int = 15):
    import shap

    explanation = _as_explanation(norm)
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_bar_importance(norm: NormalizedShap, output_path: Path, max_display: int = 15):
    import shap

    explanation = _as_explanation(norm)
    plt.figure()
    shap.plots.bar(explanation, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_waterfall(norm: NormalizedShap, output_path: Path, row_index: int = 0, max_display: int = 12):
    import shap

    explanation = _as_explanation(norm)
    plt.figure()
    shap.plots.waterfall(explanation[row_index], max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_dependence_plot(norm: NormalizedShap, feature_name: str, output_path: Path):
    """Optional dependence plot — how one feature's value relates to its SHAP value."""
    import shap

    explanation = _as_explanation(norm)
    plt.figure()
    shap.plots.scatter(explanation[:, feature_name], show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
