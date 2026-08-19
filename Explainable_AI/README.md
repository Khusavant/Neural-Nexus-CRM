# Explainable_AI — SHAP Layer for the Churn Platform

Explainability layer for the existing Customer Churn Prediction project.
Nothing here retrains, duplicates, or replaces any existing model,
notebook, or dataset — it wraps what already exists.

## What this reuses (not duplicates)

| Artifact | Real location | How it's used |
|---|---|---|
| XGBoost model | `Explainable_AI/xgboost.pkl` (the file you uploaded) | Loaded as-is via `joblib` |
| MLP model | `Deep_Learning/models/best_model.pt` | Loaded as-is; architecture reconstructed from the checkpoint's own `"architecture"` key |
| MLP architecture code | `Deep_Learning/scripts/model.py` (`ChurnMLP`, `ChurnMLPImproved`) | Imported directly — never copied |
| MLP preprocessing | `Deep_Learning/models/preprocessor.pkl` | Loaded and `.transform()`'d — never refit |
| Reference/background data | `data/Cleaned_dataset.csv` | Sampled live in memory for SHAP background — never copied to a second file |

## What's genuinely new

- `Explainable_AI/models/xgboost_feature_names.json` — the XGBoost model has
  no saved encoder artifact (the training notebook called
  `pd.get_dummies(df, columns=cat_cols, drop_first=True)` inline and never
  persisted it). This file caches that exact transform's output column list,
  **derived directly from `data/Cleaned_dataset.csv` and verified
  byte-for-byte against the feature names embedded inside `xgboost.pkl`
  (78/78 match, see Validation below)**. It is a deterministic
  re-derivation of a real training step, not an invented one.
- Everything under `explainers/`, `analysis/`, `visualization/`, `utils/`,
  `models/model_loader.py`, `preprocessing/preprocessing.py`, `main.py`,
  `fastapi_app.py` — the explainability layer itself.

## What's intentionally NOT here

**Logistic Regression.** No `logistic.pkl` exists anywhere in this project
— confirmed absent from the uploaded ZIP and from git history. The training
notebook (`Supervised_Learning/...ipynb`) fits a `LogisticRegression` in
memory but never calls `joblib.dump` on it. Per your instructions, nothing
here retrains or fabricates that model:

- `explainers/linear_explainer.py` raises `ModelNotSupportedError` with
  instructions for wiring it up once a real artifact exists.
- `models/model_loader.get_model("logistic")` raises the same, rather than
  silently returning nothing.
- `config.LOGISTIC_MODEL_PATH = None` is the single line to change once
  you have the file.

## Structure

```
Explainable_AI/
├── README.md
├── requirements.txt
├── config.py                          # every path, pointing at real artifacts
├── main.py                            # CLI: --mode global|local
├── fastapi_app.py                     # GET /explain/global, POST /explain/local
├── xgboost.pkl                        # your uploaded artifact
├── models/
│   ├── model_loader.py                # loads xgboost.pkl + best_model.pt, never trains
│   └── xgboost_feature_names.json     # derived + verified column schema
├── explainers/
│   ├── shap_explainer.py              # dispatcher (hides SHAP details from callers)
│   ├── tree_explainer.py              # XGBoost -> shap.TreeExplainer
│   ├── deep_explainer.py              # MLP -> shap.DeepExplainer (GradientExplainer fallback)
│   └── linear_explainer.py            # Logistic -> NOT IMPLEMENTED (see above)
├── preprocessing/
│   └── preprocessing.py               # XGBoost: reindex to cached schema. MLP: reuse fitted Preprocessor.
├── analysis/
│   ├── global_explanation.py          # get_global_feature_importance(model_key)
│   └── local_explanation.py           # explain_prediction(model_key, customer_index=...)
├── visualization/
│   └── plots.py                       # beeswarm, bar, waterfall, dependence
├── utils/
│   ├── helpers.py                     # normalizes TreeExplainer/DeepExplainer output shapes
│   └── exceptions.py
└── outputs/
    ├── plots/
    └── explanations/
```

## Usage

```bash
pip install -r requirements.txt   # + torch, xgboost if not already present

python main.py --mode global --model xgboost
python main.py --mode global --model mlp
python main.py --mode local  --model xgboost --customer-index 17
python main.py --mode local  --model mlp     --customer-index 17
```

FastAPI (once `Frontend_BackEnd/` has a real app to attach this to):
```python
from Explainable_AI.analysis.global_explanation import get_global_feature_importance
from Explainable_AI.analysis.local_explanation import explain_prediction
```
Both are cached via `functools.lru_cache` in `model_loader.py`, so models
load once per process, not per request.

## Validation — what was actually checked, and what wasn't

This sandbox has **no `torch`, `xgboost`, or `shap` installed, and no
network access** to install them. Per your own instructions, here's exactly
what was and wasn't verified, rather than claiming a clean pass:

| Check | Result |
|---|---|
| `xgboost.pkl` structurally inspected (class type, embedded feature names) | ✅ Pass — confirmed `XGBClassifier`/`Booster`, 78 feature names |
| XGBoost feature names vs. `pd.get_dummies(Cleaned_dataset.csv, drop_first=True)` | ✅ Pass — **78/78 exact match** |
| `data/Cleaned_dataset.csv` row count vs. notebook's stated dataset (300k rows) | ✅ Pass — 300,000 rows, matches |
| `XGBoostFeatureSchema.transform()` on real background sample + a real customer row | ✅ Pass — ran end-to-end, correct shape (n, 78), no NaNs |
| `preprocessing.get_customer_row()` / `load_background_sample()` against real CSV | ✅ Pass |
| All 14 Python files | ✅ Pass — `py_compile` clean |
| `load_xgboost_model()` actually loading + `predict_proba()` | ❌ Not run — `xgboost` package unavailable here |
| `load_mlp_model()` / `load_mlp_preprocessor()` actually loading | ❌ Not run — `torch` package unavailable here |
| `shap.TreeExplainer` / `shap.DeepExplainer` construction and SHAP values | ❌ Not run — `shap` package unavailable here |
| Plot generation (beeswarm/bar/waterfall) | ❌ Not run — depends on the above |
| FastAPI import / endpoint smoke test | ❌ Not run — depends on the above |

**Please run `pip install -r requirements.txt` (with `torch` and `xgboost`
added) in your own environment and run `python main.py --mode global
--model xgboost` as the first smoke test** — that exercises the one path
(TreeExplainer, no PyTorch needed) most likely to surface any remaining
issue quickly.
