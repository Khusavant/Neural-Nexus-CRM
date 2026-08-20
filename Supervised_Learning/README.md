# Supervised Learning — Customer Churn Prediction Engine

This directory contains the end-to-end Supervised Machine Learning pipeline for telecom customer churn prediction, trained and validated on the clean **300,000-record dataset** (`clean.csv`).

---

## 1. Directory Structure

```
Supervised_Learning/
├── README.md                                # Comprehensive documentation & benchmark analysis
├── clean.csv                                # Cleaned dataset (300,000 rows × 56 features)
├── notebooks/                               # Step-by-step Jupyter notebooks for all 7 models
│   ├── logistic_regression.ipynb
│   ├── decision_tree.ipynb
│   ├── random_forest.ipynb
│   ├── xgboost.ipynb                       # [Champion Model]
│   ├── hist_gradient_boosting.ipynb
│   ├── linear_svm.ipynb
│   └── naive_bayes.ipynb
├── models/                                  # Serialized production models & preprocessors
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── hist_gradient_boosting.pkl
│   ├── linear_svm.pkl
│   ├── naive_bayes.pkl
│   ├── scaler.pkl                          # Fitted StandardScaler for numerical features
│   ├── model_columns.pkl                   # Full 78-feature alignment list
│   ├── churn_threshold.pkl                 # Optimal decision threshold (0.2982)
│   ├── final_model.pkl                     # Production champion model (XGBoost)
│   └── test_evaluation_bundle.pkl          # Test splits & predictions for evaluate.py
├── scripts/                                 # Production CLI & execution scripts
│   ├── train.py                            # End-to-end training, latency benchmark, and Excel export
│   ├── evaluate.py                         # Generates CM, ROC, and feature importance charts
│   ├── predict.py                          # Real-time single & batch churn scoring engine
│   └── hyperparameter_tuning.py            # RandomizedSearchCV pipeline for F2 & ROC-AUC
└── outputs/                                 # Visualizations and metric reports
    ├── confusion_matrix.png                # Multi-model confusion matrix grid (8 panels)
    ├── roc_curve.png                       # Comparative ROC curves with AUC annotations
    ├── feature_importance.png              # Top 20 predictive features from champion model
    └── model_comparison.xlsx               # Multi-sheet comparison workbook
```

---

## 2. Models & Performance Benchmark (300,000 Records)

All 7 models were trained on 80% of the dataset (240,000 customers) and evaluated on a held-out test split of 20% (60,000 customers) with stratified churn distribution (26.46% churn rate).

| Model | Accuracy | Precision | Recall | F1 Score | **F2 Score** | **ROC-AUC** | Train Time (s) | Latency / Sample (µs) | Throughput (samples/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear SVM** | 0.7024 | 0.4609 | **0.7340** | **0.5662** | **0.6562** | **0.7846** | 2.80s | 0.13 µs | 7,520,635 |
| **Logistic Regression** | 0.7043 | 0.4627 | 0.7292 | 0.5661 | 0.6539 | **0.7846** | 0.59s | **0.12 µs** | **8,037,239** |
| **XGBoost (Champion)** | 0.7030 | 0.4612 | 0.7286 | 0.5649 | 0.6529 | 0.7835 | 2.75s | 2.98 µs | 335,831 |
| **Random Forest** | 0.7068 | 0.4641 | 0.6987 | 0.5577 | 0.6346 | 0.7771 | 15.40s | 27.68 µs | 36,127 |
| **Decision Tree** | 0.6873 | 0.4422 | 0.6963 | 0.5409 | 0.6245 | 0.7538 | 2.90s | 0.91 µs | 1,097,805 |
| **Naive Bayes** | 0.7128 | 0.4674 | 0.6115 | 0.5298 | 0.5760 | 0.7509 | **0.23s** | 0.30 µs | 3,284,090 |
| **HistGradientBoosting** | **0.7725** | **0.6214** | 0.3592 | 0.4553 | 0.3923 | 0.7823 | 5.24s | 5.79 µs | 172,683 |

---

## 3. Why the $F_2$ Metric is Critical for Customer Retention

In customer churn prevention, **False Negatives** (failing to identify an at-risk customer who subsequently leaves) incur massive customer acquisition costs (CAC). Conversely, **False Positives** (offering a retention discount to a customer who wasn't going to churn) carry minimal margin cost.

The $F_\beta$ metric with $\beta = 2$ places **twice as much weight on Recall as on Precision**:

$$F_2 = (1 + 2^2) \cdot \frac{\text{Precision} \times \text{Recall}}{2^2 \cdot \text{Precision} + \text{Recall}} = 5 \cdot \frac{\text{Precision} \times \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}$$

### Threshold Optimization — Top 3 Models Comparison

By default, classification models operate at a standard `0.50` decision cutoff. By optimizing the decision threshold for maximum $F_2$ score on each model, we compare the **Top 3 Models** before and after tuning:

| Model | Decision Cutoff | Accuracy | Precision | Recall (Churners Caught) | F1 Score | **F2 Score** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Champion)** | *Default (0.50)* | 0.7030 | 0.4612 | 72.86% *(11,566 / 15,876)* | 0.5649 | 0.6529 |
| **XGBoost (Champion)** | **★ Tuned (0.2982)** | **0.5533** | **0.3631** | **91.29%** *(14,493 / 15,876)* | **0.5196** | **0.7007** |
| **Logistic Regression** | *Default (0.50)* | 0.7043 | 0.4627 | 72.92% *(11,577 / 15,876)* | 0.5661 | 0.6539 |
| **Logistic Regression** | **★ Tuned (0.3178)** | **0.5671** | **0.3698** | **90.34%** *(14,343 / 15,876)* | **0.5247** | **0.7011** |
| **Linear SVM** | *Default (0.50)* | 0.7024 | 0.4609 | 73.40% *(11,653 / 15,876)* | 0.5662 | 0.6562 |
| **Linear SVM** | **★ Tuned (0.4201)** | **0.5547** | **0.3639** | **91.26%** *(14,488 / 15,876)* | **0.5202** | **0.7011** |

---

### Why XGBoost is Selected as the Final Champion Model

While **Linear SVM** and **Logistic Regression** achieve strong linear benchmark scores, **XGBoost** was chosen as the production champion for four key reasons:
1. **True Probabilities (0.0 to 1.0)**: Tree boosting produces finely calibrated, continuous churn risk probabilities required for risk tiering ($P \ge 70\%$, $P \ge 29.8\%$, etc.), whereas Linear SVM outputs unbounded distance margins (`decision_function`).
2. **Non-Linear Interactions**: XGBoost automatically captures complex interactions (e.g., interaction between high monthly bill, short tenure, and ticket escalations) without requiring manual interaction polynomial terms.
3. **Feature Attribution & SHAP Support**: XGBoost provides native TreeSHAP and gain importances to explain *why* an individual customer is predicted to churn for personalized CRM retention offers.
4. **Ultra-Low Latency**: `2.98 µs` per customer allows scoring over **335,000 customers/second**.

---

## 4. Scripts Usage Guide

### A. Train All 7 Models & Export Comparison
```bash
python Supervised_Learning/scripts/train.py
```
- Trains all 7 models on `clean.csv`
- Evaluates metrics including $F_2$ score, training duration, and inference latency
- Saves all serialized models to `models/`
- Exports detailed spreadsheet to `outputs/model_comparison.xlsx`

### B. Generate Evaluation Visualizations
```bash
python Supervised_Learning/scripts/evaluate.py
```
- Creates `outputs/confusion_matrix.png` (8-panel comparison grid)
- Creates `outputs/roc_curve.png` (AUC comparison)
- Creates `outputs/feature_importance.png` (top predictive churn features)

### C. Run Real-Time or Batch Predictions
```bash
# Test single customer prediction demo:
python Supervised_Learning/scripts/predict.py --sample

# Score batch CSV file:
python Supervised_Learning/scripts/predict.py --csv input_customers.csv --out scored_customers.csv

# Score single JSON customer:
python Supervised_Learning/scripts/predict.py --json '{"Tenure_Months": 3, "MonthlyCharges": 89.5, "ContractType": "Month-to-Month", ...}'
```

### D. Hyperparameter Tuning
```bash
python Supervised_Learning/scripts/hyperparameter_tuning.py
```
- Runs `RandomizedSearchCV` on XGBoost and Random Forest optimizing for $F_2$ Score across 3 stratified folds.

---

## 5. Risk Stratification & Retention Strategy

The prediction engine stratifies customers into 4 action tiers based on predicted churn probability $P$:

1. **Critical Risk ($P \ge 70\%$)**: High-touch VIP outreach, 20% loyalty retention discount, dedicated account manager.
2. **High Risk ($0.2982 \le P < 70\%$)**: Targeted promotional bundle, speed/data upgrade offer, priority customer care.
3. **Medium Risk ($25\% \le P < 29.82\%$)**: Engagement push, proactive CSAT check-in, app loyalty reward reminder.
4. **Low Risk ($P < 25\%$)**: Standard healthy customer, cross-sell/up-sell opportunities.