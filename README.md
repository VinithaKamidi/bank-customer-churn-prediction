# Bank Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Ready-yellow)

> **Single Source of Truth:** All reported metrics are written by `src/train.py` to [`reports/metrics.json`](reports/metrics.json). Cut-off (`0.15`) is chosen strictly on out-of-fold 5-fold cross-validation predictions (`X_train` only) and evaluated once on the 2,000-customer hold-out test set.

## Dataset Note
`data/Churn_Modelling.csv` is a **synthetic dataset following the Kaggle bank-churn schema** containing **10,000 customer records** with an overall churn rate of **4.09%** (`Exited = 1`).

## Summary Metrics (from `reports/metrics.json`)
| Metric | 5-Fold CV Mean | Hold-Out Test (Cut-off 0.50) | Hold-Out Test (Cut-off 0.15) |
| :--- | :--- | :--- | :--- |
| **ROC-AUC** | **0.8232** | 0.8467 | **0.8467** |
| **Accuracy** | 95.92% | 95.80% | **94.05%** |
| **Precision (Churned)** | 0.4917 | 0.4583 | **0.3303** |
| **Recall (Churned)** | 0.1133 | 0.1341 | **0.4390** |
| **F1-Score** | 0.1823 | 0.2075 | **0.3770** |

---

## Reproducing Results & Running Tests
1. Run `python -m src.train` to execute 5-fold stratified cross-validation, select the out-of-fold cut-off (`0.15`), save the trained pipeline to `models/xgb_churn_pipeline.joblib` (note: `models/` starts empty in Git except for `.gitkeep`—run `python -m src.train` to create the model), and write metrics to `reports/metrics.json`.
2. Run `python -m src.evaluate` to regenerate all figures under `reports/figures/` (`eda_overview.png`, `confusion_matrix.png`, `roc_pr_curves.png`, `feature_importance.png`, and `threshold_tuning.png`).
3. Run `pytest` to execute unit tests under `tests/test_churn_pipeline.py`.
4. Alternatively, open `notebooks/01_churn_colab.ipynb` in Google Colab—it includes saved training, cross-validation, out-of-fold threshold tuning, and hold-out test outputs so visitors can inspect results directly.

---

## Visual Results

### Out-of-Fold CV Threshold Tuning
![Threshold Tuning](reports/figures/threshold_tuning.png)

### Exploratory Data Analysis
![EDA Overview](reports/figures/eda_overview.png)

### Confusion Matrix (Cut-off 0.15)
![Confusion Matrix](reports/figures/confusion_matrix.png)

### ROC & Precision-Recall Curves
![ROC and PR Curves](reports/figures/roc_pr_curves.png)

### Permutation Feature Importances
![Feature Importances](reports/figures/feature_importance.png)

---

## Repository Structure
```text
bank-customer-churn-prediction/
├── data/
│   └── Churn_Modelling.csv              # Synthetic dataset following Kaggle bank-churn schema (10,000 rows)
├── models/
│   └── .gitkeep                         # Run `python -m src.train` to create the model artifact
├── notebooks/
│   └── 01_churn_colab.ipynb             # Executed notebook with training & evaluation outputs
├── reports/
│   ├── metrics.json                     # Written by `src/train.py` (single source of truth)
│   └── figures/
│       ├── threshold_tuning.png
│       ├── eda_overview.png
│       ├── confusion_matrix.png
│       ├── roc_pr_curves.png
│       └── feature_importance.png
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
│   ├── __init__.py
│   └── test_churn_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```
