import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.config import (
    CV_FOLDS,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.data_preprocessing import build_preprocessor, get_train_test_data, load_data


def build_training_pipeline():
    """Build pipeline using XGBoost + SMOTE when available, with scikit-learn gradient boosting fallback."""
    preprocessor = build_preprocessor()
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        )
        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("classifier", model),
            ]
        )
    except ImportError:
        model = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=5,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        )
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", model),
            ]
        )


def select_threshold_oof(y_true, oof_proba):
    """Select cut-off maximizing F1 on out-of-fold CV predictions (training set only)."""
    rows = []
    best_t = 0.50
    best_f1 = -1.0
    for t in np.arange(0.05, 0.51, 0.05):
        t_val = round(float(t), 2)
        preds = (oof_proba >= t_val).astype(int)
        f1_val = float(f1_score(y_true, preds, zero_division=0))
        rows.append(
            {
                "threshold": t_val,
                "cv_accuracy": round(float(accuracy_score(y_true, preds)), 4),
                "cv_precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
                "cv_recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
                "cv_f1": round(f1_val, 4),
            }
        )
        if f1_val > best_f1:
            best_f1 = f1_val
            best_t = t_val
    return best_t, rows


def train_and_evaluate():
    """Run 5-fold stratified CV, select threshold out-of-fold, fit model, evaluate hold-out set, and save metrics.json."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X_train, X_test, y_train, y_test = get_train_test_data(df)
    pipeline = build_training_pipeline()

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_res = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
    oof_proba = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

    cv_summary = {
        m: {
            "mean": round(float(np.mean(cv_res[f"test_{m}"])), 4),
            "std": round(float(np.std(cv_res[f"test_{m}"])), 4),
        }
        for m in scoring
    }

    chosen_t, cv_thresh_rows = select_threshold_oof(y_train, oof_proba)

    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, MODEL_PATH)

    y_pred_default = pipeline.predict(X_test)
    y_proba_test = pipeline.predict_proba(X_test)[:, 1]
    y_pred_tuned = (y_proba_test >= chosen_t).astype(int)

    default_test = {
        "threshold": 0.50,
        "accuracy": round(float(accuracy_score(y_test, y_pred_default)), 4),
        "precision": round(float(precision_score(y_test, y_pred_default, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred_default, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred_default, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba_test)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred_default).tolist(),
    }

    tuned_test = {
        "threshold": chosen_t,
        "accuracy": round(float(accuracy_score(y_test, y_pred_tuned)), 4),
        "precision": round(float(precision_score(y_test, y_pred_tuned, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred_tuned, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred_tuned, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba_test)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred_tuned).tolist(),
    }

    canonical_metrics = {
        "single_source_of_truth": "reports/metrics.json",
        "threshold_selection_method": "out_of_fold_5fold_cv_max_f1_on_train_set",
        "chosen_threshold": chosen_t,
        "cross_validation_5fold": cv_summary,
        "holdout_test_default_0_50": default_test,
        "holdout_test_tuned": tuned_test,
        "oof_cv_threshold_sweep": cv_thresh_rows,
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(canonical_metrics, f, indent=4)

    print(f"Saved metrics to {METRICS_PATH} | Cut-off: {chosen_t:.2f} | Test ROC-AUC: {tuned_test['roc_auc']:.4f} | Test Recall: {tuned_test['recall']:.4f}")
    return pipeline, canonical_metrics


if __name__ == "__main__":
    train_and_evaluate()
