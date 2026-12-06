import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

from src.config import (
    DATA_PATH,
    DEFAULT_THRESHOLD,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
)
from src.data_preprocessing import get_train_test_data, load_data


def generate_evaluation_plots(threshold: float = DEFAULT_THRESHOLD):
    """Generate EDA overview, confusion matrix, ROC/PR curves, feature importance, and threshold tuning charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    raw_df = pd.read_csv(DATA_PATH)
    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = get_train_test_data(df)

    # 1. EDA Overview
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.countplot(data=raw_df, x="Exited", palette="Set2", ax=axes[0])
    axes[0].set_title("Target Distribution (0=Retained, 1=Churned)")
    sns.countplot(data=raw_df, x="Geography", hue="Exited", palette="Set1", ax=axes[1])
    axes[1].set_title("Churn by Geography")
    sns.boxplot(data=raw_df, x="Exited", y="Age", palette="coolwarm", ax=axes[2])
    axes[2].set_title("Age by Churn Status")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_overview.png", dpi=300)
    plt.close()

    if MODEL_PATH.exists():
        pipeline = joblib.load(MODEL_PATH)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        # 2. Confusion Matrix
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=["Retained", "Churned"], cmap="Blues", ax=ax
        )
        ax.set_title(f"Confusion Matrix (Cut-off = {threshold:.2f})")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=300)
        plt.close()

        # 3. ROC & PR Curves
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[0], name="Model")
        axes[0].plot([0, 1], [0, 1], "k--", label="Random Baseline")
        axes[0].set_title("ROC-AUC Curve (Hold-Out Test)")
        axes[0].legend()

        PrecisionRecallDisplay.from_predictions(y_test, y_proba, ax=axes[1], name="Model")
        axes[1].set_title("Precision-Recall Curve (Hold-Out Test)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "roc_pr_curves.png", dpi=300)
        plt.close()

        # 4. Permutation Feature Importances
        perm = permutation_importance(pipeline, X_test, y_test, n_repeats=5, random_state=42)
        feat_names = list(X_test.columns)
        imp_means = perm.importances_mean
        indices = np.argsort(imp_means)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(x=imp_means[indices], y=[feat_names[i] for i in indices], palette="viridis", ax=ax)
        ax.set_title("Permutation Feature Importances (Hold-Out Test)")
        ax.set_xlabel("Mean Decrease in Accuracy")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=300)
        plt.close()

    # 5. Threshold Tuning Curve from metrics.json
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            metrics_data = json.load(f)
        sweep = metrics_data.get("oof_cv_threshold_sweep", [])
        if sweep:
            sweep_df = pd.DataFrame(sweep)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(sweep_df["threshold"], sweep_df["cv_recall"], marker="o", label="OOF CV Recall")
            ax.plot(sweep_df["threshold"], sweep_df["cv_precision"], marker="s", label="OOF CV Precision")
            ax.plot(sweep_df["threshold"], sweep_df["cv_f1"], marker="^", label="OOF CV F1-Score")
            ax.plot(sweep_df["threshold"], sweep_df["cv_accuracy"], marker="d", linestyle="--", label="OOF CV Accuracy")
            ax.axvline(threshold, color="red", linestyle=":", label=f"Selected Cut-off ({threshold:.2f})")
            ax.set_title("Out-of-Fold CV Cut-off Tuning (No Test Leakage)")
            ax.set_xlabel("Probability Cut-off Threshold")
            ax.set_ylabel("Score")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "threshold_tuning.png", dpi=300)
            plt.close()

    print(f"Generated figures in {FIGURES_DIR}")


if __name__ == "__main__":
    generate_evaluation_plots()
