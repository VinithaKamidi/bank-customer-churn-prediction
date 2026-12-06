import joblib
import pandas as pd
from src.config import DEFAULT_THRESHOLD, MODEL_PATH


def predict_customer_churn(customer_data: dict, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Score a single customer record and classify churn at the specified probability cut-off."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Run `python -m src.train` first.")
    pipeline = joblib.load(MODEL_PATH)
    input_df = pd.DataFrame([customer_data])
    churn_prob = float(pipeline.predict_proba(input_df)[0, 1])
    churn_pred = int(churn_prob >= threshold)
    return {
        "churn_prediction": churn_pred,
        "churn_label": "Churned" if churn_pred == 1 else "Retained",
        "churn_probability": round(churn_prob, 4),
        "threshold_used": threshold,
    }


if __name__ == "__main__":
    sample = {
        "CreditScore": 619,
        "Geography": "France",
        "Gender": "Female",
        "Age": 42,
        "Tenure": 2,
        "Balance": 0.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 101348.88,
    }
    print(predict_customer_churn(sample))
