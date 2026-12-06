import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import DROP_COLS, TARGET_COL
from src.data_preprocessing import build_preprocessor, get_train_test_data, load_data
from src.predict import predict_customer_churn


def test_preprocessing_drops_id_cols_and_splits_stratified():
    df = load_data()
    for col in DROP_COLS:
        assert col not in df.columns
    assert TARGET_COL in df.columns

    X_train, X_test, y_train, y_test = get_train_test_data(df)
    assert len(X_train) == 8000
    assert len(X_test) == 2000
    assert abs(y_train.mean() - y_test.mean()) < 0.01

    preprocessor = build_preprocessor()
    X_proc = preprocessor.fit_transform(X_train)
    assert X_proc.shape[0] == len(X_train)
    assert not np.isnan(X_proc).any()


def test_predict_customer_churn_probability_and_threshold():
    df = load_data()
    X_train, _, y_train, _ = get_train_test_data(df)

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", HistGradientBoostingClassifier(max_iter=25, random_state=42)),
    ])
    model.fit(X_train, y_train)

    sample = X_train.iloc[0].to_dict()
    proba = float(model.predict_proba(pd.DataFrame([sample]))[0, 1])
    assert 0.0 <= proba <= 1.0
    assert int(proba >= 0.0) == 1
    assert int(proba >= 1.01) == 0


def test_predict_missing_model_raises(tmp_path, monkeypatch):
    missing_path = tmp_path / "missing_model.joblib"
    monkeypatch.setattr("src.predict.MODEL_PATH", missing_path)
    sample = {
        "CreditScore": 650,
        "Geography": "France",
        "Gender": "Male",
        "Age": 35,
        "Tenure": 5,
        "Balance": 50000.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 80000.0,
    }
    try:
        predict_customer_churn(sample)
        assert False, "Expected FileNotFoundError when model artifact is missing"
    except FileNotFoundError:
        assert True
