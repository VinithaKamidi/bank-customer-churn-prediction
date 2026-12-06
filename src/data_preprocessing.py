import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DROP_COLS,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)


def load_data(filepath=DATA_PATH) -> pd.DataFrame:
    """Load banking customer dataset and remove non-predictive identifier columns."""
    df = pd.read_csv(filepath)
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])


def get_train_test_data(df: pd.DataFrame):
    """Return stratified train and test splits."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer for numeric and categorical columns."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
