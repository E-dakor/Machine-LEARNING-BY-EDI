"""
Domain-specific preprocessing transformer and schema constants for CS4232 Track A.
Kept in a dedicated importable module (`src.preprocessing`) so joblib-serialized
pipelines always deserialize cleanly across scripts, notebooks, and Streamlit Cloud.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RANDOM_STATE = 42
TARGET_COL = "default.payment.next.month"
ID_COL = "ID"
SENSITIVE_COL = "SEX"

CATEGORICAL_FEATURES = ["EDUCATION", "MARRIAGE"]
NUMERICAL_FEATURES = [
    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


class CreditDataCleaner(BaseEstimator, TransformerMixin):
    """
    Domain-specific data cleaning transformer placed inside the scikit-learn Pipeline.

    Operations:
    - Recodes undocumented EDUCATION codes {0, 5, 6} into category 4 (Other/Unknown).
    - Recodes undocumented MARRIAGE code {0} into category 3 (Other/Unknown).
    - Returns a defensive copy with exact FEATURE_COLUMNS ordering.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CreditDataCleaner":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "EDUCATION" in df.columns:
            df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
        if "MARRIAGE" in df.columns:
            df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
        return df[FEATURE_COLUMNS]
