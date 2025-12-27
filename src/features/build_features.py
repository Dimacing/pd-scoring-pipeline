from typing import List, Tuple

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BILL_AMT_COLS = [
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
]
PAY_AMT_COLS = [
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]
PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

RAW_NUMERIC_FEATURES = ["LIMIT_BAL", "AGE"] + BILL_AMT_COLS + PAY_AMT_COLS
RAW_CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"] + PAY_STATUS_COLS

ENGINEERED_NUMERIC_FEATURES = [
    "BILL_AMT_AVG",
    "BILL_AMT_STD",
    "PAY_AMT_AVG",
    "PAY_AMT_STD",
    "PAY_DELAY_MAX",
    "PAY_DELAY_AVG",
]
ENGINEERED_CATEGORICAL_FEATURES = ["AGE_BIN"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    data["BILL_AMT_AVG"] = data[BILL_AMT_COLS].mean(axis=1)
    data["BILL_AMT_STD"] = data[BILL_AMT_COLS].std(axis=1)
    data["PAY_AMT_AVG"] = data[PAY_AMT_COLS].mean(axis=1)
    data["PAY_AMT_STD"] = data[PAY_AMT_COLS].std(axis=1)
    data["PAY_DELAY_MAX"] = data[PAY_STATUS_COLS].max(axis=1)
    data["PAY_DELAY_AVG"] = data[PAY_STATUS_COLS].mean(axis=1)

    bins = [0, 25, 35, 45, 55, 65, 100]
    labels = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
    data["AGE_BIN"] = (
        pd.cut(data["AGE"], bins=bins, labels=labels, include_lowest=True)
        .astype("string")
        .fillna("unknown")
    )

    return data


def get_feature_lists() -> Tuple[List[str], List[str]]:
    numeric_features = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
    categorical_features = RAW_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
    return numeric_features, categorical_features


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        return add_engineered_features(X)
