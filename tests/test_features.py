import pandas as pd
from pytest import approx

from src.features.build_features import add_engineered_features


def test_add_engineered_features():
    df = pd.DataFrame(
        {
            "LIMIT_BAL": [10000],
            "AGE": [24],
            "SEX": [1],
            "EDUCATION": [2],
            "MARRIAGE": [1],
            "PAY_0": [0],
            "PAY_2": [1],
            "PAY_3": [2],
            "PAY_4": [3],
            "PAY_5": [4],
            "PAY_6": [5],
            "BILL_AMT1": [100],
            "BILL_AMT2": [100],
            "BILL_AMT3": [100],
            "BILL_AMT4": [100],
            "BILL_AMT5": [100],
            "BILL_AMT6": [100],
            "PAY_AMT1": [10],
            "PAY_AMT2": [10],
            "PAY_AMT3": [10],
            "PAY_AMT4": [10],
            "PAY_AMT5": [10],
            "PAY_AMT6": [10],
        }
    )

    result = add_engineered_features(df)

    assert "BILL_AMT_AVG" in result.columns
    assert "PAY_DELAY_MAX" in result.columns
    assert "AGE_BIN" in result.columns
    assert result.loc[0, "BILL_AMT_AVG"] == approx(100.0)
    assert result.loc[0, "PAY_DELAY_MAX"] == 5
    assert result.loc[0, "AGE_BIN"] == "<25"
