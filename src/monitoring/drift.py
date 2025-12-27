import argparse
from typing import List

import joblib
import numpy as np
import pandas as pd
import requests

TARGET_COLUMN = "default.payment.next.month"


def calculate_psi(expected: List[float], actual: List[float], bins: int = 10) -> float:
    expected = np.array(expected)
    actual = np.array(actual)
    breakpoints = np.linspace(0, 1, bins + 1)
    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_percents = expected_counts / max(len(expected), 1)
    actual_percents = actual_counts / max(len(actual), 1)

    epsilon = 1e-6
    psi_values = (expected_percents - actual_percents) * np.log(
        (expected_percents + epsilon) / (actual_percents + epsilon)
    )
    return float(np.sum(psi_values))


def request_predictions(api_url: str, records: List[dict]) -> List[float]:
    response = requests.post(api_url, json=records, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and "predictions" in payload:
        predictions = payload["predictions"]
    else:
        predictions = [payload]
    return [item["default_probability"] for item in predictions]


def drop_non_features(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = []
    if TARGET_COLUMN in df.columns:
        drop_cols.append(TARGET_COLUMN)
    if "ID" in df.columns:
        drop_cols.append("ID")
    return df.drop(columns=drop_cols) if drop_cols else df


def main() -> None:
    parser = argparse.ArgumentParser(description="Drift monitoring with PSI.")
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--model-path", default="models/credit_default_model.pkl")
    parser.add_argument("--api-url", default="http://localhost:8000/predict")
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    model = joblib.load(args.model_path)
    train_df = pd.read_csv(args.train_path)
    test_df = pd.read_csv(args.test_path)

    baseline_features = drop_non_features(train_df)
    baseline_probs = model.predict_proba(baseline_features)[:, 1].tolist()

    sample = test_df.sample(
        n=min(args.sample_size, len(test_df)),
        random_state=args.random_state,
    )
    sample_features = drop_non_features(sample)
    sample_records = sample_features.to_dict(orient="records")
    sample_probs = request_predictions(args.api_url, sample_records)

    psi_value = calculate_psi(baseline_probs, sample_probs, bins=args.bins)
    print(f"PSI (probability): {psi_value:.6f}")


if __name__ == "__main__":
    main()
