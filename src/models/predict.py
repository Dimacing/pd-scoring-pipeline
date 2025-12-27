import argparse
from pathlib import Path

import joblib
import pandas as pd

TARGET_COLUMN = "default.payment.next.month"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch predictions.")
    parser.add_argument("--model-path", default="models/credit_default_model.pkl")
    parser.add_argument("--input", required=True, help="Input CSV file.")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()

    model = joblib.load(args.model_path)
    raw_df = pd.read_csv(args.input)
    drop_cols = []
    if TARGET_COLUMN in raw_df.columns:
        drop_cols.append(TARGET_COLUMN)
    if "ID" in raw_df.columns:
        drop_cols.append("ID")
    features_df = raw_df.drop(columns=drop_cols) if drop_cols else raw_df

    preds = model.predict(features_df)
    probs = model.predict_proba(features_df)[:, 1]

    output_df = raw_df.copy()
    output_df["default_prediction"] = preds
    output_df["default_probability"] = probs

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
